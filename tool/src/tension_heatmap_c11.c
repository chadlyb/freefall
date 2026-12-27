/*
 * tension_heatmap_c11.c — C11 Spectral & Cut-Entropy Window Scoring Engine
 * ========================================================================
 * Reads a LUT-6 / generic .blif circuit, extracts
 * candidate convex windows (M=3..8, I<=10) in O(N) time, and computes on CPU:
 *   1. Butterfly FWHT S_walsh_pg & S_walsh_l1_exc (Phase-Gadget Cancellation Excess)
 *   2. 64-bit Witsenhausen E_cut_64b (Excess Cut-Entropy via exact 64-vertex DSATUR)
 * Emits top-K highest-scoring windows in TSV or JSON format.
 *
 * Also supports `--score-windows <file>` batch mode for deterministic scoring
 * of externally extracted windows.
 */
#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_WIN_M   16
#define MAX_WIN_I   32
#define MAX_WIN_O   16
#define MAX_FWHT_K  10
#define MAX_FWHT_N  (1 << MAX_FWHT_K)
#define MAX_FWHT_CH (MAX_FWHT_N / 64)
#define MAX_LUT_K   6

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline int popcnt64(uint64_t x) {
    return __builtin_popcountll(x);
}

static inline int ctz64(uint64_t x) {
    return __builtin_ctzll(x);
}

/* -------------------------------------------------------------------------
 * Precomputed 10-variable PI bitvectors for exact truth-table evaluation
 * ------------------------------------------------------------------------- */
static uint64_t g_pi_tt[MAX_FWHT_K][MAX_FWHT_CH];
static int g_pi_tt_ready = 0;

static void init_pi_tt(void) {
    if (g_pi_tt_ready) return;
    for (int v = 0; v < MAX_FWHT_K; v++) {
        for (int ch = 0; ch < MAX_FWHT_CH; ch++) {
            uint64_t w = 0ULL;
            for (int b = 0; b < 64; b++) {
                int row = ch * 64 + b;
                if ((row >> v) & 1) w |= (1ULL << b);
            }
            g_pi_tt[v][ch] = w;
        }
    }
    g_pi_tt_ready = 1;
}

/* -------------------------------------------------------------------------
 * Fast Bit-Parallel k-LUT Evaluator (k <= 6)
 * ------------------------------------------------------------------------- */
static inline uint64_t eval_lut_1w(int k, const uint64_t *fi, uint64_t tt) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    if (k == 1) {
        uint64_t f0 = fi[0];
        uint64_t r = 0ULL;
        if (tt & 1ULL) r |= ~f0;
        if (tt & 2ULL) r |= f0;
        return r;
    }
    uint64_t lvl[32];
    int half = 1 << (k - 1);
    uint64_t f0 = fi[0], nf0 = ~f0;
    for (int r = 0; r < half; r++) {
        uint64_t b0 = ((tt >> (2 * r)) & 1ULL) ? ~0ULL : 0ULL;
        uint64_t b1 = ((tt >> (2 * r + 1)) & 1ULL) ? ~0ULL : 0ULL;
        lvl[r] = (nf0 & b0) | (f0 & b1);
    }
    for (int d = 1; d < k; d++) {
        uint64_t sel = fi[d], nsel = ~sel;
        half >>= 1;
        for (int r = 0; r < half; r++) {
            lvl[r] = (nsel & lvl[2 * r]) | (sel & lvl[2 * r + 1]);
        }
    }
    return lvl[0];
}

static void eval_lut_chunks(int k, const uint64_t * const *fi_ptrs, uint64_t tt,
                            uint64_t *out, int n_chunks) {
    for (int ch = 0; ch < n_chunks; ch++) {
        uint64_t fvals[MAX_LUT_K];
        for (int j = 0; j < k; j++) fvals[j] = fi_ptrs[j][ch];
        out[ch] = eval_lut_1w(k, fvals, tt);
    }
}

/* -------------------------------------------------------------------------
 * Exact Integer Butterfly FWHT for S_walsh_pg & S_walsh_l1_exc
 * ------------------------------------------------------------------------- */
static void fwht_i32(int32_t *a, int n) {
    for (int h = 1; h < n; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < n; i += step) {
            int32_t *p = a + i;
            int32_t *q = a + i + h;
            for (int j = 0; j < h; j++) {
                int32_t u = p[j];
                int32_t v = q[j];
                p[j] = u + v;
                q[j] = u - v;
            }
        }
    }
}

static void gate_walsh_stats(int k, uint64_t tt, int *out_nz, double *out_l1) {
    int n = 1 << k;
    int32_t w[64];
    for (int r = 0; r < n; r++) {
        w[r] = ((tt >> r) & 1ULL) ? -1 : 1;
    }
    fwht_i32(w, n);
    int nz = 0;
    int64_t sum_abs = 0;
    for (int s = 0; s < n; s++) {
        int32_t v = w[s];
        if (v != 0) {
            nz++;
            sum_abs += (v < 0) ? -(int64_t)v : (int64_t)v;
        }
    }
    *out_nz = (nz > 0) ? nz : 1;
    *out_l1 = (double)sum_abs / (double)n;
}

/* -------------------------------------------------------------------------
 * 64-vertex Exact Bitmask DSATUR Graph Coloring (for E_cut_64b)
 * ------------------------------------------------------------------------- */
static int dsatur_64(const uint64_t *adj, int n) {
    if (n <= 1) return (n > 0) ? n : 1;
    int any_edge = 0;
    int deg[64];
    uint64_t sat_mask[64];
    for (int i = 0; i < n; i++) {
        deg[i] = popcnt64(adj[i]);
        if (deg[i] > 0) any_edge = 1;
        sat_mask[i] = 0ULL;
    }
    if (!any_edge) return 1;

    uint64_t uncolored = (n == 64) ? ~0ULL : ((1ULL << n) - 1ULL);
    int max_c = 0;

    for (int step = 0; step < n; step++) {
        int best_v = -1;
        int best_sat = -1;
        int best_deg = -1;
        uint64_t m = uncolored;
        while (m) {
            int v = ctz64(m);
            m &= (m - 1ULL);
            int s = popcnt64(sat_mask[v]);
            int d = deg[v];
            if (s > best_sat || (s == best_sat && d > best_deg)) {
                best_sat = s;
                best_deg = d;
                best_v = v;
            }
        }
        uint64_t used = sat_mask[best_v];
        int c = ctz64(~used);
        if (c + 1 > max_c) max_c = c + 1;
        uncolored ^= (1ULL << best_v);
        uint64_t nb = adj[best_v] & uncolored;
        uint64_t cbit = 1ULL << c;
        while (nb) {
            int u = ctz64(nb);
            nb &= (nb - 1ULL);
            sat_mask[u] |= cbit;
        }
    }
    return max_c;
}

/* -------------------------------------------------------------------------
 * Local Window Representation & Core Scoring Kernel
 * ------------------------------------------------------------------------- */
typedef struct {
    int k;
    int fi[MAX_LUT_K];
    uint64_t tt;
} WinGate;

typedef struct {
    int I, O, M;
    WinGate gates[MAX_WIN_M];
    int po_wire[MAX_WIN_O];
    uint64_t care_pi[MAX_WIN_I];
    uint64_t care_odc_po[MAX_WIN_O];
} LocalWin;

typedef struct {
    double s_walsh_pg;
    double s_walsh_l1_exc;
    double e_cut_64b;
} WinScores;

static void score_local_window(const LocalWin *w, WinScores *out) {
    int I = w->I, O = w->O, M = w->M;
    int N = I + M;

    /* ---- (1) Butterfly FWHT S_walsh_pg & S_walsh_l1_exc ---- */
    int act_pis[MAX_FWHT_K];
    int k_eff = 0;
    if (I <= MAX_FWHT_K) {
        for (int i = 0; i < I; i++) act_pis[i] = i;
        k_eff = I;
    } else {
        uint32_t reach[MAX_WIN_I + MAX_WIN_M];
        for (int i = 0; i < N; i++) reach[i] = 0U;
        for (int g = 0; g < M; g++) {
            uint32_t mask = 0U;
            for (int j = 0; j < w->gates[g].k; j++) {
                int u = w->gates[g].fi[j];
                if (u < I) mask |= (1U << u);
                else mask |= reach[u];
            }
            reach[I + g] = mask;
        }
        int sc[MAX_WIN_I];
        for (int i = 0; i < I; i++) sc[i] = 0;
        for (int g = 0; g < M; g++) {
            for (int j = 0; j < w->gates[g].k; j++) {
                int u = w->gates[g].fi[j];
                if (u < I) sc[u] += 3;
            }
            uint32_t rm = reach[I + g];
            for (int i = 0; i < I; i++) {
                if ((rm >> i) & 1U) sc[i] += 1;
            }
        }
        int used_pi[MAX_WIN_I];
        memset(used_pi, 0, sizeof(used_pi));
        for (int pick = 0; pick < MAX_FWHT_K; pick++) {
            int bv = -1, bs = -1;
            for (int i = 0; i < I; i++) {
                if (!used_pi[i] && sc[i] > bs) { bs = sc[i]; bv = i; }
            }
            used_pi[bv] = 1;
        }
        for (int i = 0; i < I; i++) {
            if (used_pi[i]) act_pis[k_eff++] = i;
        }
    }

    int n_tt = 1 << k_eff;
    int n_ch = (n_tt + 63) / 64;
    if (n_ch < 1) n_ch = 1;

    uint64_t sim_tt[MAX_WIN_I + MAX_WIN_M][MAX_FWHT_CH];
    for (int i = 0; i < I; i++) {
        for (int ch = 0; ch < n_ch; ch++) sim_tt[i][ch] = 0ULL;
    }
    for (int pos = 0; pos < k_eff; pos++) {
        int pi_idx = act_pis[pos];
        for (int ch = 0; ch < n_ch; ch++) sim_tt[pi_idx][ch] = g_pi_tt[pos][ch];
    }
    for (int g = 0; g < M; g++) {
        const uint64_t *ptrs[MAX_LUT_K];
        int k = w->gates[g].k;
        for (int j = 0; j < k; j++) ptrs[j] = sim_tt[w->gates[g].fi[j]];
        eval_lut_chunks(k, ptrs, w->gates[g].tt, sim_tt[I + g], n_ch);
    }

    double po_pg_log_sum = 0.0;
    double po_l1_log_sum = 0.0;
    int32_t wbuf[MAX_FWHT_N];
    for (int j = 0; j < O; j++) {
        int pw = w->po_wire[j];
        for (int r = 0; r < n_tt; r++) {
            int bit = (int)((sim_tt[pw][r >> 6] >> (r & 63)) & 1ULL);
            wbuf[r] = bit ? -1 : 1;
        }
        fwht_i32(wbuf, n_tt);
        int nz = 0;
        int64_t sum_abs = 0;
        for (int s = 0; s < n_tt; s++) {
            int32_t v = wbuf[s];
            if (v != 0) {
                nz++;
                sum_abs += (v < 0) ? -(int64_t)v : (int64_t)v;
            }
        }
        double l1 = (double)sum_abs / (double)n_tt;
        if (l1 < 1.0) l1 = 1.0;
        if (nz < 1) nz = 1;
        po_pg_log_sum += log2((double)nz);
        po_l1_log_sum += log2(l1);
    }

    double gate_pg_log_sum = 0.0;
    double gate_l1_log_sum = 0.0;
    for (int g = 0; g < M; g++) {
        int nz_g = 1;
        double l1_g = 1.0;
        gate_walsh_stats(w->gates[g].k, w->gates[g].tt, &nz_g, &l1_g);
        if (l1_g < 1.0) l1_g = 1.0;
        gate_pg_log_sum += log2((double)nz_g);
        gate_l1_log_sum += log2(l1_g);
    }

    double inv_m = 1.0 / (double)(M > 0 ? M : 1);
    out->s_walsh_pg = (gate_pg_log_sum - po_pg_log_sum) * inv_m;
    out->s_walsh_l1_exc = (gate_l1_log_sum - po_l1_log_sum) * inv_m;

    /* ---- (2) 64-bit Witsenhausen E_cut_64b ---- */
    uint64_t sim[MAX_WIN_I + MAX_WIN_M];
    for (int i = 0; i < I; i++) sim[i] = w->care_pi[i];
    for (int g = 0; g < M; g++) {
        uint64_t fvals[MAX_LUT_K];
        int k = w->gates[g].k;
        for (int j = 0; j < k; j++) fvals[j] = sim[w->gates[g].fi[j]];
        sim[I + g] = eval_lut_1w(k, fvals, w->gates[g].tt);
    }

    double best_ec = 0.0;
    for (int t = 1; t < M; t++) {
        int U_t[MAX_WIN_M];
        uint8_t in_U[MAX_WIN_I + MAX_WIN_M];
        memset(in_U, 0, (size_t)N);
        int W_int = 0;
        for (int g = t; g < M; g++) {
            for (int j = 0; j < w->gates[g].k; j++) {
                int u = w->gates[g].fi[j];
                if (u >= I && u < I + t && !in_U[u]) {
                    in_U[u] = 1;
                }
            }
        }
        for (int u = I; u < I + t; u++) {
            if (in_U[u]) U_t[W_int++] = u;
        }
        if (W_int == 0) continue;

        int active_pos[MAX_WIN_O];
        int n_act = 0;
        for (int j = 0; j < O; j++) {
            int pw = w->po_wire[j];
            if (in_U[pw] || pw >= I + t) active_pos[n_act++] = j;
        }
        if (n_act == 0) {
            double ec = (double)W_int;
            if (ec > best_ec) best_ec = ec;
            continue;
        }

        /* Extract K <= 64 unique cut states and their 64-bit occurrence masks */
        uint32_t uniq[64];
        uint64_t m_mask[64];
        int K = 0;
        for (int v = 0; v < 64; v++) {
            uint32_t st = 0U;
            for (int b = 0; b < W_int; b++) {
                st |= (uint32_t)(((sim[U_t[b]] >> v) & 1ULL) << b);
            }
            int found = -1;
            for (int c = 0; c < K; c++) {
                if (uniq[c] == st) { found = c; break; }
            }
            if (found < 0) {
                found = K++;
                uniq[found] = st;
                m_mask[found] = 0ULL;
            }
            m_mask[found] |= (1ULL << v);
        }

        /* Simulate downstream B_t for each unique cut state c = 0..K-1 */
        uint64_t err_tot[64];
        uint64_t sim_b[MAX_WIN_I + MAX_WIN_M];
        for (int i = 0; i < I + t; i++) sim_b[i] = sim[i];

        for (int c = 0; c < K; c++) {
            uint32_t st = uniq[c];
            for (int b = 0; b < W_int; b++) {
                sim_b[U_t[b]] = ((st >> b) & 1U) ? ~0ULL : 0ULL;
            }
            for (int g = t; g < M; g++) {
                uint64_t fvals[MAX_LUT_K];
                int k = w->gates[g].k;
                for (int j = 0; j < k; j++) fvals[j] = sim_b[w->gates[g].fi[j]];
                sim_b[I + g] = eval_lut_1w(k, fvals, w->gates[g].tt);
            }
            uint64_t et = 0ULL;
            for (int aj = 0; aj < n_act; aj++) {
                int j = active_pos[aj];
                int pw = w->po_wire[j];
                et |= (sim_b[pw] ^ sim[pw]) & w->care_odc_po[j];
            }
            err_tot[c] = et;
        }

        /* Build 64-vertex Witsenhausen conflict graph */
        uint64_t adj[64];
        memset(adj, 0, (size_t)K * sizeof(uint64_t));
        for (int c1 = 0; c1 < K; c1++) {
            for (int c2 = c1 + 1; c2 < K; c2++) {
                if ((err_tot[c2] & m_mask[c1]) || (err_tot[c1] & m_mask[c2])) {
                    adj[c1] |= (1ULL << c2);
                    adj[c2] |= (1ULL << c1);
                }
            }
        }
        int chi = dsatur_64(adj, K);
        if (chi < 1) chi = 1;
        double ec = (double)W_int - log2((double)chi);
        if (ec > best_ec) best_ec = ec;
    }
    out->e_cut_64b = best_ec;
}

/* -------------------------------------------------------------------------
 * String Table & Circuit Network (BLIF)
 * ------------------------------------------------------------------------- */
typedef struct {
    char **names;
    int count, cap;
    int *ht, ht_cap;
} StrTab;

static uint32_t str_hash(const char *s) {
    uint32_t h = 2166136261U;
    while (*s) {
        h ^= (uint8_t)*s++;
        h *= 16777619U;
    }
    return h;
}

static void stab_init(StrTab *t) {
    t->count = 0;
    t->cap = 4096;
    t->names = (char **)malloc((size_t)t->cap * sizeof(char *));
    t->ht_cap = 16384;
    t->ht = (int *)malloc((size_t)t->ht_cap * sizeof(int));
    memset(t->ht, -1, (size_t)t->ht_cap * sizeof(int));
}

static void stab_free(StrTab *t) {
    for (int i = 0; i < t->count; i++) free(t->names[i]);
    free(t->names);
    free(t->ht);
}

static void stab_rehash(StrTab *t, int nc) {
    free(t->ht);
    t->ht_cap = nc;
    t->ht = (int *)malloc((size_t)nc * sizeof(int));
    memset(t->ht, -1, (size_t)nc * sizeof(int));
    int mask = nc - 1;
    for (int i = 0; i < t->count; i++) {
        uint32_t h = str_hash(t->names[i]) & (uint32_t)mask;
        while (t->ht[h] != -1) h = (h + 1U) & (uint32_t)mask;
        t->ht[h] = i;
    }
}

static int stab_get(StrTab *t, const char *s) {
    if (t->count * 2 >= t->ht_cap) stab_rehash(t, t->ht_cap * 2);
    int mask = t->ht_cap - 1;
    uint32_t h = str_hash(s) & (uint32_t)mask;
    while (t->ht[h] != -1) {
        if (strcmp(t->names[t->ht[h]], s) == 0) return t->ht[h];
        h = (h + 1U) & (uint32_t)mask;
    }
    if (t->count >= t->cap) {
        t->cap *= 2;
        t->names = (char **)realloc(t->names, (size_t)t->cap * sizeof(char *));
    }
    int id = t->count++;
    t->names[id] = strdup(s);
    t->ht[h] = id;
    return id;
}

typedef struct {
    char model[256];
    StrTab stab;
    int cap;
    int *pis, n_pi, pi_cap;
    int *pos, n_po, po_cap;
    uint8_t *is_pi, *is_po, *has_lut;
    int *k, *ins;
    uint64_t *tt;
    int *fo, *fo_off, *fo_list;
    int *topo, n_topo, *topo_pos;
    uint64_t *sim_g;
} CNet;

static void cnet_ensure(CNet *n, int need) {
    if (need <= n->cap) return;
    int old = n->cap;
    int nc = old ? old : 4096;
    while (nc < need) nc *= 2;
    n->is_pi    = (uint8_t *)realloc(n->is_pi, (size_t)nc);
    n->is_po    = (uint8_t *)realloc(n->is_po, (size_t)nc);
    n->has_lut  = (uint8_t *)realloc(n->has_lut, (size_t)nc);
    n->k        = (int *)realloc(n->k, (size_t)nc * sizeof(int));
    n->ins      = (int *)realloc(n->ins, (size_t)nc * MAX_LUT_K * sizeof(int));
    n->tt       = (uint64_t *)realloc(n->tt, (size_t)nc * sizeof(uint64_t));
    n->fo       = (int *)realloc(n->fo, (size_t)nc * sizeof(int));
    n->topo     = (int *)realloc(n->topo, (size_t)nc * sizeof(int));
    n->topo_pos = (int *)realloc(n->topo_pos, (size_t)nc * sizeof(int));
    n->sim_g    = (uint64_t *)realloc(n->sim_g, (size_t)nc * sizeof(uint64_t));
    memset(n->is_pi + old, 0, (size_t)(nc - old));
    memset(n->is_po + old, 0, (size_t)(nc - old));
    memset(n->has_lut + old, 0, (size_t)(nc - old));
    memset(n->k + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->tt + old, 0, (size_t)(nc - old) * sizeof(uint64_t));
    memset(n->fo + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->topo_pos + old, -1, (size_t)(nc - old) * sizeof(int));
    memset(n->sim_g + old, 0, (size_t)(nc - old) * sizeof(uint64_t));
    n->cap = nc;
}

static void cnet_init(CNet *n) {
    memset(n, 0, sizeof(*n));
    strcpy(n->model, "top");
    stab_init(&n->stab);
    cnet_ensure(n, 4096);
    n->pi_cap = 1024;
    n->pis = (int *)malloc((size_t)n->pi_cap * sizeof(int));
    n->po_cap = 1024;
    n->pos = (int *)malloc((size_t)n->po_cap * sizeof(int));
}

static void cnet_free(CNet *n) {
    stab_free(&n->stab);
    free(n->pis);
    free(n->pos);
    free(n->is_pi);
    free(n->is_po);
    free(n->has_lut);
    free(n->k);
    free(n->ins);
    free(n->tt);
    free(n->fo);
    free(n->fo_off);
    free(n->fo_list);
    free(n->topo);
    free(n->topo_pos);
    free(n->sim_g);
}

static int cnet_wire(CNet *n, const char *s) {
    int id = stab_get(&n->stab, s);
    cnet_ensure(n, id + 2);
    return id;
}

static void cnet_add_pi(CNet *n, int w) {
    if (!n->is_pi[w]) {
        n->is_pi[w] = 1;
        if (n->n_pi >= n->pi_cap) {
            n->pi_cap *= 2;
            n->pis = (int *)realloc(n->pis, (size_t)n->pi_cap * sizeof(int));
        }
        n->pis[n->n_pi++] = w;
    }
}

static void cnet_add_po(CNet *n, int w) {
    if (!n->is_po[w]) {
        n->is_po[w] = 1;
        if (n->n_po >= n->po_cap) {
            n->po_cap *= 2;
            n->pos = (int *)realloc(n->pos, (size_t)n->po_cap * sizeof(int));
        }
        n->pos[n->n_po++] = w;
    }
}

static int cnet_read_blif(CNet *n, const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *raw = (char *)malloc((size_t)sz + 2);
    size_t nr = fread(raw, 1, (size_t)sz, fp);
    raw[nr] = '\0';
    fclose(fp);

    char *clean = (char *)malloc(nr + 2);
    size_t ci = 0;
    for (size_t i = 0; i < nr; i++) {
        if (raw[i] == '\\' && i + 1 < nr &&
            (raw[i + 1] == '\n' || (raw[i + 1] == '\r' && i + 2 < nr && raw[i + 2] == '\n'))) {
            if (raw[i + 1] == '\r') i += 2;
            else i += 1;
            clean[ci++] = ' ';
        } else {
            clean[ci++] = raw[i];
        }
    }
    clean[ci] = '\0';
    free(raw);

    int cur_out = -1, cur_k = 0, cur_inv = 0;
    char *p = clean;
    while (*p) {
        char *eol = strchr(p, '\n');
        if (eol) *eol = '\0';
        char *hash = strchr(p, '#');
        if (hash) *hash = '\0';
        char *s = p;
        while (*s && isspace((unsigned char)*s)) s++;
        if (!*s) {
            if (!eol) break;
            p = eol + 1;
            continue;
        }
        if (*s == '.' && cur_out >= 0 && cur_inv) {
            uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
            n->tt[cur_out] = (~n->tt[cur_out]) & mask;
            cur_inv = 0;
        }
        if (strncmp(s, ".model ", 7) == 0) {
            char *sp = NULL;
            char *t = strtok_r(s + 7, " \t\r", &sp);
            if (t) {
                strncpy(n->model, t, sizeof(n->model) - 1);
                n->model[sizeof(n->model) - 1] = '\0';
            }
            cur_out = -1;
        } else if (strncmp(s, ".inputs", 7) == 0 && (s[7] == ' ' || s[7] == '\t' || s[7] == '\0')) {
            char *sp = NULL;
            char *t = strtok_r(s + 7, " \t\r", &sp);
            while (t) {
                cnet_add_pi(n, cnet_wire(n, t));
                t = strtok_r(NULL, " \t\r", &sp);
            }
            cur_out = -1;
        } else if (strncmp(s, ".outputs", 8) == 0 && (s[8] == ' ' || s[8] == '\t' || s[8] == '\0')) {
            char *sp = NULL;
            char *t = strtok_r(s + 8, " \t\r", &sp);
            while (t) {
                cnet_add_po(n, cnet_wire(n, t));
                t = strtok_r(NULL, " \t\r", &sp);
            }
            cur_out = -1;
        } else if (strncmp(s, ".names", 6) == 0 && (s[6] == ' ' || s[6] == '\t')) {
            int toks[16], nt = 0;
            char *sp = NULL;
            char *tok = strtok_r(s + 6, " \t\r", &sp);
            while (tok && nt < 16) {
                toks[nt++] = cnet_wire(n, tok);
                tok = strtok_r(NULL, " \t\r", &sp);
            }
            if (nt >= 1 && nt - 1 <= MAX_LUT_K) {
                cur_out = toks[nt - 1];
                cur_k = nt - 1;
                cur_inv = 0;
                n->has_lut[cur_out] = 1;
                n->k[cur_out] = cur_k;
                n->tt[cur_out] = 0ULL;
                for (int j = 0; j < cur_k; j++) n->ins[cur_out * MAX_LUT_K + j] = toks[j];
            } else {
                cur_out = -1;
            }
        } else if (*s == '.') {
            cur_out = -1;
        } else if (cur_out >= 0) {
            char *sp = NULL;
            char *pat = strtok_r(s, " \t\r", &sp);
            char *val = strtok_r(NULL, " \t\r", &sp);
            if (cur_k == 0) {
                if (pat && pat[0] == '1') n->tt[cur_out] = 1ULL;
            } else if (pat && val && (val[0] == '1' || val[0] == '0')) {
                if (val[0] == '0') cur_inv = 1;
                int rows = 1 << cur_k;
                for (int m = 0; m < rows; m++) {
                    int ok = 1;
                    for (int j = 0; j < cur_k; j++) {
                        if (pat[j] == '1' && !((m >> j) & 1)) { ok = 0; break; }
                        if (pat[j] == '0' &&  ((m >> j) & 1)) { ok = 0; break; }
                    }
                    if (ok) n->tt[cur_out] |= (1ULL << m);
                }
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    if (cur_out >= 0 && cur_inv) {
        uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
        n->tt[cur_out] = (~n->tt[cur_out]) & mask;
    }
    free(clean);
    return 0;
}

/* Helper to trim whitespace in-place */
static char *trim_ws(char *s) {
    while (*s && isspace((unsigned char)*s)) s++;
    size_t len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) s[--len] = '\0';
    return s;
}

static int cnet_build_topo_and_sim(CNet *n, uint64_t seed) {
    int nw = n->stab.count;
    memset(n->fo, 0, (size_t)nw * sizeof(int));
    int *indeg = (int *)calloc((size_t)nw, sizeof(int));

    for (int u = 0; u < nw; u++) {
        if (!n->has_lut[u]) continue;
        int k = n->k[u];
        for (int j = 0; j < k; j++) {
            int f = n->ins[u * MAX_LUT_K + j];
            n->fo[f]++;
            if (n->has_lut[f]) indeg[u]++;
        }
    }

    free(n->fo_off);
    free(n->fo_list);
    n->fo_off = (int *)malloc((size_t)(nw + 1) * sizeof(int));
    int tot_e = 0;
    for (int u = 0; u < nw; u++) {
        n->fo_off[u] = tot_e;
        tot_e += n->fo[u];
    }
    n->fo_off[nw] = tot_e;
    n->fo_list = (int *)malloc((size_t)(tot_e > 0 ? tot_e : 1) * sizeof(int));
    int *cur = (int *)malloc((size_t)nw * sizeof(int));
    memcpy(cur, n->fo_off, (size_t)nw * sizeof(int));

    for (int u = 0; u < nw; u++) {
        if (!n->has_lut[u]) continue;
        int k = n->k[u];
        for (int j = 0; j < k; j++) {
            int f = n->ins[u * MAX_LUT_K + j];
            n->fo_list[cur[f]++] = u;
        }
    }
    free(cur);

    int *q = (int *)malloc((size_t)(nw > 0 ? nw : 1) * sizeof(int));
    int qh = 0, qt = 0;
    for (int u = 0; u < nw; u++) {
        n->topo_pos[u] = -1;
        if (n->has_lut[u] && indeg[u] == 0) q[qt++] = u;
    }
    n->n_topo = 0;
    while (qh < qt) {
        int u = q[qh++];
        n->topo_pos[u] = n->n_topo;
        n->topo[n->n_topo++] = u;
        for (int e = n->fo_off[u]; e < n->fo_off[u + 1]; e++) {
            int v = n->fo_list[e];
            if (n->has_lut[v] && --indeg[v] == 0) q[qt++] = v;
        }
    }
    free(q);
    free(indeg);

    /* 64-vector global forward simulation */
    uint64_t rng = seed ? seed : 20261226ULL;
    for (int i = 0; i < n->n_pi; i++) {
        n->sim_g[n->pis[i]] = splitmix64(&rng);
    }
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        uint64_t fvals[MAX_LUT_K];
        int k = n->k[u];
        for (int j = 0; j < k; j++) fvals[j] = n->sim_g[n->ins[u * MAX_LUT_K + j]];
        n->sim_g[u] = eval_lut_1w(k, fvals, n->tt[u]);
    }
    return n->n_topo;
}

/* -------------------------------------------------------------------------
 * O(N) Convex Window Extraction + Bounded-Hop ODC
 * ------------------------------------------------------------------------- */
typedef struct {
    int id;
    int M, I, O;
    int gates[MAX_WIN_M]; /* global wire IDs in topo order */
    int pis[MAX_WIN_I];   /* global wire IDs */
    int pos[MAX_WIN_O];   /* global wire IDs */
    double s_walsh_pg;
    double s_walsh_l1_exc;
    double e_cut_64b;
    double score_combined;
} ExtractedWin;

/* Open-addressing hash table for deduplicating canonical gate sets */
typedef struct {
    uint64_t *keys;
    int cap;
    int count;
} HashSet64;

static void hs_init(HashSet64 *h, int init_cap) {
    int c = 1024;
    while (c < init_cap) c <<= 1;
    h->cap = c;
    h->count = 0;
    h->keys = (uint64_t *)calloc((size_t)c, sizeof(uint64_t));
}

static void hs_free(HashSet64 *h) {
    free(h->keys);
}

static void hs_rehash(HashSet64 *h) {
    int old_cap = h->cap;
    uint64_t *old_keys = h->keys;
    h->cap = old_cap * 2;
    h->keys = (uint64_t *)calloc((size_t)h->cap, sizeof(uint64_t));
    uint64_t mask = (uint64_t)(h->cap - 1);
    for (int i = 0; i < old_cap; i++) {
        uint64_t k = old_keys[i];
        if (!k) continue;
        uint64_t idx = (k ^ (k >> 33)) & mask;
        while (h->keys[idx]) idx = (idx + 1ULL) & mask;
        h->keys[idx] = k;
    }
    free(old_keys);
}

static int hs_insert(HashSet64 *h, uint64_t key) {
    if (key == 0ULL) key = 1ULL;
    if (h->count * 2 >= h->cap) hs_rehash(h);
    uint64_t mask = (uint64_t)(h->cap - 1);
    uint64_t idx = (key ^ (key >> 33)) & mask;
    while (h->keys[idx]) {
        if (h->keys[idx] == key) return 0; /* already present */
        idx = (idx + 1ULL) & mask;
    }
    h->keys[idx] = key;
    h->count++;
    return 1;
}

static uint64_t hash_gate_set(const int *sorted_gates, int m) {
    uint64_t h = 14695981039346656037ULL;
    for (int i = 0; i < m; i++) {
        h ^= (uint64_t)(uint32_t)sorted_gates[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

static void sort_ints(int *a, int n) {
    for (int i = 1; i < n; i++) {
        int x = a[i], j = i - 1;
        while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; }
        a[j + 1] = x;
    }
}

static int check_convex_fast(const CNet *net, const int *W, int nW,
                             int *vis_stamp, int *cur_stamp, int *inW_stamp, int w_mark) {
    int max_t = -1;
    for (int i = 0; i < nW; i++) {
        int tp = net->topo_pos[W[i]];
        if (tp > max_t) max_t = tp;
    }
    int stamp = ++(*cur_stamp);
    int bq[256];
    int qh = 0, qt = 0;
    for (int i = 0; i < nW; i++) {
        int g = W[i];
        for (int e = net->fo_off[g]; e < net->fo_off[g + 1]; e++) {
            int fo = net->fo_list[e];
            if (inW_stamp[fo] != w_mark && net->has_lut[fo] &&
                net->topo_pos[fo] < max_t && vis_stamp[fo] != stamp) {
                vis_stamp[fo] = stamp;
                if (qt < 256) bq[qt++] = fo;
                else return 0; /* conservative O(1) guard */
            }
        }
    }
    while (qh < qt) {
        int u = bq[qh++];
        for (int e = net->fo_off[u]; e < net->fo_off[u + 1]; e++) {
            int fo = net->fo_list[e];
            if (inW_stamp[fo] == w_mark) return 0; /* non-convex path! */
            if (net->has_lut[fo] && net->topo_pos[fo] < max_t && vis_stamp[fo] != stamp) {
                vis_stamp[fo] = stamp;
                if (qt < 256) bq[qt++] = fo;
                else return 0;
            }
        }
    }
    return 1;
}

static int extract_windows(const CNet *net, int min_m, int max_m, int max_i, int max_o,
                           int max_windows, uint64_t seed, ExtractedWin **out_wins) {
    int nw = net->stab.count;
    int *real_gates = (int *)malloc((size_t)(net->n_topo > 0 ? net->n_topo : 1) * sizeof(int));
    int n_real = 0;
    for (int ti = 0; ti < net->n_topo; ti++) {
        int g = net->topo[ti];
        if (net->k[g] >= 2) real_gates[n_real++] = g;
    }
    if (n_real == 0) {
        free(real_gates);
        *out_wins = NULL;
        return 0;
    }

    int cap = (max_windows > 0 && max_windows < n_real) ? max_windows : n_real;
    if (cap < 64) cap = 64;
    ExtractedWin *wins = (ExtractedWin *)malloc((size_t)cap * sizeof(ExtractedWin));
    int n_wins = 0;

    HashSet64 seen;
    hs_init(&seen, cap * 2);

    int *vis_stamp = (int *)calloc((size_t)nw, sizeof(int));
    int *inW_stamp = (int *)calloc((size_t)nw, sizeof(int));
    int *pi_stamp  = (int *)calloc((size_t)nw, sizeof(int));
    int *nbr_stamp = (int *)calloc((size_t)nw, sizeof(int));
    int cur_vis = 1, cur_inW = 1, cur_pi = 1, cur_nbr = 1;

    uint64_t rng = seed ? seed : 20261226ULL;
    int span_m = max_m - min_m + 1;
    if (span_m < 1) span_m = 1;

    /* Stride over real_gates if max_windows limits extraction */
    int n_seeds = n_real;
    double stride = 1.0;
    if (max_windows > 0 && max_windows < n_real) {
        n_seeds = max_windows * 2;
        if (n_seeds > n_real) n_seeds = n_real;
        stride = (double)n_real / (double)n_seeds;
    }

    for (int si = 0; si < n_seeds; si++) {
        if (max_windows > 0 && n_wins >= max_windows) break;
        int idx = (int)((double)si * stride);
        if (idx >= n_real) idx = n_real - 1;
        int sd = real_gates[idx];

        int target_m = min_m + (si % span_m);
        if (target_m > MAX_WIN_M) target_m = MAX_WIN_M;
        int bwd_only = ((si & 1) == 0);

        int W[MAX_WIN_M];
        int nW = 1;
        W[0] = sd;
        int w_mark = ++cur_inW;
        inW_stamp[sd] = w_mark;

        for (int step = 1; step < target_m; step++) {
            int p_mark = ++cur_pi;
            int nb_mark = ++cur_nbr;
            int nbrs[128];
            int n_nbr = 0;

            for (int i = 0; i < nW; i++) {
                int g = W[i];
                int kg = net->k[g];
                for (int j = 0; j < kg; j++) {
                    int u = net->ins[g * MAX_LUT_K + j];
                    if (inW_stamp[u] != w_mark) {
                        pi_stamp[u] = p_mark;
                        if (net->has_lut[u] && net->k[u] >= 2 && nbr_stamp[u] != nb_mark) {
                            nbr_stamp[u] = nb_mark;
                            if (n_nbr < 128) nbrs[n_nbr++] = u;
                        }
                    }
                }
                if (!bwd_only) {
                    int lim = net->fo_off[g + 1] - net->fo_off[g];
                    if (lim > 16) lim = 16; /* keep O(1) on high-fanout nets */
                    for (int e = 0; e < lim; e++) {
                        int fo = net->fo_list[net->fo_off[g] + e];
                        if (net->has_lut[fo] && net->k[fo] >= 2 &&
                            inW_stamp[fo] != w_mark && nbr_stamp[fo] != nb_mark) {
                            nbr_stamp[fo] = nb_mark;
                            if (n_nbr < 128) nbrs[n_nbr++] = fo;
                        }
                    }
                }
            }
            if (n_nbr == 0) break;

            /* Count current distinct PIs of W */
            int cur_n_pi = 0;
            for (int i = 0; i < nW; i++) {
                int g = W[i];
                int kg = net->k[g];
                for (int j = 0; j < kg; j++) {
                    int u = net->ins[g * MAX_LUT_K + j];
                    if (inW_stamp[u] != w_mark && pi_stamp[u] == p_mark) {
                        pi_stamp[u] = p_mark + 1;
                        cur_n_pi++;
                    }
                }
            }
            cur_pi++;
            p_mark = cur_pi;

            /* Score candidates (strictly respecting max_i during growth) */
            double sc[128];
            int ord[128];
            int n_elig = 0;
            for (int i = 0; i < n_nbr; i++) {
                int v = nbrs[i];
                int new_p = 0, in_l = 0;
                int kv = net->k[v];
                for (int j = 0; j < kv; j++) {
                    int u = net->ins[v * MAX_LUT_K + j];
                    if (inW_stamp[u] == w_mark) in_l++;
                    else if (pi_stamp[u] != p_mark) new_p++;
                }
                int abs_p = (pi_stamp[v] == p_mark) ? 1 : 0;
                if (cur_n_pi + new_p - abs_p > max_i) continue;
                int ext_f = 0;
                int lim_f = net->fo_off[v + 1] - net->fo_off[v];
                int scan_f = (lim_f > 32) ? 32 : lim_f;
                for (int e = 0; e < scan_f; e++) {
                    int fo = net->fo_list[net->fo_off[v] + e];
                    if (inW_stamp[fo] == w_mark) in_l++;
                    else ext_f++;
                }
                if (lim_f > 32) ext_f += (lim_f - 32);
                int ext_pen = bwd_only ? (ext_f * 8) : (ext_f > 4 ? 4 : ext_f);
                double jitter = (double)(splitmix64(&rng) & 0xFFFFU) * (0.5 / 65536.0);
                sc[n_elig] = (double)((new_p - abs_p) * 3 + ext_pen - in_l * 2) + jitter;
                ord[n_elig] = v;
                n_elig++;
            }
            if (n_elig == 0) break;

            /* Partial selection sort for top 6 eligible candidates */
            int try_k = (n_elig < 6) ? n_elig : 6;
            int added = 0;
            for (int t = 0; t < try_k; t++) {
                int best = t;
                for (int j = t + 1; j < n_elig; j++) {
                    if (sc[j] < sc[best]) best = j;
                }
                double tmp_s = sc[t]; sc[t] = sc[best]; sc[best] = tmp_s;
                int tmp_v = ord[t]; ord[t] = ord[best]; ord[best] = tmp_v;
                int v = ord[t];
                W[nW] = v;
                inW_stamp[v] = w_mark;
                if (check_convex_fast(net, W, nW + 1, vis_stamp, &cur_vis, inW_stamp, w_mark)) {
                    nW++;
                    added = 1;
                    break;
                }
                inW_stamp[v] = 0;
            }
            if (!added) break;
        }

        if (nW < min_m || nW > max_m) continue;

        /* Sort W by topo_pos, and deduplicate by sorted wire IDs */
        int sorted_id[MAX_WIN_M];
        memcpy(sorted_id, W, (size_t)nW * sizeof(int));
        sort_ints(sorted_id, nW);
        uint64_t hkey = hash_gate_set(sorted_id, nW);
        if (!hs_insert(&seen, hkey)) continue;

        /* Sort W in topological order */
        for (int i = 1; i < nW; i++) {
            int x = W[i], j = i - 1;
            while (j >= 0 && net->topo_pos[W[j]] > net->topo_pos[x]) {
                W[j + 1] = W[j];
                j--;
            }
            W[j + 1] = x;
        }

        /* Collect window PIs and POs */
        int p_mark = ++cur_pi;
        int w_pis[MAX_WIN_I];
        int n_pi = 0;
        int pi_overflow = 0;
        for (int i = 0; i < nW; i++) {
            int g = W[i];
            int kg = net->k[g];
            for (int j = 0; j < kg; j++) {
                int u = net->ins[g * MAX_LUT_K + j];
                if (inW_stamp[u] != w_mark && pi_stamp[u] != p_mark) {
                    pi_stamp[u] = p_mark;
                    if (n_pi < max_i && n_pi < MAX_WIN_I) w_pis[n_pi++] = u;
                    else { pi_overflow = 1; break; }
                }
            }
            if (pi_overflow) break;
        }
        if (pi_overflow || n_pi < 2 || n_pi > max_i) continue;

        int w_pos[MAX_WIN_O];
        int n_po = 0;
        int po_overflow = 0;
        for (int i = 0; i < nW; i++) {
            int g = W[i];
            int is_ext = net->is_po[g] ? 1 : 0;
            if (!is_ext) {
                for (int e = net->fo_off[g]; e < net->fo_off[g + 1]; e++) {
                    if (inW_stamp[net->fo_list[e]] != w_mark) { is_ext = 1; break; }
                }
            }
            if (is_ext) {
                if (n_po < max_o && n_po < MAX_WIN_O) w_pos[n_po++] = g;
                else { po_overflow = 1; break; }
            }
        }
        if (po_overflow || n_po < 1 || n_po > max_o) continue;

        if (n_wins >= cap) {
            cap *= 2;
            wins = (ExtractedWin *)realloc(wins, (size_t)cap * sizeof(ExtractedWin));
        }
        ExtractedWin *ew = &wins[n_wins];
        ew->id = n_wins;
        ew->M = nW;
        ew->I = n_pi;
        ew->O = n_po;
        memcpy(ew->gates, W, (size_t)nW * sizeof(int));
        memcpy(ew->pis, w_pis, (size_t)n_pi * sizeof(int));
        memcpy(ew->pos, w_pos, (size_t)n_po * sizeof(int));
        ew->s_walsh_pg = 0.0;
        ew->s_walsh_l1_exc = 0.0;
        ew->e_cut_64b = 0.0;
        ew->score_combined = 0.0;
        n_wins++;
    }

    hs_free(&seen);
    free(vis_stamp);
    free(inW_stamp);
    free(pi_stamp);
    free(nbr_stamp);
    free(real_gates);
    *out_wins = wins;
    return n_wins;
}

/* Sound bounded-hop TFO ODC propagation (O(1) per PO, zero memset per call) */
static uint64_t compute_bounded_odc(const CNet *net, int node, int odc_hops,
                                    int *vis_stamp, int *cur_stamp,
                                    uint64_t *mod_val, int *mod_stamp, int *cur_mod) {
    if (odc_hops <= 0 || net->is_po[node]) return ~0ULL;

    int vstamp = ++(*cur_stamp);
    int mstamp = ++(*cur_mod);
    int cone[128];
    int hop_d[128];
    int qh = 0, qt = 0;

    /* Collect bounded TFO cone up to odc_hops (max 64 gates) */
    for (int e = net->fo_off[node]; e < net->fo_off[node + 1]; e++) {
        int fo = net->fo_list[e];
        if (net->has_lut[fo] && vis_stamp[fo] != vstamp) {
            if (qt >= 64) return ~0ULL; /* high-fanout frontier -> conservatively all observable */
            vis_stamp[fo] = vstamp;
            cone[qt] = fo;
            hop_d[qt] = 1;
            qt++;
        }
    }
    int overflow = 0;
    while (qh < qt) {
        int u = cone[qh];
        int d = hop_d[qh];
        qh++;
        if (d >= odc_hops) continue;
        for (int e = net->fo_off[u]; e < net->fo_off[u + 1]; e++) {
            int fo = net->fo_list[e];
            if (net->has_lut[fo] && vis_stamp[fo] != vstamp) {
                if (qt >= 64) { overflow = 1; break; }
                vis_stamp[fo] = vstamp;
                cone[qt] = fo;
                hop_d[qt] = d + 1;
                qt++;
            }
        }
        if (overflow) break;
    }

    /* Sort cone by topo_pos (insertion sort on <= 64 elements) */
    for (int i = 1; i < qt; i++) {
        int u = cone[i], j = i - 1;
        while (j >= 0 && net->topo_pos[cone[j]] > net->topo_pos[u]) {
            cone[j + 1] = cone[j];
            j--;
        }
        cone[j + 1] = u;
    }

    mod_stamp[node] = mstamp;
    mod_val[node] = ~net->sim_g[node];
    uint64_t diff = 0ULL;

    for (int i = 0; i < qt; i++) {
        int u = cone[i];
        uint64_t fvals[MAX_LUT_K];
        int ku = net->k[u];
        int any_mod = 0;
        for (int j = 0; j < ku; j++) {
            int f = net->ins[u * MAX_LUT_K + j];
            if (mod_stamp[f] == mstamp) {
                fvals[j] = mod_val[f];
                any_mod = 1;
            } else {
                fvals[j] = net->sim_g[f];
            }
        }
        if (!any_mod) continue;
        uint64_t nv = eval_lut_1w(ku, fvals, net->tt[u]);
        uint64_t d_bits = nv ^ net->sim_g[u];
        if (d_bits != 0ULL) {
            mod_stamp[u] = mstamp;
            mod_val[u] = nv;
            if (net->is_po[u]) {
                diff |= d_bits;
            } else {
                /* If any fanout of u lies outside the bounded cone, mark d_bits observable */
                for (int e = net->fo_off[u]; e < net->fo_off[u + 1]; e++) {
                    int fo = net->fo_list[e];
                    if (vis_stamp[fo] != vstamp) {
                        diff |= d_bits;
                        break;
                    }
                }
            }
            if (diff == ~0ULL) break;
        }
    }
    return diff;
}

/* -------------------------------------------------------------------------
 * Multi-Threaded Scoring Worker
 * ------------------------------------------------------------------------- */
typedef struct {
    const CNet *net;
    ExtractedWin *wins;
    int start_idx;
    int end_idx;
    int odc_hops;
} WorkerArgs;

static void *score_worker(void *arg) {
    WorkerArgs *wa = (WorkerArgs *)arg;
    const CNet *net = wa->net;
    int nw = net->stab.count;

    int *vis_stamp = (int *)calloc((size_t)nw, sizeof(int));
    int *mod_stamp = (int *)calloc((size_t)nw, sizeof(int));
    uint64_t *mod_val = (uint64_t *)calloc((size_t)nw, sizeof(uint64_t));
    int cur_vis = 1, cur_mod = 1;

    for (int wi = wa->start_idx; wi < wa->end_idx; wi++) {
        ExtractedWin *ew = &wa->wins[wi];
        LocalWin lw;
        lw.I = ew->I;
        lw.O = ew->O;
        lw.M = ew->M;

        for (int i = 0; i < ew->I; i++) {
            lw.care_pi[i] = net->sim_g[ew->pis[i]];
        }
        for (int g = 0; g < ew->M; g++) {
            int gw = ew->gates[g];
            int kg = net->k[gw];
            lw.gates[g].k = kg;
            lw.gates[g].tt = net->tt[gw];
            for (int j = 0; j < kg; j++) {
                int f = net->ins[gw * MAX_LUT_K + j];
                int lid = -1;
                for (int i = 0; i < ew->I; i++) {
                    if (ew->pis[i] == f) { lid = i; break; }
                }
                if (lid < 0) {
                    for (int p = 0; p < g; p++) {
                        if (ew->gates[p] == f) { lid = ew->I + p; break; }
                    }
                }
                lw.gates[g].fi[j] = (lid >= 0) ? lid : 0;
            }
        }
        for (int j = 0; j < ew->O; j++) {
            int pw = ew->pos[j];
            int lid = ew->I;
            for (int g = 0; g < ew->M; g++) {
                if (ew->gates[g] == pw) { lid = ew->I + g; break; }
            }
            lw.po_wire[j] = lid;
            lw.care_odc_po[j] = (ew->O == 1 && wa->odc_hops > 0)
                ? compute_bounded_odc(net, pw, wa->odc_hops, vis_stamp, &cur_vis, mod_val, mod_stamp, &cur_mod)
                : ~0ULL;
        }

        WinScores sc;
        score_local_window(&lw, &sc);
        ew->s_walsh_pg = sc.s_walsh_pg;
        ew->s_walsh_l1_exc = sc.s_walsh_l1_exc;
        ew->e_cut_64b = sc.e_cut_64b;
    }

    free(vis_stamp);
    free(mod_stamp);
    free(mod_val);
    return NULL;
}

/* -------------------------------------------------------------------------
 * Z-Score Combination & Ranking
 * ------------------------------------------------------------------------- */
static void compute_z_combined(ExtractedWin *wins, int n, double w_pg, double w_l1, double w_ec) {
    if (n <= 0) return;
    if (n == 1) {
        wins[0].score_combined = w_pg * wins[0].s_walsh_pg +
                                 w_l1 * wins[0].s_walsh_l1_exc +
                                 w_ec * wins[0].e_cut_64b;
        return;
    }
    double m_pg = 0.0, m_l1 = 0.0, m_ec = 0.0;
    for (int i = 0; i < n; i++) {
        m_pg += wins[i].s_walsh_pg;
        m_l1 += wins[i].s_walsh_l1_exc;
        m_ec += wins[i].e_cut_64b;
    }
    m_pg /= (double)n;
    m_l1 /= (double)n;
    m_ec /= (double)n;

    double v_pg = 0.0, v_l1 = 0.0, v_ec = 0.0;
    for (int i = 0; i < n; i++) {
        double d1 = wins[i].s_walsh_pg - m_pg;
        double d2 = wins[i].s_walsh_l1_exc - m_l1;
        double d3 = wins[i].e_cut_64b - m_ec;
        v_pg += d1 * d1;
        v_l1 += d2 * d2;
        v_ec += d3 * d3;
    }
    double s_pg = sqrt(v_pg / (double)n);
    double s_l1 = sqrt(v_l1 / (double)n);
    double s_ec = sqrt(v_ec / (double)n);

    double eff_w = 0.0;
    if (s_pg > 1e-9) eff_w += w_pg;
    if (s_l1 > 1e-9) eff_w += w_l1;
    if (s_ec > 1e-9) eff_w += w_ec;
    if (eff_w < 1e-9) eff_w = 1.0;

    for (int i = 0; i < n; i++) {
        double z = 0.0;
        if (s_pg > 1e-9) z += w_pg * (wins[i].s_walsh_pg - m_pg) / s_pg;
        if (s_l1 > 1e-9) z += w_l1 * (wins[i].s_walsh_l1_exc - m_l1) / s_l1;
        if (s_ec > 1e-9) z += w_ec * (wins[i].e_cut_64b - m_ec) / s_ec;
        wins[i].score_combined = z / eff_w;
    }
}

static int cmp_win_desc(const void *a, const void *b) {
    const ExtractedWin *wa = (const ExtractedWin *)a;
    const ExtractedWin *wb = (const ExtractedWin *)b;
    if (wb->score_combined > wa->score_combined) return 1;
    if (wb->score_combined < wa->score_combined) return -1;
    if (wb->s_walsh_pg > wa->s_walsh_pg) return 1;
    if (wb->s_walsh_pg < wa->s_walsh_pg) return -1;
    if (wb->e_cut_64b > wa->e_cut_64b) return 1;
    if (wb->e_cut_64b < wa->e_cut_64b) return -1;
    return (wa->id < wb->id) ? -1 : ((wa->id > wb->id) ? 1 : 0);
}

static void write_json_str(FILE *fp, const char *s) {
    fputc('"', fp);
    for (; *s; s++) {
        if (*s == '"' || *s == '\\') fputc('\\', fp);
        fputc(*s, fp);
    }
    fputc('"', fp);
}

static void emit_circuit_results(FILE *fp, const CNet *net, const ExtractedWin *wins,
                                 int n_emit, int is_json) {
    if (!is_json) {
        fprintf(fp, "window_id\tscore_combined\tS_walsh_pg\tS_walsh_l1_exc\tE_cut_64b\tgates\tpis\tpos\n");
        for (int i = 0; i < n_emit; i++) {
            const ExtractedWin *w = &wins[i];
            fprintf(fp, "w%06d\t%.6f\t%.6f\t%.6f\t%.6f\t",
                    w->id, w->score_combined, w->s_walsh_pg, w->s_walsh_l1_exc, w->e_cut_64b);
            for (int g = 0; g < w->M; g++) {
                if (g) fputc(',', fp);
                fputs(net->stab.names[w->gates[g]], fp);
            }
            fputc('\t', fp);
            for (int p = 0; p < w->I; p++) {
                if (p) fputc(',', fp);
                fputs(net->stab.names[w->pis[p]], fp);
            }
            fputc('\t', fp);
            for (int o = 0; o < w->O; o++) {
                if (o) fputc(',', fp);
                fputs(net->stab.names[w->pos[o]], fp);
            }
            fputc('\n', fp);
        }
    } else {
        fprintf(fp, "[\n");
        for (int i = 0; i < n_emit; i++) {
            const ExtractedWin *w = &wins[i];
            fprintf(fp, "  {\"window_id\": \"w%06d\", \"score_combined\": %.6f, "
                        "\"S_walsh_pg\": %.6f, \"S_walsh_l1_exc\": %.6f, \"E_cut_64b\": %.6f, \"gates\": [",
                    w->id, w->score_combined, w->s_walsh_pg, w->s_walsh_l1_exc, w->e_cut_64b);
            for (int g = 0; g < w->M; g++) {
                if (g) fputs(", ", fp);
                write_json_str(fp, net->stab.names[w->gates[g]]);
            }
            fputs("], \"pis\": [", fp);
            for (int p = 0; p < w->I; p++) {
                if (p) fputs(", ", fp);
                write_json_str(fp, net->stab.names[w->pis[p]]);
            }
            fputs("], \"pos\": [", fp);
            for (int o = 0; o < w->O; o++) {
                if (o) fputs(", ", fp);
                write_json_str(fp, net->stab.names[w->pos[o]]);
            }
            fprintf(fp, "]}%s\n", (i + 1 < n_emit) ? "," : "");
        }
        fprintf(fp, "]\n");
    }
}

/* -------------------------------------------------------------------------
 * Batch Window-Scoring Mode (`--score-windows <file>`)
 * Format:
 *   WIN <id_str> <I> <O> <M>
 *   G <k> <fi_0> ... <fi_{k-1}> <tt_hex>
 *   PO <po_0> ... <po_{O-1}>
 *   CARE64 <pi_hex_0> ... <pi_hex_{I-1}> <odc_hex_0> ... <odc_hex_{O-1}>
 * ------------------------------------------------------------------------- */
typedef struct {
    char id[64];
    LocalWin lw;
    WinScores sc;
    double score_combined;
} BatchWin;

static int run_batch_window_mode(const char *in_path, FILE *out_fp, int is_json,
                                 double w_pg, double w_l1, double w_ec, uint64_t seed) {
    FILE *fp = fopen(in_path, "r");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open %s\n", in_path);
        return 1;
    }
    int cap = 256, n = 0;
    BatchWin *arr = (BatchWin *)malloc((size_t)cap * sizeof(BatchWin));
    char line[4096];
    int cur = -1, g_idx = 0;
    uint64_t rng = seed ? seed : 20261226ULL;

    while (fgets(line, sizeof(line), fp)) {
        char *s = trim_ws(line);
        if (!*s || *s == '#') continue;
        if (strncmp(s, "WIN ", 4) == 0) {
            if (n >= cap) {
                cap *= 2;
                arr = (BatchWin *)realloc(arr, (size_t)cap * sizeof(BatchWin));
            }
            cur = n++;
            memset(&arr[cur], 0, sizeof(BatchWin));
            int I = 0, O = 0, M = 0;
            if (sscanf(s + 4, "%63s %d %d %d", arr[cur].id, &I, &O, &M) != 4 ||
                I <= 0 || I > MAX_WIN_I || O <= 0 || O > MAX_WIN_O || M <= 0 || M > MAX_WIN_M) {
                fprintf(stderr, "ERROR: invalid WIN header: %s\n", s);
                fclose(fp);
                free(arr);
                return 1;
            }
            arr[cur].lw.I = I;
            arr[cur].lw.O = O;
            arr[cur].lw.M = M;
            for (int i = 0; i < I; i++) arr[cur].lw.care_pi[i] = splitmix64(&rng);
            for (int j = 0; j < O; j++) arr[cur].lw.care_odc_po[j] = ~0ULL;
            g_idx = 0;
        } else if (cur >= 0 && strncmp(s, "G ", 2) == 0) {
            char *sp = NULL;
            char *tok = strtok_r(s + 2, " \t", &sp);
            if (!tok || g_idx >= arr[cur].lw.M) continue;
            int k = atoi(tok);
            if (k < 0 || k > MAX_LUT_K) continue;
            arr[cur].lw.gates[g_idx].k = k;
            for (int j = 0; j < k; j++) {
                tok = strtok_r(NULL, " \t", &sp);
                arr[cur].lw.gates[g_idx].fi[j] = tok ? atoi(tok) : 0;
            }
            tok = strtok_r(NULL, " \t", &sp);
            arr[cur].lw.gates[g_idx].tt = tok ? strtoull(tok, NULL, 16) : 0ULL;
            g_idx++;
        } else if (cur >= 0 && strncmp(s, "PO ", 3) == 0) {
            char *sp = NULL;
            char *tok = strtok_r(s + 3, " \t", &sp);
            for (int j = 0; j < arr[cur].lw.O && tok; j++) {
                arr[cur].lw.po_wire[j] = atoi(tok);
                tok = strtok_r(NULL, " \t", &sp);
            }
        } else if (cur >= 0 && strncmp(s, "CARE64 ", 7) == 0) {
            char *sp = NULL;
            char *tok = strtok_r(s + 7, " \t", &sp);
            for (int i = 0; i < arr[cur].lw.I && tok; i++) {
                arr[cur].lw.care_pi[i] = strtoull(tok, NULL, 16);
                tok = strtok_r(NULL, " \t", &sp);
            }
            for (int j = 0; j < arr[cur].lw.O && tok; j++) {
                arr[cur].lw.care_odc_po[j] = strtoull(tok, NULL, 16);
                tok = strtok_r(NULL, " \t", &sp);
            }
        }
    }
    fclose(fp);

    double t0 = now_sec();
    for (int i = 0; i < n; i++) {
        score_local_window(&arr[i].lw, &arr[i].sc);
    }
    double dt = now_sec() - t0;

    /* Z-score combine */
    if (n > 0) {
        double m_pg = 0.0, m_l1 = 0.0, m_ec = 0.0;
        for (int i = 0; i < n; i++) {
            m_pg += arr[i].sc.s_walsh_pg;
            m_l1 += arr[i].sc.s_walsh_l1_exc;
            m_ec += arr[i].sc.e_cut_64b;
        }
        m_pg /= (double)n; m_l1 /= (double)n; m_ec /= (double)n;
        double v_pg = 0.0, v_l1 = 0.0, v_ec = 0.0;
        for (int i = 0; i < n; i++) {
            double d1 = arr[i].sc.s_walsh_pg - m_pg;
            double d2 = arr[i].sc.s_walsh_l1_exc - m_l1;
            double d3 = arr[i].sc.e_cut_64b - m_ec;
            v_pg += d1 * d1; v_l1 += d2 * d2; v_ec += d3 * d3;
        }
        double s_pg = sqrt(v_pg / (double)n);
        double s_l1 = sqrt(v_l1 / (double)n);
        double s_ec = sqrt(v_ec / (double)n);
        double eff_w = (s_pg > 1e-9 ? w_pg : 0.0) + (s_l1 > 1e-9 ? w_l1 : 0.0) + (s_ec > 1e-9 ? w_ec : 0.0);
        if (eff_w < 1e-9) eff_w = 1.0;
        for (int i = 0; i < n; i++) {
            double z = 0.0;
            if (s_pg > 1e-9) z += w_pg * (arr[i].sc.s_walsh_pg - m_pg) / s_pg;
            if (s_l1 > 1e-9) z += w_l1 * (arr[i].sc.s_walsh_l1_exc - m_l1) / s_l1;
            if (s_ec > 1e-9) z += w_ec * (arr[i].sc.e_cut_64b - m_ec) / s_ec;
            arr[i].score_combined = z / eff_w;
        }
    }

    if (!is_json) {
        fprintf(out_fp, "window_id\tscore_combined\tS_walsh_pg\tS_walsh_l1_exc\tE_cut_64b\tgates\tpis\tpos\n");
        for (int i = 0; i < n; i++) {
            fprintf(out_fp, "%s\t%.6f\t%.6f\t%.6f\t%.6f\t%d\t%d\t%d\n",
                    arr[i].id, arr[i].score_combined, arr[i].sc.s_walsh_pg,
                    arr[i].sc.s_walsh_l1_exc, arr[i].sc.e_cut_64b,
                    arr[i].lw.M, arr[i].lw.I, arr[i].lw.O);
        }
    } else {
        fprintf(out_fp, "[\n");
        for (int i = 0; i < n; i++) {
            fprintf(out_fp, "  {\"window_id\": \"%s\", \"score_combined\": %.6f, "
                            "\"S_walsh_pg\": %.6f, \"S_walsh_l1_exc\": %.6f, \"E_cut_64b\": %.6f, "
                            "\"gates\": %d, \"pis\": %d, \"pos\": %d}%s\n",
                    arr[i].id, arr[i].score_combined, arr[i].sc.s_walsh_pg,
                    arr[i].sc.s_walsh_l1_exc, arr[i].sc.e_cut_64b,
                    arr[i].lw.M, arr[i].lw.I, arr[i].lw.O,
                    (i + 1 < n) ? "," : "");
        }
        fprintf(out_fp, "]\n");
    }

    double us_per_win = (n > 0) ? (dt * 1e6 / (double)n) : 0.0;
    fprintf(stderr, "[tension_heatmap_c11] mode=score-windows n=%d score_ms=%.3f us_per_win=%.2f\n",
            n, dt * 1e3, us_per_win);
    free(arr);
    return 0;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s [--in <file.blif> | --score-windows <file>] [options]\n"
        "Options:\n"
        "  --out <path>          Output file (default: stdout)\n"
        "  --format tsv|json     Output format (default: tsv)\n"
        "  --top-k <K>           Emit top-K hottest windows (default: 200; 0=all)\n"
        "  --min-m <M>           Min gates per window (default: 3)\n"
        "  --max-m <M>           Max gates per window (default: 8)\n"
        "  --max-i <I>           Max PIs per window (default: 10)\n"
        "  --max-o <O>           Max POs per window (default: 6)\n"
        "  --max-windows <N>     Max windows to extract (default: 0=all)\n"
        "  --odc-hops <H>        Bounded TFO ODC hops (default: 4; 0=none)\n"
        "  --threads <T>         Worker threads (default: 1, max: 16)\n"
        "  --seed <S>            64-bit RNG seed (default: 20261226)\n"
        "  --weights pg,l1,ec    Z-blend weights (default: 0.35,0.25,0.40)\n",
        prog);
}

int main(int argc, char **argv) {
    init_pi_tt();

    const char *in_path = NULL;
    const char *win_path = NULL;
    const char *out_path = NULL;
    int is_json = 0;
    int top_k = 200;
    int min_m = 3, max_m = 8, max_i = 10, max_o = 6;
    int max_windows = 0;
    int odc_hops = 4;
    int threads = 1;
    uint64_t seed = 20261226ULL;
    double w_pg = 0.35, w_l1 = 0.25, w_ec = 0.40;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--score-windows") == 0 && i + 1 < argc) win_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--format") == 0 && i + 1 < argc) {
            const char *f = argv[++i];
            if (strcmp(f, "json") == 0) is_json = 1;
            else if (strcmp(f, "tsv") == 0) is_json = 0;
            else { fprintf(stderr, "Unknown --format %s\n", f); return 1; }
        } else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--min-m") == 0 && i + 1 < argc) min_m = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-m") == 0 && i + 1 < argc) max_m = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-i") == 0 && i + 1 < argc) max_i = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-o") == 0 && i + 1 < argc) max_o = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-windows") == 0 && i + 1 < argc) max_windows = atoi(argv[++i]);
        else if (strcmp(argv[i], "--odc-hops") == 0 && i + 1 < argc) odc_hops = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) seed = strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--weights") == 0 && i + 1 < argc) {
            if (sscanf(argv[++i], "%lf,%lf,%lf", &w_pg, &w_l1, &w_ec) != 3) {
                fprintf(stderr, "Invalid --weights (expected pg,l1,ec)\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!in_path && !win_path) {
        print_usage(argv[0]);
        return 1;
    }

    if (min_m < 2) min_m = 2;
    if (max_m > MAX_WIN_M) max_m = MAX_WIN_M;
    if (max_m < min_m) max_m = min_m;
    if (max_i > MAX_WIN_I) max_i = MAX_WIN_I;
    if (max_o > MAX_WIN_O) max_o = MAX_WIN_O;
    if (threads < 1) threads = 1;
    if (threads > 16) threads = 16;

    FILE *out_fp = stdout;
    if (out_path) {
        out_fp = fopen(out_path, "w");
        if (!out_fp) {
            fprintf(stderr, "ERROR: cannot open output %s\n", out_path);
            return 1;
        }
    }

    if (win_path) {
        int rc = run_batch_window_mode(win_path, out_fp, is_json, w_pg, w_l1, w_ec, seed);
        if (out_path) fclose(out_fp);
        return rc;
    }

    double t_start = now_sec();
    CNet net;
    cnet_init(&net);

    int rrc = cnet_read_blif(&net, in_path);
    if (rrc != 0) {
        fprintf(stderr, "ERROR: failed to read %s\n", in_path);
        cnet_free(&net);
        if (out_path) fclose(out_fp);
        return 1;
    }
    cnet_build_topo_and_sim(&net, seed);
    double t_parse = now_sec();

    ExtractedWin *wins = NULL;
    int n_wins = extract_windows(&net, min_m, max_m, max_i, max_o, max_windows, seed, &wins);
    double t_extract = now_sec();

    if (n_wins > 0) {
        int nt = (threads > n_wins) ? n_wins : threads;
        if (nt <= 1) {
            WorkerArgs wa = { &net, wins, 0, n_wins, odc_hops };
            score_worker(&wa);
        } else {
            pthread_t th[16];
            WorkerArgs wa[16];
            int chunk = (n_wins + nt - 1) / nt;
            int launched = 0;
            for (int t = 0; t < nt; t++) {
                int s0 = t * chunk;
                if (s0 >= n_wins) break;
                int s1 = s0 + chunk;
                if (s1 > n_wins) s1 = n_wins;
                wa[t].net = &net;
                wa[t].wins = wins;
                wa[t].start_idx = s0;
                wa[t].end_idx = s1;
                wa[t].odc_hops = odc_hops;
                pthread_create(&th[t], NULL, score_worker, &wa[t]);
                launched++;
            }
            for (int t = 0; t < launched; t++) pthread_join(th[t], NULL);
        }
        compute_z_combined(wins, n_wins, w_pg, w_l1, w_ec);
        qsort(wins, (size_t)n_wins, sizeof(ExtractedWin), cmp_win_desc);
    }
    double t_score = now_sec();

    int n_emit = (top_k > 0 && top_k < n_wins) ? top_k : n_wins;
    emit_circuit_results(out_fp, &net, wins, n_emit, is_json);

    double total_ms = (t_score - t_start) * 1e3;
    double score_ms = (t_score - t_extract) * 1e3;
    double us_per_win_score = (n_wins > 0) ? ((t_score - t_extract) * 1e6 / (double)n_wins) : 0.0;
    double us_per_win_total = (n_wins > 0) ? ((t_score - t_parse) * 1e6 / (double)n_wins) : 0.0;
    fprintf(stderr,
            "[tension_heatmap_c11] in=%s luts=%d windows=%d emitted=%d threads=%d "
            "parse_ms=%.2f extract_ms=%.2f score_ms=%.2f total_ms=%.2f "
            "us_per_win_score=%.2f us_per_win_e2e=%.2f\n",
            in_path, net.n_topo, n_wins, n_emit, threads,
            (t_parse - t_start) * 1e3, (t_extract - t_parse) * 1e3, score_ms, total_ms,
            us_per_win_score, us_per_win_total);

    free(wins);
    cnet_free(&net);
    if (out_path) fclose(out_fp);
    return 0;
}
