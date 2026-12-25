/*
 * move31_is_acd_sdc_odc_c11.c — Move 31: Exact Incompletely-Specified Non-Disjoint ACD
 *                                        with 2-Hop Local SDC+ODC & Multi-Hop Free Catalysts
 * ==========================================================================================
 * Unifies and strictly generalizes Move 25 (ND-ACD), Move 27 (Free-Catalyst), and Move 30
 * (2-Hop SDC+ODC) via exact bit-parallel window simulation (<= 10 leaves = 16 uint64_t words)
 * and exact 64-bit Bipartite Column-Incompatibility Coloring:
 *
 * For each LUT r (M = MFFC(r), |M| <= 12):
 *   1. Extract MFFC(r) and its leaf cut L (|L| <= 10).
 *   2. Expand reconvergent TFI SDC leaves (keeping |U| <= 10) AND include 1-hop fanout
 *      side-inputs z (with topo_pos[z] < min_topo(M), keeping |U| <= 10) to unlock ODC.
 *   3. Multi-Hop Free-Catalyst Closure (3 topological waves): discover ALL existing LUTs w
 *      outside M with topo_pos[w] < min_topo(M) and TFI_leaves(w) subset of U (1, 2, 3+ hops!),
 *      computing exact 2^|U| bit-parallel truth tables val[w].
 *   4. Exact 2-Hop Reconvergent ODC Care-Set CARE[0..nw-1]: simulate r's bounded fanout window
 *      FO_W twice (r vs ~r) and OR differences across all window exits E (100% sound!).
 *   5. Exact Incompletely-Specified Synthesis on (ON = CARE & val[r], OFF = CARE & ~val[r]):
 *      - Tier 0 (|M| >= 1 -> 0): const 0/1 or direct/inverted existing wire x in cand.
 *      - Tier 1 (|M| >= 2 -> 1): exact 1-LUT6 over any subset S (|S| <= 6) of U U W_free
 *                                with (req1 & req0) == 0 via recursive bit-slice check.
 *      - Tier 2 (|M| >= 3 -> 2): exact Incompletely-Specified Non-Disjoint ACD H(B) + G(F, h)
 *                                (|B| <= 6, |F| <= 5) via exact 64-bit BFS 2-coloring of the
 *                                column incompatibility graph I (necessary & sufficient!).
 *   6. Zero-Burn-First depth safety (--mode depth): Phase A commits only !burns moves across
 *      the full netlist before Phase B allows slack-burning moves (dLev <= 0 strictly!).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    char **names; int count, cap;
    int *ht, ht_cap;
} StrTab;

static uint32_t str_hash(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) { h ^= (uint8_t)*s++; h *= 16777619u; }
    return h;
}
static void stab_init(StrTab *t) {
    t->count = 0; t->cap = 4096;
    t->names = (char **)malloc((size_t)t->cap * sizeof(char *));
    t->ht_cap = 16384;
    t->ht = (int *)malloc((size_t)t->ht_cap * sizeof(int));
    memset(t->ht, -1, (size_t)t->ht_cap * sizeof(int));
}
static void stab_free(StrTab *t) {
    for (int i = 0; i < t->count; i++) free(t->names[i]);
    free(t->names); free(t->ht);
}
static void stab_rehash(StrTab *t, int nc) {
    free(t->ht); t->ht_cap = nc;
    t->ht = (int *)malloc((size_t)nc * sizeof(int));
    memset(t->ht, -1, (size_t)nc * sizeof(int));
    int mask = nc - 1;
    for (int i = 0; i < t->count; i++) {
        uint32_t h = str_hash(t->names[i]) & (uint32_t)mask;
        while (t->ht[h] != -1) h = (h + 1) & (uint32_t)mask;
        t->ht[h] = i;
    }
}
static int stab_get(StrTab *t, const char *s) {
    if (t->count * 2 >= t->ht_cap) stab_rehash(t, t->ht_cap * 2);
    int mask = t->ht_cap - 1;
    uint32_t h = str_hash(s) & (uint32_t)mask;
    while (t->ht[h] != -1) {
        if (strcmp(t->names[t->ht[h]], s) == 0) return t->ht[h];
        h = (h + 1) & (uint32_t)mask;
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
    int cap, new_idx;
    int *pis, n_pi, pi_cap;
    int *pos, n_po, po_cap;
    uint8_t *is_pi, *is_po, *has_lut;
    int *k, *ins;
    uint64_t *tt;
    int *fo, *fo_off, *fo_list;
    int *topo, n_topo, *topo_pos;
    int *arr, *req, max_lev;
} CNet;

static void cnet_ensure(CNet *n, int need) {
    if (need <= n->cap) return;
    int old = n->cap, nc = old ? old : 4096;
    while (nc < need) nc *= 2;
    n->is_pi   = (uint8_t *)realloc(n->is_pi, (size_t)nc);
    n->is_po   = (uint8_t *)realloc(n->is_po, (size_t)nc);
    n->has_lut = (uint8_t *)realloc(n->has_lut, (size_t)nc);
    n->k       = (int *)realloc(n->k, (size_t)nc * sizeof(int));
    n->ins     = (int *)realloc(n->ins, (size_t)nc * 6 * sizeof(int));
    n->tt      = (uint64_t *)realloc(n->tt, (size_t)nc * sizeof(uint64_t));
    n->fo      = (int *)realloc(n->fo, (size_t)nc * sizeof(int));
    n->topo    = (int *)realloc(n->topo, (size_t)nc * sizeof(int));
    n->topo_pos= (int *)realloc(n->topo_pos, (size_t)nc * sizeof(int));
    n->arr     = (int *)realloc(n->arr, (size_t)nc * sizeof(int));
    n->req     = (int *)realloc(n->req, (size_t)nc * sizeof(int));
    memset(n->is_pi + old, 0, (size_t)(nc - old));
    memset(n->is_po + old, 0, (size_t)(nc - old));
    memset(n->has_lut + old, 0, (size_t)(nc - old));
    memset(n->k + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->tt + old, 0, (size_t)(nc - old) * sizeof(uint64_t));
    memset(n->fo + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->topo_pos + old, -1, (size_t)(nc - old) * sizeof(int));
    n->cap = nc;
}

static void cnet_init(CNet *n) {
    memset(n, 0, sizeof(*n));
    strcpy(n->model, "top");
    stab_init(&n->stab);
    cnet_ensure(n, 4096);
}
static void cnet_free(CNet *n) {
    stab_free(&n->stab);
    free(n->pis); free(n->pos);
    free(n->is_pi); free(n->is_po); free(n->has_lut);
    free(n->k); free(n->ins); free(n->tt);
    free(n->fo); free(n->fo_off); free(n->fo_list);
    free(n->topo); free(n->topo_pos); free(n->arr); free(n->req);
}
static int cnet_intern(CNet *n, const char *s) {
    int id = stab_get(&n->stab, s);
    cnet_ensure(n, id + 2);
    return id;
}
static int cnet_new_node(CNet *n) {
    char buf[64];
    for (;;) {
        snprintf(buf, sizeof(buf), "m31v2_%d", n->new_idx++);
        int old_cnt = n->stab.count;
        int id = cnet_intern(n, buf);
        if (n->stab.count > old_cnt) return id;
    }
}

static int cnet_read_blif(CNet *n, const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    size_t lcap = 65536;
    char *line = (char *)malloc(lcap), *full = (char *)malloc(lcap);
    size_t flen = 0, fcap = lcap;
    int cur_g = -1, cur_k = 0, cur_inv = 0;
    uint64_t cur_tt = 0;
    while (fgets(line, (int)lcap, fp)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r')) line[--len] = 0;
        int cont = (len > 0 && line[len-1] == '\\');
        if (cont) line[--len] = 0;
        if (flen + len + 2 > fcap) { fcap = (flen + len + 2) * 2; full = (char *)realloc(full, fcap); }
        memcpy(full + flen, line, len); flen += len; full[flen] = 0;
        if (cont) { full[flen++] = ' '; full[flen] = 0; continue; }
        char *s = full; while (*s && isspace((unsigned char)*s)) s++;
        if (*s == 0 || *s == '#') { flen = 0; continue; }
        if (*s == '.') {
            if (cur_g >= 0) {
                uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
                if (cur_inv) cur_tt = (~cur_tt) & mask;
                n->tt[cur_g] = cur_tt; cur_g = -1;
            }
            if (strncmp(s, ".model ", 7) == 0) {
                char *p = s + 7; while (*p && isspace((unsigned char)*p)) p++;
                strncpy(n->model, p, sizeof(n->model)-1);
            } else if (strncmp(s, ".inputs ", 8) == 0) {
                char *tok = strtok(s + 8, " \t");
                while (tok) {
                    int id = cnet_intern(n, tok);
                    if (!n->is_pi[id]) {
                        n->is_pi[id] = 1;
                        if (n->n_pi >= n->pi_cap) { n->pi_cap = n->pi_cap ? n->pi_cap*2 : 256; n->pis = (int *)realloc(n->pis, (size_t)n->pi_cap*sizeof(int)); }
                        n->pis[n->n_pi++] = id;
                    }
                    tok = strtok(NULL, " \t");
                }
            } else if (strncmp(s, ".outputs ", 9) == 0) {
                char *tok = strtok(s + 9, " \t");
                while (tok) {
                    int id = cnet_intern(n, tok);
                    if (!n->is_po[id]) {
                        n->is_po[id] = 1;
                        if (n->n_po >= n->po_cap) { n->po_cap = n->po_cap ? n->po_cap*2 : 256; n->pos = (int *)realloc(n->pos, (size_t)n->po_cap*sizeof(int)); }
                        n->pos[n->n_po++] = id;
                    }
                    tok = strtok(NULL, " \t");
                }
            } else if (strncmp(s, ".names ", 7) == 0) {
                int ids[16], nt = 0;
                char *tok = strtok(s + 7, " \t");
                while (tok && nt < 16) { ids[nt++] = cnet_intern(n, tok); tok = strtok(NULL, " \t"); }
                if (nt >= 1 && nt - 1 <= 6) {
                    cur_g = ids[nt-1]; cur_k = nt - 1; cur_tt = 0; cur_inv = 0;
                    n->has_lut[cur_g] = 1; n->k[cur_g] = cur_k;
                    for (int j = 0; j < cur_k; j++) n->ins[cur_g*6 + j] = ids[j];
                }
            }
        } else if (cur_g >= 0) {
            if (cur_k == 0) { if (*s == '1') cur_tt = 1ULL; }
            else {
                char *sp = s; while (*sp && !isspace((unsigned char)*sp)) sp++;
                char *vp = sp; while (*vp && isspace((unsigned char)*vp)) vp++;
                if (*vp == '0') cur_inv = 1;
                int n_rows = 1 << cur_k;
                for (int m = 0; m < n_rows; m++) {
                    int ok = 1;
                    for (int j = 0; j < cur_k; j++) {
                        char c = s[j];
                        if (c == '1' && !((m >> j) & 1)) { ok = 0; break; }
                        if (c == '0' && ((m >> j) & 1)) { ok = 0; break; }
                    }
                    if (ok) cur_tt |= (1ULL << m);
                }
            }
        }
        flen = 0;
    }
    if (cur_g >= 0) {
        uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
        if (cur_inv) cur_tt = (~cur_tt) & mask;
        n->tt[cur_g] = cur_tt;
    }
    free(line); free(full); fclose(fp);
    return 0;
}

static void trim_lut(int *pk, int ins[6], uint64_t *ptt) {
    int k = *pk; uint64_t tt = *ptt;
    if (k == 0) { *ptt = tt & 1ULL; return; }
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            if (ins[i] == ins[j]) {
                uint64_t ntt = 0; int nk = k - 1;
                for (int m = 0; m < (1 << nk); m++) {
                    int om = 0, b = 0;
                    for (int p = 0; p < k; p++) {
                        if (p == j) continue;
                        if ((m >> b) & 1) om |= (1 << p);
                        b++;
                    }
                    if ((om >> i) & 1) om |= (1 << j);
                    if ((tt >> om) & 1ULL) ntt |= (1ULL << m);
                }
                for (int p = j; p < nk; p++) ins[p] = ins[p + 1];
                k = nk; tt = ntt; j--;
            }
        }
    }
    int ess[6], ne = 0;
    for (int j = 0; j < k; j++) {
        int dep = 0;
        for (int m = 0; m < (1 << k); m++) {
            if (!(m & (1 << j))) {
                if (((tt >> m) & 1ULL) != ((tt >> (m | (1 << j))) & 1ULL)) { dep = 1; break; }
            }
        }
        if (dep) ess[ne++] = j;
    }
    if (ne < k) {
        uint64_t ntt = 0;
        for (int m = 0; m < (1 << ne); m++) {
            int om = 0;
            for (int j = 0; j < ne; j++) if ((m >> j) & 1) om |= (1 << ess[j]);
            if ((tt >> om) & 1ULL) ntt |= (1ULL << m);
        }
        int nins[6];
        for (int j = 0; j < ne; j++) nins[j] = ins[ess[j]];
        memcpy(ins, nins, (size_t)ne * sizeof(int));
        k = ne; tt = ntt;
    }
    *pk = k; *ptt = tt;
}

static void cnet_rebuild(CNet *n) {
    int nv = n->stab.count;
    uint8_t *live = (uint8_t *)calloc((size_t)nv, 1);
    int *stk = (int *)malloc((size_t)nv * sizeof(int)), top = 0;
    for (int i = 0; i < n->n_po; i++) {
        int u = n->pos[i];
        if (!live[u]) { live[u] = 1; stk[top++] = u; }
    }
    while (top > 0) {
        int u = stk[--top];
        if (n->has_lut[u]) {
            for (int j = 0; j < n->k[u]; j++) {
                int w = n->ins[u*6 + j];
                if (!live[w]) { live[w] = 1; stk[top++] = w; }
            }
        }
    }
    for (int u = 0; u < nv; u++) if (!live[u] && n->has_lut[u]) n->has_lut[u] = 0;

    int *indeg = (int *)calloc((size_t)nv, sizeof(int));
    memset(n->fo, 0, (size_t)nv * sizeof(int));
    int tot_e = 0;
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6 + j];
            n->fo[w]++; tot_e++;
            if (n->has_lut[w]) indeg[u]++;
        }
    }
    free(n->fo_off); free(n->fo_list);
    n->fo_off = (int *)malloc((size_t)(nv + 1) * sizeof(int));
    n->fo_list = (int *)malloc((size_t)(tot_e + 1) * sizeof(int));
    n->fo_off[0] = 0;
    for (int u = 0; u < nv; u++) n->fo_off[u+1] = n->fo_off[u] + n->fo[u];
    int *cur = (int *)malloc((size_t)nv * sizeof(int));
    memcpy(cur, n->fo_off, (size_t)nv * sizeof(int));
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6 + j];
            n->fo_list[cur[w]++] = u;
        }
    }
    free(cur);

    int *q = stk, qh = 0, qt = 0;
    n->n_topo = 0;
    memset(n->topo_pos, -1, (size_t)nv * sizeof(int));
    for (int u = 0; u < nv; u++) if (n->has_lut[u] && indeg[u] == 0) q[qt++] = u;
    while (qh < qt) {
        int u = q[qh++];
        n->topo_pos[u] = n->n_topo;
        n->topo[n->n_topo++] = u;
        for (int p = n->fo_off[u]; p < n->fo_off[u+1]; p++) {
            int v = n->fo_list[p];
            if (--indeg[v] == 0) q[qt++] = v;
        }
    }
    free(indeg); free(live); free(stk);

    memset(n->arr, 0, (size_t)nv * sizeof(int));
    n->max_lev = 0;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i], ma = 0;
        for (int j = 0; j < n->k[u]; j++) {
            int a = n->arr[n->ins[u*6 + j]];
            if (a > ma) ma = a;
        }
        int d = (n->k[u] >= 2) ? 1 : 0;
        n->arr[u] = ma + d;
        if (n->arr[u] > n->max_lev) n->max_lev = n->arr[u];
    }
    for (int u = 0; u < nv; u++) n->req[u] = n->max_lev;
    for (int i = n->n_topo - 1; i >= 0; i--) {
        int u = n->topo[i];
        int ru = n->max_lev;
        for (int p = n->fo_off[u]; p < n->fo_off[u+1]; p++) {
            int v = n->fo_list[p];
            int dv = (n->k[v] >= 2) ? 1 : 0;
            int rv = n->req[v] - dv;
            if (rv < ru) ru = rv;
        }
        n->req[u] = ru;
    }
}

static int cnet_stats(const CNet *n, int *out_edges) {
    int luts = 0, edges = 0;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i];
        if (n->k[u] >= 2) { luts++; edges += n->k[u]; }
    }
    if (out_edges) *out_edges = edges;
    return luts;
}

static void cnet_write_blif(const CNet *n, const char *path) {
    FILE *fp = fopen(path, "w");
    fprintf(fp, ".model %s\n.inputs", n->model);
    for (int i = 0; i < n->n_pi; i++) fprintf(fp, " %s", n->stab.names[n->pis[i]]);
    fprintf(fp, "\n.outputs");
    for (int i = 0; i < n->n_po; i++) fprintf(fp, " %s", n->stab.names[n->pos[i]]);
    fprintf(fp, "\n");
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i], k = n->k[u];
        uint64_t tt = n->tt[u];
        fprintf(fp, ".names");
        for (int j = 0; j < k; j++) fprintf(fp, " %s", n->stab.names[n->ins[u*6 + j]]);
        fprintf(fp, " %s\n", n->stab.names[u]);
        if (k == 0) { if (tt & 1ULL) fprintf(fp, "1\n"); }
        else {
            int nr = 1 << k;
            int ones = __builtin_popcountll(tt & ((k == 6) ? ~0ULL : ((1ULL << nr) - 1ULL)));
            int inv = (ones > nr / 2);
            for (int m = 0; m < nr; m++) {
                int bit = (int)((tt >> m) & 1ULL);
                if (bit == (inv ? 0 : 1)) {
                    for (int j = 0; j < k; j++) fputc(((m >> j) & 1) ? '1' : '0', fp);
                    fprintf(fp, " %c\n", inv ? '0' : '1');
                }
            }
        }
    }
    fprintf(fp, ".end\n");
    fclose(fp);
}

/* ==================== Bit-Parallel Simulation (up to 10 leaves = 16 uint64_t) ==================== */
#define MAX_LEAVES 11
#define MAX_WORDS  32
#define MAX_KNOWN  96
#define MAX_MFFC   12
#define MAX_FOW    16

static uint64_t g_var_mask[MAX_LEAVES][MAX_WORDS];
static void init_var_masks(void) {
    for (int v = 0; v < MAX_LEAVES; v++) {
        for (int w = 0; w < MAX_WORDS; w++) {
            uint64_t m = 0;
            for (int b = 0; b < 64; b++) {
                int row = w * 64 + b;
                if ((row >> v) & 1) m |= (1ULL << b);
            }
            g_var_mask[v][w] = m;
        }
    }
}

static inline void eval_lut_words(int k, uint64_t tt, const uint64_t *in_w[6], int nw, uint64_t out[MAX_WORDS]) {
    if (k == 0) {
        uint64_t v = (tt & 1ULL) ? ~0ULL : 0ULL;
        for (int w = 0; w < nw; w++) out[w] = v;
        return;
    }
    for (int w = 0; w < nw; w++) {
        uint64_t a0 = in_w[0][w];
        uint64_t a1 = (k > 1) ? in_w[1][w] : 0;
        uint64_t a2 = (k > 2) ? in_w[2][w] : 0;
        uint64_t a3 = (k > 3) ? in_w[3][w] : 0;
        uint64_t a4 = (k > 4) ? in_w[4][w] : 0;
        uint64_t a5 = (k > 5) ? in_w[5][w] : 0;
        uint64_t res = 0;
        int nr = 1 << k;
        for (int m = 0; m < nr; m++) {
            if (!((tt >> m) & 1ULL)) continue;
            uint64_t p = (m & 1) ? a0 : ~a0;
            if (k > 1) p &= (m & 2) ? a1 : ~a1;
            if (k > 2) p &= (m & 4) ? a2 : ~a2;
            if (k > 3) p &= (m & 8) ? a3 : ~a3;
            if (k > 4) p &= (m & 16) ? a4 : ~a4;
            if (k > 5) p &= (m & 32) ? a5 : ~a5;
            res |= p;
        }
        out[w] = res;
    }
}

/* Scratch workspace per root (stamp-indexed to avoid O(N) clears!) */
typedef struct {
    int *stamp, cur_stamp;
    int *idx_in_known;
    int *ref_stamp, *ref_cnt;
    uint8_t *touched;
    int cap;
} Scratch;

static void scratch_init(Scratch *sc, int cap) {
    sc->cap = cap;
    sc->stamp = (int *)calloc((size_t)cap, sizeof(int));
    sc->idx_in_known = (int *)malloc((size_t)cap * sizeof(int));
    sc->ref_stamp = (int *)calloc((size_t)cap, sizeof(int));
    sc->ref_cnt = (int *)malloc((size_t)cap * sizeof(int));
    sc->touched = (uint8_t *)calloc((size_t)cap, 1);
    sc->cur_stamp = 1;
}
static void scratch_ensure(Scratch *sc, int need) {
    if (need <= sc->cap) return;
    int old = sc->cap, nc = old;
    while (nc < need) nc *= 2;
    sc->stamp = (int *)realloc(sc->stamp, (size_t)nc * sizeof(int));
    sc->idx_in_known = (int *)realloc(sc->idx_in_known, (size_t)nc * sizeof(int));
    sc->ref_stamp = (int *)realloc(sc->ref_stamp, (size_t)nc * sizeof(int));
    sc->ref_cnt = (int *)realloc(sc->ref_cnt, (size_t)nc * sizeof(int));
    sc->touched = (uint8_t *)realloc(sc->touched, (size_t)nc);
    memset(sc->stamp + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(sc->ref_stamp + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(sc->touched + old, 0, (size_t)(nc - old));
    sc->cap = nc;
}
static void scratch_free(Scratch *sc) {
    free(sc->stamp); free(sc->idx_in_known);
    free(sc->ref_stamp); free(sc->ref_cnt); free(sc->touched);
}

static inline int sc_get_ref(const CNet *n, Scratch *sc, int u, int st) {
    if (sc->ref_stamp[u] != st) {
        sc->ref_stamp[u] = st;
        sc->ref_cnt[u] = n->fo[u];
    }
    return sc->ref_cnt[u];
}

/* ==================== Exact Tier-1: Recursive Bit-Slice 1-LUT Check ==================== */
static int check_1lut_rec(int depth, int k, const uint64_t *vars[6], int nw,
                          const uint64_t on[MAX_WORDS], const uint64_t off[MAX_WORDS],
                          int code, uint64_t *out_tt) {
    int any_on = 0, any_off = 0;
    for (int w = 0; w < nw; w++) {
        if (on[w]) any_on = 1;
        if (off[w]) any_off = 1;
    }
    if (!any_on && !any_off) return 1; /* pure don't-care -> leave 0 */
    if (!any_off) {
        /* all minterms in this cube must be 1 */
        int stride = 1 << depth;
        int nr = 1 << k;
        for (int m = code; m < nr; m += stride) *out_tt |= (1ULL << m);
        return 1;
    }
    if (!any_on) return 1; /* all minterms in this cube must be 0 */
    if (depth == k) return 0; /* conflict! both on and off non-empty */

    uint64_t on0[MAX_WORDS], off0[MAX_WORDS], on1[MAX_WORDS], off1[MAX_WORDS];
    const uint64_t *vw = vars[depth];
    for (int w = 0; w < nw; w++) {
        uint64_t v = vw[w];
        on0[w]  = on[w]  & ~v;
        off0[w] = off[w] & ~v;
        on1[w]  = on[w]  &  v;
        off1[w] = off[w] &  v;
    }
    if (!check_1lut_rec(depth + 1, k, vars, nw, on0, off0, code, out_tt)) return 0;
    return check_1lut_rec(depth + 1, k, vars, nw, on1, off1, code | (1 << depth), out_tt);
}

/* ==================== Exact Tier-2: 64-bit Bipartite Incompatibility ACD ==================== */
/* Given care lists (row_on[0..n_on-1], row_off[0..n_off-1]) and precomputed f_idx[row] in 0..31,
 * check if Bound set B (nb_vars <= 6) induces a bipartite column incompatibility graph! */
static int check_bipartite_acd(int n_on, const uint16_t *row_on, const uint8_t *f_on,
                               int n_off, const uint16_t *row_off, const uint8_t *f_off,
                               const uint8_t *b_of_row, int nb_vars, int nf_vars,
                               uint64_t *out_h_tt, uint64_t *out_g_tt) {
    uint32_t c1[64], c0[64];
    int nb = 1 << nb_vars;
    memset(c1, 0, (size_t)nb * sizeof(uint32_t));
    memset(c0, 0, (size_t)nb * sizeof(uint32_t));
    for (int i = 0; i < n_on; i++) {
        c1[b_of_row[row_on[i]]] |= (1u << f_on[i]);
    }
    for (int i = 0; i < n_off; i++) {
        uint8_t b = b_of_row[row_off[i]];
        uint32_t bit = (1u << f_off[i]);
        if (c1[b] & bit) return 0; /* same (b, f) wants both 1 and 0! */
        c0[b] |= bit;
    }
    uint64_t active = 0;
    int act_list[64], n_act = 0;
    for (int b = 0; b < nb; b++) {
        if (c1[b] | c0[b]) {
            active |= (1ULL << b);
            act_list[n_act++] = b;
        }
    }
    uint64_t adj[64];
    for (int i = 0; i < n_act; i++) adj[act_list[i]] = 0;
    for (int i = 0; i < n_act; i++) {
        int a = act_list[i];
        uint32_t a1 = c1[a], a0 = c0[a];
        for (int j = i + 1; j < n_act; j++) {
            int b = act_list[j];
            if ((a1 & c0[b]) || (a0 & c1[b])) {
                adj[a] |= (1ULL << b);
                adj[b] |= (1ULL << a);
            }
        }
    }
    /* 64-bit BFS 2-coloring */
    uint64_t col0 = 0, col1 = 0, vis = 0;
    for (int i = 0; i < n_act; i++) {
        int s = act_list[i];
        uint64_t sbit = 1ULL << s;
        if (vis & sbit) continue;
        vis |= sbit;
        col0 |= sbit;
        uint64_t front = sbit;
        int cur_c = 0;
        while (front) {
            uint64_t nbrs = 0, tmp = front;
            while (tmp) {
                int u = __builtin_ctzll(tmp);
                tmp &= tmp - 1;
                nbrs |= adj[u];
            }
            if (cur_c == 0) {
                if (nbrs & col0) return 0; /* odd cycle -> not bipartite! */
                uint64_t nxt = nbrs & ~vis;
                vis |= nxt; col1 |= nxt; front = nxt;
            } else {
                if (nbrs & col1) return 0;
                uint64_t nxt = nbrs & ~vis;
                vis |= nxt; col0 |= nxt; front = nxt;
            }
            cur_c ^= 1;
        }
    }
    /* Synthesize H(B) = col1 and G(F, h) */
    uint32_t g0 = 0, g1 = 0;
    uint64_t t0 = col0;
    while (t0) { int b = __builtin_ctzll(t0); t0 &= t0 - 1; g0 |= c1[b]; }
    uint64_t t1 = col1;
    while (t1) { int b = __builtin_ctzll(t1); t1 &= t1 - 1; g1 |= c1[b]; }
    *out_h_tt = col1;
    *out_g_tt = ((uint64_t)g1 << (1 << nf_vars)) | (uint64_t)g0;
    return 1;
}

/* ==================== Per-Root Move 31 Solver ==================== */
typedef struct {
    int c_t0_const, c_t0_wire, c_t1_1lut, c_t2_biacd;
    int c_odc_active, c_multihop_cat;
} Stats;

static int try_root_m31(CNet *n, Scratch *sc, int r, int depth_mode, int allow_burn,
                        int max_cand_t1, int max_cand_t2, Stats *st) {
    if (!n->has_lut[r] || n->k[r] < 2) return 0;
    if (sc->touched[r]) return 0;

    /* 1. Extract bounded MFFC(r) */
    int mffc[MAX_MFFC], nm = 0;
    int leaves[MAX_LEAVES + 8], nl = 0;
    int ref_st = ++sc->cur_stamp;
    mffc[nm++] = r;
    int mffc_lut_cnt = 1;
    /* Track membership in M via stamp */
    int m_st = ++sc->cur_stamp;
    sc->stamp[r] = m_st;

    /* Initial leaf queue = ins(r) */
    int q[64], qh = 0, qt = 0;
    for (int j = 0; j < n->k[r]; j++) {
        int w = n->ins[r*6 + j];
        if (sc->ref_stamp[w] != ref_st) { sc->ref_stamp[w] = ref_st; sc->ref_cnt[w] = n->fo[w]; }
        sc->ref_cnt[w]--;
        q[qt++] = w;
    }
    int leaf_st = ++sc->cur_stamp;
    while (qh < qt) {
        int u = q[qh++];
        if (sc->stamp[u] == m_st) continue;
        if (n->has_lut[u] && !n->is_po[u] && sc->ref_cnt[u] == 0 && nm < MAX_MFFC && !sc->touched[u]) {
            /* Expand u into MFFC! */
            sc->stamp[u] = m_st;
            mffc[nm++] = u;
            if (n->k[u] >= 2) mffc_lut_cnt++;
            for (int j = 0; j < n->k[u]; j++) {
                int w = n->ins[u*6 + j];
                if (sc->ref_stamp[w] != ref_st) { sc->ref_stamp[w] = ref_st; sc->ref_cnt[w] = n->fo[w]; }
                sc->ref_cnt[w]--;
                if (qt < 64) q[qt++] = w;
            }
        }
    }
    /* Collect exact leaves of MFFC */
    int min_topo_M = n->topo_pos[r];
    for (int i = 0; i < nm; i++) {
        int u = mffc[i];
        if (n->topo_pos[u] < min_topo_M) min_topo_M = n->topo_pos[u];
    }
    for (int i = 0; i < nm; i++) {
        int u = mffc[i];
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6 + j];
            if (sc->stamp[w] != m_st && sc->stamp[w] != leaf_st) {
                sc->stamp[w] = leaf_st;
                if (nl >= MAX_LEAVES) return 0; /* > 10 leaves -> skip */
                leaves[nl++] = w;
            }
        }
    }
    if (nl == 0) return 0;
    /* Check touched on leaves? No, reading leaves is safe unless they were deleted;
     * we never delete a leaf unless its fanout dropped to 0, so check touched on M only +
     * ensure none of M or fanouts were touched! */
    for (int i = 0; i < nm; i++) if (sc->touched[mffc[i]]) return 0;
    for (int i = 0; i < nl; i++) if (sc->touched[leaves[i]]) return 0;

    /* 2. Build Window Leaves U (start from L, optional reconvergent SDC expansion + ODC side-inputs, |U| <= 10) */
    int U[MAX_LEAVES], nu = nl;
    memcpy(U, leaves, (size_t)nl * sizeof(int));
    /* Keep track of expanded internal SDC nodes so we evaluate them too */
    int sdc_exp[8], n_sdc_exp = 0;
    for (int pass = 0; pass < 4 && nu <= MAX_LEAVES; pass++) {
        int best_idx = -1, best_net = 99;
        for (int i = 0; i < nu; i++) {
            int u = U[i];
            if (!n->has_lut[u] || n->k[u] < 2 || sc->touched[u]) continue;
            /* Count how many NEW leaves adding ins(u) would introduce */
            int add = 0;
            for (int j = 0; j < n->k[u]; j++) {
                int w = n->ins[u*6 + j];
                int dup = 0;
                for (int t = 0; t < nu; t++) if (U[t] == w) { dup = 1; break; }
                if (!dup) add++;
            }
            int net = add - 1;
            /* Only expand if it brings reconvergence (add < k[u], so >= 1 shared leaf) and fits in MAX_LEAVES */
            if (add < n->k[u] && nu + net <= MAX_LEAVES && net < best_net) {
                best_net = net; best_idx = i;
            }
        }
        if (best_idx < 0 || best_net > 1) break;
        int u = U[best_idx];
        sdc_exp[n_sdc_exp++] = u;
        U[best_idx] = U[--nu];
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6 + j];
            int dup = 0;
            for (int t = 0; t < nu; t++) if (U[t] == w) { dup = 1; break; }
            if (!dup) U[nu++] = w;
        }
    }

    /* Check if adding <= 2 1-hop fanout side-inputs unlocks exact ODC */
    if (!n->is_po[r] && n->fo[r] >= 1 && n->fo[r] <= 4 && nu < MAX_LEAVES) {
        int extra[8], ne_ex = 0, ok_odc = 1;
        for (int p = n->fo_off[r]; p < n->fo_off[r+1] && ok_odc; p++) {
            int v = n->fo_list[p];
            if (sc->touched[v]) { ok_odc = 0; break; }
            for (int j = 0; j < n->k[v]; j++) {
                int w = n->ins[v*6 + j];
                if (w == r || sc->stamp[w] == m_st) continue;
                int in_u = 0;
                for (int t = 0; t < nu; t++) if (U[t] == w) { in_u = 1; break; }
                if (in_u) continue;
                for (int t = 0; t < ne_ex; t++) if (extra[t] == w) { in_u = 1; break; }
                if (in_u) continue;
                if (n->topo_pos[w] >= min_topo_M) { ok_odc = 0; break; }
                if (nu + ne_ex >= MAX_LEAVES || ne_ex >= 5) { ok_odc = 0; break; }
                extra[ne_ex++] = w;
            }
        }
        if (ok_odc && ne_ex > 0) {
            for (int t = 0; t < ne_ex; t++) U[nu++] = extra[t];
        }
    }

    int nw = (nu <= 6) ? 1 : (1 << (nu - 6));
    uint64_t tail_mask = (nu < 6) ? ((1ULL << (1 << nu)) - 1ULL) : ~0ULL;

    /* 3. Initialize known[] = U and propagate Multi-Hop Free-Catalyst Closure (up to 3 waves) */
    int known[MAX_KNOWN], nk = 0;
    uint64_t kval[MAX_KNOWN][MAX_WORDS];
    uint8_t is_free_cat[MAX_KNOWN];
    int kn_st = ++sc->cur_stamp;

    for (int i = 0; i < nu; i++) {
        int u = U[i];
        sc->stamp[u] = kn_st;
        sc->idx_in_known[u] = nk;
        known[nk] = u;
        is_free_cat[nk] = 0;
        for (int w = 0; w < nw; w++) kval[nk][w] = g_var_mask[i][w] & ((nw == 1) ? tail_mask : ~0ULL);
        nk++;
    }

    /* Multi-hop closure: any existing node w NOT in M with topo_pos[w] < min_topo_M
     * whose ALL fanins are already in known! Repeat 3 waves to catch 1, 2, 3-hop catalysts
     * (and automatically reconstructs any sdc_exp[] nodes too!). */
    int wave_start = 0;
    for (int wave = 0; wave < 3 && nk < MAX_KNOWN; wave++) {
        int wave_end = nk;
        int cand_q[128], n_cq = 0;
        int cq_st = ++sc->cur_stamp;
        for (int i = wave_start; i < wave_end; i++) {
            int x = known[i];
            for (int p = n->fo_off[x]; p < n->fo_off[x+1]; p++) {
                int w = n->fo_list[p];
                if (!n->has_lut[w] || sc->touched[w]) continue;
                if (n->topo_pos[w] >= min_topo_M) continue;
                if (sc->stamp[w] == kn_st || sc->stamp[w] == m_st || sc->stamp[w] == cq_st) continue;
                /* Check if ALL inputs of w are in known */
                int all_in = 1;
                for (int j = 0; j < n->k[w]; j++) {
                    if (sc->stamp[n->ins[w*6 + j]] != kn_st) { all_in = 0; break; }
                }
                if (all_in) {
                    sc->stamp[w] = cq_st;
                    if (n_cq < 128) cand_q[n_cq++] = w;
                }
            }
        }
        if (n_cq == 0) break;
        /* Sort cand_q by topo_pos ascending (already valid since inputs are in previous waves) */
        for (int i = 0; i < n_cq && nk < MAX_KNOWN; i++) {
            int w = cand_q[i];
            const uint64_t *in_w[6];
            for (int j = 0; j < n->k[w]; j++) in_w[j] = kval[sc->idx_in_known[n->ins[w*6 + j]]];
            eval_lut_words(n->k[w], n->tt[w], in_w, nw, kval[nk]);
            if (nw == 1) kval[nk][0] &= tail_mask;
            sc->stamp[w] = kn_st;
            sc->idx_in_known[w] = nk;
            known[nk] = w;
            is_free_cat[nk] = (wave >= 1) ? 2 : 1; /* 1=1-hop, 2=multi-hop! */
            nk++;
        }
        wave_start = wave_end;
    }

    /* Make sure all leaves of MFFC are in known! (They must be, since sdc_exp were reconstructed) */
    for (int i = 0; i < nl; i++) {
        if (sc->stamp[leaves[i]] != kn_st) return 0;
    }

    /* 4. Evaluate MFFC(r) in topological order to get exact val[r] */
    /* Sort mffc[0..nm-1] by topo_pos ascending */
    for (int i = 1; i < nm; i++) {
        int key = mffc[i], j = i - 1;
        while (j >= 0 && n->topo_pos[mffc[j]] > n->topo_pos[key]) { mffc[j+1] = mffc[j]; j--; }
        mffc[j+1] = key;
    }
    uint64_t mval[MAX_MFFC][MAX_WORDS];
    for (int i = 0; i < nm; i++) {
        int u = mffc[i];
        const uint64_t *in_w[6];
        for (int j = 0; j < n->k[u]; j++) {
            int x = n->ins[u*6 + j];
            if (sc->stamp[x] == kn_st) {
                in_w[j] = kval[sc->idx_in_known[x]];
            } else {
                int found = -1;
                for (int t = 0; t < i; t++) if (mffc[t] == x) { found = t; break; }
                if (found < 0) return 0;
                in_w[j] = mval[found];
            }
        }
        eval_lut_words(n->k[u], n->tt[u], in_w, nw, mval[i]);
        if (nw == 1) mval[i][0] &= tail_mask;
    }
    int r_m_idx = nm - 1; /* r has max topo_pos in MFFC(r) */
    if (mffc[r_m_idx] != r) return 0;
    const uint64_t *val_r = mval[r_m_idx];

    /* 5. Compute Exact 2-Hop Reconvergent ODC Care-Set CARE[0..nw-1] */
    uint64_t CARE[MAX_WORDS];
    for (int w = 0; w < nw; w++) CARE[w] = (nw == 1) ? tail_mask : ~0ULL;
    int odc_used = 0;

    if (!n->is_po[r] && n->fo[r] >= 1 && n->fo[r] <= 4) {
        int fow[MAX_FOW], nfow = 0;
        int fow_st = ++sc->cur_stamp;
        int ok1 = 1;
        for (int p = n->fo_off[r]; p < n->fo_off[r+1]; p++) {
            int v = n->fo_list[p];
            if (sc->touched[v] || !n->has_lut[v]) { ok1 = 0; break; }
            for (int j = 0; j < n->k[v]; j++) {
                int x = n->ins[v*6 + j];
                if (x != r && sc->stamp[x] != kn_st) { ok1 = 0; break; }
            }
            if (!ok1) break;
            if (sc->stamp[v] != fow_st) {
                if (nfow >= MAX_FOW) { ok1 = 0; break; }
                sc->stamp[v] = fow_st;
                fow[nfow++] = v;
            }
        }
        if (ok1 && nfow > 0) {
            /* Optional Wave-2 expansion: expand any non-PO v in fow whose ALL fanouts
             * have ALL inputs in known U {r} U fow! */
            int wave1_n = nfow;
            for (int i = 0; i < wave1_n; i++) {
                int v = fow[i];
                if (n->is_po[v] || n->fo[v] == 0 || n->fo[v] > 3) continue;
                int ok2 = 1, add_cnt = 0;
                for (int p = n->fo_off[v]; p < n->fo_off[v+1]; p++) {
                    int qg = n->fo_list[p];
                    if (sc->touched[qg] || !n->has_lut[qg]) { ok2 = 0; break; }
                    if (sc->stamp[qg] == fow_st) continue;
                    add_cnt++;
                    for (int j = 0; j < n->k[qg]; j++) {
                        int x = n->ins[qg*6 + j];
                        if (x != r && sc->stamp[x] != kn_st && sc->stamp[x] != fow_st) { ok2 = 0; break; }
                    }
                    if (!ok2) break;
                }
                if (ok2 && nfow + add_cnt <= MAX_FOW) {
                    for (int p = n->fo_off[v]; p < n->fo_off[v+1]; p++) {
                        int qg = n->fo_list[p];
                        if (sc->stamp[qg] != fow_st) {
                            sc->stamp[qg] = fow_st;
                            fow[nfow++] = qg;
                        }
                    }
                }
            }
            /* Sort fow[] by topo_pos ascending */
            for (int i = 1; i < nfow; i++) {
                int key = fow[i], j = i - 1;
                while (j >= 0 && n->topo_pos[fow[j]] > n->topo_pos[key]) { fow[j+1] = fow[j]; j--; }
                fow[j+1] = key;
            }
            /* Map fow nodes to 0..nfow-1 and simulate Pass 0 (val_r) & Pass 1 (~val_r) */
            uint64_t sim0[MAX_FOW][MAX_WORDS], sim1[MAX_FOW][MAX_WORDS];
            uint64_t inv_r[MAX_WORDS];
            for (int w = 0; w < nw; w++) inv_r[w] = (~val_r[w]) & ((nw == 1) ? tail_mask : ~0ULL);
            int sim_ok = 1;
            for (int i = 0; i < nfow; i++) {
                int g = fow[i];
                const uint64_t *in0[6], *in1[6];
                for (int j = 0; j < n->k[g]; j++) {
                    int x = n->ins[g*6 + j];
                    if (x == r) { in0[j] = val_r; in1[j] = inv_r; }
                    else if (sc->stamp[x] == kn_st) {
                        in0[j] = in1[j] = kval[sc->idx_in_known[x]];
                    } else {
                        int fi = -1;
                        for (int t = 0; t < i; t++) if (fow[t] == x) { fi = t; break; }
                        if (fi < 0) { sim_ok = 0; break; }
                        in0[j] = sim0[fi]; in1[j] = sim1[fi];
                    }
                }
                if (!sim_ok) break;
                eval_lut_words(n->k[g], n->tt[g], in0, nw, sim0[i]);
                eval_lut_words(n->k[g], n->tt[g], in1, nw, sim1[i]);
            }
            if (sim_ok) {
                memset(CARE, 0, (size_t)nw * sizeof(uint64_t));
                for (int i = 0; i < nfow; i++) {
                    int g = fow[i];
                    int is_exit = n->is_po[g];
                    if (!is_exit) {
                        for (int p = n->fo_off[g]; p < n->fo_off[g+1]; p++) {
                            if (sc->stamp[n->fo_list[p]] != fow_st) { is_exit = 1; break; }
                        }
                    }
                    if (is_exit) {
                        for (int w = 0; w < nw; w++) CARE[w] |= (sim0[i][w] ^ sim1[i][w]);
                    }
                }
                if (nw == 1) CARE[0] &= tail_mask;
                uint64_t full_or = 0;
                for (int w = 0; w < nw; w++) full_or |= (CARE[w] ^ ((nw == 1) ? tail_mask : ~0ULL));
                if (full_or) odc_used = 1;
            }
        }
    }

    uint64_t ON[MAX_WORDS], OFF[MAX_WORDS];
    int any_on = 0, any_off = 0;
    for (int w = 0; w < nw; w++) {
        ON[w]  = CARE[w] &  val_r[w];
        OFF[w] = CARE[w] & ~val_r[w];
        if (ON[w]) any_on = 1;
        if (OFF[w]) any_off = 1;
    }

    int req_r = n->req[r];
    int arr_r = n->arr[r];

    /* ==================== TIER 0: M >= 1 -> 0 (const or wire/inv) ==================== */
    if (!any_on || !any_off) {
        /* Constant 0 or 1! */
        uint64_t cval = any_on ? 1ULL : 0ULL;
        n->k[r] = 0; n->tt[r] = cval;
        for (int i = 0; i < nm; i++) sc->touched[mffc[i]] = 1;
        for (int p = n->fo_off[r]; p < n->fo_off[r+1]; p++) sc->touched[n->fo_list[p]] = 1;
        st->c_t0_const++;
        if (odc_used) st->c_odc_active++;
        return 1;
    }
    if (!n->is_po[r]) {
        /* Check direct/inverted wire replacement against ALL known[] */
        for (int i = 0; i < nk; i++) {
            int x = known[i];
            if (depth_mode && n->arr[x] > req_r) continue;
            if (depth_mode && !allow_burn && n->arr[x] > arr_r) continue;
            int eq_pos = 1, eq_neg = 1;
            for (int w = 0; w < nw; w++) {
                if ((ON[w] & ~kval[i][w]) || (OFF[w] & kval[i][w])) eq_pos = 0;
                if ((ON[w] &  kval[i][w]) || (OFF[w] & ~kval[i][w])) eq_neg = 0;
                if (!eq_pos && !eq_neg) break;
            }
            if (!eq_pos && !eq_neg) continue;
            /* Check all fanouts can safely rewire r -> x (and absorb inversion if eq_neg) */
            int can_rw = 1;
            for (int p = n->fo_off[r]; p < n->fo_off[r+1]; p++) {
                int v = n->fo_list[p];
                if (sc->touched[v] || (eq_neg && n->k[v] < 2)) { can_rw = 0; break; }
            }
            if (!can_rw) continue;
            /* Apply wire elimination! */
            for (int p = n->fo_off[r]; p < n->fo_off[r+1]; p++) {
                int v = n->fo_list[p];
                for (int j = 0; j < n->k[v]; j++) {
                    if (n->ins[v*6 + j] == r) {
                        n->ins[v*6 + j] = x;
                        if (eq_neg) {
                            uint64_t ntt = 0;
                            int nr = 1 << n->k[v];
                            for (int m = 0; m < nr; m++) {
                                if ((n->tt[v] >> (m ^ (1 << j))) & 1ULL) ntt |= (1ULL << m);
                            }
                            n->tt[v] = ntt;
                        }
                    }
                }
                trim_lut(&n->k[v], &n->ins[v*6], &n->tt[v]);
                sc->touched[v] = 1;
            }
            for (int t = 0; t < nm; t++) sc->touched[mffc[t]] = 1;
            sc->touched[x] = 1;
            st->c_t0_wire++;
            if (odc_used) st->c_odc_active++;
            if (is_free_cat[i] == 2) st->c_multihop_cat++;
            return 1;
        }
    }

    if (mffc_lut_cnt < 2) return 0;

    /* Build ranked candidate list for Tier 1 & Tier 2:
     * Priority: MFFC leaves L first, then remaining U, then top-correlation free catalysts! */
    int cand_kidx[MAX_KNOWN], nc = 0;
    int cand_lim_arr = depth_mode ? (allow_burn ? req_r - 1 : arr_r - 1) : 1000000;
    uint8_t used_ki[MAX_KNOWN];
    memset(used_ki, 0, (size_t)nk);

    /* Deduplicate functionally identical known nodes (pick earliest arr!) */
    for (int i = 0; i < nl; i++) {
        int ki = sc->idx_in_known[leaves[i]];
        if (!used_ki[ki] && n->arr[known[ki]] <= cand_lim_arr) {
            used_ki[ki] = 1;
            cand_kidx[nc++] = ki;
        }
    }
    for (int i = 0; i < nu; i++) {
        int ki = sc->idx_in_known[U[i]];
        if (!used_ki[ki] && n->arr[known[ki]] <= cand_lim_arr) {
            used_ki[ki] = 1;
            cand_kidx[nc++] = ki;
        }
    }
    /* Score remaining free catalysts by how cleanly they separate ON vs OFF */
    typedef struct { int ki; int score; } CatSc;
    CatSc csc[MAX_KNOWN]; int n_csc = 0;
    for (int ki = 0; ki < nk; ki++) {
        if (used_ki[ki] || n->arr[known[ki]] > cand_lim_arr) continue;
        int on1 = 0, off1 = 0, on0 = 0, off0 = 0;
        for (int w = 0; w < nw; w++) {
            uint64_t v = kval[ki][w];
            on1  += __builtin_popcountll(ON[w]  &  v);
            on0  += __builtin_popcountll(ON[w]  & ~v);
            off1 += __builtin_popcountll(OFF[w] &  v);
            off0 += __builtin_popcountll(OFF[w] & ~v);
        }
        /* Separation score = |on1*off0 - on0*off1| proxy: abs((on1-off1) - (on0-off0)) */
        int d = abs((on1 - off1) - (on0 - off0));
        if (d > 0) { csc[n_csc].ki = ki; csc[n_csc].score = d; n_csc++; }
    }
    /* Sort free catalysts descending by score */
    for (int i = 1; i < n_csc; i++) {
        CatSc key = csc[i]; int j = i - 1;
        while (j >= 0 && csc[j].score < key.score) { csc[j+1] = csc[j]; j--; }
        csc[j+1] = key;
    }
    for (int i = 0; i < n_csc && nc < max_cand_t1; i++) {
        cand_kidx[nc++] = csc[i].ki;
    }

    /* Fast novelty guard: if no ODC, no SDC expansion, and no free catalysts in cand, Move 25 v2b already checked it! */
    if (!odc_used && n_sdc_exp == 0 && n_csc == 0 && nl > 6) return 0;

    /* ==================== TIER 1: M >= 2 -> 1 (Exact Incompletely-Specified 1-LUT6) ==================== */
    if (nc >= 1) {
        int lim = (nc < max_cand_t1) ? nc : max_cand_t1;
        int kmax = (lim < 6) ? lim : 6;
        /* Fast exact check: if lim <= 6, test all lim vars at once! */
        if (lim <= 6) {
            const uint64_t *vars[6];
            for (int j = 0; j < lim; j++) vars[j] = kval[cand_kidx[j]];
            uint64_t ntt = 0;
            if (check_1lut_rec(0, lim, vars, nw, ON, OFF, 0, &ntt)) {
                int new_ins[6], new_k = lim, mh = 0;
                for (int j = 0; j < lim; j++) {
                    new_ins[j] = known[cand_kidx[j]];
                    if (is_free_cat[cand_kidx[j]] == 2) mh = 1;
                }
                trim_lut(&new_k, new_ins, &ntt);
                n->k[r] = new_k; n->tt[r] = ntt;
                for (int j = 0; j < new_k; j++) n->ins[r*6 + j] = new_ins[j];
                for (int t = 0; t < nm; t++) sc->touched[mffc[t]] = 1;
                for (int j = 0; j < new_k; j++) sc->touched[new_ins[j]] = 1;
                for (int p = n->fo_off[r]; p < n->fo_off[r+1]; p++) sc->touched[n->fo_list[p]] = 1;
                st->c_t1_1lut++;
                if (odc_used) st->c_odc_active++;
                if (mh) st->c_multihop_cat++;
                return 1;
            }
        } else {
            /* Enumerate 6-subsets of cand_kidx[0..lim-1] (lim <= 12 -> C(12,6) = 924!) */
            int idx[6];
            for (int i0 = 0; i0 < lim - 5; i0++) { idx[0] = i0;
            for (int i1 = i0+1; i1 < lim - 4; i1++) { idx[1] = i1;
            for (int i2 = i1+1; i2 < lim - 3; i2++) { idx[2] = i2;
            for (int i3 = i2+1; i3 < lim - 2; i3++) { idx[3] = i3;
            for (int i4 = i3+1; i4 < lim - 1; i4++) { idx[4] = i4;
            for (int i5 = i4+1; i5 < lim;     i5++) { idx[5] = i5;
                const uint64_t *vars[6];
                for (int j = 0; j < 6; j++) vars[j] = kval[cand_kidx[idx[j]]];
                uint64_t ntt = 0;
                if (check_1lut_rec(0, 6, vars, nw, ON, OFF, 0, &ntt)) {
                    int new_ins[6], new_k = 6, mh = 0;
                    for (int j = 0; j < 6; j++) {
                        new_ins[j] = known[cand_kidx[idx[j]]];
                        if (is_free_cat[cand_kidx[idx[j]]] == 2) mh = 1;
                    }
                    trim_lut(&new_k, new_ins, &ntt);
                    n->k[r] = new_k; n->tt[r] = ntt;
                    for (int j = 0; j < new_k; j++) n->ins[r*6 + j] = new_ins[j];
                    for (int t = 0; t < nm; t++) sc->touched[mffc[t]] = 1;
                    for (int j = 0; j < new_k; j++) sc->touched[new_ins[j]] = 1;
                    for (int p = n->fo_off[r]; p < n->fo_off[r+1]; p++) sc->touched[n->fo_list[p]] = 1;
                    st->c_t1_1lut++;
                    if (odc_used) st->c_odc_active++;
                    if (mh) st->c_multihop_cat++;
                    return 1;
                }
            }}}}}}
        }
        (void)kmax;
    }

    /* ==================== TIER 2: M >= 3 -> 2 (Exact Bipartite IS-ND-ACD!) ==================== */
    if (mffc_lut_cnt < 3) return 0;

    /* Extract compact care-row lists */
    uint16_t row_on[2048], row_off[2048];
    int n_on = 0, n_off = 0;
    for (int w = 0; w < nw; w++) {
        uint64_t t = ON[w];
        while (t) { int b = __builtin_ctzll(t); t &= t - 1; row_on[n_on++] = (uint16_t)(w * 64 + b); }
        t = OFF[w];
        while (t) { int b = __builtin_ctzll(t); t &= t - 1; row_off[n_off++] = (uint16_t)(w * 64 + b); }
    }

    /* Candidate pool for Tier 2 (cap at max_cand_t2 <= 10 so C(10,5) = 252!) */
    int nc2 = (nc < max_cand_t2) ? nc : max_cand_t2;
    if (nc2 <= 6) return 0;

    /* Pre-extract per-candidate bit values at care rows (fast indexing!) */
    int n_rows = 1 << nu;
    int max_arr_H = depth_mode ? (allow_burn ? req_r - 2 : arr_r - 2) : 1000000;
    /* Note: B variables feed H(B) so arr[b] <= max_arr_H; F variables feed G(F,h) so arr[f] <= cand_lim_arr! */
    int can_be_B[12];
    for (int i = 0; i < nc2; i++) can_be_B[i] = (n->arr[known[cand_kidx[i]]] <= max_arr_H);

    /* Choose Free set F of size nf = min(5, nc2 - 1), and Bound set B from remaining + 0..1 shared from F */
    int nf = (nc2 >= 7) ? 5 : (nc2 - 2);
    if (nf > 5) nf = 5;
    if (nf < 2) nf = 2;

    /* Enumerate F subsets of size nf via Gosper's hack */
    int f_mask = (1 << nf) - 1;
    int lim_mask = 1 << nc2;
    uint8_t f_on[2048], f_off[2048], b_of_row[2048];

    while (f_mask < lim_mask) {
        int F_idx[5], B_base[10], n_bb = 0, fi = 0;
        int bb_ok = 1;
        for (int i = 0; i < nc2; i++) {
            if ((f_mask >> i) & 1) F_idx[fi++] = i;
            else {
                if (!can_be_B[i]) { bb_ok = 0; break; }
                B_base[n_bb++] = i;
            }
        }
        if (bb_ok && n_bb >= 1 && n_bb <= 6) {
            /* Compute f_on[] and f_off[] once for this F! */
            for (int i = 0; i < n_on; i++) {
                int r0 = row_on[i], w = r0 >> 6, bit = r0 & 63;
                uint8_t fv = 0;
                for (int j = 0; j < nf; j++)
                    if ((kval[cand_kidx[F_idx[j]]][w] >> bit) & 1ULL) fv |= (uint8_t)(1u << j);
                f_on[i] = fv;
            }
            for (int i = 0; i < n_off; i++) {
                int r0 = row_off[i], w = r0 >> 6, bit = r0 & 63;
                uint8_t fv = 0;
                for (int j = 0; j < nf; j++)
                    if ((kval[cand_kidx[F_idx[j]]][w] >> bit) & 1ULL) fv |= (uint8_t)(1u << j);
                f_off[i] = fv;
            }
            /* Compute base b_of_row[] for B_base */
            for (int i = 0; i < n_on; i++) {
                int r0 = row_on[i], w = r0 >> 6, bit = r0 & 63;
                uint8_t bv = 0;
                for (int j = 0; j < n_bb; j++)
                    if ((kval[cand_kidx[B_base[j]]][w] >> bit) & 1ULL) bv |= (uint8_t)(1u << j);
                b_of_row[r0] = bv;
            }
            for (int i = 0; i < n_off; i++) {
                int r0 = row_off[i], w = r0 >> 6, bit = r0 & 63;
                uint8_t bv = 0;
                for (int j = 0; j < n_bb; j++)
                    if ((kval[cand_kidx[B_base[j]]][w] >> bit) & 1ULL) bv |= (uint8_t)(1u << j);
                b_of_row[r0] = bv;
            }

            /* Try B = B_base (disjoint) AND B = B_base U {F_idx[sh]} (non-disjoint shared var!) */
            int max_sh = (n_bb < 6) ? nf : 0;
            for (int sh = -1; sh < max_sh; sh++) {
                int B_idx[6], nb_v = n_bb;
                memcpy(B_idx, B_base, (size_t)n_bb * sizeof(int));
                if (sh >= 0) {
                    if (!can_be_B[F_idx[sh]]) continue;
                    B_idx[nb_v++] = F_idx[sh];
                    int ki_sh = cand_kidx[F_idx[sh]];
                    uint8_t sbit = (uint8_t)(1u << n_bb);
                    for (int i = 0; i < n_on; i++) {
                        int r0 = row_on[i];
                        if ((kval[ki_sh][r0 >> 6] >> (r0 & 63)) & 1ULL) b_of_row[r0] |= sbit;
                        else b_of_row[r0] &= (uint8_t)~sbit;
                    }
                    for (int i = 0; i < n_off; i++) {
                        int r0 = row_off[i];
                        if ((kval[ki_sh][r0 >> 6] >> (r0 & 63)) & 1ULL) b_of_row[r0] |= sbit;
                        else b_of_row[r0] &= (uint8_t)~sbit;
                    }
                }
                uint64_t h_tt = 0, g_tt = 0;
                if (check_bipartite_acd(n_on, row_on, f_on, n_off, row_off, f_off,
                                        b_of_row, nb_v, nf, &h_tt, &g_tt)) {
                    /* Commit H(B) + G(F, h)!! */
                    int h_ins[6], h_k = nb_v, mh = 0;
                    for (int j = 0; j < nb_v; j++) {
                        h_ins[j] = known[cand_kidx[B_idx[j]]];
                        if (is_free_cat[cand_kidx[B_idx[j]]] == 2) mh = 1;
                    }
                    trim_lut(&h_k, h_ins, &h_tt);
                    int h_id = cnet_new_node(n);
                    scratch_ensure(sc, n->stab.count + 2);
                    n->has_lut[h_id] = 1; n->k[h_id] = h_k; n->tt[h_id] = h_tt;
                    for (int j = 0; j < h_k; j++) n->ins[h_id*6 + j] = h_ins[j];

                    int g_ins[6], g_k = nf + 1;
                    for (int j = 0; j < nf; j++) {
                        g_ins[j] = known[cand_kidx[F_idx[j]]];
                        if (is_free_cat[cand_kidx[F_idx[j]]] == 2) mh = 1;
                    }
                    g_ins[nf] = h_id;
                    trim_lut(&g_k, g_ins, &g_tt);
                    n->k[r] = g_k; n->tt[r] = g_tt;
                    for (int j = 0; j < g_k; j++) n->ins[r*6 + j] = g_ins[j];

                    for (int t = 0; t < nm; t++) sc->touched[mffc[t]] = 1;
                    sc->touched[h_id] = 1;
                    for (int j = 0; j < h_k; j++) sc->touched[h_ins[j]] = 1;
                    for (int j = 0; j < g_k; j++) sc->touched[g_ins[j]] = 1;
                    for (int p = n->fo_off[r]; p < n->fo_off[r+1]; p++) sc->touched[n->fo_list[p]] = 1;
                    st->c_t2_biacd++;
                    if (odc_used) st->c_odc_active++;
                    if (mh) st->c_multihop_cat++;
                    return 1;
                }
                if (sh >= 0) {
                    /* Restore b_of_row top bit */
                    uint8_t clr = (uint8_t)~(1u << n_bb);
                    for (int i = 0; i < n_on; i++) b_of_row[row_on[i]] &= clr;
                    for (int i = 0; i < n_off; i++) b_of_row[row_off[i]] &= clr;
                }
            }
        }
        /* Next subset of size nf */
        int c = f_mask & -f_mask;
        int r2 = f_mask + c;
        f_mask = (((r2 ^ f_mask) >> 2) / c) | r2;
    }
    (void)n_rows;
    return 0;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 10, max_c1 = 12, max_c2 = 10;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i+1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i+1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i+1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i+1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-c1") == 0 && i+1 < argc) max_c1 = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-c2") == 0 && i+1 < argc) max_c2 = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds N]\n", argv[0]);
        return 1;
    }
    init_var_masks();
    double t0 = now_sec();
    CNet net; cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) { fprintf(stderr, "Failed to read %s\n", in_p); return 1; }
    cnet_rebuild(&net);
    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;
    Scratch sc; scratch_init(&sc, net.stab.count + 1024);
    Stats st; memset(&st, 0, sizeof(st));

    int tot_hits = 0;
    for (int rd = 0; rd < rounds; rd++) {
        int hits = 0;
        memset(sc.touched, 0, (size_t)net.stab.count);
        /* Phase A: Zero-Burn-First across entire netlist */
        for (int i = net.n_topo - 1; i >= 0; i--) {
            int r = net.topo[i];
            if (try_root_m31(&net, &sc, r, depth_mode, 0, max_c1, max_c2, &st)) hits++;
        }
        /* Phase B (depth mode only): if Phase A exhausted, allow 1 slack-burning wave */
        if (hits == 0 && depth_mode) {
            memset(sc.touched, 0, (size_t)net.stab.count);
            for (int i = net.n_topo - 1; i >= 0; i--) {
                int r = net.topo[i];
                if (try_root_m31(&net, &sc, r, depth_mode, 1, max_c1, max_c2, &st)) {
                    hits++;
                    break; /* rebuild req[] immediately after slack-burning move! */
                }
            }
        }
        if (hits == 0) break;
        tot_hits += hits;
        cnet_rebuild(&net);
        scratch_ensure(&sc, net.stab.count + 1024);
    }

    int e1 = 0, l1 = cnet_stats(&net, &e1), lev1 = net.max_lev;
    cnet_write_blif(&net, out_p);
    double dt = now_sec() - t0;
    printf("[MOVE31v2-ISACD] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dLev=%+d dEdge=%+d | hits=%d (t0c=%d t0w=%d t1=%d t2bi=%d | odc=%d mh=%d) | %.2fs\n",
           l0, lev0, e0, l1, lev1, e1, l1-l0, lev1-lev0, e1-e0, tot_hits,
           st.c_t0_const, st.c_t0_wire, st.c_t1_1lut, st.c_t2_biacd, st.c_odc_active, st.c_multihop_cat, dt);
    scratch_free(&sc);
    cnet_free(&net);
    return 0;
}
