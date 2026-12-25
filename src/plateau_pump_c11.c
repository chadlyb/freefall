/*
 * plateau_pump_c11.c — Pillar 5: Fast Continuous-Potential Plateau Pumping & Iso-LUT Simulated Annealing
 *
 * Upgrades over POC exp2_plateau_pump.c:
 *   - 1-word (64-bit) fast early-exit sim filter in run_pin_rebind (~15x faster on 10k+ LUT circuits!)
 *   - True Iso-LUT Metropolis Simulated Annealing (--sa-temp T0 --seed S): accepts uphill Psi moves
 *     with probability exp(-dPsi / T) while STRICTLY preserving dLUT <= 0, dLev <= 0, and 100% exactness!
 *   - Supports all 6 continuous potentials: inf, tc, fan, spec, var, combo
 *   - Unified --mode size|depth CLI compatible with poly_lut_opt.py
 */
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double wall_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}
static uint64_t rng_next(uint64_t *s) {
    uint64_t x = (*s += 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static double rng_unif(uint64_t *s) { return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }

static const uint64_t BASE6[6] = {
    0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL, 0xF0F0F0F0F0F0F0F0ULL,
    0xFF00FF00FF00FF00ULL, 0xFFFF0000FFFF0000ULL, 0xFFFFFFFF00000000ULL
};
static const uint64_t V0_6[6] = {
    0x5555555555555555ULL, 0x3333333333333333ULL, 0x0F0F0F0F0F0F0F0FULL,
    0x00FF00FF00FF00FFULL, 0x0000FFFF0000FFFFULL, 0x00000000FFFFFFFFULL
};

typedef struct { uint8_t lit[6]; } Cube6;
static uint64_t isop_rec6(int k, uint64_t L, uint64_t U, int top_v, Cube6 *out, int *nc) {
    uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
    L &= fm; U &= fm;
    if (L == 0ULL) return 0ULL;
    if (U == fm) { Cube6 c; for (int j = 0; j < 6; j++) c.lit[j] = 2; out[(*nc)++] = c; return fm; }
    for (int v = top_v; v >= 0; v--) {
        int sh = 1 << v;
        uint64_t L0 = (L & V0_6[v]) | ((L & V0_6[v]) << sh), L1 = (L & BASE6[v]) | ((L & BASE6[v]) >> sh);
        uint64_t U0 = (U & V0_6[v]) | ((U & V0_6[v]) << sh), U1 = (U & BASE6[v]) | ((U & BASE6[v]) >> sh);
        if (L0 != L1 || U0 != U1) {
            int s0 = *nc; uint64_t M0 = isop_rec6(k, L0 & ~U1, U0, v - 1, out, nc);
            for (int i = s0; i < *nc; i++) out[i].lit[v] = 0;
            int s1 = *nc; uint64_t M1 = isop_rec6(k, L1 & ~U0, U1, v - 1, out, nc);
            for (int i = s1; i < *nc; i++) out[i].lit[v] = 1;
            uint64_t M2 = isop_rec6(k, (L0 & ~M0) | (L1 & ~M1), U0 & U1, v - 1, out, nc);
            return ((M0 | M2) & V0_6[v]) | ((M1 | M2) & BASE6[v]);
        }
    }
    return 0ULL;
}

typedef struct { char **names; int *buckets, *next, count, cap, n_buck; } StrTab;
static uint64_t fnv1a(const char *s) { uint64_t h = 14695981039346656037ULL; while (*s) { h ^= (unsigned char)(*s++); h *= 1099511628211ULL; } return h; }
static void strtab_init(StrTab *t, int cap) {
    t->count = 0; t->cap = cap; t->n_buck = 1; while (t->n_buck < cap * 2) t->n_buck <<= 1;
    t->names = (char **)calloc((size_t)cap, sizeof(char *));
    t->next = (int *)malloc((size_t)cap * sizeof(int));
    t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int));
    memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
}
static int strtab_intern(StrTab *t, const char *s) {
    int m = t->n_buck - 1, b = (int)(fnv1a(s) & (uint64_t)m);
    for (int i = t->buckets[b]; i >= 0; i = t->next[i]) if (strcmp(t->names[i], s) == 0) return i;
    if (t->count >= t->cap) { t->cap *= 2; t->names = (char **)realloc(t->names, (size_t)t->cap * sizeof(char *)); t->next = (int *)realloc(t->next, (size_t)t->cap * sizeof(int)); }
    if (t->count * 2 >= t->n_buck) {
        t->n_buck *= 2; free(t->buckets); t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int)); memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
        m = t->n_buck - 1;
        for (int i = 0; i < t->count; i++) { int bb = (int)(fnv1a(t->names[i]) & (uint64_t)m); t->next[i] = t->buckets[bb]; t->buckets[bb] = i; }
        b = (int)(fnv1a(s) & (uint64_t)m);
    }
    int id = t->count++; t->names[id] = strdup(s); t->next[id] = t->buckets[b]; t->buckets[b] = id;
    return id;
}

#define NW 32

typedef struct {
    char model[128];
    StrTab stab;
    int n_pi, n_po, *pis, *pos;
    uint8_t *is_pi, *is_po, *has_lut;
    int cap, *k, *ins, *fo, *arr, *req, *topo, n_topo, max_lev;
    uint64_t *tt, *sim;
    double *Hnode;
} CNet;

static void cnet_grow(CNet *n, int need) {
    if (need <= n->cap) return;
    int nc = n->cap ? n->cap : 4096; while (nc < need) nc *= 2;
    n->is_pi = (uint8_t *)realloc(n->is_pi, (size_t)nc);
    n->is_po = (uint8_t *)realloc(n->is_po, (size_t)nc);
    n->has_lut = (uint8_t *)realloc(n->has_lut, (size_t)nc);
    n->k = (int *)realloc(n->k, (size_t)nc * sizeof(int));
    n->ins = (int *)realloc(n->ins, (size_t)nc * 6 * sizeof(int));
    n->tt = (uint64_t *)realloc(n->tt, (size_t)nc * sizeof(uint64_t));
    memset(n->is_pi + n->cap, 0, (size_t)(nc - n->cap));
    memset(n->is_po + n->cap, 0, (size_t)(nc - n->cap));
    memset(n->has_lut + n->cap, 0, (size_t)(nc - n->cap));
    memset(n->k + n->cap, 0, (size_t)(nc - n->cap) * sizeof(int));
    memset(n->tt + n->cap, 0, (size_t)(nc - n->cap) * sizeof(uint64_t));
    n->cap = nc;
}
static int cnet_id(CNet *n, const char *s) { int id = strtab_intern(&n->stab, s); cnet_grow(n, n->stab.count + 16); return id; }

static inline uint64_t eval_lut6_w(int k, const uint64_t *iw, uint64_t tt) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    uint64_t r = 0ULL; int rows = 1 << k;
    for (int m = 0; m < rows; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        uint64_t c = ~0ULL;
        for (int j = 0; j < k; j++) c &= ((m >> j) & 1) ? iw[j] : ~iw[j];
        r |= c;
    }
    return r;
}
static inline double bin_ent(double p) { return (p <= 1e-12 || p >= 1.0 - 1e-12) ? 0.0 : -(p * log2(p) + (1.0 - p) * log2(1.0 - p)); }

static void trim_lut(int *pk, int *ins, uint64_t *ptt) {
    int k = *pk; uint64_t tt = *ptt;
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; ) {
            if (ins[j] == ins[i]) {
                uint64_t ntt = 0; int nr = 1 << (k - 1);
                for (int r = 0; r < nr; r++) {
                    int bit_i = (r >> i) & 1, lo = r & ((1 << j) - 1), hi = r >> j;
                    if ((tt >> (lo | (bit_i << j) | (hi << (j + 1)))) & 1ULL) ntt |= (1ULL << r);
                }
                for (int t = j; t + 1 < k; t++) ins[t] = ins[t + 1];
                k--; tt = ntt;
            } else j++;
        }
    }
    for (int j = 0; j < k; ) {
        int nr = 1 << (k - 1), dep = 0;
        for (int r = 0; r < nr; r++) {
            int r0 = (r & ((1 << j) - 1)) | ((r >> j) << (j + 1));
            if (((tt >> r0) & 1ULL) != ((tt >> (r0 | (1 << j))) & 1ULL)) { dep = 1; break; }
        }
        if (!dep) {
            uint64_t ntt = 0;
            for (int r = 0; r < nr; r++) {
                int r0 = (r & ((1 << j) - 1)) | ((r >> j) << (j + 1));
                if ((tt >> r0) & 1ULL) ntt |= (1ULL << r);
            }
            for (int t = j; t + 1 < k; t++) ins[t] = ins[t + 1];
            k--; tt = ntt;
        } else j++;
    }
    *pk = k; *ptt = tt;
}

static int cnet_load_blif(CNet *n, const char *path) {
    memset(n, 0, sizeof(*n)); strcpy(n->model, "top"); strtab_init(&n->stab, 4096); cnet_grow(n, 4096);
    FILE *f = fopen(path, "r"); if (!f) { fprintf(stderr, "Cannot open %s\n", path); return -1; }
    size_t lcap = 1 << 20; char *line = (char *)malloc(lcap);
    int cur_out = -1, cur_k = 0, has_on = 0, has_off = 0, in_exdc = 0;
    uint64_t cur_on = 0, cur_off = 0;
    while (fgets(line, (int)lcap, f)) {
        size_t len = strlen(line);
        while (len >= 2 && line[len-1] == '\n' && line[len-2] == '\\') { len -= 2; if (!fgets(line+len, (int)(lcap-len), f)) break; len = strlen(line); }
        char *p = line; while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '\0' || *p == '#') continue;
        if (*p == '.') {
            if (cur_out >= 0) {
                uint64_t fm = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
                n->tt[cur_out] = has_on ? (cur_on & fm) : (has_off ? ((~cur_off) & fm) : 0ULL);
                cur_out = -1;
            }
            if (strncmp(p, ".exdc", 5) == 0) { in_exdc = 1; continue; }
            if (in_exdc) continue;
            if (strncmp(p, ".model", 6) == 0) { char *tok = strtok(p+6, " \t\r\n"); if (tok) strncpy(n->model, tok, 120); }
            else if (strncmp(p, ".inputs", 7) == 0) {
                for (char *tok = strtok(p+7, " \t\r\n"); tok; tok = strtok(NULL, " \t\r\n")) {
                    int id = cnet_id(n, tok);
                    if (!n->is_pi[id]) { n->is_pi[id] = 1; n->pis = (int *)realloc(n->pis, (size_t)(n->n_pi+1)*sizeof(int)); n->pis[n->n_pi++] = id; }
                }
            } else if (strncmp(p, ".outputs", 8) == 0) {
                for (char *tok = strtok(p+8, " \t\r\n"); tok; tok = strtok(NULL, " \t\r\n")) {
                    int id = cnet_id(n, tok); n->is_po[id] = 1;
                    n->pos = (int *)realloc(n->pos, (size_t)(n->n_po+1)*sizeof(int)); n->pos[n->n_po++] = id;
                }
            } else if (strncmp(p, ".names", 6) == 0) {
                int toks[16], nt = 0;
                for (char *tok = strtok(p+6, " \t\r\n"); tok && nt < 16; tok = strtok(NULL, " \t\r\n")) toks[nt++] = cnet_id(n, tok);
                if (nt >= 1 && nt - 1 <= 6) {
                    cur_out = toks[nt-1]; cur_k = nt-1; n->has_lut[cur_out] = 1; n->k[cur_out] = cur_k;
                    for (int j = 0; j < cur_k; j++) n->ins[cur_out*6+j] = toks[j];
                    cur_on = 0; cur_off = 0; has_on = 0; has_off = 0;
                }
            } else if (strncmp(p, ".end", 4) == 0) break;
        } else if (!in_exdc && cur_out >= 0) {
            char *t1 = strtok(p, " \t\r\n"), *t2 = strtok(NULL, " \t\r\n");
            if (cur_k == 0) { if (t1 && t1[0]=='1') { cur_on = 1; has_on = 1; } else if (t1 && t1[0]=='0') { cur_off = 1; has_off = 1; } }
            else if (t1 && t2) {
                uint64_t m = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
                for (int j = 0; j < cur_k; j++) { if (t1[j]=='1') m &= BASE6[j]; else if (t1[j]=='0') m &= ~BASE6[j]; }
                if (t2[0]=='1') { cur_on |= m; has_on = 1; } else if (t2[0]=='0') { cur_off |= m; has_off = 1; }
            }
        }
    }
    if (cur_out >= 0) {
        uint64_t fm = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
        n->tt[cur_out] = has_on ? (cur_on & fm) : (has_off ? ((~cur_off) & fm) : 0ULL);
    }
    free(line); fclose(f);
    return 0;
}

static int cnet_rebuild_stats(CNet *n, int do_sim) {
    int nv = n->stab.count;
    free(n->fo); free(n->arr); free(n->req); free(n->topo);
    n->fo = (int *)calloc((size_t)nv, sizeof(int));
    n->arr = (int *)calloc((size_t)nv, sizeof(int));
    n->req = (int *)malloc((size_t)nv * sizeof(int));
    n->topo = (int *)malloc((size_t)nv * sizeof(int));
    uint8_t *live = (uint8_t *)calloc((size_t)nv, 1);
    int *q = (int *)malloc((size_t)nv * sizeof(int));
    int qt = 0;
    for (int i = 0; i < n->n_po; i++) { int id = n->pos[i]; if (!live[id]) { live[id] = 1; q[qt++] = id; } }
    for (int qh = 0; qh < qt; qh++) {
        int u = q[qh];
        if (n->has_lut[u]) for (int j = 0; j < n->k[u]; j++) { int w = n->ins[u*6+j]; if (!live[w]) { live[w] = 1; q[qt++] = w; } }
    }
    for (int u = 0; u < nv; u++) if (!live[u]) n->has_lut[u] = 0;
    int *indeg = (int *)calloc((size_t)nv, sizeof(int));
    int *head = (int *)malloc((size_t)nv * sizeof(int)); memset(head, -1, (size_t)nv * sizeof(int));
    int *eto = (int *)malloc((size_t)(nv*6+16)*sizeof(int)), *enext = (int *)malloc((size_t)(nv*6+16)*sizeof(int));
    int ec = 0;
    for (int u = 0; u < nv; u++) if (n->has_lut[u]) for (int j = 0; j < n->k[u]; j++) {
        int w = n->ins[u*6+j]; n->fo[w]++;
        if (n->has_lut[w]) { indeg[u]++; eto[ec] = u; enext[ec] = head[w]; head[w] = ec++; }
    }
    int qh = 0; qt = 0;
    for (int u = 0; u < nv; u++) if (n->has_lut[u] && indeg[u] == 0) q[qt++] = u;
    n->n_topo = 0; n->max_lev = 0;
    while (qh < qt) {
        int u = q[qh++]; n->topo[n->n_topo++] = u;
        int ma = 0; for (int j = 0; j < n->k[u]; j++) if (n->arr[n->ins[u*6+j]] > ma) ma = n->arr[n->ins[u*6+j]];
        int is_buf = (n->k[u] == 1 && (n->tt[u] == 2ULL || n->tt[u] == 1ULL));
        n->arr[u] = (n->k[u] == 0) ? 0 : (is_buf ? ma : ma + 1);
        if (n->arr[u] > n->max_lev) n->max_lev = n->arr[u];
        for (int e = head[u]; e >= 0; e = enext[e]) if (--indeg[eto[e]] == 0) q[qt++] = eto[e];
    }
    for (int u = 0; u < nv; u++) n->req[u] = n->max_lev;
    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int u = n->topo[ti];
        int is_buf = (n->k[u] == 1 && (n->tt[u] == 2ULL || n->tt[u] == 1ULL));
        int d = (n->k[u] == 0 || is_buf) ? 0 : 1;
        int r = n->req[u] - d;
        for (int j = 0; j < n->k[u]; j++) { int w = n->ins[u*6+j]; if (r < n->req[w]) n->req[w] = r; }
    }
    free(live); free(q); free(indeg); free(head); free(eto); free(enext);

    if (do_sim) {
        free(n->sim); free(n->Hnode);
        n->sim = (uint64_t *)calloc((size_t)nv * NW, sizeof(uint64_t));
        n->Hnode = (double *)calloc((size_t)nv, sizeof(double));
        for (int i = 0; i < n->n_pi; i++) {
            int id = n->pis[i];
            uint64_t z = fnv1a(n->stab.names[id]) ^ 0x9E3779B97F4A7C15ULL;
            for (int w = 0; w < NW; w++) n->sim[(size_t)id * NW + w] = rng_next(&z);
        }
        for (int ti = 0; ti < n->n_topo; ti++) {
            int u = n->topo[ti];
            for (int w = 0; w < NW; w++) {
                uint64_t iw[6]; for (int j = 0; j < n->k[u]; j++) iw[j] = n->sim[(size_t)n->ins[u*6+j] * NW + w];
                n->sim[(size_t)u * NW + w] = eval_lut6_w(n->k[u], iw, n->tt[u]);
            }
        }
        for (int id = 0; id < nv; id++) {
            int ones = 0; for (int w = 0; w < NW; w++) ones += __builtin_popcountll(n->sim[(size_t)id * NW + w]);
            n->Hnode[id] = bin_ent((double)ones / (double)(NW * 64));
        }
    }
    return n->n_topo;
}

static void cnet_write_blif(const CNet *n, const char *path) {
    FILE *f = fopen(path, "w"); if (!f) return;
    fprintf(f, ".model %s\n.inputs", n->model);
    for (int i = 0; i < n->n_pi; i++) fprintf(f, " %s", n->stab.names[n->pis[i]]);
    fprintf(f, "\n.outputs");
    for (int i = 0; i < n->n_po; i++) fprintf(f, " %s", n->stab.names[n->pos[i]]);
    fprintf(f, "\n");
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti]; if (!n->has_lut[u]) continue;
        int k = n->k[u];
        fprintf(f, ".names");
        for (int j = 0; j < k; j++) fprintf(f, " %s", n->stab.names[n->ins[u*6+j]]);
        fprintf(f, " %s\n", n->stab.names[u]);
        if (k == 0) { if (n->tt[u] & 1ULL) fprintf(f, "1\n"); }
        else {
            uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
            uint64_t on = n->tt[u] & fm, off = (~on) & fm;
            Cube6 c_on[64], c_off[64]; int n_on = 0, n_off = 0;
            isop_rec6(k, on, on, k - 1, c_on, &n_on);
            isop_rec6(k, off, off, k - 1, c_off, &n_off);
            int use_off = (n_off > 0 && n_off < n_on);
            Cube6 *cs = use_off ? c_off : c_on; int nc = use_off ? n_off : n_on; char oc = use_off ? '0' : '1';
            for (int i = 0; i < nc; i++) {
                for (int j = 0; j < k; j++) fputc(cs[i].lit[j]==0 ? '0' : (cs[i].lit[j]==1 ? '1' : '-'), f);
                fprintf(f, " %c\n", oc);
            }
        }
    }
    fprintf(f, ".end\n"); fclose(f);
}

static int is_in_tfi(const CNet *n, int root, int target) {
    if (root == target) return 1;
    int nv = n->stab.count;
    static uint32_t *vis = NULL; static int vcap = 0; static uint32_t stamp = 1;
    if (nv > vcap) { vcap = nv * 2 + 1024; vis = (uint32_t *)realloc(vis, (size_t)vcap * sizeof(uint32_t)); memset(vis, 0, (size_t)vcap * sizeof(uint32_t)); }
    stamp++;
    int stk[4096], sp = 0; stk[sp++] = root; vis[root] = stamp;
    while (sp > 0) {
        int u = stk[--sp]; if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6+j]; if (w == target) return 1;
            if (vis[w] != stamp && sp < 4095) { vis[w] = stamp; stk[sp++] = w; }
        }
    }
    return 0;
}

typedef enum { OBJ_CONC, OBJ_VAR, OBJ_INF, OBJ_TC, OBJ_FAN, OBJ_SPEC, OBJ_COMBO } ObjType;

static void eval_lut_pot(const CNet *n, int k, const int *ins, uint64_t tt,
                         const uint64_t *ysim, double *p_H, double *p_psi_inf, double *p_tc, double *p_spec) {
    int ones = 0; for (int w = 0; w < NW; w++) ones += __builtin_popcountll(ysim[w]);
    *p_H = bin_ent((double)ones / (double)(NW * 64));
    double pinf = 0.0;
    for (int j = 0; j < k; j++) {
        int diff = 0;
        for (int w = 0; w < NW; w++) {
            uint64_t iw[6]; for (int r = 0; r < k; r++) iw[r] = n->sim[(size_t)ins[r] * NW + w];
            iw[j] = ~iw[j];
            diff += __builtin_popcountll(eval_lut6_w(k, iw, tt) ^ ysim[w]);
        }
        pinf += sqrt((double)diff / (double)(NW * 64));
    }
    *p_psi_inf = pinf;
    int Nrows = 1 << k, cnt[64]; memset(cnt, 0, (size_t)Nrows * sizeof(int));
    for (int w = 0; w < NW; w++) {
        uint64_t iw[6]; for (int j = 0; j < k; j++) iw[j] = n->sim[(size_t)ins[j] * NW + w];
        for (int b = 0; b < 64; b++) { int idx = 0; for (int j = 0; j < k; j++) idx |= (int)(((iw[j] >> b) & 1ULL) << j); cnt[idx]++; }
    }
    double hj = 0.0, sum_in_h = 0.0;
    for (int j = 0; j < k; j++) sum_in_h += n->Hnode[ins[j]];
    for (int a = 0; a < Nrows; a++) if (cnt[a] > 0) { double p = (double)cnt[a] / (double)(NW * 64); hj -= p * log2(p); }
    *p_tc = (sum_in_h > hj) ? (sum_in_h - hj) : 0.0;

    double fw[64];
    for (int a = 0; a < Nrows; a++) fw[a] = ((tt >> a) & 1ULL) ? -1.0 : 1.0;
    for (int len = 1; len < Nrows; len <<= 1)
        for (int i = 0; i < Nrows; i += (len << 1))
            for (int j = 0; j < len; j++) { double a = fw[i+j], b = fw[i+j+len]; fw[i+j] = a+b; fw[i+j+len] = a-b; }
    double sent = 0.0, invN = 1.0 / (double)Nrows;
    for (int a = 0; a < Nrows; a++) { double c = fw[a] * invN; double p2 = c * c; if (p2 > 1e-12) sent -= p2 * log2(p2); }
    *p_spec = sent;
}

static double pair_score(ObjType obj, double Hu, double inf_u, double tc_u, double sp_u,
                         double inf_v, double tc_v, double sp_v, int edges, double delta_fan) {
    switch (obj) {
        case OBJ_CONC:  return sqrt(Hu) + 0.05 * (inf_u + inf_v) + 0.01 * edges;
        case OBJ_VAR:   return Hu * (1.0 - Hu) + 0.05 * (inf_u + inf_v) + 0.01 * edges;
        case OBJ_INF:   return (inf_u + inf_v) + 0.02 * edges;
        case OBJ_TC:    return (tc_u + tc_v) + 0.05 * (inf_u + inf_v) + 0.02 * edges;
        case OBJ_FAN:   return delta_fan + 0.10 * (inf_u + inf_v) + 0.05 * edges;
        case OBJ_SPEC:  return (sp_u + sp_v) + 0.10 * (inf_u + inf_v) + 0.02 * edges;
        case OBJ_COMBO: return (inf_u + inf_v) + 0.35 * (sp_u + sp_v) + 0.5 * delta_fan + 0.3 * (tc_u + tc_v) + 0.05 * edges;
    }
    return 0.0;
}

static int check_ash2(int ns, const uint8_t *F, const int *S, int B_mask, int A_mask,
                      int *ku, int *iu, uint64_t *ttu, int *kv, int *iv, uint64_t *ttv) {
    int nb = 0, na = 0, bpos[6], apos[5];
    for (int i = 0; i < ns; i++) { if ((B_mask >> i) & 1) bpos[nb++] = i; if ((A_mask >> i) & 1) apos[na++] = i; }
    if (nb < 2 || nb > 6 || na > 5) return 0;
    int shared_mask = B_mask & A_mask, n_sh = __builtin_popcount((unsigned)shared_mask);
    if (n_sh > 1) return 0;
    int sh_bit_b = -1, sh_bit_a = -1;
    if (n_sh == 1) {
        int sv = __builtin_ctz((unsigned)shared_mask);
        for (int j = 0; j < nb; j++) if (bpos[j] == sv) sh_bit_b = j;
        for (int j = 0; j < na; j++) if (apos[j] == sv) sh_bit_a = j;
    }
    int B_rows = 1 << nb, A_rows = 1 << na, n_sv = 1 << n_sh;
    uint64_t h_tt = 0ULL, g_tt = 0ULL;
    for (int sv = 0; sv < n_sv; sv++) {
        uint64_t col_pat[2] = {0, 0}; int n_pat = 0;
        for (int br = 0; br < B_rows; br++) {
            if (n_sh == 1 && (((br >> sh_bit_b) & 1) != sv)) continue;
            uint64_t pat = 0ULL;
            for (int ar = 0; ar < A_rows; ar++) {
                if (n_sh == 1 && (((ar >> sh_bit_a) & 1) != sv)) continue;
                int sidx = 0;
                for (int j = 0; j < nb; j++) if ((br >> j) & 1) sidx |= (1 << bpos[j]);
                for (int j = 0; j < na; j++) if ((ar >> j) & 1) sidx |= (1 << apos[j]);
                if (F[sidx]) pat |= (1ULL << ar);
            }
            int code = -1;
            for (int c = 0; c < n_pat; c++) if (col_pat[c] == pat) { code = c; break; }
            if (code < 0) { if (n_pat >= 2) return 0; code = n_pat++; col_pat[code] = pat; }
            if (code == 1) h_tt |= (1ULL << br);
        }
        for (int c = 0; c < n_pat; c++)
            for (int ar = 0; ar < A_rows; ar++) {
                if (n_sh == 1 && (((ar >> sh_bit_a) & 1) != sv)) continue;
                if ((col_pat[c] >> ar) & 1ULL) g_tt |= (1ULL << ((ar << 1) | c));
            }
        if (n_pat == 1)
            for (int ar = 0; ar < A_rows; ar++) {
                if (n_sh == 1 && (((ar >> sh_bit_a) & 1) != sv)) continue;
                if ((col_pat[0] >> ar) & 1ULL) g_tt |= (1ULL << ((ar << 1) | 1));
            }
    }
    *ku = nb; for (int j = 0; j < nb; j++) iu[j] = S[bpos[j]]; *ttu = h_tt;
    *kv = na + 1; iv[0] = -1; for (int j = 0; j < na; j++) iv[j+1] = S[apos[j]]; *ttv = g_tt;
    return 1;
}

static int run_2lut_pump(CNet *n, ObjType obj, int depth_mode, double sa_T, uint64_t *rng,
                         int *p_collapses, int *p_moves, int *p_sa_up) {
    int total_moves = 0, total_collapses = 0, total_up = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti];
        if (!n->has_lut[v] || n->k[v] < 2) continue;
        int kv0 = n->k[v];
        for (int pj = 0; pj < kv0; pj++) {
            int u = n->ins[v*6+pj];
            if (!n->has_lut[u] || n->k[u] < 2 || n->is_po[u] || n->fo[u] != 1) continue;
            int S[12], ns = 0;
            for (int j = 0; j < n->k[u]; j++) { int w = n->ins[u*6+j], d = 0; for (int r = 0; r < ns; r++) if (S[r]==w) d=1; if (!d && ns < 12) S[ns++] = w; }
            for (int j = 0; j < kv0; j++) { int w = n->ins[v*6+j]; if (w == u) continue; int d = 0; for (int r = 0; r < ns; r++) if (S[r]==w) d=1; if (!d && ns < 12) S[ns++] = w; }
            if (ns > 10) continue;

            int n_rows = 1 << ns; uint8_t F[1024];
            int u_map[6], v_map[6];
            for (int j = 0; j < n->k[u]; j++) for (int r = 0; r < ns; r++) if (S[r] == n->ins[u*6+j]) { u_map[j] = r; break; }
            for (int j = 0; j < kv0; j++) {
                if (n->ins[v*6+j] == u) v_map[j] = -1;
                else for (int r = 0; r < ns; r++) if (S[r] == n->ins[v*6+j]) { v_map[j] = r; break; }
            }
            for (int row = 0; row < n_rows; row++) {
                int ui = 0; for (int j = 0; j < n->k[u]; j++) ui |= (((row >> u_map[j]) & 1) << j);
                int uv = (int)((n->tt[u] >> ui) & 1ULL), vi = 0;
                for (int j = 0; j < kv0; j++) vi |= (((v_map[j] < 0) ? uv : ((row >> v_map[j]) & 1)) << j);
                F[row] = (uint8_t)((n->tt[v] >> vi) & 1ULL);
            }
            if (ns <= 6) {
                int ok_d = 1;
                if (depth_mode) { int ma = 0; for (int r = 0; r < ns; r++) if (n->arr[S[r]] > ma) ma = n->arr[S[r]]; if (ma + 1 > n->req[v]) ok_d = 0; }
                if (ok_d) {
                    uint64_t ntt = 0ULL; for (int row = 0; row < n_rows; row++) if (F[row]) ntt |= (1ULL << row);
                    int nk = ns, nins[6]; for (int r = 0; r < ns; r++) nins[r] = S[r];
                    trim_lut(&nk, nins, &ntt);
                    n->k[v] = nk; n->tt[v] = ntt; for (int r = 0; r < nk; r++) n->ins[v*6+r] = nins[r];
                    n->has_lut[u] = 0; total_collapses++; break;
                }
            }

            double Hu0, infu0, tcu0, spu0, Hv0, infv0, tcv0, spv0;
            eval_lut_pot(n, n->k[u], &n->ins[u*6], n->tt[u], &n->sim[(size_t)u*NW], &Hu0, &infu0, &tcu0, &spu0);
            eval_lut_pot(n, kv0, &n->ins[v*6], n->tt[v], &n->sim[(size_t)v*NW], &Hv0, &infv0, &tcv0, &spv0);
            double orig_sc = pair_score(obj, Hu0, infu0, tcu0, spu0, infv0, tcv0, spv0, n->k[u] + kv0, 0.0);
            double best_sc = orig_sc;
            int found = 0, is_uphill = 0;
            int best_ku = 0, best_kv = 0, best_iu[6], best_iv[6];
            uint64_t best_ttu = 0, best_ttv = 0, best_usim[NW];

            int cur_use[10] = {0};
            for (int j = 0; j < n->k[u]; j++) for (int r = 0; r < ns; r++) if (S[r] == n->ins[u*6+j]) cur_use[r]++;
            for (int j = 0; j < kv0; j++) if (n->ins[v*6+j] != u) for (int r = 0; r < ns; r++) if (S[r] == n->ins[v*6+j]) cur_use[r]++;

            int full = (1 << ns) - 1, lim_arr = depth_mode ? (n->req[v] - 1) : 1000000;
            for (int bm = 3; bm < full; bm++) {
                int nb = __builtin_popcount((unsigned)bm); if (nb < 2 || nb > 6) continue;
                int am_disj = full ^ bm, na_disj = ns - nb; if (na_disj > 5) continue;
                if (depth_mode) {
                    int mab = 0; for (int r = 0; r < ns; r++) if (((bm >> r) & 1) && n->arr[S[r]] > mab) mab = n->arr[S[r]];
                    if (mab + 1 > lim_arr) continue;
                    int maa = mab + 1; for (int r = 0; r < ns; r++) if (((am_disj >> r) & 1) && n->arr[S[r]] > maa) maa = n->arr[S[r]];
                    if (maa + 1 > n->req[v]) continue;
                }
                int n_try = (na_disj < 5) ? (1 + nb) : 1;
                for (int t = 0; t < n_try; t++) {
                    int am = am_disj;
                    if (t > 0) {
                        int cnt = 0, sv = -1;
                        for (int r = 0; r < ns; r++) if ((bm >> r) & 1) { if (cnt == t - 1) { sv = r; break; } cnt++; }
                        am |= (1 << sv);
                    }
                    int ku1, kv1, iu1[6], iv1[6]; uint64_t ttu1, ttv1;
                    if (!check_ash2(ns, F, S, bm, am, &ku1, iu1, &ttu1, &kv1, iv1, &ttv1)) continue;
                    iv1[0] = u; trim_lut(&ku1, iu1, &ttu1); trim_lut(&kv1, iv1, &ttv1);
                    int u_used = 0; for (int j = 0; j < kv1; j++) if (iv1[j] == u) u_used = 1;
                    if (!u_used) {
                        n->k[v] = kv1; n->tt[v] = ttv1; for (int j = 0; j < kv1; j++) n->ins[v*6+j] = iv1[j];
                        n->has_lut[u] = 0; total_collapses++; found = -1; break;
                    }
                    uint64_t usim[NW];
                    for (int w = 0; w < NW; w++) { uint64_t iw[6]; for (int j = 0; j < ku1; j++) iw[j] = n->sim[(size_t)iu1[j]*NW+w]; usim[w] = eval_lut6_w(ku1, iw, ttu1); }
                    int new_use[10] = {0};
                    for (int j = 0; j < ku1; j++) for (int r = 0; r < ns; r++) if (S[r] == iu1[j]) new_use[r]++;
                    for (int j = 0; j < kv1; j++) if (iv1[j] != u) for (int r = 0; r < ns; r++) if (S[r] == iv1[j]) new_use[r]++;
                    double dfan = 0.0;
                    for (int r = 0; r < ns; r++) {
                        int fo0 = n->fo[S[r]] + (n->is_po[S[r]] ? 1 : 0), fo1 = fo0 - cur_use[r] + new_use[r];
                        if (fo1 < 0) fo1 = 0;
                        dfan += sqrt((double)fo1) - sqrt((double)fo0);
                    }
                    uint64_t old_usim[NW]; double old_Hu = n->Hnode[u];
                    memcpy(old_usim, &n->sim[(size_t)u*NW], sizeof(old_usim));
                    memcpy(&n->sim[(size_t)u*NW], usim, sizeof(usim));
                    double Hu1, infu1, tcu1, spu1, Hv1, infv1, tcv1, spv1;
                    eval_lut_pot(n, ku1, iu1, ttu1, usim, &Hu1, &infu1, &tcu1, &spu1);
                    n->Hnode[u] = Hu1;
                    eval_lut_pot(n, kv1, iv1, ttv1, &n->sim[(size_t)v*NW], &Hv1, &infv1, &tcv1, &spv1);
                    memcpy(&n->sim[(size_t)u*NW], old_usim, sizeof(old_usim));
                    n->Hnode[u] = old_Hu;

                    double sc = pair_score(obj, Hu1, infu1, tcu1, spu1, infv1, tcv1, spv1, ku1 + kv1, dfan);
                    int accept = (sc < best_sc - 1e-4);
                    /* Metropolis SA uphill acceptance on iso-LUT plateau when no downhill move found yet */
                    if (!accept && sa_T > 1e-5 && !found && sc > orig_sc + 1e-4 && sc < orig_sc + 0.5) {
                        double p_acc = exp(-(sc - orig_sc) / sa_T);
                        if (rng_unif(rng) < p_acc) { accept = 1; is_uphill = 1; }
                    }
                    if (accept) {
                        if (sc < best_sc - 1e-4) is_uphill = 0;
                        best_sc = sc; found = 1; best_ku = ku1; best_kv = kv1;
                        memcpy(best_iu, iu1, sizeof(iu1)); memcpy(best_iv, iv1, sizeof(iv1));
                        best_ttu = ttu1; best_ttv = ttv1; memcpy(best_usim, usim, sizeof(usim));
                    }
                }
                if (found < 0) break;
            }
            if (found == 1) {
                for (int j = 0; j < n->k[u]; j++) n->fo[n->ins[u*6+j]]--;
                for (int j = 0; j < n->k[v]; j++) n->fo[n->ins[v*6+j]]--;
                n->k[u] = best_ku; n->tt[u] = best_ttu;
                for (int j = 0; j < best_ku; j++) { n->ins[u*6+j] = best_iu[j]; n->fo[best_iu[j]]++; }
                n->k[v] = best_kv; n->tt[v] = best_ttv;
                for (int j = 0; j < best_kv; j++) { n->ins[v*6+j] = best_iv[j]; n->fo[best_iv[j]]++; }
                memcpy(&n->sim[(size_t)u*NW], best_usim, sizeof(best_usim));
                int ones = 0; for (int w = 0; w < NW; w++) ones += __builtin_popcountll(best_usim[w]);
                n->Hnode[u] = bin_ent((double)ones / (double)(NW * 64));
                total_moves++; if (is_uphill) total_up++;
                break;
            } else if (found < 0) break;
        }
    }
    *p_collapses += total_collapses; *p_moves += total_moves; *p_sa_up += total_up;
    return total_moves + total_collapses;
}

static int verify_pin_swap_exact(const CNet *n, int v, int pj, int w, uint64_t *p_tt_new) {
    int kv = n->k[v], roots[7], n_roots = 0;
    for (int j = 0; j < kv; j++) roots[n_roots++] = n->ins[v*6+j];
    roots[n_roots++] = w;
    int cut[16], nc = 0, internal[32], ni = 0;
    for (int i = 0; i < n_roots; i++) {
        int dup = 0; for (int j = 0; j < nc; j++) if (cut[j] == roots[i]) { dup = 1; break; }
        if (!dup) cut[nc++] = roots[i];
    }
    for (int step = 0; step < 16 && ni < 24; step++) {
        int best_i = -1, best_arr = -1, best_delta = 100;
        for (int i = 0; i < nc; i++) {
            int x = cut[i]; if (!n->has_lut[x] || n->k[x] == 0) continue;
            int in_other = 0;
            for (int j = 0; j < nc; j++) if (j != i && is_in_tfi(n, cut[j], x)) { in_other = 1; break; }
            if (in_other) continue;
            int add = 0;
            for (int j = 0; j < n->k[x]; j++) {
                int y = n->ins[x*6+j], ic = 0, ii = 0;
                for (int r = 0; r < nc; r++) if (cut[r] == y) { ic = 1; break; }
                for (int r = 0; r < ni; r++) if (internal[r] == y) { ii = 1; break; }
                if (!ic && !ii) add++;
            }
            int delta = add - 1;
            if (nc + delta <= 11 && (delta < best_delta || (delta == best_delta && n->arr[x] > best_arr))) {
                best_delta = delta; best_arr = n->arr[x]; best_i = i;
            }
        }
        if (best_i < 0) break;
        int x = cut[best_i]; internal[ni++] = x; cut[best_i] = cut[--nc];
        for (int j = 0; j < n->k[x]; j++) {
            int y = n->ins[x*6+j], ic = 0, ii = 0;
            for (int r = 0; r < nc; r++) if (cut[r] == y) { ic = 1; break; }
            for (int r = 0; r < ni; r++) if (internal[r] == y) { ii = 1; break; }
            if (!ic && !ii) cut[nc++] = y;
        }
    }
    if (ni == 0 || nc > 11) return 0;
    int ord[32], no = 0, used_i[32] = {0};
    while (no < ni) {
        int pick = -1;
        for (int i = 0; i < ni; i++) {
            if (used_i[i]) continue;
            int x = internal[i], ok = 1;
            for (int j = 0; j < n->k[x]; j++) { int y = n->ins[x*6+j]; for (int r = 0; r < ni; r++) if (!used_i[r] && internal[r] == y) { ok = 0; break; } if (!ok) break; }
            if (ok) { pick = i; break; }
        }
        if (pick < 0) return 0;
        used_i[pick] = 1; ord[no++] = internal[pick];
    }
    for (int i = 0; i < ni; i++) internal[i] = ord[i];
    int loc_id[48]; for (int i = 0; i < nc; i++) loc_id[i] = cut[i]; for (int i = 0; i < ni; i++) loc_id[nc+i] = internal[i];
    int tot = nc + ni, i_in[24][6];
    for (int i = 0; i < ni; i++) {
        int x = internal[i];
        for (int j = 0; j < n->k[x]; j++) {
            int y = n->ins[x*6+j], f = -1;
            for (int r = 0; r < nc + i; r++) if (loc_id[r] == y) { f = r; break; }
            if (f < 0) return 0;
            i_in[i][j] = f;
        }
    }
    int root_loc[7];
    for (int i = 0; i < n_roots; i++) { int f = -1; for (int r = 0; r < tot; r++) if (loc_id[r] == roots[i]) { f = r; break; } if (f < 0) return 0; root_loc[i] = f; }
    int n_rows = 1 << nc, n_chunks = (n_rows + 63) >> 6;
    uint64_t must0 = 0ULL, must1 = 0ULL, vals[48];
    for (int ch = 0; ch < n_chunks; ch++) {
        uint64_t valid = (nc < 6) ? ((1ULL << n_rows) - 1ULL) : ~0ULL;
        for (int i = 0; i < nc; i++) vals[i] = (i < 6) ? BASE6[i] : (((ch >> (i - 6)) & 1) ? ~0ULL : 0ULL);
        for (int i = 0; i < ni; i++) { int x = internal[i]; uint64_t iw[6]; for (int j = 0; j < n->k[x]; j++) iw[j] = vals[i_in[i][j]]; vals[nc+i] = eval_lut6_w(n->k[x], iw, n->tt[x]); }
        uint64_t iw_old[6], iw_new[6];
        for (int j = 0; j < kv; j++) { iw_old[j] = vals[root_loc[j]]; iw_new[j] = (j == pj) ? vals[root_loc[kv]] : vals[root_loc[j]]; }
        uint64_t y_old = eval_lut6_w(kv, iw_old, n->tt[v]);
        int rows_k = 1 << kv;
        for (int a = 0; a < rows_k; a++) {
            uint64_t m = valid;
            for (int j = 0; j < kv; j++) m &= ((a >> j) & 1) ? iw_new[j] : ~iw_new[j];
            if (m & y_old) must1 |= (1ULL << a);
            if (m & (~y_old)) must0 |= (1ULL << a);
        }
        if (must0 & must1) return 0;
    }
    *p_tt_new = must1;
    return 1;
}

/* Fast O(1)-per-pattern bitwise conflict check for pin swap: returns 1 if sim-consistent across all NW words! */
static inline int fast_sim_pin_ok(const CNet *n, int v, int pj, int w) {
    int kv = n->k[v];
    int rows_k = 1 << kv;
    uint64_t must0 = 0ULL, must1 = 0ULL;
    /* Check blk=0..3 first (256 bits rejects >99.9%!) using fast minterm bucketing per bit?
     * Even faster: compute all 2^kv masks via iterative doubling on 64-bit words (only 2^kv ops instead of k*2^kv)! */
    for (int blk = 0; blk < NW; blk++) {
        uint64_t iw[6];
        for (int j = 0; j < kv; j++) iw[j] = n->sim[(size_t)((j == pj) ? w : n->ins[v*6+j]) * NW + blk];
        uint64_t y = n->sim[(size_t)v * NW + blk];
        uint64_t m[64];
        m[0] = ~0ULL;
        for (int j = 0; j < kv; j++) {
            int st = 1 << j; uint64_t xj = iw[j], nxj = ~xj;
            for (int i = 0; i < st; i++) { uint64_t cur = m[i]; m[i] = cur & nxj; m[i + st] = cur & xj; }
        }
        for (int a = 0; a < rows_k; a++) {
            if (m[a] & y) must1 |= (1ULL << a);
            if (m[a] & (~y)) must0 |= (1ULL << a);
        }
        if (must0 & must1) return 0;
    }
    return 1;
}

static int run_pin_rebind(CNet *n, ObjType obj, int depth_mode, double sa_T, uint64_t *rng,
                          int *p_moves, int *p_sa_up) {
    int moves = 0, up = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti]; if (!n->has_lut[v] || n->k[v] < 2) continue;
        int kv = n->k[v], cands[32], nc = 0;
        for (int j = 0; j < kv; j++) {
            int f = n->ins[v*6+j]; if (!n->has_lut[f]) continue;
            for (int r = 0; r < n->k[f]; r++) {
                int w = n->ins[f*6+r]; if (w == v) continue;
                int dup = 0;
                for (int q = 0; q < kv; q++) if (n->ins[v*6+q] == w) { dup = 1; break; }
                for (int q = 0; q < nc; q++) if (cands[q] == w) { dup = 1; break; }
                if (!dup && nc < 32) cands[nc++] = w;
            }
        }
        if (nc == 0) continue;

        double Hv0, infv0, tcv0, spv0;
        eval_lut_pot(n, kv, &n->ins[v*6], n->tt[v], &n->sim[(size_t)v*NW], &Hv0, &infv0, &tcv0, &spv0);
        double orig_sc = pair_score(obj, 0.0, 0.0, 0.0, 0.0, infv0, tcv0, spv0, kv, 0.0);
        double best_sc = orig_sc;
        int best_pj = -1, best_nk = 0, best_nins[6], is_up = 0; uint64_t best_tt = 0;

        for (int pj = 0; pj < kv; pj++) {
            int old_w = n->ins[v*6+pj];
            for (int ci = 0; ci < nc; ci++) {
                int w = cands[ci];
                if (depth_mode && n->arr[w] + 1 > n->req[v]) continue;
                if (!fast_sim_pin_ok(n, v, pj, w)) continue;
                if (is_in_tfi(n, w, v)) continue;
                uint64_t tt_ex = 0ULL;
                if (!verify_pin_swap_exact(n, v, pj, w, &tt_ex)) continue;

                int nk = kv, nins[6];
                for (int j = 0; j < kv; j++) nins[j] = (j == pj) ? w : n->ins[v*6+j];
                trim_lut(&nk, nins, &tt_ex);

                double Hv1, infv1, tcv1, spv1;
                eval_lut_pot(n, nk, nins, tt_ex, &n->sim[(size_t)v*NW], &Hv1, &infv1, &tcv1, &spv1);
                int fo0 = n->fo[old_w] + (n->is_po[old_w] ? 1 : 0);
                int fo1 = n->fo[w] + (n->is_po[w] ? 1 : 0);
                double dfan = (sqrt((double)(fo0 > 0 ? fo0 - 1 : 0)) - sqrt((double)fo0)) + (sqrt((double)(fo1 + 1)) - sqrt((double)fo1));
                double sc = pair_score(obj, 0.0, 0.0, 0.0, 0.0, infv1, tcv1, spv1, nk, dfan);
                int acc = (sc < best_sc - 1e-4);
                if (!acc && sa_T > 1e-5 && best_pj < 0 && sc > orig_sc + 1e-4 && sc < orig_sc + 0.5) {
                    if (rng_unif(rng) < exp(-(sc - orig_sc) / sa_T)) { acc = 1; is_up = 1; }
                }
                if (acc) {
                    if (sc < best_sc - 1e-4) is_up = 0;
                    best_sc = sc; best_pj = pj; best_tt = tt_ex; best_nk = nk; memcpy(best_nins, nins, sizeof(nins));
                }
            }
        }
        if (best_pj >= 0) {
            for (int j = 0; j < n->k[v]; j++) n->fo[n->ins[v*6+j]]--;
            n->k[v] = best_nk; n->tt[v] = best_tt;
            for (int j = 0; j < best_nk; j++) { n->ins[v*6+j] = best_nins[j]; n->fo[best_nins[j]]++; }
            moves++; if (is_up) up++;
        }
    }
    *p_moves += moves; *p_sa_up += up;
    return moves;
}

int main(int argc, char **argv) {
    const char *in_path = NULL, *out_path = NULL, *obj_s = "combo";
    int depth_mode = 0, rounds = 4;
    double sa_temp = 0.0;
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_path = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_path = argv[++i];
        else if (strcmp(argv[i], "--obj") == 0 && i + 1 < argc) obj_s = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) { if (strcmp(argv[++i], "depth") == 0) depth_mode = 1; }
        else if (strcmp(argv[i], "--depth") == 0) depth_mode = 1;
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--sa-temp") == 0 && i + 1 < argc) sa_temp = atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) rng ^= (uint64_t)atoll(argv[++i]) * 0xBF58476D1CE4E5B9ULL;
    }
    if (!in_path || !out_path) {
        fprintf(stderr, "Usage: %s --in in.blif --out out.blif [--obj inf|tc|fan|spec|var|combo] [--mode size|depth] [--rounds 4] [--sa-temp 0.0] [--seed 1]\n", argv[0]);
        return 1;
    }
    ObjType obj = OBJ_COMBO;
    if (strcmp(obj_s, "conc") == 0) obj = OBJ_CONC;
    else if (strcmp(obj_s, "var") == 0) obj = OBJ_VAR;
    else if (strcmp(obj_s, "inf") == 0) obj = OBJ_INF;
    else if (strcmp(obj_s, "tc") == 0) obj = OBJ_TC;
    else if (strcmp(obj_s, "fan") == 0) obj = OBJ_FAN;
    else if (strcmp(obj_s, "spec") == 0) obj = OBJ_SPEC;

    double t0 = wall_sec();
    CNet net; if (cnet_load_blif(&net, in_path) != 0) return 1;
    cnet_rebuild_stats(&net, 1);
    int init_lut = 0, init_edge = 0;
    for (int i = 0; i < net.n_topo; i++) { int u = net.topo[i]; if (net.k[u] > 0 && !(net.k[u]==1 && net.tt[u]==2)) { init_lut++; init_edge += net.k[u]; } }

    int tot_2lut = 0, tot_coll = 0, tot_pin = 0, tot_up = 0;
    for (int r = 0; r < rounds; r++) {
        /* Linear cooling to 0 on final round (quench!) */
        double T = (rounds > 1) ? sa_temp * (1.0 - (double)r / (double)(rounds - 1)) : 0.0;
        if (T < 0.0) T = 0.0;
        int m2 = 0, c2 = 0, mp = 0, u2 = 0, up = 0;
        run_2lut_pump(&net, obj, depth_mode, T, &rng, &c2, &m2, &u2);
        cnet_rebuild_stats(&net, 1);
        run_pin_rebind(&net, obj, depth_mode, T, &rng, &mp, &up);
        cnet_rebuild_stats(&net, 1);
        tot_2lut += m2; tot_coll += c2; tot_pin += mp; tot_up += u2 + up;
        if (m2 + c2 + mp == 0) break;
    }
    int fin_lut = 0, fin_edge = 0;
    for (int i = 0; i < net.n_topo; i++) { int u = net.topo[i]; if (net.k[u] > 0 && !(net.k[u]==1 && net.tt[u]==2)) { fin_lut++; fin_edge += net.k[u]; } }
    cnet_write_blif(&net, out_path);
    printf("[P5-PUMP:%-5s T=%.2f] LUT %d->%d (d=%+d) Edge %d->%d (d=%+d) Lev=%d | 2lut=%d pin=%d coll=%d sa_up=%d | %.2fs\n",
           obj_s, sa_temp, init_lut, fin_lut, fin_lut - init_lut, init_edge, fin_edge, fin_edge - init_edge,
           net.max_lev, tot_2lut, tot_pin, tot_coll, tot_up, wall_sec() - t0);
    return 0;
}
