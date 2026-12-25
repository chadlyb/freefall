/*
 * move25_exact_nd_mffc_c11.c — Exact Exhaustive Non-Disjoint 3..6->2 & 4..6->3 MFFC Collapse
 * ===========================================================================================
 * For EVERY node r in the LUT-6 DAG whose Maximum Fanout-Free Cone (MFFC) has M >= 3 LUTs
 * (or any depth-reducing 2-level collapse in depth mode) and whose essential leaf support I
 * satisfies 2 <= I <= 11:
 *   1. Computes the EXACT truth table f(x_0, ..., x_{I-1}) over all 2^I <= 2,048 rows!
 *   2. Exact 1-LUT check (I <= 6): collapses M -> 1 LUT-6!
 *   3. COMPLETE Exhaustive Non-Disjoint 2-LUT Exact Synthesis (M >= 3 -> 2 LUT-6s, dLUT = -(M-2)):
 *      Tests EVERY (B, F) with |B| <= 6, |F| <= 5, B U F = [I], allowing arbitrary overlap S = B & F!
 *      Theorem: f(x) = G(H(B), F) exists iff for every assignment s to S = B & F, the cofactored
 *      matrix M_s[b', f'] has <= 2 distinct rows (exact non-disjoint Ashenhurst-Curtis!).
 *   4. COMPLETE Exhaustive Non-Disjoint 3-LUT Exact Synthesis (M >= 4 -> 3 LUT-6s, dLUT = -(M-3)):
 *      Tests EVERY (B, F) with |B| <= 6, |F| <= 4, B U F = [I], allowing overlap S = B & F!
 *      Theorem: f(x) = G(H1(B), H2(B), F) exists iff for every s to S, M_s[b', f'] has <= 4
 *      distinct rows (exact 2-bit non-disjoint SS-ACD!).
 *   5. Strictly arrival-safe in `--mode depth` (new_arr[r] <= req[r], and immediate rebuild on
 *      any slack burn so dLev <= 0 is mathematically guaranteed; even catches dLev = -1 breaks!).
 *   6. 100% SOUND BY CONSTRUCTION — verifies reconstructed LUTs against exact f(x) on ALL 2^I rows
 *      before committing!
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
    n->pi_cap = 1024; n->pis = (int *)malloc((size_t)n->pi_cap * sizeof(int));
    n->po_cap = 1024; n->pos = (int *)malloc((size_t)n->po_cap * sizeof(int));
}
static void cnet_free(CNet *n) {
    stab_free(&n->stab);
    free(n->pis); free(n->pos); free(n->is_pi); free(n->is_po); free(n->has_lut);
    free(n->k); free(n->ins); free(n->tt); free(n->fo);
    free(n->fo_off); free(n->fo_list); free(n->topo); free(n->topo_pos);
    free(n->arr); free(n->req);
}
static int cnet_wire(CNet *n, const char *s) {
    int id = stab_get(&n->stab, s);
    cnet_ensure(n, id + 2);
    return id;
}
static int cnet_new_wire(CNet *n, const char *pfx) {
    char buf[64];
    while (1) {
        snprintf(buf, sizeof(buf), "%s_%d", pfx, n->new_idx++);
        int prev = n->stab.count;
        int id = cnet_wire(n, buf);
        if (n->stab.count > prev) return id;
    }
}

static int cnet_read_blif(CNet *n, const char *path) {
    FILE *fp = fopen(path, "r"); if (!fp) return -1;
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *raw = (char *)malloc((size_t)sz + 2);
    size_t nr = fread(raw, 1, (size_t)sz, fp); raw[nr] = '\0'; fclose(fp);
    char *clean = (char *)malloc(nr + 2);
    size_t ci = 0;
    for (size_t i = 0; i < nr; i++) {
        if (raw[i] == '\\' && i + 1 < nr && (raw[i+1] == '\n' || (raw[i+1] == '\r' && i + 2 < nr && raw[i+2] == '\n'))) {
            if (raw[i+1] == '\r') i += 2; else i += 1;
            clean[ci++] = ' ';
        } else clean[ci++] = raw[i];
    }
    clean[ci] = '\0'; free(raw);

    int cur_out = -1, cur_k = 0, cur_inv = 0;
    char *p = clean;
    while (*p) {
        char *eol = strchr(p, '\n'); if (eol) *eol = '\0';
        char *hash = strchr(p, '#'); if (hash) *hash = '\0';
        char *s = p; while (*s && isspace((unsigned char)*s)) s++;
        if (!*s) { if (!eol) break; p = eol + 1; continue; }
        if (*s == '.' && cur_out >= 0 && cur_inv) {
            uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
            n->tt[cur_out] = (~n->tt[cur_out]) & mask;
            cur_inv = 0;
        }
        if (strncmp(s, ".model ", 7) == 0) {
            char *t = strtok(s + 7, " \t\r"); if (t) strncpy(n->model, t, 255);
            cur_out = -1;
        } else if (strncmp(s, ".inputs", 7) == 0 && (s[7] == ' ' || s[7] == '\t' || s[7] == '\0')) {
            char *t = strtok(s + 7, " \t\r");
            while (t) {
                int w = cnet_wire(n, t);
                if (!n->is_pi[w]) {
                    n->is_pi[w] = 1;
                    if (n->n_pi >= n->pi_cap) { n->pi_cap *= 2; n->pis = (int *)realloc(n->pis, (size_t)n->pi_cap * sizeof(int)); }
                    n->pis[n->n_pi++] = w;
                }
                t = strtok(NULL, " \t\r");
            }
            cur_out = -1;
        } else if (strncmp(s, ".outputs", 8) == 0 && (s[8] == ' ' || s[8] == '\t' || s[8] == '\0')) {
            char *t = strtok(s + 8, " \t\r");
            while (t) {
                int w = cnet_wire(n, t);
                n->is_po[w] = 1;
                if (n->n_po >= n->po_cap) { n->po_cap *= 2; n->pos = (int *)realloc(n->pos, (size_t)n->po_cap * sizeof(int)); }
                n->pos[n->n_po++] = w;
                t = strtok(NULL, " \t\r");
            }
            cur_out = -1;
        } else if (strncmp(s, ".names", 6) == 0 && (s[6] == ' ' || s[6] == '\t')) {
            int toks[16], nt = 0;
            char *tok = strtok(s + 6, " \t\r");
            while (tok && nt < 16) { toks[nt++] = cnet_wire(n, tok); tok = strtok(NULL, " \t\r"); }
            if (nt >= 1 && nt - 1 <= 6) {
                cur_out = toks[nt - 1]; cur_k = nt - 1; cur_inv = 0;
                n->has_lut[cur_out] = 1; n->k[cur_out] = cur_k; n->tt[cur_out] = 0ULL;
                for (int j = 0; j < cur_k; j++) n->ins[cur_out * 6 + j] = toks[j];
            } else cur_out = -1;
        } else if (*s == '.') {
            cur_out = -1;
        } else if (cur_out >= 0) {
            char *pat = strtok(s, " \t\r"), *val = strtok(NULL, " \t\r");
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

static inline int is_real_lut(const CNet *n, int u) { return n->has_lut[u] && n->k[u] >= 2; }

static void trim_lut(int *pk, int ins[6], uint64_t *ptt) {
    int k = *pk; uint64_t tt = *ptt;
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            if (ins[i] == ins[j]) {
                uint64_t nt = 0ULL; int nk = k - 1, rows = 1 << nk;
                for (int m = 0; m < rows; m++) {
                    int om = 0, bit_i = (m >> i) & 1;
                    for (int r = 0, p = 0; r < k; r++) {
                        int b = (r == j) ? bit_i : ((m >> (p++)) & 1);
                        if (b) om |= (1 << r);
                    }
                    if ((tt >> om) & 1ULL) nt |= (1ULL << m);
                }
                for (int r = j; r < nk; r++) ins[r] = ins[r + 1];
                k = nk; tt = nt; j--;
            }
        }
    }
    for (int j = 0; j < k; ) {
        int dep = 0, rows = 1 << k;
        for (int m = 0; m < rows; m++) {
            if (!(m & (1 << j)) && (((tt >> m) ^ (tt >> (m | (1 << j)))) & 1ULL)) { dep = 1; break; }
        }
        if (!dep) {
            uint64_t nt = 0ULL; int nk = k - 1, nr = 1 << nk;
            for (int m = 0; m < nr; m++) {
                int om = (m & ((1 << j) - 1)) | ((m >> j) << (j + 1));
                if ((tt >> om) & 1ULL) nt |= (1ULL << m);
            }
            for (int r = j; r < nk; r++) ins[r] = ins[r + 1];
            k = nk; tt = nt;
        } else j++;
    }
    *pk = k; *ptt = tt;
}

static void cnet_rebuild(CNet *n) {
    int nv = n->stab.count;
    uint8_t *reach = (uint8_t *)calloc((size_t)nv, 1);
    int *stk = (int *)malloc((size_t)nv * sizeof(int));
    int sp = 0;
    for (int i = 0; i < n->n_po; i++) {
        int u = n->pos[i];
        if (!reach[u]) { reach[u] = 1; stk[sp++] = u; }
    }
    while (sp > 0) {
        int u = stk[--sp];
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            if (!reach[w]) { reach[w] = 1; stk[sp++] = w; }
        }
    }
    for (int u = 0; u < nv; u++) if (!reach[u] && n->has_lut[u]) n->has_lut[u] = 0;
    free(reach);

    memset(n->fo, 0, (size_t)nv * sizeof(int));
    int *indeg = (int *)calloc((size_t)nv, sizeof(int));
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            n->fo[w]++;
            if (n->has_lut[w]) indeg[u]++;
        }
    }
    free(n->fo_off); free(n->fo_list);
    n->fo_off = (int *)calloc((size_t)nv + 1, sizeof(int));
    for (int u = 0; u < nv; u++) n->fo_off[u + 1] = n->fo_off[u] + n->fo[u];
    int *cur = (int *)malloc((size_t)nv * sizeof(int));
    memcpy(cur, n->fo_off, (size_t)nv * sizeof(int));
    n->fo_list = (int *)malloc((size_t)(n->fo_off[nv] + 1) * sizeof(int));
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            n->fo_list[cur[w]++] = u;
        }
    }
    free(cur);

    int qh = 0, qt = 0;
    for (int u = 0; u < nv; u++) if (n->has_lut[u] && indeg[u] == 0) stk[qt++] = u;
    n->n_topo = 0;
    memset(n->topo_pos, -1, (size_t)nv * sizeof(int));
    while (qh < qt) {
        int u = stk[qh++];
        n->topo_pos[u] = n->n_topo;
        n->topo[n->n_topo++] = u;
        for (int p = n->fo_off[u]; p < n->fo_off[u + 1]; p++) {
            int v = n->fo_list[p];
            if (--indeg[v] == 0) stk[qt++] = v;
        }
    }
    free(indeg); free(stk);

    memset(n->arr, 0, (size_t)nv * sizeof(int));
    n->max_lev = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti], ma = 0;
        for (int j = 0; j < n->k[u]; j++) {
            int a = n->arr[n->ins[u * 6 + j]];
            if (a > ma) ma = a;
        }
        n->arr[u] = ma + (n->k[u] >= 2 ? 1 : 0);
        if (n->arr[u] > n->max_lev) n->max_lev = n->arr[u];
    }
    for (int u = 0; u < nv; u++) n->req[u] = n->max_lev;
    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int u = n->topo[ti];
        int d = (n->k[u] >= 2) ? 1 : 0;
        int r = n->req[u] - d;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            if (r < n->req[w]) n->req[w] = r;
        }
    }
}

static int cnet_stats(const CNet *n, int *p_edges) {
    int luts = 0, edges = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (is_real_lut(n, u)) { luts++; edges += n->k[u]; }
    }
    if (p_edges) *p_edges = edges;
    return luts;
}

static int cnet_write_blif(const CNet *n, const char *path) {
    FILE *fp = fopen(path, "w"); if (!fp) return -1;
    fprintf(fp, ".model %s\n", n->model);
    fprintf(fp, ".inputs");
    for (int i = 0; i < n->n_pi; i++) fprintf(fp, " %s", n->stab.names[n->pis[i]]);
    fprintf(fp, "\n.outputs");
    for (int i = 0; i < n->n_po; i++) fprintf(fp, " %s", n->stab.names[n->pos[i]]);
    fprintf(fp, "\n");
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!n->has_lut[u]) continue;
        int k = n->k[u]; uint64_t tt = n->tt[u];
        fprintf(fp, ".names");
        for (int j = 0; j < k; j++) fprintf(fp, " %s", n->stab.names[n->ins[u * 6 + j]]);
        fprintf(fp, " %s\n", n->stab.names[u]);
        if (k == 0) {
            if (tt & 1ULL) fprintf(fp, "1\n");
        } else {
            int rows = 1 << k; char pat[8]; pat[k] = '\0';
            for (int m = 0; m < rows; m++) {
                if ((tt >> m) & 1ULL) {
                    for (int j = 0; j < k; j++) pat[j] = ((m >> j) & 1) ? '1' : '0';
                    fprintf(fp, "%s 1\n", pat);
                }
            }
        }
    }
    fprintf(fp, ".end\n");
    fclose(fp); return 0;
}

static int add_uniq(int *arr, int *len, int cap, int v) {
    for (int i = 0; i < *len; i++) if (arr[i] == v) return i;
    if (*len >= cap) return -1;
    arr[(*len)++] = v;
    return *len - 1;
}

/* Extract the EXACT MFFC of root r (all nodes whose EVERY fanout is inside MFFC)!
 * Stops expanding when |leaves| > 11 or |mffc| > 16 (returns exact MFFC or largest valid sub-MFFC!). */
static int extract_mffc_sub(const CNet *n, int r, const uint8_t *touched,
                            int mffc[20], int *p_nm, int leaves[16], int *p_nl) {
    int cone[20], nc = 0;
    cone[nc++] = r;
    int lv[24], nl = 0;
    for (int j = 0; j < n->k[r]; j++) add_uniq(lv, &nl, 24, n->ins[r * 6 + j]);

    /* Iteratively pull in any leaf x whose EVERY fanout is in cone[] (and !is_po[x], !touched[x])
     * as long as resulting leaf set stays <= 11! */
    int progress = 1;
    while (progress && nc < 16) {
        progress = 0;
        int best_i = -1, best_gain = 100;
        for (int i = 0; i < nl; i++) {
            int x = lv[i];
            if (!is_real_lut(n, x) || n->is_po[x] || touched[x]) continue;
            int all_in = 1;
            for (int p = n->fo_off[x]; p < n->fo_off[x + 1]; p++) {
                int v = n->fo_list[p], f = 0;
                for (int q = 0; q < nc; q++) if (cone[q] == v) { f = 1; break; }
                if (!f) { all_in = 0; break; }
            }
            if (!all_in) continue;
            /* Check new leaf count if we pull x into cone */
            int tmp[24], nt = 0;
            for (int q = 0; q < nl; q++) if (q != i) tmp[nt++] = lv[q];
            int ok = 1;
            for (int j = 0; j < n->k[x]; j++) if (add_uniq(tmp, &nt, 11, n->ins[x * 6 + j]) < 0) { ok = 0; break; }
            if (ok && nt <= 11) {
                int gain = nt - nl;
                if (gain < best_gain) { best_gain = gain; best_i = i; }
            }
        }
        if (best_i >= 0) {
            int x = lv[best_i];
            cone[nc++] = x;
            int tmp[24], nt = 0;
            for (int q = 0; q < nl; q++) if (q != best_i) tmp[nt++] = lv[q];
            for (int j = 0; j < n->k[x]; j++) add_uniq(tmp, &nt, 16, n->ins[x * 6 + j]);
            memcpy(lv, tmp, (size_t)nt * sizeof(int)); nl = nt;
            progress = 1;
        }
    }
    memcpy(mffc, cone, (size_t)nc * sizeof(int)); *p_nm = nc;
    memcpy(leaves, lv, (size_t)nl * sizeof(int)); *p_nl = nl;
    return nc;
}

/* Evaluate exact truth table of MFFC root r over leaves[0..nl-1] (nl <= 11 -> <= 2048 bits) */
static void eval_mffc_tt(const CNet *n, int nm, const int mffc[20], int nl, const int leaves[16],
                         uint8_t out_f[2048]) {
    int ord[20]; memcpy(ord, mffc, (size_t)nm * sizeof(int));
    for (int a = 0; a < nm; a++)
        for (int b = a + 1; b < nm; b++)
            if (n->topo_pos[ord[b]] < n->topo_pos[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
    int im[20][6];
    for (int i = 0; i < nm; i++) {
        int u = ord[i];
        for (int j = 0; j < n->k[u]; j++) {
            int y = n->ins[u * 6 + j], f = -1;
            for (int q = 0; q < nl; q++) if (leaves[q] == y) { f = q; break; }
            if (f < 0) for (int q = 0; q < i; q++) if (ord[q] == y) { f = nl + q; break; }
            im[i][j] = f;
        }
    }
    int rows = 1 << nl;
    uint8_t val[40];
    for (int row = 0; row < rows; row++) {
        for (int q = 0; q < nl; q++) val[q] = (uint8_t)((row >> q) & 1);
        for (int i = 0; i < nm; i++) {
            int u = ord[i], idx = 0;
            for (int j = 0; j < n->k[u]; j++) if (val[im[i][j]]) idx |= (1 << j);
            val[nl + i] = (uint8_t)((n->tt[u] >> idx) & 1ULL);
        }
        out_f[row] = val[nl + nm - 1];
    }
}

/* Complete Exhaustive Non-Disjoint (n_bits+1)-LUT Exact Synthesis!
 *   n_bits=1: max_cls= 2, |F|<=5 -> 2 LUT-6s (H0 + G)
 *   n_bits=2: max_cls= 4, |F|<=4 -> 3 LUT-6s (H0..H1 + G)
 *   n_bits=3: max_cls= 8, |F|<=3 -> 4 LUT-6s (H0..H2 + G)
 *   n_bits=4: max_cls=16, |F|<=2 -> 5 LUT-6s (H0..H3 + G)
 * Returns 1 if exact synthesis found (and 100% self-verified on ALL 2^nl rows!). */
static int try_nd_synth_gen(const CNet *n, int nl, const int leaves[16], const uint8_t f[2048],
                            int n_bits, int depth_mode, int req_r,
                            int *out_nb, int out_B[6], uint64_t out_h[4],
                            int *out_nf, int out_F[6], uint64_t *out_g, int *out_arr) {
    int max_cls = 1 << n_bits;
    int max_f = 6 - n_bits;
    int max_b = 6;
    if (nl > max_b + max_f) return 0;

    int full = (1 << nl) - 1;
    int min_b = nl - max_f;
    if (min_b < 2) min_b = 2;

    for (int bmask = 3; bmask < full; bmask++) {
        int nb = __builtin_popcount((unsigned)bmask);
        if (nb < min_b || nb > max_b || nb >= nl) continue;
        int f_only_mask = full ^ bmask;
        int nf_only = __builtin_popcount((unsigned)f_only_mask);
        if (nf_only > max_f) continue;

        int max_b_arr = 0;
        int b_idx[6], bi = 0;
        for (int i = 0; i < nl; i++) if ((bmask >> i) & 1) {
            b_idx[bi++] = i;
            if (n->arr[leaves[i]] > max_b_arr) max_b_arr = n->arr[leaves[i]];
        }
        int h_arr = max_b_arr + 1;
        if (depth_mode && h_arr + 1 > req_r) continue;

        int max_s = max_f - nf_only;
        if (max_s > nb - 1) max_s = nb - 1;
        if (max_s < 0) continue;

        int sub_full = (1 << nb) - 1;
        for (int sm_local = 0; sm_local <= sub_full; sm_local++) {
            if (__builtin_popcount((unsigned)sm_local) != max_s) continue;
            int s_idx[6], bp_idx[6], f_idx[6], nS = 0, nBp = 0, nF = 0;
            for (int i = 0; i < nb; i++) {
                if ((sm_local >> i) & 1) s_idx[nS++] = b_idx[i];
                else bp_idx[nBp++] = b_idx[i];
            }
            for (int i = 0; i < nl; i++) if ((f_only_mask >> i) & 1) f_idx[nF++] = i;
            for (int i = 0; i < nS; i++) f_idx[nF++] = s_idx[i];

            int g_in_arr = h_arr;
            for (int i = 0; i < nF; i++) if (n->arr[leaves[f_idx[i]]] > g_in_arr) g_in_arr = n->arr[leaves[f_idx[i]]];
            int new_arr = g_in_arr + 1;
            if (depth_mode && new_arr > req_r) continue;

            int n_s_vals = 1 << nS;
            int n_bp_vals = 1 << nBp;
            int n_fp_vals = 1 << nf_only;
            int ok = 1;
            uint64_t hh[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            uint64_t gtt = 0ULL;

            for (int sv = 0; sv < n_s_vals && ok; sv++) {
                int s_row_base = 0;
                for (int q = 0; q < nS; q++) if ((sv >> q) & 1) s_row_base |= (1 << s_idx[q]);
                uint32_t reps[16]; int n_cls = 0;
                for (int bv = 0; bv < n_bp_vals; bv++) {
                    int b_row = s_row_base;
                    for (int q = 0; q < nBp; q++) if ((bv >> q) & 1) b_row |= (1 << bp_idx[q]);
                    uint32_t col = 0U;
                    for (int fv = 0; fv < n_fp_vals; fv++) {
                        int full_row = b_row;
                        for (int q = 0; q < nf_only; q++) if ((fv >> q) & 1) full_row |= (1 << f_idx[q]);
                        if (f[full_row]) col |= (1U << fv);
                    }
                    int cls = -1;
                    for (int c = 0; c < n_cls; c++) if (reps[c] == col) { cls = c; break; }
                    if (cls < 0) {
                        if (n_cls >= max_cls) { ok = 0; break; }
                        reps[n_cls] = col; cls = n_cls++;
                    }
                    int b_in_mask = 0;
                    for (int i = 0; i < nb; i++) if ((b_row >> b_idx[i]) & 1) b_in_mask |= (1 << i);
                    for (int bt = 0; bt < n_bits; bt++) if ((cls >> bt) & 1) hh[bt] |= (1ULL << b_in_mask);
                }
                if (!ok) break;
                for (int c = 0; c < n_cls; c++) {
                    for (int fv = 0; fv < n_fp_vals; fv++) {
                        if ((reps[c] >> fv) & 1U) {
                            int gm = c | (fv << n_bits) | (sv << (n_bits + nf_only));
                            gtt |= (1ULL << gm);
                        }
                    }
                }
            }
            if (!ok) continue;

            /* 100% EXACT SELF-VERIFICATION OVER ALL 2^nl ROWS! */
            int ver_ok = 1;
            for (int row = 0; row < (1 << nl); row++) {
                int bm_in = 0;
                for (int i = 0; i < nb; i++) if ((row >> b_idx[i]) & 1) bm_in |= (1 << i);
                int gm = 0;
                for (int bt = 0; bt < n_bits; bt++) if ((hh[bt] >> bm_in) & 1ULL) gm |= (1 << bt);
                for (int i = 0; i < nF; i++) if ((row >> f_idx[i]) & 1) gm |= (1 << (n_bits + i));
                int gv = (int)((gtt >> gm) & 1ULL);
                if (gv != (f[row] & 1)) { ver_ok = 0; break; }
            }
            if (!ver_ok) continue;

            *out_nb = nb;
            for (int i = 0; i < nb; i++) out_B[i] = leaves[b_idx[i]];
            for (int bt = 0; bt < 4; bt++) out_h[bt] = hh[bt];
            *out_nf = nF;
            for (int i = 0; i < nF; i++) out_F[i] = leaves[f_idx[i]];
            *out_g = gtt;
            *out_arr = new_arr;
            return 1;
        }
    }
    return 0;
}

static int run_move25_pass(CNet *n, int depth_mode, int allow_burn, int cnts[6], int *p_lsav) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int r = n->topo[ti];
        if (!is_real_lut(n, r) || touched[r]) continue;
        int mffc[20], nm = 0, leaves[16], nl = 0;
        extract_mffc_sub(n, r, touched, mffc, &nm, leaves, &nl);
        if (nm < 2 || nl > 11) continue;
        if (nm == 2 && nl > 6) continue;

        uint8_t f[2048];
        eval_mffc_tt(n, nm, mffc, nl, leaves, f);

        int ess[16], ne = 0;
        for (int j = 0; j < nl; j++) {
            int dep = 0, rows = 1 << nl;
            for (int row = 0; row < rows; row++) {
                if (!(row & (1 << j)) && f[row] != f[row | (1 << j)]) { dep = 1; break; }
            }
            if (dep) ess[ne++] = j;
        }
        int eleaves[16]; uint8_t ef[2048];
        for (int i = 0; i < ne; i++) eleaves[i] = leaves[ess[i]];
        for (int erow = 0; erow < (1 << ne); erow++) {
            int orow = 0;
            for (int i = 0; i < ne; i++) if ((erow >> i) & 1) orow |= (1 << ess[i]);
            ef[erow] = f[orow];
        }

        /* Case 1: Collapse M >= 2 -> 1 LUT-6 (or constant/buffer)! */
        if (ne <= 6) {
            int ma = 0; for (int i = 0; i < ne; i++) if (n->arr[eleaves[i]] > ma) ma = n->arr[eleaves[i]];
            int new_arr = ma + (ne >= 2 ? 1 : 0);
            if (!depth_mode || new_arr <= n->req[r]) {
                uint64_t tt1 = 0ULL;
                for (int row = 0; row < (1 << ne); row++) if (ef[row]) tt1 |= (1ULL << row);
                int k1 = ne, ins1[6];
                for (int i = 0; i < ne; i++) ins1[i] = eleaves[i];
                trim_lut(&k1, ins1, &tt1);
                int burns = (depth_mode && new_arr > n->arr[r]); if (!allow_burn && burns) continue;
                n->k[r] = k1; n->tt[r] = tt1;
                for (int i = 0; i < k1; i++) n->ins[r * 6 + i] = ins1[i];
                for (int i = 0; i < nm; i++) if (mffc[i] < nv) touched[mffc[i]] = 1;
                cnts[1]++; (*p_lsav) += (nm - (k1 >= 2 ? 1 : 0)); mods++;
                if (burns) { free(touched); return mods; }
                continue;
            }
        }

        /* Cases 2..5: Try smallest target LUT count t = 2, 3, 4, 5 strictly less than nm! */
        int done = 0;
        for (int n_bits = 1; n_bits <= 4 && !done; n_bits++) {
            int tgt_luts = n_bits + 1;
            if (nm <= tgt_luts) break;
            if (ne > 6 + (6 - n_bits)) continue;
            int nb = 0, nf = 0, B[6], F[6], new_arr = 0;
            uint64_t hh[4] = {0}, gtt = 0ULL;
            if (try_nd_synth_gen(n, ne, eleaves, ef, n_bits, depth_mode, n->req[r], &nb, B, hh, &nf, F, &gtt, &new_arr)) {
                int burns = (depth_mode && new_arr > n->arr[r]); if (!allow_burn && burns) continue;
                int ws[4];
                int real_created = 0;
                for (int bt = 0; bt < n_bits; bt++) {
                    int w = cnet_new_wire(n, "m25v2");
                    int kh = nb, inh[6]; memcpy(inh, B, (size_t)nb * sizeof(int));
                    uint64_t th = hh[bt];
                    trim_lut(&kh, inh, &th);
                    n->has_lut[w] = 1; n->k[w] = kh; n->tt[w] = th;
                    for (int i = 0; i < kh; i++) n->ins[w * 6 + i] = inh[i];
                    ws[bt] = w;
                    if (kh >= 2) real_created++;
                }
                int kg = n_bits + nf, ing[6];
                for (int bt = 0; bt < n_bits; bt++) ing[bt] = ws[bt];
                for (int i = 0; i < nf; i++) ing[n_bits + i] = F[i];
                trim_lut(&kg, ing, &gtt);
                n->k[r] = kg; n->tt[r] = gtt;
                for (int i = 0; i < kg; i++) n->ins[r * 6 + i] = ing[i];
                if (kg >= 2) real_created++;

                for (int i = 0; i < nm; i++) if (mffc[i] < nv) touched[mffc[i]] = 1;
                for (int i = 0; i < ne; i++) if (eleaves[i] < nv) touched[eleaves[i]] = 1;
                cnts[tgt_luts]++; (*p_lsav) += (nm - real_created); mods++; done = 1;
                if (burns) { free(touched); return mods; }
            }
        }
    }

    free(touched);
    return mods;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 20;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 20]\n", argv[0]);
        return 1;
    }
    double t0 = now_sec();
    CNet net; cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) { fprintf(stderr, "Cannot read %s\n", in_p); return 1; }
    cnet_rebuild(&net);
    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;

    int cnts[6] = {0}, lsav = 0;
    /* Phase A: Harvest ALL non-slack-burning moves across the entire circuit in fast full passes! */
    for (int r = 0; r < 20; r++) {
        int m = run_move25_pass(&net, depth_mode, 0, cnts, &lsav);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    /* Phase B: Harvest remaining slack-burning moves */
    for (int r = 0; r < rounds; r++) {
        int m = run_move25_pass(&net, depth_mode, 1, cnts, &lsav);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    cnet_write_blif(&net, out_p);
    int ef = 0, lf = cnet_stats(&net, &ef), levf = net.max_lev;
    printf("[MOVE25-V2-NDMFFC %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | c1=%d c2=%d c3=%d c4=%d c5=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lev0, e0, lf, levf, ef,
           lf - l0, ef - e0, levf - lev0, cnts[1], cnts[2], cnts[3], cnts[4], cnts[5], now_sec() - t0);
    cnet_free(&net);
    return 0;
}
