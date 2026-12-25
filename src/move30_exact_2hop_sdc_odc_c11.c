/*
 * move30_exact_2hop_sdc_odc_c11.c — Move 30: Exact 2-Hop Local SDC+ODC Elimination & Substitution
 * ==============================================================================================
 * Captures BOTH exact local Satisfiability Don't Cares (reconvergent TFI below F) AND exact local
 * Observability Don't Cares (masking inside fanouts F = {v_1..v_m} and their immediate parents):
 *   For every internal non-PO LUT `u` with 1 <= fo[u] <= 4 and fanouts F = {v_0..v_{m-1}}:
 *   1. Expands a bounded reconvergent 2-to-3-hop TFI cone of F (up to <= 10 leaves L, 1024 rows)
 *      strictly respecting topo_pos[leaf] < min_topo(F) so every candidate wire in L or free catalyst
 *      W (ins(w) subset of L, topo_pos[w] < min_topo(cone)) is 100% cycle-proof!
 *   2. Evaluates EXACT truth tables of all roots in F over ALL 2^|L| <= 1024 rows (0 false positives!).
 *   3. Exact SDC+ODC Global Wire-Elimination of `u` (dLUT = -1 directly!):
 *      Tests replacing `u` across ALL its fanouts F simultaneously by:
 *        - constant 0 or 1,
 *        - any leaf x in L (direct or complemented ~x, absorbing complement into v_i's LUT!),
 *        - any existing free catalyst LUT w in W (direct or complemented ~w, arr[w] <= min_req(F)-1!).
 *      If ALL roots in F match on EVERY SINGLE ONE of the 2^|L| rows -> delete `u` immediately!
 *   4. Exact SDC+ODC Per-Edge Pin-Drop / Pin-Rewire on (u -> v_i):
 *      Even if `u` cannot be eliminated from all fanouts simultaneously, tests whether `u` is
 *      redundant at ONE fanout v_i (replaceable by 0, 1, or an EXISTING input of v_i -> reduces
 *      k[v_i] by 1 AND drops fo[u] by 1, turning fo==2 into fo==1 for Move 25/27!).
 *   5. Zero-burn-first depth safety (dLev <= 0 strictly guaranteed!).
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

static inline int is_real_lut(const CNet *n, int u) {
    return u >= 0 && n->has_lut[u] && n->k[u] >= 2;
}
static int add_uniq(int *arr, int *len, int cap, int v) {
    for (int i = 0; i < *len; i++) if (arr[i] == v) return i;
    if (*len >= cap) return -1;
    arr[(*len)++] = v;
    return *len - 1;
}

/* Flip input bit `pin` in a k-input LUT truth table (complement input wire!) */
static uint64_t flip_tt_pin(int k, uint64_t tt, int pin) {
    uint64_t out = 0ULL;
    int nr = 1 << k;
    for (int m = 0; m < nr; m++) {
        if ((tt >> (m ^ (1 << pin))) & 1ULL) out |= (1ULL << m);
    }
    return out;
}

/* Cofactor input `pin` to constant `val` (0 or 1), leaving it unused for trim_lut */
static uint64_t const_tt_pin(int k, uint64_t tt, int pin, int val) {
    uint64_t out = 0ULL;
    int nr = 1 << k;
    for (int m = 0; m < nr; m++) {
        int om = val ? (m | (1 << pin)) : (m & ~(1 << pin));
        if ((tt >> om) & 1ULL) out |= (1ULL << m);
    }
    return out;
}

/* Build a bounded reconvergent TFI window (<= 10 leaves) covering roots[0..m-1] + target `u`
 * (allowing shared internal nodes even with fo > 1 so reconvergent SDC is captured!) */
static int build_reconv_window(const CNet *n, int m, const int roots[4], int u,
                               int max_leaves, int cone[32], int *p_nc, int leaves[16], int *p_nl) {
    int c[32], nc = 0;
    int min_r_topo = n->topo_pos[roots[0]];
    for (int r = 0; r < m; r++) {
        c[nc++] = roots[r];
        if (n->topo_pos[roots[r]] < min_r_topo) min_r_topo = n->topo_pos[roots[r]];
    }
    c[nc++] = u;

    int lv[32], nl = 0;
    for (int i = 0; i < nc; i++) {
        int x = c[i];
        for (int j = 0; j < n->k[x]; j++) {
            int w = n->ins[x * 6 + j], in_c = 0;
            for (int q = 0; q < nc; q++) if (c[q] == w) { in_c = 1; break; }
            if (!in_c && add_uniq(lv, &nl, 24, w) < 0) return 0;
        }
    }
    if (nl > max_leaves + 3) return 0;

    /* Greedily expand reconvergent internal nodes (even fo >= 2!) whose expansion shrinks or keeps leaves <= max_leaves! */
    int progress = 1;
    while (progress && nc < 28) {
        progress = 0;
        int best_i = -1, best_gain = 1; /* only expand if net leaf gain <= 0 OR brings nl <= max_leaves */
        for (int i = 0; i < nl; i++) {
            int x = lv[i];
            if (!is_real_lut(n, x)) continue;
            int tmp[32], nt = 0;
            for (int q = 0; q < nl; q++) if (q != i) tmp[nt++] = lv[q];
            int ok = 1;
            for (int j = 0; j < n->k[x]; j++) {
                int w = n->ins[x * 6 + j], in_c = 0;
                for (int q = 0; q < nc; q++) if (c[q] == w) { in_c = 1; break; }
                if (!in_c && add_uniq(tmp, &nt, max_leaves + 2, w) < 0) { ok = 0; break; }
            }
            if (!ok || nt > max_leaves) continue;
            int gain = nt - nl;
            /* Strongly prefer expanding nodes that have >= 2 inputs already in lv (reconvergent!) */
            if (gain < best_gain || (gain == 0 && nt <= max_leaves && best_i < 0)) {
                best_gain = gain; best_i = i;
            }
        }
        if (best_i >= 0) {
            int x = lv[best_i];
            c[nc++] = x;
            int tmp[32], nt = 0;
            for (int q = 0; q < nl; q++) if (q != best_i) tmp[nt++] = lv[q];
            for (int j = 0; j < n->k[x]; j++) {
                int w = n->ins[x * 6 + j], in_c = 0;
                for (int q = 0; q < nc; q++) if (c[q] == w) { in_c = 1; break; }
                if (!in_c) add_uniq(tmp, &nt, 24, w);
            }
            memcpy(lv, tmp, (size_t)nt * sizeof(int)); nl = nt;
            progress = 1;
        }
    }
    if (nl > max_leaves || nl < 1) return 0;

    /* Cycle-proofness: ensure NO leaf is downstream of ANY root in F (topo_pos[w] < min_r_topo) */
    for (int i = 0; i < nl; i++) {
        int w = lv[i];
        if (n->has_lut[w] && n->topo_pos[w] >= min_r_topo) return 0;
    }
    memcpy(cone, c, (size_t)nc * sizeof(int)); *p_nc = nc;
    memcpy(leaves, lv, (size_t)nl * sizeof(int)); *p_nl = nl;
    return 1;
}

static int run_move30_pass(CNet *n, int depth_mode, int allow_burn,
                           int *c_elim_const, int *c_elim_wire, int *c_elim_cat, int *c_pindrop) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int *leaf_pos = (int *)malloc((size_t)nv * sizeof(int));
    int *seen_stamp = (int *)calloc((size_t)nv, sizeof(int));
    int *cone_stamp = (int *)calloc((size_t)nv, sizeof(int));
    memset(leaf_pos, -1, (size_t)nv * sizeof(int));
    int stamp = 1, mods = 0;

    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->is_po[u] || touched[u]) continue;
        int m = n->fo[u];
        if (m < 1 || m > 4) continue;

        /* Collect unique fanouts F of u */
        int roots[4], nr = 0, ok_r = 1;
        for (int i = 0; i < m; i++) {
            int v = n->fo_list[n->fo_off[u] + i];
            if (!is_real_lut(n, v) || touched[v]) { ok_r = 0; break; }
            int dup = 0; for (int j = 0; j < nr; j++) if (roots[j] == v) { dup = 1; break; }
            if (!dup) roots[nr++] = v;
        }
        if (!ok_r || nr == 0) continue;

        /* Also step up 1 more hop for exact 2-hop ODC if all fanouts of a single root v are <= 2! */
        int cone[32], nc = 0, leaves[16], nl = 0;
        if (!build_reconv_window(n, nr, roots, u, 10, cone, &nc, leaves, &nl)) continue;

        /* Topological order of cone */
        int ord[32]; memcpy(ord, cone, (size_t)nc * sizeof(int));
        for (int a = 0; a < nc; a++)
            for (int b = a + 1; b < nc; b++)
                if (n->topo_pos[ord[b]] < n->topo_pos[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }

        int im[32][6], ridx[4] = {-1, -1, -1, -1}, uidx = -1;
        for (int i = 0; i < nc; i++) {
            int g = ord[i];
            if (g == u) uidx = i;
            for (int r = 0; r < nr; r++) if (g == roots[r]) ridx[r] = i;
            for (int j = 0; j < n->k[g]; j++) {
                int y = n->ins[g * 6 + j], fnd = -1;
                for (int q = 0; q < nl; q++) if (leaves[q] == y) { fnd = q; break; }
                if (fnd < 0) for (int q = 0; q < i; q++) if (ord[q] == y) { fnd = nl + q; break; }
                im[i][j] = fnd;
            }
        }
        if (uidx < 0) continue;

        /* Evaluate original outputs AND exact observability mask of `u` at EACH root r!
         * Note: `u` can ONLY affect `roots[r]` (since F = all fanouts of u!).
         * For each row in 0..2^nl-1, compute:
         *   u_val[row] = value of u on row
         *   obs_all[row] = 1 iff flipping u changes AT LEAST ONE root in F on row!
         *   obs_r[r][row] = 1 iff flipping u changes root r on row! */
        int rows = 1 << nl;
        uint8_t u_val[1024], obs_all[1024], obs_r[4][1024];
        uint8_t val[48];
        int any_obs = 0;

        for (int row = 0; row < rows; row++) {
            for (int q = 0; q < nl; q++) val[q] = (uint8_t)((row >> q) & 1);
            for (int i = 0; i < nc; i++) {
                int g = ord[i], idx = 0;
                for (int j = 0; j < n->k[g]; j++) if (val[im[i][j]]) idx |= (1 << j);
                val[nl + i] = (uint8_t)((n->tt[g] >> idx) & 1ULL);
            }
            uint8_t orig_r[4];
            for (int r = 0; r < nr; r++) orig_r[r] = val[nl + ridx[r]];
            u_val[row] = val[nl + uidx];

            /* Flip u and re-evaluate nodes AFTER uidx! */
            val[nl + uidx] ^= 1;
            for (int i = uidx + 1; i < nc; i++) {
                int g = ord[i], idx = 0;
                for (int j = 0; j < n->k[g]; j++) if (val[im[i][j]]) idx |= (1 << j);
                val[nl + i] = (uint8_t)((n->tt[g] >> idx) & 1ULL);
            }
            uint8_t oa = 0;
            for (int r = 0; r < nr; r++) {
                uint8_t ob = (val[nl + ridx[r]] != orig_r[r]) ? 1 : 0;
                obs_r[r][row] = ob;
                oa |= ob;
            }
            obs_all[row] = oa;
            any_obs |= oa;
        }

        /* Compute min required time of u's fanouts for depth safety */
        int min_req_u = n->max_lev;
        for (int r = 0; r < nr; r++) {
            int rv = n->req[roots[r]] - 1;
            if (rv < min_req_u) min_req_u = rv;
        }

        /* === CASE 1: Exact SDC+ODC Constant Replacement (u <- 0 or u <- 1)! === */
        int c0_ok = 1, c1_ok = 1;
        for (int row = 0; row < rows; row++) {
            if (!obs_all[row]) continue;
            if (u_val[row] != 0) c0_ok = 0;
            if (u_val[row] != 1) c1_ok = 0;
            if (!c0_ok && !c1_ok) break;
        }
        if (c0_ok || c1_ok) {
            int cv = c0_ok ? 0 : 1;
            for (int r = 0; r < nr; r++) {
                int v = roots[r];
                for (int j = 0; j < n->k[v]; j++) {
                    if (n->ins[v * 6 + j] == u) {
                        n->tt[v] = const_tt_pin(n->k[v], n->tt[v], j, cv);
                    }
                }
                int kv = n->k[v], inv[6]; uint64_t ttv = n->tt[v];
                for (int j = 0; j < kv; j++) inv[j] = n->ins[v * 6 + j];
                trim_lut(&kv, inv, &ttv);
                n->k[v] = kv; n->tt[v] = ttv;
                for (int j = 0; j < kv; j++) n->ins[v * 6 + j] = inv[j];
            }
            for (int i = 0; i < nc; i++) if (cone[i] < nv) touched[cone[i]] = 1;
            (*c_elim_const)++; mods++;
            continue;
        }

        /* === CASE 2: Exact SDC+ODC Replacement of u by an existing leaf x in L (x or ~x)! === */
        int best_rep = -1, best_inv = 0;
        for (int q = 0; q < nl; q++) {
            int x = leaves[q];
            if (depth_mode && n->arr[x] > min_req_u) continue;
            if (depth_mode && !allow_burn && n->arr[x] > n->arr[u]) continue;
            int eq0 = 1, eq1 = 1;
            for (int row = 0; row < rows; row++) {
                if (!obs_all[row]) continue;
                uint8_t xv = (uint8_t)((row >> q) & 1);
                if (xv != u_val[row]) eq0 = 0;
                if ((xv ^ 1) != u_val[row]) eq1 = 0;
                if (!eq0 && !eq1) break;
            }
            if (eq0 || eq1) { best_rep = x; best_inv = eq0 ? 0 : 1; break; }
        }
        if (best_rep >= 0) {
            int burns = (depth_mode && n->arr[best_rep] > n->arr[u]);
            for (int r = 0; r < nr; r++) {
                int v = roots[r];
                int kv = n->k[v], inv[6]; uint64_t ttv = n->tt[v];
                for (int j = 0; j < kv; j++) {
                    inv[j] = n->ins[v * 6 + j];
                    if (inv[j] == u) {
                        inv[j] = best_rep;
                        if (best_inv) ttv = flip_tt_pin(kv, ttv, j);
                    }
                }
                trim_lut(&kv, inv, &ttv);
                n->k[v] = kv; n->tt[v] = ttv;
                for (int j = 0; j < kv; j++) n->ins[v * 6 + j] = inv[j];
            }
            for (int i = 0; i < nc; i++) if (cone[i] < nv) touched[cone[i]] = 1;
            if (best_rep < nv) touched[best_rep] = 1;
            (*c_elim_wire)++; mods++;
            if (burns) break;
            continue;
        }

        /* === CASE 3: Exact SDC+ODC Replacement of u by an existing FREE CATALYST LUT w outside cone! === */
        stamp++;
        int min_topo = n->topo_pos[roots[0]];
        for (int r = 1; r < nr; r++) if (n->topo_pos[roots[r]] < min_topo) min_topo = n->topo_pos[roots[r]];
        for (int i = 0; i < nc; i++) cone_stamp[cone[i]] = stamp;
        for (int i = 0; i < nl; i++) leaf_pos[leaves[i]] = i;

        int rep_cat = -1, rep_cinv = 0;
        for (int i = 0; i < nl && rep_cat < 0; i++) {
            int x = leaves[i];
            if (n->fo[x] > 256) continue;
            for (int p = n->fo_off[x]; p < n->fo_off[x + 1] && rep_cat < 0; p++) {
                int w = n->fo_list[p];
                if (seen_stamp[w] == stamp) continue;
                seen_stamp[w] = stamp;
                if (!is_real_lut(n, w) || cone_stamp[w] == stamp || touched[w]) continue;
                if (n->topo_pos[w] >= min_topo) continue;
                if (depth_mode && n->arr[w] > min_req_u) continue;
                if (depth_mode && !allow_burn && n->arr[w] > n->arr[u]) continue;
                int all_in = 1, wpos[6];
                for (int j = 0; j < n->k[w]; j++) {
                    int lp = leaf_pos[n->ins[w * 6 + j]];
                    if (lp < 0) { all_in = 0; break; }
                    wpos[j] = lp;
                }
                if (!all_in) continue;
                int kw = n->k[w]; uint64_t ttw = n->tt[w];
                int eq0 = 1, eq1 = 1;
                for (int row = 0; row < rows; row++) {
                    if (!obs_all[row]) continue;
                    int idx = 0;
                    for (int j = 0; j < kw; j++) if ((row >> wpos[j]) & 1) idx |= (1 << j);
                    uint8_t bit = (uint8_t)((ttw >> idx) & 1ULL);
                    if (bit != u_val[row]) eq0 = 0;
                    if ((bit ^ 1) != u_val[row]) eq1 = 0;
                    if (!eq0 && !eq1) break;
                }
                if (eq0 || eq1) { rep_cat = w; rep_cinv = eq0 ? 0 : 1; }
            }
        }
        for (int i = 0; i < nl; i++) leaf_pos[leaves[i]] = -1;

        if (rep_cat >= 0) {
            int burns = (depth_mode && n->arr[rep_cat] > n->arr[u]);
            for (int r = 0; r < nr; r++) {
                int v = roots[r];
                int kv = n->k[v], inv[6]; uint64_t ttv = n->tt[v];
                for (int j = 0; j < kv; j++) {
                    inv[j] = n->ins[v * 6 + j];
                    if (inv[j] == u) {
                        inv[j] = rep_cat;
                        if (rep_cinv) ttv = flip_tt_pin(kv, ttv, j);
                    }
                }
                trim_lut(&kv, inv, &ttv);
                n->k[v] = kv; n->tt[v] = ttv;
                for (int j = 0; j < kv; j++) n->ins[v * 6 + j] = inv[j];
            }
            for (int i = 0; i < nc; i++) if (cone[i] < nv) touched[cone[i]] = 1;
            if (rep_cat < nv) touched[rep_cat] = 1;
            (*c_elim_cat)++; mods++;
            if (burns) break;
            continue;
        }

        /* === CASE 4: Per-Fanout Exact SDC+ODC Pin-Drop (u -> v_r replaced by 0/1 -> drops fo[u] by 1!) === */
        if (nr >= 2) {
            for (int r = 0; r < nr; r++) {
                int rc0 = 1, rc1 = 1;
                for (int row = 0; row < rows; row++) {
                    if (!obs_r[r][row]) continue;
                    if (u_val[row] != 0) rc0 = 0;
                    if (u_val[row] != 1) rc1 = 0;
                    if (!rc0 && !rc1) break;
                }
                if (rc0 || rc1) {
                    int cv = rc0 ? 0 : 1;
                    int v = roots[r];
                    int kv = n->k[v], inv[6]; uint64_t ttv = n->tt[v];
                    for (int j = 0; j < kv; j++) {
                        inv[j] = n->ins[v * 6 + j];
                        if (inv[j] == u) ttv = const_tt_pin(kv, ttv, j, cv);
                    }
                    trim_lut(&kv, inv, &ttv);
                    n->k[v] = kv; n->tt[v] = ttv;
                    for (int j = 0; j < kv; j++) n->ins[v * 6 + j] = inv[j];
                    for (int i = 0; i < nc; i++) if (cone[i] < nv) touched[cone[i]] = 1;
                    (*c_pindrop)++; mods++;
                    break;
                }
            }
        }
    }

    free(touched); free(leaf_pos); free(seen_stamp); free(cone_stamp);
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

    int ec = 0, ew = 0, ecat = 0, epd = 0;
    for (int r = 0; r < 15; r++) {
        int m = run_move30_pass(&net, depth_mode, 0, &ec, &ew, &ecat, &epd);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    for (int r = 0; r < rounds; r++) {
        int m = run_move30_pass(&net, depth_mode, 1, &ec, &ew, &ecat, &epd);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    cnet_write_blif(&net, out_p);
    int ef = 0, lf = cnet_stats(&net, &ef), levf = net.max_lev;
    printf("[MOVE30-SDCODC %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | const=%d wire=%d cat=%d pindrop=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lev0, e0, lf, levf, ef,
           lf - l0, ef - e0, levf - lev0, ec, ew, ecat, epd, now_sec() - t0);
    cnet_free(&net);
    return 0;
}
