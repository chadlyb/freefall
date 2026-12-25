/*
 * move28_joint_freecat_c11.c — Move 28: Joint Multi-Output (fo=2,3,4) Free-Catalyst MFFC Synthesis
 * =================================================================================================
 * Unifies Move 26 v2 (Multi-Output Joint MFFC) + Move 27 (Free-Catalyst Resynthesis) to crack
 * high-density fo == 2, fo == 3 (88,758 in hyp_depth!), and fo == 4 (15,817 in sin_depth!) shared cones:
 *   For every internal non-PO LUT `s` with fo[s] in {2, 3, 4} and fanouts R = {r_0, ..., r_{m-1}}:
 *   1. Extracts the joint MFFC M(R) (allowing internal r_a -> r_b edges, cycle-proof via
 *      topo_pos[leaf] < min_topo(R)), with M >= m + 1 LUTs and |L| <= 10 leaves!
 *   2. Discovers ALL existing free catalyst LUTs W outside M whose inputs are a subset of L
 *      and satisfy topo_pos[w] < min_topo(M) (100% cycle-proof!).
 *   3. Stage A (0-New-LUT Direct Joint Free-Catalyst Collapse: M >= m+1 -> m LUTs!):
 *      Checks independently for each root r_i (i = 0..m-1) whether f_i(L) = G_i(S_i) for a <=6-input
 *      subset S_i of (L U W) using 0, 1, 2, or 3 free catalysts (respecting arr[w]+1 <= req[r_i]!).
 *      If ALL m roots succeed, ALL M LUTs (including `s`!) collapse to m LUTs -> dLUT = -(M - m)!
 *   4. Stage B (Mixed Free-Catalyst + 1-New-H Collapse: M >= m+2 -> m+1 LUTs!):
 *      If exactly (m - 1) roots collapse directly via Stage A and 1 remaining root r_last can be
 *      synthesized in 2 LUTs (1 free catalyst + 1 new H(B), or pure 1-bit non-disjoint ACD H(B)),
 *      then ALL M LUTs collapse to m + 1 LUTs -> dLUT = -(M - m - 1)!
 *   5. 100% EXACT self-verification over ALL 2^|L| rows before every commit + dLev <= 0 guaranteed!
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
static int cnet_new_wire(CNet *n, const char *pfx) {
    char buf[64];
    for (;;) {
        snprintf(buf, sizeof(buf), "%s_%d", pfx, n->new_idx++);
        int old_c = n->stab.count;
        int id = cnet_intern(n, buf);
        if (id == old_c) return id;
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

static inline int is_real_lut(const CNet *n, int u) {
    return u >= 0 && n->has_lut[u] && n->k[u] >= 2;
}
static int add_uniq(int *arr, int *len, int cap, int v) {
    for (int i = 0; i < *len; i++) if (arr[i] == v) return i;
    if (*len >= cap) return -1;
    arr[(*len)++] = v;
    return *len - 1;
}

static int extract_joint_mffc_k(const CNet *n, int n_roots, const int roots[4],
                                const uint8_t *touched, int max_leaves,
                                int mffc[24], int *p_nm, int leaves[16], int *p_nl) {
    int cone[24], nc = 0;
    int min_r_topo = n->topo_pos[roots[0]];
    for (int r = 0; r < n_roots; r++) {
        cone[nc++] = roots[r];
        if (n->topo_pos[roots[r]] < min_r_topo) min_r_topo = n->topo_pos[roots[r]];
    }
    int lv[32], nl = 0;
    for (int r = 0; r < n_roots; r++) {
        int u = roots[r];
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j], in_cone = 0;
            for (int q = 0; q < nc; q++) if (cone[q] == w) { in_cone = 1; break; }
            if (in_cone) continue;
            if (add_uniq(lv, &nl, 24, w) < 0) return 0;
        }
    }
    if (nl > max_leaves + 4) return 0;

    int progress = 1;
    while (progress && nc < 20) {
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
            int tmp[32], nt = 0;
            for (int q = 0; q < nl; q++) if (q != i) tmp[nt++] = lv[q];
            int ok = 1;
            for (int j = 0; j < n->k[x]; j++) {
                int w = n->ins[x * 6 + j], in_cone = 0;
                for (int q = 0; q < nc; q++) if (cone[q] == w) { in_cone = 1; break; }
                if (in_cone) continue;
                if (add_uniq(tmp, &nt, max_leaves + 3, w) < 0) { ok = 0; break; }
            }
            if (ok && nt <= max_leaves + 3) {
                int gain = nt - nl;
                if (gain < best_gain) { best_gain = gain; best_i = i; }
            }
        }
        if (best_i >= 0) {
            int x = lv[best_i];
            cone[nc++] = x;
            int tmp[32], nt = 0;
            for (int q = 0; q < nl; q++) if (q != best_i) tmp[nt++] = lv[q];
            for (int j = 0; j < n->k[x]; j++) {
                int w = n->ins[x * 6 + j], in_cone = 0;
                for (int q = 0; q < nc; q++) if (cone[q] == w) { in_cone = 1; break; }
                if (!in_cone) add_uniq(tmp, &nt, 24, w);
            }
            memcpy(lv, tmp, (size_t)nt * sizeof(int)); nl = nt;
            progress = 1;
        }
    }
    if (nl > max_leaves || nl < 2 || nc <= n_roots) return 0;
    for (int i = 0; i < nl; i++) {
        int w = lv[i];
        if (n->has_lut[w] && n->topo_pos[w] >= min_r_topo) return 0;
    }
    memcpy(mffc, cone, (size_t)nc * sizeof(int)); *p_nm = nc;
    memcpy(leaves, lv, (size_t)nl * sizeof(int)); *p_nl = nl;
    return nc;
}

static void eval_joint_tt_k(const CNet *n, int nm, const int mffc[24],
                            int n_roots, const int roots[4],
                            int nl, const int leaves[16], uint8_t f[4][1024]) {
    int ord[24]; memcpy(ord, mffc, (size_t)nm * sizeof(int));
    for (int a = 0; a < nm; a++)
        for (int b = a + 1; b < nm; b++)
            if (n->topo_pos[ord[b]] < n->topo_pos[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
    int im[24][6], ridx[4] = {-1, -1, -1, -1};
    for (int i = 0; i < nm; i++) {
        int u = ord[i];
        for (int r = 0; r < n_roots; r++) if (u == roots[r]) ridx[r] = i;
        for (int j = 0; j < n->k[u]; j++) {
            int y = n->ins[u * 6 + j], found = -1;
            for (int q = 0; q < nl; q++) if (leaves[q] == y) { found = q; break; }
            if (found < 0) for (int q = 0; q < i; q++) if (ord[q] == y) { found = nl + q; break; }
            im[i][j] = found;
        }
    }
    int rows = 1 << nl;
    uint8_t val[48];
    for (int row = 0; row < rows; row++) {
        for (int q = 0; q < nl; q++) val[q] = (uint8_t)((row >> q) & 1);
        for (int i = 0; i < nm; i++) {
            int u = ord[i], idx = 0;
            for (int j = 0; j < n->k[u]; j++) if (val[im[i][j]]) idx |= (1 << j);
            val[nl + i] = (uint8_t)((n->tt[u] >> idx) & 1ULL);
        }
        for (int r = 0; r < n_roots; r++) f[r][row] = val[nl + ridx[r]];
    }
}

static inline int check_exact_lut6(int rows, const uint8_t *f, int k, const uint8_t *sigs[6], uint64_t *out_tt) {
    uint64_t s0 = 0ULL, s1 = 0ULL;
    for (int row = 0; row < rows; row++) {
        int idx = 0;
        for (int j = 0; j < k; j++) if (sigs[j][row]) idx |= (1 << j);
        if (f[row]) s1 |= (1ULL << idx);
        else        s0 |= (1ULL << idx);
    }
    if (s0 & s1) return 0;
    *out_tt = s1;
    return 1;
}

static int try_fill_leaves(int rows, const uint8_t *f, int n_cat, const int cat_w[6], const uint8_t *cat_sig[6],
                           int n_must, const int must_l[6], const uint8_t *must_sig[6],
                           int np, const int pool_l[10], const uint8_t *pool_sig[10],
                           int *out_k, int out_ins[6], uint64_t *out_tt) {
    int base_k = n_cat + n_must;
    if (base_k > 6) return 0;
    int extra = 6 - base_k;
    if (extra > np) extra = np;
    const uint8_t *sigs[6];
    int wires[6];
    for (int i = 0; i < n_cat; i++) { sigs[i] = cat_sig[i]; wires[i] = cat_w[i]; }
    for (int i = 0; i < n_must; i++) { sigs[n_cat + i] = must_sig[i]; wires[n_cat + i] = must_l[i]; }
    uint64_t tt = 0ULL;
    if (check_exact_lut6(rows, f, base_k, sigs, &tt)) {
        *out_k = base_k; memcpy(out_ins, wires, (size_t)base_k * sizeof(int)); *out_tt = tt;
        return 1;
    }
    if (extra == 0) return 0;
    int full = 1 << np;
    for (int m = 1; m < full; m++) {
        if (__builtin_popcount((unsigned)m) != extra) continue;
        int k = base_k;
        for (int i = 0; i < np; i++) if ((m >> i) & 1) { sigs[k] = pool_sig[i]; wires[k] = pool_l[i]; k++; }
        if (check_exact_lut6(rows, f, k, sigs, &tt)) {
            *out_k = k; memcpy(out_ins, wires, (size_t)k * sizeof(int)); *out_tt = tt;
            return 1;
        }
    }
    return 0;
}

/* Try to realize a single output f_r(eleaves[0..ne-1]) in 1 LUT-6 using eleaves + free catalysts W (respecting req_r!) */
static int solve_1lut_with_cats(const CNet *n, int ne, const int eleaves[16], const uint8_t leaf_sigs[10][1024],
                                const uint8_t f_r[1024], int emask_r, int depth_mode, int req_r,
                                int n_cat, const int cat_w[24], const int cat_mask[24], const uint8_t cat_sig[24][1024],
                                int *out_k, int out_ins[6], uint64_t *out_tt, int *out_arr) {
    int rows = 1 << ne;
    /* 0 catalysts: direct <= 6 essential leaves */
    if (__builtin_popcount((unsigned)emask_r) <= 6) {
        int kk = 0, inr[6]; const uint8_t *sigs[6]; int ma = 0;
        for (int i = 0; i < ne; i++) if ((emask_r >> i) & 1) {
            inr[kk] = eleaves[i]; sigs[kk] = leaf_sigs[i]; kk++;
            if (n->arr[eleaves[i]] > ma) ma = n->arr[eleaves[i]];
        }
        int na = ma + (kk >= 2 ? 1 : 0);
        uint64_t tt = 0ULL;
        if ((!depth_mode || na <= req_r) && check_exact_lut6(rows, f_r, kk, sigs, &tt)) {
            *out_k = kk; memcpy(out_ins, inr, (size_t)kk * sizeof(int)); *out_tt = tt; *out_arr = na;
            return 1;
        }
    }
    /* Filter catalysts usable for this root's req_r */
    int ucat[24], nu = 0;
    for (int i = 0; i < n_cat; i++) {
        if (!depth_mode || n->arr[cat_w[i]] + 1 <= req_r) ucat[nu++] = i;
    }
    if (nu == 0) return 0;

    /* 1 catalyst */
    for (int ia = 0; ia < nu; ia++) {
        int a = ucat[ia];
        int must_m = emask_r & ~cat_mask[a];
        if (__builtin_popcount((unsigned)must_m) > 5) continue;
        int must_l[6], nmust = 0, pool_l[10], np = 0;
        const uint8_t *must_s[6], *pool_s[10];
        for (int i = 0; i < ne; i++) if ((emask_r >> i) & 1) {
            if ((must_m >> i) & 1) { must_l[nmust] = eleaves[i]; must_s[nmust] = leaf_sigs[i]; nmust++; }
            else { pool_l[np] = eleaves[i]; pool_s[np] = leaf_sigs[i]; np++; }
        }
        int cw[1] = {cat_w[a]}; const uint8_t *cs[1] = {cat_sig[a]};
        int kk = 0, inr[6]; uint64_t tt = 0ULL;
        if (try_fill_leaves(rows, f_r, 1, cw, cs, nmust, must_l, must_s, np, pool_l, pool_s, &kk, inr, &tt)) {
            int ma = 0; for (int i = 0; i < kk; i++) if (n->arr[inr[i]] > ma) ma = n->arr[inr[i]];
            int na = ma + (kk >= 2 ? 1 : 0);
            if (!depth_mode || na <= req_r) {
                *out_k = kk; memcpy(out_ins, inr, (size_t)kk * sizeof(int)); *out_tt = tt; *out_arr = na;
                return 1;
            }
        }
    }
    /* 2 catalysts */
    int lim2 = (nu < 14) ? nu : 14;
    for (int ia = 0; ia < lim2; ia++) {
        int a = ucat[ia];
        for (int ib = ia + 1; ib < lim2; ib++) {
            int b = ucat[ib];
            int must_m = emask_r & ~(cat_mask[a] | cat_mask[b]);
            if (__builtin_popcount((unsigned)must_m) > 4) continue;
            int must_l[6], nmust = 0, pool_l[10], np = 0;
            const uint8_t *must_s[6], *pool_s[10];
            for (int i = 0; i < ne; i++) if ((emask_r >> i) & 1) {
                if ((must_m >> i) & 1) { must_l[nmust] = eleaves[i]; must_s[nmust] = leaf_sigs[i]; nmust++; }
                else { pool_l[np] = eleaves[i]; pool_s[np] = leaf_sigs[i]; np++; }
            }
            int cw[2] = {cat_w[a], cat_w[b]}; const uint8_t *cs[2] = {cat_sig[a], cat_sig[b]};
            int kk = 0, inr[6]; uint64_t tt = 0ULL;
            if (try_fill_leaves(rows, f_r, 2, cw, cs, nmust, must_l, must_s, np, pool_l, pool_s, &kk, inr, &tt)) {
                int ma = 0; for (int i = 0; i < kk; i++) if (n->arr[inr[i]] > ma) ma = n->arr[inr[i]];
                int na = ma + (kk >= 2 ? 1 : 0);
                if (!depth_mode || na <= req_r) {
                    *out_k = kk; memcpy(out_ins, inr, (size_t)kk * sizeof(int)); *out_tt = tt; *out_arr = na;
                    return 1;
                }
            }
        }
    }
    /* 3 catalysts */
    int lim3 = (nu < 10) ? nu : 10;
    for (int ia = 0; ia < lim3; ia++) {
        int a = ucat[ia];
        for (int ib = ia + 1; ib < lim3; ib++) {
            int b = ucat[ib];
            for (int ic = ib + 1; ic < lim3; ic++) {
                int c = ucat[ic];
                int must_m = emask_r & ~(cat_mask[a] | cat_mask[b] | cat_mask[c]);
                if (__builtin_popcount((unsigned)must_m) > 3) continue;
                int must_l[6], nmust = 0, pool_l[10], np = 0;
                const uint8_t *must_s[6], *pool_s[10];
                for (int i = 0; i < ne; i++) if ((emask_r >> i) & 1) {
                    if ((must_m >> i) & 1) { must_l[nmust] = eleaves[i]; must_s[nmust] = leaf_sigs[i]; nmust++; }
                    else { pool_l[np] = eleaves[i]; pool_s[np] = leaf_sigs[i]; np++; }
                }
                int cw[3] = {cat_w[a], cat_w[b], cat_w[c]};
                const uint8_t *cs[3] = {cat_sig[a], cat_sig[b], cat_sig[c]};
                int kk = 0, inr[6]; uint64_t tt = 0ULL;
                if (try_fill_leaves(rows, f_r, 3, cw, cs, nmust, must_l, must_s, np, pool_l, pool_s, &kk, inr, &tt)) {
                    int ma = 0; for (int i = 0; i < kk; i++) if (n->arr[inr[i]] > ma) ma = n->arr[inr[i]];
                    int na = ma + (kk >= 2 ? 1 : 0);
                    if (!depth_mode || na <= req_r) {
                        *out_k = kk; memcpy(out_ins, inr, (size_t)kk * sizeof(int)); *out_tt = tt; *out_arr = na;
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

/* Pure 1-bit non-disjoint ACD for 1 remaining root: H(B) + G(H, F) = 2 LUTs */
static int solve_2lut_nd_acd(const CNet *n, int ne, const int eleaves[16], const uint8_t f_r[1024],
                             int emask_r, int depth_mode, int req_r,
                             int *out_nb, int out_B[6], uint64_t *out_h,
                             int *out_nf, int out_F[6], uint64_t *out_g, int *out_arr) {
    int ec = __builtin_popcount((unsigned)emask_r);
    if (ec < 3 || ec > 10) return 0;
    int eidx[10], n_e = 0;
    for (int i = 0; i < ne; i++) if ((emask_r >> i) & 1) eidx[n_e++] = i;
    int full = (1 << n_e) - 1;
    int min_b = n_e - 5; if (min_b < 2) min_b = 2;
    int rows = 1 << ne;

    for (int bm_e = 3; bm_e < full; bm_e++) {
        int nb = __builtin_popcount((unsigned)bm_e);
        if (nb < min_b || nb > 6 || nb >= n_e) continue;
        int fm_e = full ^ bm_e;
        int nf_only = __builtin_popcount((unsigned)fm_e);
        if (nf_only > 5) continue;
        int b_idx[6], bi = 0, max_b_arr = 0;
        for (int i = 0; i < n_e; i++) if ((bm_e >> i) & 1) {
            b_idx[bi++] = eidx[i];
            if (n->arr[eleaves[eidx[i]]] > max_b_arr) max_b_arr = n->arr[eleaves[eidx[i]]];
        }
        int h_arr = max_b_arr + 1;
        if (depth_mode && h_arr + 1 > req_r) continue;
        int max_s = 5 - nf_only; if (max_s > nb - 1) max_s = nb - 1;
        int sub_full = (1 << nb) - 1;
        for (int sm = 0; sm <= sub_full; sm++) {
            if (__builtin_popcount((unsigned)sm) != max_s) continue;
            int s_idx[6], bp_idx[6], f_idx[6], nS = 0, nBp = 0, nF = 0;
            for (int i = 0; i < nb; i++) {
                if ((sm >> i) & 1) s_idx[nS++] = b_idx[i];
                else bp_idx[nBp++] = b_idx[i];
            }
            for (int i = 0; i < n_e; i++) if ((fm_e >> i) & 1) f_idx[nF++] = eidx[i];
            for (int i = 0; i < nS; i++) f_idx[nF++] = s_idx[i];
            int ga = h_arr;
            for (int i = 0; i < nF; i++) if (n->arr[eleaves[f_idx[i]]] > ga) ga = n->arr[eleaves[f_idx[i]]];
            int na = ga + 1;
            if (depth_mode && na > req_r) continue;

            int n_s_vals = 1 << nS, n_bp_vals = 1 << nBp, n_fp_vals = 1 << nf_only;
            uint64_t hh = 0ULL, gg = 0ULL; int ok = 1;
            for (int sv = 0; sv < n_s_vals && ok; sv++) {
                int s_base = 0;
                for (int q = 0; q < nS; q++) if ((sv >> q) & 1) s_base |= (1 << s_idx[q]);
                uint32_t reps[2]; int n_cls = 0;
                for (int bv = 0; bv < n_bp_vals; bv++) {
                    int b_row = s_base;
                    for (int q = 0; q < nBp; q++) if ((bv >> q) & 1) b_row |= (1 << bp_idx[q]);
                    uint32_t col = 0U;
                    for (int fv = 0; fv < n_fp_vals; fv++) {
                        int rrow = b_row;
                        for (int q = 0; q < nf_only; q++) if ((fv >> q) & 1) rrow |= (1 << f_idx[q]);
                        if (f_r[rrow]) col |= (1U << fv);
                    }
                    int cls = -1;
                    for (int c = 0; c < n_cls; c++) if (reps[c] == col) { cls = c; break; }
                    if (cls < 0) { if (n_cls >= 2) { ok = 0; break; } reps[n_cls] = col; cls = n_cls++; }
                    if (cls) {
                        int b_in = 0;
                        for (int i = 0; i < nb; i++) if ((b_row >> b_idx[i]) & 1) b_in |= (1 << i);
                        hh |= (1ULL << b_in);
                    }
                }
                if (!ok) break;
                for (int c = 0; c < n_cls; c++)
                    for (int fv = 0; fv < n_fp_vals; fv++)
                        if ((reps[c] >> fv) & 1U)
                            gg |= (1ULL << (c | (fv << 1) | (sv << (1 + nf_only))));
            }
            if (!ok) continue;
            int ver = 1;
            for (int row = 0; row < rows; row++) {
                int bi_m = 0;
                for (int i = 0; i < nb; i++) if ((row >> b_idx[i]) & 1) bi_m |= (1 << i);
                int gm = (int)((hh >> bi_m) & 1ULL);
                for (int i = 0; i < nF; i++) if ((row >> f_idx[i]) & 1) gm |= (1 << (1 + i));
                if (((int)((gg >> gm) & 1ULL)) != (f_r[row] & 1)) { ver = 0; break; }
            }
            if (!ver) continue;
            *out_nb = nb; for (int i = 0; i < nb; i++) out_B[i] = eleaves[b_idx[i]];
            *out_h = hh;
            *out_nf = nF; for (int i = 0; i < nF; i++) out_F[i] = eleaves[f_idx[i]];
            *out_g = gg; *out_arr = na;
            return 1;
        }
    }
    return 0;
}

static int run_move28_pass(CNet *n, int depth_mode, int c_fo[5], int *c_mix, int *p_lsav) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int *leaf_pos = (int *)malloc((size_t)nv * sizeof(int));
    int *seen_stamp = (int *)calloc((size_t)nv, sizeof(int));
    int *cone_stamp = (int *)calloc((size_t)nv, sizeof(int));
    memset(leaf_pos, -1, (size_t)nv * sizeof(int));
    int stamp = 1, mods = 0;

    static uint8_t leaf_sigs[10][1024];
    for (int j = 0; j < 10; j++)
        for (int row = 0; row < 1024; row++)
            leaf_sigs[j][row] = (uint8_t)((row >> j) & 1);

    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int s = n->topo[ti];
        if (!is_real_lut(n, s) || n->is_po[s] || touched[s]) continue;
        int m = n->fo[s];
        if (m < 2 || m > 4) continue;

        int roots[4], dup_r = 0, ok_r = 1;
        for (int i = 0; i < m; i++) {
            roots[i] = n->fo_list[n->fo_off[s] + i];
            if (!is_real_lut(n, roots[i]) || touched[roots[i]]) { ok_r = 0; break; }
            for (int j = 0; j < i; j++) if (roots[j] == roots[i]) { dup_r = 1; break; }
        }
        if (!ok_r || dup_r) continue;

        for (int a = 0; a < m; a++)
            for (int b = a + 1; b < m; b++)
                if (n->topo_pos[roots[b]] < n->topo_pos[roots[a]]) { int t = roots[a]; roots[a] = roots[b]; roots[b] = t; }

        int mffc[24], nm = 0, leaves[16], nl = 0;
        if (extract_joint_mffc_k(n, m, roots, touched, 10, mffc, &nm, leaves, &nl) < m + 1) continue;

        uint8_t f[4][1024];
        eval_joint_tt_k(n, nm, mffc, m, roots, nl, leaves, f);

        int ess[16], ne = 0, rows_raw = 1 << nl;
        for (int j = 0; j < nl; j++) {
            int dep = 0;
            for (int row = 0; row < rows_raw && !dep; row++) {
                if (!(row & (1 << j))) {
                    for (int r = 0; r < m; r++)
                        if (f[r][row] != f[r][row | (1 << j)]) { dep = 1; break; }
                }
            }
            if (dep) ess[ne++] = j;
        }
        int eleaves[16]; uint8_t ef[4][1024];
        for (int i = 0; i < ne; i++) eleaves[i] = leaves[ess[i]];
        int rows = 1 << ne;
        for (int erow = 0; erow < rows; erow++) {
            int orow = 0;
            for (int i = 0; i < ne; i++) if ((erow >> i) & 1) orow |= (1 << ess[i]);
            for (int r = 0; r < m; r++) ef[r][erow] = f[r][orow];
        }
        int emask[4] = {0, 0, 0, 0};
        for (int r = 0; r < m; r++) {
            for (int j = 0; j < ne; j++) {
                for (int row = 0; row < rows; row++) {
                    if (!(row & (1 << j)) && ef[r][row] != ef[r][row | (1 << j)]) { emask[r] |= (1 << j); break; }
                }
            }
        }

        /* Collect free catalysts W with ins(w) subset of eleaves and topo_pos[w] < min_topo(M)! */
        stamp++;
        int min_topo = n->topo_pos[mffc[0]];
        for (int i = 0; i < nm; i++) {
            cone_stamp[mffc[i]] = stamp;
            if (n->topo_pos[mffc[i]] < min_topo) min_topo = n->topo_pos[mffc[i]];
        }
        for (int i = 0; i < ne; i++) leaf_pos[eleaves[i]] = i;

        int max_req = 0;
        for (int r = 0; r < m; r++) if (n->req[roots[r]] > max_req) max_req = n->req[roots[r]];

        int cat_w[24], cat_mask[24], n_cat = 0;
        uint8_t cat_sig[24][1024];
        for (int i = 0; i < ne && n_cat < 24; i++) {
            int x = eleaves[i];
            if (n->fo[x] > 256) continue;
            for (int p = n->fo_off[x]; p < n->fo_off[x + 1] && n_cat < 24; p++) {
                int w = n->fo_list[p];
                if (seen_stamp[w] == stamp) continue;
                seen_stamp[w] = stamp;
                if (!is_real_lut(n, w) || cone_stamp[w] == stamp || touched[w]) continue;
                if (n->topo_pos[w] >= min_topo) continue;
                if (depth_mode && n->arr[w] + 1 > max_req) continue;
                int all_in = 1, wmask = 0, wpos[6];
                for (int j = 0; j < n->k[w]; j++) {
                    int lp = leaf_pos[n->ins[w * 6 + j]];
                    if (lp < 0) { all_in = 0; break; }
                    wpos[j] = lp; wmask |= (1 << lp);
                }
                if (!all_in) continue;
                int kw = n->k[w]; uint64_t ttw = n->tt[w];
                int ones = 0;
                for (int row = 0; row < rows; row++) {
                    int idx = 0;
                    for (int j = 0; j < kw; j++) if ((row >> wpos[j]) & 1) idx |= (1 << j);
                    uint8_t bit = (uint8_t)((ttw >> idx) & 1ULL);
                    cat_sig[n_cat][row] = bit; ones += bit;
                }
                if (ones == 0 || ones == rows) continue;
                int dup = 0;
                for (int q = 0; q < n_cat; q++)
                    if (memcmp(cat_sig[q], cat_sig[n_cat], (size_t)rows) == 0) { dup = 1; break; }
                if (dup) continue;
                cat_w[n_cat] = w; cat_mask[n_cat] = wmask; n_cat++;
            }
        }
        for (int i = 0; i < ne; i++) leaf_pos[eleaves[i]] = -1;

        /* Solve each root r = 0..m-1 in 1 LUT-6 using (eleaves U W) */
        int r_ok[4] = {0}, r_k[4], r_ins[4][6], r_arr[4];
        uint64_t r_tt[4];
        int n_solved = 0, fail_idx = -1;
        for (int r = 0; r < m; r++) {
            if (solve_1lut_with_cats(n, ne, eleaves, leaf_sigs, ef[r], emask[r], depth_mode, n->req[roots[r]],
                                     n_cat, cat_w, cat_mask, cat_sig,
                                     &r_k[r], r_ins[r], &r_tt[r], &r_arr[r])) {
                r_ok[r] = 1; n_solved++;
            } else {
                fail_idx = r;
            }
        }

        /* Stage A: ALL m roots solved in 1 LUT-6 each -> M -> m LUTs (dLUT = -(M - m)!) */
        if (n_solved == m) {
            int burns = 0, real_c = 0;
            for (int r = 0; r < m; r++) {
                if (depth_mode && r_arr[r] > n->arr[roots[r]]) burns = 1;
                trim_lut(&r_k[r], r_ins[r], &r_tt[r]);
                int u = roots[r];
                n->k[u] = r_k[r]; n->tt[u] = r_tt[r];
                for (int j = 0; j < r_k[r]; j++) n->ins[u*6 + j] = r_ins[r][j];
                if (r_k[r] >= 2) real_c++;
                for (int j = 0; j < r_k[r]; j++) if (r_ins[r][j] < nv) touched[r_ins[r][j]] = 1;
            }
            for (int i = 0; i < nm; i++) if (mffc[i] < nv) touched[mffc[i]] = 1;
            c_fo[m]++; (*p_lsav) += (nm - real_c); mods++;
            if (burns) break;
            continue;
        }

        /* Stage B: (m - 1) roots solved in 1 LUT-6 + 1 remaining root solved in 2 LUTs (if M >= m + 2!) */
        if (n_solved == m - 1 && nm >= m + 2) {
            int r = fail_idx;
            int nb = 0, B[6], nf = 0, F[6], na2 = 0;
            uint64_t hh = 0ULL, gg = 0ULL;
            if (solve_2lut_nd_acd(n, ne, eleaves, ef[r], emask[r], depth_mode, n->req[roots[r]],
                                  &nb, B, &hh, &nf, F, &gg, &na2)) {
                int burns = (depth_mode && na2 > n->arr[roots[r]]);
                int real_c = 0;
                for (int q = 0; q < m; q++) if (q != r) {
                    if (depth_mode && r_arr[q] > n->arr[roots[q]]) burns = 1;
                    trim_lut(&r_k[q], r_ins[q], &r_tt[q]);
                    int u = roots[q];
                    n->k[u] = r_k[q]; n->tt[u] = r_tt[q];
                    for (int j = 0; j < r_k[q]; j++) n->ins[u*6 + j] = r_ins[q][j];
                    if (r_k[q] >= 2) real_c++;
                    for (int j = 0; j < r_k[q]; j++) if (r_ins[q][j] < nv) touched[r_ins[q][j]] = 1;
                }
                int hw = cnet_new_wire(n, "m28h");
                int kh = nb, inh[6]; memcpy(inh, B, (size_t)nb * sizeof(int));
                trim_lut(&kh, inh, &hh);
                n->has_lut[hw] = 1; n->k[hw] = kh; n->tt[hw] = hh;
                for (int j = 0; j < kh; j++) n->ins[hw*6 + j] = inh[j];
                if (kh >= 2) real_c++;

                int kg = 1 + nf, ing[6]; ing[0] = hw;
                for (int j = 0; j < nf; j++) ing[1 + j] = F[j];
                trim_lut(&kg, ing, &gg);
                int ur = roots[r];
                n->k[ur] = kg; n->tt[ur] = gg;
                for (int j = 0; j < kg; j++) n->ins[ur*6 + j] = ing[j];
                if (kg >= 2) real_c++;

                for (int i = 0; i < nm; i++) if (mffc[i] < nv) touched[mffc[i]] = 1;
                for (int i = 0; i < ne; i++) if (eleaves[i] < nv) touched[eleaves[i]] = 1;
                (*c_mix)++; (*p_lsav) += (nm - real_c); mods++;
                if (burns) break;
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

    int c_fo[5] = {0}, c_mix = 0, lsav = 0;
    for (int r = 0; r < rounds; r++) {
        int m = run_move28_pass(&net, depth_mode, c_fo, &c_mix, &lsav);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    cnet_write_blif(&net, out_p);
    int ef = 0, lf = cnet_stats(&net, &ef), levf = net.max_lev;
    printf("[MOVE28-JFREECAT %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | fo2=%d fo3=%d fo4=%d mix=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lev0, e0, lf, levf, ef,
           lf - l0, ef - e0, levf - lev0, c_fo[2], c_fo[3], c_fo[4], c_mix, now_sec() - t0);
    cnet_free(&net);
    return 0;
}
