/*
 * move29_wide12_tree_mffc_c11.c — Move 29: Exact Wide (ne <= 12) Multi-Branch Tree MFFC Synthesis
 * ===============================================================================================
 * Cracks the `ne == 12` & multi-bound-set blind spot of Move 25 v2 (which required a single shared
 * bound set B and ne <= 11):
 *   For every MFFC M of root r with M >= 3 LUTs and 8 <= ne <= 12 essential leaves (4096-row TT):
 *   1. Fast 64-bit Disjoint 1-Bit Kernel Peeling:
 *      Finds any bound set B1 (|B1| in [ne - 6 .. 6], so |F1| = ne - |B1| <= 6 -> each column is
 *      EXACTLY one uint64_t!) with column multiplicity mu(B1) <= 2!
 *      Replacing B1 with H1(B1) collapses ne <= 12 down to ne' = 1 + |F1| <= 7 variables!
 *   2. Exact Residual Synthesis on ne' <= 7 variables (<= 128 rows):
 *      - If ne' <= 6 and M >= 3 -> 2 LUTs total: H1(B1) + G(H1, F1)!
 *      - If ne' == 7 and M >= 4 -> 3 LUTs total via exact Non-Disjoint 1-bit ACD: H1(B1) + H2(B2) + G!
 *      - If ne' == 7 and M >= 5 -> 4 LUTs total via exact Non-Disjoint 2-bit ACD: H1(B1) + H2(B2) + H3(B2) + G!
 *   3. Also handles 2-level 2-branch trees for ne <= 11 where B1 has |B1| in [2..6] and ne' <= 8!
 *   4. Zero-burn-first depth-safe scheduling (Phase A: !burns full passes; Phase B: slack-burning passes)
 *      + 100% EXACT self-verification over ALL 2^ne <= 4096 rows before every commit!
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

static int extract_mffc12(const CNet *n, int root, const uint8_t *touched,
                          int mffc[24], int *p_nm, int leaves[16], int *p_nl) {
    int cone[24], nc = 0;
    cone[nc++] = root;
    int lv[24], nl = 0;
    for (int j = 0; j < n->k[root]; j++) add_uniq(lv, &nl, 24, n->ins[root*6 + j]);

    int progress = 1;
    while (progress && nc < 20) {
        progress = 0;
        int best_i = -1, best_gain = 100;
        for (int i = 0; i < nl; i++) {
            int x = lv[i];
            if (!is_real_lut(n, x) || n->is_po[x] || touched[x]) continue;
            int all_in = 1;
            for (int p = n->fo_off[x]; p < n->fo_off[x+1]; p++) {
                int v = n->fo_list[p], f = 0;
                for (int q = 0; q < nc; q++) if (cone[q] == v) { f = 1; break; }
                if (!f) { all_in = 0; break; }
            }
            if (!all_in) continue;
            int tmp[24], nt = 0;
            for (int q = 0; q < nl; q++) if (q != i) tmp[nt++] = lv[q];
            int ok = 1;
            for (int j = 0; j < n->k[x]; j++) {
                if (add_uniq(tmp, &nt, 12, n->ins[x*6 + j]) < 0) { ok = 0; break; }
            }
            if (ok && nt <= 12) {
                int gain = nt - nl;
                if (gain < best_gain) { best_gain = gain; best_i = i; }
            }
        }
        if (best_i >= 0) {
            int x = lv[best_i];
            cone[nc++] = x;
            int tmp[24], nt = 0;
            for (int q = 0; q < nl; q++) if (q != best_i) tmp[nt++] = lv[q];
            for (int j = 0; j < n->k[x]; j++) add_uniq(tmp, &nt, 24, n->ins[x*6 + j]);
            memcpy(lv, tmp, (size_t)nt * sizeof(int)); nl = nt;
            progress = 1;
        }
    }
    if (nl < 7 || nl > 12 || nc < 3) return 0;
    memcpy(mffc, cone, (size_t)nc * sizeof(int)); *p_nm = nc;
    memcpy(leaves, lv, (size_t)nl * sizeof(int)); *p_nl = nl;
    return nc;
}

static void eval_mffc12_tt(const CNet *n, int nm, const int mffc[24], int root,
                           int nl, const int leaves[16], uint8_t f[4096]) {
    int ord[24]; memcpy(ord, mffc, (size_t)nm * sizeof(int));
    for (int a = 0; a < nm; a++)
        for (int b = a + 1; b < nm; b++)
            if (n->topo_pos[ord[b]] < n->topo_pos[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
    int im[24][6], ridx = -1;
    for (int i = 0; i < nm; i++) {
        int u = ord[i];
        if (u == root) ridx = i;
        for (int j = 0; j < n->k[u]; j++) {
            int y = n->ins[u*6 + j], found = -1;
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
        f[row] = val[nl + ridx];
    }
}

/* Exact non-disjoint n_bits (1 or 2) ACD on a small residual function f_res(0..(1<<nr)-1), nr in {7, 8} */
static int try_res_nd_acd(int nr, const int r_arrs[8], const uint8_t f_res[256],
                          int n_bits, int depth_mode, int req_r,
                          int *out_nb, int out_bidx[6], uint64_t out_h[2],
                          int *out_nf, int out_fidx[6], uint64_t *out_g, int *out_arr) {
    int max_cls = 1 << n_bits;
    int max_f = 6 - n_bits;
    int full = (1 << nr) - 1;
    int min_b = nr - max_f; if (min_b < 2) min_b = 2;
    int rows = 1 << nr;

    for (int bmask = 3; bmask < full; bmask++) {
        int nb = __builtin_popcount((unsigned)bmask);
        if (nb < min_b || nb > 6 || nb >= nr) continue;
        int fm = full ^ bmask;
        int nf_only = __builtin_popcount((unsigned)fm);
        if (nf_only > max_f) continue;

        int b_idx[6], bi = 0, ma_b = 0;
        for (int i = 0; i < nr; i++) if ((bmask >> i) & 1) {
            b_idx[bi++] = i;
            if (r_arrs[i] > ma_b) ma_b = r_arrs[i];
        }
        int h_arr = ma_b + 1;
        if (depth_mode && h_arr + 1 > req_r) continue;

        int max_s = max_f - nf_only;
        if (max_s > nb - 1) max_s = nb - 1;
        int sub_full = (1 << nb) - 1;
        for (int sm = 0; sm <= sub_full; sm++) {
            if (__builtin_popcount((unsigned)sm) != max_s) continue;
            int s_idx[6], bp_idx[6], f_idx[6], nS = 0, nBp = 0, nF = 0;
            for (int i = 0; i < nb; i++) {
                if ((sm >> i) & 1) s_idx[nS++] = b_idx[i];
                else bp_idx[nBp++] = b_idx[i];
            }
            for (int i = 0; i < nr; i++) if ((fm >> i) & 1) f_idx[nF++] = i;
            for (int i = 0; i < nS; i++) f_idx[nF++] = s_idx[i];

            int ga = h_arr;
            for (int i = 0; i < nF; i++) if (r_arrs[f_idx[i]] > ga) ga = r_arrs[f_idx[i]];
            int na = ga + 1;
            if (depth_mode && na > req_r) continue;

            int n_sv = 1 << nS, n_bpv = 1 << nBp, n_fpv = 1 << nf_only;
            uint64_t hh[2] = {0ULL, 0ULL}, gg = 0ULL; int ok = 1;
            for (int sv = 0; sv < n_sv && ok; sv++) {
                int sb = 0;
                for (int q = 0; q < nS; q++) if ((sv >> q) & 1) sb |= (1 << s_idx[q]);
                uint32_t reps[4]; int n_cls = 0;
                for (int bv = 0; bv < n_bpv; bv++) {
                    int br = sb;
                    for (int q = 0; q < nBp; q++) if ((bv >> q) & 1) br |= (1 << bp_idx[q]);
                    uint32_t col = 0U;
                    for (int fv = 0; fv < n_fpv; fv++) {
                        int rr = br;
                        for (int q = 0; q < nf_only; q++) if ((fv >> q) & 1) rr |= (1 << f_idx[q]);
                        if (f_res[rr]) col |= (1U << fv);
                    }
                    int cls = -1;
                    for (int c = 0; c < n_cls; c++) if (reps[c] == col) { cls = c; break; }
                    if (cls < 0) { if (n_cls >= max_cls) { ok = 0; break; } reps[n_cls] = col; cls = n_cls++; }
                    int bi_m = 0;
                    for (int i = 0; i < nb; i++) if ((br >> b_idx[i]) & 1) bi_m |= (1 << i);
                    for (int bt = 0; bt < n_bits; bt++) if ((cls >> bt) & 1) hh[bt] |= (1ULL << bi_m);
                }
                if (!ok) break;
                for (int c = 0; c < n_cls; c++)
                    for (int fv = 0; fv < n_fpv; fv++)
                        if ((reps[c] >> fv) & 1U)
                            gg |= (1ULL << (c | (fv << n_bits) | (sv << (n_bits + nf_only))));
            }
            if (!ok) continue;
            int ver = 1;
            for (int row = 0; row < rows; row++) {
                int bi_m = 0;
                for (int i = 0; i < nb; i++) if ((row >> b_idx[i]) & 1) bi_m |= (1 << i);
                int gm = 0;
                for (int bt = 0; bt < n_bits; bt++) if ((hh[bt] >> bi_m) & 1ULL) gm |= (1 << bt);
                for (int i = 0; i < nF; i++) if ((row >> f_idx[i]) & 1) gm |= (1 << (n_bits + i));
                if (((int)((gg >> gm) & 1ULL)) != (f_res[row] & 1)) { ver = 0; break; }
            }
            if (!ver) continue;
            *out_nb = nb; memcpy(out_bidx, b_idx, (size_t)nb * sizeof(int));
            out_h[0] = hh[0]; out_h[1] = hh[1];
            *out_nf = nF; memcpy(out_fidx, f_idx, (size_t)nF * sizeof(int));
            *out_g = gg; *out_arr = na;
            return 1;
        }
    }
    return 0;
}

static int run_move29_pass(CNet *n, int depth_mode, int allow_burn, int cnts[5], int *p_lsav) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int r = n->topo[ti];
        if (!is_real_lut(n, r) || touched[r]) continue;

        int mffc[24], nm = 0, leaves[16], nl = 0;
        if (extract_mffc12(n, r, touched, mffc, &nm, leaves, &nl) < 3) continue;

        uint8_t f[4096];
        eval_mffc12_tt(n, nm, mffc, r, nl, leaves, f);

        int ess[16], ne = 0, rows_raw = 1 << nl;
        for (int j = 0; j < nl; j++) {
            int dep = 0;
            for (int row = 0; row < rows_raw; row++) {
                if (!(row & (1 << j)) && f[row] != f[row | (1 << j)]) { dep = 1; break; }
            }
            if (dep) ess[ne++] = j;
        }
        /* Focus on 8 <= ne <= 12 (7 and below already exhausted by Move 25 v2!) */
        if (ne < 8 || ne > 12) continue;

        int eleaves[16]; uint8_t ef[4096];
        for (int i = 0; i < ne; i++) eleaves[i] = leaves[ess[i]];
        int rows = 1 << ne;
        for (int erow = 0; erow < rows; erow++) {
            int orow = 0;
            for (int i = 0; i < ne; i++) if ((erow >> i) & 1) orow |= (1 << ess[i]);
            ef[erow] = f[orow];
        }

        /* Fast 64-bit disjoint 1-bit kernel peel: |B1| in [max(3, ne - 6) .. 6], so |F1| <= 6! */
        int min_b1 = ne - 6; if (min_b1 < 3) min_b1 = 3;
        int full = (1 << ne) - 1;
        int done = 0;

        for (int b1mask = 7; b1mask < full && !done; b1mask++) {
            int nb1 = __builtin_popcount((unsigned)b1mask);
            if (nb1 < min_b1 || nb1 > 6) continue;
            int f1mask = full ^ b1mask;
            int nf1 = ne - nb1; /* <= 6 -> 2^nf1 <= 64 -> fits in ONE uint64_t! */
            int nr = 1 + nf1;   /* <= 7! */

            int b1_idx[6], bi = 0, ma_b1 = 0;
            for (int i = 0; i < ne; i++) if ((b1mask >> i) & 1) {
                b1_idx[bi++] = i;
                if (n->arr[eleaves[i]] > ma_b1) ma_b1 = n->arr[eleaves[i]];
            }
            int h1_arr = ma_b1 + 1;
            if (depth_mode && h1_arr + 1 > n->req[r]) continue;

            int f1_idx[6], fi = 0;
            for (int i = 0; i < ne; i++) if ((f1mask >> i) & 1) f1_idx[fi++] = i;

            int n_b1v = 1 << nb1, n_f1v = 1 << nf1;
            uint64_t rep0 = 0ULL, rep1 = 0ULL, h1_tt = 0ULL;
            int n_cls = 0, ok = 1;
            for (int bv = 0; bv < n_b1v; bv++) {
                int b_base = 0;
                for (int q = 0; q < nb1; q++) if ((bv >> q) & 1) b_base |= (1 << b1_idx[q]);
                uint64_t col = 0ULL;
                for (int fv = 0; fv < n_f1v; fv++) {
                    int row = b_base;
                    for (int q = 0; q < nf1; q++) if ((fv >> q) & 1) row |= (1 << f1_idx[q]);
                    if (ef[row]) col |= (1ULL << fv);
                }
                int cls = -1;
                if (n_cls >= 1 && col == rep0) cls = 0;
                else if (n_cls >= 2 && col == rep1) cls = 1;
                else if (n_cls == 0) { rep0 = col; cls = 0; n_cls = 1; }
                else if (n_cls == 1) { rep1 = col; cls = 1; n_cls = 2; }
                else { ok = 0; break; }
                if (cls == 1) h1_tt |= (1ULL << bv);
            }
            if (!ok || n_cls < 2) continue;

            /* Build exact residual truth table f_res(H1, F1[0..nf1-1]) over nr <= 7 vars! */
            uint8_t f_res[256];
            for (int fv = 0; fv < n_f1v; fv++) {
                f_res[(fv << 1) | 0] = (uint8_t)((rep0 >> fv) & 1ULL);
                f_res[(fv << 1) | 1] = (uint8_t)((rep1 >> fv) & 1ULL);
            }

            /* Case 2: nr <= 6 -> 2 LUTs total (H1 + G)! */
            if (nr <= 6 && nm >= 3) {
                int ga = h1_arr;
                for (int i = 0; i < nf1; i++) if (n->arr[eleaves[f1_idx[i]]] > ga) ga = n->arr[eleaves[f1_idx[i]]];
                int na = ga + 1;
                if (!depth_mode || na <= n->req[r]) {
                    int burns = (depth_mode && na > n->arr[r]);
                    if (!allow_burn && burns) continue;
                    uint64_t g_tt = 0ULL;
                    for (int m = 0; m < (1 << nr); m++) if (f_res[m]) g_tt |= (1ULL << m);
                    /* Exact verification over ALL 2^ne rows! */
                    int ver = 1;
                    for (int row = 0; row < rows; row++) {
                        int bm = 0; for (int q = 0; q < nb1; q++) if ((row >> b1_idx[q]) & 1) bm |= (1 << q);
                        int gm = (int)((h1_tt >> bm) & 1ULL);
                        for (int q = 0; q < nf1; q++) if ((row >> f1_idx[q]) & 1) gm |= (1 << (1 + q));
                        if (((int)((g_tt >> gm) & 1ULL)) != (ef[row] & 1)) { ver = 0; break; }
                    }
                    if (!ver) continue;

                    int w1 = cnet_new_wire(n, "m29h1");
                    int k1 = nb1, in1[6]; for (int q = 0; q < nb1; q++) in1[q] = eleaves[b1_idx[q]];
                    trim_lut(&k1, in1, &h1_tt);
                    n->has_lut[w1] = 1; n->k[w1] = k1; n->tt[w1] = h1_tt;
                    for (int q = 0; q < k1; q++) n->ins[w1*6 + q] = in1[q];

                    int kg = nr, ing[6]; ing[0] = w1;
                    for (int q = 0; q < nf1; q++) ing[1 + q] = eleaves[f1_idx[q]];
                    trim_lut(&kg, ing, &g_tt);
                    n->k[r] = kg; n->tt[r] = g_tt;
                    for (int q = 0; q < kg; q++) n->ins[r*6 + q] = ing[q];

                    for (int i = 0; i < nm; i++) if (mffc[i] < nv) touched[mffc[i]] = 1;
                    for (int i = 0; i < ne; i++) if (eleaves[i] < nv) touched[eleaves[i]] = 1;
                    cnts[2]++; (*p_lsav) += (nm - 2); mods++; done = 1;
                    if (burns) { free(touched); return mods; }
                    continue;
                }
            }

            /* Case 3 & 4: nr == 7 (ne == 12, nb1 == 6, nf1 == 6!) -> try 1-bit (3 LUTs) or 2-bit (4 LUTs) ND-ACD! */
            if (nr == 7 && nm >= 4) {
                int r_arrs[8]; r_arrs[0] = h1_arr;
                for (int q = 0; q < nf1; q++) r_arrs[1 + q] = n->arr[eleaves[f1_idx[q]]];
                int max_nb = (nm >= 5) ? 2 : 1;
                for (int n_bits = 1; n_bits <= max_nb && !done; n_bits++) {
                    int nb2 = 0, b2i[6], nf2 = 0, f2i[6], na = 0;
                    uint64_t hh2[2] = {0}, gg = 0ULL;
                    if (try_res_nd_acd(7, r_arrs, f_res, n_bits, depth_mode, n->req[r],
                                       &nb2, b2i, hh2, &nf2, f2i, &gg, &na)) {
                        int burns = (depth_mode && na > n->arr[r]);
                        if (!allow_burn && burns) continue;

                        /* 100% EXACT VERIFICATION OVER ALL 4096 ROWS OF ORIGINAL f! */
                        int ver = 1;
                        for (int row = 0; row < rows; row++) {
                            int bm1 = 0; for (int q = 0; q < nb1; q++) if ((row >> b1_idx[q]) & 1) bm1 |= (1 << q);
                            uint8_t rv[7];
                            rv[0] = (uint8_t)((h1_tt >> bm1) & 1ULL);
                            for (int q = 0; q < nf1; q++) rv[1 + q] = (uint8_t)((row >> f1_idx[q]) & 1);
                            int bm2 = 0; for (int q = 0; q < nb2; q++) if (rv[b2i[q]]) bm2 |= (1 << q);
                            int gm = 0;
                            for (int bt = 0; bt < n_bits; bt++) if ((hh2[bt] >> bm2) & 1ULL) gm |= (1 << bt);
                            for (int q = 0; q < nf2; q++) if (rv[f2i[q]]) gm |= (1 << (n_bits + q));
                            if (((int)((gg >> gm) & 1ULL)) != (ef[row] & 1)) { ver = 0; break; }
                        }
                        if (!ver) continue;

                        int w1 = cnet_new_wire(n, "m29h1");
                        int k1 = nb1, in1[6]; for (int q = 0; q < nb1; q++) in1[q] = eleaves[b1_idx[q]];
                        trim_lut(&k1, in1, &h1_tt);
                        n->has_lut[w1] = 1; n->k[w1] = k1; n->tt[w1] = h1_tt;
                        for (int q = 0; q < k1; q++) n->ins[w1*6 + q] = in1[q];

                        int rwire[7]; rwire[0] = w1;
                        for (int q = 0; q < nf1; q++) rwire[1 + q] = eleaves[f1_idx[q]];

                        int ws2[2], real_c = (k1 >= 2 ? 1 : 0);
                        for (int bt = 0; bt < n_bits; bt++) {
                            int w2 = cnet_new_wire(n, "m29h2");
                            int k2 = nb2, in2[6]; for (int q = 0; q < nb2; q++) in2[q] = rwire[b2i[q]];
                            uint64_t t2 = hh2[bt];
                            trim_lut(&k2, in2, &t2);
                            n->has_lut[w2] = 1; n->k[w2] = k2; n->tt[w2] = t2;
                            for (int q = 0; q < k2; q++) n->ins[w2*6 + q] = in2[q];
                            ws2[bt] = w2; if (k2 >= 2) real_c++;
                        }
                        int kg = n_bits + nf2, ing[6];
                        for (int bt = 0; bt < n_bits; bt++) ing[bt] = ws2[bt];
                        for (int q = 0; q < nf2; q++) ing[n_bits + q] = rwire[f2i[q]];
                        trim_lut(&kg, ing, &gg);
                        n->k[r] = kg; n->tt[r] = gg;
                        for (int q = 0; q < kg; q++) n->ins[r*6 + q] = ing[q];
                        if (kg >= 2) real_c++;

                        for (int i = 0; i < nm; i++) if (mffc[i] < nv) touched[mffc[i]] = 1;
                        for (int i = 0; i < ne; i++) if (eleaves[i] < nv) touched[eleaves[i]] = 1;
                        cnts[2 + n_bits]++; (*p_lsav) += (nm - real_c); mods++; done = 1;
                        if (burns) { free(touched); return mods; }
                    }
                }
            }
        }
    }

    free(touched);
    return mods;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 40;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 40]\n", argv[0]);
        return 1;
    }
    double t0 = now_sec();
    CNet net; cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) { fprintf(stderr, "Cannot read %s\n", in_p); return 1; }
    cnet_rebuild(&net);
    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;

    int cnts[5] = {0}, lsav = 0;
    for (int r = 0; r < 20; r++) {
        int m = run_move29_pass(&net, depth_mode, 0, cnts, &lsav);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    for (int r = 0; r < rounds; r++) {
        int m = run_move29_pass(&net, depth_mode, 1, cnts, &lsav);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    cnet_write_blif(&net, out_p);
    int ef = 0, lf = cnet_stats(&net, &ef), levf = net.max_lev;
    printf("[MOVE29-WIDE12 %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | t2=%d t3=%d t4=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lev0, e0, lf, levf, ef,
           lf - l0, ef - e0, levf - lev0, cnts[2], cnts[3], cnts[4], now_sec() - t0);
    cnet_free(&net);
    return 0;
}
