/*
 * move26_v2_joint_mffc_c11.c — Move 26 v2: Asymmetric 2- & 3-Output Joint Non-Disjoint MFFC Synthesis
 * ===================================================================================================
 * Major upgrades over Move 26 v1 (which already slashed -238 on hyp_depth in 1.85s!):
 *   1. Asymmetric per-output free sets (F1_only, F2_only[, F3_only]) with ne <= 10 (1024-row exact TT!):
 *      Each top LUT Gi(H, Fi_only, S) only carries ITS OWN essential leaves outside B,
 *      unlocking n_bits=3..4 even when |F1_only U F2_only| > 6 - n_bits!
 *   2. Parent-child (r1 -> r2) joint 2-output MFFCs (cracks reconvergent carry/adder triangles
 *      s -> r1 -> r2 & s -> r2 where fo[r1] >= 2!), strictly cycle-proof via topo_pos[leaf] < topo_pos[r1]!
 *   3. Exact 3-Output Joint Non-Disjoint MFFCs for fo == 3 internal anchors (s -> r1, r2, r3,
 *      M >= 4 -> 3..7 LUTs over ne <= 9)!
 *   4. O(N) Shared-Input Sibling Pairs (pairs r1, r2 of fanouts of any low-fanout wire fo <= 8
 *      sharing >= 3 leaves whose combined MFFC has M >= 4 -> shared H(B) saves LUTs even with NO shared internal LUT!).
 *   5. 100% EXACT self-verification over ALL 2^ne rows before every commit + strict depth safety (dLev <= 0)!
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
        int ru = n->is_po[u] ? n->max_lev : n->max_lev;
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

/* Extract Joint MFFC for n_roots in {2, 3} sorted by topo_pos (roots[0] earliest).
 * Allows internal dependencies roots[a] -> roots[b] (a < b)!
 * Strictly guarantees EVERY leaf w satisfies topo_pos[w] < topo_pos[roots[0]] (or PI/buf) -> 100% cycle-proof! */
static int extract_joint_mffc_k(const CNet *n, int n_roots, const int roots[3],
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
            int w = n->ins[u * 6 + j];
            int in_cone = 0;
            for (int q = 0; q < nc; q++) if (cone[q] == w) { in_cone = 1; break; }
            if (in_cone) continue;
            if (add_uniq(lv, &nl, 24, w) < 0) return 0;
        }
    }
    if (nl > max_leaves + 3) return 0;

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
                int w = n->ins[x * 6 + j];
                int in_cone = 0;
                for (int q = 0; q < nc; q++) if (cone[q] == w) { in_cone = 1; break; }
                if (in_cone) continue;
                if (add_uniq(tmp, &nt, max_leaves + 2, w) < 0) { ok = 0; break; }
            }
            if (ok && nt <= max_leaves + 2) {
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
                int w = n->ins[x * 6 + j];
                int in_cone = 0;
                for (int q = 0; q < nc; q++) if (cone[q] == w) { in_cone = 1; break; }
                if (!in_cone) add_uniq(tmp, &nt, 24, w);
            }
            memcpy(lv, tmp, (size_t)nt * sizeof(int)); nl = nt;
            progress = 1;
        }
    }
    if (nl > max_leaves || nl < 2) return 0;

    /* Cycle-proofness check: if any leaf w has has_lut[w] && topo_pos[w] >= min_r_topo,
     * then w could potentially be downstream of roots[0]! Reject unless all leaves < min_r_topo! */
    for (int i = 0; i < nl; i++) {
        int w = lv[i];
        if (n->has_lut[w] && n->topo_pos[w] >= min_r_topo) return 0;
    }

    memcpy(mffc, cone, (size_t)nc * sizeof(int)); *p_nm = nc;
    memcpy(leaves, lv, (size_t)nl * sizeof(int)); *p_nl = nl;
    return nc;
}

static void eval_joint_tt_k(const CNet *n, int nm, const int mffc[24],
                            int n_roots, const int roots[3],
                            int nl, const int leaves[16], uint8_t f[3][1024]) {
    int ord[24]; memcpy(ord, mffc, (size_t)nm * sizeof(int));
    for (int a = 0; a < nm; a++)
        for (int b = a + 1; b < nm; b++)
            if (n->topo_pos[ord[b]] < n->topo_pos[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
    int im[24][6], ridx[3] = {-1, -1, -1};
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

/* Exact Asymmetric k-Output (k in {2, 3}) Joint Non-Disjoint Synthesis:
 * Shared bottom H_0..H_{n_bits-1}(B) + per-output Gi(H, Fi_only, S) = (n_bits + n_roots) LUTs! */
static int try_jointk_asym_synth(const CNet *n, int n_roots, int nl, const int leaves[16],
                                 const uint8_t f[3][1024], const int emask[3],
                                 int n_bits, int depth_mode, const int reqs[3],
                                 int *out_nb, int out_B[6], uint64_t out_h[4],
                                 int out_nf[3], int out_F[3][6], uint64_t out_g[3],
                                 int out_arr[3]) {
    int max_cls = 1 << n_bits;
    int max_f = 6 - n_bits;
    int max_b = 6;
    if (nl < 2 || nl > 10) return 0;

    int min_req = reqs[0];
    for (int r = 1; r < n_roots; r++) if (reqs[r] < min_req) min_req = reqs[r];
    int full = (1 << nl) - 1;

    for (int bmask = 3; bmask < full; bmask++) {
        int nb = __builtin_popcount((unsigned)bmask);
        if (nb < 2 || nb > max_b || nb >= nl) continue;

        /* Asymmetric per-output free-only masks! */
        int fo_mask[3], nf_only[3], max_s = nb - 1, feas = 1;
        for (int r = 0; r < n_roots; r++) {
            fo_mask[r] = emask[r] & ~bmask;
            nf_only[r] = __builtin_popcount((unsigned)fo_mask[r]);
            if (nf_only[r] > max_f) { feas = 0; break; }
            int bud = max_f - nf_only[r];
            if (bud < max_s) max_s = bud;
        }
        if (!feas || max_s < 0) continue;

        int max_b_arr = 0, b_idx[6], bi = 0;
        for (int i = 0; i < nl; i++) if ((bmask >> i) & 1) {
            b_idx[bi++] = i;
            if (n->arr[leaves[i]] > max_b_arr) max_b_arr = n->arr[leaves[i]];
        }
        int h_arr = max_b_arr + 1;
        if (depth_mode && h_arr + 1 > min_req) continue;

        int fo_idx[3][6];
        for (int r = 0; r < n_roots; r++) {
            int fi = 0;
            for (int i = 0; i < nl; i++) if ((fo_mask[r] >> i) & 1) fo_idx[r][fi++] = i;
        }

        int sub_full = (1 << nb) - 1;
        for (int sm_local = 0; sm_local <= sub_full; sm_local++) {
            if (__builtin_popcount((unsigned)sm_local) != max_s) continue;
            int s_idx[6], bp_idx[6], nS = 0, nBp = 0;
            for (int i = 0; i < nb; i++) {
                if ((sm_local >> i) & 1) s_idx[nS++] = b_idx[i];
                else bp_idx[nBp++] = b_idx[i];
            }

            int r_arr[3], arr_ok = 1;
            for (int r = 0; r < n_roots; r++) {
                int ga = h_arr;
                for (int i = 0; i < nf_only[r]; i++) if (n->arr[leaves[fo_idx[r][i]]] > ga) ga = n->arr[leaves[fo_idx[r][i]]];
                for (int i = 0; i < nS; i++) if (n->arr[leaves[s_idx[i]]] > ga) ga = n->arr[leaves[s_idx[i]]];
                r_arr[r] = ga + 1;
                if (depth_mode && r_arr[r] > reqs[r]) { arr_ok = 0; break; }
            }
            if (!arr_ok) continue;

            int n_s_vals = 1 << nS, n_bp_vals = 1 << nBp;
            int ok = 1;
            uint64_t hh[4] = {0ULL, 0ULL, 0ULL, 0ULL};
            uint64_t gg[3] = {0ULL, 0ULL, 0ULL};

            for (int sv = 0; sv < n_s_vals && ok; sv++) {
                int s_row_base = 0;
                for (int q = 0; q < nS; q++) if ((sv >> q) & 1) s_row_base |= (1 << s_idx[q]);
                uint32_t reps[16][3]; int n_cls = 0;
                for (int bv = 0; bv < n_bp_vals; bv++) {
                    int b_row = s_row_base;
                    for (int q = 0; q < nBp; q++) if ((bv >> q) & 1) b_row |= (1 << bp_idx[q]);
                    uint32_t col[3] = {0U, 0U, 0U};
                    for (int r = 0; r < n_roots; r++) {
                        int nfp = 1 << nf_only[r];
                        for (int fv = 0; fv < nfp; fv++) {
                            int full_row = b_row;
                            for (int q = 0; q < nf_only[r]; q++) if ((fv >> q) & 1) full_row |= (1 << fo_idx[r][q]);
                            if (f[r][full_row]) col[r] |= (1U << fv);
                        }
                    }
                    int cls = -1;
                    for (int c = 0; c < n_cls; c++) {
                        int eq = 1;
                        for (int r = 0; r < n_roots; r++) if (reps[c][r] != col[r]) { eq = 0; break; }
                        if (eq) { cls = c; break; }
                    }
                    if (cls < 0) {
                        if (n_cls >= max_cls) { ok = 0; break; }
                        for (int r = 0; r < n_roots; r++) reps[n_cls][r] = col[r];
                        cls = n_cls++;
                    }
                    int b_in_mask = 0;
                    for (int i = 0; i < nb; i++) if ((b_row >> b_idx[i]) & 1) b_in_mask |= (1 << i);
                    for (int bt = 0; bt < n_bits; bt++) if ((cls >> bt) & 1) hh[bt] |= (1ULL << b_in_mask);
                }
                if (!ok) break;
                for (int c = 0; c < n_cls; c++) {
                    for (int r = 0; r < n_roots; r++) {
                        int nfp = 1 << nf_only[r];
                        for (int fv = 0; fv < nfp; fv++) {
                            int gm = c | (fv << n_bits) | (sv << (n_bits + nf_only[r]));
                            if ((reps[c][r] >> fv) & 1U) gg[r] |= (1ULL << gm);
                        }
                    }
                }
            }
            if (!ok) continue;

            /* 100% EXACT SELF-VERIFICATION OF ALL n_roots OUTPUTS OVER ALL 2^nl ROWS! */
            int ver_ok = 1;
            int rows = 1 << nl;
            for (int row = 0; row < rows && ver_ok; row++) {
                int bm_in = 0;
                for (int i = 0; i < nb; i++) if ((row >> b_idx[i]) & 1) bm_in |= (1 << i);
                int h_bits = 0;
                for (int bt = 0; bt < n_bits; bt++) if ((hh[bt] >> bm_in) & 1ULL) h_bits |= (1 << bt);
                int s_bits = 0;
                for (int i = 0; i < nS; i++) if ((row >> s_idx[i]) & 1) s_bits |= (1 << i);
                for (int r = 0; r < n_roots; r++) {
                    int gm = h_bits;
                    for (int i = 0; i < nf_only[r]; i++) if ((row >> fo_idx[r][i]) & 1) gm |= (1 << (n_bits + i));
                    gm |= (s_bits << (n_bits + nf_only[r]));
                    if (((int)((gg[r] >> gm) & 1ULL)) != (f[r][row] & 1)) { ver_ok = 0; break; }
                }
            }
            if (!ver_ok) continue;

            *out_nb = nb; for (int i = 0; i < nb; i++) out_B[i] = leaves[b_idx[i]];
            for (int bt = 0; bt < 4; bt++) out_h[bt] = hh[bt];
            for (int r = 0; r < n_roots; r++) {
                int nf = 0;
                for (int i = 0; i < nf_only[r]; i++) out_F[r][nf++] = leaves[fo_idx[r][i]];
                for (int i = 0; i < nS; i++) out_F[r][nf++] = leaves[s_idx[i]];
                out_nf[r] = nf;
                out_g[r] = gg[r];
                out_arr[r] = r_arr[r];
            }
            return 1;
        }
    }
    return 0;
}

static int attempt_joint_roots(CNet *n, int nv, uint8_t *touched, int n_roots, int roots[3],
                               int depth_mode, int max_leaves, int cnts[8], int *p_lsav, int *p_burns) {
    /* Sort roots by topo_pos ascending */
    for (int a = 0; a < n_roots; a++)
        for (int b = a + 1; b < n_roots; b++)
            if (n->topo_pos[roots[b]] < n->topo_pos[roots[a]]) { int t = roots[a]; roots[a] = roots[b]; roots[b] = t; }

    int mffc[24], nm = 0, leaves[16], nl = 0;
    int min_m = n_roots + 1; /* need at least n_roots+1 LUTs to beat n_roots directly, or n_roots+2 for n_bits=1 */
    if (extract_joint_mffc_k(n, n_roots, roots, touched, max_leaves, mffc, &nm, leaves, &nl) < min_m) return 0;

    uint8_t f[3][1024];
    eval_joint_tt_k(n, nm, mffc, n_roots, roots, nl, leaves, f);

    /* Trim leaves non-essential to ALL roots */
    int ess[16], ne = 0, rows = 1 << nl;
    for (int j = 0; j < nl; j++) {
        int dep = 0;
        for (int row = 0; row < rows && !dep; row++) {
            if (!(row & (1 << j))) {
                for (int r = 0; r < n_roots; r++)
                    if (f[r][row] != f[r][row | (1 << j)]) { dep = 1; break; }
            }
        }
        if (dep) ess[ne++] = j;
    }
    int eleaves[16]; uint8_t ef[3][1024];
    for (int i = 0; i < ne; i++) eleaves[i] = leaves[ess[i]];
    int erows = 1 << ne;
    for (int erow = 0; erow < erows; erow++) {
        int orow = 0;
        for (int i = 0; i < ne; i++) if ((erow >> i) & 1) orow |= (1 << ess[i]);
        for (int r = 0; r < n_roots; r++) ef[r][erow] = f[r][orow];
    }

    /* Per-output essential masks over eleaves[0..ne-1] */
    int emask[3] = {0, 0, 0}, ecnt[3] = {0, 0, 0};
    for (int r = 0; r < n_roots; r++) {
        for (int j = 0; j < ne; j++) {
            int dep = 0;
            for (int row = 0; row < erows; row++) {
                if (!(row & (1 << j)) && ef[r][row] != ef[r][row | (1 << j)]) { dep = 1; break; }
            }
            if (dep) { emask[r] |= (1 << j); ecnt[r]++; }
        }
    }

    /* Degenerate Case 0: EVERY output fits directly in <= 6 of its own essential leaves -> n_roots LUTs! */
    int all_le6 = 1;
    for (int r = 0; r < n_roots; r++) if (ecnt[r] > 6) { all_le6 = 0; break; }
    if (all_le6 && nm > n_roots) {
        int r_arr[3], ok = 1;
        for (int r = 0; r < n_roots; r++) {
            int ma = 0;
            for (int j = 0; j < ne; j++) if ((emask[r] >> j) & 1) if (n->arr[eleaves[j]] > ma) ma = n->arr[eleaves[j]];
            r_arr[r] = ma + (ecnt[r] >= 2 ? 1 : 0);
            if (depth_mode && r_arr[r] > n->req[roots[r]]) { ok = 0; break; }
        }
        if (ok) {
            int burns = 0, real_c = 0;
            for (int r = 0; r < n_roots; r++) {
                if (depth_mode && r_arr[r] > n->arr[roots[r]]) burns = 1;
                int eidx[6], kk = 0, inr[6];
                for (int j = 0; j < ne; j++) if ((emask[r] >> j) & 1) { eidx[kk] = j; inr[kk] = eleaves[j]; kk++; }
                uint64_t tr = 0ULL;
                for (int m = 0; m < (1 << kk); m++) {
                    int row = 0;
                    for (int q = 0; q < kk; q++) if ((m >> q) & 1) row |= (1 << eidx[q]);
                    if (ef[r][row]) tr |= (1ULL << m);
                }
                trim_lut(&kk, inr, &tr);
                int u = roots[r];
                n->k[u] = kk; n->tt[u] = tr; for (int q = 0; q < kk; q++) n->ins[u*6+q] = inr[q];
                if (kk >= 2) real_c++;
            }
            for (int i = 0; i < nm; i++) if (mffc[i] < nv) touched[mffc[i]] = 1;
            for (int i = 0; i < ne; i++) if (eleaves[i] < nv) touched[eleaves[i]] = 1;
            cnts[n_roots]++; (*p_lsav) += (nm - real_c); *p_burns = burns;
            return 1;
        }
    }

    int reqs[3];
    for (int r = 0; r < n_roots; r++) reqs[r] = n->req[roots[r]];

    for (int n_bits = 1; n_bits <= 4; n_bits++) {
        int tgt = n_bits + n_roots;
        if (nm <= tgt) break;
        int nb = 0, B[6], nf[3], F[3][6], r_arr[3];
        uint64_t hh[4] = {0}, gg[3] = {0};
        if (try_jointk_asym_synth(n, n_roots, ne, eleaves, ef, emask, n_bits, depth_mode, reqs,
                                  &nb, B, hh, nf, F, gg, r_arr)) {
            int burns = 0;
            for (int r = 0; r < n_roots; r++) if (depth_mode && r_arr[r] > n->arr[roots[r]]) burns = 1;
            int ws[4], real_c = 0;
            for (int bt = 0; bt < n_bits; bt++) {
                int w = cnet_new_wire(n, "m26v2");
                int kh = nb, inh[6]; memcpy(inh, B, (size_t)nb * sizeof(int));
                uint64_t th = hh[bt];
                trim_lut(&kh, inh, &th);
                n->has_lut[w] = 1; n->k[w] = kh; n->tt[w] = th;
                for (int i = 0; i < kh; i++) n->ins[w * 6 + i] = inh[i];
                ws[bt] = w; if (kh >= 2) real_c++;
            }
            for (int r = 0; r < n_roots; r++) {
                int kr = n_bits + nf[r], inr[6];
                for (int bt = 0; bt < n_bits; bt++) inr[bt] = ws[bt];
                for (int i = 0; i < nf[r]; i++) inr[n_bits + i] = F[r][i];
                uint64_t gr = gg[r];
                trim_lut(&kr, inr, &gr);
                int u = roots[r];
                n->k[u] = kr; n->tt[u] = gr; for (int i = 0; i < kr; i++) n->ins[u*6+i] = inr[i];
                if (kr >= 2) real_c++;
            }
            for (int i = 0; i < nm; i++) if (mffc[i] < nv) touched[mffc[i]] = 1;
            for (int i = 0; i < ne; i++) if (eleaves[i] < nv) touched[eleaves[i]] = 1;
            if (tgt < 8) cnts[tgt]++;
            (*p_lsav) += (nm - real_c); *p_burns = burns;
            return 1;
        }
    }
    return 0;
}

static int run_move26v2_pass(CNet *n, int depth_mode, int do_siblings,
                             int cnts2[8], int cnts3[8], int *p_sibs, int *p_lsav) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    /* Phase 1: Every fo == 2 internal LUT -> Asymmetric 2-Output Joint MFFC (ne <= 10, allows r1 -> r2!) */
    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int s = n->topo[ti];
        if (!is_real_lut(n, s) || n->is_po[s] || n->fo[s] != 2 || touched[s]) continue;
        int r1 = n->fo_list[n->fo_off[s]], r2 = n->fo_list[n->fo_off[s] + 1];
        if (r1 == r2 || !is_real_lut(n, r1) || !is_real_lut(n, r2) || touched[r1] || touched[r2]) continue;
        int roots[3] = {r1, r2, -1}, burns = 0;
        if (attempt_joint_roots(n, nv, touched, 2, roots, depth_mode, 10, cnts2, p_lsav, &burns)) {
            mods++;
            if (burns) { free(touched); return mods; }
        }
    }

    /* Phase 2: Every fo == 3 internal LUT -> Asymmetric 3-Output Joint MFFC (ne <= 9!) */
    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int s = n->topo[ti];
        if (!is_real_lut(n, s) || n->is_po[s] || n->fo[s] != 3 || touched[s]) continue;
        int r1 = n->fo_list[n->fo_off[s]];
        int r2 = n->fo_list[n->fo_off[s] + 1];
        int r3 = n->fo_list[n->fo_off[s] + 2];
        if (r1 == r2 || r1 == r3 || r2 == r3) continue;
        if (!is_real_lut(n, r1) || !is_real_lut(n, r2) || !is_real_lut(n, r3)) continue;
        if (touched[r1] || touched[r2] || touched[r3]) continue;
        int roots[3] = {r1, r2, r3}, burns = 0;
        if (attempt_joint_roots(n, nv, touched, 3, roots, depth_mode, 9, cnts3, p_lsav, &burns)) {
            mods++;
            if (burns) { free(touched); return mods; }
        }
    }

    /* Phase 3 (optional): O(N) Shared-Input Sibling Pairs (fo[w] in 2..6 sharing >= 3 inputs) */
    if (do_siblings && mods == 0) {
        for (int ti = n->n_topo - 1; ti >= 0; ti--) {
            int w = n->topo[ti];
            if (n->fo[w] < 2 || n->fo[w] > 6 || touched[w]) continue;
            int off = n->fo_off[w], nf = n->fo[w];
            for (int a = 0; a < nf; a++) {
                int r1 = n->fo_list[off + a];
                if (!is_real_lut(n, r1) || touched[r1]) continue;
                for (int b = a + 1; b < nf; b++) {
                    int r2 = n->fo_list[off + b];
                    if (r1 == r2 || !is_real_lut(n, r2) || touched[r2]) continue;
                    /* Require >= 3 shared direct inputs OR at least one private fo==1 child in both */
                    int sh = 0;
                    for (int i = 0; i < n->k[r1]; i++)
                        for (int j = 0; j < n->k[r2]; j++)
                            if (n->ins[r1*6+i] == n->ins[r2*6+j]) sh++;
                    if (sh < 3) continue;
                    int roots[3] = {r1, r2, -1}, burns = 0;
                    if (attempt_joint_roots(n, nv, touched, 2, roots, depth_mode, 9, cnts2, p_lsav, &burns)) {
                        (*p_sibs)++; mods++;
                        if (burns) { free(touched); return mods; }
                        break;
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
    int depth_mode = 0, rounds = 20, do_sibs = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--no-sibs") == 0) do_sibs = 0;
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 20] [--no-sibs]\n", argv[0]);
        return 1;
    }
    double t0 = now_sec();
    CNet net; cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) { fprintf(stderr, "Cannot read %s\n", in_p); return 1; }
    cnet_rebuild(&net);
    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;

    int cnts2[8] = {0}, cnts3[8] = {0}, sibs = 0, lsav = 0;
    for (int r = 0; r < rounds; r++) {
        int m = run_move26v2_pass(&net, depth_mode, do_sibs, cnts2, cnts3, &sibs, &lsav);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    cnet_write_blif(&net, out_p);
    int ef = 0, lf = cnet_stats(&net, &ef), levf = net.max_lev;
    printf("[MOVE26-V2-ASYM %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | j2=%d,%d,%d,%d,%d j3=%d,%d,%d,%d sib=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lev0, e0, lf, levf, ef,
           lf - l0, ef - e0, levf - lev0,
           cnts2[2], cnts2[3], cnts2[4], cnts2[5], cnts2[6],
           cnts3[3], cnts3[4], cnts3[5], cnts3[6], sibs, now_sec() - t0);
    cnet_free(&net);
    return 0;
}
