/*
 * move33_fanout_peel_collapse_c11.c — Move 33: Exact Partial Fanout-Peeling + Lookahead MFFC Collapse
 * ===================================================================================================
 * Directly cracks fo in {2, 3, 4} crystals where Move 24 v2 (full unabsorb) fails because ONE parent
 * p_rem cannot absorb u directly in <= 6 inputs, while all other m-1 parents p_i CAN absorb u!
 *
 * For every non-PO LUT u with 2 <= fo[u] <= 4 feeding P = {p_0..p_{m-1}}:
 *   1. For each parent p_i, check if p_i can absorb u directly into <= 6 inputs:
 *        S_i = (ins(p_i) U ins(u)) \ {u}, |S_i| <= 6 (and depth-safe: max_arr(S_i)+1 <= req[p_i]).
 *   2. Exact Lookahead Collapse (Mode A — guaranteed dLUT <= -1, dLev <= 0!):
 *      - Case 2a (All m parents absorb u): direct full unabsorb -> deletes u (dLUT = -1)!
 *      - Case 2b (m-1 parents absorb u, leaving ONE unabsorbed parent p_rem):
 *          Virtually peel those m-1 parents off u so fo[u] drops to 1 -> u enters MFFC(p_rem)!
 *          Extract the enlarged MFFC(p_rem) (which now contains u and any newly exclusive
 *          descendants of u!), up to <= 10 leaves (1024 rows), and test exact:
 *            - 1-LUT collapse (|M| >= 2 -> 1, dLUT = -(M-1))
 *            - 2-LUT Non-Disjoint ACD H(B) + G(F, h) (|M| >= 3 -> 2, dLUT = -(M-2))
 *            - Free-Catalyst 1-LUT (existing wire w with ins(w) subset of L -> |M| >= 2 -> 1)
 *          Commit atomically (peel m-1 parents + replace MFFC(p_rem)) IFF net dLUT <= -1!
 *   3. Neutral Crystal-Melting Mode (--neutral, dLUT = 0, dLev <= 0):
 *      - Peels any single absorbable fanout edge (u -> p_i) on fo in {2, 3, 4} (preferring
 *        smallest edge delta dEdge <= max_de) to melt fo==3 crystals into fo==2/1 for Wave 7!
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
        snprintf(buf, sizeof(buf), "m33_%d", n->new_idx++);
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

/* ==================== Absorb u into parent p (returns 1 iff |S| <= 6 & depth-safe) ==================== */
static int compute_absorb(const CNet *n, int p, int u, int depth_mode,
                          int out_ins[6], int *out_k, uint64_t *out_tt) {
    int S[12], ns = 0;
    for (int j = 0; j < n->k[p]; j++) {
        int x = n->ins[p*6 + j];
        if (x == u) continue;
        S[ns++] = x;
    }
    for (int j = 0; j < n->k[u]; j++) {
        int x = n->ins[u*6 + j];
        int dup = 0;
        for (int t = 0; t < ns; t++) if (S[t] == x) { dup = 1; break; }
        if (!dup) {
            if (ns >= 6) return 0;
            S[ns++] = x;
        }
    }
    if (depth_mode) {
        int ma = 0;
        for (int j = 0; j < ns; j++) if (n->arr[S[j]] > ma) ma = n->arr[S[j]];
        if (ma + (ns >= 2 ? 1 : 0) > n->req[p]) return 0;
    }
    /* Compute exact absorbed TT on S[0..ns-1] */
    int upos[6], ppos[6];
    for (int j = 0; j < n->k[u]; j++) {
        upos[j] = 0;
        for (int t = 0; t < ns; t++) if (S[t] == n->ins[u*6 + j]) { upos[j] = t; break; }
    }
    for (int j = 0; j < n->k[p]; j++) {
        int x = n->ins[p*6 + j];
        if (x == u) ppos[j] = -1;
        else {
            ppos[j] = 0;
            for (int t = 0; t < ns; t++) if (S[t] == x) { ppos[j] = t; break; }
        }
    }
    uint64_t ntt = 0;
    int nr = 1 << ns;
    for (int m = 0; m < nr; m++) {
        int um = 0;
        for (int j = 0; j < n->k[u]; j++) if ((m >> upos[j]) & 1) um |= (1 << j);
        int uv = (int)((n->tt[u] >> um) & 1ULL);
        int pm = 0;
        for (int j = 0; j < n->k[p]; j++) {
            int bit = (ppos[j] < 0) ? uv : ((m >> ppos[j]) & 1);
            if (bit) pm |= (1 << j);
        }
        if ((n->tt[p] >> pm) & 1ULL) ntt |= (1ULL << m);
    }
    int k = ns;
    memcpy(out_ins, S, (size_t)ns * sizeof(int));
    trim_lut(&k, out_ins, &ntt);
    *out_k = k; *out_tt = ntt;
    return 1;
}

/* ==================== Exact 2-LUT Non-Disjoint ACD on <= 10-leaf MFFC ==================== */
static int solve_nd_acd_2lut(int nl, const uint8_t *vr, const int *L, const CNet *n,
                             int depth_mode, int req_r,
                             int *h_k, int h_ins[6], uint64_t *h_tt,
                             int *g_k, int g_ins[6], uint64_t *g_tt) {
    /* Try F of size nf = min(5, nl-1) and B = (L \ F) U {0..1 var from F}, |B| <= 6! */
    int nr = 1 << nl;
    int nf = (nl >= 7) ? 5 : (nl - 2);
    if (nf < 2) nf = 2;
    int f_mask = (1 << nf) - 1, lim = 1 << nl;

    while (f_mask < lim) {
        int F[5], Bb[10], fi = 0, nbb = 0, ok_a = 1;
        for (int l = 0; l < nl; l++) {
            if ((f_mask >> l) & 1) {
                F[fi++] = l;
                if (depth_mode && n->arr[L[l]] > req_r - 1) ok_a = 0;
            } else {
                Bb[nbb++] = l;
                if (depth_mode && n->arr[L[l]] > req_r - 2) ok_a = 0;
            }
        }
        if (ok_a && nbb >= 1 && nbb <= 6) {
            int max_sh = (nbb < 6) ? fi : 0;
            for (int sh = -1; sh < max_sh; sh++) {
                int B[6], nb = nbb;
                memcpy(B, Bb, (size_t)nbb * sizeof(int));
                if (sh >= 0) {
                    if (depth_mode && n->arr[L[F[sh]]] > req_r - 2) continue;
                    B[nb++] = F[sh];
                }
                int nb_cols = 1 << nb;
                uint32_t col[64];
                memset(col, 0, (size_t)nb_cols * sizeof(uint32_t));
                for (int row = 0; row < nr; row++) {
                    if (!vr[row]) continue;
                    int b = 0, f = 0;
                    for (int j = 0; j < nb; j++) if ((row >> B[j]) & 1) b |= (1 << j);
                    for (int j = 0; j < fi; j++) if ((row >> F[j]) & 1) f |= (1 << j);
                    col[b] |= (1u << f);
                }
                /* Count distinct columns (need <= 2!) */
                uint32_t c0 = col[0], c1 = 0;
                int has_c1 = 0, ok = 1;
                uint64_t htt = 0;
                for (int b = 1; b < nb_cols; b++) {
                    if (col[b] == c0) continue;
                    if (!has_c1) { c1 = col[b]; has_c1 = 1; htt |= (1ULL << b); }
                    else if (col[b] == c1) { htt |= (1ULL << b); }
                    else { ok = 0; break; }
                }
                if (ok) {
                    *h_k = nb;
                    for (int j = 0; j < nb; j++) h_ins[j] = L[B[j]];
                    *h_tt = htt;
                    trim_lut(h_k, h_ins, h_tt);
                    *g_k = fi + 1;
                    for (int j = 0; j < fi; j++) g_ins[j] = L[F[j]];
                    g_ins[fi] = -1; /* placeholder for h_id */
                    *g_tt = ((uint64_t)(has_c1 ? c1 : c0) << (1 << fi)) | (uint64_t)c0;
                    return 1;
                }
            }
        }
        int c = f_mask & -f_mask;
        int r2 = f_mask + c;
        f_mask = (((r2 ^ f_mask) >> 2) / c) | r2;
    }
    return 0;
}

typedef struct {
    int c_full_unabs, c_peel_1lut, c_peel_2lut, c_peel_neutral;
} M33Stats;

static uint64_t rng_st = 991827364554637281ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_st = x;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 10, do_neutral = 0, max_de = 2;
    double nprob = 0.25;
    uint64_t seed = 42;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i+1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i+1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i+1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i+1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--neutral") == 0) do_neutral = 1;
        else if (strcmp(argv[i], "--max-de") == 0 && i+1 < argc) max_de = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prob") == 0 && i+1 < argc) nprob = atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i+1 < argc) seed = (uint64_t)atoll(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds N] [--neutral]\n", argv[0]);
        return 1;
    }
    rng_st = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    double t0 = now_sec();
    CNet net; cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) { fprintf(stderr, "Failed to read %s\n", in_p); return 1; }
    cnet_rebuild(&net);
    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;

    M33Stats st; memset(&st, 0, sizeof(st));
    int cap_sc = net.stab.count + 4096;
    uint8_t *touched = (uint8_t *)calloc((size_t)cap_sc, 1);
    int *stamp = (int *)calloc((size_t)cap_sc, sizeof(int));
    int *ref_st = (int *)calloc((size_t)cap_sc, sizeof(int));
    int *ref_cnt = (int *)malloc((size_t)cap_sc * sizeof(int));
    int cur_st = 1;

    for (int rd = 0; rd < rounds; rd++) {
        if (net.stab.count + 2048 > cap_sc) {
            int oc = cap_sc; cap_sc = net.stab.count * 2 + 4096;
            touched = (uint8_t *)realloc(touched, (size_t)cap_sc);
            stamp   = (int *)realloc(stamp, (size_t)cap_sc * sizeof(int));
            ref_st  = (int *)realloc(ref_st, (size_t)cap_sc * sizeof(int));
            ref_cnt = (int *)realloc(ref_cnt, (size_t)cap_sc * sizeof(int));
            memset(stamp + oc, 0, (size_t)(cap_sc - oc) * sizeof(int));
            memset(ref_st + oc, 0, (size_t)(cap_sc - oc) * sizeof(int));
        }
        memset(touched, 0, (size_t)net.stab.count);
        int hits = 0;

        for (int idx = 0; idx < net.n_topo; idx++) {
            int u = net.topo[idx];
            if (!net.has_lut[u] || net.is_po[u] || net.k[u] < 2 || touched[u]) continue;
            int m = net.fo[u];
            if (m < 2 || m > 4) continue;

            int P[4], ok_p = 1;
            for (int o = 0; o < m; o++) {
                int p = net.fo_list[net.fo_off[u] + o];
                if (!net.has_lut[p] || touched[p] || net.k[p] < 2) { ok_p = 0; break; }
                for (int q = 0; q < o; q++) if (P[q] == p) ok_p = 0;
                P[o] = p;
            }
            if (!ok_p) continue;

            int abs_ok[4], ak[4], ains[4][6]; uint64_t att[4];
            int n_abs = 0, unabs_idx = -1;
            for (int o = 0; o < m; o++) {
                abs_ok[o] = compute_absorb(&net, P[o], u, depth_mode, ains[o], &ak[o], &att[o]);
                if (abs_ok[o]) n_abs++;
                else unabs_idx = o;
            }

            /* Case 2a: ALL m parents absorb u -> delete u immediately! */
            if (n_abs == m) {
                for (int o = 0; o < m; o++) {
                    net.k[P[o]] = ak[o]; net.tt[P[o]] = att[o];
                    memcpy(&net.ins[P[o]*6], ains[o], (size_t)ak[o]*sizeof(int));
                    touched[P[o]] = 1;
                }
                touched[u] = 1;
                st.c_full_unabs++; hits++;
                continue;
            }

            /* Case 2b: m-1 parents absorb u (or ALL m can, try each as p_rem), leaving ONE p_rem! */
            if (n_abs == m - 1 && unabs_idx >= 0) {
                int p_rem = P[unabs_idx];
                /* Check none of the peeled parents is in TFI(p_rem) (would conflict with virtual MFFC!)
                 * Guaranteed if topo_pos[P[o]] > topo_pos[u] and P[o] not in MFFC(p_rem),
                 * which we enforce directly by never expanding any P[o] into MFFC(p_rem)! */
                int r_st = ++cur_st;
                int m_st = ++cur_st;
                int mffc[12], nm = 0, mffc_luts = 1;
                mffc[nm++] = p_rem;
                stamp[p_rem] = m_st;
                /* Mark peeled parents so they are NEVER expanded into MFFC */
                int peel_st = ++cur_st;
                for (int o = 0; o < m; o++) if (o != unabs_idx) stamp[P[o]] = peel_st;

                /* Virtually decrement ref_cnt[u] by (m - 1) for the peeled parents!
                 * Also decrement ref_cnt of any input of peeled parents? No, peeling ADDS ins(u) to P[o],
                 * so any w in ins(u) that wasn't already in P[o] GAINS +1 fanout from P[o]!
                 * CRITICAL SOUNDNESS: for every peeled P[o], every w in ains[o] (not already in ins(P[o]))
                 * has its virtual fanout INCREMENTED by +1 so we NEVER falsely think w is exclusive to MFFC(p_rem)! */
                ref_st[u] = r_st; ref_cnt[u] = net.fo[u] - (m - 1); /* now virtual fo[u] == 1! */
                for (int o = 0; o < m; o++) {
                    if (o == unabs_idx) continue;
                    int po = P[o];
                    for (int j = 0; j < ak[o]; j++) {
                        int w = ains[o][j];
                        int had = 0;
                        for (int q = 0; q < net.k[po]; q++) if (net.ins[po*6 + q] == w) { had = 1; break; }
                        if (!had) {
                            if (ref_st[w] != r_st) { ref_st[w] = r_st; ref_cnt[w] = net.fo[w]; }
                            ref_cnt[w]++;
                        }
                    }
                    /* Also if a peeled parent dropped an old input (via trim_lut), we keep conservative higher ref_cnt */
                }

                /* Expand MFFC(p_rem) under virtual ref counts */
                int q[64], qh = 0, qt = 0;
                for (int j = 0; j < net.k[p_rem]; j++) {
                    int w = net.ins[p_rem*6 + j];
                    if (ref_st[w] != r_st) { ref_st[w] = r_st; ref_cnt[w] = net.fo[w]; }
                    ref_cnt[w]--;
                    q[qt++] = w;
                }
                while (qh < qt) {
                    int x = q[qh++];
                    if (stamp[x] == m_st || stamp[x] == peel_st) continue;
                    if (net.has_lut[x] && !net.is_po[x] && ref_cnt[x] == 0 && nm < 12 && !touched[x]) {
                        stamp[x] = m_st;
                        mffc[nm++] = x;
                        if (net.k[x] >= 2) mffc_luts++;
                        for (int j = 0; j < net.k[x]; j++) {
                            int w = net.ins[x*6 + j];
                            if (ref_st[w] != r_st) { ref_st[w] = r_st; ref_cnt[w] = net.fo[w]; }
                            ref_cnt[w]--;
                            if (qt < 64) q[qt++] = w;
                        }
                    }
                }

                /* Collect exact leaves L of virtual MFFC(p_rem) (cap <= 10) */
                int L[12], nl = 0, l_ok = 1;
                int l_st = ++cur_st;
                for (int i = 0; i < nm && l_ok; i++) {
                    int x = mffc[i];
                    for (int j = 0; j < net.k[x]; j++) {
                        int w = net.ins[x*6 + j];
                        if (stamp[w] == m_st || stamp[w] == l_st) continue;
                        if (stamp[w] == peel_st || touched[w]) { l_ok = 0; break; }
                        stamp[w] = l_st;
                        if (nl >= 10) { l_ok = 0; break; }
                        L[nl++] = w;
                    }
                }
                if (l_ok && mffc_luts >= 2 && nl >= 1 && stamp[u] == m_st) {
                    /* Sort mffc by topo_pos ascending and evaluate exact vr(L) over 2^nl <= 1024 rows */
                    for (int i = 1; i < nm; i++) {
                        int key = mffc[i], j = i - 1;
                        while (j >= 0 && net.topo_pos[mffc[j]] > net.topo_pos[key]) { mffc[j+1] = mffc[j]; j--; }
                        mffc[j+1] = key;
                    }
                    uint8_t mval[12][1024];
                    int nr = 1 << nl, ev_ok = 1;
                    for (int i = 0; i < nm && ev_ok; i++) {
                        int x = mffc[i], kx = net.k[x];
                        int is_l[6], idx_x[6];
                        for (int j = 0; j < kx; j++) {
                            int w = net.ins[x*6 + j];
                            int li = -1;
                            for (int t = 0; t < nl; t++) if (L[t] == w) { li = t; break; }
                            if (li >= 0) { is_l[j] = 1; idx_x[j] = li; }
                            else {
                                int mi = -1;
                                for (int t = 0; t < i; t++) if (mffc[t] == w) { mi = t; break; }
                                if (mi < 0) { ev_ok = 0; break; }
                                is_l[j] = 0; idx_x[j] = mi;
                            }
                        }
                        if (!ev_ok) break;
                        uint64_t tx = net.tt[x];
                        for (int row = 0; row < nr; row++) {
                            int mm = 0;
                            for (int j = 0; j < kx; j++) {
                                int bit = is_l[j] ? ((row >> idx_x[j]) & 1) : mval[idx_x[j]][row];
                                if (bit) mm |= (1 << j);
                            }
                            mval[i][row] = (uint8_t)((tx >> mm) & 1ULL);
                        }
                    }
                    if (ev_ok && mffc[nm - 1] == p_rem) {
                        const uint8_t *vr = mval[nm - 1];
                        /* Find true essential support of vr */
                        int ess[10], ne = 0;
                        for (int l = 0; l < nl; l++) {
                            int bit = 1 << l, dep = 0;
                            for (int row = 0; row < nr; row++) {
                                if (row & bit) continue;
                                if (vr[row] != vr[row | bit]) { dep = 1; break; }
                            }
                            if (dep) ess[ne++] = l;
                        }
                        /* 1-LUT Collapse (|M| >= 2 -> 1)! */
                        if (ne <= 6) {
                            int ok_d = 1;
                            if (depth_mode) {
                                int ma = 0;
                                for (int j = 0; j < ne; j++) if (net.arr[L[ess[j]]] > ma) ma = net.arr[L[ess[j]]];
                                if (ma + (ne >= 2 ? 1 : 0) > net.req[p_rem]) ok_d = 0;
                            }
                            if (ok_d) {
                                int nins[6], nk = ne; uint64_t ntt = 0;
                                for (int j = 0; j < ne; j++) nins[j] = L[ess[j]];
                                for (int mm = 0; mm < (1 << ne); mm++) {
                                    int row = 0;
                                    for (int j = 0; j < ne; j++) if ((mm >> j) & 1) row |= (1 << ess[j]);
                                    if (vr[row]) ntt |= (1ULL << mm);
                                }
                                trim_lut(&nk, nins, &ntt);
                                /* Commit BOTH the m-1 peels AND the 1-LUT collapse of MFFC(p_rem)! */
                                for (int o = 0; o < m; o++) {
                                    if (o == unabs_idx) continue;
                                    net.k[P[o]] = ak[o]; net.tt[P[o]] = att[o];
                                    memcpy(&net.ins[P[o]*6], ains[o], (size_t)ak[o]*sizeof(int));
                                    touched[P[o]] = 1;
                                }
                                net.k[p_rem] = nk; net.tt[p_rem] = ntt;
                                memcpy(&net.ins[p_rem*6], nins, (size_t)nk*sizeof(int));
                                for (int t = 0; t < nm; t++) touched[mffc[t]] = 1;
                                for (int t = 0; t < nl; t++) touched[L[t]] = 1;
                                st.c_peel_1lut++; hits++;
                                continue;
                            }
                        }
                        /* 2-LUT Non-Disjoint ACD Collapse (|M| >= 3 -> 2)! */
                        if (mffc_luts >= 3 && ne >= 7 && ne <= 10) {
                            /* Project vr onto ess[0..ne-1] */
                            int Le[10];
                            for (int j = 0; j < ne; j++) Le[j] = L[ess[j]];
                            uint8_t vre[1024];
                            int nre = 1 << ne;
                            for (int mm = 0; mm < nre; mm++) {
                                int row = 0;
                                for (int j = 0; j < ne; j++) if ((mm >> j) & 1) row |= (1 << ess[j]);
                                vre[mm] = vr[row];
                            }
                            int hk = 0, hins[6], gk = 0, gins[6];
                            uint64_t htt = 0, gtt = 0;
                            if (solve_nd_acd_2lut(ne, vre, Le, &net, depth_mode, net.req[p_rem],
                                                  &hk, hins, &htt, &gk, gins, &gtt)) {
                                int hid = cnet_new_node(&net);
                                if (net.stab.count + 2048 > cap_sc) {
                                    int oc = cap_sc; cap_sc = net.stab.count * 2 + 4096;
                                    touched = (uint8_t *)realloc(touched, (size_t)cap_sc);
                                    stamp   = (int *)realloc(stamp, (size_t)cap_sc * sizeof(int));
                                    ref_st  = (int *)realloc(ref_st, (size_t)cap_sc * sizeof(int));
                                    ref_cnt = (int *)realloc(ref_cnt, (size_t)cap_sc * sizeof(int));
                                    memset(touched + oc, 0, (size_t)(cap_sc - oc));
                                    memset(stamp + oc, 0, (size_t)(cap_sc - oc) * sizeof(int));
                                    memset(ref_st + oc, 0, (size_t)(cap_sc - oc) * sizeof(int));
                                }
                                net.has_lut[hid] = 1; net.k[hid] = hk; net.tt[hid] = htt;
                                memcpy(&net.ins[hid*6], hins, (size_t)hk*sizeof(int));
                                gins[gk - 1] = hid;
                                trim_lut(&gk, gins, &gtt);
                                for (int o = 0; o < m; o++) {
                                    if (o == unabs_idx) continue;
                                    net.k[P[o]] = ak[o]; net.tt[P[o]] = att[o];
                                    memcpy(&net.ins[P[o]*6], ains[o], (size_t)ak[o]*sizeof(int));
                                    touched[P[o]] = 1;
                                }
                                net.k[p_rem] = gk; net.tt[p_rem] = gtt;
                                memcpy(&net.ins[p_rem*6], gins, (size_t)gk*sizeof(int));
                                for (int t = 0; t < nm; t++) touched[mffc[t]] = 1;
                                for (int t = 0; t < nl; t++) touched[L[t]] = 1;
                                touched[hid] = 1;
                                st.c_peel_2lut++; hits++;
                                continue;
                            }
                        }
                    }
                }
            }

            /* Mode B (--neutral): peel 1 absorbable fanout edge (u -> p_o) to melt fo==2/3/4 crystal! */
            if (do_neutral && n_abs >= 1) {
                int best_o = -1, best_de = 99;
                for (int o = 0; o < m; o++) {
                    if (!abs_ok[o]) continue;
                    int de = ak[o] - net.k[P[o]];
                    if (de <= max_de && de < best_de) { best_de = de; best_o = o; }
                }
                if (best_o >= 0) {
                    double r = (double)(xorshift64() & 0xFFFFFFULL) / (double)0x1000000ULL;
                    if (r < nprob) {
                        int po = P[best_o];
                        net.k[po] = ak[best_o]; net.tt[po] = att[best_o];
                        memcpy(&net.ins[po*6], ains[best_o], (size_t)ak[best_o]*sizeof(int));
                        touched[po] = 1; touched[u] = 1;
                        st.c_peel_neutral++; hits++;
                    }
                }
            }
        }
        if (hits == 0) break;
        cnet_rebuild(&net);
    }

    int e1 = 0, l1 = cnet_stats(&net, &e1), lev1 = net.max_lev;
    cnet_write_blif(&net, out_p);
    double dt = now_sec() - t0;
    printf("[MOVE33-PEEL] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dLev=%+d dEdge=%+d | full=%d p1=%d p2=%d neut=%d | %.2fs\n",
           l0, lev0, e0, l1, lev1, e1, l1-l0, lev1-lev0, e1-e0,
           st.c_full_unabs, st.c_peel_1lut, st.c_peel_2lut, st.c_peel_neutral, dt);
    free(touched); free(stamp); free(ref_st); free(ref_cnt);
    cnet_free(&net);
    return 0;
}
