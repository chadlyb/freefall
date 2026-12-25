/*
 * move32_v2_multiout_brot_c11.c — Move 32 v2: Exact Multi-Output (fo in {2,3,4}) Shared-Bridge
 *                                             Global CSE, Edge Compression & Neutral Basis Rotation
 * =================================================================================================
 * Generalizes Move 32 from fo==2 (nl<=9) to fo in {2, 3, 4} (nl <= 10, 1024 rows):
 *   1. Global Canonical 6-LUT Hash Table (f and ~f) across the entire DAG.
 *   2. For every non-PO LUT u with 2 <= fo[u] <= 4 feeding parents P = {p_0..p_{m-1}} whose
 *      combined leaf cut L = (ins(u) U union_i ins(p_i)) \ {u} has |L| <= 10 and satisfies
 *      topo_pos[l] < min_i topo_pos[p_i] (100% cycle-proof!):
 *      - Evaluates exact m-output truth tables v_0(L)..v_{m-1}(L) over 2^|L| <= 1024 rows.
 *      - Quick Win: if EVERY v_i fits in <= 6 leaves directly without u -> DELETE u (m+1 -> m)!
 *      - Searches exact non-disjoint 1-bit shared bridge decompositions H(B), G_i(F_i, h)
 *        (|B| <= 6, |F_i| <= 5) via exact 64-bit BFS 2-coloring of the m-output joint
 *        incompatibility graph!
 *      - HIT 1 (Global Bridge CSE / Trivial Collapse, dLUT = -1):
 *          If trimmed H(B) has k_h <= 1 OR matches ANY existing LUT w (or ~w) in global hash
 *          table with topo_pos[w] < min_p_topo and arr[w] <= req_h -> DELETE u!
 *      - HIT 2 (Strict Edge Compression, dLUT = 0, dEdge < 0, dLev <= 0):
 *          Replaces u by H(B) if k_h + sum_i k_{g_i} < k[u] + sum_i k[p_i].
 *      - HIT 3 (Neutral Basis Rotation, --rotate, dLUT = 0, B_new != B_old):
 *          Stochastically rotates fo in {2,3,4} bridges for Wave 7 SA/GNN tunneling.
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
    int cap;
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

/* ==================== Global Canonical 6-LUT Hash Table (f and ~f) ==================== */
typedef struct {
    int k, ins[6];
    uint64_t tt;
    int node_id, inv;
} CanonEntry;

typedef struct {
    CanonEntry *tab;
    int cap;
} GlobalLUTHash;

static void canonize_lut(int k, const int ins_in[6], uint64_t tt_in, int ins_out[6], uint64_t *tt_out, int *out_inv) {
    int perm[6] = {0,1,2,3,4,5};
    for (int i = 0; i < k; i++) ins_out[i] = ins_in[i];
    for (int i = 1; i < k; i++) {
        int ki = ins_out[i], pi = perm[i], j = i - 1;
        while (j >= 0 && ins_out[j] > ki) { ins_out[j+1] = ins_out[j]; perm[j+1] = perm[j]; j--; }
        ins_out[j+1] = ki; perm[j+1] = pi;
    }
    uint64_t mask = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
    uint64_t ntt = 0;
    int nr = 1 << k;
    for (int m = 0; m < nr; m++) {
        int om = 0;
        for (int j = 0; j < k; j++) if ((m >> j) & 1) om |= (1 << perm[j]);
        if ((tt_in >> om) & 1ULL) ntt |= (1ULL << m);
    }
    int inv = (int)(ntt & 1ULL);
    if (inv) ntt = (~ntt) & mask;
    *tt_out = ntt; *out_inv = inv;
}

static uint64_t hash_canon(int k, const int ins[6], uint64_t tt) {
    uint64_t h = tt * 11400714819323198485ULL ^ (uint64_t)k;
    for (int i = 0; i < k; i++) {
        h ^= (uint64_t)(uint32_t)ins[i] * 2654435761ULL;
        h = (h << 13) | (h >> 51);
        h *= 0x9e3779b97f4a7c15ULL;
    }
    return h;
}

static void ghash_build(GlobalLUTHash *gh, const CNet *n) {
    int cap = 1024;
    while (cap < n->n_topo * 3) cap *= 2;
    gh->cap = cap;
    gh->tab = (CanonEntry *)calloc((size_t)cap, sizeof(CanonEntry));
    for (int i = 0; i < cap; i++) gh->tab[i].node_id = -1;
    int mask = cap - 1;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i], k = n->k[u];
        if (k < 2) continue;
        int cins[6]; uint64_t ctt; int cinv;
        canonize_lut(k, &n->ins[u*6], n->tt[u], cins, &ctt, &cinv);
        int slot = (int)(hash_canon(k, cins, ctt) & (uint64_t)mask);
        while (gh->tab[slot].node_id != -1) {
            CanonEntry *e = &gh->tab[slot];
            if (e->k == k && e->tt == ctt && memcmp(e->ins, cins, (size_t)k * sizeof(int)) == 0) {
                if (n->arr[u] < n->arr[e->node_id] ||
                    (n->arr[u] == n->arr[e->node_id] && n->topo_pos[u] < n->topo_pos[e->node_id])) {
                    e->node_id = u; e->inv = cinv;
                }
                goto next_u;
            }
            slot = (slot + 1) & mask;
        }
        gh->tab[slot].k = k;
        memcpy(gh->tab[slot].ins, cins, (size_t)k * sizeof(int));
        gh->tab[slot].tt = ctt;
        gh->tab[slot].node_id = u;
        gh->tab[slot].inv = cinv;
        next_u:;
    }
}

static int ghash_find(const GlobalLUTHash *gh, int k, const int ins_in[6], uint64_t tt_in, int *out_inv) {
    int cins[6]; uint64_t ctt; int qinv;
    canonize_lut(k, ins_in, tt_in, cins, &ctt, &qinv);
    int mask = gh->cap - 1;
    int slot = (int)(hash_canon(k, cins, ctt) & (uint64_t)mask);
    while (gh->tab[slot].node_id != -1) {
        const CanonEntry *e = &gh->tab[slot];
        if (e->k == k && e->tt == ctt && memcmp(e->ins, cins, (size_t)k * sizeof(int)) == 0) {
            *out_inv = e->inv ^ qinv;
            return e->node_id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}
static void ghash_free(GlobalLUTHash *gh) { free(gh->tab); gh->tab = NULL; gh->cap = 0; }

static uint64_t rng_st = 88172645463325252ULL;
static inline uint64_t xorshift64(void) {
    uint64_t x = rng_st;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return rng_st = x;
}

/* ==================== Exact m-Output (m <= 4) Shared-Bridge Solver (<= 10 leaves = 1024 rows) ==================== */
#define MAX_M 4

static inline void eval_cone_10(int k, const int *ins, uint64_t tt, const int *leaves, int nl,
                                int u_id, const uint8_t *val_u, uint8_t *out_v) {
    int pos[6];
    for (int j = 0; j < k; j++) {
        if (ins[j] == u_id) pos[j] = -1;
        else {
            pos[j] = 0;
            for (int l = 0; l < nl; l++) if (leaves[l] == ins[j]) { pos[j] = l; break; }
        }
    }
    int nr = 1 << nl;
    for (int row = 0; row < nr; row++) {
        int m = 0;
        for (int j = 0; j < k; j++) {
            int bit = (pos[j] < 0) ? val_u[row] : ((row >> pos[j]) & 1);
            if (bit) m |= (1 << j);
        }
        out_v[row] = (uint8_t)((tt >> m) & 1ULL);
    }
}

static int check_joint_bridge_m(int m_out, int nl, uint8_t vals[MAX_M][1024],
                                int nb, const int B[6],
                                const int nf[MAX_M], int F[MAX_M][5],
                                uint64_t *out_h, uint64_t out_g[MAX_M]) {
    int n_rows = 1 << nl;
    int nb_cols = 1 << nb;
    uint32_t c_on[MAX_M][64], c_off[MAX_M][64];
    for (int o = 0; o < m_out; o++) {
        memset(c_on[o], 0, (size_t)nb_cols * sizeof(uint32_t));
        memset(c_off[o], 0, (size_t)nb_cols * sizeof(uint32_t));
    }
    for (int row = 0; row < n_rows; row++) {
        int b = 0;
        for (int j = 0; j < nb; j++) if ((row >> B[j]) & 1) b |= (1 << j);
        for (int o = 0; o < m_out; o++) {
            int fv = 0;
            for (int j = 0; j < nf[o]; j++) if ((row >> F[o][j]) & 1) fv |= (1 << j);
            uint32_t bit = 1u << fv;
            if (vals[o][row]) { if (c_off[o][b] & bit) return 0; c_on[o][b]  |= bit; }
            else              { if (c_on[o][b]  & bit) return 0; c_off[o][b] |= bit; }
        }
    }
    uint64_t adj[64];
    memset(adj, 0, (size_t)nb_cols * sizeof(uint64_t));
    for (int a = 0; a < nb_cols; a++) {
        for (int b = a + 1; b < nb_cols; b++) {
            int inc = 0;
            for (int o = 0; o < m_out; o++) {
                if ((c_on[o][a] & c_off[o][b]) || (c_off[o][a] & c_on[o][b])) { inc = 1; break; }
            }
            if (inc) { adj[a] |= (1ULL << b); adj[b] |= (1ULL << a); }
        }
    }
    uint64_t col0 = 0, col1 = 0, vis = 0;
    for (int s = 0; s < nb_cols; s++) {
        uint64_t sb = 1ULL << s;
        if (vis & sb) continue;
        vis |= sb; col0 |= sb;
        uint64_t front = sb; int cc = 0;
        while (front) {
            uint64_t nbrs = 0, tmp = front;
            while (tmp) { int u = __builtin_ctzll(tmp); tmp &= tmp - 1; nbrs |= adj[u]; }
            if (cc == 0) {
                if (nbrs & col0) return 0;
                uint64_t nxt = nbrs & ~vis; vis |= nxt; col1 |= nxt; front = nxt;
            } else {
                if (nbrs & col1) return 0;
                uint64_t nxt = nbrs & ~vis; vis |= nxt; col0 |= nxt; front = nxt;
            }
            cc ^= 1;
        }
    }
    *out_h = col1;
    for (int o = 0; o < m_out; o++) {
        uint32_t g0 = 0, g1 = 0;
        uint64_t t = col0;
        while (t) { int b = __builtin_ctzll(t); t &= t - 1; g0 |= c_on[o][b]; }
        t = col1;
        while (t) { int b = __builtin_ctzll(t); t &= t - 1; g1 |= c_on[o][b]; }
        out_g[o] = ((uint64_t)g1 << (1 << nf[o])) | (uint64_t)g0;
    }
    return 1;
}

typedef struct {
    int c_cse_del, c_triv_del, c_edge_trim, c_rot, c_fo34_hits;
} M32Stats;

static int try_bridge_u(CNet *n, const GlobalLUTHash *gh, uint8_t *touched, int u,
                        int depth_mode, int do_rotate, int max_de_rot, double rot_prob, M32Stats *st) {
    if (!n->has_lut[u] || n->is_po[u] || n->k[u] < 2 || touched[u]) return 0;
    int m = n->fo[u];
    if (m < 2 || m > MAX_M) return 0;

    int P[MAX_M];
    int min_p_topo = 1000000000;
    int req_h = 1000000000;
    for (int o = 0; o < m; o++) {
        int p = n->fo_list[n->fo_off[u] + o];
        if (!n->has_lut[p] || touched[p] || n->k[p] < 2) return 0;
        for (int q = 0; q < o; q++) if (P[q] == p) return 0;
        P[o] = p;
        if (n->topo_pos[p] < min_p_topo) min_p_topo = n->topo_pos[p];
        if (n->req[p] - 1 < req_h) req_h = n->req[p] - 1;
    }

    int L[16], nl = 0;
    int old_b_mask = 0;
    for (int j = 0; j < n->k[u]; j++) {
        int x = n->ins[u*6 + j];
        if (n->topo_pos[x] >= min_p_topo || touched[x]) return 0;
        int idx = -1;
        for (int l = 0; l < nl; l++) if (L[l] == x) { idx = l; break; }
        if (idx < 0) { if (nl >= 10) return 0; idx = nl++; L[idx] = x; }
        old_b_mask |= (1 << idx);
    }
    for (int o = 0; o < m; o++) {
        int p = P[o];
        for (int j = 0; j < n->k[p]; j++) {
            int x = n->ins[p*6 + j];
            if (x == u) continue;
            for (int q = 0; q < m; q++) if (x == P[q]) return 0;
            if (n->topo_pos[x] >= min_p_topo || touched[x]) return 0;
            int idx = -1;
            for (int l = 0; l < nl; l++) if (L[l] == x) { idx = l; break; }
            if (idx < 0) { if (nl >= 10) return 0; idx = nl++; L[idx] = x; }
        }
    }
    if (nl < 3) return 0;

    uint8_t vu[1024], vals[MAX_M][1024];
    eval_cone_10(n->k[u], &n->ins[u*6], n->tt[u], L, nl, -1, NULL, vu);
    for (int o = 0; o < m; o++) eval_cone_10(n->k[P[o]], &n->ins[P[o]*6], n->tt[P[o]], L, nl, u, vu, vals[o]);

    int s_mask[MAX_M], n_s[MAX_M];
    int nr = 1 << nl;
    int all_le6 = 1;
    for (int o = 0; o < m; o++) {
        s_mask[o] = 0;
        for (int l = 0; l < nl; l++) {
            int bit = 1 << l;
            for (int row = 0; row < nr; row++) {
                if (row & bit) continue;
                if (vals[o][row] != vals[o][row | bit]) { s_mask[o] |= bit; break; }
            }
        }
        n_s[o] = __builtin_popcount((unsigned)s_mask[o]);
        if (n_s[o] > 6) all_le6 = 0;
    }

    int old_edges = n->k[u];
    for (int o = 0; o < m; o++) old_edges += n->k[P[o]];

    /* Quick win: ALL m parents fit directly in <= 6 leaves without u -> DELETE u! */
    if (all_le6) {
        int ok_d = 1;
        if (depth_mode) {
            for (int o = 0; o < m && ok_d; o++)
                for (int l = 0; l < nl; l++)
                    if (((s_mask[o] >> l) & 1) && n->arr[L[l]] > n->req[P[o]] - 1) ok_d = 0;
        }
        if (ok_d) {
            for (int o = 0; o < m; o++) {
                int ins[6], ko = 0;
                for (int l = 0; l < nl; l++) if ((s_mask[o] >> l) & 1) ins[ko++] = L[l];
                uint64_t to = 0;
                for (int mm = 0; mm < (1 << ko); mm++) {
                    int row = 0;
                    for (int j = 0; j < ko; j++) if ((mm >> j) & 1)
                        for (int l = 0; l < nl; l++) if (L[l] == ins[j]) row |= (1 << l);
                    if (vals[o][row]) to |= (1ULL << mm);
                }
                trim_lut(&ko, ins, &to);
                n->k[P[o]] = ko; n->tt[P[o]] = to; memcpy(&n->ins[P[o]*6], ins, (size_t)ko * sizeof(int));
                touched[P[o]] = 1;
            }
            touched[u] = 1;
            st->c_triv_del++;
            if (m >= 3) st->c_fo34_hits++;
            return 1;
        }
    }

    int best_rot_found = 0, best_rot_de = 99;
    int best_h_k = 0, best_h_ins[6]; uint64_t best_h_tt = 0;
    int best_gk[MAX_M], best_gins[MAX_M][6]; uint64_t best_gtt[MAX_M];
    int n_rot_cands = 0;

    int max_b_mask = 1 << nl;
    for (int b_mask = 3; b_mask < max_b_mask; b_mask++) {
        int nb = __builtin_popcount((unsigned)b_mask);
        if (nb < 2 || nb > 6) continue;
        int f_req[MAX_M], nf_r[MAX_M], f_ok = 1;
        for (int o = 0; o < m; o++) {
            f_req[o] = s_mask[o] & ~b_mask;
            nf_r[o] = __builtin_popcount((unsigned)f_req[o]);
            if (nf_r[o] > 5) { f_ok = 0; break; }
        }
        if (!f_ok) continue;

        int B[6], bi = 0, max_b_arr = 0;
        for (int l = 0; l < nl; l++) {
            if ((b_mask >> l) & 1) {
                B[bi++] = l;
                if (n->arr[L[l]] > max_b_arr) max_b_arr = n->arr[L[l]];
            }
        }
        if (depth_mode && max_b_arr > req_h - 1) continue;

        int F[MAX_M][5], fi[MAX_M], arr_ok = 1;
        for (int o = 0; o < m && arr_ok; o++) {
            fi[o] = 0;
            for (int l = 0; l < nl; l++) {
                if ((f_req[o] >> l) & 1) {
                    F[o][fi[o]++] = l;
                    if (depth_mode && n->arr[L[l]] > n->req[P[o]] - 1) arr_ok = 0;
                }
            }
        }
        if (!arr_ok) continue;

        int found_for_b = 0;
        uint64_t h_tt = 0, g_tt[MAX_M];
        int use_F[MAX_M][5], use_nf[MAX_M];
        for (int o = 0; o < m; o++) { use_nf[o] = fi[o]; memcpy(use_F[o], F[o], (size_t)fi[o]*sizeof(int)); }

        if (check_joint_bridge_m(m, nl, vals, nb, B, use_nf, use_F, &h_tt, g_tt)) {
            found_for_b = 1;
        } else {
            int any_room = 0;
            for (int o = 0; o < m; o++) if (fi[o] < 5) any_room = 1;
            if (any_room) {
                for (int s = 0; s < nb && !found_for_b; s++) {
                    int lv = B[s], added = 0;
                    for (int o = 0; o < m; o++) {
                        use_nf[o] = fi[o]; memcpy(use_F[o], F[o], (size_t)fi[o]*sizeof(int));
                        if (fi[o] < 5 && ((s_mask[o] >> lv) & 1) && (!depth_mode || n->arr[L[lv]] <= n->req[P[o]] - 1)) {
                            use_F[o][use_nf[o]++] = lv; added = 1;
                        }
                    }
                    if (added && check_joint_bridge_m(m, nl, vals, nb, B, use_nf, use_F, &h_tt, g_tt))
                        found_for_b = 1;
                }
            }
        }
        if (!found_for_b) continue;

        int h_ins[6], h_k = nb;
        for (int j = 0; j < nb; j++) h_ins[j] = L[B[j]];
        trim_lut(&h_k, h_ins, &h_tt);

        int g_ins[MAX_M][6], g_k[MAX_M];
        for (int o = 0; o < m; o++) {
            g_k[o] = use_nf[o] + 1;
            for (int j = 0; j < use_nf[o]; j++) g_ins[o][j] = L[use_F[o][j]];
            g_ins[o][use_nf[o]] = u;
        }

        if (h_k <= 1) {
            int rep_node = (h_k == 1) ? h_ins[0] : -1;
            int rep_inv  = (h_k == 1) ? (int)(h_tt & 1ULL) : 0;
            int cval     = (h_k == 0) ? (int)(h_tt & 1ULL) : -1;
            for (int o = 0; o < m; o++) {
                if (h_k == 0) {
                    g_k[o] = use_nf[o];
                    g_tt[o] = cval ? (g_tt[o] >> (1 << use_nf[o])) : (g_tt[o] & ((1ULL << (1 << use_nf[o])) - 1ULL));
                } else {
                    g_ins[o][use_nf[o]] = rep_node;
                    if (rep_inv) {
                        int sh = 1 << use_nf[o]; uint64_t mm = (1ULL << sh) - 1ULL;
                        g_tt[o] = ((g_tt[o] & mm) << sh) | ((g_tt[o] >> sh) & mm);
                    }
                }
                trim_lut(&g_k[o], g_ins[o], &g_tt[o]);
                n->k[P[o]] = g_k[o]; n->tt[P[o]] = g_tt[o]; memcpy(&n->ins[P[o]*6], g_ins[o], (size_t)g_k[o]*sizeof(int));
                touched[P[o]] = 1;
            }
            touched[u] = 1;
            st->c_triv_del++;
            if (m >= 3) st->c_fo34_hits++;
            return 1;
        }

        int cse_inv = 0;
        int w_match = ghash_find(gh, h_k, h_ins, h_tt, &cse_inv);
        if (w_match >= 0 && w_match != u && !touched[w_match] && n->topo_pos[w_match] < min_p_topo &&
            (!depth_mode || n->arr[w_match] <= req_h)) {
            int eq_p = 0;
            for (int o = 0; o < m; o++) if (w_match == P[o]) eq_p = 1;
            if (!eq_p) {
                for (int o = 0; o < m; o++) {
                    g_ins[o][use_nf[o]] = w_match;
                    if (cse_inv) {
                        int sh = 1 << use_nf[o]; uint64_t mm = (1ULL << sh) - 1ULL;
                        g_tt[o] = ((g_tt[o] & mm) << sh) | ((g_tt[o] >> sh) & mm);
                    }
                    trim_lut(&g_k[o], g_ins[o], &g_tt[o]);
                    n->k[P[o]] = g_k[o]; n->tt[P[o]] = g_tt[o]; memcpy(&n->ins[P[o]*6], g_ins[o], (size_t)g_k[o]*sizeof(int));
                    touched[P[o]] = 1;
                }
                touched[u] = touched[w_match] = 1;
                st->c_cse_del++;
                if (m >= 3) st->c_fo34_hits++;
                return 1;
            }
        }

        int new_edges = h_k;
        for (int o = 0; o < m; o++) { trim_lut(&g_k[o], g_ins[o], &g_tt[o]); new_edges += g_k[o]; }
        int de = new_edges - old_edges;
        int new_b_mask = 0;
        for (int j = 0; j < h_k; j++)
            for (int l = 0; l < nl; l++) if (L[l] == h_ins[j]) new_b_mask |= (1 << l);

        if (de < 0 && de < best_rot_de) {
            best_rot_de = de; best_rot_found = 1;
            best_h_k = h_k; memcpy(best_h_ins, h_ins, (size_t)h_k*sizeof(int)); best_h_tt = h_tt;
            for (int o = 0; o < m; o++) {
                best_gk[o] = g_k[o]; memcpy(best_gins[o], g_ins[o], (size_t)g_k[o]*sizeof(int)); best_gtt[o] = g_tt[o];
            }
        } else if (do_rotate && new_b_mask != old_b_mask && de <= max_de_rot && best_rot_de >= 0) {
            n_rot_cands++;
            if ((xorshift64() % (uint64_t)n_rot_cands) == 0) {
                best_rot_de = de; best_rot_found = 2;
                best_h_k = h_k; memcpy(best_h_ins, h_ins, (size_t)h_k*sizeof(int)); best_h_tt = h_tt;
                for (int o = 0; o < m; o++) {
                    best_gk[o] = g_k[o]; memcpy(best_gins[o], g_ins[o], (size_t)g_k[o]*sizeof(int)); best_gtt[o] = g_tt[o];
                }
            }
        }
    }

    if (best_rot_found == 1) {
        n->k[u] = best_h_k; n->tt[u] = best_h_tt; memcpy(&n->ins[u*6], best_h_ins, (size_t)best_h_k*sizeof(int));
        for (int o = 0; o < m; o++) {
            n->k[P[o]] = best_gk[o]; n->tt[P[o]] = best_gtt[o]; memcpy(&n->ins[P[o]*6], best_gins[o], (size_t)best_gk[o]*sizeof(int));
            touched[P[o]] = 1;
        }
        touched[u] = 1;
        st->c_edge_trim++;
        if (m >= 3) st->c_fo34_hits++;
        return 1;
    }
    if (best_rot_found == 2 && do_rotate) {
        double r = (double)(xorshift64() & 0xFFFFFFULL) / (double)0x1000000ULL;
        if (r < rot_prob) {
            n->k[u] = best_h_k; n->tt[u] = best_h_tt; memcpy(&n->ins[u*6], best_h_ins, (size_t)best_h_k*sizeof(int));
            for (int o = 0; o < m; o++) {
                n->k[P[o]] = best_gk[o]; n->tt[P[o]] = best_gtt[o]; memcpy(&n->ins[P[o]*6], best_gins[o], (size_t)best_gk[o]*sizeof(int));
                touched[P[o]] = 1;
            }
            touched[u] = 1;
            st->c_rot++;
            if (m >= 3) st->c_fo34_hits++;
            return 1;
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 10, do_rotate = 0, max_de_rot = 0;
    double rot_prob = 0.25;
    uint64_t seed = 42;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i+1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i+1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i+1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i+1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--rotate") == 0) do_rotate = 1;
        else if (strcmp(argv[i], "--max-de") == 0 && i+1 < argc) max_de_rot = atoi(argv[++i]);
        else if (strcmp(argv[i], "--prob") == 0 && i+1 < argc) rot_prob = atof(argv[++i]);
        else if (strcmp(argv[i], "--seed") == 0 && i+1 < argc) seed = (uint64_t)atoll(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds N] [--rotate] [--prob P] [--seed S]\n", argv[0]);
        return 1;
    }
    rng_st = seed * 6364136223846793005ULL + 1442695040888963407ULL;
    double t0 = now_sec();
    CNet net; cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) { fprintf(stderr, "Failed to read %s\n", in_p); return 1; }
    cnet_rebuild(&net);
    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;

    M32Stats st; memset(&st, 0, sizeof(st));
    uint8_t *touched = (uint8_t *)calloc((size_t)(net.stab.count + 1024), 1);

    for (int rd = 0; rd < rounds; rd++) {
        GlobalLUTHash gh;
        ghash_build(&gh, &net);
        memset(touched, 0, (size_t)net.stab.count);
        int hits = 0;
        for (int i = 0; i < net.n_topo; i++) {
            int u = net.topo[i];
            if (try_bridge_u(&net, &gh, touched, u, depth_mode, do_rotate, max_de_rot, rot_prob, &st)) hits++;
        }
        ghash_free(&gh);
        if (hits == 0) break;
        cnet_rebuild(&net);
    }

    int e1 = 0, l1 = cnet_stats(&net, &e1), lev1 = net.max_lev;
    cnet_write_blif(&net, out_p);
    double dt = now_sec() - t0;
    printf("[MOVE32v2-MBROT] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dLev=%+d dEdge=%+d | cse=%d triv=%d trim=%d rot=%d fo34=%d | %.2fs\n",
           l0, lev0, e0, l1, lev1, e1, l1-l0, lev1-lev0, e1-e0,
           st.c_cse_del, st.c_triv_del, st.c_edge_trim, st.c_rot, st.c_fo34_hits, dt);
    free(touched);
    cnet_free(&net);
    return 0;
}
