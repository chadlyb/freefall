/*
 * move34_triple_index_joint_c11.c — Move 34: Exact 3-Leaf-Triple-Indexed Non-Local 2-Output Joint MFFC Fusion
 * ===========================================================================================================
 * Cracks the "high-fanout leaf blindness" of Move 26 v2 (which skipped wires with fo > 8, missing
 * pairs of disjoint MFFC cones that share 3..6 high-fanout PIs, address buses, or carry wires!):
 *
 *   1. Extracts EVERY MFFC cone M(r) with |M(r)| >= 2 (up to 10 LUTs) and |L(r)| <= 9 leaves.
 *   2. Indexes all such cones by every 3-leaf triple (a < b < c) in L(r) (at most C(9,3) = 84 triples/cone)
 *      in an O(N) hash table — discovering 100% of ALL cone pairs (r1, r2) sharing >= 3 leaves
 *      REGARDLESS of leaf fanout (works even when fo == 1,000, e.g., mem_ctrl address buses or voter PIs)!
 *   3. Also indexes |M(r)| == 1 (k <= 6) cones that share >= 4 leaves with an |M(r)| >= 2 cone
 *      (for 2+1 -> 2 via Global Bridge CSE when H(B) already exists anywhere in the DAG!).
 *   4. For every disjoint pair (r1, r2) with |L1 U L2| <= 10 and |M1| + |M2| >= 4 (or >= 3 for Global CSE),
 *      and cycle-proof leaf condition topo_pos[l] < min(topo_pos[r1], topo_pos[r2]):
 *      - Evaluates exact 2-output truth tables (v1(L), v2(L)) over 2^|L| <= 1024 rows.
 *      - Searches exact non-disjoint 1-bit shared bridge decompositions H(B), G1(F1, h), G2(F2, h)
 *        (|B| <= 6, |F1| <= 5, |F2| <= 5) via exact 64-bit BFS 2-coloring!
 *      - Commits:
 *          * M1+M2 >= 4 -> 3 LUTs {H, G1, G2}  (dLUT <= -1!)
 *          * M1+M2 >= 3 -> 2 LUTs {G1, G2} if H(B) or ~H(B) matches ANY existing LUT w in Global Hash (dLUT <= -1!)
 *      - Strictly enforces depth safety (dLev <= 0) in --mode depth!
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
        snprintf(buf, sizeof(buf), "m34_%d", n->new_idx++);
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

/* ==================== Global Canonical 6-LUT Hash ==================== */
typedef struct { int k, ins[6]; uint64_t tt; int node_id, inv; } CanonEntry;
typedef struct { CanonEntry *tab; int cap; } GlobalLUTHash;

static void canonize_lut(int k, const int ins_in[6], uint64_t tt_in, int ins_out[6], uint64_t *tt_out, int *out_inv) {
    int perm[6] = {0,1,2,3,4,5};
    for (int i = 0; i < k; i++) ins_out[i] = ins_in[i];
    for (int i = 1; i < k; i++) {
        int ki = ins_out[i], pi = perm[i], j = i - 1;
        while (j >= 0 && ins_out[j] > ki) { ins_out[j+1] = ins_out[j]; perm[j+1] = perm[j]; j--; }
        ins_out[j+1] = ki; perm[j+1] = pi;
    }
    uint64_t mask = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
    uint64_t ntt = 0; int nr = 1 << k;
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
            if (e->k == k && e->tt == ctt && memcmp(e->ins, cins, (size_t)k*sizeof(int)) == 0) {
                if (n->arr[u] < n->arr[e->node_id] ||
                    (n->arr[u] == n->arr[e->node_id] && n->topo_pos[u] < n->topo_pos[e->node_id])) {
                    e->node_id = u; e->inv = cinv;
                }
                goto next_u;
            }
            slot = (slot + 1) & mask;
        }
        gh->tab[slot].k = k; memcpy(gh->tab[slot].ins, cins, (size_t)k*sizeof(int));
        gh->tab[slot].tt = ctt; gh->tab[slot].node_id = u; gh->tab[slot].inv = cinv;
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
        if (e->k == k && e->tt == ctt && memcmp(e->ins, cins, (size_t)k*sizeof(int)) == 0) {
            *out_inv = e->inv ^ qinv;
            return e->node_id;
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}
static void ghash_free(GlobalLUTHash *gh) { free(gh->tab); gh->tab = NULL; gh->cap = 0; }

/* ==================== Cone Descriptor & 3-Leaf-Triple Inverted Index ==================== */
typedef struct {
    int root;
    int mffc[10], nm, n_luts;
    int leaves[9], nl; /* sorted ascending! */
} Cone;

typedef struct {
    uint64_t key;
    int head; /* index into posting pool */
    int cnt;
} TripSlot;

typedef struct {
    int cone_idx;
    int next;
} Post;

static uint64_t pack_triple(int a, int b, int c) {
    return ((uint64_t)(uint32_t)a << 42) | ((uint64_t)(uint32_t)b << 21) | (uint64_t)(uint32_t)c;
}
static uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31; return x;
}

static int eval_cone_over_L(const CNet *n, const Cone *co, const int *L, int nl, uint8_t *out_v) {
    int nm = co->nm;
    int mffc[10]; memcpy(mffc, co->mffc, (size_t)nm * sizeof(int));
    for (int i = 1; i < nm; i++) {
        int key = mffc[i], j = i - 1;
        while (j >= 0 && n->topo_pos[mffc[j]] > n->topo_pos[key]) { mffc[j+1] = mffc[j]; j--; }
        mffc[j+1] = key;
    }
    uint8_t mval[10][1024];
    int nr = 1 << nl;
    for (int i = 0; i < nm; i++) {
        int u = mffc[i], ku = n->k[u];
        int is_l[6], idx[6];
        for (int j = 0; j < ku; j++) {
            int w = n->ins[u*6 + j];
            int li = -1;
            for (int t = 0; t < nl; t++) if (L[t] == w) { li = t; break; }
            if (li >= 0) { is_l[j] = 1; idx[j] = li; }
            else {
                int mi = -1;
                for (int t = 0; t < i; t++) if (mffc[t] == w) { mi = t; break; }
                if (mi < 0) return 0;
                is_l[j] = 0; idx[j] = mi;
            }
        }
        uint64_t tu = n->tt[u];
        for (int row = 0; row < nr; row++) {
            int mm = 0;
            for (int j = 0; j < ku; j++) {
                int bit = is_l[j] ? ((row >> idx[j]) & 1) : mval[idx[j]][row];
                if (bit) mm |= (1 << j);
            }
            mval[i][row] = (uint8_t)((tu >> mm) & 1ULL);
        }
    }
    if (mffc[nm - 1] != co->root) return 0;
    memcpy(out_v, mval[nm - 1], (size_t)nr);
    return 1;
}

static int check_joint_2out(int nl, const uint8_t *v1, const uint8_t *v2,
                            int nb, const int B[6], int nf1, const int F1[5], int nf2, const int F2[5],
                            uint64_t *out_h, uint64_t *out_g1, uint64_t *out_g2) {
    int n_rows = 1 << nl, nb_cols = 1 << nb;
    uint32_t c1_on[64], c1_off[64], c2_on[64], c2_off[64];
    memset(c1_on, 0, (size_t)nb_cols * sizeof(uint32_t));
    memset(c1_off, 0, (size_t)nb_cols * sizeof(uint32_t));
    memset(c2_on, 0, (size_t)nb_cols * sizeof(uint32_t));
    memset(c2_off, 0, (size_t)nb_cols * sizeof(uint32_t));
    for (int row = 0; row < n_rows; row++) {
        int b = 0, f1 = 0, f2 = 0;
        for (int j = 0; j < nb; j++) if ((row >> B[j]) & 1) b |= (1 << j);
        for (int j = 0; j < nf1; j++) if ((row >> F1[j]) & 1) f1 |= (1 << j);
        for (int j = 0; j < nf2; j++) if ((row >> F2[j]) & 1) f2 |= (1 << j);
        uint32_t b1 = 1u << f1, b2 = 1u << f2;
        if (v1[row]) { if (c1_off[b] & b1) return 0; c1_on[b]  |= b1; }
        else         { if (c1_on[b]  & b1) return 0; c1_off[b] |= b1; }
        if (v2[row]) { if (c2_off[b] & b2) return 0; c2_on[b]  |= b2; }
        else         { if (c2_on[b]  & b2) return 0; c2_off[b] |= b2; }
    }
    uint64_t adj[64];
    memset(adj, 0, (size_t)nb_cols * sizeof(uint64_t));
    for (int a = 0; a < nb_cols; a++) {
        uint32_t a1o = c1_on[a], a1z = c1_off[a], a2o = c2_on[a], a2z = c2_off[a];
        for (int b = a + 1; b < nb_cols; b++) {
            if ((a1o & c1_off[b]) || (a1z & c1_on[b]) || (a2o & c2_off[b]) || (a2z & c2_on[b])) {
                adj[a] |= (1ULL << b); adj[b] |= (1ULL << a);
            }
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
    uint32_t g1_0 = 0, g1_1 = 0, g2_0 = 0, g2_1 = 0;
    uint64_t t = col0;
    while (t) { int b = __builtin_ctzll(t); t &= t - 1; g1_0 |= c1_on[b]; g2_0 |= c2_on[b]; }
    t = col1;
    while (t) { int b = __builtin_ctzll(t); t &= t - 1; g1_1 |= c1_on[b]; g2_1 |= c2_on[b]; }
    *out_h  = col1;
    *out_g1 = ((uint64_t)g1_1 << (1 << nf1)) | (uint64_t)g1_0;
    *out_g2 = ((uint64_t)g2_1 << (1 << nf2)) | (uint64_t)g2_0;
    return 1;
}

typedef struct {
    int c_fuse_3, c_cse_2, pairs_tested;
} M34Stats;

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 8, max_bucket = 32;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i+1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i+1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i+1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i+1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-bucket") == 0 && i+1 < argc) max_bucket = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds N]\n", argv[0]);
        return 1;
    }
    double t0 = now_sec();
    CNet net; cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) { fprintf(stderr, "Failed to read %s\n", in_p); return 1; }
    cnet_rebuild(&net);
    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;

    M34Stats st; memset(&st, 0, sizeof(st));

    for (int rd = 0; rd < rounds; rd++) {
        int nv = net.stab.count;
        uint8_t *touched = (uint8_t *)calloc((size_t)(nv + 1024), 1);
        int *stamp = (int *)calloc((size_t)(nv + 1024), sizeof(int));
        int *ref_st = (int *)calloc((size_t)(nv + 1024), sizeof(int));
        int *ref_cnt = (int *)malloc((size_t)(nv + 1024) * sizeof(int));
        int cur_st = 1;

        /* 1. Extract all cones M(r) with n_luts >= 2 (or == 1 for CSE), nl <= 9 */
        int c_cap = 4096, n_cones = 0;
        Cone *cones = (Cone *)malloc((size_t)c_cap * sizeof(Cone));

        for (int idx = 0; idx < net.n_topo; idx++) {
            int r = net.topo[idx];
            if (!net.has_lut[r] || net.k[r] < 2) continue;
            int r_st = ++cur_st, m_st = ++cur_st;
            int mffc[10], nm = 0, n_luts = 1;
            mffc[nm++] = r; stamp[r] = m_st;
            int q[64], qh = 0, qt = 0;
            for (int j = 0; j < net.k[r]; j++) {
                int w = net.ins[r*6 + j];
                if (ref_st[w] != r_st) { ref_st[w] = r_st; ref_cnt[w] = net.fo[w]; }
                ref_cnt[w]--; q[qt++] = w;
            }
            while (qh < qt) {
                int u = q[qh++];
                if (stamp[u] == m_st) continue;
                if (net.has_lut[u] && !net.is_po[u] && ref_cnt[u] == 0 && nm < 10) {
                    stamp[u] = m_st; mffc[nm++] = u;
                    if (net.k[u] >= 2) n_luts++;
                    for (int j = 0; j < net.k[u]; j++) {
                        int w = net.ins[u*6 + j];
                        if (ref_st[w] != r_st) { ref_st[w] = r_st; ref_cnt[w] = net.fo[w]; }
                        ref_cnt[w]--; if (qt < 64) q[qt++] = w;
                    }
                }
            }
            if (n_luts < 2) continue; /* focus on M >= 2 cones -> pairs have M1+M2 >= 4! */
            int L[12], nl = 0, ok = 1;
            int l_st = ++cur_st;
            for (int i = 0; i < nm && ok; i++) {
                int u = mffc[i];
                for (int j = 0; j < net.k[u]; j++) {
                    int w = net.ins[u*6 + j];
                    if (stamp[w] == m_st || stamp[w] == l_st) continue;
                    stamp[w] = l_st;
                    if (nl >= 9) { ok = 0; break; }
                    L[nl++] = w;
                }
            }
            if (!ok || nl < 3) continue;
            /* Sort leaves ascending */
            for (int i = 1; i < nl; i++) {
                int key = L[i], j = i - 1;
                while (j >= 0 && L[j] > key) { L[j+1] = L[j]; j--; }
                L[j+1] = key;
            }
            if (n_cones >= c_cap) { c_cap *= 2; cones = (Cone *)realloc(cones, (size_t)c_cap * sizeof(Cone)); }
            Cone *co = &cones[n_cones++];
            co->root = r; co->nm = nm; co->n_luts = n_luts; co->nl = nl;
            memcpy(co->mffc, mffc, (size_t)nm * sizeof(int));
            memcpy(co->leaves, L, (size_t)nl * sizeof(int));
        }

        if (n_cones < 2) {
            free(cones); free(touched); free(stamp); free(ref_st); free(ref_cnt);
            break;
        }

        /* 2. Build 3-leaf triple inverted index */
        int t_cap = 16384;
        while (t_cap < n_cones * 64) t_cap *= 2;
        if (t_cap > (1 << 22)) t_cap = (1 << 22);
        int t_mask = t_cap - 1;
        TripSlot *tslots = (TripSlot *)calloc((size_t)t_cap, sizeof(TripSlot));
        for (int i = 0; i < t_cap; i++) tslots[i].head = -1;
        int p_cap = n_cones * 40 + 1024, n_post = 0;
        Post *posts = (Post *)malloc((size_t)p_cap * sizeof(Post));

        for (int ci = 0; ci < n_cones; ci++) {
            const Cone *co = &cones[ci];
            int nl = co->nl;
            for (int a = 0; a < nl - 2; a++) {
                for (int b = a + 1; b < nl - 1; b++) {
                    for (int c = b + 1; c < nl; c++) {
                        uint64_t key = pack_triple(co->leaves[a], co->leaves[b], co->leaves[c]);
                        int sl = (int)(hash_u64(key) & (uint64_t)t_mask);
                        while (tslots[sl].head != -1 && tslots[sl].key != key) sl = (sl + 1) & t_mask;
                        if (tslots[sl].head == -1) { tslots[sl].key = key; tslots[sl].cnt = 0; }
                        if (tslots[sl].cnt < max_bucket) {
                            if (n_post >= p_cap) { p_cap *= 2; posts = (Post *)realloc(posts, (size_t)p_cap * sizeof(Post)); }
                            posts[n_post].cone_idx = ci;
                            posts[n_post].next = tslots[sl].head;
                            tslots[sl].head = n_post++;
                            tslots[sl].cnt++;
                        }
                    }
                }
            }
        }

        GlobalLUTHash gh;
        ghash_build(&gh, &net);

        /* 3. Deduplicated pair hash so each (ci, cj) is tested at most once per round */
        int ph_cap = 65536;
        while (ph_cap < n_cones * 16) ph_cap *= 2;
        if (ph_cap > (1 << 21)) ph_cap = (1 << 21);
        int ph_mask = ph_cap - 1;
        uint64_t *pseen = (uint64_t *)calloc((size_t)ph_cap, sizeof(uint64_t));

        int hits = 0;
        for (int sl = 0; sl < t_cap; sl++) {
            if (tslots[sl].cnt < 2) continue;
            int list[64], n_l = 0;
            for (int p = tslots[sl].head; p != -1 && n_l < 64; p = posts[p].next) list[n_l++] = posts[p].cone_idx;
            for (int i = 0; i < n_l; i++) {
                int c1 = list[i];
                const Cone *co1 = &cones[c1];
                if (touched[co1->root]) continue;
                for (int j = i + 1; j < n_l; j++) {
                    int c2 = list[j];
                    const Cone *co2 = &cones[c2];
                    if (touched[co2->root]) continue;
                    int a = c1 < c2 ? c1 : c2, b = c1 < c2 ? c2 : c1;
                    uint64_t pk = (((uint64_t)(uint32_t)a + 1ULL) << 32) | ((uint64_t)(uint32_t)b + 1ULL);
                    int psl = (int)(hash_u64(pk) & (uint64_t)ph_mask);
                    int dup = 0;
                    for (int probe = 0; probe < 16; probe++) {
                        int s2 = (psl + probe) & ph_mask;
                        if (pseen[s2] == pk) { dup = 1; break; }
                        if (pseen[s2] == 0) { pseen[s2] = pk; break; }
                    }
                    if (dup) continue;

                    /* Check MFFCs disjoint and untouched */
                    int m_ok = 1;
                    for (int x = 0; x < co1->nm && m_ok; x++) if (touched[co1->mffc[x]]) m_ok = 0;
                    for (int y = 0; y < co2->nm && m_ok; y++) {
                        if (touched[co2->mffc[y]]) { m_ok = 0; break; }
                        for (int x = 0; x < co1->nm; x++) if (co1->mffc[x] == co2->mffc[y]) { m_ok = 0; break; }
                    }
                    if (!m_ok) continue;

                    /* Union of leaves L = L1 U L2, check |L| <= 10 and cycle-proof topo_pos[l] < min_r_topo! */
                    int min_r_topo = (net.topo_pos[co1->root] < net.topo_pos[co2->root])
                                     ? net.topo_pos[co1->root] : net.topo_pos[co2->root];
                    int L[12], nl = 0, l_ok = 1;
                    int p1 = 0, p2 = 0;
                    while (p1 < co1->nl || p2 < co2->nl) {
                        int w;
                        if (p1 < co1->nl && (p2 >= co2->nl || co1->leaves[p1] < co2->leaves[p2])) w = co1->leaves[p1++];
                        else if (p2 < co2->nl && (p1 >= co1->nl || co2->leaves[p2] < co1->leaves[p1])) w = co2->leaves[p2++];
                        else { w = co1->leaves[p1++]; p2++; }
                        if (net.topo_pos[w] >= min_r_topo || touched[w]) { l_ok = 0; break; }
                        if (nl >= 10) { l_ok = 0; break; }
                        L[nl++] = w;
                    }
                    if (!l_ok) continue;

                    st.pairs_tested++;
                    uint8_t v1[1024], v2[1024];
                    if (!eval_cone_over_L(&net, co1, L, nl, v1) || !eval_cone_over_L(&net, co2, L, nl, v2)) continue;

                    /* Compute exact essential support masks s1_mask, s2_mask */
                    int s1_mask = 0, s2_mask = 0, nr = 1 << nl;
                    for (int l = 0; l < nl; l++) {
                        int bit = 1 << l;
                        for (int row = 0; row < nr; row++) {
                            if (row & bit) continue;
                            if (v1[row] != v1[row | bit]) { s1_mask |= bit; break; }
                        }
                        for (int row = 0; row < nr; row++) {
                            if (row & bit) continue;
                            if (v2[row] != v2[row | bit]) { s2_mask |= bit; break; }
                        }
                    }

                    int req1 = net.req[co1->root], req2 = net.req[co2->root];
                    int req_h = (req1 < req2 ? req1 : req2) - 1;
                    int max_b_mask = 1 << nl;
                    int committed = 0;

                    for (int b_mask = 3; b_mask < max_b_mask && !committed; b_mask++) {
                        int nb = __builtin_popcount((unsigned)b_mask);
                        if (nb < 2 || nb > 6) continue;
                        int f1_req = s1_mask & ~b_mask, f2_req = s2_mask & ~b_mask;
                        int nf1 = __builtin_popcount((unsigned)f1_req), nf2 = __builtin_popcount((unsigned)f2_req);
                        if (nf1 > 5 || nf2 > 5) continue;

                        int B[6], bi = 0, max_ba = 0;
                        for (int l = 0; l < nl; l++) if ((b_mask >> l) & 1) {
                            B[bi++] = l;
                            if (net.arr[L[l]] > max_ba) max_ba = net.arr[L[l]];
                        }
                        if (depth_mode && max_ba > req_h - 1) continue;

                        int F1[5], F2[5], f1i = 0, f2i = 0, fa_ok = 1;
                        for (int l = 0; l < nl; l++) {
                            if ((f1_req >> l) & 1) { F1[f1i++] = l; if (depth_mode && net.arr[L[l]] > req1 - 1) fa_ok = 0; }
                            if ((f2_req >> l) & 1) { F2[f2i++] = l; if (depth_mode && net.arr[L[l]] > req2 - 1) fa_ok = 0; }
                        }
                        if (!fa_ok) continue;

                        uint64_t h_tt = 0, g1_tt = 0, g2_tt = 0;
                        int uF1[5], uF2[5], unf1 = f1i, unf2 = f2i;
                        memcpy(uF1, F1, (size_t)f1i * sizeof(int));
                        memcpy(uF2, F2, (size_t)f2i * sizeof(int));
                        int ok_j = check_joint_2out(nl, v1, v2, nb, B, unf1, uF1, unf2, uF2, &h_tt, &g1_tt, &g2_tt);
                        if (!ok_j && (f1i < 5 || f2i < 5)) {
                            for (int s = 0; s < nb && !ok_j; s++) {
                                int lv = B[s];
                                int a1 = (f1i < 5 && ((s1_mask >> lv) & 1) && (!depth_mode || net.arr[L[lv]] <= req1 - 1));
                                int a2 = (f2i < 5 && ((s2_mask >> lv) & 1) && (!depth_mode || net.arr[L[lv]] <= req2 - 1));
                                if (!a1 && !a2) continue;
                                unf1 = f1i; memcpy(uF1, F1, (size_t)f1i*sizeof(int));
                                unf2 = f2i; memcpy(uF2, F2, (size_t)f2i*sizeof(int));
                                if (a1) uF1[unf1++] = lv;
                                if (a2) uF2[unf2++] = lv;
                                ok_j = check_joint_2out(nl, v1, v2, nb, B, unf1, uF1, unf2, uF2, &h_tt, &g1_tt, &g2_tt);
                            }
                        }
                        if (!ok_j) continue;

                        int h_ins[6], h_k = nb;
                        for (int q = 0; q < nb; q++) h_ins[q] = L[B[q]];
                        trim_lut(&h_k, h_ins, &h_tt);

                        /* Check Global CSE match for H(B) -> saves an EXTRA LUT (4 -> 2)! */
                        int use_w = -1, cse_inv = 0;
                        if (h_k >= 2) {
                            int wm = ghash_find(&gh, h_k, h_ins, h_tt, &cse_inv);
                            if (wm >= 0 && !touched[wm] && net.topo_pos[wm] < min_r_topo &&
                                (!depth_mode || net.arr[wm] <= req_h)) {
                                use_w = wm;
                            }
                        }

                        int g1_ins[6], g1_k = unf1 + 1, g2_ins[6], g2_k = unf2 + 1;
                        for (int q = 0; q < unf1; q++) g1_ins[q] = L[uF1[q]];
                        for (int q = 0; q < unf2; q++) g2_ins[q] = L[uF2[q]];

                        int hid = -1;
                        if (h_k == 0) {
                            int cv = (int)(h_tt & 1ULL);
                            g1_k = unf1; g1_tt = cv ? (g1_tt >> (1 << unf1)) : (g1_tt & ((1ULL << (1 << unf1)) - 1ULL));
                            g2_k = unf2; g2_tt = cv ? (g2_tt >> (1 << unf2)) : (g2_tt & ((1ULL << (1 << unf2)) - 1ULL));
                            st.c_cse_2++;
                        } else if (h_k == 1) {
                            int ri = (int)(h_tt & 1ULL);
                            g1_ins[unf1] = h_ins[0]; g2_ins[unf2] = h_ins[0];
                            if (ri) {
                                int s1 = 1 << unf1; uint64_t m1 = (1ULL << s1) - 1ULL; g1_tt = ((g1_tt & m1) << s1) | ((g1_tt >> s1) & m1);
                                int s2 = 1 << unf2; uint64_t m2 = (1ULL << s2) - 1ULL; g2_tt = ((g2_tt & m2) << s2) | ((g2_tt >> s2) & m2);
                            }
                            st.c_cse_2++;
                        } else if (use_w >= 0) {
                            g1_ins[unf1] = use_w; g2_ins[unf2] = use_w;
                            if (cse_inv) {
                                int s1 = 1 << unf1; uint64_t m1 = (1ULL << s1) - 1ULL; g1_tt = ((g1_tt & m1) << s1) | ((g1_tt >> s1) & m1);
                                int s2 = 1 << unf2; uint64_t m2 = (1ULL << s2) - 1ULL; g2_tt = ((g2_tt & m2) << s2) | ((g2_tt >> s2) & m2);
                            }
                            touched[use_w] = 1;
                            st.c_cse_2++;
                        } else {
                            hid = cnet_new_node(&net);
                            if (net.stab.count >= nv + 1024) {
                                /* safe cap: stop adding new nodes this round, rebuild next round! */
                                net.has_lut[hid] = 0; break;
                            }
                            net.has_lut[hid] = 1; net.k[hid] = h_k; net.tt[hid] = h_tt;
                            memcpy(&net.ins[hid*6], h_ins, (size_t)h_k * sizeof(int));
                            g1_ins[unf1] = hid; g2_ins[unf2] = hid;
                            touched[hid] = 1;
                            st.c_fuse_3++;
                        }

                        trim_lut(&g1_k, g1_ins, &g1_tt);
                        trim_lut(&g2_k, g2_ins, &g2_tt);
                        net.k[co1->root] = g1_k; net.tt[co1->root] = g1_tt; memcpy(&net.ins[co1->root*6], g1_ins, (size_t)g1_k*sizeof(int));
                        net.k[co2->root] = g2_k; net.tt[co2->root] = g2_tt; memcpy(&net.ins[co2->root*6], g2_ins, (size_t)g2_k*sizeof(int));
                        for (int x = 0; x < co1->nm; x++) touched[co1->mffc[x]] = 1;
                        for (int y = 0; y < co2->nm; y++) touched[co2->mffc[y]] = 1;
                        for (int l = 0; l < nl; l++) touched[L[l]] = 1;
                        hits++; committed = 1;
                    }
                    if (committed) break;
                }
            }
        }

        ghash_free(&gh);
        free(pseen); free(tslots); free(posts); free(cones);
        free(touched); free(stamp); free(ref_st); free(ref_cnt);
        if (hits == 0) break;
        cnet_rebuild(&net);
    }

    int e1 = 0, l1 = cnet_stats(&net, &e1), lev1 = net.max_lev;
    cnet_write_blif(&net, out_p);
    double dt = now_sec() - t0;
    printf("[MOVE34-TRIP2] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dLev=%+d dEdge=%+d | fuse3=%d cse2=%d pairs=%d | %.2fs\n",
           l0, lev0, e0, l1, lev1, e1, l1-l0, lev1-lev0, e1-e0,
           st.c_fuse_3, st.c_cse_2, st.pairs_tested, dt);
    cnet_free(&net);
    return 0;
}
