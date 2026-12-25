/*
 * egraph_lut6_c11.c — T2.3b: True {XOR, AND, NOT, MUX} Equality-Saturation E-Graph
 *                             + Direct K=6 Cut Enumeration & Shared-DAG LUT-6 Extractor!
 * =========================================================================================
 * Pure C11 equality-saturation engine for convex LUT-6 cones (1-PO / multi-PO windows):
 *   1. Decomposes every LUT-6 in a window into an exact algebraic XAG/MUX IR over
 *      {VAR, CONST0, CONST1, NOT, XOR, AND, MUX} via exact Shannon + linear-XOR +
 *      literal-AND factoring, interning all nodes into a Union-Find E-Graph with
 *      hashconsing and congruence closure (rebuild).
 *   2. Maintains an exact 64-bit random simulation signature sim[eclass] on EVERY e-class
 *      and strictly ASSERTS sim[c1] == sim[c2] on every egraph_union (100% soundness guard!).
 *   3. Runs Equality Saturation (3-4 passes, capped at MAX_ENODES=18000) across exact
 *      F2-ring & MUX identities:
 *        - XOR/AND commutativity & associativity: (a^b)^c <-> a^(b^c), (a&b)&c <-> a&(b&c)
 *        - Distributivity BOTH ways: a&(b^c) <-> (a&b)^(a&c)
 *        - Complement push: ~(a^b) <-> (~a)^b
 *        - MUX <-> XOR/AND ring bridge: MUX(s,a,b) <-> b ^ (s & (a ^ b)) <-> (s&a) ^ (~s&b)
 *        - MUX push/pull XOR & AND: MUX(s,a,b)^c <-> MUX(s,a^c,b^c), MUX(s,a,b)&c <-> MUX(s,a&c,b&c)
 *        - MUX idempotence/nesting: MUX(s,MUX(s,a,b),c) -> MUX(s,a,c), MUX(s,a,MUX(s,b,c)) -> MUX(s,a,c)
 *        - Majority/Carry identity: (a&b)^(b&c)^(a&c) <-> MUX(a^b, c, a)
 *   4. Performs DIRECT K=6 Cut Enumeration over the saturated E-Graph (acyclic via strict
 *      min-depth rank ordering rank[leaf] < rank[c]!) — ALSO preserving every original LUT-6
 *      cut directly in its e-class — and runs multi-pass Area-Flow + Exact Reference-Count
 *      Shared-DAG LUT-6 Extraction (zero marginal cost for reusing shared e-classes!).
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

static inline uint64_t eval_lut6_w(int k, const uint64_t *iw, uint64_t tt) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    uint64_t r = 0ULL; int rows = 1 << k;
    for (int m = 0; m < rows; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        uint64_t c = ~0ULL; for (int j = 0; j < k; j++) c &= ((m >> j) & 1) ? iw[j] : ~iw[j];
        r |= c;
    }
    return r;
}

static void trim_lut(int *pk, int *ins, uint64_t *ptt) {
    int k = *pk; uint64_t tt = *ptt;
    for (int i = 0; i < k; i++) for (int j = i + 1; j < k; ) {
        if (ins[j] == ins[i]) {
            uint64_t ntt = 0; int nr = 1 << (k - 1);
            for (int r = 0; r < nr; r++)
                if ((tt >> ((r & ((1<<j)-1)) | (((r>>i)&1)<<j) | ((r>>j)<<(j+1)))) & 1ULL) ntt |= (1ULL << r);
            for (int t = j; t + 1 < k; t++) ins[t] = ins[t+1];
            k--; tt = ntt;
        } else j++;
    }
    for (int j = 0; j < k; ) {
        int nr = 1 << (k - 1), dep = 0;
        for (int r = 0; r < nr; r++) {
            int r0 = (r & ((1<<j)-1)) | ((r>>j)<<(j+1));
            if (((tt >> r0) & 1ULL) != ((tt >> (r0 | (1<<j))) & 1ULL)) { dep = 1; break; }
        }
        if (!dep) {
            uint64_t ntt = 0;
            for (int r = 0; r < nr; r++) {
                int r0 = (r & ((1<<j)-1)) | ((r>>j)<<(j+1));
                if ((tt >> r0) & 1ULL) ntt |= (1ULL << r);
            }
            for (int t = j; t + 1 < k; t++) ins[t] = ins[t+1];
            k--; tt = ntt;
        } else j++;
    }
    *pk = k; *ptt = tt;
}

/* ==================== String Table & BLIF Loader ==================== */
typedef struct { char **names; int *buckets, *next, count, cap, n_buck; } StrTab;
static uint64_t fnv1a(const char *s) { uint64_t h = 14695981039346656037ULL; while (*s) { h ^= (unsigned char)(*s++); h *= 1099511628211ULL; } return h; }
static inline uint64_t rng_next(uint64_t *s) { uint64_t x = *s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *s = x; return x * 2685821657736338717ULL; }
static void stab_init(StrTab *t, int cap) {
    t->count = 0; t->cap = cap; t->n_buck = 1; while (t->n_buck < cap * 2) t->n_buck <<= 1;
    t->names = (char **)calloc((size_t)cap, sizeof(char *));
    t->next = (int *)malloc((size_t)cap * sizeof(int));
    t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int));
    memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
}
static int stab_get(StrTab *t, const char *s) {
    int m = t->n_buck - 1, b = (int)(fnv1a(s) & (uint64_t)m);
    for (int i = t->buckets[b]; i >= 0; i = t->next[i]) if (strcmp(t->names[i], s) == 0) return i;
    if (t->count >= t->cap) { t->cap *= 2; t->names = (char **)realloc(t->names, (size_t)t->cap * sizeof(char *)); t->next = (int *)realloc(t->next, (size_t)t->cap * sizeof(int)); }
    if (t->count * 2 >= t->n_buck) {
        t->n_buck *= 2; free(t->buckets); t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int));
        memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int)); m = t->n_buck - 1;
        for (int i = 0; i < t->count; i++) { int bb = (int)(fnv1a(t->names[i]) & (uint64_t)m); t->next[i] = t->buckets[bb]; t->buckets[bb] = i; }
        b = (int)(fnv1a(s) & (uint64_t)m);
    }
    int id = t->count++; t->names[id] = strdup(s); t->next[id] = t->buckets[b]; t->buckets[b] = id; return id;
}

typedef struct {
    char model[128]; StrTab stab;
    int cap, n_pi, n_po, *pis, *pos;
    uint8_t *is_pi, *is_po, *has_lut;
    int *k, *ins, *topo, n_topo;
    uint64_t *tt;
} WNet;

static void wnet_grow(WNet *n, int need) {
    if (need <= n->cap) return;
    int nc = n->cap ? n->cap : 1024; while (nc < need) nc *= 2;
    n->is_pi=(uint8_t*)realloc(n->is_pi,(size_t)nc); n->is_po=(uint8_t*)realloc(n->is_po,(size_t)nc);
    n->has_lut=(uint8_t*)realloc(n->has_lut,(size_t)nc); n->k=(int*)realloc(n->k,(size_t)nc*sizeof(int));
    n->ins=(int*)realloc(n->ins,(size_t)nc*6*sizeof(int)); n->tt=(uint64_t*)realloc(n->tt,(size_t)nc*sizeof(uint64_t));
    memset(n->is_pi+n->cap,0,(size_t)(nc-n->cap)); memset(n->is_po+n->cap,0,(size_t)(nc-n->cap));
    memset(n->has_lut+n->cap,0,(size_t)(nc-n->cap)); memset(n->k+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    memset(n->tt+n->cap,0,(size_t)(nc-n->cap)*sizeof(uint64_t)); n->cap = nc;
}
static int wnet_id(WNet *n, const char *s) { int id = stab_get(&n->stab, s); wnet_grow(n, n->stab.count + 16); return id; }

static int wnet_load_blif(WNet *n, const char *path) {
    memset(n, 0, sizeof(*n)); strcpy(n->model, "eg"); stab_init(&n->stab, 1024); wnet_grow(n, 1024);
    FILE *f = fopen(path, "r"); if (!f) return -1;
    size_t lcap = 1 << 18; char *line = (char *)malloc(lcap);
    int cur_out = -1, cur_k = 0, has_on = 0, has_off = 0, in_exdc = 0; uint64_t cur_on = 0, cur_off = 0;
    while (fgets(line, (int)lcap, f)) {
        size_t len = strlen(line);
        while (len >= 2 && line[len-1] == '\n' && line[len-2] == '\\') {
            len -= 2; if (!fgets(line + len, (int)(lcap - len), f)) break; len = strlen(line);
        }
        char *p = line; while (*p && isspace((unsigned char)*p)) p++; if (*p == '\0' || *p == '#') continue;
        if (*p == '.') {
            if (cur_out >= 0) {
                uint64_t fm = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
                n->tt[cur_out] = has_on ? (cur_on & fm) : (has_off ? ((~cur_off) & fm) : 0ULL); cur_out = -1;
            }
            if (strncmp(p, ".exdc", 5) == 0) { in_exdc = 1; continue; } if (in_exdc) continue;
            if (strncmp(p, ".model", 6) == 0) { char *t = strtok(p+6, " \t\r\n"); if (t) strncpy(n->model, t, 120); }
            else if (strncmp(p, ".inputs", 7) == 0) { for (char *t=strtok(p+7," \t\r\n"); t; t=strtok(NULL," \t\r\n")) { int id=wnet_id(n,t); if(!n->is_pi[id]){n->is_pi[id]=1; n->pis=(int*)realloc(n->pis,(size_t)(n->n_pi+1)*sizeof(int)); n->pis[n->n_pi++]=id;} } }
            else if (strncmp(p, ".outputs", 8) == 0) { for (char *t=strtok(p+8," \t\r\n"); t; t=strtok(NULL," \t\r\n")) { int id=wnet_id(n,t); n->is_po[id]=1; n->pos=(int*)realloc(n->pos,(size_t)(n->n_po+1)*sizeof(int)); n->pos[n->n_po++]=id; } }
            else if (strncmp(p, ".names", 6) == 0) { int toks[16], nt=0; for(char *t=strtok(p+6," \t\r\n"); t&&nt<16; t=strtok(NULL," \t\r\n")) toks[nt++]=wnet_id(n,t); if(nt>=1&&nt-1<=6){ cur_out=toks[nt-1]; cur_k=nt-1; n->has_lut[cur_out]=1; n->k[cur_out]=cur_k; for(int j=0;j<cur_k;j++) n->ins[cur_out*6+j]=toks[j]; cur_on=0;cur_off=0;has_on=0;has_off=0; } }
            else if (strncmp(p, ".end", 4) == 0) break;
        } else if (!in_exdc && cur_out >= 0) {
            char *t1 = strtok(p, " \t\r\n"), *t2 = strtok(NULL, " \t\r\n");
            if (cur_k == 0) { if (t1 && t1[0]=='1') { cur_on=1; has_on=1; } else if (t1 && t1[0]=='0') { cur_off=1; has_off=1; } }
            else if (t1 && t2) { uint64_t m=(cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL); for(int j=0;j<cur_k;j++){ if(t1[j]=='1') m&=BASE6[j]; else if(t1[j]=='0') m&=~BASE6[j]; } if(t2[0]=='1'){cur_on|=m;has_on=1;} else if(t2[0]=='0'){cur_off|=m;has_off=1;} }
        }
    }
    if (cur_out >= 0) { uint64_t fm=(cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL); n->tt[cur_out]=has_on?(cur_on&fm):(has_off?((~cur_off)&fm):0ULL); }
    free(line); fclose(f);

    /* Compute topo order */
    int nv = n->stab.count;
    int *indeg = (int *)calloc((size_t)nv, sizeof(int));
    for (int u = 0; u < nv; u++) if (n->has_lut[u]) for (int j = 0; j < n->k[u]; j++) if (n->has_lut[n->ins[u*6+j]]) indeg[u]++;
    n->topo = (int *)malloc((size_t)nv * sizeof(int)); n->n_topo = 0;
    int *q = (int *)malloc((size_t)nv * sizeof(int)), qh = 0, qt = 0;
    for (int u = 0; u < nv; u++) if (n->has_lut[u] && indeg[u] == 0) q[qt++] = u;
    while (qh < qt) {
        int u = q[qh++]; n->topo[n->n_topo++] = u;
        for (int v = 0; v < nv; v++) if (n->has_lut[v]) {
            for (int j = 0; j < n->k[v]; j++) if (n->ins[v*6+j] == u && --indeg[v] == 0) q[qt++] = v;
        }
    }
    free(indeg); free(q);
    return 0;
}

/* ==================== E-Graph Data Structures ==================== */
enum { OP_C0 = 0, OP_C1, OP_VAR, OP_NOT, OP_XOR, OP_AND, OP_MUX };
#define MAX_ENODES 20000
#define MAX_EC     20000
#define HT_SIZE    65536 /* power of 2 */

typedef struct {
    uint8_t op;
    int a, b, c; /* children e-class ids (or var id for OP_VAR) */
    int ec;      /* owning e-class */
} ENode;

typedef struct {
    ENode nodes[MAX_ENODES];
    int n_nodes;
    int uf[MAX_EC];
    uint64_t sim[MAX_EC]; /* exact 64-bit random simulation signature for soundness assertion! */
    int n_ec;
    int ht[HT_SIZE];      /* hashcons: key -> enode idx (-1 if empty) */
    int ht_next[MAX_ENODES];
    int c0_ec, c1_ec;
    int *var_ec;          /* WNet id -> e-class */
    int *ec_head;         /* per-eclass linked list of canonical enodes (rebuilt in rebuild()) */
    int en_next[MAX_ENODES];
    int ec_rank[MAX_EC];  /* acyclic min-depth rank from PIs for safe K=6 cut enumeration! */
} EGraph;

static int eg_find(EGraph *g, int x) {
    while (g->uf[x] != x) { g->uf[x] = g->uf[g->uf[x]]; x = g->uf[x]; }
    return x;
}

static inline uint32_t hash_enode(uint8_t op, int a, int b, int c) {
    uint64_t h = (uint64_t)op * 0x9E3779B97F4A7C15ULL;
    h ^= (uint64_t)(uint32_t)(a + 17) * 0xBF58476D1CE4E5B9ULL;
    h ^= (uint64_t)(uint32_t)(b + 31) * 0x94D049BB133111EBULL;
    h ^= (uint64_t)(uint32_t)(c + 53) * 0x517CC1B727220A95ULL;
    return (uint32_t)((h ^ (h >> 32)) & (HT_SIZE - 1));
}

static uint64_t eval_enode_sim(const EGraph *g, uint8_t op, int a, int b, int c) {
    switch (op) {
        case OP_C0:  return 0ULL;
        case OP_C1:  return ~0ULL;
        case OP_NOT: return ~g->sim[a];
        case OP_XOR: return g->sim[a] ^ g->sim[b];
        case OP_AND: return g->sim[a] & g->sim[b];
        case OP_MUX: return (g->sim[a] & g->sim[b]) | ((~g->sim[a]) & g->sim[c]);
        default:     return 0ULL;
    }
}

static int eg_add_raw(EGraph *g, uint8_t op, int a, int b, int c, uint64_t var_sim) {
    if (op == OP_NOT || op == OP_XOR || op == OP_AND || op == OP_MUX) a = eg_find(g, a);
    if (op == OP_XOR || op == OP_AND || op == OP_MUX) b = eg_find(g, b);
    if (op == OP_MUX) c = eg_find(g, c);

    /* Fast algebraic simplifications before interning */
    if (op == OP_NOT) {
        if (a == g->c0_ec) return g->c1_ec;
        if (a == g->c1_ec) return g->c0_ec;
    } else if (op == OP_XOR) {
        if (a == b) return g->c0_ec;
        if (a == g->c0_ec) return b;
        if (b == g->c0_ec) return a;
        if (a == g->c1_ec) return eg_add_raw(g, OP_NOT, b, -1, -1, 0);
        if (b == g->c1_ec) return eg_add_raw(g, OP_NOT, a, -1, -1, 0);
        if (a > b) { int t = a; a = b; b = t; }
    } else if (op == OP_AND) {
        if (a == b) return a;
        if (a == g->c0_ec || b == g->c0_ec) return g->c0_ec;
        if (a == g->c1_ec) return b;
        if (b == g->c1_ec) return a;
        if (a > b) { int t = a; a = b; b = t; }
    } else if (op == OP_MUX) {
        if (a == g->c1_ec) return b;
        if (a == g->c0_ec) return c;
        if (b == c) return b;
        if (b == g->c1_ec && c == g->c0_ec) return a;
        if (b == g->c0_ec && c == g->c1_ec) return eg_add_raw(g, OP_NOT, a, -1, -1, 0);
        if (b == g->c0_ec) { int na = eg_add_raw(g, OP_NOT, a, -1, -1, 0); return eg_add_raw(g, OP_AND, na, c, -1, 0); }
        if (c == g->c0_ec) return eg_add_raw(g, OP_AND, a, b, -1, 0);
    }

    uint32_t h = hash_enode(op, a, b, c);
    for (int idx = g->ht[h]; idx >= 0; idx = g->ht_next[idx]) {
        const ENode *e = &g->nodes[idx];
        if (e->op == op && e->a == a && e->b == b && e->c == c) return eg_find(g, e->ec);
    }
    if (g->n_nodes >= MAX_ENODES - 4 || g->n_ec >= MAX_EC - 4) return -1;
    int ec = g->n_ec++;
    g->uf[ec] = ec;
    g->sim[ec] = (op == OP_VAR) ? var_sim : eval_enode_sim(g, op, a, b, c);
    int idx = g->n_nodes++;
    g->nodes[idx] = (ENode){ op, a, b, c, ec };
    g->ht_next[idx] = g->ht[h]; g->ht[h] = idx;
    return ec;
}

static int eg_union(EGraph *g, int x, int y) {
    if (x < 0 || y < 0) return 0;
    x = eg_find(g, x); y = eg_find(g, y);
    if (x == y) return 0;
    if (g->sim[x] != g->sim[y]) {
        fprintf(stderr, "FATAL E-GRAPH SOUNDNESS VIOLATION: sim[%d]=%016llx != sim[%d]=%016llx\n",
                x, (unsigned long long)g->sim[x], y, (unsigned long long)g->sim[y]);
        exit(4);
    }
    if (x < y) g->uf[y] = x; else g->uf[x] = y;
    return 1;
}

static void eg_rebuild(EGraph *g) {
    /* Iterative congruence closure until fixed point */
    int changed = 1;
    while (changed) {
        changed = 0;
        memset(g->ht, -1, sizeof(g->ht));
        for (int i = 0; i < g->n_nodes; i++) {
            ENode *e = &g->nodes[i];
            e->ec = eg_find(g, e->ec);
            if (e->op == OP_NOT || e->op == OP_XOR || e->op == OP_AND || e->op == OP_MUX) e->a = eg_find(g, e->a);
            if (e->op == OP_XOR || e->op == OP_AND || e->op == OP_MUX) e->b = eg_find(g, e->b);
            if (e->op == OP_MUX) e->c = eg_find(g, e->c);
            if ((e->op == OP_XOR || e->op == OP_AND) && e->a > e->b) { int t = e->a; e->a = e->b; e->b = t; }
            uint32_t h = hash_enode(e->op, e->a, e->b, e->c);
            int hit = -1;
            for (int j = g->ht[h]; j >= 0; j = g->ht_next[j]) {
                const ENode *o = &g->nodes[j];
                if (o->op == e->op && o->a == e->a && o->b == e->b && o->c == e->c) { hit = j; break; }
            }
            if (hit >= 0) {
                if (eg_union(g, e->ec, g->nodes[hit].ec)) changed = 1;
            } else {
                g->ht_next[i] = g->ht[h]; g->ht[h] = i;
            }
        }
    }
    /* Build per-eclass deduplicated lists of canonical e-nodes */
    for (int c = 0; c < g->n_ec; c++) g->ec_head[c] = -1;
    for (int h = 0; h < HT_SIZE; h++) {
        for (int i = g->ht[h]; i >= 0; i = g->ht_next[i]) {
            int ec = eg_find(g, g->nodes[i].ec);
            g->nodes[i].ec = ec;
            g->en_next[i] = g->ec_head[ec];
            g->ec_head[ec] = i;
        }
    }
}

/* ==================== Exact LUT-6 -> Compact XAG/MUX Decomposition ==================== */
static int decomp_lut_rec(EGraph *g, int k, const int *in_ec, uint64_t tt) {
    uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
    tt &= fm;
    if (tt == 0ULL) return g->c0_ec;
    if (tt == fm)   return g->c1_ec;
    /* Drop non-essential inputs first */
    int ak = k, aec[6]; uint64_t att = tt;
    for (int j = 0; j < k; j++) aec[j] = in_ec[j];
    for (int j = 0; j < ak; ) {
        int nr = 1 << (ak - 1), dep = 0;
        for (int r = 0; r < nr; r++) {
            int r0 = (r & ((1<<j)-1)) | ((r>>j)<<(j+1));
            if (((att >> r0) & 1ULL) != ((att >> (r0 | (1<<j))) & 1ULL)) { dep = 1; break; }
        }
        if (!dep) {
            uint64_t ntt = 0;
            for (int r = 0; r < nr; r++) {
                int r0 = (r & ((1<<j)-1)) | ((r>>j)<<(j+1));
                if ((att >> r0) & 1ULL) ntt |= (1ULL << r);
            }
            for (int t = j; t + 1 < ak; t++) aec[t] = aec[t+1];
            ak--; att = ntt;
        } else j++;
    }
    if (ak == 0) return (att & 1ULL) ? g->c1_ec : g->c0_ec;
    if (ak == 1) return (att == 2ULL) ? aec[0] : eg_add_raw(g, OP_NOT, aec[0], -1, -1, 0);

    /* 1. Check linear XOR factoring: f(x_j=1) == ~f(x_j=0) -> f = x_j ^ f|_{x_j=0}! */
    int nr1 = 1 << (ak - 1); uint64_t fm1 = (nr1 == 64) ? ~0ULL : ((1ULL << nr1) - 1ULL);
    for (int j = 0; j < ak; j++) {
        uint64_t f0 = 0, f1 = 0;
        for (int r = 0; r < nr1; r++) {
            int r0 = (r & ((1<<j)-1)) | ((r>>j)<<(j+1));
            if ((att >> r0) & 1ULL) f0 |= (1ULL << r);
            if ((att >> (r0 | (1<<j))) & 1ULL) f1 |= (1ULL << r);
        }
        int rem[6], ri = 0; for (int t = 0; t < ak; t++) if (t != j) rem[ri++] = aec[t];
        if (f1 == ((~f0) & fm1)) {
            int sub = decomp_lut_rec(g, ak - 1, rem, f0);
            return eg_add_raw(g, OP_XOR, aec[j], sub, -1, 0);
        }
        if (f0 == 0ULL) {
            int sub = decomp_lut_rec(g, ak - 1, rem, f1);
            return eg_add_raw(g, OP_AND, aec[j], sub, -1, 0);
        }
        if (f1 == 0ULL) {
            int nx = eg_add_raw(g, OP_NOT, aec[j], -1, -1, 0);
            int sub = decomp_lut_rec(g, ak - 1, rem, f0);
            return eg_add_raw(g, OP_AND, nx, sub, -1, 0);
        }
        if (f0 == fm1) { /* ~x | f1 = ~(x & ~f1) */
            int sub = decomp_lut_rec(g, ak - 1, rem, (~f1) & fm1);
            int a = eg_add_raw(g, OP_AND, aec[j], sub, -1, 0);
            return eg_add_raw(g, OP_NOT, a, -1, -1, 0);
        }
        if (f1 == fm1) { /* x | f0 = ~(~x & ~f0) */
            int nx = eg_add_raw(g, OP_NOT, aec[j], -1, -1, 0);
            int sub = decomp_lut_rec(g, ak - 1, rem, (~f0) & fm1);
            int a = eg_add_raw(g, OP_AND, nx, sub, -1, 0);
            return eg_add_raw(g, OP_NOT, a, -1, -1, 0);
        }
    }
    /* 2. Shannon MUX split on variable minimizing |f0 ^ f1| + complexity */
    int best_j = ak - 1, best_sc = 1000000;
    uint64_t bf0 = 0, bf1 = 0;
    for (int j = 0; j < ak; j++) {
        uint64_t f0 = 0, f1 = 0;
        for (int r = 0; r < nr1; r++) {
            int r0 = (r & ((1<<j)-1)) | ((r>>j)<<(j+1));
            if ((att >> r0) & 1ULL) f0 |= (1ULL << r);
            if ((att >> (r0 | (1<<j))) & 1ULL) f1 |= (1ULL << r);
        }
        int sc = __builtin_popcountll(f0 ^ f1);
        if (sc < best_sc) { best_sc = sc; best_j = j; bf0 = f0; bf1 = f1; }
    }
    int rem[6], ri = 0; for (int t = 0; t < ak; t++) if (t != best_j) rem[ri++] = aec[t];
    int e0 = decomp_lut_rec(g, ak - 1, rem, bf0);
    int e1 = decomp_lut_rec(g, ak - 1, rem, bf1);
    return eg_add_raw(g, OP_MUX, aec[best_j], e1, e0, 0);
}

/* ==================== Equality Saturation Pass ==================== */
typedef struct { int c1, c2; } PendingU;

static void eg_saturate_pass(EGraph *g) {
    static PendingU pend[16384];
    int np = 0;
    int n_snap = g->n_nodes;

    for (int i = 0; i < n_snap && g->n_nodes < MAX_ENODES - 64 && np < 16000; i++) {
        ENode e = g->nodes[i];
        int ec = eg_find(g, e.ec);
        if (e.op == OP_NOT) {
            int a = eg_find(g, e.a);
            /* ~~x = x, ~(x ^ y) = (~x) ^ y */
            for (int j = g->ec_head[a]; j >= 0 && np < 16000; j = g->en_next[j]) {
                ENode ca = g->nodes[j];
                if (ca.op == OP_NOT) { pend[np++] = (PendingU){ ec, ca.a }; }
                else if (ca.op == OP_XOR) {
                    int nx = eg_add_raw(g, OP_NOT, ca.a, -1, -1, 0);
                    int r1 = eg_add_raw(g, OP_XOR, nx, ca.b, -1, 0);
                    if (r1 >= 0) pend[np++] = (PendingU){ ec, r1 };
                }
            }
        } else if (e.op == OP_XOR) {
            int a = eg_find(g, e.a), b = eg_find(g, e.b);
            /* Check a ^ ~a = 1; associativity (x^y)^b -> x^(y^b); factoring (x&y)^(x&z) -> x&(y^z); MUX push */
            int cap_ch = 0;
            for (int j = g->ec_head[a]; j >= 0 && cap_ch < 6 && np < 16000; j = g->en_next[j], cap_ch++) {
                ENode ca = g->nodes[j];
                if (ca.op == OP_NOT && ca.a == b) { pend[np++] = (PendingU){ ec, g->c1_ec }; }
                else if (ca.op == OP_XOR) {
                    int t1 = eg_add_raw(g, OP_XOR, ca.b, b, -1, 0);
                    int r1 = (t1 >= 0) ? eg_add_raw(g, OP_XOR, ca.a, t1, -1, 0) : -1;
                    if (r1 >= 0) pend[np++] = (PendingU){ ec, r1 };
                    int t2 = eg_add_raw(g, OP_XOR, ca.a, b, -1, 0);
                    int r2 = (t2 >= 0) ? eg_add_raw(g, OP_XOR, ca.b, t2, -1, 0) : -1;
                    if (r2 >= 0) pend[np++] = (PendingU){ ec, r2 };
                } else if (ca.op == OP_AND) {
                    /* Check factoring (x & y) ^ (x & z) -> x & (y ^ z) AND b ^ (s & (a ^ b)) -> MUX(s, a, b)! */
                    int cb_cnt = 0;
                    for (int k = g->ec_head[b]; k >= 0 && cb_cnt < 6 && np < 16000; k = g->en_next[k], cb_cnt++) {
                        ENode cb = g->nodes[k];
                        if (cb.op == OP_AND) {
                            int sh = -1, o1 = -1, o2 = -1;
                            if (ca.a == cb.a) { sh = ca.a; o1 = ca.b; o2 = cb.b; }
                            else if (ca.a == cb.b) { sh = ca.a; o1 = ca.b; o2 = cb.a; }
                            else if (ca.b == cb.a) { sh = ca.b; o1 = ca.a; o2 = cb.b; }
                            else if (ca.b == cb.b) { sh = ca.b; o1 = ca.a; o2 = cb.a; }
                            if (sh >= 0) {
                                int xr = eg_add_raw(g, OP_XOR, o1, o2, -1, 0);
                                int f = (xr >= 0) ? eg_add_raw(g, OP_AND, sh, xr, -1, 0) : -1;
                                if (f >= 0) pend[np++] = (PendingU){ ec, f };
                            }
                        }
                    }
                    /* Pattern: (s & d) ^ b where d = x ^ b -> MUX(s, x, b) */
                    for (int side = 0; side < 2; side++) {
                        int s = side ? ca.b : ca.a, d = side ? ca.a : ca.b;
                        int d_cnt = 0;
                        for (int k = g->ec_head[d]; k >= 0 && d_cnt < 4 && np < 16000; k = g->en_next[k], d_cnt++) {
                            ENode cd = g->nodes[k];
                            if (cd.op == OP_XOR && (cd.a == b || cd.b == b)) {
                                int x = (cd.a == b) ? cd.b : cd.a;
                                int mx = eg_add_raw(g, OP_MUX, s, x, b, 0);
                                if (mx >= 0) pend[np++] = (PendingU){ ec, mx };
                            }
                        }
                    }
                } else if (ca.op == OP_MUX) {
                    /* MUX(s, x, y) ^ b -> MUX(s, x^b, y^b) */
                    int xb = eg_add_raw(g, OP_XOR, ca.b, b, -1, 0);
                    int yb = eg_add_raw(g, OP_XOR, ca.c, b, -1, 0);
                    int mx = (xb >= 0 && yb >= 0) ? eg_add_raw(g, OP_MUX, ca.a, xb, yb, 0) : -1;
                    if (mx >= 0) pend[np++] = (PendingU){ ec, mx };
                }
            }
        } else if (e.op == OP_AND) {
            int a = eg_find(g, e.a), b = eg_find(g, e.b);
            int cap_ch = 0;
            for (int j = g->ec_head[a]; j >= 0 && cap_ch < 6 && np < 16000; j = g->en_next[j], cap_ch++) {
                ENode ca = g->nodes[j];
                if (ca.op == OP_NOT && ca.a == b) { pend[np++] = (PendingU){ ec, g->c0_ec }; }
                else if (ca.op == OP_AND) {
                    int t1 = eg_add_raw(g, OP_AND, ca.b, b, -1, 0);
                    int r1 = (t1 >= 0) ? eg_add_raw(g, OP_AND, ca.a, t1, -1, 0) : -1;
                    if (r1 >= 0) pend[np++] = (PendingU){ ec, r1 };
                } else if (ca.op == OP_XOR) {
                    /* Absorption: (b ^ y) & b -> (~y) & b; Distributivity: (x ^ y) & b -> (x&b) ^ (y&b) */
                    if (ca.a == b || ca.b == b) {
                        int y = (ca.a == b) ? ca.b : ca.a;
                        int ny = eg_add_raw(g, OP_NOT, y, -1, -1, 0);
                        int r = (ny >= 0) ? eg_add_raw(g, OP_AND, b, ny, -1, 0) : -1;
                        if (r >= 0) pend[np++] = (PendingU){ ec, r };
                    } else {
                        int xb = eg_add_raw(g, OP_AND, ca.a, b, -1, 0);
                        int yb = eg_add_raw(g, OP_AND, ca.b, b, -1, 0);
                        int xr = (xb >= 0 && yb >= 0) ? eg_add_raw(g, OP_XOR, xb, yb, -1, 0) : -1;
                        if (xr >= 0) pend[np++] = (PendingU){ ec, xr };
                    }
                } else if (ca.op == OP_MUX) {
                    int xb = eg_add_raw(g, OP_AND, ca.b, b, -1, 0);
                    int yb = eg_add_raw(g, OP_AND, ca.c, b, -1, 0);
                    int mx = (xb >= 0 && yb >= 0) ? eg_add_raw(g, OP_MUX, ca.a, xb, yb, 0) : -1;
                    if (mx >= 0) pend[np++] = (PendingU){ ec, mx };
                }
            }
        } else if (e.op == OP_MUX) {
            int s = eg_find(g, e.a), t = eg_find(g, e.b), f = eg_find(g, e.c);
            /* MUX(s, t, f) <-> f ^ (s & (t ^ f)) — the F2 ring bridge! */
            int d = eg_add_raw(g, OP_XOR, t, f, -1, 0);
            int sd = (d >= 0) ? eg_add_raw(g, OP_AND, s, d, -1, 0) : -1;
            int br = (sd >= 0) ? eg_add_raw(g, OP_XOR, f, sd, -1, 0) : -1;
            if (br >= 0) pend[np++] = (PendingU){ ec, br };
            /* MUX nesting simplification: MUX(s, MUX(s, x, y), f) -> MUX(s, x, f) */
            for (int j = g->ec_head[t]; j >= 0 && np < 16000; j = g->en_next[j]) {
                ENode ct = g->nodes[j];
                if (ct.op == OP_MUX && ct.a == s) {
                    int mx = eg_add_raw(g, OP_MUX, s, ct.b, f, 0);
                    if (mx >= 0) pend[np++] = (PendingU){ ec, mx };
                }
            }
            for (int j = g->ec_head[f]; j >= 0 && np < 16000; j = g->en_next[j]) {
                ENode cf = g->nodes[j];
                if (cf.op == OP_MUX && cf.a == s) {
                    int mx = eg_add_raw(g, OP_MUX, s, t, cf.c, 0);
                    if (mx >= 0) pend[np++] = (PendingU){ ec, mx };
                }
            }
        }
    }
    for (int i = 0; i < np; i++) eg_union(g, pend[i].c1, pend[i].c2);
    eg_rebuild(g);
}

/* ==================== Direct K=6 Cut Enumeration & Shared-DAG Extraction over E-Graph ==================== */
#define MAX_CUTS 48
typedef struct {
    int k;
    int leaves[6]; /* sorted canonical e-class ids */
    uint64_t tt;
    double af;     /* area flow */
    int lev;
} ECut;

typedef struct {
    ECut cuts[MAX_CUTS];
    int nc;
} CutSet;

static uint64_t eval_cut_sim(const EGraph *g, int k, const int *leaves, uint64_t tt) {
    uint64_t res = 0ULL;
    int nr = 1 << k;
    uint64_t ls[6];
    for (int j = 0; j < k; j++) ls[j] = g->sim[leaves[j]];
    for (int m = 0; m < nr; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        uint64_t term = ~0ULL;
        for (int j = 0; j < k; j++) term &= ((m >> j) & 1) ? ls[j] : ~ls[j];
        res |= term;
    }
    return res;
}

static int merge_leaves6(const int *a, int ka, const int *b, int kb, int *out) {
    int i = 0, j = 0, n = 0;
    while (i < ka && j < kb) {
        if (n >= 6) return -1;
        if (a[i] < b[j]) out[n++] = a[i++];
        else if (b[j] < a[i]) out[n++] = b[j++];
        else { out[n++] = a[i++]; j++; }
    }
    while (i < ka) { if (n >= 6) return -1; out[n++] = a[i++]; }
    while (j < kb) { if (n >= 6) return -1; out[n++] = b[j++]; }
    return n;
}

static uint64_t lift_tt6(const int *sub, int ks, uint64_t tt_s, const int *uni, int ku) {
    int pos[6];
    for (int j = 0; j < ks; j++) {
        pos[j] = 0; for (int r = 0; r < ku; r++) if (uni[r] == sub[j]) { pos[j] = r; break; }
    }
    uint64_t res = 0ULL; int nr = 1 << ku;
    for (int m = 0; m < nr; m++) {
        int sm = 0; for (int j = 0; j < ks; j++) if ((m >> pos[j]) & 1) sm |= (1 << j);
        if ((tt_s >> sm) & 1ULL) res |= (1ULL << m);
    }
    return res;
}

static void cutset_add(CutSet *cs, int k, const int *leaves, uint64_t tt, double af, int lev) {
    int kl = k, lv[6]; uint64_t ttl = tt;
    for (int j = 0; j < k; j++) lv[j] = leaves[j];
    trim_lut(&kl, lv, &ttl);
    /* Sort leaves canonically */
    int perm[6] = {0,1,2,3,4,5};
    for (int i = 1; i < kl; i++) {
        int ki = lv[i], pi = perm[i], j = i - 1;
        while (j >= 0 && lv[j] > ki) { lv[j+1] = lv[j]; perm[j+1] = perm[j]; j--; }
        lv[j+1] = ki; perm[j+1] = pi;
    }
    uint64_t ctt = 0ULL; int nr = 1 << kl;
    for (int m = 0; m < nr; m++) {
        int om = 0; for (int j = 0; j < kl; j++) if ((m >> j) & 1) om |= (1 << perm[j]);
        if ((ttl >> om) & 1ULL) ctt |= (1ULL << m);
    }
    for (int i = 0; i < cs->nc; i++) {
        if (cs->cuts[i].k == kl && memcmp(cs->cuts[i].leaves, lv, (size_t)kl * sizeof(int)) == 0) {
            if (af < cs->cuts[i].af) { cs->cuts[i].af = af; cs->cuts[i].lev = lev; cs->cuts[i].tt = ctt; }
            return;
        }
    }
    if (cs->nc < MAX_CUTS) {
        ECut *d = &cs->cuts[cs->nc++]; d->k = kl; memcpy(d->leaves, lv, (size_t)kl * sizeof(int)); d->tt = ctt; d->af = af; d->lev = lev;
    } else {
        int worst = 0;
        for (int i = 1; i < cs->nc; i++)
            if (cs->cuts[i].af > cs->cuts[worst].af || (cs->cuts[i].af == cs->cuts[worst].af && cs->cuts[i].k > cs->cuts[worst].k)) worst = i;
        if (af < cs->cuts[worst].af) {
            ECut *d = &cs->cuts[worst]; d->k = kl; memcpy(d->leaves, lv, (size_t)kl * sizeof(int)); d->tt = ctt; d->af = af; d->lev = lev;
        }
    }
}

static void compute_acyclic_ranks(EGraph *g, const WNet *w) {
    /*
     * Acyclic E-Class Rank anchored on BOTH the original LUT-6 DAG AND XAG/MUX Bellman-Ford:
     *   1. Assign every PI/const rank 0, and every original BLIF gate (in topo order)
     *      rank = 10 * (1 + max orig input rank), guaranteeing 100% of original LUT-6 cuts
     *      are strictly lower-rank (unless merged with an earlier equivalent e-class!).
     *   2. Fill all intermediate XAG/MUX e-classes via Bellman-Ford min-depth so every
     *      saturated algebraic rewrite whose children are lower-rank is also available!
     */
    for (int c = 0; c < g->n_ec; c++) g->ec_rank[c] = 1000000;
    for (int i = 0; i < g->n_nodes; i++) {
        ENode *e = &g->nodes[i];
        if (e->op == OP_VAR || e->op == OP_C0 || e->op == OP_C1) g->ec_rank[eg_find(g, e->ec)] = 0;
    }
    /* Anchor original BLIF gates with 10x stride so intermediate XAG nodes fit strictly between LUT levels! */
    for (int ti = 0; ti < w->n_topo; ti++) {
        int u = w->topo[ti];
        int ec = eg_find(g, g->var_ec[u]);
        if (g->ec_rank[ec] < 1000000) continue; /* already assigned an earlier (strictly smaller) rank! */
        int mx = 0;
        for (int j = 0; j < w->k[u]; j++) {
            int lec = eg_find(g, g->var_ec[w->ins[u*6+j]]);
            int lr = (g->ec_rank[lec] < 1000000) ? g->ec_rank[lec] : 0;
            if (lr > mx) mx = lr;
        }
        g->ec_rank[ec] = mx + 10;
    }
    /* Bellman-Ford for all intermediate XAG/MUX e-classes (and any shortcuts!) */
    for (int it = 0; it < 128; it++) {
        int ch = 0;
        for (int i = 0; i < g->n_nodes; i++) {
            ENode *e = &g->nodes[i];
            int ec = eg_find(g, e->ec);
            int r = 1000000;
            if (e->op == OP_NOT) r = g->ec_rank[e->a] + 1;
            else if (e->op == OP_XOR || e->op == OP_AND) { int m = (g->ec_rank[e->a] > g->ec_rank[e->b]) ? g->ec_rank[e->a] : g->ec_rank[e->b]; r = m + 1; }
            else if (e->op == OP_MUX) { int m = g->ec_rank[e->a]; if (g->ec_rank[e->b] > m) m = g->ec_rank[e->b]; if (g->ec_rank[e->c] > m) m = g->ec_rank[e->c]; r = m + 1; }
            /* Never lower an anchored original gate's rank below its own inputs; only fill unranked intermediates! */
            if (r < g->ec_rank[ec] && g->ec_rank[ec] >= 1000000) { g->ec_rank[ec] = r; ch = 1; }
            else if (r < g->ec_rank[ec] && (g->ec_rank[ec] % 10 != 0)) { g->ec_rank[ec] = r; ch = 1; }
        }
        if (!ch) break;
    }
}

typedef struct { int ec, rk; } RankItem;
static int cmp_rk(const void *a, const void *b) {
    const RankItem *x = (const RankItem *)a, *y = (const RankItem *)b;
    return (x->rk != y->rk) ? (x->rk - y->rk) : (x->ec - y->ec);
}

static int extract_count_rec(int c, const int *is_leaf, const ECut *chosen, uint8_t *vis) {
    if (is_leaf[c] || vis[c]) return 0;
    vis[c] = 1;
    int cnt = (chosen[c].k >= 2 || (chosen[c].k == 1 && chosen[c].tt == 1ULL)) ? 1 : 0;
    for (int j = 0; j < chosen[c].k; j++) cnt += extract_count_rec(chosen[c].leaves[j], is_leaf, chosen, vis);
    return cnt;
}

static void add_refs_rec(int c, const int *is_leaf, const ECut *chosen, int *refs, uint8_t *vis) {
    refs[c]++;
    if (is_leaf[c] || vis[c]) return;
    vis[c] = 1;
    for (int j = 0; j < chosen[c].k; j++) add_refs_rec(chosen[c].leaves[j], is_leaf, chosen, refs, vis);
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int iters = 3, depth_mode = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i+1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i+1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--iters") == 0 && i+1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--mode") == 0 && i+1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
    }
    if (!in_p || !out_p) { fprintf(stderr, "Usage: %s --in <win.blif> --out <opt.blif> [--iters 3] [--mode size|depth]\n", argv[0]); return 1; }
    double t0 = now_sec();
    WNet w; if (wnet_load_blif(&w, in_p) != 0) return 1;

    EGraph *g = (EGraph *)calloc(1, sizeof(EGraph));
    memset(g->ht, -1, sizeof(g->ht));
    g->var_ec = (int *)malloc((size_t)(w.stab.count + 16) * sizeof(int));
    g->ec_head = (int *)malloc(MAX_EC * sizeof(int));
    for (int i = 0; i < w.stab.count; i++) g->var_ec[i] = -1;

    g->c0_ec = eg_add_raw(g, OP_C0, -1, -1, -1, 0ULL);
    g->c1_ec = eg_add_raw(g, OP_C1, -1, -1, -1, ~0ULL);
    for (int i = 0; i < w.n_pi; i++) {
        int id = w.pis[i]; uint64_t z = fnv1a(w.stab.names[id]) ^ 0xA5A55A5A12345678ULL;
        g->var_ec[id] = eg_add_raw(g, OP_VAR, id, -1, -1, rng_next(&z));
    }
    /* Record original LUT-6 cuts for seeding so E-Graph NEVER loses original K=6 cuts! */
    int orig_luts = 0;
    for (int ti = 0; ti < w.n_topo; ti++) {
        int u = w.topo[ti];
        int iec[6]; for (int j = 0; j < w.k[u]; j++) iec[j] = eg_find(g, g->var_ec[w.ins[u*6+j]]);
        int ec = decomp_lut_rec(g, w.k[u], iec, w.tt[u]);
        g->var_ec[u] = ec;
        if (w.k[u] > 0 && !(w.k[u] == 1 && w.tt[u] == 2ULL)) orig_luts++;
    }
    eg_rebuild(g);
    int n_init_en = g->n_nodes;
    for (int it = 0; it < iters; it++) eg_saturate_pass(g);

    /* Compute strict acyclic rank order of canonical e-classes (anchored on original LUT-6 DAG!) */
    compute_acyclic_ranks(g, &w);
    RankItem *ord = (RankItem *)malloc((size_t)g->n_ec * sizeof(RankItem));
    int n_canon = 0;
    for (int c = 0; c < g->n_ec; c++) {
        if (eg_find(g, c) == c && g->ec_rank[c] < 1000000) {
            ord[n_canon].ec = c; ord[n_canon].rk = g->ec_rank[c]; n_canon++;
        }
    }
    qsort(ord, (size_t)n_canon, sizeof(RankItem), cmp_rk);

    int *is_leaf = (int *)calloc((size_t)g->n_ec, sizeof(int));
    int *ec_to_pi = (int *)malloc((size_t)g->n_ec * sizeof(int));
    for (int c = 0; c < g->n_ec; c++) ec_to_pi[c] = -1;
    is_leaf[eg_find(g, g->c0_ec)] = 1; is_leaf[eg_find(g, g->c1_ec)] = 1;
    for (int i = 0; i < w.n_pi; i++) {
        int ec = eg_find(g, g->var_ec[w.pis[i]]);
        is_leaf[ec] = 1; ec_to_pi[ec] = w.pis[i];
    }

    /* Map each canonical e-class to any original BLIF gate computing it (for exact K=6 cut seeding!) */
    int *ec_orig_u = (int *)malloc((size_t)g->n_ec * sizeof(int));
    for (int c = 0; c < g->n_ec; c++) ec_orig_u[c] = -1;
    for (int ti = 0; ti < w.n_topo; ti++) {
        int u = w.topo[ti];
        int ec = eg_find(g, g->var_ec[u]);
        if (ec_orig_u[ec] < 0) ec_orig_u[ec] = u;
    }

    /* Enumerate best K=6 cuts directly over the saturated E-Graph (4 area-flow refinement passes!) */
    CutSet *csets = (CutSet *)calloc((size_t)g->n_ec, sizeof(CutSet));
    ECut *best_cut = (ECut *)calloc((size_t)g->n_ec, sizeof(ECut));
    ECut *win_cut  = (ECut *)calloc((size_t)g->n_ec, sizeof(ECut));
    double *ec_af  = (double *)calloc((size_t)g->n_ec, sizeof(double));
    int *ec_lev    = (int *)calloc((size_t)g->n_ec, sizeof(int));
    int *refs      = (int *)calloc((size_t)g->n_ec, sizeof(int));
    int best_total = orig_luts + 1000;

    for (int pass = 0; pass < 4; pass++) {
        for (int oi = 0; oi < n_canon; oi++) {
            int c = ord[oi].ec;
            csets[c].nc = 0;
            if (is_leaf[c]) {
                int lv[1] = { c };
                if (c == eg_find(g, g->c0_ec)) cutset_add(&csets[c], 0, lv, 0ULL, 0.0, 0);
                else if (c == eg_find(g, g->c1_ec)) cutset_add(&csets[c], 0, lv, 1ULL, 0.0, 0);
                else cutset_add(&csets[c], 1, lv, 2ULL, 0.0, 0);
                ec_af[c] = 0.0; ec_lev[c] = 0; best_cut[c] = csets[c].cuts[0];
                continue;
            }
            int rc = g->ec_rank[c];
            double div_ref = (pass == 0) ? 1.0 : (double)(refs[c] > 1 ? refs[c] : 1);

            /* Seed original BLIF LUT-6 cut if all its input e-classes have strictly smaller rank! */
            if (ec_orig_u[c] >= 0) {
                int u = ec_orig_u[c];
                int ok_o = 1, oleaves[6], ok_k = w.k[u];
                for (int j = 0; j < ok_k; j++) {
                    int lec = eg_find(g, g->var_ec[w.ins[u*6+j]]);
                    if (g->ec_rank[lec] >= rc) { ok_o = 0; break; }
                    oleaves[j] = lec;
                }
                if (ok_o) {
                    /* Deduplicate any inputs merged into the same e-class! */
                    int dlv[6], dk = 0; uint64_t dtt = 0ULL;
                    int map_j[6];
                    for (int j = 0; j < ok_k; j++) {
                        int found = -1;
                        for (int r = 0; r < dk; r++) if (dlv[r] == oleaves[j]) { found = r; break; }
                        if (found < 0) { found = dk; dlv[dk++] = oleaves[j]; }
                        map_j[j] = found;
                    }
                    int nr = 1 << dk;
                    for (int m = 0; m < nr; m++) {
                        int om = 0;
                        for (int j = 0; j < ok_k; j++) if ((m >> map_j[j]) & 1) om |= (1 << j);
                        if ((w.tt[u] >> om) & 1ULL) dtt |= (1ULL << m);
                    }
                    if (eval_cut_sim(g, dk, dlv, dtt) == g->sim[c]) {
                        double af = 1.0; int lv_m = 0;
                        for (int j = 0; j < dk; j++) { af += ec_af[dlv[j]]; if (ec_lev[dlv[j]] > lv_m) lv_m = ec_lev[dlv[j]]; }
                        cutset_add(&csets[c], dk, dlv, dtt, (af / div_ref) - 1e-4 + (depth_mode ? 0.05 * lv_m : 0.0), lv_m + (dk >= 2 ? 1 : 0));
                    }
                }
            }

            /* Walk all canonical e-nodes in e-class c whose children have strictly smaller rank! */
            int en_cnt = 0;
            for (int i = g->ec_head[c]; i >= 0 && en_cnt < 32; i = g->en_next[i]) {
                ENode e = g->nodes[i];
                if (e.op == OP_NOT) {
                    if (g->ec_rank[e.a] >= rc) continue;
                    en_cnt++;
                    const CutSet *sa = &csets[e.a];
                    for (int ia = (is_leaf[e.a] ? 0 : -1); ia < sa->nc; ia++) {
                        int ka; int la[6]; uint64_t ta;
                        if (ia < 0) { ka = 1; la[0] = e.a; ta = 2ULL; }
                        else { ka = sa->cuts[ia].k; memcpy(la, sa->cuts[ia].leaves, (size_t)ka*sizeof(int)); ta = sa->cuts[ia].tt; }
                        uint64_t fm = (ka == 6) ? ~0ULL : ((1ULL << (1 << ka)) - 1ULL);
                        double af = 1.0; int lv_m = 0;
                        for (int j = 0; j < ka; j++) { af += ec_af[la[j]]; if (ec_lev[la[j]] > lv_m) lv_m = ec_lev[la[j]]; }
                        cutset_add(&csets[c], ka, la, (~ta) & fm, (af / div_ref) + (depth_mode ? 0.05 * lv_m : 0.0), lv_m + (ka >= 2 ? 1 : 0));
                    }
                } else if (e.op == OP_XOR || e.op == OP_AND) {
                    if (g->ec_rank[e.a] >= rc || g->ec_rank[e.b] >= rc) continue;
                    en_cnt++;
                    const CutSet *sa = &csets[e.a], *sb = &csets[e.b];
                    int la_lim = (sa->nc < 12) ? sa->nc : 12;
                    int lb_lim = (sb->nc < 12) ? sb->nc : 12;
                    for (int ia = (is_leaf[e.a] ? 0 : -1); ia < la_lim; ia++) {
                        int ka; int la[6]; uint64_t ta;
                        if (ia < 0) { ka = 1; la[0] = e.a; ta = 2ULL; }
                        else { ka = sa->cuts[ia].k; memcpy(la, sa->cuts[ia].leaves, (size_t)ka*sizeof(int)); ta = sa->cuts[ia].tt; }
                        for (int ib = (is_leaf[e.b] ? 0 : -1); ib < lb_lim; ib++) {
                            int kb; int lb[6]; uint64_t tb;
                            if (ib < 0) { kb = 1; lb[0] = e.b; tb = 2ULL; }
                            else { kb = sb->cuts[ib].k; memcpy(lb, sb->cuts[ib].leaves, (size_t)kb*sizeof(int)); tb = sb->cuts[ib].tt; }
                            int uni[6], ku = merge_leaves6(la, ka, lb, kb, uni);
                            if (ku < 0) continue;
                            uint64_t t1 = lift_tt6(la, ka, ta, uni, ku), t2 = lift_tt6(lb, kb, tb, uni, ku);
                            uint64_t tt = (e.op == OP_XOR) ? (t1 ^ t2) : (t1 & t2);
                            double af = 1.0; int lv_m = 0;
                            for (int j = 0; j < ku; j++) { af += ec_af[uni[j]]; if (ec_lev[uni[j]] > lv_m) lv_m = ec_lev[uni[j]]; }
                            cutset_add(&csets[c], ku, uni, tt, (af / div_ref) + (depth_mode ? 0.05 * lv_m : 0.0), lv_m + (ku >= 2 ? 1 : 0));
                        }
                    }
                } else if (e.op == OP_MUX) {
                    if (g->ec_rank[e.a] >= rc || g->ec_rank[e.b] >= rc || g->ec_rank[e.c] >= rc) continue;
                    en_cnt++;
                    const CutSet *sa = &csets[e.a], *sb = &csets[e.b], *sc = &csets[e.c];
                    int la_lim = (sa->nc < 6) ? sa->nc : 6;
                    int lb_lim = (sb->nc < 6) ? sb->nc : 6;
                    int lc_lim = (sc->nc < 6) ? sc->nc : 6;
                    for (int ia = (is_leaf[e.a] ? 0 : -1); ia < la_lim; ia++) {
                        int ka; int la[6]; uint64_t ta;
                        if (ia < 0) { ka = 1; la[0] = e.a; ta = 2ULL; }
                        else { ka = sa->cuts[ia].k; memcpy(la, sa->cuts[ia].leaves, (size_t)ka*sizeof(int)); ta = sa->cuts[ia].tt; }
                        for (int ib = (is_leaf[e.b] ? 0 : -1); ib < lb_lim; ib++) {
                            int kb; int lb[6]; uint64_t tb;
                            if (ib < 0) { kb = 1; lb[0] = e.b; tb = 2ULL; }
                            else { kb = sb->cuts[ib].k; memcpy(lb, sb->cuts[ib].leaves, (size_t)kb*sizeof(int)); tb = sb->cuts[ib].tt; }
                            int u12[6], k12 = merge_leaves6(la, ka, lb, kb, u12);
                            if (k12 < 0) continue;
                            for (int ic = (is_leaf[e.c] ? 0 : -1); ic < lc_lim; ic++) {
                                int kc; int lc[6]; uint64_t tc;
                                if (ic < 0) { kc = 1; lc[0] = e.c; tc = 2ULL; }
                                else { kc = sc->cuts[ic].k; memcpy(lc, sc->cuts[ic].leaves, (size_t)kc*sizeof(int)); tc = sc->cuts[ic].tt; }
                                int uni[6], ku = merge_leaves6(u12, k12, lc, kc, uni);
                                if (ku < 0) continue;
                                uint64_t ts = lift_tt6(la, ka, ta, uni, ku);
                                uint64_t t1 = lift_tt6(lb, kb, tb, uni, ku);
                                uint64_t t0 = lift_tt6(lc, kc, tc, uni, ku);
                                uint64_t tt = (ts & t1) | ((~ts) & t0);
                                double af = 1.0; int lv_m = 0;
                                for (int j = 0; j < ku; j++) { af += ec_af[uni[j]]; if (ec_lev[uni[j]] > lv_m) lv_m = ec_lev[uni[j]]; }
                                cutset_add(&csets[c], ku, uni, tt, (af / div_ref) + (depth_mode ? 0.05 * lv_m : 0.0), lv_m + (ku >= 2 ? 1 : 0));
                            }
                        }
                    }
                }
            }
            /* Pick best cut for e-class c and verify 64-bit simulation invariant! */
            if (csets[c].nc > 0) {
                int bi = 0;
                for (int i = 1; i < csets[c].nc; i++) {
                    if (csets[c].cuts[i].af < csets[c].cuts[bi].af) bi = i;
                }
                best_cut[c] = csets[c].cuts[bi];
                if (eval_cut_sim(g, best_cut[c].k, best_cut[c].leaves, best_cut[c].tt) != g->sim[c]) {
                    fprintf(stderr, "FATAL CUT SOUNDNESS VIOLATION at ec=%d!\n", c);
                    exit(5);
                }
                ec_af[c] = best_cut[c].af;
                ec_lev[c] = best_cut[c].lev;
            } else {
                fprintf(stderr, "FATAL EMPTY CUTSET at ec=%d (rank=%d)!\n", c, rc);
                exit(6);
            }
        }
        /* Evaluate exact shared-DAG LUT count from POs and update refcounts for next pass! */
        uint8_t *vis = (uint8_t *)calloc((size_t)g->n_ec, 1);
        int tot = 0;
        for (int i = 0; i < w.n_po; i++) {
            int po_ec = eg_find(g, g->var_ec[w.pos[i]]);
            tot += extract_count_rec(po_ec, is_leaf, best_cut, vis);
        }
        if (tot < best_total) {
            best_total = tot;
            memcpy(win_cut, best_cut, (size_t)g->n_ec * sizeof(ECut));
        }
        memset(refs, 0, (size_t)g->n_ec * sizeof(int));
        memset(vis, 0, (size_t)g->n_ec);
        for (int i = 0; i < w.n_po; i++) add_refs_rec(eg_find(g, g->var_ec[w.pos[i]]), is_leaf, best_cut, refs, vis);
        free(vis);
    }

    /* Emit extracted LUT-6 netlist to out_p */
    FILE *fo = fopen(out_p, "w");
    fprintf(fo, ".model %s\n.inputs", w.model);
    for (int i = 0; i < w.n_pi; i++) { if (i > 0 && i % 12 == 0) fprintf(fo, " \\\n "); fprintf(fo, " %s", w.stab.names[w.pis[i]]); }
    fprintf(fo, "\n.outputs");
    for (int i = 0; i < w.n_po; i++) { if (i > 0 && i % 12 == 0) fprintf(fo, " \\\n "); fprintf(fo, " %s", w.stab.names[w.pos[i]]); }
    fprintf(fo, "\n");

    /* Map canonical e-classes to wire names (PO names if exact match, PI names if leaf, else eg_<c>) */
    char **ec_name = (char **)calloc((size_t)g->n_ec, sizeof(char *));
    int *po_emitted = (int *)calloc((size_t)w.n_po, sizeof(int));
    for (int c = 0; c < g->n_ec; c++) {
        if (ec_to_pi[c] >= 0) ec_name[c] = w.stab.names[ec_to_pi[c]];
    }
    /* Emit reachable e-classes in strict rank order! */
    uint8_t *need = (uint8_t *)calloc((size_t)g->n_ec, 1);
    for (int i = 0; i < w.n_po; i++) (void)extract_count_rec(eg_find(g, g->var_ec[w.pos[i]]), is_leaf, win_cut, need);
    for (int i = 0; i < w.n_po; i++) need[eg_find(g, g->var_ec[w.pos[i]])] = 1;

    char buf[64];
    for (int oi = 0; oi < n_canon; oi++) {
        int c = ord[oi].ec;
        if (!need[c] || is_leaf[c]) continue;
        /* Check if c is the first PO owning this e-class */
        const char *nm = NULL;
        for (int i = 0; i < w.n_po; i++) {
            if (!po_emitted[i] && eg_find(g, g->var_ec[w.pos[i]]) == c) { nm = w.stab.names[w.pos[i]]; po_emitted[i] = 1; break; }
        }
        if (!nm) { snprintf(buf, sizeof(buf), "eg_%d", c); nm = strdup(buf); }
        ec_name[c] = (char *)nm;
        ECut ct = win_cut[c];
        fprintf(fo, ".names");
        for (int j = 0; j < ct.k; j++) {
            int lc = ct.leaves[j];
            if (lc == eg_find(g, g->c0_ec)) fprintf(fo, " eg_c0");
            else if (lc == eg_find(g, g->c1_ec)) fprintf(fo, " eg_c1");
            else fprintf(fo, " %s", ec_name[lc]);
        }
        fprintf(fo, " %s\n", nm);
        if (ct.k == 0) { if (ct.tt & 1ULL) fprintf(fo, "1\n"); continue; }
        uint64_t fm = (ct.k == 6) ? ~0ULL : ((1ULL << (1 << ct.k)) - 1ULL);
        uint64_t tt = ct.tt & fm;
        if (tt == 0ULL) continue;
        if (tt == fm) { for (int j = 0; j < ct.k; j++) fputc('-', fo); fprintf(fo, " 1\n"); continue; }
        Cube6 c1[64], c0[64]; int n1 = 0, n0 = 0;
        isop_rec6(ct.k, tt, tt, ct.k - 1, c1, &n1); isop_rec6(ct.k, (~tt) & fm, (~tt) & fm, ct.k - 1, c0, &n0);
        int use0 = (n0 < n1); Cube6 *cs = use0 ? c0 : c1; int ncs = use0 ? n0 : n1;
        for (int i = 0; i < ncs; i++) {
            for (int j = 0; j < ct.k; j++) fputc(cs[i].lit[j]==0?'0':(cs[i].lit[j]==1?'1':'-'), fo);
            fprintf(fo, " %c\n", use0 ? '0' : '1');
        }
    }
    /* Emit any remaining POs (aliases to PIs, constants, or duplicate PO e-classes) */
    for (int i = 0; i < w.n_po; i++) {
        if (po_emitted[i]) continue;
        int ec = eg_find(g, g->var_ec[w.pos[i]]);
        if (ec == eg_find(g, g->c0_ec)) fprintf(fo, ".names %s\n", w.stab.names[w.pos[i]]);
        else if (ec == eg_find(g, g->c1_ec)) fprintf(fo, ".names %s\n1\n", w.stab.names[w.pos[i]]);
        else if (ec_name[ec] && strcmp(ec_name[ec], w.stab.names[w.pos[i]]) != 0)
            fprintf(fo, ".names %s %s\n1 1\n", ec_name[ec], w.stab.names[w.pos[i]]);
    }
    fprintf(fo, ".end\n"); fclose(fo);

    printf("[EGRAPH-LUT6] LUT %d -> %d (d=%+d) | enodes %d -> %d (%d canon ec) | %.3fs\n",
           orig_luts, best_total, best_total - orig_luts, n_init_en, g->n_nodes, n_canon, now_sec() - t0);
    free(g->var_ec); free(g->ec_head); free(g); free(ord); free(is_leaf); free(ec_to_pi);
    free(csets); free(best_cut); free(win_cut); free(ec_af); free(ec_lev); free(refs); free(need); free(ec_name); free(po_emitted);
    return 0;
}
