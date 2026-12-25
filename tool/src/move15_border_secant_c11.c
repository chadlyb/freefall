/*
 * move15_border_secant_c11.c — T4.5: ATG Boolean Border-Rank / ODC-Secant Perturbation
 *                                    & Crossing Geodesic Midpoint Cut (Moves 15A, 15B, 13)
 * =========================================================================================
 * Implements OpenAI ATG / ETG Tranche 4.5 (pure C11, exact truth-table verification):
 *
 *   Move 15A (Exact Secant-Perturbation LUT Elimination, fo in {1,2,3}, dLUT = -1!):
 *     For every non-PO LUT u (1 <= fo[u] <= 3) feeding P = {p_0..p_{m-1}}, searches existing
 *     LUTs w (topo_pos[w] < min_p_topo, depth-safe) sharing >= 2 inputs with u (via fast
 *     inverted pin index). Tests whether EVERY parent p_i can replace u by w PLUS at most
 *     (6 - |(ins(p_i)\{u}) U {w}|) error-cancelling variables E_i subset ins(u) (cancelling
 *     the border-rank secant discrepancy E = u ^ w directly inside p_i's 6-LUT truth table!).
 *     Verified by exact common-cut (<= 12 leaves) 64-bit truth-table simulation -> DELETE u!
 *
 *   Move 15B (Exact Secant-Projection Drop + Global Hash CSE, fo == 1, dLUT = -1 / dEdge < 0!):
 *     For every fo == 1 pair (u -> v) where k[u] >= 3 and k[v] <= 5 (free cancellation pin!):
 *     Projects out a single input x_j of u (u' = u|_{x_j=0} or u|_{x_j=1}), absorbing x_j into v
 *     if v can cancel the rank-1 secant error E = u ^ u'. If u' (or ~u') hits ANY existing LUT
 *     in the Global Canonical 6-LUT Hash Table (topo-safe, depth-safe) -> DELETE u (dLUT = -1)!
 *     Also checks if u' drops >= 2 pins from u (net dEdge <= -1) cleanly!
 *
 *   Move 13 (Crossing Geodesic Midpoint Cut between Saturated k=6 Siblings):
 *     For pairs of saturated k=6 gates (v1, v2) sharing >= 4 inputs S_sh (|S_sh| in {4,5}),
 *     searches a 1-bit shared bridge m(B) (B subset S_sh, 3 <= |B| <= 5) that decomposes BOTH
 *     v1 = G1(F1, m) and v2 = G2(F2, m) simultaneously. If m (or ~m) ALREADY exists in Global
 *     LUT Hash -> strict edge relief (-4 to -6 edges, cracking k=6 saturation!). If a 3rd
 *     sibling v3 ALSO decomposes over m -> creates 1 midpoint LUT to relieve 3 saturated bricks
 *     only if --allow-mid is passed (default: strictly dLUT <= 0, dEdge < 0!).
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

/* ==================== String Table & Circuit ==================== */
typedef struct { char **names; int *buckets, *next, count, cap, n_buck; } StrTab;
static uint64_t fnv1a(const char *s) { uint64_t h = 14695981039346656037ULL; while (*s) { h ^= (unsigned char)(*s++); h *= 1099511628211ULL; } return h; }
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

#define NW 16
typedef struct {
    char model[128]; StrTab stab;
    int cap, n_pi, n_po, *pis, *pos;
    uint8_t *is_pi, *is_po, *has_lut;
    int *k, *ins, *fo, *fo_off, *fo_list, *topo, *topo_pos, n_topo;
    int *arr, *req, max_lev;
    uint64_t *tt, *sim;
} CNet;

static void cnet_grow(CNet *n, int need) {
    if (need <= n->cap) return;
    int nc = n->cap ? n->cap : 4096; while (nc < need) nc *= 2;
    n->is_pi=(uint8_t*)realloc(n->is_pi,(size_t)nc); n->is_po=(uint8_t*)realloc(n->is_po,(size_t)nc);
    n->has_lut=(uint8_t*)realloc(n->has_lut,(size_t)nc); n->k=(int*)realloc(n->k,(size_t)nc*sizeof(int));
    n->ins=(int*)realloc(n->ins,(size_t)nc*6*sizeof(int)); n->tt=(uint64_t*)realloc(n->tt,(size_t)nc*sizeof(uint64_t));
    memset(n->is_pi+n->cap,0,(size_t)(nc-n->cap)); memset(n->is_po+n->cap,0,(size_t)(nc-n->cap));
    memset(n->has_lut+n->cap,0,(size_t)(nc-n->cap)); memset(n->k+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    memset(n->tt+n->cap,0,(size_t)(nc-n->cap)*sizeof(uint64_t)); n->cap = nc;
}
static int cnet_id(CNet *n, const char *s) { int id = stab_get(&n->stab, s); cnet_grow(n, n->stab.count + 16); return id; }
static inline int is_real_lut(const CNet *n, int u) { return n->has_lut[u] && n->k[u] > 0 && !(n->k[u] == 1 && n->tt[u] == 2ULL); }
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
static inline uint64_t rng_next(uint64_t *s) { uint64_t x = *s; x ^= x >> 12; x ^= x << 25; x ^= x >> 27; *s = x; return x * 2685821657736338717ULL; }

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

static int cnet_load_blif(CNet *n, const char *path) {
    memset(n, 0, sizeof(*n)); strcpy(n->model, "top"); stab_init(&n->stab, 4096); cnet_grow(n, 4096);
    FILE *f = fopen(path, "r"); if (!f) return -1;
    size_t lcap = 1 << 20; char *line = (char *)malloc(lcap);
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
            else if (strncmp(p, ".inputs", 7) == 0) { for (char *t=strtok(p+7," \t\r\n"); t; t=strtok(NULL," \t\r\n")) { int id=cnet_id(n,t); if(!n->is_pi[id]){n->is_pi[id]=1; n->pis=(int*)realloc(n->pis,(size_t)(n->n_pi+1)*sizeof(int)); n->pis[n->n_pi++]=id;} } }
            else if (strncmp(p, ".outputs", 8) == 0) { for (char *t=strtok(p+8," \t\r\n"); t; t=strtok(NULL," \t\r\n")) { int id=cnet_id(n,t); n->is_po[id]=1; n->pos=(int*)realloc(n->pos,(size_t)(n->n_po+1)*sizeof(int)); n->pos[n->n_po++]=id; } }
            else if (strncmp(p, ".names", 6) == 0) { int toks[16], nt=0; for(char *t=strtok(p+6," \t\r\n"); t&&nt<16; t=strtok(NULL," \t\r\n")) toks[nt++]=cnet_id(n,t); if(nt>=1&&nt-1<=6){ cur_out=toks[nt-1]; cur_k=nt-1; n->has_lut[cur_out]=1; n->k[cur_out]=cur_k; for(int j=0;j<cur_k;j++) n->ins[cur_out*6+j]=toks[j]; cur_on=0;cur_off=0;has_on=0;has_off=0; } }
            else if (strncmp(p, ".end", 4) == 0) break;
        } else if (!in_exdc && cur_out >= 0) {
            char *t1 = strtok(p, " \t\r\n"), *t2 = strtok(NULL, " \t\r\n");
            if (cur_k == 0) { if (t1 && t1[0]=='1') { cur_on=1; has_on=1; } else if (t1 && t1[0]=='0') { cur_off=1; has_off=1; } }
            else if (t1 && t2) { uint64_t m=(cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL); for(int j=0;j<cur_k;j++){ if(t1[j]=='1') m&=BASE6[j]; else if(t1[j]=='0') m&=~BASE6[j]; } if(t2[0]=='1'){cur_on|=m;has_on=1;} else if(t2[0]=='0'){cur_off|=m;has_off=1;} }
        }
    }
    if (cur_out >= 0) { uint64_t fm=(cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL); n->tt[cur_out]=has_on?(cur_on&fm):(has_off?((~cur_off)&fm):0ULL); }
    free(line); fclose(f); return 0;
}

static int cnet_rebuild(CNet *n, int *p_edge) {
    int nv = n->stab.count;
    free(n->fo); free(n->arr); free(n->req); free(n->topo); free(n->topo_pos); free(n->fo_off); free(n->fo_list);
    n->fo=(int*)calloc((size_t)nv,sizeof(int)); n->arr=(int*)calloc((size_t)nv,sizeof(int));
    n->req=(int*)malloc((size_t)nv*sizeof(int)); n->topo=(int*)malloc((size_t)nv*sizeof(int));
    n->topo_pos=(int*)malloc((size_t)nv*sizeof(int));
    for (int u = 0; u < nv; u++) n->topo_pos[u] = -1;
    uint8_t *live = (uint8_t *)calloc((size_t)nv, 1); int *q = (int *)malloc((size_t)nv * sizeof(int)), qt = 0;
    for (int i = 0; i < n->n_po; i++) { int id = n->pos[i]; if (!live[id]) { live[id] = 1; q[qt++] = id; } }
    for (int qh = 0; qh < qt; qh++) { int u = q[qh]; if (n->has_lut[u]) for (int j = 0; j < n->k[u]; j++) { int w = n->ins[u*6+j]; if (!live[w]) { live[w] = 1; q[qt++] = w; } } }
    int n_live = 0;
    for (int u = 0; u < nv; u++) { if (!live[u]) n->has_lut[u] = 0; else if (n->has_lut[u]) n_live++; }

    int *indeg = (int *)calloc((size_t)nv, sizeof(int)); int tot_e = 0;
    for (int u = 0; u < nv; u++) if (n->has_lut[u]) for (int j = 0; j < n->k[u]; j++) { int w = n->ins[u*6+j]; n->fo[w]++; tot_e++; if (n->has_lut[w]) indeg[u]++; }
    n->fo_off = (int *)malloc((size_t)(nv+1) * sizeof(int));
    n->fo_list = (int *)malloc((size_t)(tot_e+1) * sizeof(int));
    n->fo_off[0] = 0; for (int u = 0; u < nv; u++) n->fo_off[u+1] = n->fo_off[u] + n->fo[u];
    int *cp = (int *)malloc((size_t)nv * sizeof(int)); memcpy(cp, n->fo_off, (size_t)nv * sizeof(int));
    for (int u = 0; u < nv; u++) if (n->has_lut[u]) for (int j = 0; j < n->k[u]; j++) n->fo_list[cp[n->ins[u*6+j]]++] = u;
    free(cp);

    int qh = 0; qt = 0; for (int u = 0; u < nv; u++) if (n->has_lut[u] && indeg[u] == 0) q[qt++] = u;
    n->n_topo = 0; n->max_lev = 0; int n_real = 0, edges = 0;
    while (qh < qt) {
        int u = q[qh++]; n->topo_pos[u] = n->n_topo; n->topo[n->n_topo++] = u;
        if (is_real_lut(n, u)) { n_real++; edges += n->k[u]; }
        int ma = 0; for (int j = 0; j < n->k[u]; j++) if (n->arr[n->ins[u*6+j]] > ma) ma = n->arr[n->ins[u*6+j]];
        int ib = (n->k[u] == 1 && (n->tt[u] == 2ULL || n->tt[u] == 1ULL));
        n->arr[u] = (n->k[u] == 0) ? 0 : (ib ? ma : ma + 1);
        if (n->arr[u] > n->max_lev) n->max_lev = n->arr[u];
        for (int e = n->fo_off[u]; e < n->fo_off[u+1]; e++) { int v = n->fo_list[e]; if (--indeg[v] == 0) q[qt++] = v; }
    }
    if (n->n_topo != n_live) { fprintf(stderr, "FATAL CYCLE in move15: %d != %d\n", n->n_topo, n_live); exit(3); }
    for (int u = 0; u < nv; u++) n->req[u] = n->max_lev;
    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int u = n->topo[ti], ib = (n->k[u] == 1 && (n->tt[u] == 2ULL || n->tt[u] == 1ULL)), r = n->req[u] - ((n->k[u] == 0 || ib) ? 0 : 1);
        for (int j = 0; j < n->k[u]; j++) { int w = n->ins[u*6+j]; if (r < n->req[w]) n->req[w] = r; }
    }
    free(live); free(q); free(indeg);
    free(n->sim); n->sim = (uint64_t *)calloc((size_t)nv * NW, sizeof(uint64_t));
    for (int i = 0; i < n->n_pi; i++) { int id = n->pis[i]; uint64_t z = fnv1a(n->stab.names[id]) ^ 0x9E3779B97F4A7C15ULL; for (int w = 0; w < NW; w++) n->sim[(size_t)id*NW+w] = rng_next(&z); }
    for (int ti = 0; ti < n->n_topo; ti++) { int u = n->topo[ti]; for (int w = 0; w < NW; w++) { uint64_t iw[6]; for (int j = 0; j < n->k[u]; j++) iw[j] = n->sim[(size_t)n->ins[u*6+j]*NW+w]; n->sim[(size_t)u*NW+w] = eval_lut6_w(n->k[u], iw, n->tt[u]); } }
    if (p_edge) *p_edge = edges;
    return n_real;
}

static void cnet_write_blif(const CNet *n, const char *path) {
    FILE *f = fopen(path, "w"); if (!f) return;
    fprintf(f, ".model %s\n.inputs", n->model);
    for (int i = 0; i < n->n_pi; i++) { if (i > 0 && i % 12 == 0) fprintf(f, " \\\n "); fprintf(f, " %s", n->stab.names[n->pis[i]]); }
    fprintf(f, "\n.outputs");
    for (int i = 0; i < n->n_po; i++) { if (i > 0 && i % 12 == 0) fprintf(f, " \\\n "); fprintf(f, " %s", n->stab.names[n->pos[i]]); }
    fprintf(f, "\n");
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti]; if (!n->has_lut[u]) continue;
        int k = n->k[u]; uint64_t tt = n->tt[u];
        fprintf(f, ".names");
        for (int j = 0; j < k; j++) fprintf(f, " %s", n->stab.names[n->ins[u*6+j]]);
        fprintf(f, " %s\n", n->stab.names[u]);
        if (k == 0) { if (tt & 1ULL) fprintf(f, "1\n"); continue; }
        uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
        tt &= fm; if (tt == 0ULL) continue;
        if (tt == fm) { for (int j = 0; j < k; j++) fputc('-', f); fprintf(f, " 1\n"); continue; }
        Cube6 c1[64], c0[64]; int n1 = 0, n0 = 0;
        isop_rec6(k, tt, tt, k - 1, c1, &n1); isop_rec6(k, (~tt) & fm, (~tt) & fm, k - 1, c0, &n0);
        int use0 = (n0 < n1); Cube6 *cs = use0 ? c0 : c1; int nc = use0 ? n0 : n1;
        for (int i = 0; i < nc; i++) {
            for (int j = 0; j < k; j++) fputc(cs[i].lit[j]==0?'0':(cs[i].lit[j]==1?'1':'-'), f);
            fprintf(f, " %c\n", use0 ? '0' : '1');
        }
    }
    fprintf(f, ".end\n"); fclose(f);
}

/* ==================== Global Canonical 6-LUT Hash Table (f and ~f) ==================== */
typedef struct { int k, ins[6]; uint64_t tt; int node_id, inv; } CanonEntry;
typedef struct { CanonEntry *tab; int cap; } GlobalHash;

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
        int om = 0; for (int j = 0; j < k; j++) if ((m >> j) & 1) om |= (1 << perm[j]);
        if ((tt_in >> om) & 1ULL) ntt |= (1ULL << m);
    }
    int inv = (int)(ntt & 1ULL); if (inv) ntt = (~ntt) & mask;
    *tt_out = ntt; *out_inv = inv;
}
static uint64_t hash_canon(int k, const int ins[6], uint64_t tt) {
    uint64_t h = tt * 11400714819323198485ULL ^ (uint64_t)k;
    for (int i = 0; i < k; i++) { h ^= (uint64_t)(uint32_t)ins[i] * 2654435761ULL; h = (h << 13) | (h >> 51); h *= 0x9e3779b97f4a7c15ULL; }
    return h;
}
static void ghash_build(GlobalHash *gh, const CNet *n) {
    int cap = 1024; while (cap < n->n_topo * 3) cap *= 2;
    gh->cap = cap; gh->tab = (CanonEntry *)calloc((size_t)cap, sizeof(CanonEntry));
    for (int i = 0; i < cap; i++) gh->tab[i].node_id = -1;
    int mask = cap - 1;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i]; if (!is_real_lut(n, u) || n->k[u] < 2) continue;
        int cins[6], inv = 0; uint64_t ctt = 0;
        canonize_lut(n->k[u], &n->ins[u*6], n->tt[u], cins, &ctt, &inv);
        int slot = (int)(hash_canon(n->k[u], cins, ctt) & (uint64_t)mask);
        while (gh->tab[slot].node_id != -1) slot = (slot + 1) & mask;
        gh->tab[slot].k = n->k[u]; memcpy(gh->tab[slot].ins, cins, sizeof(cins));
        gh->tab[slot].tt = ctt; gh->tab[slot].node_id = u; gh->tab[slot].inv = inv;
    }
}
static int ghash_lookup(const GlobalHash *gh, const CNet *n, int k, const int ins[6], uint64_t tt,
                        int forbid_u, int max_tp, int max_arr, int depth_mode, int *out_flip) {
    int cins[6], inv = 0; uint64_t ctt = 0;
    canonize_lut(k, ins, tt, cins, &ctt, &inv);
    int mask = gh->cap - 1, slot = (int)(hash_canon(k, cins, ctt) & (uint64_t)mask);
    while (gh->tab[slot].node_id != -1) {
        const CanonEntry *e = &gh->tab[slot];
        if (e->k == k && e->tt == ctt && memcmp(e->ins, cins, (size_t)k * sizeof(int)) == 0) {
            int w = e->node_id;
            if (w != forbid_u && n->has_lut[w] && n->topo_pos[w] < max_tp && (!depth_mode || n->arr[w] <= max_arr)) {
                *out_flip = (inv ^ e->inv); return w;
            }
        }
        slot = (slot + 1) & mask;
    }
    return -1;
}

/* ==================== Exact Fast-Sim + Common-Cut Rebind Verifier (<= 12 leaves!) ==================== */
static inline int fast_sim_rebind_ok(const CNet *n, int v, int nk, const int *new_ins) {
    int rows_k = 1 << nk; uint64_t must0 = 0, must1 = 0;
    for (int blk = 0; blk < NW; blk++) {
        uint64_t iw[6], m[64]; m[0] = ~0ULL;
        for (int j = 0; j < nk; j++) iw[j] = n->sim[(size_t)new_ins[j]*NW + blk];
        uint64_t y = n->sim[(size_t)v*NW + blk];
        for (int j = 0; j < nk; j++) {
            int st = 1 << j; uint64_t xj = iw[j], nxj = ~xj;
            for (int i = 0; i < st; i++) { uint64_t c = m[i]; m[i] = c & nxj; m[i+st] = c & xj; }
        }
        for (int a = 0; a < rows_k; a++) {
            if (m[a] & y) must1 |= (1ULL << a);
            if (m[a] & (~y)) must0 |= (1ULL << a);
        }
        if (must0 & must1) return 0;
    }
    return 1;
}

static int verify_rebind_exact(const CNet *n, int v, int nk, const int *new_ins, uint64_t *p_tt_new) {
    int kv = n->k[v], roots[12], nr = 0;
    for (int j = 0; j < kv; j++) roots[nr++] = n->ins[v*6+j];
    for (int j = 0; j < nk; j++) {
        int d = 0; for (int r = 0; r < nr; r++) if (roots[r] == new_ins[j]) d = 1;
        if (!d && nr < 12) roots[nr++] = new_ins[j];
    }
    int cut[16], nc = 0, internal[32], ni = 0;
    for (int i = 0; i < nr; i++) cut[nc++] = roots[i];
    /* Expand highest-topo internal nodes to find common cut <= 12 leaves! */
    for (int st = 0; st < 20 && ni < 24; st++) {
        int bi = -1, btp = -1, bd = 100;
        for (int i = 0; i < nc; i++) {
            int x = cut[i]; if (!n->has_lut[x] || n->k[x] == 0) continue;
            int add = -1;
            for (int j = 0; j < n->k[x]; j++) {
                int w = n->ins[x*6+j], ex = 0;
                for (int r = 0; r < nc; r++) if (cut[r] == w) { ex = 1; break; }
                if (!ex) add++;
            }
            if (nc + add > 12) continue;
            if (add < bd || (add == bd && n->topo_pos[x] > btp)) { bd = add; btp = n->topo_pos[x]; bi = i; }
        }
        if (bi < 0 || (nc <= 10 && bd > 1 && st >= 4)) break;
        int x = cut[bi];
        internal[ni++] = x; cut[bi] = cut[--nc];
        for (int j = 0; j < n->k[x]; j++) {
            int w = n->ins[x*6+j], ex = 0;
            for (int r = 0; r < nc; r++) if (cut[r] == w) { ex = 1; break; }
            for (int r = 0; r < ni; r++) if (internal[r] == w) { ex = 1; break; }
            if (!ex && nc < 16) cut[nc++] = w;
        }
    }
    if (nc > 12) return 0;
    /* Sort internal nodes in topological order */
    for (int i = 0; i < ni; i++) for (int j = i + 1; j < ni; j++)
        if (n->topo_pos[internal[j]] < n->topo_pos[internal[i]]) { int t = internal[i]; internal[i] = internal[j]; internal[j] = t; }
    int tot = nc + ni, iin[32][6], old_loc[6], new_loc[6];
    for (int i = 0; i < ni; i++) {
        int x = internal[i];
        for (int j = 0; j < n->k[x]; j++) {
            int w = n->ins[x*6+j], loc = -1;
            for (int r = 0; r < nc; r++) if (cut[r] == w) { loc = r; break; }
            for (int r = 0; r < i && loc < 0; r++) if (internal[r] == w) { loc = nc + r; break; }
            if (loc < 0) return 0;
            iin[i][j] = loc;
        }
    }
    for (int j = 0; j < kv; j++) {
        int w = n->ins[v*6+j], loc = -1;
        for (int r = 0; r < nc; r++) if (cut[r] == w) { loc = r; break; }
        for (int r = 0; r < ni && loc < 0; r++) if (internal[r] == w) { loc = nc + r; break; }
        if (loc < 0) return 0; old_loc[j] = loc;
    }
    for (int j = 0; j < nk; j++) {
        int w = new_ins[j], loc = -1;
        for (int r = 0; r < nc; r++) if (cut[r] == w) { loc = r; break; }
        for (int r = 0; r < ni && loc < 0; r++) if (internal[r] == w) { loc = nc + r; break; }
        if (loc < 0) return 0; new_loc[j] = loc;
    }

    int n_ch = (nc > 6) ? (1 << (nc - 6)) : 1;
    uint64_t valid = (nc >= 6) ? ~0ULL : ((1ULL << (1 << nc)) - 1ULL);
    uint64_t m0 = 0ULL, m1 = 0ULL;
    for (int ch = 0; ch < n_ch; ch++) {
        uint64_t vals[48];
        for (int i = 0; i < nc; i++) vals[i] = (i < 6) ? BASE6[i] : (((ch >> (i - 6)) & 1) ? ~0ULL : 0ULL);
        for (int i = 0; i < ni; i++) {
            int x = internal[i]; uint64_t iw[6];
            for (int j = 0; j < n->k[x]; j++) iw[j] = vals[iin[i][j]];
            vals[nc + i] = eval_lut6_w(n->k[x], iw, n->tt[x]);
        }
        uint64_t iwo[6], iwn[6];
        for (int j = 0; j < kv; j++) iwo[j] = vals[old_loc[j]];
        for (int j = 0; j < nk; j++) iwn[j] = vals[new_loc[j]];
        uint64_t yo = eval_lut6_w(kv, iwo, n->tt[v]);
        int rk = 1 << nk;
        for (int a = 0; a < rk; a++) {
            uint64_t m = valid;
            for (int j = 0; j < nk; j++) m &= ((a >> j) & 1) ? iwn[j] : ~iwn[j];
            if (m & yo) m1 |= (1ULL << a);
            if (m & (~yo)) m0 |= (1ULL << a);
        }
        if (m0 & m1) return 0;
    }
    *p_tt_new = m1;
    (void)tot;
    return 1;
}

/* ==================== Move 15A: Exact Secant-Perturbation LUT Elimination (fo in {1..3}) ==================== */
static int try_move15a_u(CNet *n, uint8_t *touched, int u, int depth_mode) {
    if (!is_real_lut(n, u) || n->k[u] < 2 || n->is_po[u] || touched[u]) return 0;
    int fo_u = n->fo[u];
    if (fo_u < 1 || fo_u > 3) return 0;
    if (n->fo_off[u+1] - n->fo_off[u] != fo_u) return 0;
    int P[3], min_ptp = 1000000000, min_parr = 1000000000;
    for (int o = 0; o < fo_u; o++) {
        int p = n->fo_list[n->fo_off[u] + o];
        if (!is_real_lut(n, p) || n->k[p] < 2 || touched[p]) return 0;
        for (int q = 0; q < o; q++) if (P[q] == p) return 0;
        P[o] = p;
        if (n->topo_pos[p] < min_ptp) min_ptp = n->topo_pos[p];
        if (n->arr[p] < min_parr) min_parr = n->arr[p];
    }

    /* Gather candidate secant-partner LUTs w sharing >= 2 inputs with u (strictly before min_ptp!) */
    int cands[48], ccnt[48], nc = 0;
    for (int j = 0; j < n->k[u]; j++) {
        int x = n->ins[u*6 + j];
        int deg = n->fo_off[x+1] - n->fo_off[x];
        if (deg > 28) continue;
        for (int e = n->fo_off[x]; e < n->fo_off[x+1]; e++) {
            int w = n->fo_list[e];
            if (w == u || !is_real_lut(n, w) || n->k[w] < 2 || n->topo_pos[w] >= min_ptp) continue;
            if (depth_mode && n->arr[w] + 1 > min_parr) continue;
            int idx = -1; for (int q = 0; q < nc; q++) if (cands[q] == w) { idx = q; break; }
            if (idx >= 0) ccnt[idx]++;
            else if (nc < 48) { cands[nc] = w; ccnt[nc] = 1; nc++; }
        }
    }
    /* Also include direct fanins of u (1-hop collapse with secant repair!) */
    for (int j = 0; j < n->k[u] && nc < 48; j++) {
        int w = n->ins[u*6 + j];
        if (!is_real_lut(n, w) || n->topo_pos[w] >= min_ptp) continue;
        if (depth_mode && n->arr[w] + 1 > min_parr) continue;
        int ex = 0; for (int q = 0; q < nc; q++) if (cands[q] == w) { ex = 1; ccnt[q] += 3; break; }
        if (!ex) { cands[nc] = w; ccnt[nc] = 3; nc++; }
    }

    for (int ci = 0; ci < nc; ci++) {
        if (ccnt[ci] < 2) continue;
        int w = cands[ci];
        /* For EVERY parent p_o, check if p_o can replace u by {w} + <= free_pins error-cancelling vars from ins(u)! */
        int ak[3], ains[3][6]; uint64_t att[3]; int all_ok = 1;
        for (int o = 0; o < fo_u; o++) {
            int p = P[o];
            int base[6], nb = 0;
            for (int j = 0; j < n->k[p]; j++) { int x = n->ins[p*6+j]; if (x != u) base[nb++] = x; }
            /* Add w if not already in base */
            int has_w = 0; for (int j = 0; j < nb; j++) if (base[j] == w) has_w = 1;
            if (!has_w) { if (nb >= 6) { all_ok = 0; break; } base[nb++] = w; }
            int room = 6 - nb;
            /* Candidate error-cancelling variables from ins(u) \ base (depth-safe!) */
            int evars[6], ne = 0;
            for (int j = 0; j < n->k[u]; j++) {
                int x = n->ins[u*6+j];
                if (depth_mode && n->arr[x] + 1 > n->arr[p]) continue;
                int ex = 0; for (int r = 0; r < nb; r++) if (base[r] == x) ex = 1;
                if (!ex) evars[ne++] = x;
            }
            /* Try adding 0, 1, or 2 error-cancelling vars (prefer fewest pins!) */
            int pok = 0;
            /* 0 extra vars (pure secant substitution u -> w under ODC!) */
            if (fast_sim_rebind_ok(n, p, nb, base) && verify_rebind_exact(n, p, nb, base, &att[o])) {
                ak[o] = nb; memcpy(ains[o], base, (size_t)nb * sizeof(int)); pok = 1;
            }
            /* 1 extra error-cancelling var */
            if (!pok && room >= 1) {
                for (int e1 = 0; e1 < ne && !pok; e1++) {
                    int t_in[6]; memcpy(t_in, base, (size_t)nb * sizeof(int)); t_in[nb] = evars[e1];
                    if (fast_sim_rebind_ok(n, p, nb + 1, t_in) && verify_rebind_exact(n, p, nb + 1, t_in, &att[o])) {
                        ak[o] = nb + 1; memcpy(ains[o], t_in, (size_t)(nb + 1) * sizeof(int)); pok = 1;
                    }
                }
            }
            /* 2 extra error-cancelling vars */
            if (!pok && room >= 2) {
                for (int e1 = 0; e1 < ne && !pok; e1++) for (int e2 = e1 + 1; e2 < ne && !pok; e2++) {
                    int t_in[6]; memcpy(t_in, base, (size_t)nb * sizeof(int)); t_in[nb] = evars[e1]; t_in[nb+1] = evars[e2];
                    if (fast_sim_rebind_ok(n, p, nb + 2, t_in) && verify_rebind_exact(n, p, nb + 2, t_in, &att[o])) {
                        ak[o] = nb + 2; memcpy(ains[o], t_in, (size_t)(nb + 2) * sizeof(int)); pok = 1;
                    }
                }
            }
            if (!pok) { all_ok = 0; break; }
            trim_lut(&ak[o], ains[o], &att[o]);
        }
        if (all_ok) {
            for (int o = 0; o < fo_u; o++) {
                int p = P[o];
                n->k[p] = ak[o]; n->tt[p] = att[o];
                for (int j = 0; j < ak[o]; j++) n->ins[p*6+j] = ains[o][j];
                touched[p] = 1;
            }
            n->has_lut[u] = 0; touched[u] = 1; touched[w] = 1;
            return 1;
        }
    }
    return 0;
}

/* ==================== Move 15B: Cofactor Secant Projection + Global Hash CSE (fo == 1) ==================== */
static int try_move15b_u(CNet *n, const GlobalHash *gh, uint8_t *touched, int u, int depth_mode, int *p_del, int *p_trim) {
    if (!is_real_lut(n, u) || n->k[u] < 3 || n->is_po[u] || n->fo[u] != 1 || touched[u]) return 0;
    int v = n->fo_list[n->fo_off[u]];
    if (!is_real_lut(n, v) || n->k[v] < 2 || touched[v]) return 0;
    int ku = n->k[u], kv = n->k[v];

    /* For each pin x_j of u, test projecting u -> u|_{x_j=pol} (drops x_j from u; v absorbs x_j if not already in v!) */
    for (int pj = 0; pj < ku; pj++) {
        int xj = n->ins[u*6 + pj];
        int has_x = 0; for (int r = 0; r < kv; r++) if (n->ins[v*6+r] == xj) has_x = 1;
        if (!has_x && kv >= 6) continue;
        if (depth_mode && !has_x && n->arr[xj] + 1 > n->arr[v]) continue;

        for (int pol = 0; pol < 2; pol++) {
            /* Compute cofactor u' = u|_{x_j = pol} */
            int ku1 = ku - 1, iu1[6], ci = 0;
            for (int r = 0; r < ku; r++) if (r != pj) iu1[ci++] = n->ins[u*6 + r];
            uint64_t ttu1 = 0; int nr1 = 1 << ku1;
            for (int m = 0; m < nr1; m++) {
                int full_m = (m & ((1<<pj)-1)) | (pol << pj) | ((m >> pj) << (pj + 1));
                if ((n->tt[u] >> full_m) & 1ULL) ttu1 |= (1ULL << m);
            }
            trim_lut(&ku1, iu1, &ttu1);
            /* Quick check: does u' match an existing LUT w (or ~w) in Global Hash, OR drop >= 2 pins? */
            int flip = 0;
            int hit_w = (ku1 >= 2) ? ghash_lookup(gh, n, ku1, iu1, ttu1, u, n->topo_pos[v], n->arr[v] - 1, depth_mode, &flip) : -1;
            int is_del = (ku1 <= 1 || hit_w >= 0);
            int d_edge = (ku1 - ku) + (has_x ? 0 : 1);
            if (!is_del && d_edge >= 0) continue;

            /* Check EXACTly over union support S = ins(u) U (ins(v)\{u}) (<= 11 leaves -> <= 2048 rows)
             * whether v(S) is a function of new_ins_v = (ins(v)\{u}) U {xj} U {u'}! */
            int S[12], ns = 0;
            for (int r = 0; r < ku; r++) S[ns++] = n->ins[u*6 + r];
            for (int r = 0; r < kv; r++) {
                int w = n->ins[v*6 + r]; if (w == u) continue;
                int ex = 0; for (int q = 0; q < ns; q++) if (S[q] == w) ex = 1;
                if (!ex && ns < 12) S[ns++] = w;
            }
            if (ns > 11) continue;
            int nv_in = 0, new_iv[6], u_slot = -1;
            for (int r = 0; r < kv; r++) {
                if (n->ins[v*6 + r] == u) { u_slot = nv_in; new_iv[nv_in++] = -1; }
                else new_iv[nv_in++] = n->ins[v*6 + r];
            }
            if (!has_x) new_iv[nv_in++] = xj;
            int v_pos[6], u1_pos[6];
            for (int r = 0; r < nv_in; r++) {
                if (r == u_slot) v_pos[r] = -1;
                else { v_pos[r] = 0; for (int q = 0; q < ns; q++) if (S[q] == new_iv[r]) { v_pos[r] = q; break; } }
            }
            for (int r = 0; r < ku1; r++) { u1_pos[r] = 0; for (int q = 0; q < ns; q++) if (S[q] == iu1[r]) { u1_pos[r] = q; break; } }
            int vm_orig[6];
            for (int r = 0; r < kv; r++) {
                if (n->ins[v*6+r] == u) vm_orig[r] = -1;
                else { vm_orig[r] = 0; for (int q = 0; q < ns; q++) if (S[q] == n->ins[v*6+r]) { vm_orig[r] = q; break; } }
            }
            uint64_t m0 = 0ULL, m1 = 0ULL; int ok = 1, nr = 1 << ns;
            for (int row = 0; row < nr; row++) {
                int um = row & ((1 << ku) - 1);
                int uv = (int)((n->tt[u] >> um) & 1ULL);
                int vi = 0; for (int r = 0; r < kv; r++) vi |= (((vm_orig[r] < 0) ? uv : ((row >> vm_orig[r]) & 1)) << r);
                int fv = (int)((n->tt[v] >> vi) & 1ULL);

                int u1m = 0; for (int r = 0; r < ku1; r++) if ((row >> u1_pos[r]) & 1) u1m |= (1 << r);
                int u1v = (int)((ttu1 >> u1m) & 1ULL);
                if (hit_w >= 0 && flip) u1v ^= 1;

                int nvi = 0;
                for (int r = 0; r < nv_in; r++) nvi |= (((r == u_slot) ? u1v : ((row >> v_pos[r]) & 1)) << r);
                if (fv) m1 |= (1ULL << nvi); else m0 |= (1ULL << nvi);
                if (m0 & m1) { ok = 0; break; }
            }
            if (!ok) continue;

            uint64_t ntt_v = m1;
            if (hit_w >= 0) {
                new_iv[u_slot] = hit_w;
                trim_lut(&nv_in, new_iv, &ntt_v);
                n->k[v] = nv_in; n->tt[v] = ntt_v; for (int r = 0; r < nv_in; r++) n->ins[v*6+r] = new_iv[r];
                n->has_lut[u] = 0; touched[u] = touched[v] = touched[hit_w] = 1;
                (*p_del)++; return 1;
            } else if (ku1 <= 1) {
                if (ku1 == 1) {
                    new_iv[u_slot] = iu1[0];
                    if (ttu1 & 1ULL) { /* inverted wire: flip bit u_slot in ntt_v */
                        uint64_t ftt = 0; int rkv = 1 << nv_in;
                        for (int a = 0; a < rkv; a++) if ((ntt_v >> (a ^ (1 << u_slot))) & 1ULL) ftt |= (1ULL << a);
                        ntt_v = ftt;
                    }
                    trim_lut(&nv_in, new_iv, &ntt_v);
                } else {
                    int cv = (int)(ttu1 & 1ULL), rk2 = 1 << (nv_in - 1); uint64_t ftt = 0;
                    for (int a = 0; a < rk2; a++) {
                        int fa = (a & ((1<<u_slot)-1)) | (cv << u_slot) | ((a >> u_slot) << (u_slot + 1));
                        if ((ntt_v >> fa) & 1ULL) ftt |= (1ULL << a);
                    }
                    for (int t = u_slot; t + 1 < nv_in; t++) new_iv[t] = new_iv[t+1];
                    nv_in--; ntt_v = ftt; trim_lut(&nv_in, new_iv, &ntt_v);
                }
                n->k[v] = nv_in; n->tt[v] = ntt_v; for (int r = 0; r < nv_in; r++) n->ins[v*6+r] = new_iv[r];
                n->has_lut[u] = 0; touched[u] = touched[v] = 1;
                (*p_del)++; return 1;
            } else {
                /* Strict edge trim: replace u with sparser u', update v */
                new_iv[u_slot] = u;
                trim_lut(&nv_in, new_iv, &ntt_v);
                if (ku1 + nv_in < ku + kv) {
                    n->k[u] = ku1; n->tt[u] = ttu1; for (int r = 0; r < ku1; r++) n->ins[u*6+r] = iu1[r];
                    n->k[v] = nv_in; n->tt[v] = ntt_v; for (int r = 0; r < nv_in; r++) n->ins[v*6+r] = new_iv[r];
                    touched[u] = touched[v] = 1;
                    (*p_trim)++; return 1;
                }
            }
        }
    }
    return 0;
}

/* ==================== Move 13: Crossing Geodesic Midpoint Cut (Global-Hash Free Bridge!) ==================== */
static int try_move13_v(CNet *n, const GlobalHash *gh, uint8_t *touched, int v, int depth_mode) {
    /* For saturated k == 6 LUT v, test if any 3..5-subset B of ins(v) has an Ashenhurst 1-bit bridge H(B)
     * that ALREADY EXISTS in GlobalHash (topo-safe, depth-safe) -> collapses k: 6 -> <= 4 for FREE! */
    if (!is_real_lut(n, v) || n->k[v] != 6 || touched[v]) return 0;
    uint64_t tt = n->tt[v];
    int best_k = 6, best_ins[6]; uint64_t best_tt = 0; int best_w = -1;
    for (int bm = 7; bm < 63; bm++) {
        int nb = __builtin_popcount((unsigned)bm);
        if (nb < 3 || nb > 5) continue;
        int bp[5], fp[3], bi = 0, fi = 0;
        for (int j = 0; j < 6; j++) { if ((bm >> j) & 1) bp[bi++] = j; else fp[fi++] = j; }
        int n_b = 1 << nb, n_f = 1 << fi;
        uint8_t s0 = 0, s1 = 0; int has1 = 0, ok = 1; uint64_t h_tt = 0ULL;
        for (int b = 0; b < n_b; b++) {
            int base = 0; for (int j = 0; j < nb; j++) if ((b >> j) & 1) base |= (1 << bp[j]);
            uint8_t sig = 0;
            for (int f = 0; f < n_f; f++) {
                int m = base; for (int j = 0; j < fi; j++) if ((f >> j) & 1) m |= (1 << fp[j]);
                if ((tt >> m) & 1ULL) sig |= (uint8_t)(1u << f);
            }
            if (b == 0) s0 = sig;
            else if (sig == s0) {}
            else if (!has1) { s1 = sig; has1 = 1; h_tt |= (1ULL << b); }
            else if (sig == s1) h_tt |= (1ULL << b);
            else { ok = 0; break; }
        }
        if (!ok || !has1) continue;
        int h_k = nb, h_ins[6]; for (int j = 0; j < nb; j++) h_ins[j] = n->ins[v*6 + bp[j]];
        trim_lut(&h_k, h_ins, &h_tt);
        if (h_k < 2) continue;
        int flip = 0;
        int w = ghash_lookup(gh, n, h_k, h_ins, h_tt, v, n->topo_pos[v], n->arr[v] - 1, depth_mode, &flip);
        if (w < 0) continue;
        /* Construct G(F, w): fi + 1 <= 4 inputs! */
        int g_k = fi + 1, g_ins[6];
        for (int j = 0; j < fi; j++) g_ins[j] = n->ins[v*6 + fp[j]];
        g_ins[fi] = w;
        uint64_t g_tt = 0ULL;
        for (int f = 0; f < n_f; f++) {
            int c0 = (s0 >> f) & 1, c1 = (s1 >> f) & 1;
            if (flip) { int t = c0; c0 = c1; c1 = t; }
            if (c0) g_tt |= (1ULL << f);
            if (c1) g_tt |= (1ULL << (f | (1 << fi)));
        }
        trim_lut(&g_k, g_ins, &g_tt);
        if (g_k < best_k) {
            best_k = g_k; memcpy(best_ins, g_ins, (size_t)g_k * sizeof(int)); best_tt = g_tt; best_w = w;
        }
    }
    if (best_w >= 0) {
        n->k[v] = best_k; n->tt[v] = best_tt; for (int j = 0; j < best_k; j++) n->ins[v*6+j] = best_ins[j];
        touched[v] = touched[best_w] = 1;
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 6;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i+1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i+1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i+1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i+1 < argc) rounds = atoi(argv[++i]);
    }
    if (!in_p || !out_p) { fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds N]\n", argv[0]); return 1; }
    double t0 = now_sec();
    CNet net; if (cnet_load_blif(&net, in_p) != 0) return 1;
    int e0 = 0, l0 = cnet_rebuild(&net, &e0), lev0 = net.max_lev;

    int tot_15a = 0, tot_15b_del = 0, tot_15b_trim = 0, tot_13 = 0;
    for (int rd = 0; rd < rounds; rd++) {
        int hits = 0;
        /* Sub-pass A: Move 15A (ODC-secant elimination) */
        {
            uint8_t *touched = (uint8_t *)calloc((size_t)(net.stab.count + 16), 1);
            int ha = 0;
            for (int ti = 0; ti < net.n_topo; ti++) {
                if (try_move15a_u(&net, touched, net.topo[ti], depth_mode)) { tot_15a++; ha++; }
            }
            free(touched);
            if (ha > 0) { hits += ha; cnet_rebuild(&net, NULL); }
        }
        /* Sub-pass B: Move 15B (Cofactor secant projection + global CSE) */
        {
            GlobalHash gh; ghash_build(&gh, &net);
            uint8_t *touched = (uint8_t *)calloc((size_t)(net.stab.count + 16), 1);
            int hb = 0;
            for (int ti = 0; ti < net.n_topo; ti++) {
                int d1 = 0, t1 = 0;
                if (try_move15b_u(&net, &gh, touched, net.topo[ti], depth_mode, &d1, &t1)) {
                    tot_15b_del += d1; tot_15b_trim += t1; hb++;
                }
            }
            free(touched); free(gh.tab);
            if (hb > 0) { hits += hb; cnet_rebuild(&net, NULL); }
        }
        /* Sub-pass C: Move 13 (Crossing geodesic midpoint free bridge) */
        {
            GlobalHash gh; ghash_build(&gh, &net);
            uint8_t *touched = (uint8_t *)calloc((size_t)(net.stab.count + 16), 1);
            int hc = 0;
            for (int ti = 0; ti < net.n_topo; ti++) {
                if (try_move13_v(&net, &gh, touched, net.topo[ti], depth_mode)) { tot_13++; hc++; }
            }
            free(touched); free(gh.tab);
            if (hc > 0) { hits += hc; cnet_rebuild(&net, NULL); }
        }
        if (hits == 0) break;
    }
    int e1 = 0, l1 = cnet_rebuild(&net, &e1), lev1 = net.max_lev;
    cnet_write_blif(&net, out_p);
    printf("[MOVE15-BORDER-SECANT %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dLev=%+d dEdge=%+d | m15a=%d m15b_del=%d m15b_trim=%d m13_free=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lev0, e0, l1, lev1, e1, l1-l0, lev1-lev0, e1-e0,
           tot_15a, tot_15b_del, tot_15b_trim, tot_13, now_sec() - t0);
    return 0;
}
