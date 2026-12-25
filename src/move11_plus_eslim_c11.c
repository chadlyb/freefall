/*
 * move11_plus_eslim_c11.c — Tranche 1.3 (Move 11):
 *   1. Move 11A — Exact 3-LUT -> 2-LUT Shared-Set Diamond Collapse (|S| <= 11, SS != empty)
 *                 Supports sibling diamonds (u->z, v->z), chains (u->v->z), and triangles (u->v, u->z, v->z).
 *   2. Move 11B — Multi-Output Boolean-Relation Window Tear-Out (Exact eSLIM, SAT'24):
 *                 For any 2-output window (z1, z2) with exclusively consumed internal LUTs I (|I| >= 2,
 *                 e.g. 4-LUT -> 3-LUT or 5-LUT -> 3-LUT!), solves exact shared-helper synthesis
 *                 w(BS) -> {z1(w, SS1, FS1), z2(w, SS2, FS2)} via 64-vertex Parity Union-Find
 *                 (exact 2-coloring of cofactor fibers across both outputs simultaneously!).
 *                 Also runs 0-LUT edge-reducing multi-output refactor when |I| == 1 and dEdge < 0.
 *   3. Move 11C — Stagnation-Triggered Structured Plus-Transitions (ISSAC'24):
 *                 Unfuses a fo==3 star u -> {v0, v1, v2} into u_solo -> v_c (+1 LUT) and u_pair -> {v_a, v_b},
 *                 then simultaneously solves 3-to-2 collapse on (u_solo, *, v_c) and eSLIM 4-to-3 collapse
 *                 on (u_pair, *, v_a, v_b), committing ONLY when net (dLUT < 0) or (dLUT == 0 && dEdge < 0)!
 *
 * Strict Theorem 7 depth invariant in --mode depth: new_arr(node) <= old_arr(node) (ZERO depth regressions).
 * Every single rewrite is self-verified bit-for-bit on all 2^|S| assignments before committing!
 */
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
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

typedef struct { char **names; int *buckets, *next, count, cap, n_buck; } StrTab;
static uint64_t fnv1a(const char *s) { uint64_t h = 14695981039346656037ULL; while (*s) { h ^= (unsigned char)(*s++); h *= 1099511628211ULL; } return h; }
static void strtab_init(StrTab *t, int cap) {
    t->count = 0; t->cap = cap; t->n_buck = 1; while (t->n_buck < cap * 2) t->n_buck <<= 1;
    t->names = (char **)calloc((size_t)cap, sizeof(char *)); t->next = (int *)malloc((size_t)cap * sizeof(int));
    t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int)); memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
}
static int strtab_intern(StrTab *t, const char *s) {
    int m = t->n_buck - 1, b = (int)(fnv1a(s) & (uint64_t)m);
    for (int i = t->buckets[b]; i >= 0; i = t->next[i]) if (strcmp(t->names[i], s) == 0) return i;
    if (t->count >= t->cap) { t->cap *= 2; t->names = (char **)realloc(t->names, (size_t)t->cap * sizeof(char *)); t->next = (int *)realloc(t->next, (size_t)t->cap * sizeof(int)); }
    if (t->count * 2 >= t->n_buck) {
        t->n_buck *= 2; free(t->buckets); t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int)); memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
        m = t->n_buck - 1; for (int i = 0; i < t->count; i++) { int bb = (int)(fnv1a(t->names[i]) & (uint64_t)m); t->next[i] = t->buckets[bb]; t->buckets[bb] = i; }
        b = (int)(fnv1a(s) & (uint64_t)m);
    }
    int id = t->count++; t->names[id] = strdup(s); t->next[id] = t->buckets[b]; t->buckets[b] = id; return id;
}

typedef struct {
    char model[128]; StrTab stab;
    int n_pi, n_po, *pis, *pos;
    uint8_t *is_pi, *is_po, *has_lut;
    int cap, *k, *ins, *fo, *arr, *req, *topo, *topo_idx, n_topo, max_lev;
    int *fo_off, *fo_list;
    uint64_t *tt;
    int aux_seq;
} CNet;

static void cnet_grow(CNet *n, int need) {
    if (need <= n->cap) return;
    int nc = n->cap ? n->cap : 4096; while (nc < need) nc *= 2;
    n->is_pi=(uint8_t*)realloc(n->is_pi,(size_t)nc); n->is_po=(uint8_t*)realloc(n->is_po,(size_t)nc);
    n->has_lut=(uint8_t*)realloc(n->has_lut,(size_t)nc); n->k=(int*)realloc(n->k,(size_t)nc*sizeof(int));
    n->ins=(int*)realloc(n->ins,(size_t)nc*6*sizeof(int)); n->tt=(uint64_t*)realloc(n->tt,(size_t)nc*sizeof(uint64_t));
    n->arr=(int*)realloc(n->arr,(size_t)nc*sizeof(int)); n->req=(int*)realloc(n->req,(size_t)nc*sizeof(int));
    n->fo=(int*)realloc(n->fo,(size_t)nc*sizeof(int)); n->topo_idx=(int*)realloc(n->topo_idx,(size_t)nc*sizeof(int));
    memset(n->is_pi+n->cap,0,(size_t)(nc-n->cap)); memset(n->is_po+n->cap,0,(size_t)(nc-n->cap));
    memset(n->has_lut+n->cap,0,(size_t)(nc-n->cap)); memset(n->k+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    memset(n->tt+n->cap,0,(size_t)(nc-n->cap)*sizeof(uint64_t));
    memset(n->arr+n->cap,0,(size_t)(nc-n->cap)*sizeof(int)); memset(n->req+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    memset(n->fo+n->cap,0,(size_t)(nc-n->cap)*sizeof(int)); memset(n->topo_idx+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    n->cap = nc;
}
static int cnet_id(CNet *n, const char *s) { int id = strtab_intern(&n->stab, s); cnet_grow(n, n->stab.count + 16); return id; }
static int cnet_new_wire(CNet *n, const char *pfx) {
    char buf[64];
    for (;;) {
        snprintf(buf, sizeof(buf), "%s_%d", pfx, n->aux_seq++);
        int old_c = n->stab.count;
        int id = cnet_id(n, buf);
        if (n->stab.count > old_c) return id;
    }
}
static inline int is_real_lut(const CNet *n, int u) { return n->has_lut[u] && n->k[u] > 0 && !(n->k[u] == 1 && n->tt[u] == 2ULL); }

static void trim_lut(int *pk, int *ins, uint64_t *ptt) {
    int k = *pk; uint64_t tt = *ptt;
    for (int i=0;i<k;i++) for (int j=i+1;j<k;) {
        if (ins[j]==ins[i]) {
            uint64_t ntt=0; int nr=1<<(k-1);
            for(int r=0;r<nr;r++) if((tt>>((r&((1<<j)-1))|(((r>>i)&1)<<j)|((r>>j)<<(j+1))))&1ULL) ntt|=(1ULL<<r);
            for(int t=j;t+1<k;t++) ins[t]=ins[t+1]; k--; tt=ntt;
        } else j++;
    }
    for (int j=0;j<k;) {
        int nr=1<<(k-1), dep=0;
        for(int r=0;r<nr;r++) { int r0=(r&((1<<j)-1))|((r>>j)<<(j+1)); if(((tt>>r0)&1ULL)!=((tt>>(r0|(1<<j)))&1ULL)){dep=1;break;} }
        if (!dep) {
            uint64_t ntt=0; for(int r=0;r<nr;r++) { int r0=(r&((1<<j)-1))|((r>>j)<<(j+1)); if((tt>>r0)&1ULL) ntt|=(1ULL<<r); }
            for(int t=j;t+1<k;t++) ins[t]=ins[t+1]; k--; tt=ntt;
        } else j++;
    }
    *pk = k; *ptt = tt;
}

static int cnet_load_blif(CNet *n, const char *path) {
    memset(n, 0, sizeof(*n)); strcpy(n->model, "top"); strtab_init(&n->stab, 4096); cnet_grow(n, 4096);
    FILE *f = fopen(path, "r"); if (!f) return -1;
    size_t lcap = 1 << 20; char *line = (char *)malloc(lcap);
    int cur_out=-1, cur_k=0, has_on=0, has_off=0, in_exdc=0; uint64_t cur_on=0, cur_off=0;
    while (fgets(line, (int)lcap, f)) {
        size_t len = strlen(line);
        while (len>=2 && line[len-1]=='\n' && line[len-2]=='\\') { len-=2; if(!fgets(line+len,(int)(lcap-len),f)) break; len=strlen(line); }
        char *p=line; while(*p && isspace((unsigned char)*p)) p++; if(*p=='\0'||*p=='#') continue;
        if (*p=='.') {
            if (cur_out>=0){ uint64_t fm=(cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL); n->tt[cur_out]=has_on?(cur_on&fm):(has_off?((~cur_off)&fm):0ULL); cur_out=-1; }
            if (strncmp(p,".exdc",5)==0){in_exdc=1;continue;} if (in_exdc) continue;
            if (strncmp(p,".model",6)==0){ char *t=strtok(p+6," \t\r\n"); if(t) strncpy(n->model,t,120); }
            else if (strncmp(p,".inputs",7)==0) { for(char *t=strtok(p+7," \t\r\n");t;t=strtok(NULL," \t\r\n")){ int id=cnet_id(n,t); if(!n->is_pi[id]){n->is_pi[id]=1;n->pis=(int*)realloc(n->pis,(size_t)(n->n_pi+1)*sizeof(int));n->pis[n->n_pi++]=id;} } }
            else if (strncmp(p,".outputs",8)==0) { for(char *t=strtok(p+8," \t\r\n");t;t=strtok(NULL," \t\r\n")){ int id=cnet_id(n,t); n->is_po[id]=1; n->pos=(int*)realloc(n->pos,(size_t)(n->n_po+1)*sizeof(int)); n->pos[n->n_po++]=id; } }
            else if (strncmp(p,".names",6)==0) { int toks[16],nt=0; for(char *t=strtok(p+6," \t\r\n");t&&nt<16;t=strtok(NULL," \t\r\n")) toks[nt++]=cnet_id(n,t); if(nt>=1&&nt-1<=6){ cur_out=toks[nt-1]; cur_k=nt-1; n->has_lut[cur_out]=1; n->k[cur_out]=cur_k; for(int j=0;j<cur_k;j++) n->ins[cur_out*6+j]=toks[j]; cur_on=0;cur_off=0;has_on=0;has_off=0; } }
            else if (strncmp(p,".end",4)==0) break;
        } else if (!in_exdc && cur_out>=0) {
            char *t1=strtok(p," \t\r\n"), *t2=strtok(NULL," \t\r\n");
            if (cur_k==0){ if(t1&&t1[0]=='1'){cur_on=1;has_on=1;} else if(t1&&t1[0]=='0'){cur_off=1;has_off=1;} }
            else if (t1&&t2){ uint64_t m=(cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL); for(int j=0;j<cur_k;j++){ if(t1[j]=='1') m&=BASE6[j]; else if(t1[j]=='0') m&=~BASE6[j]; } if(t2[0]=='1'){cur_on|=m;has_on=1;} else if(t2[0]=='0'){cur_off|=m;has_off=1;} }
        }
    }
    if (cur_out>=0){ uint64_t fm=(cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL); n->tt[cur_out]=has_on?(cur_on&fm):(has_off?((~cur_off)&fm):0ULL); }
    free(line); fclose(f); return 0;
}

static int cnet_rebuild(CNet *n) {
    int nv = n->stab.count;
    cnet_grow(n, nv + 16);
    free(n->topo); free(n->fo_off); free(n->fo_list);
    memset(n->fo, 0, (size_t)nv * sizeof(int));
    memset(n->arr, 0, (size_t)nv * sizeof(int));
    for (int u = 0; u < nv; u++) n->topo_idx[u] = -1;
    n->topo = (int *)malloc((size_t)nv * sizeof(int));

    uint8_t *live = (uint8_t *)calloc((size_t)nv, 1);
    int *q = (int *)malloc((size_t)nv * sizeof(int)), qt = 0;
    for (int i = 0; i < n->n_po; i++) { int id = n->pos[i]; if (!live[id]) { live[id] = 1; q[qt++] = id; } }
    for (int qh = 0; qh < qt; qh++) {
        int u = q[qh];
        if (n->has_lut[u]) for (int j = 0; j < n->k[u]; j++) { int w = n->ins[u*6+j]; if (!live[w]) { live[w] = 1; q[qt++] = w; } }
    }
    for (int u = 0; u < nv; u++) if (!live[u]) n->has_lut[u] = 0;

    int *indeg = (int *)calloc((size_t)nv, sizeof(int)), tot_e = 0;
    for (int u = 0; u < nv; u++) if (n->has_lut[u]) for (int j = 0; j < n->k[u]; j++) {
        int w = n->ins[u*6+j]; n->fo[w]++; tot_e++; if (n->has_lut[w]) indeg[u]++;
    }
    n->fo_off = (int *)malloc((size_t)(nv + 1) * sizeof(int));
    n->fo_list = (int *)malloc((size_t)(tot_e + 1) * sizeof(int));
    int *cf = (int *)calloc((size_t)nv, sizeof(int));
    n->fo_off[0] = 0; for (int u = 0; u < nv; u++) n->fo_off[u+1] = n->fo_off[u] + n->fo[u];
    for (int u = 0; u < nv; u++) if (n->has_lut[u]) for (int j = 0; j < n->k[u]; j++) {
        int w = n->ins[u*6+j]; n->fo_list[n->fo_off[w] + cf[w]++] = u;
    }
    free(cf);

    int qh = 0; qt = 0; n->n_topo = 0;
    for (int u = 0; u < nv; u++) if (n->has_lut[u] && indeg[u] == 0) q[qt++] = u;
    while (qh < qt) {
        int u = q[qh++];
        n->topo_idx[u] = n->n_topo;
        n->topo[n->n_topo++] = u;
        int ma = 0; for (int j = 0; j < n->k[u]; j++) if (n->arr[n->ins[u*6+j]] > ma) ma = n->arr[n->ins[u*6+j]];
        n->arr[u] = is_real_lut(n, u) ? (ma + 1) : ma;
        for (int idx = n->fo_off[u]; idx < n->fo_off[u+1]; idx++) { int v = n->fo_list[idx]; if (--indeg[v] == 0) q[qt++] = v; }
    }
    int n_live = 0; for (int u = 0; u < nv; u++) if (n->has_lut[u]) n_live++;
    free(live); free(q); free(indeg);
    if (n->n_topo != n_live) return -1;
    int ml = 0; for (int i = 0; i < n->n_po; i++) if (n->arr[n->pos[i]] > ml) ml = n->arr[n->pos[i]];
    n->max_lev = ml;
    for (int u = 0; u < nv; u++) n->req[u] = ml;
    for (int i = n->n_topo - 1; i >= 0; i--) {
        int u = n->topo[i], ru = n->req[u], cost = is_real_lut(n, u) ? 1 : 0;
        for (int j = 0; j < n->k[u]; j++) { int w = n->ins[u*6+j]; if (ru - cost < n->req[w]) n->req[w] = ru - cost; }
    }
    return 0;
}

static void cnet_counts(const CNet *n, int *plut, int *pedge) {
    int nl = 0, ne = 0;
    for (int i = 0; i < n->n_topo; i++) { int u = n->topo[i]; if (is_real_lut(n, u)) { nl++; ne += n->k[u]; } }
    *plut = nl; *pedge = ne;
}

static void cnet_write_blif(const CNet *n, const char *path) {
    FILE *f = fopen(path, "w"); if (!f) return;
    fprintf(f, ".model %s\n.inputs", n->model);
    for (int i = 0; i < n->n_pi; i++) fprintf(f, " %s", n->stab.names[n->pis[i]]);
    fprintf(f, "\n.outputs");
    for (int i = 0; i < n->n_po; i++) fprintf(f, " %s", n->stab.names[n->pos[i]]);
    fprintf(f, "\n");
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i], k = n->k[u]; uint64_t tt = n->tt[u];
        fprintf(f, ".names"); for (int j = 0; j < k; j++) fprintf(f, " %s", n->stab.names[n->ins[u*6+j]]); fprintf(f, " %s\n", n->stab.names[u]);
        if (k == 0) { if (tt & 1ULL) fprintf(f, "1\n"); continue; }
        uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL); tt &= fm;
        if (tt == 0ULL) continue;
        if (tt == fm) { for (int j = 0; j < k; j++) fputc('-', f); fprintf(f, " 1\n"); continue; }
        Cube6 c1[128], c0[128]; int n1 = 0, n0 = 0;
        isop_rec6(k, tt, tt, k - 1, c1, &n1); isop_rec6(k, (~tt) & fm, (~tt) & fm, k - 1, c0, &n0);
        Cube6 *cs = (n0 < n1) ? c0 : c1; int nc = (n0 < n1) ? n0 : n1; char oc = (n0 < n1) ? '0' : '1';
        for (int c = 0; c < nc; c++) { for (int j = 0; j < k; j++) fputc(cs[c].lit[j]==0?'0':(cs[c].lit[j]==1?'1':'-'), f); fprintf(f, " %c\n", oc); }
    }
    fprintf(f, ".end\n"); fclose(f);
}

static inline int find_in(const int *arr, int n, int x) {
    for (int i = 0; i < n; i++) if (arr[i] == x) return i;
    return -1;
}
static inline int add_uniq(int *arr, int *n, int max_n, int x) {
    int p = find_in(arr, *n, x); if (p >= 0) return p;
    if (*n >= max_n) return -1;
    arr[*n] = x; return (*n)++;
}

/* =========================================================================
 * 64-vertex Parity Union-Find for Exact Shared-Helper Multi-Output Synthesis
 * ========================================================================= */
typedef struct {
    int p[64];
    uint8_t d[64]; /* parity to parent: 0=same, 1=diff */
} ParUF;

static void puf_init(ParUF *u, int n) {
    for (int i = 0; i < n; i++) { u->p[i] = i; u->d[i] = 0; }
}
static int puf_find(ParUF *u, int x, uint8_t *par) {
    uint8_t acc = 0;
    while (u->p[x] != x) { acc ^= u->d[x]; x = u->p[x]; }
    *par = acc;
    return x;
}
static int puf_union(ParUF *u, int x, int y, uint8_t rel) {
    uint8_t px, py;
    int rx = puf_find(u, x, &px);
    int ry = puf_find(u, y, &py);
    if (rx == ry) return ((px ^ py) == rel) ? 1 : 0;
    u->p[ry] = rx;
    u->d[ry] = (uint8_t)(px ^ py ^ rel);
    return 1;
}

/* =========================================================================
 * Helper: Exact 1-Output 2-LUT Shared-Set Decomposition (|S| <= 11)
 * Given F[0..(1<<ns)-1] (bit-packed in uint8_t F[2048]) on leaves S[0..ns-1],
 * finds w(BS) (|BS|<=6) + z(w, SS, FS) (1+|SS|+|FS|<=6) with arr_z_new <= max_arr_z (if depth_mode).
 * Returns:
 *   2 if 1-LUT collapse found (z_ins, z_k, z_tt only; w_k = 0!)
 *   1 if 2-LUT collapse found (w_ins, w_k, w_tt + z_ins, z_k, z_tt)
 *   0 if none found.
 * ========================================================================= */
typedef struct {
    int w_k, w_ins[6]; uint64_t w_tt;
    int z_k, z_ins[6]; uint64_t z_tt;
    int edges;
} Decomp2;

static int solve_1out_2lut(const CNet *n, const int *S, int ns, const uint8_t *F,
                           int depth_mode, int max_arr_z, Decomp2 *best) {
    int rows = 1 << ns;
    /* Step 0: Trim unused leaves */
    int act[12], na = 0;
    for (int i = 0; i < ns; i++) {
        int dep = 0;
        for (int r = 0; r < rows; r++) if (!(r & (1 << i)) && F[r] != F[r | (1 << i)]) { dep = 1; break; }
        if (dep) act[na++] = i;
    }
    /* Case A: Direct 1-LUT collapse (na <= 6)! */
    if (na <= 6) {
        int ma = 0;
        for (int i = 0; i < na; i++) if (n->arr[S[act[i]]] > ma) ma = n->arr[S[act[i]]];
        int az = (na > 0) ? (ma + 1) : 0;
        if (!depth_mode || az <= max_arr_z) {
            uint64_t tt = 0ULL;
            int ar = 1 << na;
            for (int m = 0; m < ar; m++) {
                int r = 0; for (int i = 0; i < na; i++) if ((m >> i) & 1) r |= (1 << act[i]);
                if (F[r]) tt |= (1ULL << m);
            }
            best->w_k = 0; best->w_tt = 0;
            best->z_k = na; for (int i = 0; i < na; i++) best->z_ins[i] = S[act[i]];
            best->z_tt = tt;
            trim_lut(&best->z_k, best->z_ins, &best->z_tt);
            best->edges = best->z_k;
            return 2;
        }
    }
    if (na > 11) return 0;

    /* Compact F onto active variables aF[0..(1<<na)-1] */
    uint8_t aF[2048];
    int aS[12];
    for (int i = 0; i < na; i++) aS[i] = S[act[i]];
    int arows = 1 << na;
    for (int m = 0; m < arows; m++) {
        int r = 0; for (int i = 0; i < na; i++) if ((m >> i) & 1) r |= (1 << act[i]);
        aF[m] = F[r];
    }

    int found = 0;
    int best_edge = 999;
    int full_mask = (1 << na) - 1;
    int min_bs = na - 5; if (min_bs < 2) min_bs = 2;
    int max_bs = (na < 6) ? na : 6;

    /* Enumerate candidate BS masks (all subsets of size min_bs..max_bs; for na<=11, at most ~1000 masks) */
    for (int bs_mask = 0; bs_mask <= full_mask; bs_mask++) {
        int p = __builtin_popcount((unsigned)bs_mask);
        if (p < min_bs || p > max_bs) continue;
        int fs_mask = full_mask ^ bs_mask;
        int q = na - p; /* guaranteed <= 5 */

        int bs_idx[6], fs_idx[6], bi = 0, fi = 0;
        int max_arr_bs = 0, max_arr_fs = 0;
        for (int i = 0; i < na; i++) {
            if ((bs_mask >> i) & 1) { bs_idx[bi++] = i; if (n->arr[aS[i]] > max_arr_bs) max_arr_bs = n->arr[aS[i]]; }
            else { fs_idx[fi++] = i; if (n->arr[aS[i]] > max_arr_fs) max_arr_fs = n->arr[aS[i]]; }
        }
        int arr_w = max_arr_bs + 1;
        int arr_z_base = (arr_w > max_arr_fs ? arr_w : max_arr_fs) + 1;
        if (depth_mode && arr_z_base > max_arr_z) continue;

        /* Build cofactor signature for each b in 0..(1<<p)-1 as uint32_t over FS (q<=5 => <=32 bits) */
        uint32_t cof[64];
        int nb = 1 << p, nq = 1 << q;
        for (int b = 0; b < nb; b++) {
            int base_m = 0;
            for (int j = 0; j < p; j++) if ((b >> j) & 1) base_m |= (1 << bs_idx[j]);
            uint32_t sig = 0U;
            for (int f = 0; f < nq; f++) {
                int m = base_m;
                for (int j = 0; j < q; j++) if ((f >> j) & 1) m |= (1 << fs_idx[j]);
                if (aF[m]) sig |= (1U << f);
            }
            cof[b] = sig;
        }

        /* Try SS subsets of bs_idx with |SS| <= 5 - q (SS = empty first, then size 1, size 2) */
        int max_ss = 5 - q;
        if (max_ss > 2) max_ss = 2; /* size 0, 1, 2 covers virtually all non-disjoint ACD cleanly */
        int ss_sub_list[32], n_ss_cand = 0;
        ss_sub_list[n_ss_cand++] = 0;
        if (max_ss >= 1) for (int a = 0; a < p; a++) ss_sub_list[n_ss_cand++] = (1 << a);
        if (max_ss >= 2) for (int a = 0; a < p; a++) for (int b = a + 1; b < p; b++)
            if (n_ss_cand < 32) ss_sub_list[n_ss_cand++] = (1 << a) | (1 << b);

        for (int si = 0; si < n_ss_cand; si++) {
            int ssm = ss_sub_list[si]; /* bitmask in 0..p-1 */
            int r_ss = __builtin_popcount((unsigned)ssm);
            int cur_edge = p + 1 + r_ss + q;
            if (found && cur_edge >= best_edge) continue;

            int ss_pos[4], sp = 0;
            for (int j = 0; j < p; j++) if ((ssm >> j) & 1) ss_pos[sp++] = j;
            int n_ss = 1 << r_ss;
            uint32_t c0[4], c1[4];
            int ok = 1;
            uint64_t tt_w = 0ULL;

            for (int sv = 0; sv < n_ss; sv++) {
                int has0 = 0, has1 = 0;
                uint32_t s0 = 0, s1 = 0;
                for (int b = 0; b < nb; b++) {
                    int bv = 0; for (int j = 0; j < r_ss; j++) if ((b >> ss_pos[j]) & 1) bv |= (1 << j);
                    if (bv != sv) continue;
                    uint32_t sig = cof[b];
                    if (!has0) { has0 = 1; s0 = sig; }
                    else if (sig == s0) { /* w bit = 0 */ }
                    else if (!has1) { has1 = 1; s1 = sig; tt_w |= (1ULL << b); }
                    else if (sig == s1) { tt_w |= (1ULL << b); }
                    else { ok = 0; break; }
                }
                if (!ok) break;
                c0[sv] = s0;
                c1[sv] = has1 ? s1 : s0;
            }
            if (!ok) continue;

            /* Build w(BS) and z(w, SS, FS) */
            Decomp2 cand;
            cand.w_k = p; for (int j = 0; j < p; j++) cand.w_ins[j] = aS[bs_idx[j]];
            cand.w_tt = tt_w;
            trim_lut(&cand.w_k, cand.w_ins, &cand.w_tt);

            cand.z_k = 0;
            cand.z_ins[cand.z_k++] = -999; /* placeholder for w */
            for (int j = 0; j < r_ss; j++) cand.z_ins[cand.z_k++] = aS[bs_idx[ss_pos[j]]];
            for (int j = 0; j < q; j++) cand.z_ins[cand.z_k++] = aS[fs_idx[j]];
            uint64_t tt_z = 0ULL;
            int zr = 1 << cand.z_k;
            for (int zm = 0; zm < zr; zm++) {
                int wv = zm & 1;
                int sv = (zm >> 1) & ((1 << r_ss) - 1);
                int fv = zm >> (1 + r_ss);
                uint32_t sig = wv ? c1[sv] : c0[sv];
                if ((sig >> fv) & 1U) tt_z |= (1ULL << zm);
            }
            cand.z_tt = tt_z;
            /* Verify exactness on all arows before trimming */
            int ver_ok = 1;
            for (int m = 0; m < arows; m++) {
                int wm = 0;
                for (int j = 0; j < cand.w_k; j++) {
                    int pos = find_in(aS, na, cand.w_ins[j]);
                    if ((m >> pos) & 1) wm |= (1 << j);
                }
                int wv = (int)((cand.w_tt >> wm) & 1ULL);
                int zm = wv;
                for (int j = 0; j < r_ss; j++) if ((m >> bs_idx[ss_pos[j]]) & 1) zm |= (1 << (1 + j));
                for (int j = 0; j < q; j++) if ((m >> fs_idx[j]) & 1) zm |= (1 << (1 + r_ss + j));
                int zv = (int)((cand.z_tt >> zm) & 1ULL);
                if (zv != (int)aF[m]) { ver_ok = 0; break; }
            }
            if (!ver_ok) continue;

            trim_lut(&cand.z_k, cand.z_ins, &cand.z_tt);
            /* Re-check depth with trimmed inputs */
            if (depth_mode) {
                int aw = 0; for (int j = 0; j < cand.w_k; j++) if (n->arr[cand.w_ins[j]] > aw) aw = n->arr[cand.w_ins[j]];
                if (cand.w_k > 0 && !(cand.w_k == 1 && cand.w_tt == 2ULL)) aw++;
                int az = 0;
                for (int j = 0; j < cand.z_k; j++) {
                    int a = (cand.z_ins[j] == -999) ? aw : n->arr[cand.z_ins[j]];
                    if (a > az) az = a;
                }
                if (cand.z_k > 0 && !(cand.z_k == 1 && cand.z_tt == 2ULL)) az++;
                if (az > max_arr_z) continue;
            }
            int te = cand.w_k + cand.z_k;
            if (!found || te < best_edge) {
                found = 1; best_edge = te; cand.edges = te; *best = cand;
            }
        }
    }
    return found;
}

/* =========================================================================
 * Helper: Exact 2-Output Shared-Helper eSLIM Solver (64-Vertex Parity UF)
 * Given F1, F2 on joint leaves S[0..ns-1] (ns <= 11), with s1_mask, s2_mask
 * indicating which leaves F1 / F2 actually depend on.
 * Requires every leaf in BS to satisfy topo_idx[s] < min_topo_z (100% acyclic!).
 * ========================================================================= */
typedef struct {
    int w_k, w_ins[6]; uint64_t w_tt;
    int z1_k, z1_ins[6]; uint64_t z1_tt;
    int z2_k, z2_ins[6]; uint64_t z2_tt;
    int edges;
} DecompMO;

static int solve_2out_eslim(const CNet *n, const int *S, int ns,
                            const uint8_t *F1, const uint8_t *F2,
                            int min_topo_z, int depth_mode, int max_arr_z1, int max_arr_z2,
                            DecompMO *best) {
    int rows = 1 << ns;
    int s1_mask = 0, s2_mask = 0;
    for (int i = 0; i < ns; i++) {
        for (int r = 0; r < rows; r++) if (!(r & (1 << i))) {
            if (F1[r] != F1[r | (1 << i)]) { s1_mask |= (1 << i); break; }
        }
        for (int r = 0; r < rows; r++) if (!(r & (1 << i))) {
            if (F2[r] != F2[r | (1 << i)]) { s2_mask |= (1 << i); break; }
        }
    }
    int used_mask = s1_mask | s2_mask;
    int act[12], na = 0;
    for (int i = 0; i < ns; i++) if ((used_mask >> i) & 1) act[na++] = i;
    if (na > 11) return 0;

    int aS[12], a1_mask = 0, a2_mask = 0, elig_bs_mask = 0;
    for (int i = 0; i < na; i++) {
        aS[i] = S[act[i]];
        if ((s1_mask >> act[i]) & 1) a1_mask |= (1 << i);
        if ((s2_mask >> act[i]) & 1) a2_mask |= (1 << i);
        if (n->topo_idx[aS[i]] < min_topo_z) elig_bs_mask |= (1 << i);
    }
    int arows = 1 << na;
    uint8_t aF1[2048], aF2[2048];
    for (int m = 0; m < arows; m++) {
        int r = 0; for (int i = 0; i < na; i++) if ((m >> i) & 1) r |= (1 << act[i]);
        aF1[m] = F1[r]; aF2[m] = F2[r];
    }

    /* Trivial 2-LUT collapse check: both z1 and z2 fit directly in <= 6 inputs without any helper w! */
    int k1 = __builtin_popcount((unsigned)a1_mask), k2 = __builtin_popcount((unsigned)a2_mask);
    if (k1 <= 6 && k2 <= 6) {
        int ma1 = 0, ma2 = 0;
        for (int i = 0; i < na; i++) {
            if ((a1_mask >> i) & 1) if (n->arr[aS[i]] > ma1) ma1 = n->arr[aS[i]];
            if ((a2_mask >> i) & 1) if (n->arr[aS[i]] > ma2) ma2 = n->arr[aS[i]];
        }
        int az1 = k1 ? (ma1 + 1) : 0, az2 = k2 ? (ma2 + 1) : 0;
        if (!depth_mode || (az1 <= max_arr_z1 && az2 <= max_arr_z2)) {
            best->w_k = 0; best->w_tt = 0;
            best->z1_k = 0; best->z2_k = 0;
            int idx1[6], idx2[6];
            for (int i = 0; i < na; i++) {
                if ((a1_mask >> i) & 1) { idx1[best->z1_k] = i; best->z1_ins[best->z1_k++] = aS[i]; }
                if ((a2_mask >> i) & 1) { idx2[best->z2_k] = i; best->z2_ins[best->z2_k++] = aS[i]; }
            }
            best->z1_tt = 0; best->z2_tt = 0;
            for (int m = 0; m < (1 << k1); m++) { int r = 0; for (int j = 0; j < k1; j++) if ((m >> j) & 1) r |= (1 << idx1[j]); if (aF1[r]) best->z1_tt |= (1ULL << m); }
            for (int m = 0; m < (1 << k2); m++) { int r = 0; for (int j = 0; j < k2; j++) if ((m >> j) & 1) r |= (1 << idx2[j]); if (aF2[r]) best->z2_tt |= (1ULL << m); }
            trim_lut(&best->z1_k, best->z1_ins, &best->z1_tt);
            trim_lut(&best->z2_k, best->z2_ins, &best->z2_tt);
            best->edges = best->z1_k + best->z2_k;
            return 2;
        }
    }

    int found = 0, best_edge = 999;
    int full_mask = (1 << na) - 1;
    int max_bs = (na < 6) ? na : 6;

    /* Enumerate BS \subseteq elig_bs_mask with 2 <= |BS| <= max_bs and |a1 \ BS| <= 5, |a2 \ BS| <= 5 */
    for (int bs_mask = 0; bs_mask <= full_mask; bs_mask++) {
        if ((bs_mask & ~elig_bs_mask) != 0) continue;
        int p = __builtin_popcount((unsigned)bs_mask);
        if (p < 2 || p > max_bs) continue;
        int fs1_mask = a1_mask & ~bs_mask;
        int fs2_mask = a2_mask & ~bs_mask;
        int q1 = __builtin_popcount((unsigned)fs1_mask);
        int q2 = __builtin_popcount((unsigned)fs2_mask);
        if (q1 > 5 || q2 > 5) continue;

        int bs_idx[6], fs1_idx[6], fs2_idx[6];
        int bi = 0, f1i = 0, f2i = 0;
        int ma_bs = 0, ma_f1 = 0, ma_f2 = 0;
        for (int i = 0; i < na; i++) {
            if ((bs_mask >> i) & 1) { bs_idx[bi++] = i; if (n->arr[aS[i]] > ma_bs) ma_bs = n->arr[aS[i]]; }
            if ((fs1_mask >> i) & 1) { fs1_idx[f1i++] = i; if (n->arr[aS[i]] > ma_f1) ma_f1 = n->arr[aS[i]]; }
            if ((fs2_mask >> i) & 1) { fs2_idx[f2i++] = i; if (n->arr[aS[i]] > ma_f2) ma_f2 = n->arr[aS[i]]; }
        }
        int arr_w = ma_bs + 1;
        int az1_min = (arr_w > ma_f1 ? arr_w : ma_f1) + 1;
        int az2_min = (arr_w > ma_f2 ? arr_w : ma_f2) + 1;
        if (depth_mode && (az1_min > max_arr_z1 || az2_min > max_arr_z2)) continue;

        /* Precompute cofactor signatures for z1 (on FS1) and z2 (on FS2) for each b in 0..nb-1 */
        int nb = 1 << p, nq1 = 1 << q1, nq2 = 1 << q2;
        uint32_t cof1[64], cof2[64];
        for (int b = 0; b < nb; b++) {
            int bm = 0; for (int j = 0; j < p; j++) if ((b >> j) & 1) bm |= (1 << bs_idx[j]);
            uint32_t s1 = 0U, s2 = 0U;
            for (int f = 0; f < nq1; f++) {
                int m = bm; for (int j = 0; j < q1; j++) if ((f >> j) & 1) m |= (1 << fs1_idx[j]);
                if (aF1[m]) s1 |= (1U << f);
            }
            for (int f = 0; f < nq2; f++) {
                int m = bm; for (int j = 0; j < q2; j++) if ((f >> j) & 1) m |= (1 << fs2_idx[j]);
                if (aF2[m]) s2 |= (1U << f);
            }
            cof1[b] = s1; cof2[b] = s2;
        }

        /* Candidate SS1 (size 0 or 1, <= 5-q1) and SS2 (size 0 or 1, <= 5-q2) */
        int ss1_list[8], n_ss1 = 0; ss1_list[n_ss1++] = 0;
        if (5 - q1 >= 1) for (int a = 0; a < p; a++) if ((a1_mask >> bs_idx[a]) & 1) ss1_list[n_ss1++] = (1 << a);
        int ss2_list[8], n_ss2 = 0; ss2_list[n_ss2++] = 0;
        if (5 - q2 >= 1) for (int a = 0; a < p; a++) if ((a2_mask >> bs_idx[a]) & 1) ss2_list[n_ss2++] = (1 << a);

        for (int i1 = 0; i1 < n_ss1; i1++) {
            int ssm1 = ss1_list[i1];
            int r1 = __builtin_popcount((unsigned)ssm1);
            int sp1[2], t1 = 0; for (int j = 0; j < p; j++) if ((ssm1 >> j) & 1) sp1[t1++] = j;
            /* Pre-check z1 fibers alone first! */
            ParUF uf1; puf_init(&uf1, nb);
            int ok1 = 1;
            int n_sv1 = 1 << r1;
            uint32_t c1A[2], c1B[2]; int rep1A[2], rep1B[2];
            for (int sv = 0; sv < n_sv1 && ok1; sv++) {
                int hA = 0, hB = 0; rep1A[sv] = -1; rep1B[sv] = -1;
                for (int b = 0; b < nb; b++) {
                    int bv = (r1 && ((b >> sp1[0]) & 1)) ? 1 : 0;
                    if (bv != sv) continue;
                    uint32_t sig = cof1[b];
                    if (!hA) { hA = 1; c1A[sv] = sig; rep1A[sv] = b; }
                    else if (sig == c1A[sv]) { if (!puf_union(&uf1, b, rep1A[sv], 0)) { ok1 = 0; break; } }
                    else if (!hB) { hB = 1; c1B[sv] = sig; rep1B[sv] = b; if (!puf_union(&uf1, rep1A[sv], b, 1)) { ok1 = 0; break; } }
                    else if (sig == c1B[sv]) { if (!puf_union(&uf1, b, rep1B[sv], 0)) { ok1 = 0; break; } }
                    else { ok1 = 0; break; }
                }
            }
            if (!ok1) continue;

            for (int i2 = 0; i2 < n_ss2; i2++) {
                int ssm2 = ss2_list[i2];
                int r2 = __builtin_popcount((unsigned)ssm2);
                int cur_edge = p + (1 + r1 + q1) + (1 + r2 + q2);
                if (found && cur_edge >= best_edge) continue;

                int sp2[2], t2 = 0; for (int j = 0; j < p; j++) if ((ssm2 >> j) & 1) sp2[t2++] = j;
                ParUF uf = uf1; /* copy z1 constraints, now add z2 constraints! */
                int ok2 = 1;
                int n_sv2 = 1 << r2;
                uint32_t c2A[2], c2B[2]; int rep2A[2], rep2B[2];
                for (int sv = 0; sv < n_sv2 && ok2; sv++) {
                    int hA = 0, hB = 0; rep2A[sv] = -1; rep2B[sv] = -1;
                    for (int b = 0; b < nb; b++) {
                        int bv = (r2 && ((b >> sp2[0]) & 1)) ? 1 : 0;
                        if (bv != sv) continue;
                        uint32_t sig = cof2[b];
                        if (!hA) { hA = 1; c2A[sv] = sig; rep2A[sv] = b; }
                        else if (sig == c2A[sv]) { if (!puf_union(&uf, b, rep2A[sv], 0)) { ok2 = 0; break; } }
                        else if (!hB) { hB = 1; c2B[sv] = sig; rep2B[sv] = b; if (!puf_union(&uf, rep2A[sv], b, 1)) { ok2 = 0; break; } }
                        else if (sig == c2B[sv]) { if (!puf_union(&uf, b, rep2B[sv], 0)) { ok2 = 0; break; } }
                        else { ok2 = 0; break; }
                    }
                }
                if (!ok2) continue;

                /* EXACT BIPARTITE SOLUTION FOUND! Extract w(BS) truth table */
                uint64_t tt_w = 0ULL;
                uint8_t col[64];
                for (int b = 0; b < nb; b++) {
                    uint8_t par; puf_find(&uf, b, &par);
                    col[b] = par;
                    if (par) tt_w |= (1ULL << b);
                }

                /* Reconstruct z1(w, SS1, FS1) and z2(w, SS2, FS2) */
                DecompMO cand;
                cand.w_k = p; for (int j = 0; j < p; j++) cand.w_ins[j] = aS[bs_idx[j]];
                cand.w_tt = tt_w;
                trim_lut(&cand.w_k, cand.w_ins, &cand.w_tt);

                cand.z1_k = 0; cand.z1_ins[cand.z1_k++] = -999;
                if (r1) cand.z1_ins[cand.z1_k++] = aS[bs_idx[sp1[0]]];
                for (int j = 0; j < q1; j++) cand.z1_ins[cand.z1_k++] = aS[fs1_idx[j]];
                uint64_t ttz1 = 0ULL;
                for (int sv = 0; sv < n_sv1; sv++) {
                    uint32_t s_w0 = c1A[sv], s_w1 = c1A[sv];
                    if (rep1A[sv] >= 0) { if (col[rep1A[sv]] == 0) s_w0 = c1A[sv]; else s_w1 = c1A[sv]; }
                    if (rep1B[sv] >= 0) { if (col[rep1B[sv]] == 0) s_w0 = c1B[sv]; else s_w1 = c1B[sv]; }
                    else { s_w0 = s_w1 = c1A[sv]; }
                    for (int fv = 0; fv < nq1; fv++) {
                        int m0 = 0 | (sv << 1) | (fv << (1 + r1));
                        int m1 = 1 | (sv << 1) | (fv << (1 + r1));
                        if ((s_w0 >> fv) & 1U) ttz1 |= (1ULL << m0);
                        if ((s_w1 >> fv) & 1U) ttz1 |= (1ULL << m1);
                    }
                }
                cand.z1_tt = ttz1;

                cand.z2_k = 0; cand.z2_ins[cand.z2_k++] = -999;
                if (r2) cand.z2_ins[cand.z2_k++] = aS[bs_idx[sp2[0]]];
                for (int j = 0; j < q2; j++) cand.z2_ins[cand.z2_k++] = aS[fs2_idx[j]];
                uint64_t ttz2 = 0ULL;
                for (int sv = 0; sv < n_sv2; sv++) {
                    uint32_t s_w0 = c2A[sv], s_w1 = c2A[sv];
                    if (rep2A[sv] >= 0) { if (col[rep2A[sv]] == 0) s_w0 = c2A[sv]; else s_w1 = c2A[sv]; }
                    if (rep2B[sv] >= 0) { if (col[rep2B[sv]] == 0) s_w0 = c2B[sv]; else s_w1 = c2B[sv]; }
                    else { s_w0 = s_w1 = c2A[sv]; }
                    for (int fv = 0; fv < nq2; fv++) {
                        int m0 = 0 | (sv << 1) | (fv << (1 + r2));
                        int m1 = 1 | (sv << 1) | (fv << (1 + r2));
                        if ((s_w0 >> fv) & 1U) ttz2 |= (1ULL << m0);
                        if ((s_w1 >> fv) & 1U) ttz2 |= (1ULL << m1);
                    }
                }
                cand.z2_tt = ttz2;

                /* EXACT SELF-VERIFICATION ON ALL 2^na ROWS! */
                int ver_ok = 1;
                for (int m = 0; m < arows; m++) {
                    int wm = 0;
                    for (int j = 0; j < cand.w_k; j++) {
                        int pos = find_in(aS, na, cand.w_ins[j]);
                        if ((m >> pos) & 1) wm |= (1 << j);
                    }
                    int wv = (int)((cand.w_tt >> wm) & 1ULL);
                    int m1 = wv;
                    if (r1 && ((m >> bs_idx[sp1[0]]) & 1)) m1 |= 2;
                    for (int j = 0; j < q1; j++) if ((m >> fs1_idx[j]) & 1) m1 |= (1 << (1 + r1 + j));
                    if ((int)((cand.z1_tt >> m1) & 1ULL) != (int)aF1[m]) { ver_ok = 0; break; }

                    int m2 = wv;
                    if (r2 && ((m >> bs_idx[sp2[0]]) & 1)) m2 |= 2;
                    for (int j = 0; j < q2; j++) if ((m >> fs2_idx[j]) & 1) m2 |= (1 << (1 + r2 + j));
                    if ((int)((cand.z2_tt >> m2) & 1ULL) != (int)aF2[m]) { ver_ok = 0; break; }
                }
                if (!ver_ok) continue;

                trim_lut(&cand.z1_k, cand.z1_ins, &cand.z1_tt);
                trim_lut(&cand.z2_k, cand.z2_ins, &cand.z2_tt);
                /* Check if w is actually used by z1 or z2 */
                int uses_w = (find_in(cand.z1_ins, cand.z1_k, -999) >= 0) || (find_in(cand.z2_ins, cand.z2_k, -999) >= 0);
                if (!uses_w) cand.w_k = 0;

                if (depth_mode) {
                    int aw = 0;
                    if (uses_w) {
                        for (int j = 0; j < cand.w_k; j++) if (n->arr[cand.w_ins[j]] > aw) aw = n->arr[cand.w_ins[j]];
                        if (cand.w_k > 0 && !(cand.w_k == 1 && cand.w_tt == 2ULL)) aw++;
                    }
                    int az1 = 0, az2 = 0;
                    for (int j = 0; j < cand.z1_k; j++) { int a = (cand.z1_ins[j] == -999) ? aw : n->arr[cand.z1_ins[j]]; if (a > az1) az1 = a; }
                    if (cand.z1_k > 0 && !(cand.z1_k == 1 && cand.z1_tt == 2ULL)) az1++;
                    for (int j = 0; j < cand.z2_k; j++) { int a = (cand.z2_ins[j] == -999) ? aw : n->arr[cand.z2_ins[j]]; if (a > az2) az2 = a; }
                    if (cand.z2_k > 0 && !(cand.z2_k == 1 && cand.z2_tt == 2ULL)) az2++;
                    if (az1 > max_arr_z1 || az2 > max_arr_z2) continue;
                }
                int te = (uses_w ? cand.w_k : 0) + cand.z1_k + cand.z2_k;
                if (!found || te < best_edge) {
                    found = 1; best_edge = te; cand.edges = te; *best = cand;
                }
            }
        }
    }
    return found;
}

/* =========================================================================
 * Helper: Evaluate a small sub-DAG (up to 6 internal nodes) on leaves S[0..ns-1]
 * internal nodes MUST be in topological order!
 * ========================================================================= */
static int eval_cone_nodes(const CNet *n, const int *nodes, int nn, const int *S, int ns, uint8_t **outs) {
    int rows = 1 << ns;
    int in_src[8][6]; /* >=0: leaf index, <0: -(internal_idx + 1) */
    for (int i = 0; i < nn; i++) {
        int u = nodes[i];
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6+j];
            int pi = find_in(nodes, i, w);
            if (pi >= 0) in_src[i][j] = -(pi + 1);
            else {
                int pl = find_in(S, ns, w);
                if (pl < 0) return -1;
                in_src[i][j] = pl;
            }
        }
    }
    uint8_t val[8];
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < nn; i++) {
            int u = nodes[i], m = 0;
            for (int j = 0; j < n->k[u]; j++) {
                int s = in_src[i][j];
                int b = (s >= 0) ? ((r >> s) & 1) : val[-(s + 1)];
                if (b) m |= (1 << j);
            }
            val[i] = (uint8_t)((n->tt[u] >> m) & 1ULL);
            if (outs[i]) outs[i][r] = val[i];
        }
    }
    return 0;
}

/* =========================================================================
 * PASS 11A: Exact 3-LUT -> 2-LUT (or 1-LUT) Shared-Set Diamond/Chain/Triangle Collapse
 * ========================================================================= */
static int pass_11a_3to2(CNet *n, int depth_mode, int *st_3to2, int *st_3to1) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int ti = 0; ti < n->n_topo; ti++) {
        int z = n->topo[ti];
        if (!is_real_lut(n, z) || touched[z]) continue;
        int kz = n->k[z];
        int done_z = 0;

        /* Case 1: Sibling diamond (u -> z, v -> z) with fo(u)==1, fo(v)==1 */
        for (int a = 0; a < kz && !done_z; a++) {
            int u = n->ins[z*6+a];
            if (!is_real_lut(n, u) || n->is_po[u] || n->fo[u] != 1 || touched[u]) continue;
            for (int b = a + 1; b < kz && !done_z; b++) {
                int v = n->ins[z*6+b];
                if (!is_real_lut(n, v) || n->is_po[v] || n->fo[v] != 1 || touched[v] || v == u) continue;
                int S[16], ns = 0, ok_s = 1;
                for (int j = 0; j < n->k[u]; j++) if (add_uniq(S, &ns, 11, n->ins[u*6+j]) < 0) ok_s = 0;
                for (int j = 0; j < n->k[v]; j++) if (add_uniq(S, &ns, 11, n->ins[v*6+j]) < 0) ok_s = 0;
                for (int j = 0; j < kz; j++) if (j != a && j != b) if (add_uniq(S, &ns, 11, n->ins[z*6+j]) < 0) ok_s = 0;
                if (!ok_s) continue;

                int nodes[3] = { u, v, z };
                uint8_t Fz[2048]; uint8_t *outs[3] = { NULL, NULL, Fz };
                if (eval_cone_nodes(n, nodes, 3, S, ns, outs) != 0) continue;

                Decomp2 d;
                int res = solve_1out_2lut(n, S, ns, Fz, depth_mode, n->arr[z], &d);
                if (res == 2) {
                    n->k[z] = d.z_k; for (int j = 0; j < d.z_k; j++) n->ins[z*6+j] = d.z_ins[j]; n->tt[z] = d.z_tt;
                    touched[z] = touched[u] = touched[v] = 1; (*st_3to1)++; mods++; done_z = 1;
                } else if (res == 1) {
                    /* Reuse node u as the new helper w! (u had fo==1 -> z!) */
                    n->k[u] = d.w_k; for (int j = 0; j < d.w_k; j++) n->ins[u*6+j] = d.w_ins[j]; n->tt[u] = d.w_tt;
                    n->k[z] = d.z_k;
                    for (int j = 0; j < d.z_k; j++) n->ins[z*6+j] = (d.z_ins[j] == -999) ? u : d.z_ins[j];
                    n->tt[z] = d.z_tt;
                    touched[z] = touched[u] = touched[v] = 1; (*st_3to2)++; mods++; done_z = 1;
                }
            }
        }
        if (done_z) continue;

        /* Case 2: Chain / Triangle (u -> v -> z, optionally u -> z too!) */
        for (int a = 0; a < kz && !done_z; a++) {
            int v = n->ins[z*6+a];
            if (!is_real_lut(n, v) || n->is_po[v] || n->fo[v] != 1 || touched[v]) continue;
            for (int b = 0; b < n->k[v] && !done_z; b++) {
                int u = n->ins[v*6+b];
                if (!is_real_lut(n, u) || n->is_po[u] || touched[u]) continue;
                /* u is exclusively inside {v, z} iff fo(u)==1 OR (fo(u)==2 and u also feeds z!) */
                int u_in_z = (find_in(&n->ins[z*6], kz, u) >= 0);
                int excl = (n->fo[u] == 1) || (n->fo[u] == 2 && u_in_z);
                if (!excl) continue;
                int S[16], ns = 0, ok_s = 1;
                for (int j = 0; j < n->k[u]; j++) if (add_uniq(S, &ns, 11, n->ins[u*6+j]) < 0) ok_s = 0;
                for (int j = 0; j < n->k[v]; j++) if (n->ins[v*6+j] != u) if (add_uniq(S, &ns, 11, n->ins[v*6+j]) < 0) ok_s = 0;
                for (int j = 0; j < kz; j++) if (n->ins[z*6+j] != v && n->ins[z*6+j] != u) if (add_uniq(S, &ns, 11, n->ins[z*6+j]) < 0) ok_s = 0;
                if (!ok_s) continue;

                int nodes[3] = { u, v, z };
                uint8_t Fz[2048]; uint8_t *outs[3] = { NULL, NULL, Fz };
                if (eval_cone_nodes(n, nodes, 3, S, ns, outs) != 0) continue;

                Decomp2 d;
                int res = solve_1out_2lut(n, S, ns, Fz, depth_mode, n->arr[z], &d);
                if (res == 2) {
                    n->k[z] = d.z_k; for (int j = 0; j < d.z_k; j++) n->ins[z*6+j] = d.z_ins[j]; n->tt[z] = d.z_tt;
                    touched[z] = touched[u] = touched[v] = 1; (*st_3to1)++; mods++; done_z = 1;
                } else if (res == 1) {
                    n->k[v] = d.w_k; for (int j = 0; j < d.w_k; j++) n->ins[v*6+j] = d.w_ins[j]; n->tt[v] = d.w_tt;
                    n->k[z] = d.z_k;
                    for (int j = 0; j < d.z_k; j++) n->ins[z*6+j] = (d.z_ins[j] == -999) ? v : d.z_ins[j];
                    n->tt[z] = d.z_tt;
                    touched[z] = touched[u] = touched[v] = 1; (*st_3to2)++; mods++; done_z = 1;
                }
            }
        }
    }
    free(touched);
    return mods;
}

/* =========================================================================
 * PASS 11B: Multi-Output Shared-Helper eSLIM Window Tear-Out (4-to-3 & 5-to-3!)
 * ========================================================================= */
static int try_eslim_pair(CNet *n, int z1, int z2, const int *I, int nI,
                          int depth_mode, int allow_neutral, DecompMO *out_d, int *out_old_edges) {
    /* Verify neither z1 nor z2 directly feeds the other */
    if (find_in(&n->ins[z1*6], n->k[z1], z2) >= 0 || find_in(&n->ins[z2*6], n->k[z2], z1) >= 0) return 0;

    /* Sort I in topological order */
    int nodes[8]; int nn = 0;
    for (int i = 0; i < nI; i++) nodes[nn++] = I[i];
    for (int i = 0; i < nI; i++) for (int j = i + 1; j < nI; j++) {
        if (n->topo_idx[nodes[i]] > n->topo_idx[nodes[j]]) { int t = nodes[i]; nodes[i] = nodes[j]; nodes[j] = t; }
    }
    nodes[nn++] = z1; nodes[nn++] = z2;

    /* Collect leaf set S (inputs of I, z1, z2 not in I) */
    int S[16], ns = 0;
    for (int i = 0; i < nn; i++) {
        int u = nodes[i];
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6+j];
            if (find_in(I, nI, w) >= 0) continue;
            if (w == z1 || w == z2) return 0;
            if (add_uniq(S, &ns, 11, w) < 0) return 0;
        }
    }
    if (ns > 11) return 0;

    int old_edges = n->k[z1] + n->k[z2];
    for (int i = 0; i < nI; i++) old_edges += n->k[I[i]];
    *out_old_edges = old_edges;

    uint8_t F1[2048], F2[2048];
    uint8_t *outs[8] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };
    outs[nI] = F1; outs[nI + 1] = F2;
    if (eval_cone_nodes(n, nodes, nn, S, ns, outs) != 0) return 0;

    int min_tz = (n->topo_idx[z1] < n->topo_idx[z2]) ? n->topo_idx[z1] : n->topo_idx[z2];
    int res = solve_2out_eslim(n, S, ns, F1, F2, min_tz, depth_mode, n->arr[z1], n->arr[z2], out_d);
    if (res == 0) return 0;
    int new_luts = (res == 2 || out_d->w_k == 0) ? 2 : 3;
    int old_luts = 2 + nI;
    if (new_luts < old_luts) return res;
    if (allow_neutral && new_luts == old_luts && out_d->edges < old_edges) return res;
    return 0;
}

static int pass_11b_eslim(CNet *n, int depth_mode, int allow_neutral,
                          int *st_4to3, int *st_4to2, int *st_neut) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->is_po[u] || n->fo[u] != 2 || touched[u]) continue;
        int z1 = n->fo_list[n->fo_off[u]];
        int z2 = n->fo_list[n->fo_off[u] + 1];
        if (z1 == z2 || !is_real_lut(n, z1) || !is_real_lut(n, z2) || touched[z1] || touched[z2]) continue;

        /* Collect ALL other internal LUTs exclusively consumed by {z1, z2} */
        int extras[12], ne = 0;
        int zs[2] = { z1, z2 };
        for (int zi = 0; zi < 2; zi++) {
            int z = zs[zi];
            for (int j = 0; j < n->k[z]; j++) {
                int v = n->ins[z*6+j];
                if (v == u || !is_real_lut(n, v) || n->is_po[v] || touched[v]) continue;
                int excl = 0;
                if (n->fo[v] == 1) excl = 1;
                else if (n->fo[v] == 2) {
                    int f0 = n->fo_list[n->fo_off[v]], f1 = n->fo_list[n->fo_off[v] + 1];
                    if ((f0 == z1 && f1 == z2) || (f0 == z2 && f1 == z1)) excl = 1;
                }
                if (excl) add_uniq(extras, &ne, 12, v);
            }
        }

        int committed = 0;
        /* Priority 1: Try |I| = 2 pairs {u, v} (4 LUTs -> 3 or 2 LUTs!) */
        for (int ei = 0; ei < ne && !committed; ei++) {
            int I[2] = { u, extras[ei] };
            DecompMO d; int old_e = 0;
            int res = try_eslim_pair(n, z1, z2, I, 2, depth_mode, 0, &d, &old_e);
            if (res > 0) {
                int use_w = (res == 1 && d.w_k > 0);
                if (use_w) {
                    /* Reuse u as the new shared helper w! */
                    n->k[u] = d.w_k; for (int j = 0; j < d.w_k; j++) n->ins[u*6+j] = d.w_ins[j]; n->tt[u] = d.w_tt;
                }
                n->k[z1] = d.z1_k; for (int j = 0; j < d.z1_k; j++) n->ins[z1*6+j] = (d.z1_ins[j] == -999) ? u : d.z1_ins[j]; n->tt[z1] = d.z1_tt;
                n->k[z2] = d.z2_k; for (int j = 0; j < d.z2_k; j++) n->ins[z2*6+j] = (d.z2_ins[j] == -999) ? u : d.z2_ins[j]; n->tt[z2] = d.z2_tt;
                touched[u] = touched[extras[ei]] = touched[z1] = touched[z2] = 1;
                if (use_w) (*st_4to3)++; else (*st_4to2)++;
                mods++; committed = 1;
            }
        }
        if (committed) continue;

        /* Priority 2: Try |I| = 1 ({u} only): 3-to-2 LUT drop OR 0-LUT edge trim! */
        {
            int I[1] = { u };
            DecompMO d; int old_e = 0;
            int res = try_eslim_pair(n, z1, z2, I, 1, depth_mode, allow_neutral, &d, &old_e);
            if (res > 0) {
                int use_w = (res == 1 && d.w_k > 0);
                if (use_w) {
                    n->k[u] = d.w_k; for (int j = 0; j < d.w_k; j++) n->ins[u*6+j] = d.w_ins[j]; n->tt[u] = d.w_tt;
                }
                n->k[z1] = d.z1_k; for (int j = 0; j < d.z1_k; j++) n->ins[z1*6+j] = (d.z1_ins[j] == -999) ? u : d.z1_ins[j]; n->tt[z1] = d.z1_tt;
                n->k[z2] = d.z2_k; for (int j = 0; j < d.z2_k; j++) n->ins[z2*6+j] = (d.z2_ins[j] == -999) ? u : d.z2_ins[j]; n->tt[z2] = d.z2_tt;
                touched[u] = touched[z1] = touched[z2] = 1;
                if (!use_w) (*st_4to2)++; else (*st_neut)++;
                mods++;
            }
        }
    }
    free(touched);
    return mods;
}

/* =========================================================================
 * PASS 11C: Stagnation-Triggered Structured Plus-Transition (2+1 Partial fo==3 Unfusion!)
 * Unfuses fo==3 star u -> {v0, v1, v2} into u_solo -> v_c (+1 LUT) and u_pair -> {v_a, v_b}.
 * Solves BOTH decoupled sides read-only before committing:
 *   Side 1 (solo): (u_solo, v_c) 2-to-1 absorb (-1) OR (u_solo, w1, v_c) 3-to-2 (-1) or 3-to-1 (-2)!
 *   Side 2 (pair): (u_pair, w2, v_a, v_b) eSLIM 4-to-3 (-1) or 4-to-2 (-2)!
 * Commits ONLY if net dLUT < 0, OR (allow_neutral && net dLUT == 0 && net dEdge < 0)!
 * ========================================================================= */
static int pass_11c_plus_unfuse(CNet *n, int depth_mode, int allow_neutral,
                                int *st_plus_lut, int *st_plus_neut) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->is_po[u] || n->fo[u] != 3 || touched[u]) continue;
        int f[3] = {
            n->fo_list[n->fo_off[u]],
            n->fo_list[n->fo_off[u] + 1],
            n->fo_list[n->fo_off[u] + 2]
        };
        if (f[0] == f[1] || f[1] == f[2] || f[0] == f[2]) continue;
        if (!is_real_lut(n, f[0]) || !is_real_lut(n, f[1]) || !is_real_lut(n, f[2])) continue;
        if (touched[f[0]] || touched[f[1]] || touched[f[2]]) continue;

        int committed = 0;
        for (int ci = 0; ci < 3 && !committed; ci++) {
            int vc = f[ci], va = f[(ci + 1) % 3], vb = f[(ci + 2) % 3];

            /* ---- Solve Side 1 (solo v_c with u acting as fo==1) ---- */
            int s1_gain = 0; /* LUTs saved relative to keeping u_solo */
            int s1_dEdge = 0;
            int s1_mode = 0; /* 1=2to1 absorb, 2=3to1(u,w,vc), 3=3to2(u,w,vc) */
            int s1_w = -1;
            Decomp2 d1;

            /* 1a: Direct 2-to-1 absorb of u into vc (|sup| <= 6) */
            {
                int S[16], ns = 0, ok_s = 1;
                for (int j = 0; j < n->k[u]; j++) if (add_uniq(S, &ns, 6, n->ins[u*6+j]) < 0) ok_s = 0;
                for (int j = 0; j < n->k[vc]; j++) if (n->ins[vc*6+j] != u) if (add_uniq(S, &ns, 6, n->ins[vc*6+j]) < 0) ok_s = 0;
                if (ok_s && ns <= 6) {
                    int nodes[2] = { u, vc };
                    uint8_t Fz[64]; uint8_t *outs[2] = { NULL, Fz };
                    if (eval_cone_nodes(n, nodes, 2, S, ns, outs) == 0) {
                        int res = solve_1out_2lut(n, S, ns, Fz, depth_mode, n->arr[vc], &d1);
                        if (res == 2) {
                            s1_gain = 1; s1_mode = 1;
                            s1_dEdge = d1.z_k - (n->k[vc] + n->k[u]);
                        }
                    }
                }
            }
            /* 1b: 3-to-2 (or 3-to-1) on (u, w1, vc) where fo(w1)==1 */
            if (s1_gain == 0) {
                for (int j = 0; j < n->k[vc]; j++) {
                    int w1 = n->ins[vc*6+j];
                    if (w1 == u || !is_real_lut(n, w1) || n->is_po[w1] || n->fo[w1] != 1 || touched[w1]) continue;
                    int S[16], ns = 0, ok_s = 1;
                    for (int t = 0; t < n->k[u]; t++) if (add_uniq(S, &ns, 11, n->ins[u*6+t]) < 0) ok_s = 0;
                    for (int t = 0; t < n->k[w1]; t++) if (add_uniq(S, &ns, 11, n->ins[w1*6+t]) < 0) ok_s = 0;
                    for (int t = 0; t < n->k[vc]; t++) if (n->ins[vc*6+t] != u && n->ins[vc*6+t] != w1) if (add_uniq(S, &ns, 11, n->ins[vc*6+t]) < 0) ok_s = 0;
                    if (!ok_s) continue;
                    int nodes[3] = { u, w1, vc };
                    uint8_t Fz[2048]; uint8_t *outs[3] = { NULL, NULL, Fz };
                    if (eval_cone_nodes(n, nodes, 3, S, ns, outs) != 0) continue;
                    Decomp2 cand;
                    int res = solve_1out_2lut(n, S, ns, Fz, depth_mode, n->arr[vc], &cand);
                    if (res == 2) {
                        s1_gain = 2; s1_mode = 2; s1_w = w1; d1 = cand;
                        s1_dEdge = cand.z_k - (n->k[u] + n->k[w1] + n->k[vc]);
                        break;
                    } else if (res == 1 && s1_gain < 1) {
                        s1_gain = 1; s1_mode = 3; s1_w = w1; d1 = cand;
                        s1_dEdge = (cand.w_k + cand.z_k) - (n->k[u] + n->k[w1] + n->k[vc]);
                    }
                }
            }
            if (s1_gain == 0) continue; /* Need at least -1 from solo side to offset +1 split! */

            /* Note: If s1_gain == 2 (3-to-1!), even WITHOUT Side 2 collapse, net dLUT = +1 - 2 = -1!! */
            if (s1_gain >= 2) {
                /* Commit immediately: u stays serving {va, vb} (fo drops 3->2!), vc drops u & s1_w! */
                n->k[vc] = d1.z_k; for (int j = 0; j < d1.z_k; j++) n->ins[vc*6+j] = d1.z_ins[j]; n->tt[vc] = d1.z_tt;
                touched[u] = touched[vc] = touched[s1_w] = 1;
                (*st_plus_lut)++; mods++; committed = 1;
                break;
            }

            /* ---- Solve Side 2 (pair {va, vb} with u_pair acting as fo==2) ---- */
            int s2_gain = 0, s2_dEdge = 0, s2_w = -1, s2_res = 0;
            DecompMO d2;
            int extras[12], ne = 0;
            int zs[2] = { va, vb };
            for (int zi = 0; zi < 2; zi++) {
                int z = zs[zi];
                for (int j = 0; j < n->k[z]; j++) {
                    int v = n->ins[z*6+j];
                    if (v == u || v == s1_w || !is_real_lut(n, v) || n->is_po[v] || touched[v]) continue;
                    int excl = 0;
                    if (n->fo[v] == 1) excl = 1;
                    else if (n->fo[v] == 2) {
                        int f0 = n->fo_list[n->fo_off[v]], f1 = n->fo_list[n->fo_off[v] + 1];
                        if ((f0 == va && f1 == vb) || (f0 == vb && f1 == va)) excl = 1;
                    }
                    if (excl) add_uniq(extras, &ne, 12, v);
                }
            }
            for (int ei = 0; ei < ne; ei++) {
                int I[2] = { u, extras[ei] };
                int old_e = 0;
                DecompMO cand;
                int res = try_eslim_pair(n, va, vb, I, 2, depth_mode, 0, &cand, &old_e);
                if (res > 0) {
                    int use_w = (res == 1 && cand.w_k > 0);
                    s2_gain = use_w ? 1 : 2;
                    s2_dEdge = cand.edges - old_e;
                    s2_w = extras[ei]; s2_res = res; d2 = cand;
                    break;
                }
            }

            /* Net balance:
             * Plus-step added +1 LUT (+n->k[u] edges) by cloning u -> u_solo.
             * Side 1 saved s1_gain LUTs (s1_dEdge edges relative to u_solo + vc [+ s1_w]).
             * Side 2 saved s2_gain LUTs (s2_dEdge edges relative to u_pair + va + vb [+ s2_w]).
             * Total net dLUT = +1 - s1_gain - s2_gain!
             * Total net dEdge = +n->k[u] + s1_dEdge + s2_dEdge! */
            int net_dLUT = 1 - s1_gain - s2_gain;
            int net_dEdge = n->k[u] + s1_dEdge + s2_dEdge;

            if (net_dLUT < 0 || (allow_neutral && net_dLUT == 0 && net_dEdge < 0)) {
                /* Commit Side 1! */
                if (s1_mode == 1) {
                    n->k[vc] = d1.z_k; for (int j = 0; j < d1.z_k; j++) n->ins[vc*6+j] = d1.z_ins[j]; n->tt[vc] = d1.z_tt;
                } else if (s1_mode == 3) {
                    /* Reuse s1_w (fo==1 -> vc) as new helper w1! */
                    n->k[s1_w] = d1.w_k; for (int j = 0; j < d1.w_k; j++) n->ins[s1_w*6+j] = d1.w_ins[j]; n->tt[s1_w] = d1.w_tt;
                    n->k[vc] = d1.z_k; for (int j = 0; j < d1.z_k; j++) n->ins[vc*6+j] = (d1.z_ins[j] == -999) ? s1_w : d1.z_ins[j]; n->tt[vc] = d1.z_tt;
                    touched[s1_w] = 1;
                }
                /* Commit Side 2 (if s2_gain > 0)! */
                if (s2_gain > 0) {
                    int use_w = (s2_res == 1 && d2.w_k > 0);
                    if (use_w) {
                        /* Reuse u (now serving only {va, vb}!) as new shared helper w2! */
                        n->k[u] = d2.w_k; for (int j = 0; j < d2.w_k; j++) n->ins[u*6+j] = d2.w_ins[j]; n->tt[u] = d2.w_tt;
                    }
                    n->k[va] = d2.z1_k; for (int j = 0; j < d2.z1_k; j++) n->ins[va*6+j] = (d2.z1_ins[j] == -999) ? u : d2.z1_ins[j]; n->tt[va] = d2.z1_tt;
                    n->k[vb] = d2.z2_k; for (int j = 0; j < d2.z2_k; j++) n->ins[vb*6+j] = (d2.z2_ins[j] == -999) ? u : d2.z2_ins[j]; n->tt[vb] = d2.z2_tt;
                    touched[s2_w] = 1;
                }
                touched[u] = touched[vc] = touched[va] = touched[vb] = 1;
                if (net_dLUT < 0) (*st_plus_lut)++; else (*st_plus_neut)++;
                mods++; committed = 1;
            }
        }
    }
    free(touched);
    return mods;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 4, allow_neutral = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--neutral") == 0 && i + 1 < argc) allow_neutral = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 4] [--neutral 1]\n", argv[0]);
        return 1;
    }
    double t0 = wall_sec();
    CNet net;
    if (cnet_load_blif(&net, in_p) != 0 || cnet_rebuild(&net) != 0) {
        fprintf(stderr, "Failed to load %s\n", in_p);
        return 1;
    }
    int l0, e0; cnet_counts(&net, &l0, &e0); int lv0 = net.max_lev;

    int st_3to2 = 0, st_3to1 = 0, st_4to3 = 0, st_4to2 = 0, st_neut = 0, st_plus_l = 0, st_plus_n = 0;
    for (int r = 0; r < rounds; r++) {
        int m_tot = 0;
        int ma = pass_11a_3to2(&net, depth_mode, &st_3to2, &st_3to1);
        if (ma > 0) { if (cnet_rebuild(&net) != 0) { fprintf(stderr, "CYCLE in 11A!\n"); return 2; } m_tot += ma; }

        int mb = pass_11b_eslim(&net, depth_mode, allow_neutral, &st_4to3, &st_4to2, &st_neut);
        if (mb > 0) { if (cnet_rebuild(&net) != 0) { fprintf(stderr, "CYCLE in 11B!\n"); return 2; } m_tot += mb; }

        int mc = pass_11c_plus_unfuse(&net, depth_mode, allow_neutral, &st_plus_l, &st_plus_n);
        if (mc > 0) { if (cnet_rebuild(&net) != 0) { fprintf(stderr, "CYCLE in 11C!\n"); return 2; } m_tot += mc; }

        if (m_tot == 0) break;
    }

    int l1, e1; cnet_counts(&net, &l1, &e1); int lv1 = net.max_lev;
    cnet_write_blif(&net, out_p);
    printf("[MOVE11-ESLIM %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | 3to2=%d 3to1=%d mo4to3=%d mo4to2=%d moNeut=%d plusLUT=%d plusNeut=%d | %.2fs\n",
           depth_mode ? "depth" : "size",
           l0, lv0, e0, l1, lv1, e1, l1 - l0, e1 - e0, lv1 - lv0,
           st_3to2, st_3to1, st_4to3, st_4to2, st_neut, st_plus_l, st_plus_n,
           wall_sec() - t0);
    return 0;
}
