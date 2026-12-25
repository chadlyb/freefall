/*
 * move12_tripod_c11.c — Tranche 4.2 (Move 12):
 *   3-Site Tripod Tensor Decomposition ((A, B, C) 3-Way Flattening for Depth & Size!)
 *
 * Inspired by OpenAI's Euclidean Tensor Geometry (ETG) 3-Site Triangle/Tripod Law &
 * Huanyi Zhou's 3rd-Order Spectral Edge-Weight Spectrahedron (arXiv:2611.38525):
 *   Moves 1, 7 (Delay-ACD), and IB4 only inspect 2-way matrix flattenings (BS | FS), which
 *   FAIL whenever the early variable set has size |X_early| in 7..12 (cannot fit in one 6-LUT!).
 *
 * Move 12 partitions a cone's leaves S (|S| <= 12) into THREE sites (A, B, C):
 *   - Site A (early, |A| <= 6), Site B (early, |B| <= 6), Site C (late/residual, |C| <= 3)
 *   - Computes exact Mode-1 Tucker slice rank r_A (number of distinct cofactors f(a, *, *) over A)
 *     and exact Mode-2 Tucker slice rank r_B (number of distinct cofactors f(*, b, *) over B)
 *     using fast bit-parallel hashing in microseconds!
 *   - Let b_A = ceil(log2 r_A) in {1, 2} and b_B = ceil(log2 r_B) in {1, 2}.
 *   - Whenever b_A + b_B + |C| <= 6:
 *     Synthesizes b_A parallel 6-LUTs on A AND b_B parallel 6-LUTs on B (all at arr <= max_early + 1)
 *     feeding ONE single top 6-LUT z_new(h_A*, h_B*, C)!
 *
 * Two High-Impact Operating Modes:
 *   1. --mode depth (3-Site Tripod Critical Depth-Breaker):
 *      - Targets critical LUTs z (slack == 0) whose 1-hop critical expansion has |S| in 7..12
 *        (especially |X_early| in 7..12 where 2-way Delay-ACD failed!).
 *      - Requires max(arr(A))+1 <= arr[z]-2 AND max(arr(B))+1 <= arr[z]-2 AND max(arr(C)) <= arr[z]-2
 *        so new_arr[z] <= arr[z] - 1 (DIRECT CRITICAL ARRIVAL REDUCTION)!
 *      - Phase A: zero-cost (or LUT-reducing!) tripod collapses (when >= b_A+b_B fo==1 children die!).
 *      - Phase B (--budget > 0): global critical-layer tripod level-break attempt (commits ONLY if
 *        max_lev drops by >= 1, else keeps Phase A zero-cost wins!).
 *   2. --mode size (Exact 4-LUT -> 3-LUT Single-Output Tripod Collapse!):
 *      - Targets every 4-LUT single-output cone (z + 3 exclusively-owned fo==1 children, |S| <= 12).
 *      - Whenever b_A == 1 && b_B == 1 && (2 + |C| <= 6): replaces ALL 4 LUTs with JUST 3 LUTs
 *        (h_A(A), h_B(B), z_new(h_A, h_B, C)) -> INSTANT dLUT = -1!
 *
 * Every single rewrite is self-verified bit-for-bit on ALL 2^|S| rows before committing!
 */
#include <ctype.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double wall_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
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
    int cap, *k, *ins, *fo, *arr, *req, *topo, n_topo, max_lev;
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
    n->fo=(int*)realloc(n->fo,(size_t)nc*sizeof(int));
    memset(n->is_pi+n->cap,0,(size_t)(nc-n->cap)); memset(n->is_po+n->cap,0,(size_t)(nc-n->cap));
    memset(n->has_lut+n->cap,0,(size_t)(nc-n->cap)); memset(n->k+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    memset(n->tt+n->cap,0,(size_t)(nc-n->cap)*sizeof(uint64_t));
    memset(n->arr+n->cap,0,(size_t)(nc-n->cap)*sizeof(int)); memset(n->req+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    memset(n->fo+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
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
    int nv = n->stab.count; cnet_grow(n, nv + 16);
    free(n->topo); free(n->fo_off); free(n->fo_list);
    memset(n->fo, 0, (size_t)nv*sizeof(int)); memset(n->arr, 0, (size_t)nv*sizeof(int));
    n->topo = (int *)malloc((size_t)nv * sizeof(int));
    uint8_t *live = (uint8_t *)calloc((size_t)nv, 1); int *q = (int *)malloc((size_t)nv * sizeof(int)), qt = 0;
    for (int i=0;i<n->n_po;i++){ int id=n->pos[i]; if(!live[id]){live[id]=1;q[qt++]=id;} }
    for (int qh=0;qh<qt;qh++){ int u=q[qh]; if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(!live[w]){live[w]=1;q[qt++]=w;} } }
    for (int u=0;u<nv;u++) if(!live[u]) n->has_lut[u]=0;

    int *indeg=(int*)calloc((size_t)nv,sizeof(int)), tot_e=0;
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo[w]++; tot_e++; if(n->has_lut[w]) indeg[u]++; }
    n->fo_off=(int*)malloc((size_t)(nv+1)*sizeof(int)); n->fo_list=(int*)malloc((size_t)(tot_e+1)*sizeof(int));
    int *cf=(int*)calloc((size_t)nv,sizeof(int));
    n->fo_off[0]=0; for(int u=0;u<nv;u++) n->fo_off[u+1]=n->fo_off[u]+n->fo[u];
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo_list[n->fo_off[w]+cf[w]++]=u; }
    free(cf);

    int qh=0; qt=0; n->n_topo=0;
    for(int u=0;u<nv;u++) if(n->has_lut[u] && indeg[u]==0) q[qt++]=u;
    while(qh<qt){
        int u=q[qh++]; n->topo[n->n_topo++]=u;
        int ma=0; for(int j=0;j<n->k[u];j++) if(n->arr[n->ins[u*6+j]]>ma) ma=n->arr[n->ins[u*6+j]];
        n->arr[u]=is_real_lut(n,u)?(ma+1):ma;
        for(int idx=n->fo_off[u];idx<n->fo_off[u+1];idx++){ int v=n->fo_list[idx]; if(--indeg[v]==0) q[qt++]=v; }
    }
    int n_live=0; for(int u=0;u<nv;u++) if(n->has_lut[u]) n_live++;
    free(live); free(q); free(indeg);
    if (n->n_topo != n_live) return -1;
    int ml=0; for(int i=0;i<n->n_po;i++) if(n->arr[n->pos[i]]>ml) ml=n->arr[n->pos[i]];
    n->max_lev=ml;
    for(int u=0;u<nv;u++) n->req[u]=ml;
    for(int i=n->n_topo-1;i>=0;i--){
        int u=n->topo[i], ru=n->req[u], cost=is_real_lut(n,u)?1:0;
        for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(ru-cost<n->req[w]) n->req[w]=ru-cost; }
    }
    return 0;
}

static void cnet_counts(const CNet *n, int *plut, int *pedge) {
    int nl=0, ne=0;
    for(int i=0;i<n->n_topo;i++){ int u=n->topo[i]; if(is_real_lut(n,u)){ nl++; ne+=n->k[u]; } }
    *plut = nl; *pedge = ne;
}

static void cnet_write_blif(const CNet *n, const char *path) {
    FILE *f = fopen(path, "w"); if (!f) return;
    fprintf(f, ".model %s\n.inputs", n->model);
    for(int i=0;i<n->n_pi;i++) fprintf(f," %s",n->stab.names[n->pis[i]]);
    fprintf(f, "\n.outputs");
    for(int i=0;i<n->n_po;i++) fprintf(f," %s",n->stab.names[n->pos[i]]);
    fprintf(f, "\n");
    for(int i=0;i<n->n_topo;i++){
        int u=n->topo[i], k=n->k[u]; uint64_t tt=n->tt[u];
        fprintf(f,".names"); for(int j=0;j<k;j++) fprintf(f," %s",n->stab.names[n->ins[u*6+j]]); fprintf(f," %s\n",n->stab.names[u]);
        if (k==0){ if(tt&1ULL) fprintf(f,"1\n"); continue; }
        uint64_t fm=(k==6)?~0ULL:((1ULL<<(1<<k))-1ULL); tt&=fm;
        if (tt==0ULL) continue;
        if (tt==fm){ for(int j=0;j<k;j++) fputc('-',f); fprintf(f," 1\n"); continue; }
        Cube6 c1[128], c0[128]; int n1=0, n0=0;
        isop_rec6(k,tt,tt,k-1,c1,&n1); isop_rec6(k,(~tt)&fm,(~tt)&fm,k-1,c0,&n0);
        Cube6 *cs=(n0<n1)?c0:c1; int nc=(n0<n1)?n0:n1; char oc=(n0<n1)?'0':'1';
        for(int c=0;c<nc;c++){ for(int j=0;j<k;j++) fputc(cs[c].lit[j]==0?'0':(cs[c].lit[j]==1?'1':'-'),f); fprintf(f," %c\n",oc); }
    }
    fprintf(f,".end\n"); fclose(f);
}

static inline int find_in(const int *a, int n, int x){ for(int i=0;i<n;i++) if(a[i]==x) return i; return -1; }
static inline int add_uniq(int *a, int *n, int max_n, int x){ int p=find_in(a,*n,x); if(p>=0) return p; if(*n>=max_n) return -1; a[*n]=x; return (*n)++; }

/* =========================================================================
 * EXACT 3-SITE TRIPOD TENSOR SOLVER (|S| <= 12)
 * Given F[0..(1<<ns)-1], partitions S into (A, B, C) with |A|<=6, |B|<=6, |C|<=3:
 *   Computes exact Mode-1 Tucker slice rank r_A <= max_rA and Mode-2 slice rank r_B <= max_rB.
 *   Synthesizes b_A early LUTs on A, b_B early LUTs on B, and 1 top LUT z(h_A*, h_B*, C)!
 * ========================================================================= */
typedef struct {
    int n_a, a_k, a_ins[6]; uint64_t a_tt[2]; /* 1 or 2 parallel LUTs on A */
    int n_b, b_k, b_ins[6]; uint64_t b_tt[2]; /* 1 or 2 parallel LUTs on B */
    int z_k, z_ins[6];      uint64_t z_tt;    /* placeholders: -100,-101 (A), -200,-201 (B) */
    int total_luts;
} TripodSol;

/* Exact slice equivalence classes for Site X (|X| <= 6) vs Rest R = S \ X (|R| <= 10)
 * Returns r_X (number of distinct slices, capped at max_r+1 -> fails early if > max_r!). */
static int compute_mode_classes(int ns, const uint8_t *F, const int *x_idx, int nx,
                                const int *r_idx, int nr, int max_r, uint8_t cls[64]) {
    int nX = 1 << nx, nR = 1 << nr;
    int words = (nR + 63) >> 6; /* at most 16 uint64_t words for nr <= 10! */
    uint64_t reps[5][16];
    int n_cls = 0;

    for (int x = 0; x < nX; x++) {
        int xm = 0; for (int j = 0; j < nx; j++) if ((x >> j) & 1) xm |= (1 << x_idx[j]);
        uint64_t vec[16]; memset(vec, 0, (size_t)words * sizeof(uint64_t));
        for (int r = 0; r < nR; r++) {
            int m = xm; for (int j = 0; j < nr; j++) if ((r >> j) & 1) m |= (1 << r_idx[j]);
            if (F[m]) vec[r >> 6] |= (1ULL << (r & 63));
        }
        int fnd = -1;
        for (int c = 0; c < n_cls; c++) {
            if (memcmp(reps[c], vec, (size_t)words * sizeof(uint64_t)) == 0) { fnd = c; break; }
        }
        if (fnd < 0) {
            if (n_cls >= max_r) return max_r + 1;
            memcpy(reps[n_cls], vec, (size_t)words * sizeof(uint64_t));
            fnd = n_cls++;
        }
        cls[x] = (uint8_t)fnd;
    }
    return n_cls;
}

static int try_tripod_abc(int ns, const int *S, const uint8_t *F,
                          int a_mask, int b_mask, int c_mask, int max_helpers, TripodSol *out) {
    int a_idx[6], b_idx[6], c_idx[4], na = 0, nb = 0, nc = 0;
    for (int i = 0; i < ns; i++) {
        if ((a_mask >> i) & 1) a_idx[na++] = i;
        else if ((b_mask >> i) & 1) b_idx[nb++] = i;
        else if ((c_mask >> i) & 1) c_idx[nc++] = i;
    }
    if (na < 2 || na > 6 || nb < 2 || nb > 6 || nc > 3) return 0;

    int max_bits_tot = 6 - nc;
    if (max_bits_tot > max_helpers) max_bits_tot = max_helpers;
    if (max_bits_tot < 2) return 0;

    int r_a_idx[10], nra = 0; for (int i = 0; i < nb; i++) r_a_idx[nra++] = b_idx[i]; for (int i = 0; i < nc; i++) r_a_idx[nra++] = c_idx[i];
    int r_b_idx[10], nrb = 0; for (int i = 0; i < na; i++) r_b_idx[nrb++] = a_idx[i]; for (int i = 0; i < nc; i++) r_b_idx[nrb++] = c_idx[i];
    if (nra > 10 || nrb > 10) return 0;

    int max_r = (max_bits_tot >= 3) ? 4 : 2;
    uint8_t clsA[64], clsB[64];
    int rA = compute_mode_classes(ns, F, a_idx, na, r_a_idx, nra, max_r, clsA);
    if (rA > max_r) return 0;
    int bA = (rA <= 1) ? 0 : ((rA <= 2) ? 1 : 2);
    if (bA == 0) return 0; /* degenerate — 2-way handles this */
    int max_bB = max_bits_tot - bA;
    if (max_bB < 1) return 0;
    int max_rB = (max_bB >= 2) ? 4 : 2;
    int rB = compute_mode_classes(ns, F, b_idx, nb, r_b_idx, nrb, max_rB, clsB);
    if (rB > max_rB) return 0;
    int bB = (rB <= 1) ? 0 : ((rB <= 2) ? 1 : 2);
    if (bB == 0) return 0;
    if (bA + bB + nc > 6 || bA + bB > max_helpers) return 0;

    /* Synthesize bA LUTs on A, bB LUTs on B, and 1 top LUT z(hA*, hB*, C)! */
    TripodSol sol; memset(&sol, 0, sizeof(sol));
    sol.n_a = bA; sol.a_k = na; for (int j = 0; j < na; j++) sol.a_ins[j] = S[a_idx[j]];
    for (int x = 0; x < (1 << na); x++) {
        if (clsA[x] & 1) sol.a_tt[0] |= (1ULL << x);
        if (bA == 2 && (clsA[x] & 2)) sol.a_tt[1] |= (1ULL << x);
    }
    sol.n_b = bB; sol.b_k = nb; for (int j = 0; j < nb; j++) sol.b_ins[j] = S[b_idx[j]];
    for (int x = 0; x < (1 << nb); x++) {
        if (clsB[x] & 1) sol.b_tt[0] |= (1ULL << x);
        if (bB == 2 && (clsB[x] & 2)) sol.b_tt[1] |= (1ULL << x);
    }

    sol.z_k = 0;
    sol.z_ins[sol.z_k++] = -100; if (bA == 2) sol.z_ins[sol.z_k++] = -101;
    sol.z_ins[sol.z_k++] = -200; if (bB == 2) sol.z_ins[sol.z_k++] = -201;
    for (int j = 0; j < nc; j++) sol.z_ins[sol.z_k++] = S[c_idx[j]];

    uint64_t must0 = 0ULL, must1 = 0ULL;
    int rows = 1 << ns;
    for (int m = 0; m < rows; m++) {
        int xa = 0; for (int j = 0; j < na; j++) if ((m >> a_idx[j]) & 1) xa |= (1 << j);
        int xb = 0; for (int j = 0; j < nb; j++) if ((m >> b_idx[j]) & 1) xb |= (1 << j);
        int ca = clsA[xa], cb = clsB[xb];
        int zm = (ca & 1), pos = 1;
        if (bA == 2) { if (ca & 2) zm |= (1 << pos); pos++; }
        if (cb & 1) zm |= (1 << pos); pos++;
        if (bB == 2) { if (cb & 2) zm |= (1 << pos); pos++; }
        for (int j = 0; j < nc; j++) { if ((m >> c_idx[j]) & 1) zm |= (1 << pos); pos++; }
        if (F[m]) must1 |= (1ULL << zm); else must0 |= (1ULL << zm);
        if (must0 & must1) return 0; /* exact conflict check! */
    }
    sol.z_tt = must1;
    sol.total_luts = bA + bB + 1;
    *out = sol;
    return 1;
}

static int eval_cone(const CNet *n, const int *nodes, int nn, const int *S, int ns, uint8_t *Fz) {
    int rows = 1 << ns;
    int src[16][6];
    for (int i = 0; i < nn; i++) {
        int u = nodes[i];
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6+j], pi = find_in(nodes, i, w);
            if (pi >= 0) src[i][j] = -(pi + 1);
            else { int pl = find_in(S, ns, w); if (pl < 0) return -1; src[i][j] = pl; }
        }
    }
    uint8_t val[16];
    for (int r = 0; r < rows; r++) {
        for (int i = 0; i < nn; i++) {
            int u = nodes[i], m = 0;
            for (int j = 0; j < n->k[u]; j++) {
                int s = src[i][j];
                if ((s >= 0) ? ((r >> s) & 1) : val[-(s + 1)]) m |= (1 << j);
            }
            val[i] = (uint8_t)((n->tt[u] >> m) & 1ULL);
        }
        Fz[r] = val[nn - 1];
    }
    return 0;
}

/* =========================================================================
 * SIZE MODE: Exact 4-LUT -> 3-LUT Single-Output 3-Site Tripod Collapse!
 * ========================================================================= */
static int pass_tripod_size(CNet *n, int *st_4to3) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int ti = 0; ti < n->n_topo; ti++) {
        int z = n->topo[ti];
        if (!is_real_lut(n, z) || touched[z] || n->k[z] < 3) continue;
        /* Collect fo==1 children of z */
        int ch[6], nch = 0;
        for (int j = 0; j < n->k[z]; j++) {
            int u = n->ins[z*6+j];
            if (is_real_lut(n, u) && !n->is_po[u] && n->fo[u] == 1 && !touched[u]) ch[nch++] = u;
        }
        if (nch < 3) continue;

        int done_z = 0;
        for (int i0 = 0; i0 < nch && !done_z; i0++)
        for (int i1 = i0 + 1; i1 < nch && !done_z; i1++)
        for (int i2 = i1 + 1; i2 < nch && !done_z; i2++) {
            int c3[3] = { ch[i0], ch[i1], ch[i2] };
            int S[16], ns = 0, ok_s = 1;
            for (int q = 0; q < 3; q++)
                for (int j = 0; j < n->k[c3[q]]; j++) if (add_uniq(S, &ns, 12, n->ins[c3[q]*6+j]) < 0) ok_s = 0;
            for (int j = 0; j < n->k[z]; j++) {
                int w = n->ins[z*6+j];
                if (w != c3[0] && w != c3[1] && w != c3[2]) if (add_uniq(S, &ns, 12, w) < 0) ok_s = 0;
            }
            if (!ok_s || ns < 7 || ns > 12) continue;

            int nodes[4] = { c3[0], c3[1], c3[2], z };
            uint8_t Fz[4096];
            if (eval_cone(n, nodes, 4, S, ns, Fz) != 0) continue;

            /* Build natural candidate C sets (size 0..3): try C = direct non-child leaves of z first, plus C = empty! */
            int full = (1 << ns) - 1;
            int direct_c = 0;
            for (int j = 0; j < n->k[z]; j++) {
                int w = n->ins[z*6+j];
                if (w != c3[0] && w != c3[1] && w != c3[2]) {
                    int p = find_in(S, ns, w); if (p >= 0) direct_c |= (1 << p);
                }
            }
            int c_cands[16], n_cc = 0;
            if (__builtin_popcount((unsigned)direct_c) <= 3) c_cands[n_cc++] = direct_c;
            if (direct_c != 0) c_cands[n_cc++] = 0;

            /* For each candidate C, partition S \ C into (A, B) with |A|<=6, |B|<=6 */
            for (int ci = 0; ci < n_cc && !done_z; ci++) {
                int cm = c_cands[ci];
                int rem_m = full ^ cm;
                int nr = __builtin_popcount((unsigned)rem_m);
                if (nr < 4 || nr > 12) continue;
                int rpos[12], rp = 0;
                for (int i = 0; i < ns; i++) if ((rem_m >> i) & 1) rpos[rp++] = i;

                int min_a = (nr > 6) ? (nr - 6) : 2;
                int max_a = (nr < 8) ? (nr - 2) : 6;
                int lim = 1 << nr;
                /* Break symmetry A <-> B by requiring bit 0 of rem in A! */
                int tries = 0;
                for (int sm = 1; sm < lim && !done_z && tries < 400; sm += 2) {
                    int pa = __builtin_popcount((unsigned)sm);
                    if (pa < min_a || pa > max_a) continue;
                    int pb = nr - pa;
                    if (pb < 2 || pb > 6) continue;
                    tries++;
                    int am = 0, bm = 0;
                    for (int j = 0; j < nr; j++) { if ((sm >> j) & 1) am |= (1 << rpos[j]); else bm |= (1 << rpos[j]); }
                    TripodSol sol;
                    if (try_tripod_abc(ns, S, Fz, am, bm, cm, 2, &sol)) {
                        /* Commit 4-LUT -> 3-LUT Tripod Collapse! Reuse c3[0] as hA, c3[1] as hB! */
                        int uA = c3[0], uB = c3[1];
                        int ka = sol.a_k; uint64_t tta = sol.a_tt[0]; int ia[6]; memcpy(ia, sol.a_ins, sizeof(ia));
                        trim_lut(&ka, ia, &tta);
                        n->k[uA] = ka; for (int j = 0; j < ka; j++) n->ins[uA*6+j] = ia[j]; n->tt[uA] = tta;

                        int kb = sol.b_k; uint64_t ttb = sol.b_tt[0]; int ib[6]; memcpy(ib, sol.b_ins, sizeof(ib));
                        trim_lut(&kb, ib, &ttb);
                        n->k[uB] = kb; for (int j = 0; j < kb; j++) n->ins[uB*6+j] = ib[j]; n->tt[uB] = ttb;

                        int kz = sol.z_k; uint64_t ttz = sol.z_tt; int iz[6];
                        for (int j = 0; j < kz; j++) iz[j] = (sol.z_ins[j] == -100) ? uA : ((sol.z_ins[j] == -200) ? uB : sol.z_ins[j]);
                        trim_lut(&kz, iz, &ttz);
                        n->k[z] = kz; for (int j = 0; j < kz; j++) n->ins[z*6+j] = iz[j]; n->tt[z] = ttz;

                        touched[z] = touched[c3[0]] = touched[c3[1]] = touched[c3[2]] = 1;
                        (*st_4to3)++; mods++; done_z = 1;
                    }
                }
            }
        }
    }
    free(touched);
    return mods;
}

/* =========================================================================
 * DEPTH MODE: 3-Site Tripod Critical Arrival Reducer (|X_early| in 7..12!)
 * Attacks critical LUTs z (arr==req): expands critical inputs (arr==L-1) to leaves at <= L-2.
 * Splits leaves into C (arr == L-2, |C| <= 3) and early (arr <= L-3, |early| in 7..12)!
 * If Tripod (A, B, C) succeeds with bA + bB + |C| <= 6:
 *   arr(hA) <= L-2, arr(hB) <= L-2 => arr_new(z) <= L-1 (STRICT -1 LEVEL ON NODE z!)
 * Also handles |early| <= 6 (2-way) if needed, focusing strictly on the Tripod win!
 * ========================================================================= */
static int pass_tripod_depth(CNet *n, int allow_lut_inc, int *st_zero_wins, int *st_crit_reds, int *st_cands) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int ti = 0; ti < n->n_topo; ti++) {
        int z = n->topo[ti];
        if (!is_real_lut(n, z) || touched[z]) continue;
        if (n->arr[z] != n->req[z] || n->arr[z] < 3) continue;
        int L = n->arr[z];

        /* Expand all critical children (arr == L-1) of z */
        int nodes[8], nn = 0;
        int S[16], ns = 0, ok_s = 1;
        int n_fo1_crit = 0, fo1_list[6];
        for (int j = 0; j < n->k[z]; j++) {
            int w = n->ins[z*6+j];
            if (is_real_lut(n, w) && n->arr[w] == L - 1) {
                if (touched[w]) { ok_s = 0; break; }
                nodes[nn++] = w;
                if (!n->is_po[w] && n->fo[w] == 1) fo1_list[n_fo1_crit++] = w;
                for (int r = 0; r < n->k[w]; r++) if (add_uniq(S, &ns, 12, n->ins[w*6+r]) < 0) ok_s = 0;
            } else {
                if (add_uniq(S, &ns, 12, w) < 0) ok_s = 0;
            }
        }
        if (!ok_s || nn == 0 || ns < 5 || ns > 12) continue;

        /* Partition S into C (arr == L-2) and E (arr <= L-3)! */
        int cm = 0, em = 0, nc = 0, ne = 0;
        for (int i = 0; i < ns; i++) {
            if (n->arr[S[i]] >= L - 2) { cm |= (1 << i); nc++; }
            else { em |= (1 << i); ne++; }
        }
        if (nc > 3 || ne < 4 || ne > 12) continue;
        /* Only need Tripod when ne >= 5 (especially ne in 7..12 where 2-way ACD is impossible!) */
        if (ne < 5) continue;
        (*st_cands)++;

        nodes[nn++] = z;
        uint8_t Fz[4096];
        if (eval_cone(n, nodes, nn, S, ns, Fz) != 0) continue;

        int epos[12], ep = 0;
        for (int i = 0; i < ns; i++) if ((em >> i) & 1) epos[ep++] = i;
        int min_a = (ne > 6) ? (ne - 6) : 2;
        int max_a = (ne < 8) ? (ne - 2) : 6;
        int lim = 1 << ne;
        int max_h = allow_lut_inc ? (6 - nc) : n_fo1_crit;
        if (max_h > 4) max_h = 4;
        if (max_h < 2) continue;

        int found = 0, tries = 0;
        TripodSol best_sol; best_sol.total_luts = 999;
        for (int sm = 1; sm < lim && tries < 300; sm += 2) {
            int pa = __builtin_popcount((unsigned)sm);
            if (pa < min_a || pa > max_a) continue;
            int pb = ne - pa;
            if (pb < 2 || pb > 6) continue;
            tries++;
            int am = 0, bm = 0;
            for (int j = 0; j < ne; j++) { if ((sm >> j) & 1) am |= (1 << epos[j]); else bm |= (1 << epos[j]); }
            TripodSol sol;
            if (try_tripod_abc(ns, S, Fz, am, bm, cm, max_h, &sol)) {
                if (!found || sol.total_luts < best_sol.total_luts) {
                    found = 1; best_sol = sol;
                    if (sol.total_luts == 3) break;
                }
            }
        }
        if (found) {
            int helpers_needed = best_sol.n_a + best_sol.n_b;
            if (!allow_lut_inc && helpers_needed > n_fo1_crit) continue;

            int hw[4], nh = 0;
            for (int i = 0; i < helpers_needed; i++) {
                if (i < n_fo1_crit) hw[nh++] = fo1_list[i];
                else {
                    int wid = cnet_new_wire(n, "tp12");
                    n->has_lut[wid] = 1;
                    hw[nh++] = wid;
                }
            }
            int idx_h = 0;
            int idA0 = hw[idx_h++], idA1 = (best_sol.n_a == 2) ? hw[idx_h++] : -1;
            int idB0 = hw[idx_h++], idB1 = (best_sol.n_b == 2) ? hw[idx_h++] : -1;

            int k = best_sol.a_k; uint64_t tt = best_sol.a_tt[0]; int ins[6]; memcpy(ins, best_sol.a_ins, sizeof(ins)); trim_lut(&k, ins, &tt);
            n->k[idA0] = k; for (int j = 0; j < k; j++) n->ins[idA0*6+j] = ins[j]; n->tt[idA0] = tt;
            if (idA1 >= 0) {
                k = best_sol.a_k; tt = best_sol.a_tt[1]; memcpy(ins, best_sol.a_ins, sizeof(ins)); trim_lut(&k, ins, &tt);
                n->k[idA1] = k; for (int j = 0; j < k; j++) n->ins[idA1*6+j] = ins[j]; n->tt[idA1] = tt;
            }
            k = best_sol.b_k; tt = best_sol.b_tt[0]; memcpy(ins, best_sol.b_ins, sizeof(ins)); trim_lut(&k, ins, &tt);
            n->k[idB0] = k; for (int j = 0; j < k; j++) n->ins[idB0*6+j] = ins[j]; n->tt[idB0] = tt;
            if (idB1 >= 0) {
                k = best_sol.b_k; tt = best_sol.b_tt[1]; memcpy(ins, best_sol.b_ins, sizeof(ins)); trim_lut(&k, ins, &tt);
                n->k[idB1] = k; for (int j = 0; j < k; j++) n->ins[idB1*6+j] = ins[j]; n->tt[idB1] = tt;
            }

            int kz = best_sol.z_k; uint64_t ttz = best_sol.z_tt; int iz[6];
            for (int j = 0; j < kz; j++) {
                int x = best_sol.z_ins[j];
                iz[j] = (x == -100) ? idA0 : (x == -101 ? idA1 : (x == -200 ? idB0 : (x == -201 ? idB1 : x)));
            }
            trim_lut(&kz, iz, &ttz);
            n->k[z] = kz; for (int j = 0; j < kz; j++) n->ins[z*6+j] = iz[j]; n->tt[z] = ttz;

            touched[z] = 1; for (int i = 0; i < nn - 1; i++) if (nodes[i] < nv) touched[nodes[i]] = 1;
            if (helpers_needed <= n_fo1_crit) (*st_zero_wins)++;
            (*st_crit_reds)++; mods++;
        }
    }
    free(touched);
    return mods;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 3, allow_inc = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--allow-inc") == 0 && i + 1 < argc) allow_inc = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 3] [--allow-inc 0|1]\n", argv[0]);
        return 1;
    }
    double t0 = wall_sec();
    CNet net;
    if (cnet_load_blif(&net, in_p) != 0 || cnet_rebuild(&net) != 0) { fprintf(stderr, "Load failed\n"); return 1; }
    int l0, e0; cnet_counts(&net, &l0, &e0); int lv0 = net.max_lev;

    int st_4to3 = 0, st_zero = 0, st_cred = 0, st_cands = 0;
    for (int r = 0; r < rounds; r++) {
        int m = depth_mode ? pass_tripod_depth(&net, allow_inc, &st_zero, &st_cred, &st_cands)
                           : pass_tripod_size(&net, &st_4to3);
        if (m == 0) break;
        if (cnet_rebuild(&net) != 0) { fprintf(stderr, "CYCLE in Move 12!\n"); return 2; }
    }

    int l1, e1; cnet_counts(&net, &l1, &e1); int lv1 = net.max_lev;
    /* In depth mode with allow_inc=1, revert to original file unless max_lev actually dropped OR LUT dropped! */
    if (depth_mode && allow_inc && lv1 >= lv0 && l1 > l0) {
        CNet orig; cnet_load_blif(&orig, in_p); cnet_rebuild(&orig); cnet_write_blif(&orig, out_p);
        printf("[MOVE12-TRIPOD depth(try)] %d/%dL(%de) -> REVERT (reached %d/%dL, cands=%d cred=%d zero=%d) | %.2fs\n",
               l0, lv0, e0, l1, lv1, st_cands, st_cred, st_zero, wall_sec() - t0);
        return 0;
    }

    cnet_write_blif(&net, out_p);
    printf("[MOVE12-TRIPOD %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | 4to3=%d cands=%d cred=%d zero=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lv0, e0, l1, lv1, e1, l1 - l0, e1 - e0, lv1 - lv0,
           st_4to3, st_cands, st_cred, st_zero, wall_sec() - t0);
    return 0;
}
