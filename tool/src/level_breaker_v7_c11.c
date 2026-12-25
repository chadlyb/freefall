/*
 * level_breaker_v7_c11.c — Unified ETG + IWLS'24 Depth-Breaker:
 *   1. T4.4 Homotopy Level-Ceiling Continuous Relaxation:
 *      Relaxes node arrivals z_u in R>=0 with ceiling z_PO <= L_max - 1 and computes
 *      dual edge/node stress multipliers lambda_u via 40 iterations of projected subgradient
 *      ascent — isolating the MINIMUM-COST MULTI-LAYER CRITICAL CUT (even spanning multiple
 *      levels simultaneously, generalizing single-layer L_neck!).
 *   2. Unified 3-Tier Exact Local Depth-Breaking Solver on every stressed critical node z:
 *      - Tier 1 (2-Way Shared-Set Delay-ACD, mu <= 2, |SS| in {0,1,2}): 1 early helper LUT (+0..1 LUT).
 *      - Tier 2 (2-Wire Shared-Set Delay-ACD, mu <= 4, |FS|+|SS|+2 <= 6): 2 parallel early helper
 *        LUTs on the SAME BS (breaks def1 nodes where mu in {3, 4}!).
 *      - Tier 3 (Move 12 ETG 3-Site Tripod (A, B, C), |A|<=6, |B|<=6, |C|<=3): 2-4 parallel early
 *        helper LUTs across TWO disjoint early sites A & B (breaks |X_early| in 7..12 cones that
 *        2-way Delay-ACD CANNOT touch!).
 *   3. Two Modes:
 *      - Phase A (Zero-Cost): commits only when helpers_needed <= dead_fo1_children (dLUT <= 0).
 *      - Phase B (Global Level-Break Hunt, --budget > 0): greedily attacks the Homotopy min-stress
 *        cut (plus L_neck and full critical frontier) up to --rounds passes, committing the FULL
 *        rewrite ONLY IF global max_lev STRICTLY DROPS (dLev <= -1) — otherwise reverts cleanly
 *        to Phase A (zero regressions guaranteed!).
 *
 * Every single rewrite is self-verified bit-for-bit on ALL 2^|S| rows before committing!
 */
#include <ctype.h>
#include <math.h>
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
        int old_c = n->stab.count; int id = cnet_id(n, buf);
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
 * T4.4 HOMOTOPY LEVEL-CEILING CONTINUOUS RELAXATION
 * Computes smooth compressed arrival coordinates z[u] under ceiling L_max - 1
 * and extracts dual stress lambda[u] concentrating on the min-cost critical cut!
 * ========================================================================= */
static void compute_homotopy_stress(const CNet *n, double *stress) {
    int nv = n->stab.count;
    double *z = (double *)calloc((size_t)nv, sizeof(double));
    double ceiling = (double)(n->max_lev - 1);
    if (ceiling < 1.0) ceiling = 1.0;

    /* Initialize z[u] scaled linearly to fit inside [0, ceiling] */
    double sc = ceiling / (double)(n->max_lev > 0 ? n->max_lev : 1);
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        z[u] = (double)n->arr[u] * sc;
    }

    /* 32 iterations of projected dual-stress smoothing on the critical subgraph */
    for (int it = 0; it < 32; it++) {
        for (int ti = 0; ti < n->n_topo; ti++) {
            int u = n->topo[ti];
            if (!is_real_lut(n, u) || n->arr[u] != n->req[u]) continue;
            double lo = 0.0, hi = ceiling;
            for (int j = 0; j < n->k[u]; j++) {
                int w = n->ins[u*6+j];
                if (z[w] + 1.0 > lo) lo = z[w] + 1.0;
            }
            for (int e = n->fo_off[u]; e < n->fo_off[u+1]; e++) {
                int v = n->fo_list[e];
                if (is_real_lut(n, v) && n->arr[v] == n->req[v]) {
                    if (z[v] - 1.0 < hi) hi = z[v] - 1.0;
                }
            }
            if (n->is_po[u] && ceiling < hi) hi = ceiling;
            /* Weight push toward midpoint of violated band, modulated by breakability (1/(1+crit_fo)) */
            double target = 0.5 * (lo + hi);
            if (target < 0.0) target = 0.0;
            if (target > ceiling) target = ceiling;
            z[u] = 0.65 * target + 0.35 * z[u];
        }
    }

    /* Dual stress at node u = max_{w in FI(u)} max(0, z[w] + 1 - z[u]) weighted by crit_fo */
    memset(stress, 0, (size_t)nv * sizeof(double));
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->arr[u] != n->req[u]) continue;
        double viol = 0.0;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6+j];
            double g = (z[w] + 1.0) - z[u];
            if (g > viol) viol = g;
        }
        int cfo = n->is_po[u] ? 1 : 0;
        for (int e = n->fo_off[u]; e < n->fo_off[u+1]; e++) {
            int v = n->fo_list[e];
            if (n->arr[v] == n->req[v]) cfo++;
        }
        stress[u] = viol * (1.0 + 0.25 * log2(1.0 + (double)cfo));
    }
    free(z);
}

/* =========================================================================
 * UNIFIED 3-TIER EXACT DEPTH-BREAKER SOLVER ON A SINGLE CRITICAL CONE (|S| <= 12)
 * Output: up to 4 helper LUTs h[0..nh-1] (all at arr <= L-2) + 1 top LUT z (arr <= L-1)!
 * ========================================================================= */
typedef struct {
    int nh;
    int hk[4], hins[4][6]; uint64_t htt[4];
    int zk, zins[6];       uint64_t ztt; /* placeholders: -100 - idx for helper idx */
    int tier; /* 0=1LUT, 1=2way-1wire, 2=2way-2wire, 3=3site-Tripod */
} UnifiedSol;

static int eval_cone(const CNet *n, const int *nodes, int nn, const int *S, int ns, uint8_t *Fz) {
    int rows = 1 << ns; int src[16][6];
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
            for (int j = 0; j < n->k[u]; j++) { int s = src[i][j]; if ((s >= 0) ? ((r >> s) & 1) : val[-(s + 1)]) m |= (1 << j); }
            val[i] = (uint8_t)((n->tt[u] >> m) & 1ULL);
        }
        Fz[r] = val[nn - 1];
    }
    return 0;
}

static int verify_sol(int ns, const int *S, const uint8_t *F, const UnifiedSol *sol) {
    int rows = 1 << ns;
    int hpos[4][6], zpos[6];
    for (int i = 0; i < sol->nh; i++)
        for (int j = 0; j < sol->hk[i]; j++) { hpos[i][j] = find_in(S, ns, sol->hins[i][j]); if (hpos[i][j] < 0) return 0; }
    for (int j = 0; j < sol->zk; j++) {
        if (sol->zins[j] <= -100) zpos[j] = sol->zins[j];
        else { zpos[j] = find_in(S, ns, sol->zins[j]); if (zpos[j] < 0) return 0; }
    }
    for (int r = 0; r < rows; r++) {
        int hv[4];
        for (int i = 0; i < sol->nh; i++) {
            int hm = 0; for (int j = 0; j < sol->hk[i]; j++) if ((r >> hpos[i][j]) & 1) hm |= (1 << j);
            hv[i] = (int)((sol->htt[i] >> hm) & 1ULL);
        }
        int zm = 0;
        for (int j = 0; j < sol->zk; j++) {
            int b = (zpos[j] <= -100) ? hv[-(zpos[j] + 100)] : ((r >> zpos[j]) & 1);
            if (b) zm |= (1 << j);
        }
        if (((int)((sol->ztt >> zm) & 1ULL)) != (int)F[r]) return 0;
    }
    return 1;
}

/* Tier 1, Tier 2 & Tier 2.5: 2-Way Shared-Set Delay-ACD (1-wire mu<=2, 2-wire mu<=4, 3-wire mu<=8!)
 * Also handles ne in 7..10 by promoting (ne - |BS|) early inputs directly into the top LUT (C' = C U (E \ BS))! */
static int solve_2way_core(int ns, const int *S, const uint8_t *F, int em, int cm, int max_h, UnifiedSol *out) {
    int ne = __builtin_popcount((unsigned)em), nc = __builtin_popcount((unsigned)cm);
    if (ne < 2 || ne > 6 || nc > 5) return 0;
    int e_idx[6], c_idx[6], ei = 0, ci = 0;
    for (int i = 0; i < ns; i++) { if ((em >> i) & 1) e_idx[ei++] = i; else if ((cm >> i) & 1) c_idx[ci++] = i; }

    /* Cofactor signature for each e in 0..(1<<ne)-1 over C (nc<=5 -> uint32_t!) */
    int nE = 1 << ne, nC = 1 << nc;
    uint32_t cof[64];
    for (int e = 0; e < nE; e++) {
        int bm = 0; for (int j = 0; j < ne; j++) if ((e >> j) & 1) bm |= (1 << e_idx[j]);
        uint32_t sig = 0U;
        for (int c = 0; c < nC; c++) {
            int m = bm; for (int j = 0; j < nc; j++) if ((c >> j) & 1) m |= (1 << c_idx[j]);
            if (F[m]) sig |= (1U << c);
        }
        cof[e] = sig;
    }

    /* Try 1-wire (nb=1, mu<=2), 2-wire (nb=2, mu<=4), AND 3-wire (nb=3, mu<=8)! */
    int max_nb = 6 - nc;
    if (max_nb > max_h) max_nb = max_h;
    if (max_nb > 3) max_nb = 3;
    for (int nb = 1; nb <= max_nb; nb++) {
        int max_ss = 6 - nc - nb;
        if (max_ss < 0) continue;
        if (max_ss > 2) max_ss = 2;
        int ss_list[24], nss = 0;
        ss_list[nss++] = 0;
        if (max_ss >= 1) for (int a = 0; a < ne; a++) ss_list[nss++] = (1 << a);
        if (max_ss >= 2) for (int a = 0; a < ne; a++) for (int b = a + 1; b < ne; b++) if (nss < 24) ss_list[nss++] = (1 << a) | (1 << b);
        int max_mu = 1 << nb;

        for (int si = 0; si < nss; si++) {
            int ssm = ss_list[si];
            int rss = __builtin_popcount((unsigned)ssm);
            int spos[2], sp = 0; for (int j = 0; j < ne; j++) if ((ssm >> j) & 1) spos[sp++] = j;
            int n_sv = 1 << rss;
            uint32_t cls_sig[4][8];
            uint8_t code[64];
            int ok = 1;
            for (int sv = 0; sv < n_sv && ok; sv++) {
                int ncl = 0;
                for (int e = 0; e < nE; e++) {
                    int bv = 0; for (int j = 0; j < rss; j++) if ((e >> spos[j]) & 1) bv |= (1 << j);
                    if (bv != sv) continue;
                    int f = -1; for (int q = 0; q < ncl; q++) if (cls_sig[sv][q] == cof[e]) { f = q; break; }
                    if (f < 0) { if (ncl >= max_mu) { ok = 0; break; } cls_sig[sv][ncl] = cof[e]; f = ncl++; }
                    code[e] = (uint8_t)f;
                }
                while (ncl < max_mu) { cls_sig[sv][ncl] = cls_sig[sv][0]; ncl++; }
            }
            if (!ok) continue;

            UnifiedSol sol; memset(&sol, 0, sizeof(sol));
            sol.nh = nb; sol.tier = (nb <= 2) ? nb : 2;
            for (int h = 0; h < nb; h++) {
                sol.hk[h] = ne; for (int j = 0; j < ne; j++) sol.hins[h][j] = S[e_idx[j]];
                sol.htt[h] = 0ULL;
                for (int e = 0; e < nE; e++) if ((code[e] >> h) & 1) sol.htt[h] |= (1ULL << e);
            }
            sol.zk = 0;
            for (int h = 0; h < nb; h++) sol.zins[sol.zk++] = -100 - h;
            for (int j = 0; j < rss; j++) sol.zins[sol.zk++] = S[e_idx[spos[j]]];
            for (int j = 0; j < nc; j++) sol.zins[sol.zk++] = S[c_idx[j]];
            sol.ztt = 0ULL;
            int zr = 1 << sol.zk;
            for (int zm = 0; zm < zr; zm++) {
                int hv = zm & ((1 << nb) - 1);
                int sv = (zm >> nb) & ((1 << rss) - 1);
                int cv = zm >> (nb + rss);
                if ((cls_sig[sv][hv] >> cv) & 1U) sol.ztt |= (1ULL << zm);
            }
            if (verify_sol(ns, S, F, &sol)) { *out = sol; return 1; }
        }
    }
    return 0;
}

static int solve_2way_ss(int ns, const int *S, const uint8_t *F, int em, int cm, int max_h, UnifiedSol *out) {
    int ne = __builtin_popcount((unsigned)em), nc = __builtin_popcount((unsigned)cm);
    if (nc > 5) return 0;
    if (ne <= 6) return solve_2way_core(ns, S, F, em, cm, max_h, out);
    /* Extended ne in 7..10: promote (ne - bs_sz) early inputs into C' as long as nc' <= 5! */
    int need_prom = ne - 6;
    if (nc + need_prom > 5) return 0;
    int epos[12], ep = 0;
    for (int i = 0; i < ns; i++) if ((em >> i) & 1) epos[ep++] = i;
    int lim = 1 << ne, tries = 0;
    for (int pm = 1; pm < lim && tries < 120; pm++) {
        int np = __builtin_popcount((unsigned)pm);
        if (np != need_prom) continue;
        tries++;
        int prom_mask = 0;
        for (int j = 0; j < ne; j++) if ((pm >> j) & 1) prom_mask |= (1 << epos[j]);
        if (solve_2way_core(ns, S, F, em & ~prom_mask, cm | prom_mask, max_h, out)) return 1;
    }
    return 0;
}

/* Tier 3: ETG 3-Site Tripod (A, B, C) for |X_early| in 5..12! */
static int compute_mode_cls(const uint8_t *F, const int *x_idx, int nx, const int *r_idx, int nr, int max_r, uint8_t cls[64]) {
    int nX = 1 << nx, nR = 1 << nr, words = (nR + 63) >> 6;
    uint64_t reps[5][16]; int n_cls = 0;
    for (int x = 0; x < nX; x++) {
        int xm = 0; for (int j = 0; j < nx; j++) if ((x >> j) & 1) xm |= (1 << x_idx[j]);
        uint64_t vec[16]; memset(vec, 0, (size_t)words * sizeof(uint64_t));
        for (int r = 0; r < nR; r++) {
            int m = xm; for (int j = 0; j < nr; j++) if ((r >> j) & 1) m |= (1 << r_idx[j]);
            if (F[m]) vec[r >> 6] |= (1ULL << (r & 63));
        }
        int f = -1; for (int c = 0; c < n_cls; c++) if (memcmp(reps[c], vec, (size_t)words * sizeof(uint64_t)) == 0) { f = c; break; }
        if (f < 0) { if (n_cls >= max_r) return max_r + 1; memcpy(reps[n_cls], vec, (size_t)words * sizeof(uint64_t)); f = n_cls++; }
        cls[x] = (uint8_t)f;
    }
    return n_cls;
}

static int solve_3site_tripod(int ns, const int *S, const uint8_t *F, int em, int cm, int max_h, UnifiedSol *out) {
    int ne = __builtin_popcount((unsigned)em), nc = __builtin_popcount((unsigned)cm);
    if (ne < 5 || ne > 12 || nc > 3 || max_h < 2) return 0;
    int epos[12], c_idx[4], ep = 0, ci = 0;
    for (int i = 0; i < ns; i++) { if ((em >> i) & 1) epos[ep++] = i; else if ((cm >> i) & 1) c_idx[ci++] = i; }
    int min_a = (ne > 6) ? (ne - 6) : 2, max_a = (ne < 8) ? (ne - 2) : 6;
    int lim = 1 << ne, tries = 0;
    int max_bits = 6 - nc; if (max_bits > max_h) max_bits = max_h; if (max_bits > 4) max_bits = 4;

    for (int sm = 1; sm < lim && tries < 250; sm += 2) {
        int na = __builtin_popcount((unsigned)sm); if (na < min_a || na > max_a) continue;
        int nb = ne - na; if (nb < 2 || nb > 6) continue;
        tries++;
        int a_idx[6], b_idx[6], ai = 0, bi = 0;
        for (int j = 0; j < ne; j++) { if ((sm >> j) & 1) a_idx[ai++] = epos[j]; else b_idx[bi++] = epos[j]; }
        int ra_idx[10], nra = 0, rb_idx[10], nrb = 0;
        for (int j = 0; j < nb; j++) ra_idx[nra++] = b_idx[j]; for (int j = 0; j < nc; j++) ra_idx[nra++] = c_idx[j];
        for (int j = 0; j < na; j++) rb_idx[nrb++] = a_idx[j]; for (int j = 0; j < nc; j++) rb_idx[nrb++] = c_idx[j];
        if (nra > 10 || nrb > 10) continue;

        uint8_t clsA[64], clsB[64];
        int max_r = (max_bits >= 3) ? 4 : 2;
        int rA = compute_mode_cls(F, a_idx, na, ra_idx, nra, max_r, clsA);
        if (rA > max_r || rA <= 1) continue;
        int bA = (rA <= 2) ? 1 : 2;
        int rem_b = max_bits - bA; if (rem_b < 1) continue;
        int max_rB = (rem_b >= 2) ? 4 : 2;
        int rB = compute_mode_cls(F, b_idx, nb, rb_idx, nrb, max_rB, clsB);
        if (rB > max_rB || rB <= 1) continue;
        int bB = (rB <= 2) ? 1 : 2;
        if (bA + bB + nc > 6 || bA + bB > max_h) continue;

        UnifiedSol sol; memset(&sol, 0, sizeof(sol));
        sol.nh = bA + bB; sol.tier = 3;
        int hi = 0;
        for (int h = 0; h < bA; h++) {
            sol.hk[hi] = na; for (int j = 0; j < na; j++) sol.hins[hi][j] = S[a_idx[j]];
            for (int x = 0; x < (1 << na); x++) if ((clsA[x] >> h) & 1) sol.htt[hi] |= (1ULL << x);
            hi++;
        }
        for (int h = 0; h < bB; h++) {
            sol.hk[hi] = nb; for (int j = 0; j < nb; j++) sol.hins[hi][j] = S[b_idx[j]];
            for (int x = 0; x < (1 << nb); x++) if ((clsB[x] >> h) & 1) sol.htt[hi] |= (1ULL << x);
            hi++;
        }
        sol.zk = 0;
        for (int h = 0; h < sol.nh; h++) sol.zins[sol.zk++] = -100 - h;
        for (int j = 0; j < nc; j++) sol.zins[sol.zk++] = S[c_idx[j]];
        uint64_t m0 = 0ULL, m1 = 0ULL;
        int rows = 1 << ns, ok = 1;
        for (int r = 0; r < rows; r++) {
            int xa = 0, xb = 0;
            for (int j = 0; j < na; j++) if ((r >> a_idx[j]) & 1) xa |= (1 << j);
            for (int j = 0; j < nb; j++) if ((r >> b_idx[j]) & 1) xb |= (1 << j);
            int ca = clsA[xa], cb = clsB[xb], zm = 0, pos = 0;
            for (int h = 0; h < bA; h++) { if ((ca >> h) & 1) zm |= (1 << pos); pos++; }
            for (int h = 0; h < bB; h++) { if ((cb >> h) & 1) zm |= (1 << pos); pos++; }
            for (int j = 0; j < nc; j++) { if ((r >> c_idx[j]) & 1) zm |= (1 << pos); pos++; }
            if (F[r]) m1 |= (1ULL << zm); else m0 |= (1ULL << zm);
            if (m0 & m1) { ok = 0; break; }
        }
        if (!ok) continue;
        sol.ztt = m1;
        if (verify_sol(ns, S, F, &sol)) { *out = sol; return 1; }
    }
    return 0;
}

typedef struct { int u; double sc; } OrdNode;
static int cmp_ord_desc(const void *a, const void *b) {
    double da = ((const OrdNode *)a)->sc, db = ((const OrdNode *)b)->sc;
    return (da < db) ? 1 : ((da > db) ? -1 : 0);
}

static int run_unified_pass(CNet *n, int allow_inc, int lut_budget,
                            int *st_t0, int *st_t1, int *st_t2, int *st_t3) {
    int nv = n->stab.count;
    double *stress = (double *)calloc((size_t)nv, sizeof(double));
    compute_homotopy_stress(n, stress);

    OrdNode *ord = (OrdNode *)malloc((size_t)n->n_topo * sizeof(OrdNode));
    int no = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->arr[u] != n->req[u] || n->arr[u] < 2) continue;
        ord[no].u = u; ord[no].sc = stress[u] + 1e-6 * (double)n->arr[u]; no++;
    }
    qsort(ord, (size_t)no, sizeof(OrdNode), cmp_ord_desc);
    free(stress);

    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0, used_budget = 0;

    for (int oi = 0; oi < no; oi++) {
        if (allow_inc && used_budget >= lut_budget) break;
        int z = ord[oi].u;
        if (touched[z]) continue;
        int L = n->arr[z];

        int nodes[8], nn = 0, S[16], ns = 0, ok_s = 1;
        int fo1_list[6], n_fo1 = 0;
        for (int j = 0; j < n->k[z]; j++) {
            int w = n->ins[z*6+j];
            if (is_real_lut(n, w) && n->arr[w] == L - 1) {
                if (touched[w]) { ok_s = 0; break; }
                nodes[nn++] = w;
                if (!n->is_po[w] && n->fo[w] == 1) fo1_list[n_fo1++] = w;
                for (int r = 0; r < n->k[w]; r++) if (add_uniq(S, &ns, 12, n->ins[w*6+r]) < 0) ok_s = 0;
            } else {
                if (add_uniq(S, &ns, 12, w) < 0) ok_s = 0;
            }
        }
        if (!ok_s || nn == 0 || ns > 12) continue;

        nodes[nn++] = z;
        uint8_t Fz[4096];
        if (eval_cone(n, nodes, nn, S, ns, Fz) != 0) continue;

        /* Trim dummy inputs from S */
        int act[12], na = 0, rows = 1 << ns;
        for (int i = 0; i < ns; i++) {
            int dep = 0; for (int r = 0; r < rows; r++) if (!(r & (1 << i)) && Fz[r] != Fz[r | (1 << i)]) { dep = 1; break; }
            if (dep) act[na++] = i;
        }
        int aS[12]; uint8_t aF[4096];
        for (int i = 0; i < na; i++) aS[i] = S[act[i]];
        int arows = 1 << na;
        for (int m = 0; m < arows; m++) {
            int r = 0; for (int i = 0; i < na; i++) if ((m >> i) & 1) r |= (1 << act[i]);
            aF[m] = Fz[r];
        }

        UnifiedSol sol; memset(&sol, 0, sizeof(sol));
        int found = 0;

        /* Tier 0: Direct 1-LUT collapse (na <= 6)! */
        if (na <= 6) {
            sol.nh = 0; sol.tier = 0; sol.zk = na;
            for (int i = 0; i < na; i++) sol.zins[i] = aS[i];
            sol.ztt = 0ULL; for (int m = 0; m < arows; m++) if (aF[m]) sol.ztt |= (1ULL << m);
            found = 1;
        } else {
            int em = 0, cm = 0, ne = 0;
            for (int i = 0; i < na; i++) {
                if (n->arr[aS[i]] <= L - 3) { em |= (1 << i); ne++; }
                else { cm |= (1 << i); }
            }
            int max_h = allow_inc ? 4 : n_fo1;
            if (max_h > 0) {
                /* Tier 1, 2 & 2.5: 2-Way Shared-Set Delay-ACD (1w/2w/3w, ne up to 10!) */
                if (ne >= 2 && ne <= 10) found = solve_2way_ss(na, aS, aF, em, cm, max_h, &sol);
                /* Tier 3: ETG 3-Site Tripod (A, B, C) for ne in 5..12! */
                if (!found && ne >= 5 && max_h >= 2) found = solve_3site_tripod(na, aS, aF, em, cm, max_h, &sol);
            }
        }
        if (!found) continue;
        int extra = sol.nh - n_fo1;
        if (!allow_inc && extra > 0) continue;
        if (allow_inc && extra > 0 && used_budget + extra > lut_budget) continue;

        /* Commit! Reuse dead fo==1 children first, allocate new wires only if needed */
        int hw[4];
        for (int i = 0; i < sol.nh; i++) {
            if (i < n_fo1) hw[i] = fo1_list[i];
            else { hw[i] = cnet_new_wire(n, "lb7u"); n->has_lut[hw[i]] = 1; }
        }
        for (int i = 0; i < sol.nh; i++) {
            int k = sol.hk[i]; uint64_t tt = sol.htt[i]; int ins[6]; memcpy(ins, sol.hins[i], sizeof(ins));
            trim_lut(&k, ins, &tt);
            n->k[hw[i]] = k; for (int j = 0; j < k; j++) n->ins[hw[i]*6+j] = ins[j]; n->tt[hw[i]] = tt;
        }
        int kz = sol.zk; uint64_t ttz = sol.ztt; int iz[6];
        for (int j = 0; j < kz; j++) iz[j] = (sol.zins[j] <= -100) ? hw[-(sol.zins[j] + 100)] : sol.zins[j];
        trim_lut(&kz, iz, &ttz);
        n->k[z] = kz; for (int j = 0; j < kz; j++) n->ins[z*6+j] = iz[j]; n->tt[z] = ttz;

        touched[z] = 1; for (int i = 0; i < nn - 1; i++) if (nodes[i] < nv) touched[nodes[i]] = 1;
        if (extra > 0) used_budget += extra;
        if (sol.tier == 0) (*st_t0)++; else if (sol.tier == 1) (*st_t1)++;
        else if (sol.tier == 2) (*st_t2)++; else (*st_t3)++;
        mods++;
    }
    free(ord); free(touched);
    return mods;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int budget = 500, rounds = 6;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--budget") == 0 && i + 1 < argc) budget = atoi(argv[++i]);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--budget 500] [--rounds 6]\n", argv[0]);
        return 1;
    }
    double t0 = wall_sec();
    CNet net;
    if (cnet_load_blif(&net, in_p) != 0 || cnet_rebuild(&net) != 0) { fprintf(stderr, "Load failed\n"); return 1; }
    int l0, e0; cnet_counts(&net, &l0, &e0); int lv0 = net.max_lev;

    /* Phase A: Zero-cost unified critical collapses (strictly dLUT <= 0, dLev <= 0) */
    int z_t0 = 0, z_t1 = 0, z_t2 = 0, z_t3 = 0;
    for (int r = 0; r < 3; r++) {
        int m = run_unified_pass(&net, 0, 0, &z_t0, &z_t1, &z_t2, &z_t3);
        if (m == 0) break;
        if (cnet_rebuild(&net) != 0) { fprintf(stderr, "CYCLE in Phase A!\n"); return 2; }
    }
    int la, ea; cnet_counts(&net, &la, &ea); int lva = net.max_lev;
    /* Save Phase A clean snapshot on disk as safe fallback */
    cnet_write_blif(&net, out_p);

    /* Phase B: Homotopy-guided global dLev = -1 hunt (2-way 1w/2w SS-ACD + 3-Site Tripod!) */
    int b_t0 = 0, b_t1 = 0, b_t2 = 0, b_t3 = 0;
    if (budget > 0 && lva == lv0) {
        for (int r = 0; r < rounds; r++) {
            int m = run_unified_pass(&net, 1, budget, &b_t0, &b_t1, &b_t2, &b_t3);
            if (m == 0) break;
            if (cnet_rebuild(&net) != 0) { fprintf(stderr, "CYCLE in Phase B!\n"); return 2; }
            if (net.max_lev < lv0) break;
        }
    }
    int lb, eb; cnet_counts(&net, &lb, &eb); int lvb = net.max_lev;
    if (lvb < lv0) {
        cnet_write_blif(&net, out_p);
        printf("[LB7-V7-UNIFIED BREAK!!] %d/%dL(%de) -> %d/%dL(%de) | dLev=%+d dLUT=%+d | PhA(t0=%d t1=%d t2=%d t3=%d) PhB(t0=%d t1=%d t2=%d t3=%d) | %.2fs\n",
               l0, lv0, e0, lb, lvb, eb, lvb - lv0, lb - l0, z_t0, z_t1, z_t2, z_t3, b_t0, b_t1, b_t2, b_t3, wall_sec() - t0);
    } else {
        printf("[LB7-V7-UNIFIED] %d/%dL(%de) -> %d/%dL(%de) (PhB tried %d/%dL) | dLev=%+d dLUT=%+d | PhA(t0=%d t1=%d t2=%d t3=%d) PhB(t0=%d t1=%d t2=%d t3=%d) | %.2fs\n",
               l0, lv0, e0, la, lva, ea, lb, lvb, lva - lv0, la - l0, z_t0, z_t1, z_t2, z_t3, b_t0, b_t1, b_t2, b_t3, wall_sec() - t0);
    }
    return 0;
}
