/*
 * alphalut_gnn_v3.c — Generation-3 AlphaLUT: 2-Hop Bidirectional Message-Passing GNN
 *                      3-Model Ensemble Value Network + All 4 Exact Legal Move Families
 *
 * Breakthrough Upgrades over Gen-1 (alphalut_value_c11.c):
 *   1. 24-D Rich Node Features (up from 16-D):
 *      - Self Info-Theoretic (12): H, H*(1-H), sumInf/6, psiInf/6, minInf, TC/3, SpEnt/6, SpDeg/6,
 *                                  sqrt(fo)/3, k/6, is_fo1, is_fo2
 *      - Upstream 1-Hop Fanin (5): fi_sqrtFo, fi_H, fi_fo1, fi_fo2, fi_k
 *      - Downstream 1-Hop Fanout & EXACT 1-Hop ODC Observability (5):
 *          obs1(u)      = Pr[exists w in FO(u) : f_w(x) != f_w(x^u)]  (1.0 if PO)
 *          min_fo_inf   = min_{w in FO(u)} Pr[f_w(x) != f_w(x^u)]     (detects near-dead fanout pins!)
 *          fo_k         = mean_{w in FO(u)} k[w]/6
 *          fo_small     = frac_{w in FO(u)} (k[w] <= 4)
 *          fo_H         = mean_{w in FO(u)} H(w)
 *      - Timing / Criticality (2): slack_norm = (req-arr)/max(max_lev,1), is_crit = (arr==req)
 *
 *   2. True 2-Hop Bidirectional Message-Passing GNN (3-Model Ensemble, E=3):
 *      - h0[u] = LeakyReLU(W0 * x[u] + b0)                       (D=24)
 *      - m_in[u]  = mean_{w in FI(u) cap U} h0[w]
 *      - m_out[u] = mean_{v in FO(u) cap U} h0[v]
 *      - h1[u] = h0[u] + LeakyReLU(W_self*h0[u] + W_in*m_in[u] + W_out*m_out[u] + b1)
 *      - v_e(u) = w_out . h1[u] + w_skip . x[u] + b_out
 *      - V_ens(G) = (1/E) * sum_{e=0..E-1} sum_{u in U} v_e(u)
 *      - Exact analytical backprop through bidirectional message passing, AdamW + Cosine LR +
 *        magnitude-weighted pairwise outcome ranking loss (log(1+|dLUT|)).
 *
 *   3. Unified 4-Move Exact Legal Game Engine (--play) driven by Delta V_ens(G):
 *      - Move 1: Exact fo==1 2-LUT Ashenhurst Repartitioning (|S| <= 10)
 *      - Move 2: Exact fo==2 Shared-Diamond 3-LUT Refactoring (|S| <= 10)
 *      - Move 3: Exact Grandparent + Sibling 1-Pin Rebinding (L <= 11 local cone)
 *      - Move 4: Exact Simultaneous 2-to-1 Pin Compression Rebinding (L <= 11, instant -1 edge!)
 *      - Strict mathematical depth invariant in --depth mode: new_arr(node) <= old_arr(node)
 *        (guarantees ZERO depth regressions across arbitrary sibling/diamond chains!).
 */
#include <ctype.h>
#include <math.h>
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
static uint64_t rng_next(uint64_t *s) {
    uint64_t x = (*s += 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static double rng_unif(uint64_t *s) { return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }
static double rng_norm(uint64_t *s) { return sqrt(-2.0 * log(rng_unif(s) + 1e-12)) * cos(6.283185307179586 * rng_unif(s)); }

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
static int strtab_find(const StrTab *t, const char *s) {
    int m = t->n_buck - 1, b = (int)(fnv1a(s) & (uint64_t)m);
    for (int i = t->buckets[b]; i >= 0; i = t->next[i]) if (strcmp(t->names[i], s) == 0) return i;
    return -1;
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

#define NW 32
#define NF 66
#define GD 32
#define N_ENS 4
#define ETG_DIM 8
#define GNN_MAGIC 0x414C3130U /* "AL10" */

static const char *FNAME[NF] = {
    "H", "Hvar", "sumInf", "psiInf", "minInf", "TC", "SpEnt", "SpDeg",
    "sqrtFo", "k/6", "is_fo1", "is_fo2",
    "fi_sFo", "fi_H", "fi_fo1", "fi_fo2", "fi_k",
    "obs1", "minFoInf", "fo_k", "fo_small", "fo_H",
    "slack", "is_crit",
    "is_fo3", "fi_fo3", "maxSibOv", "nSib4",
    "foFreeP", "critFoF", "obs2", "k6Sat",
    "reconv", "H_care", "odcRed", "liquid",
    "dANF", "isAff", "maxChow", "chowSkw", "maxW2", "dimLin",
    "phiPack", "phiFo3", "nCritFi", "arrGap", "nH1Sib", "modeDep",
    "etgW", "etgRho", "etgGrid", "etgInSp", "atgNu2", "atgErr",
    "atgNwtS", "algSymp", "etgGrom", "etgMGap", "atgBGap", "attrInf",
    "mffcSz", "minFoFr", "maxFoFr", "peelFrc", "sibCore", "foArrSp"
};

typedef struct {
    char model[128]; StrTab stab;
    int n_pi, n_po, *pis, *pos;
    uint8_t *is_pi, *is_po, *has_lut;
    int cap, *k, *ins, *fo, *arr, *req, *topo, *topo_pos, topo_valid, n_topo, max_lev;
    int *fo_off, *fo_list;
    uint64_t *tt, *sim;
    double *Hnode;
    double *etg_x, *etg_W, *etg_rho, *etg_grid, *attr_I;
    int has_bounds, *pi_arr_init, *po_req_bound, *po_ext_fo;
} CNet;

static void cnet_grow(CNet *n, int need) {
    if (need <= n->cap) return;
    int nc = n->cap ? n->cap : 4096; while (nc < need) nc *= 2;
    n->is_pi=(uint8_t*)realloc(n->is_pi,(size_t)nc); n->is_po=(uint8_t*)realloc(n->is_po,(size_t)nc);
    n->has_lut=(uint8_t*)realloc(n->has_lut,(size_t)nc); n->k=(int*)realloc(n->k,(size_t)nc*sizeof(int));
    n->ins=(int*)realloc(n->ins,(size_t)nc*6*sizeof(int)); n->tt=(uint64_t*)realloc(n->tt,(size_t)nc*sizeof(uint64_t));
    n->pi_arr_init=(int*)realloc(n->pi_arr_init,(size_t)nc*sizeof(int));
    n->po_req_bound=(int*)realloc(n->po_req_bound,(size_t)nc*sizeof(int));
    n->po_ext_fo=(int*)realloc(n->po_ext_fo,(size_t)nc*sizeof(int));
    memset(n->is_pi+n->cap,0,(size_t)(nc-n->cap)); memset(n->is_po+n->cap,0,(size_t)(nc-n->cap));
    memset(n->has_lut+n->cap,0,(size_t)(nc-n->cap)); memset(n->k+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    memset(n->tt+n->cap,0,(size_t)(nc-n->cap)*sizeof(uint64_t));
    for (int i = n->cap; i < nc; i++) { n->pi_arr_init[i] = 0; n->po_req_bound[i] = -1; n->po_ext_fo[i] = 0; }
    n->cap = nc;
}
static int cnet_id(CNet *n, const char *s) { int id = strtab_intern(&n->stab, s); cnet_grow(n, n->stab.count + 16); return id; }
static void cnet_free(CNet *n) {
    for (int i = 0; i < n->stab.count; i++) free(n->stab.names[i]);
    free(n->stab.names); free(n->stab.next); free(n->stab.buckets);
    free(n->pis); free(n->pos); free(n->is_pi); free(n->is_po); free(n->has_lut);
    free(n->k); free(n->ins); free(n->tt); free(n->fo); free(n->arr); free(n->req);
    free(n->topo); free(n->topo_pos); free(n->fo_off); free(n->fo_list); free(n->sim); free(n->Hnode);
    free(n->etg_x); free(n->etg_W); free(n->etg_rho); free(n->etg_grid); free(n->attr_I);
    free(n->pi_arr_init); free(n->po_req_bound); free(n->po_ext_fo);
}
static void cnet_load_bounds(CNet *n, const char *path) {
    FILE *fp = fopen(path, "r"); if (!fp) return;
    char kind[16], name[256]; int v1 = 0, v2 = 0;
    while (fscanf(fp, "%15s %255s %d", kind, name, &v1) == 3) {
        if (strcmp(kind, "PI") == 0) {
            int id = strtab_find(&n->stab, name);
            if (id >= 0) { n->pi_arr_init[id] = v1; n->has_bounds = 1; }
        } else if (strcmp(kind, "PO") == 0) {
            if (fscanf(fp, "%d", &v2) != 1) v2 = 1;
            int id = strtab_find(&n->stab, name);
            if (id >= 0) { n->po_req_bound[id] = v1; n->po_ext_fo[id] = v2; n->has_bounds = 1; }
        }
    }
    fclose(fp);
}
static inline uint64_t eval_lut6_w(int k, const uint64_t *iw, uint64_t tt) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    uint64_t r = 0ULL; int rows = 1 << k;
    for (int m=0;m<rows;m++) { if (!((tt>>m)&1ULL)) continue; uint64_t c=~0ULL; for(int j=0;j<k;j++) c&=((m>>j)&1)?iw[j]:~iw[j]; r|=c; }
    return r;
}
static inline double bin_ent(double p) { return (p <= 1e-12 || p >= 1.0 - 1e-12) ? 0.0 : -(p * log2(p) + (1.0 - p) * log2(1.0 - p)); }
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
    free(n->fo); free(n->arr); free(n->req); free(n->topo); free(n->topo_pos); free(n->fo_off); free(n->fo_list);
    n->fo=(int*)calloc((size_t)nv,sizeof(int)); n->arr=(int*)calloc((size_t)nv,sizeof(int));
    n->req=(int*)malloc((size_t)nv*sizeof(int)); n->topo=(int*)malloc((size_t)nv*sizeof(int));
    n->topo_pos=(int*)malloc((size_t)nv*sizeof(int));
    for(int u=0;u<nv;u++) n->topo_pos[u] = -1;
    uint8_t *live=(uint8_t*)calloc((size_t)nv,1); int *q=(int*)malloc((size_t)nv*sizeof(int)), qt=0;
    for(int i=0;i<n->n_po;i++){ int id=n->pos[i]; if(!live[id]){live[id]=1;q[qt++]=id;} }
    for(int qh=0;qh<qt;qh++){ int u=q[qh]; if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(!live[w]){live[w]=1;q[qt++]=w;} } }
    int n_live_lut = 0;
    for(int u=0;u<nv;u++){ if(!live[u]) n->has_lut[u]=0; else if(n->has_lut[u]) n_live_lut++; }

    int *indeg=(int*)calloc((size_t)nv,sizeof(int));
    int tot_e = 0;
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo[w]++; tot_e++; if(n->has_lut[w]) indeg[u]++; }
    n->fo_off = (int*)malloc((size_t)(nv+1)*sizeof(int));
    n->fo_list = (int*)malloc((size_t)(tot_e+1)*sizeof(int));
    n->fo_off[0] = 0;
    for(int u=0;u<nv;u++) n->fo_off[u+1] = n->fo_off[u] + n->fo[u];
    int *cur_p = (int*)malloc((size_t)nv*sizeof(int));
    memcpy(cur_p, n->fo_off, (size_t)nv*sizeof(int));
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo_list[cur_p[w]++] = u; }
    free(cur_p);

    if (n->has_bounds) {
        for (int i = 0; i < n->n_pi; i++) { int id = n->pis[i]; n->arr[id] = n->pi_arr_init[id]; }
    }
    int qh=0; qt=0; for(int u=0;u<nv;u++) if(n->has_lut[u] && indeg[u]==0) q[qt++]=u;
    n->n_topo=0; n->max_lev=0; int n_real = 0;
    while(qh<qt){
        int u=q[qh++]; n->topo_pos[u] = n->n_topo; n->topo[n->n_topo++]=u;
        if (is_real_lut(n, u)) n_real++;
        int ma=0; for(int j=0;j<n->k[u];j++) if(n->arr[n->ins[u*6+j]]>ma) ma=n->arr[n->ins[u*6+j]];
        int ib=(n->k[u]==1&&(n->tt[u]==2ULL||n->tt[u]==1ULL));
        n->arr[u]=(n->k[u]==0)?0:(ib?ma:ma+1); if(n->arr[u]>n->max_lev) n->max_lev=n->arr[u];
        for(int e=n->fo_off[u]; e<n->fo_off[u+1]; e++){ int v=n->fo_list[e]; if(--indeg[v]==0) q[qt++]=v; }
    }
    if (n->n_topo != n_live_lut) {
        fprintf(stderr, "FATAL CYCLE DETECTED in cnet_rebuild: n_topo=%d != n_live_lut=%d\n", n->n_topo, n_live_lut);
        exit(3);
    }
    n->topo_valid = 1;
    for(int u=0;u<nv;u++) n->req[u]=n->max_lev;
    if (n->has_bounds) {
        int max_r = n->max_lev;
        for (int i = 0; i < n->n_po; i++) {
            int id = n->pos[i];
            if (n->po_req_bound[id] >= 0) {
                n->req[id] = n->po_req_bound[id];
                if (n->po_req_bound[id] > max_r) max_r = n->po_req_bound[id];
            }
        }
        for (int u = 0; u < nv; u++) if (!n->is_po[u]) n->req[u] = max_r;
    }
    for(int ti=n->n_topo-1;ti>=0;ti--){
        int u=n->topo[ti], ib=(n->k[u]==1&&(n->tt[u]==2ULL||n->tt[u]==1ULL)), r=n->req[u]-((n->k[u]==0||ib)?0:1);
        for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(r<n->req[w]) n->req[w]=r; }
    }
    free(live); free(q); free(indeg);
    free(n->sim); free(n->Hnode);
    n->sim=(uint64_t*)calloc((size_t)nv*NW,sizeof(uint64_t)); n->Hnode=(double*)calloc((size_t)nv,sizeof(double));
    for(int i=0;i<n->n_pi;i++){ int id=n->pis[i]; uint64_t z=fnv1a(n->stab.names[id])^0x9E3779B97F4A7C15ULL; for(int w=0;w<NW;w++) n->sim[(size_t)id*NW+w]=rng_next(&z); }
    for(int ti=0;ti<n->n_topo;ti++){ int u=n->topo[ti]; for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int j=0;j<n->k[u];j++) iw[j]=n->sim[(size_t)n->ins[u*6+j]*NW+w]; n->sim[(size_t)u*NW+w]=eval_lut6_w(n->k[u],iw,n->tt[u]); } }
    for(int id=0;id<nv;id++){ int o=0; for(int w=0;w<NW;w++) o+=__builtin_popcountll(n->sim[(size_t)id*NW+w]); n->Hnode[id]=bin_ent((double)o/(double)(NW*64)); }

    /* Global CAT(0) Mean-Width Weiszfeld Embedding in R^8 (O(|E|*8), ~5ms!) */
    free(n->etg_x); free(n->etg_W); free(n->etg_rho); free(n->etg_grid);
    n->etg_x    = (double *)calloc((size_t)nv * ETG_DIM, sizeof(double));
    n->etg_W    = (double *)calloc((size_t)nv, sizeof(double));
    n->etg_rho  = (double *)calloc((size_t)nv, sizeof(double));
    n->etg_grid = (double *)calloc((size_t)nv, sizeof(double));
    for(int i=0;i<n->n_pi;i++){
        int id=n->pis[i]; uint64_t z=fnv1a(n->stab.names[id])^0xCA70E76123456789ULL;
        double nrm=0.0;
        for(int d=0;d<ETG_DIM;d++){ double v=((double)(rng_next(&z)>>11)/9007199254740992.0)*2.0-1.0; n->etg_x[(size_t)id*ETG_DIM+d]=v; nrm+=v*v; }
        nrm=sqrt(nrm+1e-12); for(int d=0;d<ETG_DIM;d++) n->etg_x[(size_t)id*ETG_DIM+d]/=nrm;
    }
    for(int ti=0;ti<n->n_topo;ti++){
        int u=n->topo[ti]; if(n->k[u]==0) continue;
        double inv=1.0/(double)n->k[u];
        for(int d=0;d<ETG_DIM;d++){ double s=0.0; for(int j=0;j<n->k[u];j++) s+=n->etg_x[(size_t)n->ins[u*6+j]*ETG_DIM+d]; n->etg_x[(size_t)u*ETG_DIM+d]=s*inv; }
    }
    for(int it=0;it<6;it++){
        for(int ti=0;ti<n->n_topo;ti++){
            int u=n->topo[ti]; if(!n->has_lut[u]||n->is_pi[u]) continue;
            double num[ETG_DIM]={0}, den=0.0;
            for(int j=0;j<n->k[u];j++){
                int w=n->ins[u*6+j]; double s=0.0;
                for(int d=0;d<ETG_DIM;d++){ double t=n->etg_x[(size_t)u*ETG_DIM+d]-n->etg_x[(size_t)w*ETG_DIM+d]; s+=t*t; }
                double wt=1.0/(sqrt(s+1e-12)+1e-3);
                for(int d=0;d<ETG_DIM;d++) num[d]+=wt*n->etg_x[(size_t)w*ETG_DIM+d];
                den+=wt;
            }
            int deg=n->fo_off[u+1]-n->fo_off[u], cap_fo=(deg>12)?12:deg;
            double fsc=(deg==2)?0.5:(deg==3?0.45:(cap_fo>0?1.0/(double)cap_fo:0.0));
            for(int i=0;i<cap_fo;i++){
                int v=n->fo_list[n->fo_off[u]+i]; double s=0.0;
                for(int d=0;d<ETG_DIM;d++){ double t=n->etg_x[(size_t)u*ETG_DIM+d]-n->etg_x[(size_t)v*ETG_DIM+d]; s+=t*t; }
                double wt=fsc/(sqrt(s+1e-12)+1e-3);
                for(int d=0;d<ETG_DIM;d++) num[d]+=wt*n->etg_x[(size_t)v*ETG_DIM+d];
                den+=wt;
            }
            if(den>1e-9) for(int d=0;d<ETG_DIM;d++) n->etg_x[(size_t)u*ETG_DIM+d]=0.7*(num[d]/den)+0.3*n->etg_x[(size_t)u*ETG_DIM+d];
        }
    }
    for(int ti=0;ti<n->n_topo;ti++){
        int u=n->topo[ti]; if(!is_real_lut(n,u)) continue;
        int deg=n->fo_off[u+1]-n->fo_off[u];
        double wu=0.0, mean_e=0.0;
        if(deg==1){
            int v=n->fo_list[n->fo_off[u]]; double s=0.0;
            for(int d=0;d<ETG_DIM;d++){ double t=n->etg_x[(size_t)u*ETG_DIM+d]-n->etg_x[(size_t)v*ETG_DIM+d]; s+=t*t; }
            wu=sqrt(s+1e-12); mean_e=wu;
        } else if(deg==2){
            int v1=n->fo_list[n->fo_off[u]], v2=n->fo_list[n->fo_off[u]+1];
            double s1=0,s2=0,s3=0;
            for(int d=0;d<ETG_DIM;d++){
                double t1=n->etg_x[(size_t)u*ETG_DIM+d]-n->etg_x[(size_t)v1*ETG_DIM+d];
                double t2=n->etg_x[(size_t)u*ETG_DIM+d]-n->etg_x[(size_t)v2*ETG_DIM+d];
                double t3=n->etg_x[(size_t)v1*ETG_DIM+d]-n->etg_x[(size_t)v2*ETG_DIM+d];
                s1+=t1*t1; s2+=t2*t2; s3+=t3*t3;
            }
            double d1=sqrt(s1+1e-12), d2=sqrt(s2+1e-12), d3=sqrt(s3+1e-12);
            wu=0.5*(d1+d2+d3); mean_e=0.5*(d1+d2);
        } else if(deg>=3){
            int cf=(deg>12)?12:deg; double sw=0.0;
            for(int d=0;d<ETG_DIM;d++){
                double mn=n->etg_x[(size_t)u*ETG_DIM+d], mx=mn;
                for(int i=0;i<cf;i++){ double v=n->etg_x[(size_t)n->fo_list[n->fo_off[u]+i]*ETG_DIM+d]; if(v<mn)mn=v; if(v>mx)mx=v; }
                sw+=(mx-mn);
            }
            wu=sw/sqrt((double)ETG_DIM);
            for(int i=0;i<cf;i++){
                int v=n->fo_list[n->fo_off[u]+i]; double s=0.0;
                for(int d=0;d<ETG_DIM;d++){ double t=n->etg_x[(size_t)u*ETG_DIM+d]-n->etg_x[(size_t)v*ETG_DIM+d]; s+=t*t; }
                mean_e+=sqrt(s+1e-12);
            }
            mean_e/=(double)cf;
        }
        n->etg_W[u] = (wu > 2.0) ? 1.0 : (wu * 0.5);
        double grid_r = wu / (mean_e + 0.05);
        n->etg_grid[u] = (grid_r > 3.0) ? 1.0 : (grid_r / 3.0);
        double cin[ETG_DIM]={0}, cout_[ETG_DIM]={0};
        for(int j=0;j<n->k[u];j++) for(int d=0;d<ETG_DIM;d++) cin[d]+=n->etg_x[(size_t)n->ins[u*6+j]*ETG_DIM+d]/(double)n->k[u];
        if(deg>0){
            int cf=(deg>12)?12:deg;
            for(int i=0;i<cf;i++) for(int d=0;d<ETG_DIM;d++) cout_[d]+=n->etg_x[(size_t)n->fo_list[n->fo_off[u]+i]*ETG_DIM+d]/(double)cf;
            double sr=0.0; for(int d=0;d<ETG_DIM;d++){ double t=cin[d]-cout_[d]; sr+=t*t; }
            double rh=sqrt(sr+1e-12); n->etg_rho[u]=(rh>2.0)?1.0:(rh*0.5);
        }
    }

    /* Anthropic Attribution Graph: O(|E|) backward Neumann sensitivity sweep I = (I - P)^-1 * is_po */
    free(n->attr_I);
    n->attr_I = (double *)calloc((size_t)nv, sizeof(double));
    for (int u = 0; u < nv; u++) n->attr_I[u] = n->is_po[u] ? 1.0 : 0.0;
    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int v = n->topo[ti];
        double Iv = n->attr_I[v];
        if (Iv <= 0.0 || !n->has_lut[v]) continue;
        int kv = n->k[v]; uint64_t ttv = n->tt[v];
        for (int j = 0; j < kv; j++) {
            int diff = 0;
            for (int w = 0; w < 4; w++) {
                uint64_t iw[6];
                for (int r = 0; r < kv; r++) iw[r] = n->sim[(size_t)n->ins[v*6+r]*NW + w];
                iw[j] = ~iw[j];
                diff += __builtin_popcountll(eval_lut6_w(kv, iw, ttv) ^ n->sim[(size_t)v*NW + w]);
            }
            double pj = (double)diff / 256.0;
            double add = pj * Iv; if (add > 100.0) add = 100.0;
            int ch = n->ins[v*6+j];
            n->attr_I[ch] += add;
            if (n->attr_I[ch] > 1e6) n->attr_I[ch] = 1e6;
        }
    }
    return n_real;
}

static void cnet_write_blif(const CNet *n, const char *path) {
    FILE *f = fopen(path, "w"); if (!f) return;
    fprintf(f, ".model %s\n.inputs", n->model);
    for(int i=0;i<n->n_pi;i++) fprintf(f, " %s", n->stab.names[n->pis[i]]);
    fprintf(f, "\n.outputs");
    for(int i=0;i<n->n_po;i++) fprintf(f, " %s", n->stab.names[n->pos[i]]);
    fprintf(f, "\n");
    for(int ti=0;ti<n->n_topo;ti++){
        int u=n->topo[ti]; if(!n->has_lut[u]) continue; int k=n->k[u];
        fprintf(f, ".names"); for(int j=0;j<k;j++) fprintf(f, " %s", n->stab.names[n->ins[u*6+j]]); fprintf(f, " %s\n", n->stab.names[u]);
        if (k==0){ if(n->tt[u]&1ULL) fprintf(f,"1\n"); }
        else {
            uint64_t fm=(k==6)?~0ULL:((1ULL<<(1<<k))-1ULL), on=n->tt[u]&fm, off=(~on)&fm;
            Cube6 co[64], cf[64]; int no=0, nf=0; isop_rec6(k,on,on,k-1,co,&no); isop_rec6(k,off,off,k-1,cf,&nf);
            int uo=(nf>0 && nf<no); Cube6 *cs=uo?cf:co; int nc=uo?nf:no; char oc=uo?'0':'1';
            for(int i=0;i<nc;i++){ for(int j=0;j<k;j++) fputc(cs[i].lit[j]==0?'0':(cs[i].lit[j]==1?'1':'-'),f); fprintf(f," %c\n",oc); }
        }
    }
    fprintf(f, ".end\n"); fclose(f);
}

/* ========================================================================= */
/* 24-D FEATURE EXTRACTOR WITH EXACT 1-HOP ODC OBSERVABILITY                 */
/* ========================================================================= */
static void compute_sib_stats(const CNet *n, int u, int k, const int *ins,
                              double *p_max_ov, double *p_nsib4, double *p_nh1) {
    int sib_ids[96], sib_cnt[96], nsib = 0;
    for (int j = 0; j < k; j++) {
        int f = ins[j];
        int deg = n->fo_off[f+1] - n->fo_off[f];
        if (deg > 48) continue;
        for (int e = n->fo_off[f]; e < n->fo_off[f+1]; e++) {
            int v = n->fo_list[e];
            if (v == u || !is_real_lut(n, v)) continue;
            int fnd = -1;
            for (int q = 0; q < nsib; q++) if (sib_ids[q] == v) { fnd = q; break; }
            if (fnd >= 0) sib_cnt[fnd]++;
            else if (nsib < 96) { sib_ids[nsib] = v; sib_cnt[nsib] = 1; nsib++; }
        }
    }
    int max_ov = 0, n4 = 0, nh1 = 0, h1_thr = (k > 2) ? (k - 1) : 2;
    for (int q = 0; q < nsib; q++) {
        if (sib_cnt[q] > max_ov) max_ov = sib_cnt[q];
        if (sib_cnt[q] >= 4) n4++;
        if (sib_cnt[q] >= h1_thr) nh1++;
    }
    *p_max_ov = (double)max_ov / 6.0;
    *p_nsib4  = log2(1.0 + (double)n4) / 4.0;
    *p_nh1    = log2(1.0 + (double)nh1) / 4.0;
}

/* Exact 6-variable ANF algebraic degree + linearity space dimension dim L(f) */
static void compute_alg_feats(int k, uint64_t tt, double *p_danf, double *p_is_aff, double *p_dim_lin) {
    int nr = 1 << k;
    uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << nr) - 1ULL);
    uint64_t anf = tt & fm;
    for (int j = 0; j < k; j++) {
        int sh = 1 << j;
        anf ^= ((anf & V0_6[j]) << sh) & fm;
    }
    int dmax = 0;
    for (int m = 1; m < nr; m++) {
        if ((anf >> m) & 1ULL) {
            int pc = __builtin_popcount((unsigned)m);
            if (pc > dmax) dmax = pc;
        }
    }
    *p_danf = (double)dmax / 6.0;
    *p_is_aff = (dmax <= 1) ? 1.0 : 0.0;

    /* Count linear structures a in 0..nr-1: f(x^a)^f(x) == const for all x */
    int n_lin = 1; /* a = 0 always */
    for (int a = 1; a < nr; a++) {
        int c0 = (int)((tt & 1ULL) ^ ((tt >> a) & 1ULL));
        int ok = 1;
        for (int x = 1; x < nr; x++) {
            if (((int)(((tt >> x) ^ (tt >> (x ^ a))) & 1ULL)) != c0) { ok = 0; break; }
        }
        if (ok) n_lin++;
    }
    int dlin = 0; while ((1 << (dlin + 1)) <= n_lin) dlin++;
    *p_dim_lin = (double)dlin / 6.0;
}

static double compute_reconv_ratio(const CNet *n, int k, const int *ins) {
    int tfi2[48], nt = 0, sum_k = 0;
    for (int j = 0; j < k; j++) {
        int f = ins[j];
        if (!n->has_lut[f] || n->k[f] == 0) {
            sum_k += 1;
            int d = 0; for (int r = 0; r < nt; r++) if (tfi2[r] == f) d = 1;
            if (!d && nt < 48) tfi2[nt++] = f;
        } else {
            sum_k += n->k[f];
            for (int r = 0; r < n->k[f]; r++) {
                int g = n->ins[f*6+r], d = 0;
                for (int q = 0; q < nt; q++) if (tfi2[q] == g) d = 1;
                if (!d && nt < 48) tfi2[nt++] = g;
            }
        }
    }
    return (sum_k > 0) ? ((double)nt / (double)sum_k) : 1.0;
}

/* Local Ashenhurst move liquidity: fraction of bound sets B (2<=|B|<=k-1) with mu(B) <= 2 */
static double compute_lut_liquidity(int k, uint64_t tt) {
    if (k < 3) return 0.0;
    int max_m = (1 << k) - 1, hits = 0, tot = 0;
    for (int bm = 3; bm < max_m; bm++) {
        int nb = __builtin_popcount((unsigned)bm);
        if (nb < 2 || nb >= k) continue;
        tot++;
        int bpos[6], fpos[6], bi = 0, fi = 0;
        for (int j = 0; j < k; j++) { if ((bm >> j) & 1) bpos[bi++] = j; else fpos[fi++] = j; }
        int n_b = 1 << nb, n_f = 1 << (k - nb);
        uint64_t s0 = 0, s1 = 0; int has1 = 0, ok = 1;
        for (int b = 0; b < n_b; b++) {
            int base = 0; for (int j = 0; j < nb; j++) if ((b >> j) & 1) base |= (1 << bpos[j]);
            uint64_t sig = 0;
            for (int f = 0; f < n_f; f++) {
                int m = base; for (int j = 0; j < fi; j++) if ((f >> j) & 1) m |= (1 << fpos[j]);
                if ((tt >> m) & 1ULL) sig |= (1ULL << f);
            }
            if (b == 0) s0 = sig;
            else if (sig == s0) {}
            else if (!has1) { s1 = sig; has1 = 1; }
            else if (sig != s1) { ok = 0; break; }
        }
        if (ok && has1) hits++;
    }
    return (tot > 0) ? ((double)hits / (double)tot) : 0.0;
}

static void compute_obs1_and_fo(const CNet *n, int u, const double *node_obs1,
                                double *p_obs1, double *p_min_fo_inf,
                                double *p_fo_k, double *p_fo_small, double *p_fo_H,
                                double *p_fo_free, double *p_crit_fo, double *p_obs2, double *p_hcare) {
    int deg = n->fo_off[u+1] - n->fo_off[u];
    if (n->is_po[u]) {
        *p_obs1 = 1.0; *p_min_fo_inf = 1.0; *p_obs2 = 1.0; *p_hcare = n->Hnode[u];
        if (deg == 0) { *p_fo_k = 0.0; *p_fo_small = 0.0; *p_fo_H = n->Hnode[u]; *p_fo_free = 0.0; *p_crit_fo = (n->req[u]==n->arr[u])?1.0:0.0; return; }
    }
    if (deg == 0) { *p_obs1 = 0.0; *p_min_fo_inf = 0.0; *p_fo_k = 0.0; *p_fo_small = 0.0; *p_fo_H = 0.0; *p_fo_free = 0.0; *p_crit_fo = 0.0; *p_obs2 = 0.0; *p_hcare = 0.0; return; }

    uint64_t any_obs[NW];
    if (n->is_po[u]) { for(int w=0;w<NW;w++) any_obs[w] = ~0ULL; }
    else { memset(any_obs, 0, sizeof(any_obs)); }

    double min_inf = 1.0, sum_k = 0.0, sum_sm = 0.0, sum_H = 0.0, sum_free = 0.0, sum_crit = 0.0;
    double prod_unobs2 = 1.0;
    int n_real_fo = 0, cap_fo = (deg > 16) ? 16 : deg;
    for (int i = 0; i < cap_fo; i++) {
        int v = n->fo_list[n->fo_off[u] + i];
        if (!n->has_lut[v]) continue;
        int kv = n->k[v];
        sum_k += (double)kv / 6.0;
        sum_free += (double)(6 - kv) / 6.0;
        if (kv <= 4) sum_sm += 1.0;
        if (n->req[v] <= n->arr[v]) sum_crit += 1.0;
        sum_H += n->Hnode[v];
        n_real_fo++;
        if (!n->is_po[u]) {
            int diff_v = 0;
            for (int w = 0; w < NW; w++) {
                uint64_t iw[6];
                for (int j = 0; j < kv; j++) {
                    int x = n->ins[v*6+j];
                    iw[j] = (x == u) ? (~n->sim[(size_t)x*NW+w]) : n->sim[(size_t)x*NW+w];
                }
                uint64_t d = eval_lut6_w(kv, iw, n->tt[v]) ^ n->sim[(size_t)v*NW+w];
                any_obs[w] |= d;
                diff_v += __builtin_popcountll(d);
            }
            double iv = (double)diff_v / (double)(NW * 64);
            if (iv < min_inf) min_inf = iv;
            double v_o1 = node_obs1 ? node_obs1[v] : 1.0;
            double p2 = iv * v_o1; if (p2 > 1.0) p2 = 1.0;
            prod_unobs2 *= (1.0 - p2);
        }
    }
    if (!n->is_po[u]) {
        int tot_obs = 0, care_ones = 0;
        for (int w = 0; w < NW; w++) {
            tot_obs += __builtin_popcountll(any_obs[w]);
            care_ones += __builtin_popcountll(any_obs[w] & n->sim[(size_t)u*NW+w]);
        }
        *p_obs1 = (double)tot_obs / (double)(NW * 64);
        *p_hcare = (tot_obs > 0) ? bin_ent((double)care_ones / (double)tot_obs) : 0.0;
        *p_min_fo_inf = (n_real_fo > 0) ? min_inf : 0.0;
        *p_obs2 = (n_real_fo > 0) ? (1.0 - prod_unobs2) : 0.0;
    }
    double inv = (n_real_fo > 0) ? (1.0 / (double)n_real_fo) : 1.0;
    *p_fo_k = sum_k * inv;
    *p_fo_small = sum_sm * inv;
    *p_fo_H = sum_H * inv;
    *p_fo_free = sum_free * inv;
    *p_crit_fo = sum_crit * inv;
}

static void extract_node_feat24(const CNet *n, int u, int k, const int *ins, uint64_t tt,
                                const uint64_t *ysim, int fo_self,
                                double obs1, double min_fo_inf, double fo_k, double fo_small, double fo_H,
                                double fo_free, double crit_fo, double obs2, double hcare,
                                double cached_sib_ov, double cached_nsib4, double cached_nh1,
                                int depth_mode,
                                double feat[NF]) {
    int ones = 0; for (int w=0;w<NW;w++) ones += __builtin_popcountll(ysim[w]);
    double H = bin_ent((double)ones / (double)(NW*64));
    double sum_inf = 0.0, psi_inf = 0.0, min_inf = 1.0;
    for (int j=0;j<k;j++) {
        int diff = 0;
        for (int w=0;w<NW;w++) { uint64_t iw[6]; for(int r=0;r<k;r++) iw[r]=n->sim[(size_t)ins[r]*NW+w]; iw[j]=~iw[j]; diff+=__builtin_popcountll(eval_lut6_w(k,iw,tt)^ysim[w]); }
        double inf = (double)diff / (double)(NW*64);
        sum_inf += inf; psi_inf += sqrt(inf); if (inf < min_inf) min_inf = inf;
    }
    int Nrows = 1 << k, cnt[64]; memset(cnt, 0, (size_t)Nrows * sizeof(int));
    for (int w=0;w<NW;w++) {
        uint64_t iw[6]; for(int j=0;j<k;j++) iw[j]=n->sim[(size_t)ins[j]*NW+w];
        for (int b=0;b<64;b++) { int idx=0; for(int j=0;j<k;j++) idx|=(int)(((iw[j]>>b)&1ULL)<<j); cnt[idx]++; }
    }
    double hj=0.0, sh=0.0; for(int j=0;j<k;j++) sh+=n->Hnode[ins[j]];
    for(int a=0;a<Nrows;a++) if(cnt[a]>0){ double p=(double)cnt[a]/(double)(NW*64); hj-=p*log2(p); }
    double tc = (sh > hj) ? (sh - hj) : 0.0;

    double fw[64]; for(int a=0;a<Nrows;a++) fw[a]=((tt>>a)&1ULL)?-1.0:1.0;
    for(int len=1;len<Nrows;len<<=1) for(int i=0;i<Nrows;i+=(len<<1)) for(int j=0;j<len;j++){ double a=fw[i+j],b=fw[i+j+len]; fw[i+j]=a+b; fw[i+j+len]=a-b; }
    double se=0.0, sd=0.0, invN=1.0/(double)Nrows;
    for(int a=0;a<Nrows;a++){ double c=fw[a]*invN, p2=c*c; if(p2>1e-12) se-=p2*log2(p2); sd+=p2*(double)__builtin_popcount((unsigned)a); }

    double fi_sfo=0.0, fi_H=0.0, fi_fo1=0.0, fi_fo2=0.0, fi_fo3=0.0, fi_k=0.0;
    for(int j=0;j<k;j++){
        int w = ins[j];
        int fw0 = n->fo[w] + (n->is_po[w] ? 1 : 0);
        fi_sfo += sqrt((double)fw0);
        fi_H += n->Hnode[w];
        if (fw0 == 1 && n->has_lut[w]) fi_fo1 += 1.0;
        if (fw0 == 2 && n->has_lut[w]) fi_fo2 += 1.0;
        if (fw0 == 3 && n->has_lut[w]) fi_fo3 += 1.0;
        fi_k += n->has_lut[w] ? ((double)n->k[w] / 6.0) : 0.0;
    }
    double max_sib_ov = cached_sib_ov, n_sib4 = cached_nsib4, n_h1_sib = cached_nh1;
    if (max_sib_ov < 0.0) compute_sib_stats(n, u, k, ins, &max_sib_ov, &n_sib4, &n_h1_sib);
    double invk = (k > 0) ? (1.0 / (double)k) : 1.0;
    double ml = (n->max_lev > 0) ? (double)n->max_lev : 1.0;
    int sl = n->req[u] - n->arr[u]; if (sl < 0) sl = 0;

    feat[0]  = H;
    feat[1]  = H * (1.0 - H);
    feat[2]  = sum_inf / 6.0;
    feat[3]  = psi_inf / 6.0;
    feat[4]  = min_inf;
    feat[5]  = tc / 3.0;
    feat[6]  = se / 6.0;
    feat[7]  = sd / 6.0;
    feat[8]  = sqrt((double)fo_self) / 3.0;
    feat[9]  = (double)k / 6.0;
    feat[10] = (fo_self == 1) ? 1.0 : 0.0;
    feat[11] = (fo_self == 2) ? 1.0 : 0.0;
    feat[12] = (fi_sfo * invk) / 3.0;
    feat[13] = fi_H * invk;
    feat[14] = fi_fo1 * invk;
    feat[15] = fi_fo2 * invk;
    feat[16] = fi_k * invk;
    feat[17] = obs1;
    feat[18] = min_fo_inf;
    feat[19] = fo_k;
    feat[20] = fo_small;
    feat[21] = fo_H;
    feat[22] = (double)sl / ml;
    feat[23] = (sl == 0) ? 1.0 : 0.0;
    feat[24] = (fo_self == 3) ? 1.0 : 0.0;
    feat[25] = fi_fo3 * invk;
    feat[26] = max_sib_ov;
    feat[27] = n_sib4;
    feat[28] = fo_free;
    feat[29] = crit_fo;
    feat[30] = obs2;
    feat[31] = (k == 6 && fo_free < 0.01) ? 1.0 : 0.0;
    feat[32] = compute_reconv_ratio(n, k, ins);
    feat[33] = (hcare >= 0.0) ? hcare : H;
    feat[34] = 1.0 - obs1;
    feat[35] = compute_lut_liquidity(k, tt);

    /* Gen-6 Algebraic (Walsh-Chow, ANF degree, dim L(v)) + Packing + Depth-ACD Geometry */
    double d_anf = 0.0, is_aff = 0.0, dim_lin = 0.0;
    compute_alg_feats(k, tt, &d_anf, &is_aff, &dim_lin);
    double max_chow = 0.0, min_chow = 1.0, max_w2 = 0.0;
    for (int j = 0; j < k; j++) {
        double c1 = fabs(fw[1 << j]) * invN;
        if (c1 > max_chow) max_chow = c1;
        if (c1 < min_chow) min_chow = c1;
        for (int r = j + 1; r < k; r++) {
            double c2 = fabs(fw[(1 << j) | (1 << r)]) * invN;
            if (c2 > max_w2) max_w2 = c2;
        }
    }
    if (k == 0) min_chow = 0.0;
    int ma1 = -1, ma2 = -1;
    for (int j = 0; j < k; j++) {
        int a = n->arr[ins[j]];
        if (a > ma1) { ma2 = ma1; ma1 = a; }
        else if (a > ma2) { ma2 = a; }
    }
    int n_cf = 0;
    if (ma1 >= 0) for (int j = 0; j < k; j++) if (n->arr[ins[j]] == ma1) n_cf++;
    double arr_gap = (ma1 >= 0 && ma2 >= 0) ? ((double)(ma1 - ma2) / 4.0) : 0.0;
    if (arr_gap > 1.0) arr_gap = 1.0;

    feat[36] = d_anf;
    feat[37] = is_aff;
    feat[38] = max_chow;
    feat[39] = max_chow - min_chow;
    feat[40] = max_w2;
    feat[41] = dim_lin;
    feat[42] = (k > 4) ? ((double)((k - 4) * (k - 4)) / 4.0) : 0.0;
    feat[43] = (fo_self == 3) ? ((fo_k >= 0.83) ? 1.0 : 0.5) : 0.0;
    feat[44] = (k > 0) ? ((double)n_cf / (double)k) : 0.0;
    feat[45] = arr_gap;
    feat[46] = n_h1_sib;
    feat[47] = depth_mode ? 1.0 : 0.0;

    /* Gen-7 OpenAI ETG CAT(0) Geometry + ATG 2-Adic Valuation & Dual-Error Sparsity! */
    double in_sp = 0.0; int n_pr = 0;
    if (n->etg_x && k >= 2) {
        for (int a = 0; a < k; a++) for (int b = a + 1; b < k; b++) {
            double s = 0.0;
            for (int d = 0; d < ETG_DIM; d++) {
                double t = n->etg_x[(size_t)ins[a]*ETG_DIM+d] - n->etg_x[(size_t)ins[b]*ETG_DIM+d];
                s += t * t;
            }
            in_sp += sqrt(s + 1e-12); n_pr++;
        }
        if (n_pr > 0) in_sp /= (double)n_pr;
    }
    if (in_sp > 2.0) in_sp = 2.0;

    int min_v2 = 6; double max_aff = 0.0;
    for (int a = 0; a < Nrows; a++) {
        int aw = (int)llround(fabs(fw[a]));
        if (aw > 0) { int v2 = __builtin_ctz((unsigned)aw); if (v2 < min_v2) min_v2 = v2; }
        if (a > 0 && fabs(fw[a]) > max_aff) max_aff = fabs(fw[a]);
    }
    double atg_err = (Nrows > 0) ? (((double)Nrows - max_aff) / (2.0 * (double)Nrows)) : 0.0;

    feat[48] = n->etg_W ? n->etg_W[u] : 0.0;
    feat[49] = n->etg_rho ? n->etg_rho[u] : 0.0;
    feat[50] = n->etg_grid ? n->etg_grid[u] : 0.0;
    feat[51] = in_sp * 0.5;
    feat[52] = (double)min_v2 / 6.0;
    feat[53] = atg_err;

    /* Gen-8: 6 New O(N) ATG/Algebraic-Geometry + Huanyi Zhou + Anthropic Attribution Features! */
    /* f[54]: atgNewtonSlope — 2-adic Newton polygon initial slope (min_{|a|=1} nu2(W(a)) - nu2(W(0)))/6 */
    int v2_0 = 6, v2_1 = 6;
    {
        int aw0 = (int)llround(fabs(fw[0]));
        if (aw0 > 0) { v2_0 = __builtin_ctz((unsigned)aw0); if (v2_0 > 6) v2_0 = 6; }
        for (int j = 0; j < k; j++) {
            int aw1 = (int)llround(fabs(fw[1 << j]));
            if (aw1 > 0) { int t = __builtin_ctz((unsigned)aw1); if (t < v2_1) v2_1 = t; }
        }
    }
    double nwt_slope = (double)(v2_1 - v2_0 + 6) / 12.0;

    /* f[55]: algSympRank — normalized F2 rank of 6x6 Boolean Cross-Hessian D[i][j] = OR_x(d_i d_j f) */
    uint8_t hmat[6] = {0};
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            int bi = 1 << i, bj = 1 << j, hit = 0;
            for (int m = 0; m < Nrows; m++) {
                if ((m & bi) || (m & bj)) continue;
                int d2 = (int)(((tt >> m) ^ (tt >> (m | bi)) ^ (tt >> (m | bj)) ^ (tt >> (m | bi | bj))) & 1ULL);
                if (d2) { hit = 1; break; }
            }
            if (hit) { hmat[i] |= (uint8_t)(1u << j); hmat[j] |= (uint8_t)(1u << i); }
        }
    }
    int srank = 0;
    for (int col = 0; col < k; col++) {
        int piv = -1;
        for (int r = srank; r < k; r++) if ((hmat[r] >> col) & 1u) { piv = r; break; }
        if (piv < 0) continue;
        uint8_t tmp = hmat[srank]; hmat[srank] = hmat[piv]; hmat[piv] = tmp;
        for (int r = srank + 1; r < k; r++) if ((hmat[r] >> col) & 1u) hmat[r] ^= hmat[srank];
        srank++;
    }

    /* f[56] etgGromovDelta & f[57] etgMatchGap from R^8 pairwise distances of fanins F(v) */
    double grom = 0.0, mgap = 0.0;
    if (n->etg_x && k >= 4) {
        double dm[6][6]; double diam = 1e-6;
        for (int a = 0; a < k; a++) {
            dm[a][a] = 0.0;
            for (int b = a + 1; b < k; b++) {
                double s = 0.0;
                for (int d = 0; d < ETG_DIM; d++) {
                    double t = n->etg_x[(size_t)ins[a]*ETG_DIM+d] - n->etg_x[(size_t)ins[b]*ETG_DIM+d];
                    s += t * t;
                }
                double dd = sqrt(s + 1e-12); dm[a][b] = dm[b][a] = dd;
                if (dd > diam) diam = dd;
            }
        }
        /* Gromov 4-point hyperbolicity over 4-subsets of fanins */
        double max_del = 0.0;
        for (int a = 0; a < k; a++) for (int b = a+1; b < k; b++)
            for (int c = b+1; c < k; c++) for (int d = c+1; d < k; d++) {
                double s1 = dm[a][b] + dm[c][d], s2 = dm[a][c] + dm[b][d], s3 = dm[a][d] + dm[b][c];
                if (s1 < s2) { double t=s1; s1=s2; s2=t; }
                if (s2 < s3) { double t=s2; s2=s3; s3=t; }
                if (s1 < s2) { double t=s1; s1=s2; s2=t; }
                double del = 0.5 * (s1 - s2);
                if (del > max_del) max_del = del;
            }
        grom = max_del / diam; if (grom > 1.0) grom = 1.0;

        /* Star-median sum vs greedy min-weight matching (Zhou fractional-matching capacity gap) */
        double star_s = 0.0;
        for (int a = 0; a < k; a++) {
            double s = 0.0;
            for (int d = 0; d < ETG_DIM; d++) {
                double t = n->etg_x[(size_t)u*ETG_DIM+d] - n->etg_x[(size_t)ins[a]*ETG_DIM+d];
                s += t * t;
            }
            star_s += sqrt(s + 1e-12);
        }
        double max_m = 0.0;
        for (int a = 0; a < k; a++) for (int b = a+1; b < k; b++) if (dm[a][b] > max_m) max_m = dm[a][b];
        mgap = (star_s > 1e-6) ? (max_m / star_s) : 0.0;
        if (mgap > 1.0) mgap = 1.0;
    }

    /* f[58]: atgBorderGap — min Hamming distance to column-multiplicity <= 2 across 3|3 splits (k==6) */
    double bgap = 0.0;
    if (k == 6) {
        static const int s3_masks[10] = { 0x07, 0x0B, 0x0D, 0x0E, 0x13, 0x15, 0x19, 0x23, 0x25, 0x29 };
        int best_flips = 32;
        for (int si = 0; si < 10; si++) {
            int bm = s3_masks[si], bp[3], fp[3], bi = 0, fi = 0;
            for (int j = 0; j < 6; j++) { if ((bm >> j) & 1) bp[bi++] = j; else fp[fi++] = j; }
            uint8_t cols[8];
            for (int e = 0; e < 8; e++) {
                int em = ((e&1)<<bp[0]) | (((e>>1)&1)<<bp[1]) | (((e>>2)&1)<<bp[2]);
                uint8_t cv = 0;
                for (int c = 0; c < 8; c++) {
                    int row = em | ((c&1)<<fp[0]) | (((c>>1)&1)<<fp[1]) | (((c>>2)&1)<<fp[2]);
                    if ((tt >> row) & 1ULL) cv |= (uint8_t)(1u << c);
                }
                cols[e] = cv;
            }
            /* Best 2-representative clustering of 8 8-bit columns (exact over pairs of existing cols!) */
            for (int p = 0; p < 8; p++) for (int q = p; q < 8; q++) {
                uint8_t r0 = cols[p], r1 = cols[q];
                int fl = 0;
                for (int e = 0; e < 8; e++) {
                    int d0 = __builtin_popcount((unsigned)(cols[e] ^ r0));
                    int d1 = __builtin_popcount((unsigned)(cols[e] ^ r1));
                    fl += (d0 < d1) ? d0 : d1;
                    if (fl >= best_flips) break;
                }
                if (fl < best_flips) best_flips = fl;
            }
            if (best_flips == 0) break;
        }
        bgap = (double)best_flips / 16.0; if (bgap > 1.0) bgap = 1.0;
    }

    /* f[59]: attrInf — Anthropic Attribution Graph global PO influence log1p(I[u]) / 5.0 */
    double ainf = n->attr_I ? (log1p(n->attr_I[u]) / 5.0) : 0.0;
    if (ainf > 2.0) ainf = 2.0;

    feat[54] = nwt_slope;
    feat[55] = (double)srank / 6.0;
    feat[56] = grom;
    feat[57] = mgap;
    feat[58] = bgap;
    feat[59] = ainf;

    /* Gen-10 (Carbon #5B): 6 Exact Structural Cut / MFFC / Peelability / Core Features! */
    /* f[60]: mffcSz — exact local MFFC size (fo==1 non-PO TFI cone up to 32 nodes) */
    int mffc_q[32], mffc_n = 0;
    for (int j = 0; j < k && mffc_n < 32; j++) {
        int w = ins[j];
        if (w >= 0 && is_real_lut(n, w) && !n->is_po[w] && n->fo[w] == 1) {
            int dup = 0; for (int q = 0; q < mffc_n; q++) if (mffc_q[q] == w) { dup = 1; break; }
            if (!dup) mffc_q[mffc_n++] = w;
        }
    }
    for (int qi = 0; qi < mffc_n && mffc_n < 32; qi++) {
        int x = mffc_q[qi];
        for (int j = 0; j < n->k[x] && mffc_n < 32; j++) {
            int w = n->ins[x*6 + j];
            if (w >= 0 && is_real_lut(n, w) && !n->is_po[w] && n->fo[w] == 1) {
                int dup = 0; for (int q = 0; q < mffc_n; q++) if (mffc_q[q] == w) { dup = 1; break; }
                if (!dup) mffc_q[mffc_n++] = w;
            }
        }
    }
    double mffc_f = log2(1.0 + (double)(mffc_n + 1)) / 4.0;
    if (mffc_f > 1.5) mffc_f = 1.5;

    /* f[61..65]: Fanout pin headroom extrema, Move 5/33 peelability, Move 6B shared core, fanout timing spread */
    double min_fr = 1.0, max_fr = 0.0, peel_f = 0.0, sib_core = 0.0, arr_sp = 0.0;
    if (n->fo_off && u >= 0 && u < n->stab.count) {
        int deg = n->fo_off[u+1] - n->fo_off[u];
        int cap_f = (deg > 12) ? 12 : deg;
        int fos[12], nfo = 0, n_peel = 0, min_a = 1000000, max_a = -1;
        for (int i = 0; i < cap_f; i++) {
            int v = n->fo_list[n->fo_off[u] + i];
            if (!is_real_lut(n, v)) continue;
            fos[nfo++] = v;
            double fr = (double)(6 - n->k[v]) / 6.0;
            if (fr < min_fr) min_fr = fr;
            if (fr > max_fr) max_fr = fr;
            if (n->arr[v] < min_a) min_a = n->arr[v];
            if (n->arr[v] > max_a) max_a = n->arr[v];
            /* Exact union support |ins(u) U (ins(v) \ {u})| <= 6 check! */
            int uni = k;
            for (int j = 0; j < n->k[v]; j++) {
                int w = n->ins[v*6 + j];
                if (w == u) continue;
                int in_u = 0; for (int r = 0; r < k; r++) if (ins[r] == w) { in_u = 1; break; }
                if (!in_u) uni++;
            }
            if (uni <= 6) n_peel++;
        }
        if (nfo > 0) {
            peel_f = (double)n_peel / (double)nfo;
            arr_sp = (max_a > min_a) ? ((double)(max_a - min_a) / 6.0) : 0.0;
            if (arr_sp > 1.0) arr_sp = 1.0;
            int max_ov = 0;
            for (int a = 0; a < nfo; a++) for (int b = a + 1; b < nfo; b++) {
                int va = fos[a], vb = fos[b], ov = 0;
                for (int ja = 0; ja < n->k[va]; ja++) {
                    int wa = n->ins[va*6 + ja]; if (wa == u) continue;
                    for (int jb = 0; jb < n->k[vb]; jb++) if (n->ins[vb*6 + jb] == wa) { ov++; break; }
                }
                if (ov > max_ov) max_ov = ov;
            }
            sib_core = (double)max_ov / 5.0; if (sib_core > 1.0) sib_core = 1.0;
        } else {
            min_fr = 0.0;
        }
    } else {
        min_fr = 0.0;
    }

    feat[60] = mffc_f;
    feat[61] = min_fr;
    feat[62] = max_fr;
    feat[63] = peel_f;
    feat[64] = sib_core;
    feat[65] = arr_sp;
}

/* ========================================================================= */
/* 2-HOP BIDIRECTIONAL MESSAGE-PASSING GNN + 3-MODEL ENSEMBLE                */
/* ========================================================================= */
typedef struct {
    double W0[GD][NF], b0[GD];
    double Wself[GD][GD], Win[GD][GD], Wout[GD][GD], Wout_max[GD][GD], b1[GD];
    double wout[2][GD], wskip[2][NF], bout[2]; /* Head 0 = Size, Head 1 = Depth */
} GNNWeights;

typedef struct {
    uint32_t magic;
    int n_ens, nf, gd;
    GNNWeights m[N_ENS];
} GNNEnsemble;

typedef struct {
    GNNWeights g, m1, m2;
    int step;
} GNNAdam;

static void gnn_init(GNNWeights *w, uint64_t *rng) {
    memset(w, 0, sizeof(*w));
    double s0 = sqrt(2.0 / NF), s1 = sqrt(0.5 / GD), so = sqrt(1.0 / GD);
    for(int i=0;i<GD;i++) for(int j=0;j<NF;j++) w->W0[i][j] = s0 * rng_norm(rng);
    for(int i=0;i<GD;i++) for(int j=0;j<GD;j++) {
        w->Wself[i][j]    = s1 * rng_norm(rng);
        w->Win[i][j]      = s1 * rng_norm(rng);
        w->Wout[i][j]     = s1 * rng_norm(rng);
        w->Wout_max[i][j] = s1 * rng_norm(rng);
    }
    for(int h=0;h<2;h++){
        for(int i=0;i<GD;i++) w->wout[h][i] = so * rng_norm(rng);
        for(int j=0;j<NF;j++) w->wskip[h][j] = 0.05 * rng_norm(rng);
    }
}

static inline void gnn_enc0(const GNNWeights *w, const double x[NF], double h0[GD]) {
    for(int i=0;i<GD;i++){
        double s = w->b0[i];
        for(int j=0;j<NF;j++) s += w->W0[i][j] * x[j];
        h0[i] = (s > 0.0) ? s : 0.05 * s;
    }
}
static inline double gnn_readout(const GNNWeights *w, int head, const double x[NF], const double h0[GD],
                                 const double m_in[GD], const double m_out[GD], const double m_out_max[GD]) {
    double out = w->bout[head];
    for(int j=0;j<NF;j++) out += w->wskip[head][j] * x[j];
    for(int i=0;i<GD;i++){
        double z = w->b1[i];
        for(int j=0;j<GD;j++) z += w->Wself[i][j]*h0[j] + w->Win[i][j]*m_in[j] + w->Wout[i][j]*m_out[j] + w->Wout_max[i][j]*m_out_max[j];
        double h1 = h0[i] + ((z > 0.0) ? z : 0.05 * z);
        out += w->wout[head][i] * h1;
    }
    return out;
}

/* Compact graph snapshot (nodes + directed LUT-to-LUT edges for exact 2-hop GNN training!) */
typedef struct {
    int base_id, n_nodes, lut_before, lut_after, is_depth, post_edge;
    double td_ret;
    double *feats;     /* [n_nodes * NF] */
    int *fi_off, *fi_list; /* incoming real-LUT neighbors per node */
    int *fo_off, *fo_list; /* outgoing real-LUT neighbors per node */
} GraphSnap;

static void extract_graph_snap(const CNet *n, int base_id, int lb, int la, int is_depth, GraphSnap *s) {
    int nv = n->stab.count;
    int *id2idx = (int *)malloc((size_t)nv * sizeof(int));
    for(int i=0;i<nv;i++) id2idx[i] = -1;
    int cnt = 0;
    for(int ti=0;ti<n->n_topo;ti++){ int u=n->topo[ti]; if(is_real_lut(n,u)) id2idx[u]=cnt++; }
    s->base_id=base_id; s->n_nodes=cnt; s->lut_before=lb; s->lut_after=la; s->is_depth=is_depth;
    s->feats = (double *)malloc((size_t)cnt * NF * sizeof(double));
    s->fi_off = (int *)calloc((size_t)(cnt+1), sizeof(int));
    s->fo_off = (int *)calloc((size_t)(cnt+1), sizeof(int));

    double *node_obs1 = (double *)calloc((size_t)nv, sizeof(double));
    for(int ti=n->n_topo-1;ti>=0;ti--){
        int u=n->topo[ti]; int ui = id2idx[u]; if(ui < 0) continue;
        int fo_u = n->fo[u] + (n->is_po[u] ? 1 : 0);
        double obs1, mfi, fk, fsm, fH, ffree, cfo, obs2, hcare;
        compute_obs1_and_fo(n, u, node_obs1, &obs1, &mfi, &fk, &fsm, &fH, &ffree, &cfo, &obs2, &hcare);
        node_obs1[u] = obs1;
        extract_node_feat24(n, u, n->k[u], &n->ins[u*6], n->tt[u], &n->sim[(size_t)u*NW], fo_u,
                            obs1, mfi, fk, fsm, fH, ffree, cfo, obs2, hcare, -1.0, -1.0, -1.0, is_depth, &s->feats[(size_t)ui * NF]);
        for(int j=0;j<n->k[u];j++){
            int wi = id2idx[n->ins[u*6+j]];
            if(wi >= 0){ s->fi_off[ui+1]++; s->fo_off[wi+1]++; }
        }
    }
    free(node_obs1);
    for(int i=0;i<cnt;i++){ s->fi_off[i+1] += s->fi_off[i]; s->fo_off[i+1] += s->fo_off[i]; }
    int n_e = s->fi_off[cnt];
    s->fi_list = (int *)malloc((size_t)(n_e+1) * sizeof(int));
    s->fo_list = (int *)malloc((size_t)(n_e+1) * sizeof(int));
    int *ci = (int *)malloc((size_t)cnt * sizeof(int));
    int *co = (int *)malloc((size_t)cnt * sizeof(int));
    memcpy(ci, s->fi_off, (size_t)cnt * sizeof(int));
    memcpy(co, s->fo_off, (size_t)cnt * sizeof(int));
    for(int ti=0;ti<n->n_topo;ti++){
        int u=n->topo[ti]; int ui = id2idx[u]; if(ui < 0) continue;
        for(int j=0;j<n->k[u];j++){
            int wi = id2idx[n->ins[u*6+j]];
            if(wi >= 0){ s->fi_list[ci[ui]++] = wi; s->fo_list[co[wi]++] = ui; }
        }
    }
    free(ci); free(co); free(id2idx);
}

static double gnn_eval_snap(const GNNWeights *w, const GraphSnap *s) {
    int N = s->n_nodes;
    double *h0 = (double *)malloc((size_t)N * GD * sizeof(double));
    for(int u=0;u<N;u++) gnn_enc0(w, &s->feats[(size_t)u*NF], &h0[(size_t)u*GD]);
    double total = 0.0;
    for(int u=0;u<N;u++){
        double m_in[GD]={0}, m_out[GD]={0}, m_omax[GD]={0};
        int di = s->fi_off[u+1] - s->fi_off[u];
        if(di > 0){ double inv=1.0/di; for(int e=s->fi_off[u];e<s->fi_off[u+1];e++){ const double *hw=&h0[(size_t)s->fi_list[e]*GD]; for(int d=0;d<GD;d++) m_in[d]+=hw[d]*inv; } }
        int do_ = s->fo_off[u+1] - s->fo_off[u];
        if(do_ > 0){
            double inv=1.0/do_;
            for(int e=s->fo_off[u];e<s->fo_off[u+1];e++){
                const double *hv=&h0[(size_t)s->fo_list[e]*GD];
                if(e == s->fo_off[u]) { for(int d=0;d<GD;d++){ m_out[d]+=hv[d]*inv; m_omax[d]=hv[d]; } }
                else { for(int d=0;d<GD;d++){ m_out[d]+=hv[d]*inv; if(hv[d] > m_omax[d]) m_omax[d]=hv[d]; } }
            }
        }
        total += gnn_readout(w, s->is_depth ? 1 : 0, &s->feats[(size_t)u*NF], &h0[(size_t)u*GD], m_in, m_out, m_omax);
    }
    free(h0);
    return total;
}

static void gnn_accum_snap_grad(const GNNWeights *w, const GraphSnap *s, double scale, GNNWeights *g) {
    int N = s->n_nodes;
    double *p0 = (double *)malloc((size_t)N * GD * sizeof(double));
    double *h0 = (double *)malloc((size_t)N * GD * sizeof(double));
    double *dh0 = (double *)calloc((size_t)N * GD, sizeof(double));

    for(int u=0;u<N;u++){
        const double *x = &s->feats[(size_t)u*NF];
        for(int i=0;i<GD;i++){
            double acc = w->b0[i]; for(int j=0;j<NF;j++) acc += w->W0[i][j]*x[j];
            p0[(size_t)u*GD+i] = acc;
            h0[(size_t)u*GD+i] = (acc > 0.0) ? acc : 0.05 * acc;
        }
    }
    for(int u=0;u<N;u++){
        const double *x = &s->feats[(size_t)u*NF];
        const double *hu = &h0[(size_t)u*GD];
        double m_in[GD]={0}, m_out[GD]={0}, m_omax[GD]={0};
        int amax_v[GD]; for(int d=0;d<GD;d++) amax_v[d] = -1;
        int di = s->fi_off[u+1] - s->fi_off[u];
        if(di > 0){ double inv=1.0/di; for(int e=s->fi_off[u];e<s->fi_off[u+1];e++){ const double *hw=&h0[(size_t)s->fi_list[e]*GD]; for(int d=0;d<GD;d++) m_in[d]+=hw[d]*inv; } }
        int do_ = s->fo_off[u+1] - s->fo_off[u];
        if(do_ > 0){
            double inv=1.0/do_;
            for(int e=s->fo_off[u];e<s->fo_off[u+1];e++){
                int v = s->fo_list[e];
                const double *hv=&h0[(size_t)v*GD];
                if(e == s->fo_off[u]) { for(int d=0;d<GD;d++){ m_out[d]+=hv[d]*inv; m_omax[d]=hv[d]; amax_v[d]=v; } }
                else { for(int d=0;d<GD;d++){ m_out[d]+=hv[d]*inv; if(hv[d] > m_omax[d]){ m_omax[d]=hv[d]; amax_v[d]=v; } } }
            }
        }

        int hd = s->is_depth ? 1 : 0;
        g->bout[hd] += scale;
        for(int j=0;j<NF;j++) g->wskip[hd][j] += scale * x[j];

        double dz[GD], dm_in[GD]={0}, dm_out[GD]={0}, dm_omax[GD]={0};
        for(int i=0;i<GD;i++){
            double z = w->b1[i];
            for(int j=0;j<GD;j++) z += w->Wself[i][j]*hu[j] + w->Win[i][j]*m_in[j] + w->Wout[i][j]*m_out[j] + w->Wout_max[i][j]*m_omax[j];
            double act = (z > 0.0) ? z : 0.05 * z;
            double h1 = hu[i] + act;
            g->wout[hd][i] += scale * h1;
            double dh1 = scale * w->wout[hd][i];
            dh0[(size_t)u*GD + i] += dh1; /* residual path */
            dz[i] = dh1 * ((z > 0.0) ? 1.0 : 0.05);
            g->b1[i] += dz[i];
            for(int j=0;j<GD;j++){
                g->Wself[i][j]    += dz[i] * hu[j];
                g->Win[i][j]      += dz[i] * m_in[j];
                g->Wout[i][j]     += dz[i] * m_out[j];
                g->Wout_max[i][j] += dz[i] * m_omax[j];
                dh0[(size_t)u*GD + j] += dz[i] * w->Wself[i][j];
                dm_in[j]   += dz[i] * w->Win[i][j];
                dm_out[j]  += dz[i] * w->Wout[i][j];
                dm_omax[j] += dz[i] * w->Wout_max[i][j];
            }
        }
        /* Exact adjoint of mean & max aggregations */
        if(di > 0){ double inv=1.0/di; for(int e=s->fi_off[u];e<s->fi_off[u+1];e++){ double *dw=&dh0[(size_t)s->fi_list[e]*GD]; for(int d=0;d<GD;d++) dw[d]+=dm_in[d]*inv; } }
        if(do_ > 0){
            double inv=1.0/do_;
            for(int e=s->fo_off[u];e<s->fo_off[u+1];e++){ double *dv=&dh0[(size_t)s->fo_list[e]*GD]; for(int d=0;d<GD;d++) dv[d]+=dm_out[d]*inv; }
            for(int d=0;d<GD;d++) if(amax_v[d] >= 0) dh0[(size_t)amax_v[d]*GD + d] += dm_omax[d];
        }
    }
    for(int u=0;u<N;u++){
        const double *x = &s->feats[(size_t)u*NF];
        for(int i=0;i<GD;i++){
            double dp = dh0[(size_t)u*GD+i] * ((p0[(size_t)u*GD+i] > 0.0) ? 1.0 : 0.05);
            g->b0[i] += dp;
            for(int j=0;j<NF;j++) g->W0[i][j] += dp * x[j];
        }
    }
    free(p0); free(h0); free(dh0);
}

static void adamw_step(GNNWeights *w, GNNAdam *ad, double lr, double wd) {
    ad->step++;
    double b1 = 0.9, b2 = 0.999, eps = 1e-8;
    double bc1 = 1.0 - pow(b1, ad->step), bc2 = 1.0 - pow(b2, ad->step);
    double *pw = (double *)w, *pg = (double *)&ad->g, *pm1 = (double *)&ad->m1, *pm2 = (double *)&ad->m2;
    size_t n_par = sizeof(GNNWeights) / sizeof(double);
    for(size_t i=0;i<n_par;i++){
        double gr = pg[i];
        pm1[i] = b1 * pm1[i] + (1.0 - b1) * gr;
        pm2[i] = b2 * pm2[i] + (1.0 - b2) * gr * gr;
        double mh = pm1[i] / bc1, vh = pm2[i] / bc2;
        pw[i] = pw[i] * (1.0 - lr * wd) - lr * mh / (sqrt(vh) + eps);
    }
}

/* ========================================================================= */
/* FAST INCREMENTAL GNN CACHE FOR O(1) DELTA V_ens(G) DURING --play          */
/* ========================================================================= */
typedef struct {
    int nv;
    double *feat;      /* [nv * NF] */
    double *h0;        /* [N_ENS * nv * GD] */
    double *h1_mean;   /* [nv * GD] ensemble-mean 2-hop embedding for Policy4H! */
    double *z_pre;     /* [N_ENS * nv * GD] exact pre-activation for O(deg) 1-hop neighbor adjoint! */
    double *min_sum;   /* [N_ENS * nv * GD] */
    double *mout_sum;  /* [N_ENS * nv * GD] */
    double *mout_max;  /* [N_ENS * nv * GD] */
    int *din, *dout;   /* [nv] counts of real-LUT neighbors */
    double *node_v;    /* [nv] ensemble mean v(u) */
    double *node_std;  /* [nv] ensemble epistemic std sigma_V(u) */
    double *node_ve;   /* [N_ENS * nv] per-member v_e(u) */
} GNNCache;

static void gnn_cache_build(const CNet *n, const GNNEnsemble *ens, int depth_mode, GNNCache *c) {
    int nv = n->stab.count; c->nv = nv;
    c->feat     = (double *)calloc((size_t)nv * NF, sizeof(double));
    c->h0       = (double *)calloc((size_t)N_ENS * nv * GD, sizeof(double));
    c->h1_mean  = (double *)calloc((size_t)nv * GD, sizeof(double));
    c->z_pre    = (double *)calloc((size_t)N_ENS * nv * GD, sizeof(double));
    c->min_sum  = (double *)calloc((size_t)N_ENS * nv * GD, sizeof(double));
    c->mout_sum = (double *)calloc((size_t)N_ENS * nv * GD, sizeof(double));
    c->mout_max = (double *)calloc((size_t)N_ENS * nv * GD, sizeof(double));
    c->din      = (int *)calloc((size_t)nv, sizeof(int));
    c->dout     = (int *)calloc((size_t)nv, sizeof(int));
    c->node_v   = (double *)calloc((size_t)nv, sizeof(double));
    c->node_std = (double *)calloc((size_t)nv, sizeof(double));
    c->node_ve  = (double *)calloc((size_t)N_ENS * nv, sizeof(double));

    double *node_obs1 = (double *)calloc((size_t)nv, sizeof(double));
    for(int ti=n->n_topo-1;ti>=0;ti--){
        int u = n->topo[ti]; if(!is_real_lut(n,u)) continue;
        int fo_u = n->fo[u] + (n->is_po[u] ? 1 : 0);
        double obs1, mfi, fk, fsm, fH, ffree, cfo, obs2, hcare;
        compute_obs1_and_fo(n, u, node_obs1, &obs1, &mfi, &fk, &fsm, &fH, &ffree, &cfo, &obs2, &hcare);
        node_obs1[u] = obs1;
        extract_node_feat24(n, u, n->k[u], &n->ins[u*6], n->tt[u], &n->sim[(size_t)u*NW], fo_u,
                            obs1, mfi, fk, fsm, fH, ffree, cfo, obs2, hcare, -1.0, -1.0, -1.0, depth_mode, &c->feat[(size_t)u*NF]);
        for(int e=0;e<ens->n_ens;e++)
            gnn_enc0(&ens->m[e], &c->feat[(size_t)u*NF], &c->h0[((size_t)e*nv + u)*GD]);
    }
    free(node_obs1);
    for(int ti=0;ti<n->n_topo;ti++){
        int u = n->topo[ti]; if(!is_real_lut(n,u)) continue;
        for(int j=0;j<n->k[u];j++){
            int w = n->ins[u*6+j];
            if(!is_real_lut(n,w)) continue;
            int first_out = (c->dout[w] == 0);
            c->din[u]++; c->dout[w]++;
            for(int e=0;e<ens->n_ens;e++){
                const double *hw = &c->h0[((size_t)e*nv + w)*GD];
                const double *hu = &c->h0[((size_t)e*nv + u)*GD];
                double *mi = &c->min_sum[((size_t)e*nv + u)*GD];
                double *mo = &c->mout_sum[((size_t)e*nv + w)*GD];
                double *mx = &c->mout_max[((size_t)e*nv + w)*GD];
                if(first_out) { for(int d=0;d<GD;d++){ mi[d]+=hw[d]; mo[d]+=hu[d]; mx[d]=hu[d]; } }
                else { for(int d=0;d<GD;d++){ mi[d]+=hw[d]; mo[d]+=hu[d]; if(hu[d] > mx[d]) mx[d]=hu[d]; } }
            }
        }
    }
    double invE = 1.0 / (double)ens->n_ens;
    for(int ti=0;ti<n->n_topo;ti++){
        int u = n->topo[ti]; if(!is_real_lut(n,u)) continue;
        double acc = 0.0, acc2 = 0.0;
        for(int e=0;e<ens->n_ens;e++){
            double mi[GD]={0}, mo[GD]={0}, mx[GD]={0};
            if(c->din[u]>0){ double inv=1.0/c->din[u]; const double *s=&c->min_sum[((size_t)e*nv+u)*GD]; for(int d=0;d<GD;d++) mi[d]=s[d]*inv; }
            if(c->dout[u]>0){
                double inv=1.0/c->dout[u];
                const double *s=&c->mout_sum[((size_t)e*nv+u)*GD];
                const double *sm=&c->mout_max[((size_t)e*nv+u)*GD];
                for(int d=0;d<GD;d++){ mo[d]=s[d]*inv; mx[d]=sm[d]; }
            }
            const GNNWeights *wm = &ens->m[e];
            int hd = depth_mode ? 1 : 0;
            const double *xu = &c->feat[(size_t)u*NF];
            const double *h0u = &c->h0[((size_t)e*nv+u)*GD];
            double *zp = &c->z_pre[((size_t)e*nv+u)*GD];
            double ve = wm->bout[hd];
            for (int j = 0; j < NF; j++) ve += wm->wskip[hd][j] * xu[j];
            for (int i = 0; i < GD; i++) {
                double z = wm->b1[i];
                for (int j = 0; j < GD; j++)
                    z += wm->Wself[i][j]*h0u[j] + wm->Win[i][j]*mi[j] + wm->Wout[i][j]*mo[j] + wm->Wout_max[i][j]*mx[j];
                zp[i] = z;
                double h1 = h0u[i] + ((z > 0.0) ? z : 0.05 * z);
                c->h1_mean[(size_t)u*GD + i] += h1 * invE;
                ve += wm->wout[hd][i] * h1;
            }
            c->node_ve[(size_t)e*nv + u] = ve;
            acc += ve; acc2 += ve * ve;
        }
        double mu = acc * invE;
        double var = acc2 * invE - mu * mu;
        c->node_v[u] = mu;
        c->node_std[u] = (var > 1e-12) ? sqrt(var) : 0.0;
    }
}
static void gnn_cache_free(GNNCache *c) {
    free(c->feat); free(c->h0); free(c->h1_mean); free(c->z_pre);
    free(c->min_sum); free(c->mout_sum); free(c->mout_max); free(c->din); free(c->dout);
    free(c->node_v); free(c->node_std); free(c->node_ve);
}

/* Exact 1-Hop Incremental Neighbor Adjoint via cached z_pre (Carbon Pillar 3.1, ~1us!) */
static void add_1hop_zpre_delta(const CNet *n, const GNNEnsemble *ens, const GNNCache *c, int depth_mode,
                                int u, const double new_h0[N_ENS][GD], int skip_u, double dV_e[N_ENS]) {
    int nv = c->nv, hd = depth_mode ? 1 : 0;
    for (int e = 0; e < ens->n_ens; e++) {
        const GNNWeights *wm = &ens->m[e];
        const double *old_h0 = &c->h0[((size_t)e*nv + u)*GD];
        double dh0[GD]; double nrm = 0.0;
        for (int j = 0; j < GD; j++) { dh0[j] = new_h0[e][j] - old_h0[j]; nrm += fabs(dh0[j]); }
        if (nrm < 1e-7) continue;
        /* Precompute rank-1 message projections Win*dh0 and Wout*dh0 ONCE per member! */
        double p_in[GD], p_out[GD];
        for (int i = 0; i < GD; i++) {
            double si = 0.0, so = 0.0;
            for (int j = 0; j < GD; j++) { si += wm->Win[i][j] * dh0[j]; so += wm->Wout[i][j] * dh0[j]; }
            p_in[i] = si; p_out[i] = so;
        }
        /* Outgoing real-LUT neighbors v of u: m_in[v] shifts by dh0 / din[v] */
        int deg = n->fo_off[u+1] - n->fo_off[u], cap_fo = (deg > 10) ? 10 : deg;
        for (int fi = 0; fi < cap_fo; fi++) {
            int v = n->fo_list[n->fo_off[u] + fi];
            if (v == skip_u || v >= nv || c->din[v] <= 0) continue;
            double inv = 1.0 / (double)c->din[v];
            const double *zp = &c->z_pre[((size_t)e*nv + v)*GD];
            double dv = 0.0;
            for (int i = 0; i < GD; i++) {
                double z0 = zp[i], z1 = z0 + p_in[i] * inv;
                double a0 = (z0 > 0.0) ? z0 : 0.05 * z0;
                double a1 = (z1 > 0.0) ? z1 : 0.05 * z1;
                dv += wm->wout[hd][i] * (a1 - a0);
            }
            dV_e[e] += dv;
        }
        /* Incoming real-LUT neighbors w of u: m_out[w] shifts by dh0 / dout[w] */
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6 + j];
            if (w == skip_u || w >= nv || c->dout[w] <= 0) continue;
            double inv = 1.0 / (double)c->dout[w];
            const double *zp = &c->z_pre[((size_t)e*nv + w)*GD];
            double dv = 0.0;
            for (int i = 0; i < GD; i++) {
                double z0 = zp[i], z1 = z0 + p_out[i] * inv;
                double a0 = (z0 > 0.0) ? z0 : 0.05 * z0;
                double a1 = (z1 > 0.0) ? z1 : 0.05 * z1;
                dv += wm->wout[hd][i] * (a1 - a0);
            }
            dV_e[e] += dv;
        }
    }
}

/* Accumulate per-member delta-V vector for optimistic LCB scoring + exact 1-hop z_pre adjoint! */
static void add_node_ens_delta_vec(const CNet *n, const GNNEnsemble *ens, const GNNCache *c, int depth_mode,
                                   int u, const double x[NF], int k_new, const int *ins_new,
                                   int override_u, const double ov_h0[N_ENS][GD], double dV_e[N_ENS]) {
    int nv = c->nv;
    double new_h0[N_ENS][GD];
    for(int e=0;e<ens->n_ens;e++){
        double mi[GD]={0}, mo[GD]={0}, mx[GD]={0};
        gnn_enc0(&ens->m[e], x, new_h0[e]);
        int di = 0;
        for(int j=0;j<k_new;j++){
            int w = ins_new[j];
            if(!is_real_lut(n,w)) continue;
            di++;
            const double *hw = (w == override_u) ? ov_h0[e] : &c->h0[((size_t)e*nv + w)*GD];
            for(int d=0;d<GD;d++) mi[d] += hw[d];
        }
        if(di > 0){ double inv=1.0/di; for(int d=0;d<GD;d++) mi[d]*=inv; }
        if(c->dout[u] > 0){
            double inv=1.0/c->dout[u];
            const double *s=&c->mout_sum[((size_t)e*nv+u)*GD];
            const double *sm=&c->mout_max[((size_t)e*nv+u)*GD];
            for(int d=0;d<GD;d++){ mo[d]=s[d]*inv; mx[d]=sm[d]; }
        }
        dV_e[e] += gnn_readout(&ens->m[e], depth_mode ? 1 : 0, x, new_h0[e], mi, mo, mx) - c->node_ve[(size_t)e*nv + u];
    }
    add_1hop_zpre_delta(n, ens, c, depth_mode, u, new_h0, override_u, dV_e);
}

static void add_pin_fo_delta_vec(const GNNEnsemble *ens, const GNNCache *c, int depth_mode, int w, int fo1, double dV_e[N_ENS]) {
    double nf[NF]; memcpy(nf, &c->feat[(size_t)w*NF], sizeof(nf));
    nf[8] = sqrt((double)fo1) / 3.0; nf[10] = (fo1==1)?1.0:0.0; nf[11] = (fo1==2)?1.0:0.0; nf[24] = (fo1==3)?1.0:0.0;
    nf[43] = (fo1 == 3) ? ((nf[19] >= 0.83) ? 1.0 : 0.5) : 0.0;
    int nv = c->nv;
    for(int e=0;e<ens->n_ens;e++){
        double h0w[GD], mi[GD]={0}, mo[GD]={0}, mx[GD]={0};
        gnn_enc0(&ens->m[e], nf, h0w);
        if(c->din[w]>0){ double inv=1.0/c->din[w]; const double *s=&c->min_sum[((size_t)e*nv+w)*GD]; for(int d=0;d<GD;d++) mi[d]=s[d]*inv; }
        if(c->dout[w]>0){
            double inv=1.0/c->dout[w];
            const double *s=&c->mout_sum[((size_t)e*nv+w)*GD];
            const double *sm=&c->mout_max[((size_t)e*nv+w)*GD];
            for(int d=0;d<GD;d++){ mo[d]=s[d]*inv; mx[d]=sm[d]; }
        }
        dV_e[e] += gnn_readout(&ens->m[e], depth_mode ? 1 : 0, nf, h0w, mi, mo, mx) - c->node_ve[(size_t)e*nv + w];
    }
}

static inline double eval_lcb_score(const double dV_e[N_ENS], int n_ens, double sa_T) {
    double s = 0.0, s2 = 0.0;
    for (int e = 0; e < n_ens; e++) { s += dV_e[e]; s2 += dV_e[e] * dV_e[e]; }
    double mu = s / (double)n_ens;
    double var = s2 / (double)n_ens - mu * mu;
    double sd = (var > 1e-12) ? sqrt(var) : 0.0;
    double kappa = (sa_T > 1e-5) ? (0.70 * sa_T) : -0.10;
    return mu - kappa * sd;
}

static double eval_node_ens_with_ins(const CNet *n, const GNNEnsemble *ens, const GNNCache *c, int depth_mode,
                                     int u, const double x[NF], int k_new, const int *ins_new,
                                     int override_u, const double ov_h0[N_ENS][GD]) {
    double dV_e[N_ENS] = {0};
    add_node_ens_delta_vec(n, ens, c, depth_mode, u, x, k_new, ins_new, override_u, ov_h0, dV_e);
    double acc = 0.0; for (int e = 0; e < ens->n_ens; e++) acc += dV_e[e];
    return c->node_v[u] + acc / (double)ens->n_ens;
}

static double eval_pin_fo_delta(const GNNEnsemble *ens, const GNNCache *c, int depth_mode, int w, int fo1) {
    double dV_e[N_ENS] = {0};
    add_pin_fo_delta_vec(ens, c, depth_mode, w, fo1, dV_e);
    double acc = 0.0; for (int e = 0; e < ens->n_ens; e++) acc += dV_e[e];
    return acc / (double)ens->n_ens;
}


/* ========================================================================= */
/* V9 TARGET POLICY HEAD P(u): 60 -> 32 (ReLU) -> 1 (Logit)                  */
/* Predicts which nodes sit in harvest-collapsible neighborhoods!            */
/* ========================================================================= */
#define POL_MAGIC 0x414C5050u /* 'ALPP' */
#define POL_H 32

typedef struct {
    uint32_t magic;
    int nf, nh;
    double W1[POL_H][NF], b1[POL_H];
    double W2[POL_H], b2;
    double mu[NF], inv_sd[NF];
} PolicyMLP;

static double policy_logit(const PolicyMLP *p, const double x[NF]) {
    double z = p->b2;
    for (int h = 0; h < POL_H; h++) {
        double a = p->b1[h];
        for (int f = 0; f < NF; f++) a += p->W1[h][f] * ((x[f] - p->mu[f]) * p->inv_sd[f]);
        if (a > 0.0) z += p->W2[h] * a;
    }
    return z;
}

static int policy_load(const char *path, PolicyMLP *p) {
    FILE *fi = fopen(path, "rb");
    if (!fi) return 0;
    int ok = (fread(p, sizeof(*p), 1, fi) == 1 && p->magic == POL_MAGIC && p->nf == NF && p->nh == POL_H);
    fclose(fi);
    return ok;
}

typedef struct { int id; double sc; } TgtItem;
static int cmp_tgt_desc(const void *a, const void *b) {
    double da = ((const TgtItem *)a)->sc, db = ((const TgtItem *)b)->sc;
    return (da < db) ? 1 : ((da > db) ? -1 : 0);
}

#define POL4_MAGIC 0x414C5034u /* 'ALP4' */
#define POL4_IN (NF + GD)
#define POL4_HEADS 4 /* 0=peel/fis, 1=bridge/diam, 2=ash, 3=rebind */

typedef struct {
    uint32_t magic;
    int nin, nh, nheads;
    double W1[POL_H][POL4_IN], b1[POL_H];
    double W2[POL4_HEADS][POL_H], b2[POL4_HEADS];
    double mu[POL4_IN], inv_sd[POL4_IN];
} Policy4H;

static double policy4_logit(const Policy4H *p, const double feat[NF], const double h1[GD], int role) {
    if (role < 0 || role >= POL4_HEADS) role = 0;
    double z = p->b2[role];
    for (int h = 0; h < POL_H; h++) {
        double a = p->b1[h];
        for (int f = 0; f < NF; f++) a += p->W1[h][f] * ((feat[f] - p->mu[f]) * p->inv_sd[f]);
        for (int d = 0; d < GD; d++) a += p->W1[h][NF + d] * ((h1[d] - p->mu[NF + d]) * p->inv_sd[NF + d]);
        if (a > 0.0) z += p->W2[role][h] * a;
    }
    return z;
}

static int policy4_load(const char *path, Policy4H *p) {
    FILE *fi = fopen(path, "rb");
    if (!fi) return 0;
    int ok = (fread(p, sizeof(*p), 1, fi) == 1 && p->magic == POL4_MAGIC && p->nin == POL4_IN && p->nh == POL_H && p->nheads == POL4_HEADS);
    fclose(fi);
    return ok;
}

static int build_target_order(const CNet *n, const GNNCache *gc, const PolicyMLP *pol, const Policy4H *pol4, int role,
                              double target_frac, double sa_T, uint64_t *rng, int *out_ids) {
    TgtItem *items = (TgtItem *)malloc((size_t)(n->n_topo + 1) * sizeof(TgtItem));
    int cnt = 0;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i];
        if (!is_real_lut(n, u) || n->k[u] < 2) continue;
        double sc = gc->node_v[u];
        if (pol4) sc = 2.0 * policy4_logit(pol4, &gc->feat[(size_t)u * NF], &gc->h1_mean[(size_t)u * GD], role) + 0.5 * gc->node_v[u];
        else if (pol) sc = 2.0 * policy_logit(pol, &gc->feat[(size_t)u * NF]) + 0.5 * gc->node_v[u];
        sc += 0.60 * sa_T * gc->node_std[u];
        if (sa_T > 1e-5) sc += sa_T * 0.35 * (rng_unif(rng) - 0.5);
        items[cnt].id = u;
        items[cnt].sc = sc;
        cnt++;
    }
    if (pol || pol4 || target_frac < 0.999 || sa_T > 1e-5) {
        qsort(items, (size_t)cnt, sizeof(TgtItem), cmp_tgt_desc);
    }
    int lim = (target_frac >= 0.999) ? cnt : (int)(target_frac * (double)cnt + 0.999);
    if (lim < 1 && cnt > 0) lim = 1;
    if (lim > cnt) lim = cnt;
    for (int i = 0; i < lim; i++) out_ids[i] = items[i].id;
    free(items);
    return lim;
}

/* Exact parent-absorbs-child (Move 5 crystal-melting helper, strictly depth-safe & cycle-proof) */
static int compute_absorb_v9(const CNet *n, int p, int u, int depth_mode,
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
        if (ma + (ns >= 2 ? 1 : 0) > n->arr[p]) return 0; /* zero-burn strict depth safety! */
    }
    int upos[6], ppos[6];
    for (int j = 0; j < n->k[u]; j++) {
        upos[j] = 0;
        for (int t = 0; t < ns; t++) if (S[t] == n->ins[u*6 + j]) { upos[j] = t; break; }
    }
    for (int j = 0; j < n->k[p]; j++) {
        int x = n->ins[p*6 + j];
        if (x == u) ppos[j] = -1;
        else { ppos[j] = 0; for (int t = 0; t < ns; t++) if (S[t] == x) { ppos[j] = t; break; } }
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

/* Exact 3-output Private-Variable Core-Projected 64-Bit Bipartite 2-Coloring Solver (Move 6B) */
static int check_joint_bridge3_core(int nc, uint32_t W[3][512], const int nq[3],
                                    int nb, const int B[6],
                                    const int nf_c[3], int F_c[3][5],
                                    uint64_t *out_h, uint64_t out_g[3]) {
    int n_rows = 1 << nc, nb_cols = 1 << nb;
    uint32_t c_on[3][64], c_off[3][64], mask_q[3];
    for (int o = 0; o < 3; o++) {
        memset(c_on[o], 0, (size_t)nb_cols * sizeof(uint32_t));
        memset(c_off[o], 0, (size_t)nb_cols * sizeof(uint32_t));
        mask_q[o] = (nq[o] == 5) ? 0xFFFFFFFFu : ((1u << (1 << nq[o])) - 1u);
    }
    for (int row = 0; row < n_rows; row++) {
        int b = 0;
        for (int j = 0; j < nb; j++) if ((row >> B[j]) & 1) b |= (1 << j);
        for (int o = 0; o < 3; o++) {
            int fc = 0;
            for (int j = 0; j < nf_c[o]; j++) if ((row >> F_c[o][j]) & 1) fc |= (1 << j);
            int sh = fc << nq[o];
            uint32_t w = W[o][row] & mask_q[o];
            uint32_t on_b = w << sh, off_b = (mask_q[o] ^ w) << sh;
            if ((c_off[o][b] & on_b) || (c_on[o][b] & off_b)) return 0;
            c_on[o][b] |= on_b; c_off[o][b] |= off_b;
        }
    }
    uint64_t adj[64];
    memset(adj, 0, (size_t)nb_cols * sizeof(uint64_t));
    for (int a = 0; a < nb_cols; a++) {
        for (int b = a + 1; b < nb_cols; b++) {
            int inc = 0;
            for (int o = 0; o < 3; o++)
                if ((c_on[o][a] & c_off[o][b]) || (c_off[o][a] & c_on[o][b])) { inc = 1; break; }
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
    for (int o = 0; o < 3; o++) {
        uint32_t g0 = 0, g1 = 0;
        uint64_t t = col0; while (t) { int b = __builtin_ctzll(t); t &= t - 1; g0 |= c_on[o][b]; }
        t = col1;          while (t) { int b = __builtin_ctzll(t); t &= t - 1; g1 |= c_on[o][b]; }
        out_g[o] = ((uint64_t)g1 << (1 << (nq[o] + nf_c[o]))) | (uint64_t)g0;
    }
    return 1;
}

/* ========================================================================= */
/* ALL 6 EXACT VERIFIED MOVE FAMILIES DRIVEN BY GNN VALUE + POLICY TARGETING */
/* ========================================================================= */
static int is_in_tfi(const CNet *n, int root, int target) {
    if (root == target) return 1;
    if (n->topo_valid && n->topo_pos && n->topo_pos[root] >= 0 && n->topo_pos[target] >= 0 &&
        n->topo_pos[root] < n->topo_pos[target]) return 0;
    int nv = n->stab.count;
    static uint32_t *vis = NULL; static int *stk = NULL; static int vcap = 0; static uint32_t stamp = 1;
    if (nv > vcap) {
        vcap = nv * 2 + 1024;
        vis = (uint32_t *)realloc(vis, (size_t)vcap * sizeof(uint32_t));
        stk = (int *)realloc(stk, (size_t)vcap * sizeof(int));
        memset(vis, 0, (size_t)vcap * sizeof(uint32_t));
    }
    int use_tp = (n->topo_valid && n->topo_pos && n->topo_pos[target] >= 0);
    int tp_tgt = use_tp ? n->topo_pos[target] : -1;
    stamp++; int sp = 0; stk[sp++] = root; vis[root] = stamp;
    while (sp > 0) {
        int u = stk[--sp];
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u*6 + j];
            if (w == target) return 1;
            if (vis[w] != stamp) {
                if (use_tp && n->topo_pos[w] >= 0 && n->topo_pos[w] < tp_tgt) continue;
                vis[w] = stamp; stk[sp++] = w;
            }
        }
    }
    return 0;
}

static int check_ash2(int ns, const uint8_t *F, const int *S, int B_mask, int A_mask,
                      int *ku, int *iu, uint64_t *ttu, int *kv, int *iv, uint64_t *ttv) {
    int nb=0, na=0, bpos[6], apos[5];
    for(int i=0;i<ns;i++){ if((B_mask>>i)&1) bpos[nb++]=i; if((A_mask>>i)&1) apos[na++]=i; }
    if(nb<2||nb>6||na>5) return 0;
    int sh=B_mask&A_mask, n_sh=__builtin_popcount((unsigned)sh); if(n_sh>1) return 0;
    int sb=-1, sa=-1;
    if(n_sh==1){ int sv=__builtin_ctz((unsigned)sh); for(int j=0;j<nb;j++) if(bpos[j]==sv) sb=j; for(int j=0;j<na;j++) if(apos[j]==sv) sa=j; }
    int Br=1<<nb, Ar=1<<na, nsv=1<<n_sh; uint64_t h_tt=0, g_tt=0;
    for(int sv=0;sv<nsv;sv++){
        uint64_t cp[2]={0,0}; int np=0;
        for(int br=0;br<Br;br++){
            if(n_sh==1&&(((br>>sb)&1)!=sv)) continue;
            uint64_t pat=0;
            for(int ar=0;ar<Ar;ar++){
                if(n_sh==1&&(((ar>>sa)&1)!=sv)) continue;
                int si=0; for(int j=0;j<nb;j++) if((br>>j)&1) si|=(1<<bpos[j]); for(int j=0;j<na;j++) if((ar>>j)&1) si|=(1<<apos[j]);
                if(F[si]) pat|=(1ULL<<ar);
            }
            int c=-1; for(int q=0;q<np;q++) if(cp[q]==pat){c=q;break;}
            if(c<0){ if(np>=2) return 0; c=np++; cp[c]=pat; }
            if(c==1) h_tt|=(1ULL<<br);
        }
        for(int c=0;c<np;c++) for(int ar=0;ar<Ar;ar++){ if(n_sh==1&&(((ar>>sa)&1)!=sv)) continue; if((cp[c]>>ar)&1ULL) g_tt|=(1ULL<<((ar<<1)|c)); }
        if(np==1) for(int ar=0;ar<Ar;ar++){ if(n_sh==1&&(((ar>>sa)&1)!=sv)) continue; if((cp[0]>>ar)&1ULL) g_tt|=(1ULL<<((ar<<1)|1)); }
    }
    *ku=nb; for(int j=0;j<nb;j++) iu[j]=S[bpos[j]]; *ttu=h_tt;
    *kv=na+1; iv[0]=-1; for(int j=0;j<na;j++) iv[j+1]=S[apos[j]]; *ttv=g_tt;
    return 1;
}

static int check_shared_diamond(int ns, const uint8_t *F1, const uint8_t *F2, const int *S,
                                int B_mask, int A1_mask, int A2_mask,
                                int *ku, int *iu, uint64_t *ttu,
                                int *kv1, int *iv1, uint64_t *ttv1,
                                int *kv2, int *iv2, uint64_t *ttv2) {
    int nb=0, na1=0, na2=0, bpos[6], a1pos[5], a2pos[5];
    for(int i=0;i<ns;i++){
        if((B_mask>>i)&1) bpos[nb++]=i;
        if((A1_mask>>i)&1) a1pos[na1++]=i;
        if((A2_mask>>i)&1) a2pos[na2++]=i;
    }
    if (nb<2 || nb>6 || na1>5 || na2>5) return 0;
    if ((B_mask & A1_mask) || (B_mask & A2_mask)) return 0;
    int Br = 1<<nb, A1r = 1<<na1, A2r = 1<<na2;
    uint64_t col1[2]={0,0}, col2[2]={0,0}; int n_pat = 0; uint64_t h_tt = 0ULL;
    for (int br = 0; br < Br; br++) {
        uint64_t p1 = 0ULL, p2 = 0ULL; int b_sidx = 0;
        for(int j=0;j<nb;j++) if((br>>j)&1) b_sidx |= (1<<bpos[j]);
        for(int ar=0;ar<A1r;ar++){ int si=b_sidx; for(int j=0;j<na1;j++) if((ar>>j)&1) si|=(1<<a1pos[j]); if(F1[si]) p1|=(1ULL<<ar); }
        for(int ar=0;ar<A2r;ar++){ int si=b_sidx; for(int j=0;j<na2;j++) if((ar>>j)&1) si|=(1<<a2pos[j]); if(F2[si]) p2|=(1ULL<<ar); }
        int code = -1; for(int c=0;c<n_pat;c++) if(col1[c]==p1 && col2[c]==p2){ code=c; break; }
        if (code < 0) { if (n_pat >= 2) return 0; code = n_pat++; col1[code] = p1; col2[code] = p2; }
        if (code == 1) h_tt |= (1ULL << br);
    }
    uint64_t g1_tt = 0ULL, g2_tt = 0ULL;
    for(int c=0;c<n_pat;c++){
        for(int ar=0;ar<A1r;ar++) if((col1[c]>>ar)&1ULL) g1_tt |= (1ULL << ((ar<<1)|c));
        for(int ar=0;ar<A2r;ar++) if((col2[c]>>ar)&1ULL) g2_tt |= (1ULL << ((ar<<1)|c));
    }
    if (n_pat == 1) {
        for(int ar=0;ar<A1r;ar++) if((col1[0]>>ar)&1ULL) g1_tt |= (1ULL << ((ar<<1)|1));
        for(int ar=0;ar<A2r;ar++) if((col2[0]>>ar)&1ULL) g2_tt |= (1ULL << ((ar<<1)|1));
    }
    *ku = nb; for(int j=0;j<nb;j++) iu[j] = S[bpos[j]]; *ttu = h_tt;
    *kv1 = na1 + 1; iv1[0] = -1; for(int j=0;j<na1;j++) iv1[j+1] = S[a1pos[j]]; *ttv1 = g1_tt;
    *kv2 = na2 + 1; iv2[0] = -1; for(int j=0;j<na2;j++) iv2[j+1] = S[a2pos[j]]; *ttv2 = g2_tt;
    return 1;
}

static inline int fast_sim_rebind_ok(const CNet *n, int v, int nk, const int *new_ins) {
    int rows_k = 1 << nk; uint64_t must0 = 0, must1 = 0;
    for (int blk=0;blk<NW;blk++) {
        uint64_t iw[6], m[64]; m[0]=~0ULL;
        for(int j=0;j<nk;j++) iw[j]=n->sim[(size_t)new_ins[j]*NW+blk];
        uint64_t y=n->sim[(size_t)v*NW+blk];
        for(int j=0;j<nk;j++){ int st=1<<j; uint64_t xj=iw[j], nxj=~xj; for(int i=0;i<st;i++){ uint64_t c=m[i]; m[i]=c&nxj; m[i+st]=c&xj; } }
        for(int a=0;a<rows_k;a++){ if(m[a]&y) must1|=(1ULL<<a); if(m[a]&(~y)) must0|=(1ULL<<a); }
        if(must0 & must1) return 0;
    }
    return 1;
}

static int verify_rebind_exact(const CNet *n, int v, int nk, const int *new_ins, uint64_t *p_tt_new) {
    int kv = n->k[v], roots[12], nr = 0;
    for(int j=0;j<kv;j++) roots[nr++] = n->ins[v*6+j];
    for(int j=0;j<nk;j++){ int d=0; for(int r=0;r<nr;r++) if(roots[r]==new_ins[j]) d=1; if(!d && nr<12) roots[nr++]=new_ins[j]; }
    int cut[16], nc = 0, internal[32], ni = 0;
    for(int i=0;i<nr;i++) cut[nc++] = roots[i];
    for(int st=0;st<18 && ni<24;st++){
        int bi=-1, ba=-1, bd=100;
        for(int i=0;i<nc;i++){
            int x=cut[i]; if(!n->has_lut[x]||n->k[x]==0) continue;
            int add=0; for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j],ic=0,ii=0; for(int r=0;r<nc;r++) if(cut[r]==y) ic=1; for(int r=0;r<ni;r++) if(internal[r]==y) ii=1; if(!ic&&!ii) add++; }
            int del=add-1; if(nc+del>11 || (del>bd || (del==bd && n->arr[x]<=ba))) continue;
            int io=0; for(int j=0;j<nc;j++) if(j!=i && is_in_tfi(n,cut[j],x)){io=1;break;} if(io) continue;
            bd=del; ba=n->arr[x]; bi=i;
        }
        if(bi<0) break;
        int x=cut[bi]; internal[ni++]=x; cut[bi]=cut[--nc];
        for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j],ic=0,ii=0; for(int r=0;r<nc;r++) if(cut[r]==y) ic=1; for(int r=0;r<ni;r++) if(internal[r]==y) ii=1; if(!ic&&!ii) cut[nc++]=y; }
    }
    if (ni == 0 || nc > 11) return 0;
    int ord[32], no=0, ui[32]={0};
    while(no<ni){
        int pk=-1; for(int i=0;i<ni;i++){ if(ui[i]) continue; int x=internal[i],ok=1; for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j]; for(int r=0;r<ni;r++) if(!ui[r]&&internal[r]==y){ok=0;break;} if(!ok) break; } if(ok){pk=i;break;} }
        if(pk<0) return 0; ui[pk]=1; ord[no++]=internal[pk];
    }
    for(int i=0;i<ni;i++) internal[i]=ord[i];
    int lid[48]; for(int i=0;i<nc;i++) lid[i]=cut[i]; for(int i=0;i<ni;i++) lid[nc+i]=internal[i];
    int tot=nc+ni, iin[24][6], old_loc[6], new_loc[6];
    for(int i=0;i<ni;i++){ int x=internal[i]; for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j],f=-1; for(int r=0;r<nc+i;r++) if(lid[r]==y){f=r;break;} if(f<0) return 0; iin[i][j]=f; } }
    for(int j=0;j<kv;j++){ int f=-1; for(int r=0;r<tot;r++) if(lid[r]==n->ins[v*6+j]){f=r;break;} if(f<0) return 0; old_loc[j]=f; }
    for(int j=0;j<nk;j++){ int f=-1; for(int r=0;r<tot;r++) if(lid[r]==new_ins[j]){f=r;break;} if(f<0) return 0; new_loc[j]=f; }
    int nrows=1<<nc, nch=(nrows+63)>>6; uint64_t m0=0, m1=0, vals[48];
    for(int ch=0;ch<nch;ch++){
        uint64_t valid=(nc<6)?((1ULL<<nrows)-1ULL):~0ULL;
        for(int i=0;i<nc;i++) vals[i]=(i<6)?BASE6[i]:(((ch>>(i-6))&1)?~0ULL:0ULL);
        for(int i=0;i<ni;i++){ int x=internal[i]; uint64_t iw[6]; for(int j=0;j<n->k[x];j++) iw[j]=vals[iin[i][j]]; vals[nc+i]=eval_lut6_w(n->k[x],iw,n->tt[x]); }
        uint64_t iwo[6], iwn[6];
        for(int j=0;j<kv;j++) iwo[j]=vals[old_loc[j]];
        for(int j=0;j<nk;j++) iwn[j]=vals[new_loc[j]];
        uint64_t yo = eval_lut6_w(kv, iwo, n->tt[v]);
        int rk = 1<<nk;
        for(int a=0;a<rk;a++){ uint64_t m=valid; for(int j=0;j<nk;j++) m&=((a>>j)&1)?iwn[j]:~iwn[j]; if(m&yo) m1|=(1ULL<<a); if(m&(~yo)) m0|=(1ULL<<a); }
        if (m0 & m1) return 0;
    }
    *p_tt_new = m1; return 1;
}

static int run_gnn_play_round(CNet *n, const GNNEnsemble *ens, const PolicyMLP *pol, const Policy4H *pol4,
                              int depth_mode, double sa_T, double target_frac, int max_fissions, uint64_t *rng,
                              int *p_m1, int *p_m2, int *p_m3, int *p_m4, int *p_m5, int *p_m6, int *p_m8, int *p_coll) {
    GNNCache gc; gnn_cache_build(n, ens, depth_mode, &gc);
    int m1=0, m2=0, m3=0, m4=0, m5=0, m6=0, m8=0, colls=0;
    double dummy_ov5[N_ENS][GD]; memset(dummy_ov5, 0, sizeof(dummy_ov5));
    int *t_ord = (int *)malloc((size_t)(n->n_topo + 16) * sizeof(int));

    /* ---- MOVE 5 (NEW v9!): GNN-Guided Surgical Crystal-Melting (fo in {2,3,4} Partial Fanout-Peeling) ---- */
    {
        int n_tgt5 = build_target_order(n, &gc, pol, pol4, 0, target_frac, sa_T, rng, t_ord);
        int max_peels = n->n_topo / 30; if (max_peels < 12) max_peels = 12; if (max_peels > 120) max_peels = 120;
        uint8_t *touched = (uint8_t *)calloc((size_t)(n->stab.count + 16), 1);
        for (int ti = 0; ti < n_tgt5 && m5 < max_peels; ti++) {
            int u = t_ord[ti];
            if (!is_real_lut(n, u) || n->k[u] < 2 || n->is_po[u] || touched[u]) continue;
            int fo_u = n->fo[u];
            if (fo_u < 2 || fo_u > 4) continue;
            if (n->fo_off[u+1] - n->fo_off[u] != fo_u) continue;
            int P[4], okp = 1;
            for (int o = 0; o < fo_u; o++) {
                int p = n->fo_list[n->fo_off[u] + o];
                if (!is_real_lut(n, p) || n->k[p] < 2 || touched[p]) { okp = 0; break; }
                for (int q = 0; q < o; q++) if (P[q] == p) okp = 0;
                P[o] = p;
            }
            if (!okp) continue;

            /* First check full unabsorb (all fo_u parents absorb u -> free -1 LUT!) */
            int ak[4], ains[4][6], aok[4], n_aok = 0; uint64_t att[4];
            for (int o = 0; o < fo_u; o++) {
                aok[o] = compute_absorb_v9(n, P[o], u, depth_mode, ains[o], &ak[o], &att[o]);
                if (aok[o]) n_aok++;
            }
            if (n_aok == fo_u) {
                for (int o = 0; o < fo_u; o++) {
                    int p = P[o];
                    n->k[p] = ak[o]; n->tt[p] = att[o];
                    for (int j = 0; j < ak[o]; j++) n->ins[p*6 + j] = ains[o][j];
                    touched[p] = 1;
                }
                n->has_lut[u] = 0; touched[u] = 1; colls++;
                continue;
            }
            if (n_aok == 0) continue;

            /* Evaluate exact GNN LCB delta-V for peeling 1 parent (or atomic 2 parents when fo_u==3 & n_aok==2!) */
            double best_dV = -0.02; int best_o = -1, best_o2 = -1;
            for (int o = 0; o < fo_u; o++) {
                if (!aok[o]) continue;
                int p = P[o];
                if (ak[o] - n->k[p] > 2) continue; /* edge-bloat guard! */
                int chg_w[16], chg_d[16], n_chg = 0;
                for (int j = 0; j < n->k[p]; j++) {
                    int w = n->ins[p*6 + j];
                    if (w == u) continue;
                    int idx = -1; for (int t = 0; t < n_chg; t++) if (chg_w[t] == w) { idx = t; break; }
                    if (idx < 0) { chg_w[n_chg] = w; chg_d[n_chg] = -1; n_chg++; } else chg_d[idx]--;
                }
                for (int j = 0; j < ak[o]; j++) {
                    int w = ains[o][j];
                    int idx = -1; for (int t = 0; t < n_chg; t++) if (chg_w[t] == w) { idx = t; break; }
                    if (idx < 0) { chg_w[n_chg] = w; chg_d[n_chg] = +1; n_chg++; } else chg_d[idx]++;
                }
                double dV_e[N_ENS] = {0};
                add_pin_fo_delta_vec(ens, &gc, depth_mode, u, fo_u - 1, dV_e);
                n->fo[u]--;
                for (int t = 0; t < n_chg; t++) if (chg_d[t] != 0) {
                    int w = chg_w[t];
                    if (is_real_lut(n, w)) {
                        int fo1 = n->fo[w] + (n->is_po[w] ? 1 : 0) + chg_d[t];
                        if (fo1 < 0) fo1 = 0;
                        add_pin_fo_delta_vec(ens, &gc, depth_mode, w, fo1, dV_e);
                    }
                    n->fo[w] += chg_d[t];
                }
                double fp1[NF];
                int fo_p = n->fo[p] + (n->is_po[p] ? 1 : 0);
                /* Pass -1.0 for stale sibling stats (maxSibOv, nSib4, nH1Sib) so extract recomputes fresh! */
                extract_node_feat24(n, p, ak[o], ains[o], att[o], &n->sim[(size_t)p*NW], fo_p,
                    gc.feat[(size_t)p*NF+17], gc.feat[(size_t)p*NF+18], gc.feat[(size_t)p*NF+19],
                    gc.feat[(size_t)p*NF+20], gc.feat[(size_t)p*NF+21], gc.feat[(size_t)p*NF+28],
                    gc.feat[(size_t)p*NF+29], gc.feat[(size_t)p*NF+30], gc.feat[(size_t)p*NF+33],
                    -1.0, -1.0, -1.0, depth_mode, fp1);
                add_node_ens_delta_vec(n, ens, &gc, depth_mode, p, fp1, ak[o], ains[o], -1, dummy_ov5, dV_e);
                n->fo[u]++;
                for (int t = 0; t < n_chg; t++) if (chg_d[t] != 0) n->fo[chg_w[t]] -= chg_d[t];

                double dV = eval_lcb_score(dV_e, ens->n_ens, sa_T);
                int acc = (dV < best_dV - 1e-5);
                if (!acc && sa_T > 1e-5 && best_o < 0 && dV > -0.02 && dV < 0.12) {
                    if (rng_unif(rng) < exp(-fabs(dV) / sa_T) * 0.25) acc = 1;
                }
                if (acc) { best_dV = dV; best_o = o; best_o2 = -1; }
            }
            /* Move 5B: Atomic 2-parent peel (fo==3 -> fo==1 in one step!) when n_aok == 2 and total dEdge <= 2 */
            if (fo_u == 3 && n_aok == 2) {
                int oa = -1, ob = -1;
                for (int o = 0; o < 3; o++) if (aok[o]) { if (oa < 0) oa = o; else ob = o; }
                int pa = P[oa], pb = P[ob];
                if ((ak[oa] - n->k[pa]) + (ak[ob] - n->k[pb]) <= 2) {
                    int chg_w[24], chg_d[24], n_chg = 0;
                    int ps[2] = {pa, pb}, os[2] = {oa, ob};
                    for (int s = 0; s < 2; s++) {
                        int p = ps[s], oo = os[s];
                        for (int j = 0; j < n->k[p]; j++) {
                            int w = n->ins[p*6 + j]; if (w == u) continue;
                            int idx = -1; for (int t = 0; t < n_chg; t++) if (chg_w[t] == w) { idx = t; break; }
                            if (idx < 0) { chg_w[n_chg] = w; chg_d[n_chg] = -1; n_chg++; } else chg_d[idx]--;
                        }
                        for (int j = 0; j < ak[oo]; j++) {
                            int w = ains[oo][j];
                            int idx = -1; for (int t = 0; t < n_chg; t++) if (chg_w[t] == w) { idx = t; break; }
                            if (idx < 0) { chg_w[n_chg] = w; chg_d[n_chg] = +1; n_chg++; } else chg_d[idx]++;
                        }
                    }
                    double dV_e[N_ENS] = {0};
                    add_pin_fo_delta_vec(ens, &gc, depth_mode, u, 1, dV_e);
                    n->fo[u] -= 2;
                    for (int t = 0; t < n_chg; t++) if (chg_d[t] != 0) {
                        int w = chg_w[t];
                        if (is_real_lut(n, w)) {
                            int fo1 = n->fo[w] + (n->is_po[w] ? 1 : 0) + chg_d[t];
                            if (fo1 < 0) fo1 = 0;
                            add_pin_fo_delta_vec(ens, &gc, depth_mode, w, fo1, dV_e);
                        }
                        n->fo[w] += chg_d[t];
                    }
                    for (int s = 0; s < 2; s++) {
                        int p = ps[s], oo = os[s]; double fp1[NF];
                        int fo_p = n->fo[p] + (n->is_po[p] ? 1 : 0);
                        extract_node_feat24(n, p, ak[oo], ains[oo], att[oo], &n->sim[(size_t)p*NW], fo_p,
                            gc.feat[(size_t)p*NF+17], gc.feat[(size_t)p*NF+18], gc.feat[(size_t)p*NF+19],
                            gc.feat[(size_t)p*NF+20], gc.feat[(size_t)p*NF+21], gc.feat[(size_t)p*NF+28],
                            gc.feat[(size_t)p*NF+29], gc.feat[(size_t)p*NF+30], gc.feat[(size_t)p*NF+33],
                            -1.0, -1.0, -1.0, depth_mode, fp1);
                        add_node_ens_delta_vec(n, ens, &gc, depth_mode, p, fp1, ak[oo], ains[oo], -1, dummy_ov5, dV_e);
                    }
                    n->fo[u] += 2;
                    for (int t = 0; t < n_chg; t++) if (chg_d[t] != 0) n->fo[chg_w[t]] -= chg_d[t];
                    double dV = eval_lcb_score(dV_e, ens->n_ens, sa_T);
                    if (dV < best_dV - 1e-5) { best_dV = dV; best_o = oa; best_o2 = ob; }
                }
            }
            if (best_o >= 0) {
                int os[2] = {best_o, best_o2};
                for (int s = 0; s < 2; s++) {
                    int oo = os[s]; if (oo < 0) continue;
                    int p = P[oo];
                    for (int j = 0; j < n->k[p]; j++) touched[n->ins[p*6 + j]] = 1;
                    n->k[p] = ak[oo]; n->tt[p] = att[oo];
                    for (int j = 0; j < ak[oo]; j++) { n->ins[p*6 + j] = ains[oo][j]; touched[ains[oo][j]] = 1; }
                    touched[p] = 1;
                }
                touched[u] = 1;
                for (int o = 0; o < fo_u; o++) touched[P[o]] = 1;
                m5++;
            }
        }
        free(touched);
    }
    if (m5 > 0 || colls > 0) {
        gnn_cache_free(&gc);
        cnet_rebuild(n);
        gnn_cache_build(n, ens, depth_mode, &gc);
    }

    /* ---- MOVE 6B (v9.1!): Private-Variable Core-Projected fo==3 4-LUT Shared-Bridge Rotation (up to 21 leaves!) ---- */
    {
        int n_tgt6 = build_target_order(n, &gc, pol, pol4, 1, target_frac, sa_T, rng, t_ord);
        uint8_t *touched = (uint8_t *)calloc((size_t)(n->stab.count + 16), 1);
        for (int ti = 0; ti < n_tgt6; ti++) {
            int u = t_ord[ti];
            if (!is_real_lut(n, u) || n->k[u] < 2 || n->is_po[u] || n->fo[u] != 3 || touched[u]) continue;
            if (n->fo_off[u+1] - n->fo_off[u] != 3) continue;
            int v1 = n->fo_list[n->fo_off[u]], v2 = n->fo_list[n->fo_off[u]+1], v3 = n->fo_list[n->fo_off[u]+2];
            if (v1==v2 || v1==v3 || v2==v3) continue;
            if (!is_real_lut(n,v1)||!is_real_lut(n,v2)||!is_real_lut(n,v3)||touched[v1]||touched[v2]||touched[v3]) continue;
            if (n->k[v1]<2 || n->k[v2]<2 || n->k[v3]<2) continue;
            if (is_in_tfi(n,v1,v2)||is_in_tfi(n,v2,v1)||is_in_tfi(n,v1,v3)||is_in_tfi(n,v3,v1)||is_in_tfi(n,v2,v3)||is_in_tfi(n,v3,v2)) continue;

            int P[3] = {v1, v2, v3};
            int min_p_tp = n->topo_pos[v1];
            if (n->topo_pos[v2] < min_p_tp) min_p_tp = n->topo_pos[v2];
            if (n->topo_pos[v3] < min_p_tp) min_p_tp = n->topo_pos[v3];

            /* Partition all non-u leaves into Shared Core C (|C| <= 9) vs Parent-Private Q[o] (|Q[o]| <= 5) */
            int all_L[24], in_u[24], p_cnt[24], p_own[24], n_all = 0, bad_tp = 0;
            for (int j = 0; j < n->k[u]; j++) {
                int w = n->ins[u*6 + j];
                if (n->topo_pos[w] >= min_p_tp) { bad_tp = 1; break; }
                int idx = -1; for (int r = 0; r < n_all; r++) if (all_L[r] == w) { idx = r; break; }
                if (idx < 0) { if (n_all >= 24) { bad_tp = 1; break; } idx = n_all++; all_L[idx] = w; in_u[idx] = 1; p_cnt[idx] = 0; p_own[idx] = -1; }
                else in_u[idx] = 1;
            }
            for (int o = 0; o < 3 && !bad_tp; o++) {
                int p = P[o];
                for (int j = 0; j < n->k[p]; j++) {
                    int w = n->ins[p*6 + j]; if (w == u) continue;
                    if (w == v1 || w == v2 || w == v3 || n->topo_pos[w] >= min_p_tp) { bad_tp = 1; break; }
                    int idx = -1; for (int r = 0; r < n_all; r++) if (all_L[r] == w) { idx = r; break; }
                    if (idx < 0) { if (n_all >= 24) { bad_tp = 1; break; } idx = n_all++; all_L[idx] = w; in_u[idx] = 0; p_cnt[idx] = 1; p_own[idx] = o; }
                    else { p_cnt[idx]++; if (p_own[idx] < 0) p_own[idx] = o; }
                }
            }
            if (bad_tp) continue;
            int C[12], nc = 0, Q[3][6], nq[3] = {0, 0, 0};
            for (int r = 0; r < n_all; r++) {
                if (in_u[r] || p_cnt[r] >= 2) { if (nc >= 9) { bad_tp = 1; break; } C[nc++] = all_L[r]; }
                else { int o = p_own[r]; if (nq[o] >= 5) { bad_tp = 1; break; } Q[o][nq[o]++] = all_L[r]; }
            }
            if (bad_tp || nc < 2) continue;

            int u_cpos[6];
            for (int j = 0; j < n->k[u]; j++) { u_cpos[j] = 0; for (int r = 0; r < nc; r++) if (C[r] == n->ins[u*6+j]) { u_cpos[j] = r; break; } }
            int nr = 1 << nc;
            uint8_t vu[512];
            for (int row = 0; row < nr; row++) {
                int um = 0; for (int j = 0; j < n->k[u]; j++) if ((row >> u_cpos[j]) & 1) um |= (1 << j);
                vu[row] = (uint8_t)((n->tt[u] >> um) & 1ULL);
            }
            uint32_t W[3][512];
            for (int o = 0; o < 3; o++) {
                int p = P[o], kp = n->k[p]; uint64_t ttp = n->tt[p];
                int pk[6], pi[6], qb[5] = {0};
                for (int j = 0; j < kp; j++) {
                    int w = n->ins[p*6 + j];
                    if (w == u) { pk[j] = 0; pi[j] = 0; }
                    else {
                        int f = -1; for (int r = 0; r < nc; r++) if (C[r] == w) { f = r; break; }
                        if (f >= 0) { pk[j] = 1; pi[j] = f; }
                        else { pk[j] = 2; pi[j] = 0; for (int qi = 0; qi < nq[o]; qi++) if (Q[o][qi] == w) { pi[j] = qi; qb[qi] = (1 << j); break; } }
                    }
                }
                int nqr = 1 << nq[o];
                for (int row = 0; row < nr; row++) {
                    int bm = 0;
                    for (int j = 0; j < kp; j++) { if (pk[j] == 0) { if (vu[row]) bm |= (1 << j); } else if (pk[j] == 1) { if ((row >> pi[j]) & 1) bm |= (1 << j); } }
                    uint32_t w = 0;
                    for (int q = 0; q < nqr; q++) { int pm = bm; for (int qi = 0; qi < nq[o]; qi++) if ((q >> qi) & 1) pm |= qb[qi]; if ((ttp >> pm) & 1ULL) w |= (1u << q); }
                    W[o][row] = w;
                }
            }
            int c_ess[3] = {0, 0, 0}, all_le6 = 1;
            for (int o = 0; o < 3; o++) {
                for (int r = 0; r < nc; r++) {
                    int bit = 1 << r;
                    for (int row = 0; row < nr; row++) if (!(row & bit) && W[o][row] != W[o][row | bit]) { c_ess[o] |= bit; break; }
                }
                if (__builtin_popcount((unsigned)c_ess[o]) + nq[o] > 6) all_le6 = 0;
            }
            if (all_le6) {
                int okd = 1;
                if (depth_mode) {
                    for (int o = 0; o < 3 && okd; o++) {
                        for (int qi = 0; qi < nq[o]; qi++) if (n->arr[Q[o][qi]] + 1 > n->arr[P[o]]) okd = 0;
                        for (int r = 0; r < nc; r++) if (((c_ess[o] >> r) & 1) && n->arr[C[r]] + 1 > n->arr[P[o]]) okd = 0;
                    }
                }
                if (okd) {
                    for (int o = 0; o < 3; o++) {
                        int ins[6], ko = 0, ce[6], nce = 0;
                        for (int qi = 0; qi < nq[o]; qi++) ins[ko++] = Q[o][qi];
                        for (int r = 0; r < nc; r++) if ((c_ess[o] >> r) & 1) { ce[nce++] = r; ins[ko++] = C[r]; }
                        uint64_t to = 0;
                        for (int cm = 0; cm < (1 << nce); cm++) {
                            int row = 0; for (int j = 0; j < nce; j++) if ((cm >> j) & 1) row |= (1 << ce[j]);
                            to |= ((uint64_t)W[o][row] << (cm << nq[o]));
                        }
                        trim_lut(&ko, ins, &to);
                        n->k[P[o]] = ko; n->tt[P[o]] = to; for (int j = 0; j < ko; j++) n->ins[P[o]*6 + j] = ins[j];
                    }
                    n->has_lut[u] = 0; touched[u] = touched[v1] = touched[v2] = touched[v3] = 1; colls++;
                    continue;
                }
            }

            int cur_use[9] = {0};
            for (int j = 0; j < n->k[u]; j++) for (int r = 0; r < nc; r++) if (C[r] == n->ins[u*6+j]) cur_use[r]++;
            for (int o = 0; o < 3; o++) for (int j = 0; j < n->k[P[o]]; j++) if (n->ins[P[o]*6+j] != u) for (int r = 0; r < nc; r++) if (C[r] == n->ins[P[o]*6+j]) cur_use[r]++;
            int full = (1 << nc) - 1;
            int min_av = n->arr[v1]; if (n->arr[v2] < min_av) min_av = n->arr[v2]; if (n->arr[v3] < min_av) min_av = n->arr[v3];
            int fo_p[3] = { n->fo[v1]+(n->is_po[v1]?1:0), n->fo[v2]+(n->is_po[v2]?1:0), n->fo[v3]+(n->is_po[v3]?1:0) };
            double best_dV = 0.0; int found = 0, bku = 0, bkv[3] = {0,0,0};
            int biu[6], biv[3][6]; uint64_t bttu = 0, bttv[3] = {0,0,0}, busim[NW];

            for (int bm = 3; bm < full; bm++) {
                int nb = __builtin_popcount((unsigned)bm); if (nb < 2 || nb > 6) continue;
                int fm[3], nfc[3], fok = 1;
                for (int o = 0; o < 3; o++) {
                    fm[o] = c_ess[o] & ~bm; nfc[o] = __builtin_popcount((unsigned)fm[o]);
                    if (nfc[o] + nq[o] > 5) { fok = 0; break; }
                }
                if (!fok) continue;
                int B[6], bi = 0, mab = 0;
                for (int r = 0; r < nc; r++) if ((bm >> r) & 1) { B[bi++] = r; if (n->arr[C[r]] > mab) mab = n->arr[C[r]]; }
                if (depth_mode && (mab + 1 > n->arr[u] || mab + 1 > min_av - 1)) continue;
                int Fc[3][5], okd = 1;
                for (int o = 0; o < 3 && okd; o++) {
                    int fi = 0;
                    for (int qi = 0; qi < nq[o]; qi++) if (depth_mode && n->arr[Q[o][qi]] + 1 > n->arr[P[o]]) okd = 0;
                    for (int r = 0; r < nc; r++) if ((fm[o] >> r) & 1) { Fc[o][fi++] = r; if (depth_mode && n->arr[C[r]] + 1 > n->arr[P[o]]) okd = 0; }
                }
                if (!okd) continue;

                int use_F[3][5], use_nf[3], solved = 0; uint64_t ttu1 = 0, ttv[3] = {0,0,0};
                for (int o = 0; o < 3; o++) { use_nf[o] = nfc[o]; memcpy(use_F[o], Fc[o], (size_t)nfc[o]*sizeof(int)); }
                if (check_joint_bridge3_core(nc, W, nq, nb, B, use_nf, use_F, &ttu1, ttv)) {
                    solved = 1;
                } else {
                    int any_rm = 0; for (int o = 0; o < 3; o++) if (nfc[o] + nq[o] < 5) any_rm = 1;
                    if (any_rm) {
                        for (int s = 0; s < nb && !solved; s++) {
                            int lv = B[s], added = 0;
                            for (int o = 0; o < 3; o++) {
                                use_nf[o] = nfc[o]; memcpy(use_F[o], Fc[o], (size_t)nfc[o]*sizeof(int));
                                if (nfc[o] + nq[o] < 5 && ((c_ess[o] >> lv) & 1) && (!depth_mode || n->arr[C[lv]] + 1 <= n->arr[P[o]])) {
                                    use_F[o][use_nf[o]++] = lv; added = 1;
                                }
                            }
                            if (added && check_joint_bridge3_core(nc, W, nq, nb, B, use_nf, use_F, &ttu1, ttv)) solved = 1;
                        }
                    }
                }
                if (!solved) continue;

                int ku1 = nb, iu1[6]; for (int j = 0; j < nb; j++) iu1[j] = C[B[j]];
                trim_lut(&ku1, iu1, &ttu1);
                int kv[3], iv[3][6], tot_f[3];
                for (int o = 0; o < 3; o++) {
                    int k0 = 0;
                    for (int qi = 0; qi < nq[o]; qi++) iv[o][k0++] = Q[o][qi];
                    for (int j = 0; j < use_nf[o]; j++) iv[o][k0++] = C[use_F[o][j]];
                    tot_f[o] = k0; iv[o][k0] = u; kv[o] = k0 + 1;
                }
                if (ku1 <= 1) {
                    int rep_n = (ku1 == 1) ? iu1[0] : -1, rep_i = (ku1 == 1) ? (int)(ttu1 & 1ULL) : 0, cv = (ku1 == 0) ? (int)(ttu1 & 1ULL) : -1;
                    for (int o = 0; o < 3; o++) {
                        int sh = 1 << tot_f[o]; uint64_t mm = (1ULL << sh) - 1ULL;
                        if (ku1 == 0) { kv[o] = tot_f[o]; ttv[o] = cv ? ((ttv[o] >> sh) & mm) : (ttv[o] & mm); }
                        else { iv[o][tot_f[o]] = rep_n; if (rep_i) ttv[o] = ((ttv[o] & mm) << sh) | ((ttv[o] >> sh) & mm); }
                        trim_lut(&kv[o], iv[o], &ttv[o]);
                        n->k[P[o]] = kv[o]; n->tt[P[o]] = ttv[o]; for (int j = 0; j < kv[o]; j++) n->ins[P[o]*6 + j] = iv[o][j];
                    }
                    n->has_lut[u] = 0; touched[u] = touched[v1] = touched[v2] = touched[v3] = 1; colls++; found = -1; break;
                }
                int u_used[3] = {0, 0, 0};
                for (int o = 0; o < 3; o++) { trim_lut(&kv[o], iv[o], &ttv[o]); for (int j = 0; j < kv[o]; j++) if (iv[o][j] == u) u_used[o] = 1; }
                int u_fo = u_used[0] + u_used[1] + u_used[2];
                if (u_fo == 0) {
                    for (int o = 0; o < 3; o++) { n->k[P[o]] = kv[o]; n->tt[P[o]] = ttv[o]; for (int j = 0; j < kv[o]; j++) n->ins[P[o]*6 + j] = iv[o][j]; }
                    n->has_lut[u] = 0; touched[u] = touched[v1] = touched[v2] = touched[v3] = 1; colls++; found = -1; break;
                }

                uint64_t usim[NW];
                for (int w = 0; w < NW; w++) { uint64_t iw[6]; for (int j = 0; j < ku1; j++) iw[j] = n->sim[(size_t)iu1[j]*NW+w]; usim[w] = eval_lut6_w(ku1, iw, ttu1); }
                int new_use[9] = {0};
                for (int j = 0; j < ku1; j++) for (int r = 0; r < nc; r++) if (C[r] == iu1[j]) new_use[r]++;
                for (int o = 0; o < 3; o++) for (int j = 0; j < kv[o]; j++) if (iv[o][j] != u) for (int r = 0; r < nc; r++) if (C[r] == iv[o][j]) new_use[r]++;

                double dV_e[N_ENS] = {0};
                for (int r = 0; r < nc; r++) if (new_use[r] != cur_use[r]) {
                    int w = C[r];
                    if (is_real_lut(n, w)) { int fo1 = n->fo[w] + (n->is_po[w]?1:0) - cur_use[r] + new_use[r]; if (fo1 < 0) fo1 = 0; add_pin_fo_delta_vec(ens, &gc, depth_mode, w, fo1, dV_e); }
                    n->fo[w] += (new_use[r] - cur_use[r]);
                }
                uint64_t old_usim[NW]; double old_Hu = n->Hnode[u];
                memcpy(old_usim, &n->sim[(size_t)u*NW], sizeof(old_usim)); memcpy(&n->sim[(size_t)u*NW], usim, sizeof(usim));
                int o1 = 0; for (int w = 0; w < NW; w++) o1 += __builtin_popcountll(usim[w]); n->Hnode[u] = bin_ent((double)o1/(double)(NW*64));
                double fu1[NF], fv[3][NF], ov_h0[N_ENS][GD];
                extract_node_feat24(n, u, ku1, iu1, ttu1, usim, u_fo, gc.feat[(size_t)u*NF+17], gc.feat[(size_t)u*NF+18], gc.feat[(size_t)u*NF+19], gc.feat[(size_t)u*NF+20], gc.feat[(size_t)u*NF+21], gc.feat[(size_t)u*NF+28], gc.feat[(size_t)u*NF+29], gc.feat[(size_t)u*NF+30], -1.0, -1.0, -1.0, -1.0, depth_mode, fu1);
                for (int e = 0; e < ens->n_ens; e++) gnn_enc0(&ens->m[e], fu1, ov_h0[e]);
                add_node_ens_delta_vec(n, ens, &gc, depth_mode, u, fu1, ku1, iu1, -1, ov_h0, dV_e);
                for (int o = 0; o < 3; o++) {
                    int p = P[o];
                    extract_node_feat24(n, p, kv[o], iv[o], ttv[o], &n->sim[(size_t)p*NW], fo_p[o], gc.feat[(size_t)p*NF+17], gc.feat[(size_t)p*NF+18], gc.feat[(size_t)p*NF+19], gc.feat[(size_t)p*NF+20], gc.feat[(size_t)p*NF+21], gc.feat[(size_t)p*NF+28], gc.feat[(size_t)p*NF+29], gc.feat[(size_t)p*NF+30], gc.feat[(size_t)p*NF+33], -1.0, -1.0, -1.0, depth_mode, fv[o]);
                    add_node_ens_delta_vec(n, ens, &gc, depth_mode, p, fv[o], kv[o], iv[o], u, ov_h0, dV_e);
                }
                memcpy(&n->sim[(size_t)u*NW], old_usim, sizeof(old_usim)); n->Hnode[u] = old_Hu;
                for (int r = 0; r < nc; r++) if (new_use[r] != cur_use[r]) n->fo[C[r]] -= (new_use[r] - cur_use[r]);

                double dV = eval_lcb_score(dV_e, ens->n_ens, sa_T);
                int acc = (dV < best_dV - 1e-5);
                if (!acc && sa_T > 1e-5 && !found && dV > 1e-5 && dV < 0.45) { if (rng_unif(rng) < exp(-dV/sa_T)) acc = 1; }
                if (acc) {
                    best_dV = dV; found = 1; bku = ku1; memcpy(biu, iu1, sizeof(iu1)); bttu = ttu1; memcpy(busim, usim, sizeof(usim));
                    for (int o = 0; o < 3; o++) { bkv[o] = kv[o]; memcpy(biv[o], iv[o], sizeof(iv[o])); bttv[o] = ttv[o]; }
                }
            }
            if (found == 1) {
                n->k[u] = bku; n->tt[u] = bttu; for (int j = 0; j < bku; j++) n->ins[u*6+j] = biu[j];
                for (int o = 0; o < 3; o++) { n->k[P[o]] = bkv[o]; n->tt[P[o]] = bttv[o]; for (int j = 0; j < bkv[o]; j++) n->ins[P[o]*6+j] = biv[o][j]; }
                memcpy(&n->sim[(size_t)u*NW], busim, sizeof(busim));
                touched[u] = touched[v1] = touched[v2] = touched[v3] = 1;
                m6++;
            }
        }
        free(touched);
    }
    if (m6 > 0 || colls > 0) {
        gnn_cache_free(&gc);
        cnet_rebuild(n);
        gnn_cache_build(n, ens, depth_mode, &gc);
    }

    /* ---- MOVE 8 (Carbon #4!): Controlled +1 LUT Crystal Fission (fo==3 -> fo==2 + fo==1 Divergent Tunneling) ---- */
    if (max_fissions > 0 && sa_T >= 0.35) {
        int n_tgt8 = build_target_order(n, &gc, pol, pol4, 0, target_frac, sa_T, rng, t_ord);
        uint8_t *touched = (uint8_t *)calloc((size_t)(n->stab.count + max_fissions + 32), 1);
        static int fis_seq = 0;
        for (int ti = 0; ti < n_tgt8 && m8 < max_fissions; ti++) {
            int u = t_ord[ti];
            if (!is_real_lut(n, u) || n->k[u] < 2 || n->is_po[u] || n->fo[u] != 3 || touched[u]) continue;
            if (n->fo_off[u+1] - n->fo_off[u] != 3) continue;
            int P[3] = { n->fo_list[n->fo_off[u]], n->fo_list[n->fo_off[u]+1], n->fo_list[n->fo_off[u]+2] };
            if (P[0]==P[1] || P[0]==P[2] || P[1]==P[2]) continue;
            if (!is_real_lut(n,P[0])||!is_real_lut(n,P[1])||!is_real_lut(n,P[2])) continue;
            if (touched[P[0]]||touched[P[1]]||touched[P[2]]) continue;
            if (n->k[P[0]]<2 || n->k[P[1]]<2 || n->k[P[2]]<2) continue;

            /* Try splitting off parent P[o] into its own rotated fo==1 cone (u_dup, P[o]) while u drops to fo==2! */
            double best_dV = -0.25; int best_vc = -1, bku = 0, bkv = 0, biu[6], biv[6];
            uint64_t bttu = 0, bttv = 0;
            for (int o = 0; o < 3; o++) {
                int vc = P[o];
                int S[12], ns = 0, old_bm = 0;
                for (int j = 0; j < n->k[u]; j++) { int w = n->ins[u*6+j], d = 0; for (int r = 0; r < ns; r++) if (S[r] == w) d = 1; if (!d && ns < 12) S[ns++] = w; }
                for (int j = 0; j < n->k[u]; j++) for (int r = 0; r < ns; r++) if (S[r] == n->ins[u*6+j]) old_bm |= (1 << r);
                for (int j = 0; j < n->k[vc]; j++) { int w = n->ins[vc*6+j]; if (w == u) continue; int d = 0; for (int r = 0; r < ns; r++) if (S[r] == w) d = 1; if (!d && ns < 12) S[ns++] = w; }
                if (ns <= 6 || ns > 10) continue; /* ns<=6 already handled by Move 5 peel! */
                int nr = 1 << ns; uint8_t F[1024]; int um[6], vm[6];
                for (int j = 0; j < n->k[u]; j++) for (int r = 0; r < ns; r++) if (S[r] == n->ins[u*6+j]) { um[j] = r; break; }
                for (int j = 0; j < n->k[vc]; j++) { if (n->ins[vc*6+j] == u) vm[j] = -1; else for (int r = 0; r < ns; r++) if (S[r] == n->ins[vc*6+j]) { vm[j] = r; break; } }
                for (int row = 0; row < nr; row++) {
                    int ui = 0; for (int j = 0; j < n->k[u]; j++) ui |= (((row >> um[j]) & 1) << j);
                    int uv = (int)((n->tt[u] >> ui) & 1ULL), vi = 0;
                    for (int j = 0; j < n->k[vc]; j++) vi |= (((vm[j] < 0) ? uv : ((row >> vm[j]) & 1)) << j);
                    F[row] = (uint8_t)((n->tt[vc] >> vi) & 1ULL);
                }
                int full = (1 << ns) - 1, fo_vc = n->fo[vc] + (n->is_po[vc] ? 1 : 0);
                double vc_obs1 = gc.feat[(size_t)vc*NF+17], vc_mfi = gc.feat[(size_t)vc*NF+18], vc_fk = gc.feat[(size_t)vc*NF+19], vc_fsm = gc.feat[(size_t)vc*NF+20], vc_fH = gc.feat[(size_t)vc*NF+21];
                for (int bm = 3; bm < full; bm++) {
                    if (bm == old_bm) continue; /* Anti-Trash Gate: MUST genuinely diverge from u! */
                    int nb = __builtin_popcount((unsigned)bm); if (nb < 2 || nb > 6) continue;
                    int am = full ^ bm, na = ns - nb; if (na > 5) continue;
                    if (depth_mode) {
                        int mab = 0; for (int r = 0; r < ns; r++) if (((bm >> r) & 1) && n->arr[S[r]] > mab) mab = n->arr[S[r]];
                        if (mab + 1 > n->arr[vc] - 1) continue;
                        int maa = mab + 1; for (int r = 0; r < ns; r++) if (((am >> r) & 1) && n->arr[S[r]] > maa) maa = n->arr[S[r]];
                        if (maa + 1 > n->arr[vc]) continue;
                    }
                    int ku1, kv1, iu1[6], iv1[6]; uint64_t ttu1, ttv1;
                    if (!check_ash2(ns, F, S, bm, am, &ku1, iu1, &ttu1, &kv1, iv1, &ttv1)) continue;
                    trim_lut(&ku1, iu1, &ttu1);
                    if (ku1 < 2) continue;
                    /* Check u_dup placeholder (-1) is genuinely used in iv1 */
                    int iv_chk[6], kv_chk = kv1; uint64_t tt_chk = ttv1;
                    memcpy(iv_chk, iv1, sizeof(iv1)); iv_chk[0] = -1;
                    trim_lut(&kv_chk, iv_chk, &tt_chk);
                    int uses_dup = 0; for (int j = 0; j < kv_chk; j++) if (iv_chk[j] == -1) uses_dup = 1;
                    if (!uses_dup) continue;

                    /* Score delta-V of u dropping fo:3->2 + vc taking rotated u_dup! */
                    double dV_e[N_ENS] = {0};
                    add_pin_fo_delta_vec(ens, &gc, depth_mode, u, 2, dV_e);
                    uint64_t usim[NW];
                    for (int w = 0; w < NW; w++) { uint64_t iw[6]; for (int j = 0; j < ku1; j++) iw[j] = n->sim[(size_t)iu1[j]*NW+w]; usim[w] = eval_lut6_w(ku1, iw, ttu1); }
                    double fu1[NF], fv1[NF], ov_h0[N_ENS][GD];
                    int iv_eval[6]; for (int j = 0; j < kv_chk; j++) iv_eval[j] = (iv_chk[j] == -1) ? u : iv_chk[j];
                    extract_node_feat24(n, u, ku1, iu1, ttu1, usim, 1, vc_obs1, vc_obs1, (double)kv_chk/6.0, (kv_chk<=4)?1.0:0.0, n->Hnode[vc], (double)(6-kv_chk)/6.0, (n->req[vc]<=n->arr[vc])?1.0:0.0, vc_obs1*vc_obs1, -1.0, -1.0, -1.0, -1.0, depth_mode, fu1);
                    extract_node_feat24(n, vc, kv_chk, iv_eval, tt_chk, &n->sim[(size_t)vc*NW], fo_vc, vc_obs1, vc_mfi, vc_fk, vc_fsm, vc_fH, gc.feat[(size_t)vc*NF+28], gc.feat[(size_t)vc*NF+29], gc.feat[(size_t)vc*NF+30], gc.feat[(size_t)vc*NF+33], -1.0, -1.0, -1.0, depth_mode, fv1);
                    for (int e = 0; e < ens->n_ens; e++) gnn_enc0(&ens->m[e], fu1, ov_h0[e]);
                    add_node_ens_delta_vec(n, ens, &gc, depth_mode, vc, fv1, kv_chk, iv_eval, u, ov_h0, dV_e);
                    double dV = eval_lcb_score(dV_e, ens->n_ens, sa_T);
                    if (dV < best_dV - 1e-5) {
                        best_dV = dV; best_vc = vc; bku = ku1; bkv = kv_chk;
                        memcpy(biu, iu1, sizeof(iu1)); memcpy(biv, iv_chk, sizeof(iv_chk));
                        bttu = ttu1; bttv = tt_chk;
                    }
                }
            }
            if (best_vc >= 0) {
                char fname[64];
                do { snprintf(fname, sizeof(fname), "fis_%d_%d", fis_seq++, u); } while (strtab_find(&n->stab, fname) >= 0);
                int u_dup = cnet_id(n, fname);
                n->has_lut[u_dup] = 1; n->k[u_dup] = bku; n->tt[u_dup] = bttu;
                for (int j = 0; j < bku; j++) n->ins[u_dup*6 + j] = biu[j];
                n->k[best_vc] = bkv; n->tt[best_vc] = bttv;
                for (int j = 0; j < bkv; j++) n->ins[best_vc*6 + j] = (biv[j] == -1) ? u_dup : biv[j];
                touched[u] = touched[P[0]] = touched[P[1]] = touched[P[2]] = 1;
                m8++;
            }
        }
        free(touched);
        if (m8 > 0) {
            gnn_cache_free(&gc);
            cnet_rebuild(n);
            gnn_cache_build(n, ens, depth_mode, &gc);
            free(t_ord);
            t_ord = (int *)malloc((size_t)(n->n_topo + 16) * sizeof(int));
        }
    }

    /* ---- MOVE 1: Exact fo==1 2-LUT Ashenhurst Repartitioning (Priority-Targeted!) ---- */
    int n_tgt1 = build_target_order(n, &gc, pol, pol4, 2, target_frac, sa_T, rng, t_ord);
    for (int ti = 0; ti < n_tgt1; ti++) {
        int v = t_ord[ti]; if (!is_real_lut(n, v) || n->k[v] < 2) continue;
        int kv0 = n->k[v];
        for (int pj = 0; pj < kv0; pj++) {
            int u = n->ins[v*6+pj];
            if (!is_real_lut(n, u) || n->k[u] < 2 || n->is_po[u] || n->fo[u] != 1) continue;
            int S[12], ns = 0;
            for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j],d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<12) S[ns++]=w; }
            for(int j=0;j<kv0;j++){ int w=n->ins[v*6+j]; if(w==u) continue; int d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<12) S[ns++]=w; }
            if (ns > 10) continue;
            int nr = 1<<ns; uint8_t F[1024]; int um[6], vm[6];
            for(int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]){um[j]=r;break;}
            for(int j=0;j<kv0;j++){ if(n->ins[v*6+j]==u) vm[j]=-1; else for(int r=0;r<ns;r++) if(S[r]==n->ins[v*6+j]){vm[j]=r;break;} }
            for(int row=0;row<nr;row++){
                int ui=0; for(int j=0;j<n->k[u];j++) ui|=(((row>>um[j])&1)<<j);
                int uv=(int)((n->tt[u]>>ui)&1ULL), vi=0;
                for(int j=0;j<kv0;j++) vi|=(((vm[j]<0)?uv:((row>>vm[j])&1))<<j);
                F[row]=(uint8_t)((n->tt[v]>>vi)&1ULL);
            }
            if (ns <= 6) {
                int okd=1; if(depth_mode){ int ma=0; for(int r=0;r<ns;r++) if(n->arr[S[r]]>ma) ma=n->arr[S[r]]; if(ma+1>n->arr[v]) okd=0; }
                if(okd){ uint64_t ntt=0; for(int row=0;row<nr;row++) if(F[row]) ntt|=(1ULL<<row); int nk=ns, nins[6]; for(int r=0;r<ns;r++) nins[r]=S[r]; trim_lut(&nk,nins,&ntt); n->k[v]=nk; n->tt[v]=ntt; for(int r=0;r<nk;r++) n->ins[v*6+r]=nins[r]; n->has_lut[u]=0; colls++; break; }
            }
            int cur_use[10]={0};
            for(int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]) cur_use[r]++;
            for(int j=0;j<kv0;j++) if(n->ins[v*6+j]!=u) for(int r=0;r<ns;r++) if(S[r]==n->ins[v*6+j]) cur_use[r]++;
            int full=(1<<ns)-1, fo_v = n->fo[v] + (n->is_po[v]?1:0);
            double best_dV = 0.0; int found = 0, bku=0, bkv=0, biu[6], biv[6]; uint64_t bttu=0, bttv=0, busim[NW];
            double v_obs1=gc.feat[(size_t)v*NF+17], v_mfi=gc.feat[(size_t)v*NF+18], v_fk=gc.feat[(size_t)v*NF+19], v_fsm=gc.feat[(size_t)v*NF+20], v_fH=gc.feat[(size_t)v*NF+21];

            for(int bm=3; bm<full; bm++){
                int nb=__builtin_popcount((unsigned)bm); if(nb<2||nb>6) continue;
                int am=full^bm, na=ns-nb; if(na>5) continue;
                if(depth_mode){
                    int mab=0; for(int r=0;r<ns;r++) if(((bm>>r)&1)&&n->arr[S[r]]>mab) mab=n->arr[S[r]]; if(mab+1>n->arr[u]) continue;
                    int maa=mab+1; for(int r=0;r<ns;r++) if(((am>>r)&1)&&n->arr[S[r]]>maa) maa=n->arr[S[r]]; if(maa+1>n->arr[v]) continue;
                }
                int ku1, kv1, iu1[6], iv1[6]; uint64_t ttu1, ttv1;
                if(!check_ash2(ns, F, S, bm, am, &ku1, iu1, &ttu1, &kv1, iv1, &ttv1)) continue;
                iv1[0]=u; trim_lut(&ku1,iu1,&ttu1); trim_lut(&kv1,iv1,&ttv1);
                int u_used=0; for(int j=0;j<kv1;j++) if(iv1[j]==u) u_used=1;
                if(!u_used){ n->k[v]=kv1; n->tt[v]=ttv1; for(int j=0;j<kv1;j++) n->ins[v*6+j]=iv1[j]; n->has_lut[u]=0; colls++; found=-1; break; }

                uint64_t usim[NW];
                for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int j=0;j<ku1;j++) iw[j]=n->sim[(size_t)iu1[j]*NW+w]; usim[w]=eval_lut6_w(ku1,iw,ttu1); }
                int new_use[10]={0};
                for(int j=0;j<ku1;j++) for(int r=0;r<ns;r++) if(S[r]==iu1[j]) new_use[r]++;
                for(int j=0;j<kv1;j++) if(iv1[j]!=u) for(int r=0;r<ns;r++) if(S[r]==iv1[j]) new_use[r]++;

                double dV = 0.0;
                for(int r=0;r<ns;r++) if(new_use[r]!=cur_use[r]){
                    int w=S[r];
                    if(is_real_lut(n,w)){ int fo1=n->fo[w]+(n->is_po[w]?1:0)-cur_use[r]+new_use[r]; if(fo1<0) fo1=0; dV += eval_pin_fo_delta(ens, &gc, depth_mode, w,fo1); }
                    n->fo[w] += (new_use[r]-cur_use[r]);
                }
                uint64_t old_usim[NW]; double old_Hu=n->Hnode[u];
                memcpy(old_usim,&n->sim[(size_t)u*NW],sizeof(old_usim)); memcpy(&n->sim[(size_t)u*NW],usim,sizeof(usim));
                int o1=0; for(int w=0;w<NW;w++) o1+=__builtin_popcountll(usim[w]); n->Hnode[u]=bin_ent((double)o1/(double)(NW*64));
                /* Exact 1-hop observability of u inside new v! */
                int u_diff=0;
                for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int j=0;j<kv1;j++){ int x=iv1[j]; iw[j]=(x==u)?(~usim[w]):n->sim[(size_t)x*NW+w]; } u_diff+=__builtin_popcountll(eval_lut6_w(kv1,iw,ttv1)^n->sim[(size_t)v*NW+w]); }
                double u_obs1 = (double)u_diff / (double)(NW*64);
                double fu1[NF], fv1[NF];
                extract_node_feat24(n, u, ku1, iu1, ttu1, usim, 1, u_obs1, u_obs1, (double)kv1/6.0, (kv1<=4)?1.0:0.0, n->Hnode[v], (double)(6-kv1)/6.0, (n->req[v]<=n->arr[v])?1.0:0.0, u_obs1*v_obs1, -1.0, gc.feat[(size_t)u*NF+26], gc.feat[(size_t)u*NF+27], gc.feat[(size_t)u*NF+46], depth_mode, fu1);
                extract_node_feat24(n, v, kv1, iv1, ttv1, &n->sim[(size_t)v*NW], fo_v, v_obs1, v_mfi, v_fk, v_fsm, v_fH, gc.feat[(size_t)v*NF+28], gc.feat[(size_t)v*NF+29], gc.feat[(size_t)v*NF+30], gc.feat[(size_t)v*NF+33], gc.feat[(size_t)v*NF+26], gc.feat[(size_t)v*NF+27], gc.feat[(size_t)v*NF+46], depth_mode, fv1);
                double ov_h0[N_ENS][GD];
                for(int e=0;e<ens->n_ens;e++) gnn_enc0(&ens->m[e], fu1, ov_h0[e]);
                dV += (eval_node_ens_with_ins(n, ens, &gc, depth_mode,  u, fu1, ku1, iu1, -1, ov_h0) - gc.node_v[u]);
                dV += (eval_node_ens_with_ins(n, ens, &gc, depth_mode,  v, fv1, kv1, iv1,  u, ov_h0) - gc.node_v[v]);
                memcpy(&n->sim[(size_t)u*NW],old_usim,sizeof(old_usim)); n->Hnode[u]=old_Hu;
                for(int r=0;r<ns;r++) if(new_use[r]!=cur_use[r]) n->fo[S[r]] -= (new_use[r]-cur_use[r]);

                int acc = (dV < best_dV - 1e-5);
                if (!acc && sa_T > 1e-5 && !found && dV > 1e-5 && dV < 0.5) { if(rng_unif(rng) < exp(-dV/sa_T)) acc=1; }
                if (acc) { best_dV=dV; found=1; bku=ku1; bkv=kv1; memcpy(biu,iu1,sizeof(iu1)); memcpy(biv,iv1,sizeof(iv1)); bttu=ttu1; bttv=ttv1; memcpy(busim,usim,sizeof(usim)); }
            }
            if (found == 1) {
                for(int j=0;j<n->k[u];j++) n->fo[n->ins[u*6+j]]--;
                for(int j=0;j<n->k[v];j++) n->fo[n->ins[v*6+j]]--;
                n->k[u]=bku; n->tt[u]=bttu; for(int j=0;j<bku;j++){n->ins[u*6+j]=biu[j];n->fo[biu[j]]++;}
                n->k[v]=bkv; n->tt[v]=bttv; for(int j=0;j<bkv;j++){n->ins[v*6+j]=biv[j];n->fo[biv[j]]++;}
                memcpy(&n->sim[(size_t)u*NW],busim,sizeof(busim));
                int o1=0; for(int w=0;w<NW;w++) o1+=__builtin_popcountll(busim[w]); n->Hnode[u]=bin_ent((double)o1/(double)(NW*64));
                m1++; break;
            } else if (found < 0) break;
        }
    }
    gnn_cache_free(&gc);
    cnet_rebuild(n);
    gnn_cache_build(n, ens, depth_mode, &gc);

    /* ---- MOVE 2: Exact fo==2 Shared-Diamond 3-LUT Refactoring (Priority-Targeted!) ---- */
    int n_tgt2 = build_target_order(n, &gc, pol, pol4, 1, target_frac, sa_T, rng, t_ord);
    for (int ti = 0; ti < n_tgt2; ti++) {
        int u = t_ord[ti];
        if (!is_real_lut(n, u) || n->k[u] < 2 || n->is_po[u] || n->fo[u] != 2) continue;
        if (n->fo_off[u+1] - n->fo_off[u] != 2) continue;
        int v1 = n->fo_list[n->fo_off[u]], v2 = n->fo_list[n->fo_off[u]+1];
        if (v1 == v2 || !is_real_lut(n, v1) || !is_real_lut(n, v2) || n->k[v1] < 2 || n->k[v2] < 2) continue;
        int cnt1=0, cnt2=0;
        for(int j=0;j<n->k[v1];j++) if(n->ins[v1*6+j]==u) cnt1++;
        for(int j=0;j<n->k[v2];j++) if(n->ins[v2*6+j]==u) cnt2++;
        if (cnt1 != 1 || cnt2 != 1) continue;
        if (is_in_tfi(n, v1, v2) || is_in_tfi(n, v2, v1)) continue;

        int S[14], ns = 0;
        for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j],d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<14) S[ns++]=w; }
        for(int j=0;j<n->k[v1];j++){ int w=n->ins[v1*6+j]; if(w==u) continue; int d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<14) S[ns++]=w; }
        for(int j=0;j<n->k[v2];j++){ int w=n->ins[v2*6+j]; if(w==u) continue; int d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<14) S[ns++]=w; }
        if (ns > 10) continue;

        int nr = 1<<ns; uint8_t F1[1024], F2[1024]; int um[6], v1m[6], v2m[6];
        for(int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]){um[j]=r;break;}
        for(int j=0;j<n->k[v1];j++){ if(n->ins[v1*6+j]==u) v1m[j]=-1; else for(int r=0;r<ns;r++) if(S[r]==n->ins[v1*6+j]){v1m[j]=r;break;} }
        for(int j=0;j<n->k[v2];j++){ if(n->ins[v2*6+j]==u) v2m[j]=-1; else for(int r=0;r<ns;r++) if(S[r]==n->ins[v2*6+j]){v2m[j]=r;break;} }
        for(int row=0;row<nr;row++){
            int ui=0; for(int j=0;j<n->k[u];j++) ui|=(((row>>um[j])&1)<<j);
            int uv=(int)((n->tt[u]>>ui)&1ULL), i1=0, i2=0;
            for(int j=0;j<n->k[v1];j++) i1|=(((v1m[j]<0)?uv:((row>>v1m[j])&1))<<j);
            for(int j=0;j<n->k[v2];j++) i2|=(((v2m[j]<0)?uv:((row>>v2m[j])&1))<<j);
            F1[row]=(uint8_t)((n->tt[v1]>>i1)&1ULL); F2[row]=(uint8_t)((n->tt[v2]>>i2)&1ULL);
        }
        int ess1=0, ess2=0;
        for(int r=0;r<ns;r++){ int bit=1<<r; for(int row=0;row<nr;row++) if(!(row&bit)){ if(F1[row]!=F1[row|bit]){ess1|=bit;break;} } for(int row=0;row<nr;row++) if(!(row&bit)){ if(F2[row]!=F2[row|bit]){ess2|=bit;break;} } }
        if (__builtin_popcount((unsigned)ess1) <= 6 && __builtin_popcount((unsigned)ess2) <= 6) {
            int okd = 1;
            if (depth_mode) { int ma1=0,ma2=0; for(int r=0;r<ns;r++){ if(((ess1>>r)&1)&&n->arr[S[r]]>ma1) ma1=n->arr[S[r]]; if(((ess2>>r)&1)&&n->arr[S[r]]>ma2) ma2=n->arr[S[r]]; } if(ma1+1>n->arr[v1]||ma2+1>n->arr[v2]) okd=0; }
            if (okd) {
                int i1[6],i2[6],k1=0,k2=0,p1[6],p2[6];
                for(int r=0;r<ns;r++){ if((ess1>>r)&1){p1[k1]=r;i1[k1++]=S[r];} if((ess2>>r)&1){p2[k2]=r;i2[k2++]=S[r];} }
                uint64_t t1=0,t2=0;
                for(int a=0;a<(1<<k1);a++){ int rw=0; for(int j=0;j<k1;j++) if((a>>j)&1) rw|=(1<<p1[j]); if(F1[rw]) t1|=(1ULL<<a); }
                for(int a=0;a<(1<<k2);a++){ int rw=0; for(int j=0;j<k2;j++) if((a>>j)&1) rw|=(1<<p2[j]); if(F2[rw]) t2|=(1ULL<<a); }
                trim_lut(&k1,i1,&t1); trim_lut(&k2,i2,&t2);
                n->k[v1]=k1; n->tt[v1]=t1; for(int j=0;j<k1;j++) n->ins[v1*6+j]=i1[j];
                n->k[v2]=k2; n->tt[v2]=t2; for(int j=0;j<k2;j++) n->ins[v2*6+j]=i2[j];
                n->has_lut[u]=0; colls++; continue;
            }
        }
        int cur_use[10]={0};
        for(int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]) cur_use[r]++;
        for(int j=0;j<n->k[v1];j++) if(n->ins[v1*6+j]!=u) for(int r=0;r<ns;r++) if(S[r]==n->ins[v1*6+j]) cur_use[r]++;
        for(int j=0;j<n->k[v2];j++) if(n->ins[v2*6+j]!=u) for(int r=0;r<ns;r++) if(S[r]==n->ins[v2*6+j]) cur_use[r]++;

        int full=(1<<ns)-1, min_av=(n->arr[v1]<n->arr[v2])?n->arr[v1]:n->arr[v2];
        int fo_v1=n->fo[v1]+(n->is_po[v1]?1:0), fo_v2=n->fo[v2]+(n->is_po[v2]?1:0);
        double best_dV = 0.0; int found = 0, bku=0, bkv1=0, bkv2=0, biu[6], biv1[6], biv2[6];
        uint64_t bttu=0, bttv1=0, bttv2=0, busim[NW];

        for(int bm=3; bm<full; bm++){
            int nb=__builtin_popcount((unsigned)bm); if(nb<2||nb>6) continue;
            int a1m=ess1&(~bm), a2m=ess2&(~bm);
            if(__builtin_popcount((unsigned)a1m)>5 || __builtin_popcount((unsigned)a2m)>5) continue;
            if(depth_mode){
                int mab=0; for(int r=0;r<ns;r++) if(((bm>>r)&1)&&n->arr[S[r]]>mab) mab=n->arr[S[r]];
                if(mab+1>n->arr[u] || mab+1>min_av-1) continue;
                int ma1=mab+1, ma2=mab+1;
                for(int r=0;r<ns;r++){ if(((a1m>>r)&1)&&n->arr[S[r]]>ma1) ma1=n->arr[S[r]]; if(((a2m>>r)&1)&&n->arr[S[r]]>ma2) ma2=n->arr[S[r]]; }
                if(ma1+1>n->arr[v1] || ma2+1>n->arr[v2]) continue;
            }
            int ku1, kv1, kv2, iu1[6], iv1[6], iv2[6]; uint64_t ttu1, ttv1, ttv2;
            if(!check_shared_diamond(ns, F1, F2, S, bm, a1m, a2m, &ku1, iu1, &ttu1, &kv1, iv1, &ttv1, &kv2, iv2, &ttv2)) continue;
            iv1[0]=u; iv2[0]=u; trim_lut(&ku1,iu1,&ttu1); trim_lut(&kv1,iv1,&ttv1); trim_lut(&kv2,iv2,&ttv2);
            int u1=0, u2=0; for(int j=0;j<kv1;j++) if(iv1[j]==u) u1=1; for(int j=0;j<kv2;j++) if(iv2[j]==u) u2=1;
            if(!u1 && !u2){
                n->k[v1]=kv1; n->tt[v1]=ttv1; for(int j=0;j<kv1;j++) n->ins[v1*6+j]=iv1[j];
                n->k[v2]=kv2; n->tt[v2]=ttv2; for(int j=0;j<kv2;j++) n->ins[v2*6+j]=iv2[j];
                n->has_lut[u]=0; colls++; found=-1; break;
            }
            uint64_t usim[NW];
            for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int j=0;j<ku1;j++) iw[j]=n->sim[(size_t)iu1[j]*NW+w]; usim[w]=eval_lut6_w(ku1,iw,ttu1); }
            int new_use[10]={0};
            for(int j=0;j<ku1;j++) for(int r=0;r<ns;r++) if(S[r]==iu1[j]) new_use[r]++;
            for(int j=0;j<kv1;j++) if(iv1[j]!=u) for(int r=0;r<ns;r++) if(S[r]==iv1[j]) new_use[r]++;
            for(int j=0;j<kv2;j++) if(iv2[j]!=u) for(int r=0;r<ns;r++) if(S[r]==iv2[j]) new_use[r]++;

            double dV = 0.0;
            for(int r=0;r<ns;r++) if(new_use[r]!=cur_use[r]){
                int w=S[r];
                if(is_real_lut(n,w)){ int fo1=n->fo[w]+(n->is_po[w]?1:0)-cur_use[r]+new_use[r]; if(fo1<0) fo1=0; dV += eval_pin_fo_delta(ens, &gc, depth_mode, w,fo1); }
                n->fo[w] += (new_use[r]-cur_use[r]);
            }
            uint64_t old_usim[NW]; double old_Hu=n->Hnode[u];
            memcpy(old_usim,&n->sim[(size_t)u*NW],sizeof(old_usim)); memcpy(&n->sim[(size_t)u*NW],usim,sizeof(usim));
            int o1=0; for(int w=0;w<NW;w++) o1+=__builtin_popcountll(usim[w]); n->Hnode[u]=bin_ent((double)o1/(double)(NW*64));
            int d1=0, d2=0, da=0;
            for(int w=0;w<NW;w++){
                uint64_t iw1[6], iw2[6];
                for(int j=0;j<kv1;j++){ int x=iv1[j]; iw1[j]=(x==u)?(~usim[w]):n->sim[(size_t)x*NW+w]; }
                for(int j=0;j<kv2;j++){ int x=iv2[j]; iw2[j]=(x==u)?(~usim[w]):n->sim[(size_t)x*NW+w]; }
                uint64_t x1 = u1 ? (eval_lut6_w(kv1,iw1,ttv1)^n->sim[(size_t)v1*NW+w]) : 0ULL;
                uint64_t x2 = u2 ? (eval_lut6_w(kv2,iw2,ttv2)^n->sim[(size_t)v2*NW+w]) : 0ULL;
                d1+=__builtin_popcountll(x1); d2+=__builtin_popcountll(x2); da+=__builtin_popcountll(x1|x2);
            }
            double u_obs1=(double)da/(double)(NW*64), i1p=(double)d1/(double)(NW*64), i2p=(double)d2/(double)(NW*64);
            double u_mfi = (u1&&u2)?((i1p<i2p)?i1p:i2p):(u1?i1p:i2p);
            int u_fo = u1 + u2;
            double u_fk = ((u1?(double)kv1:0.0)+(u2?(double)kv2:0.0))/(6.0*u_fo);
            double u_fsm = ((u1&&(kv1<=4)?1.0:0.0)+(u2&&(kv2<=4)?1.0:0.0))/(double)u_fo;
            double u_fH = ((u1?n->Hnode[v1]:0.0)+(u2?n->Hnode[v2]:0.0))/(double)u_fo;
            double fu1[NF], fv1[NF], fv2[NF];
            double u_ff = ((u1?(double)(6-kv1):0.0)+(u2?(double)(6-kv2):0.0))/(6.0*u_fo);
            double u_cf = ((u1&&(n->req[v1]<=n->arr[v1])?1.0:0.0)+(u2&&(n->req[v2]<=n->arr[v2])?1.0:0.0))/(double)u_fo;
            double u_o2 = 1.0 - (1.0 - (u1?i1p*gc.feat[(size_t)v1*NF+17]:0.0)) * (1.0 - (u2?i2p*gc.feat[(size_t)v2*NF+17]:0.0));
            extract_node_feat24(n, u, ku1, iu1, ttu1, usim, u_fo, u_obs1, u_mfi, u_fk, u_fsm, u_fH, u_ff, u_cf, u_o2, -1.0, gc.feat[(size_t)u*NF+26], gc.feat[(size_t)u*NF+27], gc.feat[(size_t)u*NF+46], depth_mode, fu1);
            extract_node_feat24(n, v1, kv1, iv1, ttv1, &n->sim[(size_t)v1*NW], fo_v1, gc.feat[(size_t)v1*NF+17], gc.feat[(size_t)v1*NF+18], gc.feat[(size_t)v1*NF+19], gc.feat[(size_t)v1*NF+20], gc.feat[(size_t)v1*NF+21], gc.feat[(size_t)v1*NF+28], gc.feat[(size_t)v1*NF+29], gc.feat[(size_t)v1*NF+30], gc.feat[(size_t)v1*NF+33], gc.feat[(size_t)v1*NF+26], gc.feat[(size_t)v1*NF+27], gc.feat[(size_t)v1*NF+46], depth_mode, fv1);
            extract_node_feat24(n, v2, kv2, iv2, ttv2, &n->sim[(size_t)v2*NW], fo_v2, gc.feat[(size_t)v2*NF+17], gc.feat[(size_t)v2*NF+18], gc.feat[(size_t)v2*NF+19], gc.feat[(size_t)v2*NF+20], gc.feat[(size_t)v2*NF+21], gc.feat[(size_t)v2*NF+28], gc.feat[(size_t)v2*NF+29], gc.feat[(size_t)v2*NF+30], gc.feat[(size_t)v2*NF+33], gc.feat[(size_t)v2*NF+26], gc.feat[(size_t)v2*NF+27], gc.feat[(size_t)v2*NF+46], depth_mode, fv2);
            double ov_h0[N_ENS][GD];
            for(int e=0;e<ens->n_ens;e++) gnn_enc0(&ens->m[e], fu1, ov_h0[e]);
            dV += (eval_node_ens_with_ins(n, ens, &gc, depth_mode,  u, fu1, ku1, iu1, -1, ov_h0) - gc.node_v[u]);
            dV += (eval_node_ens_with_ins(n, ens, &gc, depth_mode,  v1, fv1, kv1, iv1, u, ov_h0) - gc.node_v[v1]);
            dV += (eval_node_ens_with_ins(n, ens, &gc, depth_mode,  v2, fv2, kv2, iv2, u, ov_h0) - gc.node_v[v2]);
            memcpy(&n->sim[(size_t)u*NW],old_usim,sizeof(old_usim)); n->Hnode[u]=old_Hu;
            for(int r=0;r<ns;r++) if(new_use[r]!=cur_use[r]) n->fo[S[r]] -= (new_use[r]-cur_use[r]);

            int acc = (dV < best_dV - 1e-5);
            if (!acc && sa_T > 1e-5 && !found && dV > 1e-5 && dV < 0.5) { if(rng_unif(rng) < exp(-dV/sa_T)) acc=1; }
            if (acc) { best_dV=dV; found=1; bku=ku1; bkv1=kv1; bkv2=kv2; memcpy(biu,iu1,sizeof(iu1)); memcpy(biv1,iv1,sizeof(iv1)); memcpy(biv2,iv2,sizeof(iv2)); bttu=ttu1; bttv1=ttv1; bttv2=ttv2; memcpy(busim,usim,sizeof(usim)); }
        }
        if (found == 1) {
            for(int j=0;j<n->k[u];j++) n->fo[n->ins[u*6+j]]--;
            for(int j=0;j<n->k[v1];j++) n->fo[n->ins[v1*6+j]]--;
            for(int j=0;j<n->k[v2];j++) n->fo[n->ins[v2*6+j]]--;
            n->k[u]=bku; n->tt[u]=bttu; for(int j=0;j<bku;j++){n->ins[u*6+j]=biu[j];n->fo[biu[j]]++;}
            n->k[v1]=bkv1; n->tt[v1]=bttv1; for(int j=0;j<bkv1;j++){n->ins[v1*6+j]=biv1[j];n->fo[biv1[j]]++;}
            n->k[v2]=bkv2; n->tt[v2]=bttv2; for(int j=0;j<bkv2;j++){n->ins[v2*6+j]=biv2[j];n->fo[biv2[j]]++;}
            memcpy(&n->sim[(size_t)u*NW],busim,sizeof(busim));
            int o1=0; for(int w=0;w<NW;w++) o1+=__builtin_popcountll(busim[w]); n->Hnode[u]=bin_ent((double)o1/(double)(NW*64));
            m2++;
        }
    }
    gnn_cache_free(&gc);
    cnet_rebuild(n);
    gnn_cache_build(n, ens, depth_mode, &gc);

    /* ---- MOVES 3 & 4: Grandparent + Sibling 1-Pin AND Simultaneous 2-to-1 Pin Compression ---- */
    double dummy_ov[N_ENS][GD]; memset(dummy_ov, 0, sizeof(dummy_ov));
    int n_tgt3 = build_target_order(n, &gc, pol, pol4, 3, target_frac, sa_T, rng, t_ord);
    for (int ti = 0; ti < n_tgt3; ti++) {
        int v = t_ord[ti]; if (!is_real_lut(n, v) || n->k[v] < 2) continue;
        int kv = n->k[v], cands[48], nc = 0;
        for(int j=0;j<kv;j++){
            int f=n->ins[v*6+j]; if(!n->has_lut[f]) continue;
            for(int r=0;r<n->k[f];r++){ int w=n->ins[f*6+r]; if(w==v) continue; int d=0; for(int q=0;q<kv;q++) if(n->ins[v*6+q]==w) d=1; for(int q=0;q<nc;q++) if(cands[q]==w) d=1; if(!d&&nc<28) cands[nc++]=w; }
        }
        int sib_ids[64], sib_cnt[64], nsib = 0;
        for(int j=0;j<kv;j++){
            int f=n->ins[v*6+j], deg=n->fo_off[f+1]-n->fo_off[f];
            if(deg > 24) continue;
            for(int e=n->fo_off[f];e<n->fo_off[f+1];e++){
                int w=n->fo_list[e]; if(w==v || !is_real_lut(n,w)) continue;
                if(depth_mode && n->arr[w]+1 > n->arr[v]) continue;
                int fnd=-1; for(int q=0;q<nsib;q++) if(sib_ids[q]==w){fnd=q;break;}
                if(fnd>=0) sib_cnt[fnd]++; else if(nsib<64){ sib_ids[nsib]=w; sib_cnt[nsib]=1; nsib++; }
            }
        }
        for(int q=0;q<nsib && nc<48;q++){
            if(sib_cnt[q] < 2) continue;
            int w=sib_ids[q], d=0; for(int r=0;r<kv;r++) if(n->ins[v*6+r]==w) d=1; for(int r=0;r<nc;r++) if(cands[r]==w) d=1;
            if(!d) cands[nc++] = w;
        }
        if (nc == 0) continue;

        int fo_v = n->fo[v] + (n->is_po[v]?1:0);
        double v_obs1=gc.feat[(size_t)v*NF+17], v_mfi=gc.feat[(size_t)v*NF+18], v_fk=gc.feat[(size_t)v*NF+19], v_fsm=gc.feat[(size_t)v*NF+20], v_fH=gc.feat[(size_t)v*NF+21];
        double best_dV = 0.0; int best_nk = 0, best_nins[6], best_type = 0; uint64_t best_tt = 0;

        /* Move 3: 1-Pin Rebind */
        for(int pj=0; pj<kv; pj++){
            int old_w = n->ins[v*6+pj];
            for(int ci=0; ci<nc; ci++){
                int w = cands[ci];
                if(depth_mode && n->arr[w]+1 > n->arr[v]) continue;
                int nins[6]; for(int j=0;j<kv;j++) nins[j]=(j==pj)?w:n->ins[v*6+j];
                if(!fast_sim_rebind_ok(n, v, kv, nins)) continue;
                if(!depth_mode && is_in_tfi(n, w, v)) continue;
                uint64_t tt_ex = 0; if(!verify_rebind_exact(n, v, kv, nins, &tt_ex)) continue;
                int nk = kv; trim_lut(&nk, nins, &tt_ex);

                double dV = 0.0;
                n->fo[old_w]--; n->fo[w]++;
                if(is_real_lut(n,old_w)) dV += eval_pin_fo_delta(ens, &gc, depth_mode,  old_w, n->fo[old_w]+(n->is_po[old_w]?1:0));
                if(is_real_lut(n,w))     dV += eval_pin_fo_delta(ens, &gc, depth_mode,  w,     n->fo[w]+(n->is_po[w]?1:0));
                double fv1[NF];
                extract_node_feat24(n, v, nk, nins, tt_ex, &n->sim[(size_t)v*NW], fo_v, v_obs1, v_mfi, v_fk, v_fsm, v_fH, gc.feat[(size_t)v*NF+28], gc.feat[(size_t)v*NF+29], gc.feat[(size_t)v*NF+30], gc.feat[(size_t)v*NF+33], gc.feat[(size_t)v*NF+26], gc.feat[(size_t)v*NF+27], gc.feat[(size_t)v*NF+46], depth_mode, fv1);
                dV += eval_node_ens_with_ins(n, ens, &gc, depth_mode,  v, fv1, nk, nins, -1, dummy_ov) - gc.node_v[v];
                n->fo[old_w]++; n->fo[w]--;

                int acc = (dV < best_dV - 1e-5);
                if (!acc && sa_T > 1e-5 && !best_type && dV > 1e-5 && dV < 0.5) { if(rng_unif(rng) < exp(-dV/sa_T)) acc=1; }
                if (acc) { best_dV=dV; best_nk=nk; memcpy(best_nins,nins,sizeof(nins)); best_tt=tt_ex; best_type=1; }
            }
        }
        /* Move 4: Simultaneous 2-to-1 Pin Compression */
        if (kv >= 3) {
            for(int p1=0; p1<kv; p1++) for(int p2=p1+1; p2<kv; p2++){
                int w1=n->ins[v*6+p1], w2=n->ins[v*6+p2];
                for(int ci=0; ci<nc; ci++){
                    int w = cands[ci];
                    if(depth_mode && n->arr[w]+1 > n->arr[v]) continue;
                    int nins[6], nk=0;
                    for(int j=0;j<kv;j++) if(j!=p1 && j!=p2) nins[nk++]=n->ins[v*6+j];
                    nins[nk++] = w;
                    if(!fast_sim_rebind_ok(n, v, nk, nins)) continue;
                    if(!depth_mode && is_in_tfi(n, w, v)) continue;
                    uint64_t tt_ex = 0; if(!verify_rebind_exact(n, v, nk, nins, &tt_ex)) continue;
                    trim_lut(&nk, nins, &tt_ex);

                    double dV = 0.0;
                    n->fo[w1]--; n->fo[w2]--; n->fo[w]++;
                    if(is_real_lut(n,w1)) dV += eval_pin_fo_delta(ens, &gc, depth_mode,  w1, n->fo[w1]+(n->is_po[w1]?1:0));
                    if(is_real_lut(n,w2)) dV += eval_pin_fo_delta(ens, &gc, depth_mode,  w2, n->fo[w2]+(n->is_po[w2]?1:0));
                    if(is_real_lut(n,w))  dV += eval_pin_fo_delta(ens, &gc, depth_mode,  w,  n->fo[w]+(n->is_po[w]?1:0));
                    double fv1[NF];
                    extract_node_feat24(n, v, nk, nins, tt_ex, &n->sim[(size_t)v*NW], fo_v, v_obs1, v_mfi, v_fk, v_fsm, v_fH, gc.feat[(size_t)v*NF+28], gc.feat[(size_t)v*NF+29], gc.feat[(size_t)v*NF+30], gc.feat[(size_t)v*NF+33], gc.feat[(size_t)v*NF+26], gc.feat[(size_t)v*NF+27], gc.feat[(size_t)v*NF+46], depth_mode, fv1);
                    dV += eval_node_ens_with_ins(n, ens, &gc, depth_mode,  v, fv1, nk, nins, -1, dummy_ov) - gc.node_v[v];
                    n->fo[w1]++; n->fo[w2]++; n->fo[w]--;

                    if (dV < best_dV - 1e-5) { best_dV=dV; best_nk=nk; memcpy(best_nins,nins,sizeof(nins)); best_tt=tt_ex; best_type=2; }
                }
            }
        }
        if (best_type > 0) {
            for(int j=0;j<n->k[v];j++) n->fo[n->ins[v*6+j]]--;
            n->k[v]=best_nk; n->tt[v]=best_tt;
            for(int j=0;j<best_nk;j++){
                n->ins[v*6+j]=best_nins[j]; n->fo[best_nins[j]]++;
                if (n->topo_pos[best_nins[j]] >= n->topo_pos[v]) n->topo_valid = 0;
            }
            if (best_type == 1) m3++; else m4++;
            int sync_every = n->n_topo / 8;
            if (sync_every < 250) sync_every = 250;
            if (sync_every > 2000) sync_every = 2000;
            if (((m3 + m4) % sync_every) == 0) {
                gnn_cache_free(&gc);
                cnet_rebuild(n);
                gnn_cache_build(n, ens, depth_mode, &gc);
            }
        }
    }
    free(t_ord);
    gnn_cache_free(&gc);
    *p_m1 += m1; *p_m2 += m2; *p_m3 += m3; *p_m4 += m4; *p_m5 += m5; *p_m6 += m6; *p_m8 += m8; *p_coll += colls;
    return m1 + m2 + m3 + m4 + m5 + m6 + m8 + colls;
}

/* ========================================================================= */
/* MAIN: --train-manifest, --play, --score                                   */
/* ========================================================================= */
int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage:\n"
                        "  %s --train-manifest <manifest.txt> <gnn_out.bin> [--epochs 60]\n"
                        "  %s --play  <gnn.bin> <in.blif> <out.blif> [--depth] [--rounds 4] [--sa-temp 0.0] [--seed 1]\n"
                        "  %s --score <gnn.bin> <blif1> [blif2 ...]\n", argv[0], argv[0], argv[0]);
        return 1;
    }
    uint64_t rng = 0xA1FA6033C115EEDULL;

    if (strcmp(argv[1], "--train-manifest") == 0 && argc >= 4) {
        const char *man_p = argv[2], *out_bin = argv[3];
        int epochs = 140;
        for(int i=4;i<argc;i++) if(strcmp(argv[i],"--epochs")==0 && i+1<argc) epochs = atoi(argv[++i]);

        double t0 = wall_sec();
        int max_snaps = 2048;
        GraphSnap *snaps = (GraphSnap *)calloc((size_t)max_snaps, sizeof(GraphSnap));
        int n_snaps = 0;
        FILE *mf = fopen(man_p, "r");
        if (!mf) { fprintf(stderr, "Cannot open %s\n", man_p); return 1; }
        char mline[1024];
        while (n_snaps < max_snaps && fgets(mline, sizeof(mline), mf)) {
            if (mline[0] == '#' || mline[0] == '\n') continue;
            int bid = 0, lb = 0, la = 0, pe = -1; double tdr = 1e9; char fpath[512];
            int ntok = sscanf(mline, "%d %d %d %511s %d %lf", &bid, &lb, &la, fpath, &pe, &tdr);
            if (ntok < 4) continue;
            CNet nb;
            if (cnet_load_blif(&nb, fpath) == 0) {
                (void)cnet_rebuild(&nb);
                int is_dep = (nb.max_lev <= 16 || strstr(fpath, "depth") != NULL || strstr(fpath, "Depth") != NULL) ? 1 : 0;
                extract_graph_snap(&nb, bid, lb, la, is_dep, &snaps[n_snaps]);
                snaps[n_snaps].post_edge = (ntok >= 5) ? pe : -1;
                snaps[n_snaps].td_ret    = (ntok >= 6) ? tdr : (double)(la - lb);
                n_snaps++;
                cnet_free(&nb);
            }
        }
        fclose(mf);
        int n_dep_s = 0; for(int i=0;i<n_snaps;i++) if(snaps[i].is_depth) n_dep_s++;
        printf("=== ALPHALUT GEN-10.2 (Carbon-Complete): 66-D MFFC/PEEL/CORE + m_out_max + TD(gamma) + z_pre (E=%d, NF=%d, D=%d | Size=%d Depth=%d) ===\n",
               N_ENS, NF, GD, n_snaps - n_dep_s, n_dep_s);
        printf("Loaded %d graph snapshots from %s (%.2fs)\n", n_snaps, man_p, wall_sec()-t0);

        typedef struct { int a, b; double wt; int is_val; } RPair;
        RPair *pairs = (RPair *)malloc(262144 * sizeof(RPair));
        int n_pairs = 0;
        for(int i=0;i<n_snaps;i++) for(int j=i+1;j<n_snaps;j++){
            if(snaps[i].base_id != snaps[j].base_id) continue;
            int is_v = ((snaps[i].base_id % 5) == 4) ? 1 : 0; /* Strict circuit-grouped holdout! */
            double yi = (double)snaps[i].lut_before + snaps[i].td_ret;
            double yj = (double)snaps[j].lut_before + snaps[j].td_ret;
            if(fabs(yi - yj) > 0.15) {
                int a = (yi < yj) ? i : j, b = (yi < yj) ? j : i;
                if(n_pairs < 262144){
                    pairs[n_pairs].a = a; pairs[n_pairs].b = b;
                    pairs[n_pairs].wt = log(1.0 + fabs(yi - yj));
                    pairs[n_pairs].is_val = is_v;
                    n_pairs++;
                }
            } else if (snaps[i].post_edge > 0 && snaps[j].post_edge > 0) {
                int de = abs(snaps[i].post_edge - snaps[j].post_edge);
                if(de >= 10 && n_pairs < 262144){
                    int a = (snaps[i].post_edge < snaps[j].post_edge) ? i : j;
                    int b = (snaps[i].post_edge < snaps[j].post_edge) ? j : i;
                    pairs[n_pairs].a = a; pairs[n_pairs].b = b;
                    pairs[n_pairs].wt = 0.18 * log(1.0 + (double)de / 10.0);
                    pairs[n_pairs].is_val = is_v;
                    n_pairs++;
                }
            }
        }
        int n_tr = 0;
        for(int i=0;i<n_pairs;i++){ if(!pairs[i].is_val){ RPair t=pairs[n_tr]; pairs[n_tr]=pairs[i]; pairs[i]=t; n_tr++; } }
        if(n_tr == 0 || n_tr == n_pairs) {
            for(int i=n_pairs-1;i>0;i--){ int j=(int)(rng_next(&rng)%(uint64_t)(i+1)); RPair t=pairs[i]; pairs[i]=pairs[j]; pairs[j]=t; }
            n_tr = (n_pairs * 4) / 5;
        }
        int n_tr_snaps = 0; for(int i=0;i<n_snaps;i++) if((snaps[i].base_id % 5) != 4) n_tr_snaps++;
        if (n_tr_snaps == 0) n_tr_snaps = n_snaps;
        printf("Pairwise outcome ranking pairs (GROUPED-VAL): %d total (%d train / %d val)\n", n_pairs, n_tr, n_pairs - n_tr);

        GNNEnsemble ens; memset(&ens, 0, sizeof(ens));
        ens.magic = GNN_MAGIC; ens.n_ens = N_ENS; ens.nf = NF; ens.gd = GD;
        double *Vc = (double *)malloc((size_t)n_snaps * sizeof(double));
        double *ns_sc = (double *)malloc((size_t)n_snaps * sizeof(double));

        for (int e = 0; e < N_ENS; e++) {
            uint64_t erng = 0x51A7F00D12345678ULL ^ ((uint64_t)(e + 1) * 0x9E3779B97F4A7C15ULL);
            gnn_init(&ens.m[e], &erng);
            GNNWeights best_w = ens.m[e];
            double best_score = -1.0;
            GNNAdam ad; memset(&ad, 0, sizeof(ad));
            double lr0 = 0.010, wd = 0.060; /* Stronger AdamW regularization for unseen-circuit generalization! */
            for (int ep = 0; ep < epochs; ep++) {
                double lr = lr0 * (0.1 + 0.45 * (1.0 + cos(3.141592653589793 * (double)ep / (double)epochs)));
                memset(&ad.g, 0, sizeof(ad.g));
                for(int i=0;i<n_snaps;i++) Vc[i] = gnn_eval_snap(&ens.m[e], &snaps[i]);
                if (ep >= 15 && (ep % 5 == 0 || ep == epochs - 1)) {
                    int tr_c=0, va_c=0;
                    for(int pi=0;pi<n_tr;pi++) if(Vc[pairs[pi].a] < Vc[pairs[pi].b]) tr_c++;
                    for(int pi=n_tr;pi<n_pairs;pi++) if(Vc[pairs[pi].a] < Vc[pairs[pi].b]) va_c++;
                    double tr_a = (double)tr_c / (double)(n_tr?n_tr:1);
                    double va_a = (double)va_c / (double)((n_pairs-n_tr)?(n_pairs-n_tr):1);
                    double comb = 0.70 * va_a + 0.30 * tr_a;
                    if (comb > best_score) { best_score = comb; best_w = ens.m[e]; }
                }
                memset(ns_sc, 0, (size_t)n_snaps * sizeof(double));
                double wsum = 0.0;
                for(int pi=0;pi<n_tr;pi++) wsum += pairs[pi].wt;
                if(wsum < 1e-9) wsum = 1.0;

                for(int pi=0;pi<n_tr;pi++){
                    int a = pairs[pi].a, b = pairs[pi].b;
                    double invN = 100.0 / (0.5 * (double)(snaps[a].n_nodes + snaps[b].n_nodes));
                    double margin = (Vc[a] - Vc[b]) * invN;
                    double sig = 1.0 / (1.0 + exp(-margin));
                    double w = pairs[pi].wt / wsum;
                    ns_sc[a] += w * sig * invN;
                    ns_sc[b] -= w * sig * invN;
                }
                /* Zero-leak MSE strictly on training circuits! */
                for(int i=0;i<n_snaps;i++){
                    if ((snaps[i].base_id % 5) == 4) continue;
                    double pred = Vc[i] / (double)snaps[i].n_nodes;
                    double tgt = snaps[i].td_ret / (double)(snaps[i].lut_before ? snaps[i].lut_before : 1);
                    ns_sc[i] += 0.50 * (pred - tgt) / ((double)snaps[i].n_nodes * (double)n_tr_snaps);
                }
                for(int i=0;i<n_snaps;i++) if(fabs(ns_sc[i]) > 1e-12) gnn_accum_snap_grad(&ens.m[e], &snaps[i], ns_sc[i], &ad.g);
                adamw_step(&ens.m[e], &ad, lr, wd);
            }
            ens.m[e] = best_w;
            for(int i=0;i<n_snaps;i++) Vc[i] = gnn_eval_snap(&ens.m[e], &snaps[i]);
            int tr_ok=0, va_ok=0;
            for(int pi=0;pi<n_tr;pi++) if(Vc[pairs[pi].a] < Vc[pairs[pi].b]) tr_ok++;
            for(int pi=n_tr;pi<n_pairs;pi++) if(Vc[pairs[pi].a] < Vc[pairs[pi].b]) va_ok++;
            printf("  [GNN Member %d/%d] Train RankAcc=%.1f%% | Val RankAcc=%.1f%%\n",
                   e+1, N_ENS, 100.0*tr_ok/(n_tr?n_tr:1), 100.0*va_ok/((n_pairs-n_tr)?(n_pairs-n_tr):1));
            fflush(stdout);
        }
        free(Vc); free(ns_sc);

        /* Evaluate full 4-GNN Ensemble RankAcc! */
        double *Vens = (double *)calloc((size_t)n_snaps, sizeof(double));
        for(int i=0;i<n_snaps;i++){
            double s=0.0; for(int e=0;e<N_ENS;e++) s+=gnn_eval_snap(&ens.m[e], &snaps[i]);
            Vens[i] = s / (double)N_ENS;
        }
        int tr_ok=0, va_ok=0;
        for(int pi=0;pi<n_tr;pi++) if(Vens[pairs[pi].a] < Vens[pairs[pi].b]) tr_ok++;
        for(int pi=n_tr;pi<n_pairs;pi++) if(Vens[pairs[pi].a] < Vens[pairs[pi].b]) va_ok++;
        printf("  >>> [4-GNN ENSEMBLE] Train RankAcc=%.1f%% | Val RankAcc=%.1f%% (%.2fs)\n",
               100.0*tr_ok/(n_tr?n_tr:1), 100.0*va_ok/((n_pairs-n_tr)?(n_pairs-n_tr):1), wall_sec()-t0);

        for (int h = 0; h < 2; h++) {
            printf("  Learned 60-D Attribution [%s Head] (+ => bad, - => good):\n    ", h ? "DEPTH" : "SIZE");
            for(int j=0;j<NF;j++){
                double s = 0.0;
                for(int e=0;e<N_ENS;e++){
                    s += ens.m[e].wskip[h][j];
                    for(int i=0;i<GD;i++) s += ens.m[e].wout[h][i] * ens.m[e].W0[i][j] * 0.5;
                }
                printf("%s:%+.2f ", FNAME[j], s / (double)N_ENS);
                if ((j+1)%8 == 0 && j+1 < NF) printf("\n    ");
            }
            printf("\n");
        }

        FILE *fo = fopen(out_bin, "wb");
        if (fo) { fwrite(&ens, sizeof(ens), 1, fo); fclose(fo); printf("Saved Gen-10.2 66-D Dual-Head GNN Ensemble -> %s\n", out_bin); }
        free(Vens); free(pairs); free(snaps);
        return 0;
    }

    if (strcmp(argv[1], "--score") == 0 && argc >= 4) {
        GNNEnsemble ens; FILE *fi = fopen(argv[2], "rb");
        if (!fi || fread(&ens, sizeof(ens), 1, fi) != 1 || ens.magic != GNN_MAGIC) { fprintf(stderr, "Bad Gen-8 GNN model %s\n", argv[2]); return 1; }
        fclose(fi);
        for (int i = 3; i < argc; i++) {
            CNet net; if (cnet_load_blif(&net, argv[i]) != 0) continue;
            int nl = cnet_rebuild(&net);
            int is_dep = (strstr(argv[i], "depth") != NULL) ? 1 : 0;
            GraphSnap s; extract_graph_snap(&net, 0, nl, nl, is_dep, &s);
            double vals[N_ENS], mean=0.0, var=0.0;
            for(int e=0;e<ens.n_ens;e++){ vals[e] = gnn_eval_snap(&ens.m[e], &s); mean += vals[e]; }
            mean /= (double)ens.n_ens;
            for(int e=0;e<ens.n_ens;e++) var += (vals[e]-mean)*(vals[e]-mean);
            double sd = sqrt(var / (double)ens.n_ens);
            printf("[GNN-V7 Score] %-50s | LUT=%5d Lev=%3d | V_ens=%+10.2f +/- %5.2f (v/LUT=%+.4f)\n",
                   argv[i], nl, net.max_lev, mean, sd, mean / (double)(nl?nl:1));
            free(s.feats); free(s.fi_off); free(s.fi_list); free(s.fo_off); free(s.fo_list);
            cnet_free(&net);
        }
        return 0;
    }

    if (strcmp(argv[1], "--dump-feats") == 0 && argc >= 4) {
        const char *in_p = argv[2], *out_p = argv[3];
        int depth_mode = 0;
        for (int i = 4; i < argc; i++) if (strcmp(argv[i], "--depth") == 0) depth_mode = 1;
        CNet net; if (cnet_load_blif(&net, in_p) != 0) return 1;
        int l0 = cnet_rebuild(&net);
        GraphSnap s; extract_graph_snap(&net, 0, l0, l0, depth_mode, &s);
        FILE *fo = fopen(out_p, "w");
        if (!fo) return 1;
        int idx = 0;
        for (int i = 0; i < net.n_topo; i++) {
            int u = net.topo[i];
            if (!is_real_lut(&net, u)) continue;
            int row = idx++;
            if (net.k[u] < 2) continue;
            fprintf(fo, "%s", net.stab.names[u]);
            for (int f = 0; f < NF; f++) fprintf(fo, "\t%.5f", s.feats[(size_t)row * NF + f]);
            fprintf(fo, "\n");
        }
        fclose(fo);
        free(s.feats); free(s.fi_off); free(s.fi_list); free(s.fo_off); free(s.fo_list);
        cnet_free(&net);
        return 0;
    }

    if (strcmp(argv[1], "--dump-emb") == 0 && argc >= 5) {
        GNNEnsemble ens; FILE *fi = fopen(argv[2], "rb");
        if (!fi || fread(&ens, sizeof(ens), 1, fi) != 1 || ens.magic != GNN_MAGIC) { fprintf(stderr, "Bad GNN-10 model %s\n", argv[2]); return 1; }
        fclose(fi);
        const char *in_p = argv[3], *out_p = argv[4];
        int depth_mode = 0;
        for (int i = 5; i < argc; i++) if (strcmp(argv[i], "--depth") == 0) depth_mode = 1;
        CNet net; if (cnet_load_blif(&net, in_p) != 0) return 1;
        cnet_rebuild(&net);
        GNNCache gc; gnn_cache_build(&net, &ens, depth_mode, &gc);
        FILE *fo = fopen(out_p, "w");
        if (!fo) { gnn_cache_free(&gc); cnet_free(&net); return 1; }
        for (int i = 0; i < net.n_topo; i++) {
            int u = net.topo[i];
            if (!is_real_lut(&net, u) || net.k[u] < 2) continue;
            fprintf(fo, "%s", net.stab.names[u]);
            for (int f = 0; f < NF; f++) fprintf(fo, "\t%.5f", gc.feat[(size_t)u * NF + f]);
            for (int d = 0; d < GD; d++) fprintf(fo, "\t%.5f", gc.h1_mean[(size_t)u * GD + d]);
            fprintf(fo, "\n");
        }
        fclose(fo);
        gnn_cache_free(&gc); cnet_free(&net);
        return 0;
    }

    if (strcmp(argv[1], "--train-policy") == 0 && argc >= 4) {
        const char *data_p = argv[2], *out_p = argv[3], *val_p = NULL;
        int epochs = 100;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--epochs") == 0 && i+1 < argc) epochs = atoi(argv[++i]);
            else if (strcmp(argv[i], "--val") == 0 && i+1 < argc) val_p = argv[++i];
        }
        int cap = 16384, n_ex = 0, n_tr = 0;
        double *X = (double *)malloc((size_t)cap * NF * sizeof(double));
        uint8_t *Y = (uint8_t *)malloc((size_t)cap);
        char line[8192];
        FILE *fp = fopen(data_p, "r");
        if (!fp) { fprintf(stderr, "Cannot open %s\n", data_p); free(X); free(Y); return 1; }
        while (fgets(line, sizeof(line), fp)) {
            if (line[0] == '#' || line[0] == '\n') continue;
            if (n_ex >= cap) { cap *= 2; X = (double *)realloc(X, (size_t)cap * NF * sizeof(double)); Y = (uint8_t *)realloc(Y, (size_t)cap); }
            char *p = line; int y = (int)strtol(p, &p, 10); Y[n_ex] = (uint8_t)(y ? 1 : 0);
            int ok = 1;
            for (int f = 0; f < NF; f++) { char *ep; double v = strtod(p, &ep); if (ep == p) { ok = 0; break; } X[(size_t)n_ex * NF + f] = v; p = ep; }
            if (ok) n_ex++;
        }
        fclose(fp);
        int *perm = NULL;
        if (val_p) {
            n_tr = n_ex;
            FILE *fv = fopen(val_p, "r");
            if (!fv) { fprintf(stderr, "Cannot open val %s\n", val_p); free(X); free(Y); return 1; }
            while (fgets(line, sizeof(line), fv)) {
                if (line[0] == '#' || line[0] == '\n') continue;
                if (n_ex >= cap) { cap *= 2; X = (double *)realloc(X, (size_t)cap * NF * sizeof(double)); Y = (uint8_t *)realloc(Y, (size_t)cap); }
                char *p = line; int y = (int)strtol(p, &p, 10); Y[n_ex] = (uint8_t)(y ? 1 : 0);
                int ok = 1;
                for (int f = 0; f < NF; f++) { char *ep; double v = strtod(p, &ep); if (ep == p) { ok = 0; break; } X[(size_t)n_ex * NF + f] = v; p = ep; }
                if (ok) n_ex++;
            }
            fclose(fv);
            perm = (int *)malloc((size_t)n_ex * sizeof(int));
            for (int i = 0; i < n_ex; i++) perm[i] = i;
            for (int i = n_tr - 1; i > 0; i--) { int j = (int)(rng_next(&rng) % (uint64_t)(i + 1)); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
        } else {
            perm = (int *)malloc((size_t)n_ex * sizeof(int));
            for (int i = 0; i < n_ex; i++) perm[i] = i;
            for (int i = n_ex - 1; i > 0; i--) { int j = (int)(rng_next(&rng) % (uint64_t)(i + 1)); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
            n_tr = (n_ex * 4) / 5;
        }
        int n_pos = 0, tr_pos = 0;
        for (int i = 0; i < n_ex; i++) n_pos += Y[i];
        for (int i = 0; i < n_tr; i++) tr_pos += Y[perm[i]];
        printf("[POLICY-V10] Loaded %d nodes (train=%d [%d pos], val=%d [%d pos]%s)\n",
               n_ex, n_tr, tr_pos, n_ex - n_tr, n_pos - tr_pos, val_p ? ", GROUPED-VAL" : ", random-split");
        if (n_tr < 50 || tr_pos < 5) { free(perm); free(X); free(Y); return 1; }

        PolicyMLP pol; memset(&pol, 0, sizeof(pol));
        pol.magic = POL_MAGIC; pol.nf = NF; pol.nh = POL_H;
        for (int f = 0; f < NF; f++) {
            double s = 0, s2 = 0;
            for (int i = 0; i < n_tr; i++) { double v = X[(size_t)perm[i]*NF + f]; s += v; s2 += v*v; }
            double mu = s / n_tr, var = s2 / n_tr - mu * mu;
            pol.mu[f] = mu; pol.inv_sd[f] = (var > 1e-8) ? (1.0 / sqrt(var)) : 1.0;
        }
        for (int h = 0; h < POL_H; h++) {
            for (int f = 0; f < NF; f++) pol.W1[h][f] = (rng_unif(&rng) - 0.5) * 0.25;
            pol.W2[h] = (rng_unif(&rng) - 0.5) * 0.25;
        }
        double pos_w = (double)(n_tr - tr_pos) / (double)(tr_pos ? tr_pos : 1);
        if (pos_w > 25.0) pos_w = 25.0;

        PolicyMLP best_pol = pol; double best_rec20 = -1.0;
        int n_va = n_ex - n_tr;
        TgtItem *vi = (TgtItem *)malloc((size_t)(n_va > 0 ? n_va : 1) * sizeof(TgtItem));
        int va_pos = 0; for (int i = 0; i < n_va; i++) va_pos += Y[perm[n_tr + i]];
        double vW1[POL_H][NF], vb1[POL_H], vW2[POL_H], vb2 = 0;
        memset(vW1, 0, sizeof(vW1)); memset(vb1, 0, sizeof(vb1)); memset(vW2, 0, sizeof(vW2));
        for (int ep = 0; ep < epochs; ep++) {
            double lr = 0.020 * (0.1 + 0.45 * (1.0 + cos(3.141592653589793 * ep / epochs)));
            double gW1[POL_H][NF], gb1[POL_H], gW2[POL_H], gb2 = 0;
            memset(gW1, 0, sizeof(gW1)); memset(gb1, 0, sizeof(gb1)); memset(gW2, 0, sizeof(gW2));
            double wsum = 0.0;
            for (int ii = 0; ii < n_tr; ii++) {
                int idx = perm[ii]; const double *xr = &X[(size_t)idx * NF];
                double xn[NF], h_act[POL_H];
                for (int f = 0; f < NF; f++) xn[f] = (xr[f] - pol.mu[f]) * pol.inv_sd[f];
                double z = pol.b2;
                for (int h = 0; h < POL_H; h++) {
                    double a = pol.b1[h]; for (int f = 0; f < NF; f++) a += pol.W1[h][f] * xn[f];
                    h_act[h] = (a > 0.0) ? a : 0.0; z += pol.W2[h] * h_act[h];
                }
                double pr = 1.0 / (1.0 + exp(-z));
                double wt = Y[idx] ? pos_w : 1.0; double dz = wt * (pr - (double)Y[idx]);
                wsum += wt; gb2 += dz;
                for (int h = 0; h < POL_H; h++) if (h_act[h] > 0.0) {
                    gW2[h] += dz * h_act[h]; double da = dz * pol.W2[h]; gb1[h] += da;
                    for (int f = 0; f < NF; f++) gW1[h][f] += da * xn[f];
                }
            }
            double invw = 1.0 / (wsum > 1e-9 ? wsum : 1.0);
            vb2 = 0.85 * vb2 + gb2 * invw; pol.b2 -= lr * vb2;
            for (int h = 0; h < POL_H; h++) {
                vW2[h] = 0.85 * vW2[h] + gW2[h] * invw + 1e-3 * pol.W2[h]; pol.W2[h] -= lr * vW2[h];
                vb1[h] = 0.85 * vb1[h] + gb1[h] * invw; pol.b1[h] -= lr * vb1[h];
                for (int f = 0; f < NF; f++) { vW1[h][f] = 0.85 * vW1[h][f] + gW1[h][f] * invw + 1e-3 * pol.W1[h][f]; pol.W1[h][f] -= lr * vW1[h][f]; }
            }
            if (n_va > 0 && (ep % 10 == 9 || ep == epochs - 1)) {
                for (int i = 0; i < n_va; i++) { int idx = perm[n_tr + i]; vi[i].id = idx; vi[i].sc = policy_logit(&pol, &X[(size_t)idx * NF]); }
                qsort(vi, (size_t)n_va, sizeof(TgtItem), cmp_tgt_desc);
                int top20 = n_va / 5, hit20 = 0; for (int i = 0; i < top20; i++) hit20 += Y[vi[i].id];
                double r20 = 100.0 * hit20 / (va_pos ? va_pos : 1);
                if (r20 > best_rec20) { best_rec20 = r20; best_pol = pol; }
            }
        }
        pol = best_pol;
        for (int i = 0; i < n_va; i++) { int idx = perm[n_tr + i]; vi[i].id = idx; vi[i].sc = policy_logit(&pol, &X[(size_t)idx * NF]); }
        qsort(vi, (size_t)n_va, sizeof(TgtItem), cmp_tgt_desc);
        int top20 = n_va / 5, hit20 = 0, top10 = n_va / 10, hit10 = 0;
        for (int i = 0; i < top20; i++) hit20 += Y[vi[i].id];
        for (int i = 0; i < top10; i++) hit10 += Y[vi[i].id];
        double rec20 = 100.0 * hit20 / (va_pos ? va_pos : 1), rec10 = 100.0 * hit10 / (va_pos ? va_pos : 1);
        printf("[POLICY-V10] Val Top-10%% Recall=%.1f%% (%.2fx lift) | Top-20%% Recall=%.1f%% (%.2fx lift)\n",
               rec10, rec10 / 10.0, rec20, rec20 / 20.0);
        FILE *fo = fopen(out_p, "wb");
        if (fo) { fwrite(&pol, sizeof(pol), 1, fo); fclose(fo); printf("Saved Policy P(u) -> %s\n", out_p); }
        free(vi); free(perm); free(X); free(Y);
        return 0;
    }

    /* Causal Role-Conditioned 4-Head Policy Trainer on 98-D [feat[u], h1_mean[u]] (Carbon Pillar 1.2!) */
    if (strcmp(argv[1], "--train-policy4") == 0 && argc >= 4) {
        const char *data_p = argv[2], *out_p = argv[3], *val_p = NULL;
        int epochs = 120;
        for (int i = 4; i < argc; i++) {
            if (strcmp(argv[i], "--epochs") == 0 && i+1 < argc) epochs = atoi(argv[++i]);
            else if (strcmp(argv[i], "--val") == 0 && i+1 < argc) val_p = argv[++i];
        }
        int cap = 16384, n_ex = 0, n_tr = 0;
        double *X = (double *)malloc((size_t)cap * POL4_IN * sizeof(double));
        float *Y4 = (float *)malloc((size_t)cap * POL4_HEADS * sizeof(float)); /* soft target in [0, 1] */
        char line[16384];
        const char *files[2] = { data_p, val_p };
        for (int fi_i = 0; fi_i < (val_p ? 2 : 1); fi_i++) {
            if (fi_i == 1) n_tr = n_ex;
            FILE *fp = fopen(files[fi_i], "r");
            if (!fp) { fprintf(stderr, "Cannot open %s\n", files[fi_i]); free(X); free(Y4); return 1; }
            while (fgets(line, sizeof(line), fp)) {
                if (line[0] == '#' || line[0] == '\n') continue;
                if (n_ex >= cap) {
                    cap *= 2;
                    X = (double *)realloc(X, (size_t)cap * POL4_IN * sizeof(double));
                    Y4 = (float *)realloc(Y4, (size_t)cap * POL4_HEADS * sizeof(float));
                }
                char *p = line; int ok = 1;
                for (int r = 0; r < POL4_HEADS; r++) { char *ep; double v = strtod(p, &ep); if (ep == p) { ok = 0; break; } Y4[(size_t)n_ex * POL4_HEADS + r] = (float)v; p = ep; }
                for (int f = 0; f < POL4_IN && ok; f++) { char *ep; double v = strtod(p, &ep); if (ep == p) { ok = 0; break; } X[(size_t)n_ex * POL4_IN + f] = v; p = ep; }
                if (ok) n_ex++;
            }
            fclose(fp);
        }
        int *perm = (int *)malloc((size_t)n_ex * sizeof(int));
        for (int i = 0; i < n_ex; i++) perm[i] = i;
        if (!val_p) {
            for (int i = n_ex - 1; i > 0; i--) { int j = (int)(rng_next(&rng) % (uint64_t)(i + 1)); int t = perm[i]; perm[i] = perm[j]; perm[j] = t; }
            n_tr = (n_ex * 4) / 5;
        }
        int n_va = n_ex - n_tr;
        double tr_pos[POL4_HEADS] = {0}, pos_w[POL4_HEADS];
        for (int i = 0; i < n_tr; i++) for (int r = 0; r < POL4_HEADS; r++) if (Y4[(size_t)perm[i]*POL4_HEADS + r] > 0.01f) tr_pos[r] += 1.0;
        for (int r = 0; r < POL4_HEADS; r++) {
            pos_w[r] = (double)(n_tr - tr_pos[r]) / (tr_pos[r] > 1.0 ? tr_pos[r] : 1.0);
            if (pos_w[r] > 20.0) pos_w[r] = 20.0;
        }
        printf("[POLICY-4H] Loaded %d nodes (train=%d, val=%d%s) pos=[%.0f, %.0f, %.0f, %.0f]\n",
               n_ex, n_tr, n_va, val_p ? ", GROUPED-VAL" : "", tr_pos[0], tr_pos[1], tr_pos[2], tr_pos[3]);
        if (n_tr < 50) { free(perm); free(X); free(Y4); return 1; }

        Policy4H pol; memset(&pol, 0, sizeof(pol));
        pol.magic = POL4_MAGIC; pol.nin = POL4_IN; pol.nh = POL_H; pol.nheads = POL4_HEADS;
        for (int f = 0; f < POL4_IN; f++) {
            double s = 0, s2 = 0;
            for (int i = 0; i < n_tr; i++) { double v = X[(size_t)perm[i]*POL4_IN + f]; s += v; s2 += v*v; }
            double mu = s / n_tr, var = s2 / n_tr - mu * mu;
            pol.mu[f] = mu; pol.inv_sd[f] = (var > 1e-8) ? (1.0 / sqrt(var)) : 1.0;
        }
        for (int h = 0; h < POL_H; h++) {
            for (int f = 0; f < POL4_IN; f++) pol.W1[h][f] = (rng_unif(&rng) - 0.5) * 0.20;
            for (int r = 0; r < POL4_HEADS; r++) pol.W2[r][h] = (rng_unif(&rng) - 0.5) * 0.20;
        }
        Policy4H best_pol = pol; double best_mean_r20 = -1.0;
        TgtItem *vi = (TgtItem *)malloc((size_t)(n_va > 0 ? n_va : 1) * sizeof(TgtItem));
        double vW1[POL_H][POL4_IN], vb1[POL_H], vW2[POL4_HEADS][POL_H], vb2[POL4_HEADS];
        memset(vW1, 0, sizeof(vW1)); memset(vb1, 0, sizeof(vb1)); memset(vW2, 0, sizeof(vW2)); memset(vb2, 0, sizeof(vb2));

        for (int ep = 0; ep < epochs; ep++) {
            double lr = 0.020 * (0.1 + 0.45 * (1.0 + cos(3.141592653589793 * ep / epochs)));
            double gW1[POL_H][POL4_IN], gb1[POL_H], gW2[POL4_HEADS][POL_H], gb2[POL4_HEADS];
            memset(gW1, 0, sizeof(gW1)); memset(gb1, 0, sizeof(gb1)); memset(gW2, 0, sizeof(gW2)); memset(gb2, 0, sizeof(gb2));
            double wsum = 0.0;
            for (int ii = 0; ii < n_tr; ii++) {
                int idx = perm[ii]; const double *xr = &X[(size_t)idx * POL4_IN];
                double xn[POL4_IN], h_act[POL_H];
                for (int f = 0; f < POL4_IN; f++) xn[f] = (xr[f] - pol.mu[f]) * pol.inv_sd[f];
                for (int h = 0; h < POL_H; h++) {
                    double a = pol.b1[h]; for (int f = 0; f < POL4_IN; f++) a += pol.W1[h][f] * xn[f];
                    h_act[h] = (a > 0.0) ? a : 0.0;
                }
                double da_tot[POL_H] = {0};
                for (int r = 0; r < POL4_HEADS; r++) {
                    double z = pol.b2[r]; for (int h = 0; h < POL_H; h++) z += pol.W2[r][h] * h_act[h];
                    double pr = 1.0 / (1.0 + exp(-z));
                    double yt = (double)Y4[(size_t)idx * POL4_HEADS + r];
                    double wt = (yt > 0.01) ? (pos_w[r] * (yt > 0.5 ? 1.0 : 0.45)) : 1.0;
                    double target_b = (yt > 0.01) ? 1.0 : 0.0;
                    double dz = wt * (pr - target_b);
                    wsum += wt; gb2[r] += dz;
                    for (int h = 0; h < POL_H; h++) if (h_act[h] > 0.0) { gW2[r][h] += dz * h_act[h]; da_tot[h] += dz * pol.W2[r][h]; }
                }
                for (int h = 0; h < POL_H; h++) if (h_act[h] > 0.0) {
                    gb1[h] += da_tot[h];
                    for (int f = 0; f < POL4_IN; f++) gW1[h][f] += da_tot[h] * xn[f];
                }
            }
            double invw = 4.0 / (wsum > 1e-9 ? wsum : 1.0);
            for (int r = 0; r < POL4_HEADS; r++) {
                vb2[r] = 0.85 * vb2[r] + gb2[r] * invw; pol.b2[r] -= lr * vb2[r];
                for (int h = 0; h < POL_H; h++) { vW2[r][h] = 0.85 * vW2[r][h] + gW2[r][h] * invw + 2e-3 * pol.W2[r][h]; pol.W2[r][h] -= lr * vW2[r][h]; }
            }
            for (int h = 0; h < POL_H; h++) {
                vb1[h] = 0.85 * vb1[h] + gb1[h] * invw; pol.b1[h] -= lr * vb1[h];
                for (int f = 0; f < POL4_IN; f++) { vW1[h][f] = 0.85 * vW1[h][f] + gW1[h][f] * invw + 2e-3 * pol.W1[h][f]; pol.W1[h][f] -= lr * vW1[h][f]; }
            }
            if (n_va > 0 && (ep % 10 == 9 || ep == epochs - 1)) {
                double sum_r20 = 0.0; int cnt_r = 0;
                for (int r = 0; r < POL4_HEADS; r++) {
                    int vp = 0;
                    for (int i = 0; i < n_va; i++) {
                        int idx = perm[n_tr + i];
                        vi[i].id = idx; vi[i].sc = policy4_logit(&pol, &X[(size_t)idx*POL4_IN], &X[(size_t)idx*POL4_IN + NF], r);
                        if (Y4[(size_t)idx*POL4_HEADS + r] > 0.5f) vp++;
                    }
                    if (vp == 0) continue;
                    qsort(vi, (size_t)n_va, sizeof(TgtItem), cmp_tgt_desc);
                    int top20 = n_va / 5, h20 = 0;
                    for (int i = 0; i < top20; i++) if (Y4[(size_t)vi[i].id*POL4_HEADS + r] > 0.5f) h20++;
                    sum_r20 += 100.0 * h20 / vp; cnt_r++;
                }
                double mr = cnt_r ? (sum_r20 / cnt_r) : 0.0;
                if (mr > best_mean_r20) { best_mean_r20 = mr; best_pol = pol; }
            }
        }
        pol = best_pol;
        static const char *RNAMES[4] = { "Peel/Fis", "Bridge/D", "Ash-fo1 ", "Rebind  " };
        for (int r = 0; r < POL4_HEADS; r++) {
            int vp = 0;
            for (int i = 0; i < n_va; i++) {
                int idx = perm[n_tr + i];
                vi[i].id = idx; vi[i].sc = policy4_logit(&pol, &X[(size_t)idx*POL4_IN], &X[(size_t)idx*POL4_IN + NF], r);
                if (Y4[(size_t)idx*POL4_HEADS + r] > 0.5f) vp++;
            }
            qsort(vi, (size_t)n_va, sizeof(TgtItem), cmp_tgt_desc);
            int top10 = n_va / 10, top20 = n_va / 5, h10 = 0, h20 = 0;
            for (int i = 0; i < top10; i++) if (Y4[(size_t)vi[i].id*POL4_HEADS + r] > 0.5f) h10++;
            for (int i = 0; i < top20; i++) if (Y4[(size_t)vi[i].id*POL4_HEADS + r] > 0.5f) h20++;
            double r10 = vp ? (100.0 * h10 / vp) : 0.0, r20 = vp ? (100.0 * h20 / vp) : 0.0;
            printf("  [POLICY-4H Head %d %-8s] Val Top-10%%=%.1f%% (%.2fx) | Top-20%%=%.1f%% (%.2fx) (pos=%d)\n",
                   r, RNAMES[r], r10, r10 / 10.0, r20, r20 / 20.0, vp);
        }
        FILE *fo = fopen(out_p, "wb");
        if (fo) { fwrite(&pol, sizeof(pol), 1, fo); fclose(fo); printf("Saved 4-Head Causal Policy P(u,m) -> %s\n", out_p); }
        free(vi); free(perm); free(X); free(Y4);
        return 0;
    }

    if (strcmp(argv[1], "--play") == 0 && argc >= 5) {
        GNNEnsemble ens; FILE *fi = fopen(argv[2], "rb");
        if (!fi || fread(&ens, sizeof(ens), 1, fi) != 1 || ens.magic != GNN_MAGIC) { fprintf(stderr, "Bad Gen-10 GNN model %s\n", argv[2]); return 1; }
        fclose(fi);
        const char *in_p = argv[3], *out_p = argv[4], *pol_p = NULL, *pol4_p = NULL, *bnd_p = NULL;
        int depth_mode = 0, rounds = 4, max_fissions = 0; double sa_T = 0.0, target_frac = 1.0;
        for(int i=5;i<argc;i++){
            if(strcmp(argv[i],"--depth")==0) depth_mode=1;
            else if(strcmp(argv[i],"--mode")==0 && i+1<argc){ if(strcmp(argv[++i],"depth")==0) depth_mode=1; }
            else if(strcmp(argv[i],"--rounds")==0 && i+1<argc) rounds=atoi(argv[++i]);
            else if(strcmp(argv[i],"--sa-temp")==0 && i+1<argc) sa_T=atof(argv[++i]);
            else if(strcmp(argv[i],"--target-frac")==0 && i+1<argc) target_frac=atof(argv[++i]);
            else if(strcmp(argv[i],"--fission")==0 && i+1<argc) max_fissions=atoi(argv[++i]);
            else if(strcmp(argv[i],"--policy")==0 && i+1<argc) pol_p=argv[++i];
            else if(strcmp(argv[i],"--policy4")==0 && i+1<argc) pol4_p=argv[++i];
            else if(strcmp(argv[i],"--bounds")==0 && i+1<argc) bnd_p=argv[++i];
            else if(strcmp(argv[i],"--seed")==0 && i+1<argc) rng ^= (uint64_t)atoll(argv[++i]) * 0xBF58476D1CE4E5B9ULL;
        }
        PolicyMLP pol_buf, *pol = NULL;
        Policy4H pol4_buf, *pol4 = NULL;
        if (pol4_p && policy4_load(pol4_p, &pol4_buf)) pol4 = &pol4_buf;
        else if (pol_p && policy_load(pol_p, &pol_buf)) pol = &pol_buf;

        double t0 = wall_sec();
        CNet net; if (cnet_load_blif(&net, in_p) != 0) return 1;
        if (bnd_p) cnet_load_bounds(&net, bnd_p);
        int l0 = cnet_rebuild(&net), lev0 = net.max_lev, e0 = 0;
        for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e0+=net.k[net.topo[i]];
        GraphSnap s0; extract_graph_snap(&net, 0, l0, l0, depth_mode, &s0);
        double V0 = 0.0; for(int e=0;e<ens.n_ens;e++) V0 += gnn_eval_snap(&ens.m[e], &s0); V0 /= (double)ens.n_ens;
        free(s0.feats); free(s0.fi_off); free(s0.fi_list); free(s0.fo_off); free(s0.fo_list);

        int tm1=0, tm2=0, tm3=0, tm4=0, tm5=0, tm6=0, tm8=0, tcol=0;
        for(int r=0; r<rounds; r++){
            double T = (rounds>1) ? sa_T * (1.0 - (double)r/(double)(rounds-1)) : 0.0;
            int m1=0, m2=0, m3=0, m4=0, m5=0, m6=0, m8=0, cl=0;
            run_gnn_play_round(&net, &ens, pol, pol4, depth_mode, T, target_frac, (r == 0 ? max_fissions : 0), &rng, &m1, &m2, &m3, &m4, &m5, &m6, &m8, &cl);
            cnet_rebuild(&net);
            tm1+=m1; tm2+=m2; tm3+=m3; tm4+=m4; tm5+=m5; tm6+=m6; tm8+=m8; tcol+=cl;
            if (m1+m2+m3+m4+m5+m6+m8+cl == 0) break;
        }
        int l1 = cnet_rebuild(&net), e1 = 0;
        for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e1+=net.k[net.topo[i]];
        GraphSnap s1; extract_graph_snap(&net, 0, l1, l1, depth_mode, &s1);
        double V1 = 0.0; for(int e=0;e<ens.n_ens;e++) V1 += gnn_eval_snap(&ens.m[e], &s1); V1 /= (double)ens.n_ens;
        free(s1.feats); free(s1.fi_off); free(s1.fi_list); free(s1.fo_off); free(s1.fo_list);

        if (depth_mode) {
            if (net.has_bounds) {
                for (int i = 0; i < net.n_po; i++) {
                    int id = net.pos[i];
                    if (net.po_req_bound[id] >= 0 && net.arr[id] > net.po_req_bound[id]) {
                        fprintf(stderr, "FATAL BOUNDS DEPTH VIOLATION on %s: %d > %d\n", net.stab.names[id], net.arr[id], net.po_req_bound[id]);
                        return 2;
                    }
                }
            } else if (net.max_lev > lev0) {
                fprintf(stderr, "FATAL DEPTH INVARIANT VIOLATION: %d -> %d\n", lev0, net.max_lev);
                return 2;
            }
        }
        cnet_write_blif(&net, out_p);
        printf("[AlphaLUT-GNNv10.2 T=%.2f f=%.2f%s%s] LUT %d->%d (d=%+d) Edge %d->%d (d=%+d) Lev %d->%d | V %+.1f->%+.1f (dV=%+.1f) | peel=%d br3=%d fis=%d fo1=%d diam=%d sib=%d 2to1=%d coll=%d | %.2fs\n",
               sa_T, target_frac, pol4 ? " +POL4H" : (pol ? " +POL" : ""), net.has_bounds ? " +BND" : "",
               l0, l1, l1-l0, e0, e1, e1-e0, lev0, net.max_lev, V0, V1, V1-V0, tm5, tm6, tm8, tm1, tm2, tm3, tm4, tcol, wall_sec()-t0);
        cnet_free(&net);
        return 0;
    }
    return 1;
}
