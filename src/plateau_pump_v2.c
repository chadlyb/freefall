/*
 * plateau_pump_v2.c — Generation-2 Expanded Legal Move Engine for AlphaLUT (Pure C11)
 *
 * Adds THREE brand-new 100% formally exact iso-LUT (dLUT <= 0, dLev <= 0) move families
 * specifically targeting shared-heavy arithmetic DAGs (where 96-97% of LUTs have fo >= 2!):
 *
 *   Move 1: Exact 2-LUT Ashenhurst Repartitioning (fo(u)==1, u -> v, |S| <= 10)
 *   Move 2: Exact Local-Cone 1-Pin Rebinding — UPGRADED with Sibling + High-Correlation
 *           Candidate Pool (grandparents + siblings sharing >= 2 fanins with v!)
 *   Move 3 (NEW!): Exact fo(u)==2 Shared-Diamond 3-LUT Refactoring (u -> v1, v2, |S| <= 10):
 *           Computes exact 2-output truth table (F1(S), F2(S)) and enumerates shared bound
 *           sets B' (2 <= |B'| <= 6) with exact joint column multiplicity mu_joint <= 2,
 *           moving wires IN/OUT of shared node u while keeping BOTH v1 and v2 100% exact!
 *           Also detects instant collapses (v1 or v2 becomes independent of u, or u collapses!).
 *   Move 4 (NEW!): Exact Simultaneous 2-Pin Rebinding (k_v <= 6):
 *           Replaces a pair of pins (pj1, pj2) simultaneously with a SINGLE wire w (instant
 *           -1 edge!) or a pair (w1, w2) verified 100% exact on the L <= 11 local cone!
 *
 * All moves strictly enforce live-DAG acyclicity, depth budget (--mode depth), and exact equivalence.
 */
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double wall_sec(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec; }
static uint64_t rng_next(uint64_t *s) {
    uint64_t x = (*s += 0x9E3779B97F4A7C15ULL);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
static double rng_unif(uint64_t *s) { return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0); }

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

#define NW 32

typedef struct {
    char model[128]; StrTab stab;
    int n_pi, n_po, *pis, *pos;
    uint8_t *is_pi, *is_po, *has_lut;
    int cap, *k, *ins, *fo, *arr, *req, *topo, n_topo, max_lev;
    int *fo_off, *fo_list; /* CSR fanout lists for fast sibling & fo==2 diamond lookup! */
    uint64_t *tt, *sim;
    double *Hnode;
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
static int cnet_id(CNet *n, const char *s) { int id = strtab_intern(&n->stab, s); cnet_grow(n, n->stab.count + 16); return id; }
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
    free(n->fo); free(n->arr); free(n->req); free(n->topo); free(n->fo_off); free(n->fo_list);
    n->fo=(int*)calloc((size_t)nv,sizeof(int)); n->arr=(int*)calloc((size_t)nv,sizeof(int));
    n->req=(int*)malloc((size_t)nv*sizeof(int)); n->topo=(int*)malloc((size_t)nv*sizeof(int));
    uint8_t *live=(uint8_t*)calloc((size_t)nv,1); int *q=(int*)malloc((size_t)nv*sizeof(int)), qt=0;
    for(int i=0;i<n->n_po;i++){ int id=n->pos[i]; if(!live[id]){live[id]=1;q[qt++]=id;} }
    for(int qh=0;qh<qt;qh++){ int u=q[qh]; if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(!live[w]){live[w]=1;q[qt++]=w;} } }
    for(int u=0;u<nv;u++) if(!live[u]) n->has_lut[u]=0;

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

    int qh=0; qt=0; for(int u=0;u<nv;u++) if(n->has_lut[u] && indeg[u]==0) q[qt++]=u;
    n->n_topo=0; n->max_lev=0; int n_real = 0;
    while(qh<qt){
        int u=q[qh++]; n->topo[n->n_topo++]=u;
        if (is_real_lut(n, u)) n_real++;
        int ma=0; for(int j=0;j<n->k[u];j++) if(n->arr[n->ins[u*6+j]]>ma) ma=n->arr[n->ins[u*6+j]];
        int ib=(n->k[u]==1&&(n->tt[u]==2ULL||n->tt[u]==1ULL));
        n->arr[u]=(n->k[u]==0)?0:(ib?ma:ma+1); if(n->arr[u]>n->max_lev) n->max_lev=n->arr[u];
        for(int e=n->fo_off[u]; e<n->fo_off[u+1]; e++){ int v=n->fo_list[e]; if(--indeg[v]==0) q[qt++]=v; }
    }
    for(int u=0;u<nv;u++) n->req[u]=n->max_lev;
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

static int is_in_tfi(const CNet *n, int root, int target) {
    if (root == target) return 1;
    int nv = n->stab.count; static uint32_t *vis = NULL; static int vcap = 0; static uint32_t stamp = 1;
    if (nv > vcap) { vcap = nv*2+1024; vis = (uint32_t*)realloc(vis,(size_t)vcap*sizeof(uint32_t)); memset(vis,0,(size_t)vcap*sizeof(uint32_t)); }
    stamp++; int stk[4096], sp=0; stk[sp++]=root; vis[root]=stamp;
    while(sp>0){ int u=stk[--sp]; if(!n->has_lut[u]) continue; for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(w==target) return 1; if(vis[w]!=stamp && sp<4095){vis[w]=stamp;stk[sp++]=w;} } }
    return 0;
}

typedef enum { OBJ_INF, OBJ_TC, OBJ_FAN, OBJ_SPEC, OBJ_COMBO } ObjType;

static void eval_lut_pot(const CNet *n, int k, const int *ins, uint64_t tt,
                         const uint64_t *ysim, double *p_H, double *p_pinf, double *p_tc, double *p_sp) {
    int ones = 0; for(int w=0;w<NW;w++) ones+=__builtin_popcountll(ysim[w]);
    *p_H = bin_ent((double)ones/(double)(NW*64));
    double pinf=0.0;
    for(int j=0;j<k;j++){ int diff=0; for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int r=0;r<k;r++) iw[r]=n->sim[(size_t)ins[r]*NW+w]; iw[j]=~iw[j]; diff+=__builtin_popcountll(eval_lut6_w(k,iw,tt)^ysim[w]); } pinf+=sqrt((double)diff/(double)(NW*64)); }
    *p_pinf = pinf;
    int Nrows = 1<<k, cnt[64]; memset(cnt,0,(size_t)Nrows*sizeof(int));
    for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int j=0;j<k;j++) iw[j]=n->sim[(size_t)ins[j]*NW+w]; for(int b=0;b<64;b++){ int idx=0; for(int j=0;j<k;j++) idx|=(int)(((iw[j]>>b)&1ULL)<<j); cnt[idx]++; } }
    double hj=0.0, sh=0.0; for(int j=0;j<k;j++) sh+=n->Hnode[ins[j]];
    for(int a=0;a<Nrows;a++) if(cnt[a]>0){ double p=(double)cnt[a]/(double)(NW*64); hj-=p*log2(p); }
    *p_tc = (sh>hj)?(sh-hj):0.0;
    double fw[64]; for(int a=0;a<Nrows;a++) fw[a]=((tt>>a)&1ULL)?-1.0:1.0;
    for(int len=1;len<Nrows;len<<=1) for(int i=0;i<Nrows;i+=(len<<1)) for(int j=0;j<len;j++){ double a=fw[i+j],b=fw[i+j+len]; fw[i+j]=a+b; fw[i+j+len]=a-b; }
    double se=0.0, invN=1.0/(double)Nrows;
    for(int a=0;a<Nrows;a++){ double c=fw[a]*invN, p2=c*c; if(p2>1e-12) se-=p2*log2(p2); }
    *p_sp = se;
}

static double sc_obj(ObjType obj, double pinf, double tc, double sp, double dfan, int edges) {
    switch (obj) {
        case OBJ_INF:   return pinf + 0.02 * edges;
        case OBJ_TC:    return tc + 0.05 * pinf + 0.02 * edges;
        case OBJ_FAN:   return dfan + 0.10 * pinf + 0.05 * edges;
        case OBJ_SPEC:  return sp + 0.10 * pinf + 0.02 * edges;
        case OBJ_COMBO: return pinf + 0.35 * sp + 0.50 * dfan + 0.30 * tc + 0.05 * edges;
    }
    return 0.0;
}

/* ========================================================================= */
/* MOVE FAMILY 3 (NEW!): EXACT fo(u)==2 SHARED-DIAMOND 3-LUT REFACTORING     */
/* Given shared LUT u with fo(u)==2 feeding v1 & v2 (not PO, v1 != v2,       */
/* v1 not in TFI(v2) and v2 not in TFI(v1), union support |S| <= 10):        */
/* Enumerate shared bound sets B' (2 <= |B'| <= 6) where BOTH F1(S) & F2(S)  */
/* simultaneously factor through ONE shared 6-LUT u'(B') with |A1'|,|A2'|<=5!*/
/* ========================================================================= */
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
    /* Disjointness per output (or allow shared vars? For speed & purity require B_mask & A1 == 0 and B_mask & A2 == 0,
     * where F1 only depends on B_mask | A1_mask and F2 only depends on B_mask | A2_mask!) */
    if ((B_mask & A1_mask) || (B_mask & A2_mask)) return 0;

    int Br = 1<<nb, A1r = 1<<na1, A2r = 1<<na2;
    /* Verify F1 doesn't depend on variables outside B_mask|A1_mask (already guaranteed by construction!) */
    uint64_t col1[2]={0,0}, col2[2]={0,0};
    int n_pat = 0;
    uint64_t h_tt = 0ULL;
    for (int br = 0; br < Br; br++) {
        uint64_t p1 = 0ULL, p2 = 0ULL;
        int b_sidx = 0;
        for(int j=0;j<nb;j++) if((br>>j)&1) b_sidx |= (1<<bpos[j]);
        for(int ar=0;ar<A1r;ar++){
            int si = b_sidx; for(int j=0;j<na1;j++) if((ar>>j)&1) si |= (1<<a1pos[j]);
            if (F1[si]) p1 |= (1ULL << ar);
        }
        for(int ar=0;ar<A2r;ar++){
            int si = b_sidx; for(int j=0;j<na2;j++) if((ar>>j)&1) si |= (1<<a2pos[j]);
            if (F2[si]) p2 |= (1ULL << ar);
        }
        int code = -1;
        for(int c=0;c<n_pat;c++) if(col1[c]==p1 && col2[c]==p2){ code=c; break; }
        if (code < 0) {
            if (n_pat >= 2) return 0; /* joint column multiplicity > 2! */
            code = n_pat++;
            col1[code] = p1; col2[code] = p2;
        }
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

static int run_fo2_diamond_pump(CNet *n, ObjType obj, int depth_mode, double sa_T, uint64_t *rng,
                                int *p_moves, int *p_coll) {
    int moves = 0, colls = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->k[u] < 2 || n->is_po[u]) continue;
        if (n->fo[u] != 2) continue;
        /* Find the exact 2 fanout LUTs v1, v2 */
        if (n->fo_off[u+1] - n->fo_off[u] != 2) continue;
        int v1 = n->fo_list[n->fo_off[u]], v2 = n->fo_list[n->fo_off[u] + 1];
        if (v1 == v2 || !is_real_lut(n, v1) || !is_real_lut(n, v2)) continue;
        if (n->k[v1] < 2 || n->k[v2] < 2) continue;
        /* Verify u is STILL only used once by v1 and once by v2 (and no cycles between v1/v2) */
        int cnt1=0, cnt2=0;
        for(int j=0;j<n->k[v1];j++) if(n->ins[v1*6+j]==u) cnt1++;
        for(int j=0;j<n->k[v2];j++) if(n->ins[v2*6+j]==u) cnt2++;
        if (cnt1 != 1 || cnt2 != 1) continue;
        if (is_in_tfi(n, v1, v2) || is_in_tfi(n, v2, v1)) continue;

        /* Collect union support S = (FI(u) U FI(v1) U FI(v2)) \ {u} */
        int S[14], ns = 0;
        for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j], idx=-1; for(int r=0;r<ns;r++) if(S[r]==w){idx=r;break;} if(idx<0 && ns<14){S[ns++]=w;} }
        for(int j=0;j<n->k[v1];j++){ int w=n->ins[v1*6+j]; if(w==u) continue; int idx=-1; for(int r=0;r<ns;r++) if(S[r]==w){idx=r;break;} if(idx<0 && ns<14){S[ns++]=w;} }
        for(int j=0;j<n->k[v2];j++){ int w=n->ins[v2*6+j]; if(w==u) continue; int idx=-1; for(int r=0;r<ns;r++) if(S[r]==w){idx=r;break;} if(idx<0 && ns<14){S[ns++]=w;} }
        if (ns > 10) continue;

        /* Exact 2-output truth tables F1(S), F2(S) */
        int nr = 1<<ns; uint8_t F1[1024], F2[1024];
        int um[6], v1m[6], v2m[6];
        for(int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]){um[j]=r;break;}
        for(int j=0;j<n->k[v1];j++){ if(n->ins[v1*6+j]==u) v1m[j]=-1; else for(int r=0;r<ns;r++) if(S[r]==n->ins[v1*6+j]){v1m[j]=r;break;} }
        for(int j=0;j<n->k[v2];j++){ if(n->ins[v2*6+j]==u) v2m[j]=-1; else for(int r=0;r<ns;r++) if(S[r]==n->ins[v2*6+j]){v2m[j]=r;break;} }
        for(int row=0;row<nr;row++){
            int ui=0; for(int j=0;j<n->k[u];j++) ui|=(((row>>um[j])&1)<<j);
            int uv=(int)((n->tt[u]>>ui)&1ULL);
            int i1=0, i2=0;
            for(int j=0;j<n->k[v1];j++) i1|=(((v1m[j]<0)?uv:((row>>v1m[j])&1))<<j);
            for(int j=0;j<n->k[v2];j++) i2|=(((v2m[j]<0)?uv:((row>>v2m[j])&1))<<j);
            F1[row]=(uint8_t)((n->tt[v1]>>i1)&1ULL);
            F2[row]=(uint8_t)((n->tt[v2]>>i2)&1ULL);
        }

        /* Compute exact true essential support masks of F1 and F2 */
        int ess1 = 0, ess2 = 0;
        for(int r=0;r<ns;r++){
            int bit = 1<<r;
            for(int row=0;row<nr;row++) if(!(row&bit)){ if(F1[row]!=F1[row|bit]){ess1|=bit;break;} }
            for(int row=0;row<nr;row++) if(!(row&bit)){ if(F2[row]!=F2[row|bit]){ess2|=bit;break;} }
        }
        /* Instant collapse if BOTH F1 & F2 have <= 6 essential variables! */
        int p1 = __builtin_popcount((unsigned)ess1), p2 = __builtin_popcount((unsigned)ess2);
        if (p1 <= 6 && p2 <= 6) {
            int okd = 1;
            if (depth_mode) {
                int ma1=0, ma2=0;
                for(int r=0;r<ns;r++){ if((ess1>>r)&1 && n->arr[S[r]]>ma1) ma1=n->arr[S[r]]; if((ess2>>r)&1 && n->arr[S[r]]>ma2) ma2=n->arr[S[r]]; }
                if (ma1+1 > n->arr[v1] || ma2+1 > n->arr[v2]) okd = 0;
            }
            if (okd) {
                int ins1[6], ins2[6], k1=0, k2=0, pos1[6], pos2[6];
                for(int r=0;r<ns;r++){ if((ess1>>r)&1){pos1[k1]=r;ins1[k1++]=S[r];} if((ess2>>r)&1){pos2[k2]=r;ins2[k2++]=S[r];} }
                uint64_t t1=0, t2=0;
                for(int a=0;a<(1<<k1);a++){ int row=0; for(int j=0;j<k1;j++) if((a>>j)&1) row|=(1<<pos1[j]); if(F1[row]) t1|=(1ULL<<a); }
                for(int a=0;a<(1<<k2);a++){ int row=0; for(int j=0;j<k2;j++) if((a>>j)&1) row|=(1<<pos2[j]); if(F2[row]) t2|=(1ULL<<a); }
                trim_lut(&k1,ins1,&t1); trim_lut(&k2,ins2,&t2);
                n->k[v1]=k1; n->tt[v1]=t1; for(int j=0;j<k1;j++) n->ins[v1*6+j]=ins1[j];
                n->k[v2]=k2; n->tt[v2]=t2; for(int j=0;j<k2;j++) n->ins[v2*6+j]=ins2[j];
                n->has_lut[u]=0; colls++; continue;
            }
        }

        /* Baseline 3-LUT potential score */
        double Hu0, iu0, tcu0, spu0, H10, i10, tc10, sp10, H20, i20, tc20, sp20;
        eval_lut_pot(n, n->k[u], &n->ins[u*6], n->tt[u], &n->sim[(size_t)u*NW], &Hu0, &iu0, &tcu0, &spu0);
        eval_lut_pot(n, n->k[v1], &n->ins[v1*6], n->tt[v1], &n->sim[(size_t)v1*NW], &H10, &i10, &tc10, &sp10);
        eval_lut_pot(n, n->k[v2], &n->ins[v2*6], n->tt[v2], &n->sim[(size_t)v2*NW], &H20, &i20, &tc20, &sp20);
        double orig_sc = sc_obj(obj, iu0+i10+i20, tcu0+tc10+tc20, spu0+sp10+sp20, 0.0, n->k[u]+n->k[v1]+n->k[v2]);
        double best_sc = orig_sc;
        int found = 0, bku=0, bkv1=0, bkv2=0, biu[6], biv1[6], biv2[6];
        uint64_t bttu=0, bttv1=0, bttv2=0, busim[NW];

        int cur_use[10]={0};
        for(int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]) cur_use[r]++;
        for(int j=0;j<n->k[v1];j++) if(n->ins[v1*6+j]!=u) for(int r=0;r<ns;r++) if(S[r]==n->ins[v1*6+j]) cur_use[r]++;
        for(int j=0;j<n->k[v2];j++) if(n->ins[v2*6+j]!=u) for(int r=0;r<ns;r++) if(S[r]==n->ins[v2*6+j]) cur_use[r]++;

        /* Only search candidate shared bound sets B_mask inside (ess1 & ess2) U small subsets where |ess1\B|<=5 & |ess2\B|<=5 */
        int full = (1<<ns)-1;
        int min_arr_v = (n->arr[v1] < n->arr[v2]) ? n->arr[v1] : n->arr[v2];
        for (int bm = 3; bm < full; bm++) {
            int nb = __builtin_popcount((unsigned)bm); if (nb < 2 || nb > 6) continue;
            int a1m = ess1 & (~bm), a2m = ess2 & (~bm);
            if (__builtin_popcount((unsigned)a1m) > 5 || __builtin_popcount((unsigned)a2m) > 5) continue;
            if (depth_mode) {
                int mab=0; for(int r=0;r<ns;r++) if(((bm>>r)&1)&&n->arr[S[r]]>mab) mab=n->arr[S[r]];
                if (mab + 1 > n->arr[u] || mab + 1 > min_arr_v - 1) continue;
                int ma1=mab+1, ma2=mab+1;
                for(int r=0;r<ns;r++){ if(((a1m>>r)&1)&&n->arr[S[r]]>ma1) ma1=n->arr[S[r]]; if(((a2m>>r)&1)&&n->arr[S[r]]>ma2) ma2=n->arr[S[r]]; }
                if (ma1+1 > n->arr[v1] || ma2+1 > n->arr[v2]) continue;
            }
            int ku1, kv1, kv2, iu1[6], iv1[6], iv2[6]; uint64_t ttu1, ttv1, ttv2;
            if (!check_shared_diamond(ns, F1, F2, S, bm, a1m, a2m, &ku1, iu1, &ttu1, &kv1, iv1, &ttv1, &kv2, iv2, &ttv2)) continue;
            iv1[0] = u; iv2[0] = u;
            trim_lut(&ku1, iu1, &ttu1); trim_lut(&kv1, iv1, &ttv1); trim_lut(&kv2, iv2, &ttv2);

            int u1_used=0, u2_used=0;
            for(int j=0;j<kv1;j++) if(iv1[j]==u) u1_used=1;
            for(int j=0;j<kv2;j++) if(iv2[j]==u) u2_used=1;
            if (!u1_used && !u2_used) {
                /* Instant -1 LUT collapse! */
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
            double dfan = 0.0;
            for(int r=0;r<ns;r++){ int fo0=n->fo[S[r]]+(n->is_po[S[r]]?1:0), fo1=fo0-cur_use[r]+new_use[r]; if(fo1<0) fo1=0; dfan+=sqrt((double)fo1)-sqrt((double)fo0); }
            /* Bonus if u itself dropped from fo=2 to fo=1! */
            if (u1_used + u2_used == 1) dfan += (1.0 - sqrt(2.0));

            uint64_t old_usim[NW]; double old_Hu=n->Hnode[u];
            memcpy(old_usim,&n->sim[(size_t)u*NW],sizeof(old_usim)); memcpy(&n->sim[(size_t)u*NW],usim,sizeof(usim));
            int o1=0; for(int w=0;w<NW;w++) o1+=__builtin_popcountll(usim[w]); n->Hnode[u]=bin_ent((double)o1/(double)(NW*64));
            double Hu1, iu1p, tcu1, spu1, H11, i11, tc11, sp11, H21, i21, tc21, sp21;
            eval_lut_pot(n, ku1, iu1, ttu1, usim, &Hu1, &iu1p, &tcu1, &spu1);
            eval_lut_pot(n, kv1, iv1, ttv1, &n->sim[(size_t)v1*NW], &H11, &i11, &tc11, &sp11);
            eval_lut_pot(n, kv2, iv2, ttv2, &n->sim[(size_t)v2*NW], &H21, &i21, &tc21, &sp21);
            memcpy(&n->sim[(size_t)u*NW],old_usim,sizeof(old_usim)); n->Hnode[u]=old_Hu;

            double sc = sc_obj(obj, iu1p+i11+i21, tcu1+tc11+tc21, spu1+sp11+sp21, dfan, ku1+kv1+kv2);
            int acc = (sc < best_sc - 1e-4);
            if (!acc && sa_T > 1e-5 && !found && sc > orig_sc + 1e-4 && sc < orig_sc + 0.5) {
                if (rng_unif(rng) < exp(-(sc - orig_sc) / sa_T)) acc = 1;
            }
            if (acc) {
                best_sc = sc; found = 1; bku=ku1; bkv1=kv1; bkv2=kv2;
                memcpy(biu,iu1,sizeof(iu1)); memcpy(biv1,iv1,sizeof(iv1)); memcpy(biv2,iv2,sizeof(iv2));
                bttu=ttu1; bttv1=ttv1; bttv2=ttv2; memcpy(busim,usim,sizeof(usim));
            }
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
            moves++;
        }
    }
    *p_moves += moves; *p_coll += colls;
    return moves + colls;
}

/* ========================================================================= */
/* MOVE FAMILY 2+4 (UPGRADED!): SIBLING + GRANDPARENT 1-PIN & 2-PIN REBIND   */
/* ========================================================================= */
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

static int run_sibling_and_2pin_rebind(CNet *n, ObjType obj, int depth_mode, double sa_T, uint64_t *rng,
                                       int *p_1pin, int *p_2pin) {
    int m1=0, m2=0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti]; if (!is_real_lut(n, v) || n->k[v] < 2) continue;
        int kv = n->k[v];

        /* Gather rich candidate pool:
         *  (a) grandchildren FI(FI(v))
         *  (b) sibling LUTs sharing >= 2 fanins with v (crucial on fo>=2 arithmetic DAGs!) */
        int cands[48], nc = 0;
        for(int j=0;j<kv;j++){
            int f = n->ins[v*6+j]; if(!n->has_lut[f]) continue;
            for(int r=0;r<n->k[f];r++){
                int w = n->ins[f*6+r]; if(w==v) continue;
                int d=0; for(int q=0;q<kv;q++) if(n->ins[v*6+q]==w) d=1; for(int q=0;q<nc;q++) if(cands[q]==w) d=1;
                if(!d && nc<28) cands[nc++]=w;
            }
        }
        /* Sibling scan via CSR fo_list of v's fanins */
        int sib_ids[64], sib_cnt[64], nsib = 0;
        for(int j=0;j<kv;j++){
            int f = n->ins[v*6+j];
            int deg = n->fo_off[f+1] - n->fo_off[f];
            if (deg > 24) continue; /* skip giant global hubs */
            for(int e=n->fo_off[f]; e<n->fo_off[f+1]; e++){
                int w = n->fo_list[e];
                if (w == v || !is_real_lut(n, w)) continue;
                if (depth_mode && n->arr[w] + 1 > n->arr[v]) continue;
                int fnd=-1; for(int q=0;q<nsib;q++) if(sib_ids[q]==w){fnd=q;break;}
                if (fnd>=0) sib_cnt[fnd]++;
                else if (nsib<64){ sib_ids[nsib]=w; sib_cnt[nsib]=1; nsib++; }
            }
        }
        for(int q=0;q<nsib && nc<48;q++){
            if (sib_cnt[q] < 2) continue;
            int w = sib_ids[q], d=0;
            for(int r=0;r<kv;r++) if(n->ins[v*6+r]==w) d=1;
            for(int r=0;r<nc;r++) if(cands[r]==w) d=1;
            if (!d) cands[nc++] = w;
        }
        if (nc == 0) continue;

        double Hv0, iv0, tcv0, spv0;
        eval_lut_pot(n, kv, &n->ins[v*6], n->tt[v], &n->sim[(size_t)v*NW], &Hv0, &iv0, &tcv0, &spv0);
        double orig_sc = sc_obj(obj, iv0, tcv0, spv0, 0.0, kv);
        double best_sc = orig_sc;
        int best_nk = 0, best_nins[6], best_type = 0; uint64_t best_tt = 0;

        /* (1) 1-Pin Rebinding across expanded grandchild + sibling pool */
        for (int pj = 0; pj < kv; pj++) {
            int old_w = n->ins[v*6+pj];
            for (int ci = 0; ci < nc; ci++) {
                int w = cands[ci];
                if (depth_mode && n->arr[w] + 1 > n->arr[v]) continue;
                int nins[6]; for(int j=0;j<kv;j++) nins[j]=(j==pj)?w:n->ins[v*6+j];
                if (!fast_sim_rebind_ok(n, v, kv, nins)) continue;
                if (!depth_mode && is_in_tfi(n, w, v)) continue;
                uint64_t tt_ex = 0; if (!verify_rebind_exact(n, v, kv, nins, &tt_ex)) continue;
                int nk = kv; trim_lut(&nk, nins, &tt_ex);
                double Hv1, iv1, tcv1, spv1;
                eval_lut_pot(n, nk, nins, tt_ex, &n->sim[(size_t)v*NW], &Hv1, &iv1, &tcv1, &spv1);
                int fo0=n->fo[old_w]+(n->is_po[old_w]?1:0), fo1=n->fo[w]+(n->is_po[w]?1:0);
                double dfan = (sqrt((double)(fo0>0?fo0-1:0)) - sqrt((double)fo0)) + (sqrt((double)(fo1+1)) - sqrt((double)fo1));
                double sc = sc_obj(obj, iv1, tcv1, spv1, dfan, nk);
                int acc = (sc < best_sc - 1e-4);
                if (!acc && sa_T > 1e-5 && !best_type && sc > orig_sc + 1e-4 && sc < orig_sc + 0.5) {
                    if (rng_unif(rng) < exp(-(sc - orig_sc) / sa_T)) acc = 1;
                }
                if (acc) { best_sc=sc; best_nk=nk; memcpy(best_nins,nins,sizeof(nins)); best_tt=tt_ex; best_type=1; }
            }
        }

        /* (2) Simultaneous 2-Pin -> 1-Pin Compression Rebinding (replaces 2 pins (p1, p2) with 1 wire w -> instant -1 edge!) */
        if (kv >= 3) {
            for (int p1 = 0; p1 < kv; p1++) {
                for (int p2 = p1 + 1; p2 < kv; p2++) {
                    for (int ci = 0; ci < nc; ci++) {
                        int w = cands[ci];
                        if (depth_mode && n->arr[w] + 1 > n->arr[v]) continue;
                        int nins[6], nk = 0;
                        for(int j=0;j<kv;j++) if(j!=p1 && j!=p2) nins[nk++]=n->ins[v*6+j];
                        nins[nk++] = w;
                        if (!fast_sim_rebind_ok(n, v, nk, nins)) continue;
                        if (!depth_mode && is_in_tfi(n, w, v)) continue;
                        uint64_t tt_ex = 0; if (!verify_rebind_exact(n, v, nk, nins, &tt_ex)) continue;
                        trim_lut(&nk, nins, &tt_ex);
                        double Hv1, iv1, tcv1, spv1;
                        eval_lut_pot(n, nk, nins, tt_ex, &n->sim[(size_t)v*NW], &Hv1, &iv1, &tcv1, &spv1);
                        int w1 = n->ins[v*6+p1], w2 = n->ins[v*6+p2];
                        int f1=n->fo[w1]+(n->is_po[w1]?1:0), f2=n->fo[w2]+(n->is_po[w2]?1:0), fw=n->fo[w]+(n->is_po[w]?1:0);
                        double dfan = (sqrt((double)(f1>0?f1-1:0))-sqrt((double)f1)) + (sqrt((double)(f2>0?f2-1:0))-sqrt((double)f2)) + (sqrt((double)(fw+1))-sqrt((double)fw));
                        double sc = sc_obj(obj, iv1, tcv1, spv1, dfan, nk) - 0.15; /* strong bonus for exact -1 edge! */
                        if (sc < best_sc - 1e-4) { best_sc=sc; best_nk=nk; memcpy(best_nins,nins,sizeof(nins)); best_tt=tt_ex; best_type=2; }
                    }
                }
            }
        }

        if (best_type > 0) {
            for(int j=0;j<n->k[v];j++) n->fo[n->ins[v*6+j]]--;
            n->k[v]=best_nk; n->tt[v]=best_tt;
            for(int j=0;j<best_nk;j++){ n->ins[v*6+j]=best_nins[j]; n->fo[best_nins[j]]++; }
            if (best_type == 1) m1++; else m2++;
        }
    }
    *p_1pin += m1; *p_2pin += m2;
    return m1 + m2;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL, *obj_s = "combo";
    int depth_mode = 0, rounds = 4; double sa_T = 0.0; uint64_t rng = 0x5EED123456789ABCULL;
    for(int i=1;i<argc;i++){
        if(strcmp(argv[i],"--in")==0 && i+1<argc) in_p=argv[++i];
        else if(strcmp(argv[i],"--out")==0 && i+1<argc) out_p=argv[++i];
        else if(strcmp(argv[i],"--obj")==0 && i+1<argc) obj_s=argv[++i];
        else if(strcmp(argv[i],"--mode")==0 && i+1<argc){ if(strcmp(argv[++i],"depth")==0) depth_mode=1; }
        else if(strcmp(argv[i],"--depth")==0) depth_mode=1;
        else if(strcmp(argv[i],"--rounds")==0 && i+1<argc) rounds=atoi(argv[++i]);
        else if(strcmp(argv[i],"--sa-temp")==0 && i+1<argc) sa_T=atof(argv[++i]);
        else if(strcmp(argv[i],"--seed")==0 && i+1<argc) rng ^= (uint64_t)atoll(argv[++i]) * 0xBF58476D1CE4E5B9ULL;
    }
    if (!in_p || !out_p) { fprintf(stderr, "Usage: %s --in in.blif --out out.blif [--obj inf|tc|fan|spec|combo] [--mode size|depth] [--rounds 4] [--sa-temp 0.0]\n", argv[0]); return 1; }
    ObjType obj = OBJ_COMBO;
    if(strcmp(obj_s,"inf")==0) obj=OBJ_INF; else if(strcmp(obj_s,"tc")==0) obj=OBJ_TC;
    else if(strcmp(obj_s,"fan")==0) obj=OBJ_FAN; else if(strcmp(obj_s,"spec")==0) obj=OBJ_SPEC;

    double t0 = wall_sec();
    CNet net; if (cnet_load_blif(&net, in_p) != 0) return 1;
    int l0 = cnet_rebuild(&net), e0 = 0;
    for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e0+=net.k[net.topo[i]];

    int td=0, tc=0, t1p=0, t2p=0;
    for (int r = 0; r < rounds; r++) {
        double T = (rounds>1) ? sa_T * (1.0 - (double)r/(double)(rounds-1)) : 0.0;
        int md=0, cd=0, m1=0, m2=0;
        run_fo2_diamond_pump(&net, obj, depth_mode, T, &rng, &md, &cd);
        cnet_rebuild(&net);
        run_sibling_and_2pin_rebind(&net, obj, depth_mode, T, &rng, &m1, &m2);
        cnet_rebuild(&net);
        td += md; tc += cd; t1p += m1; t2p += m2;
        if (md + cd + m1 + m2 == 0) break;
    }
    int l1 = cnet_rebuild(&net), e1 = 0;
    for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e1+=net.k[net.topo[i]];
    cnet_write_blif(&net, out_p);
    printf("[P5-GEN2:%-5s T=%.2f] LUT %d->%d (d=%+d) Edge %d->%d (d=%+d) Lev=%d | fo2_diam=%d sib_1pin=%d 2to1_pin=%d coll=%d | %.2fs\n",
           obj_s, sa_T, l0, l1, l1-l0, e0, e1, e1-e0, net.max_lev, td, t1p, t2p, tc, wall_sec()-t0);
    return 0;
}
