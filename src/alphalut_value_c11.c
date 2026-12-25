/*
 * alphalut_value_c11.c — Track #1: AlphaGo-Style Additive GNN Value Network V_theta(G)
 *
 * Formalizes a LEARNED AGGREGATE CONTINUOUS POTENTIAL:
 *     V_theta(G) = sum_{u in U} v_theta(phi_GNN(u))
 *
 * Architecture:
 *   - 16-D local + 1-hop GNN node features phi_GNN(u) synthesizing ALL continuous scores:
 *       Self (12): H, H*(1-H), sumInf, psiInf, minInf, TC, SpEnt/6, SpDeg/6, sqrt(fo), k/6, is_fo1, is_fo2
 *       1-hop GNN (4): mean_fi_sqrt_fo, mean_fi_H, frac_fi_fo1, frac_fi_fo2
 *   - 16 -> 32 -> 16 -> 1 LeakyReLU MLP v_theta(phi_GNN(u))
 *
 * ZERO-CHURN AlphaGo Outcome Supervision (--train):
 *   - Generates diverse plateau rollout states G^(k) from training circuits (mixing rand/inf/tc/fan/spec/SA)
 *   - Runs REAL exact collapse engine (zerosat_c11_v2) on each snapshot G^(k) to observe TRUE outcome z^(k) = LUT_after!
 *   - Trains V_theta(G) via Pairwise Outcome Ranking Loss (RLHF / AlphaGo style):
 *       Whenever z^(a) < z^(b) on the same base circuit, enforce V_theta(G^(a)) < V_theta(G^(b))!
 *     + True fractional LUT-drop regression calibration: mean_u v_theta(u) ~ (LUT_after - LUT_before) / LUT_before
 *
 * Fast O(1) Incremental Value-Guided Play (--play):
 *   - Uses V_theta(G) directly as the continuous potential in our verified exact plateau move generator
 *     (exact 2-LUT Ashenhurst repartition + exact local-cone pin rebinding), computing exact
 *     Delta V_theta = sum_{w in affected} (v_theta(w') - v_theta(w)) in microseconds!
 *   - Also supports --score <model> <blif> to instantly rank candidate rollout branches (Mini-AlphaGo beam search)!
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
#define NF 16

static const char *FNAME[NF] = {
    "H", "Hvar", "sumInf", "psiInf", "minInf", "TC", "SpEnt", "SpDeg",
    "sqrtFo", "k/6", "is_fo1", "is_fo2", "fi_sFo", "fi_H", "fi_fo1", "fi_fo2"
};

typedef struct {
    char model[128]; StrTab stab;
    int n_pi, n_po, *pis, *pos;
    uint8_t *is_pi, *is_po, *has_lut;
    int cap, *k, *ins, *fo, *arr, *req, *topo, n_topo, max_lev;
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
static void cnet_free(CNet *n) {
    for (int i = 0; i < n->stab.count; i++) free(n->stab.names[i]);
    free(n->stab.names); free(n->stab.next); free(n->stab.buckets);
    free(n->pis); free(n->pos); free(n->is_pi); free(n->is_po); free(n->has_lut);
    free(n->k); free(n->ins); free(n->tt); free(n->fo); free(n->arr); free(n->req);
    free(n->topo); free(n->sim); free(n->Hnode);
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
    free(n->fo); free(n->arr); free(n->req); free(n->topo);
    n->fo=(int*)calloc((size_t)nv,sizeof(int)); n->arr=(int*)calloc((size_t)nv,sizeof(int));
    n->req=(int*)malloc((size_t)nv*sizeof(int)); n->topo=(int*)malloc((size_t)nv*sizeof(int));
    uint8_t *live=(uint8_t*)calloc((size_t)nv,1); int *q=(int*)malloc((size_t)nv*sizeof(int)), qt=0;
    for(int i=0;i<n->n_po;i++){ int id=n->pos[i]; if(!live[id]){live[id]=1;q[qt++]=id;} }
    for(int qh=0;qh<qt;qh++){ int u=q[qh]; if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(!live[w]){live[w]=1;q[qt++]=w;} } }
    for(int u=0;u<nv;u++) if(!live[u]) n->has_lut[u]=0;
    int *indeg=(int*)calloc((size_t)nv,sizeof(int)), *head=(int*)malloc((size_t)nv*sizeof(int)); memset(head,-1,(size_t)nv*sizeof(int));
    int *eto=(int*)malloc((size_t)(nv*6+16)*sizeof(int)), *enext=(int*)malloc((size_t)(nv*6+16)*sizeof(int)), ec=0;
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo[w]++; if(n->has_lut[w]){indeg[u]++;eto[ec]=u;enext[ec]=head[w];head[w]=ec++;} }
    int qh=0; qt=0; for(int u=0;u<nv;u++) if(n->has_lut[u] && indeg[u]==0) q[qt++]=u;
    n->n_topo=0; n->max_lev=0; int n_real = 0;
    while(qh<qt){
        int u=q[qh++]; n->topo[n->n_topo++]=u;
        if (is_real_lut(n, u)) n_real++;
        int ma=0; for(int j=0;j<n->k[u];j++) if(n->arr[n->ins[u*6+j]]>ma) ma=n->arr[n->ins[u*6+j]];
        int ib=(n->k[u]==1&&(n->tt[u]==2ULL||n->tt[u]==1ULL));
        n->arr[u]=(n->k[u]==0)?0:(ib?ma:ma+1); if(n->arr[u]>n->max_lev) n->max_lev=n->arr[u];
        for(int e=head[u];e>=0;e=enext[e]) if(--indeg[eto[e]]==0) q[qt++]=eto[e];
    }
    for(int u=0;u<nv;u++) n->req[u]=n->max_lev;
    for(int ti=n->n_topo-1;ti>=0;ti--){
        int u=n->topo[ti], ib=(n->k[u]==1&&(n->tt[u]==2ULL||n->tt[u]==1ULL)), r=n->req[u]-((n->k[u]==0||ib)?0:1);
        for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(r<n->req[w]) n->req[w]=r; }
    }
    free(live); free(q); free(indeg); free(head); free(eto); free(enext);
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

/* Extract 16-D GNN node feature vector for LUT (k, ins, tt, ysim, fo_self) */
static void extract_node_gnn_feat(const CNet *n, int k, const int *ins, uint64_t tt,
                                  const uint64_t *ysim, int fo_self, double feat[NF]) {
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

    /* 1-hop GNN fanin aggregations */
    double fi_sfo=0.0, fi_H=0.0, fi_fo1=0.0, fi_fo2=0.0;
    for(int j=0;j<k;j++){
        int w = ins[j];
        int fw0 = n->fo[w] + (n->is_po[w] ? 1 : 0);
        fi_sfo += sqrt((double)fw0);
        fi_H += n->Hnode[w];
        if (fw0 == 1 && n->has_lut[w]) fi_fo1 += 1.0;
        if (fw0 == 2 && n->has_lut[w]) fi_fo2 += 1.0;
    }
    double invk = (k > 0) ? (1.0 / (double)k) : 1.0;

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
}

/* ---------- Additive GNN Value Network v_theta: 16 -> 32 -> 16 -> 1 ---------- */
#define H1 32
#define H2 16

typedef struct {
    double W1[H1][NF], b1[H1];
    double W2[H2][H1], b2[H2];
    double W3[H2], b3;
    double mW1[H1][NF], vW1[H1][NF], mb1[H1], vb1[H1];
    double mW2[H2][H1], vW2[H2][H1], mb2[H2], vb2[H2];
    double mW3[H2], vW3[H2], mb3, vb3;
    int step;
} ValueNet;

static void vnet_init(ValueNet *m, uint64_t *rng) {
    memset(m, 0, sizeof(*m));
    double s1 = sqrt(2.0 / NF), s2 = sqrt(2.0 / H1), s3 = sqrt(1.0 / H2);
    for(int i=0;i<H1;i++) for(int j=0;j<NF;j++) m->W1[i][j] = s1 * rng_norm(rng);
    for(int i=0;i<H2;i++) for(int j=0;j<H1;j++) m->W2[i][j] = s2 * rng_norm(rng);
    for(int i=0;i<H2;i++) m->W3[i] = s3 * rng_norm(rng);
}
static inline double vnet_node(const ValueNet *m, const double x[NF], double h1[H1], double h2[H2]) {
    for(int i=0;i<H1;i++){ double s=m->b1[i]; for(int j=0;j<NF;j++) s+=m->W1[i][j]*x[j]; h1[i]=(s>0.0)?s:0.05*s; }
    for(int i=0;i<H2;i++){ double s=m->b2[i]; for(int j=0;j<H1;j++) s+=m->W2[i][j]*h1[j]; h2[i]=(s>0.0)?s:0.05*s; }
    double out = m->b3; for(int i=0;i<H2;i++) out += m->W3[i]*h2[i];
    return out;
}
static double vnet_node_val(const ValueNet *m, const double x[NF]) { double h1[H1], h2[H2]; return vnet_node(m, x, h1, h2); }

/* Graph snapshot for Value Network training */
typedef struct {
    int base_id;
    int n_nodes;
    int lut_before, lut_after; /* TRUE outcome from zerosat_c11_v2! */
    double *feats; /* [n_nodes * NF] */
} Snap;

static double eval_snap_V(const ValueNet *m, const Snap *s) {
    double sum = 0.0;
    for (int i = 0; i < s->n_nodes; i++) sum += vnet_node_val(m, &s->feats[(size_t)i * NF]);
    return sum; /* Total additive circuit energy V_theta(G)! */
}

static void accum_snap_grad(const ValueNet *m, const Snap *s, double scale,
                            double gW1[H1][NF], double gb1[H1],
                            double gW2[H2][H1], double gb2[H2],
                            double gW3[H2], double *gb3) {
    for (int idx = 0; idx < s->n_nodes; idx++) {
        const double *x = &s->feats[(size_t)idx * NF];
        double h1[H1], h2[H2];
        (void)vnet_node(m, x, h1, h2);
        *gb3 += scale;
        double dh2[H2];
        for(int i=0;i<H2;i++){ gW3[i] += scale * h2[i]; dh2[i] = scale * m->W3[i] * ((h2[i]>0.0)?1.0:0.05); }
        double dh1[H1] = {0};
        for(int i=0;i<H2;i++){ gb2[i] += dh2[i]; for(int j=0;j<H1;j++){ gW2[i][j] += dh2[i]*h1[j]; dh1[j] += dh2[i]*m->W2[i][j]; } }
        for(int i=0;i<H1;i++){ double d1 = dh1[i] * ((h1[i]>0.0)?1.0:0.05); gb1[i] += d1; for(int j=0;j<NF;j++) gW1[i][j] += d1 * x[j]; }
    }
}

static void extract_snap(const CNet *n, int base_id, int lut_before, int lut_after, Snap *s) {
    int cnt = 0;
    for (int ti = 0; ti < n->n_topo; ti++) if (is_real_lut(n, n->topo[ti])) cnt++;
    s->base_id = base_id; s->n_nodes = cnt; s->lut_before = lut_before; s->lut_after = lut_after;
    s->feats = (double *)malloc((size_t)cnt * NF * sizeof(double));
    int idx = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti]; if (!is_real_lut(n, u)) continue;
        int fo_u = n->fo[u] + (n->is_po[u] ? 1 : 0);
        extract_node_gnn_feat(n, n->k[u], &n->ins[u*6], n->tt[u], &n->sim[(size_t)u*NW], fo_u, &s->feats[(size_t)idx * NF]);
        idx++;
    }
}

/* ---------- Exact Plateau Move Generator (Driven by ValueNet V_theta(G)!) ---------- */
static int is_in_tfi(const CNet *n, int root, int target) {
    if (root == target) return 1;
    int nv = n->stab.count; static uint32_t *vis = NULL; static int vcap = 0; static uint32_t stamp = 1;
    if (nv > vcap) { vcap = nv*2+1024; vis = (uint32_t*)realloc(vis,(size_t)vcap*sizeof(uint32_t)); memset(vis,0,(size_t)vcap*sizeof(uint32_t)); }
    stamp++; int stk[4096], sp=0; stk[sp++]=root; vis[root]=stamp;
    while(sp>0){ int u=stk[--sp]; if(!n->has_lut[u]) continue; for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(w==target) return 1; if(vis[w]!=stamp && sp<4095){vis[w]=stamp;stk[sp++]=w;} } }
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
static inline int fast_sim_pin_ok(const CNet *n, int v, int pj, int w) {
    int kv = n->k[v], rows_k = 1 << kv; uint64_t must0 = 0, must1 = 0;
    for (int blk=0;blk<NW;blk++) {
        uint64_t iw[6], m[64]; m[0]=~0ULL;
        for(int j=0;j<kv;j++) iw[j]=n->sim[(size_t)((j==pj)?w:n->ins[v*6+j])*NW+blk];
        uint64_t y=n->sim[(size_t)v*NW+blk];
        for(int j=0;j<kv;j++){ int st=1<<j; uint64_t xj=iw[j], nxj=~xj; for(int i=0;i<st;i++){ uint64_t c=m[i]; m[i]=c&nxj; m[i+st]=c&xj; } }
        for(int a=0;a<rows_k;a++){ if(m[a]&y) must1|=(1ULL<<a); if(m[a]&(~y)) must0|=(1ULL<<a); }
        if(must0 & must1) return 0;
    }
    return 1;
}
static int verify_pin_swap_exact(const CNet *n, int v, int pj, int w, uint64_t *p_tt_new) {
    int kv=n->k[v], roots[7], nr=0; for(int j=0;j<kv;j++) roots[nr++]=n->ins[v*6+j]; roots[nr++]=w;
    int cut[16], nc=0, internal[32], ni=0;
    for(int i=0;i<nr;i++){ int d=0; for(int j=0;j<nc;j++) if(cut[j]==roots[i]) d=1; if(!d) cut[nc++]=roots[i]; }
    for(int st=0;st<16 && ni<24;st++){
        int bi=-1, ba=-1, bd=100;
        for(int i=0;i<nc;i++){
            int x=cut[i]; if(!n->has_lut[x]||n->k[x]==0) continue;
            int io=0; for(int j=0;j<nc;j++) if(j!=i && is_in_tfi(n,cut[j],x)){io=1;break;} if(io) continue;
            int add=0; for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j],ic=0,ii=0; for(int r=0;r<nc;r++) if(cut[r]==y) ic=1; for(int r=0;r<ni;r++) if(internal[r]==y) ii=1; if(!ic&&!ii) add++; }
            int del=add-1; if(nc+del<=11 && (del<bd||(del==bd&&n->arr[x]>ba))){bd=del;ba=n->arr[x];bi=i;}
        }
        if(bi<0) break;
        int x=cut[bi]; internal[ni++]=x; cut[bi]=cut[--nc];
        for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j],ic=0,ii=0; for(int r=0;r<nc;r++) if(cut[r]==y) ic=1; for(int r=0;r<ni;r++) if(internal[r]==y) ii=1; if(!ic&&!ii) cut[nc++]=y; }
    }
    if(ni==0||nc>11) return 0;
    int ord[32], no=0, ui[32]={0};
    while(no<ni){
        int pk=-1; for(int i=0;i<ni;i++){ if(ui[i]) continue; int x=internal[i],ok=1; for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j]; for(int r=0;r<ni;r++) if(!ui[r]&&internal[r]==y){ok=0;break;} if(!ok) break; } if(ok){pk=i;break;} }
        if(pk<0) return 0; ui[pk]=1; ord[no++]=internal[pk];
    }
    for(int i=0;i<ni;i++) internal[i]=ord[i];
    int lid[48]; for(int i=0;i<nc;i++) lid[i]=cut[i]; for(int i=0;i<ni;i++) lid[nc+i]=internal[i];
    int tot=nc+ni, iin[24][6], rloc[7];
    for(int i=0;i<ni;i++){ int x=internal[i]; for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j],f=-1; for(int r=0;r<nc+i;r++) if(lid[r]==y){f=r;break;} if(f<0) return 0; iin[i][j]=f; } }
    for(int i=0;i<nr;i++){ int f=-1; for(int r=0;r<tot;r++) if(lid[r]==roots[i]){f=r;break;} if(f<0) return 0; rloc[i]=f; }
    int nrows=1<<nc, nch=(nrows+63)>>6; uint64_t m0=0, m1=0, vals[48];
    for(int ch=0;ch<nch;ch++){
        uint64_t valid=(nc<6)?((1ULL<<nrows)-1ULL):~0ULL;
        for(int i=0;i<nc;i++) vals[i]=(i<6)?BASE6[i]:(((ch>>(i-6))&1)?~0ULL:0ULL);
        for(int i=0;i<ni;i++){ int x=internal[i]; uint64_t iw[6]; for(int j=0;j<n->k[x];j++) iw[j]=vals[iin[i][j]]; vals[nc+i]=eval_lut6_w(n->k[x],iw,n->tt[x]); }
        uint64_t iwo[6], iwn[6]; for(int j=0;j<kv;j++){ iwo[j]=vals[rloc[j]]; iwn[j]=(j==pj)?vals[rloc[kv]]:vals[rloc[j]]; }
        uint64_t yo=eval_lut6_w(kv,iwo,n->tt[v]); int rk=1<<kv;
        for(int a=0;a<rk;a++){ uint64_t m=valid; for(int j=0;j<kv;j++) m&=((a>>j)&1)?iwn[j]:~iwn[j]; if(m&yo) m1|=(1ULL<<a); if(m&(~yo)) m0|=(1ULL<<a); }
        if(m0&m1) return 0;
    }
    *p_tt_new = m1; return 1;
}

/* Compute exact local ValueNet delta (minimizing V_theta(G)!) for a 2-LUT move or pin swap */
static int run_value_pump_round(CNet *n, const ValueNet *vn, int depth_mode, double sa_T, uint64_t *rng,
                                int *p_2lut, int *p_pin, int *p_coll) {
    int m2=0, mp=0, colls=0;
    /* Precompute node values v_theta(w) for all LUTs so fanin fo changes are O(1) exact! */
    int nv = n->stab.count;
    double *node_v = (double *)calloc((size_t)nv, sizeof(double));
    double *node_f = (double *)calloc((size_t)nv * NF, sizeof(double));
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti]; if (!is_real_lut(n, u)) continue;
        int fo_u = n->fo[u] + (n->is_po[u] ? 1 : 0);
        extract_node_gnn_feat(n, n->k[u], &n->ins[u*6], n->tt[u], &n->sim[(size_t)u*NW], fo_u, &node_f[(size_t)u*NF]);
        node_v[u] = vnet_node_val(vn, &node_f[(size_t)u*NF]);
    }

    /* 1. Exact 2-LUT Repartitioning guided strictly by Delta V_theta(G) */
    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti]; if (!is_real_lut(n, v) || n->k[v] < 2) continue;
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
                int okd=1; if(depth_mode){ int ma=0; for(int r=0;r<ns;r++) if(n->arr[S[r]]>ma) ma=n->arr[S[r]]; if(ma+1>n->req[v]) okd=0; }
                if(okd){ uint64_t ntt=0; for(int row=0;row<nr;row++) if(F[row]) ntt|=(1ULL<<row); int nk=ns, nins[6]; for(int r=0;r<ns;r++) nins[r]=S[r]; trim_lut(&nk,nins,&ntt); n->k[v]=nk; n->tt[v]=ntt; for(int r=0;r<nk;r++) n->ins[v*6+r]=nins[r]; n->has_lut[u]=0; colls++; break; }
            }

            int cur_use[10]={0};
            for(int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]) cur_use[r]++;
            for(int j=0;j<kv0;j++) if(n->ins[v*6+j]!=u) for(int r=0;r<ns;r++) if(S[r]==n->ins[v*6+j]) cur_use[r]++;
            int full=(1<<ns)-1, lim_arr=depth_mode?(n->req[v]-1):1000000;
            double best_dV = 0.0;
            int found = 0, bku=0, bkv=0, biu[6], biv[6]; uint64_t bttu=0, bttv=0, busim[NW];
            int fo_v = n->fo[v] + (n->is_po[v] ? 1 : 0);

            for (int bm=3; bm<full; bm++) {
                int nb=__builtin_popcount((unsigned)bm); if(nb<2||nb>6) continue;
                int am=full^bm, na=ns-nb; if(na>5) continue;
                if(depth_mode){
                    int mab=0; for(int r=0;r<ns;r++) if(((bm>>r)&1)&&n->arr[S[r]]>mab) mab=n->arr[S[r]]; if(mab+1>lim_arr) continue;
                    int maa=mab+1; for(int r=0;r<ns;r++) if(((am>>r)&1)&&n->arr[S[r]]>maa) maa=n->arr[S[r]]; if(maa+1>n->req[v]) continue;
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

                /* Exact Delta V_theta across affected nodes: u, v, and any S[r] whose fanout changed! */
                double dV = 0.0;
                for(int r=0;r<ns;r++){
                    if (new_use[r] == cur_use[r]) continue;
                    int w = S[r];
                    if (is_real_lut(n, w)) {
                        int fo0 = n->fo[w] + (n->is_po[w] ? 1 : 0);
                        int fo1 = fo0 - cur_use[r] + new_use[r]; if (fo1 < 0) fo1 = 0;
                        double nf[NF]; memcpy(nf, &node_f[(size_t)w*NF], sizeof(nf));
                        nf[8] = sqrt((double)fo1) / 3.0; nf[10] = (fo1==1)?1.0:0.0; nf[11] = (fo1==2)?1.0:0.0;
                        dV += vnet_node_val(vn, nf) - node_v[w];
                    }
                    n->fo[w] += (new_use[r] - cur_use[r]);
                }
                uint64_t old_usim[NW]; double old_Hu = n->Hnode[u];
                memcpy(old_usim, &n->sim[(size_t)u*NW], sizeof(old_usim)); memcpy(&n->sim[(size_t)u*NW], usim, sizeof(usim));
                int o1=0; for(int w=0;w<NW;w++) o1+=__builtin_popcountll(usim[w]); n->Hnode[u]=bin_ent((double)o1/(double)(NW*64));
                double fu1[NF], fv1[NF];
                extract_node_gnn_feat(n, ku1, iu1, ttu1, usim, 1, fu1);
                extract_node_gnn_feat(n, kv1, iv1, ttv1, &n->sim[(size_t)v*NW], fo_v, fv1);
                dV += (vnet_node_val(vn, fu1) - node_v[u]) + (vnet_node_val(vn, fv1) - node_v[v]);
                /* Restore temporary fo/sim */
                memcpy(&n->sim[(size_t)u*NW], old_usim, sizeof(old_usim)); n->Hnode[u] = old_Hu;
                for(int r=0;r<ns;r++) if (new_use[r] != cur_use[r]) n->fo[S[r]] -= (new_use[r] - cur_use[r]);

                int acc = (dV < best_dV - 1e-5);
                if (!acc && sa_T > 1e-5 && !found && dV > 1e-5 && dV < 0.5) {
                    if (rng_unif(rng) < exp(-dV / sa_T)) acc = 1;
                }
                if (acc) {
                    best_dV = dV; found = 1; bku = ku1; bkv = kv1;
                    memcpy(biu,iu1,sizeof(iu1)); memcpy(biv,iv1,sizeof(iv1));
                    bttu=ttu1; bttv=ttv1; memcpy(busim,usim,sizeof(usim));
                }
            }
            if (found == 1) {
                for(int j=0;j<n->k[u];j++) n->fo[n->ins[u*6+j]]--;
                for(int j=0;j<n->k[v];j++) n->fo[n->ins[v*6+j]]--;
                n->k[u]=bku; n->tt[u]=bttu; for(int j=0;j<bku;j++){n->ins[u*6+j]=biu[j];n->fo[biu[j]]++;}
                n->k[v]=bkv; n->tt[v]=bttv; for(int j=0;j<bkv;j++){n->ins[v*6+j]=biv[j];n->fo[biv[j]]++;}
                memcpy(&n->sim[(size_t)u*NW], busim, sizeof(busim));
                int o1=0; for(int w=0;w<NW;w++) o1+=__builtin_popcountll(busim[w]); n->Hnode[u]=bin_ent((double)o1/(double)(NW*64));
                /* Refresh node_f/node_v for u, v, and S */
                extract_node_gnn_feat(n, bku, biu, bttu, busim, 1, &node_f[(size_t)u*NF]); node_v[u] = vnet_node_val(vn, &node_f[(size_t)u*NF]);
                extract_node_gnn_feat(n, bkv, biv, bttv, &n->sim[(size_t)v*NW], fo_v, &node_f[(size_t)v*NF]); node_v[v] = vnet_node_val(vn, &node_f[(size_t)v*NF]);
                for(int r=0;r<ns;r++){ int w=S[r]; if(is_real_lut(n,w)){ int fw=n->fo[w]+(n->is_po[w]?1:0); node_f[(size_t)w*NF+8]=sqrt((double)fw)/3.0; node_f[(size_t)w*NF+10]=(fw==1)?1.0:0.0; node_f[(size_t)w*NF+11]=(fw==2)?1.0:0.0; node_v[w]=vnet_node_val(vn,&node_f[(size_t)w*NF]); } }
                m2++; break;
            } else if (found < 0) break;
        }
    }

    /* 2. Exact Local-Cone Pin Rebinding guided strictly by Delta V_theta(G) */
    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti]; if (!is_real_lut(n, v) || n->k[v] < 2) continue;
        int kv = n->k[v], cands[28], nc = 0;
        for(int j=0;j<kv;j++){ int f=n->ins[v*6+j]; if(!n->has_lut[f]) continue; for(int r=0;r<n->k[f];r++){ int w=n->ins[f*6+r]; if(w==v) continue; int d=0; for(int q=0;q<kv;q++) if(n->ins[v*6+q]==w) d=1; for(int q=0;q<nc;q++) if(cands[q]==w) d=1; if(!d&&nc<28) cands[nc++]=w; } }
        if (nc == 0) continue;
        int fo_v = n->fo[v] + (n->is_po[v] ? 1 : 0);
        double best_dV = 0.0; int best_pj = -1, best_nk = 0, best_nins[6]; uint64_t best_tt = 0;

        for (int pj=0; pj<kv; pj++) {
            int old_w = n->ins[v*6+pj];
            for (int ci=0; ci<nc; ci++) {
                int w = cands[ci];
                if (depth_mode && n->arr[w] + 1 > n->req[v]) continue;
                if (!fast_sim_pin_ok(n, v, pj, w)) continue;
                if (is_in_tfi(n, w, v)) continue;
                uint64_t tt_ex = 0; if (!verify_pin_swap_exact(n, v, pj, w, &tt_ex)) continue;
                int nk=kv, nins[6]; for(int j=0;j<kv;j++) nins[j]=(j==pj)?w:n->ins[v*6+j]; trim_lut(&nk,nins,&tt_ex);

                /* Exact Delta V_theta across v, old_w, and w */
                double dV = 0.0;
                n->fo[old_w]--; n->fo[w]++;
                if (is_real_lut(n, old_w)) {
                    int fo1 = n->fo[old_w] + (n->is_po[old_w] ? 1 : 0);
                    double nf[NF]; memcpy(nf, &node_f[(size_t)old_w*NF], sizeof(nf));
                    nf[8]=sqrt((double)fo1)/3.0; nf[10]=(fo1==1)?1.0:0.0; nf[11]=(fo1==2)?1.0:0.0;
                    dV += vnet_node_val(vn, nf) - node_v[old_w];
                }
                if (is_real_lut(n, w)) {
                    int fo1 = n->fo[w] + (n->is_po[w] ? 1 : 0);
                    double nf[NF]; memcpy(nf, &node_f[(size_t)w*NF], sizeof(nf));
                    nf[8]=sqrt((double)fo1)/3.0; nf[10]=(fo1==1)?1.0:0.0; nf[11]=(fo1==2)?1.0:0.0;
                    dV += vnet_node_val(vn, nf) - node_v[w];
                }
                double fv1[NF]; extract_node_gnn_feat(n, nk, nins, tt_ex, &n->sim[(size_t)v*NW], fo_v, fv1);
                dV += vnet_node_val(vn, fv1) - node_v[v];
                n->fo[old_w]++; n->fo[w]--;

                if (dV < best_dV - 1e-5) { best_dV = dV; best_pj = pj; best_tt = tt_ex; best_nk = nk; memcpy(best_nins,nins,sizeof(nins)); }
            }
        }
        if (best_pj >= 0) {
            int old_w = n->ins[v*6+best_pj];
            for(int j=0;j<n->k[v];j++) n->fo[n->ins[v*6+j]]--;
            n->k[v]=best_nk; n->tt[v]=best_tt; for(int j=0;j<best_nk;j++){n->ins[v*6+j]=best_nins[j];n->fo[best_nins[j]]++;}
            extract_node_gnn_feat(n, best_nk, best_nins, best_tt, &n->sim[(size_t)v*NW], fo_v, &node_f[(size_t)v*NF]); node_v[v] = vnet_node_val(vn, &node_f[(size_t)v*NF]);
            if (is_real_lut(n, old_w)) { int fw=n->fo[old_w]+(n->is_po[old_w]?1:0); node_f[(size_t)old_w*NF+8]=sqrt((double)fw)/3.0; node_f[(size_t)old_w*NF+10]=(fw==1)?1.0:0.0; node_f[(size_t)old_w*NF+11]=(fw==2)?1.0:0.0; node_v[old_w]=vnet_node_val(vn,&node_f[(size_t)old_w*NF]); }
            mp++;
        }
    }
    free(node_v); free(node_f);
    *p_2lut += m2; *p_pin += mp; *p_coll += colls;
    return m2 + mp + colls;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage:\n"
                        "  %s --train <pump_bin> <zerosat_bin> <vnet_out.bin> <train1.blif> [train2.blif ...]\n"
                        "  %s --play  <vnet.bin> <in.blif> <out.blif> [--depth] [--rounds 4] [--sa-temp 0.0]\n"
                        "  %s --score <vnet.bin> <blif1> [blif2 ...]\n", argv[0], argv[0], argv[0]);
        return 1;
    }
    uint64_t rng = 0xA1FA60C11BADC0DEULL;

    if ((strcmp(argv[1], "--train") == 0 && argc >= 6) || (strcmp(argv[1], "--train-manifest") == 0 && argc >= 4)) {
        int from_manifest = (strcmp(argv[1], "--train-manifest") == 0);
        const char *pump_bin = from_manifest ? NULL : argv[2];
        const char *v2_bin = from_manifest ? NULL : argv[3];
        const char *out_bin = from_manifest ? argv[3] : argv[4];
        const char *objs[] = {"inf", "tc", "fan", "spec", "var", "combo"};
        Snap snaps[256]; int n_snaps = 0;
        double t0 = wall_sec();
        if (from_manifest) {
            printf("=== ALPHALUT VALUE NETWORK: TRAINING FROM FULL-PIPELINE MANIFEST %s ===\n", argv[2]);
            FILE *mf_in = fopen(argv[2], "r");
            if (!mf_in) { fprintf(stderr, "Cannot open manifest %s\n", argv[2]); return 1; }
            int bid, lb, la; char fpath[512];
            while (n_snaps < 256 && fscanf(mf_in, "%d %d %d %511s", &bid, &lb, &la, fpath) == 4) {
                CNet nb;
                if (cnet_load_blif(&nb, fpath) == 0) {
                    (void)cnet_rebuild(&nb);
                    extract_snap(&nb, bid, lb, la, &snaps[n_snaps++]);
                    cnet_free(&nb);
                }
            }
            fclose(mf_in);
        } else {
        printf("=== ALPHALUT VALUE NETWORK: ZERO-CHURN OUTCOME-SUPERVISED ROLLOUT COLLECTOR ===\n");
        for (int fi = 5; fi < argc; fi++) {
            const char *src = argv[fi];
            int base_id = fi - 5;
            /* Collect 14 diverse plateau rollouts per circuit (0-step base + 6 objs at T=0 + 6 objs at SA T=0.15 + 1 high-T SA) */
            for (int ri = 0; ri < 14 && n_snaps < 256; ri++) {
                char p_blif[256], v_blif[256], cmd[1024];
                snprintf(p_blif, sizeof(p_blif), "/tmp/vroll_%d_%d.blif", base_id, ri);
                snprintf(v_blif, sizeof(v_blif), "/tmp/vroll_%d_%d_v2.blif", base_id, ri);
                if (ri == 0) {
                    snprintf(cmd, sizeof(cmd), "cp %s %s", src, p_blif);
                } else if (ri <= 6) {
                    snprintf(cmd, sizeof(cmd), "%s --in %s --out %s --obj %s --rounds 3 --sa-temp 0.0 >/dev/null 2>&1",
                             pump_bin, src, p_blif, objs[ri - 1]);
                } else if (ri <= 12) {
                    snprintf(cmd, sizeof(cmd), "%s --in %s --out %s --obj %s --rounds 3 --sa-temp 0.15 --seed %d >/dev/null 2>&1",
                             pump_bin, src, p_blif, objs[ri - 7], ri * 19);
                } else {
                    snprintf(cmd, sizeof(cmd), "%s --in %s --out %s --obj combo --rounds 3 --sa-temp 0.35 --seed %d >/dev/null 2>&1",
                             pump_bin, src, p_blif, ri * 37);
                }
                (void)system(cmd);
                /* Run REAL exact collapse engine (zerosat_c11_v2) to observe TRUE net LUT outcome z! */
                snprintf(cmd, sizeof(cmd), "%s --in %s --out %s --mode size --passes 2 >/dev/null 2>&1", v2_bin, p_blif, v_blif);
                (void)system(cmd);
                CNet nb, na;
                if (cnet_load_blif(&nb, p_blif) == 0 && cnet_load_blif(&na, v_blif) == 0) {
                    int lb = cnet_rebuild(&nb), la = cnet_rebuild(&na);
                    extract_snap(&nb, base_id, lb, la, &snaps[n_snaps++]);
                    cnet_free(&nb); cnet_free(&na);
                    if (ri == 0 || ri == 3 || ri == 9 || ri == 13)
                        printf("  [Base #%d roll=%2d] plateau_LUT=%5d -> TRUE_after_C11v2=%5d (net dLUT=%+4d)\n",
                               base_id, ri, lb, la, la - lb);
                    fflush(stdout);
                }
            }
        }
        }
        /* Build all same-base ground-truth outcome pairs (a strictly beats b: lut_after_a < lut_after_b) */
        typedef struct { int a, b; double diff; } RPair;
        RPair pairs[4096]; int n_pairs = 0;
        for (int i = 0; i < n_snaps; i++) {
            for (int j = i + 1; j < n_snaps; j++) {
                if (snaps[i].base_id != snaps[j].base_id) continue;
                if (snaps[i].lut_after == snaps[j].lut_after) continue;
                int a = (snaps[i].lut_after < snaps[j].lut_after) ? i : j;
                int b = (snaps[i].lut_after < snaps[j].lut_after) ? j : i;
                if (n_pairs < 4096) { pairs[n_pairs].a = a; pairs[n_pairs].b = b; pairs[n_pairs].diff = (double)(snaps[b].lut_after - snaps[a].lut_after); n_pairs++; }
            }
        }
        /* Shuffle pairs & split 80% train / 20% val */
        for (int i = n_pairs - 1; i > 0; i--) { int j = (int)(rng_next(&rng) % (uint64_t)(i+1)); RPair t=pairs[i]; pairs[i]=pairs[j]; pairs[j]=t; }
        int n_tr = (n_pairs * 4) / 5;
        ValueNet vn; vnet_init(&vn, &rng);
        double gW1[H1][NF], gb1[H1], gW2[H2][H1], gb2[H2], gW3[H2], gb3;

        /* Train via AlphaGo Pairwise Outcome Ranking Loss + Fractional Drop Calibration (Adam) */
        int epochs = 45;
        double lr = 0.008;
        for (int ep = 0; ep < epochs; ep++) {
            memset(gW1,0,sizeof(gW1)); memset(gb1,0,sizeof(gb1));
            memset(gW2,0,sizeof(gW2)); memset(gb2,0,sizeof(gb2));
            memset(gW3,0,sizeof(gW3)); gb3 = 0.0;
            double Vcache[256];
            for (int i = 0; i < n_snaps; i++) Vcache[i] = eval_snap_V(&vn, &snaps[i]);
            double node_scale[256] = {0};

            for (int pi = 0; pi < n_tr; pi++) {
                int a = pairs[pi].a, b = pairs[pi].b;
                /* Normalize V difference by average node count so circuits of different sizes balance cleanly */
                double invN = 100.0 / (0.5 * (double)(snaps[a].n_nodes + snaps[b].n_nodes));
                double margin = (Vcache[a] - Vcache[b]) * invN; /* want margin < 0! */
                double sig = 1.0 / (1.0 + exp(-margin));        /* d/dmargin log(1+exp(margin)) */
                double w = 1.0 / (double)(n_tr ? n_tr : 1);
                node_scale[a] += w * sig * invN;
                node_scale[b] -= w * sig * invN;
            }
            /* Also add light regression calibration toward true fractional drop */
            for (int i = 0; i < n_snaps; i++) {
                double pred = Vcache[i] / (double)snaps[i].n_nodes;
                double tgt = (double)(snaps[i].lut_after - snaps[i].lut_before) / (double)snaps[i].lut_before;
                node_scale[i] += 0.25 * (pred - tgt) / ((double)snaps[i].n_nodes * (double)n_snaps);
            }
            for (int i = 0; i < n_snaps; i++) {
                if (fabs(node_scale[i]) > 1e-12)
                    accum_snap_grad(&vn, &snaps[i], node_scale[i], gW1, gb1, gW2, gb2, gW3, &gb3);
            }
            vn.step++;
            double b1=0.9, b2=0.999, bc1=1.0-pow(b1,vn.step), bc2=1.0-pow(b2,vn.step), wd=1e-4;
            #define AU(W,M,V,G) do { double g=(G)+wd*(W); M=b1*(M)+(1-b1)*g; V=b2*(V)+(1-b2)*g*g; W-=lr*((M)/bc1)/(sqrt((V)/bc2)+1e-8); } while(0)
            for(int i=0;i<H1;i++){ AU(vn.b1[i],vn.mb1[i],vn.vb1[i],gb1[i]); for(int j=0;j<NF;j++) AU(vn.W1[i][j],vn.mW1[i][j],vn.vW1[i][j],gW1[i][j]); }
            for(int i=0;i<H2;i++){ AU(vn.b2[i],vn.mb2[i],vn.vb2[i],gb2[i]); for(int j=0;j<H1;j++) AU(vn.W2[i][j],vn.mW2[i][j],vn.vW2[i][j],gW2[i][j]); }
            for(int i=0;i<H2;i++) AU(vn.W3[i],vn.mW3[i],vn.vW3[i],gW3[i]);
            AU(vn.b3,vn.mb3,vn.vb3,gb3);
            #undef AU
        }
        /* Measure Train & Held-out Val Pairwise Ranking Accuracy! */
        double Vfin[256]; for(int i=0;i<n_snaps;i++) Vfin[i]=eval_snap_V(&vn,&snaps[i]);
        int tr_ok=0, va_ok=0;
        for(int i=0;i<n_tr;i++) if(Vfin[pairs[i].a] < Vfin[pairs[i].b]) tr_ok++;
        for(int i=n_tr;i<n_pairs;i++) if(Vfin[pairs[i].a] < Vfin[pairs[i].b]) va_ok++;
        printf("=== VALUE NETWORK V_theta(G) TRAINED (snaps=%d, pairs=%d) | Train RankAcc=%.1f%%, Val RankAcc=%.1f%% | %.2fs ===\n",
               n_snaps, n_pairs, 100.0*(double)tr_ok/(double)(n_tr?n_tr:1),
               100.0*(double)va_ok/(double)((n_pairs-n_tr)?(n_pairs-n_tr):1), wall_sec() - t0);
        printf("Learned Aggregate Potential Sensitivities (negative = V_theta rewards HIGHER feature; positive = V_theta minimizes feature):\n  ");
        for (int j=0;j<NF;j++){
            double sgn=0.0, mag=0.0;
            for(int i=0;i<H1;i++){ double eff=0; for(int k=0;k<H2;k++) eff+=vn.W3[k]*vn.W2[k][i]; sgn+=vn.W1[i][j]*eff; mag+=fabs(vn.W1[i][j]*eff); }
            printf("%s:%+.2f ", FNAME[j], sgn);
            if (j == 7) printf("\n  ");
            (void)mag;
        }
        printf("\n");
        FILE *mf = fopen(out_bin, "wb"); if (mf) { fwrite(&vn, sizeof(ValueNet), 1, mf); fclose(mf); }
        for (int i=0;i<n_snaps;i++) free(snaps[i].feats);
    } else if (strcmp(argv[1], "--play") == 0 && argc >= 5) {
        const char *mpath = argv[2], *in_p = argv[3], *out_p = argv[4];
        int depth_mode = 0, rounds = 4; double sa_T = 0.0;
        for (int i = 5; i < argc; i++) {
            if (strcmp(argv[i], "--depth") == 0) depth_mode = 1;
            else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
            else if (strcmp(argv[i], "--sa-temp") == 0 && i + 1 < argc) sa_T = atof(argv[++i]);
        }
        ValueNet vn; FILE *mf = fopen(mpath, "rb"); if (!mf) { fprintf(stderr, "No model %s\n", mpath); return 1; }
        (void)fread(&vn, sizeof(ValueNet), 1, mf); fclose(mf);
        double t0 = wall_sec();
        CNet net; if (cnet_load_blif(&net, in_p) != 0) return 1;
        int l0 = cnet_rebuild(&net), e0 = 0;
        for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e0+=net.k[net.topo[i]];
        Snap s0; extract_snap(&net, 0, l0, l0, &s0); double V0 = eval_snap_V(&vn, &s0); free(s0.feats);
        int t2=0, tp=0, tc=0;
        for (int r=0; r<rounds; r++) {
            double T = (rounds>1) ? sa_T*(1.0-(double)r/(double)(rounds-1)) : 0.0;
            int m = run_value_pump_round(&net, &vn, depth_mode, T, &rng, &t2, &tp, &tc);
            cnet_rebuild(&net);
            if (m == 0) break;
        }
        int l1 = cnet_rebuild(&net), e1 = 0;
        for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e1+=net.k[net.topo[i]];
        Snap s1; extract_snap(&net, 0, l1, l1, &s1); double V1 = eval_snap_V(&vn, &s1); free(s1.feats);
        cnet_write_blif(&net, out_p);
        printf("[VALUE-NET T=%.2f] %s | LUT %d->%d (d=%+d) Edge %d->%d (d=%+d) Lev=%d | V %.2f->%.2f (dV=%+.2f) | 2lut=%d pin=%d coll=%d | %.2fs\n",
               sa_T, in_p, l0, l1, l1-l0, e0, e1, e1-e0, net.max_lev, V0, V1, V1-V0, t2, tp, tc, wall_sec()-t0);
    } else if (strcmp(argv[1], "--score") == 0 && argc >= 4) {
        ValueNet vn; FILE *mf = fopen(argv[2], "rb"); if (!mf) return 1; (void)fread(&vn, sizeof(ValueNet), 1, mf); fclose(mf);
        for (int i = 3; i < argc; i++) {
            CNet net; if (cnet_load_blif(&net, argv[i]) != 0) continue;
            int l = cnet_rebuild(&net); Snap s; extract_snap(&net, 0, l, l, &s);
            double V = eval_snap_V(&vn, &s);
            printf("  V_theta=%10.3f (V/L=%+.5f) | LUT=%5d | %s\n", V, V/(double)(l?l:1), l, argv[i]);
            free(s.feats); cnet_free(&net);
        }
    }
    return 0;
}
