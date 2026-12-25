/*
 * move5_deep_c11.c — Generation-4 Deep Exact Legal Move Families for AlphaLUT (Pure C11)
 *
 * Adds THREE brand-new 100% formally exact (dLUT <= 0, dLev <= 0 in depth mode) move families
 * beyond plateau_pump_v2 & alphalut_gnn_v3 to shatter deep fixed points (square_size 1,770,
 * multiplier_size 3,036, voter_size 979, sin_size 570, square_depth 2,913 @ 8L):
 *
 *   Move 5A: Exact fo(u)==3 Shared-Star 4-LUT Refactoring (u -> v1, v2, v3, |S| <= 10):
 *            Computes exact 3-output truth table (F1(S), F2(S), F3(S)) and enumerates shared
 *            bound sets B' (2 <= |B'| <= 6) with exact 3-output joint column multiplicity <= 2,
 *            detecting instant -1 LUT collapses AND fo=3 -> fo=2 / fo=1 unsharings!
 *
 *   Move 5B: Exact Simultaneous 2-to-2 Sibling/Grandparent Pin Swap (k_v in [3..6]):
 *            Replaces a coupled pair of pins (p1, p2) simultaneously with (w1, w2) verified
 *            100% exact on the L <= 11 local cone — specifically unlocking fo=2/3 -> fo=1
 *            fanout unsharing and lower continuous potential when no 1-pin swap exists!
 *
 *   Move 5C: Exact fo==1 3-LUT Tree Cross-Branch Rebalancing & Collapse (u1, u2 -> v, |S| <= 10):
 *            Transfers wires DIRECTLY between sibling branches u1 <-> u2 (impossible via any
 *            sequence of 2-LUT moves when v is pin-saturated at k=6!) and detects instant
 *            3-LUT -> 2-LUT collapses (mu(B) <= 2)!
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
    int *fo_off, *fo_list;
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

    int *indeg=(int*)calloc((size_t)nv,sizeof(int)); int tot_e=0;
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo[w]++; tot_e++; if(n->has_lut[w]) indeg[u]++; }
    n->fo_off=(int*)malloc((size_t)(nv+1)*sizeof(int)); n->fo_list=(int*)malloc((size_t)(tot_e+1)*sizeof(int));
    n->fo_off[0]=0; for(int u=0;u<nv;u++) n->fo_off[u+1]=n->fo_off[u]+n->fo[u];
    int *cp=(int*)malloc((size_t)nv*sizeof(int)); memcpy(cp,n->fo_off,(size_t)nv*sizeof(int));
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo_list[cp[w]++]=u; }
    free(cp);

    int qh=0; qt=0; for(int u=0;u<nv;u++) if(n->has_lut[u] && indeg[u]==0) q[qt++]=u;
    n->n_topo=0; n->max_lev=0; int n_real = 0;
    while(qh<qt){
        int u=q[qh++]; n->topo[n->n_topo++]=u;
        if (is_real_lut(n, u)) n_real++;
        int ma=0; for(int j=0;j<n->k[u];j++) if(n->arr[n->ins[u*6+j]]>ma) ma=n->arr[n->ins[u*6+j]];
        int ib=(n->k[u]==1&&(n->tt[u]==2ULL||n->tt[u]==1ULL));
        n->arr[u]=(n->k[u]==0)?0:(ib?ma:ma+1); if(n->arr[u]>n->max_lev) n->max_lev=n->arr[u];
        for(int e=n->fo_off[u];e<n->fo_off[u+1];e++){ int v=n->fo_list[e]; if(--indeg[v]==0) q[qt++]=v; }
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

static double eval_lut_pot_combo(const CNet *n, int k, const int *ins, uint64_t tt, const uint64_t *ysim) {
    double pinf = 0.0;
    for(int j=0;j<k;j++){
        int diff = 0;
        for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int r=0;r<k;r++) iw[r]=n->sim[(size_t)ins[r]*NW+w]; iw[j]=~iw[j]; diff+=__builtin_popcountll(eval_lut6_w(k,iw,tt)^ysim[w]); }
        pinf += sqrt((double)diff / (double)(NW*64));
    }
    int Nrows = 1<<k; double fw[64];
    for(int a=0;a<Nrows;a++) fw[a]=((tt>>a)&1ULL)?-1.0:1.0;
    for(int len=1;len<Nrows;len<<=1) for(int i=0;i<Nrows;i+=(len<<1)) for(int j=0;j<len;j++){ double a=fw[i+j],b=fw[i+j+len]; fw[i+j]=a+b; fw[i+j+len]=a-b; }
    double se=0.0, invN=1.0/(double)Nrows;
    for(int a=0;a<Nrows;a++){ double c=fw[a]*invN, p2=c*c; if(p2>1e-12) se-=p2*log2(p2); }
    return pinf + 0.35 * se + 0.08 * (double)k;
}

/* ========================================================================= */
/* MOVE 5A: EXACT fo(u)==3 SHARED-STAR 4-LUT REFACTORING                     */
/* ========================================================================= */
static int check_shared_star3(int ns, const uint8_t *F1, const uint8_t *F2, const uint8_t *F3, const int *S,
                              int B_mask, int A1_mask, int A2_mask, int A3_mask,
                              int *ku, int *iu, uint64_t *ttu,
                              int *kv1, int *iv1, uint64_t *ttv1,
                              int *kv2, int *iv2, uint64_t *ttv2,
                              int *kv3, int *iv3, uint64_t *ttv3) {
    int nb=0, na1=0, na2=0, na3=0, bpos[6], a1pos[5], a2pos[5], a3pos[5];
    for(int i=0;i<ns;i++){
        if((B_mask>>i)&1) bpos[nb++]=i;
        if((A1_mask>>i)&1) a1pos[na1++]=i;
        if((A2_mask>>i)&1) a2pos[na2++]=i;
        if((A3_mask>>i)&1) a3pos[na3++]=i;
    }
    if(nb<2||nb>6||na1>5||na2>5||na3>5) return 0;
    if((B_mask&A1_mask)||(B_mask&A2_mask)||(B_mask&A3_mask)) return 0;
    int Br=1<<nb, A1r=1<<na1, A2r=1<<na2, A3r=1<<na3;
    uint64_t c1[2]={0,0}, c2[2]={0,0}, c3[2]={0,0}; int np=0; uint64_t htt=0;
    for(int br=0;br<Br;br++){
        uint64_t p1=0,p2=0,p3=0; int bs=0;
        for(int j=0;j<nb;j++) if((br>>j)&1) bs|=(1<<bpos[j]);
        for(int ar=0;ar<A1r;ar++){ int si=bs; for(int j=0;j<na1;j++) if((ar>>j)&1) si|=(1<<a1pos[j]); if(F1[si]) p1|=(1ULL<<ar); }
        for(int ar=0;ar<A2r;ar++){ int si=bs; for(int j=0;j<na2;j++) if((ar>>j)&1) si|=(1<<a2pos[j]); if(F2[si]) p2|=(1ULL<<ar); }
        for(int ar=0;ar<A3r;ar++){ int si=bs; for(int j=0;j<na3;j++) if((ar>>j)&1) si|=(1<<a3pos[j]); if(F3[si]) p3|=(1ULL<<ar); }
        int c=-1; for(int q=0;q<np;q++) if(c1[q]==p1 && c2[q]==p2 && c3[q]==p3){ c=q; break; }
        if(c<0){ if(np>=2) return 0; c=np++; c1[c]=p1; c2[c]=p2; c3[c]=p3; }
        if(c==1) htt|=(1ULL<<br);
    }
    uint64_t g1=0,g2=0,g3=0;
    for(int c=0;c<np;c++){
        for(int ar=0;ar<A1r;ar++) if((c1[c]>>ar)&1ULL) g1|=(1ULL<<((ar<<1)|c));
        for(int ar=0;ar<A2r;ar++) if((c2[c]>>ar)&1ULL) g2|=(1ULL<<((ar<<1)|c));
        for(int ar=0;ar<A3r;ar++) if((c3[c]>>ar)&1ULL) g3|=(1ULL<<((ar<<1)|c));
    }
    if(np==1){
        for(int ar=0;ar<A1r;ar++) if((c1[0]>>ar)&1ULL) g1|=(1ULL<<((ar<<1)|1));
        for(int ar=0;ar<A2r;ar++) if((c2[0]>>ar)&1ULL) g2|=(1ULL<<((ar<<1)|1));
        for(int ar=0;ar<A3r;ar++) if((c3[0]>>ar)&1ULL) g3|=(1ULL<<((ar<<1)|1));
    }
    *ku=nb; for(int j=0;j<nb;j++) iu[j]=S[bpos[j]]; *ttu=htt;
    *kv1=na1+1; iv1[0]=-1; for(int j=0;j<na1;j++) iv1[j+1]=S[a1pos[j]]; *ttv1=g1;
    *kv2=na2+1; iv2[0]=-1; for(int j=0;j<na2;j++) iv2[j+1]=S[a2pos[j]]; *ttv2=g2;
    *kv3=na3+1; iv3[0]=-1; for(int j=0;j<na3;j++) iv3[j+1]=S[a3pos[j]]; *ttv3=g3;
    return 1;
}

static int run_fo3_star_pump(CNet *n, int depth_mode, double sa_T, uint64_t *rng, int *p_moves, int *p_coll) {
    int moves=0, colls=0;
    for(int ti=0;ti<n->n_topo;ti++){
        int u=n->topo[ti];
        if(!is_real_lut(n,u)||n->k[u]<2||n->is_po[u]||n->fo[u]!=3) continue;
        if(n->fo_off[u+1]-n->fo_off[u]!=3) continue;
        int v1=n->fo_list[n->fo_off[u]], v2=n->fo_list[n->fo_off[u]+1], v3=n->fo_list[n->fo_off[u]+2];
        if(v1==v2||v1==v3||v2==v3) continue;
        if(!is_real_lut(n,v1)||!is_real_lut(n,v2)||!is_real_lut(n,v3)) continue;
        if(n->k[v1]<2||n->k[v2]<2||n->k[v3]<2) continue;
        int c1=0,c2=0,c3=0;
        for(int j=0;j<n->k[v1];j++) if(n->ins[v1*6+j]==u) c1++;
        for(int j=0;j<n->k[v2];j++) if(n->ins[v2*6+j]==u) c2++;
        for(int j=0;j<n->k[v3];j++) if(n->ins[v3*6+j]==u) c3++;
        if(c1!=1||c2!=1||c3!=1) continue;
        if(is_in_tfi(n,v1,v2)||is_in_tfi(n,v2,v1)||is_in_tfi(n,v1,v3)||is_in_tfi(n,v3,v1)||is_in_tfi(n,v2,v3)||is_in_tfi(n,v3,v2)) continue;

        int S[16], ns=0;
        for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j],d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<16) S[ns++]=w; }
        int vs[3]={v1,v2,v3};
        for(int vi=0;vi<3;vi++) for(int j=0;j<n->k[vs[vi]];j++){ int w=n->ins[vs[vi]*6+j]; if(w==u) continue; int d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<16) S[ns++]=w; }
        if(ns > 10) continue;

        int nr=1<<ns; uint8_t F1[1024], F2[1024], F3[1024]; int um[6], vm[3][6];
        for(int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]){um[j]=r;break;}
        for(int vi=0;vi<3;vi++) for(int j=0;j<n->k[vs[vi]];j++){
            if(n->ins[vs[vi]*6+j]==u) vm[vi][j]=-1;
            else for(int r=0;r<ns;r++) if(S[r]==n->ins[vs[vi]*6+j]){vm[vi][j]=r;break;}
        }
        for(int row=0;row<nr;row++){
            int ui=0; for(int j=0;j<n->k[u];j++) ui|=(((row>>um[j])&1)<<j);
            int uv=(int)((n->tt[u]>>ui)&1ULL);
            int i1=0,i2=0,i3=0;
            for(int j=0;j<n->k[v1];j++) i1|=(((vm[0][j]<0)?uv:((row>>vm[0][j])&1))<<j);
            for(int j=0;j<n->k[v2];j++) i2|=(((vm[1][j]<0)?uv:((row>>vm[1][j])&1))<<j);
            for(int j=0;j<n->k[v3];j++) i3|=(((vm[2][j]<0)?uv:((row>>vm[2][j])&1))<<j);
            F1[row]=(uint8_t)((n->tt[v1]>>i1)&1ULL);
            F2[row]=(uint8_t)((n->tt[v2]>>i2)&1ULL);
            F3[row]=(uint8_t)((n->tt[v3]>>i3)&1ULL);
        }
        int e1=0,e2=0,e3=0;
        for(int r=0;r<ns;r++){ int b=1<<r; for(int rw=0;rw<nr;rw++) if(!(rw&b)){ if(F1[rw]!=F1[rw|b]){e1|=b;break;} } for(int rw=0;rw<nr;rw++) if(!(rw&b)){ if(F2[rw]!=F2[rw|b]){e2|=b;break;} } for(int rw=0;rw<nr;rw++) if(!(rw&b)){ if(F3[rw]!=F3[rw|b]){e3|=b;break;} } }

        double orig_sc = eval_lut_pot_combo(n,n->k[u],&n->ins[u*6],n->tt[u],&n->sim[(size_t)u*NW])
                       + eval_lut_pot_combo(n,n->k[v1],&n->ins[v1*6],n->tt[v1],&n->sim[(size_t)v1*NW])
                       + eval_lut_pot_combo(n,n->k[v2],&n->ins[v2*6],n->tt[v2],&n->sim[(size_t)v2*NW])
                       + eval_lut_pot_combo(n,n->k[v3],&n->ins[v3*6],n->tt[v3],&n->sim[(size_t)v3*NW]);
        double best_sc = orig_sc; int found=0;
        int bku=0,bk1=0,bk2=0,bk3=0,biu[6],bi1[6],bi2[6],bi3[6]; uint64_t btu=0,bt1=0,bt2=0,bt3=0,busim[NW];
        int min_av = n->arr[v1]; if(n->arr[v2]<min_av) min_av=n->arr[v2]; if(n->arr[v3]<min_av) min_av=n->arr[v3];
        int full=(1<<ns)-1;

        for(int bm=3;bm<full;bm++){
            int nb=__builtin_popcount((unsigned)bm); if(nb<2||nb>6) continue;
            int a1=e1&(~bm), a2=e2&(~bm), a3=e3&(~bm);
            if(__builtin_popcount((unsigned)a1)>5||__builtin_popcount((unsigned)a2)>5||__builtin_popcount((unsigned)a3)>5) continue;
            if(depth_mode){
                int mab=0; for(int r=0;r<ns;r++) if(((bm>>r)&1)&&n->arr[S[r]]>mab) mab=n->arr[S[r]];
                if(mab+1>n->arr[u] || mab+1>min_av-1) continue;
                int m1=mab+1,m2=mab+1,m3=mab+1;
                for(int r=0;r<ns;r++){ if(((a1>>r)&1)&&n->arr[S[r]]>m1) m1=n->arr[S[r]]; if(((a2>>r)&1)&&n->arr[S[r]]>m2) m2=n->arr[S[r]]; if(((a3>>r)&1)&&n->arr[S[r]]>m3) m3=n->arr[S[r]]; }
                if(m1+1>n->arr[v1]||m2+1>n->arr[v2]||m3+1>n->arr[v3]) continue;
            }
            int ku1,kv1,kv2,kv3,iu1[6],iv1[6],iv2[6],iv3[6]; uint64_t tu1,tv1,tv2,tv3;
            if(!check_shared_star3(ns,F1,F2,F3,S,bm,a1,a2,a3,&ku1,iu1,&tu1,&kv1,iv1,&tv1,&kv2,iv2,&tv2,&kv3,iv3,&tv3)) continue;
            iv1[0]=u; iv2[0]=u; iv3[0]=u;
            trim_lut(&ku1,iu1,&tu1); trim_lut(&kv1,iv1,&tv1); trim_lut(&kv2,iv2,&tv2); trim_lut(&kv3,iv3,&tv3);
            int u1=0,u2=0,u3=0;
            for(int j=0;j<kv1;j++) if(iv1[j]==u) u1=1;
            for(int j=0;j<kv2;j++) if(iv2[j]==u) u2=1;
            for(int j=0;j<kv3;j++) if(iv3[j]==u) u3=1;
            if(u1+u2+u3 == 0){
                n->k[v1]=kv1;n->tt[v1]=tv1;for(int j=0;j<kv1;j++)n->ins[v1*6+j]=iv1[j];
                n->k[v2]=kv2;n->tt[v2]=tv2;for(int j=0;j<kv2;j++)n->ins[v2*6+j]=iv2[j];
                n->k[v3]=kv3;n->tt[v3]=tv3;for(int j=0;j<kv3;j++)n->ins[v3*6+j]=iv3[j];
                n->has_lut[u]=0; colls++; found=-1; break;
            }
            uint64_t usim[NW];
            for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int j=0;j<ku1;j++) iw[j]=n->sim[(size_t)iu1[j]*NW+w]; usim[w]=eval_lut6_w(ku1,iw,tu1); }
            uint64_t old_us[NW]; memcpy(old_us,&n->sim[(size_t)u*NW],sizeof(old_us)); memcpy(&n->sim[(size_t)u*NW],usim,sizeof(usim));
            double sc = eval_lut_pot_combo(n,ku1,iu1,tu1,usim)
                      + eval_lut_pot_combo(n,kv1,iv1,tv1,&n->sim[(size_t)v1*NW])
                      + eval_lut_pot_combo(n,kv2,iv2,tv2,&n->sim[(size_t)v2*NW])
                      + eval_lut_pot_combo(n,kv3,iv3,tv3,&n->sim[(size_t)v3*NW]);
            memcpy(&n->sim[(size_t)u*NW],old_us,sizeof(old_us));
            if(u1+u2+u3 < 3) sc -= 0.6 * (double)(3 - (u1+u2+u3)); /* big bonus for unsharing u from fo=3! */
            int acc = (sc < best_sc - 1e-4);
            if(!acc && sa_T > 1e-5 && !found && sc > orig_sc && sc < orig_sc + 0.5) if(rng_unif(rng) < exp(-(sc-orig_sc)/sa_T)) acc=1;
            if(acc){ best_sc=sc; found=1; bku=ku1;bk1=kv1;bk2=kv2;bk3=kv3; memcpy(biu,iu1,sizeof(iu1)); memcpy(bi1,iv1,sizeof(iv1)); memcpy(bi2,iv2,sizeof(iv2)); memcpy(bi3,iv3,sizeof(iv3)); btu=tu1;bt1=tv1;bt2=tv2;bt3=tv3; memcpy(busim,usim,sizeof(usim)); }
        }
        if(found == 1){
            for(int j=0;j<n->k[u];j++) n->fo[n->ins[u*6+j]]--;
            for(int j=0;j<n->k[v1];j++) n->fo[n->ins[v1*6+j]]--;
            for(int j=0;j<n->k[v2];j++) n->fo[n->ins[v2*6+j]]--;
            for(int j=0;j<n->k[v3];j++) n->fo[n->ins[v3*6+j]]--;
            n->k[u]=bku;n->tt[u]=btu;for(int j=0;j<bku;j++){n->ins[u*6+j]=biu[j];n->fo[biu[j]]++;}
            n->k[v1]=bk1;n->tt[v1]=bt1;for(int j=0;j<bk1;j++){n->ins[v1*6+j]=bi1[j];n->fo[bi1[j]]++;}
            n->k[v2]=bk2;n->tt[v2]=bt2;for(int j=0;j<bk2;j++){n->ins[v2*6+j]=bi2[j];n->fo[bi2[j]]++;}
            n->k[v3]=bk3;n->tt[v3]=bt3;for(int j=0;j<bk3;j++){n->ins[v3*6+j]=bi3[j];n->fo[bi3[j]]++;}
            memcpy(&n->sim[(size_t)u*NW],busim,sizeof(busim));
            moves++;
        }
    }
    *p_moves += moves; *p_coll += colls;
    return moves + colls;
}

/* ========================================================================= */
/* MOVE 5B: EXACT SIMULTANEOUS 2-to-2 PIN SWAP ((p1, p2) -> (w1, w2))        */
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
            int del=add-1; if(nc+del>11 || (del>bd||(del==bd&&n->arr[x]<=ba))) continue;
            int io=0; for(int j=0;j<nc;j++) if(j!=i && is_in_tfi(n,cut[j],x)){io=1;break;} if(io) continue;
            bd=del; ba=n->arr[x]; bi=i;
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
        uint64_t yo=eval_lut6_w(kv,iwo,n->tt[v]); int rk=1<<nk;
        for(int a=0;a<rk;a++){ uint64_t m=valid; for(int j=0;j<nk;j++) m&=((a>>j)&1)?iwn[j]:~iwn[j]; if(m&yo) m1|=(1ULL<<a); if(m&(~yo)) m0|=(1ULL<<a); }
        if(m0&m1) return 0;
    }
    *p_tt_new = m1; return 1;
}

static int run_2to2_pin_swap(CNet *n, int depth_mode, double sa_T, uint64_t *rng, int *p_moves) {
    int moves = 0;
    for(int ti=0;ti<n->n_topo;ti++){
        int v=n->topo[ti]; if(!is_real_lut(n,v)||n->k[v]<3) continue;
        int kv=n->k[v];
        /* Top-16 sibling (sharing >= 2 fanins) + grandparent pool */
        int cands[18], nc=0;
        int sid[64], scnt[64], nsib=0;
        for(int j=0;j<kv;j++){
            int f=n->ins[v*6+j], deg=n->fo_off[f+1]-n->fo_off[f]; if(deg>24) continue;
            for(int e=n->fo_off[f];e<n->fo_off[f+1];e++){
                int w=n->fo_list[e]; if(w==v||!is_real_lut(n,w)) continue;
                if(depth_mode && n->arr[w]+1 > n->arr[v]) continue;
                int fnd=-1; for(int q=0;q<nsib;q++) if(sid[q]==w){fnd=q;break;}
                if(fnd>=0) scnt[fnd]++; else if(nsib<64){ sid[nsib]=w; scnt[nsib]=1; nsib++; }
            }
        }
        for(int q=0;q<nsib && nc<12;q++){
            if(scnt[q]<2) continue;
            int w=sid[q], d=0; for(int r=0;r<kv;r++) if(n->ins[v*6+r]==w) d=1; for(int r=0;r<nc;r++) if(cands[r]==w) d=1;
            if(!d) cands[nc++]=w;
        }
        for(int j=0;j<kv && nc<16;j++){
            int f=n->ins[v*6+j]; if(!n->has_lut[f]) continue;
            for(int r=0;r<n->k[f] && nc<16;r++){
                int w=n->ins[f*6+r]; if(w==v) continue;
                if(depth_mode && n->arr[w]+1 > n->arr[v]) continue;
                int d=0; for(int q=0;q<kv;q++) if(n->ins[v*6+q]==w) d=1; for(int q=0;q<nc;q++) if(cands[q]==w) d=1;
                if(!d) cands[nc++]=w;
            }
        }
        if(nc < 2) continue;

        double orig_sc = eval_lut_pot_combo(n, kv, &n->ins[v*6], n->tt[v], &n->sim[(size_t)v*NW]);
        double best_sc = orig_sc; int found=0, bnk=0, bnins[6]; uint64_t btt=0;

        for(int p1=0;p1<kv;p1++) for(int p2=p1+1;p2<kv;p2++){
            int op1=n->ins[v*6+p1], op2=n->ins[v*6+p2];
            for(int c1=0;c1<nc;c1++) for(int c2=c1+1;c2<nc;c2++){
                int w1=cands[c1], w2=cands[c2];
                int nins[6];
                for(int j=0;j<kv;j++) nins[j]=(j==p1)?w1:((j==p2)?w2:n->ins[v*6+j]);
                if(!fast_sim_rebind_ok(n, v, kv, nins)) continue;
                if(!depth_mode && (is_in_tfi(n,w1,v) || is_in_tfi(n,w2,v))) continue;
                uint64_t tt_ex=0; if(!verify_rebind_exact(n, v, kv, nins, &tt_ex)) continue;
                int nk=kv; trim_lut(&nk, nins, &tt_ex);

                int fop1=n->fo[op1]+(n->is_po[op1]?1:0), fop2=n->fo[op2]+(n->is_po[op2]?1:0);
                int fw1=n->fo[w1]+(n->is_po[w1]?1:0), fw2=n->fo[w2]+(n->is_po[w2]?1:0);
                double dfan = (sqrt((double)(fop1>0?fop1-1:0))-sqrt((double)fop1))
                            + (sqrt((double)(fop2>0?fop2-1:0))-sqrt((double)fop2))
                            + (sqrt((double)(fw1+1))-sqrt((double)fw1))
                            + (sqrt((double)(fw2+1))-sqrt((double)fw2));
                /* Extra bonus when dropping a pin to fo==1 (unlocks immediate Ashenhurst/zerosat!) */
                if(fop1==2 && is_real_lut(n,op1)) dfan -= 0.25;
                if(fop2==2 && is_real_lut(n,op2)) dfan -= 0.25;
                double sc = eval_lut_pot_combo(n, nk, nins, tt_ex, &n->sim[(size_t)v*NW]) + 0.55 * dfan;
                if(nk < kv) sc -= 0.35 * (double)(kv - nk);
                int acc = (sc < best_sc - 1e-4);
                if(!acc && sa_T > 1e-5 && !found && sc > orig_sc && sc < orig_sc + 0.4) if(rng_unif(rng) < exp(-(sc-orig_sc)/sa_T)) acc=1;
                if(acc){ best_sc=sc; found=1; bnk=nk; memcpy(bnins,nins,sizeof(nins)); btt=tt_ex; }
            }
        }
        if(found){
            for(int j=0;j<n->k[v];j++) n->fo[n->ins[v*6+j]]--;
            n->k[v]=bnk; n->tt[v]=btt;
            for(int j=0;j<bnk;j++){ n->ins[v*6+j]=bnins[j]; n->fo[bnins[j]]++; }
            moves++;
        }
    }
    *p_moves += moves;
    return moves;
}

/* ========================================================================= */
/* MOVE 5C: EXACT fo==1 3-LUT TREE CROSS-BRANCH REBALANCING (u1, u2 -> v)    */
/* ========================================================================= */
static int check_ash_single(int ns, const uint8_t *F, int B_mask, int A_mask,
                            uint64_t *p_htt, uint8_t *G_out, int *p_na) {
    int nb=0, na=0, bpos[6], apos[10];
    for(int i=0;i<ns;i++){ if((B_mask>>i)&1) bpos[nb++]=i; if((A_mask>>i)&1) apos[na++]=i; }
    if(nb<2||nb>6||na>8) return 0;
    int Br=1<<nb, Ar=1<<na;
    /* Represent each column pattern up to 256 bits using uint64_t[4] */
    uint64_t cp[2][4]={{0}}, htt=0; int np=0;
    for(int br=0;br<Br;br++){
        uint64_t pat[4]={0}; int bs=0;
        for(int j=0;j<nb;j++) if((br>>j)&1) bs|=(1<<bpos[j]);
        for(int ar=0;ar<Ar;ar++){
            int si=bs; for(int j=0;j<na;j++) if((ar>>j)&1) si|=(1<<apos[j]);
            if(F[si]) pat[ar>>6]|=(1ULL<<(ar&63));
        }
        int c=-1; for(int q=0;q<np;q++) if(cp[q][0]==pat[0]&&cp[q][1]==pat[1]&&cp[q][2]==pat[2]&&cp[q][3]==pat[3]){ c=q; break; }
        if(c<0){ if(np>=2) return 0; c=np++; memcpy(cp[c],pat,sizeof(pat)); }
        if(c==1) htt|=(1ULL<<br);
    }
    *p_htt = htt; *p_na = na;
    for(int c=0;c<2;c++){
        int src = (c < np) ? c : 0;
        for(int ar=0;ar<Ar;ar++) G_out[(ar<<1)|c] = (uint8_t)((cp[src][ar>>6]>>(ar&63))&1ULL);
    }
    return 1;
}

static int run_3lut_tree_rebalance(CNet *n, int depth_mode, double sa_T, uint64_t *rng, int *p_moves, int *p_coll) {
    int moves=0, colls=0;
    for(int ti=0;ti<n->n_topo;ti++){
        int v=n->topo[ti]; if(!is_real_lut(n,v)||n->k[v]<2) continue;
        /* Collect private (fo==1) LUT fanins of v */
        int priv[6], npr=0;
        for(int j=0;j<n->k[v];j++){
            int u=n->ins[v*6+j];
            if(is_real_lut(n,u)&&n->k[u]>=2&&!n->is_po[u]&&n->fo[u]==1) priv[npr++]=u;
        }
        if(npr < 2) continue;

        for(int a=0;a<npr;a++) for(int b=a+1;b<npr;b++){
            int u1=priv[a], u2=priv[b];
            if(!n->has_lut[u1]||!n->has_lut[u2]||n->fo[u1]!=1||n->fo[u2]!=1) continue;
            int S[16], ns=0;
            for(int j=0;j<n->k[u1];j++){ int w=n->ins[u1*6+j],d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<16) S[ns++]=w; }
            for(int j=0;j<n->k[u2];j++){ int w=n->ins[u2*6+j],d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<16) S[ns++]=w; }
            for(int j=0;j<n->k[v];j++){ int w=n->ins[v*6+j]; if(w==u1||w==u2) continue; int d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<16) S[ns++]=w; }
            if(ns > 10) continue;

            int nr=1<<ns; uint8_t F[1024]; int m1[6], m2[6], mv[6];
            for(int j=0;j<n->k[u1];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u1*6+j]){m1[j]=r;break;}
            for(int j=0;j<n->k[u2];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u2*6+j]){m2[j]=r;break;}
            for(int j=0;j<n->k[v];j++){
                int w=n->ins[v*6+j];
                if(w==u1) mv[j]=-1; else if(w==u2) mv[j]=-2;
                else for(int r=0;r<ns;r++) if(S[r]==w){mv[j]=r;break;}
            }
            for(int row=0;row<nr;row++){
                int i1=0,i2=0,iv=0;
                for(int j=0;j<n->k[u1];j++) i1|=(((row>>m1[j])&1)<<j);
                for(int j=0;j<n->k[u2];j++) i2|=(((row>>m2[j])&1)<<j);
                int y1=(int)((n->tt[u1]>>i1)&1ULL), y2=(int)((n->tt[u2]>>i2)&1ULL);
                for(int j=0;j<n->k[v];j++) iv|=(((mv[j]==-1)?y1:((mv[j]==-2)?y2:((row>>mv[j])&1)))<<j);
                F[row]=(uint8_t)((n->tt[v]>>iv)&1ULL);
            }
            int full=(1<<ns)-1;

            /* 1) Check instant 3 -> 2 collapse: single bound set B1 with |B1|<=6, |S\B1|<=5, mu(B1)<=2! */
            int collapsed = 0;
            for(int bm=3; bm<full; bm++){
                int nb=__builtin_popcount((unsigned)bm); if(nb<2||nb>6) continue;
                int am=full^bm, na=ns-nb; if(na>5) continue;
                if(depth_mode){
                    int mab=0; for(int r=0;r<ns;r++) if(((bm>>r)&1)&&n->arr[S[r]]>mab) mab=n->arr[S[r]];
                    int maa=mab+1; for(int r=0;r<ns;r++) if(((am>>r)&1)&&n->arr[S[r]]>maa) maa=n->arr[S[r]];
                    if(maa+1 > n->arr[v]) continue;
                }
                uint64_t htt=0; uint8_t G[64]; int na_out=0;
                if(!check_ash_single(ns, F, bm, am, &htt, G, &na_out)) continue;
                int ku=nb, iu[6], kv1=na+1, iv1[6], bp=0, ap=0;
                for(int r=0;r<ns;r++){ if((bm>>r)&1) iu[bp++]=S[r]; if((am>>r)&1) iv1[1+(ap++)]=S[r]; }
                iv1[0]=u1; uint64_t gtt=0; for(int q=0;q<(1<<kv1);q++) if(G[q]) gtt|=(1ULL<<q);
                trim_lut(&ku,iu,&htt); trim_lut(&kv1,iv1,&gtt);
                n->k[u1]=ku; n->tt[u1]=htt; for(int j=0;j<ku;j++) n->ins[u1*6+j]=iu[j];
                n->k[v]=kv1; n->tt[v]=gtt; for(int j=0;j<kv1;j++) n->ins[v*6+j]=iv1[j];
                n->has_lut[u2]=0; colls++; collapsed=1; break;
            }
            if(collapsed) break;

            /* 2) Cross-branch 3-LUT rebalancing: F(S) = g(h1(B1), h2(B2), A) with B1 disjoint from B2! */
            double orig_sc = eval_lut_pot_combo(n,n->k[u1],&n->ins[u1*6],n->tt[u1],&n->sim[(size_t)u1*NW])
                           + eval_lut_pot_combo(n,n->k[u2],&n->ins[u2*6],n->tt[u2],&n->sim[(size_t)u2*NW])
                           + eval_lut_pot_combo(n,n->k[v],&n->ins[v*6],n->tt[v],&n->sim[(size_t)v*NW]);
            double best_sc = orig_sc; int found=0;
            int bku1=0,bku2=0,bkv=0,biu1[6],biu2[6],biv[6]; uint64_t btu1=0,btu2=0,btv=0,bus1[NW],bus2[NW];

            /* First find all valid single bound sets B1 with |B1| in [2..6] and mu(B1) <= 2 */
            int valid_b[64], nbv=0; uint64_t valid_htt[64];
            for(int bm=3; bm<full && nbv<64; bm++){
                int nb=__builtin_popcount((unsigned)bm); if(nb<2||nb>6) continue;
                int am=full^bm; if(ns-nb > 8) continue;
                if(depth_mode){
                    int mab=0; for(int r=0;r<ns;r++) if(((bm>>r)&1)&&n->arr[S[r]]>mab) mab=n->arr[S[r]];
                    if(mab+1 > n->arr[v]-1) continue;
                }
                uint64_t htt=0; uint8_t Gtmp[512]; int na_o=0;
                if(check_ash_single(ns, F, bm, am, &htt, Gtmp, &na_o)){ valid_b[nbv]=bm; valid_htt[nbv]=htt; nbv++; }
            }
            for(int i=0;i<nbv;i++) for(int j=i+1;j<nbv;j++){
                int b1=valid_b[i], b2=valid_b[j];
                if(b1 & b2) continue; /* clean disjoint pair (B1, B2)! */
                int rem = full ^ (b1 | b2);
                int nrem = __builtin_popcount((unsigned)rem);
                if(nrem > 4) continue; /* v needs (u1, u2) + rem <= 6 pins! */
                if(depth_mode){
                    int m1a=0, m2a=0;
                    for(int r=0;r<ns;r++){ if(((b1>>r)&1)&&n->arr[S[r]]>m1a) m1a=n->arr[S[r]]; if(((b2>>r)&1)&&n->arr[S[r]]>m2a) m2a=n->arr[S[r]]; }
                    if(m1a+1 > n->arr[u1] || m2a+1 > n->arr[u2]) continue;
                }
                /* Factor B1 first, producing G1(u1, S\B1), then factor B2 out of G1! */
                uint64_t h1tt=0; uint8_t G1[512]; int na1=0;
                if(!check_ash_single(ns, F, b1, full^b1, &h1tt, G1, &na1)) continue;
                /* Map S\B1 indices into G1's variables (bit 0 is u1, bits 1..na1 are S\B1) */
                int a1_vars[10], na1v=0; for(int r=0;r<ns;r++) if(!((b1>>r)&1)) a1_vars[na1v++]=r;
                int b2_in_g1 = 0, rem_in_g1 = 1; /* bit 0 = u1 stays in free set of G1! */
                for(int idx=0;idx<na1v;idx++){
                    if((b2>>a1_vars[idx])&1) b2_in_g1 |= (1<<(idx+1));
                    else rem_in_g1 |= (1<<(idx+1));
                }
                uint64_t h2tt=0; uint8_t G2[64]; int na2=0;
                if(!check_ash_single(na1+1, G1, b2_in_g1, rem_in_g1, &h2tt, G2, &na2)) continue;

                int ku1=__builtin_popcount((unsigned)b1), ku2=__builtin_popcount((unsigned)b2), kv1=na2+1;
                int iu1[6], iu2[6], iv1[6], p=0;
                for(int r=0;r<ns;r++) if((b1>>r)&1) iu1[p++]=S[r];
                p=0; for(int idx=0;idx<na1v;idx++) if((b2>>a1_vars[idx])&1) iu2[p++]=S[a1_vars[idx]];
                iv1[0]=u2; iv1[1]=u1; p=2;
                for(int idx=0;idx<na1v;idx++) if(!((b2>>a1_vars[idx])&1)) iv1[p++]=S[a1_vars[idx]];
                uint64_t gtt=0; for(int q=0;q<(1<<kv1);q++) if(G2[q]) gtt|=(1ULL<<q);
                trim_lut(&ku1,iu1,&h1tt); trim_lut(&ku2,iu2,&h2tt); trim_lut(&kv1,iv1,&gtt);

                uint64_t us1[NW], us2[NW];
                for(int w=0;w<NW;w++){
                    uint64_t iw1[6], iw2[6];
                    for(int q=0;q<ku1;q++) iw1[q]=n->sim[(size_t)iu1[q]*NW+w];
                    for(int q=0;q<ku2;q++) iw2[q]=n->sim[(size_t)iu2[q]*NW+w];
                    us1[w]=eval_lut6_w(ku1,iw1,h1tt); us2[w]=eval_lut6_w(ku2,iw2,h2tt);
                }
                uint64_t o1[NW], o2[NW];
                memcpy(o1,&n->sim[(size_t)u1*NW],sizeof(o1)); memcpy(o2,&n->sim[(size_t)u2*NW],sizeof(o2));
                memcpy(&n->sim[(size_t)u1*NW],us1,sizeof(us1)); memcpy(&n->sim[(size_t)u2*NW],us2,sizeof(us2));
                double sc = eval_lut_pot_combo(n,ku1,iu1,h1tt,us1)
                          + eval_lut_pot_combo(n,ku2,iu2,h2tt,us2)
                          + eval_lut_pot_combo(n,kv1,iv1,gtt,&n->sim[(size_t)v*NW]);
                memcpy(&n->sim[(size_t)u1*NW],o1,sizeof(o1)); memcpy(&n->sim[(size_t)u2*NW],o2,sizeof(o2));
                int acc = (sc < best_sc - 1e-4);
                if(!acc && sa_T > 1e-5 && !found && sc > orig_sc && sc < orig_sc + 0.4) if(rng_unif(rng) < exp(-(sc-orig_sc)/sa_T)) acc=1;
                if(acc){ best_sc=sc; found=1; bku1=ku1;bku2=ku2;bkv=kv1; memcpy(biu1,iu1,sizeof(iu1)); memcpy(biu2,iu2,sizeof(iu2)); memcpy(biv,iv1,sizeof(iv1)); btu1=h1tt;btu2=h2tt;btv=gtt; memcpy(bus1,us1,sizeof(us1)); memcpy(bus2,us2,sizeof(us2)); }
            }
            if(found){
                n->k[u1]=bku1;n->tt[u1]=btu1;for(int j=0;j<bku1;j++) n->ins[u1*6+j]=biu1[j];
                n->k[u2]=bku2;n->tt[u2]=btu2;for(int j=0;j<bku2;j++) n->ins[u2*6+j]=biu2[j];
                n->k[v]=bkv;n->tt[v]=btv;for(int j=0;j<bkv;j++) n->ins[v*6+j]=biv[j];
                memcpy(&n->sim[(size_t)u1*NW],bus1,sizeof(bus1)); memcpy(&n->sim[(size_t)u2*NW],bus2,sizeof(bus2));
                moves++; break;
            }
        }
    }
    *p_moves += moves; *p_coll += colls;
    return moves + colls;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 3; double sa_T = 0.0; uint64_t rng = 0x5EED555512345678ULL;
    for(int i=1;i<argc;i++){
        if(strcmp(argv[i],"--in")==0 && i+1<argc) in_p=argv[++i];
        else if(strcmp(argv[i],"--out")==0 && i+1<argc) out_p=argv[++i];
        else if(strcmp(argv[i],"--mode")==0 && i+1<argc){ if(strcmp(argv[++i],"depth")==0) depth_mode=1; }
        else if(strcmp(argv[i],"--depth")==0) depth_mode=1;
        else if(strcmp(argv[i],"--rounds")==0 && i+1<argc) rounds=atoi(argv[++i]);
        else if(strcmp(argv[i],"--sa-temp")==0 && i+1<argc) sa_T=atof(argv[++i]);
        else if(strcmp(argv[i],"--seed")==0 && i+1<argc) rng ^= (uint64_t)atoll(argv[++i]) * 0xBF58476D1CE4E5B9ULL;
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in in.blif --out out.blif [--mode size|depth] [--rounds 3] [--sa-temp 0.0]\n", argv[0]);
        return 1;
    }
    double t0 = wall_sec();
    CNet net; if (cnet_load_blif(&net, in_p) != 0) return 1;
    int l0 = cnet_rebuild(&net), lev0 = net.max_lev, e0 = 0;
    for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e0+=net.k[net.topo[i]];

    int t5a=0, t5b=0, t5c=0, tcol=0;
    for(int r=0; r<rounds; r++){
        double T = (rounds>1) ? sa_T * (1.0 - (double)r/(double)(rounds-1)) : 0.0;
        int m5a=0, m5b=0, m5c=0, cl=0;
        run_fo3_star_pump(&net, depth_mode, T, &rng, &m5a, &cl);
        cnet_rebuild(&net);
        run_2to2_pin_swap(&net, depth_mode, T, &rng, &m5b);
        cnet_rebuild(&net);
        run_3lut_tree_rebalance(&net, depth_mode, T, &rng, &m5c, &cl);
        cnet_rebuild(&net);
        t5a+=m5a; t5b+=m5b; t5c+=m5c; tcol+=cl;
        if(m5a+m5b+m5c+cl == 0) break;
    }
    int l1 = cnet_rebuild(&net), e1 = 0;
    for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e1+=net.k[net.topo[i]];
    if (depth_mode && net.max_lev > lev0) {
        fprintf(stderr, "FATAL DEPTH VIOLATION %d -> %d\n", lev0, net.max_lev);
        return 2;
    }
    cnet_write_blif(&net, out_p);
    printf("[MOVE5-DEEP T=%.2f] LUT %d->%d (d=%+d) Edge %d->%d (d=%+d) Lev %d->%d | fo3_star=%d 2to2_swap=%d tree3=%d coll=%d | %.2fs\n",
           sa_T, l0, l1, l1-l0, e0, e1, e1-e0, lev0, net.max_lev, t5a, t5b, t5c, tcol, wall_sec()-t0);
    return 0;
}
