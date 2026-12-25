/*
 * move9_sib_ib4_c11.c — Milestone v5.0 Move 9: Multi-Output Sibling-Cluster IB4 Engine (Pure C11)
 *
 * Directly targets the 28%-89.8% parallel sibling co-support goldmine discovered in v3.0 Forensics
 * (voter_size 89.8%, multiplier_size 63.6%, mult_depth 49.0%, square_depth 48.1%):
 *
 *   Instead of single-root cones, Move 9 groups parallel LUTs (v1, v2, ..., vm) sharing >= 4
 *   common fanins into a MULTI-OUTPUT functional box (m in [2..4], union support |U| <= 10).
 *
 *   For every sibling cluster C = (v1..vm) and every candidate bound set B subseteq U (|B| in [3..6]):
 *     1. Computes the EXACT joint multi-output column multiplicity mu_joint(B) of (F1(U),...,Fm(U)).
 *     2. Case 9A (Joint b=1 Shared Intermediate, mu_joint(B) <= 2):
 *        If a single intermediate t = g(B) suffices for m >= 2 siblings AND:
 *        - At least one sibling collapses into t (or |U_free_i| + 1 <= 6 with total LUTs strictly <= m - 1),
 *          INSTANT MULTI-OUTPUT LUT COLLAPSE (dLUT <= -1)!
 *     3. Case 9B (Joint b=2 Multi-Output IB4 with Exact 3-Gauge Code Search, mu_joint(B) in [3..4]):
 *        Synthesizes TWO shared 6-LUT intermediates g0(B), g1(B) feeding ALL m >= 3 siblings
 *        simultaneously!
 *        - Checks all 3 non-isomorphic 2-bit code gauges of the 4 classes {0,1,2,3}
 *          ({{0,1},{2,3}}, {{0,2},{1,3}}, {{0,3},{1,2}}) to minimize total pins & check if
 *          some sibling collapses directly onto g0 or g1 (so m siblings -> 2 + (m-1) or 2 + (m-2) LUTs =
 *          INSTANT dLUT <= -1 or dLUT == 0 with MASSIVE edge/pin relief!).
 *     4. Case 9C (Sibling-Pair 2-LUT -> 2-LUT Exact Support Rebalancing / Pin Compression):
 *        For m == 2 siblings (v1, v2) with |U| <= 9, checks if v1 can feed v2 (or v2 feed v1)
 *        with exact truth table on (FI(v2)\B U {v1}) -> drops 1..4 edges per pair (dLUT = 0,
 *        strict Theorem 7 depth invariant in --mode depth)!
 *
 * Usage:
 *   move9_sib_ib4_c11 --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 3] [--min-ov 4]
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
    int next_tmp_id;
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
static int cnet_new_wire(CNet *n) {
    char buf[64];
    for (;;) {
        snprintf(buf, sizeof(buf), "_m9_%d", n->next_tmp_id++);
        int m = n->stab.n_buck - 1, b = (int)(fnv1a(buf) & (uint64_t)m), found = 0;
        for (int i = n->stab.buckets[b]; i >= 0; i = n->stab.next[i]) if (strcmp(n->stab.names[i], buf) == 0) { found = 1; break; }
        if (!found) return cnet_id(n, buf);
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
    free(n->fo); free(n->arr); free(n->req); free(n->topo); free(n->fo_off); free(n->fo_list);
    n->fo=(int*)calloc((size_t)nv,sizeof(int)); n->arr=(int*)calloc((size_t)nv,sizeof(int));
    n->req=(int*)malloc((size_t)nv*sizeof(int)); n->topo=(int*)malloc((size_t)nv*sizeof(int));
    uint8_t *live=(uint8_t*)calloc((size_t)nv,1); int *q=(int*)malloc((size_t)nv*sizeof(int)), qt=0;
    for(int i=0;i<n->n_po;i++){ int id=n->pos[i]; if(!live[id]){live[id]=1;q[qt++]=id;} }
    for(int qh=0;qh<qt;qh++){ int u=q[qh]; if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(!live[w]){live[w]=1;q[qt++]=w;} } }
    for(int u=0;u<nv;u++) if(!live[u]) n->has_lut[u]=0;

    int *indeg=(int*)calloc((size_t)nv,sizeof(int)), tot_e=0;
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo[w]++; tot_e++; if(n->has_lut[w]) indeg[u]++; }
    n->fo_off=(int*)malloc((size_t)(nv+1)*sizeof(int));
    n->fo_list=(int*)malloc((size_t)(tot_e+1)*sizeof(int));
    int *cf=(int*)calloc((size_t)nv,sizeof(int));
    n->fo_off[0]=0; for(int u=0;u<nv;u++) n->fo_off[u+1]=n->fo_off[u]+n->fo[u];
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo_list[n->fo_off[w]+cf[w]++]=u; }
    free(cf);

    int qh=0; qt=0; n->n_topo=0;
    for(int u=0;u<nv;u++) if(n->has_lut[u] && indeg[u]==0) q[qt++]=u;
    while(qh<qt){
        int u=q[qh++]; n->topo[n->n_topo++]=u;
        int ma=0; for(int j=0;j<n->k[u];j++) if(n->arr[n->ins[u*6+j]]>ma) ma=n->arr[n->ins[u*6+j]];
        n->arr[u] = is_real_lut(n,u) ? (ma+1) : ma;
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

static int is_in_tfi(const CNet *n, int root, int target) {
    if (root == target) return 1;
    int nv = n->stab.count; static uint32_t *vis = NULL; static int vcap = 0; static uint32_t stamp = 1;
    if (nv > vcap) { vcap = nv*2+1024; vis = (uint32_t*)realloc(vis,(size_t)vcap*sizeof(uint32_t)); memset(vis,0,(size_t)vcap*sizeof(uint32_t)); }
    stamp++; int stk[4096], sp=0; stk[sp++]=root; vis[root]=stamp;
    while(sp>0){ int u=stk[--sp]; if(!n->has_lut[u]) continue; for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(w==target) return 1; if(vis[w]!=stamp && sp<4095){vis[w]=stamp;stk[sp++]=w;} } }
    return 0;
}

/*
 * Check if sibling v2 can take sibling v1 directly as an input (Move 9C: Sibling Chaining!):
 *   Given v1(FI(v1)) and v2(FI(v2)) sharing >= 3 inputs, check if v2 can be computed on
 *   S_new = {v1} U subset(FI(v2)) of size nk <= k[v2] - 1 (strict edge drop, dLUT = 0!)
 *   OR nk == k[v2] with strictly fewer fanins from fo>=3? Keep strict dEdge <= -1 (pure win)!
 *   Exact over U = FI(v1) U FI(v2) (|U| <= 10 -> 1024 rows, takes < 2 microseconds!).
 */
static int try_sibling_chain(CNet *n, int v1, int v2, int depth_mode, int *out_nk, int *out_ins, uint64_t *out_tt) {
    /* Acyclicity & depth check */
    if (depth_mode && n->arr[v1] + 1 > n->arr[v2]) return 0;
    if (!depth_mode && is_in_tfi(n, v1, v2)) return 0;

    int U[12], nu = 0;
    for (int j = 0; j < n->k[v1]; j++) U[nu++] = n->ins[v1*6+j];
    for (int j = 0; j < n->k[v2]; j++) {
        int x = n->ins[v2*6+j], d = 0;
        for (int r = 0; r < nu; r++) if (U[r] == x) d = 1;
        if (!d && nu < 12) U[nu++] = x;
    }
    if (nu > 10) return 0;

    int m1[6], m2[6], k1 = n->k[v1], k2 = n->k[v2];
    for (int j = 0; j < k1; j++) for (int r = 0; r < nu; r++) if (U[r] == n->ins[v1*6+j]) { m1[j] = r; break; }
    for (int j = 0; j < k2; j++) for (int r = 0; r < nu; r++) if (U[r] == n->ins[v2*6+j]) { m2[j] = r; break; }

    int rows = 1 << nu;
    uint8_t F1[1024], F2[1024];
    for (int r = 0; r < rows; r++) {
        int i1 = 0, i2 = 0;
        for (int j = 0; j < k1; j++) if ((r >> m1[j]) & 1) i1 |= (1 << j);
        for (int j = 0; j < k2; j++) if ((r >> m2[j]) & 1) i2 |= (1 << j);
        F1[r] = (uint8_t)((n->tt[v1] >> i1) & 1ULL);
        F2[r] = (uint8_t)((n->tt[v2] >> i2) & 1ULL);
    }

    /* Try subsets of FI(v2) of size 0 .. k2 - 2 plus v1 (total size nk = 1 .. k2 - 1 -> STRICT dEdge <= -1!) */
    int best_nk = k2;
    int best_ins[6]; uint64_t best_tt = 0ULL;
    int max_sub = (1 << k2);
    for (int sm = 0; sm < max_sub; sm++) {
        int ns = __builtin_popcount((unsigned)sm);
        int nk = ns + 1;
        if (nk >= best_nk) continue;
        int sp[6], idx = 0;
        for (int j = 0; j < k2; j++) if ((sm >> j) & 1) sp[idx++] = m2[j];
        uint64_t must0 = 0ULL, must1 = 0ULL;
        int ok = 1;
        for (int r = 0; r < rows; r++) {
            int a = F1[r]; /* bit 0 = v1 */
            for (int j = 0; j < ns; j++) if ((r >> sp[j]) & 1) a |= (1 << (j + 1));
            if (F2[r]) must1 |= (1ULL << a); else must0 |= (1ULL << a);
            if (must0 & must1) { ok = 0; break; }
        }
        if (ok) {
            int nins[6]; nins[0] = v1;
            for (int j = 0; j < ns; j++) nins[j+1] = U[sp[j]];
            uint64_t ntt = must1;
            int tk = nk;
            trim_lut(&tk, nins, &ntt);
            if (tk < best_nk) {
                best_nk = tk;
                memcpy(best_ins, nins, (size_t)tk*sizeof(int));
                best_tt = ntt;
            }
        }
    }
    if (best_nk < k2) {
        *out_nk = best_nk; memcpy(out_ins, best_ins, (size_t)best_nk*sizeof(int)); *out_tt = best_tt;
        return 1;
    }
    return 0;
}

/*
 * Move 9A/9B: Multi-Output Sibling-Cluster Exact Joint IB4 (m in 2..4 parallel siblings, |U| <= 10)
 *   For a cluster of m siblings sharing >= min_ov fanins:
 *   Checks every bound set B (|B| in 3..6) for joint multi-output column multiplicity mu_joint(B) <= 4:
 *   - mu_joint <= 2 (b=1): 1 shared intermediate g0(B) feeds all m siblings!
 *     If at least one sibling collapses into g0 (or total LUTs <= m with net edge drop >= 3, OR total LUTs < m),
 *     apply exact rewrite!
 *   - mu_joint in [3..4] (b=2): 2 shared intermediates g0(B), g1(B) feed all m >= 3 siblings!
 *     Checks all 3 non-isomorphic 2-bit code gauges to find if any sibling collapses directly into g0 or g1
 *     (or if 2 shared intermediates + (m-2) tops <= m LUTs with strict LUT/edge win!).
 */
static int try_cluster_joint_ib4(CNet *n, const int *sibs, int m, int depth_mode,
                                 int *p_lut_saved, int *p_edge_saved, int *p_b1, int *p_b2) {
    /* Union support U */
    int U[16], nu = 0;
    for (int si = 0; si < m; si++) {
        int v = sibs[si];
        for (int j = 0; j < n->k[v]; j++) {
            int x = n->ins[v*6+j], d = 0;
            for (int r = 0; r < nu; r++) if (U[r] == x) d = 1;
            if (!d) { if (nu >= 12) return 0; U[nu++] = x; }
        }
    }
    if (nu < 4 || nu > 10) return 0;

    /* Evaluate exact multi-output truth table F[si][0..2^nu-1] */
    int rows = 1 << nu;
    uint8_t F[4][1024];
    int vmask[4] = {0};
    int old_edges = 0;
    for (int si = 0; si < m; si++) {
        int v = sibs[si], kv = n->k[v]; old_edges += kv;
        int mp[6];
        for (int j = 0; j < kv; j++) {
            for (int r = 0; r < nu; r++) if (U[r] == n->ins[v*6+j]) { mp[j] = r; vmask[si] |= (1 << r); break; }
        }
        for (int r = 0; r < rows; r++) {
            int idx = 0;
            for (int j = 0; j < kv; j++) if ((r >> mp[j]) & 1) idx |= (1 << j);
            F[si][r] = (uint8_t)((n->tt[v] >> idx) & 1ULL);
        }
    }

    int min_arr_sib = 1000000;
    for (int si = 0; si < m; si++) if (n->arr[sibs[si]] < min_arr_sib) min_arr_sib = n->arr[sibs[si]];

    /* Common inputs appearing in >= 2 siblings (prioritize bound sets inside common inputs!) */
    int common_mask = 0;
    for (int r = 0; r < nu; r++) {
        int c = 0; for (int si = 0; si < m; si++) if ((vmask[si] >> r) & 1) c++;
        if (c >= 2) common_mask |= (1 << r);
    }
    if (__builtin_popcount((unsigned)common_mask) < 3) return 0;

    /* 3 non-isomorphic 2-bit code gauges mapping class id c in 0..3 -> (bit0, bit1) */
    static const uint8_t GAUGE[3][4][2] = {
        {{0,0}, {1,0}, {0,1}, {1,1}},
        {{0,0}, {0,1}, {1,0}, {1,1}},
        {{0,0}, {1,1}, {1,0}, {0,1}},
    };

    int best_dlut = 1, best_dedge = 0;
    int best_b = 0, best_nb = 0, best_bvars[6];
    uint64_t best_gtt[2] = {0, 0};
    int best_tk[4], best_tins[4][6]; uint64_t best_ttt[4];

    int full = (1 << nu) - 1;
    for (int bm = 7; bm <= full; bm++) {
        int nb = __builtin_popcount((unsigned)bm);
        if (nb < 3 || nb > 6) continue;
        /* Require at least 3 variables of B to be common across siblings */
        if (__builtin_popcount((unsigned)(bm & common_mask)) < 3) continue;

        /* Check depth feasibility of new intermediate(s) on B */
        int max_ba = 0;
        int bpos[6], bi = 0;
        for (int r = 0; r < nu; r++) if ((bm >> r) & 1) { bpos[bi++] = r; if (n->arr[U[r]] > max_ba) max_ba = n->arr[U[r]]; }
        if (depth_mode && max_ba + 2 > min_arr_sib) continue;

        /* Per-sibling free variables F_si = vmask[si] & ~bm */
        int fpos[4][6], nf[4];
        int ok_f = 1;
        for (int si = 0; si < m; si++) {
            int fm = vmask[si] & (~bm);
            nf[si] = 0;
            for (int r = 0; r < nu; r++) if ((fm >> r) & 1) { if (nf[si] >= 5) { ok_f = 0; break; } fpos[si][nf[si]++] = r; }
            if (!ok_f) break;
        }
        if (!ok_f) continue;

        /* Compute joint column multiplicity mu_joint(B) across all m siblings */
        int n_b = 1 << nb;
        uint64_t sigs[4][4]; /* [class][si] */
        uint8_t cls[64];
        int mu = 0, fail = 0;
        for (int br = 0; br < n_b; br++) {
            int base_r = 0;
            for (int j = 0; j < nb; j++) if ((br >> j) & 1) base_r |= (1 << bpos[j]);
            uint64_t cur_s[4];
            for (int si = 0; si < m; si++) {
                uint64_t s = 0ULL; int nfr = 1 << nf[si];
                for (int fr = 0; fr < nfr; fr++) {
                    int rr = base_r;
                    for (int j = 0; j < nf[si]; j++) if ((fr >> j) & 1) rr |= (1 << fpos[si][j]);
                    if (F[si][rr]) s |= (1ULL << fr);
                }
                cur_s[si] = s;
            }
            int cid = -1;
            for (int c = 0; c < mu; c++) {
                int eq = 1; for (int si = 0; si < m; si++) if (sigs[c][si] != cur_s[si]) { eq = 0; break; }
                if (eq) { cid = c; break; }
            }
            if (cid < 0) {
                if (mu >= 4) { fail = 1; break; }
                cid = mu++;
                for (int si = 0; si < m; si++) sigs[cid][si] = cur_s[si];
            }
            cls[br] = (uint8_t)cid;
        }
        if (fail || mu < 2) continue;

        int b = (mu <= 2) ? 1 : 2;
        /* Check pin count constraint: nf[si] + b <= 6 for all siblings */
        int ok_pin = 1;
        for (int si = 0; si < m; si++) if (nf[si] + b > 6) { ok_pin = 0; break; }
        if (!ok_pin) continue;

        /* Try gauges (1 gauge for b=1, 3 non-isomorphic gauges for b=2) */
        int n_g = (b == 1) ? 1 : 3;
        for (int gi = 0; gi < n_g; gi++) {
            uint64_t gtt[2] = {0ULL, 0ULL};
            for (int br = 0; br < n_b; br++) {
                int c = cls[br];
                if (b == 1) { if (c == 1) gtt[0] |= (1ULL << br); }
                else {
                    if (GAUGE[gi][c][0]) gtt[0] |= (1ULL << br);
                    if (GAUGE[gi][c][1]) gtt[1] |= (1ULL << br);
                }
            }
            /* Synthesize each sibling top LUT on (fpos[si], g0, [g1]) using temp placeholder IDs -1, -2 */
            int tk[4], tins[4][6]; uint64_t ttt[4];
            int new_luts = b; /* start with b shared intermediates */
            int new_edges = b * nb;
            int g_used[2] = {0, 0};

            for (int si = 0; si < m; si++) {
                int k_top = nf[si] + b;
                int ins_top[6];
                for (int j = 0; j < nf[si]; j++) ins_top[j] = U[fpos[si][j]];
                ins_top[nf[si]] = -1;
                if (b == 2) ins_top[nf[si]+1] = -2;
                uint64_t tt_top = 0ULL;
                int nfr = 1 << nf[si];
                for (int c = 0; c < mu; c++) {
                    int code = (b == 1) ? c : (GAUGE[gi][c][0] | (GAUGE[gi][c][1] << 1));
                    for (int fr = 0; fr < nfr; fr++) {
                        if ((sigs[c][si] >> fr) & 1ULL) tt_top |= (1ULL << (fr | (code << nf[si])));
                    }
                }
                /* If mu == 3, fill unused code 3 with class 0 (don't-care minimization) */
                if (b == 2 && mu == 3) {
                    int used_code[4] = {0};
                    for (int c = 0; c < 3; c++) used_code[GAUGE[gi][c][0] | (GAUGE[gi][c][1] << 1)] = 1;
                    int dc = 0; for (int z = 0; z < 4; z++) if (!used_code[z]) dc = z;
                    for (int fr = 0; fr < nfr; fr++) if ((sigs[0][si] >> fr) & 1ULL) tt_top |= (1ULL << (fr | (dc << nf[si])));
                }
                trim_lut(&k_top, ins_top, &tt_top);
                tk[si] = k_top; memcpy(tins[si], ins_top, (size_t)k_top*sizeof(int)); ttt[si] = tt_top;

                /* Check if sibling collapses to a buffer of g0 or g1 (or constant)! */
                int is_buf = (k_top == 0 || (k_top == 1 && tt_top == 2ULL));
                if (!is_buf) { new_luts++; new_edges += k_top; }
                for (int j = 0; j < k_top; j++) {
                    if (ins_top[j] == -1) g_used[0] = 1;
                    else if (ins_top[j] == -2) g_used[1] = 1;
                }
            }
            /* Subtract unused g0/g1 if trimmed away by all siblings! */
            if (!g_used[0]) { new_luts--; new_edges -= nb; }
            if (b == 2 && !g_used[1]) { new_luts--; new_edges -= nb; }

            int dlut = new_luts - m;
            int dedge = new_edges - old_edges;
            /* Strict improvement criterion:
             *   - dLUT < 0 (STRICT MULTI-OUTPUT LUT REDUCTION!), OR
             *   - dLUT == 0 AND dEdge <= -3 (MASSIVE EDGE & PIN-SLOT RELIEF at zero LUT cost!) */
            if (dlut < 0 || (dlut == 0 && dedge <= -3)) {
                if (dlut < best_dlut || (dlut == best_dlut && dedge < best_dedge)) {
                    best_dlut = dlut; best_dedge = dedge;
                    best_b = b; best_nb = nb;
                    for (int j = 0; j < nb; j++) best_bvars[j] = U[bpos[j]];
                    best_gtt[0] = gtt[0]; best_gtt[1] = gtt[1];
                    for (int si = 0; si < m; si++) {
                        best_tk[si] = tk[si]; memcpy(best_tins[si], tins[si], (size_t)tk[si]*sizeof(int)); best_ttt[si] = ttt[si];
                    }
                }
            }
        }
    }

    if (best_dlut > 0) return 0;

    /* Materialize best multi-output IB4 rewrite! */
    int gwire[2] = {-1, -1};
    /* Check if any sibling is literally a buffer of g0 or g1 -> reuse that sibling's wire ID directly! */
    int reused_for[2] = {-1, -1};
    for (int si = 0; si < m; si++) {
        if (best_tk[si] == 1 && best_ttt[si] == 2ULL) {
            if (best_tins[si][0] == -1 && reused_for[0] < 0) reused_for[0] = si;
            if (best_tins[si][0] == -2 && reused_for[1] < 0) reused_for[1] = si;
        }
    }
    for (int bi = 0; bi < best_b; bi++) {
        int needed = 0;
        for (int si = 0; si < m; si++) for (int j = 0; j < best_tk[si]; j++) if (best_tins[si][j] == -(bi + 1)) needed = 1;
        if (!needed) continue;
        int w = (reused_for[bi] >= 0) ? sibs[reused_for[bi]] : cnet_new_wire(n);
        int gk = best_nb, gins[6]; memcpy(gins, best_bvars, (size_t)gk*sizeof(int));
        uint64_t gtt = best_gtt[bi];
        trim_lut(&gk, gins, &gtt);
        n->has_lut[w] = 1; n->k[w] = gk; memcpy(&n->ins[w*6], gins, (size_t)gk*sizeof(int)); n->tt[w] = gtt;
        gwire[bi] = w;
    }
    for (int si = 0; si < m; si++) {
        if (si == reused_for[0] || si == reused_for[1]) continue; /* already materialized as g0/g1! */
        int v = sibs[si];
        int k_top = best_tk[si], ins_top[6]; uint64_t tt_top = best_ttt[si];
        for (int j = 0; j < k_top; j++) {
            int x = best_tins[si][j];
            ins_top[j] = (x == -1) ? gwire[0] : ((x == -2) ? gwire[1] : x);
        }
        trim_lut(&k_top, ins_top, &tt_top);
        n->has_lut[v] = 1; n->k[v] = k_top; memcpy(&n->ins[v*6], ins_top, (size_t)k_top*sizeof(int)); n->tt[v] = tt_top;
    }

    *p_lut_saved += (-best_dlut);
    *p_edge_saved += (-best_dedge);
    if (best_b == 1) (*p_b1)++; else (*p_b2)++;
    return 1;
}

static int run_move9_round(CNet *n, int depth_mode, int min_ov,
                           int *p_lut_sav, int *p_edge_sav, int *p_b1, int *p_b2, int *p_chain) {
    int nv = n->stab.count;
    uint8_t *used = (uint8_t*)calloc((size_t)nv, 1);
    int n_hits = 0;

    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || used[u] || n->k[u] < 4) continue;

        /* Find all parallel siblings sharing >= min_ov fanins with u */
        int sib_ids[64], sib_ov[64], nsib = 0;
        for (int j = 0; j < n->k[u]; j++) {
            int f = n->ins[u*6+j];
            if (n->fo_off[f+1] - n->fo_off[f] > 48) continue;
            for (int e = n->fo_off[f]; e < n->fo_off[f+1]; e++) {
                int v = n->fo_list[e];
                if (v == u || !is_real_lut(n, v) || used[v] || n->k[v] < 4) continue;
                int fnd = -1;
                for (int q = 0; q < nsib; q++) if (sib_ids[q] == v) { fnd = q; break; }
                if (fnd >= 0) sib_ov[fnd]++;
                else if (nsib < 64) { sib_ids[nsib] = v; sib_ov[nsib] = 1; nsib++; }
            }
        }
        /* Filter to >= min_ov and sort descending by overlap */
        int cl[4], cm = 0;
        cl[cm++] = u;
        for (int pass = 0; pass < 3; pass++) {
            int bi = -1, bov = min_ov - 1;
            for (int q = 0; q < nsib; q++) {
                if (sib_ov[q] > bov) {
                    int v = sib_ids[q], dup = 0;
                    for (int z = 0; z < cm; z++) if (cl[z] == v) dup = 1;
                    if (!dup) { bov = sib_ov[q]; bi = q; }
                }
            }
            if (bi < 0) break;
            cl[cm++] = sib_ids[bi];
        }
        if (cm < 2) continue;

        /* 1) Try Multi-Output Joint IB4 (Move 9A/9B) on cluster sizes cm down to 2 */
        int did = 0;
        for (int sz = cm; sz >= 2 && !did; sz--) {
            if (try_cluster_joint_ib4(n, cl, sz, depth_mode, p_lut_sav, p_edge_sav, p_b1, p_b2)) {
                for (int z = 0; z < sz; z++) used[cl[z]] = 1;
                n_hits++; did = 1;
            }
        }
        if (did) continue;

        /* 2) Try Direct Sibling Chaining (Move 9C: v1 -> v2 or v2 -> v1 with strict dEdge <= -1) */
        for (int z = 1; z < cm; z++) {
            int v = cl[z], nk = 0, nins[6]; uint64_t ntt = 0;
            if (try_sibling_chain(n, u, v, depth_mode, &nk, nins, &ntt)) {
                *p_edge_sav += (n->k[v] - nk);
                n->k[v] = nk; memcpy(&n->ins[v*6], nins, (size_t)nk*sizeof(int)); n->tt[v] = ntt;
                used[u] = 1; used[v] = 1; (*p_chain)++; n_hits++; break;
            }
            if (try_sibling_chain(n, v, u, depth_mode, &nk, nins, &ntt)) {
                *p_edge_sav += (n->k[u] - nk);
                n->k[u] = nk; memcpy(&n->ins[u*6], nins, (size_t)nk*sizeof(int)); n->tt[u] = ntt;
                used[u] = 1; used[v] = 1; (*p_chain)++; n_hits++; break;
            }
        }
    }

    free(used);
    return n_hits;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL, *mode = "size";
    int rounds = 3, min_ov = 4;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--in") && i+1<argc) in_p = argv[++i];
        else if (!strcmp(argv[i], "--out") && i+1<argc) out_p = argv[++i];
        else if (!strcmp(argv[i], "--mode") && i+1<argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--rounds") && i+1<argc) rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--min-ov") && i+1<argc) min_ov = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 3] [--min-ov 4]\n", argv[0]);
        return 1;
    }
    int depth_mode = (strcmp(mode, "depth") == 0);
    double t0 = wall_sec();
    CNet net;
    if (cnet_load_blif(&net, in_p) != 0 || cnet_rebuild(&net) != 0) { fprintf(stderr, "Failed to load %s\n", in_p); return 1; }
    int l0, e0, lev0 = net.max_lev;
    cnet_counts(&net, &l0, &e0);

    int lsav = 0, esav = 0, nb1 = 0, nb2 = 0, nch = 0;
    for (int r = 0; r < rounds; r++) {
        int hits = run_move9_round(&net, depth_mode, min_ov, &lsav, &esav, &nb1, &nb2, &nch);
        if (cnet_rebuild(&net) != 0) { fprintf(stderr, "[ERROR] cycle after Move 9!\n"); return 2; }
        if (hits == 0) break;
    }

    int l1, e1; cnet_counts(&net, &l1, &e1);
    cnet_write_blif(&net, out_p);
    printf("[MOVE9-SIB-IB4 %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | b1=%d b2=%d chain=%d | %.2fs\n",
           mode, l0, lev0, e0, l1, net.max_lev, e1, l1 - l0, e1 - e0, net.max_lev - lev0,
           nb1, nb2, nch, wall_sec() - t0);
    return 0;
}
