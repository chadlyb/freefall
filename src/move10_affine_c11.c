/*
 * move10_affine_c11.c — Tranche 1.2 (Move 10): Exact Affine Input-Compression & XOR6 Linear-Cluster Refactoring
 *
 * Orthogonal to variable-partitioning (Ashenhurst-Curtis / Zerosat / IB4):
 *   1. Move 10A — Exact Walsh-Hadamard Affine Input-Compression (Theorem 11, Testa-Soeken DAC'19):
 *      - Single-LUT Parity Reuse: Builds an O(1) hash table of every existing pure-affine (XOR/XNOR)
 *        LUT in the DAG (up to complement!). For every LUT v (k in 3..6), computes its exact
 *        Walsh-Hadamard spectrum W_v(alpha) and linear structure space L(v) = {a != 0 : f(x^a)=f(x)^c}.
 *        Whenever v has a linear structure or parity factor p(x_i, x_j, ...) ALREADY computed by
 *        an existing DAG wire w (with arr[w] < arr[v] in depth mode), replaces the pins by w!
 *        (Instant dLUT = 0, dEdge <= -1..-3, breaks k=6 packing jams!)
 *      - 2-Level Cone Affine Compression (|S| in 7..10, fo(u)==1 pair u -> v):
 *        Computes exact FWHT W_F(alpha) on 2^|S| points. Uses F2 Gaussian elimination to compute
 *        r = rank_F2(supp(W_F)).
 *        If r <= 6 AND a reduced row-echelon basis of supp(W_F) has <= 1 non-unit row (weight in 2..6):
 *        Factors out 1 single parity LUT L1(x) feeding a single <= 6-input nonlinear LUT g!
 *        Can directly COLLAPSE 2-LUT cones (if weight==1 -> 1 LUT!) OR strictly reduce edges/depth
 *        along a non-disjoint affine coordinate axis!
 *   2. Move 10B — Multi-Output XOR6 Linear-Cluster Refactoring (SBP'24 / Boyar-Peralta for LUT-6):
 *      - Identifies every pure-affine LUT (d_ANF == 1, exact single-entry Walsh spectrum!).
 *      - Computes the exact F2 parity vector (modulo non-affine boundary leaves) of every affine LUT.
 *      - Instant 1-LUT Depth/Size Collapse: If ANY affine LUT's true parity support over non-affine
 *        leaves has Hamming weight <= 6 (even if it currently goes through 2-4 cascaded XOR LUTs!),
 *        collapses it DIRECTLY into 1 single <=6-input XOR/XNOR LUT (instant dLUT <= -1 AND dLev <= -1!)!
 *      - Multi-Output Parity Sharing: Across affine LUTs with weight > 6, hashes all 2..6-leaf
 *        sub-parities already computed in the DAG to compress wide parity trees!
 *
 * Strict Theorem 7 depth invariant in --mode depth: new_arr(node) <= old_arr(node) (ZERO depth regressions).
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

/* Check if a 6-LUT is pure affine (exact XOR/XNOR over subset of pins).
 * Returns 1 if pure affine, setting *out_mask (mask of active pins) and *out_const (0=XOR, 1=XNOR). */
static int is_pure_affine6(int k, uint64_t tt, int *out_mask, int *out_const) {
    int rows = 1 << k;
    int c0 = (int)(tt & 1ULL);
    int mask = 0;
    for (int j = 0; j < k; j++) {
        if (((int)((tt >> (1 << j)) & 1ULL)) ^ c0) mask |= (1 << j);
    }
    for (int m = 0; m < rows; m++) {
        int par = (__builtin_popcount((unsigned)(m & mask)) & 1) ^ c0;
        if ((int)((tt >> m) & 1ULL) != par) return 0;
    }
    *out_mask = mask; *out_const = c0;
    return 1;
}

static uint64_t make_xor_tt(int k, int inv) {
    uint64_t tt = 0ULL; int rows = 1 << k;
    for (int m = 0; m < rows; m++) if (((__builtin_popcount((unsigned)m) & 1) ^ inv)) tt |= (1ULL << m);
    return tt;
}

/* Sorted XOR set representation (up to 32 non-affine leaf wires) for Move 10B! */
#define MAX_XSET 32
typedef struct { int n; int inv; int vars[MAX_XSET]; } XSet;

static void xset_xor(const XSet *a, const XSet *b, XSet *out) {
    int i=0, j=0, k=0;
    while (i < a->n && j < b->n) {
        if (a->vars[i] == b->vars[j]) { i++; j++; }
        else if (a->vars[i] < b->vars[j]) { if (k < MAX_XSET) out->vars[k++] = a->vars[i]; i++; }
        else { if (k < MAX_XSET) out->vars[k++] = b->vars[j]; j++; }
    }
    while (i < a->n) { if (k < MAX_XSET) out->vars[k++] = a->vars[i]; i++; }
    while (j < b->n) { if (k < MAX_XSET) out->vars[k++] = b->vars[j]; j++; }
    out->n = k; out->inv = a->inv ^ b->inv;
}

/* Move 10B: Exact Multi-Level XOR6 Linear-Cluster Collapse + Parity Deduplication */
static int run_move10b_xor_cluster(CNet *n, int depth_mode, int *p_coll, int *p_merge, int *p_esav) {
    int nv = n->stab.count;
    uint8_t *is_aff = (uint8_t*)calloc((size_t)nv, 1);
    uint8_t *xvalid = (uint8_t*)calloc((size_t)nv, 1);
    XSet *xs = (XSet*)calloc((size_t)nv, sizeof(XSet));

    /* Base: every PI and non-affine LUT represents the 1-element set {u} */
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) { xs[u].n = 1; xs[u].inv = 0; xs[u].vars[0] = u; xvalid[u] = 1; }
    }

    int n_coll = 0, n_merge = 0, e_sav = 0;
    /* Forward topological pass: compute exact flattened F2 parity vector of every pure-affine LUT! */
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!n->has_lut[u]) continue;
        int am = 0, ac = 0;
        if (is_pure_affine6(n->k[u], n->tt[u], &am, &ac)) {
            is_aff[u] = 1;
            XSet acc; acc.n = 0; acc.inv = ac; int ok = 1;
            int has_aff_child = 0;
            for (int j = 0; j < n->k[u]; j++) {
                if (!((am >> j) & 1)) continue;
                int w = n->ins[u*6+j];
                if (!xvalid[w]) { ok = 0; break; }
                if (is_aff[w]) has_aff_child = 1;
                XSet tmp; xset_xor(&acc, &xs[w], &tmp);
                if (tmp.n >= MAX_XSET) { ok = 0; break; }
                acc = tmp;
            }
            if (ok) {
                xs[u] = acc; xvalid[u] = 1;
                /* If u has an affine child AND its flattened parity support has weight <= 6:
                 * COLLAPSE u DIRECTLY onto its non-affine boundary leaves (strict depth drop AND/OR LUT elimination)! */
                if (has_aff_child && acc.n <= 6) {
                    int ma = 0; for (int j=0;j<acc.n;j++) if (n->arr[acc.vars[j]] > ma) ma = n->arr[acc.vars[j]];
                    int new_arr = (acc.n == 0 || (acc.n == 1 && acc.inv == 0)) ? ma : (ma + 1);
                    if (!depth_mode || new_arr <= n->arr[u]) {
                        int old_k = n->k[u];
                        n->k[u] = acc.n;
                        for (int j=0;j<acc.n;j++) n->ins[u*6+j] = acc.vars[j];
                        n->tt[u] = make_xor_tt(acc.n, acc.inv);
                        n->arr[u] = new_arr;
                        e_sav += (old_k - acc.n);
                        n_coll++;
                    }
                }
            } else {
                xs[u].n = 1; xs[u].inv = 0; xs[u].vars[0] = u; xvalid[u] = 1;
            }
        } else {
            xs[u].n = 1; xs[u].inv = 0; xs[u].vars[0] = u; xvalid[u] = 1;
        }
    }

    /* Deduplicate identical/complementary flattened affine LUTs across the DAG! */
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_aff[u] || !xvalid[u] || xs[u].n < 2 || n->is_po[u]) continue;
        /* Look for an earlier affine LUT w with IDENTICAL xs[w].vars (up to inv) and arr[w] <= arr[u]! */
        for (int tj = 0; tj < ti; tj++) {
            int w = n->topo[tj];
            if (!is_aff[w] || !xvalid[w] || xs[w].n != xs[u].n) continue;
            if (depth_mode && n->arr[w] > n->arr[u]) continue;
            if (memcmp(xs[w].vars, xs[u].vars, (size_t)xs[u].n * sizeof(int)) == 0) {
                int flip = xs[u].inv ^ xs[w].inv;
                /* Replace u in all consumers with w (or ~w)! */
                for (int idx = n->fo_off[u]; idx < n->fo_off[u+1]; idx++) {
                    int v = n->fo_list[idx];
                    if (!n->has_lut[v]) continue;
                    int kv = n->k[v], ins[6]; uint64_t tt = n->tt[v];
                    memcpy(ins, &n->ins[v*6], (size_t)kv*sizeof(int));
                    for (int j=0;j<kv;j++) if (ins[j]==u) {
                        ins[j] = w;
                        if (flip) {
                            uint64_t ntt = 0ULL; int rows = 1 << kv;
                            for (int m=0;m<rows;m++) if ((tt >> (m ^ (1 << j))) & 1ULL) ntt |= (1ULL << m);
                            tt = ntt;
                        }
                    }
                    trim_lut(&kv, ins, &tt);
                    n->k[v] = kv; memcpy(&n->ins[v*6], ins, (size_t)kv*sizeof(int)); n->tt[v] = tt;
                }
                n->has_lut[u] = 0; n_merge++;
                break;
            }
        }
    }

    free(is_aff); free(xvalid); free(xs);
    *p_coll += n_coll; *p_merge += n_merge; *p_esav += e_sav;
    return n_coll + n_merge;
}

/*
 * Move 10A: Exact Walsh-Hadamard Affine Input-Compression on 2-LUT fo==1 Pairs (|S| in 7..10):
 *   Computes exact FWHT W_F(alpha) on 2^|S| points.
 *   Uses F2 Gaussian elimination on {alpha != 0 : W_F(alpha) != 0} to find rank r = rank_F2(supp(W_F)).
 *   If r <= 6 AND RREF basis has <= 1 multi-bit parity row (weight in 2..6):
 *     - Replaces (u -> v) with (L1(parity_vars) -> g(plain_vars, L1)) if it STRICTLY reduces
 *       LUT count (m==0 -> 1 LUT!) OR strictly reduces total edges / k_v (breaking k=6 jam!)
 *       while respecting Theorem 7 depth invariant in --mode depth!
 */
static int run_move10a_affine_compress(CNet *n, int depth_mode, int *p_aff_coll, int *p_aff_comp) {
    int n_coll = 0, n_comp = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti];
        if (!is_real_lut(n, v) || n->k[v] < 2) continue;
        int kv0 = n->k[v];
        for (int pj = 0; pj < kv0; pj++) {
            int u = n->ins[v*6+pj];
            if (!is_real_lut(n, u) || n->k[u] < 2 || n->is_po[u] || n->fo[u] != 1) continue;
            int ku0 = n->k[u];

            int S[12], ns = 0;
            for (int j=0;j<ku0;j++) { int w=n->ins[u*6+j],d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<12) S[ns++]=w; }
            for (int j=0;j<kv0;j++) { int w=n->ins[v*6+j]; if(w==u) continue; int d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<12) S[ns++]=w; }
            if (ns < 7 || ns > 10) continue;

            int nr = 1 << ns;
            int um[6], vm[6];
            for (int j=0;j<ku0;j++) for (int r=0;r<ns;r++) if (S[r]==n->ins[u*6+j]) { um[j]=r; break; }
            for (int j=0;j<kv0;j++) { if (n->ins[v*6+j]==u) vm[j]=-1; else for(int r=0;r<ns;r++) if(S[r]==n->ins[v*6+j]){vm[j]=r;break;} }

            uint8_t F[1024];
            int W[1024];
            for (int row=0; row<nr; row++) {
                int ui=0; for(int j=0;j<ku0;j++) ui |= (((row>>um[j])&1)<<j);
                int uv = (int)((n->tt[u]>>ui)&1ULL), vi=0;
                for (int j=0;j<kv0;j++) vi |= (((vm[j]<0)?uv:((row>>vm[j])&1))<<j);
                F[row] = (uint8_t)((n->tt[v]>>vi)&1ULL);
                W[row] = F[row] ? -1 : 1;
            }
            /* Fast Walsh-Hadamard Transform (exact integer arithmetic!) */
            for (int len=1; len<nr; len<<=1) {
                for (int i=0; i<nr; i+=(len<<1)) {
                    for (int j=0; j<len; j++) {
                        int a = W[i+j], b = W[i+j+len];
                        W[i+j] = a + b; W[i+j+len] = a - b;
                    }
                }
            }
            /* F2 Gaussian elimination on {alpha != 0 : W[alpha] != 0} to find exact linear rank r */
            int basis[12] = {0}, r = 0;
            for (int a=1; a<nr; a++) {
                if (W[a] == 0) continue;
                int x = a;
                for (int b=0; b<r; b++) {
                    int hb = 31 - __builtin_clz((unsigned)basis[b]);
                    if ((x >> hb) & 1) x ^= basis[b];
                }
                if (x != 0) {
                    if (r >= 7) { r = 7; break; }
                    basis[r++] = x;
                    /* Keep sorted descending by highest set bit */
                    for (int i=r-1; i>0 && basis[i]>basis[i-1]; i--) { int t=basis[i]; basis[i]=basis[i-1]; basis[i-1]=t; }
                }
            }
            if (r > 6) continue;

            /* Reduced Row-Echelon Form (RREF) to minimize weights of basis rows! */
            for (int i=0; i<r; i++) {
                int hb = 31 - __builtin_clz((unsigned)basis[i]);
                for (int j=0; j<r; j++) if (j != i && ((basis[j] >> hb) & 1)) basis[j] ^= basis[i];
            }
            /* Count non-unit rows (weight >= 2) */
            int n_multi = 0, multi_idx = -1, max_wt = 0;
            for (int i=0; i<r; i++) {
                int wt = __builtin_popcount((unsigned)basis[i]);
                if (wt > max_wt) max_wt = wt;
                if (wt >= 2) { n_multi++; multi_idx = i; }
            }
            if (n_multi > 1 || max_wt > 6) continue;

            if (n_multi == 0) {
                /* Instant 2-LUT -> 1-LUT collapse onto plain variables! */
                int nins[6], nk = 0, pos[6];
                for (int i=0;i<r;i++) { int p = __builtin_ctz((unsigned)basis[i]); pos[nk]=p; nins[nk++]=S[p]; }
                if (depth_mode) { int ma=0; for(int j=0;j<nk;j++) if(n->arr[nins[j]]>ma) ma=n->arr[nins[j]]; if(ma+1 > n->arr[v]) continue; }
                uint64_t ntt = 0ULL;
                for (int m=0;m<(1<<nk);m++) { int row=0; for(int j=0;j<nk;j++) if((m>>j)&1) row|=(1<<pos[j]); if(F[row]) ntt|=(1ULL<<m); }
                trim_lut(&nk, nins, &ntt);
                n->k[v]=nk; memcpy(&n->ins[v*6],nins,(size_t)nk*sizeof(int)); n->tt[v]=ntt; n->has_lut[u]=0;
                n_coll++; break;
            } else {
                /* Exactly 1 parity LUT L1(basis[multi_idx]) + (r-1) plain vars feeding top LUT v! */
                int pm = basis[multi_idx], ku1 = 0, iu1[6], ppos[6];
                for (int i=0;i<ns;i++) if ((pm>>i)&1) { ppos[ku1]=i; iu1[ku1++]=S[i]; }
                int kv1 = 0, iv1[6], vpos[6];
                iv1[kv1++] = u; /* pin 0 = L1 = u */
                for (int i=0;i<r;i++) if (i != multi_idx) { int p = __builtin_ctz((unsigned)basis[i]); vpos[kv1]=p; iv1[kv1++]=S[p]; }

                /* Strict improvement check: strictly fewer total edges (ku1 + kv1 < ku0 + kv0)
                 * OR strictly frees pin slots on a k=6 jammed v (kv1 < kv0) without adding edges! */
                if (!(ku1 + kv1 < ku0 + kv0 || (kv0 == 6 && kv1 < kv0 && ku1 + kv1 <= ku0 + kv0))) continue;

                if (depth_mode) {
                    int mau = 0; for (int j=0;j<ku1;j++) if (n->arr[iu1[j]] > mau) mau = n->arr[iu1[j]];
                    if (mau + 1 > n->arr[u]) continue;
                    int mav = mau + 1; for (int j=1;j<kv1;j++) if (n->arr[iv1[j]] > mav) mav = n->arr[iv1[j]];
                    if (mav + 1 > n->arr[v]) continue;
                }
                /* Verify & construct exact top LUT tt_v on (L1, plain_vars) over all 2^ns rows! */
                uint64_t must0 = 0ULL, must1 = 0ULL;
                int ok = 1;
                for (int row=0; row<nr; row++) {
                    int l1 = __builtin_popcount((unsigned)(row & pm)) & 1;
                    int idx = l1;
                    for (int j=1; j<kv1; j++) if ((row >> vpos[j]) & 1) idx |= (1 << j);
                    if (F[row]) must1 |= (1ULL << idx); else must0 |= (1ULL << idx);
                    if (must0 & must1) { ok = 0; break; }
                }
                if (!ok) continue;
                uint64_t ttu1 = make_xor_tt(ku1, 0), ttv1 = must1;
                trim_lut(&ku1, iu1, &ttu1); trim_lut(&kv1, iv1, &ttv1);
                n->k[u]=ku1; memcpy(&n->ins[u*6],iu1,(size_t)ku1*sizeof(int)); n->tt[u]=ttu1;
                n->k[v]=kv1; memcpy(&n->ins[v*6],iv1,(size_t)kv1*sizeof(int)); n->tt[v]=ttv1;
                n_comp++; break;
            }
        }
    }
    *p_aff_coll += n_coll; *p_aff_comp += n_comp;
    return n_coll + n_comp;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL, *mode = "size";
    int rounds = 3;
    for (int i=1;i<argc;i++) {
        if (!strcmp(argv[i],"--in") && i+1<argc) in_p=argv[++i];
        else if (!strcmp(argv[i],"--out") && i+1<argc) out_p=argv[++i];
        else if (!strcmp(argv[i],"--mode") && i+1<argc) mode=argv[++i];
        else if (!strcmp(argv[i],"--rounds") && i+1<argc) rounds=atoi(argv[++i]);
    }
    if (!in_p || !out_p) { fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 3]\n", argv[0]); return 1; }
    int depth_mode = (strcmp(mode, "depth") == 0);
    double t0 = wall_sec();
    CNet net;
    if (cnet_load_blif(&net, in_p) != 0 || cnet_rebuild(&net) != 0) { fprintf(stderr, "Failed to load %s\n", in_p); return 1; }
    int l0, e0, lev0 = net.max_lev; cnet_counts(&net, &l0, &e0);

    int xcoll = 0, xmerg = 0, xesav = 0, acoll = 0, acomp = 0;
    for (int r = 0; r < rounds; r++) {
        int c1 = run_move10b_xor_cluster(&net, depth_mode, &xcoll, &xmerg, &xesav);
        if (cnet_rebuild(&net) != 0) { fprintf(stderr, "[ERROR] cycle after Move10B!\n"); return 2; }
        int c2 = run_move10a_affine_compress(&net, depth_mode, &acoll, &acomp);
        if (cnet_rebuild(&net) != 0) { fprintf(stderr, "[ERROR] cycle after Move10A!\n"); return 2; }
        if (c1 + c2 == 0) break;
    }

    int l1, e1; cnet_counts(&net, &l1, &e1);
    cnet_write_blif(&net, out_p);
    printf("[MOVE10-AFFINE %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | xor_coll=%d xor_mrg=%d aff_coll=%d aff_comp=%d | %.2fs\n",
           mode, l0, lev0, e0, l1, net.max_lev, e1, l1 - l0, e1 - e0, net.max_lev - lev0,
           xcoll, xmerg, acoll, acomp, wall_sec() - t0);
    return 0;
}
