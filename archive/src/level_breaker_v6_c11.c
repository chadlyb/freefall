/*
 * level_breaker_v6_c11.c — Tranche 1.1 (Move 7 v6.0):
 *   Exact Delay-Oriented Ashenhurst-Curtis Decomposition with Non-Disjoint Shared Set (SS != empty)
 *   + Min-Vertex-Cut Critical Bottleneck Targeting + Continuous ACD Deficit (Delta_ACD) Forensics
 *
 * Implements IWLS 2024 (Tempia Calvino, Mishchenko, De Micheli, Brayton) Delay-ACD with Shared Set:
 *   Given a critical LUT v (arr[v] == L, slack[v] == 0) and target arrival T = L - 1:
 *   1. Extract cut C (|C| <= 14) with arr[x] <= T - 1 for all x in C.
 *      Partition C = FS (arr == T - 1, size p) U X_early (arr <= T - 2, size q).
 *   2. For every Shared Set SS subseteq X_early of size s in {0, 1, 2} (with p + s <= 5):
 *      Let BS = X_early \ SS (size q - s).
 *      For each assignment sigma in {0,1}^s of SS, compute exact column multiplicity mu_sigma
 *      of F|_{SS=sigma}(BS, FS) across rows of BS. Let mu_max = max_sigma mu_sigma, r = ceil(log2(mu_max)).
 *      Theorem 10 (Shared-Set Delay-ACD):
 *        A 2-level arrival <= T realization h(FS, SS, g_0(BS,SS)..g_{r-1}(BS,SS)) exists IFF:
 *            p + s + r <= 6   AND   each g_b(BS, SS) is realizable in arrival <= T - 1!
 *      Crucially, moving 1-2 high-influence pins into SS often slashes mu from 8 -> 2,
 *      breaking blk_mu jams where disjoint ACD (SS = empty) had no solution!
 *   3. Also computes exact continuous ACD deficit:
 *        Delta_ACD(v) = min_{SS} (|FS| + |SS| + ceil(log2(mu_max)) - 6)
 *      and identifies the narrowest critical level L_neck = argmin_{L in 2..L_max} crit_width[L]
 *      so Phase B targets the narrowest separator of the slack==0 wall first!
 *
 * Usage:
 *   level_breaker_v6_c11 --in <in.blif> --out <out.blif> [--max-passes 6] [--max-add 5] [--max-cut 14] [--zero-cost-only]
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
    uint64_t *tt;
    int next_tmp_id;
} CNet;

static void cnet_grow(CNet *n, int need) {
    if (need <= n->cap) return;
    int nc = n->cap ? n->cap : 4096; while (nc < need) nc *= 2;
    n->is_pi=(uint8_t*)realloc(n->is_pi,(size_t)nc); n->is_po=(uint8_t*)realloc(n->is_po,(size_t)nc);
    n->has_lut=(uint8_t*)realloc(n->has_lut,(size_t)nc); n->k=(int*)realloc(n->k,(size_t)nc*sizeof(int));
    n->ins=(int*)realloc(n->ins,(size_t)nc*6*sizeof(int)); n->tt=(uint64_t*)realloc(n->tt,(size_t)nc*sizeof(uint64_t));
    n->arr=(int*)realloc(n->arr,(size_t)nc*sizeof(int)); n->req=(int*)realloc(n->req,(size_t)nc*sizeof(int));
    memset(n->is_pi+n->cap,0,(size_t)(nc-n->cap)); memset(n->is_po+n->cap,0,(size_t)(nc-n->cap));
    memset(n->has_lut+n->cap,0,(size_t)(nc-n->cap)); memset(n->k+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    memset(n->tt+n->cap,0,(size_t)(nc-n->cap)*sizeof(uint64_t));
    memset(n->arr+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    memset(n->req+n->cap,0,(size_t)(nc-n->cap)*sizeof(int));
    n->cap = nc;
}
static int cnet_id(CNet *n, const char *s) { int id = strtab_intern(&n->stab, s); cnet_grow(n, n->stab.count + 16); return id; }
static int cnet_new_wire(CNet *n) {
    char buf[64];
    for (;;) {
        snprintf(buf, sizeof(buf), "_lb6_%d", n->next_tmp_id++);
        int m = n->stab.n_buck - 1, b = (int)(fnv1a(buf) & (uint64_t)m), found = 0;
        for (int i = n->stab.buckets[b]; i >= 0; i = n->stab.next[i]) if (strcmp(n->stab.names[i], buf) == 0) { found = 1; break; }
        if (!found) return cnet_id(n, buf);
    }
}
static inline int is_real_lut(const CNet *n, int u) { return n->has_lut[u] && n->k[u] > 0 && !(n->k[u] == 1 && n->tt[u] == 2ULL); }

static void trim_and_sort_lut(int *pk, int *ins, uint64_t *ptt) {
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
    int perm[6] = {0,1,2,3,4,5};
    for (int i=0;i<k;i++) for (int j=i+1;j<k;j++) if (ins[perm[j]] < ins[perm[i]]) { int tmp=perm[i]; perm[i]=perm[j]; perm[j]=tmp; }
    int nins[6]; uint64_t ntt = 0; int rows = 1 << k;
    for (int i=0;i<k;i++) nins[i] = ins[perm[i]];
    for (int r=0;r<rows;r++) {
        int old_r = 0; for (int i=0;i<k;i++) if ((r >> i) & 1) old_r |= (1 << perm[i]);
        if ((tt >> old_r) & 1ULL) ntt |= (1ULL << r);
    }
    for (int i=0;i<k;i++) ins[i] = nins[i];
    *pk = k; *ptt = ntt;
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

static void cnet_free(CNet *n) {
    for (int i = 0; i < n->stab.count; i++) free(n->stab.names[i]);
    free(n->stab.names); free(n->stab.next); free(n->stab.buckets);
    free(n->pis); free(n->pos); free(n->is_pi); free(n->is_po); free(n->has_lut);
    free(n->k); free(n->ins); free(n->tt); free(n->fo); free(n->arr); free(n->req); free(n->topo);
}

static void cnet_clone(const CNet *src, CNet *dst) {
    memset(dst, 0, sizeof(*dst));
    strcpy(dst->model, src->model);
    strtab_init(&dst->stab, src->stab.cap);
    for (int i = 0; i < src->stab.count; i++) strtab_intern(&dst->stab, src->stab.names[i]);
    dst->cap = src->cap;
    dst->n_pi = src->n_pi; dst->pis = (int*)malloc((size_t)(src->n_pi+1)*sizeof(int)); memcpy(dst->pis, src->pis, (size_t)src->n_pi*sizeof(int));
    dst->n_po = src->n_po; dst->pos = (int*)malloc((size_t)(src->n_po+1)*sizeof(int)); memcpy(dst->pos, src->pos, (size_t)src->n_po*sizeof(int));
    dst->is_pi = (uint8_t*)malloc((size_t)dst->cap); memcpy(dst->is_pi, src->is_pi, (size_t)dst->cap);
    dst->is_po = (uint8_t*)malloc((size_t)dst->cap); memcpy(dst->is_po, src->is_po, (size_t)dst->cap);
    dst->has_lut = (uint8_t*)malloc((size_t)dst->cap); memcpy(dst->has_lut, src->has_lut, (size_t)dst->cap);
    dst->k = (int*)malloc((size_t)dst->cap*sizeof(int)); memcpy(dst->k, src->k, (size_t)dst->cap*sizeof(int));
    dst->ins = (int*)malloc((size_t)dst->cap*6*sizeof(int)); memcpy(dst->ins, src->ins, (size_t)dst->cap*6*sizeof(int));
    dst->tt = (uint64_t*)malloc((size_t)dst->cap*sizeof(uint64_t)); memcpy(dst->tt, src->tt, (size_t)dst->cap*sizeof(uint64_t));
    dst->arr = (int*)calloc((size_t)dst->cap, sizeof(int));
    dst->req = (int*)calloc((size_t)dst->cap, sizeof(int));
    dst->next_tmp_id = src->next_tmp_id;
}

static int cnet_rebuild(CNet *n) {
    int nv = n->stab.count;
    cnet_grow(n, nv + 16);
    free(n->fo); free(n->topo);
    n->fo=(int*)calloc((size_t)nv,sizeof(int)); n->topo=(int*)malloc((size_t)nv*sizeof(int));
    memset(n->arr, 0, (size_t)n->cap*sizeof(int));
    uint8_t *live=(uint8_t*)calloc((size_t)nv,1); int *q=(int*)malloc((size_t)nv*sizeof(int)), qt=0;
    for(int i=0;i<n->n_po;i++){ int id=n->pos[i]; if(!live[id]){live[id]=1;q[qt++]=id;} }
    for(int qh=0;qh<qt;qh++){ int u=q[qh]; if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(!live[w]){live[w]=1;q[qt++]=w;} } }
    for(int u=0;u<nv;u++) if(!live[u]) n->has_lut[u]=0;

    int *indeg=(int*)calloc((size_t)nv,sizeof(int)), tot_e=0;
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo[w]++; tot_e++; if(n->has_lut[w]) indeg[u]++; }
    int *fo_off=(int*)malloc((size_t)(nv+1)*sizeof(int)), *fo_list=(int*)malloc((size_t)(tot_e+1)*sizeof(int));
    int *cf=(int*)calloc((size_t)nv,sizeof(int));
    fo_off[0]=0; for(int u=0;u<nv;u++) fo_off[u+1]=fo_off[u]+n->fo[u];
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; fo_list[fo_off[w]+cf[w]++]=u; }
    int qh=0; qt=0; n->n_topo=0;
    for(int u=0;u<nv;u++) if(n->has_lut[u] && indeg[u]==0) q[qt++]=u;
    while(qh<qt){
        int u=q[qh++]; n->topo[n->n_topo++]=u;
        int ma=0; for(int j=0;j<n->k[u];j++) if(n->arr[n->ins[u*6+j]]>ma) ma=n->arr[n->ins[u*6+j]];
        n->arr[u] = is_real_lut(n,u) ? (ma+1) : ma;
        for(int idx=fo_off[u];idx<fo_off[u+1];idx++){ int v=fo_list[idx]; if(--indeg[v]==0) q[qt++]=v; }
    }
    int n_live=0; for(int u=0;u<nv;u++) if(n->has_lut[u]) n_live++;
    free(fo_off); free(fo_list); free(cf); free(live); free(q); free(indeg);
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

/* Structural Hash Table */
typedef struct { int k; int ins[6]; uint64_t tt; int wire_id; } LutKey;
typedef struct { LutKey *entries; int *buckets, *next, count, cap, n_buck; } Strash;
static uint64_t lut_hash(int k, const int *ins, uint64_t tt) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)k; h *= 1099511628211ULL;
    for (int i=0;i<k;i++) { h ^= (uint64_t)(ins[i] + 0x9e3779b9U); h *= 1099511628211ULL; }
    h ^= tt; h *= 1099511628211ULL; return h ^ (h >> 33);
}
static void strash_init(Strash *s, int cap) {
    s->count=0; s->cap=cap; s->n_buck=1; while(s->n_buck<cap*2) s->n_buck<<=1;
    s->entries=(LutKey*)malloc((size_t)cap*sizeof(LutKey)); s->next=(int*)malloc((size_t)cap*sizeof(int));
    s->buckets=(int*)malloc((size_t)s->n_buck*sizeof(int)); memset(s->buckets,-1,(size_t)s->n_buck*sizeof(int));
}
static void strash_free(Strash *s) { free(s->entries); free(s->next); free(s->buckets); }
static int strash_find(const Strash *s, int k, const int *ins, uint64_t tt) {
    int b = (int)(lut_hash(k, ins, tt) & (uint64_t)(s->n_buck - 1));
    for (int i = s->buckets[b]; i >= 0; i = s->next[i]) {
        const LutKey *e = &s->entries[i];
        if (e->k == k && e->tt == tt && memcmp(e->ins, ins, (size_t)k*sizeof(int)) == 0) return e->wire_id;
    }
    return -1;
}
static void strash_put(Strash *s, int k, const int *ins, uint64_t tt, int wire_id) {
    if (strash_find(s, k, ins, tt) >= 0) return;
    if (s->count >= s->cap) { s->cap *= 2; s->entries=(LutKey*)realloc(s->entries,(size_t)s->cap*sizeof(LutKey)); s->next=(int*)realloc(s->next,(size_t)s->cap*sizeof(int)); }
    if (s->count * 2 >= s->n_buck) {
        s->n_buck *= 2; free(s->buckets); s->buckets=(int*)malloc((size_t)s->n_buck*sizeof(int)); memset(s->buckets,-1,(size_t)s->n_buck*sizeof(int));
        for (int i=0;i<s->count;i++) { int bb=(int)(lut_hash(s->entries[i].k,s->entries[i].ins,s->entries[i].tt)&(uint64_t)(s->n_buck-1)); s->next[i]=s->buckets[bb]; s->buckets[bb]=i; }
    }
    int id = s->count++; s->entries[id].k=k; memcpy(s->entries[id].ins,ins,(size_t)k*sizeof(int)); s->entries[id].tt=tt; s->entries[id].wire_id=wire_id;
    int b = (int)(lut_hash(k, ins, tt) & (uint64_t)(s->n_buck - 1)); s->next[id]=s->buckets[b]; s->buckets[b]=id;
}
static void strash_build_from_cnet(Strash *s, const CNet *n) {
    strash_init(s, n->n_topo + 2048);
    for (int i=0;i<n->n_topo;i++){
        int u=n->topo[i]; if(!n->has_lut[u]) continue;
        int k=n->k[u], ins[6]; uint64_t tt=n->tt[u]; memcpy(ins,&n->ins[u*6],(size_t)k*sizeof(int));
        trim_and_sort_lut(&k, ins, &tt); if(k>=1) strash_put(s,k,ins,tt,u);
    }
}

#define MAX_CUT 14
#define MAX_WORDS (1 << (MAX_CUT - 6)) /* 256 */

typedef struct { int k; int ins[6]; uint64_t tt; int arr; } PlannedLut;
typedef struct { int n_luts; PlannedLut luts[16]; int new_cost; } SynthPlan;

static inline int tt_get(const uint64_t *tt, int idx) { return (int)((tt[idx >> 6] >> (idx & 63)) & 1ULL); }
static inline void tt_set(uint64_t *tt, int idx) { tt[idx >> 6] |= (1ULL << (idx & 63)); }

static int eval_cone_tt(const CNet *n, int root, const int *cut, int nc, uint64_t *out_tt) {
    int rows = 1 << nc, nw = (rows + 63) >> 6;
    int stack[128], sp = 0, visited[128], n_vis = 0;
    stack[sp++] = root;
    while (sp > 0) {
        int u = stack[--sp], is_c = 0;
        for (int i=0;i<nc;i++) if (cut[i]==u) { is_c=1; break; }
        if (is_c) continue;
        int seen = 0; for (int i=0;i<n_vis;i++) if (visited[i]==u) { seen=1; break; }
        if (seen) continue;
        if (n_vis >= 120 || !n->has_lut[u]) return -1;
        visited[n_vis++] = u;
        for (int j=0;j<n->k[u];j++) stack[sp++] = n->ins[u*6+j];
    }
    int deg[128], cone[128], n_cone = 0;
    for (int i=0;i<n_vis;i++) {
        deg[i] = 0; int u = visited[i];
        for (int j=0;j<n->k[u];j++) { int w=n->ins[u*6+j]; for (int t=0;t<n_vis;t++) if (visited[t]==w){deg[i]++;break;} }
    }
    int q[128], qh=0, qt=0;
    for (int i=0;i<n_vis;i++) if (deg[i]==0) q[qt++]=i;
    while (qh<qt) {
        int ci=q[qh++]; cone[n_cone++]=visited[ci]; int w=visited[ci];
        for (int i=0;i<n_vis;i++) { int u=visited[i]; for (int j=0;j<n->k[u];j++) if (n->ins[u*6+j]==w) if(--deg[i]==0) q[qt++]=i; }
    }
    if (n_cone != n_vis) return -1;
    uint64_t vals[128 + MAX_CUT];
    int lut_inp_idx[128][6];
    for (int i=0;i<n_cone;i++) {
        int u=cone[i];
        for (int j=0;j<n->k[u];j++) {
            int w=n->ins[u*6+j], idx=-1;
            for (int t=0;t<nc;t++) if (cut[t]==w){idx=t;break;}
            if (idx<0) for (int t=0;t<n_cone;t++) if (cone[t]==w){idx=nc+t;break;}
            if (idx<0) return -1;
            lut_inp_idx[i][j]=idx;
        }
    }
    int root_idx=-1;
    for (int t=0;t<nc;t++) if (cut[t]==root) root_idx=t;
    if (root_idx<0) for (int t=0;t<n_cone;t++) if (cone[t]==root) root_idx=nc+t;
    if (root_idx<0) return -1;
    for (int w=0;w<nw;w++) {
        int base = w << 6;
        for (int v=0;v<nc;v++) vals[v] = (v<6) ? BASE6[v] : (((base>>v)&1) ? ~0ULL : 0ULL);
        for (int i=0;i<n_cone;i++) {
            int u=cone[i], ku=n->k[u]; uint64_t ttu=n->tt[u];
            if (ku==0) { vals[nc+i]=(ttu&1ULL)?~0ULL:0ULL; continue; }
            uint64_t res=0ULL; int nru=1<<ku;
            for (int m=0;m<nru;m++) {
                if (!((ttu>>m)&1ULL)) continue;
                uint64_t c=~0ULL; for (int j=0;j<ku;j++) c&=((m>>j)&1)?vals[lut_inp_idx[i][j]]:~vals[lut_inp_idx[i][j]];
                res|=c;
            }
            vals[nc+i]=res;
        }
        out_tt[w]=vals[root_idx];
    }
    if (rows < 64) out_tt[0] &= ((1ULL << rows) - 1ULL);
    return 0;
}

static void prune_tt_vars(int *cut, int *pnc, uint64_t *tt) {
    int nc = *pnc;
    for (int v=0; v<nc; ) {
        int rows=1<<nc, dep=0, step=1<<v;
        for (int m=0;m<rows;m++) { if (m&step) continue; if (tt_get(tt,m)!=tt_get(tt,m|step)){dep=1;break;} }
        if (!dep) {
            int nrows=1<<(nc-1), nnw=(nrows+63)>>6, low_mask=(1<<v)-1;
            uint64_t ntt[MAX_WORDS]; memset(ntt,0,(size_t)nnw*sizeof(uint64_t));
            for (int r=0;r<nrows;r++) { int old_m=(r&low_mask)|((r>>v)<<(v+1)); if (tt_get(tt,old_m)) tt_set(ntt,r); }
            memcpy(tt, ntt, (size_t)nnw*sizeof(uint64_t));
            for (int j=v;j+1<nc;j++) cut[j]=cut[j+1]; nc--;
        } else v++;
    }
    *pnc = nc;
}

/*
 * Theorem 10: Recursive Exact Shared-Set Delay-ACD Synthesizer (SS != empty, IWLS 2024):
 *   Tries s = 0 (disjoint), s = 1 (1 shared early pin), and s = 2 (2 shared early pins)!
 *   Tracks minimum ACD deficit `min_deficit = min(p + s + r - 6)` for diagnostics!
 */
static int synth_shared_acd(const CNet *n, const Strash *sh,
                            const int *vars_in, int nv_in, const uint64_t *tt_in,
                            int target_T, int depth_rec, int max_new_luts,
                            SynthPlan *plan, int *out_ref, int *out_min_def, int *out_used_ss) {
    int vars[MAX_CUT]; memcpy(vars, vars_in, (size_t)nv_in*sizeof(int));
    int nv = nv_in;
    int nw = ((1 << nv) + 63) >> 6;
    uint64_t tt[MAX_WORDS]; memcpy(tt, tt_in, (size_t)nw*sizeof(uint64_t));
    prune_tt_vars(vars, &nv, tt);

    if (nv == 0) {
        if (plan->n_luts >= 15) return -1;
        PlannedLut *pl = &plan->luts[plan->n_luts];
        pl->k=0; pl->tt=(tt[0]&1ULL); pl->arr=0;
        *out_ref = -(plan->n_luts + 1); plan->n_luts++; *out_min_def = -6; return 0;
    }
    if (nv == 1 && (tt[0] & 3ULL) == 2ULL) {
        if (n->arr[vars[0]] > target_T) return -1;
        *out_ref = vars[0]; *out_min_def = -5; return 0;
    }
    int max_a = 0;
    for (int i=0;i<nv;i++) if (n->arr[vars[i]] > max_a) max_a = n->arr[vars[i]];
    if (max_a > target_T - 1) return -1;

    if (nv <= 6) {
        int k=nv, ins[6]; memcpy(ins, vars, (size_t)k*sizeof(int)); uint64_t tt6 = tt[0];
        trim_and_sort_lut(&k, ins, &tt6);
        if (k==1 && tt6==2ULL) { *out_ref = ins[0]; *out_min_def = -5; return 0; }
        int rw = (k>=1) ? strash_find(sh, k, ins, tt6) : -1;
        if (rw >= 0 && n->arr[rw] <= target_T) { *out_ref = rw; *out_min_def = -6; return 0; }
        if (plan->new_cost + 1 > max_new_luts || plan->n_luts >= 15) return -1;
        PlannedLut *pl = &plan->luts[plan->n_luts];
        pl->k=k; memcpy(pl->ins,ins,(size_t)k*sizeof(int)); pl->tt=tt6; pl->arr=max_a+1;
        plan->new_cost++; *out_ref = -(plan->n_luts + 1); plan->n_luts++; *out_min_def = k - 6; return 0;
    }

    /* Partition into FS (arr == target_T - 1, size p) and X_early (arr <= target_T - 2, size q) */
    int fs_pos[MAX_CUT], ear_pos[MAX_CUT], p = 0, q = 0;
    for (int i=0;i<nv;i++) {
        if (n->arr[vars[i]] == target_T - 1) fs_pos[p++] = i; else ear_pos[q++] = i;
    }
    if (p > 5 || q == 0) { *out_min_def = p + 1 - 6; return -1; }

    /* Compute influence of each early pin to prioritize highest-influence candidates for Shared Set SS! */
    int ear_inf[MAX_CUT];
    int total_rows = 1 << nv;
    for (int ei = 0; ei < q; ei++) {
        int bit = 1 << ear_pos[ei], cnt = 0;
        for (int m = 0; m < total_rows; m++) { if (m & bit) continue; if (tt_get(tt, m) != tt_get(tt, m | bit)) cnt++; }
        ear_inf[ei] = cnt;
    }
    /* Sort ear_pos descending by influence */
    for (int i=0;i<q;i++) for (int j=i+1;j<q;j++) if (ear_inf[j] > ear_inf[i]) {
        int ti=ear_inf[i]; ear_inf[i]=ear_inf[j]; ear_inf[j]=ti;
        int tp=ear_pos[i]; ear_pos[i]=ear_pos[j]; ear_pos[j]=tp;
    }

    /* Enumerate candidate Shared Sets SS: s=0 (1), s=1 (top 6 early pins), s=2 (top 5 choose 2 = 10 pairs) */
    int ss_masks[24], n_ss = 0;
    ss_masks[n_ss++] = 0; /* s = 0 (disjoint) */
    int lim1 = (q < 6) ? q : 6;
    if (p + 1 <= 5) for (int i=0;i<lim1;i++) ss_masks[n_ss++] = (1 << i);
    int lim2 = (q < 5) ? q : 5;
    if (p + 2 <= 5 && depth_rec >= 1) {
        for (int i=0;i<lim2;i++) for (int j=i+1;j<lim2;j++) ss_masks[n_ss++] = (1 << i) | (1 << j);
    }

    int best_def = 99;
    int n_fs = 1 << p;
    uint32_t sigs[4][65]; /* [sigma][class_id] -> 2^p-bit signature over FS */
    uint8_t cls[1 << MAX_CUT]; /* indexed by (bs_row | (sigma << n_bs)) */

    for (int si = 0; si < n_ss; si++) {
        int sm = ss_masks[si];
        int s = __builtin_popcount((unsigned)sm);
        int r_max = 6 - p - s;
        if (r_max < 1) continue;
        int mu_cap = 1 << r_max;

        int ss_pos[4], bs_pos[MAX_CUT], n_s = 0, n_b = 0;
        for (int ei = 0; ei < q; ei++) {
            if ((sm >> ei) & 1) ss_pos[n_s++] = ear_pos[ei]; else bs_pos[n_b++] = ear_pos[ei];
        }
        if (n_b == 0) continue;

        int n_sig = 1 << n_s;
        int n_bs = 1 << n_b;
        int mu_max = 0, fail = 0;
        int mu_of[4] = {0,0,0,0};

        for (int sg = 0; sg < n_sig && !fail; sg++) {
            int ss_base = 0;
            for (int j=0;j<n_s;j++) if ((sg>>j)&1) ss_base |= (1 << ss_pos[j]);
            int mu = 0;
            for (int br = 0; br < n_bs; br++) {
                int base_m = ss_base;
                for (int j=0;j<n_b;j++) if ((br>>j)&1) base_m |= (1 << bs_pos[j]);
                uint32_t sig = 0;
                for (int l = 0; l < n_fs; l++) {
                    int m = base_m;
                    for (int j=0;j<p;j++) if ((l>>j)&1) m |= (1 << fs_pos[j]);
                    if (tt_get(tt, m)) sig |= (1U << l);
                }
                int cid = -1;
                for (int c=0;c<mu;c++) if (sigs[sg][c] == sig) { cid = c; break; }
                if (cid < 0) {
                    if (mu >= 64) { mu = 65; fail = 1; break; }
                    cid = mu++;
                    sigs[sg][cid] = sig;
                }
                cls[br | (sg << n_b)] = (uint8_t)cid;
            }
            mu_of[sg] = mu;
            if (mu > mu_max) mu_max = mu;
        }
        int r = 0; while ((1 << r) < mu_max) r++;
        int def = p + s + r - 6;
        if (def < best_def) best_def = def;
        if (fail || mu_max > mu_cap || p + s + r > 6) continue;

        /* Feasible Shared-Set Delay-ACD! Synthesize g_0..g_{r-1}(BS, SS) in arrival <= target_T - 1 */
        int evars[MAX_CUT];
        for (int j=0;j<n_b;j++) evars[j] = vars[bs_pos[j]];
        for (int j=0;j<n_s;j++) evars[n_b+j] = vars[ss_pos[j]];
        int n_ev = n_b + n_s; /* == q */
        int n_erows = 1 << n_ev, ew = (n_erows + 63) >> 6;

        int g_refs[6], saved_n = plan->n_luts, saved_cost = plan->new_cost, ok_g = 1;
        for (int b = 0; b < r; b++) {
            uint64_t gtt[MAX_WORDS]; memset(gtt, 0, (size_t)ew*sizeof(uint64_t));
            for (int er = 0; er < n_erows; er++) if ((cls[er] >> b) & 1) tt_set(gtt, er);
            if (depth_rec <= 0 && n_ev > 6) {
                int tv[MAX_CUT]; memcpy(tv, evars, (size_t)n_ev*sizeof(int)); int tnv = n_ev;
                uint64_t ttt[MAX_WORDS]; memcpy(ttt, gtt, (size_t)ew*sizeof(uint64_t));
                prune_tt_vars(tv, &tnv, ttt);
                if (tnv > 6) { ok_g = 0; break; }
            }
            int d_dummy = 0, ss_dummy = 0;
            if (synth_shared_acd(n, sh, evars, n_ev, gtt, target_T - 1, depth_rec - 1, max_new_luts - 1, plan, &g_refs[b], &d_dummy, &ss_dummy) != 0) {
                ok_g = 0; break;
            }
        }
        if (!ok_g) { plan->n_luts = saved_n; plan->new_cost = saved_cost; continue; }

        /* Build top LUT h(FS[0..p-1], SS[0..s-1], g_0..g_{r-1}) */
        int hk = p + s + r, hins[6];
        for (int j=0;j<p;j++) hins[j] = vars[fs_pos[j]];
        for (int j=0;j<s;j++) hins[p+j] = vars[ss_pos[j]];
        for (int b=0;b<r;b++) hins[p+s+b] = g_refs[b];
        uint64_t htt = 0ULL;
        int hrows = 1 << hk;
        for (int m=0;m<hrows;m++) {
            int l  = m & ((1 << p) - 1);
            int sg = (m >> p) & ((1 << s) - 1);
            int c  = m >> (p + s);
            if (c < mu_of[sg] && ((sigs[sg][c] >> l) & 1U)) htt |= (1ULL << m);
        }
        if (plan->new_cost + 1 > max_new_luts || plan->n_luts >= 15) {
            plan->n_luts = saved_n; plan->new_cost = saved_cost; continue;
        }
        PlannedLut *pl = &plan->luts[plan->n_luts];
        pl->k = hk; memcpy(pl->ins, hins, (size_t)hk*sizeof(int)); pl->tt = htt; pl->arr = target_T;
        plan->new_cost++; *out_ref = -(plan->n_luts + 1); plan->n_luts++;
        *out_min_def = def; *out_used_ss = (s > 0) ? 1 : 0;
        return 0;
    }

    *out_min_def = best_def;
    return -1;
}

static int try_reduce_node_v6(const CNet *n, const Strash *sh, int v, int max_cut, int max_add,
                              SynthPlan *best_plan, int *best_root_ref, int *out_def, int *out_ss) {
    int L = n->arr[v], T = L - 1;
    if (T < 1) { *out_def = 99; return -1; }

    int cut[64], nc = 0;
    for (int j=0;j<n->k[v];j++) cut[nc++] = n->ins[v*6+j];
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i=0;i<nc;i++) {
            int u = cut[i];
            if (n->arr[u] >= T) {
                if (!n->has_lut[u]) { *out_def = 99; return -1; }
                cut[i] = cut[--nc];
                for (int j=0;j<n->k[u];j++) {
                    int w=n->ins[u*6+j], dup=0; for (int t=0;t<nc;t++) if (cut[t]==w){dup=1;break;}
                    if (!dup) { if (nc >= 60) { *out_def = 99; return -1; } cut[nc++] = w; }
                }
                changed = 1; break;
            }
        }
    }

    int found = 0, best_def = 99, used_ss = 0, br = 0;
    SynthPlan bp; bp.new_cost = 9999;

    if (nc <= max_cut) {
        uint64_t tt[MAX_WORDS];
        if (eval_cone_tt(n, v, cut, nc, tt) == 0) {
            SynthPlan pl; memset(&pl, 0, sizeof(pl)); int rref = 0, def = 99, uss = 0;
            if (synth_shared_acd(n, sh, cut, nc, tt, T, 1, max_add, &pl, &rref, &def, &uss) == 0) {
                bp = pl; br = rref; found = 1; used_ss = uss;
            }
            if (def < best_def) best_def = def;
        }
    }

    /* 1-step late-pin expansion when not yet solved (or cost > 2) */
    if (!found || bp.new_cost > 2) {
        int late_idxs[64], n_late = 0;
        for (int i=0;i<nc;i++) if (n->arr[cut[i]] == T - 1 && n->has_lut[cut[i]]) late_idxs[n_late++] = i;
        for (int li=0; li<n_late && li<8; li++) {
            int idx=late_idxs[li], z=cut[idx], cut2[64], nc2=0;
            for (int i=0;i<nc;i++) if (i!=idx) cut2[nc2++]=cut[i];
            for (int j=0;j<n->k[z];j++) {
                int w=n->ins[z*6+j], dup=0; for (int t=0;t<nc2;t++) if (cut2[t]==w){dup=1;break;}
                if (!dup && nc2 < 60) cut2[nc2++]=w;
            }
            if (nc2 <= max_cut) {
                uint64_t tt2[MAX_WORDS];
                if (eval_cone_tt(n, v, cut2, nc2, tt2) == 0) {
                    SynthPlan pl; memset(&pl, 0, sizeof(pl)); int rref=0, def=99, uss=0;
                    if (synth_shared_acd(n, sh, cut2, nc2, tt2, T, 1, max_add, &pl, &rref, &def, &uss) == 0) {
                        if (!found || pl.new_cost < bp.new_cost) { bp=pl; br=rref; found=1; used_ss=uss; }
                    }
                    if (def < best_def) best_def = def;
                }
            }
        }
    }
    *out_def = best_def; *out_ss = used_ss;
    if (found) { *best_plan = bp; *best_root_ref = br; return 0; }
    return -1;
}

static void apply_plan(CNet *n, Strash *sh, int v, const SynthPlan *pl, int root_ref) {
    if (root_ref >= 0) { n->has_lut[v]=1; n->k[v]=1; n->ins[v*6+0]=root_ref; n->tt[v]=2ULL; return; }
    int root_idx = -(root_ref + 1), wire_of[16];
    for (int i=0;i<pl->n_luts;i++) {
        const PlannedLut *p = &pl->luts[i];
        int k=p->k, ins[6]; uint64_t tt=p->tt;
        for (int j=0;j<k;j++) { int r=p->ins[j]; ins[j]=(r>=0)?r:wire_of[-(r+1)]; }
        trim_and_sort_lut(&k, ins, &tt);
        if (i == root_idx) {
            n->has_lut[v]=1; n->k[v]=k; for (int j=0;j<k;j++) n->ins[v*6+j]=ins[j]; n->tt[v]=tt; wire_of[i]=v;
            if (k>=1) strash_put(sh,k,ins,tt,v);
        } else {
            int ex = (k>=1) ? strash_find(sh,k,ins,tt) : -1;
            if (ex >= 0) wire_of[i] = ex;
            else {
                int w = cnet_new_wire(n);
                n->has_lut[w]=1; n->k[w]=k; for (int j=0;j<k;j++) n->ins[w*6+j]=ins[j]; n->tt[w]=tt;
                int ma=0; for (int j=0;j<k;j++) if (n->arr[ins[j]]>ma) ma=n->arr[ins[j]];
                n->arr[w] = (k==0 || (k==1 && tt==2ULL)) ? ma : (ma+1);
                wire_of[i]=w; if (k>=1) strash_put(sh,k,ins,tt,w);
            }
        }
    }
}

static void inline_buffers(CNet *n) {
    int nv = n->stab.count;
    for (int pass=0; pass<4; pass++) {
        int ch = 0;
        for (int u=0;u<nv;u++) {
            if (!n->has_lut[u]) continue;
            int loc = 0;
            for (int j=0;j<n->k[u];j++) {
                int w = n->ins[u*6+j];
                if (n->has_lut[w] && n->k[w]==1 && n->tt[w]==2ULL) { n->ins[u*6+j]=n->ins[w*6+0]; loc=1; ch=1; }
            }
            if (loc) {
                int k=n->k[u], ins[6]; uint64_t tt=n->tt[u]; memcpy(ins,&n->ins[u*6],(size_t)k*sizeof(int));
                trim_and_sort_lut(&k, ins, &tt); n->k[u]=k; memcpy(&n->ins[u*6],ins,(size_t)k*sizeof(int)); n->tt[u]=tt;
            }
        }
        if (!ch) break;
    }
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int max_passes = 6, max_add = 5, max_cut = 14, allow_area = 1;
    for (int i=1;i<argc;i++) {
        if (!strcmp(argv[i],"--in") && i+1<argc) in_p=argv[++i];
        else if (!strcmp(argv[i],"--out") && i+1<argc) out_p=argv[++i];
        else if (!strcmp(argv[i],"--max-passes") && i+1<argc) max_passes=atoi(argv[++i]);
        else if (!strcmp(argv[i],"--max-add") && i+1<argc) max_add=atoi(argv[++i]);
        else if (!strcmp(argv[i],"--max-cut") && i+1<argc) max_cut=atoi(argv[++i]);
        else if (!strcmp(argv[i],"--zero-cost-only")) allow_area=0;
    }
    if (!in_p || !out_p) { fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--max-passes 6] [--max-add 5] [--max-cut 14]\n", argv[0]); return 1; }
    if (max_cut > MAX_CUT) max_cut = MAX_CUT;

    double t0 = wall_sec();
    CNet net;
    if (cnet_load_blif(&net, in_p) != 0 || cnet_rebuild(&net) != 0) { fprintf(stderr, "Failed to load %s\n", in_p); return 1; }
    int l0, e0, lev0 = net.max_lev; cnet_counts(&net, &l0, &e0);

    /* Find narrowest critical layer L_neck (min-vertex-cut separator of slack==0!) */
    int cw[256] = {0};
    for (int ti=0;ti<net.n_topo;ti++) {
        int v = net.topo[ti];
        if (is_real_lut(&net,v) && net.req[v]<=net.arr[v] && net.arr[v]<256) cw[net.arr[v]]++;
    }
    int l_neck = lev0, w_neck = 100000000;
    for (int L=2; L<=lev0 && L<256; L++) if (cw[L] > 0 && cw[L] < w_neck) { w_neck = cw[L]; l_neck = L; }
    printf("[LB7-V6] Loaded %s: %d LUT, %d edge, %d lev | narrowest crit layer L_neck=%d (width=%d vs top=%d)\n",
           in_p, l0, e0, lev0, l_neck, w_neck, (lev0<256?cw[lev0]:0));

    int best_lev = lev0, best_lut = l0, best_edge = e0;
    CNet best_net; cnet_clone(&net, &best_net);

    /* Phase A: Zero-Cost Shared-Set Delay-ACD across all critical nodes */
    int z_wins = 0, z_ss = 0;
    for (int p=0; p<3; p++) {
        Strash sh; strash_build_from_cnet(&sh, &net);
        int ch = 0;
        for (int ti=0;ti<net.n_topo;ti++) {
            int v = net.topo[ti];
            if (!is_real_lut(&net,v) || net.arr[v]<2 || net.req[v]-net.arr[v]>0) continue;
            SynthPlan pl; int rref=0, def=99, uss=0;
            if (try_reduce_node_v6(&net, &sh, v, max_cut, 1, &pl, &rref, &def, &uss) == 0) {
                apply_plan(&net, &sh, v, &pl, rref); ch++; z_wins++; if (uss) z_ss++;
            }
        }
        strash_free(&sh);
        if (!ch) break;
        inline_buffers(&net); if (cnet_rebuild(&net) != 0) break;
    }
    int cl, ce; cnet_counts(&net, &cl, &ce);
    if (net.max_lev < best_lev || (net.max_lev == best_lev && (cl < best_lut || (cl == best_lut && ce < best_edge)))) {
        cnet_free(&best_net); cnet_clone(&net, &best_net); best_lev=net.max_lev; best_lut=cl; best_edge=ce;
    }
    printf("[LB7-V6 PhaseA Zero-Cost] wins=%d (via_SS=%d) -> %d/%dL (%de)\n", z_wins, z_ss, cl, net.max_lev, ce);

    /* Phase B: Min-Cut Separator FIRST + Bottom-Up Shared-Set Delay-ACD Level-Drop Attempt! */
    if (allow_area && best_lev >= 2) {
        for (int att=0; att<3; att++) {
            int target_lev = best_lev - 1;
            CNet work; cnet_clone(&best_net, &work); cnet_rebuild(&work);
            int dropped = 0;
            for (int pass=0; pass<max_passes; pass++) {
                Strash sh; strash_build_from_cnet(&sh, &work);
                /* Compute narrowest critical layer in current work DAG */
                int lcw[256] = {0};
                for (int ti=0;ti<work.n_topo;ti++) { int v=work.topo[ti]; if (is_real_lut(&work,v) && work.req[v]<=work.arr[v] && work.arr[v]<256) lcw[work.arr[v]]++; }
                int neck = work.max_lev, nw_min = 100000000;
                for (int L=2; L<=work.max_lev && L<256; L++) if (lcw[L]>0 && lcw[L]<nw_min) { nw_min=lcw[L]; neck=L; }

                int n_red=0, n_ss=0, d_eq1=0, d_gt1=0, d_wide=0, n_cand=0;
                /* Pass 0: attack narrowest critical separator `neck` specifically;
                 * Pass 1+: sweep ALL critical layers bottom-up! */
                for (int ti=0;ti<work.n_topo;ti++) {
                    int v = work.topo[ti];
                    if (!is_real_lut(&work,v) || work.arr[v]<2 || work.req[v]-work.arr[v]>0) continue;
                    if (pass == 0 && work.arr[v] != neck) continue;
                    n_cand++;
                    SynthPlan pl; int rref=0, def=99, uss=0;
                    if (try_reduce_node_v6(&work, &sh, v, max_cut, max_add, &pl, &rref, &def, &uss) == 0) {
                        apply_plan(&work, &sh, v, &pl, rref); n_red++; if (uss) n_ss++;
                    } else {
                        if (def == 99) d_wide++; else if (def == 1) d_eq1++; else d_gt1++;
                    }
                }
                strash_free(&sh);
                inline_buffers(&work);
                if (cnet_rebuild(&work) != 0) break;
                int wl, we; cnet_counts(&work, &wl, &we);
                printf("  [LB7-V6 try %d pass %d %s(L=%d)] cand=%d red=%d(via_SS=%d) | def1=%d def>1=%d wide=%d -> %d/%dL\n",
                       att, pass, (pass==0?"NECK":"ALL "), neck, n_cand, n_red, n_ss, d_eq1, d_gt1, d_wide, wl, work.max_lev);
                if (work.max_lev <= target_lev) {
                    printf("  >>> [LB7-V6 FULL LEVEL BROKEN!] %dL -> %dL (%d -> %d LUT)!\n", best_lev, work.max_lev, best_lut, wl);
                    cnet_free(&best_net); cnet_clone(&work, &best_net); best_lev=work.max_lev; best_lut=wl; best_edge=we;
                    dropped = 1; break;
                }
                if (n_red == 0 && pass >= 1) break;
            }
            cnet_free(&work);
            if (!dropped) break;
        }
    }

    cnet_rebuild(&best_net); cnet_counts(&best_net, &best_lut, &best_edge);
    cnet_write_blif(&best_net, out_p);
    printf("[LB7-V6 DONE] %d/%dL(%de) -> %d/%dL(%de) | dLev=%+d dLUT=%+d | %.2fs\n",
           l0, lev0, e0, best_lut, best_net.max_lev, best_edge, best_net.max_lev - lev0, best_lut - l0, wall_sec() - t0);
    cnet_free(&net); cnet_free(&best_net);
    return 0;
}
