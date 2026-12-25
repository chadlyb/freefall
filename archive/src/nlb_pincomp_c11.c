/*
 * nlb_pincomp_c11.c — Global Exact 2-to-1 & 3-to-1 Functional Pin Compression Engine
 *
 * Brand-new discrete optimization pillar combining:
 *   1. O(1) Global DAG Subfunction Hash Table:
 *      Hashes every wire's canonicalized 2,048-bit simulation signature (up to complement)
 *      and probes ALL 5 non-trivial 2-input functions h(p1, p2) across every LUT's pin pairs
 *      to find exact global algebraic/XOR/AND reuses ANYWHERE in the DAG!
 *   2. 1-Hop & 2-Hop Sibling + Grandparent Candidate Pool (up to 64 candidates/LUT).
 *   3. Exact 3-to-1 (-2 edges!) and 2-to-1 (-1 edge!) functional pin compression,
 *      plus instant 1-pin constant/buffer collapse whenever k drops to <= 1.
 *   4. Two-Tier 100% Formal Equivalence Proof:
 *      - Tier 1: Exact local-cone enumeration (L <= 12, microseconds, 0 SAT calls)
 *      - Tier 2: Persistent Bitwuzla SMT2 with CEGAR care-row completion (100% exact
 *                across non-local cones up to --max-cone nodes!)
 *   5. Strict mathematical depth invariant (--mode depth): new_arr(v) <= old_arr(v)
 *      guarantees ZERO depth regressions across arbitrary global moves.
 */
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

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
    int cap, *k, *ins, *fo, *arr, *req, *topo, *topo_pos, n_topo, max_lev;
    int *fo_off, *fo_list;
    uint64_t *tt, *sim;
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
    n->topo_pos=(int*)calloc((size_t)nv,sizeof(int));
    uint8_t *live=(uint8_t*)calloc((size_t)nv,1); int *q=(int*)malloc((size_t)nv*sizeof(int)), qt=0;
    for(int i=0;i<n->n_po;i++){ int id=n->pos[i]; if(!live[id]){live[id]=1;q[qt++]=id;} }
    for(int qh=0;qh<qt;qh++){ int u=q[qh]; if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(!live[w]){live[w]=1;q[qt++]=w;} } }
    for(int u=0;u<nv;u++) if(!live[u]) n->has_lut[u]=0;

    int *indeg=(int*)calloc((size_t)nv,sizeof(int)); int tot_e = 0;
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo[w]++; tot_e++; if(n->has_lut[w]) indeg[u]++; }
    n->fo_off=(int*)malloc((size_t)(nv+1)*sizeof(int)); n->fo_list=(int*)malloc((size_t)(tot_e+1)*sizeof(int));
    n->fo_off[0]=0; for(int u=0;u<nv;u++) n->fo_off[u+1]=n->fo_off[u]+n->fo[u];
    int *cp=(int*)malloc((size_t)nv*sizeof(int)); memcpy(cp,n->fo_off,(size_t)nv*sizeof(int));
    for(int u=0;u<nv;u++) if(n->has_lut[u]) for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; n->fo_list[cp[w]++]=u; }
    free(cp);

    int qh=0; qt=0; for(int u=0;u<nv;u++) if(n->has_lut[u] && indeg[u]==0) q[qt++]=u;
    n->n_topo=0; n->max_lev=0; int n_real = 0;
    while(qh<qt){
        int u=q[qh++]; n->topo_pos[u]=n->n_topo; n->topo[n->n_topo++]=u;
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
    free(n->sim); n->sim=(uint64_t*)calloc((size_t)nv*NW,sizeof(uint64_t));
    for(int i=0;i<n->n_pi;i++){ int id=n->pis[i]; uint64_t z=fnv1a(n->stab.names[id])^0x9E3779B97F4A7C15ULL; for(int w=0;w<NW;w++) n->sim[(size_t)id*NW+w]=rng_next(&z); }
    for(int ti=0;ti<n->n_topo;ti++){ int u=n->topo[ti]; for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int j=0;j<n->k[u];j++) iw[j]=n->sim[(size_t)n->ins[u*6+j]*NW+w]; n->sim[(size_t)u*NW+w]=eval_lut6_w(n->k[u],iw,n->tt[u]); } }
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
/* O(1) GLOBAL SIMULATION HASH TABLE (UP TO COMPLEMENT!)                     */
/* ========================================================================= */
typedef struct {
    int n_buck;
    int *head, *next;
    uint64_t *sig; /* 64-bit hash key per node */
} SimHash;

static inline uint64_t sim_canon_hash(const uint64_t *s) {
    uint64_t flip = (s[0] & 1ULL) ? ~0ULL : 0ULL;
    uint64_t h = 14695981039346656037ULL;
    for(int w=0;w<4;w++){ h ^= (s[w] ^ flip); h *= 1099511628211ULL; }
    return h;
}
static inline int sim_canon_eq(const uint64_t *a, const uint64_t *b) {
    uint64_t fa = (a[0] & 1ULL) ? ~0ULL : 0ULL;
    uint64_t fb = (b[0] & 1ULL) ? ~0ULL : 0ULL;
    for(int w=0;w<NW;w++) if((a[w]^fa) != (b[w]^fb)) return 0;
    return 1;
}
static void simhash_build(const CNet *n, SimHash *sh) {
    int nv = n->stab.count;
    sh->n_buck = 1; while(sh->n_buck < nv * 2) sh->n_buck <<= 1;
    sh->head = (int *)malloc((size_t)sh->n_buck * sizeof(int));
    memset(sh->head, -1, (size_t)sh->n_buck * sizeof(int));
    sh->next = (int *)malloc((size_t)nv * sizeof(int));
    sh->sig = (uint64_t *)calloc((size_t)nv, sizeof(uint64_t));
    int mask = sh->n_buck - 1;
    for(int i=0;i<n->n_pi;i++){
        int id=n->pis[i]; uint64_t h=sim_canon_hash(&n->sim[(size_t)id*NW]);
        sh->sig[id]=h; int b=(int)(h & (uint64_t)mask); sh->next[id]=sh->head[b]; sh->head[b]=id;
    }
    for(int ti=0;ti<n->n_topo;ti++){
        int id=n->topo[ti]; if(!is_real_lut(n,id)) continue;
        uint64_t h=sim_canon_hash(&n->sim[(size_t)id*NW]);
        sh->sig[id]=h; int b=(int)(h & (uint64_t)mask); sh->next[id]=sh->head[b]; sh->head[b]=id;
    }
}
static void simhash_free(SimHash *sh) { free(sh->head); free(sh->next); free(sh->sig); }

/* ========================================================================= */
/* PERSISTENT BITWUZLA PIPE + EXACT CEGAR CARE-ROW PROVER                    */
/* ========================================================================= */
typedef struct { pid_t pid; FILE *to_bz, *from_bz; } BzPipe;
static int bz_open(BzPipe *bz) {
    int p_in[2], p_out[2]; if (pipe(p_in)!=0 || pipe(p_out)!=0) return 0;
    pid_t pid = fork(); if (pid < 0) return 0;
    if (pid == 0) {
        dup2(p_in[0], STDIN_FILENO); dup2(p_out[1], STDOUT_FILENO);
        close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
        char *argv[] = { "/Users/agent/oss-cad-suite/bin/bitwuzla", "-m", "-T", "80", NULL };
        execv(argv[0], argv); _exit(127);
    }
    close(p_in[0]); close(p_out[1]);
    bz->pid = pid; bz->to_bz = fdopen(p_in[1], "w"); bz->from_bz = fdopen(p_out[0], "r");
    fprintf(bz->to_bz, "(set-logic QF_UF)\n"); fflush(bz->to_bz); return 1;
}
static void bz_close(BzPipe *bz) {
    if (bz->to_bz) { fprintf(bz->to_bz, "(exit)\n"); fflush(bz->to_bz); fclose(bz->to_bz); }
    if (bz->from_bz) fclose(bz->from_bz);
    if (bz->pid > 0) waitpid(bz->pid, NULL, 0);
}
static void emit_lut_smt(FILE *fp, int k, const char in_names[6][16], uint64_t tt) {
    uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL); tt &= fm;
    if (tt == 0ULL) { fputs("false", fp); return; }
    if (tt == fm)   { fputs("true", fp); return; }
    Cube6 co[64], cf[64]; int no=0, nf=0;
    isop_rec6(k, tt, tt, k-1, co, &no);
    uint64_t offt = (~tt) & fm; isop_rec6(k, offt, offt, k-1, cf, &nf);
    int neg = (nf > 0 && nf < no); Cube6 *cs = neg ? cf : co; int nc = neg ? nf : no;
    if (neg) fputs("(not ", fp);
    if (nc > 1) fputs("(or", fp);
    for (int ci = 0; ci < nc; ci++) {
        int lits[6], nl = 0; for(int j=0;j<k;j++) if(cs[ci].lit[j]!=2) lits[nl++]=j;
        if (nc > 1) fputc(' ', fp);
        if (nl == 0) fputs("true", fp);
        else if (nl == 1) { int j=lits[0]; if(cs[ci].lit[j]) fputs(in_names[j], fp); else fprintf(fp, "(not %s)", in_names[j]); }
        else {
            fputs("(and", fp);
            for(int li=0;li<nl;li++){ int j=lits[li]; if(cs[ci].lit[j]) fprintf(fp," %s",in_names[j]); else fprintf(fp," (not %s)",in_names[j]); }
            fputc(')', fp);
        }
    }
    if (nc > 1) fputc(')', fp);
    if (neg) fputc(')', fp);
}

static int is_in_tfi(const CNet *n, int root, int target) {
    if (root == target) return 1;
    int nv = n->stab.count; static uint32_t *vis = NULL; static int vcap = 0; static uint32_t stamp = 1;
    if (nv > vcap) { vcap = nv*2+1024; vis = (uint32_t*)realloc(vis,(size_t)vcap*sizeof(uint32_t)); memset(vis,0,(size_t)vcap*sizeof(uint32_t)); }
    stamp++; int stk[4096], sp=0; stk[sp++]=root; vis[root]=stamp;
    while(sp>0){ int u=stk[--sp]; if(!n->has_lut[u]) continue; for(int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j]; if(w==target) return 1; if(vis[w]!=stamp && sp<4095){vis[w]=stamp;stk[sp++]=w;} } }
    return 0;
}

static inline int fast_sim_rebind(const CNet *n, int v, int nk, const int *new_ins, uint64_t *p_m0, uint64_t *p_m1) {
    int rows_k = 1 << nk; uint64_t m0 = 0, m1 = 0;
    for (int blk=0;blk<NW;blk++) {
        uint64_t iw[6], m[64]; m[0]=~0ULL;
        for(int j=0;j<nk;j++) iw[j]=n->sim[(size_t)new_ins[j]*NW+blk];
        uint64_t y=n->sim[(size_t)v*NW+blk];
        for(int j=0;j<nk;j++){ int st=1<<j; uint64_t xj=iw[j], nxj=~xj; for(int i=0;i<st;i++){ uint64_t c=m[i]; m[i]=c&nxj; m[i+st]=c&xj; } }
        for(int a=0;a<rows_k;a++){ if(m[a]&y) m1|=(1ULL<<a); if(m[a]&(~y)) m0|=(1ULL<<a); }
        if(m0 & m1) return 0;
    }
    *p_m0 = m0; *p_m1 = m1;
    return 1;
}

/* Tier-1: Exact local cone up to L <= 12. Returns 1=EXACT_PASS, 0=EXACT_FAIL, -1=NEEDS_BITWUZLA */
static int verify_local_cone12(const CNet *n, int v, int nk, const int *new_ins, uint64_t *p_tt_new) {
    int kv = n->k[v], roots[12], nr = 0;
    for(int j=0;j<kv;j++) roots[nr++] = n->ins[v*6+j];
    for(int j=0;j<nk;j++){ int d=0; for(int r=0;r<nr;r++) if(roots[r]==new_ins[j]) d=1; if(!d && nr<12) roots[nr++]=new_ins[j]; }
    int cut[16], nc = 0, internal[40], ni = 0;
    for(int i=0;i<nr;i++) cut[nc++] = roots[i];
    for(int st=0;st<24 && ni<32;st++){
        int bi=-1, ba=-1, bd=100;
        for(int i=0;i<nc;i++){
            int x=cut[i]; if(!n->has_lut[x]||n->k[x]==0) continue;
            int add=0; for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j],ic=0,ii=0; for(int r=0;r<nc;r++) if(cut[r]==y) ic=1; for(int r=0;r<ni;r++) if(internal[r]==y) ii=1; if(!ic&&!ii) add++; }
            int del=add-1; if(nc+del>12 || (del>bd || (del==bd && n->arr[x]<=ba))) continue;
            int io=0; for(int j=0;j<nc;j++) if(j!=i && is_in_tfi(n,cut[j],x)){io=1;break;} if(io) continue;
            bd=del; ba=n->arr[x]; bi=i;
        }
        if(bi<0) break;
        int x=cut[bi]; internal[ni++]=x; cut[bi]=cut[--nc];
        for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j],ic=0,ii=0; for(int r=0;r<nc;r++) if(cut[r]==y) ic=1; for(int r=0;r<ni;r++) if(internal[r]==y) ii=1; if(!ic&&!ii) cut[nc++]=y; }
    }
    if (ni == 0 || nc > 12) return -1;
    int ord[40], no=0, ui[40]={0};
    while(no<ni){
        int pk=-1; for(int i=0;i<ni;i++){ if(ui[i]) continue; int x=internal[i],ok=1; for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j]; for(int r=0;r<ni;r++) if(!ui[r]&&internal[r]==y){ok=0;break;} if(!ok) break; } if(ok){pk=i;break;} }
        if(pk<0) return -1; ui[pk]=1; ord[no++]=internal[pk];
    }
    for(int i=0;i<ni;i++) internal[i]=ord[i];
    int lid[64]; for(int i=0;i<nc;i++) lid[i]=cut[i]; for(int i=0;i<ni;i++) lid[nc+i]=internal[i];
    int tot=nc+ni, iin[32][6], old_loc[6], new_loc[6];
    for(int i=0;i<ni;i++){ int x=internal[i]; for(int j=0;j<n->k[x];j++){ int y=n->ins[x*6+j],f=-1; for(int r=0;r<nc+i;r++) if(lid[r]==y){f=r;break;} if(f<0) return -1; iin[i][j]=f; } }
    for(int j=0;j<kv;j++){ int f=-1; for(int r=0;r<tot;r++) if(lid[r]==n->ins[v*6+j]){f=r;break;} if(f<0) return -1; old_loc[j]=f; }
    for(int j=0;j<nk;j++){ int f=-1; for(int r=0;r<tot;r++) if(lid[r]==new_ins[j]){f=r;break;} if(f<0) return -1; new_loc[j]=f; }
    int nrows=1<<nc, nch=(nrows+63)>>6; uint64_t m0=0, m1=0, vals[64];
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
        if (m0 & m1) return 0; /* Local-cone counterexample — skip Bitwuzla to stay ultra-fast! */
    }
    *p_tt_new = m1; return 1;
}

/* Tier-2: Exact Bitwuzla SMT2 verification with CEGAR care-row completion */
static int verify_bitwuzla_exact(BzPipe *bz, const CNet *n, int v, int nk, const int *new_ins,
                                 uint64_t m0, uint64_t m1, int max_cone, uint64_t *p_tt_new) {
    int nv = n->stab.count;
    int *cone = (int *)malloc((size_t)(max_cone + 16) * sizeof(int)), nc = 0;
    uint8_t *in_c = (uint8_t *)calloc((size_t)(nv + 16), 1);
    int *stk = (int *)malloc((size_t)(max_cone + 32) * sizeof(int)), sp = 0;
    if (!n->is_pi[v] && n->has_lut[v]) { in_c[v] = 1; stk[sp++] = v; }
    for(int j=0;j<nk;j++){ int b=new_ins[j]; if(!n->is_pi[b] && n->has_lut[b] && !in_c[b]){ in_c[b]=1; stk[sp++]=b; } }
    while (sp > 0) {
        int u = stk[--sp];
        if (nc >= max_cone) { free(cone); free(in_c); free(stk); return 0; }
        cone[nc++] = u;
        for(int j=0;j<n->k[u];j++){
            int f = n->ins[u*6+j];
            if(!n->is_pi[f] && n->has_lut[f] && !in_c[f]){ in_c[f]=1; stk[sp++]=f; }
        }
    }
    /* Exact live-DAG Kahn topological sort on cone[] (safe even after mid-round sibling rewires!) */
    int *pos_in_cone = (int *)malloc((size_t)(nv + 16) * sizeof(int));
    for(int i=0;i<nc;i++) pos_in_cone[cone[i]] = i;
    int *indeg = (int *)calloc((size_t)nc, sizeof(int));
    int *chead = (int *)malloc((size_t)nc * sizeof(int)); memset(chead, -1, (size_t)nc * sizeof(int));
    int *ceto = (int *)malloc((size_t)(nc * 6 + 16) * sizeof(int));
    int *cenx = (int *)malloc((size_t)(nc * 6 + 16) * sizeof(int));
    int cec_cnt = 0;
    for(int i=0;i<nc;i++){
        int u = cone[i];
        for(int j=0;j<n->k[u];j++){
            int f = n->ins[u*6+j];
            if(!n->is_pi[f] && n->has_lut[f] && in_c[f]){
                int fi = pos_in_cone[f];
                indeg[i]++;
                ceto[cec_cnt] = i; cenx[cec_cnt] = chead[fi]; chead[fi] = cec_cnt++;
            }
        }
    }
    int *ord = (int *)malloc((size_t)nc * sizeof(int));
    int *q = (int *)malloc((size_t)nc * sizeof(int)), qh = 0, qt = 0, no = 0;
    for(int i=0;i<nc;i++) if(indeg[i] == 0) q[qt++] = i;
    while(qh < qt){
        int ui = q[qh++]; ord[no++] = cone[ui];
        for(int e=chead[ui]; e>=0; e=cenx[e]) if(--indeg[ceto[e]] == 0) q[qt++] = ceto[e];
    }
    free(pos_in_cone); free(indeg); free(chead); free(ceto); free(cenx); free(q);
    if (no != nc) { free(ord); free(cone); free(in_c); free(stk); return 0; }
    memcpy(cone, ord, (size_t)nc * sizeof(int));
    free(ord);

    FILE *fp = bz->to_bz;
    fprintf(fp, "(push 1)\n");
    uint8_t *decl_pi = (uint8_t *)calloc((size_t)(nv + 16), 1);
    for(int i=0;i<nc;i++){ int u=cone[i]; for(int j=0;j<n->k[u];j++){ int f=n->ins[u*6+j]; if((n->is_pi[f]||!n->has_lut[f]) && !decl_pi[f]){ decl_pi[f]=1; fprintf(fp,"(declare-const w_%d Bool)\n",f); } } }
    for(int j=0;j<nk;j++){ int b=new_ins[j]; if((n->is_pi[b]||!n->has_lut[b]) && !decl_pi[b]){ decl_pi[b]=1; fprintf(fp,"(declare-const w_%d Bool)\n",b); } }
    free(decl_pi);

    for(int i=0;i<nc;i++){
        int u=cone[i], ku=n->k[u]; char ins_n[6][16];
        for(int j=0;j<ku;j++) snprintf(ins_n[j],16,"w_%d",n->ins[u*6+j]);
        fprintf(fp,"(define-fun w_%d () Bool ",u); emit_lut_smt(fp,ku,ins_n,n->tt[u]); fputs(")\n",fp);
    }

    char bn[6][16]; for(int j=0;j<nk;j++) snprintf(bn[j],16,"w_%d",new_ins[j]);
    int proved = 0;
    for (int ceg = 0; ceg < 8; ceg++) {
        fprintf(fp, "(push 1)\n(define-fun f_new () Bool ");
        emit_lut_smt(fp, nk, bn, m1);
        fprintf(fp, ")\n(assert (distinct w_%d f_new))\n(check-sat)\n", v);
        fflush(fp);

        char line[4096]; int res = -1;
        if (fgets(line, sizeof(line), bz->from_bz)) {
            if (strncmp(line, "unsat", 5) == 0) res = 1;
            else if (strncmp(line, "sat", 3) == 0) res = 0;
        }
        if (res == 1) {
            fprintf(fp, "(pop 1)\n"); proved = 1; break;
        } else if (res == 0) {
            /* Query model values of w_v and new_ins to see if cex is an uncovered care row */
            fprintf(fp, "(get-value (w_%d", v);
            for(int j=0;j<nk;j++) fprintf(fp, " w_%d", new_ins[j]);
            fprintf(fp, "))\n(echo \"ENDVAL\")\n"); fflush(fp);
            int yval = -1, row = 0;
            while (fgets(line, sizeof(line), bz->from_bz)) {
                if (strstr(line, "ENDVAL")) break;
                char *p = line;
                while ((p = strstr(p, "w_")) != NULL) {
                    int id = atoi(p + 2);
                    char *t = strstr(p, "true"), *fa = strstr(p, "false");
                    int val = (t && (!fa || t < fa)) ? 1 : 0;
                    if (id == v && yval < 0) yval = val;
                    for(int j=0;j<nk;j++) if(new_ins[j] == id && val) row |= (1 << j);
                    p += 2;
                }
            }
            fprintf(fp, "(pop 1)\n");
            if (yval < 0) break;
            if (yval == 1) { if ((m0 >> row) & 1ULL) break; m1 |= (1ULL << row); }
            else           { if ((m1 >> row) & 1ULL) break; m0 |= (1ULL << row); }
        } else {
            fprintf(fp, "(pop 1)\n"); break;
        }
    }
    fprintf(fp, "(pop 1)\n(echo \"SYNC\")\n"); fflush(fp);
    char sync[256];
    while (fgets(sync, sizeof(sync), bz->from_bz)) if (strstr(sync, "SYNC")) break;
    free(cone); free(in_c); free(stk);
    if (proved) *p_tt_new = m1;
    return proved;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 3, max_cone = 1000, use_bz = 1, max_bz = 400;
    for(int i=1;i<argc;i++){
        if(strcmp(argv[i],"--in")==0 && i+1<argc) in_p=argv[++i];
        else if(strcmp(argv[i],"--out")==0 && i+1<argc) out_p=argv[++i];
        else if(strcmp(argv[i],"--mode")==0 && i+1<argc){ if(strcmp(argv[++i],"depth")==0) depth_mode=1; }
        else if(strcmp(argv[i],"--depth")==0) depth_mode=1;
        else if(strcmp(argv[i],"--rounds")==0 && i+1<argc) rounds=atoi(argv[++i]);
        else if(strcmp(argv[i],"--max-cone")==0 && i+1<argc) max_cone=atoi(argv[++i]);
        else if(strcmp(argv[i],"--no-bz")==0) use_bz=0;
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in in.blif --out out.blif [--mode size|depth] [--rounds 3] [--max-cone 12000]\n", argv[0]);
        return 1;
    }

    double t0 = wall_sec();
    CNet net; if (cnet_load_blif(&net, in_p) != 0) return 1;
    int l0 = cnet_rebuild(&net), lev0 = net.max_lev, e0 = 0;
    for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e0+=net.k[net.topo[i]];

    BzPipe bz; int bz_ok = use_bz ? bz_open(&bz) : 0;
    int tot_3to1 = 0, tot_2to1 = 0, tot_loc = 0, tot_bz = 0, tot_bz_q = 0, tot_hash_hits = 0;

    for (int r = 0; r < rounds; r++) {
        SimHash sh; simhash_build(&net, &sh);
        int sh_mask = sh.n_buck - 1;
        int r_moves = 0;

        for (int ti = 0; ti < net.n_topo; ti++) {
            int v = net.topo[ti];
            if (!is_real_lut(&net, v) || net.k[v] < 3) continue;
            int kv = net.k[v];

            /* Build priority candidate pool:
             * (1) O(1) Global Hash hits of all 5 functions h(p1, p2) anywhere in DAG!
             * (2) 1-hop siblings (even sharing >= 1 fanin if fo <= 24)
             * (3) Grandparents FI(FI(v)) and 2-hop siblings sharing >= 2 grandparents */
            int cands[72], nc = 0;
            uint64_t buf[NW];
            for(int p1=0;p1<kv && nc<24;p1++) for(int p2=p1+1;p2<kv && nc<24;p2++){
                const uint64_t *sa = &net.sim[(size_t)net.ins[v*6+p1]*NW];
                const uint64_t *sb = &net.sim[(size_t)net.ins[v*6+p2]*NW];
                for(int op=0;op<5;op++){
                    for(int w=0;w<NW;w++){
                        if(op==0) buf[w] = sa[w] & sb[w];
                        else if(op==1) buf[w] = sa[w] & (~sb[w]);
                        else if(op==2) buf[w] = (~sa[w]) & sb[w];
                        else if(op==3) buf[w] = (~sa[w]) & (~sb[w]);
                        else buf[w] = sa[w] ^ sb[w];
                    }
                    uint64_t h = sim_canon_hash(buf);
                    for(int id=sh.head[(int)(h & (uint64_t)sh_mask)]; id>=0; id=sh.next[id]){
                        if(sh.sig[id] != h || id == v) continue;
                        if(depth_mode && net.arr[id] + 1 > net.arr[v]) continue;
                        if(!sim_canon_eq(buf, &net.sim[(size_t)id*NW])) continue;
                        int d=0; for(int q=0;q<kv;q++) if(net.ins[v*6+q]==id) d=1; for(int q=0;q<nc;q++) if(cands[q]==id) d=1;
                        if(!d && nc<24){ cands[nc++]=id; tot_hash_hits++; }
                    }
                }
            }
            /* Grandparents */
            int gp[36], ngp = 0;
            for(int j=0;j<kv;j++){
                int f=net.ins[v*6+j]; if(!net.has_lut[f]) continue;
                for(int q=0;q<net.k[f];q++){
                    int w=net.ins[f*6+q]; if(w==v) continue;
                    int dg=0; for(int z=0;z<ngp;z++) if(gp[z]==w) dg=1; if(!dg && ngp<36) gp[ngp++]=w;
                    if(depth_mode && net.arr[w]+1 > net.arr[v]) continue;
                    int d=0; for(int z=0;z<kv;z++) if(net.ins[v*6+z]==w) d=1; for(int z=0;z<nc;z++) if(cands[z]==w) d=1;
                    if(!d && nc<44) cands[nc++]=w;
                }
            }
            /* 1-hop siblings */
            int sid[96], scnt[96], ns = 0;
            for(int j=0;j<kv;j++){
                int f=net.ins[v*6+j], deg=net.fo_off[f+1]-net.fo_off[f];
                if(deg > 28) continue;
                for(int e=net.fo_off[f];e<net.fo_off[f+1];e++){
                    int w=net.fo_list[e]; if(w==v || !is_real_lut(&net,w)) continue;
                    if(depth_mode && net.arr[w]+1 > net.arr[v]) continue;
                    int fnd=-1; for(int q=0;q<ns;q++) if(sid[q]==w){fnd=q;break;}
                    if(fnd>=0) scnt[fnd]++; else if(ns<96){ sid[ns]=w; scnt[ns]=1; ns++; }
                }
            }
            for(int min_sh=2; min_sh>=1; min_sh--){
                for(int q=0;q<ns && nc<64;q++){
                    if(scnt[q] != min_sh && !(min_sh==2 && scnt[q]>=2)) continue;
                    int w=sid[q], d=0; for(int z=0;z<kv;z++) if(net.ins[v*6+z]==w) d=1; for(int z=0;z<nc;z++) if(cands[z]==w) d=1;
                    if(!d) cands[nc++]=w;
                }
            }
            /* 2-hop siblings sharing >= 2 grandparents */
            int s2id[64], s2cnt[64], ns2 = 0;
            for(int gi=0;gi<ngp;gi++){
                int f=gp[gi], deg=net.fo_off[f+1]-net.fo_off[f]; if(deg > 18) continue;
                for(int e=net.fo_off[f];e<net.fo_off[f+1];e++){
                    int w=net.fo_list[e]; if(w==v || !is_real_lut(&net,w)) continue;
                    if(depth_mode && net.arr[w]+1 > net.arr[v]) continue;
                    int fnd=-1; for(int q=0;q<ns2;q++) if(s2id[q]==w){fnd=q;break;}
                    if(fnd>=0) s2cnt[fnd]++; else if(ns2<64){ s2id[ns2]=w; s2cnt[ns2]=1; ns2++; }
                }
            }
            for(int q=0;q<ns2 && nc<72;q++){
                if(s2cnt[q] < 2) continue;
                int w=s2id[q], d=0; for(int z=0;z<kv;z++) if(net.ins[v*6+z]==w) d=1; for(int z=0;z<nc;z++) if(cands[z]==w) d=1;
                if(!d) cands[nc++]=w;
            }
            if (nc == 0) continue;

            int applied = 0;

            /* (A) Try 3-to-1 Pin Compression (-2 edges!) on top-24 priority candidates */
            int nc3 = (nc > 24) ? 24 : nc;
            if (kv >= 4) {
                for(int p1=0;p1<kv && !applied;p1++) for(int p2=p1+1;p2<kv && !applied;p2++) for(int p3=p2+1;p3<kv && !applied;p3++){
                    for(int ci=0;ci<nc3 && !applied;ci++){
                        int w = cands[ci];
                        if(depth_mode && net.arr[w]+1 > net.arr[v]) continue;
                        int nins[6], nk = 0;
                        for(int j=0;j<kv;j++) if(j!=p1 && j!=p2 && j!=p3) nins[nk++]=net.ins[v*6+j];
                        nins[nk++] = w;
                        uint64_t m0=0, m1=0;
                        if(!fast_sim_rebind(&net, v, nk, nins, &m0, &m1)) continue;
                        if(!depth_mode && is_in_tfi(&net, w, v)) continue;
                        uint64_t tt_ex = 0;
                        int ok = verify_local_cone12(&net, v, nk, nins, &tt_ex);
                        if(ok == 1) { tot_loc++; }
                        else if(ok == -1 && bz_ok && tot_bz_q < max_bz) { tot_bz_q++; ok = verify_bitwuzla_exact(&bz, &net, v, nk, nins, m0, m1, max_cone, &tt_ex); if(ok==1) tot_bz++; }
                        if(ok == 1) {
                            trim_lut(&nk, nins, &tt_ex);
                            for(int j=0;j<net.k[v];j++) net.fo[net.ins[v*6+j]]--;
                            net.k[v]=nk; net.tt[v]=tt_ex;
                            for(int j=0;j<nk;j++){ net.ins[v*6+j]=nins[j]; net.fo[nins[j]]++; }
                            tot_3to1++; r_moves++; applied = 1;
                        }
                    }
                }
            }

            /* (B) Try 2-to-1 Pin Compression (-1 edge!) */
            if (!applied && kv >= 3) {
                for(int p1=0;p1<kv && !applied;p1++) for(int p2=p1+1;p2<kv && !applied;p2++){
                    for(int ci=0;ci<nc && !applied;ci++){
                        int w = cands[ci];
                        if(depth_mode && net.arr[w]+1 > net.arr[v]) continue;
                        int nins[6], nk = 0;
                        for(int j=0;j<kv;j++) if(j!=p1 && j!=p2) nins[nk++]=net.ins[v*6+j];
                        nins[nk++] = w;
                        uint64_t m0=0, m1=0;
                        if(!fast_sim_rebind(&net, v, nk, nins, &m0, &m1)) continue;
                        if(!depth_mode && is_in_tfi(&net, w, v)) continue;
                        uint64_t tt_ex = 0;
                        int ok = verify_local_cone12(&net, v, nk, nins, &tt_ex);
                        if(ok == 1) { tot_loc++; }
                        else if(ok == -1 && bz_ok && tot_bz_q < max_bz) { tot_bz_q++; ok = verify_bitwuzla_exact(&bz, &net, v, nk, nins, m0, m1, max_cone, &tt_ex); if(ok==1) tot_bz++; }
                        if(ok == 1) {
                            trim_lut(&nk, nins, &tt_ex);
                            for(int j=0;j<net.k[v];j++) net.fo[net.ins[v*6+j]]--;
                            net.k[v]=nk; net.tt[v]=tt_ex;
                            for(int j=0;j<nk;j++){ net.ins[v*6+j]=nins[j]; net.fo[nins[j]]++; }
                            tot_2to1++; r_moves++; applied = 1;
                        }
                    }
                }
            }
        }
        simhash_free(&sh);
        cnet_rebuild(&net);
        if (r_moves == 0) break;
    }

    if (bz_ok) bz_close(&bz);
    int l1 = cnet_rebuild(&net), e1 = 0;
    for(int i=0;i<net.n_topo;i++) if(is_real_lut(&net,net.topo[i])) e1+=net.k[net.topo[i]];
    if (depth_mode && net.max_lev > lev0) {
        fprintf(stderr, "FATAL DEPTH VIOLATION %d -> %d\n", lev0, net.max_lev);
        return 2;
    }
    cnet_write_blif(&net, out_p);
    printf("[NLB-PINCOMP] LUT %d->%d (d=%+d) Edge %d->%d (d=%+d) Lev %d->%d | 3to1=%d 2to1=%d (loc=%d bz=%d/%d hash=%d) | %.2fs\n",
           l0, l1, l1-l0, e0, e1, e1-e0, lev0, net.max_lev, tot_3to1, tot_2to1, tot_loc, tot_bz, tot_bz_q, tot_hash_hits, wall_sec()-t0);
    return 0;
}
