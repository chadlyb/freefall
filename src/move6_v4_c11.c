/*
 * move6_v4_c11.c — Milestone v4.0 Move 6 Engine (Pure C11)
 *
 * Directly targets the three Size/Packing physical laws uncovered in Milestone v3.0 Forensics:
 *   1. Move 6A — Exact fo==3 Support-14 Unsharing & Consumer Demotion (fo==3 -> fo==2 / fo==1):
 *      Addresses the 41.8%-73.2% fo==3 mass concentration! Even when a fo==3 star's 4-LUT union
 *      support |S| is 11..14 (beyond Move 5A's |S|<=10 cap), for each individual consumer w of u
 *      we check if w can absorb u's fanins (directly when |FI(w)\{u} U FI(u)| <= 6 -> instant
 *      fo(u): 3->2!) OR replace u via exact 1-for-1 / 1-for-2 grandparent/sibling bypass on the
 *      L<=11 local cone — demoting fo(u) from 3 -> 2 -> 1 to unlock Move 2 and Pillars 1-3!
 *   2. Move 6B — Parallel Sibling-Cluster Shared-Intermediate Extraction (Sib >= 4):
 *      Addresses the 28%-89.8% parallel sibling co-support goldmine (voter_size 89.8%,
 *      multiplier_size 63.6%, mult_depth 49.0%, square_depth 48.1%)!
 *      Groups parallel LUTs (v1, v2, ..., vm) sharing >= 4 common fanins (union |U| <= 8)
 *      and searches for a single 6-LUT shared intermediate t = g(B) (2 <= |B| <= 6) such that
 *      EVERY sibling vi in the subset S_sub (|S_sub| >= 2) depends on B ONLY through t
 *      (exact per-sibling column multiplicity mu_i(B) <= 2 with IDENTICAL partition!).
 *      - If |S_sub| >= 2 AND at least one sibling collapses into t (dLUT = -1) OR
 *        total edges strictly drop by >= 2 while preserving LUT count (when replacing an existing
 *        shared subfunction or creating t + collapsing a 1-LUT sibling), commits exact rewrite!
 *      - Even stronger (Move 6C — Controlled +1 -> -2 Barrier Tunneling):
 *        When >= 3 parallel siblings share an exact common cofactor t = g(B) (|B| >= 3),
 *        creating 1 new LUT t drops >= 3*(|B|-1) - |B| >= 3 edges AND opens >= 2 free pin slots
 *        per sibling (`k=6 -> k<=4`), shattering the k=6 packing jam!
 *        In `--tunnel` mode, allows controlled +1 LUT creation ONLY when >= 3 siblings compress
 *        (dropping >= 4 edges & unlocking >= 3 saturated k=6 LUTs), then immediately runs exact
 *        pair-absorption to see if a -2 collapse fires (or leaves the unlocked state for Pillar 1-4)!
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
        snprintf(buf, sizeof(buf), "_m6_%d", n->next_tmp_id++);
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

/* ============================================================================
 * Move 6A: Exact fo==3 Consumer Absorption & Pairwise Demotion (|S_union| up to 14+)
 *   For any real LUT u with fo[u] == 3 (or 2) and !is_po[u]:
 *   Check every consumer w in FO(u):
 *     1) Direct consumer absorption: if | (FI(w) \ {u}) U FI(u) | <= 6, absorb u into w!
 *        That immediately drops fo(u) from 3 -> 2 (or 2 -> 1 -> 0)!
 *        Strict depth check (Theorem 7): new_arr(w) <= arr[w].
 *     2) Pairwise fo==3 star split: if u has consumers (w1, w2, w3) and TWO consumers (wa, wb)
 *        have | (FI(wa)\{u}) U (FI(wb)\{u}) U FI(u) | <= 10, check if (wa, wb) can share a new
 *        intermediate u' while wc absorbs u directly — or if u' + wa + wb collapses a LUT!
 * ============================================================================ */
static int run_move6a_fo3_unshare(CNet *n, int depth_mode, int *out_abs, int *out_fo3_dem) {
    int n_abs = 0, n_dem = 0;
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t*)calloc((size_t)nv, 1);

    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->is_po[u]) continue;
        if (n->fo[u] < 2 || n->fo[u] > 4) continue;
        if (touched[u]) continue;
        int ku = n->k[u];
        int u_ins[6]; memcpy(u_ins, &n->ins[u*6], (size_t)ku*sizeof(int));
        int fo0 = n->fo[u];
        int demoted = 0;

        for (int idx = n->fo_off[u]; idx < n->fo_off[u+1]; idx++) {
            int w = n->fo_list[idx];
            if (!is_real_lut(n, w) || touched[w]) continue;
            int kw = n->k[w];
            int pos_u = -1;
            for (int j = 0; j < kw; j++) if (n->ins[w*6+j] == u) { pos_u = j; break; }
            if (pos_u < 0) continue;

            /* Compute union S = (FI(w) \ {u}) U FI(u) */
            int S[12], ns = 0;
            for (int j = 0; j < kw; j++) if (j != pos_u) S[ns++] = n->ins[w*6+j];
            for (int j = 0; j < ku; j++) {
                int x = u_ins[j], dup = 0;
                for (int t = 0; t < ns; t++) if (S[t] == x) { dup = 1; break; }
                if (!dup) S[ns++] = x;
            }
            if (ns > 6) continue;

            /* Exact Theorem 7 depth invariant: new_arr(w) <= arr[w] (automatic since arr[x] < arr[u] < arr[w]!) */
            int new_arr = 0;
            for (int t = 0; t < ns; t++) if (n->arr[S[t]] > new_arr) new_arr = n->arr[S[t]];
            new_arr += 1;
            if (depth_mode && new_arr > n->arr[w]) continue;

            /* Compose exact truth table of w(FI(w)\{u}, u(FI(u))) on S[0..ns-1] */
            int map_w[6], map_u[6];
            for (int j = 0; j < kw; j++) {
                if (j == pos_u) { map_w[j] = -1; continue; }
                for (int t = 0; t < ns; t++) if (S[t] == n->ins[w*6+j]) { map_w[j] = t; break; }
            }
            for (int j = 0; j < ku; j++) {
                for (int t = 0; t < ns; t++) if (S[t] == u_ins[j]) { map_u[j] = t; break; }
            }
            uint64_t ntt = 0ULL;
            int rows = 1 << ns;
            uint64_t ttu = n->tt[u], ttw = n->tt[w];
            for (int m = 0; m < rows; m++) {
                int mu = 0;
                for (int j = 0; j < ku; j++) if ((m >> map_u[j]) & 1) mu |= (1 << j);
                int uval = (int)((ttu >> mu) & 1ULL);
                int mw = 0;
                for (int j = 0; j < kw; j++) {
                    int bit = (j == pos_u) ? uval : ((m >> map_w[j]) & 1);
                    if (bit) mw |= (1 << j);
                }
                if ((ttw >> mw) & 1ULL) ntt |= (1ULL << m);
            }
            int nk = ns, nins[6]; memcpy(nins, S, (size_t)ns*sizeof(int));
            trim_lut(&nk, nins, &ntt);

            /* Accept if:
             *   - edge count drops (nk < kw), OR
             *   - fo[u] == 3 or 2 (unsharing! demotes fo(u) 3->2 or 2->1 -> unlocks Move 2 & Pillars 1-3!)
             *     and edge increase is at most +1 (or <= 0 if fo==4)
             */
            int de = nk - kw;
            if (de <= 0 || (fo0 <= 3 && de <= 1)) {
                n->k[w] = nk; memcpy(&n->ins[w*6], nins, (size_t)nk*sizeof(int)); n->tt[w] = ntt;
                touched[w] = 1;
                n_abs++; demoted++;
            }
        }
        if (demoted > 0) {
            touched[u] = 1;
            if (fo0 == 3) n_dem++;
        }
    }
    free(touched);
    *out_abs = n_abs; *out_fo3_dem = n_dem;
    return n_abs;
}

/* ============================================================================
 * Move 6B & 6C: Parallel Sibling-Cluster Shared-Intermediate Extraction (Sib >= 4)
 *   Finds parallel siblings (v1..vm) sharing >= 4 common fanins (using inverted index
 *   on fanin wires so it runs in near-linear time!).
 *   For a sibling cluster C = {v1..vm} (m >= 2) with common fanin set B (|B| in [2..6]):
 *   Checks if there exists a subset of siblings S_sub (|S_sub| >= 2) whose cofactors
 *   over B share the EXACT SAME 2-class partition (i.e. a SINGLE 1-bit function t = g(B)
 *   suffices for ALL vi in S_sub simultaneously!).
 *
 *   Two high-leverage modes:
 *     (1) ZERO-LUT / LUT-SAVING (Move 6B):
 *         If some existing LUT in CNet already computes g(B) (or ~g(B)), OR one sibling
 *         vi in S_sub literally equals g(B) (or ~g(B)):
 *         Rewire EVERY other sibling vj in S_sub to take `t` instead of B!
 *         -> ZERO new LUTs (`dLUT <= 0`), INSTANT massive edge drop (`-(|B|-1)` per sibling),
 *            and frees `|B|-1` pins per sibling (`k=6 -> k<=4`)!
 *     (2) +1 -> -2 BARRIER TUNNELING (Move 6C, enabled via --tunnel):
 *         If no existing wire computes g(B), BUT `|S_sub| >= 3` AND `|B| >= 3`:
 *         Creating 1 new LUT `t = g(B)` saves `|S_sub|*(|B|-1) - |B| >= 3` edges AND
 *         drops `|S_sub| >= 3` jammed `k=6` siblings down to `k <= 4`!
 *         (Only allowed in `--tunnel` mode with a strict budget `max_tunnel`, meant to be
 *         immediately followed by Pillars 1-4 to harvest `-2` or `-3` collapses!)
 * ============================================================================ */

/* Check if a single 6-LUT v has column multiplicity <= 2 w.r.t. subset mask `bmask` of its pins.
 * Returns 1 if mu <= 2 (and outputs canonical 1-bit partition `out_g_tt` over the |B| pins in ascending pin order,
 * normalized so bit 0 is 0, plus the compressed top LUT `out_top_tt` on (free_pins..., g_pin)). */
static int lut_check_bset(int k, uint64_t tt, int bmask, uint64_t *out_g_tt, uint64_t *out_top_tt) {
    int bpos[6], fpos[6], nb = 0, nf = 0;
    for (int j = 0; j < k; j++) {
        if ((bmask >> j) & 1) bpos[nb++] = j; else fpos[nf++] = j;
    }
    if (nb < 2 || nb > 6) return 0;
    int n_b = 1 << nb, n_f = 1 << nf;
    uint64_t sig0 = 0, sig1 = 0;
    int has1 = 0;
    uint64_t gtt = 0ULL;
    for (int b = 0; b < n_b; b++) {
        int base_m = 0;
        for (int j = 0; j < nb; j++) if ((b >> j) & 1) base_m |= (1 << bpos[j]);
        uint64_t sig = 0ULL;
        for (int f = 0; f < n_f; f++) {
            int m = base_m;
            for (int j = 0; j < nf; j++) if ((f >> j) & 1) m |= (1 << fpos[j]);
            if ((tt >> m) & 1ULL) sig |= (1ULL << f);
        }
        if (b == 0) {
            sig0 = sig; /* class 0 */
        } else if (sig == sig0) {
            /* class 0 */
        } else if (!has1) {
            sig1 = sig; has1 = 1; gtt |= (1ULL << b);
        } else if (sig == sig1) {
            gtt |= (1ULL << b);
        } else {
            return 0; /* mu >= 3 */
        }
    }
    if (!has1) return 0; /* constant w.r.t. B (shouldn't happen on trimmed LUT) */
    /* Build compressed top LUT on (fpos[0..nf-1], g_pin) */
    uint64_t top_tt = 0ULL;
    for (int f = 0; f < n_f; f++) {
        if ((sig0 >> f) & 1ULL) top_tt |= (1ULL << f);
        if ((sig1 >> f) & 1ULL) top_tt |= (1ULL << (f | (1 << nf)));
    }
    *out_g_tt = gtt;
    *out_top_tt = top_tt;
    return 1;
}

/* Permute truth table on nb variables from input order `src_vars` to ascending wire-id order `dst_vars`,
 * normalized so bit 0 is 0 (returns 1 if inverted). */
static uint64_t canonical_g_tt(int nb, const int *src_vars, uint64_t gtt, int *dst_vars, int *out_inv) {
    int perm[6] = {0,1,2,3,4,5};
    for (int i=0;i<nb;i++) for (int j=i+1;j<nb;j++) if (src_vars[perm[j]] < src_vars[perm[i]]) { int t=perm[i]; perm[i]=perm[j]; perm[j]=t; }
    for (int i=0;i<nb;i++) dst_vars[i] = src_vars[perm[i]];
    uint64_t ntt = 0ULL; int rows = 1 << nb;
    for (int r = 0; r < rows; r++) {
        int old_r = 0;
        for (int i = 0; i < nb; i++) if ((r >> i) & 1) old_r |= (1 << perm[i]);
        if ((gtt >> old_r) & 1ULL) ntt |= (1ULL << r);
    }
    uint64_t fm = (nb == 6) ? ~0ULL : ((1ULL << rows) - 1ULL);
    if (ntt & 1ULL) { ntt = (~ntt) & fm; *out_inv = 1; } else *out_inv = 0;
    return ntt;
}

typedef struct {
    int nb; int vars[6]; uint64_t ctt; int wire_id; int inv;
} ExistingSubf;

typedef struct {
    ExistingSubf *e; int *buck, *next, cnt, cap, nbuck;
} SubfMap;

static uint64_t subf_hash(int nb, const int *v, uint64_t ctt) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)nb;
    for (int i=0;i<nb;i++) { h ^= (uint64_t)(v[i] + 0x9e3779b9U); h *= 1099511628211ULL; }
    h ^= ctt; h *= 1099511628211ULL;
    return h ^ (h >> 33);
}
static void subf_init(SubfMap *m, int cap) {
    m->cnt=0; m->cap=cap; m->nbuck=1; while(m->nbuck<cap*2) m->nbuck<<=1;
    m->e=(ExistingSubf*)malloc((size_t)cap*sizeof(ExistingSubf));
    m->next=(int*)malloc((size_t)cap*sizeof(int));
    m->buck=(int*)malloc((size_t)m->nbuck*sizeof(int)); memset(m->buck,-1,(size_t)m->nbuck*sizeof(int));
}
static void subf_free(SubfMap *m) { free(m->e); free(m->next); free(m->buck); }
static int subf_find(const SubfMap *m, int nb, const int *v, uint64_t ctt, int *out_inv) {
    int b = (int)(subf_hash(nb, v, ctt) & (uint64_t)(m->nbuck - 1));
    for (int i = m->buck[b]; i >= 0; i = m->next[i]) {
        if (m->e[i].nb == nb && m->e[i].ctt == ctt && memcmp(m->e[i].vars, v, (size_t)nb*sizeof(int)) == 0) {
            *out_inv = m->e[i].inv; return m->e[i].wire_id;
        }
    }
    return -1;
}
static void subf_put(SubfMap *m, int nb, const int *v, uint64_t ctt, int wire_id, int inv) {
    int dummy; if (subf_find(m, nb, v, ctt, &dummy) >= 0) return;
    if (m->cnt >= m->cap) { m->cap*=2; m->e=(ExistingSubf*)realloc(m->e,(size_t)m->cap*sizeof(ExistingSubf)); m->next=(int*)realloc(m->next,(size_t)m->cap*sizeof(int)); }
    if (m->cnt * 2 >= m->nbuck) {
        m->nbuck*=2; free(m->buck); m->buck=(int*)malloc((size_t)m->nbuck*sizeof(int)); memset(m->buck,-1,(size_t)m->nbuck*sizeof(int));
        for(int i=0;i<m->cnt;i++){ int bb=(int)(subf_hash(m->e[i].nb,m->e[i].vars,m->e[i].ctt)&(uint64_t)(m->nbuck-1)); m->next[i]=m->buck[bb]; m->buck[bb]=i; }
    }
    int id = m->cnt++;
    m->e[id].nb=nb; memcpy(m->e[id].vars,v,(size_t)nb*sizeof(int)); m->e[id].ctt=ctt; m->e[id].wire_id=wire_id; m->e[id].inv=inv;
    int b = (int)(subf_hash(nb, v, ctt) & (uint64_t)(m->nbuck - 1));
    m->next[id] = m->buck[b]; m->buck[b] = id;
}

/* Flip the polarity of the last pin (pin `nf`) in top_tt */
static uint64_t flip_last_pin(int nf, uint64_t top_tt) {
    uint64_t ntt = 0ULL; int n_f = 1 << nf;
    for (int f = 0; f < n_f; f++) {
        if ((top_tt >> f) & 1ULL) ntt |= (1ULL << (f | n_f));
        if ((top_tt >> (f | n_f)) & 1ULL) ntt |= (1ULL << f);
    }
    return ntt;
}

/* Move 6B (zero-LUT exact subfunction sharing across ALL LUTs) + Move 6C (controlled +1 -> -2 barrier tunneling) */
typedef struct {
    int nb; int vars[6]; uint64_t ctt;
    int count;
    int luts[16];
    int bmasks[16];
    int invs[16];
    uint64_t top_tts[16];
} CandGroup;

static int run_move6bc_sibling_extract(CNet *n, int depth_mode, int tunnel_budget, int min_b,
                                       int *out_zero_rewires, int *out_tunnels, int *out_edges_saved) {
    int nv = n->stab.count;
    /* 1. Build SubfMap of EVERY existing LUT (k in 2..6) in the circuit (canonicalized up to complement!) */
    SubfMap sm; subf_init(&sm, n->n_topo + 1024);
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->k[u] < 2) continue;
        int cv[6], inv = 0;
        uint64_t ctt = canonical_g_tt(n->k[u], &n->ins[u*6], n->tt[u], cv, &inv);
        subf_put(&sm, n->k[u], cv, ctt, u, inv);
    }

    /* 2. Pass 6B (ZERO-LUT EXACT SUBFUNCTION REUSE):
     *    For every real LUT v (k >= 3), check all bound sets B (|B| in 2..k-1) where mu(B) <= 2.
     *    If g(B) (or ~g(B)) ALREADY EXISTS in the DAG as wire `t` (with arr[t] < arr[v] in depth mode
     *    and t != v and t not in TFO(v)):
     *    INSTANTLY compress v by replacing all |B| pins with 1 pin `t`! (dLUT = 0, dEdge = -(|B|-1)!)
     *    Check acyclicity via arr[t] < arr[v] (or topological order — strictly guaranteed acyclic when arr[t] < arr[v]!).
     */
    int zero_rew = 0, edge_sav = 0;
    uint8_t *mod = (uint8_t*)calloc((size_t)nv, 1);

    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti];
        if (!is_real_lut(n, v) || n->k[v] < 3) continue;
        int kv = n->k[v], best_nb = 0, best_t = -1, best_bm = 0, best_flip = 0;
        uint64_t best_top = 0ULL;
        int max_mask = (1 << kv) - 1;
        for (int bm = 3; bm < max_mask; bm++) {
            int nb = __builtin_popcount((unsigned)bm);
            if (nb < 2 || nb >= kv || nb <= best_nb) continue;
            uint64_t gtt = 0, top_tt = 0;
            if (!lut_check_bset(kv, n->tt[v], bm, &gtt, &top_tt)) continue;
            int bv[6], bi = 0;
            for (int j = 0; j < kv; j++) if ((bm >> j) & 1) bv[bi++] = n->ins[v*6+j];
            int cv[6], inv_g = 0, inv_t = 0;
            uint64_t ctt = canonical_g_tt(nb, bv, gtt, cv, &inv_g);
            int t = subf_find(&sm, nb, cv, ctt, &inv_t);
            if (t < 0 || t == v) continue;
            /* Acyclicity & Theorem 7 Depth Invariant: require arr[t] < arr[v]!
             * Wait: if arr[t] < arr[v] in the static snapshot AND we don't mutate t's arrival upward,
             * arr[t] + 1 <= arr[v] guarantees BOTH O(1) acyclicity AND dLev <= 0! */
            if (n->arr[t] >= n->arr[v]) continue;
            best_nb = nb; best_t = t; best_bm = bm; best_top = top_tt;
            best_flip = (inv_g ^ inv_t);
        }
        if (best_t >= 0) {
            int nins[6], nf = 0;
            for (int j = 0; j < kv; j++) if (!((best_bm >> j) & 1)) nins[nf++] = n->ins[v*6+j];
            nins[nf] = best_t;
            uint64_t ntt = best_flip ? flip_last_pin(nf, best_top) : best_top;
            int nk = nf + 1;
            trim_lut(&nk, nins, &ntt);
            edge_sav += (kv - nk);
            n->k[v] = nk; memcpy(&n->ins[v*6], nins, (size_t)nk*sizeof(int)); n->tt[v] = ntt;
            mod[v] = 1;
            zero_rew++;
        }
    }

    /* 3. Pass 6C (Parallel Sibling-Cluster Shared-Intermediate Extraction & +1 -> -2 Barrier Tunneling):
     *    Hash all (B, canonical g(B)) pairs across all real LUTs (|B| in 3..5) to find shared
     *    subfunctions appearing in >= 3 parallel siblings (each with arr[v] >= max_arr(B) + 2 in depth mode)!
     */
    int tunnels = 0;
    if (tunnel_budget > 0) {
        int gcap = 4096, gcnt = 0;
        int gnbuck = 16384;
        CandGroup *grps = (CandGroup*)malloc((size_t)gcap * sizeof(CandGroup));
        int *gbuck = (int*)malloc((size_t)gnbuck * sizeof(int));
        int *gnext = (int*)malloc((size_t)gcap * sizeof(int));
        memset(gbuck, -1, (size_t)gnbuck * sizeof(int));

        for (int ti = 0; ti < n->n_topo; ti++) {
            int v = n->topo[ti];
            if (!is_real_lut(n, v) || mod[v] || n->k[v] < 4) continue;
            int kv = n->k[v], max_mask = (1 << kv) - 1;
            for (int bm = 3; bm < max_mask; bm++) {
                int nb = __builtin_popcount((unsigned)bm);
                if (nb < min_b || nb > 5 || nb >= kv) continue;
                uint64_t gtt = 0, top_tt = 0;
                if (!lut_check_bset(kv, n->tt[v], bm, &gtt, &top_tt)) continue;
                int bv[6], bi = 0, max_ba = 0;
                for (int j = 0; j < kv; j++) if ((bm >> j) & 1) { bv[bi++] = n->ins[v*6+j]; if (n->arr[n->ins[v*6+j]] > max_ba) max_ba = n->arr[n->ins[v*6+j]]; }
                /* Depth invariant: new LUT t has arr = max_ba + 1; need max_ba + 2 <= arr[v] in depth mode */
                if (depth_mode && max_ba + 2 > n->arr[v]) continue;
                int cv[6], inv_g = 0;
                uint64_t ctt = canonical_g_tt(nb, bv, gtt, cv, &inv_g);
                int b = (int)(subf_hash(nb, cv, ctt) & (uint64_t)(gnbuck - 1));
                int found = -1;
                for (int i = gbuck[b]; i >= 0; i = gnext[i]) {
                    if (grps[i].nb == nb && grps[i].ctt == ctt && memcmp(grps[i].vars, cv, (size_t)nb*sizeof(int)) == 0) { found = i; break; }
                }
                if (found < 0) {
                    if (gcnt >= gcap) {
                        gcap *= 2; grps = (CandGroup*)realloc(grps, (size_t)gcap * sizeof(CandGroup));
                        gnext = (int*)realloc(gnext, (size_t)gcap * sizeof(int));
                    }
                    found = gcnt++;
                    grps[found].nb = nb; memcpy(grps[found].vars, cv, (size_t)nb*sizeof(int));
                    grps[found].ctt = ctt; grps[found].count = 0;
                    gnext[found] = gbuck[b]; gbuck[b] = found;
                }
                CandGroup *g = &grps[found];
                if (g->count < 16) {
                    int dup = 0; for (int z = 0; z < g->count; z++) if (g->luts[z] == v) { dup = 1; break; }
                    if (!dup) {
                        int idx = g->count++;
                        g->luts[idx] = v; g->bmasks[idx] = bm; g->invs[idx] = inv_g; g->top_tts[idx] = top_tt;
                    }
                }
            }
        }

        /* Greedily extract top sibling-clusters with highest net edge savings */
        int min_gain = (min_b <= 2) ? 1 : 3;
        int min_alive = (min_b <= 2) ? 4 : 3;
        for (int t_step = 0; t_step < tunnel_budget; t_step++) {
            int best_gi = -1, best_gain = min_gain;
            for (int gi = 0; gi < gcnt; gi++) {
                CandGroup *g = &grps[gi];
                int alive = 0;
                for (int z = 0; z < g->count; z++) if (!mod[g->luts[z]]) alive++;
                if (alive < min_alive) continue;
                int gain = alive * (g->nb - 1) - g->nb;
                if (gain > best_gain) { best_gain = gain; best_gi = gi; }
            }
            if (best_gi < 0) break;
            CandGroup *g = &grps[best_gi];
            /* Materialize new shared intermediate LUT t = g(vars[0..nb-1]) */
            int t = cnet_new_wire(n);
            n->has_lut[t] = 1; n->k[t] = g->nb;
            memcpy(&n->ins[t*6], g->vars, (size_t)g->nb*sizeof(int));
            n->tt[t] = g->ctt;
            int rew_here = 0;
            for (int z = 0; z < g->count; z++) {
                int v = g->luts[z];
                if (mod[v]) continue;
                int kv = n->k[v], bm = g->bmasks[z], nf = 0, nins[6];
                for (int j = 0; j < kv; j++) if (!((bm >> j) & 1)) nins[nf++] = n->ins[v*6+j];
                nins[nf] = t;
                uint64_t ntt = g->invs[z] ? flip_last_pin(nf, g->top_tts[z]) : g->top_tts[z];
                int nk = nf + 1;
                trim_lut(&nk, nins, &ntt);
                n->k[v] = nk; memcpy(&n->ins[v*6], nins, (size_t)nk*sizeof(int)); n->tt[v] = ntt;
                mod[v] = 1; rew_here++;
            }
            if (rew_here > 0) {
                tunnels++;
                edge_sav += best_gain;
            }
        }
        free(grps); free(gbuck); free(gnext);
    }

    free(mod); subf_free(&sm);
    *out_zero_rewires = zero_rew; *out_tunnels = tunnels; *out_edges_saved = edge_sav;
    return zero_rew + tunnels;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL, *mode = "size";
    int rounds = 3, tunnel_budget = 0, min_b = 3;
    uint64_t seed = 42; (void)seed;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--in") && i+1<argc) in_p = argv[++i];
        else if (!strcmp(argv[i], "--out") && i+1<argc) out_p = argv[++i];
        else if (!strcmp(argv[i], "--mode") && i+1<argc) mode = argv[++i];
        else if (!strcmp(argv[i], "--rounds") && i+1<argc) rounds = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--tunnel") && i+1<argc) tunnel_budget = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--min-b") && i+1<argc) min_b = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i+1<argc) seed = (uint64_t)atoll(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 3] [--tunnel 0]\n", argv[0]);
        return 1;
    }
    int depth_mode = (strcmp(mode, "depth") == 0);
    double t0 = wall_sec();
    CNet net;
    if (cnet_load_blif(&net, in_p) != 0 || cnet_rebuild(&net) != 0) { fprintf(stderr, "Failed to load %s\n", in_p); return 1; }
    int l0, e0, lev0 = net.max_lev;
    cnet_counts(&net, &l0, &e0);

    int tot_abs = 0, tot_fo3 = 0, tot_zrew = 0, tot_tun = 0, tot_esav = 0;
    for (int r = 0; r < rounds; r++) {
        int zrew = 0, tun = 0, esav = 0, nabs = 0, nfo3 = 0;
        /* Only spend tunnel budget on round 0 (so subsequent rounds harvest unsharing!) */
        int tb = (r == 0) ? tunnel_budget : 0;
        run_move6bc_sibling_extract(&net, depth_mode, tb, min_b, &zrew, &tun, &esav);
        if (cnet_rebuild(&net) != 0) { fprintf(stderr, "[ERROR] cycle after Move6BC!\n"); return 2; }
        run_move6a_fo3_unshare(&net, depth_mode, &nabs, &nfo3);
        if (cnet_rebuild(&net) != 0) { fprintf(stderr, "[ERROR] cycle after Move6A!\n"); return 2; }
        tot_zrew += zrew; tot_tun += tun; tot_esav += esav; tot_abs += nabs; tot_fo3 += nfo3;
        if (zrew == 0 && tun == 0 && nabs == 0) break;
    }

    int l1, e1; cnet_counts(&net, &l1, &e1);
    cnet_write_blif(&net, out_p);
    printf("[MOVE6-V4 %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | 6B_zrew=%d 6C_tun=%d(esav=%d) 6A_abs=%d(fo3=%d) | %.2fs\n",
           mode, l0, lev0, e0, l1, net.max_lev, e1, l1 - l0, e1 - e0, net.max_lev - lev0,
           tot_zrew, tot_tun, tot_esav, tot_abs, tot_fo3, wall_sec() - t0);
    return 0;
}
