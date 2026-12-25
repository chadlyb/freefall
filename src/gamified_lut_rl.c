/*
 * gamified_lut_rl.c — Track 2: Pure-C11 Gamified Exact LUT-6 Optimization & Neural Move-Policy MLP
 *
 * Formalizes exact LUT-6 plateau optimization as a deterministic verified MDP:
 *   - Legal actions: 100% formally exact neutral moves (2-LUT Ashenhurst repartition + local-cone pin rebind)
 *   - 14-D continuous move feature vector phi(s, a):
 *       [dInf, dTC, dSpE, dFan, dH, dHvar, dEdge, fo_v, k_v, minInf_v, tc_v, sp_v, is_pin, drops_to_fo1]
 *   - Self-Play Trajectory Collector (--train):
 *       Plays exploratory legal neutral episodes on training circuits, runs exact local collapse pass,
 *       labels every move with whether its local 2-hop neighborhood unlocked a genuine dLUT < 0 collapse,
 *       and trains a 14 -> 32 -> 16 -> 1 ReLU MLP policy via Adam (prints val AUROC & learned weights!).
 *   - Head-to-Head Policy Eval (--eval):
 *       Runs Trained Neural Policy (--policy nn) vs Random Legal Neutral Policy (--policy rand)
 *       on completely HELD-OUT circuits, saving 100% verified BLIFs for Stock ABC cec -n & P1/P3/P4!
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
    t->names = (char **)calloc((size_t)cap, sizeof(char *));
    t->next = (int *)malloc((size_t)cap * sizeof(int));
    t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int));
    memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
}
static int strtab_intern(StrTab *t, const char *s) {
    int m = t->n_buck - 1, b = (int)(fnv1a(s) & (uint64_t)m);
    for (int i = t->buckets[b]; i >= 0; i = t->next[i]) if (strcmp(t->names[i], s) == 0) return i;
    if (t->count >= t->cap) { t->cap *= 2; t->names = (char **)realloc(t->names, (size_t)t->cap * sizeof(char *)); t->next = (int *)realloc(t->next, (size_t)t->cap * sizeof(int)); }
    if (t->count * 2 >= t->n_buck) {
        t->n_buck *= 2; free(t->buckets); t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int)); memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
        m = t->n_buck - 1;
        for (int i = 0; i < t->count; i++) { int bb = (int)(fnv1a(t->names[i]) & (uint64_t)m); t->next[i] = t->buckets[bb]; t->buckets[bb] = i; }
        b = (int)(fnv1a(s) & (uint64_t)m);
    }
    int id = t->count++; t->names[id] = strdup(s); t->next[id] = t->buckets[b]; t->buckets[b] = id;
    return id;
}

#define NW 32

typedef struct {
    char model[128]; StrTab stab;
    int n_pi, n_po, *pis, *pos;
    uint8_t *is_pi, *is_po, *has_lut;
    int cap, *k, *ins, *fo, *arr, *req, *topo, n_topo, max_lev;
    uint64_t *tt, *sim; double *Hnode;
} CNet;

static void cnet_grow(CNet *n, int need) {
    if (need <= n->cap) return;
    int nc = n->cap ? n->cap : 4096; while (nc < need) nc *= 2;
    n->is_pi = (uint8_t *)realloc(n->is_pi, (size_t)nc); n->is_po = (uint8_t *)realloc(n->is_po, (size_t)nc);
    n->has_lut = (uint8_t *)realloc(n->has_lut, (size_t)nc); n->k = (int *)realloc(n->k, (size_t)nc * sizeof(int));
    n->ins = (int *)realloc(n->ins, (size_t)nc * 6 * sizeof(int)); n->tt = (uint64_t *)realloc(n->tt, (size_t)nc * sizeof(uint64_t));
    memset(n->is_pi+n->cap, 0, (size_t)(nc-n->cap)); memset(n->is_po+n->cap, 0, (size_t)(nc-n->cap));
    memset(n->has_lut+n->cap, 0, (size_t)(nc-n->cap)); memset(n->k+n->cap, 0, (size_t)(nc-n->cap)*sizeof(int));
    memset(n->tt+n->cap, 0, (size_t)(nc-n->cap)*sizeof(uint64_t)); n->cap = nc;
}
static int cnet_id(CNet *n, const char *s) { int id = strtab_intern(&n->stab, s); cnet_grow(n, n->stab.count + 16); return id; }
static inline uint64_t eval_lut6_w(int k, const uint64_t *iw, uint64_t tt) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    uint64_t r = 0ULL; int rows = 1 << k;
    for (int m = 0; m < rows; m++) { if (!((tt >> m) & 1ULL)) continue; uint64_t c = ~0ULL; for (int j = 0; j < k; j++) c &= ((m >> j) & 1) ? iw[j] : ~iw[j]; r |= c; }
    return r;
}
static inline double bin_ent(double p) { return (p <= 1e-12 || p >= 1.0 - 1e-12) ? 0.0 : -(p * log2(p) + (1.0 - p) * log2(1.0 - p)); }

static void trim_lut(int *pk, int *ins, uint64_t *ptt) {
    int k = *pk; uint64_t tt = *ptt;
    for (int i = 0; i < k; i++) for (int j = i + 1; j < k; ) {
        if (ins[j] == ins[i]) {
            uint64_t ntt = 0; int nr = 1 << (k - 1);
            for (int r = 0; r < nr; r++) if ((tt >> ((r & ((1<<j)-1)) | (((r>>i)&1)<<j) | ((r>>j)<<(j+1)))) & 1ULL) ntt |= (1ULL << r);
            for (int t = j; t + 1 < k; t++) ins[t] = ins[t+1]; k--; tt = ntt;
        } else j++;
    }
    for (int j = 0; j < k; ) {
        int nr = 1 << (k - 1), dep = 0;
        for (int r = 0; r < nr; r++) { int r0 = (r & ((1<<j)-1)) | ((r>>j)<<(j+1)); if (((tt>>r0)&1ULL) != ((tt>>(r0|(1<<j)))&1ULL)) { dep = 1; break; } }
        if (!dep) {
            uint64_t ntt = 0;
            for (int r = 0; r < nr; r++) { int r0 = (r & ((1<<j)-1)) | ((r>>j)<<(j+1)); if ((tt>>r0)&1ULL) ntt |= (1ULL << r); }
            for (int t = j; t + 1 < k; t++) ins[t] = ins[t+1]; k--; tt = ntt;
        } else j++;
    }
    *pk = k; *ptt = tt;
}

static int cnet_load_blif(CNet *n, const char *path) {
    memset(n, 0, sizeof(*n)); strcpy(n->model, "top"); strtab_init(&n->stab, 4096); cnet_grow(n, 4096);
    FILE *f = fopen(path, "r"); if (!f) return -1;
    size_t lcap = 1 << 20; char *line = (char *)malloc(lcap);
    int cur_out = -1, cur_k = 0, has_on = 0, has_off = 0, in_exdc = 0; uint64_t cur_on = 0, cur_off = 0;
    while (fgets(line, (int)lcap, f)) {
        size_t len = strlen(line);
        while (len >= 2 && line[len-1] == '\n' && line[len-2] == '\\') { len -= 2; if (!fgets(line+len, (int)(lcap-len), f)) break; len = strlen(line); }
        char *p = line; while (*p && isspace((unsigned char)*p)) p++;
        if (*p == '\0' || *p == '#') continue;
        if (*p == '.') {
            if (cur_out >= 0) { uint64_t fm = (cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL); n->tt[cur_out] = has_on?(cur_on&fm):(has_off?((~cur_off)&fm):0ULL); cur_out = -1; }
            if (strncmp(p, ".exdc", 5) == 0) { in_exdc = 1; continue; }
            if (in_exdc) continue;
            if (strncmp(p, ".model", 6) == 0) { char *tok = strtok(p+6, " \t\r\n"); if (tok) strncpy(n->model, tok, 120); }
            else if (strncmp(p, ".inputs", 7) == 0) { for (char *tok = strtok(p+7, " \t\r\n"); tok; tok = strtok(NULL, " \t\r\n")) { int id = cnet_id(n, tok); if (!n->is_pi[id]) { n->is_pi[id]=1; n->pis=(int*)realloc(n->pis,(size_t)(n->n_pi+1)*sizeof(int)); n->pis[n->n_pi++]=id; } } }
            else if (strncmp(p, ".outputs", 8) == 0) { for (char *tok = strtok(p+8, " \t\r\n"); tok; tok = strtok(NULL, " \t\r\n")) { int id = cnet_id(n, tok); n->is_po[id]=1; n->pos=(int*)realloc(n->pos,(size_t)(n->n_po+1)*sizeof(int)); n->pos[n->n_po++]=id; } }
            else if (strncmp(p, ".names", 6) == 0) {
                int toks[16], nt = 0; for (char *tok = strtok(p+6, " \t\r\n"); tok && nt < 16; tok = strtok(NULL, " \t\r\n")) toks[nt++] = cnet_id(n, tok);
                if (nt >= 1 && nt - 1 <= 6) { cur_out = toks[nt-1]; cur_k = nt-1; n->has_lut[cur_out]=1; n->k[cur_out]=cur_k; for (int j=0;j<cur_k;j++) n->ins[cur_out*6+j]=toks[j]; cur_on=0;cur_off=0;has_on=0;has_off=0; }
            } else if (strncmp(p, ".end", 4) == 0) break;
        } else if (!in_exdc && cur_out >= 0) {
            char *t1 = strtok(p, " \t\r\n"), *t2 = strtok(NULL, " \t\r\n");
            if (cur_k == 0) { if (t1&&t1[0]=='1'){cur_on=1;has_on=1;} else if (t1&&t1[0]=='0'){cur_off=1;has_off=1;} }
            else if (t1 && t2) {
                uint64_t m = (cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL);
                for (int j=0;j<cur_k;j++) { if (t1[j]=='1') m&=BASE6[j]; else if (t1[j]=='0') m&=~BASE6[j]; }
                if (t2[0]=='1'){cur_on|=m;has_on=1;} else if (t2[0]=='0'){cur_off|=m;has_off=1;}
            }
        }
    }
    if (cur_out >= 0) { uint64_t fm = (cur_k==6)?~0ULL:((1ULL<<(1<<cur_k))-1ULL); n->tt[cur_out] = has_on?(cur_on&fm):(has_off?((~cur_off)&fm):0ULL); }
    free(line); fclose(f); return 0;
}

static void cnet_rebuild(CNet *n) {
    int nv = n->stab.count;
    free(n->fo); free(n->arr); free(n->req); free(n->topo);
    n->fo=(int*)calloc((size_t)nv,sizeof(int)); n->arr=(int*)calloc((size_t)nv,sizeof(int));
    n->req=(int*)malloc((size_t)nv*sizeof(int)); n->topo=(int*)malloc((size_t)nv*sizeof(int));
    uint8_t *live=(uint8_t*)calloc((size_t)nv,1); int *q=(int*)malloc((size_t)nv*sizeof(int)), qt=0;
    for (int i=0;i<n->n_po;i++) { int id=n->pos[i]; if (!live[id]){live[id]=1;q[qt++]=id;} }
    for (int qh=0;qh<qt;qh++) { int u=q[qh]; if (n->has_lut[u]) for (int j=0;j<n->k[u];j++) { int w=n->ins[u*6+j]; if (!live[w]){live[w]=1;q[qt++]=w;} } }
    for (int u=0;u<nv;u++) if (!live[u]) n->has_lut[u]=0;
    int *indeg=(int*)calloc((size_t)nv,sizeof(int)), *head=(int*)malloc((size_t)nv*sizeof(int)); memset(head,-1,(size_t)nv*sizeof(int));
    int *eto=(int*)malloc((size_t)(nv*6+16)*sizeof(int)), *enext=(int*)malloc((size_t)(nv*6+16)*sizeof(int)), ec=0;
    for (int u=0;u<nv;u++) if (n->has_lut[u]) for (int j=0;j<n->k[u];j++) { int w=n->ins[u*6+j]; n->fo[w]++; if (n->has_lut[w]){indeg[u]++;eto[ec]=u;enext[ec]=head[w];head[w]=ec++;} }
    int qh=0; qt=0; for (int u=0;u<nv;u++) if (n->has_lut[u] && indeg[u]==0) q[qt++]=u;
    n->n_topo=0; n->max_lev=0;
    while (qh<qt) {
        int u=q[qh++]; n->topo[n->n_topo++]=u;
        int ma=0; for (int j=0;j<n->k[u];j++) if (n->arr[n->ins[u*6+j]]>ma) ma=n->arr[n->ins[u*6+j]];
        int ib=(n->k[u]==1&&(n->tt[u]==2ULL||n->tt[u]==1ULL));
        n->arr[u]=(n->k[u]==0)?0:(ib?ma:ma+1); if (n->arr[u]>n->max_lev) n->max_lev=n->arr[u];
        for (int e=head[u];e>=0;e=enext[e]) if (--indeg[eto[e]]==0) q[qt++]=eto[e];
    }
    for (int u=0;u<nv;u++) n->req[u]=n->max_lev;
    for (int ti=n->n_topo-1;ti>=0;ti--) {
        int u=n->topo[ti], ib=(n->k[u]==1&&(n->tt[u]==2ULL||n->tt[u]==1ULL)), r=n->req[u]-((n->k[u]==0||ib)?0:1);
        for (int j=0;j<n->k[u];j++) { int w=n->ins[u*6+j]; if (r<n->req[w]) n->req[w]=r; }
    }
    free(live); free(q); free(indeg); free(head); free(eto); free(enext);
    free(n->sim); free(n->Hnode);
    n->sim=(uint64_t*)calloc((size_t)nv*NW,sizeof(uint64_t)); n->Hnode=(double*)calloc((size_t)nv,sizeof(double));
    for (int i=0;i<n->n_pi;i++) { int id=n->pis[i]; uint64_t z=fnv1a(n->stab.names[id])^0x9E3779B97F4A7C15ULL; for (int w=0;w<NW;w++) n->sim[(size_t)id*NW+w]=rng_next(&z); }
    for (int ti=0;ti<n->n_topo;ti++) { int u=n->topo[ti]; for (int w=0;w<NW;w++) { uint64_t iw[6]; for (int j=0;j<n->k[u];j++) iw[j]=n->sim[(size_t)n->ins[u*6+j]*NW+w]; n->sim[(size_t)u*NW+w]=eval_lut6_w(n->k[u],iw,n->tt[u]); } }
    for (int id=0;id<nv;id++) { int o=0; for (int w=0;w<NW;w++) o+=__builtin_popcountll(n->sim[(size_t)id*NW+w]); n->Hnode[id]=bin_ent((double)o/(double)(NW*64)); }
}

static void cnet_write_blif(const CNet *n, const char *path) {
    FILE *f = fopen(path, "w"); if (!f) return;
    fprintf(f, ".model %s\n.inputs", n->model);
    for (int i=0;i<n->n_pi;i++) fprintf(f, " %s", n->stab.names[n->pis[i]]);
    fprintf(f, "\n.outputs");
    for (int i=0;i<n->n_po;i++) fprintf(f, " %s", n->stab.names[n->pos[i]]);
    fprintf(f, "\n");
    for (int ti=0;ti<n->n_topo;ti++) {
        int u=n->topo[ti]; if (!n->has_lut[u]) continue; int k=n->k[u];
        fprintf(f, ".names"); for (int j=0;j<k;j++) fprintf(f, " %s", n->stab.names[n->ins[u*6+j]]); fprintf(f, " %s\n", n->stab.names[u]);
        if (k==0) { if (n->tt[u]&1ULL) fprintf(f,"1\n"); }
        else {
            uint64_t fm=(k==6)?~0ULL:((1ULL<<(1<<k))-1ULL), on=n->tt[u]&fm, off=(~on)&fm;
            Cube6 c_on[64], c_off[64]; int n_on=0, n_off=0;
            isop_rec6(k,on,on,k-1,c_on,&n_on); isop_rec6(k,off,off,k-1,c_off,&n_off);
            int uo=(n_off>0 && n_off<n_on); Cube6 *cs=uo?c_off:c_on; int nc=uo?n_off:n_on; char oc=uo?'0':'1';
            for (int i=0;i<nc;i++) { for (int j=0;j<k;j++) fputc(cs[i].lit[j]==0?'0':(cs[i].lit[j]==1?'1':'-'),f); fprintf(f," %c\n",oc); }
        }
    }
    fprintf(f, ".end\n"); fclose(f);
}

static int is_in_tfi(const CNet *n, int root, int target) {
    if (root == target) return 1;
    int nv = n->stab.count; static uint32_t *vis = NULL; static int vcap = 0; static uint32_t stamp = 1;
    if (nv > vcap) { vcap = nv*2+1024; vis = (uint32_t*)realloc(vis, (size_t)vcap*sizeof(uint32_t)); memset(vis,0,(size_t)vcap*sizeof(uint32_t)); }
    stamp++; int stk[4096], sp=0; stk[sp++]=root; vis[root]=stamp;
    while (sp>0) { int u=stk[--sp]; if (!n->has_lut[u]) continue; for (int j=0;j<n->k[u];j++) { int w=n->ins[u*6+j]; if (w==target) return 1; if (vis[w]!=stamp && sp<4095) { vis[w]=stamp; stk[sp++]=w; } } }
    return 0;
}

static void eval_lut_feats(const CNet *n, int k, const int *ins, uint64_t tt, const uint64_t *ysim,
                           double *p_H, double *p_pinf, double *p_mininf, double *p_tc, double *p_sp) {
    int ones=0; for (int w=0;w<NW;w++) ones+=__builtin_popcountll(ysim[w]);
    *p_H = bin_ent((double)ones / (double)(NW*64));
    double pinf=0.0, minf=1.0;
    for (int j=0;j<k;j++) {
        int diff=0;
        for (int w=0;w<NW;w++) { uint64_t iw[6]; for (int r=0;r<k;r++) iw[r]=n->sim[(size_t)ins[r]*NW+w]; iw[j]=~iw[j]; diff+=__builtin_popcountll(eval_lut6_w(k,iw,tt)^ysim[w]); }
        double inf = (double)diff / (double)(NW*64);
        pinf += sqrt(inf); if (inf < minf) minf = inf;
    }
    *p_pinf = pinf; *p_mininf = minf;
    int Nrows = 1<<k, cnt[64]; memset(cnt,0,(size_t)Nrows*sizeof(int));
    for (int w=0;w<NW;w++) {
        uint64_t iw[6]; for (int j=0;j<k;j++) iw[j]=n->sim[(size_t)ins[j]*NW+w];
        for (int b=0;b<64;b++) { int idx=0; for (int j=0;j<k;j++) idx|=(int)(((iw[j]>>b)&1ULL)<<j); cnt[idx]++; }
    }
    double hj=0.0, sh=0.0; for (int j=0;j<k;j++) sh+=n->Hnode[ins[j]];
    for (int a=0;a<Nrows;a++) if (cnt[a]>0) { double p=(double)cnt[a]/(double)(NW*64); hj-=p*log2(p); }
    *p_tc = (sh>hj)?(sh-hj):0.0;
    double fw[64]; for (int a=0;a<Nrows;a++) fw[a]=((tt>>a)&1ULL)?-1.0:1.0;
    for (int len=1;len<Nrows;len<<=1) for (int i=0;i<Nrows;i+=(len<<1)) for (int j=0;j<len;j++) { double a=fw[i+j],b=fw[i+j+len]; fw[i+j]=a+b; fw[i+j+len]=a-b; }
    double se=0.0, invN=1.0/(double)Nrows;
    for (int a=0;a<Nrows;a++) { double c=fw[a]*invN, p2=c*c; if (p2>1e-12) se-=p2*log2(p2); }
    *p_sp = se;
}

static int check_ash2(int ns, const uint8_t *F, const int *S, int B_mask, int A_mask,
                      int *ku, int *iu, uint64_t *ttu, int *kv, int *iv, uint64_t *ttv) {
    int nb=0, na=0, bpos[6], apos[5];
    for (int i=0;i<ns;i++) { if ((B_mask>>i)&1) bpos[nb++]=i; if ((A_mask>>i)&1) apos[na++]=i; }
    if (nb<2 || nb>6 || na>5) return 0;
    int sh = B_mask & A_mask, n_sh = __builtin_popcount((unsigned)sh); if (n_sh>1) return 0;
    int sb=-1, sa=-1;
    if (n_sh==1) { int sv=__builtin_ctz((unsigned)sh); for(int j=0;j<nb;j++) if(bpos[j]==sv) sb=j; for(int j=0;j<na;j++) if(apos[j]==sv) sa=j; }
    int Br=1<<nb, Ar=1<<na, nsv=1<<n_sh; uint64_t h_tt=0, g_tt=0;
    for (int sv=0;sv<nsv;sv++) {
        uint64_t cp[2]={0,0}; int np=0;
        for (int br=0;br<Br;br++) {
            if (n_sh==1 && (((br>>sb)&1)!=sv)) continue;
            uint64_t pat=0;
            for (int ar=0;ar<Ar;ar++) {
                if (n_sh==1 && (((ar>>sa)&1)!=sv)) continue;
                int si=0; for(int j=0;j<nb;j++) if((br>>j)&1) si|=(1<<bpos[j]); for(int j=0;j<na;j++) if((ar>>j)&1) si|=(1<<apos[j]);
                if (F[si]) pat|=(1ULL<<ar);
            }
            int c=-1; for(int q=0;q<np;q++) if(cp[q]==pat){c=q;break;}
            if (c<0) { if (np>=2) return 0; c=np++; cp[c]=pat; }
            if (c==1) h_tt|=(1ULL<<br);
        }
        for (int c=0;c<np;c++) for (int ar=0;ar<Ar;ar++) { if (n_sh==1&&(((ar>>sa)&1)!=sv)) continue; if ((cp[c]>>ar)&1ULL) g_tt|=(1ULL<<((ar<<1)|c)); }
        if (np==1) for (int ar=0;ar<Ar;ar++) { if (n_sh==1&&(((ar>>sa)&1)!=sv)) continue; if ((cp[0]>>ar)&1ULL) g_tt|=(1ULL<<((ar<<1)|1)); }
    }
    *ku=nb; for(int j=0;j<nb;j++) iu[j]=S[bpos[j]]; *ttu=h_tt;
    *kv=na+1; iv[0]=-1; for(int j=0;j<na;j++) iv[j+1]=S[apos[j]]; *ttv=g_tt;
    return 1;
}

static inline int fast_sim_pin_ok(const CNet *n, int v, int pj, int w) {
    int kv = n->k[v], rows_k = 1 << kv; uint64_t must0 = 0, must1 = 0;
    for (int blk=0;blk<NW;blk++) {
        uint64_t iw[6], m[64]; m[0]=~0ULL;
        for (int j=0;j<kv;j++) iw[j]=n->sim[(size_t)((j==pj)?w:n->ins[v*6+j])*NW+blk];
        uint64_t y=n->sim[(size_t)v*NW+blk];
        for (int j=0;j<kv;j++) { int st=1<<j; uint64_t xj=iw[j], nxj=~xj; for (int i=0;i<st;i++) { uint64_t c=m[i]; m[i]=c&nxj; m[i+st]=c&xj; } }
        for (int a=0;a<rows_k;a++) { if (m[a]&y) must1|=(1ULL<<a); if (m[a]&(~y)) must0|=(1ULL<<a); }
        if (must0 & must1) return 0;
    }
    return 1;
}

static int verify_pin_swap_exact(const CNet *n, int v, int pj, int w, uint64_t *p_tt_new) {
    int kv=n->k[v], roots[7], nr=0; for (int j=0;j<kv;j++) roots[nr++]=n->ins[v*6+j]; roots[nr++]=w;
    int cut[16], nc=0, internal[32], ni=0;
    for (int i=0;i<nr;i++) { int d=0; for (int j=0;j<nc;j++) if (cut[j]==roots[i]) d=1; if (!d) cut[nc++]=roots[i]; }
    for (int st=0;st<16 && ni<24;st++) {
        int bi=-1, ba=-1, bd=100;
        for (int i=0;i<nc;i++) {
            int x=cut[i]; if (!n->has_lut[x]||n->k[x]==0) continue;
            int io=0; for (int j=0;j<nc;j++) if (j!=i && is_in_tfi(n,cut[j],x)) { io=1; break; }
            if (io) continue;
            int add=0; for (int j=0;j<n->k[x];j++) { int y=n->ins[x*6+j],ic=0,ii=0; for(int r=0;r<nc;r++) if(cut[r]==y) ic=1; for(int r=0;r<ni;r++) if(internal[r]==y) ii=1; if(!ic&&!ii) add++; }
            int del=add-1; if (nc+del<=11 && (del<bd || (del==bd && n->arr[x]>ba))) { bd=del; ba=n->arr[x]; bi=i; }
        }
        if (bi<0) break;
        int x=cut[bi]; internal[ni++]=x; cut[bi]=cut[--nc];
        for (int j=0;j<n->k[x];j++) { int y=n->ins[x*6+j],ic=0,ii=0; for(int r=0;r<nc;r++) if(cut[r]==y) ic=1; for(int r=0;r<ni;r++) if(internal[r]==y) ii=1; if(!ic&&!ii) cut[nc++]=y; }
    }
    if (ni==0 || nc>11) return 0;
    int ord[32], no=0, ui[32]={0};
    while (no<ni) {
        int pk=-1;
        for (int i=0;i<ni;i++) { if (ui[i]) continue; int x=internal[i], ok=1; for(int j=0;j<n->k[x];j++) { int y=n->ins[x*6+j]; for(int r=0;r<ni;r++) if(!ui[r]&&internal[r]==y){ok=0;break;} if(!ok) break; } if(ok){pk=i;break;} }
        if (pk<0) return 0; ui[pk]=1; ord[no++]=internal[pk];
    }
    for (int i=0;i<ni;i++) internal[i]=ord[i];
    int lid[48]; for(int i=0;i<nc;i++) lid[i]=cut[i]; for(int i=0;i<ni;i++) lid[nc+i]=internal[i];
    int tot=nc+ni, iin[24][6], rloc[7];
    for (int i=0;i<ni;i++) { int x=internal[i]; for(int j=0;j<n->k[x];j++) { int y=n->ins[x*6+j],f=-1; for(int r=0;r<nc+i;r++) if(lid[r]==y){f=r;break;} if(f<0) return 0; iin[i][j]=f; } }
    for (int i=0;i<nr;i++) { int f=-1; for(int r=0;r<tot;r++) if(lid[r]==roots[i]){f=r;break;} if(f<0) return 0; rloc[i]=f; }
    int nrows=1<<nc, nch=(nrows+63)>>6; uint64_t m0=0, m1=0, vals[48];
    for (int ch=0;ch<nch;ch++) {
        uint64_t valid=(nc<6)?((1ULL<<nrows)-1ULL):~0ULL;
        for(int i=0;i<nc;i++) vals[i]=(i<6)?BASE6[i]:(((ch>>(i-6))&1)?~0ULL:0ULL);
        for(int i=0;i<ni;i++) { int x=internal[i]; uint64_t iw[6]; for(int j=0;j<n->k[x];j++) iw[j]=vals[iin[i][j]]; vals[nc+i]=eval_lut6_w(n->k[x],iw,n->tt[x]); }
        uint64_t iwo[6], iwn[6]; for(int j=0;j<kv;j++) { iwo[j]=vals[rloc[j]]; iwn[j]=(j==pj)?vals[rloc[kv]]:vals[rloc[j]]; }
        uint64_t yo=eval_lut6_w(kv,iwo,n->tt[v]); int rk=1<<kv;
        for(int a=0;a<rk;a++) { uint64_t m=valid; for(int j=0;j<kv;j++) m&=((a>>j)&1)?iwn[j]:~iwn[j]; if(m&yo) m1|=(1ULL<<a); if(m&(~yo)) m0|=(1ULL<<a); }
        if (m0 & m1) return 0;
    }
    *p_tt_new = m1; return 1;
}

/* ---------- Pure-C11 Neural Move-Policy MLP (14 -> 32 -> 16 -> 1) ---------- */
#define NF 14
#define H1 32
#define H2 16

static const char *FEAT_NAMES[NF] = {
    "dInf", "dTC", "dSpE", "dFan", "dH", "dHvar", "dEdge",
    "fo_v", "k_v", "minInf_v", "tc_v", "sp_v", "is_pin", "drops_fo1"
};

typedef struct {
    double W1[H1][NF], b1[H1];
    double W2[H2][H1], b2[H2];
    double W3[H2], b3;
    /* Adam state */
    double mW1[H1][NF], vW1[H1][NF], mb1[H1], vb1[H1];
    double mW2[H2][H1], vW2[H2][H1], mb2[H2], vb2[H2];
    double mW3[H2], vW3[H2], mb3, vb3;
    int step;
} MLP;

static void mlp_init(MLP *m, uint64_t *rng) {
    memset(m, 0, sizeof(*m));
    double s1 = sqrt(2.0 / NF), s2 = sqrt(2.0 / H1), s3 = sqrt(1.0 / H2);
    for (int i=0;i<H1;i++) for (int j=0;j<NF;j++) m->W1[i][j] = s1 * rng_norm(rng);
    for (int i=0;i<H2;i++) for (int j=0;j<H1;j++) m->W2[i][j] = s2 * rng_norm(rng);
    for (int i=0;i<H2;i++) m->W3[i] = s3 * rng_norm(rng);
}
static double mlp_forward(const MLP *m, const double x[NF], double h1[H1], double h2[H2]) {
    for (int i=0;i<H1;i++) { double s=m->b1[i]; for (int j=0;j<NF;j++) s+=m->W1[i][j]*x[j]; h1[i]=(s>0.0)?s:0.01*s; }
    for (int i=0;i<H2;i++) { double s=m->b2[i]; for (int j=0;j<H1;j++) s+=m->W2[i][j]*h1[j]; h2[i]=(s>0.0)?s:0.01*s; }
    double out = m->b3; for (int i=0;i<H2;i++) out += m->W3[i]*h2[i];
    return out; /* logit */
}
static inline double sigmoid_d(double z) { return (z>20.0)?1.0-1e-9:((z<-20.0)?1e-9:1.0/(1.0+exp(-z))); }

typedef struct { double x[NF]; double y; int node_v; int node_u; } Sample;

static void mlp_train(MLP *m, const Sample *data, int n_train, int epochs, double lr, double pos_w) {
    double gW1[H1][NF], gb1[H1], gW2[H2][H1], gb2[H2], gW3[H2], gb3;
    int bs = 128;
    for (int ep = 0; ep < epochs; ep++) {
        for (int start = 0; start < n_train; start += bs) {
            int end = start + bs; if (end > n_train) end = n_train;
            int cnt = end - start;
            memset(gW1,0,sizeof(gW1)); memset(gb1,0,sizeof(gb1));
            memset(gW2,0,sizeof(gW2)); memset(gb2,0,sizeof(gb2));
            memset(gW3,0,sizeof(gW3)); gb3 = 0.0;
            for (int idx = start; idx < end; idx++) {
                double h1[H1], h2[H2];
                double logit = mlp_forward(m, data[idx].x, h1, h2);
                double p = sigmoid_d(logit);
                double y = data[idx].y;
                double w = (y > 0.5) ? pos_w : 1.0;
                double dl = w * (p - y) / (double)cnt;
                gb3 += dl;
                double dh2[H2];
                for (int i=0;i<H2;i++) { gW3[i] += dl * h2[i]; dh2[i] = dl * m->W3[i] * ((h2[i] > 0.0) ? 1.0 : 0.01); }
                double dh1[H1] = {0};
                for (int i=0;i<H2;i++) { gb2[i] += dh2[i]; for (int j=0;j<H1;j++) { gW2[i][j] += dh2[i]*h1[j]; dh1[j] += dh2[i]*m->W2[i][j]; } }
                for (int i=0;i<H1;i++) { double d1 = dh1[i] * ((h1[i] > 0.0) ? 1.0 : 0.01); gb1[i] += d1; for (int j=0;j<NF;j++) gW1[i][j] += d1 * data[idx].x[j]; }
            }
            m->step++;
            double b1=0.9, b2=0.999, bc1=1.0-pow(b1,m->step), bc2=1.0-pow(b2,m->step), wd=1e-4;
            #define ADAM_U(W,M,V,G) do { double g=(G)+wd*(W); M=b1*(M)+(1-b1)*g; V=b2*(V)+(1-b2)*g*g; W-=lr*((M)/bc1)/(sqrt((V)/bc2)+1e-8); } while(0)
            for(int i=0;i<H1;i++){ ADAM_U(m->b1[i],m->mb1[i],m->vb1[i],gb1[i]); for(int j=0;j<NF;j++) ADAM_U(m->W1[i][j],m->mW1[i][j],m->vW1[i][j],gW1[i][j]); }
            for(int i=0;i<H2;i++){ ADAM_U(m->b2[i],m->mb2[i],m->vb2[i],gb2[i]); for(int j=0;j<H1;j++) ADAM_U(m->W2[i][j],m->mW2[i][j],m->vW2[i][j],gW2[i][j]); }
            for(int i=0;i<H2;i++) ADAM_U(m->W3[i],m->mW3[i],m->vW3[i],gW3[i]);
            ADAM_U(m->b3,m->mb3,m->vb3,gb3);
            #undef ADAM_U
        }
    }
}

typedef struct { double val; int y; } P2;
static int cmp_p2(const void *a, const void *b) { double da=((const P2*)a)->val, db=((const P2*)b)->val; return (da<db)?-1:(da>db?1:0); }
static double calc_auroc(const MLP *m, const Sample *data, int n) {
    P2 *arr=(P2*)malloc((size_t)n*sizeof(P2)); int np=0, nn=0;
    for(int i=0;i<n;i++){ double h1[H1],h2[H2]; arr[i].val=mlp_forward(m,data[i].x,h1,h2); arr[i].y=(data[i].y>0.5)?1:0; if(arr[i].y) np++; else nn++; }
    if (!np || !nn) { free(arr); return 0.5; }
    qsort(arr,(size_t)n,sizeof(P2),cmp_p2);
    double rs=0;
    for(int i=0;i<n;){ int j=i+1; while(j<n && arr[j].val==arr[i].val) j++; double r=0.5*(i+1+j); for(int k=i;k<j;k++) if(arr[k].y) rs+=r; i=j; }
    free(arr); return (rs - 0.5*np*(np+1)) / ((double)np*(double)nn);
}

/* Collect or apply moves using policy: mode=0 (exploratory random collect), mode=1 (random policy), mode=2 (MLP policy) */
static int play_plateau_round(CNet *n, int depth_mode, int policy_mode, const MLP *mlp, uint64_t *rng,
                              Sample *log_buf, int *log_cnt, int log_cap, int *p_coll) {
    int moves = 0, colls = 0;
    /* Part 1: Exact 2-LUT Repartitioning */
    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti]; if (!n->has_lut[v] || n->k[v] < 2) continue;
        int kv0 = n->k[v];
        for (int pj = 0; pj < kv0; pj++) {
            int u = n->ins[v*6+pj];
            if (!n->has_lut[u] || n->k[u] < 2 || n->is_po[u] || n->fo[u] != 1) continue;
            int S[12], ns = 0;
            for (int j=0;j<n->k[u];j++){ int w=n->ins[u*6+j],d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<12) S[ns++]=w; }
            for (int j=0;j<kv0;j++){ int w=n->ins[v*6+j]; if(w==u) continue; int d=0; for(int r=0;r<ns;r++) if(S[r]==w) d=1; if(!d&&ns<12) S[ns++]=w; }
            if (ns > 10) continue;
            int nr = 1<<ns; uint8_t F[1024]; int um[6], vm[6];
            for (int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]){um[j]=r;break;}
            for (int j=0;j<kv0;j++) { if(n->ins[v*6+j]==u) vm[j]=-1; else for(int r=0;r<ns;r++) if(S[r]==n->ins[v*6+j]){vm[j]=r;break;} }
            for (int row=0;row<nr;row++) {
                int ui=0; for(int j=0;j<n->k[u];j++) ui|=(((row>>um[j])&1)<<j);
                int uv=(int)((n->tt[u]>>ui)&1ULL), vi=0;
                for(int j=0;j<kv0;j++) vi|=(((vm[j]<0)?uv:((row>>vm[j])&1))<<j);
                F[row]=(uint8_t)((n->tt[v]>>vi)&1ULL);
            }
            if (ns <= 6) {
                int okd=1; if (depth_mode){ int ma=0; for(int r=0;r<ns;r++) if(n->arr[S[r]]>ma) ma=n->arr[S[r]]; if(ma+1>n->req[v]) okd=0; }
                if (okd) {
                    uint64_t ntt=0; for(int row=0;row<nr;row++) if(F[row]) ntt|=(1ULL<<row);
                    int nk=ns, nins[6]; for(int r=0;r<ns;r++) nins[r]=S[r]; trim_lut(&nk,nins,&ntt);
                    n->k[v]=nk; n->tt[v]=ntt; for(int r=0;r<nk;r++) n->ins[v*6+r]=nins[r]; n->has_lut[u]=0; colls++; break;
                }
            }

            double Hu0, infu0, minu0, tcu0, spu0, Hv0, infv0, minv0, tcv0, spv0;
            eval_lut_feats(n, n->k[u], &n->ins[u*6], n->tt[u], &n->sim[(size_t)u*NW], &Hu0, &infu0, &minu0, &tcu0, &spu0);
            eval_lut_feats(n, kv0, &n->ins[v*6], n->tt[v], &n->sim[(size_t)v*NW], &Hv0, &infv0, &minv0, &tcv0, &spv0);
            int cur_use[10]={0};
            for(int j=0;j<n->k[u];j++) for(int r=0;r<ns;r++) if(S[r]==n->ins[u*6+j]) cur_use[r]++;
            for(int j=0;j<kv0;j++) if(n->ins[v*6+j]!=u) for(int r=0;r<ns;r++) if(S[r]==n->ins[v*6+j]) cur_use[r]++;

            int full=(1<<ns)-1, lim_arr=depth_mode?(n->req[v]-1):1000000;
            double best_sc = (policy_mode == 2) ? 0.0 : -1e30; /* MLP picks move with logit > 0 (highest P(collapse)) */
            int picked = 0, bku=0, bkv=0, biu[6], biv[6]; uint64_t bttu=0, bttv=0, busim[NW];
            double best_feat[NF]; int n_cands = 0;

            for (int bm=3; bm<full; bm++) {
                int nb=__builtin_popcount((unsigned)bm); if (nb<2||nb>6) continue;
                int am=full^bm, na=ns-nb; if (na>5) continue;
                if (depth_mode) {
                    int mab=0; for(int r=0;r<ns;r++) if(((bm>>r)&1)&&n->arr[S[r]]>mab) mab=n->arr[S[r]];
                    if (mab+1>lim_arr) continue;
                    int maa=mab+1; for(int r=0;r<ns;r++) if(((am>>r)&1)&&n->arr[S[r]]>maa) maa=n->arr[S[r]];
                    if (maa+1>n->req[v]) continue;
                }
                int ku1, kv1, iu1[6], iv1[6]; uint64_t ttu1, ttv1;
                if (!check_ash2(ns, F, S, bm, am, &ku1, iu1, &ttu1, &kv1, iv1, &ttv1)) continue;
                iv1[0]=u; trim_lut(&ku1,iu1,&ttu1); trim_lut(&kv1,iv1,&ttv1);
                int u_used=0; for(int j=0;j<kv1;j++) if(iv1[j]==u) u_used=1;
                if (!u_used) {
                    n->k[v]=kv1; n->tt[v]=ttv1; for(int j=0;j<kv1;j++) n->ins[v*6+j]=iv1[j]; n->has_lut[u]=0; colls++; picked=-1; break;
                }
                /* Skip identity move */
                if (ku1 == n->k[u] && kv1 == kv0 && ttu1 == n->tt[u] && ttv1 == n->tt[v]) continue;

                uint64_t usim[NW];
                for(int w=0;w<NW;w++){ uint64_t iw[6]; for(int j=0;j<ku1;j++) iw[j]=n->sim[(size_t)iu1[j]*NW+w]; usim[w]=eval_lut6_w(ku1,iw,ttu1); }
                int new_use[10]={0};
                for(int j=0;j<ku1;j++) for(int r=0;r<ns;r++) if(S[r]==iu1[j]) new_use[r]++;
                for(int j=0;j<kv1;j++) if(iv1[j]!=u) for(int r=0;r<ns;r++) if(S[r]==iv1[j]) new_use[r]++;
                double dfan=0.0, drops_fo1=0.0;
                for(int r=0;r<ns;r++) {
                    int fo0=n->fo[S[r]]+(n->is_po[S[r]]?1:0), fo1=fo0-cur_use[r]+new_use[r]; if(fo1<0) fo1=0;
                    dfan += sqrt((double)fo1) - sqrt((double)fo0);
                    if (fo0 == 2 && fo1 == 1) drops_fo1 = 1.0;
                }
                uint64_t old_usim[NW]; double old_Hu=n->Hnode[u];
                memcpy(old_usim,&n->sim[(size_t)u*NW],sizeof(old_usim)); memcpy(&n->sim[(size_t)u*NW],usim,sizeof(usim));
                double Hu1, infu1, minu1, tcu1, spu1, Hv1, infv1, minv1, tcv1, spv1;
                eval_lut_feats(n, ku1, iu1, ttu1, usim, &Hu1, &infu1, &minu1, &tcu1, &spu1);
                n->Hnode[u]=Hu1;
                eval_lut_feats(n, kv1, iv1, ttv1, &n->sim[(size_t)v*NW], &Hv1, &infv1, &minv1, &tcv1, &spv1);
                memcpy(&n->sim[(size_t)u*NW],old_usim,sizeof(old_usim)); n->Hnode[u]=old_Hu;

                double feat[NF] = {
                    (infu1+infv1)-(infu0+infv0), (tcu1+tcv1)-(tcu0+tcv0), (spu1+spv1)-(spu0+spv0),
                    dfan, Hu1-Hu0, Hu1*(1.0-Hu1)-Hu0*(1.0-Hu0), (double)((ku1+kv1)-(n->k[u]+kv0)),
                    (double)(n->fo[v]+(n->is_po[v]?1:0))/6.0, (double)kv0/6.0, minv0, tcv0, spv0/6.0, 0.0, drops_fo1
                };
                double sc = 0.0;
                if (policy_mode == 2) { double h1[H1], h2[H2]; sc = mlp_forward(mlp, feat, h1, h2); }
                else { sc = rng_unif(rng); }
                n_cands++;
                if ((policy_mode != 2 && (picked == 0 || sc > best_sc)) || (policy_mode == 2 && sc > best_sc)) {
                    best_sc = sc; picked = 1; bku = ku1; bkv = kv1;
                    memcpy(biu,iu1,sizeof(iu1)); memcpy(biv,iv1,sizeof(iv1));
                    bttu=ttu1; bttv=ttv1; memcpy(busim,usim,sizeof(usim)); memcpy(best_feat,feat,sizeof(feat));
                }
            }
            if (picked == 1 && (policy_mode == 2 || rng_unif(rng) < 0.35)) {
                for(int j=0;j<n->k[u];j++) n->fo[n->ins[u*6+j]]--;
                for(int j=0;j<n->k[v];j++) n->fo[n->ins[v*6+j]]--;
                n->k[u]=bku; n->tt[u]=bttu; for(int j=0;j<bku;j++){n->ins[u*6+j]=biu[j];n->fo[biu[j]]++;}
                n->k[v]=bkv; n->tt[v]=bttv; for(int j=0;j<bkv;j++){n->ins[v*6+j]=biv[j];n->fo[biv[j]]++;}
                memcpy(&n->sim[(size_t)u*NW],busim,sizeof(busim));
                int o=0; for(int w=0;w<NW;w++) o+=__builtin_popcountll(busim[w]); n->Hnode[u]=bin_ent((double)o/(double)(NW*64));
                if (log_buf && *log_cnt < log_cap) {
                    memcpy(log_buf[*log_cnt].x, best_feat, sizeof(best_feat));
                    log_buf[*log_cnt].y = 0.0; log_buf[*log_cnt].node_v = v; log_buf[*log_cnt].node_u = u;
                    (*log_cnt)++;
                }
                moves++; break;
            } else if (picked < 0) break;
        }
    }

    /* Part 2: Exact Local-Cone Pin Rebinding */
    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti]; if (!n->has_lut[v] || n->k[v] < 2) continue;
        int kv = n->k[v], cands[24], nc = 0;
        for (int j=0;j<kv;j++) {
            int f=n->ins[v*6+j]; if (!n->has_lut[f]) continue;
            for (int r=0;r<n->k[f];r++) {
                int w=n->ins[f*6+r]; if(w==v) continue;
                int d=0; for(int q=0;q<kv;q++) if(n->ins[v*6+q]==w) d=1; for(int q=0;q<nc;q++) if(cands[q]==w) d=1;
                if (!d && nc < 24) cands[nc++] = w;
            }
        }
        if (nc == 0) continue;
        double Hv0, infv0, minv0, tcv0, spv0;
        eval_lut_feats(n, kv, &n->ins[v*6], n->tt[v], &n->sim[(size_t)v*NW], &Hv0, &infv0, &minv0, &tcv0, &spv0);
        double best_sc = (policy_mode == 2) ? 0.0 : -1e30;
        int best_pj = -1, best_nk = 0, best_nins[6], best_oldw = -1; uint64_t best_tt = 0;
        double best_feat[NF];

        for (int pj=0;pj<kv;pj++) {
            int old_w = n->ins[v*6+pj];
            for (int ci=0;ci<nc;ci++) {
                int w = cands[ci];
                if (depth_mode && n->arr[w] + 1 > n->req[v]) continue;
                if (!fast_sim_pin_ok(n, v, pj, w)) continue;
                if (is_in_tfi(n, w, v)) continue;
                uint64_t tt_ex = 0; if (!verify_pin_swap_exact(n, v, pj, w, &tt_ex)) continue;
                int nk=kv, nins[6]; for(int j=0;j<kv;j++) nins[j]=(j==pj)?w:n->ins[v*6+j]; trim_lut(&nk,nins,&tt_ex);
                double Hv1, infv1, minv1, tcv1, spv1;
                eval_lut_feats(n, nk, nins, tt_ex, &n->sim[(size_t)v*NW], &Hv1, &infv1, &minv1, &tcv1, &spv1);
                int fo0=n->fo[old_w]+(n->is_po[old_w]?1:0), fo1=n->fo[w]+(n->is_po[w]?1:0);
                double dfan = (sqrt((double)(fo0>0?fo0-1:0)) - sqrt((double)fo0)) + (sqrt((double)(fo1+1)) - sqrt((double)fo1));
                double feat[NF] = {
                    infv1-infv0, tcv1-tcv0, spv1-spv0, dfan, 0.0, 0.0, (double)(nk - kv),
                    (double)(n->fo[v]+(n->is_po[v]?1:0))/6.0, (double)kv/6.0, minv0, tcv0, spv0/6.0, 1.0, (fo0==2)?1.0:0.0
                };
                double sc = (policy_mode == 2) ? ({ double h1[H1],h2[H2]; mlp_forward(mlp,feat,h1,h2); }) : rng_unif(rng);
                if ((policy_mode != 2 && (best_pj < 0 || sc > best_sc)) || (policy_mode == 2 && sc > best_sc)) {
                    best_sc = sc; best_pj = pj; best_tt = tt_ex; best_nk = nk; best_oldw = old_w;
                    memcpy(best_nins,nins,sizeof(nins)); memcpy(best_feat,feat,sizeof(feat));
                }
            }
        }
        if (best_pj >= 0 && (policy_mode == 2 || rng_unif(rng) < 0.35)) {
            for(int j=0;j<n->k[v];j++) n->fo[n->ins[v*6+j]]--;
            n->k[v]=best_nk; n->tt[v]=best_tt; for(int j=0;j<best_nk;j++){n->ins[v*6+j]=best_nins[j];n->fo[best_nins[j]]++;}
            if (log_buf && *log_cnt < log_cap) {
                memcpy(log_buf[*log_cnt].x, best_feat, sizeof(best_feat));
                log_buf[*log_cnt].y = 0.0; log_buf[*log_cnt].node_v = v; log_buf[*log_cnt].node_u = best_oldw;
                (*log_cnt)++;
            }
            moves++;
        }
    }
    *p_coll += colls;
    return moves;
}

/* Credit assignment: after running external zerosat_c11_v2 (or checking surviving wires), label moves whose v or u collapsed! */
static void label_episode_from_after(const CNet *before, const CNet *after, Sample *buf, int start, int end, int *n_pos) {
    /* Mark every wire in `before` that vanished (eliminated!) in `after`, plus its 1-hop neighbors */
    int nv = before->stab.count;
    uint8_t *elim = (uint8_t *)calloc((size_t)nv, 1);
    uint8_t *near_elim = (uint8_t *)calloc((size_t)nv, 1);
    for (int ti = 0; ti < before->n_topo; ti++) {
        int u = before->topo[ti];
        if (!before->has_lut[u]) continue;
        /* Check if name still has a LUT in `after` */
        const char *nm = before->stab.names[u];
        int m = after->stab.n_buck - 1, b = (int)(fnv1a(nm) & (uint64_t)m), aid = -1;
        for (int i = after->stab.buckets[b]; i >= 0; i = after->stab.next[i]) if (strcmp(after->stab.names[i], nm)==0) { aid=i; break; }
        if (aid < 0 || !after->has_lut[aid]) { elim[u] = 1; near_elim[u] = 1; }
    }
    /* Expand 1-hop */
    for (int ti = 0; ti < before->n_topo; ti++) {
        int u = before->topo[ti]; if (!before->has_lut[u]) continue;
        for (int j = 0; j < before->k[u]; j++) {
            int w = before->ins[u*6+j];
            if (elim[u]) near_elim[w] = 1;
            if (elim[w]) near_elim[u] = 1;
        }
    }
    for (int i = start; i < end; i++) {
        if ((buf[i].node_v >= 0 && near_elim[buf[i].node_v]) || (buf[i].node_u >= 0 && near_elim[buf[i].node_u])) {
            buf[i].y = 1.0; (*n_pos)++;
        }
    }
    free(elim); free(near_elim);
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage:\n  %s --train <zerosat_bin> <model_out.bin> <train1.blif> [train2.blif ...]\n"
                        "  %s --eval <model.bin> <policy:nn|rand> <in.blif> <out.blif> [--depth] [--rounds 4]\n", argv[0], argv[0]);
        return 1;
    }
    uint64_t rng = 0x1337C0DECAFEBABEULL;
    if (strcmp(argv[1], "--train") == 0 && argc >= 5) {
        const char *v2bin = argv[2], *model_out = argv[3];
        int max_samp = 60000;
        Sample *samps = (Sample *)calloc((size_t)max_samp, sizeof(Sample));
        int n_samps = 0, tot_pos = 0;
        double t0 = wall_sec();
        printf("=== GAMIFIED LUT-6 SELF-PLAY COLLECTOR ===\n");
        for (int fi = 4; fi < argc; fi++) {
            const char *path = argv[fi];
            for (int ep = 0; ep < 3; ep++) {
                CNet net; if (cnet_load_blif(&net, path) != 0) continue;
                cnet_rebuild(&net);
                int s0 = n_samps, colls = 0;
                play_plateau_round(&net, 0, 0, NULL, &rng, samps, &n_samps, max_samp, &colls);
                cnet_rebuild(&net);
                char tmp_p[256], tmp_v[256], cmd[1024];
                snprintf(tmp_p, sizeof(tmp_p), "/tmp/rl_ep_%d_%d.blif", fi, ep);
                snprintf(tmp_v, sizeof(tmp_v), "/tmp/rl_ep_%d_%d_v2.blif", fi, ep);
                cnet_write_blif(&net, tmp_p);
                snprintf(cmd, sizeof(cmd), "%s --in %s --out %s --mode size --passes 2 >/dev/null 2>&1", v2bin, tmp_p, tmp_v);
                (void)system(cmd);
                CNet after;
                if (cnet_load_blif(&after, tmp_v) == 0) {
                    cnet_rebuild(&after);
                    int ep_pos = 0;
                    label_episode_from_after(&net, &after, samps, s0, n_samps, &ep_pos);
                    tot_pos += ep_pos;
                    printf("  [Train %s ep=%d] collected=%4d moves, unlocked_collapse=%3d (%.1f%%) | LUT %d->%d\n",
                           path, ep, n_samps - s0, ep_pos, 100.0*(double)ep_pos/(double)((n_samps-s0)?(n_samps-s0):1),
                           net.n_topo, after.n_topo);
                    fflush(stdout);
                }
            }
        }
        /* Shuffle samples */
        for (int i = n_samps - 1; i > 0; i--) {
            int j = (int)(rng_next(&rng) % (uint64_t)(i + 1));
            Sample tmp = samps[i]; samps[i] = samps[j]; samps[j] = tmp;
        }
        int n_tr = (n_samps * 4) / 5, n_va = n_samps - n_tr;
        double pos_rate = (double)tot_pos / (double)(n_samps ? n_samps : 1);
        double pos_w = (pos_rate > 0.01 && pos_rate < 0.99) ? ((1.0 - pos_rate) / pos_rate) : 1.0;
        if (pos_w > 10.0) pos_w = 10.0;
        MLP mlp; mlp_init(&mlp, &rng);
        mlp_train(&mlp, samps, n_tr, 60, 0.005, pos_w);
        double tr_auc = calc_auroc(&mlp, samps, n_tr);
        double va_auc = calc_auroc(&mlp, samps + n_tr, n_va);
        printf("=== NEURAL POLICY TRAINED (N=%d, pos=%.1f%%, pos_w=%.2f) | Train AUROC=%.4f, Val AUROC=%.4f | %.2fs ===\n",
               n_samps, 100.0 * pos_rate, pos_w, tr_auc, va_auc, wall_sec() - t0);
        /* Print learned first-layer feature sensitivity (L2 norm of W1 columns + signed mean sensitivity) */
        printf("Learned Neural Feature Importance (|dLogit/dx_j|):\n  ");
        for (int j = 0; j < NF; j++) {
            double s_abs = 0.0, s_sgn = 0.0;
            for (int i = 0; i < H1; i++) {
                double w1 = mlp.W1[i][j], eff = 0.0;
                for (int k = 0; k < H2; k++) eff += mlp.W3[k] * mlp.W2[k][i];
                s_abs += fabs(w1 * eff); s_sgn += w1 * eff;
            }
            printf("%s:%+.2f(%.2f) ", FEAT_NAMES[j], s_sgn, s_abs);
            if (j == 6) printf("\n  ");
        }
        printf("\n");
        FILE *mf = fopen(model_out, "wb"); if (mf) { fwrite(&mlp, sizeof(MLP), 1, mf); fclose(mf); }
        free(samps);
    } else if (strcmp(argv[1], "--eval") == 0 && argc >= 6) {
        const char *model_in = argv[2], *pol = argv[3], *in_p = argv[4], *out_p = argv[5];
        int depth_mode = 0, rounds = 4;
        for (int i = 6; i < argc; i++) {
            if (strcmp(argv[i], "--depth") == 0) depth_mode = 1;
            else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        }
        MLP mlp; memset(&mlp, 0, sizeof(mlp));
        int pmode = (strcmp(pol, "nn") == 0) ? 2 : 1;
        if (pmode == 2) { FILE *mf = fopen(model_in, "rb"); if (!mf) { fprintf(stderr, "No model %s\n", model_in); return 1; } (void)fread(&mlp, sizeof(MLP), 1, mf); fclose(mf); }
        double t0 = wall_sec();
        CNet net; if (cnet_load_blif(&net, in_p) != 0) return 1;
        cnet_rebuild(&net);
        int l0 = 0, e0 = 0; for(int i=0;i<net.n_topo;i++){ int u=net.topo[i]; if(net.k[u]>0 && !(net.k[u]==1&&net.tt[u]==2)){l0++;e0+=net.k[u];} }
        int tm = 0, tc = 0;
        for (int r = 0; r < rounds; r++) {
            int c = 0, m = play_plateau_round(&net, depth_mode, pmode, &mlp, &rng, NULL, NULL, 0, &c);
            cnet_rebuild(&net); tm += m; tc += c;
            if (m + c == 0) break;
        }
        int l1 = 0, e1 = 0; for(int i=0;i<net.n_topo;i++){ int u=net.topo[i]; if(net.k[u]>0 && !(net.k[u]==1&&net.tt[u]==2)){l1++;e1+=net.k[u];} }
        cnet_write_blif(&net, out_p);
        printf("[POLICY:%-4s] %s | LUT %d->%d (d=%+d) Edge %d->%d (d=%+d) Lev=%d | moves=%d coll=%d | %.2fs\n",
               pol, in_p, l0, l1, l1-l0, e0, e1, e1-e0, net.max_lev, tm, tc, wall_sec() - t0);
    }
    return 0;
}
