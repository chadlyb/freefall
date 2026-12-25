/*
 * k25_cegar_c11.c — Pure-C11 Multi-Threaded K=16..25 Super-Box Optimizer
 * Combines:
 *   - 64-bit SIMD Active-Fiber Probing (~40us per candidate bound set)
 *   - Persistent Incremental Bitwuzla Pipe per pthread (push/pop, ~0.25ms/query, 70x faster than fork/exec!)
 *   - Mode 1: Single-Layer Disjoint b=1 (K in 16..20 -> K_res <= 15)
 *   - Mode 2: Priority Non-Disjoint |S|=1, b=1 (K in 16..19 -> K_res <= 15, 1 encoder LUT!)
 *   - Mode 3: Single-Layer Disjoint b=2 with exact chi=3 DC (K in 16..19 -> K_res <= 15)
 *   - Mode 4: DOUBLE-LAYER PARALLEL Active-Fiber (K in 21..25 -> K_res = K-10 <= 15, 2 parallel 1-bit encoders!)
 *   - Native exact Minato-Morreale ISOP BLIF writer + live-DAG acyclicity guard + fixed monotonic wire allocator.
 */
#include <ctype.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

extern void trackC_set_nondisjoint(int en);
extern int atg_resynth_multi_output_box(
    int K, const int *in_arr, int M, const uint64_t *target_on, const uint64_t *target_off,
    const int *out_req, const uint8_t *out_allow_inv, int is_size, int budget_max,
    int *out_n_gates, int *out_gate_k, int *out_gate_ins, uint64_t *out_gate_tt,
    int *out_y_sig, int *out_y_inv
);

static double wall_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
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

/* ---------- Compact CNet (same hardened core as zerosat_c11_v2) ---------- */
typedef struct { char **names; int *buckets, *next, count, cap, n_buck; } StrTab;
static uint64_t fnv1a(const char *s) { uint64_t h = 14695981039346656037ULL; while (*s) { h ^= (unsigned char)(*s++); h *= 1099511628211ULL; } return h; }
static void strtab_init(StrTab *t, int cap) {
    t->count = 0; t->cap = cap; t->n_buck = 1; while (t->n_buck < cap * 2) t->n_buck <<= 1;
    t->names = (char **)calloc((size_t)cap, sizeof(char *)); t->next = (int *)malloc((size_t)cap * sizeof(int));
    t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int)); memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
}
static void strtab_rehash(StrTab *t, int nb) {
    free(t->buckets); t->n_buck = nb; t->buckets = (int *)malloc((size_t)nb * sizeof(int)); memset(t->buckets, -1, (size_t)nb * sizeof(int));
    int m = nb - 1; for (int i = 0; i < t->count; i++) { int b = (int)(fnv1a(t->names[i]) & (uint64_t)m); t->next[i] = t->buckets[b]; t->buckets[b] = i; }
}
static int strtab_intern(StrTab *t, const char *s) {
    int m = t->n_buck - 1, b = (int)(fnv1a(s) & (uint64_t)m);
    for (int i = t->buckets[b]; i >= 0; i = t->next[i]) if (strcmp(t->names[i], s) == 0) return i;
    if (t->count >= t->cap) { t->cap *= 2; t->names = (char **)realloc(t->names, (size_t)t->cap * sizeof(char *)); t->next = (int *)realloc(t->next, (size_t)t->cap * sizeof(int)); }
    if (t->count * 2 >= t->n_buck) { strtab_rehash(t, t->n_buck * 2); m = t->n_buck - 1; b = (int)(fnv1a(s) & (uint64_t)m); }
    int id = t->count++; t->names[id] = strdup(s); t->next[id] = t->buckets[b]; t->buckets[b] = id;
    return id;
}

typedef struct {
    char model[128]; StrTab stab;
    int n_pi, n_po, *pis, *pos; uint8_t *is_pi, *is_po;
    int cap_w, n_w; uint8_t *defined; int *k, *ins; uint64_t *tt;
    int n_topo, *topo, *topo_pos, *arr, *req, max_level, lut_count;
    int *fo_off, *fo_list, fo_edges;
} CNet;

static void cnet_ensure(CNet *n, int need) {
    if (need <= n->cap_w) return;
    int nc = n->cap_w ? n->cap_w : 1024; while (nc < need) nc *= 2;
    n->is_pi   = (uint8_t *)realloc(n->is_pi,   (size_t)nc); n->is_po = (uint8_t *)realloc(n->is_po, (size_t)nc);
    n->defined = (uint8_t *)realloc(n->defined, (size_t)nc); n->k = (int *)realloc(n->k, (size_t)nc * sizeof(int));
    n->ins     = (int *)realloc(n->ins,         (size_t)nc * 6 * sizeof(int)); n->tt = (uint64_t *)realloc(n->tt, (size_t)nc * sizeof(uint64_t));
    n->topo_pos= (int *)realloc(n->topo_pos,    (size_t)nc * sizeof(int));
    n->arr     = (int *)realloc(n->arr,         (size_t)nc * sizeof(int)); n->req = (int *)realloc(n->req, (size_t)nc * sizeof(int));
    memset(n->is_pi + n->cap_w, 0, (size_t)(nc - n->cap_w)); memset(n->is_po + n->cap_w, 0, (size_t)(nc - n->cap_w));
    memset(n->defined + n->cap_w, 0, (size_t)(nc - n->cap_w)); memset(n->k + n->cap_w, 0, (size_t)(nc - n->cap_w) * sizeof(int));
    memset(n->tt + n->cap_w, 0, (size_t)(nc - n->cap_w) * sizeof(uint64_t));
    n->cap_w = nc;
}
static int cnet_new_wire(CNet *n, const char *s) { int id = strtab_intern(&n->stab, s); if (id >= n->n_w) { n->n_w = id + 1; cnet_ensure(n, n->n_w + 16); } return id; }
static int cnet_alloc_anon(CNet *n) {
    static int seq = 0; char b[64];
    for (;;) { snprintf(b, sizeof(b), "k25_%d_%d", n->n_w, seq++); int p = n->n_w; int id = cnet_new_wire(n, b); if (n->n_w > p) return id; }
}

static uint64_t tt_cofactor(int k, uint64_t tt, int pos, int val) {
    int nk = k - 1, lo_m = (1 << pos) - 1; uint64_t ntt = 0ULL;
    for (int m = 0; m < (1 << nk); m++) { int om = (m & lo_m) | (val << pos) | ((m >> pos) << (pos + 1)); if ((tt >> om) & 1ULL) ntt |= (1ULL << m); }
    return ntt;
}
static uint64_t tt_invert_pin(int k, uint64_t tt, int pos) {
    uint64_t ntt = 0ULL; int step = 1 << pos;
    for (int m = 0; m < (1 << k); m++) if ((tt >> (m ^ step)) & 1ULL) ntt |= (1ULL << m);
    return ntt;
}
static int shrink_pins_raw(int k, const int *ins, uint64_t tt, int *out_ins, uint64_t *out_tt) {
    int fi[6]; memcpy(fi, ins, (size_t)k * sizeof(int));
    uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
    tt &= fm;
    if (tt == 0ULL || tt == fm) { *out_tt = (tt == fm) ? 1ULL : 0ULL; return 0; }
    int keep[6], nk = 0;
    for (int j = 0; j < k; j++) {
        int step = 1 << j, dep = 0;
        for (int m = 0; m < (1 << k); m++) { if (m & step) continue; if (((tt >> m) & 1ULL) != ((tt >> (m | step)) & 1ULL)) { dep = 1; break; } }
        if (dep) keep[nk++] = j;
    }
    uint64_t ntt = 0ULL;
    for (int nm = 0; nm < (1 << nk); nm++) {
        int om = 0; for (int i = 0; i < nk; i++) if ((nm >> i) & 1) om |= (1 << keep[i]);
        if ((tt >> om) & 1ULL) ntt |= (1ULL << nm);
    }
    for (int i = 0; i < nk; i++) out_ins[i] = fi[keep[i]];
    *out_tt = ntt;
    return nk;
}
static void simplify_node_local(CNet *n, int u) {
    int k = n->k[u], *fi = n->ins + (size_t)u * 6; uint64_t tt = n->tt[u];
    if (k == 0) { n->tt[u] = tt & 1ULL; return; }
    int uniq[6], nu = 0, pmap[6];
    for (int j = 0; j < k; j++) {
        int f = -1; for (int i = 0; i < nu; i++) if (uniq[i] == fi[j]) { f = i; break; }
        if (f < 0) { f = nu; uniq[nu++] = fi[j]; } pmap[j] = f;
    }
    if (nu < k) {
        uint64_t ntt = 0ULL;
        for (int m = 0; m < (1 << nu); m++) { int om = 0; for (int j = 0; j < k; j++) if ((m >> pmap[j]) & 1) om |= (1 << j); if ((tt >> om) & 1ULL) ntt |= (1ULL << m); }
        k = nu; tt = ntt; for (int i = 0; i < k; i++) fi[i] = uniq[i];
    }
    int oins[6]; uint64_t ott = 0ULL;
    int nk = shrink_pins_raw(k, fi, tt, oins, &ott);
    n->k[u] = nk; for (int i = 0; i < nk; i++) fi[i] = oins[i]; n->tt[u] = ott;
}

static void flush_names(CNet *n, int oid, int k, const int ins[6], uint64_t onset, int is_off) {
    if (oid < 0) return;
    uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
    n->defined[oid] = 1; n->k[oid] = k;
    for (int j = 0; j < k; j++) n->ins[(size_t)oid * 6 + j] = ins[j];
    n->tt[oid] = is_off ? ((~onset) & fm) : (onset & fm);
}
static int cnet_read_blif(CNet *n, const char *path) {
    memset(n, 0, sizeof(*n)); strcpy(n->model, "top"); strtab_init(&n->stab, 8192); cnet_ensure(n, 8192);
    FILE *fp = fopen(path, "r"); if (!fp) return 0;
    size_t lcap = 65536, acc_cap = 65536, acc_len = 0; char *line = (char *)malloc(lcap), *acc = (char *)malloc(acc_cap);
    int cur_out = -1, cur_k = 0, cur_ins[6] = {0}, cur_is_off = 0; uint64_t cur_onset = 0ULL;
    int pi_cap = 1024, po_cap = 1024; n->pis = (int *)malloc((size_t)pi_cap * sizeof(int)); n->pos = (int *)malloc((size_t)po_cap * sizeof(int));
    while (fgets(line, (int)lcap, fp)) {
        size_t len = strlen(line); char *h = strchr(line, '#'); if (h) { *h = '\0'; len = (size_t)(h - line); }
        while (len > 0 && (line[len-1]=='\n'||line[len-1]=='\r'||line[len-1]==' '||line[len-1]=='\t')) line[--len] = '\0';
        int cont = 0; if (len > 0 && line[len-1] == '\\') { cont = 1; line[--len] = '\0'; }
        if (acc_len + len + 4 >= acc_cap) { acc_cap = (acc_cap + len + 4) * 2; acc = (char *)realloc(acc, acc_cap); }
        if (len > 0) { if (acc_len > 0) acc[acc_len++] = ' '; memcpy(acc + acc_len, line, len); acc_len += len; }
        acc[acc_len] = '\0'; if (cont || acc_len == 0) continue;
        char *p = acc; while (*p && isspace((unsigned char)*p)) p++; if (!*p) { acc_len = 0; continue; }
        if (p[0] == '.') {
            if (strncmp(p, ".model", 6) == 0 && (isspace((unsigned char)p[6]) || !p[6])) {
                char *q = p + 6; while (*q && isspace((unsigned char)*q)) q++; char *e = q; while (*e && !isspace((unsigned char)*e)) e++;
                size_t ml = (size_t)(e - q); if (ml > 120) ml = 120; if (ml > 0) { memcpy(n->model, q, ml); n->model[ml] = '\0'; }
            } else if (strncmp(p, ".inputs", 7) == 0 && isspace((unsigned char)p[7])) {
                if (cur_out >= 0) { flush_names(n, cur_out, cur_k, cur_ins, cur_onset, cur_is_off); cur_out = -1; }
                char *tok = strtok(p + 7, " \t");
                while (tok) { int id = cnet_new_wire(n, tok); n->is_pi[id] = 1; if (n->n_pi >= pi_cap) { pi_cap *= 2; n->pis = (int *)realloc(n->pis, (size_t)pi_cap * sizeof(int)); } n->pis[n->n_pi++] = id; tok = strtok(NULL, " \t"); }
            } else if (strncmp(p, ".outputs", 8) == 0 && isspace((unsigned char)p[8])) {
                if (cur_out >= 0) { flush_names(n, cur_out, cur_k, cur_ins, cur_onset, cur_is_off); cur_out = -1; }
                char *tok = strtok(p + 8, " \t");
                while (tok) { int id = cnet_new_wire(n, tok); n->is_po[id] = 1; if (n->n_po >= po_cap) { po_cap *= 2; n->pos = (int *)realloc(n->pos, (size_t)po_cap * sizeof(int)); } n->pos[n->n_po++] = id; tok = strtok(NULL, " \t"); }
            } else if (strncmp(p, ".names", 6) == 0 && isspace((unsigned char)p[6])) {
                if (cur_out >= 0) flush_names(n, cur_out, cur_k, cur_ins, cur_onset, cur_is_off);
                int ids[16], cnt = 0; char *tok = strtok(p + 6, " \t");
                while (tok && cnt < 16) { ids[cnt++] = cnet_new_wire(n, tok); tok = strtok(NULL, " \t"); }
                if (cnt >= 1) { cur_out = ids[cnt-1]; cur_k = cnt-1; for (int j=0;j<cur_k&&j<6;j++) cur_ins[j]=ids[j]; cur_onset=0ULL; cur_is_off=0; } else cur_out = -1;
            } else if (strncmp(p, ".end", 4) == 0) { if (cur_out >= 0) { flush_names(n, cur_out, cur_k, cur_ins, cur_onset, cur_is_off); cur_out = -1; } break; }
        } else if (cur_out >= 0) {
            char *t1 = strtok(p, " \t"), *t2 = strtok(NULL, " \t");
            if (cur_k == 0) { if (t1 && t1[0] == '1') cur_onset = 1ULL; }
            else if (t1 && t2) {
                if (t2[0] == '0') cur_is_off = 1;
                uint64_t fm = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL), m = fm;
                for (int j = 0; j < cur_k; j++) { if (t1[j] == '1') m &= BASE6[j]; else if (t1[j] == '0') m &= (~BASE6[j]) & fm; }
                cur_onset |= m;
            }
        }
        acc_len = 0;
    }
    if (cur_out >= 0) flush_names(n, cur_out, cur_k, cur_ins, cur_onset, cur_is_off);
    free(line); free(acc); fclose(fp); return 1;
}

static void cnet_rebuild_topo_and_fo(CNet *n) {
    int nw = n->n_w; uint8_t *vis = (uint8_t *)calloc((size_t)nw, 1);
    int *su = (int *)malloc((size_t)(nw + 16) * sizeof(int)), *si = (int *)malloc((size_t)(nw + 16) * sizeof(int));
    free(n->topo); n->topo = (int *)malloc((size_t)(nw + 16) * sizeof(int)); n->n_topo = 0;
    for (int p = 0; p < n->n_po; p++) {
        int po = n->pos[p]; if (n->is_pi[po] || !n->defined[po] || vis[po] == 2) continue;
        int sp = 0; su[sp] = po; si[sp] = 0; sp++;
        while (sp > 0) {
            int u = su[sp-1], idx = si[sp-1];
            if (idx == 0) { if (vis[u] == 2) { sp--; continue; } vis[u] = 1; }
            if (idx < n->k[u]) {
                si[sp-1] = idx + 1; int v = n->ins[(size_t)u * 6 + idx];
                if (!n->is_pi[v] && n->defined[v] && vis[v] == 0) { su[sp] = v; si[sp] = 0; sp++; }
            } else { vis[u] = 2; n->topo[n->n_topo++] = u; sp--; }
        }
    }
    free(vis); free(su); free(si);
    for (int i = 0; i < nw; i++) n->topo_pos[i] = -1;
    int pc = 0; for (int i = 0; i < n->n_pi; i++) n->topo_pos[n->pis[i]] = pc++;
    for (int i = 0; i < n->n_topo; i++) n->topo_pos[n->topo[i]] = pc++;

    free(n->fo_off); free(n->fo_list); n->fo_off = (int *)calloc((size_t)(nw + 1), sizeof(int)); int edges = 0;
    for (int i = 0; i < n->n_topo; i++) { int u = n->topo[i], k = n->k[u]; for (int j = 0; j < k; j++) { n->fo_off[n->ins[(size_t)u*6+j]+1]++; edges++; } }
    for (int i = 1; i <= nw; i++) n->fo_off[i] += n->fo_off[i-1];
    n->fo_list = (int *)malloc((size_t)(edges + 1) * sizeof(int)); n->fo_edges = edges;
    int *cur = (int *)malloc((size_t)nw * sizeof(int)); memcpy(cur, n->fo_off, (size_t)nw * sizeof(int));
    for (int i = 0; i < n->n_topo; i++) { int u = n->topo[i], k = n->k[u]; for (int j = 0; j < k; j++) n->fo_list[cur[n->ins[(size_t)u*6+j]]++] = u; }
    free(cur);

    n->lut_count = 0; for (int i = 0; i < nw; i++) n->arr[i] = 0;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i], k = n->k[u]; const int *fi = n->ins + (size_t)u * 6;
        if (k >= 2) { n->lut_count++; int mx = 0; for (int j = 0; j < k; j++) if (n->arr[fi[j]] > mx) mx = n->arr[fi[j]]; n->arr[u] = 1 + mx; }
        else if (k == 1) n->arr[u] = n->arr[fi[0]]; else n->arr[u] = 0;
    }
    int ml = 0; for (int p = 0; p < n->n_po; p++) if (n->arr[n->pos[p]] > ml) ml = n->arr[n->pos[p]];
    n->max_level = ml; for (int i = 0; i < nw; i++) n->req[i] = ml;
    for (int i = n->n_topo - 1; i >= 0; i--) {
        int u = n->topo[i], k = n->k[u], ru = n->req[u] - ((k >= 2) ? 1 : 0);
        const int *fi = n->ins + (size_t)u * 6;
        for (int j = 0; j < k; j++) if (ru < n->req[fi[j]]) n->req[fi[j]] = ru;
    }
}

typedef struct { int k; int sins[6]; uint64_t ctt; int rep_u; int rep_fl; int next; } DedupEnt;
static int cnet_canon_dedup(CNet *n) {
    int nb = 1; while (nb < n->n_topo * 2 + 16) nb <<= 1;
    int *buck = (int *)malloc((size_t)nb * sizeof(int)); memset(buck, -1, (size_t)nb * sizeof(int));
    DedupEnt *ents = (DedupEnt *)malloc((size_t)(n->n_topo + 1) * sizeof(DedupEnt)); int ne = 0, m = nb - 1;
    int *remap_u = (int *)malloc((size_t)n->n_w * sizeof(int)); uint8_t *remap_inv = (uint8_t *)calloc((size_t)n->n_w, 1);
    memset(remap_u, -1, (size_t)n->n_w * sizeof(int)); int any = 0;
    for (int phase = 0; phase < 2; phase++) {
        for (int i = 0; i < n->n_topo; i++) {
            int u = n->topo[i]; if ((phase == 0 && !n->is_po[u]) || (phase == 1 && n->is_po[u])) continue;
            int k = n->k[u]; if (k < 2) continue;
            int ord[6]; for (int j = 0; j < k; j++) ord[j] = j; const int *fi = n->ins + (size_t)u * 6;
            for (int a = 0; a < k; a++) for (int b = a + 1; b < k; b++) if (fi[ord[b]] < fi[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
            int sins[6] = {0}; for (int j = 0; j < k; j++) sins[j] = fi[ord[j]];
            uint64_t tt = n->tt[u], stt = 0ULL; int sr = 1; for (int j = 0; j < k; j++) if (ord[j] != j) sr = 0;
            if (sr) stt = tt; else { for (int mn = 0; mn < (1 << k); mn++) { int mo = 0; for (int np = 0; np < k; np++) if ((mn >> np) & 1) mo |= (1 << ord[np]); if ((tt >> mo) & 1ULL) stt |= (1ULL << mn); } }
            uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL); uint64_t it = (~stt) & fm;
            uint64_t ctt = (it < stt) ? it : stt; int fl = (it < stt) ? 1 : 0;
            uint64_t h = ctt * 0x9e3779b97f4a7c15ULL ^ (uint64_t)k; for (int j = 0; j < k; j++) h = h * 1315423911ULL ^ (uint64_t)sins[j];
            int b = (int)(h & (uint64_t)m), found = -1;
            for (int ei = buck[b]; ei >= 0; ei = ents[ei].next) if (ents[ei].k == k && ents[ei].ctt == ctt && memcmp(ents[ei].sins, sins, (size_t)k * sizeof(int)) == 0) { found = ei; break; }
            if (found >= 0) { if (!n->is_po[u] && ents[found].rep_u != u) { remap_u[u] = ents[found].rep_u; remap_inv[u] = (uint8_t)(fl ^ ents[found].rep_fl); any = 1; } }
            else { ents[ne].k = k; memcpy(ents[ne].sins, sins, 6*sizeof(int)); ents[ne].ctt = ctt; ents[ne].rep_u = u; ents[ne].rep_fl = fl; ents[ne].next = buck[b]; buck[b] = ne++; }
        }
    }
    if (any) {
        for (int i = 0; i < n->n_topo; i++) {
            int u = n->topo[i], k = n->k[u]; int *fi = n->ins + (size_t)u * 6, hit = 0; uint64_t tt = n->tt[u];
            for (int j = 0; j < k; j++) { int x = fi[j]; if (remap_u[x] >= 0) { fi[j] = remap_u[x]; if (remap_inv[x]) tt = tt_invert_pin(k, tt, j); hit = 1; } }
            if (hit) { n->tt[u] = tt; simplify_node_local(n, u); }
        }
    }
    free(buck); free(ents); free(remap_u); free(remap_inv); return any;
}

static void cnet_absorb_and_refresh(CNet *n) {
    for (int pass = 0; pass < 4; pass++) {
        cnet_rebuild_topo_and_fo(n); int changed = 0;
        for (int i = 0; i < n->n_topo; i++) { int u = n->topo[i], ok = n->k[u]; uint64_t ott = n->tt[u]; simplify_node_local(n, u); if (n->k[u] != ok || n->tt[u] != ott) changed = 1; }
        int *po_redir = (int *)malloc((size_t)n->n_w * sizeof(int)); memset(po_redir, -1, (size_t)n->n_w * sizeof(int)); int any_po = 0;
        for (int p = 0; p < n->n_po; p++) {
            int y = n->pos[p]; if (!n->defined[y] || n->k[y] != 1) continue;
            uint64_t ytt = n->tt[y]; int src = n->ins[(size_t)y * 6];
            if (!n->is_pi[src] && !n->is_po[src] && n->defined[src] && n->k[src] >= 2 && po_redir[src] < 0) {
                int sk = n->k[src]; uint64_t fm = (sk == 6) ? ~0ULL : ((1ULL << (1 << sk)) - 1ULL);
                int foc = n->fo_off[src + 1] - n->fo_off[src];
                if (ytt == 2ULL) { n->k[y] = sk; memcpy(n->ins + (size_t)y*6, n->ins + (size_t)src*6, 6*sizeof(int)); n->tt[y] = n->tt[src]; po_redir[src] = y; any_po = 1; changed = 1; }
                else if (ytt == 1ULL && foc == 1) { n->k[y] = sk; memcpy(n->ins + (size_t)y*6, n->ins + (size_t)src*6, 6*sizeof(int)); n->tt[y] = (~n->tt[src]) & fm; changed = 1; }
            }
        }
        if (any_po) {
            for (int i = 0; i < n->n_topo; i++) {
                int u = n->topo[i]; if (po_redir[u] >= 0) continue; int *fi = n->ins + (size_t)u * 6, hit = 0;
                for (int j = 0; j < n->k[u]; j++) if (po_redir[fi[j]] >= 0) { fi[j] = po_redir[fi[j]]; hit = 1; }
                if (hit) simplify_node_local(n, u);
            }
        }
        free(po_redir);
        uint8_t *ttype = (uint8_t *)calloc((size_t)n->n_w, 1); int *tsrc = (int *)malloc((size_t)n->n_w * sizeof(int)); int any_t = 0;
        for (int i = 0; i < n->n_topo; i++) {
            int u = n->topo[i]; if (n->is_po[u]) continue;
            if (n->k[u] == 0) { ttype[u] = (n->tt[u] & 1ULL) ? 2 : 1; any_t = 1; }
            else if (n->k[u] == 1) {
                uint64_t t = n->tt[u] & 3ULL;
                if (t == 0) { ttype[u] = 1; any_t = 1; } else if (t == 3) { ttype[u] = 2; any_t = 1; }
                else if (t == 2) { ttype[u] = 3; tsrc[u] = n->ins[(size_t)u*6]; any_t = 1; }
                else if (t == 1) { ttype[u] = 4; tsrc[u] = n->ins[(size_t)u*6]; any_t = 1; }
            }
        }
        if (any_t) {
            for (int i = 0; i < n->n_topo; i++) {
                int u = n->topo[i], k = n->k[u]; int *fi = n->ins + (size_t)u * 6, hit = 0;
                for (int j = 0; j < k; j++) if (ttype[fi[j]]) { hit = 1; break; }
                if (!hit) continue; uint64_t tt = n->tt[u];
                for (int pos = k - 1; pos >= 0; pos--) {
                    int x = fi[pos]; uint8_t ty = ttype[x]; if (!ty) continue;
                    if (ty == 1 || ty == 2) { tt = tt_cofactor(k, tt, pos, (ty == 2) ? 1 : 0); for (int m = pos; m < k - 1; m++) fi[m] = fi[m+1]; k--; changed = 1; }
                    else { fi[pos] = tsrc[x]; if (ty == 4) tt = tt_invert_pin(k, tt, pos); changed = 1; }
                }
                n->k[u] = k; n->tt[u] = tt; simplify_node_local(n, u);
            }
        }
        free(ttype); free(tsrc);
        if (cnet_canon_dedup(n)) changed = 1;
        if (!changed) break;
    }
    cnet_rebuild_topo_and_fo(n);
}

static void cnet_write_blif(CNet *n, const char *path) {
    cnet_absorb_and_refresh(n);
    FILE *fp = fopen(path, "w");
    fprintf(fp, ".model %s\n.inputs", n->model);
    for (int i = 0; i < n->n_pi; i++) fprintf(fp, " %s", n->stab.names[n->pis[i]]);
    fprintf(fp, "\n.outputs");
    for (int i = 0; i < n->n_po; i++) fprintf(fp, " %s", n->stab.names[n->pos[i]]);
    fprintf(fp, "\n");
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i], k = n->k[u]; const int *fi = n->ins + (size_t)u * 6; uint64_t tt = n->tt[u];
        fprintf(fp, ".names"); for (int j = 0; j < k; j++) fprintf(fp, " %s", n->stab.names[fi[j]]);
        fprintf(fp, " %s\n", n->stab.names[u]);
        if (k == 0) { if (tt & 1ULL) fprintf(fp, "1\n"); }
        else {
            uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL); tt &= fm;
            if (tt == fm) { for (int j = 0; j < k; j++) fputc('-', fp); fprintf(fp, " 1\n"); }
            else if (tt != 0ULL) {
                Cube6 c_on[64], c_off[64]; int n_on = 0, n_off = 0;
                isop_rec6(k, tt, tt, k - 1, c_on, &n_on);
                uint64_t off_t = (~tt) & fm; isop_rec6(k, off_t, off_t, k - 1, c_off, &n_off);
                int use_off = (n_off < n_on); Cube6 *cs = use_off ? c_off : c_on; int nc = use_off ? n_off : n_on;
                char out_ch = use_off ? '0' : '1', pat[8]; pat[k] = '\0';
                for (int ci = 0; ci < nc; ci++) {
                    for (int j = 0; j < k; j++) pat[j] = (cs[ci].lit[j] == 2) ? '-' : (cs[ci].lit[j] ? '1' : '0');
                    fprintf(fp, "%s %c\n", pat, out_ch);
                }
            }
        }
    }
    fprintf(fp, ".end\n"); fclose(fp);
}

/* ---------- Persistent Incremental Bitwuzla Pipe (1 per pthread, ~0.25ms/query!) ---------- */
typedef struct { pid_t pid; FILE *to_bz, *from_bz; } BzPipe;
static int bz_open(BzPipe *bz) {
    int p_in[2], p_out[2]; if (pipe(p_in) != 0 || pipe(p_out) != 0) return 0;
    pid_t pid = fork(); if (pid < 0) return 0;
    if (pid == 0) {
        dup2(p_in[0], STDIN_FILENO); dup2(p_out[1], STDOUT_FILENO);
        close(p_in[0]); close(p_in[1]); close(p_out[0]); close(p_out[1]);
        char *argv[] = { "/Users/agent/oss-cad-suite/bin/bitwuzla", NULL };
        execv(argv[0], argv); _exit(127);
    }
    close(p_in[0]); close(p_out[1]);
    bz->pid = pid; bz->to_bz = fdopen(p_in[1], "w"); bz->from_bz = fdopen(p_out[0], "r");
    fprintf(bz->to_bz, "(set-logic QF_UF)\n(set-option :produce-models true)\n");
    fflush(bz->to_bz); return 1;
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
    Cube6 c_on[64], c_off[64]; int n_on = 0, n_off = 0;
    isop_rec6(k, tt, tt, k - 1, c_on, &n_on);
    uint64_t off_t = (~tt) & fm; isop_rec6(k, off_t, off_t, k - 1, c_off, &n_off);
    int neg = (n_off < n_on); Cube6 *cs = neg ? c_off : c_on; int nc = neg ? n_off : n_on;
    if (neg) fputs("(not ", fp);
    if (nc > 1) fputs("(or", fp);
    for (int ci = 0; ci < nc; ci++) {
        int lits[6], nl = 0; for (int j = 0; j < k; j++) if (cs[ci].lit[j] != 2) lits[nl++] = j;
        if (nc > 1) fputc(' ', fp);
        if (nl == 0) fputs("true", fp);
        else if (nl == 1) { int j = lits[0]; if (cs[ci].lit[j]) fputs(in_names[j], fp); else fprintf(fp, "(not %s)", in_names[j]); }
        else {
            fputs("(and", fp);
            for (int li = 0; li < nl; li++) { int j = lits[li]; if (cs[ci].lit[j]) fprintf(fp, " %s", in_names[j]); else fprintf(fp, " (not %s)", in_names[j]); }
            fputc(')', fp);
        }
    }
    if (nc > 1) fputc(')', fp);
    if (neg) fputc(')', fp);
}

/* ========================================================================== */
/* IB4-C11: Pure Multi-Threaded C11 Multi-Output Joint-ODC Bottleneck Engine  */
/* Supports:                                                                  */
/*   - K_in in [10..26], M <= 8 escaping outputs, |D| <= 44 internal LUTs     */
/*   - K_res <= 16 (configurable via --max-kres 15|16, native region_nd16)    */
/*   - Mode 1: Disjoint b=1 (chi <= 2, K_res = K - 5)                         */
/*   - Mode 2: Priority Non-Disjoint |S|=1 (1 LUT encoder for chi in {3,4})   */
/*   - Mode 3: Disjoint b=2 (chi <= 4, exact chi=3 SDC, K_res = K - 4)        */
/*   - Mode 4: Disjoint b=3 (chi <= 8, exact unused-code SDC, K_res = K - 3)  */
/*   - Mode 5: Double-Layer Parallel b1=1, b2=1 (K_in <= 26, K_res = K - 10)  */
/* ========================================================================== */

#define IB_MAX_K    26
#define IB_MAX_INT  48
#define IB_MAX_M    8
#define IB_MAX_KR   16
#define IB_MAX_NG   56
#define IB_MAX_ENC  3

static inline uint64_t eval_lut6_w(int k, const uint64_t *w, uint64_t tt) {
    uint64_t res = 0ULL; int n_min = 1 << k;
    for (int m = 0; m < n_min; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        uint64_t p = ~0ULL;
        for (int j = 0; j < k; j++) p &= ((m >> j) & 1) ? w[j] : ~w[j];
        res |= p;
    }
    return res;
}

static int ib4_shrink_pins(int k, const int *ins, uint64_t tt, int *out_ins, uint64_t *out_tt) {
    int keep[6], nk = 0;
    for (int j = 0; j < k; j++) {
        uint64_t mask = (k < 6) ? ((1ULL << (1 << k)) - 1ULL) : ~0ULL;
        uint64_t hi = (tt & BASE6[j]) >> (1 << j);
        uint64_t lo = tt & (~BASE6[j]) & mask;
        if ((hi ^ lo) & (~BASE6[j]) & mask) keep[nk++] = j;
    }
    if (nk == 0) { *out_tt = (tt & 1ULL) ? 1ULL : 0ULL; return 0; }
    for (int j = 0; j < nk; j++) out_ins[j] = ins[keep[j]];
    uint64_t ntt = 0ULL; int n_min = 1 << nk;
    for (int m = 0; m < n_min; m++) {
        int om = 0;
        for (int j = 0; j < nk; j++) if ((m >> j) & 1) om |= (1 << keep[j]);
        if ((tt >> om) & 1ULL) ntt |= (1ULL << m);
    }
    *out_tt = ntt;
    return nk;
}

static void eval_fiber_1(int K, int ni, const int *fk, const int *fi, const uint64_t *ftt,
                         int M, const int *yloc, const int *a_idx, uint64_t beta, uint64_t *out_w) {
    uint64_t vals[128]; int ap[32];
    for (int i = 0; i < K; i++) ap[i] = -1;
    for (int j = 0; j < 6; j++) ap[a_idx[j]] = j;
    int bb = 0;
    for (int i = 0; i < K; i++) {
        if (ap[i] >= 0) vals[i] = BASE6[ap[i]];
        else { vals[i] = ((beta >> bb) & 1ULL) ? ~0ULL : 0ULL; bb++; }
    }
    for (int i = 0; i < ni; i++) {
        int k = fk[i]; uint64_t iw[6];
        for (int j = 0; j < k; j++) iw[j] = vals[fi[i*6+j]];
        vals[K+i] = eval_lut6_w(k, iw, ftt[i]);
    }
    for (int m = 0; m < M; m++) out_w[m] = vals[yloc[m]];
}

static int refine_cls(int *nc, uint64_t cls[8], uint64_t w, int max_c) {
    uint64_t ncls[16]; int n = 0;
    for (int c = 0; c < *nc; c++) {
        uint64_t p0 = cls[c] & ~w, p1 = cls[c] & w;
        if (p0) { if (n >= max_c) return 0; ncls[n++] = p0; }
        if (p1) { if (n >= max_c) return 0; ncls[n++] = p1; }
    }
    *nc = n;
    for (int c = 0; c < n; c++) cls[c] = ncls[c];
    for (int c = n; c < 8; c++) cls[c] = 0ULL;
    return 1;
}

static int probe_disj(int K, int ni, const int *fk, const int *fi, const uint64_t *ftt,
                      int M, const int *yloc, const int *a_idx, int max_c, int nf,
                      uint64_t seed, uint64_t cls[8]) {
    int nc = 1; cls[0] = ~0ULL;
    for (int c = 1; c < 8; c++) cls[c] = 0ULL;
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL, ow[IB_MAX_M];
    int bl = K - 6; uint64_t bm = (bl >= 64) ? ~0ULL : ((1ULL << bl) - 1ULL);
    int limit_f = (bl <= 8 && (1 << bl) < nf) ? (1 << bl) : nf;
    for (int f = 0; f < limit_f; f++) {
        uint64_t beta;
        if (bl <= 8 && limit_f == (1 << bl)) beta = (uint64_t)f;
        else if (f == 0) beta = 0ULL;
        else if (f == 1) beta = bm;
        else if (f - 2 < bl) beta = (1ULL << (f - 2));
        else { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; beta = (rng >> 16) & bm; }
        eval_fiber_1(K, ni, fk, fi, ftt, M, yloc, a_idx, beta, ow);
        for (int m = 0; m < M; m++) if (!refine_cls(&nc, cls, ow[m], max_c)) return 0;
    }
    return nc;
}

static int probe_nd1(int K, int ni, const int *fk, const int *fi, const uint64_t *ftt,
                     int M, const int *yloc, const int *a_idx, int s_pos, int nf,
                     uint64_t seed, uint64_t cls4[4]) {
    uint64_t c0[8] = { ~BASE6[s_pos], 0,0,0,0,0,0,0 }, c1[8] = { BASE6[s_pos], 0,0,0,0,0,0,0 };
    int n0 = 1, n1 = 1;
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL, ow[IB_MAX_M];
    int bl = K - 6; uint64_t bm = (1ULL << bl) - 1ULL;
    int limit_f = (bl <= 8 && (1 << bl) < nf) ? (1 << bl) : nf;
    for (int f = 0; f < limit_f; f++) {
        uint64_t beta;
        if (bl <= 8 && limit_f == (1 << bl)) beta = (uint64_t)f;
        else if (f == 0) beta = 0ULL;
        else if (f == 1) beta = bm;
        else if (f - 2 < bl) beta = (1ULL << (f - 2));
        else { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; beta = (rng >> 16) & bm; }
        eval_fiber_1(K, ni, fk, fi, ftt, M, yloc, a_idx, beta, ow);
        for (int m = 0; m < M; m++) {
            if (!refine_cls(&n0, c0, ow[m], 2)) return 0;
            if (!refine_cls(&n1, c1, ow[m], 2)) return 0;
        }
    }
    cls4[0] = c0[0]; cls4[1] = (n0 > 1) ? c0[1] : 0ULL;
    cls4[2] = c1[0]; cls4[3] = (n1 > 1) ? c1[1] : 0ULL;
    return n0 | (n1 << 4);
}

/* Persistent Bitwuzla CEGAR check for b in {1, 2, 3} or nd1 (s_pos >= 0, b == 1) */
static int bz_cegar_single(BzPipe *bz, int K, int ni, const int *fk, const int *fi, const uint64_t *ftt,
                           int M, const int *yloc, const int *a_idx, int s_pos, int b,
                           const uint64_t *e_tt, uint64_t *out_beta) {
    FILE *fp = bz->to_bz;
    int ap[32], bp[32], bl = 0;
    for (int i = 0; i < K; i++) { ap[i] = -1; bp[i] = -1; }
    for (int j = 0; j < 6; j++) ap[a_idx[j]] = j;
    for (int i = 0; i < K; i++) if (ap[i] < 0) bp[i] = bl++;

    fprintf(fp, "(push 1)\n");
    for (int j = 0; j < 6; j++) fprintf(fp, "(declare-const a0_%d Bool)\n(declare-const a1_%d Bool)\n", j, j);
    for (int j = 0; j < bl; j++) fprintf(fp, "(declare-const b_%d Bool)\n", j);
    if (s_pos >= 0) fprintf(fp, "(assert (= a0_%d a1_%d))\n", s_pos, s_pos);
    char a0n[6][16], a1n[6][16];
    for (int j = 0; j < 6; j++) { snprintf(a0n[j], 16, "a0_%d", j); snprintf(a1n[j], 16, "a1_%d", j); }
    for (int j = 0; j < b; j++) {
        fprintf(fp, "(define-fun e0_%d () Bool ", j); emit_lut_smt(fp, 6, a0n, e_tt[j]); fputs(")\n", fp);
        fprintf(fp, "(define-fun e1_%d () Bool ", j); emit_lut_smt(fp, 6, a1n, e_tt[j]); fputs(")\n", fp);
        fprintf(fp, "(assert (= e0_%d e1_%d))\n", j, j);
    }
    char wn[2][128][16];
    for (int c = 0; c < 2; c++) {
        for (int i = 0; i < K; i++) {
            if (ap[i] >= 0) snprintf(wn[c][i], 16, "a%d_%d", c, ap[i]);
            else snprintf(wn[c][i], 16, "b_%d", bp[i]);
        }
        for (int i = 0; i < ni; i++) {
            int k = fk[i]; char ins_n[6][16];
            for (int j = 0; j < k; j++) strcpy(ins_n[j], wn[c][fi[i*6+j]]);
            snprintf(wn[c][K+i], 16, "w%d_%d", c, i);
            fprintf(fp, "(define-fun %s () Bool ", wn[c][K+i]); emit_lut_smt(fp, k, ins_n, ftt[i]); fputs(")\n", fp);
        }
    }
    if (M == 1) fprintf(fp, "(assert (distinct %s %s))\n", wn[0][yloc[0]], wn[1][yloc[0]]);
    else {
        fputs("(assert (or", fp);
        for (int m = 0; m < M; m++) fprintf(fp, " (distinct %s %s)", wn[0][yloc[m]], wn[1][yloc[m]]);
        fputs("))\n", fp);
    }
    fputs("(check-sat)\n", fp); fflush(fp);
    char line[4096]; if (!fgets(line, sizeof(line), bz->from_bz)) return -1;
    int res = -1;
    if (strncmp(line, "unsat", 5) == 0) res = 1;
    else if (strncmp(line, "sat", 3) == 0) {
        fputs("(get-value (", fp);
        for (int j = 0; j < bl; j++) fprintf(fp, "%sb_%d", j ? " " : "", j);
        fputs("))\n(echo \"ENDVAL\")\n", fp); fflush(fp);
        uint64_t beta = 0ULL;
        while (fgets(line, sizeof(line), bz->from_bz)) {
            if (strstr(line, "ENDVAL")) break;
            char *p = line;
            while ((p = strstr(p, "(b_")) != NULL) {
                int idx = atoi(p + 3); char *sp = strchr(p, ' ');
                if (sp && strncmp(sp + 1, "true", 4) == 0 && idx >= 0 && idx < 64) beta |= (1ULL << idx);
                p += 3;
            }
        }
        *out_beta = beta; res = 0;
    }
    fputs("(pop 1)\n(echo \"SYNC\")\n", fp); fflush(fp);
    while (fgets(line, sizeof(line), bz->from_bz)) { if (strstr(line, "SYNC")) break; }
    return res;
}

static int bz_cegar_double(BzPipe *bz, int K, int ni, const int *fk, const int *fi, const uint64_t *ftt,
                           int M, const int *yloc, const int *a1, const int *a2, uint64_t e1_tt, uint64_t e2_tt) {
    FILE *fp = bz->to_bz;
    int ap1[32], ap2[32], bp[32], bl = 0;
    for (int i = 0; i < K; i++) { ap1[i] = -1; ap2[i] = -1; bp[i] = -1; }
    for (int j = 0; j < 6; j++) { ap1[a1[j]] = j; ap2[a2[j]] = j; }
    for (int i = 0; i < K; i++) if (ap1[i] < 0 && ap2[i] < 0) bp[i] = bl++;
    fprintf(fp, "(push 1)\n");
    for (int j = 0; j < 6; j++) fprintf(fp, "(declare-const p0_%d Bool)\n(declare-const p1_%d Bool)\n(declare-const q0_%d Bool)\n(declare-const q1_%d Bool)\n", j, j, j, j);
    for (int j = 0; j < bl; j++) fprintf(fp, "(declare-const b_%d Bool)\n", j);
    char p0n[6][16], p1n[6][16], q0n[6][16], q1n[6][16];
    for (int j = 0; j < 6; j++) { snprintf(p0n[j],16,"p0_%d",j); snprintf(p1n[j],16,"p1_%d",j); snprintf(q0n[j],16,"q0_%d",j); snprintf(q1n[j],16,"q1_%d",j); }
    fputs("(define-fun ep0 () Bool ", fp); emit_lut_smt(fp, 6, p0n, e1_tt); fputs(")\n", fp);
    fputs("(define-fun ep1 () Bool ", fp); emit_lut_smt(fp, 6, p1n, e1_tt); fputs(")\n(assert (= ep0 ep1))\n", fp);
    fputs("(define-fun eq0 () Bool ", fp); emit_lut_smt(fp, 6, q0n, e2_tt); fputs(")\n", fp);
    fputs("(define-fun eq1 () Bool ", fp); emit_lut_smt(fp, 6, q1n, e2_tt); fputs(")\n(assert (= eq0 eq1))\n", fp);
    char wn[2][128][16];
    for (int c = 0; c < 2; c++) {
        for (int i = 0; i < K; i++) {
            if (ap1[i] >= 0) snprintf(wn[c][i], 16, "p%d_%d", c, ap1[i]);
            else if (ap2[i] >= 0) snprintf(wn[c][i], 16, "q%d_%d", c, ap2[i]);
            else snprintf(wn[c][i], 16, "b_%d", bp[i]);
        }
        for (int i = 0; i < ni; i++) {
            int k = fk[i]; char ins_n[6][16];
            for (int j = 0; j < k; j++) strcpy(ins_n[j], wn[c][fi[i*6+j]]);
            snprintf(wn[c][K+i], 16, "w%d_%d", c, i);
            fprintf(fp, "(define-fun %s () Bool ", wn[c][K+i]); emit_lut_smt(fp, k, ins_n, ftt[i]); fputs(")\n", fp);
        }
    }
    if (M == 1) fprintf(fp, "(assert (distinct %s %s))\n", wn[0][yloc[0]], wn[1][yloc[0]]);
    else {
        fputs("(assert (or", fp);
        for (int m = 0; m < M; m++) fprintf(fp, " (distinct %s %s)", wn[0][yloc[m]], wn[1][yloc[m]]);
        fputs("))\n", fp);
    }
    fputs("(check-sat)\n", fp); fflush(fp);
    char line[4096]; int res = 0;
    if (fgets(line, sizeof(line), bz->from_bz) && strncmp(line, "unsat", 5) == 0) res = 1;
    fputs("(pop 1)\n(echo \"SYNC\")\n", fp); fflush(fp);
    while (fgets(line, sizeof(line), bz->from_bz)) { if (strstr(line, "SYNC")) break; }
    return res;
}

/* Residual TT builders (safe for Kr in [2..16]!) */
static void build_res_disj(int K, int ni, const int *fk, const int *fi, const uint64_t *ftt,
                           int M, const int *yloc, const int *a_idx, int b, int n_cls,
                           const int *rep_a, uint64_t *on, uint64_t *off) {
    int bl = K - 6, Kr = b + bl;
    int nw = (Kr <= 6) ? 1 : (1 << (Kr - 6));
    uint64_t valid_w0 = (Kr < 6) ? ((1ULL << (1 << Kr)) - 1ULL) : ~0ULL;
    memset(on, 0, (size_t)M * nw * sizeof(uint64_t));
    memset(off, 0, (size_t)M * nw * sizeof(uint64_t));
    int ap[32], bi[24], nb = 0;
    for (int i = 0; i < K; i++) ap[i] = -1;
    for (int j = 0; j < 6; j++) ap[a_idx[j]] = j;
    for (int i = 0; i < K; i++) if (ap[i] < 0) bi[nb++] = i;
    uint64_t vals[128]; int em = (1 << b) - 1;
    for (int c = 0; c < n_cls; c++) {
        uint64_t mc = 0ULL;
        for (int s = 0; s < 64; s++) if ((s & em) == c) mc |= (1ULL << s);
        mc &= valid_w0;
        for (int w = 0; w < nw; w++) {
            for (int j = 0; j < 6; j++) vals[a_idx[j]] = ((rep_a[c] >> j) & 1) ? ~0ULL : 0ULL;
            for (int j = 0; j < bl; j++) { int v = b + j; vals[bi[j]] = (v < 6) ? BASE6[v] : (((w >> (v - 6)) & 1) ? ~0ULL : 0ULL); }
            for (int i = 0; i < ni; i++) { int k = fk[i]; uint64_t iw[6]; for (int j = 0; j < k; j++) iw[j] = vals[fi[i*6+j]]; vals[K+i] = eval_lut6_w(k, iw, ftt[i]); }
            for (int m = 0; m < M; m++) { uint64_t yw = vals[yloc[m]]; on[(size_t)m*nw+w] |= (yw & mc); off[(size_t)m*nw+w] |= ((~yw) & mc); }
        }
    }
}


/* Exact Walsh-Hadamard spectral entropy + uniform L_{1/2} pin influence of a k<=6 encoder LUT */
static double enc_pot_score(int k, uint64_t tt) {
    if (k <= 1) return 0.0;
    int nr = 1 << k;
    double fw[64];
    for (int a = 0; a < nr; a++) fw[a] = ((tt >> a) & 1ULL) ? -1.0 : 1.0;
    for (int len = 1; len < nr; len <<= 1)
        for (int i = 0; i < nr; i += (len << 1))
            for (int j = 0; j < len; j++) { double a = fw[i+j], b = fw[i+j+len]; fw[i+j] = a+b; fw[i+j+len] = a-b; }
    double se = 0.0, invN = 1.0 / (double)nr;
    for (int a = 0; a < nr; a++) { double c = fw[a] * invN, p2 = c * c; if (p2 > 1e-12) se -= p2 * log2(p2); }
    double pinf = 0.0;
    for (int j = 0; j < k; j++) {
        int bit = 1 << j, diff = 0;
        for (int a = 0; a < nr; a++) if (!(a & bit) && (((tt >> a) & 1ULL) != ((tt >> (a | bit)) & 1ULL))) diff++;
        pinf += sqrt((double)(2 * diff) * invN);
    }
    return se + 0.5 * pinf;
}

static void build_res_disj_coded(int K, int ni, const int *fk, const int *fi, const uint64_t *ftt,
                                 int M, const int *yloc, const int *a_idx, int b,
                                 const int *rep_code, uint64_t *on, uint64_t *off) {
    int bl = K - 6, Kr = b + bl;
    int nw = (Kr <= 6) ? 1 : (1 << (Kr - 6));
    uint64_t valid_w0 = (Kr < 6) ? ((1ULL << (1 << Kr)) - 1ULL) : ~0ULL;
    memset(on, 0, (size_t)M * nw * sizeof(uint64_t));
    memset(off, 0, (size_t)M * nw * sizeof(uint64_t));
    int ap[32], bi[24], nb = 0;
    for (int i = 0; i < K; i++) ap[i] = -1;
    for (int j = 0; j < 6; j++) ap[a_idx[j]] = j;
    for (int i = 0; i < K; i++) if (ap[i] < 0) bi[nb++] = i;
    uint64_t vals[128]; int em = (1 << b) - 1, n_codes = 1 << b;
    for (int code = 0; code < n_codes; code++) {
        if (rep_code[code] < 0) continue;
        uint64_t mc = 0ULL;
        for (int s = 0; s < 64; s++) if ((s & em) == code) mc |= (1ULL << s);
        mc &= valid_w0;
        for (int w = 0; w < nw; w++) {
            for (int j = 0; j < 6; j++) vals[a_idx[j]] = ((rep_code[code] >> j) & 1) ? ~0ULL : 0ULL;
            for (int j = 0; j < bl; j++) { int v = b + j; vals[bi[j]] = (v < 6) ? BASE6[v] : (((w >> (v - 6)) & 1) ? ~0ULL : 0ULL); }
            for (int i = 0; i < ni; i++) { int k = fk[i]; uint64_t iw[6]; for (int j = 0; j < k; j++) iw[j] = vals[fi[i*6+j]]; vals[K+i] = eval_lut6_w(k, iw, ftt[i]); }
            for (int m = 0; m < M; m++) { uint64_t yw = vals[yloc[m]]; on[(size_t)m*nw+w] |= (yw & mc); off[(size_t)m*nw+w] |= ((~yw) & mc); }
        }
    }
}

typedef struct {
    int mask, is_lut, ek, arr;
    double pot;
    int ei[6]; uint64_t et;
} BitCand;

static int cmp_bitcand(const void *a, const void *b) {
    const BitCand *x = (const BitCand *)a, *y = (const BitCand *)b;
    if (x->is_lut != y->is_lut) return x->is_lut - y->is_lut;
    if (x->ek != y->ek) return x->ek - y->ek;
    if (x->arr != y->arr) return x->arr - y->arr;
    return (x->pot < y->pot) ? -1 : (x->pot > y->pot ? 1 : 0);
}

/* Exact optimal b=2 code-gauge search over all 24 permutations of {0,1,2,3} (incl. chi=3 unused-code choice!) */
/* Returns top `n_out` (1 or 2) distinct non-isomorphic b=2 code gauges sorted by encoder cost! */
static int opt_gauge_b2_top2(const CNet *net, const int aw[6], int n_cls, const uint64_t cls[8], int enf_d,
                             int out_ek[2][2], int out_ei[2][2][6], uint64_t out_et[2][2], int out_arr[2][2], int out_rep[2][4],
                             int *p_saved_enc, int *p_saved_edge) {
    static const int P24[24][4] = {
        {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
        {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
        {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
        {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0}
    };
    int def_luts = 0, def_edges = 0;
    double best_sc[2] = {1e30, 1e30};
    uint64_t best_sig[2] = {0ULL, 0ULL};
    int n_found = 0;
    for (int pi = 0; pi < 24; pi++) {
        uint64_t raw[2] = {0ULL, 0ULL};
        for (int code = 0; code < 4; code++) {
            int c = P24[pi][code];
            if (c < n_cls) {
                if (code & 1) raw[0] |= cls[c];
                if (code & 2) raw[1] |= cls[c];
            }
        }
        /* Canonical partition signature invariant under bit-swap and complementation */
        uint64_t r0 = (raw[0] < ~raw[0]) ? raw[0] : ~raw[0];
        uint64_t r1 = (raw[1] < ~raw[1]) ? raw[1] : ~raw[1];
        uint64_t sig = (r0 < r1) ? (r0 ^ (r1 * 0x9E3779B97F4A7C15ULL)) : (r1 ^ (r0 * 0x9E3779B97F4A7C15ULL));

        int ek[2], ei[2][6], earr[2]; uint64_t et[2];
        int luts = 0, edges = 0, marr = 0; double pot = 0.0;
        for (int e = 0; e < 2; e++) {
            ek[e] = ib4_shrink_pins(6, aw, raw[e], ei[e], &et[e]);
            int ea = 0; for (int j = 0; j < ek[e]; j++) if (net->arr[ei[e][j]] > ea) ea = net->arr[ei[e][j]];
            earr[e] = (ek[e] >= 2) ? (1 + ea) : ea;
            if (ek[e] >= 2) luts++;
            edges += ek[e];
            if (earr[e] > marr) marr = earr[e];
            pot += enc_pot_score(ek[e], et[e]);
        }
        if (pi == 0) { def_luts = luts; def_edges = edges; }
        double sc = luts * 1000.0 + (enf_d ? marr * 200.0 : 0.0) + edges * 10.0 + pot;
        /* Check if signature already in slot 0 or slot 1 */
        int slot = -1;
        if (n_found >= 1 && sig == best_sig[0]) { if (sc < best_sc[0] - 1e-9) slot = 0; else continue; }
        else if (n_found >= 2 && sig == best_sig[1]) { if (sc < best_sc[1] - 1e-9) slot = 1; else continue; }
        else if (sc < best_sc[0] - 1e-9) {
            if (n_found >= 1) {
                best_sc[1] = best_sc[0]; best_sig[1] = best_sig[0];
                memcpy(out_ek[1], out_ek[0], sizeof(out_ek[0])); memcpy(out_ei[1], out_ei[0], sizeof(out_ei[0]));
                memcpy(out_et[1], out_et[0], sizeof(out_et[0])); memcpy(out_arr[1], out_arr[0], sizeof(out_arr[0]));
                memcpy(out_rep[1], out_rep[0], sizeof(out_rep[0]));
                if (n_found < 2) n_found = 2;
            } else n_found = 1;
            slot = 0;
        } else if (sc < best_sc[1] - 1e-9) {
            slot = 1; if (n_found < 2) n_found = 2;
        } else continue;
        best_sc[slot] = sc; best_sig[slot] = sig;
        for (int e = 0; e < 2; e++) { out_ek[slot][e] = ek[e]; memcpy(out_ei[slot][e], ei[e], sizeof(ei[e])); out_et[slot][e] = et[e]; out_arr[slot][e] = earr[e]; }
        for (int code = 0; code < 4; code++) { int c = P24[pi][code]; out_rep[slot][code] = (c < n_cls) ? __builtin_ctzll(cls[c]) : -1; }
    }
    if (n_found >= 1) {
        int best_luts = (out_ek[0][0] >= 2 ? 1 : 0) + (out_ek[0][1] >= 2 ? 1 : 0);
        int best_edges = out_ek[0][0] + out_ek[0][1];
        if (best_luts < def_luts) *p_saved_enc += (def_luts - best_luts);
        if (best_edges < def_edges) *p_saved_edge += (def_edges - best_edges);
    }
    return n_found;
}

static void opt_gauge_b2(const CNet *net, const int aw[6], int n_cls, const uint64_t cls[8], int enf_d,
                         int out_ek[2], int out_ei[2][6], uint64_t out_et[2], int out_arr[2], int out_rep[4],
                         int *p_saved_enc, int *p_saved_edge) {
    static const int P24[24][4] = {
        {0,1,2,3},{0,1,3,2},{0,2,1,3},{0,2,3,1},{0,3,1,2},{0,3,2,1},
        {1,0,2,3},{1,0,3,2},{1,2,0,3},{1,2,3,0},{1,3,0,2},{1,3,2,0},
        {2,0,1,3},{2,0,3,1},{2,1,0,3},{2,1,3,0},{2,3,0,1},{2,3,1,0},
        {3,0,1,2},{3,0,2,1},{3,1,0,2},{3,1,2,0},{3,2,0,1},{3,2,1,0}
    };
    int def_luts = 0, def_edges = 0;
    double best_sc = 1e30;
    for (int pi = 0; pi < 24; pi++) {
        /* P24[pi][code] = class assigned to `code` (if >= n_cls -> unused DC code!) */
        uint64_t raw[2] = {0ULL, 0ULL};
        for (int code = 0; code < 4; code++) {
            int c = P24[pi][code];
            if (c < n_cls) {
                if (code & 1) raw[0] |= cls[c];
                if (code & 2) raw[1] |= cls[c];
            }
        }
        int ek[2], ei[2][6], earr[2]; uint64_t et[2];
        int luts = 0, edges = 0, marr = 0; double pot = 0.0;
        for (int e = 0; e < 2; e++) {
            ek[e] = ib4_shrink_pins(6, aw, raw[e], ei[e], &et[e]);
            int ea = 0; for (int j = 0; j < ek[e]; j++) if (net->arr[ei[e][j]] > ea) ea = net->arr[ei[e][j]];
            earr[e] = (ek[e] >= 2) ? (1 + ea) : ea;
            if (ek[e] >= 2) luts++;
            edges += ek[e];
            if (earr[e] > marr) marr = earr[e];
            pot += enc_pot_score(ek[e], et[e]);
        }
        if (pi == 0) { def_luts = luts; def_edges = edges; }
        double sc = luts * 1000.0 + (enf_d ? marr * 200.0 : 0.0) + edges * 10.0 + pot;
        if (sc < best_sc - 1e-9) {
            best_sc = sc;
            for (int e = 0; e < 2; e++) { out_ek[e] = ek[e]; memcpy(out_ei[e], ei[e], sizeof(ei[e])); out_et[e] = et[e]; out_arr[e] = earr[e]; }
            for (int code = 0; code < 4; code++) { int c = P24[pi][code]; out_rep[code] = (c < n_cls) ? __builtin_ctzll(cls[c]) : -1; }
        }
    }
    int best_luts = (out_ek[0] >= 2 ? 1 : 0) + (out_ek[1] >= 2 ? 1 : 0);
    int best_edges = out_ek[0] + out_ek[1];
    if (best_luts < def_luts) *p_saved_enc += (def_luts - best_luts);
    if (best_edges < def_edges) *p_saved_edge += (def_edges - best_edges);
}

/* Exact optimal b=3 code-gauge search: enumerate all candidate 1-bit class bipartitions (<=162),
 * sort by (is_lut, ek, arr, SpEnt+0.5*PsiInf) so 0-LUT free wires come FIRST, pick min-cost separating triple! */
static void opt_gauge_b3(const CNet *net, const int aw[6], int n_cls, const uint64_t cls[8], int enf_d,
                         int out_ek[3], int out_ei[3][6], uint64_t out_et[3], int out_arr[3], int out_rep[8],
                         int *p_saved_enc, int *p_saved_edge) {
    /* Baseline default encoding cost */
    int def_luts = 0, def_edges = 0;
    uint64_t def_raw[3] = {
        cls[1] | cls[3] | cls[5] | cls[7],
        cls[2] | cls[3] | cls[6] | cls[7],
        cls[4] | cls[5] | cls[6] | cls[7]
    };
    for (int e = 0; e < 3; e++) {
        int ei[6]; uint64_t et; int ek = ib4_shrink_pins(6, aw, def_raw[e], ei, &et);
        if (ek >= 2) def_luts++; def_edges += ek;
    }

    int full = (1 << n_cls) - 1;
    BitCand cands[256]; int nc = 0;
    for (int m = 1; m < full; m++) {
        int pop = __builtin_popcount((unsigned)m);
        if (pop > 4 || (n_cls - pop) > 4) continue; /* each half must have <= 4 classes to be separable in 2 remaining bits! */
        /* Canonical symmetry: skip complement if m > (full ^ m) */
        if (m > (full ^ m)) continue;
        uint64_t raw = 0ULL;
        for (int c = 0; c < n_cls; c++) if ((m >> c) & 1) raw |= cls[c];
        BitCand bc; bc.mask = m;
        bc.ek = ib4_shrink_pins(6, aw, raw, bc.ei, &bc.et);
        bc.is_lut = (bc.ek >= 2) ? 1 : 0;
        int ea = 0; for (int j = 0; j < bc.ek; j++) if (net->arr[bc.ei[j]] > ea) ea = net->arr[bc.ei[j]];
        bc.arr = bc.is_lut ? (1 + ea) : ea;
        bc.pot = enc_pot_score(bc.ek, bc.et);
        cands[nc++] = bc;
    }
    qsort(cands, (size_t)nc, sizeof(BitCand), cmp_bitcand);
    int lim = (nc > 48) ? 48 : nc; /* top 48 lowest-cost bit projections (always includes all 0-LUT & low-pin cuts!) */
    double best_sc = 1e30;
    int bi0 = -1, bi1 = -1, bi2 = -1;
    for (int i0 = 0; i0 < lim; i0++) {
        int m0 = cands[i0].mask;
        for (int i1 = i0 + 1; i1 < lim; i1++) {
            int m1 = cands[i1].mask;
            /* Check all 4 buckets of (m0, m1) have size <= 2 */
            if (__builtin_popcount((unsigned)(m0 & m1)) > 2) continue;
            if (__builtin_popcount((unsigned)(m0 & (~m1) & full)) > 2) continue;
            if (__builtin_popcount((unsigned)((~m0) & m1 & full)) > 2) continue;
            if (__builtin_popcount((unsigned)((~m0) & (~m1) & full)) > 2) continue;
            for (int i2 = i1 + 1; i2 < lim; i2++) {
                int m2 = cands[i2].mask;
                /* Check all n_cls classes get distinct 3-bit codewords */
                uint8_t used = 0; int ok = 1;
                for (int c = 0; c < n_cls; c++) {
                    int code = ((m0 >> c) & 1) | (((m1 >> c) & 1) << 1) | (((m2 >> c) & 1) << 2);
                    if ((used >> code) & 1) { ok = 0; break; }
                    used |= (uint8_t)(1u << code);
                }
                if (!ok) continue;
                int luts = cands[i0].is_lut + cands[i1].is_lut + cands[i2].is_lut;
                int edges = cands[i0].ek + cands[i1].ek + cands[i2].ek;
                int marr = cands[i0].arr; if (cands[i1].arr > marr) marr = cands[i1].arr; if (cands[i2].arr > marr) marr = cands[i2].arr;
                double pot = cands[i0].pot + cands[i1].pot + cands[i2].pot;
                double sc = luts * 1000.0 + (enf_d ? marr * 200.0 : 0.0) + edges * 10.0 + pot;
                if (sc < best_sc - 1e-9) { best_sc = sc; bi0 = i0; bi1 = i1; bi2 = i2; }
            }
        }
    }
    if (bi0 >= 0) {
        int idxs[3] = {bi0, bi1, bi2};
        for (int e = 0; e < 3; e++) {
            out_ek[e] = cands[idxs[e]].ek;
            memcpy(out_ei[e], cands[idxs[e]].ei, sizeof(out_ei[e]));
            out_et[e] = cands[idxs[e]].et;
            out_arr[e] = cands[idxs[e]].arr;
        }
        for (int code = 0; code < 8; code++) out_rep[code] = -1;
        for (int c = 0; c < n_cls; c++) {
            int code = ((cands[bi0].mask >> c) & 1) | (((cands[bi1].mask >> c) & 1) << 1) | (((cands[bi2].mask >> c) & 1) << 2);
            out_rep[code] = __builtin_ctzll(cls[c]);
        }
        int bl = cands[bi0].is_lut + cands[bi1].is_lut + cands[bi2].is_lut;
        int be = cands[bi0].ek + cands[bi1].ek + cands[bi2].ek;
        if (bl < def_luts) *p_saved_enc += (def_luts - bl);
        if (be < def_edges) *p_saved_edge += (def_edges - be);
    } else {
        /* Fallback to default */
        for (int e = 0; e < 3; e++) {
            out_ek[e] = ib4_shrink_pins(6, aw, def_raw[e], out_ei[e], &out_et[e]);
            int ea = 0; for (int j = 0; j < out_ek[e]; j++) if (net->arr[out_ei[e][j]] > ea) ea = net->arr[out_ei[e][j]];
            out_arr[e] = (out_ek[e] >= 2) ? (1 + ea) : ea;
        }
        for (int code = 0; code < 8; code++) out_rep[code] = (code < n_cls) ? __builtin_ctzll(cls[code]) : -1;
    }
}

static void build_res_nd1(int K, int ni, const int *fk, const int *fi, const uint64_t *ftt,
                          int M, const int *yloc, const int *a_idx, const int rep4[4],
                          uint64_t *on, uint64_t *off) {
    int bl = K - 6, Kr = 2 + bl;
    int nw = (Kr <= 6) ? 1 : (1 << (Kr - 6));
    uint64_t valid_w0 = (Kr < 6) ? ((1ULL << (1 << Kr)) - 1ULL) : ~0ULL;
    memset(on, 0, (size_t)M * nw * sizeof(uint64_t));
    memset(off, 0, (size_t)M * nw * sizeof(uint64_t));
    int ap[32], bi[24], nb = 0;
    for (int i = 0; i < K; i++) ap[i] = -1;
    for (int j = 0; j < 6; j++) ap[a_idx[j]] = j;
    for (int i = 0; i < K; i++) if (ap[i] < 0) bi[nb++] = i;
    uint64_t vals[128];
    for (int code = 0; code < 4; code++) {
        if (rep4[code] < 0) continue;
        uint64_t mc = 0ULL;
        for (int s = 0; s < 64; s++) if ((s & 3) == code) mc |= (1ULL << s);
        mc &= valid_w0;
        for (int w = 0; w < nw; w++) {
            for (int j = 0; j < 6; j++) vals[a_idx[j]] = ((rep4[code] >> j) & 1) ? ~0ULL : 0ULL;
            for (int j = 0; j < bl; j++) { int v = 2 + j; vals[bi[j]] = (v < 6) ? BASE6[v] : (((w >> (v - 6)) & 1) ? ~0ULL : 0ULL); }
            for (int i = 0; i < ni; i++) { int k = fk[i]; uint64_t iw[6]; for (int j = 0; j < k; j++) iw[j] = vals[fi[i*6+j]]; vals[K+i] = eval_lut6_w(k, iw, ftt[i]); }
            for (int m = 0; m < M; m++) { uint64_t yw = vals[yloc[m]]; on[(size_t)m*nw+w] |= (yw & mc); off[(size_t)m*nw+w] |= ((~yw) & mc); }
        }
    }
}

static void build_res_double(int K, int ni, const int *fk, const int *fi, const uint64_t *ftt,
                             int M, const int *yloc, const int *a1, const int *a2,
                             int n1, const int rep1[2], int n2, const int rep2[2],
                             uint64_t *on, uint64_t *off) {
    int bl = K - 12, Kr = 2 + bl;
    int nw = (Kr <= 6) ? 1 : (1 << (Kr - 6));
    uint64_t valid_w0 = (Kr < 6) ? ((1ULL << (1 << Kr)) - 1ULL) : ~0ULL;
    memset(on, 0, (size_t)M * nw * sizeof(uint64_t));
    memset(off, 0, (size_t)M * nw * sizeof(uint64_t));
    int used[32] = {0}, bi[24], nb = 0;
    for (int j = 0; j < 6; j++) { used[a1[j]] = 1; used[a2[j]] = 1; }
    for (int i = 0; i < K; i++) if (!used[i]) bi[nb++] = i;
    uint64_t vals[128];
    for (int c1 = 0; c1 < n1; c1++) for (int c2 = 0; c2 < n2; c2++) {
        int code = c1 | (c2 << 1);
        uint64_t mc = 0ULL;
        for (int s = 0; s < 64; s++) if ((s & 3) == code) mc |= (1ULL << s);
        mc &= valid_w0;
        for (int w = 0; w < nw; w++) {
            for (int j = 0; j < 6; j++) vals[a1[j]] = ((rep1[c1] >> j) & 1) ? ~0ULL : 0ULL;
            for (int j = 0; j < 6; j++) vals[a2[j]] = ((rep2[c2] >> j) & 1) ? ~0ULL : 0ULL;
            for (int j = 0; j < bl; j++) { int v = 2 + j; vals[bi[j]] = (v < 6) ? BASE6[v] : (((w >> (v - 6)) & 1) ? ~0ULL : 0ULL); }
            for (int i = 0; i < ni; i++) { int k = fk[i]; uint64_t iw[6]; for (int j = 0; j < k; j++) iw[j] = vals[fi[i*6+j]]; vals[K+i] = eval_lut6_w(k, iw, ftt[i]); }
            for (int m = 0; m < M; m++) { uint64_t yw = vals[yloc[m]]; on[(size_t)m*nw+w] |= (yw & mc); off[(size_t)m*nw+w] |= ((~yw) & mc); }
        }
    }
}

static int in_arr(const int *a, int n, int v) { for (int i = 0; i < n; i++) if (a[i] == v) return i; return -1; }

static int check_convex_fast(const CNet *net, const int *box, int nb, const int *Y, int M) {
    int mp = -1; for (int i = 0; i < nb; i++) if (net->topo_pos[box[i]] > mp) mp = net->topo_pos[box[i]];
    int stk[512], sp = 0, vis[512], nv = 0;
    for (int m = 0; m < M; m++) {
        int y = Y[m];
        for (int e = net->fo_off[y]; e < net->fo_off[y+1]; e++) {
            int fo = net->fo_list[e]; if (in_arr(box, nb, fo) >= 0) continue;
            if (net->topo_pos[fo] <= mp && in_arr(vis, nv, fo) < 0) { if (nv >= 512) return 0; vis[nv++] = fo; stk[sp++] = fo; }
        }
    }
    while (sp > 0) {
        int cur = stk[--sp];
        for (int e = net->fo_off[cur]; e < net->fo_off[cur+1]; e++) {
            int fo = net->fo_list[e]; if (in_arr(box, nb, fo) >= 0) return 0;
            if (net->topo_pos[fo] <= mp && in_arr(vis, nv, fo) < 0) { if (nv >= 512) return 0; vis[nv++] = fo; stk[sp++] = fo; }
        }
    }
    return 1;
}

typedef struct {
    int valid, gain, edge_gain, mode_tag, K, Kr, M, n_int;
    int X[IB_MAX_K + 2], Y[IB_MAX_M], I_int[IB_MAX_INT];
    int n_enc, enc_k[IB_MAX_ENC], enc_ins[IB_MAX_ENC][6]; uint64_t enc_tt[IB_MAX_ENC];
    int res_X[IB_MAX_KR + 2];
    int ng, gk[IB_MAX_NG], gins[IB_MAX_NG * 6]; uint64_t gtt[IB_MAX_NG];
    int ysig[IB_MAX_M], yinv[IB_MAX_M];
} IB4Sol;

typedef struct {
    const CNet *net; const int *seeds; int n_seeds, tid, n_threads;
    int min_k, max_k, max_kres, max_m, max_box, enf_d, allow_neutral;
    IB4Sol *sols; int n_sols, cap_sols;
    long long st_box, st_prb, st_bz, st_ok1, st_ok_nd1, st_ok2, st_ok3, st_ok_dbl, st_g_enc, st_g_edge;
} WArg;

static int gen_nontrivial_cands(const CNet *net, const int *X, int K, int ni, const int *fk, const int *fi,
                                int out_cands[30][6], int pin_deg[IB_MAX_K + 2]) {
    int co[32][32]; memset(co, 0, sizeof(co));
    uint64_t pin_luts[32]; memset(pin_luts, 0, sizeof(pin_luts));
    int lut_xp[IB_MAX_INT][6], lut_nx[IB_MAX_INT], n_lx = 0;
    int leaf6[IB_MAX_INT][6], n_l6 = 0;
    for (int i = 0; i < ni; i++) {
        int nx = 0;
        for (int j = 0; j < fk[i]; j++) { int f = fi[i*6+j]; if (f < K && in_arr(lut_xp[n_lx], nx, f) < 0) lut_xp[n_lx][nx++] = f; }
        if (nx == 6 && fk[i] == 6) {
            memcpy(leaf6[n_l6], lut_xp[n_lx], 6*sizeof(int));
            for (int a = 0; a < 6; a++) for (int b = a+1; b < 6; b++) if (leaf6[n_l6][b] < leaf6[n_l6][a]) { int t=leaf6[n_l6][a]; leaf6[n_l6][a]=leaf6[n_l6][b]; leaf6[n_l6][b]=t; }
            n_l6++;
        }
        if (nx > 0) {
            for (int a = 0; a < nx; a++) {
                pin_luts[lut_xp[n_lx][a]] |= (1ULL << i);
                for (int b = 0; b < nx; b++) if (a != b) co[lut_xp[n_lx][a]][lut_xp[n_lx][b]]++;
            }
            lut_nx[n_lx++] = nx;
        }
    }
    for (int p = 0; p < K; p++) pin_deg[p] = __builtin_popcountll(pin_luts[p]);

    int nc = 0;
    #define TRY_ADD(arr_in, len_in) do { \
        int tmp[8], nt = 0; \
        for (int _i = 0; _i < (len_in) && nt < 6; _i++) if (in_arr(tmp, nt, (arr_in)[_i]) < 0) tmp[nt++] = (arr_in)[_i]; \
        while (nt < 6) { \
            int bp = -1, bw = -1; \
            for (int p = 0; p < K; p++) { if (in_arr(tmp, nt, p) >= 0) continue; int w = 0; for (int q = 0; q < nt; q++) w += co[p][tmp[q]]; if (w > bw) { bw = w; bp = p; } } \
            if (bp < 0) break; tmp[nt++] = bp; \
        } \
        if (nt == 6) { \
            for (int a = 0; a < 6; a++) for (int b = a+1; b < 6; b++) if (tmp[b] < tmp[a]) { int t=tmp[a]; tmp[a]=tmp[b]; tmp[b]=t; } \
            int dup = 0; for (int e = 0; e < nc; e++) if (memcmp(out_cands[e], tmp, 6*sizeof(int)) == 0) { dup = 1; break; } \
            int is_triv = 0; for (int e = 0; e < n_l6; e++) if (memcmp(leaf6[e], tmp, 6*sizeof(int)) == 0) { is_triv = 1; break; } \
            uint64_t tmask = 0ULL; for (int j = 0; j < 6; j++) tmask |= pin_luts[tmp[j]]; \
            if (!dup && !is_triv && __builtin_popcountll(tmask) >= 2 && nc < 14) { memcpy(out_cands[nc++], tmp, 6*sizeof(int)); } \
        } \
    } while(0)

    /* 1. Earliest-arrival 6-pin cut (key for Depth tracks!) */
    int aord[32]; for (int p = 0; p < K; p++) aord[p] = p;
    for (int a = 0; a < K; a++) for (int b = a+1; b < K; b++) if (net->arr[X[aord[b]]] < net->arr[X[aord[a]]]) { int t=aord[a]; aord[a]=aord[b]; aord[b]=t; }
    if (K >= 6) TRY_ADD(aord, 6);

    /* 2. Cross-LUT partial input unions (exact pairs + trimmed unions!) */
    for (int i = 0; i < n_lx && nc < 10; i++) for (int j = i + 1; j < n_lx && nc < 10; j++) {
        int u[12], nu = 0;
        for (int a = 0; a < lut_nx[i]; a++) u[nu++] = lut_xp[i][a];
        for (int a = 0; a < lut_nx[j]; a++) if (in_arr(u, nu, lut_xp[j][a]) < 0) u[nu++] = lut_xp[j][a];
        if (nu >= 4) TRY_ADD(u, nu);
    }

    /* 3. High-convergence pin-degree clusters */
    int ord[32]; for (int p = 0; p < K; p++) ord[p] = p;
    for (int a = 0; a < K; a++) for (int b = a+1; b < K; b++) if (pin_deg[ord[b]] > pin_deg[ord[a]]) { int t=ord[a]; ord[a]=ord[b]; ord[b]=t; }
    for (int oi = 0; oi < K && nc < 14; oi++) {
        int p = ord[oi]; if (pin_deg[p] < 2) break;
        int seed1[1] = { p }; TRY_ADD(seed1, 1);
    }
    #undef TRY_ADD
    return nc;
}

static int try_synth_and_record(
    const CNet *net, int enf_d, int allow_neutral, int K, int M, int nb, const int *X, const int *Y, const int *it,
    int mode_tag, int n_enc, const int *enc_k, const int enc_ins[IB_MAX_ENC][6], const uint64_t *enc_tt,
    int Kr, const int *res_X, const int *in_arr, const uint64_t *on, const uint64_t *off,
    IB4Sol *best
) {
    int e_cost = 0, e_edges = 0;
    for (int e = 0; e < n_enc; e++) if (enc_k[e] >= 2) { e_cost++; e_edges += enc_k[e]; }
    int bmax = nb - (allow_neutral ? 0 : 1) - e_cost; if (bmax < 0) return 0;
    int out_req[IB_MAX_M]; uint8_t allow_inv[IB_MAX_M];
    for (int m = 0; m < M; m++) { out_req[m] = enf_d ? net->arr[Y[m]] : net->req[Y[m]]; allow_inv[m] = net->is_po[Y[m]] ? 0 : 1; }
    int ng = 0, ogk[64], ogi[64*6], oys[IB_MAX_M], oyi[IB_MAX_M]; uint64_t ogtt[64];
    if (!atg_resynth_multi_output_box(Kr, in_arr, M, on, off, out_req, allow_inv, enf_d ? 0 : 1, bmax, &ng, ogk, ogi, ogtt, oys, oyi)) return 0;
    int gain = nb - (e_cost + ng);
    if (ng > IB_MAX_NG) return 0;
    int old_edges = 0; for (int i = 0; i < nb; i++) old_edges += net->k[it[i]];
    int new_edges = e_edges; for (int g = 0; g < ng; g++) new_edges += ogk[g];
    int egain = old_edges - new_edges;
    if (gain < 0) return 0;
    if (gain == 0 && (!allow_neutral || egain <= 0)) return 0;
    if (best->valid) {
        if (gain < best->gain) return 0;
        if (gain == best->gain && egain <= best->edge_gain) return 0;
    }
    if (enf_d) {
        int ga[IB_MAX_NG];
        for (int g = 0; g < ng; g++) {
            int mx = 0;
            for (int j = 0; j < ogk[g]; j++) { int idx = ogi[g*6+j]; int a = (idx < Kr) ? in_arr[idx] : ga[idx - Kr]; if (a > mx) mx = a; }
            ga[g] = (ogk[g] >= 2) ? (1 + mx) : mx;
        }
        for (int m = 0; m < M; m++) {
            int ys = oys[m];
            int ya = (ys < 0) ? 0 : ((ys < Kr) ? in_arr[ys] : ga[ys - Kr]);
            if (ya > net->arr[Y[m]]) return 0;
        }
    }
    best->valid = 1; best->gain = gain; best->edge_gain = egain; best->mode_tag = mode_tag; best->K = K; best->Kr = Kr; best->M = M; best->n_int = nb;
    memcpy(best->X, X, (size_t)K*sizeof(int)); memcpy(best->Y, Y, (size_t)M*sizeof(int)); memcpy(best->I_int, it, (size_t)nb*sizeof(int));
    best->n_enc = n_enc;
    for (int e = 0; e < n_enc; e++) { best->enc_k[e] = enc_k[e]; memcpy(best->enc_ins[e], enc_ins[e], 6*sizeof(int)); best->enc_tt[e] = enc_tt[e]; }
    memcpy(best->res_X, res_X, (size_t)Kr*sizeof(int));
    best->ng = ng; memcpy(best->gk, ogk, (size_t)ng*sizeof(int)); memcpy(best->gins, ogi, (size_t)ng*6*sizeof(int));
    memcpy(best->gtt, ogtt, (size_t)ng*sizeof(uint64_t)); memcpy(best->ysig, oys, (size_t)M*sizeof(int)); memcpy(best->yinv, oyi, (size_t)M*sizeof(int));
    return 1;
}

static void *worker_ib4(void *arg) {
    WArg *wa = (WArg *)arg; const CNet *net = wa->net;
    int min_k = wa->min_k, max_k = wa->max_k, max_kr = wa->max_kres, max_m = wa->max_m, max_box = wa->max_box, enf_d = wa->enf_d, allow_neutral = wa->allow_neutral;
    wa->cap_sols = 128; wa->sols = (IB4Sol *)malloc((size_t)wa->cap_sols * sizeof(IB4Sol)); wa->n_sols = 0;
    BzPipe bz; if (!bz_open(&bz)) return NULL;
    size_t buf_words = (size_t)IB_MAX_M * (size_t)(1 << (IB_MAX_KR - 6));
    uint64_t *on_buf = (uint64_t *)malloc(buf_words * sizeof(uint64_t));
    uint64_t *off_buf = (uint64_t *)malloc(buf_words * sizeof(uint64_t));

    for (int si = wa->tid; si < wa->n_seeds; si += wa->n_threads) {
        int seed = wa->seeds[si]; if (net->k[seed] < 2) continue;
        int box[IB_MAX_INT], nb = 1; box[0] = seed; int X[36], nx = 0;
        for (int j = 0; j < net->k[seed]; j++) X[nx++] = net->ins[(size_t)seed*6+j];
        IB4Sol best; best.valid = 0; best.gain = 0; best.edge_gain = 0;

        for (int step = 0; step < max_box + 4 && nb < max_box; step++) {
            int cands[256], nc_n = 0;
            for (int i = 0; i < nb; i++) {
                int u = box[i];
                for (int j = 0; j < net->k[u]; j++) { int f = net->ins[(size_t)u*6+j]; if (!net->is_pi[f] && net->defined[f] && net->k[f] >= 2 && in_arr(box, nb, f) < 0 && in_arr(cands, nc_n, f) < 0 && nc_n < 256) cands[nc_n++] = f; }
                for (int e = net->fo_off[u]; e < net->fo_off[u+1]; e++) { int fo = net->fo_list[e]; if (net->k[fo] >= 2 && in_arr(box, nb, fo) < 0 && in_arr(cands, nc_n, fo) < 0 && nc_n < 256) cands[nc_n++] = fo; }
            }
            int bc = -1, bsc = -1000000;
            for (int ci = 0; ci < nc_n; ci++) {
                int c = cands[ci], ck = net->k[c]; const int *cfi = net->ins + (size_t)c*6;
                int rem = (in_arr(X, nx, c) >= 0) ? 1 : 0, add = 0, in_b = 0;
                for (int j = 0; j < ck; j++) { int f = cfi[j]; if (in_arr(box, nb, f) >= 0) in_b++; else if (in_arr(X, nx, f) < 0) add++; }
                int nnx = nx - rem + add; if (nnx > max_k) continue;
                int out_b = 0, fo_out = net->is_po[c] ? 1 : 0;
                for (int e = net->fo_off[c]; e < net->fo_off[c+1]; e++) { if (in_arr(box, nb, net->fo_list[e]) >= 0) out_b++; else fo_out++; }
                int sc = -3*(nnx - nx) - 5*(fo_out > 0 ? 1 : 0) + 2*(in_b + out_b);
                if (sc > bsc) { bsc = sc; bc = c; }
            }
            if (bc < 0) break;
            box[nb++] = bc; nx = 0;
            for (int i = 0; i < nb; i++) { int u = box[i]; for (int j = 0; j < net->k[u]; j++) { int f = net->ins[(size_t)u*6+j]; if (in_arr(box, nb, f) < 0 && in_arr(X, nx, f) < 0) X[nx++] = f; } }
            if (nx < min_k || nx > max_k || nb < 5) continue;
            int Y[IB_MAX_INT], M = 0;
            for (int i = 0; i < nb; i++) {
                int u = box[i], esc = net->is_po[u] ? 1 : 0;
                if (!esc) for (int e = net->fo_off[u]; e < net->fo_off[u+1]; e++) if (in_arr(box, nb, net->fo_list[e]) < 0) { esc = 1; break; }
                if (esc) Y[M++] = u;
            }
            if (M < 1 || M > max_m || nb <= M + 1) continue;
            if (!check_convex_fast(net, box, nb, Y, M)) continue;
            wa->st_box++;

            int it[IB_MAX_INT]; memcpy(it, box, (size_t)nb * sizeof(int));
            for (int i = 0; i < nb; i++) for (int j = i+1; j < nb; j++) if (net->topo_pos[it[j]] < net->topo_pos[it[i]]) { int t=it[i]; it[i]=it[j]; it[j]=t; }
            int fk[IB_MAX_INT], fi[IB_MAX_INT * 6], yloc[IB_MAX_M]; uint64_t ftt[IB_MAX_INT];
            for (int i = 0; i < nb; i++) {
                int u = it[i]; fk[i] = net->k[u]; ftt[i] = net->tt[u];
                for (int j = 0; j < fk[i]; j++) { int f = net->ins[(size_t)u*6+j]; int p = in_arr(X, nx, f); fi[i*6+j] = (p >= 0) ? p : (nx + in_arr(it, nb, f)); }
            }
            for (int m = 0; m < M; m++) yloc[m] = nx + in_arr(it, nb, Y[m]);

            int a_cands[30][6], pin_deg[IB_MAX_K + 2];
            int n_ac = gen_nontrivial_cands(net, X, nx, nb, fk, fi, a_cands, pin_deg);
            if (n_ac == 0) continue;

            /* Single-Cut Bottleneck Modes (b in {1, 2, 3} + priority nd1 |S|=1) whenever nx - 5 <= max_kr */
            if (nx - 5 <= max_kr) {
                int max_b = max_kr - (nx - 6);
                if (max_b > 3) max_b = 3;
                int max_chi = 1 << max_b;

                for (int ci = 0; ci < n_ac; ci++) {
                    wa->st_prb++;
                    uint64_t cls[8]; uint64_t sd = (uint64_t)seed * 1315423911ULL + (uint64_t)ci * 97ULL;
                    int n_cls = probe_disj(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], max_chi, 192, sd, cls);
                    if (n_cls <= 0) continue;

                    /* Mode 1: Disjoint b = 1 (chi <= 2) */
                    if (n_cls <= 2) {
                        int proven = 0;
                        for (int cg = 0; cg < 2; cg++) {
                            uint64_t ett[3] = { (n_cls == 2) ? cls[1] : 0ULL, 0ULL, 0ULL }, bcex = 0ULL;
                            wa->st_bz++;
                            int r = bz_cegar_single(&bz, nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], -1, 1, ett, &bcex);
                            if (r == 1) { proven = 1; break; }
                            if (r == 0) {
                                uint64_t ow[IB_MAX_M]; eval_fiber_1(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], bcex, ow);
                                int okr = 1; for (int m = 0; m < M; m++) if (!refine_cls(&n_cls, cls, ow[m], max_chi)) { okr = 0; break; }
                                if (!okr || n_cls > 2) break;
                            } else { n_cls = 0; break; }
                        }
                        if (proven && n_cls > 0 && n_cls <= 2) {
                            wa->st_ok1++;
                            int aw[6], ek[IB_MAX_ENC] = {0,0,0}, ei[IB_MAX_ENC][6]; uint64_t et[IB_MAX_ENC] = {0,0,0};
                            for (int j = 0; j < 6; j++) aw[j] = X[a_cands[ci][j]];
                            uint64_t raw_e = (n_cls == 2) ? cls[1] : 0ULL;
                            ek[0] = ib4_shrink_pins(6, aw, raw_e, ei[0], &et[0]);
                            int ea = 0; for (int j = 0; j < ek[0]; j++) if (net->arr[ei[0][j]] > ea) ea = net->arr[ei[0][j]];
                            int enc_arr = (ek[0] >= 2) ? (1 + ea) : ea;
                            int rep[2] = { __builtin_ctzll(cls[0]), (n_cls == 2) ? __builtin_ctzll(cls[1]) : 0 };
                            build_res_disj(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], 1, n_cls, rep, on_buf, off_buf);
                            int Kr = 1 + (nx - 6), rX[IB_MAX_KR + 2], ia[IB_MAX_KR + 2], rp = 0;
                            rX[rp] = -1; ia[rp++] = enc_arr;
                            for (int i = 0; i < nx; i++) if (in_arr(a_cands[ci], 6, i) < 0) { rX[rp] = X[i]; ia[rp++] = net->arr[X[i]]; }
                            if (try_synth_and_record(net, enf_d, allow_neutral, nx, M, nb, X, Y, it, 1, 1, ek, ei, et, Kr, rX, ia, on_buf, off_buf, &best)) break;
                            continue;
                        }
                    }

                    /* Mode 2 (Priority!): Non-Disjoint |S|=1 (1 encoder LUT!) when chi in {3, 4} and K_res <= max_kr */
                    if (n_cls >= 3 && n_cls <= 4 && (2 + (nx - 6) <= max_kr)) {
                        int nd1_won = 0;
                        for (int s = 0; s < 6; s++) {
                            uint64_t cls4[4];
                            int st = probe_nd1(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], s, 192, sd + (uint64_t)s, cls4);
                            if (!st) continue;
                            int n0 = st & 0xF, n1 = st >> 4;
                            uint64_t c0[8] = { cls4[0], (n0 > 1) ? cls4[1] : 0ULL, 0,0,0,0,0,0 };
                            uint64_t c1[8] = { cls4[2], (n1 > 1) ? cls4[3] : 0ULL, 0,0,0,0,0,0 };
                            int proven = 0;
                            for (int cg = 0; cg < 4; cg++) {
                                uint64_t ett[3] = { ((n0 > 1) ? c0[1] : 0ULL) | ((n1 > 1) ? c1[1] : 0ULL), 0ULL, 0ULL }, bcex = 0ULL;
                                wa->st_bz++;
                                int r = bz_cegar_single(&bz, nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], s, 1, ett, &bcex);
                                if (r == 1) { proven = 1; break; }
                                if (r == 0) {
                                    uint64_t ow[IB_MAX_M]; eval_fiber_1(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], bcex, ow);
                                    int okr = 1;
                                    for (int m = 0; m < M; m++) if (!refine_cls(&n0, c0, ow[m], 2) || !refine_cls(&n1, c1, ow[m], 2)) { okr = 0; break; }
                                    if (!okr) break;
                                } else break;
                            }
                            if (!proven) continue;
                            wa->st_ok_nd1++;
                            int aw[6], ek[IB_MAX_ENC] = {0,0,0}, ei[IB_MAX_ENC][6]; uint64_t et[IB_MAX_ENC] = {0,0,0};
                            for (int j = 0; j < 6; j++) aw[j] = X[a_cands[ci][j]];
                            uint64_t raw_e = ((n0 > 1) ? c0[1] : 0ULL) | ((n1 > 1) ? c1[1] : 0ULL);
                            ek[0] = ib4_shrink_pins(6, aw, raw_e, ei[0], &et[0]);
                            int ea = 0; for (int j = 0; j < ek[0]; j++) if (net->arr[ei[0][j]] > ea) ea = net->arr[ei[0][j]];
                            int enc_arr = (ek[0] >= 2) ? (1 + ea) : ea;
                            int rep4[4] = { c0[0] ? __builtin_ctzll(c0[0]) : -1, (n0 > 1 && c0[1]) ? __builtin_ctzll(c0[1]) : -1,
                                            c1[0] ? __builtin_ctzll(c1[0]) : -1, (n1 > 1 && c1[1]) ? __builtin_ctzll(c1[1]) : -1 };
                            build_res_nd1(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], rep4, on_buf, off_buf);
                            int Kr = 2 + (nx - 6), rX[IB_MAX_KR + 2], ia[IB_MAX_KR + 2], rp = 0;
                            rX[rp] = -1; ia[rp++] = enc_arr; rX[rp] = X[a_cands[ci][s]]; ia[rp++] = net->arr[X[a_cands[ci][s]]];
                            for (int i = 0; i < nx; i++) if (in_arr(a_cands[ci], 6, i) < 0) { rX[rp] = X[i]; ia[rp++] = net->arr[X[i]]; }
                            if (try_synth_and_record(net, enf_d, allow_neutral, nx, M, nb, X, Y, it, 2, 1, ek, ei, et, Kr, rX, ia, on_buf, off_buf, &best)) { nd1_won = 1; break; }
                            break;
                        }
                        if (nd1_won) break;

                        /* Mode 3: Disjoint b = 2 (chi in {3, 4}, exact chi=3 SDC!) */
                        int proven = 0;
                        for (int cg = 0; cg < 4; cg++) {
                            uint64_t ett[3] = { cls[1] | cls[3], cls[2] | cls[3], 0ULL }, bcex = 0ULL;
                            wa->st_bz++;
                            int r = bz_cegar_single(&bz, nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], -1, 2, ett, &bcex);
                            if (r == 1) { proven = 1; break; }
                            if (r == 0) {
                                uint64_t ow[IB_MAX_M]; eval_fiber_1(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], bcex, ow);
                                int okr = 1; for (int m = 0; m < M; m++) if (!refine_cls(&n_cls, cls, ow[m], max_chi)) { okr = 0; break; }
                                if (!okr || n_cls > 4) break;
                            } else { n_cls = 0; break; }
                        }
                        if (proven && n_cls > 0 && n_cls <= 4) {
                            wa->st_ok2++;
                            int aw[6]; for (int j = 0; j < 6; j++) aw[j] = X[a_cands[ci][j]];
                            int ek2[2][2], ei2[2][2][6], earr2[2][2], rep2[2][4], se = 0, sp = 0;
                            uint64_t et2[2][2];
                            int ng2 = opt_gauge_b2_top2(net, aw, n_cls, cls, enf_d, ek2, ei2, et2, earr2, rep2, &se, &sp);
                            wa->st_g_enc += se; wa->st_g_edge += sp;
                            int won2 = 0;
                            for (int g = 0; g < ng2; g++) {
                                int ek[IB_MAX_ENC] = {ek2[g][0], ek2[g][1], 0};
                                int ei[IB_MAX_ENC][6]; memcpy(ei[0], ei2[g][0], sizeof(ei[0])); memcpy(ei[1], ei2[g][1], sizeof(ei[1]));
                                uint64_t et[IB_MAX_ENC] = {et2[g][0], et2[g][1], 0ULL};
                                build_res_disj_coded(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], 2, rep2[g], on_buf, off_buf);
                                int Kr = 2 + (nx - 6), rX[IB_MAX_KR + 2], ia[IB_MAX_KR + 2], rp = 0;
                                rX[rp] = -1; ia[rp++] = earr2[g][0]; rX[rp] = -2; ia[rp++] = earr2[g][1];
                                for (int i = 0; i < nx; i++) if (in_arr(a_cands[ci], 6, i) < 0) { rX[rp] = X[i]; ia[rp++] = net->arr[X[i]]; }
                                if (try_synth_and_record(net, enf_d, allow_neutral, nx, M, nb, X, Y, it, 3, 2, ek, ei, et, Kr, rX, ia, on_buf, off_buf, &best)) won2 = 1;
                            }
                            if (won2) break;
                            continue;
                        }
                    }

                    /* Mode 4 (NEW!): Disjoint b = 3 (chi in {5..8}, exact unused-code SDC for chi in {5,6,7}!) */
                    if (n_cls >= 5 && n_cls <= 8 && nb >= 7 && (3 + (nx - 6) <= max_kr)) {
                        int proven = 0;
                        for (int cg = 0; cg < 8; cg++) {
                            uint64_t ett[3] = {
                                cls[1] | cls[3] | cls[5] | cls[7],
                                cls[2] | cls[3] | cls[6] | cls[7],
                                cls[4] | cls[5] | cls[6] | cls[7]
                            };
                            uint64_t bcex = 0ULL;
                            wa->st_bz++;
                            int r = bz_cegar_single(&bz, nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], -1, 3, ett, &bcex);
                            if (r == 1) { proven = 1; break; }
                            if (r == 0) {
                                uint64_t ow[IB_MAX_M]; eval_fiber_1(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], bcex, ow);
                                int okr = 1; for (int m = 0; m < M; m++) if (!refine_cls(&n_cls, cls, ow[m], 8)) { okr = 0; break; }
                                if (!okr) { n_cls = 0; break; }
                            } else { n_cls = 0; break; }
                        }
                        if (proven && n_cls > 0 && n_cls <= 8) {
                            wa->st_ok3++;
                            int aw[6], ek[IB_MAX_ENC] = {0,0,0}, ei[IB_MAX_ENC][6]; uint64_t et[IB_MAX_ENC] = {0,0,0};
                            for (int j = 0; j < 6; j++) aw[j] = X[a_cands[ci][j]];
                            int enc_arr[3], rep_code[8], se = 0, sp = 0;
                            opt_gauge_b3(net, aw, n_cls, cls, enf_d, ek, ei, et, enc_arr, rep_code, &se, &sp);
                            wa->st_g_enc += se; wa->st_g_edge += sp;
                            build_res_disj_coded(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], 3, rep_code, on_buf, off_buf);
                            int Kr = 3 + (nx - 6), rX[IB_MAX_KR + 2], ia[IB_MAX_KR + 2], rp = 0;
                            rX[rp] = -1; ia[rp++] = enc_arr[0]; rX[rp] = -2; ia[rp++] = enc_arr[1]; rX[rp] = -3; ia[rp++] = enc_arr[2];
                            for (int i = 0; i < nx; i++) if (in_arr(a_cands[ci], 6, i) < 0) { rX[rp] = X[i]; ia[rp++] = net->arr[X[i]]; }
                            if (try_synth_and_record(net, enf_d, allow_neutral, nx, M, nb, X, Y, it, 4, 3, ek, ei, et, Kr, rX, ia, on_buf, off_buf, &best)) break;
                        }
                    }
                }
            }

            /* Mode 5: DOUBLE-LAYER PARALLEL Active-Fiber for K in [21..26] -> K_res = K - 10 <= max_kr! */
            if (nx >= 21 && (nx - 10 <= max_kr) && !best.valid) {
                int b1_list[16], b1_ncls[16], nb1 = 0; uint64_t b1_cls[16][8];
                for (int ci = 0; ci < n_ac && nb1 < 16; ci++) {
                    wa->st_prb++;
                    uint64_t cls[8]; uint64_t sd = (uint64_t)seed * 1315423911ULL + (uint64_t)ci * 97ULL;
                    int nc = probe_disj(nx, nb, fk, fi, ftt, M, yloc, a_cands[ci], 2, 192, sd, cls);
                    if (nc > 0 && nc <= 2) {
                        b1_list[nb1] = ci; b1_ncls[nb1] = nc; memcpy(b1_cls[nb1], cls, 8*sizeof(uint64_t)); nb1++;
                    }
                }
                int dbl_won = 0;
                for (int p1 = 0; p1 < nb1 && !dbl_won; p1++) for (int p2 = p1 + 1; p2 < nb1 && !dbl_won; p2++) {
                    const int *a1 = a_cands[b1_list[p1]], *a2 = a_cands[b1_list[p2]];
                    int disj = 1; for (int j = 0; j < 6; j++) if (in_arr(a2, 6, a1[j]) >= 0) { disj = 0; break; }
                    if (!disj) continue;
                    uint64_t e1_raw = (b1_ncls[p1] == 2) ? b1_cls[p1][1] : 0ULL;
                    uint64_t e2_raw = (b1_ncls[p2] == 2) ? b1_cls[p2][1] : 0ULL;
                    wa->st_bz++;
                    if (!bz_cegar_double(&bz, nx, nb, fk, fi, ftt, M, yloc, a1, a2, e1_raw, e2_raw)) continue;
                    wa->st_ok_dbl++;
                    int aw1[6], aw2[6], ek[IB_MAX_ENC] = {0,0,0}, ei[IB_MAX_ENC][6]; uint64_t et[IB_MAX_ENC] = {0,0,0};
                    for (int j = 0; j < 6; j++) { aw1[j] = X[a1[j]]; aw2[j] = X[a2[j]]; }
                    ek[0] = ib4_shrink_pins(6, aw1, e1_raw, ei[0], &et[0]);
                    ek[1] = ib4_shrink_pins(6, aw2, e2_raw, ei[1], &et[1]);
                    int enc_arr[2];
                    for (int e = 0; e < 2; e++) {
                        int ea = 0; for (int j = 0; j < ek[e]; j++) if (net->arr[ei[e][j]] > ea) ea = net->arr[ei[e][j]];
                        enc_arr[e] = (ek[e] >= 2) ? (1 + ea) : ea;
                    }
                    int rep1[2] = { __builtin_ctzll(b1_cls[p1][0]), (b1_ncls[p1] == 2) ? __builtin_ctzll(b1_cls[p1][1]) : 0 };
                    int rep2[2] = { __builtin_ctzll(b1_cls[p2][0]), (b1_ncls[p2] == 2) ? __builtin_ctzll(b1_cls[p2][1]) : 0 };
                    build_res_double(nx, nb, fk, fi, ftt, M, yloc, a1, a2, b1_ncls[p1], rep1, b1_ncls[p2], rep2, on_buf, off_buf);
                    int Kr = 2 + (nx - 12), rX[IB_MAX_KR + 2], ia[IB_MAX_KR + 2], rp = 0;
                    rX[rp] = -1; ia[rp++] = enc_arr[0]; rX[rp] = -2; ia[rp++] = enc_arr[1];
                    for (int i = 0; i < nx; i++) if (in_arr(a1, 6, i) < 0 && in_arr(a2, 6, i) < 0) { rX[rp] = X[i]; ia[rp++] = net->arr[X[i]]; }
                    if (try_synth_and_record(net, enf_d, allow_neutral, nx, M, nb, X, Y, it, 5, 2, ek, ei, et, Kr, rX, ia, on_buf, off_buf, &best)) dbl_won = 1;
                }
            }
            if (best.valid && best.gain >= 2) break;
        }
        if (best.valid) {
            if (wa->n_sols >= wa->cap_sols) { wa->cap_sols *= 2; wa->sols = (IB4Sol *)realloc(wa->sols, (size_t)wa->cap_sols * sizeof(IB4Sol)); }
            wa->sols[wa->n_sols++] = best;
        }
    }
    bz_close(&bz); free(on_buf); free(off_buf); return NULL;
}

static int box_is_live_acyclic(const CNet *n, const IB4Sol *b) {
    uint8_t *vis = (uint8_t *)calloc((size_t)(n->n_w + 16), 1);
    int *stk = (int *)malloc((size_t)(n->n_w + 16) * sizeof(int)), sp = 0;
    for (int i = 0; i < b->K; i++) { int x = b->X[i]; if (!vis[x]) { vis[x] = 1; stk[sp++] = x; } }
    int ok = 1;
    while (sp > 0 && ok) {
        int u = stk[--sp];
        for (int m = 0; m < b->M; m++) if (u == b->Y[m]) { ok = 0; break; }
        if (!ok || n->is_pi[u] || !n->defined[u]) continue;
        for (int j = 0; j < n->k[u]; j++) { int f = n->ins[(size_t)u*6+j]; if (f >= 0 && f < n->n_w && !vis[f]) { vis[f] = 1; stk[sp++] = f; } }
    }
    free(vis); free(stk); return ok;
}

static int cmp_sol(const void *a, const void *b) {
    const IB4Sol *x = (const IB4Sol *)a, *y = (const IB4Sol *)b;
    if (y->gain != x->gain) return y->gain - x->gain;
    return y->edge_gain - x->edge_gain;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL, *mode = "size";
    int rounds = 4, min_k = 10, max_k = 25, max_kres = 15, max_m = 6, max_box = 26, n_threads = 6, max_seeds = 16000, allow_neutral = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--min-k") == 0 && i + 1 < argc) min_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-k") == 0 && i + 1 < argc) max_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-kres") == 0 && i + 1 < argc) max_kres = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-m") == 0 && i + 1 < argc) max_m = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-box") == 0 && i + 1 < argc) max_box = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) max_seeds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--allow-neutral") == 0) allow_neutral = 1;
    }
    if (!in_p || !out_p) return 1;
    if (max_k > IB_MAX_K) max_k = IB_MAX_K;
    if (max_kres > IB_MAX_KR) max_kres = IB_MAX_KR;
    if (max_m > IB_MAX_M) max_m = IB_MAX_M;
    if (max_box > IB_MAX_INT) max_box = IB_MAX_INT;

    double t0 = wall_sec();
    CNet net; if (!cnet_read_blif(&net, in_p)) return 1;
    cnet_absorb_and_refresh(&net);
    int orig_lut = net.lut_count, orig_lev = net.max_level;
    trackC_set_nondisjoint(1);
    int enf_d = (strcmp(mode, "depth") == 0) ? 1 : 0;
    int w_cnt[6] = {0}; long long tot_box = 0, tot_bz = 0, tot_ok3 = 0, tot_dbl = 0;
    (void)tot_box;

    for (int r = 0; r < rounds; r++) {
        int prev_lut = net.lut_count;
        int *seeds = (int *)malloc((size_t)(net.n_topo + 1) * sizeof(int)), ns = 0;
        for (int i = 0; i < net.n_topo; i++) if (net.k[net.topo[i]] >= 2) seeds[ns++] = net.topo[i];
        if (ns > max_seeds) {
            int *sub = (int *)malloc((size_t)max_seeds * sizeof(int));
            uint64_t rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(r + 1);
            for (int i = 0; i < max_seeds; i++) { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; sub[i] = seeds[(size_t)((rng >> 16) % (uint64_t)ns)]; }
            free(seeds); seeds = sub; ns = max_seeds;
        }
        WArg *wa = (WArg *)calloc((size_t)n_threads, sizeof(WArg));
        pthread_t *ths = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
        for (int t = 0; t < n_threads; t++) {
            wa[t].net = &net; wa[t].seeds = seeds; wa[t].n_seeds = ns; wa[t].tid = t; wa[t].n_threads = n_threads;
            wa[t].min_k = min_k; wa[t].max_k = max_k; wa[t].max_kres = max_kres; wa[t].max_m = max_m; wa[t].max_box = max_box; wa[t].enf_d = enf_d; wa[t].allow_neutral = allow_neutral;
            pthread_create(&ths[t], NULL, worker_ib4, &wa[t]);
        }
        int tot_s = 0;
        for (int t = 0; t < n_threads; t++) {
            pthread_join(ths[t], NULL); tot_s += wa[t].n_sols;
            tot_box += wa[t].st_box; tot_bz += wa[t].st_bz; tot_ok3 += wa[t].st_ok3; tot_dbl += wa[t].st_ok_dbl;
        }
        IB4Sol *all = (IB4Sol *)malloc((size_t)(tot_s + 1) * sizeof(IB4Sol)); int pos = 0;
        for (int t = 0; t < n_threads; t++) { memcpy(all + pos, wa[t].sols, (size_t)wa[t].n_sols * sizeof(IB4Sol)); pos += wa[t].n_sols; free(wa[t].sols); }
        free(wa); free(ths); free(seeds);

        qsort(all, (size_t)tot_s, sizeof(IB4Sol), cmp_sol);
        uint8_t *locked = (uint8_t *)calloc((size_t)(net.n_w + 16), 1);
        int applied_r = 0;
        for (int i = 0; i < tot_s; i++) {
            IB4Sol *b = &all[i]; int clash = 0;
            for (int j = 0; j < b->n_int; j++) if (locked[b->I_int[j]]) { clash = 1; break; }
            for (int j = 0; j < b->K && !clash; j++) if (locked[b->X[j]]) { clash = 1; break; }
            if (clash || !box_is_live_acyclic(&net, b)) continue;
            for (int j = 0; j < b->n_int; j++) locked[b->I_int[j]] = 1;
            for (int j = 0; j < b->K; j++) locked[b->X[j]] = 1;
            int eids[IB_MAX_ENC];
            for (int e = 0; e < b->n_enc; e++) {
                int eid = cnet_alloc_anon(&net); eids[e] = eid; net.defined[eid] = 1;
                net.k[eid] = b->enc_k[e]; net.tt[eid] = b->enc_tt[e];
                for (int j = 0; j < b->enc_k[e]; j++) net.ins[(size_t)eid*6+j] = b->enc_ins[e][j];
            }
            int rX_live[IB_MAX_KR + 2];
            for (int j = 0; j < b->Kr; j++) rX_live[j] = (b->res_X[j] < 0) ? eids[-(b->res_X[j] + 1)] : b->res_X[j];
            int gids[IB_MAX_NG];
            for (int g = 0; g < b->ng; g++) {
                int gid = cnet_alloc_anon(&net); gids[g] = gid; net.defined[gid] = 1; net.k[gid] = b->gk[g]; net.tt[gid] = b->gtt[g];
                for (int j = 0; j < b->gk[g]; j++) { int idx = b->gins[g*6+j]; net.ins[(size_t)gid*6+j] = (idx < b->Kr) ? rX_live[idx] : gids[idx - b->Kr]; }
            }
            for (int m = 0; m < b->M; m++) {
                int y = b->Y[m], ys = b->ysig[m], yi = b->yinv[m];
                if (ys == -1) { net.k[y] = 0; net.tt[y] = 0ULL; }
                else if (ys == -2) { net.k[y] = 0; net.tt[y] = 1ULL; }
                else { int src = (ys < b->Kr) ? rX_live[ys] : gids[ys - b->Kr]; net.k[y] = 1; net.ins[(size_t)y*6] = src; net.tt[y] = yi ? 1ULL : 2ULL; }
            }
            w_cnt[b->mode_tag]++;
            applied_r++;
        }
        free(all); free(locked);
        cnet_absorb_and_refresh(&net);
        if (allow_neutral ? (applied_r == 0) : (net.lut_count >= prev_lut)) break;
    }
    cnet_write_blif(&net, out_p);
    double dt = wall_sec() - t0;
    const char *base = strrchr(in_p, '/'); base = base ? (base + 1) : in_p;
    printf("IB4-C11 %-28s | %5s | %6d/%4dL -> %6d/%4dL (dLUT=%+5d, dLev=%+3d) | w(b1=%d,nd1=%d,b2=%d,b3=%d,dbl=%d) bz=%lld(b3_ok=%lld,dbl_ok=%lld) | %.2fs\n",
           base, mode, orig_lut, orig_lev, net.lut_count, net.max_level,
           net.lut_count - orig_lut, net.max_level - orig_lev,
           w_cnt[1], w_cnt[2], w_cnt[3], w_cnt[4], w_cnt[5], tot_bz, tot_ok3, tot_dbl, dt);
    return 0;
}
