/*
 * zerosat_c11_v2.c — Complete Pure-C11 Multi-Threaded Zero-SAT O(N_LUT) LUT-6 Optimizer
 * Now includes ALL 4 unified passes natively in C11 (zero Python!):
 *   - Pass 1: Zero-SAT Exact Local Backward-Cone SDC (L<=14) + Forward Reconvergent-Diamond ODC (W<=14, CODC-locked)
 *   - Pass 2: Parallel Bidirectional Min-Cut Box Carving (K<=15) + Zero-SAT Exact Box SDC (L<=14 for K<=12)
 *             + Multi-Layer Non-Disjoint Chromatic Cascades (region_nondisjoint16)
 *   - Pass 3: In-place PO-buffer absorption + 0/1-pin constant/buffer/inverter folding
 *   - Pass 4: Global Canonical Complement-Invariant LUT-6 Hash Deduplication (PO-preserving!)
 */
#include <ctype.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

extern void trackC_set_nondisjoint(int en);
extern int atg_eval_box_truth_tables(
    int K, int n_int, const int *int_k, const int *int_ins, const uint64_t *int_tt,
    int M, const int *out_sigs, uint64_t *out_tt
);
extern int atg_resynth_multi_output_box(
    int K, const int *in_arr, int M, const uint64_t *target_on, const uint64_t *target_off,
    const int *out_req, const uint8_t *out_allow_inv, int is_size, int budget_max,
    int *out_n_gates, int *out_gate_k, int *out_gate_ins, uint64_t *out_gate_tt,
    int *out_y_sig, int *out_y_inv
);
extern uint64_t trackA_exact_local_reconv_odc64(
    int W, int k_v, int n_win, const int *fk, const int *fi, const uint64_t *tt,
    int n_esc, const int *esc_loc
);
extern void trackA_exact_box_sdc(
    int L, int K, int n_int, const int *fk, const int *fi, const uint64_t *tt,
    const int *x_loc, uint64_t *out_sdc
);
extern uint64_t probe4_exact_local_sdc64(int K_leaf, int k_fanin, const uint64_t *fanin_tt);

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

static const uint64_t BASE6[6] = {
    0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL, 0xF0F0F0F0F0F0F0F0ULL,
    0xFF00FF00FF00FF00ULL, 0xFFFF0000FFFF0000ULL, 0xFFFFFFFF00000000ULL
};

typedef struct { char **names; int *buckets, *next, count, cap, n_buck; } StrTab;
static uint64_t fnv1a(const char *s) { uint64_t h = 14695981039346656037ULL; while (*s) { h ^= (unsigned char)(*s++); h *= 1099511628211ULL; } return h; }
static void strtab_init(StrTab *t, int cap) {
    t->count = 0; t->cap = cap; t->n_buck = 1; while (t->n_buck < cap * 2) t->n_buck <<= 1;
    t->names = (char **)calloc((size_t)cap, sizeof(char *));
    t->next  = (int *)malloc((size_t)cap * sizeof(int));
    t->buckets = (int *)malloc((size_t)t->n_buck * sizeof(int));
    memset(t->buckets, -1, (size_t)t->n_buck * sizeof(int));
}
static void strtab_rehash(StrTab *t, int nb) {
    free(t->buckets); t->n_buck = nb; t->buckets = (int *)malloc((size_t)nb * sizeof(int));
    memset(t->buckets, -1, (size_t)nb * sizeof(int));
    int m = nb - 1;
    for (int i = 0; i < t->count; i++) { int b = (int)(fnv1a(t->names[i]) & (uint64_t)m); t->next[i] = t->buckets[b]; t->buckets[b] = i; }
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
    n->is_pi   = (uint8_t *)realloc(n->is_pi,   (size_t)nc);
    n->is_po   = (uint8_t *)realloc(n->is_po,   (size_t)nc);
    n->defined = (uint8_t *)realloc(n->defined, (size_t)nc);
    n->k       = (int *)realloc(n->k,           (size_t)nc * sizeof(int));
    n->ins     = (int *)realloc(n->ins,         (size_t)nc * 6 * sizeof(int));
    n->tt      = (uint64_t *)realloc(n->tt,     (size_t)nc * sizeof(uint64_t));
    n->topo_pos= (int *)realloc(n->topo_pos,    (size_t)nc * sizeof(int));
    n->arr     = (int *)realloc(n->arr,         (size_t)nc * sizeof(int));
    n->req     = (int *)realloc(n->req,         (size_t)nc * sizeof(int));
    memset(n->is_pi   + n->cap_w, 0, (size_t)(nc - n->cap_w));
    memset(n->is_po   + n->cap_w, 0, (size_t)(nc - n->cap_w));
    memset(n->defined + n->cap_w, 0, (size_t)(nc - n->cap_w));
    memset(n->k       + n->cap_w, 0, (size_t)(nc - n->cap_w) * sizeof(int));
    memset(n->tt      + n->cap_w, 0, (size_t)(nc - n->cap_w) * sizeof(uint64_t));
    n->cap_w = nc;
}
static int cnet_new_wire(CNet *n, const char *s) { int id = strtab_intern(&n->stab, s); if (id >= n->n_w) { n->n_w = id + 1; cnet_ensure(n, n->n_w + 16); } return id; }
static int cnet_alloc_anon(CNet *n) {
    static int anon_seq = 0;
    char b[64];
    for (;;) {
        snprintf(b, sizeof(b), "z2_%d_%d", n->n_w, anon_seq++);
        int prev = n->n_w;
        int id = cnet_new_wire(n, b);
        if (n->n_w > prev) return id;
    }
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

static void simplify_node_local(CNet *n, int u) {
    int k = n->k[u], *fi = n->ins + (size_t)u * 6; uint64_t tt = n->tt[u];
    if (k == 0) { n->tt[u] = tt & 1ULL; return; }
    int uniq[6], nu = 0, pmap[6];
    for (int j = 0; j < k; j++) {
        int found = -1; for (int i = 0; i < nu; i++) if (uniq[i] == fi[j]) { found = i; break; }
        if (found < 0) { found = nu; uniq[nu++] = fi[j]; } pmap[j] = found;
    }
    if (nu < k) {
        uint64_t ntt = 0ULL;
        for (int m = 0; m < (1 << nu); m++) {
            int om = 0; for (int j = 0; j < k; j++) if ((m >> pmap[j]) & 1) om |= (1 << j);
            if ((tt >> om) & 1ULL) ntt |= (1ULL << m);
        }
        k = nu; tt = ntt; for (int i = 0; i < k; i++) fi[i] = uniq[i];
    }
    uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
    tt &= fm;
    if (tt == 0ULL) { n->k[u] = 0; n->tt[u] = 0ULL; return; }
    if (tt == fm)   { n->k[u] = 0; n->tt[u] = 1ULL; return; }
    int keep[6], nk = 0;
    for (int j = 0; j < k; j++) {
        int step = 1 << j, dep = 0;
        for (int m = 0; m < (1 << k); m++) {
            if (m & step) continue;
            if (((tt >> m) & 1ULL) != ((tt >> (m | step)) & 1ULL)) { dep = 1; break; }
        }
        if (dep) keep[nk++] = j;
    }
    if (nk < k) {
        uint64_t ntt = 0ULL;
        for (int nm = 0; nm < (1 << nk); nm++) {
            int om = 0; for (int i = 0; i < nk; i++) if ((nm >> i) & 1) om |= (1 << keep[i]);
            if ((tt >> om) & 1ULL) ntt |= (1ULL << nm);
        }
        int nins[6]; for (int i = 0; i < nk; i++) nins[i] = fi[keep[i]];
        for (int i = 0; i < nk; i++) fi[i] = nins[i];
        k = nk; tt = ntt;
    }
    n->k[u] = k; n->tt[u] = tt;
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
    size_t lcap = 65536, acc_cap = 65536, acc_len = 0;
    char *line = (char *)malloc(lcap), *acc = (char *)malloc(acc_cap);
    int cur_out = -1, cur_k = 0, cur_ins[6] = {0}, cur_is_off = 0; uint64_t cur_onset = 0ULL;
    int pi_cap = 1024, po_cap = 1024;
    n->pis = (int *)malloc((size_t)pi_cap * sizeof(int)); n->pos = (int *)malloc((size_t)po_cap * sizeof(int));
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
                char *q = p + 6; while (*q && isspace((unsigned char)*q)) q++;
                char *e = q; while (*e && !isspace((unsigned char)*e)) e++;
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
    int nw = n->n_w;
    uint8_t *vis = (uint8_t *)calloc((size_t)nw, 1);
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

    free(n->fo_off); free(n->fo_list);
    n->fo_off = (int *)calloc((size_t)(nw + 1), sizeof(int));
    int edges = 0;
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

/* ---------- Pass 4: Canonical Complement-Invariant Hash Dedup (C11!) ---------- */
typedef struct { int k; int sins[6]; uint64_t ctt; int rep_u; int rep_fl; int next; } DedupEnt;

static int cnet_canon_dedup(CNet *n) {
    int nb = 1; while (nb < n->n_topo * 2 + 16) nb <<= 1;
    int *buck = (int *)malloc((size_t)nb * sizeof(int)); memset(buck, -1, (size_t)nb * sizeof(int));
    DedupEnt *ents = (DedupEnt *)malloc((size_t)(n->n_topo + 1) * sizeof(DedupEnt));
    int ne = 0, m = nb - 1;
    int *remap_u = (int *)malloc((size_t)n->n_w * sizeof(int));
    uint8_t *remap_inv = (uint8_t *)calloc((size_t)n->n_w, 1);
    memset(remap_u, -1, (size_t)n->n_w * sizeof(int));
    int any = 0;

    /* Pass A: register POs first, then non-POs */
    for (int phase = 0; phase < 2; phase++) {
        for (int i = 0; i < n->n_topo; i++) {
            int u = n->topo[i];
            if ((phase == 0 && !n->is_po[u]) || (phase == 1 && n->is_po[u])) continue;
            int k = n->k[u]; if (k < 2) continue;
            int ord[6]; for (int j = 0; j < k; j++) ord[j] = j;
            const int *fi = n->ins + (size_t)u * 6;
            for (int a = 0; a < k; a++) for (int b = a + 1; b < k; b++)
                if (fi[ord[b]] < fi[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
            int sins[6] = {0}; for (int j = 0; j < k; j++) sins[j] = fi[ord[j]];
            uint64_t tt = n->tt[u], stt = 0ULL;
            int sorted_already = 1; for (int j = 0; j < k; j++) if (ord[j] != j) sorted_already = 0;
            if (sorted_already) stt = tt;
            else {
                for (int mn = 0; mn < (1 << k); mn++) {
                    int mo = 0; for (int np = 0; np < k; np++) if ((mn >> np) & 1) mo |= (1 << ord[np]);
                    if ((tt >> mo) & 1ULL) stt |= (1ULL << mn);
                }
            }
            uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
            uint64_t it = (~stt) & fm;
            uint64_t ctt = (it < stt) ? it : stt;
            int fl = (it < stt) ? 1 : 0;

            uint64_t h = ctt * 0x9e3779b97f4a7c15ULL ^ (uint64_t)k;
            for (int j = 0; j < k; j++) h = h * 1315423911ULL ^ (uint64_t)sins[j];
            int b = (int)(h & (uint64_t)m);
            int found = -1;
            for (int ei = buck[b]; ei >= 0; ei = ents[ei].next) {
                if (ents[ei].k == k && ents[ei].ctt == ctt && memcmp(ents[ei].sins, sins, (size_t)k * sizeof(int)) == 0) { found = ei; break; }
            }
            if (found >= 0) {
                if (!n->is_po[u] && ents[found].rep_u != u) {
                    remap_u[u] = ents[found].rep_u;
                    remap_inv[u] = (uint8_t)(fl ^ ents[found].rep_fl);
                    any = 1;
                }
            } else {
                ents[ne].k = k; memcpy(ents[ne].sins, sins, 6 * sizeof(int));
                ents[ne].ctt = ctt; ents[ne].rep_u = u; ents[ne].rep_fl = fl;
                ents[ne].next = buck[b]; buck[b] = ne++;
            }
        }
    }
    if (any) {
        for (int i = 0; i < n->n_topo; i++) {
            int u = n->topo[i], k = n->k[u]; int *fi = n->ins + (size_t)u * 6;
            int hit = 0; uint64_t tt = n->tt[u];
            for (int j = 0; j < k; j++) {
                int x = fi[j];
                if (remap_u[x] >= 0) { fi[j] = remap_u[x]; if (remap_inv[x]) tt = tt_invert_pin(k, tt, j); hit = 1; }
            }
            if (hit) { n->tt[u] = tt; simplify_node_local(n, u); }
        }
    }
    free(buck); free(ents); free(remap_u); free(remap_inv);
    return any;
}

static void cnet_absorb_and_refresh(CNet *n) {
    for (int pass = 0; pass < 4; pass++) {
        cnet_rebuild_topo_and_fo(n);
        int changed = 0;
        for (int i = 0; i < n->n_topo; i++) {
            int u = n->topo[i], ok = n->k[u]; uint64_t ott = n->tt[u];
            simplify_node_local(n, u); if (n->k[u] != ok || n->tt[u] != ott) changed = 1;
        }
        int *po_redir = (int *)malloc((size_t)n->n_w * sizeof(int)); memset(po_redir, -1, (size_t)n->n_w * sizeof(int));
        int any_po = 0;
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
                int u = n->topo[i]; if (po_redir[u] >= 0) continue;
                int *fi = n->ins + (size_t)u * 6, hit = 0;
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
                if (!hit) continue;
                uint64_t tt = n->tt[u];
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

static int in_arr_int(const int *a, int len, int v) { for (int i = 0; i < len; i++) if (a[i] == v) return i; return -1; }

/* ---------- Pass 1 (Pure C11!): Zero-SAT Local SDC (L<=14) + Forward Reconvergent-Diamond ODC (W<=14) ---------- */
static uint64_t compute_local_sdc64_c(const CNet *n, int u, int max_leaves) {
    int k = n->k[u];
    uint64_t full_m = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
    int cut[32], nc = 0, inter[32], ni_c = 0;
    const int *fids = n->ins + (size_t)u * 6;
    for (int j = 0; j < k; j++) cut[nc++] = fids[j];
    for (int step = 0; step < 8 && ni_c < 20; step++) {
        int bv = -1, bd = 999;
        for (int i = 0; i < nc; i++) {
            int v = cut[i];
            if (n->is_pi[v] || !n->defined[v] || n->k[v] < 2) continue;
            int add = 0;
            for (int j = 0; j < n->k[v]; j++) if (in_arr_int(cut, nc, n->ins[(size_t)v*6+j]) < 0) add++;
            int nlen = nc - 1 + add;
            if (nlen <= max_leaves && (nlen - nc) < bd) { bd = nlen - nc; bv = v; }
        }
        if (bv < 0) break;
        int pos = in_arr_int(cut, nc, bv);
        cut[pos] = cut[--nc];
        for (int j = 0; j < n->k[bv]; j++) { int f = n->ins[(size_t)bv*6+j]; if (in_arr_int(cut, nc, f) < 0) cut[nc++] = f; }
        inter[ni_c++] = bv;
    }
    if (ni_c == 0) return full_m;
    /* Collect exact subgraph down to cut */
    int sub[64], ns = 0, stk[64], sp = 0;
    for (int j = 0; j < k; j++) if (in_arr_int(cut, nc, fids[j]) < 0 && !n->is_pi[fids[j]] && in_arr_int(stk, sp, fids[j]) < 0) stk[sp++] = fids[j];
    while (sp > 0) {
        int v = stk[--sp];
        if (in_arr_int(sub, ns, v) >= 0) continue;
        if (ns >= 60) return full_m;
        sub[ns++] = v;
        for (int j = 0; j < n->k[v]; j++) {
            int f = n->ins[(size_t)v*6+j];
            if (!n->is_pi[f] && in_arr_int(cut, nc, f) < 0 && in_arr_int(sub, ns, f) < 0 && sp < 60) stk[sp++] = f;
        }
    }
    if (ns == 0) return full_m;
    /* Topo sort sub */
    for (int a = 0; a < ns; a++) for (int b = a + 1; b < ns; b++)
        if (n->topo_pos[sub[b]] < n->topo_pos[sub[a]]) { int t = sub[a]; sub[a] = sub[b]; sub[b] = t; }
    int fk[64], fi[64*6], yloc[6]; uint64_t ftt[64];
    for (int i = 0; i < ns; i++) {
        int v = sub[i]; fk[i] = n->k[v]; ftt[i] = n->tt[v];
        for (int j = 0; j < fk[i]; j++) {
            int f = n->ins[(size_t)v*6+j]; int p = in_arr_int(cut, nc, f);
            fi[i*6+j] = (p >= 0) ? p : (nc + in_arr_int(sub, ns, f));
        }
    }
    for (int j = 0; j < k; j++) {
        int p = in_arr_int(cut, nc, fids[j]);
        yloc[j] = (p >= 0) ? p : (nc + in_arr_int(sub, ns, fids[j]));
    }
    int nw = (nc >= 6) ? (1 << (nc - 6)) : 1;
    uint64_t *ot = (uint64_t *)calloc((size_t)k * nw, sizeof(uint64_t));
    atg_eval_box_truth_tables(nc, ns, fk, fi, ftt, k, yloc, ot);
    uint64_t sdc = probe4_exact_local_sdc64(nc, k, ot);
    free(ot);
    return sdc;
}

static uint64_t compute_reconv_odc64_c(const CNet *n, int v, int max_w) {
    int kv = n->k[v]; uint64_t fm = (kv == 6) ? ~0ULL : ((1ULL << (1 << kv)) - 1ULL);
    if (n->is_po[v]) return fm;
    int fo0 = n->fo_off[v], fo1 = n->fo_off[v + 1], nfo = fo1 - fo0;
    if (nfo <= 0 || nfo > 8) return fm;
    int win[20], nw = 0;
    for (int e = fo0; e < fo1; e++) { int u = n->fo_list[e]; if (in_arr_int(win, nw, u) < 0 && nw < 16) win[nw++] = u; }
    /* Add reconvergent depth-2 nodes fed by >= 2 nodes in win (or single child if nfo==1) */
    int c2[64], c2_cnt[64], nc2 = 0;
    for (int i = 0; i < nw; i++) {
        int u = win[i];
        for (int e = n->fo_off[u]; e < n->fo_off[u + 1]; e++) {
            int w = n->fo_list[e];
            if (in_arr_int(win, nw, w) >= 0) continue;
            int p = in_arr_int(c2, nc2, w);
            if (p >= 0) c2_cnt[p]++;
            else if (nc2 < 64) { c2[nc2] = w; c2_cnt[nc2] = 1; nc2++; }
        }
    }
    int orig_nw = nw;
    for (int i = 0; i < nc2 && nw < 14; i++) if (c2_cnt[i] >= 2 || nfo == 1) win[nw++] = c2[i];

    /* Build external cut X_d (v fanins first!) */
    int Xd[32], W = 0;
    for (int j = 0; j < kv; j++) Xd[W++] = n->ins[(size_t)v*6+j];
    for (int i = 0; i < nw; i++) {
        int u = win[i];
        for (int j = 0; j < n->k[u]; j++) {
            int f = n->ins[(size_t)u*6+j];
            if (f != v && in_arr_int(win, nw, f) < 0 && in_arr_int(Xd, W, f) < 0 && W < 30) Xd[W++] = f;
        }
    }
    if (W > max_w) {
        /* Fallback to depth-1 fanouts */
        nw = orig_nw; W = 0;
        for (int j = 0; j < kv; j++) Xd[W++] = n->ins[(size_t)v*6+j];
        for (int i = 0; i < nw; i++) {
            int u = win[i];
            for (int j = 0; j < n->k[u]; j++) {
                int f = n->ins[(size_t)u*6+j];
                if (f != v && in_arr_int(win, nw, f) < 0 && in_arr_int(Xd, W, f) < 0 && W < 30) Xd[W++] = f;
            }
        }
        if (W > max_w) return fm;
    }
    for (int a = 0; a < nw; a++) for (int b = a + 1; b < nw; b++)
        if (n->topo_pos[win[b]] < n->topo_pos[win[a]]) { int t = win[a]; win[a] = win[b]; win[b] = t; }

    int fk[20], fi[20*6], esc[20], n_esc = 0; uint64_t ftt[20];
    fk[0] = kv; ftt[0] = n->tt[v]; for (int j = 0; j < kv; j++) fi[j] = j;
    for (int i = 0; i < nw; i++) {
        int u = win[i]; fk[1+i] = n->k[u]; ftt[1+i] = n->tt[u];
        for (int j = 0; j < fk[1+i]; j++) {
            int f = n->ins[(size_t)u*6+j];
            if (f == v) fi[(1+i)*6+j] = W;
            else { int p = in_arr_int(Xd, W, f); fi[(1+i)*6+j] = (p >= 0) ? p : (W + 1 + in_arr_int(win, nw, f)); }
        }
        int is_e = n->is_po[u] ? 1 : 0;
        if (!is_e) for (int e = n->fo_off[u]; e < n->fo_off[u+1]; e++) if (in_arr_int(win, nw, n->fo_list[e]) < 0) { is_e = 1; break; }
        if (is_e) esc[n_esc++] = W + 1 + i;
    }
    if (n_esc == 0) return 0ULL;
    return trackA_exact_local_reconv_odc64(W, kv, nw, fk, fi, ftt, n_esc, esc);
}

static void pass1_zerosat_care_fold_c(CNet *n, int *out_elims, int *out_pins) {
    cnet_absorb_and_refresh(n);
    uint8_t *touched = (uint8_t *)calloc((size_t)(n->n_w + 16), 1);
    int elims = 0, pins_shed = 0;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i], k = n->k[u]; if (k < 2) continue;
        uint64_t fm = (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
        uint64_t sdc = compute_local_sdc64_c(n, u, 14);
        uint64_t odc = (!touched[u]) ? compute_reconv_odc64_c(n, u, 14) : fm;
        uint64_t care = sdc & odc;
        if (care == fm) continue;
        uint64_t tt = n->tt[u], s0 = (~tt) & care, s1 = tt & care;
        int mark_tfo = (odc != fm);
        if (!s0 || !s1) {
            n->k[u] = 0; n->tt[u] = s1 ? 1ULL : 0ULL; elims++;
        } else {
            int kept = (1 << k) - 1; uint64_t c0 = s0, c1 = s1;
            for (int j = 0; j < k; j++) {
                uint64_t mlo = 0ULL; for (int a = 0; a < (1 << k); a++) if (!((a >> j) & 1)) mlo |= (1ULL << a);
                int sh = 1 << j;
                uint64_t f0 = ((c0 & mlo) << sh) | ((c0 & ~mlo) >> sh);
                if (!(f0 & c1)) {
                    uint64_t f1 = ((c1 & mlo) << sh) | ((c1 & ~mlo) >> sh);
                    c0 |= f0; c1 |= f1; kept &= ~(1 << j);
                }
            }
            int nk = __builtin_popcount((unsigned)kept);
            if (nk < k) {
                int pins[6], np = 0, nins[6];
                for (int j = 0; j < k; j++) if ((kept >> j) & 1) { pins[np] = j; nins[np] = n->ins[(size_t)u*6+j]; np++; }
                uint64_t ntt = 0ULL;
                for (int a = 0; a < (1 << k); a++) {
                    if (!((care >> a) & 1ULL)) continue;
                    int idx = 0; for (int pi = 0; pi < np; pi++) if ((a >> pins[pi]) & 1) idx |= (1 << pi);
                    if ((tt >> a) & 1ULL) ntt |= (1ULL << idx);
                }
                n->k[u] = np; for (int j = 0; j < np; j++) n->ins[(size_t)u*6+j] = nins[j]; n->tt[u] = ntt;
                if (np <= 1) elims++; else pins_shed += (k - np);
            } else mark_tfo = 0;
        }
        if (mark_tfo) {
            for (int e = n->fo_off[u]; e < n->fo_off[u+1]; e++) {
                int fo = n->fo_list[e]; touched[fo] = 1;
                for (int j = 0; j < n->k[fo]; j++) touched[n->ins[(size_t)fo*6+j]] = 1;
                for (int e2 = n->fo_off[fo]; e2 < n->fo_off[fo+1]; e2++) {
                    int fo2 = n->fo_list[e2]; touched[fo2] = 1;
                    for (int j = 0; j < n->k[fo2]; j++) touched[n->ins[(size_t)fo2*6+j]] = 1;
                }
            }
        }
    }
    free(touched);
    *out_elims += elims; *out_pins += pins_shed;
    cnet_absorb_and_refresh(n);
}

/* Compute exact Zero-SAT local box SDC (L<=14) for a cut X (K<=12) inside worker thread! */
static int compute_box_sdc12_c(const CNet *n, const int *X, int K, uint64_t *out_sdc) {
    if (K > 12) return 0;
    int cut[32], nc = K, ni_c = 0;
    memcpy(cut, X, (size_t)K * sizeof(int));
    for (int st = 0; st < 8 && ni_c < 20; st++) {
        int bv = -1, bd = 999;
        for (int i = 0; i < nc; i++) {
            int v = cut[i]; if (n->is_pi[v] || !n->defined[v] || n->k[v] < 2) continue;
            int add = 0; for (int j = 0; j < n->k[v]; j++) if (in_arr_int(cut, nc, n->ins[(size_t)v*6+j]) < 0) add++;
            int nlen = nc - 1 + add;
            if (nlen <= 14 && (nlen - nc) < bd) { bd = nlen - nc; bv = v; }
        }
        if (bv < 0) break;
        int pos = in_arr_int(cut, nc, bv); cut[pos] = cut[--nc];
        for (int j = 0; j < n->k[bv]; j++) { int f = n->ins[(size_t)bv*6+j]; if (in_arr_int(cut, nc, f) < 0) cut[nc++] = f; }
        ni_c++;
    }
    if (ni_c == 0) return 0;
    int sub[64], ns = 0, stk[64], sp = 0;
    for (int i = 0; i < K; i++) if (in_arr_int(cut, nc, X[i]) < 0 && !n->is_pi[X[i]] && in_arr_int(stk, sp, X[i]) < 0) stk[sp++] = X[i];
    while (sp > 0) {
        int v = stk[--sp]; if (in_arr_int(sub, ns, v) >= 0) continue;
        if (ns >= 60) return 0;
        sub[ns++] = v;
        for (int j = 0; j < n->k[v]; j++) { int f = n->ins[(size_t)v*6+j]; if (!n->is_pi[f] && in_arr_int(cut, nc, f) < 0 && in_arr_int(sub, ns, f) < 0 && sp < 60) stk[sp++] = f; }
    }
    if (ns == 0) return 0;
    for (int a = 0; a < ns; a++) for (int b = a + 1; b < ns; b++)
        if (n->topo_pos[sub[b]] < n->topo_pos[sub[a]]) { int t = sub[a]; sub[a] = sub[b]; sub[b] = t; }
    int fk[64], fi[64*6], xloc[12]; uint64_t ftt[64];
    for (int i = 0; i < ns; i++) {
        int v = sub[i]; fk[i] = n->k[v]; ftt[i] = n->tt[v];
        for (int j = 0; j < fk[i]; j++) { int f = n->ins[(size_t)v*6+j]; int p = in_arr_int(cut, nc, f); fi[i*6+j] = (p >= 0) ? p : (nc + in_arr_int(sub, ns, f)); }
    }
    for (int i = 0; i < K; i++) { int p = in_arr_int(cut, nc, X[i]); xloc[i] = (p >= 0) ? p : (nc + in_arr_int(sub, ns, X[i])); }
    trackA_exact_box_sdc(nc, K, ns, fk, fi, ftt, xloc, out_sdc);
    return 1;
}

typedef struct { int valid, gain, K, M, n_int; int X[16], Y[6], I_int[18]; int ng, gk[32], gins[32*6]; uint64_t gtt[32]; int ysig[6], yinv[6]; } BoxSol;
typedef struct { const CNet *net; const int *seeds; int n_seeds, tid, n_threads, max_k, enforce_depth; BoxSol *sols; int n_sols, cap_sols; } WorkerArg;

static int check_convex_fast(const CNet *net, const int *box, int nb, const int *Y, int M) {
    int mp = -1; for (int i = 0; i < nb; i++) if (net->topo_pos[box[i]] > mp) mp = net->topo_pos[box[i]];
    int stk[128], sp = 0, vis[128], nv = 0;
    for (int m = 0; m < M; m++) {
        int y = Y[m];
        for (int e = net->fo_off[y]; e < net->fo_off[y+1]; e++) {
            int fo = net->fo_list[e]; if (in_arr_int(box, nb, fo) >= 0) continue;
            if (net->topo_pos[fo] <= mp && in_arr_int(vis, nv, fo) < 0) { if (nv >= 128) return 0; vis[nv++] = fo; stk[sp++] = fo; }
        }
    }
    while (sp > 0) {
        int cur = stk[--sp];
        for (int e = net->fo_off[cur]; e < net->fo_off[cur+1]; e++) {
            int fo = net->fo_list[e]; if (in_arr_int(box, nb, fo) >= 0) return 0;
            if (net->topo_pos[fo] <= mp && in_arr_int(vis, nv, fo) < 0) { if (nv >= 128) return 0; vis[nv++] = fo; stk[sp++] = fo; }
        }
    }
    return 1;
}

static void *worker_solve_boxes(void *arg) {
    WorkerArg *wa = (WorkerArg *)arg; const CNet *net = wa->net;
    int max_k = wa->max_k, enf_d = wa->enforce_depth;
    wa->cap_sols = 256; wa->sols = (BoxSol *)malloc((size_t)wa->cap_sols * sizeof(BoxSol)); wa->n_sols = 0;
    uint64_t *on_raw = (uint64_t *)malloc(6 * 1024 * sizeof(uint64_t));
    uint64_t *off_tt = (uint64_t *)malloc(6 * 1024 * sizeof(uint64_t));
    uint64_t box_sdc[64];

    for (int si = wa->tid; si < wa->n_seeds; si += wa->n_threads) {
        int seed = wa->seeds[si]; if (net->k[seed] < 2) continue;
        int box[18], nb = 1; box[0] = seed; int X[24], nx = 0;
        for (int j = 0; j < net->k[seed]; j++) X[nx++] = net->ins[(size_t)seed*6+j];
        BoxSol best; best.valid = 0; best.gain = 0;

        for (int step = 0; step < 13 && nb < 16; step++) {
            int cands[128], nc = 0;
            for (int i = 0; i < nb; i++) {
                int u = box[i];
                for (int j = 0; j < net->k[u]; j++) { int f = net->ins[(size_t)u*6+j]; if (!net->is_pi[f] && net->defined[f] && net->k[f] >= 2 && in_arr_int(box, nb, f) < 0 && in_arr_int(cands, nc, f) < 0 && nc < 128) cands[nc++] = f; }
                for (int e = net->fo_off[u]; e < net->fo_off[u+1]; e++) { int fo = net->fo_list[e]; if (net->k[fo] >= 2 && in_arr_int(box, nb, fo) < 0 && in_arr_int(cands, nc, fo) < 0 && nc < 128) cands[nc++] = fo; }
            }
            int bc = -1, bsc = -1000000;
            for (int ci = 0; ci < nc; ci++) {
                int c = cands[ci], ck = net->k[c]; const int *cfi = net->ins + (size_t)c*6;
                int rem_c = (in_arr_int(X, nx, c) >= 0) ? 1 : 0, add_x = 0, in_b = 0;
                for (int j = 0; j < ck; j++) { int f = cfi[j]; if (in_arr_int(box, nb, f) >= 0) in_b++; else if (in_arr_int(X, nx, f) < 0) add_x++; }
                int nnx = nx - rem_c + add_x; if (nnx > max_k) continue;
                int out_b = 0, fo_out = net->is_po[c] ? 1 : 0;
                for (int e = net->fo_off[c]; e < net->fo_off[c+1]; e++) { if (in_arr_int(box, nb, net->fo_list[e]) >= 0) out_b++; else fo_out++; }
                int sc = -4*(nnx - nx) - 6*(fo_out > 0 ? 1 : 0) + 2*(in_b + out_b);
                if (sc > bsc) { bsc = sc; bc = c; }
            }
            if (bc < 0) break;
            box[nb++] = bc; nx = 0;
            for (int i = 0; i < nb; i++) { int u = box[i]; for (int j = 0; j < net->k[u]; j++) { int f = net->ins[(size_t)u*6+j]; if (in_arr_int(box, nb, f) < 0 && in_arr_int(X, nx, f) < 0) X[nx++] = f; } }
            if (nb < 3 || nx < 4 || nx > max_k) continue;
            int Y[18], M = 0;
            for (int i = 0; i < nb; i++) {
                int u = box[i], esc = net->is_po[u] ? 1 : 0;
                if (!esc) for (int e = net->fo_off[u]; e < net->fo_off[u+1]; e++) if (in_arr_int(box, nb, net->fo_list[e]) < 0) { esc = 1; break; }
                if (esc) Y[M++] = u;
            }
            if (M < 1 || M > 6 || nb <= M) continue;
            if (!check_convex_fast(net, box, nb, Y, M)) continue;

            int it[18]; memcpy(it, box, (size_t)nb * sizeof(int));
            for (int i = 0; i < nb; i++) for (int j = i + 1; j < nb; j++) if (net->topo_pos[it[j]] < net->topo_pos[it[i]]) { int t = it[i]; it[i] = it[j]; it[j] = t; }
            int fk[18], fi[18*6], yloc[6]; uint64_t ftt[18];
            for (int i = 0; i < nb; i++) {
                int u = it[i]; fk[i] = net->k[u]; ftt[i] = net->tt[u];
                for (int j = 0; j < fk[i]; j++) { int f = net->ins[(size_t)u*6+j]; int p = in_arr_int(X, nx, f); fi[i*6+j] = (p >= 0) ? p : (nx + in_arr_int(it, nb, f)); }
            }
            for (int m = 0; m < M; m++) yloc[m] = nx + in_arr_int(it, nb, Y[m]);
            int nw = (nx >= 6) ? (1 << (nx - 6)) : 1;
            atg_eval_box_truth_tables(nx, nb, fk, fi, ftt, M, yloc, on_raw);

            /* Apply Zero-SAT Exact Local Box SDC (L<=14) for K <= 12!! */
            int has_sdc = compute_box_sdc12_c(net, X, nx, box_sdc);
            if (has_sdc) {
                for (int m = 0; m < M; m++) {
                    for (int w = 0; w < nw; w++) {
                        uint64_t sd = box_sdc[w];
                        off_tt[(size_t)m*nw + w] = (~on_raw[(size_t)m*nw + w]) & sd;
                        on_raw[(size_t)m*nw + w] &= sd;
                    }
                }
            } else {
                for (int i = 0; i < M * nw; i++) off_tt[i] = ~on_raw[i];
                if (nx < 6) { uint64_t vm = (1ULL << (1 << nx)) - 1ULL; for (int m = 0; m < M; m++) { on_raw[m] &= vm; off_tt[m] &= vm; } }
            }

            int in_arr[16], out_req[6]; uint8_t allow_inv[6];
            for (int i = 0; i < nx; i++) in_arr[i] = net->arr[X[i]];
            for (int m = 0; m < M; m++) { out_req[m] = enf_d ? net->arr[Y[m]] : net->req[Y[m]]; allow_inv[m] = net->is_po[Y[m]] ? 0 : 1; }
            int ng = 0, ogk[64], ogi[64*6], oys[6], oyi[6]; uint64_t ogtt[64];
            if (atg_resynth_multi_output_box(nx, in_arr, M, on_raw, off_tt, out_req, allow_inv, enf_d ? 0 : 1, nb - 1, &ng, ogk, ogi, ogtt, oys, oyi)) {
                int gain = nb - ng;
                if (gain > best.gain && ng <= 32) {
                    int dep_ok = 1;
                    if (enf_d) {
                        int ga[32];
                        for (int g = 0; g < ng; g++) {
                            int mx = 0; for (int j = 0; j < ogk[g]; j++) { int idx = ogi[g*6+j]; int a = (idx < nx) ? in_arr[idx] : ga[idx - nx]; if (a > mx) mx = a; }
                            ga[g] = (ogk[g] >= 2) ? (1 + mx) : mx;
                        }
                        for (int m = 0; m < M; m++) { int ys = oys[m]; int ya = (ys < 0) ? 0 : ((ys < nx) ? in_arr[ys] : ga[ys - nx]); if (ya > net->arr[Y[m]]) { dep_ok = 0; break; } }
                    }
                    if (dep_ok) {
                        best.valid = 1; best.gain = gain; best.K = nx; best.M = M; best.n_int = nb;
                        memcpy(best.X, X, (size_t)nx*sizeof(int)); memcpy(best.Y, Y, (size_t)M*sizeof(int)); memcpy(best.I_int, it, (size_t)nb*sizeof(int));
                        best.ng = ng; memcpy(best.gk, ogk, (size_t)ng*sizeof(int)); memcpy(best.gins, ogi, (size_t)ng*6*sizeof(int));
                        memcpy(best.gtt, ogtt, (size_t)ng*sizeof(uint64_t)); memcpy(best.ysig, oys, (size_t)M*sizeof(int)); memcpy(best.yinv, oyi, (size_t)M*sizeof(int));
                        if (gain >= 2) break;
                    }
                }
            }
        }
        if (best.valid) {
            if (wa->n_sols >= wa->cap_sols) { wa->cap_sols *= 2; wa->sols = (BoxSol *)realloc(wa->sols, (size_t)wa->cap_sols * sizeof(BoxSol)); }
            wa->sols[wa->n_sols++] = best;
        }
    }
    free(on_raw); free(off_tt); return NULL;
}


/* Exact live-DAG cycle guard: returns 1 iff no y in b->Y is in the live TFI of any x in b->X! */
static int box_is_live_acyclic(const CNet *n, const BoxSol *b) {
    uint8_t *vis = (uint8_t *)calloc((size_t)(n->n_w + 16), 1);
    int *stk = (int *)malloc((size_t)(n->n_w + 16) * sizeof(int));
    int sp = 0;
    for (int i = 0; i < b->K; i++) {
        int x = b->X[i];
        if (!vis[x]) { vis[x] = 1; stk[sp++] = x; }
    }
    int ok = 1;
    while (sp > 0 && ok) {
        int u = stk[--sp];
        for (int m = 0; m < b->M; m++) if (u == b->Y[m]) { ok = 0; break; }
        if (!ok || n->is_pi[u] || !n->defined[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int f = n->ins[(size_t)u * 6 + j];
            if (f >= 0 && f < n->n_w && !vis[f]) { vis[f] = 1; stk[sp++] = f; }
        }
    }
    free(vis); free(stk);
    return ok;
}

static int cmp_sol_desc(const void *a, const void *b) { return ((const BoxSol *)b)->gain - ((const BoxSol *)a)->gain; }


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
                uint64_t off_t = (~tt) & fm;
                isop_rec6(k, off_t, off_t, k - 1, c_off, &n_off);
                int use_off = (n_off < n_on);
                Cube6 *cs = use_off ? c_off : c_on;
                int nc = use_off ? n_off : n_on;
                char out_ch = use_off ? '0' : '1';
                char pat[8]; pat[k] = '\0';
                for (int ci = 0; ci < nc; ci++) {
                    for (int j = 0; j < k; j++) pat[j] = (cs[ci].lit[j] == 2) ? '-' : (cs[ci].lit[j] ? '1' : '0');
                    fprintf(fp, "%s %c\n", pat, out_ch);
                }
            }
        }
    }
    fprintf(fp, ".end\n"); fclose(fp);
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL, *mode = "size";
    int rounds = 4, max_k = 14, n_threads = 2, max_seeds = 8000;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode = argv[++i];
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--max-k") == 0 && i + 1 < argc) max_k = atoi(argv[++i]);
        else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (strcmp(argv[i], "--seeds") == 0 && i + 1 < argc) max_seeds = atoi(argv[++i]);
    }
    if (!in_p || !out_p) return 1;
    double t0 = wall_sec();
    CNet net; if (!cnet_read_blif(&net, in_p)) return 1;
    cnet_absorb_and_refresh(&net);
    int orig_lut = net.lut_count, orig_lev = net.max_level;
    trackC_set_nondisjoint(1);
    int enf_d = (strcmp(mode, "depth") == 0) ? 1 : 0;
    int p1_elims = 0, p1_pins = 0, tot_boxes = 0;

    for (int r = 0; r < rounds; r++) {
        int prev_lut = net.lut_count;
        if (net.lut_count <= 40000) pass1_zerosat_care_fold_c(&net, &p1_elims, &p1_pins);

        int *seeds = (int *)malloc((size_t)(net.n_topo + 1) * sizeof(int)), ns = 0;
        for (int i = 0; i < net.n_topo; i++) if (net.k[net.topo[i]] >= 2) seeds[ns++] = net.topo[i];
        if (ns > max_seeds) {
            int *sub = (int *)malloc((size_t)max_seeds * sizeof(int));
            uint64_t rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(r + 1);
            for (int i = 0; i < max_seeds; i++) { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; sub[i] = seeds[(size_t)((rng >> 16) % (uint64_t)ns)]; }
            free(seeds); seeds = sub; ns = max_seeds;
        }
        WorkerArg *wa = (WorkerArg *)calloc((size_t)n_threads, sizeof(WorkerArg));
        pthread_t *ths = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
        for (int t = 0; t < n_threads; t++) {
            wa[t].net = &net; wa[t].seeds = seeds; wa[t].n_seeds = ns; wa[t].tid = t; wa[t].n_threads = n_threads;
            wa[t].max_k = max_k; wa[t].enforce_depth = enf_d;
            pthread_create(&ths[t], NULL, worker_solve_boxes, &wa[t]);
        }
        int tot_s = 0; for (int t = 0; t < n_threads; t++) { pthread_join(ths[t], NULL); tot_s += wa[t].n_sols; }
        BoxSol *all = (BoxSol *)malloc((size_t)(tot_s + 1) * sizeof(BoxSol)); int pos = 0;
        for (int t = 0; t < n_threads; t++) { memcpy(all + pos, wa[t].sols, (size_t)wa[t].n_sols * sizeof(BoxSol)); pos += wa[t].n_sols; free(wa[t].sols); }
        free(wa); free(ths); free(seeds);

        qsort(all, (size_t)tot_s, sizeof(BoxSol), cmp_sol_desc);
        uint8_t *locked = (uint8_t *)calloc((size_t)(net.n_w + 16), 1);
        int applied = 0;
        for (int i = 0; i < tot_s; i++) {
            BoxSol *b = &all[i]; int clash = 0;
            for (int j = 0; j < b->n_int; j++) if (locked[b->I_int[j]]) { clash = 1; break; }
            for (int j = 0; j < b->K && !clash; j++) if (locked[b->X[j]]) { clash = 1; break; }
            if (clash) continue;
            if (!box_is_live_acyclic(&net, b)) continue;
            for (int j = 0; j < b->n_int; j++) locked[b->I_int[j]] = 1;
            for (int j = 0; j < b->K; j++) locked[b->X[j]] = 1;
            int gids[32];
            for (int g = 0; g < b->ng; g++) {
                int gid = cnet_alloc_anon(&net); gids[g] = gid; net.defined[gid] = 1; net.k[gid] = b->gk[g]; net.tt[gid] = b->gtt[g];
                for (int j = 0; j < b->gk[g]; j++) { int idx = b->gins[g*6+j]; net.ins[(size_t)gid*6+j] = (idx < b->K) ? b->X[idx] : gids[idx - b->K]; }
            }
            for (int m = 0; m < b->M; m++) {
                int y = b->Y[m], ys = b->ysig[m], yi = b->yinv[m];
                if (ys == -1) { net.k[y] = 0; net.tt[y] = 0ULL; }
                else if (ys == -2) { net.k[y] = 0; net.tt[y] = 1ULL; }
                else { int src = (ys < b->K) ? b->X[ys] : gids[ys - b->K]; net.k[y] = 1; net.ins[(size_t)y*6] = src; net.tt[y] = yi ? 1ULL : 2ULL; }
            }
            applied++;
        }
        free(all); free(locked); tot_boxes += applied;
        cnet_absorb_and_refresh(&net);
        if (net.lut_count >= prev_lut) break;
    }

    cnet_write_blif(&net, out_p);
    double dt = wall_sec() - t0;
    const char *base = strrchr(in_p, '/'); base = base ? (base + 1) : in_p;
    printf("C11v2 %-22s | %5s | %6d/%4dL -> %6d/%4dL (dLUT=%+5d, dLev=%+3d) | P1(e=%3d,p=%4d) Box=%3d | %.2fs\n",
           base, mode, orig_lut, orig_lev, net.lut_count, net.max_level,
           net.lut_count - orig_lut, net.max_level - orig_lev, p1_elims, p1_pins, tot_boxes, dt);
    return 0;
}
