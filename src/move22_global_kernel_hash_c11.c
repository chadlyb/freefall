/*
 * move22_global_kernel_hash_c11.c — Move 22: Zero-Fanout-Cap O(N) Global (B, h(B)) Kernel Clustering
 * ===================================================================================================
 * Directly addresses the high-fanout hub blind spot of Move 24 & Move 17 (which skip anchors with
 * fo > 128 — blinding them on div_depth's fo=1577 hubs, sqrt_depth, hyp_depth, log2_depth, twenty*!):
 *   - In a single O(N) pass, for EVERY LUT u (k[u] >= 4) and EVERY subset B of size nb in {2, 3, 4}
 *     of fi(u) that factors as a 1-bit canonical kernel h(B) (with h(0) == 0):
 *       Hashes (nb, sorted B[0..nb-1], canonical htt) into ONE global hash table — ZERO fanout cap!
 *   - Groups ALL sibling LUTs sharing the EXACT same (B, h(B)) regardless of fanout (even fo=2000!)
 *   - For each bucket with |group| >= 2 (prioritized by highest total absorptions, then largest group):
 *       1. Counts immediate fo==1 child absorptions AND fo==1 parent absorptions unlocked by
 *          extracting w_new = h(B).
 *       2. Commits if tot_abs >= 2 (STRICT -1..-4 LUT-6 WIN!) or (allow_neutral && tot_abs == 1
 *          && active_ng >= 3, saving >= 3..10 edges!).
 *   - Strictly depth-safe in `--mode depth` (burns_slack -> immediate rebuild so dLev <= 0 guaranteed!).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <time.h>

#define KHT_SZ (1 << 21)
#define KHT_MK (KHT_SZ - 1)

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    char **names; int count, cap;
    int *ht, ht_cap;
} StrTab;

static uint32_t str_hash(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) { h ^= (uint8_t)*s++; h *= 16777619u; }
    return h;
}
static void stab_init(StrTab *t) {
    t->count = 0; t->cap = 4096;
    t->names = (char **)malloc((size_t)t->cap * sizeof(char *));
    t->ht_cap = 16384;
    t->ht = (int *)malloc((size_t)t->ht_cap * sizeof(int));
    memset(t->ht, -1, (size_t)t->ht_cap * sizeof(int));
}
static void stab_free(StrTab *t) {
    for (int i = 0; i < t->count; i++) free(t->names[i]);
    free(t->names); free(t->ht);
}
static void stab_rehash(StrTab *t, int nc) {
    free(t->ht); t->ht_cap = nc;
    t->ht = (int *)malloc((size_t)nc * sizeof(int));
    memset(t->ht, -1, (size_t)nc * sizeof(int));
    int mask = nc - 1;
    for (int i = 0; i < t->count; i++) {
        uint32_t h = str_hash(t->names[i]) & (uint32_t)mask;
        while (t->ht[h] != -1) h = (h + 1) & (uint32_t)mask;
        t->ht[h] = i;
    }
}
static int stab_get(StrTab *t, const char *s) {
    if (t->count * 2 >= t->ht_cap) stab_rehash(t, t->ht_cap * 2);
    int mask = t->ht_cap - 1;
    uint32_t h = str_hash(s) & (uint32_t)mask;
    while (t->ht[h] != -1) {
        if (strcmp(t->names[t->ht[h]], s) == 0) return t->ht[h];
        h = (h + 1) & (uint32_t)mask;
    }
    if (t->count >= t->cap) {
        t->cap *= 2;
        t->names = (char **)realloc(t->names, (size_t)t->cap * sizeof(char *));
    }
    int id = t->count++;
    t->names[id] = strdup(s);
    t->ht[h] = id;
    return id;
}

typedef struct {
    char model[256];
    StrTab stab;
    int cap, new_idx;
    int *pis, n_pi, pi_cap;
    int *pos, n_po, po_cap;
    uint8_t *is_pi, *is_po, *has_lut;
    int *k, *ins;
    uint64_t *tt;
    int *fo, *fo_off, *fo_list;
    int *topo, n_topo;
    int *arr, *req, max_lev;
} CNet;

static void cnet_ensure(CNet *n, int need) {
    if (need <= n->cap) return;
    int old = n->cap, nc = old ? old : 4096;
    while (nc < need) nc *= 2;
    n->is_pi   = (uint8_t *)realloc(n->is_pi, (size_t)nc);
    n->is_po   = (uint8_t *)realloc(n->is_po, (size_t)nc);
    n->has_lut = (uint8_t *)realloc(n->has_lut, (size_t)nc);
    n->k       = (int *)realloc(n->k, (size_t)nc * sizeof(int));
    n->ins     = (int *)realloc(n->ins, (size_t)nc * 6 * sizeof(int));
    n->tt      = (uint64_t *)realloc(n->tt, (size_t)nc * sizeof(uint64_t));
    n->fo      = (int *)realloc(n->fo, (size_t)nc * sizeof(int));
    n->topo    = (int *)realloc(n->topo, (size_t)nc * sizeof(int));
    n->arr     = (int *)realloc(n->arr, (size_t)nc * sizeof(int));
    n->req     = (int *)realloc(n->req, (size_t)nc * sizeof(int));
    memset(n->is_pi + old, 0, (size_t)(nc - old));
    memset(n->is_po + old, 0, (size_t)(nc - old));
    memset(n->has_lut + old, 0, (size_t)(nc - old));
    memset(n->k + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->tt + old, 0, (size_t)(nc - old) * sizeof(uint64_t));
    memset(n->fo + old, 0, (size_t)(nc - old) * sizeof(int));
    n->cap = nc;
}
static void cnet_init(CNet *n) {
    memset(n, 0, sizeof(*n));
    strcpy(n->model, "top");
    stab_init(&n->stab);
    cnet_ensure(n, 4096);
    n->pi_cap = 1024; n->pis = (int *)malloc((size_t)n->pi_cap * sizeof(int));
    n->po_cap = 1024; n->pos = (int *)malloc((size_t)n->po_cap * sizeof(int));
}
static void cnet_free(CNet *n) {
    stab_free(&n->stab);
    free(n->pis); free(n->pos); free(n->is_pi); free(n->is_po); free(n->has_lut);
    free(n->k); free(n->ins); free(n->tt); free(n->fo);
    free(n->fo_off); free(n->fo_list); free(n->topo);
    free(n->arr); free(n->req);
}
static int cnet_wire(CNet *n, const char *s) {
    int id = stab_get(&n->stab, s);
    cnet_ensure(n, id + 2);
    return id;
}
static int cnet_new_wire(CNet *n, const char *pfx) {
    char buf[64];
    while (1) {
        snprintf(buf, sizeof(buf), "%s_%d", pfx, n->new_idx++);
        int prev = n->stab.count;
        int id = cnet_wire(n, buf);
        if (n->stab.count > prev) return id;
    }
}

static int cnet_read_blif(CNet *n, const char *path) {
    FILE *fp = fopen(path, "r"); if (!fp) return -1;
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *raw = (char *)malloc((size_t)sz + 2);
    size_t nr = fread(raw, 1, (size_t)sz, fp); raw[nr] = '\0'; fclose(fp);
    char *clean = (char *)malloc(nr + 2);
    size_t ci = 0;
    for (size_t i = 0; i < nr; i++) {
        if (raw[i] == '\\' && i + 1 < nr && (raw[i+1] == '\n' || (raw[i+1] == '\r' && i + 2 < nr && raw[i+2] == '\n'))) {
            if (raw[i+1] == '\r') i += 2; else i += 1;
            clean[ci++] = ' ';
        } else clean[ci++] = raw[i];
    }
    clean[ci] = '\0'; free(raw);

    int cur_out = -1, cur_k = 0, cur_inv = 0;
    char *p = clean;
    while (*p) {
        char *eol = strchr(p, '\n'); if (eol) *eol = '\0';
        char *hash = strchr(p, '#'); if (hash) *hash = '\0';
        char *s = p; while (*s && isspace((unsigned char)*s)) s++;
        if (!*s) { if (!eol) break; p = eol + 1; continue; }
        if (*s == '.' && cur_out >= 0 && cur_inv) {
            uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
            n->tt[cur_out] = (~n->tt[cur_out]) & mask;
            cur_inv = 0;
        }
        if (strncmp(s, ".model ", 7) == 0) {
            char *t = strtok(s + 7, " \t\r"); if (t) strncpy(n->model, t, 255);
            cur_out = -1;
        } else if (strncmp(s, ".inputs", 7) == 0 && (s[7] == ' ' || s[7] == '\t' || s[7] == '\0')) {
            char *t = strtok(s + 7, " \t\r");
            while (t) {
                int w = cnet_wire(n, t);
                if (!n->is_pi[w]) {
                    n->is_pi[w] = 1;
                    if (n->n_pi >= n->pi_cap) { n->pi_cap *= 2; n->pis = (int *)realloc(n->pis, (size_t)n->pi_cap * sizeof(int)); }
                    n->pis[n->n_pi++] = w;
                }
                t = strtok(NULL, " \t\r");
            }
            cur_out = -1;
        } else if (strncmp(s, ".outputs", 8) == 0 && (s[8] == ' ' || s[8] == '\t' || s[8] == '\0')) {
            char *t = strtok(s + 8, " \t\r");
            while (t) {
                int w = cnet_wire(n, t);
                n->is_po[w] = 1;
                if (n->n_po >= n->po_cap) { n->po_cap *= 2; n->pos = (int *)realloc(n->pos, (size_t)n->po_cap * sizeof(int)); }
                n->pos[n->n_po++] = w;
                t = strtok(NULL, " \t\r");
            }
            cur_out = -1;
        } else if (strncmp(s, ".names", 6) == 0 && (s[6] == ' ' || s[6] == '\t')) {
            int toks[16], nt = 0;
            char *tok = strtok(s + 6, " \t\r");
            while (tok && nt < 16) { toks[nt++] = cnet_wire(n, tok); tok = strtok(NULL, " \t\r"); }
            if (nt >= 1 && nt - 1 <= 6) {
                cur_out = toks[nt - 1]; cur_k = nt - 1; cur_inv = 0;
                n->has_lut[cur_out] = 1; n->k[cur_out] = cur_k; n->tt[cur_out] = 0ULL;
                for (int j = 0; j < cur_k; j++) n->ins[cur_out * 6 + j] = toks[j];
            } else cur_out = -1;
        } else if (*s == '.') {
            cur_out = -1;
        } else if (cur_out >= 0) {
            char *pat = strtok(s, " \t\r"), *val = strtok(NULL, " \t\r");
            if (cur_k == 0) {
                if (pat && pat[0] == '1') n->tt[cur_out] = 1ULL;
            } else if (pat && val && (val[0] == '1' || val[0] == '0')) {
                if (val[0] == '0') cur_inv = 1;
                int rows = 1 << cur_k;
                for (int m = 0; m < rows; m++) {
                    int ok = 1;
                    for (int j = 0; j < cur_k; j++) {
                        if (pat[j] == '1' && !((m >> j) & 1)) { ok = 0; break; }
                        if (pat[j] == '0' &&  ((m >> j) & 1)) { ok = 0; break; }
                    }
                    if (ok) n->tt[cur_out] |= (1ULL << m);
                }
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    if (cur_out >= 0 && cur_inv) {
        uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
        n->tt[cur_out] = (~n->tt[cur_out]) & mask;
    }
    free(clean);
    return 0;
}

static inline int is_real_lut(const CNet *n, int u) { return n->has_lut[u] && n->k[u] >= 2; }

static void trim_lut(int *pk, int ins[6], uint64_t *ptt) {
    int k = *pk; uint64_t tt = *ptt;
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            if (ins[i] == ins[j]) {
                uint64_t nt = 0ULL; int nk = k - 1, rows = 1 << nk;
                for (int m = 0; m < rows; m++) {
                    int om = 0, bit_i = (m >> i) & 1;
                    for (int r = 0, p = 0; r < k; r++) {
                        int b = (r == j) ? bit_i : ((m >> (p++)) & 1);
                        if (b) om |= (1 << r);
                    }
                    if ((tt >> om) & 1ULL) nt |= (1ULL << m);
                }
                for (int r = j; r < nk; r++) ins[r] = ins[r + 1];
                k = nk; tt = nt; j--;
            }
        }
    }
    for (int j = 0; j < k; ) {
        int dep = 0, rows = 1 << k;
        for (int m = 0; m < rows; m++) {
            if (!(m & (1 << j)) && (((tt >> m) ^ (tt >> (m | (1 << j)))) & 1ULL)) { dep = 1; break; }
        }
        if (!dep) {
            uint64_t nt = 0ULL; int nk = k - 1, nr = 1 << nk;
            for (int m = 0; m < nr; m++) {
                int om = (m & ((1 << j) - 1)) | ((m >> j) << (j + 1));
                if ((tt >> om) & 1ULL) nt |= (1ULL << m);
            }
            for (int r = j; r < nk; r++) ins[r] = ins[r + 1];
            k = nk; tt = nt;
        } else j++;
    }
    *pk = k; *ptt = tt;
}

static void cnet_rebuild(CNet *n) {
    int nv = n->stab.count;
    uint8_t *reach = (uint8_t *)calloc((size_t)nv, 1);
    int *stk = (int *)malloc((size_t)nv * sizeof(int));
    int sp = 0;
    for (int i = 0; i < n->n_po; i++) {
        int u = n->pos[i];
        if (!reach[u]) { reach[u] = 1; stk[sp++] = u; }
    }
    while (sp > 0) {
        int u = stk[--sp];
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            if (!reach[w]) { reach[w] = 1; stk[sp++] = w; }
        }
    }
    for (int u = 0; u < nv; u++) if (!reach[u] && n->has_lut[u]) n->has_lut[u] = 0;
    free(reach);

    memset(n->fo, 0, (size_t)nv * sizeof(int));
    int *indeg = (int *)calloc((size_t)nv, sizeof(int));
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            n->fo[w]++;
            if (n->has_lut[w]) indeg[u]++;
        }
    }
    free(n->fo_off); free(n->fo_list);
    n->fo_off = (int *)calloc((size_t)nv + 1, sizeof(int));
    for (int u = 0; u < nv; u++) n->fo_off[u + 1] = n->fo_off[u] + n->fo[u];
    int *cur = (int *)malloc((size_t)nv * sizeof(int));
    memcpy(cur, n->fo_off, (size_t)nv * sizeof(int));
    n->fo_list = (int *)malloc((size_t)(n->fo_off[nv] + 1) * sizeof(int));
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            n->fo_list[cur[w]++] = u;
        }
    }
    free(cur);

    int qh = 0, qt = 0;
    for (int u = 0; u < nv; u++) if (n->has_lut[u] && indeg[u] == 0) stk[qt++] = u;
    n->n_topo = 0;
    while (qh < qt) {
        int u = stk[qh++];
        n->topo[n->n_topo++] = u;
        for (int p = n->fo_off[u]; p < n->fo_off[u + 1]; p++) {
            int v = n->fo_list[p];
            if (--indeg[v] == 0) stk[qt++] = v;
        }
    }
    free(indeg); free(stk);

    memset(n->arr, 0, (size_t)nv * sizeof(int));
    n->max_lev = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti], ma = 0;
        for (int j = 0; j < n->k[u]; j++) {
            int a = n->arr[n->ins[u * 6 + j]];
            if (a > ma) ma = a;
        }
        n->arr[u] = ma + (n->k[u] >= 2 ? 1 : 0);
        if (n->arr[u] > n->max_lev) n->max_lev = n->arr[u];
    }
    for (int u = 0; u < nv; u++) n->req[u] = n->max_lev;
    for (int ti = n->n_topo - 1; ti >= 0; ti--) {
        int u = n->topo[ti];
        int d = (n->k[u] >= 2) ? 1 : 0;
        int r = n->req[u] - d;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            if (r < n->req[w]) n->req[w] = r;
        }
    }
}

static int cnet_stats(const CNet *n, int *p_edges) {
    int luts = 0, edges = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (is_real_lut(n, u)) { luts++; edges += n->k[u]; }
    }
    if (p_edges) *p_edges = edges;
    return luts;
}

static int cnet_write_blif(const CNet *n, const char *path) {
    FILE *fp = fopen(path, "w"); if (!fp) return -1;
    fprintf(fp, ".model %s\n", n->model);
    fprintf(fp, ".inputs");
    for (int i = 0; i < n->n_pi; i++) fprintf(fp, " %s", n->stab.names[n->pis[i]]);
    fprintf(fp, "\n.outputs");
    for (int i = 0; i < n->n_po; i++) fprintf(fp, " %s", n->stab.names[n->pos[i]]);
    fprintf(fp, "\n");
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!n->has_lut[u]) continue;
        int k = n->k[u]; uint64_t tt = n->tt[u];
        fprintf(fp, ".names");
        for (int j = 0; j < k; j++) fprintf(fp, " %s", n->stab.names[n->ins[u * 6 + j]]);
        fprintf(fp, " %s\n", n->stab.names[u]);
        if (k == 0) {
            if (tt & 1ULL) fprintf(fp, "1\n");
        } else {
            int rows = 1 << k; char pat[8]; pat[k] = '\0';
            for (int m = 0; m < rows; m++) {
                if ((tt >> m) & 1ULL) {
                    for (int j = 0; j < k; j++) pat[j] = ((m >> j) & 1) ? '1' : '0';
                    fprintf(fp, "%s 1\n", pat);
                }
            }
        }
    }
    fprintf(fp, ".end\n");
    fclose(fp); return 0;
}

static int add_uniq(int *arr, int *len, int cap, int v) {
    for (int i = 0; i < *len; i++) if (arr[i] == v) return i;
    if (*len >= cap) return -1;
    arr[(*len)++] = v;
    return *len - 1;
}

static int extract_kernel_on_B(const CNet *n, int u, int nb, const int *B,
                               uint64_t *p_htt, int *p_nk, int nins[6], uint64_t *p_ntt) {
    int k = n->k[u]; uint64_t tt = n->tt[u];
    int b_pos[4], f_pos[6], fi = 0;
    uint8_t in_b[6] = {0};
    for (int i = 0; i < nb; i++) {
        int f = -1; for (int j = 0; j < k; j++) if (n->ins[u * 6 + j] == B[i]) { f = j; break; }
        if (f < 0) return 0;
        b_pos[i] = f; in_b[f] = 1;
    }
    for (int j = 0; j < k; j++) if (!in_b[j]) f_pos[fi++] = j;
    int nf = fi, nB = 1 << nb, nF = 1 << nf;
    uint64_t reps[2]; int n_cls = 0; uint64_t htt = 0ULL;
    for (int e = 0; e < nB; e++) {
        int eb = 0; for (int i = 0; i < nb; i++) if ((e >> i) & 1) eb |= (1 << b_pos[i]);
        uint64_t col = 0ULL;
        for (int c = 0; c < nF; c++) {
            int row = eb; for (int j = 0; j < nf; j++) if ((c >> j) & 1) row |= (1 << f_pos[j]);
            if ((tt >> row) & 1ULL) col |= (1ULL << c);
        }
        int f = -1; for (int q = 0; q < n_cls; q++) if (reps[q] == col) { f = q; break; }
        if (f < 0) { if (n_cls >= 2) return 0; reps[n_cls] = col; f = n_cls++; }
        if (f == 1) htt |= (1ULL << e);
    }
    if (n_cls != 2) return 0;
    *p_htt = htt;
    int nk = 1 + nf;
    nins[0] = -100;
    for (int j = 0; j < nf; j++) nins[1 + j] = n->ins[u * 6 + f_pos[j]];
    uint64_t ntt = 0ULL;
    for (int rm = 0; rm < (1 << nk); rm++) {
        int hv = rm & 1, fv = rm >> 1;
        if ((reps[hv] >> fv) & 1ULL) ntt |= (1ULL << rm);
    }
    *p_nk = nk; *p_ntt = ntt;
    return 1;
}

typedef struct {
    int nb;
    int B[4];
    uint16_t htt;
    int count;
    int members[24];
    int next;
} KBucket;

static uint32_t kkey_hash(int nb, const int B[4], uint16_t htt) {
    uint64_t h = (uint64_t)nb * 0x9e3779b97f4a7c15ULL ^ ((uint64_t)htt * 0xbf58476d1ce4e5b9ULL);
    for (int i = 0; i < nb; i++) h ^= ((uint64_t)(uint32_t)B[i] + 1ULL) * (0x94d049bb133111ebULL + (uint64_t)i * 0x517cc1b727220a95ULL);
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
    return (uint32_t)(h & KHT_MK);
}

static int try_absorb_child(const CNet *n, int nk, const int nins[6], uint64_t ntt,
                            int pin_c, int c, int depth_mode, int req_u, int w_new_arr,
                            int *out_k, int out_ins[6], uint64_t *out_tt) {
    int S[12], ns = 0, ok = 1;
    for (int j = 0; j < nk; j++) if (j != pin_c) if (add_uniq(S, &ns, 6, nins[j]) < 0) ok = 0;
    for (int j = 0; j < n->k[c]; j++) if (add_uniq(S, &ns, 6, n->ins[c*6+j]) < 0) ok = 0;
    if (!ok || ns > 6) return 0;
    if (depth_mode) {
        int ma = 0;
        for (int i = 0; i < ns; i++) {
            int a = (S[i] == -100) ? w_new_arr : n->arr[S[i]];
            if (a > ma) ma = a;
        }
        if (ma + 1 > req_u) return 0;
    }
    int cm[6], pm[6];
    for (int j = 0; j < n->k[c]; j++) for (int q = 0; q < ns; q++) if (S[q] == n->ins[c*6+j]) { cm[j] = q; break; }
    for (int j = 0; j < nk; j++) {
        if (j == pin_c) pm[j] = -1;
        else for (int q = 0; q < ns; q++) if (S[q] == nins[j]) { pm[j] = q; break; }
    }
    uint64_t ctt = 0ULL;
    for (int r = 0; r < (1 << ns); r++) {
        int ci = 0; for (int j = 0; j < n->k[c]; j++) if ((r >> cm[j]) & 1) ci |= (1 << j);
        int cv = (int)((n->tt[c] >> ci) & 1ULL);
        int pi = 0;
        for (int j = 0; j < nk; j++) {
            int b = (pm[j] < 0) ? cv : ((r >> pm[j]) & 1);
            if (b) pi |= (1 << j);
        }
        if ((ntt >> pi) & 1ULL) ctt |= (1ULL << r);
    }
    *out_k = ns; memcpy(out_ins, S, (size_t)ns * sizeof(int)); *out_tt = ctt;
    return 1;
}

static int run_move22_pass(CNet *n, int depth_mode, int allow_neutral,
                           int *p_clus, int *p_lsav, int *p_neut) {
    int nv = n->stab.count;
    int *ht = (int *)malloc(KHT_SZ * sizeof(int));
    memset(ht, -1, KHT_SZ * sizeof(int));
    int bcap = 65536, nbk = 0;
    KBucket *bks = (KBucket *)malloc((size_t)bcap * sizeof(KBucket));

    /* Phase 1: O(N) global hash of ALL (nb in 2..4, B, htt) kernels — ZERO fanout cap! */
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->k[u] < 4) continue;
        int k = n->k[u], full = (1 << k) - 1;
        for (int bm = 3; bm < full; bm++) {
            int nb = __builtin_popcount((unsigned)bm);
            if (nb < 2 || nb > 4) continue;
            int B[4], bi = 0;
            for (int j = 0; j < k; j++) if ((bm >> j) & 1) B[bi++] = n->ins[u * 6 + j];
            for (int i = 0; i < nb; i++)
                for (int j = i + 1; j < nb; j++)
                    if (B[j] < B[i]) { int t = B[i]; B[i] = B[j]; B[j] = t; }
            uint64_t htt = 0ULL, ntt = 0ULL; int nk = 0, nins[6];
            if (!extract_kernel_on_B(n, u, nb, B, &htt, &nk, nins, &ntt)) continue;
            uint16_t h16 = (uint16_t)htt;
            uint32_t slot = kkey_hash(nb, B, h16);
            int bi_found = -1;
            for (int cur = ht[slot]; cur != -1; cur = bks[cur].next) {
                if (bks[cur].nb == nb && bks[cur].htt == h16 && memcmp(bks[cur].B, B, (size_t)nb * sizeof(int)) == 0) {
                    bi_found = cur; break;
                }
            }
            if (bi_found < 0) {
                if (nbk >= bcap) { bcap *= 2; bks = (KBucket *)realloc(bks, (size_t)bcap * sizeof(KBucket)); }
                bi_found = nbk++;
                bks[bi_found].nb = nb;
                memcpy(bks[bi_found].B, B, (size_t)nb * sizeof(int));
                bks[bi_found].htt = h16;
                bks[bi_found].count = 0;
                bks[bi_found].next = ht[slot];
                ht[slot] = bi_found;
            }
            if (bks[bi_found].count < 24) {
                int dup = 0;
                for (int q = 0; q < bks[bi_found].count; q++) if (bks[bi_found].members[q] == u) dup = 1;
                if (!dup) bks[bi_found].members[bks[bi_found].count++] = u;
            }
        }
    }

    /* Phase 2: Collect all multi-member buckets (count >= 2) and sort by count*nb descending! */
    int *multi = (int *)malloc((size_t)(nbk + 1) * sizeof(int));
    int n_multi = 0;
    for (int i = 0; i < nbk; i++) if (bks[i].count >= 2) multi[n_multi++] = i;
    /* Simple partial sort: prioritize buckets with count >= 3 or nb >= 3 */
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int pass_tier = 0; pass_tier < 2; pass_tier++) {
        for (int mi = 0; mi < n_multi; mi++) {
            KBucket *bk = &bks[multi[mi]];
            if (pass_tier == 0 && bk->count < 3) continue;
            if (pass_tier == 1 && bk->count >= 3) continue;
            int nb = bk->nb;
            int b_touch = 0;
            for (int j = 0; j < nb; j++) if (touched[bk->B[j]]) b_touch = 1;
            if (b_touch) continue;

            int max_b_arr = 0;
            for (int j = 0; j < nb; j++) if (n->arr[bk->B[j]] > max_b_arr) max_b_arr = n->arr[bk->B[j]];
            int w_new_arr = max_b_arr + 1;

            int grp[24], gk[24], gins[24][6]; uint64_t gtt[24];
            int ng = 0;
            for (int q = 0; q < bk->count; q++) {
                int u = bk->members[q];
                if (!is_real_lut(n, u) || touched[u]) continue;
                if (depth_mode && max_b_arr + 1 > n->req[u]) continue;
                uint64_t hv = 0ULL, ntv = 0ULL; int nkv = 0, ninv[6];
                if (!extract_kernel_on_B(n, u, nb, bk->B, &hv, &nkv, ninv, &ntv)) continue;
                if ((uint16_t)hv != bk->htt) continue;
                grp[ng] = u; gk[ng] = nkv; memcpy(gins[ng], ninv, 6 * sizeof(int)); gtt[ng] = ntv; ng++;
            }
            if (ng < 2) continue;

            int abs_type[24], abs_target[24], abs_k[24], abs_ins[24][6]; uint64_t abs_tt[24];
            int tot_abs = 0, used_aux[48], n_aux = 0;

            for (int i = 0; i < ng; i++) {
                abs_type[i] = 0;
                int u = grp[i];
                for (int j = 1; j < gk[i]; j++) {
                    int c = gins[i][j];
                    if (!is_real_lut(n, c) || n->is_po[c] || n->fo[c] != 1 || touched[c]) continue;
                    int clash = 0;
                    for (int q = 0; q < ng; q++) if (grp[q] == c) clash = 1;
                    for (int q = 0; q < n_aux; q++) if (used_aux[q] == c) clash = 1;
                    if (clash) continue;
                    int ak, ains[6]; uint64_t att;
                    if (try_absorb_child(n, gk[i], gins[i], gtt[i], j, c, depth_mode, n->req[u], w_new_arr, &ak, ains, &att)) {
                        abs_type[i] = 1; abs_target[i] = c; abs_k[i] = ak; memcpy(abs_ins[i], ains, 6*sizeof(int)); abs_tt[i] = att;
                        used_aux[n_aux++] = c; tot_abs++; break;
                    }
                }
                if (abs_type[i]) continue;
                if (!n->is_po[u] && n->fo[u] == 1) {
                    int par = n->fo_list[n->fo_off[u]];
                    if (!is_real_lut(n, par) || touched[par]) continue;
                    int clash = 0;
                    for (int q = 0; q < ng; q++) if (grp[q] == par) clash = 1;
                    for (int q = 0; q < n_aux; q++) if (used_aux[q] == par) clash = 1;
                    if (clash) continue;
                    int pin_u = -1;
                    for (int j = 0; j < n->k[par]; j++) if (n->ins[par*6+j] == u) { pin_u = j; break; }
                    if (pin_u < 0) continue;
                    int S[12], ns = 0, ok = 1;
                    for (int j = 0; j < n->k[par]; j++) if (j != pin_u) if (add_uniq(S, &ns, 6, n->ins[par*6+j]) < 0) ok = 0;
                    for (int j = 0; j < gk[i]; j++) if (add_uniq(S, &ns, 6, gins[i][j]) < 0) ok = 0;
                    if (!ok || ns > 6) continue;
                    if (depth_mode) {
                        int ma = 0;
                        for (int q = 0; q < ns; q++) {
                            int a = (S[q] == -100) ? w_new_arr : n->arr[S[q]];
                            if (a > ma) ma = a;
                        }
                        if (ma + 1 > n->req[par]) continue;
                    }
                    int cm[6], pm[6];
                    for (int j = 0; j < gk[i]; j++) for (int q = 0; q < ns; q++) if (S[q] == gins[i][j]) { cm[j] = q; break; }
                    for (int j = 0; j < n->k[par]; j++) {
                        if (j == pin_u) pm[j] = -1;
                        else for (int q = 0; q < ns; q++) if (S[q] == n->ins[par*6+j]) { pm[j] = q; break; }
                    }
                    uint64_t ctt = 0ULL;
                    for (int r = 0; r < (1 << ns); r++) {
                        int ci = 0; for (int j = 0; j < gk[i]; j++) if ((r >> cm[j]) & 1) ci |= (1 << j);
                        int cv = (int)((gtt[i] >> ci) & 1ULL);
                        int pi = 0;
                        for (int j = 0; j < n->k[par]; j++) {
                            int b = (pm[j] < 0) ? cv : ((r >> pm[j]) & 1);
                            if (b) pi |= (1 << j);
                        }
                        if ((n->tt[par] >> pi) & 1ULL) ctt |= (1ULL << r);
                    }
                    abs_type[i] = 2; abs_target[i] = par; abs_k[i] = ns; memcpy(abs_ins[i], S, (size_t)ns*sizeof(int)); abs_tt[i] = ctt;
                    used_aux[n_aux++] = par; tot_abs++;
                }
            }

            int depth_ok = 1, burns_slack = 0, active_ng = ng;
            if (depth_mode) {
                for (int i = 0; i < ng; i++) {
                    int u = grp[i];
                    if (abs_type[i] == 1) {
                        int ma = 0;
                        for (int j = 0; j < abs_k[i]; j++) {
                            int a = (abs_ins[i][j] == -100) ? w_new_arr : n->arr[abs_ins[i][j]];
                            if (a > ma) ma = a;
                        }
                        if (ma + 1 > n->req[u]) { depth_ok = 0; break; }
                        if (ma + 1 > n->arr[u]) burns_slack = 1;
                    } else if (abs_type[i] == 2) {
                        int par = abs_target[i], ma = 0;
                        for (int j = 0; j < abs_k[i]; j++) {
                            int a = (abs_ins[i][j] == -100) ? w_new_arr : n->arr[abs_ins[i][j]];
                            if (a > ma) ma = a;
                        }
                        if (ma + 1 > n->req[par]) { depth_ok = 0; break; }
                        if (ma + 1 > n->arr[par]) burns_slack = 1;
                    } else {
                        int ma = w_new_arr;
                        for (int j = 1; j < gk[i]; j++) if (n->arr[gins[i][j]] > ma) ma = n->arr[gins[i][j]];
                        if (ma + 1 > n->req[u]) { abs_type[i] = -1; active_ng--; }
                        else if (ma + 1 > n->arr[u]) burns_slack = 1;
                    }
                }
            }
            if (!depth_ok || active_ng < 2) continue;
            int win = (tot_abs >= 2) || (allow_neutral && tot_abs == 1 && active_ng >= 3);
            if (!win) continue;

            int w_new = cnet_new_wire(n, "m22k");
            n->has_lut[w_new] = 1; n->k[w_new] = nb; n->tt[w_new] = (uint64_t)bk->htt;
            for (int j = 0; j < nb; j++) n->ins[w_new * 6 + j] = bk->B[j];

            for (int i = 0; i < ng; i++) {
                if (abs_type[i] < 0) continue;
                int u = grp[i];
                if (abs_type[i] == 1) {
                    int ak = abs_k[i], ains[6]; uint64_t att = abs_tt[i];
                    for (int j = 0; j < ak; j++) ains[j] = (abs_ins[i][j] == -100) ? w_new : abs_ins[i][j];
                    trim_lut(&ak, ains, &att);
                    n->k[u] = ak; n->tt[u] = att;
                    for (int j = 0; j < ak; j++) n->ins[u * 6 + j] = ains[j];
                    if (abs_target[i] < nv) touched[abs_target[i]] = 1;
                } else if (abs_type[i] == 2) {
                    int par = abs_target[i];
                    int ak = abs_k[i], ains[6]; uint64_t att = abs_tt[i];
                    for (int j = 0; j < ak; j++) ains[j] = (abs_ins[i][j] == -100) ? w_new : abs_ins[i][j];
                    trim_lut(&ak, ains, &att);
                    n->k[par] = ak; n->tt[par] = att;
                    for (int j = 0; j < ak; j++) n->ins[par * 6 + j] = ains[j];
                    if (par < nv) touched[par] = 1;
                } else {
                    int ak = gk[i], ains[6]; uint64_t att = gtt[i];
                    for (int j = 0; j < ak; j++) ains[j] = (gins[i][j] == -100) ? w_new : gins[i][j];
                    trim_lut(&ak, ains, &att);
                    n->k[u] = ak; n->tt[u] = att;
                    for (int j = 0; j < ak; j++) n->ins[u * 6 + j] = ains[j];
                }
                if (u < nv) touched[u] = 1;
            }
            for (int j = 0; j < nb; j++) if (bk->B[j] < nv) touched[bk->B[j]] = 1;
            (*p_clus)++;
            if (tot_abs >= 2) (*p_lsav) += (tot_abs - 1);
            else (*p_neut)++;
            mods++;
            if (depth_mode && burns_slack) {
                free(ht); free(bks); free(multi); free(touched);
                return mods;
            }
        }
    }

    free(ht); free(bks); free(multi); free(touched);
    return mods;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 60, allow_neutral = 1;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
        else if (strcmp(argv[i], "--neutral") == 0 && i + 1 < argc) allow_neutral = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 60]\n", argv[0]);
        return 1;
    }
    double t0 = now_sec();
    CNet net; cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) { fprintf(stderr, "Cannot read %s\n", in_p); return 1; }
    cnet_rebuild(&net);
    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;

    int clus = 0, lsav = 0, neut = 0;
    for (int r = 0; r < rounds; r++) {
        int m = run_move22_pass(&net, depth_mode, allow_neutral, &clus, &lsav, &neut);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    cnet_write_blif(&net, out_p);
    int ef = 0, lf = cnet_stats(&net, &ef), levf = net.max_lev;
    printf("[MOVE22-KHASH %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | clus=%d lutSav=%d neut=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lev0, e0, lf, levf, ef,
           lf - l0, ef - e0, levf - lev0, clus, lsav, neut, now_sec() - t0);
    cnet_free(&net);
    return 0;
}
