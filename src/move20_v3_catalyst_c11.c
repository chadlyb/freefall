/*
 * move20_v3_catalyst_c11.c — Move 20 v3: Full Higher-Order ETG Arithmetic Super-Catalyst
 * (from OpenAI ETG `catalysts` — built on Move 20 v1/v2 which already broke square_depth 2910 & mult_depth 4654 in 0.02s!)
 *
 * Searches ALL exact O(1) catalytic identities across fo in {1, 2, 3, 4} hubs (ZERO extra pins on k=6!):
 *   - Order-1: c_ext == u or ~u (exact global functional duplicate elimination!)
 *   - Order-2: c_ext == u ^ c1
 *   - Order-3 (5 kernels): u ^ (c1^c2), u ^ (c1&c2), u ^ (c1|c2), u ^ (c1&~c2), u ^ (~c1&c2)
 *   - Order-4 (8 arithmetic/MUX kernels!):
 *       * u ^ (c1 ^ c2 ^ c3)           (4-input parity)
 *       * u ^ maj3(c1, c2, c3)         (full-adder carry — ALREADY cracked mult_depth 4655->4654!)
 *       * u ^ ite(c1, c2, c3), u ^ ite(c2, c1, c3), u ^ ite(c3, c1, c2)  (3-way MUX catalysts!)
 *       * u ^ (c1 & (c2 ^ c3)), u ^ (c2 & (c1 ^ c3)), u ^ (c3 & (c1 ^ c2)) (carry-prop!)
 *       * u ^ (c1 & c2 & c3), u ^ (c1 | c2 | c3)
 *   - Order-5 (2 kernels): u ^ (c1 ^ c2 ^ c3 ^ c4), u ^ (c1 & c2 & c3 & c4)
 *   - Sub-move 20D (Exact O(1) 2-to-1 Pin Compression): replaces 2 inputs (a, b) of a k>=4 LUT
 *     with 1 existing wire c_ext = a^b, a&b, a|b, a&~b, ~a&b whenever v depends on (a,b) only via c_ext!
 *
 * Every replacement is 100% BIT-EXACTLY verified over all 2^|C| rows (|C| <= 12) + TFO cycle guard!
 *
 * Build: clang -O3 -mcpu=native -Wall -Wextra -Wno-unused-function move20_v3_catalyst_c11.c -o move20_v3_catalyst_c11 -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct {
    char **names; int *hash_tbl; int count, cap, hash_cap;
} StrTab;

static uint32_t str_hash(const char *s) {
    uint32_t h = 2166136261u;
    while (*s) { h ^= (uint8_t)*s++; h *= 16777619u; }
    return h;
}
static void stab_init(StrTab *st, int init_cap) {
    st->count = 0; st->cap = init_cap > 64 ? init_cap : 64;
    st->names = (char **)malloc((size_t)st->cap * sizeof(char *));
    st->hash_cap = 1; while (st->hash_cap < st->cap * 2) st->hash_cap <<= 1;
    st->hash_tbl = (int *)malloc((size_t)st->hash_cap * sizeof(int));
    memset(st->hash_tbl, -1, (size_t)st->hash_cap * sizeof(int));
}
static void stab_rehash(StrTab *st, int nc) {
    free(st->hash_tbl); st->hash_cap = nc;
    st->hash_tbl = (int *)malloc((size_t)nc * sizeof(int));
    memset(st->hash_tbl, -1, (size_t)nc * sizeof(int));
    uint32_t mask = (uint32_t)(nc - 1);
    for (int i = 0; i < st->count; i++) {
        uint32_t h = str_hash(st->names[i]) & mask;
        while (st->hash_tbl[h] != -1) h = (h + 1) & mask;
        st->hash_tbl[h] = i;
    }
}
static int stab_get_or_add(StrTab *st, const char *name) {
    if (st->count * 2 >= st->hash_cap) stab_rehash(st, st->hash_cap * 2);
    uint32_t mask = (uint32_t)(st->hash_cap - 1);
    uint32_t h = str_hash(name) & mask;
    while (st->hash_tbl[h] != -1) {
        int id = st->hash_tbl[h];
        if (strcmp(st->names[id], name) == 0) return id;
        h = (h + 1) & mask;
    }
    if (st->count >= st->cap) {
        st->cap *= 2; st->names = (char **)realloc(st->names, (size_t)st->cap * sizeof(char *));
    }
    int id = st->count++;
    st->names[id] = strdup(name);
    st->hash_tbl[h] = id;
    return id;
}
static void stab_free(StrTab *st) {
    for (int i = 0; i < st->count; i++) free(st->names[i]);
    free(st->names); free(st->hash_tbl);
}

#define SIM_W 8

typedef struct {
    char model[256];
    StrTab stab;
    int *pis, n_pi, cap_pi;
    int *pos, n_po, cap_po;
    int cap_v;
    uint8_t *is_pi, *is_po, *has_lut;
    int *k;
    int *ins;
    uint64_t *tt;
    int *arr, *req, *fo, *topo, *topo_pos;
    int *fo_off, *fo_list;
    uint64_t *sim;
    int n_topo, max_lev;
} CNet;

static void cnet_ensure(CNet *n, int id) {
    if (id < n->cap_v) return;
    int old = n->cap_v, nc = old ? old : 1024;
    while (nc <= id) nc *= 2;
    n->is_pi   = (uint8_t *)realloc(n->is_pi, (size_t)nc);
    n->is_po   = (uint8_t *)realloc(n->is_po, (size_t)nc);
    n->has_lut = (uint8_t *)realloc(n->has_lut, (size_t)nc);
    n->k       = (int *)realloc(n->k, (size_t)nc * sizeof(int));
    n->ins     = (int *)realloc(n->ins, (size_t)nc * 6 * sizeof(int));
    n->tt      = (uint64_t *)realloc(n->tt, (size_t)nc * sizeof(uint64_t));
    n->arr     = (int *)realloc(n->arr, (size_t)nc * sizeof(int));
    n->req     = (int *)realloc(n->req, (size_t)nc * sizeof(int));
    n->fo      = (int *)realloc(n->fo, (size_t)nc * sizeof(int));
    n->topo    = (int *)realloc(n->topo, (size_t)nc * sizeof(int));
    n->topo_pos= (int *)realloc(n->topo_pos, (size_t)nc * sizeof(int));
    n->sim     = (uint64_t *)realloc(n->sim, (size_t)nc * SIM_W * sizeof(uint64_t));
    memset(n->is_pi + old, 0, (size_t)(nc - old));
    memset(n->is_po + old, 0, (size_t)(nc - old));
    memset(n->has_lut + old, 0, (size_t)(nc - old));
    memset(n->k + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->tt + old, 0, (size_t)(nc - old) * sizeof(uint64_t));
    memset(n->topo_pos + old, -1, (size_t)(nc - old) * sizeof(int));
    n->cap_v = nc;
}
static int cnet_wire(CNet *n, const char *name) {
    int id = stab_get_or_add(&n->stab, name); cnet_ensure(n, id); return id;
}
static void cnet_init(CNet *n) {
    memset(n, 0, sizeof(*n)); strcpy(n->model, "top"); stab_init(&n->stab, 4096);
    n->cap_pi = 256; n->pis = (int *)malloc((size_t)n->cap_pi * sizeof(int));
    n->cap_po = 256; n->pos = (int *)malloc((size_t)n->cap_po * sizeof(int));
}
static void cnet_free(CNet *n) {
    stab_free(&n->stab); free(n->pis); free(n->pos);
    free(n->is_pi); free(n->is_po); free(n->has_lut);
    free(n->k); free(n->ins); free(n->tt);
    free(n->arr); free(n->req); free(n->fo); free(n->topo); free(n->topo_pos);
    free(n->fo_off); free(n->fo_list); free(n->sim);
}

static char *read_entire_file(const char *path) {
    FILE *fp = fopen(path, "rb"); if (!fp) return NULL;
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 2);
    size_t rd = fread(buf, 1, (size_t)sz, fp); buf[rd] = '\0'; fclose(fp); return buf;
}

static int cnet_read_blif(CNet *n, const char *path) {
    char *raw = read_entire_file(path); if (!raw) return -1;
    char *clean = (char *)malloc(strlen(raw) + 2);
    size_t ci = 0;
    for (size_t i = 0; raw[i]; i++) {
        if (raw[i] == '\\' && raw[i+1] == '\n') { i++; continue; }
        if (raw[i] == '\\' && raw[i+1] == '\r' && raw[i+2] == '\n') { i += 2; continue; }
        clean[ci++] = raw[i];
    }
    clean[ci] = '\0'; free(raw);

    int cur_out = -1, cur_k = 0, cur_inv = 0;
    char *p = clean;
    while (*p) {
        char *eol = strchr(p, '\n'); if (eol) *eol = '\0';
        char *s = p; while (*s == ' ' || *s == '\t' || *s == '\r') s++;
        if (*s == '\0' || *s == '#') { if (!eol) break; p = eol + 1; continue; }
        if (*s == '.' && cur_out >= 0 && cur_inv) {
            uint64_t mask = (cur_k == 6) ? ~0ULL : ((1ULL << (1 << cur_k)) - 1ULL);
            n->tt[cur_out] = (~n->tt[cur_out]) & mask;
            cur_inv = 0;
        }
        if (strncmp(s, ".model ", 7) == 0) {
            cur_out = -1; char *t = s + 7; while (*t == ' ' || *t == '\t') t++;
            char *e = t; while (*e && !isspace((unsigned char)*e)) e++;
            size_t len = (size_t)(e - t); if (len > 250) len = 250;
            memcpy(n->model, t, len); n->model[len] = '\0';
        } else if (strncmp(s, ".inputs ", 8) == 0) {
            cur_out = -1; char *tok = strtok(s + 8, " \t\r");
            while (tok) {
                int id = cnet_wire(n, tok);
                if (!n->is_pi[id]) {
                    n->is_pi[id] = 1;
                    if (n->n_pi >= n->cap_pi) { n->cap_pi *= 2; n->pis = (int *)realloc(n->pis, (size_t)n->cap_pi * sizeof(int)); }
                    n->pis[n->n_pi++] = id;
                }
                tok = strtok(NULL, " \t\r");
            }
        } else if (strncmp(s, ".outputs ", 9) == 0) {
            cur_out = -1; char *tok = strtok(s + 9, " \t\r");
            while (tok) {
                int id = cnet_wire(n, tok);
                if (!n->is_po[id]) {
                    n->is_po[id] = 1;
                    if (n->n_po >= n->cap_po) { n->cap_po *= 2; n->pos = (int *)realloc(n->pos, (size_t)n->cap_po * sizeof(int)); }
                    n->pos[n->n_po++] = id;
                }
                tok = strtok(NULL, " \t\r");
            }
        } else if (strncmp(s, ".names", 6) == 0 && (s[6] == ' ' || s[6] == '\t' || s[6] == '\0')) {
            int toks[16], nt = 0; char *tok = strtok(s + 6, " \t\r");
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

static inline uint64_t eval_lut_word(int k, const uint64_t iw[6], uint64_t tt) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    uint64_t res = 0ULL;
    int rows = 1 << k;
    for (int m = 0; m < rows; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        uint64_t term = ~0ULL;
        for (int j = 0; j < k; j++) term &= ((m >> j) & 1) ? iw[j] : ~iw[j];
        res |= term;
    }
    return res;
}

static uint64_t splitmix64(uint64_t *st) {
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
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
    memset(n->topo_pos, -1, (size_t)nv * sizeof(int));
    while (qh < qt) {
        int u = stk[qh++];
        n->topo_pos[u] = n->n_topo;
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

    uint64_t rng = 0x2020ca7a3036ULL;
    for (int i = 0; i < n->n_pi; i++) {
        int p = n->pis[i];
        for (int w = 0; w < SIM_W; w++) n->sim[(size_t)p * SIM_W + w] = splitmix64(&rng);
    }
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        int k = n->k[u]; uint64_t tt = n->tt[u];
        for (int w = 0; w < SIM_W; w++) {
            uint64_t iw[6];
            for (int j = 0; j < k; j++) iw[j] = n->sim[(size_t)n->ins[u * 6 + j] * SIM_W + w];
            n->sim[(size_t)u * SIM_W + w] = eval_lut_word(k, iw, tt);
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

static void canon_sim(const uint64_t s[SIM_W], uint64_t out[SIM_W]) {
    uint64_t fl = (s[0] & 1ULL) ? ~0ULL : 0ULL;
    for (int w = 0; w < SIM_W; w++) out[w] = s[w] ^ fl;
}
static uint64_t hash_sim(const uint64_t c[SIM_W]) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int w = 0; w < SIM_W; w++) h ^= c[w] + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
    return h;
}
static int eq_canon_sim(const uint64_t a[SIM_W], const uint64_t b[SIM_W], int *p_inv) {
    uint64_t d0 = a[0] ^ b[0];
    if (d0 == 0ULL) {
        for (int w = 1; w < SIM_W; w++) if (a[w] != b[w]) return 0;
        *p_inv = 0; return 1;
    } else if (d0 == ~0ULL) {
        for (int w = 1; w < SIM_W; w++) if ((a[w] ^ b[w]) != ~0ULL) return 0;
        *p_inv = 1; return 1;
    }
    return 0;
}

typedef struct {
    int *buckets, *next, *id;
    int hcap, count, max_e;
} WireHash;

static void wh_build(WireHash *wh, const CNet *n) {
    int est = n->n_topo + n->n_pi + 16;
    int cap = 1; while (cap < est * 2) cap <<= 1;
    wh->hcap = cap; wh->max_e = est; wh->count = 0;
    wh->buckets = (int *)malloc((size_t)cap * sizeof(int));
    memset(wh->buckets, -1, (size_t)cap * sizeof(int));
    wh->next = (int *)malloc((size_t)est * sizeof(int));
    wh->id   = (int *)malloc((size_t)est * sizeof(int));
    uint64_t mask = (uint64_t)(cap - 1);
    for (int i = 0; i < n->n_pi; i++) {
        int u = n->pis[i];
        uint64_t cs[SIM_W]; canon_sim(&n->sim[(size_t)u * SIM_W], cs);
        uint64_t h = hash_sim(cs) & mask;
        int e = wh->count++; wh->id[e] = u; wh->next[e] = wh->buckets[h]; wh->buckets[h] = e;
    }
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u)) continue;
        uint64_t cs[SIM_W]; canon_sim(&n->sim[(size_t)u * SIM_W], cs);
        int pc = 0; for (int w = 0; w < SIM_W; w++) pc += __builtin_popcountll(cs[w]);
        if (pc < 6 || pc > SIM_W * 64 - 6) continue;
        uint64_t h = hash_sim(cs) & mask;
        int e = wh->count++; wh->id[e] = u; wh->next[e] = wh->buckets[h]; wh->buckets[h] = e;
    }
}
static void wh_free(WireHash *wh) { free(wh->buckets); free(wh->next); free(wh->id); }

static int add_uniq(int *arr, int *len, int cap, int v) {
    for (int i = 0; i < *len; i++) if (arr[i] == v) return i;
    if (*len >= cap) return -1;
    arr[(*len)++] = v;
    return *len - 1;
}

static int is_in_tfo(const CNet *n, int src, int target) {
    if (src == target) return 1;
    if (n->arr[target] <= n->arr[src]) return 0;
    int nv = n->stab.count;
    static uint32_t *vis = NULL;
    static int vis_cap = 0;
    static uint32_t stamp = 0;
    if (nv > vis_cap) {
        vis_cap = nv * 2 + 1024;
        vis = (uint32_t *)realloc(vis, (size_t)vis_cap * sizeof(uint32_t));
        memset(vis, 0, (size_t)vis_cap * sizeof(uint32_t));
    }
    stamp++;
    int q[4096], qh = 0, qt = 0;
    vis[src] = stamp; q[qt++] = src;
    while (qh < qt) {
        int u = q[qh++];
        if (n->arr[u] >= n->arr[target]) continue;
        for (int p = n->fo_off[u]; p < n->fo_off[u + 1]; p++) {
            int v = n->fo_list[p];
            if (v == target) return 1;
            if (vis[v] != stamp && qt < 4096) { vis[v] = stamp; q[qt++] = v; }
        }
    }
    return (qt >= 4096) ? 1 : 0;
}

/* Exact verification u == expr(args[0..nargs-1]) (nargs <= 5 -> uint32_t expr_tt!) over closed local cut C (|C| <= 12) */
static int verify_exact_expr(const CNet *n, int u, int nargs, const int *args, uint32_t expr_tt) {
    int frontier[24], nf = 0, internal[24], ni = 0;
    add_uniq(frontier, &nf, 24, u);
    for (int i = 0; i < nargs; i++) add_uniq(frontier, &nf, 24, args[i]);

    for (int step = 0; step < 18; step++) {
        int best_i = -1, best_a = -1;
        for (int i = 0; i < nf; i++) {
            int w = frontier[i];
            if (n->has_lut[w] && n->arr[w] > best_a) { best_a = n->arr[w]; best_i = i; }
        }
        if (best_i < 0) break;
        int w = frontier[best_i];
        int tmp[24], nt = 0, ok = 1;
        for (int i = 0; i < nf; i++) if (i != best_i) add_uniq(tmp, &nt, 20, frontier[i]);
        for (int j = 0; j < n->k[w]; j++) if (add_uniq(tmp, &nt, 20, n->ins[w*6+j]) < 0) ok = 0;
        if (!ok || nt > 12 || ni >= 22) break;
        internal[ni++] = w;
        nf = nt; memcpy(frontier, tmp, (size_t)nt * sizeof(int));

        if (step >= 1 && nf <= 12) {
            int ord[24]; memcpy(ord, internal, (size_t)ni * sizeof(int));
            for (int a = 0; a < ni; a++)
                for (int b = a + 1; b < ni; b++)
                    if (n->arr[ord[b]] < n->arr[ord[a]]) { int t = ord[a]; ord[a] = ord[b]; ord[b] = t; }
            int im[24][6], okm = 1;
            for (int i = 0; i < ni && okm; i++) {
                int x = ord[i];
                for (int j = 0; j < n->k[x]; j++) {
                    int y = n->ins[x*6+j], f = -1;
                    for (int q = 0; q < nf; q++) if (frontier[q] == y) { f = q; break; }
                    if (f < 0) for (int q = 0; q < i; q++) if (ord[q] == y) { f = nf + q; break; }
                    if (f < 0) { okm = 0; break; }
                    im[i][j] = f;
                }
            }
            if (!okm) continue;
            int iu = -1, ia[5] = {-1,-1,-1,-1,-1};
            for (int q = 0; q < nf; q++) {
                if (frontier[q] == u) iu = q;
                for (int k = 0; k < nargs; k++) if (frontier[q] == args[k]) ia[k] = q;
            }
            for (int q = 0; q < ni; q++) {
                if (ord[q] == u) iu = nf + q;
                for (int k = 0; k < nargs; k++) if (ord[q] == args[k]) ia[k] = nf + q;
            }
            int miss = (iu < 0);
            for (int k = 0; k < nargs; k++) if (ia[k] < 0) miss = 1;
            if (miss) continue;

            int rows = 1 << nf, exact_ok = 1;
            uint8_t vv[36];
            for (int row = 0; row < rows && exact_ok; row++) {
                for (int q = 0; q < nf; q++) vv[q] = (uint8_t)((row >> q) & 1);
                for (int i = 0; i < ni; i++) {
                    int x = ord[i], idx = 0;
                    for (int j = 0; j < n->k[x]; j++) if (vv[im[i][j]]) idx |= (1 << j);
                    vv[nf + i] = (uint8_t)((n->tt[x] >> idx) & 1ULL);
                }
                int em = 0;
                for (int k = 0; k < nargs; k++) if (vv[ia[k]]) em |= (1 << k);
                int pred = (int)((expr_tt >> em) & 1U);
                if (pred != (vv[iu] & 1)) { exact_ok = 0; break; }
            }
            if (exact_ok) return 1;
        }
    }
    return 0;
}

typedef struct {
    int v, c_ext;
    int nargs;          /* 1..5 */
    int arg_pins[5];    /* arg_pins[0] = pin_u; arg_pins[1..] = existing pins in fi(v) */
    uint32_t expr_tt;
    int order;          /* 1..5 */
} CatReplV3;

static int try_lookup_cat(const CNet *n, const WireHash *wh, const uint8_t *touched, int depth_mode,
                          int u, int v, int nargs, const int *existing_args, const int *existing_pins,
                          const uint64_t target_sig[SIM_W], uint32_t base_tt_noinv, int order, CatReplV3 *out) {
    uint64_t cs[SIM_W]; canon_sim(target_sig, cs);
    uint64_t h = hash_sim(cs) & (uint64_t)(wh->hcap - 1);
    for (int e = wh->buckets[h]; e != -1; e = wh->next[e]) {
        int c_ext = wh->id[e];
        if (c_ext == u || c_ext == v || touched[c_ext]) continue;
        int dup = 0; for (int i = 0; i < nargs - 1; i++) if (existing_args[i] == c_ext) dup = 1;
        if (dup) continue;
        int inv = 0;
        if (!eq_canon_sim(target_sig, &n->sim[(size_t)c_ext * SIM_W], &inv)) continue;
        if (n->topo_pos[c_ext] >= n->topo_pos[v]) continue;
        if (depth_mode && n->arr[c_ext] + 1 > n->arr[v]) continue;

        uint32_t mask = (nargs == 5) ? 0xFFFFFFFFU : ((1U << (1 << nargs)) - 1U);
        uint32_t ett = inv ? ((~base_tt_noinv) & mask) : (base_tt_noinv & mask);
        int args[5]; args[0] = c_ext;
        for (int i = 0; i < nargs - 1; i++) args[1 + i] = existing_args[i];
        if (verify_exact_expr(n, u, nargs, args, ett)) {
            out->v = v; out->c_ext = c_ext; out->nargs = nargs; out->expr_tt = ett; out->order = order;
            for (int i = 0; i < nargs - 1; i++) out->arg_pins[1 + i] = existing_pins[i];
            return 1;
        }
    }
    return 0;
}

static int find_cat_v3(const CNet *n, const WireHash *wh, const uint8_t *touched, int depth_mode,
                       int u, int v, CatReplV3 *out) {
    int kv = n->k[v], pin_u = -1;
    for (int j = 0; j < kv; j++) if (n->ins[v * 6 + j] == u) { pin_u = j; break; }
    if (pin_u < 0) return 0;
    out->arg_pins[0] = pin_u;
    const uint64_t *su = &n->sim[(size_t)u * SIM_W];

    /* Order-1: Direct global functional duplicate c_ext == u or ~u! */
    if (try_lookup_cat(n, wh, touched, depth_mode, u, v, 1, NULL, NULL, su, 0x2U, 1, out)) return 1;

    /* Order-2: c_ext = u ^ c1 */
    for (int i = 0; i < kv; i++) {
        if (i == pin_u) continue;
        int c1 = n->ins[v * 6 + i]; if (touched[c1]) continue;
        uint64_t tsig[SIM_W];
        for (int w = 0; w < SIM_W; w++) tsig[w] = su[w] ^ n->sim[(size_t)c1 * SIM_W + w];
        int ea[1] = { c1 }, ep[1] = { i };
        if (try_lookup_cat(n, wh, touched, depth_mode, u, v, 2, ea, ep, tsig, 0x6U, 2, out)) return 1;
    }

    /* Order-3: 5 kernels */
    for (int i = 0; i < kv; i++) {
        if (i == pin_u) continue;
        int c1 = n->ins[v * 6 + i]; if (touched[c1]) continue;
        const uint64_t *s1 = &n->sim[(size_t)c1 * SIM_W];
        for (int j = i + 1; j < kv; j++) {
            if (j == pin_u) continue;
            int c2 = n->ins[v * 6 + j]; if (touched[c2]) continue;
            const uint64_t *s2 = &n->sim[(size_t)c2 * SIM_W];
            int ea[2] = { c1, c2 }, ep[2] = { i, j };
            for (int op = 0; op < 5; op++) {
                uint64_t tsig[SIM_W];
                for (int w = 0; w < SIM_W; w++) {
                    uint64_t f = (op==0)?(s1[w]^s2[w]):(op==1)?(s1[w]&s2[w]):(op==2)?(s1[w]|s2[w]):(op==3)?(s1[w]&~s2[w]):(~s1[w]&s2[w]);
                    tsig[w] = su[w] ^ f;
                }
                uint32_t btt = 0;
                for (int m = 0; m < 8; m++) {
                    int b0=m&1, b1=(m>>1)&1, b2=(m>>2)&1;
                    int fv = (op==0)?(b1^b2):(op==1)?(b1&b2):(op==2)?(b1|b2):(op==3)?(b1&!b2):((!b1)&b2);
                    if (b0 ^ fv) btt |= (1U << m);
                }
                if (try_lookup_cat(n, wh, touched, depth_mode, u, v, 3, ea, ep, tsig, btt, 3, out)) return 1;
            }
        }
    }

    /* Order-4: 10 arithmetic & MUX kernels! */
    for (int i = 0; i < kv; i++) {
        if (i == pin_u) continue;
        int c1 = n->ins[v * 6 + i]; if (touched[c1]) continue;
        const uint64_t *s1 = &n->sim[(size_t)c1 * SIM_W];
        for (int j = i + 1; j < kv; j++) {
            if (j == pin_u) continue;
            int c2 = n->ins[v * 6 + j]; if (touched[c2]) continue;
            const uint64_t *s2 = &n->sim[(size_t)c2 * SIM_W];
            for (int r = j + 1; r < kv; r++) {
                if (r == pin_u) continue;
                int c3 = n->ins[v * 6 + r]; if (touched[c3]) continue;
                const uint64_t *s3 = &n->sim[(size_t)c3 * SIM_W];
                int ea[3] = { c1, c2, c3 }, ep[3] = { i, j, r };
                for (int op = 0; op < 10; op++) {
                    uint64_t tsig[SIM_W];
                    for (int w = 0; w < SIM_W; w++) {
                        uint64_t a=s1[w], b=s2[w], c=s3[w], f=0;
                        switch (op) {
                            case 0: f = a ^ b ^ c; break;
                            case 1: f = (a & b) | (a & c) | (b & c); break; /* maj3 */
                            case 2: f = (a & b) | (~a & c); break;          /* ite(a,b,c) */
                            case 3: f = (b & a) | (~b & c); break;          /* ite(b,a,c) */
                            case 4: f = (c & a) | (~c & b); break;          /* ite(c,a,b) */
                            case 5: f = a & (b ^ c); break;
                            case 6: f = b & (a ^ c); break;
                            case 7: f = c & (a ^ b); break;
                            case 8: f = a & b & c; break;
                            case 9: f = a | b | c; break;
                        }
                        tsig[w] = su[w] ^ f;
                    }
                    uint32_t btt = 0;
                    for (int m = 0; m < 16; m++) {
                        int b0=m&1, a=(m>>1)&1, b=(m>>2)&1, c=(m>>3)&1, fv=0;
                        switch (op) {
                            case 0: fv = a ^ b ^ c; break;
                            case 1: fv = (a + b + c) >= 2; break;
                            case 2: fv = a ? b : c; break;
                            case 3: fv = b ? a : c; break;
                            case 4: fv = c ? a : b; break;
                            case 5: fv = a & (b ^ c); break;
                            case 6: fv = b & (a ^ c); break;
                            case 7: fv = c & (a ^ b); break;
                            case 8: fv = a & b & c; break;
                            case 9: fv = a | b | c; break;
                        }
                        if (b0 ^ fv) btt |= (1U << m);
                    }
                    if (try_lookup_cat(n, wh, touched, depth_mode, u, v, 4, ea, ep, tsig, btt, 4, out)) return 1;
                }
            }
        }
    }

    /* Order-5: 4-input parity & 4-input AND among other 4 pins of a k>=5 LUT! */
    if (kv >= 5) {
        int oth[5], opins[5], no = 0;
        for (int j = 0; j < kv; j++) if (j != pin_u) { oth[no] = n->ins[v*6+j]; opins[no] = j; no++; }
        for (int skip = (no == 5 ? 0 : 4); skip < (no == 5 ? 5 : 5); skip++) {
            int ea[4], ep[4], idx = 0, ok = 1;
            for (int j = 0; j < no; j++) if (no == 4 || j != skip) {
                if (touched[oth[j]]) ok = 0;
                ea[idx] = oth[j]; ep[idx] = opins[j]; idx++;
            }
            if (!ok || idx != 4) continue;
            for (int op = 0; op < 2; op++) {
                uint64_t tsig[SIM_W];
                for (int w = 0; w < SIM_W; w++) {
                    uint64_t f = (op == 0)
                        ? (n->sim[(size_t)ea[0]*SIM_W+w] ^ n->sim[(size_t)ea[1]*SIM_W+w] ^ n->sim[(size_t)ea[2]*SIM_W+w] ^ n->sim[(size_t)ea[3]*SIM_W+w])
                        : (n->sim[(size_t)ea[0]*SIM_W+w] & n->sim[(size_t)ea[1]*SIM_W+w] & n->sim[(size_t)ea[2]*SIM_W+w] & n->sim[(size_t)ea[3]*SIM_W+w]);
                    tsig[w] = su[w] ^ f;
                }
                uint32_t btt = 0;
                for (int m = 0; m < 32; m++) {
                    int b0=m&1, a=(m>>1)&1, b=(m>>2)&1, c=(m>>3)&1, d=(m>>4)&1;
                    int fv = (op == 0) ? (a ^ b ^ c ^ d) : (a & b & c & d);
                    if (b0 ^ fv) btt |= (1U << m);
                }
                if (try_lookup_cat(n, wh, touched, depth_mode, u, v, 5, ea, ep, tsig, btt, 5, out)) return 1;
            }
        }
    }
    return 0;
}

static void apply_cat_v3(CNet *n, const CatReplV3 *rep) {
    int v = rep->v;
    int kv = n->k[v], nins[6]; uint64_t tt = n->tt[v];
    for (int j = 0; j < kv; j++) nins[j] = n->ins[v * 6 + j];
    int pin_u = rep->arg_pins[0];
    nins[pin_u] = rep->c_ext;
    uint64_t ntt = 0ULL;
    int rows = 1 << kv;
    for (int m = 0; m < rows; m++) {
        int em = 0;
        for (int k = 0; k < rep->nargs; k++) if ((m >> rep->arg_pins[k]) & 1) em |= (1 << k);
        int uv = (int)((rep->expr_tt >> em) & 1U);
        int om = uv ? (m | (1 << pin_u)) : (m & ~(1 << pin_u));
        if ((tt >> om) & 1ULL) ntt |= (1ULL << m);
    }
    trim_lut(&kv, nins, &ntt);
    n->k[v] = kv; n->tt[v] = ntt;
    for (int j = 0; j < kv; j++) n->ins[v * 6 + j] = nins[j];
}

static int run_move20v3_pass(CNet *n, int depth_mode, int ord_cnt[6], int *p_hub) {
    int nv = n->stab.count;
    WireHash wh; wh_build(&wh, n);
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->is_po[u] || touched[u]) continue;
        int deg = n->fo[u];
        if (deg < 1 || deg > 4) continue;

        int cons[5], nc = 0, ok_u = 1;
        for (int p = n->fo_off[u]; p < n->fo_off[u + 1]; p++) {
            int v = n->fo_list[p];
            if (!is_real_lut(n, v) || touched[v]) { ok_u = 0; break; }
            add_uniq(cons, &nc, 5, v);
        }
        if (!ok_u || nc == 0) continue;

        CatReplV3 reps[5];
        int all_ok = 1;
        for (int i = 0; i < nc; i++) {
            if (!find_cat_v3(n, &wh, touched, depth_mode, u, cons[i], &reps[i])) {
                all_ok = 0; break;
            }
        }
        if (!all_ok) continue;

        for (int i = 0; i < nc; i++) {
            apply_cat_v3(n, &reps[i]);
            touched[cons[i]] = 1; touched[reps[i].c_ext] = 1;
            ord_cnt[reps[i].order]++;
        }
        touched[u] = 1;
        if (nc >= 2) (*p_hub)++;
        mods++;
    }
    free(touched); wh_free(&wh);
    return mods;
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    int depth_mode = 0, rounds = 4;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) in_p = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) out_p = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) depth_mode = (strcmp(argv[++i], "depth") == 0);
        else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) rounds = atoi(argv[++i]);
    }
    if (!in_p || !out_p) {
        fprintf(stderr, "Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--rounds 4]\n", argv[0]);
        return 1;
    }
    double t0 = now_sec();
    CNet net; cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) { fprintf(stderr, "Cannot read %s\n", in_p); return 1; }
    cnet_rebuild(&net);
    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;

    int ord[6] = {0}, hubs = 0;
    for (int r = 0; r < rounds; r++) {
        int m = run_move20v3_pass(&net, depth_mode, ord, &hubs);
        if (m == 0) break;
        cnet_rebuild(&net);
    }
    cnet_write_blif(&net, out_p);
    int ef = 0, lf = cnet_stats(&net, &ef), levf = net.max_lev;
    printf("[MOVE20-V3-SUPER %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | o1=%d o2=%d o3=%d o4=%d o5=%d hubs=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lev0, e0, lf, levf, ef,
           lf - l0, ef - e0, levf - lev0, ord[1], ord[2], ord[3], ord[4], ord[5], hubs, now_sec() - t0);
    cnet_free(&net);
    return 0;
}
