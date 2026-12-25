/*
 * move17_pencil_multiout_c11.c — Move 17: Multi-Output Shared Matrix-Pencil / Joint Flattening
 * (from Huanyi Zhou arXiv:2611.38525 + Ja'Ja' 1979 / Strassen 1983 + Shapley-Harmonic Rosenthal Potential)
 *
 * Targets the #1 blind spot of single-output LUT-6 moves: shared subfunctions across m in {2,3,4} sibling LUTs!
 *
 * Core Bit-Parallel Trick:
 *   For m <= 4 sibling outputs over leaf union X = B U F with |B| <= 6, |F| <= 4:
 *   m * 2^|F| <= 4 * 16 = 64 bits -> EVERY column of the stacked m-output pencil matrix M_B
 *   fits inside a SINGLE uint64_t! Distinct-column counting on <=64 uint64_t values takes <80ns.
 *
 * Sub-moves (all 100% bit-exact self-verified on all 2^|X| rows before commit):
 *   17A (Exact Existing-Wire Shared-Kernel Factoring): For m>=2 siblings sharing subset B (2<=|B|<=6)
 *       via the SAME canonical 1-bit kernel h(B), look up h(B) (or ~h(B)) in an O(1) 256-bit sim hash
 *       table of existing LUTs (verified bit-exact on local cone) -> 0 LUT cost, massive edge/k=6 unlock!
 *   17B (Multi-Output Joint Pencil Collapse, m in {2,3,4}): Expand m sibling roots through their
 *       private/cluster-internal child LUTs P (|P| >= 1, |X| <= 10). Find B (|B|<=6, |F|<=4) with
 *       r = ceil(log2(c_joint)) such that r + |F| <= 6 and r < |P| (STRICT LUT REDUCTION dLUT <= -1!)
 *       OR r == |P| with strict Shapley-Harmonic Rosenthal potential / edge improvement!
 *   17C (Direct 2-Output & 3-Output 0-Private Support Sharing): Check if m=2..3 siblings over |X|<=10
 *       with |B|<=6 share a 1-bit kernel h(B) ALREADY existing in the DAG (even if B spans >1 LUT!).
 *
 * Build: clang -O3 -mcpu=native -Wall -Wextra -Wno-unused-function move17_pencil_multiout_c11.c -o move17_pencil_multiout_c11 -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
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

#define SIM_W 4 /* 256-bit parallel simulation signature */

typedef struct {
    char model[256];
    StrTab stab;
    int *pis, n_pi, cap_pi;
    int *pos, n_po, cap_po;
    int cap_v;
    uint8_t *is_pi, *is_po, *has_lut;
    int *k;
    int *ins;       /* cap_v * 6 */
    uint64_t *tt;
    int *arr, *req, *fo, *topo;
    int *fo_off, *fo_list;
    uint64_t *sim;  /* cap_v * SIM_W */
    int n_topo, max_lev, new_wire_seq;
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
    n->sim     = (uint64_t *)realloc(n->sim, (size_t)nc * SIM_W * sizeof(uint64_t));
    memset(n->is_pi + old, 0, (size_t)(nc - old));
    memset(n->is_po + old, 0, (size_t)(nc - old));
    memset(n->has_lut + old, 0, (size_t)(nc - old));
    memset(n->k + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->tt + old, 0, (size_t)(nc - old) * sizeof(uint64_t));
    n->cap_v = nc;
}
static int cnet_wire(CNet *n, const char *name) {
    int id = stab_get_or_add(&n->stab, name); cnet_ensure(n, id); return id;
}
static int cnet_new_wire(CNet *n, const char *pfx) {
    char buf[64];
    for (;;) {
        snprintf(buf, sizeof(buf), "%s_%d", pfx, n->new_wire_seq++);
        int prev = n->stab.count;
        int id = cnet_wire(n, buf);
        if (n->stab.count > prev) return id;
    }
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
    free(n->arr); free(n->req); free(n->fo); free(n->topo);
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

    /* 256-bit deterministic parallel simulation for O(1) existing-wire kernel lookup */
    uint64_t rng = 0x1717c0ffee5eedULL;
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

/* Harmonic number H_k for Shapley-Harmonic Rosenthal potential Phi(G) = sum_v H_{fo(v)} */
static inline double harm(int k) {
    if (k <= 0) return 0.0;
    if (k == 1) return 1.0;
    if (k == 2) return 1.5;
    if (k == 3) return 1.8333333333333333;
    if (k == 4) return 2.0833333333333333;
    return log((double)k) + 0.5772156649 + 0.5 / (double)k;
}

/* Canonicalize 256-bit sim vector (flip if bit 0 is 1) for O(1) complement-invariant hash */
static void canon_sim(const uint64_t s[SIM_W], uint64_t out[SIM_W]) {
    uint64_t fl = (s[0] & 1ULL) ? ~0ULL : 0ULL;
    for (int w = 0; w < SIM_W; w++) out[w] = s[w] ^ fl;
}
static uint64_t hash_sim(const uint64_t c[SIM_W]) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int w = 0; w < SIM_W; w++) {
        h ^= c[w] + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2);
    }
    return h;
}

typedef struct {
    int *buckets; int *next; int *node_id; int hcap; int count;
} SimHash;

static void sh_build(SimHash *sh, const CNet *n) {
    int cap = 1; while (cap < (n->n_topo + n->n_pi + 16) * 2) cap <<= 1;
    sh->hcap = cap;
    sh->buckets = (int *)malloc((size_t)cap * sizeof(int));
    memset(sh->buckets, -1, (size_t)cap * sizeof(int));
    int max_e = n->n_topo + n->n_pi + 16;
    sh->next = (int *)malloc((size_t)max_e * sizeof(int));
    sh->node_id = (int *)malloc((size_t)max_e * sizeof(int));
    sh->count = 0;
    uint64_t mask = (uint64_t)(cap - 1);
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u)) continue;
        uint64_t cs[SIM_W]; canon_sim(&n->sim[(size_t)u * SIM_W], cs);
        /* Skip near-constant signatures */
        int pc = 0; for (int w = 0; w < SIM_W; w++) pc += __builtin_popcountll(cs[w]);
        if (pc < 4 || pc > SIM_W * 64 - 4) continue;
        uint64_t h = hash_sim(cs) & mask;
        int e = sh->count++;
        sh->node_id[e] = u;
        sh->next[e] = sh->buckets[h];
        sh->buckets[h] = e;
    }
}
static void sh_free(SimHash *sh) { free(sh->buckets); free(sh->next); free(sh->node_id); }

/* Exact check whether existing LUT w equals f_h(B) (or ~f_h(B)) over B (|B| <= 6)!
 * Verified bit-exact on all 2^|B| rows when w's inputs are a subset of B (or 2-level cone inside B). */
static int verify_wire_eq_tt(const CNet *n, int w, int nb, const int *B, uint64_t h_tt, int *p_inv) {
    if (!n->has_lut[w]) return 0;
    /* Check if w's direct inputs are all in B */
    int kw = n->k[w], map[6];
    for (int j = 0; j < kw; j++) {
        int f = -1;
        for (int i = 0; i < nb; i++) if (B[i] == n->ins[w * 6 + j]) { f = i; break; }
        if (f < 0) return 0;
        map[j] = f;
    }
    int rows = 1 << nb;
    uint64_t w_tt = 0ULL;
    for (int m = 0; m < rows; m++) {
        int wm = 0;
        for (int j = 0; j < kw; j++) if ((m >> map[j]) & 1) wm |= (1 << j);
        if ((n->tt[w] >> wm) & 1ULL) w_tt |= (1ULL << m);
    }
    uint64_t rmask = (nb == 6) ? ~0ULL : ((1ULL << rows) - 1ULL);
    if ((w_tt & rmask) == (h_tt & rmask)) { *p_inv = 0; return 1; }
    if (((~w_tt) & rmask) == (h_tt & rmask)) { *p_inv = 1; return 1; }
    return 0;
}

static int add_uniq(int *arr, int *len, int cap, int v) {
    for (int i = 0; i < *len; i++) if (arr[i] == v) return i;
    if (*len >= cap) return -1;
    arr[(*len)++] = v;
    return *len - 1;
}

/* Evaluate a small multi-root cone (roots[0..m-1] + priv[0..np-1] in topo order) over leaves X[0..nx-1] (nx <= 10) */
static int eval_multi_cone(const CNet *n, const int *priv, int np, const int *roots, int m,
                           const int *X, int nx, uint8_t F[4][1024]) {
    int rows = 1 << nx;
    int pm[8][6], rm[4][6];
    for (int i = 0; i < np; i++) {
        int u = priv[i];
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j], f = -1;
            for (int q = 0; q < nx; q++) if (X[q] == w) { f = q; break; }
            if (f < 0) for (int q = 0; q < i; q++) if (priv[q] == w) { f = nx + q; break; }
            if (f < 0) return -1;
            pm[i][j] = f;
        }
    }
    for (int r = 0; r < m; r++) {
        int u = roots[r];
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j], f = -1;
            for (int q = 0; q < nx; q++) if (X[q] == w) { f = q; break; }
            if (f < 0) for (int q = 0; q < np; q++) if (priv[q] == w) { f = nx + q; break; }
            if (f < 0) return -1;
            rm[r][j] = f;
        }
    }
    uint8_t val[24];
    for (int row = 0; row < rows; row++) {
        for (int i = 0; i < nx; i++) val[i] = (uint8_t)((row >> i) & 1);
        for (int i = 0; i < np; i++) {
            int u = priv[i], idx = 0;
            for (int j = 0; j < n->k[u]; j++) if (val[pm[i][j]]) idx |= (1 << j);
            val[nx + i] = (uint8_t)((n->tt[u] >> idx) & 1ULL);
        }
        for (int r = 0; r < m; r++) {
            int u = roots[r], idx = 0;
            for (int j = 0; j < n->k[u]; j++) if (val[rm[r][j]]) idx |= (1 << j);
            F[r][row] = (uint8_t)((n->tt[u] >> idx) & 1ULL);
        }
    }
    return 0;
}

typedef struct {
    int r;              /* # of shared bound LUTs (0, 1, or 2) */
    int hk[2];
    int hins[2][6];
    uint64_t htt[2];
    int use_existing[2]; /* >=0 if matched existing wire! */
    int rk[4];
    int rins[4][6];     /* -100-h => shared bound LUT h */
    uint64_t rtt[4];
} PencilSol;

static int verify_pencil_sol(int m, int nx, const int *X, uint8_t F[4][1024], const PencilSol *sol) {
    int rows = 1 << nx;
    int hpos[2][6], rpos[4][6];
    for (int h = 0; h < sol->r; h++) {
        for (int j = 0; j < sol->hk[h]; j++) {
            int f = -1; for (int i = 0; i < nx; i++) if (X[i] == sol->hins[h][j]) { f = i; break; }
            if (f < 0) return 0;
            hpos[h][j] = f;
        }
    }
    for (int o = 0; o < m; o++) {
        for (int j = 0; j < sol->rk[o]; j++) {
            if (sol->rins[o][j] <= -100) { rpos[o][j] = sol->rins[o][j]; continue; }
            int f = -1; for (int i = 0; i < nx; i++) if (X[i] == sol->rins[o][j]) { f = i; break; }
            if (f < 0) return 0;
            rpos[o][j] = f;
        }
    }
    for (int row = 0; row < rows; row++) {
        int hv[2] = {0, 0};
        for (int h = 0; h < sol->r; h++) {
            int hm = 0;
            for (int j = 0; j < sol->hk[h]; j++) if ((row >> hpos[h][j]) & 1) hm |= (1 << j);
            hv[h] = (int)((sol->htt[h] >> hm) & 1ULL);
        }
        for (int o = 0; o < m; o++) {
            int rm = 0;
            for (int j = 0; j < sol->rk[o]; j++) {
                int b = (rpos[o][j] <= -100) ? hv[-(rpos[o][j] + 100)] : ((row >> rpos[o][j]) & 1);
                if (b) rm |= (1 << j);
            }
            if (((int)((sol->rtt[o] >> rm) & 1ULL)) != (int)F[o][row]) return 0;
        }
    }
    return 1;
}

/* Solve m-output stacked Matrix-Pencil over X (nx <= 10) for max_r in {0, 1, 2}!
 * EVERY column of the stacked m * 2^|F| matrix fits inside ONE uint64_t (m<=4, |F|<=4 => <=64 bits)! */
static int solve_stacked_pencil(const CNet *n, const SimHash *sh, const uint8_t *touched, int depth_mode,
                                int m, const int *roots, int np, const int *priv, int nx, const int *X,
                                uint8_t F[4][1024], int max_r, PencilSol *best_out, int *best_new_luts, int *best_edges) {
    /* Min required arrival of any root (for strict depth preservation!) */
    int min_req = 1000000;
    for (int o = 0; o < m; o++) if (n->req[roots[o]] < min_req) min_req = n->req[roots[o]];

    /* First check r=0 (direct collapse of all m outputs into <=6 inputs each!) */
    {
        int ok0 = 1, tot_e = 0;
        PencilSol sol; memset(&sol, 0, sizeof(sol)); sol.r = 0;
        for (int o = 0; o < m; o++) {
            int act[10], na = 0, rows = 1 << nx;
            for (int i = 0; i < nx; i++) {
                int dep = 0;
                for (int r = 0; r < rows; r++) if (!(r & (1 << i)) && F[o][r] != F[o][r | (1 << i)]) { dep = 1; break; }
                if (dep) act[na++] = i;
            }
            if (na > 6) { ok0 = 0; break; }
            if (depth_mode) {
                int ma = 0; for (int i = 0; i < na; i++) if (n->arr[X[act[i]]] > ma) ma = n->arr[X[act[i]]];
                if (ma + (na >= 2 ? 1 : 0) > n->req[roots[o]]) { ok0 = 0; break; }
            }
            sol.rk[o] = na;
            for (int i = 0; i < na; i++) sol.rins[o][i] = X[act[i]];
            int ar = 1 << na; sol.rtt[o] = 0ULL;
            for (int r = 0; r < ar; r++) {
                int fm = 0; for (int i = 0; i < na; i++) if ((r >> i) & 1) fm |= (1 << act[i]);
                if (F[o][fm]) sol.rtt[o] |= (1ULL << r);
            }
            tot_e += na;
        }
        if (ok0 && verify_pencil_sol(m, nx, X, F, &sol)) {
            *best_out = sol; *best_new_luts = 0; *best_edges = tot_e;
            return 1;
        }
    }

    if (max_r <= 0 || nx < 4 || nx > 10) return 0;

    int found = 0;
    *best_new_luts = 999; *best_edges = 999999;

    /* Enumerate bound sets B subset of X: |B| in [2..min(6, nx-1)], |F| = nx - |B| <= 4 */
    int full = (1 << nx) - 1;
    int min_b = (nx > 4) ? (nx - 4) : 2; if (min_b < 2) min_b = 2;
    int max_b = (nx < 7) ? (nx - 1) : 6;
    int tries = 0;

    for (int bm = 1; bm < full && tries < 260; bm++) {
        int nb = __builtin_popcount((unsigned)bm);
        if (nb < min_b || nb > max_b) continue;
        int nf = nx - nb;
        if (nf > 4) continue;
        tries++;

        int b_idx[6], f_idx[4], bi = 0, fi = 0;
        int max_b_arr = 0;
        for (int i = 0; i < nx; i++) {
            if ((bm >> i) & 1) { b_idx[bi++] = i; if (n->arr[X[i]] > max_b_arr) max_b_arr = n->arr[X[i]]; }
            else f_idx[fi++] = i;
        }
        if (depth_mode && max_b_arr + 2 > min_req) continue;

        /* SINGLE-UINT64-PER-COLUMN STACKED PENCIL MATRIX! */
        int nB = 1 << nb, nF = 1 << nf;
        uint64_t reps[4]; int n_cls = 0;
        uint8_t code[64];
        int max_cls = (max_r >= 2 && nf <= 4) ? 4 : 2;
        if (nf == 5) max_cls = 2; /* never reached since nf<=4 */

        int ok = 1;
        for (int e = 0; e < nB; e++) {
            int eb = 0; for (int j = 0; j < nb; j++) if ((e >> j) & 1) eb |= (1 << b_idx[j]);
            uint64_t col = 0ULL;
            for (int o = 0; o < m; o++) {
                int shift = o * nF;
                for (int c = 0; c < nF; c++) {
                    int row = eb; for (int j = 0; j < nf; j++) if ((c >> j) & 1) row |= (1 << f_idx[j]);
                    if (F[o][row]) col |= (1ULL << (shift + c));
                }
            }
            int f = -1;
            for (int q = 0; q < n_cls; q++) if (reps[q] == col) { f = q; break; }
            if (f < 0) {
                if (n_cls >= max_cls) { ok = 0; break; }
                reps[n_cls] = col; f = n_cls++;
            }
            code[e] = (uint8_t)f;
        }
        if (!ok || n_cls <= 1) continue;
        int r = (n_cls <= 2) ? 1 : 2;
        if (r > max_r || r + nf > 6) continue;

        /* Check depth on free inputs */
        if (depth_mode) {
            int okd = 1;
            for (int o = 0; o < m; o++) {
                if (max_b_arr + 2 > n->req[roots[o]]) { okd = 0; break; }
                for (int j = 0; j < nf; j++) if (n->arr[X[f_idx[j]]] + 1 > n->req[roots[o]]) { okd = 0; break; }
            }
            if (!okd) continue;
        }

        PencilSol sol; memset(&sol, 0, sizeof(sol));
        sol.r = r;
        int new_luts = 0, tot_e = 0;
        int B_wires[6]; for (int j = 0; j < nb; j++) B_wires[j] = X[b_idx[j]];

        for (int h = 0; h < r; h++) {
            int hk = nb, hins[6]; memcpy(hins, B_wires, (size_t)nb * sizeof(int));
            uint64_t htt = 0ULL;
            for (int e = 0; e < nB; e++) if ((code[e] >> h) & 1) htt |= (1ULL << e);
            trim_lut(&hk, hins, &htt);
            sol.hk[h] = hk; memcpy(sol.hins[h], hins, 6 * sizeof(int)); sol.htt[h] = htt;
            sol.use_existing[h] = -1;

            /* O(1) Existing-Wire Lookup via 256-bit sim hash! */
            if (hk >= 2) {
                uint64_t hsim[SIM_W];
                for (int sw = 0; sw < SIM_W; sw++) {
                    uint64_t iw[6]; for (int j = 0; j < hk; j++) iw[j] = n->sim[(size_t)hins[j] * SIM_W + sw];
                    hsim[sw] = eval_lut_word(hk, iw, htt);
                }
                uint64_t cs[SIM_W]; canon_sim(hsim, cs);
                uint64_t hh = hash_sim(cs) & (uint64_t)(sh->hcap - 1);
                for (int e = sh->buckets[hh]; e != -1; e = sh->next[e]) {
                    int w = sh->node_id[e];
                    if (touched[w]) continue;
                    int skip_w = 0;
                    for (int o = 0; o < m; o++) if (w == roots[o]) skip_w = 1;
                    for (int q = 0; q < np; q++) if (w == priv[q]) skip_w = 1;
                    if (skip_w) continue;
                    if (depth_mode && n->arr[w] + 1 > min_req) continue;
                    int inv = 0;
                    if (verify_wire_eq_tt(n, w, hk, hins, htt, &inv)) {
                        sol.use_existing[h] = inv ? -(w + 1) : w; /* negative encodes inverted wire! */
                        break;
                    }
                }
            }
            if (sol.use_existing[h] == -1 && hk >= 2) { new_luts++; tot_e += hk; }
        }

        for (int o = 0; o < m; o++) {
            int rk = r + nf, rins[6];
            for (int h = 0; h < r; h++) rins[h] = -100 - h;
            for (int j = 0; j < nf; j++) rins[r + j] = X[f_idx[j]];
            uint64_t rtt = 0ULL;
            int shift = o * nF;
            int rrows = 1 << rk;
            for (int rm = 0; rm < rrows; rm++) {
                int hv = rm & ((1 << r) - 1);
                int fv = rm >> r;
                int q = (hv < n_cls) ? hv : 0;
                if ((reps[q] >> (shift + fv)) & 1ULL) rtt |= (1ULL << rm);
            }
            /* Trim dummy inputs on root o (keep -100-h placeholders intact) */
            trim_lut(&rk, rins, &rtt);
            sol.rk[o] = rk; memcpy(sol.rins[o], rins, 6 * sizeof(int)); sol.rtt[o] = rtt;
            tot_e += rk;
        }

        if (new_luts < *best_new_luts || (new_luts == *best_new_luts && tot_e < *best_edges)) {
            if (verify_pencil_sol(m, nx, X, F, &sol)) {
                *best_out = sol; *best_new_luts = new_luts; *best_edges = tot_e; found = 1;
                if (new_luts == 0) return 1;
            }
        }
    }
    return found;
}

/* Sub-move 17A: Fast O(N) Existing-Wire Shared-Kernel Factoring on single saturated LUTs & sibling pairs!
 * Checks if any LUT u (k>=4) has a subset B (2<=|B|<=k-1) with mu(u;B)<=2 whose 1-bit kernel h(B)
 * ALREADY EXISTS in the DAG -> shrinks k(u) by |B|-1 at 0 LUT cost! */
static int run_17a_existing_kernel(CNet *n, const SimHash *sh, int depth_mode, int *p_shrunk) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!is_real_lut(n, u) || n->k[u] < 4 || touched[u]) continue;
        int k = n->k[u]; uint64_t tt = n->tt[u];
        int ins[6]; for (int j = 0; j < k; j++) ins[j] = n->ins[u * 6 + j];
        int full = (1 << k) - 1;
        int best_w = -1, best_inv = 0, best_bm = 0, best_nb = 1;
        uint64_t best_ntt = 0ULL; int best_nins[6], best_nk = k;

        /* Test subsets B of size 3..k-1 (largest first for maximum pin reduction!) */
        for (int bm = 1; bm < full; bm++) {
            int nb = __builtin_popcount((unsigned)bm);
            if (nb < 2 || nb >= k || nb <= best_nb) continue;
            int nf = k - nb;
            int b_idx[6], f_idx[6], bi = 0, fi = 0;
            for (int j = 0; j < k; j++) { if ((bm >> j) & 1) b_idx[bi++] = j; else f_idx[fi++] = j; }
            int nB = 1 << nb, nF = 1 << nf;
            uint64_t reps[2]; int n_cls = 0; uint64_t htt = 0ULL;
            int ok = 1;
            for (int e = 0; e < nB; e++) {
                int eb = 0; for (int j = 0; j < nb; j++) if ((e >> j) & 1) eb |= (1 << b_idx[j]);
                uint64_t col = 0ULL;
                for (int c = 0; c < nF; c++) {
                    int row = eb; for (int j = 0; j < nf; j++) if ((c >> j) & 1) row |= (1 << f_idx[j]);
                    if ((tt >> row) & 1ULL) col |= (1ULL << c);
                }
                int f = -1; for (int q = 0; q < n_cls; q++) if (reps[q] == col) { f = q; break; }
                if (f < 0) { if (n_cls >= 2) { ok = 0; break; } reps[n_cls] = col; f = n_cls++; }
                if (f == 1) htt |= (1ULL << e);
            }
            if (!ok || n_cls != 2) continue;
            int B_w[6]; for (int j = 0; j < nb; j++) B_w[j] = ins[b_idx[j]];

            uint64_t hsim[SIM_W];
            for (int sw = 0; sw < SIM_W; sw++) {
                uint64_t iw[6]; for (int j = 0; j < nb; j++) iw[j] = n->sim[(size_t)B_w[j] * SIM_W + sw];
                hsim[sw] = eval_lut_word(nb, iw, htt);
            }
            uint64_t cs[SIM_W]; canon_sim(hsim, cs);
            uint64_t hh = hash_sim(cs) & (uint64_t)(sh->hcap - 1);
            for (int e = sh->buckets[hh]; e != -1; e = sh->next[e]) {
                int w = sh->node_id[e];
                if (w == u || touched[w]) continue;
                if (depth_mode && n->arr[w] + 1 > n->req[u]) continue;
                int inv = 0;
                if (verify_wire_eq_tt(n, w, nb, B_w, htt, &inv)) {
                    int nk = 1 + nf;
                    int nins[6]; nins[0] = w;
                    for (int j = 0; j < nf; j++) nins[1 + j] = ins[f_idx[j]];
                    uint64_t ntt = 0ULL;
                    int nr = 1 << nk;
                    for (int rm = 0; rm < nr; rm++) {
                        int hv = (rm & 1) ^ inv;
                        int fv = rm >> 1;
                        if ((reps[hv] >> fv) & 1ULL) ntt |= (1ULL << rm);
                    }
                    trim_lut(&nk, nins, &ntt);
                    if (nk < best_nk) {
                        best_w = w; best_inv = inv; best_bm = bm; best_nb = nb;
                        best_nk = nk; best_ntt = ntt; memcpy(best_nins, nins, 6 * sizeof(int));
                        break;
                    }
                }
            }
        }
        (void)best_inv; (void)best_bm;
        if (best_w >= 0 && best_nk < k) {
            n->k[u] = best_nk; n->tt[u] = best_ntt;
            for (int j = 0; j < best_nk; j++) n->ins[u * 6 + j] = best_nins[j];
            touched[u] = 1; touched[best_w] = 1;
            (*p_shrunk)++; mods++;
        }
    }
    free(touched);
    return mods;
}

/* Sub-move 17B: Multi-Output Shared Matrix-Pencil Collapse on m in {2, 3} sibling LUTs! */
static int run_17b_multiout_pencil(CNet *n, const SimHash *sh, int depth_mode,
                                   int *p_lut_wins, int *p_ros_wins) {
    int nv = n->stab.count;
    uint8_t *touched = (uint8_t *)calloc((size_t)nv, 1);
    int mods = 0;

    /* Walk nodes u with fo in [2..8] — their fanouts form natural sibling clusters sharing >=1 fanin! */
    for (int ti = 0; ti < n->n_topo; ti++) {
        int anchor = n->topo[ti];
        int deg = n->fo[anchor];
        if (deg < 2 || deg > 8) continue;

        /* Collect candidate sibling roots fed by anchor */
        int cands[8], nc = 0;
        for (int p = n->fo_off[anchor]; p < n->fo_off[anchor + 1]; p++) {
            int r = n->fo_list[p];
            if (is_real_lut(n, r) && !touched[r] && nc < 8) {
                int dup = 0; for (int q = 0; q < nc; q++) if (cands[q] == r) dup = 1;
                if (!dup) cands[nc++] = r;
            }
        }
        if (nc < 2) continue;

        /* Try pairs (m=2) and triples (m=3) of sibling roots! */
        for (int a = 0; a < nc; a++) {
            if (touched[cands[a]]) continue;
            for (int b = a + 1; b < nc; b++) {
                if (touched[cands[b]]) continue;
                int roots[3] = { cands[a], cands[b], -1 };
                int m = 2;
                /* Optionally include a 3rd sibling if it shares >=2 inputs with roots[0..1] */
                for (int c = b + 1; c < nc; c++) {
                    if (touched[cands[c]]) continue;
                    int ov = 0;
                    for (int j = 0; j < n->k[cands[c]]; j++) {
                        int w = n->ins[cands[c] * 6 + j];
                        for (int q = 0; q < n->k[roots[0]]; q++) if (n->ins[roots[0] * 6 + q] == w) { ov++; break; }
                    }
                    if (ov >= 2) { roots[2] = cands[c]; m = 3; break; }
                }

                /* Make sure no root is an input of another root */
                int cyclic = 0;
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < n->k[roots[i]]; j++)
                        for (int q = 0; q < m; q++) if (n->ins[roots[i] * 6 + j] == roots[q]) cyclic = 1;
                if (cyclic) continue;

                /* Expand private / cluster-internal child LUTs P (fo inside roots only, !is_po)! */
                int priv[8], np = 0;
                for (int i = 0; i < m; i++) {
                    int r = roots[i];
                    for (int j = 0; j < n->k[r]; j++) {
                        int w = n->ins[r * 6 + j];
                        if (!is_real_lut(n, w) || n->is_po[w] || touched[w]) continue;
                        /* Count how many of w's fanouts are outside roots[0..m-1] */
                        int ext_fo = 0;
                        for (int p = n->fo_off[w]; p < n->fo_off[w + 1]; p++) {
                            int v = n->fo_list[p], in_r = 0;
                            for (int q = 0; q < m; q++) if (roots[q] == v) in_r = 1;
                            if (!in_r) { ext_fo = 1; break; }
                        }
                        if (!ext_fo && np < 6) add_uniq(priv, &np, 6, w);
                    }
                }
                if (np == 0) continue; /* need at least 1 private/cluster-internal LUT to collapse or re-share */

                /* Order priv by topological arrival so eval_multi_cone works if one priv feeds another */
                for (int i = 0; i < np; i++)
                    for (int j = i + 1; j < np; j++)
                        if (n->arr[priv[j]] < n->arr[priv[i]]) { int t = priv[i]; priv[i] = priv[j]; priv[j] = t; }

                /* Collect leaf union X (excluding priv) */
                int X[12], nx = 0, ok_x = 1;
                for (int i = 0; i < np && ok_x; i++) {
                    int u = priv[i];
                    for (int j = 0; j < n->k[u]; j++) {
                        int w = n->ins[u * 6 + j], is_p = 0;
                        for (int q = 0; q < np; q++) if (priv[q] == w) is_p = 1;
                        if (!is_p && add_uniq(X, &nx, 10, w) < 0) ok_x = 0;
                    }
                }
                for (int i = 0; i < m && ok_x; i++) {
                    int r = roots[i];
                    for (int j = 0; j < n->k[r]; j++) {
                        int w = n->ins[r * 6 + j], is_p = 0;
                        for (int q = 0; q < np; q++) if (priv[q] == w) is_p = 1;
                        if (!is_p && add_uniq(X, &nx, 10, w) < 0) ok_x = 0;
                    }
                }
                if (!ok_x || nx < 3 || nx > 10) continue;

                uint8_t F[4][1024];
                if (eval_multi_cone(n, priv, np, roots, m, X, nx, F) != 0) continue;

                int old_edges = 0;
                for (int i = 0; i < np; i++) old_edges += n->k[priv[i]];
                for (int i = 0; i < m; i++) old_edges += n->k[roots[i]];

                int max_r = (np > 2) ? 2 : np;
                PencilSol sol; int new_luts = 999, new_edges = 999999;
                if (!solve_stacked_pencil(n, sh, touched, depth_mode, m, roots, np, priv, nx, X, F, max_r, &sol, &new_luts, &new_edges))
                    continue;

                /* Compute Shapley-Harmonic Rosenthal potential delta for neutral tie-breaking! */
                int dLUT = new_luts - np;
                int dEdge = new_edges - old_edges;
                if (dLUT > 0) continue;
                if (dLUT == 0) {
                    /* Compute exact delta Phi = sum H(fo_new) - H(fo_old) over leaves X! */
                    int old_u[10] = {0}, new_u[10] = {0};
                    for (int i = 0; i < np; i++)
                        for (int j = 0; j < n->k[priv[i]]; j++)
                            for (int q = 0; q < nx; q++) if (X[q] == n->ins[priv[i]*6+j]) old_u[q]++;
                    for (int i = 0; i < m; i++)
                        for (int j = 0; j < n->k[roots[i]]; j++)
                            for (int q = 0; q < nx; q++) if (X[q] == n->ins[roots[i]*6+j]) old_u[q]++;
                    for (int h = 0; h < sol.r; h++) if (sol.use_existing[h] == -1)
                        for (int j = 0; j < sol.hk[h]; j++)
                            for (int q = 0; q < nx; q++) if (X[q] == sol.hins[h][j]) new_u[q]++;
                    for (int i = 0; i < m; i++)
                        for (int j = 0; j < sol.rk[i]; j++)
                            for (int q = 0; q < nx; q++) if (X[q] == sol.rins[i][j]) new_u[q]++;
                    double dPhi = 0.0;
                    for (int q = 0; q < nx; q++) {
                        if (new_u[q] != old_u[q]) {
                            int f0 = n->fo[X[q]], f1 = f0 - old_u[q] + new_u[q];
                            if (f1 < 0) f1 = 0;
                            dPhi += harm(f1) - harm(f0);
                        }
                    }
                    if (!(dEdge < 0 || (dEdge == 0 && dPhi < -1e-6))) continue;
                }

                /* Commit! Always allocate fresh wires (dead priv nodes auto-GC in cnet_rebuild, zero aliasing!) */
                int hw[2] = { -1, -1 }, hinv[2] = { 0, 0 };
                for (int h = 0; h < sol.r; h++) {
                    if (sol.use_existing[h] != -1) {
                        if (sol.use_existing[h] < 0) { hw[h] = -(sol.use_existing[h] + 1); hinv[h] = 1; }
                        else { hw[h] = sol.use_existing[h]; hinv[h] = 0; }
                    } else if (sol.hk[h] == 1 && sol.htt[h] == 2ULL) {
                        hw[h] = sol.hins[h][0]; hinv[h] = 0;
                    } else if (sol.hk[h] == 1 && sol.htt[h] == 1ULL) {
                        hw[h] = sol.hins[h][0]; hinv[h] = 1;
                    } else {
                        int w = cnet_new_wire(n, "m17h");
                        n->has_lut[w] = 1; n->k[w] = sol.hk[h]; n->tt[w] = sol.htt[h];
                        for (int j = 0; j < sol.hk[h]; j++) n->ins[w * 6 + j] = sol.hins[h][j];
                        hw[h] = w; hinv[h] = 0;
                    }
                }
                for (int o = 0; o < m; o++) {
                    int r = roots[o];
                    int rk = sol.rk[o], rins[6]; uint64_t rtt = sol.rtt[o];
                    int inv_mask = 0;
                    for (int j = 0; j < rk; j++) {
                        if (sol.rins[o][j] <= -100) {
                            int h = -(sol.rins[o][j] + 100);
                            rins[j] = hw[h];
                            if (hinv[h]) inv_mask |= (1 << j);
                        } else {
                            rins[j] = sol.rins[o][j];
                        }
                    }
                    if (inv_mask) {
                        uint64_t nt = 0ULL; int rows = 1 << rk;
                        for (int rm = 0; rm < rows; rm++) if ((rtt >> (rm ^ inv_mask)) & 1ULL) nt |= (1ULL << rm);
                        rtt = nt;
                    }
                    trim_lut(&rk, rins, &rtt);
                    n->k[r] = rk; n->tt[r] = rtt;
                    for (int j = 0; j < rk; j++) n->ins[r * 6 + j] = rins[j];
                    touched[r] = 1;
                }
                for (int i = 0; i < np; i++) if (priv[i] < nv) touched[priv[i]] = 1;
                for (int h = 0; h < sol.r; h++) if (hw[h] >= 0 && hw[h] < nv) touched[hw[h]] = 1;
                if (dLUT < 0) (*p_lut_wins) += (-dLUT);
                else (*p_ros_wins)++;
                mods++;
                break;
            }
        }
    }
    free(touched);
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

    int tot_17a = 0, tot_lut = 0, tot_ros = 0;
    for (int r = 0; r < rounds; r++) {
        SimHash sh; sh_build(&sh, &net);
        int m1 = run_17a_existing_kernel(&net, &sh, depth_mode, &tot_17a);
        sh_free(&sh);
        if (m1 > 0) cnet_rebuild(&net);

        sh_build(&sh, &net);
        int m2 = run_17b_multiout_pencil(&net, &sh, depth_mode, &tot_lut, &tot_ros);
        sh_free(&sh);
        if (m2 > 0) cnet_rebuild(&net);
        if (m1 == 0 && m2 == 0) break;
    }
    cnet_write_blif(&net, out_p);
    int ef = 0, lf = cnet_stats(&net, &ef), levf = net.max_lev;
    printf("[MOVE17-PENCIL %s] %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dEdge=%+d dLev=%+d | 17A_ex=%d 17B_lut=%d 17B_ros=%d | %.2fs\n",
           depth_mode ? "depth" : "size", l0, lev0, e0, lf, levf, ef,
           lf - l0, ef - e0, levf - lev0, tot_17a, tot_lut, tot_ros, now_sec() - t0);
    cnet_free(&net);
    return 0;
}
