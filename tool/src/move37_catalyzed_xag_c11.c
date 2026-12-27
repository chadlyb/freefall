/*
 * move37_catalyzed_xag_c11.c — Pure-C11 Move 37 (Catalyzed XAG-CFDC +
 *                              Joint Algebraic Divisor Rewriter)
 * =============================================================================
 * Standalone C11 windowed LUT-6 rewriter designed to complement
 * `bin/move35_36_unified_c11` on reconvergent XOR, multi-fanout, and
 * shared-bound-set subcircuits (zero external dependencies):
 *   Rule 1 (CAT_LINEAR_XOR):    Linear-kernel XOR catalyst + optimal Davio/Shannon
 *                               XAG extraction + Paar XOR CSE + K=6 cut DP.
 *   Rule 2 (CAT_FO2_PEEL_XAG):  fo>=2 shared-fanin LUT wall peel -> per-LUT
 *                               minimum-node Davio/Shannon XAG + algebraic peephole
 *                               + Paar XOR CSE + K=6 priority-cut DP.
 *   Rule 3 (CAT_JOINT_DIVISOR): Exact Ashenhurst-Curtis 2-LUT / 3-LUT & multi-output
 *                               shared-bound-set algebraic catalyst decomposition.
 *   Rule 4 (CAT_NEUTRAL_EVAC):  Exact Shannon/Davio cofactor split & arrival-aware
 *                               pin-evacuation collapse (area + critical-path depth).
 *
 * Soundness:
 *   - Every local window rewrite (I <= 12) is exhaustively verified across all
 *     2^I input vectors (<= 64 uint64_t words) before committing.
 *   - Built-in whole-chip simulation self-check + `--self-test` suite.
 *
 * Compile:
 *   cc -std=c11 -O3 -mcpu=native -Wall -Wextra -Werror \
 *      tool/src/move37_catalyzed_xag_c11.c -o bin/move37_catalyzed_xag_c11 -lm
 */

#define _POSIX_C_SOURCE 200809L

#include <ctype.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_K 6
#define MAX_WIN_I 12
#define MAX_WIN_O 4
#define MAX_WIN_M 16
#define MAX_WORDS 64  /* 2^12 / 64 = 64 uint64_t words */
#define MAX_CUTS 28
#define MAX_XAG_NODES 1024
#define INF_LEV 1000000

static const uint64_t VAR_MASK[6] = {
    0xAAAAAAAAAAAAAAAAULL,
    0xCCCCCCCCCCCCCCCCULL,
    0xF0F0F0F0F0F0F0F0ULL,
    0xFF00FF00FF00FF00ULL,
    0xFFFF0000FFFF0000ULL,
    0xFFFFFFFF00000000ULL
};

/* ============================================================================
 * 1. Utilities, Timing & 64-bit / Multi-Word Truth Table Primitives
 * ============================================================================ */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "FATAL: OOM (%zu)\n", n);
        exit(1);
    }
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) {
        fprintf(stderr, "FATAL: OOM (%zu x %zu)\n", n, sz);
        exit(1);
    }
    return p;
}

static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) {
        fprintf(stderr, "FATAL: OOM (%zu)\n", n);
        exit(1);
    }
    return p;
}

static char *xstrdup(const char *s) {
    size_t len = strlen(s);
    char *d = (char *)xmalloc(len + 1);
    memcpy(d, s, len + 1);
    return d;
}

static inline int tt_nwords(int I) {
    return (I <= 6) ? 1 : (1 << (I - 6));
}

static inline uint64_t tt_mask6(int k) {
    return (k >= 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
}

static inline uint64_t tt_flip_var(uint64_t tt, int v) {
    uint64_t m = VAR_MASK[v];
    int s = 1 << v;
    return ((tt & m) >> s) | ((tt & ~m) << s);
}

static inline bool tt_var_vacuous6(uint64_t tt, int v) {
    uint64_t m = VAR_MASK[v];
    int s = 1 << v;
    return ((tt & m) >> s) == (tt & ~m);
}

static inline uint64_t tt_drop_var6(uint64_t tt, int v) {
    /* Extract cofactor v=0 and compact variables above v down by 1 */
    uint64_t res = 0;
    for (int idx = 0; idx < 64; idx++) {
        int low = idx & ((1 << v) - 1);
        int high = (idx >> v) & 31;
        int src = low | (high << (v + 1));
        if (src < 64 && ((tt >> src) & 1ULL)) {
            res |= (1ULL << idx);
        }
    }
    /* Duplicate upper half to stay 64-bit replicated */
    uint64_t lo = res & 0xFFFFFFFFULL;
    return lo | (lo << 32);
}

static inline uint64_t tt_replicate6(uint64_t tt, int k) {
    if (k <= 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    uint64_t r = tt & tt_mask6(k);
    for (int b = k; b < 6; b++) {
        int sh = 1 << b;
        r |= (r << sh);
    }
    return r;
}

static inline uint64_t tt_expand6(uint64_t tt, int k_old, const int pos[MAX_K]) {
    uint64_t res = 0;
    for (int idx = 0; idx < 64; idx++) {
        int sub = 0;
        for (int j = 0; j < k_old; j++) {
            if ((idx >> pos[j]) & 1) sub |= (1 << j);
        }
        if ((tt >> sub) & 1ULL) res |= (1ULL << idx);
    }
    return res;
}

static void shrink_lut6(int32_t fi[MAX_K], int *k_io, uint64_t *tt_io) {
    int k = *k_io;
    uint64_t tt = tt_replicate6(*tt_io, k);
    /* Merge duplicate inputs first */
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; ) {
            if (fi[i] == fi[j]) {
                /* Substitute var j := var i */
                uint64_t ntt = 0;
                for (int idx = 0; idx < 64; idx++) {
                    int bi = (idx >> i) & 1;
                    int src = bi ? (idx | (1 << j)) : (idx & ~(1 << j));
                    if ((tt >> src) & 1ULL) ntt |= (1ULL << idx);
                }
                tt = tt_drop_var6(ntt, j);
                for (int m = j; m + 1 < k; m++) fi[m] = fi[m + 1];
                k--;
            } else {
                j++;
            }
        }
    }
    /* Drop vacuous inputs */
    for (int i = k - 1; i >= 0; i--) {
        if (tt_var_vacuous6(tt, i)) {
            tt = tt_drop_var6(tt, i);
            for (int m = i; m + 1 < k; m++) fi[m] = fi[m + 1];
            k--;
        }
    }
    *k_io = k;
    *tt_io = tt_replicate6(tt, k);
}

static void sort_lut6_inputs(int32_t fi[MAX_K], int k, uint64_t *tt_io) {
    uint64_t tt = *tt_io;
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            if (fi[j] < fi[i]) {
                int32_t tmp = fi[i];
                fi[i] = fi[j];
                fi[j] = tmp;
                uint64_t ntt = 0;
                for (int idx = 0; idx < 64; idx++) {
                    int bi = (idx >> i) & 1;
                    int bj = (idx >> j) & 1;
                    int src = idx;
                    if (bi != bj) src ^= (1 << i) | (1 << j);
                    if ((tt >> src) & 1ULL) ntt |= (1ULL << idx);
                }
                tt = ntt;
            }
        }
    }
    *tt_io = tt_replicate6(tt, k);
}

static inline uint64_t eval_lut6_word(int k, uint64_t tt, const uint64_t in_w[MAX_K]) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    if (k == 1) {
        uint64_t b0 = tt & 1ULL, b1 = (tt >> 1) & 1ULL;
        if (b0 == 0 && b1 == 1) return in_w[0];
        if (b0 == 1 && b1 == 0) return ~in_w[0];
        return b0 ? ~0ULL : 0ULL;
    }
    /* Fast recursive Shannon mux on 64-bit words */
    uint64_t res = 0;
    int n_min = 1 << k;
    uint64_t all1 = ~0ULL;
    for (int m = 0; m < n_min; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        uint64_t term = all1;
        for (int i = 0; i < k; i++) {
            term &= ((m >> i) & 1) ? in_w[i] : ~in_w[i];
        }
        res |= term;
    }
    return res;
}

/* Multi-word (2^I, I<=12) variable vector init */
static void init_pi_tt(int I, uint64_t pi_tt[MAX_WIN_I][MAX_WORDS]) {
    int nw = tt_nwords(I);
    for (int i = 0; i < I; i++) {
        if (i < 6) {
            for (int w = 0; w < nw; w++) pi_tt[i][w] = VAR_MASK[i];
        } else {
            int bit = i - 6;
            for (int w = 0; w < nw; w++) pi_tt[i][w] = ((w >> bit) & 1) ? ~0ULL : 0ULL;
        }
    }
}

static inline void mw_cofactor(const uint64_t *f, int I, int v, int val, uint64_t *out) {
    int nw = tt_nwords(I);
    if (v < 6) {
        uint64_t m = VAR_MASK[v];
        int s = 1 << v;
        if (val == 0) {
            for (int w = 0; w < nw; w++) {
                uint64_t lo = f[w] & ~m;
                out[w] = lo | (lo << s);
            }
        } else {
            for (int w = 0; w < nw; w++) {
                uint64_t hi = f[w] & m;
                out[w] = hi | (hi >> s);
            }
        }
    } else {
        int step = 1 << (v - 6);
        for (int w = 0; w < nw; w++) {
            int src = val ? (w | step) : (w & ~step);
            out[w] = f[src];
        }
    }
}

static inline bool mw_var_vacuous(const uint64_t *f, int I, int v) {
    int nw = tt_nwords(I);
    if (v < 6) {
        uint64_t m = VAR_MASK[v];
        int s = 1 << v;
        for (int w = 0; w < nw; w++) {
            if (((f[w] & m) >> s) != (f[w] & ~m)) return false;
        }
        return true;
    } else {
        int step = 1 << (v - 6);
        for (int w = 0; w < nw; w++) {
            if (!(w & step) && f[w] != f[w | step]) return false;
        }
        return true;
    }
}

static inline int mw_support_mask(const uint64_t *f, int I) {
    int mask = 0;
    for (int v = 0; v < I; v++) {
        if (!mw_var_vacuous(f, I, v)) mask |= (1 << v);
    }
    return mask;
}

static inline int popcount_u32(uint32_t x) {
    return __builtin_popcount(x);
}

static inline bool mw_is_const0(const uint64_t *f, int nw) {
    for (int w = 0; w < nw; w++) if (f[w] != 0ULL) return false;
    return true;
}

static inline bool mw_is_const1(const uint64_t *f, int nw) {
    for (int w = 0; w < nw; w++) if (f[w] != ~0ULL) return false;
    return true;
}

static inline bool mw_equal(const uint64_t *a, const uint64_t *b, int nw) {
    return memcmp(a, b, (size_t)nw * sizeof(uint64_t)) == 0;
}

/* Extract 64-bit LUT truth table for a multi-word function whose support <= 6 */
static uint64_t mw_extract_lut6(const uint64_t *f, int I, int supp_mask, int32_t out_fi[MAX_K], int *out_k) {
    int k = 0;
    for (int v = 0; v < I; v++) {
        if ((supp_mask >> v) & 1) out_fi[k++] = v;
    }
    *out_k = k;
    uint64_t tt = 0;
    int n_min = 1 << k;
    for (int m = 0; m < n_min; m++) {
        int full = 0;
        for (int j = 0; j < k; j++) {
            if ((m >> j) & 1) full |= (1 << out_fi[j]);
        }
        int w = full >> 6;
        int b = full & 63;
        if ((f[w] >> b) & 1ULL) tt |= (1ULL << m);
    }
    return tt_replicate6(tt, k);
}

/* ============================================================================
 * 2. String Map & General BLIF Parser / Writer
 * ============================================================================ */

typedef struct {
    char **keys;
    int32_t *vals;
    size_t cap;
    size_t len;
} StrMap;

static uint64_t fnv1a(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

static void sm_init(StrMap *m, size_t cap) {
    size_t c = 16;
    while (c < cap) c <<= 1;
    m->cap = c;
    m->len = 0;
    m->keys = (char **)xcalloc(c, sizeof(char *));
    m->vals = (int32_t *)xmalloc(c * sizeof(int32_t));
}

static void sm_free(StrMap *m) {
    free(m->keys);
    free(m->vals);
    m->keys = NULL;
    m->vals = NULL;
    m->cap = m->len = 0;
}

static void sm_grow(StrMap *m) {
    StrMap nm;
    sm_init(&nm, m->cap * 2);
    for (size_t i = 0; i < m->cap; i++) {
        if (!m->keys[i]) continue;
        size_t pos = (size_t)(fnv1a(m->keys[i]) & (nm.cap - 1));
        while (nm.keys[pos]) pos = (pos + 1) & (nm.cap - 1);
        nm.keys[pos] = m->keys[i];
        nm.vals[pos] = m->vals[i];
        nm.len++;
    }
    free(m->keys);
    free(m->vals);
    *m = nm;
}

static int32_t sm_get(const StrMap *m, const char *k) {
    size_t pos = (size_t)(fnv1a(k) & (m->cap - 1));
    while (m->keys[pos]) {
        if (strcmp(m->keys[pos], k) == 0) return m->vals[pos];
        pos = (pos + 1) & (m->cap - 1);
    }
    return -1;
}

static void sm_put(StrMap *m, char *k, int32_t v) {
    if ((m->len + 1) * 10 >= m->cap * 7) sm_grow(m);
    size_t pos = (size_t)(fnv1a(k) & (m->cap - 1));
    while (m->keys[pos]) {
        if (strcmp(m->keys[pos], k) == 0) {
            m->vals[pos] = v;
            return;
        }
        pos = (pos + 1) & (m->cap - 1);
    }
    m->keys[pos] = k;
    m->vals[pos] = v;
    m->len++;
}

typedef struct {
    int k;
    int32_t fi[MAX_K];
    uint64_t tt;
    int32_t out_net;
    bool alive;
} ChipGate;

typedef struct {
    char *model_name;
    int n_pis;
    int n_pos;
    int32_t *pi_nets;
    int32_t *po_nets;
    char **po_names;
    int n_nets;
    int cap_nets;
    char **net_names;
    int32_t *net_driver; /* -1 if PI, >=0 gate idx, -2 dead/const */
    StrMap net_map;
    int n_gates;
    int cap_gates;
    ChipGate *gates;
    int32_t next_tmp_id;
} ChipNet;

static void chip_init(ChipNet *c, const char *model) {
    memset(c, 0, sizeof(*c));
    c->model_name = xstrdup(model ? model : "top");
    c->cap_nets = 256;
    c->net_names = (char **)xcalloc((size_t)c->cap_nets, sizeof(char *));
    c->net_driver = (int32_t *)xmalloc((size_t)c->cap_nets * sizeof(int32_t));
    sm_init(&c->net_map, 512);
    c->cap_gates = 256;
    c->gates = (ChipGate *)xcalloc((size_t)c->cap_gates, sizeof(ChipGate));
}

static void chip_free(ChipNet *c) {
    free(c->model_name);
    free(c->pi_nets);
    free(c->po_nets);
    if (c->po_names) {
        for (int i = 0; i < c->n_pos; i++) free(c->po_names[i]);
        free(c->po_names);
    }
    for (int i = 0; i < c->n_nets; i++) free(c->net_names[i]);
    free(c->net_names);
    free(c->net_driver);
    sm_free(&c->net_map);
    free(c->gates);
    memset(c, 0, sizeof(*c));
}

static int32_t chip_intern_net(ChipNet *c, const char *name) {
    int32_t id = sm_get(&c->net_map, name);
    if (id >= 0) return id;
    if (c->n_nets >= c->cap_nets) {
        c->cap_nets *= 2;
        c->net_names = (char **)xrealloc(c->net_names, (size_t)c->cap_nets * sizeof(char *));
        c->net_driver = (int32_t *)xrealloc(c->net_driver, (size_t)c->cap_nets * sizeof(int32_t));
    }
    id = c->n_nets++;
    c->net_names[id] = xstrdup(name);
    c->net_driver[id] = -2;
    sm_put(&c->net_map, c->net_names[id], id);
    return id;
}

static int32_t chip_new_tmp_net(ChipNet *c) {
    char buf[64];
    for (;;) {
        snprintf(buf, sizeof(buf), "__m37_n%d", c->next_tmp_id++);
        if (sm_get(&c->net_map, buf) < 0) return chip_intern_net(c, buf);
    }
}

static int32_t chip_add_gate(ChipNet *c, int k, const int32_t fi[MAX_K], uint64_t tt, int32_t out_net) {
    if (c->n_gates >= c->cap_gates) {
        c->cap_gates *= 2;
        c->gates = (ChipGate *)xrealloc(c->gates, (size_t)c->cap_gates * sizeof(ChipGate));
    }
    int32_t gid = c->n_gates++;
    ChipGate *g = &c->gates[gid];
    g->k = k;
    for (int i = 0; i < k; i++) g->fi[i] = fi[i];
    g->tt = tt_replicate6(tt, k);
    g->out_net = out_net;
    g->alive = true;
    c->net_driver[out_net] = gid;
    return gid;
}

static char *read_blif_line(FILE *fp) {
    size_t cap = 256, len = 0;
    char *buf = (char *)xmalloc(cap);
    int ch;
    bool got = false;
    while ((ch = fgetc(fp)) != EOF) {
        got = true;
        if (ch == '\r') continue;
        if (ch == '\n') {
            size_t t = len;
            while (t > 0 && (buf[t - 1] == ' ' || buf[t - 1] == '\t')) t--;
            if (t > 0 && buf[t - 1] == '\\') {
                len = t - 1;
                if (len + 2 >= cap) {
                    cap *= 2;
                    buf = (char *)xrealloc(buf, cap);
                }
                buf[len++] = ' ';
                continue;
            }
            break;
        }
        if (len + 2 >= cap) {
            cap *= 2;
            buf = (char *)xrealloc(buf, cap);
        }
        buf[len++] = (char)ch;
    }
    if (!got && len == 0) {
        free(buf);
        return NULL;
    }
    buf[len] = '\0';
    return buf;
}

static int split_tokens(char *s, char ***out) {
    int cap = 16, n = 0;
    char **arr = (char **)xmalloc((size_t)cap * sizeof(char *));
    char *p = s;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p || *p == '#') break;
        if (n >= cap) {
            cap *= 2;
            arr = (char **)xrealloc(arr, (size_t)cap * sizeof(char *));
        }
        arr[n++] = p;
        while (*p && !isspace((unsigned char)*p) && *p != '#') p++;
        if (*p == '#') {
            *p = '\0';
            break;
        }
        if (*p) *p++ = '\0';
    }
    *out = arr;
    return n;
}

static bool chip_parse_blif(const char *path, ChipNet *c) {
    FILE *fp = fopen(path, "r");
    if (!fp) return false;
    chip_init(c, "top");

    int cur_gid = -1;
    bool cur_is_offset = false;
    bool cur_has_cubes = false;
    int cur_k = 0;
    uint64_t cur_tt = 0;

    char *line;
    while ((line = read_blif_line(fp)) != NULL) {
        char **toks = NULL;
        int nt = split_tokens(line, &toks);
        if (nt == 0) {
            free(toks);
            free(line);
            continue;
        }
        if (toks[0][0] == '.') {
            if (cur_gid >= 0) {
                uint64_t ftt = cur_has_cubes ? (cur_is_offset ? ~cur_tt : cur_tt) : 0ULL;
                c->gates[cur_gid].tt = tt_replicate6(ftt, cur_k);
                cur_gid = -1;
            }
            if (strcmp(toks[0], ".model") == 0 && nt >= 2) {
                free(c->model_name);
                c->model_name = xstrdup(toks[1]);
            } else if (strcmp(toks[0], ".inputs") == 0) {
                int old = c->n_pis;
                c->n_pis += (nt - 1);
                c->pi_nets = (int32_t *)xrealloc(c->pi_nets, (size_t)c->n_pis * sizeof(int32_t));
                for (int i = 1; i < nt; i++) {
                    int32_t nid = chip_intern_net(c, toks[i]);
                    c->net_driver[nid] = -1;
                    c->pi_nets[old + i - 1] = nid;
                }
            } else if (strcmp(toks[0], ".outputs") == 0) {
                int old = c->n_pos;
                c->n_pos += (nt - 1);
                c->po_nets = (int32_t *)xrealloc(c->po_nets, (size_t)c->n_pos * sizeof(int32_t));
                c->po_names = (char **)xrealloc(c->po_names, (size_t)c->n_pos * sizeof(char *));
                for (int i = 1; i < nt; i++) {
                    int32_t nid = chip_intern_net(c, toks[i]);
                    c->po_nets[old + i - 1] = nid;
                    c->po_names[old + i - 1] = xstrdup(toks[i]);
                }
            } else if (strcmp(toks[0], ".names") == 0 && nt >= 2) {
                int k = nt - 2;
                int32_t out_n = chip_intern_net(c, toks[nt - 1]);
                if (k > MAX_K) {
                    fprintf(stderr, "ERROR: BLIF gate %s has k=%d > 6\n", toks[nt - 1], k);
                    free(toks);
                    free(line);
                    fclose(fp);
                    return false;
                }
                int32_t fi[MAX_K] = {0};
                for (int i = 0; i < k; i++) fi[i] = chip_intern_net(c, toks[1 + i]);
                cur_gid = chip_add_gate(c, k, fi, 0ULL, out_n);
                cur_k = k;
                cur_tt = 0ULL;
                cur_is_offset = false;
                cur_has_cubes = false;
            } else if (strcmp(toks[0], ".end") == 0) {
                free(toks);
                free(line);
                break;
            }
        } else if (cur_gid >= 0) {
            if (cur_k == 0) {
                if (toks[0][0] == '1') {
                    cur_tt = ~0ULL;
                    cur_is_offset = false;
                    cur_has_cubes = true;
                } else {
                    cur_tt = 0ULL;
                    cur_is_offset = false;
                    cur_has_cubes = true;
                }
            } else if (nt >= 2) {
                const char *pat = toks[0];
                char outc = toks[1][0];
                if (!cur_has_cubes) cur_is_offset = (outc == '0');
                cur_has_cubes = true;
                uint64_t cm = ~0ULL;
                for (int i = 0; i < cur_k && pat[i]; i++) {
                    if (pat[i] == '1') cm &= VAR_MASK[i];
                    else if (pat[i] == '0') cm &= ~VAR_MASK[i];
                }
                cur_tt |= cm;
            }
        }
        free(toks);
        free(line);
    }
    if (cur_gid >= 0) {
        uint64_t ftt = cur_has_cubes ? (cur_is_offset ? ~cur_tt : cur_tt) : 0ULL;
        c->gates[cur_gid].tt = tt_replicate6(ftt, cur_k);
    }
    fclose(fp);
    return true;
}

typedef struct {
    int n_topo;
    int32_t *topo_gates;
    int32_t *gate_topo_pos;
    int32_t *net_fanout;
    int32_t *net_arr;
    int32_t *net_down;
    int32_t *po_ref_cnt;
    int32_t *fo_head;   /* CSR/linked adjacency: net -> consumer gate IDs */
    int32_t *fo_to;
    int32_t *fo_next;
    int max_lev;
    int live_luts;
    int live_edges;
} ChipTopo;

static void topo_free(ChipTopo *t) {
    free(t->topo_gates);
    free(t->gate_topo_pos);
    free(t->net_fanout);
    free(t->net_arr);
    free(t->net_down);
    free(t->po_ref_cnt);
    free(t->fo_head);
    free(t->fo_to);
    free(t->fo_next);
    memset(t, 0, sizeof(*t));
}

/* Compute topological order, fanouts, arrival times, downward depths, live cone */
static bool chip_build_topo(ChipNet *c, ChipTopo *t) {
    memset(t, 0, sizeof(*t));
    int ng = c->n_gates;
    int nn = c->n_nets;
    t->topo_gates = (int32_t *)xmalloc((size_t)(ng + 1) * sizeof(int32_t));
    t->gate_topo_pos = (int32_t *)xmalloc((size_t)(ng + 1) * sizeof(int32_t));
    t->net_fanout = (int32_t *)xcalloc((size_t)(nn + 1), sizeof(int32_t));
    t->net_arr = (int32_t *)xcalloc((size_t)(nn + 1), sizeof(int32_t));
    t->net_down = (int32_t *)xcalloc((size_t)(nn + 1), sizeof(int32_t));
    t->po_ref_cnt = (int32_t *)xcalloc((size_t)(nn + 1), sizeof(int32_t));
    t->fo_head = (int32_t *)xmalloc((size_t)(nn + 1) * sizeof(int32_t));
    for (int i = 0; i < nn; i++) t->fo_head[i] = -1;
    t->fo_to = (int32_t *)xmalloc((size_t)(ng * MAX_K + 16) * sizeof(int32_t));
    t->fo_next = (int32_t *)xmalloc((size_t)(ng * MAX_K + 16) * sizeof(int32_t));
    int fo_ecnt = 0;
    for (int i = 0; i < ng; i++) t->gate_topo_pos[i] = -1;

    /* Mark gates reachable from POs */
    uint8_t *vis = (uint8_t *)xcalloc((size_t)(ng + 1), 1);
    int32_t *stk = (int32_t *)xmalloc((size_t)(ng + 1) * sizeof(int32_t));
    int top = 0;
    for (int o = 0; o < c->n_pos; o++) {
        int32_t pn = c->po_nets[o];
        t->po_ref_cnt[pn]++;
        int32_t drv = c->net_driver[pn];
        if (drv >= 0 && c->gates[drv].alive && !vis[drv]) {
            vis[drv] = 1;
            stk[top++] = drv;
        }
    }
    while (top > 0) {
        int32_t g = stk[--top];
        const ChipGate *cg = &c->gates[g];
        for (int i = 0; i < cg->k; i++) {
            int32_t d = c->net_driver[cg->fi[i]];
            if (d >= 0 && c->gates[d].alive && !vis[d]) {
                vis[d] = 1;
                stk[top++] = d;
            }
        }
    }
    /* Sweep unreachable dead gates */
    for (int g = 0; g < ng; g++) {
        if (c->gates[g].alive && !vis[g]) {
            c->gates[g].alive = false;
            if (c->net_driver[c->gates[g].out_net] == g) {
                c->net_driver[c->gates[g].out_net] = -2;
            }
        }
    }

    /* Kahn topological sort on live gates */
    int32_t *indeg = (int32_t *)xcalloc((size_t)(ng + 1), sizeof(int32_t));
    int32_t *head = (int32_t *)xmalloc((size_t)(ng + 1) * sizeof(int32_t));
    for (int i = 0; i < ng; i++) head[i] = -1;
    int max_e = ng * MAX_K + 16;
    int32_t *e_to = (int32_t *)xmalloc((size_t)max_e * sizeof(int32_t));
    int32_t *e_nx = (int32_t *)xmalloc((size_t)max_e * sizeof(int32_t));
    int ecnt = 0;

    int live_cnt = 0;
    for (int g = 0; g < ng; g++) {
        if (!c->gates[g].alive) continue;
        live_cnt++;
        const ChipGate *cg = &c->gates[g];
        for (int i = 0; i < cg->k; i++) {
            int32_t u = cg->fi[i];
            t->net_fanout[u]++;
            t->fo_to[fo_ecnt] = g;
            t->fo_next[fo_ecnt] = t->fo_head[u];
            t->fo_head[u] = fo_ecnt++;
            int32_t d = c->net_driver[u];
            if (d >= 0 && c->gates[d].alive) {
                indeg[g]++;
                e_to[ecnt] = g;
                e_nx[ecnt] = head[d];
                head[d] = ecnt++;
            }
        }
    }
    for (int o = 0; o < c->n_pos; o++) t->net_fanout[c->po_nets[o]]++;

    int qh = 0, qt = 0;
    for (int g = 0; g < ng; g++) {
        if (c->gates[g].alive && indeg[g] == 0) stk[qt++] = g;
    }
    while (qh < qt) {
        int32_t g = stk[qh++];
        t->gate_topo_pos[g] = t->n_topo;
        t->topo_gates[t->n_topo++] = g;
        for (int e = head[g]; e != -1; e = e_nx[e]) {
            int32_t v = e_to[e];
            if (--indeg[v] == 0) stk[qt++] = v;
        }
    }

    free(vis);
    free(stk);
    free(indeg);
    free(head);
    free(e_to);
    free(e_nx);

    if (t->n_topo != live_cnt) return false; /* cycle! */

    /* Arrival times & live stats (canonical: k>=2 or inverter counts as 1 level; buf/const 0) */
    int max_l = 0;
    int luts = 0, edges = 0;
    for (int ti = 0; ti < t->n_topo; ti++) {
        int32_t g = t->topo_gates[ti];
        const ChipGate *cg = &c->gates[g];
        bool is_buf = (cg->k == 1 && (cg->tt & 3ULL) == 2ULL);
        int32_t a = 0;
        for (int i = 0; i < cg->k; i++) {
            int32_t fi_a = t->net_arr[cg->fi[i]];
            if (fi_a > a) a = fi_a;
        }
        int inc = (cg->k == 0 || is_buf) ? 0 : 1;
        t->net_arr[cg->out_net] = a + inc;
        if (t->net_arr[cg->out_net] > max_l) max_l = t->net_arr[cg->out_net];
        if (cg->k >= 1 && !is_buf) {
            luts++;
            edges += cg->k;
        }
    }
    /* Downward depths */
    for (int ti = t->n_topo - 1; ti >= 0; ti--) {
        int32_t g = t->topo_gates[ti];
        const ChipGate *cg = &c->gates[g];
        bool is_buf = (cg->k == 1 && (cg->tt & 3ULL) == 2ULL);
        int inc = (cg->k == 0 || is_buf) ? 0 : 1;
        int32_t d_out = t->net_down[cg->out_net] + inc;
        for (int i = 0; i < cg->k; i++) {
            if (d_out > t->net_down[cg->fi[i]]) t->net_down[cg->fi[i]] = d_out;
        }
    }
    t->max_lev = max_l;
    t->live_luts = luts;
    t->live_edges = edges;
    return true;
}

static bool chip_write_blif(ChipNet *c, const char *path) {
    ChipTopo topo;
    if (!chip_build_topo(c, &topo)) {
        topo_free(&topo);
        return false;
    }
    FILE *fp = fopen(path, "w");
    if (!fp) {
        topo_free(&topo);
        return false;
    }
    fprintf(fp, ".model %s\n", c->model_name);
    fprintf(fp, ".inputs");
    for (int i = 0; i < c->n_pis; i++) fprintf(fp, " %s", c->net_names[c->pi_nets[i]]);
    fprintf(fp, "\n.outputs");
    for (int o = 0; o < c->n_pos; o++) fprintf(fp, " %s", c->po_names[o]);
    fprintf(fp, "\n");

    /* Emit every live gate in topological order */
    for (int ti = 0; ti < topo.n_topo; ti++) {
        const ChipGate *g = &c->gates[topo.topo_gates[ti]];
        fprintf(fp, ".names");
        for (int i = 0; i < g->k; i++) fprintf(fp, " %s", c->net_names[g->fi[i]]);
        fprintf(fp, " %s\n", c->net_names[g->out_net]);
        if (g->k == 0) {
            if (g->tt & 1ULL) fprintf(fp, "1\n");
        } else {
            int n_min = 1 << g->k;
            for (int m = 0; m < n_min; m++) {
                if ((g->tt >> m) & 1ULL) {
                    for (int i = 0; i < g->k; i++) fputc(((m >> i) & 1) ? '1' : '0', fp);
                    fprintf(fp, " 1\n");
                }
            }
        }
    }

    /* Emit PO aliases if a PO net name differs from its current driving net */
    for (int o = 0; o < c->n_pos; o++) {
        int32_t pn = c->po_nets[o];
        if (strcmp(c->net_names[pn], c->po_names[o]) != 0) {
            fprintf(fp, ".names %s %s\n1 1\n", c->net_names[pn], c->po_names[o]);
        } else if (c->net_driver[pn] == -2) {
            /* Undriven PO -> const 0 */
            fprintf(fp, ".names %s\n", c->po_names[o]);
        }
    }
    fprintf(fp, ".end\n");
    fclose(fp);
    topo_free(&topo);
    return true;
}

/* ============================================================================
 * 3. Whole-Chip Fast Cleanup (Vacuous/Const/Buffer Absorb + Global LUT CSE +
 *    Single-Fanout Collapse into K<=6)
 * ============================================================================ */

static void chip_redirect_net(ChipNet *c, int32_t old_n, int32_t new_n, bool inv) {
    if (old_n == new_n && !inv) return;
    for (int g = 0; g < c->n_gates; g++) {
        ChipGate *cg = &c->gates[g];
        if (!cg->alive) continue;
        bool touched = false;
        for (int i = 0; i < cg->k; i++) {
            if (cg->fi[i] == old_n) {
                cg->fi[i] = new_n;
                if (inv) cg->tt = tt_flip_var(cg->tt, i);
                touched = true;
            }
        }
        if (touched) shrink_lut6(cg->fi, &cg->k, &cg->tt);
    }
    for (int o = 0; o < c->n_pos; o++) {
        if (c->po_nets[o] == old_n && !inv) {
            c->po_nets[o] = new_n;
        }
    }
}

typedef struct {
    int k;
    int32_t fi[MAX_K];
    uint64_t tt;
    int32_t out_net;
    bool used;
} CseSlot;

static int chip_global_cleanup(ChipNet *c) {
    int total_saved = 0;
    for (int iter = 0; iter < 4; iter++) {
        int saved = 0;
        ChipTopo topo;
        if (!chip_build_topo(c, &topo)) {
            topo_free(&topo);
            break;
        }
        /* Step A: Shrink vacuous pins, eliminate buffers & constants & absorb inverters */
        for (int ti = 0; ti < topo.n_topo; ti++) {
            int32_t gid = topo.topo_gates[ti];
            ChipGate *g = &c->gates[gid];
            if (!g->alive) continue;
            shrink_lut6(g->fi, &g->k, &g->tt);
            sort_lut6_inputs(g->fi, g->k, &g->tt);
            bool is_po = (topo.po_ref_cnt[g->out_net] > 0);
            if (g->k == 1 && (g->tt & 3ULL) == 2ULL) {
                /* Buffer: bypass everywhere */
                chip_redirect_net(c, g->out_net, g->fi[0], false);
                g->alive = false;
                c->net_driver[g->out_net] = -2;
                saved++;
            } else if (g->k == 1 && (g->tt & 3ULL) == 1ULL && !is_po) {
                /* Non-PO Inverter: absorb into all consumers */
                chip_redirect_net(c, g->out_net, g->fi[0], true);
                g->alive = false;
                c->net_driver[g->out_net] = -2;
                saved++;
            }
        }

        /* Step B: Global LUT CSE with polarity folding */
        size_t hcap = 16;
        while (hcap < (size_t)topo.n_topo * 3 + 16) hcap <<= 1;
        CseSlot *ht = (CseSlot *)xcalloc(hcap, sizeof(CseSlot));
        for (int ti = 0; ti < topo.n_topo; ti++) {
            int32_t gid = topo.topo_gates[ti];
            ChipGate *g = &c->gates[gid];
            if (!g->alive || g->k == 0) continue;
            shrink_lut6(g->fi, &g->k, &g->tt);
            sort_lut6_inputs(g->fi, g->k, &g->tt);
            if (g->k == 0) continue;
            bool is_po = (topo.po_ref_cnt[g->out_net] > 0);
            bool flip = (g->tt & 1ULL) != 0ULL;
            uint64_t ctt = flip ? ~g->tt : g->tt;
            uint64_t h = (uint64_t)g->k * 1315423911ULL ^ ctt;
            for (int i = 0; i < g->k; i++) h = (h * 1099511628211ULL) ^ (uint64_t)(uint32_t)g->fi[i];
            size_t pos = (size_t)(h & (hcap - 1));
            bool merged = false;
            while (ht[pos].used) {
                if (ht[pos].k == g->k && ht[pos].tt == ctt &&
                    memcmp(ht[pos].fi, g->fi, (size_t)g->k * sizeof(int32_t)) == 0) {
                    int32_t rep_net = ht[pos].out_net;
                    int32_t rep_drv = c->net_driver[rep_net];
                    bool rep_flip = (rep_drv >= 0) ? ((c->gates[rep_drv].tt & 1ULL) != 0ULL) : false;
                    bool rel_inv = (flip != rep_flip);
                    if (!rel_inv || !is_po) {
                        chip_redirect_net(c, g->out_net, rep_net, rel_inv);
                        g->alive = false;
                        c->net_driver[g->out_net] = -2;
                        saved++;
                        merged = true;
                        break;
                    }
                }
                pos = (pos + 1) & (hcap - 1);
            }
            if (!merged && !ht[pos].used) {
                ht[pos].used = true;
                ht[pos].k = g->k;
                for (int i = 0; i < g->k; i++) ht[pos].fi[i] = g->fi[i];
                ht[pos].tt = ctt;
                ht[pos].out_net = g->out_net;
            }
        }
        free(ht);

        /* Step C: Single-fanout collapse into K<=6 consumer */
        topo_free(&topo);
        if (!chip_build_topo(c, &topo)) {
            topo_free(&topo);
            break;
        }
        for (int ti = topo.n_topo - 1; ti >= 0; ti--) {
            int32_t gid = topo.topo_gates[ti];
            ChipGate *g = &c->gates[gid];
            if (!g->alive) continue;
            for (int i = 0; i < g->k; i++) {
                int32_t unet = g->fi[i];
                int32_t udrv = c->net_driver[unet];
                if (udrv < 0 || !c->gates[udrv].alive) continue;
                if (topo.net_fanout[unet] != 1 || topo.po_ref_cnt[unet] > 0) continue;
                ChipGate *u = &c->gates[udrv];
                /* Check union size of (g->fi \ {unet}) U u->fi <= 6 */
                int32_t merged_fi[12];
                int mk = 0;
                for (int j = 0; j < g->k; j++) {
                    if (j == i) continue;
                    merged_fi[mk++] = g->fi[j];
                }
                int u_pos[MAX_K];
                for (int j = 0; j < u->k; j++) {
                    int found = -1;
                    for (int m = 0; m < mk; m++) {
                        if (merged_fi[m] == u->fi[j]) { found = m; break; }
                    }
                    if (found < 0) {
                        if (mk < 12) {
                            u_pos[j] = mk;
                            merged_fi[mk++] = u->fi[j];
                        } else {
                            mk = 99;
                            break;
                        }
                    } else {
                        u_pos[j] = found;
                    }
                }
                if (mk <= MAX_K) {
                    /* Compose g(fi[0..i-1], u(u_fi), fi[i+1..k-1]) */
                    uint64_t u_exp = tt_expand6(u->tt, u->k, u_pos);
                    uint64_t g_in[MAX_K];
                    int cur = 0;
                    for (int j = 0; j < g->k; j++) {
                        if (j == i) g_in[j] = u_exp;
                        else g_in[j] = VAR_MASK[cur++];
                    }
                    uint64_t ntt = eval_lut6_word(g->k, g->tt, g_in);
                    g->k = mk;
                    for (int j = 0; j < mk; j++) g->fi[j] = merged_fi[j];
                    g->tt = ntt;
                    shrink_lut6(g->fi, &g->k, &g->tt);
                    sort_lut6_inputs(g->fi, g->k, &g->tt);
                    u->alive = false;
                    c->net_driver[unet] = -2;
                    saved++;
                    break;
                }
            }
        }
        topo_free(&topo);
        total_saved += saved;
        if (saved == 0) break;
    }
    return total_saved;
}

/* ============================================================================
 * 4. Native Local XAG (AND2/XOR2/INV) + Paar XOR CSE + K=6 Priority-Cut DP
 * ============================================================================ */

typedef enum { XAG_PI = 0, XAG_AND = 1, XAG_XOR = 2 } XagOp;

typedef struct {
    XagOp op;
    int32_t a; /* literal: (node_id << 1) | inv */
    int32_t b;
} XagNode;

typedef struct {
    int n_pis;
    int n_nodes; /* node 0 = const0, 1..n_pis = PIs, (n_pis+1).. = gates */
    XagNode nodes[MAX_XAG_NODES];
    int32_t htab[2048]; /* structural hash table */
} LocalXag;

static void xag_init(LocalXag *x, int n_pis) {
    x->n_pis = n_pis;
    x->n_nodes = n_pis + 1;
    for (int i = 0; i < x->n_nodes; i++) {
        x->nodes[i].op = XAG_PI;
        x->nodes[i].a = 0;
        x->nodes[i].b = 0;
    }
    for (int i = 0; i < 2048; i++) x->htab[i] = -1;
}

static inline int32_t lit_pi(int pi_idx) { return ((pi_idx + 1) << 1); }
static inline int32_t lit_node(int32_t l) { return l >> 1; }
static inline int32_t lit_inv(int32_t l) { return l & 1; }

static int32_t xag_add_gate(LocalXag *x, XagOp op, int32_t a, int32_t b) {
    if (op == XAG_AND) {
        if (a == 0 || b == 0) return 0;
        if (a == 1) return b;
        if (b == 1) return a;
        if (a == b) return a;
        if (a == (b ^ 1)) return 0;
        if (a > b) { int32_t t = a; a = b; b = t; }
        /* Peephole: (p & q) & r simplifications */
        int32_t na = lit_node(a), nb = lit_node(b);
        if (!lit_inv(a) && na > x->n_pis && x->nodes[na].op == XAG_AND) {
            if (x->nodes[na].a == b || x->nodes[na].b == b) return a;
            if (x->nodes[na].a == (b ^ 1) || x->nodes[na].b == (b ^ 1)) return 0;
        }
        if (!lit_inv(b) && nb > x->n_pis && x->nodes[nb].op == XAG_AND) {
            if (x->nodes[nb].a == a || x->nodes[nb].b == a) return b;
            if (x->nodes[nb].a == (a ^ 1) || x->nodes[nb].b == (a ^ 1)) return 0;
        }
    } else if (op == XAG_XOR) {
        if (a == 0) return b;
        if (b == 0) return a;
        if (a == 1) return b ^ 1;
        if (b == 1) return a ^ 1;
        if (a == b) return 0;
        if (a == (b ^ 1)) return 1;
        int out_inv = (a & 1) ^ (b & 1);
        a &= ~1;
        b &= ~1;
        if (a > b) { int32_t t = a; a = b; b = t; }
        /* Peephole: a ^ (a & b) = a & ~b, (a & b) ^ (a & c) = a & (b ^ c)! */
        int32_t na = lit_node(a), nb = lit_node(b);
        if (nb > x->n_pis && x->nodes[nb].op == XAG_AND) {
            if (x->nodes[nb].a == a) return xag_add_gate(x, XAG_AND, a, x->nodes[nb].b ^ 1) ^ out_inv;
            if (x->nodes[nb].b == a) return xag_add_gate(x, XAG_AND, a, x->nodes[nb].a ^ 1) ^ out_inv;
        }
        if (na > x->n_pis && x->nodes[na].op == XAG_AND) {
            if (x->nodes[na].a == b) return xag_add_gate(x, XAG_AND, b, x->nodes[na].b ^ 1) ^ out_inv;
            if (x->nodes[na].b == b) return xag_add_gate(x, XAG_AND, b, x->nodes[na].a ^ 1) ^ out_inv;
        }
        if (na > x->n_pis && nb > x->n_pis &&
            x->nodes[na].op == XAG_AND && x->nodes[nb].op == XAG_AND) {
            int32_t a1 = x->nodes[na].a, a2 = x->nodes[na].b;
            int32_t b1 = x->nodes[nb].a, b2 = x->nodes[nb].b;
            if (a1 == b1) return xag_add_gate(x, XAG_AND, a1, xag_add_gate(x, XAG_XOR, a2, b2)) ^ out_inv;
            if (a1 == b2) return xag_add_gate(x, XAG_AND, a1, xag_add_gate(x, XAG_XOR, a2, b1)) ^ out_inv;
            if (a2 == b1) return xag_add_gate(x, XAG_AND, a2, xag_add_gate(x, XAG_XOR, a1, b2)) ^ out_inv;
            if (a2 == b2) return xag_add_gate(x, XAG_AND, a2, xag_add_gate(x, XAG_XOR, a1, b1)) ^ out_inv;
        }
        /* Structural hash lookup */
        uint32_t h = ((uint32_t)op * 2654435761U) ^ ((uint32_t)a * 2246822519U) ^ ((uint32_t)b * 3266489917U);
        for (int p = 0; p < 64; p++) {
            int slot = (int)((h + (uint32_t)p) & 2047U);
            int32_t nid = x->htab[slot];
            if (nid < 0) {
                if (x->n_nodes >= MAX_XAG_NODES) return -1;
                nid = x->n_nodes++;
                x->nodes[nid].op = op;
                x->nodes[nid].a = a;
                x->nodes[nid].b = b;
                x->htab[slot] = nid;
                return (nid << 1) ^ out_inv;
            }
            if (x->nodes[nid].op == op && x->nodes[nid].a == a && x->nodes[nid].b == b) {
                return (nid << 1) ^ out_inv;
            }
        }
        if (x->n_nodes >= MAX_XAG_NODES) return -1;
        int32_t nid = x->n_nodes++;
        x->nodes[nid].op = op;
        x->nodes[nid].a = a;
        x->nodes[nid].b = b;
        return (nid << 1) ^ out_inv;
    }

    uint32_t h = ((uint32_t)op * 2654435761U) ^ ((uint32_t)a * 2246822519U) ^ ((uint32_t)b * 3266489917U);
    for (int p = 0; p < 64; p++) {
        int slot = (int)((h + (uint32_t)p) & 2047U);
        int32_t nid = x->htab[slot];
        if (nid < 0) {
            if (x->n_nodes >= MAX_XAG_NODES) return -1;
            nid = x->n_nodes++;
            x->nodes[nid].op = op;
            x->nodes[nid].a = a;
            x->nodes[nid].b = b;
            x->htab[slot] = nid;
            return (nid << 1);
        }
        if (x->nodes[nid].op == op && x->nodes[nid].a == a && x->nodes[nid].b == b) {
            return (nid << 1);
        }
    }
    if (x->n_nodes >= MAX_XAG_NODES) return -1;
    int32_t nid = x->n_nodes++;
    x->nodes[nid].op = op;
    x->nodes[nid].a = a;
    x->nodes[nid].b = b;
    return (nid << 1);
}

static inline int32_t xag_and(LocalXag *x, int32_t a, int32_t b) {
    if (a < 0 || b < 0) return -1;
    return xag_add_gate(x, XAG_AND, a, b);
}

static inline int32_t xag_xor(LocalXag *x, int32_t a, int32_t b) {
    if (a < 0 || b < 0) return -1;
    return xag_add_gate(x, XAG_XOR, a, b);
}

static inline int32_t xag_or(LocalXag *x, int32_t a, int32_t b) {
    if (a < 0 || b < 0) return -1;
    int32_t r = xag_add_gate(x, XAG_AND, a ^ 1, b ^ 1);
    return (r < 0) ? -1 : (r ^ 1);
}

static inline int32_t xag_mux(LocalXag *x, int32_t s, int32_t t_lit, int32_t e_lit) {
    if (s < 0 || t_lit < 0 || e_lit < 0) return -1;
    if (t_lit == e_lit) return t_lit;
    /* Davio-form MUX: e ^ (s & (e ^ t)) — exposes XOR cancellation! */
    int32_t d = xag_xor(x, e_lit, t_lit);
    int32_t sd = xag_and(x, s, d);
    return xag_xor(x, e_lit, sd);
}

/* Exact optimal Davio-P / Davio-N / Shannon decomposition of a k<=6 LUT into LocalXag */
static int32_t xag_from_lut6_rec(LocalXag *x, uint64_t tt, int k, const int32_t lits[MAX_K], const int32_t l_arr[MAX_K], bool depth_order) {
    tt = tt_replicate6(tt, k);
    if (tt == 0ULL) return 0;
    if (tt == ~0ULL) return 1;
    /* Drop vacuous variables */
    int32_t rl[MAX_K];
    int32_t ra[MAX_K];
    int rk = 0;
    uint64_t cur_tt = tt;
    int keep[MAX_K];
    for (int i = 0; i < k; i++) {
        if (!tt_var_vacuous6(tt, i)) {
            keep[rk] = i;
            rl[rk] = lits[i];
            ra[rk] = l_arr[i];
            rk++;
        }
    }
    if (rk == 0) return (tt & 1ULL) ? 1 : 0;
    if (rk != k) {
        uint64_t ntt = 0;
        for (int m = 0; m < (1 << rk); m++) {
            int full = 0;
            for (int j = 0; j < rk; j++) if ((m >> j) & 1) full |= (1 << keep[j]);
            if ((tt >> full) & 1ULL) ntt |= (1ULL << m);
        }
        cur_tt = tt_replicate6(ntt, rk);
    }
    if (rk == 1) {
        return ((cur_tt & 3ULL) == 2ULL) ? rl[0] : (rl[0] ^ 1);
    }
    if (rk == 2) {
        uint64_t t4 = cur_tt & 15ULL;
        int32_t a = rl[0], b = rl[1];
        switch (t4) {
            case 0x1: return xag_and(x, a ^ 1, b ^ 1);
            case 0x2: return xag_and(x, a, b ^ 1);
            case 0x4: return xag_and(x, a ^ 1, b);
            case 0x6: return xag_xor(x, a, b);
            case 0x7: return xag_or(x, a ^ 1, b ^ 1);
            case 0x8: return xag_and(x, a, b);
            case 0x9: return xag_xor(x, a, b) ^ 1;
            case 0xB: return xag_or(x, a, b ^ 1);
            case 0xD: return xag_or(x, a ^ 1, b);
            case 0xE: return xag_or(x, a, b);
            default: break;
        }
    }

    /* Pick best split variable:
     *   - First check if ANY variable is purely linear (f0 == ~f1): f = f0 ^ v!
     *   - Else pick variable minimizing (supp(f0) + supp(f0^f1)) or latest arrival in depth_order */
    int best_v = 0;
    int best_mode = 0; /* 0=linear, 1=davioP, 2=davioN, 3=shannon */
    int best_score = 1000000;
    for (int v = 0; v < rk; v++) {
        uint64_t m = VAR_MASK[v];
        int s = 1 << v;
        uint64_t f0 = (cur_tt & ~m) | ((cur_tt & ~m) << s);
        uint64_t f1 = (cur_tt & m) | ((cur_tt & m) >> s);
        uint64_t fd = f0 ^ f1;
        if (fd == ~0ULL) {
            best_v = v;
            best_mode = 0;
            break;
        }
        int s0 = 0, s1 = 0, sd = 0;
        for (int j = 0; j < rk; j++) {
            if (j == v) continue;
            if (!tt_var_vacuous6(f0, j)) s0++;
            if (!tt_var_vacuous6(f1, j)) s1++;
            if (!tt_var_vacuous6(fd, j)) sd++;
        }
        int pen_arr = depth_order ? (-ra[v] * 12) : 0;
        /* Positive Davio: f0 ^ (v & fd) */
        int sc_dp = (s0 + sd) * 4 + ((f0 == 0ULL || f0 == ~0ULL) ? -4 : 0) + pen_arr;
        if (sc_dp < best_score) { best_score = sc_dp; best_v = v; best_mode = 1; }
        /* Negative Davio: f1 ^ (~v & fd) */
        int sc_dn = (s1 + sd) * 4 + ((f1 == 0ULL || f1 == ~0ULL) ? -4 : 0) + pen_arr;
        if (sc_dn < best_score) { best_score = sc_dn; best_v = v; best_mode = 2; }
        /* Shannon: (~v & f0) | (v & f1) */
        int sc_sh = (s0 + s1) * 4 + 2 + pen_arr;
        if (sc_sh < best_score) { best_score = sc_sh; best_v = v; best_mode = 3; }
    }

    uint64_t mv = VAR_MASK[best_v];
    int sv = 1 << best_v;
    uint64_t f0 = (cur_tt & ~mv) | ((cur_tt & ~mv) << sv);
    uint64_t f1 = (cur_tt & mv) | ((cur_tt & mv) >> sv);
    uint64_t fd = f0 ^ f1;
    int32_t vl = rl[best_v];

    /* Build sub-arrays without best_v */
    int32_t sl[MAX_K], sa[MAX_K];
    int sk = 0;
    for (int j = 0; j < rk; j++) {
        if (j == best_v) continue;
        sl[sk] = rl[j];
        sa[sk] = ra[j];
        sk++;
    }
    uint64_t f0_c = tt_drop_var6(f0, best_v);
    uint64_t f1_c = tt_drop_var6(f1, best_v);
    uint64_t fd_c = tt_drop_var6(fd, best_v);

    if (best_mode == 0) {
        int32_t l0 = xag_from_lut6_rec(x, f0_c, sk, sl, sa, depth_order);
        return xag_xor(x, l0, vl);
    } else if (best_mode == 1) {
        int32_t l0 = xag_from_lut6_rec(x, f0_c, sk, sl, sa, depth_order);
        int32_t ld = xag_from_lut6_rec(x, fd_c, sk, sl, sa, depth_order);
        return xag_xor(x, l0, xag_and(x, vl, ld));
    } else if (best_mode == 2) {
        int32_t l1 = xag_from_lut6_rec(x, f1_c, sk, sl, sa, depth_order);
        int32_t ld = xag_from_lut6_rec(x, fd_c, sk, sl, sa, depth_order);
        return xag_xor(x, l1, xag_and(x, vl ^ 1, ld));
    } else {
        int32_t l0 = xag_from_lut6_rec(x, f0_c, sk, sl, sa, depth_order);
        int32_t l1 = xag_from_lut6_rec(x, f1_c, sk, sl, sa, depth_order);
        return xag_mux(x, vl, l1, l0);
    }
}

/* Cross-cone Paar XOR CSE / Huffman XOR Re-Balancing on LocalXag */
static void xag_optimize_xor_cones(const LocalXag *src, const int32_t *src_pos, int n_pos,
                                   const int32_t *pi_arr, bool depth_mode,
                                   LocalXag *dst, int32_t *dst_pos) {
    /* Flatten maximal XOR cones in src, then rebuild with Paar CSE (area) or Huffman tree (depth) */
    xag_init(dst, src->n_pis);
    int N = src->n_nodes;
    int32_t *map_lit = (int32_t *)xmalloc((size_t)(N + 1) * sizeof(int32_t));
    int32_t *arr = (int32_t *)xcalloc((size_t)(N + 1), sizeof(int32_t));
    map_lit[0] = 0;
    for (int i = 0; i < src->n_pis; i++) {
        map_lit[i + 1] = lit_pi(i);
        arr[i + 1] = pi_arr ? pi_arr[i] : 0;
    }

    /* Count fanouts of src nodes */
    int32_t *fo = (int32_t *)xcalloc((size_t)(N + 1), sizeof(int32_t));
    for (int i = src->n_pis + 1; i < N; i++) {
        fo[lit_node(src->nodes[i].a)]++;
        fo[lit_node(src->nodes[i].b)]++;
    }
    for (int o = 0; o < n_pos; o++) fo[lit_node(src_pos[o])]++;

    /* Maintain sorted XOR term lists (as node IDs) for XOR nodes */
    typedef struct { int n; int32_t terms[32]; int inv; } XList;
    XList *xl = (XList *)xcalloc((size_t)(N + 1), sizeof(XList));

    for (int i = src->n_pis + 1; i < N; i++) {
        const XagNode *nd = &src->nodes[i];
        int32_t la = map_lit[lit_node(nd->a)] ^ lit_inv(nd->a);
        int32_t lb = map_lit[lit_node(nd->b)] ^ lit_inv(nd->b);
        if (nd->op == XAG_AND) {
            map_lit[i] = xag_and(dst, la, lb);
            int32_t aa = arr[lit_node(nd->a)], ab = arr[lit_node(nd->b)];
            arr[i] = (aa > ab ? aa : ab) + 1;
            continue;
        }
        /* XOR node: collect flattened terms from children if child is XOR */
        int32_t na = lit_node(nd->a), nb = lit_node(nd->b);
        int inv = lit_inv(nd->a) ^ lit_inv(nd->b);
        int32_t tmp[64];
        int tn = 0;
        if (na > src->n_pis && src->nodes[na].op == XAG_XOR && xl[na].n > 0 && xl[na].n <= 24) {
            inv ^= xl[na].inv;
            for (int j = 0; j < xl[na].n; j++) tmp[tn++] = xl[na].terms[j];
        } else if (na > 0) {
            tmp[tn++] = la & ~1;
            inv ^= (la & 1);
        }
        if (nb > src->n_pis && src->nodes[nb].op == XAG_XOR && xl[nb].n > 0 && xl[nb].n <= 24) {
            inv ^= xl[nb].inv;
            for (int j = 0; j < xl[nb].n; j++) tmp[tn++] = xl[nb].terms[j];
        } else if (nb > 0) {
            tmp[tn++] = lb & ~1;
            inv ^= (lb & 1);
        }
        /* Sort & cancel duplicate pairs (a ^ a = 0)! */
        for (int p = 0; p < tn; p++) {
            for (int q = p + 1; q < tn; q++) {
                if (tmp[q] < tmp[p]) { int32_t t = tmp[p]; tmp[p] = tmp[q]; tmp[q] = t; }
            }
        }
        int cn = 0;
        for (int p = 0; p < tn; ) {
            if (p + 1 < tn && tmp[p] == tmp[p + 1]) {
                p += 2; /* exact XOR cancellation! */
            } else {
                if (cn < 32) xl[i].terms[cn++] = tmp[p];
                p++;
            }
        }
        xl[i].n = cn;
        xl[i].inv = inv;

        /* Build balanced XOR tree (arrival-sorted in depth_mode, ID-sorted for CSE in area mode) */
        if (cn == 0) {
            map_lit[i] = inv ? 1 : 0;
            arr[i] = 0;
        } else if (cn == 1) {
            map_lit[i] = xl[i].terms[0] ^ inv;
            arr[i] = 1;
        } else {
            int32_t cur[32];
            int32_t ca[32];
            for (int j = 0; j < cn; j++) {
                cur[j] = xl[i].terms[j];
                int32_t dn = lit_node(cur[j]);
                ca[j] = (dn <= dst->n_pis) ? (pi_arr ? pi_arr[dn - 1] : 0) : 2;
            }
            int m = cn;
            while (m > 1) {
                if (depth_mode) {
                    /* Huffman merge two earliest-arriving terms */
                    int i1 = 0, i2 = 1;
                    if (ca[i2] < ca[i1]) { int t = i1; i1 = i2; i2 = t; }
                    for (int j = 2; j < m; j++) {
                        if (ca[j] < ca[i1]) { i2 = i1; i1 = j; }
                        else if (ca[j] < ca[i2]) { i2 = j; }
                    }
                    int32_t nl = xag_xor(dst, cur[i1], cur[i2]);
                    int32_t na_v = (ca[i1] > ca[i2] ? ca[i1] : ca[i2]) + 1;
                    if (i1 > i2) { int t = i1; i1 = i2; i2 = t; }
                    cur[i1] = nl; ca[i1] = na_v;
                    cur[i2] = cur[m - 1]; ca[i2] = ca[m - 1];
                    m--;
                } else {
                    /* Pairwise canonical merge (maximizes structural hash CSE across cones!) */
                    int nm = 0;
                    for (int j = 0; j < m; j += 2) {
                        if (j + 1 < m) {
                            cur[nm] = xag_xor(dst, cur[j], cur[j + 1]);
                            ca[nm] = (ca[j] > ca[j + 1] ? ca[j] : ca[j + 1]) + 1;
                        } else {
                            cur[nm] = cur[j];
                            ca[nm] = ca[j];
                        }
                        nm++;
                    }
                    m = nm;
                }
            }
            map_lit[i] = (cur[0] < 0) ? -1 : (cur[0] ^ inv);
            arr[i] = ca[0];
        }
    }
    for (int o = 0; o < n_pos; o++) {
        int32_t l = src_pos[o];
        int32_t ml = map_lit[lit_node(l)];
        dst_pos[o] = (ml < 0) ? -1 : (ml ^ lit_inv(l));
    }
    free(map_lit);
    free(arr);
    free(fo);
    free(xl);
}

/* Native K=6 Priority-Cut Mapper on LocalXag -> LocalLutNet */
typedef struct {
    int k;
    int32_t leaves[MAX_K];
    uint64_t tt;
    uint64_t sig;
    int32_t delay;
    float aflow;
} Cut;

typedef struct {
    int n;
    Cut cuts[MAX_CUTS + 1];
} CutSet;

typedef struct {
    int n_pis;
    int n_pos;
    int n_gates;
    int k[MAX_WIN_M * 3];
    int32_t fi[MAX_WIN_M * 3][MAX_K]; /* 0..n_pis-1 = PI, n_pis+g = gate g */
    uint64_t tt[MAX_WIN_M * 3];
    int32_t po_wire[MAX_WIN_O];
    int n_edges;
    int max_arr;
} LocalLutNet;

static inline uint64_t cut_sig(const int32_t *lv, int k) {
    uint64_t s = 0;
    for (int i = 0; i < k; i++) s |= (1ULL << ((uint32_t)lv[i] & 63U));
    return s;
}

static bool cut_subset(const Cut *a, const Cut *b) {
    if (a->k > b->k || (a->sig & ~b->sig)) return false;
    int i = 0, j = 0;
    while (i < a->k && j < b->k) {
        if (a->leaves[i] == b->leaves[j]) { i++; j++; }
        else if (a->leaves[i] > b->leaves[j]) { j++; }
        else return false;
    }
    return i == a->k;
}

static int merge_cut_leaves(const int32_t *a, int na, const int32_t *b, int nb, int32_t out[MAX_K]) {
    int i = 0, j = 0, n = 0;
    while (i < na && j < nb) {
        int32_t v;
        if (a[i] == b[j]) { v = a[i]; i++; j++; }
        else if (a[i] < b[j]) { v = a[i++]; }
        else { v = b[j++]; }
        if (n >= MAX_K) return -1;
        out[n++] = v;
    }
    while (i < na) { if (n >= MAX_K) return -1; out[n++] = a[i++]; }
    while (j < nb) { if (n >= MAX_K) return -1; out[n++] = b[j++]; }
    return n;
}

static void cut_map_pos(const int32_t *sub, int nsub, const int32_t *sup, int nsup, int pos[MAX_K]) {
    int j = 0;
    for (int i = 0; i < nsub; i++) {
        while (j < nsup && sup[j] < sub[i]) j++;
        pos[i] = j;
    }
}

static bool cut_better_fn(const Cut *a, const Cut *b, bool depth_first) {
    if (depth_first) {
        if (a->delay != b->delay) return a->delay < b->delay;
        if (fabsf(a->aflow - b->aflow) > 1e-4f) return a->aflow < b->aflow;
        return a->k < b->k;
    } else {
        if (fabsf(a->aflow - b->aflow) > 1e-4f) return a->aflow < b->aflow;
        if (a->delay != b->delay) return a->delay < b->delay;
        return a->k < b->k;
    }
}

static void cutset_add(CutSet *cs, const Cut *cand, bool depth_first) {
    for (int i = 0; i < cs->n; i++) {
        if (cut_subset(&cs->cuts[i], cand)) return;
    }
    int w = 0;
    for (int i = 0; i < cs->n; i++) {
        if (!cut_subset(cand, &cs->cuts[i])) cs->cuts[w++] = cs->cuts[i];
    }
    cs->n = w;
    int pos = cs->n;
    while (pos > 0 && cut_better_fn(cand, &cs->cuts[pos - 1], depth_first)) {
        if (pos < MAX_CUTS) cs->cuts[pos] = cs->cuts[pos - 1];
        pos--;
    }
    if (pos < MAX_CUTS) {
        cs->cuts[pos] = *cand;
        if (cs->n < MAX_CUTS) cs->n++;
    }
}

static int local_lutnet_compact(LocalLutNet *net, const int32_t *pi_arr) {
    /* Vacuous shrink + polarity-folding CSE + single-fanout collapse inside LocalLutNet */
    int I = net->n_pis;
    for (int pass = 0; pass < 3; pass++) {
        bool changed = false;
        int ng = net->n_gates;
        bool alive[MAX_WIN_M * 3];
        int fo[MAX_WIN_I + MAX_WIN_M * 3];
        memset(fo, 0, sizeof(fo));
        for (int g = 0; g < ng; g++) alive[g] = true;

        /* Mark live from POs */
        bool reach[MAX_WIN_M * 3];
        memset(reach, 0, sizeof(reach));
        for (int o = 0; o < net->n_pos; o++) {
            int w = net->po_wire[o];
            if (w >= I) reach[w - I] = true;
        }
        for (int g = ng - 1; g >= 0; g--) {
            if (!reach[g]) { alive[g] = false; continue; }
            shrink_lut6(net->fi[g], &net->k[g], &net->tt[g]);
            sort_lut6_inputs(net->fi[g], net->k[g], &net->tt[g]);
            for (int i = 0; i < net->k[g]; i++) {
                int u = net->fi[g][i];
                if (u >= I) reach[u - I] = true;
            }
        }
        /* Eliminate buffers and non-PO inverters */
        bool is_po_w[MAX_WIN_I + MAX_WIN_M * 3];
        memset(is_po_w, 0, sizeof(is_po_w));
        for (int o = 0; o < net->n_pos; o++) is_po_w[net->po_wire[o]] = true;

        for (int g = 0; g < ng; g++) {
            if (!alive[g]) continue;
            int gw = I + g;
            if (net->k[g] == 1 && (net->tt[g] & 3ULL) == 2ULL) {
                int src = net->fi[g][0];
                for (int h = g + 1; h < ng; h++) {
                    if (!alive[h]) continue;
                    for (int i = 0; i < net->k[h]; i++) if (net->fi[h][i] == gw) net->fi[h][i] = src;
                }
                for (int o = 0; o < net->n_pos; o++) if (net->po_wire[o] == gw) net->po_wire[o] = src;
                alive[g] = false;
                changed = true;
            } else if (net->k[g] == 1 && (net->tt[g] & 3ULL) == 1ULL && !is_po_w[gw]) {
                int src = net->fi[g][0];
                for (int h = g + 1; h < ng; h++) {
                    if (!alive[h]) continue;
                    for (int i = 0; i < net->k[h]; i++) {
                        if (net->fi[h][i] == gw) {
                            net->fi[h][i] = src;
                            net->tt[h] = tt_flip_var(net->tt[h], i);
                        }
                    }
                }
                alive[g] = false;
                changed = true;
            }
        }

        /* Pairwise CSE with polarity folding */
        for (int g = 0; g < ng; g++) {
            if (!alive[g] || net->k[g] == 0) continue;
            shrink_lut6(net->fi[g], &net->k[g], &net->tt[g]);
            sort_lut6_inputs(net->fi[g], net->k[g], &net->tt[g]);
            for (int p = 0; p < g; p++) {
                if (!alive[p] || net->k[p] != net->k[g]) continue;
                if (memcmp(net->fi[p], net->fi[g], (size_t)net->k[g] * sizeof(int32_t)) != 0) continue;
                bool eq = (net->tt[p] == net->tt[g]);
                bool inv = (net->tt[p] == ~net->tt[g]);
                if (eq || (inv && !is_po_w[I + g])) {
                    int gw = I + g, pw = I + p;
                    for (int h = g + 1; h < ng; h++) {
                        if (!alive[h]) continue;
                        for (int i = 0; i < net->k[h]; i++) {
                            if (net->fi[h][i] == gw) {
                                net->fi[h][i] = pw;
                                if (inv) net->tt[h] = tt_flip_var(net->tt[h], i);
                            }
                        }
                    }
                    if (eq) {
                        for (int o = 0; o < net->n_pos; o++) if (net->po_wire[o] == gw) net->po_wire[o] = pw;
                    }
                    alive[g] = false;
                    changed = true;
                    break;
                }
            }
        }

        /* Single-fanout collapse into K<=6 consumer */
        memset(fo, 0, sizeof(fo));
        for (int g = 0; g < ng; g++) {
            if (!alive[g]) continue;
            for (int i = 0; i < net->k[g]; i++) fo[net->fi[g][i]]++;
        }
        for (int o = 0; o < net->n_pos; o++) fo[net->po_wire[o]]++;
        for (int g = ng - 1; g >= 0; g--) {
            if (!alive[g]) continue;
            for (int i = 0; i < net->k[g]; i++) {
                int uw = net->fi[g][i];
                if (uw < I || fo[uw] != 1 || is_po_w[uw]) continue;
                int ug = uw - I;
                if (!alive[ug]) continue;
                int32_t mfi[12];
                int mk = 0;
                for (int j = 0; j < net->k[g]; j++) if (j != i) mfi[mk++] = net->fi[g][j];
                int upos[MAX_K];
                for (int j = 0; j < net->k[ug]; j++) {
                    int fnd = -1;
                    for (int m = 0; m < mk; m++) if (mfi[m] == net->fi[ug][j]) { fnd = m; break; }
                    if (fnd < 0) {
                        if (mk < 12) { upos[j] = mk; mfi[mk++] = net->fi[ug][j]; }
                        else { mk = 99; break; }
                    } else upos[j] = fnd;
                }
                if (mk <= MAX_K) {
                    uint64_t uexp = tt_expand6(net->tt[ug], net->k[ug], upos);
                    uint64_t gin[MAX_K];
                    int cur = 0;
                    for (int j = 0; j < net->k[g]; j++) gin[j] = (j == i) ? uexp : VAR_MASK[cur++];
                    uint64_t ntt = eval_lut6_word(net->k[g], net->tt[g], gin);
                    net->k[g] = mk;
                    for (int j = 0; j < mk; j++) net->fi[g][j] = mfi[j];
                    net->tt[g] = ntt;
                    shrink_lut6(net->fi[g], &net->k[g], &net->tt[g]);
                    sort_lut6_inputs(net->fi[g], net->k[g], &net->tt[g]);
                    alive[ug] = false;
                    changed = true;
                    break;
                }
            }
        }

        /* Compact live gate indices */
        int remap[MAX_WIN_M * 3];
        int new_ng = 0;
        for (int g = 0; g < ng; g++) {
            if (!alive[g]) { remap[g] = -1; continue; }
            remap[g] = new_ng;
            if (new_ng != g) {
                net->k[new_ng] = net->k[g];
                memcpy(net->fi[new_ng], net->fi[g], MAX_K * sizeof(int32_t));
                net->tt[new_ng] = net->tt[g];
            }
            for (int i = 0; i < net->k[new_ng]; i++) {
                if (net->fi[new_ng][i] >= I) net->fi[new_ng][i] = I + remap[net->fi[new_ng][i] - I];
            }
            new_ng++;
        }
        for (int o = 0; o < net->n_pos; o++) {
            if (net->po_wire[o] >= I) net->po_wire[o] = I + remap[net->po_wire[o] - I];
        }
        net->n_gates = new_ng;
        if (!changed) break;
    }

    /* Compute final edges and max arrival */
    int arr[MAX_WIN_I + MAX_WIN_M * 3];
    for (int i = 0; i < I; i++) arr[i] = pi_arr ? pi_arr[i] : 0;
    int edges = 0;
    for (int g = 0; g < net->n_gates; g++) {
        edges += net->k[g];
        int a = 0;
        for (int i = 0; i < net->k[g]; i++) {
            if (arr[net->fi[g][i]] > a) a = arr[net->fi[g][i]];
        }
        arr[I + g] = a + ((net->k[g] >= 1) ? 1 : 0);
    }
    int ma = 0;
    for (int o = 0; o < net->n_pos; o++) {
        if (arr[net->po_wire[o]] > ma) ma = arr[net->po_wire[o]];
    }
    net->n_edges = edges;
    net->max_arr = ma;
    return net->n_gates;
}

static bool map_xag_to_lut6(const LocalXag *x, const int32_t *po_lits, int n_pos,
                            const int32_t *pi_arr, bool depth_first,
                            LocalLutNet *out_net) {
    int N = x->n_nodes;
    if (N <= x->n_pis) return false;
    for (int o = 0; o < n_pos; o++) if (po_lits[o] < 0) return false;

    CutSet *csets = (CutSet *)xcalloc((size_t)N, sizeof(CutSet));
    Cut *best = (Cut *)xcalloc((size_t)N, sizeof(Cut));
    int32_t *arr = (int32_t *)xcalloc((size_t)N, sizeof(int32_t));
    float *aflow = (float *)xcalloc((size_t)N, sizeof(float));
    float *refs = (float *)xcalloc((size_t)N, sizeof(float));

    for (int i = 0; i < N; i++) refs[i] = 1.0f;
    for (int i = x->n_pis + 1; i < N; i++) {
        refs[lit_node(x->nodes[i].a)] += 1.0f;
        refs[lit_node(x->nodes[i].b)] += 1.0f;
    }
    for (int i = 0; i < x->n_pis; i++) {
        int nid = i + 1;
        arr[nid] = pi_arr ? pi_arr[i] : 0;
        Cut c;
        memset(&c, 0, sizeof(c));
        c.k = 1; c.leaves[0] = nid; c.tt = VAR_MASK[0]; c.sig = cut_sig(c.leaves, 1);
        c.delay = arr[nid]; c.aflow = 0.0f;
        csets[nid].n = 1;
        csets[nid].cuts[0] = c;
        best[nid] = c;
    }

    /* 2 passes: pass 0 = depth/area-flow, pass 1 = refined area-flow */
    for (int pass = 0; pass < 2; pass++) {
        bool df = (pass == 0) ? depth_first : false;
        if (depth_first && pass == 1) df = true;
        for (int nid = x->n_pis + 1; nid < N; nid++) {
            const XagNode *nd = &x->nodes[nid];
            int32_t na = lit_node(nd->a), nb = lit_node(nd->b);
            int ia = lit_inv(nd->a), ib = lit_inv(nd->b);
            CutSet *cs = &csets[nid];
            cs->n = 0;
            /* Trivial 1-leaf cut for this node */
            Cut triv;
            memset(&triv, 0, sizeof(triv));
            triv.k = 1; triv.leaves[0] = nid; triv.tt = VAR_MASK[0];
            triv.sig = cut_sig(triv.leaves, 1);
            triv.delay = INF_LEV; triv.aflow = 1e9f;

            const CutSet *csa = &csets[na];
            const CutSet *csb = &csets[nb];
            for (int i = 0; i < csa->n; i++) {
                const Cut *ca = &csa->cuts[i];
                for (int j = 0; j < csb->n; j++) {
                    const Cut *cb = &csb->cuts[j];
                    int32_t ml[MAX_K];
                    int mk = merge_cut_leaves(ca->leaves, ca->k, cb->leaves, cb->k, ml);
                    if (mk < 0) continue;
                    int pa[MAX_K], pb[MAX_K];
                    cut_map_pos(ca->leaves, ca->k, ml, mk, pa);
                    cut_map_pos(cb->leaves, cb->k, ml, mk, pb);
                    uint64_t tta = tt_expand6(ca->tt, ca->k, pa);
                    uint64_t ttb = tt_expand6(cb->tt, cb->k, pb);
                    if (ia) tta = ~tta;
                    if (ib) ttb = ~ttb;
                    uint64_t ntt = (nd->op == XAG_AND) ? (tta & ttb) : (tta ^ ttb);
                    /* Automatic vacuous-leaf shrinkage (reconvergent XOR cancel!) */
                    shrink_lut6(ml, &mk, &ntt);
                    Cut cand;
                    cand.k = mk;
                    for (int u = 0; u < mk; u++) cand.leaves[u] = ml[u];
                    cand.tt = ntt;
                    cand.sig = cut_sig(ml, mk);
                    int d = 0;
                    float af = (mk >= 1) ? 1.0f : 0.0f;
                    for (int u = 0; u < mk; u++) {
                        if (arr[ml[u]] > d) d = arr[ml[u]];
                        af += aflow[ml[u]];
                    }
                    cand.delay = d + ((mk >= 1) ? 1 : 0);
                    cand.aflow = af / (refs[nid] > 1.0f ? refs[nid] : 1.0f);
                    cutset_add(cs, &cand, df);
                }
            }
            if (cs->n == 0) {
                free(csets); free(best); free(arr); free(aflow); free(refs);
                return false;
            }
            best[nid] = cs->cuts[0];
            arr[nid] = best[nid].delay;
            aflow[nid] = best[nid].aflow;
            triv.delay = arr[nid];
            triv.aflow = aflow[nid];
            /* Keep trivial cut at end so consumers can cut at nid */
            if (cs->n < MAX_CUTS) cs->cuts[cs->n++] = triv;
            else cs->cuts[MAX_CUTS - 1] = triv;
        }
    }

    /* Extract mapped LocalLutNet from POs backward */
    int32_t *node_to_wire = (int32_t *)xmalloc((size_t)N * sizeof(int32_t));
    for (int i = 0; i < N; i++) node_to_wire[i] = -1;
    for (int i = 0; i < x->n_pis; i++) node_to_wire[i + 1] = i;

    uint8_t *need = (uint8_t *)xcalloc((size_t)N, 1);
    int32_t stk[MAX_XAG_NODES];
    int top = 0;
    for (int o = 0; o < n_pos; o++) {
        int32_t nid = lit_node(po_lits[o]);
        if (nid > x->n_pis && !need[nid]) {
            need[nid] = 1;
            stk[top++] = nid;
        }
    }
    while (top > 0) {
        int32_t nid = stk[--top];
        const Cut *bc = &best[nid];
        for (int i = 0; i < bc->k; i++) {
            int32_t lv = bc->leaves[i];
            if (lv > x->n_pis && !need[lv]) {
                need[lv] = 1;
                stk[top++] = lv;
            }
        }
    }

    memset(out_net, 0, sizeof(*out_net));
    out_net->n_pis = x->n_pis;
    out_net->n_pos = n_pos;
    int ng = 0;
    bool ok = true;
    for (int nid = x->n_pis + 1; nid < N; nid++) {
        if (!need[nid]) continue;
        if (ng >= MAX_WIN_M * 3 - n_pos - 2) { ok = false; break; }
        const Cut *bc = &best[nid];
        out_net->k[ng] = bc->k;
        for (int i = 0; i < bc->k; i++) {
            int32_t w = node_to_wire[bc->leaves[i]];
            if (w < 0) { ok = false; break; }
            out_net->fi[ng][i] = w;
        }
        if (!ok) break;
        out_net->tt[ng] = bc->tt;
        node_to_wire[nid] = x->n_pis + ng;
        ng++;
    }
    if (ok) {
        /* Handle PO polarities (push inversion into unique-fanout PO LUT if possible!) */
        int fo_g[MAX_WIN_M * 3];
        memset(fo_g, 0, sizeof(fo_g));
        for (int g = 0; g < ng; g++) {
            for (int i = 0; i < out_net->k[g]; i++) {
                if (out_net->fi[g][i] >= x->n_pis) fo_g[out_net->fi[g][i] - x->n_pis]++;
            }
        }
        for (int o = 0; o < n_pos; o++) {
            int32_t nid = lit_node(po_lits[o]);
            int inv = lit_inv(po_lits[o]);
            if (nid == 0) {
                /* Const PO */
                out_net->k[ng] = 0;
                out_net->tt[ng] = inv ? ~0ULL : 0ULL;
                out_net->po_wire[o] = x->n_pis + ng;
                ng++;
            } else if (nid <= x->n_pis) {
                int pi_w = nid - 1;
                if (!inv) {
                    out_net->po_wire[o] = pi_w;
                } else {
                    out_net->k[ng] = 1;
                    out_net->fi[ng][0] = pi_w;
                    out_net->tt[ng] = ~VAR_MASK[0];
                    out_net->po_wire[o] = x->n_pis + ng;
                    ng++;
                }
            } else {
                int gw = node_to_wire[nid];
                if (!inv) {
                    out_net->po_wire[o] = gw;
                } else {
                    /* Check if no other PO uses gw with different polarity and fo_g==0 */
                    bool shared = (fo_g[gw - x->n_pis] > 0);
                    for (int o2 = 0; o2 < n_pos; o2++) {
                        if (o2 != o && lit_node(po_lits[o2]) == nid) shared = true;
                    }
                    if (!shared) {
                        out_net->tt[gw - x->n_pis] = ~out_net->tt[gw - x->n_pis];
                        out_net->po_wire[o] = gw;
                    } else {
                        out_net->k[ng] = 1;
                        out_net->fi[ng][0] = gw;
                        out_net->tt[ng] = ~VAR_MASK[0];
                        out_net->po_wire[o] = x->n_pis + ng;
                        ng++;
                    }
                }
            }
        }
        out_net->n_gates = ng;
        local_lutnet_compact(out_net, pi_arr);
    }

    free(csets); free(best); free(arr); free(aflow); free(refs);
    free(node_to_wire); free(need);
    return ok;
}

/* ============================================================================
 * 5. Exact 2^I Exhaustive Verification for LocalLutNet (I <= 12)
 * ============================================================================ */

static bool verify_local_lutnet_exact(const LocalLutNet *cand,
                                      const uint64_t pi_tt[MAX_WIN_I][MAX_WORDS],
                                      const uint64_t orig_po_tt[MAX_WIN_O][MAX_WORDS]) {
    int I = cand->n_pis;
    int nw = tt_nwords(I);
    static uint64_t wire_tt[MAX_WIN_I + MAX_WIN_M * 3][MAX_WORDS];
    for (int i = 0; i < I; i++) memcpy(wire_tt[i], pi_tt[i], (size_t)nw * sizeof(uint64_t));
    for (int g = 0; g < cand->n_gates; g++) {
        int k = cand->k[g];
        uint64_t in_w[MAX_K];
        for (int w = 0; w < nw; w++) {
            for (int j = 0; j < k; j++) in_w[j] = wire_tt[cand->fi[g][j]][w];
            wire_tt[I + g][w] = eval_lut6_word(k, cand->tt[g], in_w);
        }
    }
    for (int o = 0; o < cand->n_pos; o++) {
        int pw = cand->po_wire[o];
        if (pw < 0 || pw >= I + cand->n_gates) return false;
        if (!mw_equal(wire_tt[pw], orig_po_tt[o], nw)) return false;
    }
    return true;
}

/* ============================================================================
 * 6. The 4 Catalyzed XAG & Algebraic Divisor Rules (Move 37)
 * ============================================================================ */

typedef struct {
    int I, O, M;
    int32_t pi_nets[MAX_WIN_I];
    int32_t pi_arr[MAX_WIN_I];
    int32_t po_nets[MAX_WIN_O];
    int32_t gate_ids[MAX_WIN_M]; /* in topo order */
    int orig_edges;
    int orig_max_arr;
    /* Indexed original local gates (0..I-1 = PIs, I+g = gate g) */
    int orig_k[MAX_WIN_M];
    int32_t orig_fi[MAX_WIN_M][MAX_K];
    uint64_t orig_tt[MAX_WIN_M];
    int32_t orig_po_wire[MAX_WIN_O];
    uint64_t pi_tt[MAX_WIN_I][MAX_WORDS];
    uint64_t orig_po_tt[MAX_WIN_O][MAX_WORDS];
} WinCtx;

static bool cand_beats(const LocalLutNet *cand, const LocalLutNet *best, bool has_best,
                       int orig_m, int orig_e, int orig_arr, bool depth_mode) {
    if (!has_best) {
        if (depth_mode) {
            if (cand->max_arr < orig_arr && cand->n_gates <= orig_m + 1) return true;
            if (cand->max_arr == orig_arr && cand->n_gates < orig_m) return true;
            if (cand->n_gates < orig_m && cand->max_arr <= orig_arr) return true;
            return false;
        } else {
            if (cand->n_gates < orig_m && cand->max_arr <= orig_arr + 1) return true;
            if (cand->n_gates == orig_m && cand->max_arr < orig_arr && cand->n_edges <= orig_e) return true;
            if (cand->n_gates == orig_m && cand->max_arr == orig_arr && cand->n_edges < orig_e) return true;
            return false;
        }
    }
    if (depth_mode) {
        if (cand->max_arr != best->max_arr) return cand->max_arr < best->max_arr;
        if (cand->n_gates != best->n_gates) return cand->n_gates < best->n_gates;
        return cand->n_edges < best->n_edges;
    } else {
        if (cand->n_gates != best->n_gates) return cand->n_gates < best->n_gates;
        if (cand->max_arr != best->max_arr) return cand->max_arr < best->max_arr;
        return cand->n_edges < best->n_edges;
    }
}

/* Recursive multi-word optimal Davio/Shannon XAG builder for Rule 1 */
static int32_t xag_from_mw_rec(LocalXag *x, const uint64_t *f, int I,
                               const int32_t *var_lits, const int32_t *var_arr,
                               int active_mask, bool depth_order, int depth_lim) {
    int nw = tt_nwords(I);
    if (mw_is_const0(f, nw)) return 0;
    if (mw_is_const1(f, nw)) return 1;
    int smask = mw_support_mask(f, I) & active_mask;
    if (smask == 0) return (f[0] & 1ULL) ? 1 : 0;
    int scnt = popcount_u32((uint32_t)smask);
    if (scnt <= 6) {
        int32_t lfi[MAX_K];
        int lk = 0;
        uint64_t ltt = mw_extract_lut6(f, I, smask, lfi, &lk);
        int32_t sub_l[MAX_K], sub_a[MAX_K];
        for (int j = 0; j < lk; j++) {
            sub_l[j] = var_lits[lfi[j]];
            sub_a[j] = var_arr[lfi[j]];
        }
        return xag_from_lut6_rec(x, ltt, lk, sub_l, sub_a, depth_order);
    }
    if (depth_lim <= 0 || x->n_nodes > MAX_XAG_NODES - 32) return -1;

    uint64_t f0[MAX_WORDS], f1[MAX_WORDS], fd[MAX_WORDS];
    int best_v = -1, best_mode = 1, best_sc = 1000000;
    for (int v = 0; v < I; v++) {
        if (!((smask >> v) & 1)) continue;
        mw_cofactor(f, I, v, 0, f0);
        mw_cofactor(f, I, v, 1, f1);
        for (int w = 0; w < nw; w++) fd[w] = f0[w] ^ f1[w];
        if (mw_is_const1(fd, nw)) {
            best_v = v;
            best_mode = 0; /* Pure linear XOR variable! */
            break;
        }
        int s0 = popcount_u32((uint32_t)(mw_support_mask(f0, I) & active_mask));
        int s1 = popcount_u32((uint32_t)(mw_support_mask(f1, I) & active_mask));
        int sd = popcount_u32((uint32_t)(mw_support_mask(fd, I) & active_mask));
        int pen = depth_order ? (-var_arr[v] * 10) : 0;
        int sc_dp = (s0 + sd) * 4 + pen;
        if (sc_dp < best_sc) { best_sc = sc_dp; best_v = v; best_mode = 1; }
        int sc_dn = (s1 + sd) * 4 + pen;
        if (sc_dn < best_sc) { best_sc = sc_dn; best_v = v; best_mode = 2; }
        int sc_sh = (s0 + s1) * 4 + 2 + pen;
        if (sc_sh < best_sc) { best_sc = sc_sh; best_v = v; best_mode = 3; }
    }
    if (best_v < 0) return -1;

    mw_cofactor(f, I, best_v, 0, f0);
    mw_cofactor(f, I, best_v, 1, f1);
    for (int w = 0; w < nw; w++) fd[w] = f0[w] ^ f1[w];
    int nmask = smask & ~(1 << best_v);
    int32_t vl = var_lits[best_v];

    if (best_mode == 0) {
        int32_t l0 = xag_from_mw_rec(x, f0, I, var_lits, var_arr, nmask, depth_order, depth_lim - 1);
        return xag_xor(x, l0, vl);
    } else if (best_mode == 1) {
        int32_t l0 = xag_from_mw_rec(x, f0, I, var_lits, var_arr, nmask, depth_order, depth_lim - 1);
        int32_t ld = xag_from_mw_rec(x, fd, I, var_lits, var_arr, nmask, depth_order, depth_lim - 1);
        return xag_xor(x, l0, xag_and(x, vl, ld));
    } else if (best_mode == 2) {
        int32_t l1 = xag_from_mw_rec(x, f1, I, var_lits, var_arr, nmask, depth_order, depth_lim - 1);
        int32_t ld = xag_from_mw_rec(x, fd, I, var_lits, var_arr, nmask, depth_order, depth_lim - 1);
        return xag_xor(x, l1, xag_and(x, vl ^ 1, ld));
    } else {
        int32_t l0 = xag_from_mw_rec(x, f0, I, var_lits, var_arr, nmask, depth_order, depth_lim - 1);
        int32_t l1 = xag_from_mw_rec(x, f1, I, var_lits, var_arr, nmask, depth_order, depth_lim - 1);
        return xag_mux(x, vl, l1, l0);
    }
}

/* Rule 1 (CAT_LINEAR_XOR): Linear-kernel extraction + exact Davio/Shannon XAG + K=6 DP */
static bool try_rule1_cat_linear_xor(const WinCtx *wc, bool depth_mode, LocalLutNet *out) {
    /* First check instant direct support shrinkage (all outputs <= 6 effective vars!) */
    int nw = tt_nwords(wc->I);
    bool all_le6 = true;
    for (int o = 0; o < wc->O; o++) {
        if (popcount_u32((uint32_t)mw_support_mask(wc->orig_po_tt[o], wc->I)) > 6) {
            all_le6 = false;
            break;
        }
    }
    if (all_le6 && wc->O <= wc->M) {
        LocalLutNet direct;
        memset(&direct, 0, sizeof(direct));
        direct.n_pis = wc->I;
        direct.n_pos = wc->O;
        int ng = 0;
        for (int o = 0; o < wc->O; o++) {
            int sm = mw_support_mask(wc->orig_po_tt[o], wc->I);
            int32_t fi[MAX_K];
            int k = 0;
            uint64_t tt = mw_extract_lut6(wc->orig_po_tt[o], wc->I, sm, fi, &k);
            if (k == 1 && (tt & 3ULL) == 2ULL) {
                direct.po_wire[o] = fi[0];
            } else {
                direct.k[ng] = k;
                memcpy(direct.fi[ng], fi, (size_t)k * sizeof(int32_t));
                direct.tt[ng] = tt;
                direct.po_wire[o] = wc->I + ng;
                ng++;
            }
        }
        direct.n_gates = ng;
        local_lutnet_compact(&direct, wc->pi_arr);
        if (verify_local_lutnet_exact(&direct, wc->pi_tt, wc->orig_po_tt)) {
            if (cand_beats(&direct, out, false, wc->M, wc->orig_edges, wc->orig_max_arr, depth_mode)) {
                *out = direct;
                return true;
            }
        }
    }

    if (wc->I > 10) return false; /* Full truth-table Davio XAG synthesis for I <= 10 */

    /* Detect exact 2-var linear XOR kernels (x_a ^ x_b) shared across ALL outputs! */
    LocalXag xag;
    xag_init(&xag, wc->I);
    int32_t var_lits[MAX_WIN_I];
    int32_t var_arr[MAX_WIN_I];
    for (int i = 0; i < wc->I; i++) {
        var_lits[i] = lit_pi(i);
        var_arr[i] = wc->pi_arr[i];
    }

    uint64_t cur_po[MAX_WIN_O][MAX_WORDS];
    for (int o = 0; o < wc->O; o++) memcpy(cur_po[o], wc->orig_po_tt[o], (size_t)nw * sizeof(uint64_t));

    int active_mask = (1 << wc->I) - 1;
    uint64_t c00[MAX_WORDS], c01[MAX_WORDS], c10[MAX_WORDS], c11[MAX_WORDS], t0[MAX_WORDS], t1[MAX_WORDS];
    for (int a = 0; a < wc->I; a++) {
        if (!((active_mask >> a) & 1)) continue;
        for (int b = a + 1; b < wc->I; b++) {
            if (!((active_mask >> b) & 1)) continue;
            bool ok_xor = true;
            bool any_dep = false;
            for (int o = 0; o < wc->O; o++) {
                mw_cofactor(cur_po[o], wc->I, a, 0, t0);
                mw_cofactor(cur_po[o], wc->I, a, 1, t1);
                mw_cofactor(t0, wc->I, b, 0, c00);
                mw_cofactor(t0, wc->I, b, 1, c01);
                mw_cofactor(t1, wc->I, b, 0, c10);
                mw_cofactor(t1, wc->I, b, 1, c11);
                if (!mw_equal(c00, c11, nw) || !mw_equal(c01, c10, nw)) {
                    ok_xor = false;
                    break;
                }
                if (!mw_equal(c00, c01, nw)) any_dep = true;
            }
            if (ok_xor && any_dep) {
                /* Substitute var a := x_a ^ x_b catalyst, project b := 0! */
                var_lits[a] = xag_xor(&xag, var_lits[a], var_lits[b]);
                var_arr[a] = (var_arr[a] > var_arr[b] ? var_arr[a] : var_arr[b]) + 1;
                active_mask &= ~(1 << b);
                for (int o = 0; o < wc->O; o++) {
                    mw_cofactor(cur_po[o], wc->I, b, 0, t0);
                    memcpy(cur_po[o], t0, (size_t)nw * sizeof(uint64_t));
                }
            }
        }
    }

    bool found = false;
    LocalLutNet best_cand;
    memset(&best_cand, 0, sizeof(best_cand));
    for (int ord = 0; ord < 2; ord++) {
        bool d_ord = (ord == 1);
        LocalXag xrun = xag;
        int32_t po_lits[MAX_WIN_O];
        bool ok = true;
        for (int o = 0; o < wc->O; o++) {
            po_lits[o] = xag_from_mw_rec(&xrun, cur_po[o], wc->I, var_lits, var_arr, active_mask, d_ord, 6);
            if (po_lits[o] < 0) { ok = false; break; }
        }
        if (!ok) continue;

        LocalXag xopt;
        int32_t po_opt[MAX_WIN_O];
        xag_optimize_xor_cones(&xrun, po_lits, wc->O, wc->pi_arr, depth_mode || d_ord, &xopt, po_opt);

        LocalLutNet cand;
        if (map_xag_to_lut6(&xopt, po_opt, wc->O, wc->pi_arr, depth_mode || d_ord, &cand)) {
            if (verify_local_lutnet_exact(&cand, wc->pi_tt, wc->orig_po_tt)) {
                if (cand_beats(&cand, &best_cand, found, wc->M, wc->orig_edges, wc->orig_max_arr, depth_mode)) {
                    best_cand = cand;
                    found = true;
                }
            }
        }
    }
    if (found) *out = best_cand;
    return found;
}

/* Rule 2 (CAT_FO2_PEEL_XAG): Peel LUT-6 walls -> structural Davio/Shannon XAG + Paar CSE + K=6 DP */
static bool try_rule2_cat_fo2_peel_xag(const WinCtx *wc, bool depth_mode, LocalLutNet *out) {
    bool found = false;
    LocalLutNet best_cand;
    memset(&best_cand, 0, sizeof(best_cand));

    for (int variant = 0; variant < 2; variant++) {
        bool d_ord = (variant == 1);
        LocalXag xag;
        xag_init(&xag, wc->I);
        int32_t wire_lit[MAX_WIN_I + MAX_WIN_M];
        int32_t wire_arr[MAX_WIN_I + MAX_WIN_M];
        for (int i = 0; i < wc->I; i++) {
            wire_lit[i] = lit_pi(i);
            wire_arr[i] = wc->pi_arr[i];
        }
        bool ok = true;
        for (int g = 0; g < wc->M; g++) {
            int32_t fl[MAX_K], fa[MAX_K];
            int max_a = 0;
            for (int j = 0; j < wc->orig_k[g]; j++) {
                int w = wc->orig_fi[g][j];
                fl[j] = wire_lit[w];
                fa[j] = wire_arr[w];
                if (fa[j] > max_a) max_a = fa[j];
            }
            int32_t gl = xag_from_lut6_rec(&xag, wc->orig_tt[g], wc->orig_k[g], fl, fa, d_ord);
            if (gl < 0) { ok = false; break; }
            wire_lit[wc->I + g] = gl;
            wire_arr[wc->I + g] = max_a + 1;
        }
        if (!ok) continue;
        int32_t po_lits[MAX_WIN_O];
        for (int o = 0; o < wc->O; o++) po_lits[o] = wire_lit[wc->orig_po_wire[o]];

        /* Map both raw XAG and XOR-cone-optimized XAG */
        LocalXag xopt;
        int32_t po_opt[MAX_WIN_O];
        xag_optimize_xor_cones(&xag, po_lits, wc->O, wc->pi_arr, depth_mode || d_ord, &xopt, po_opt);

        for (int m_pass = 0; m_pass < 2; m_pass++) {
            const LocalXag *xm = (m_pass == 0) ? &xag : &xopt;
            const int32_t *pm = (m_pass == 0) ? po_lits : po_opt;
            LocalLutNet cand;
            if (map_xag_to_lut6(xm, pm, wc->O, wc->pi_arr, depth_mode || d_ord, &cand)) {
                if (verify_local_lutnet_exact(&cand, wc->pi_tt, wc->orig_po_tt)) {
                    if (cand_beats(&cand, &best_cand, found, wc->M, wc->orig_edges, wc->orig_max_arr, depth_mode)) {
                        best_cand = cand;
                        found = true;
                    }
                }
            }
        }
    }
    if (found) *out = best_cand;
    return found;
}

/* Rule 3 (CAT_JOINT_DIVISOR): Exact Ashenhurst-Curtis 2-LUT / 3-LUT & Shared-Bound-Set Catalyst */
static bool try_rule3_cat_joint_divisor(const WinCtx *wc, bool depth_mode, LocalLutNet *out) {
    if (wc->I > 10 || wc->M < 3) return false;
    bool found = false;
    LocalLutNet best_cand;
    memset(&best_cand, 0, sizeof(best_cand));

    /* Case A: Single-output exact Ashenhurst-Curtis 2-LUT (mu<=2) & 3-LUT (mu<=4) decomposition! */
    if (wc->O == 1 && wc->I >= 7 && wc->I <= 10) {
        int I = wc->I;
        /* Pick candidate bound sets B of size k_b in {I-4, I-3, I-2} (so |B|<=6 and |F|<=5) */
        int kb_min = (I - 5 > 3) ? (I - 5) : 3;
        int kb_max = (I - 1 < 6) ? (I - 1) : 6;

        /* Score variables by arrival time (early inputs go into bound set B!) */
        int order[MAX_WIN_I];
        for (int i = 0; i < I; i++) order[i] = i;
        for (int i = 0; i < I; i++) {
            for (int j = i + 1; j < I; j++) {
                if (wc->pi_arr[order[j]] < wc->pi_arr[order[i]]) {
                    int t = order[i]; order[i] = order[j]; order[j] = t;
                }
            }
        }

        int tries = 0;
        for (int kb = kb_max; kb >= kb_min && tries < 70; kb--) {
            int kf = I - kb;
            if (kf < 1 || kf > 5) continue;
            /* Enumerate subsets of size kb (deterministic cap) */
            int mask_lim = 1 << I;
            for (int bmask = 0; bmask < mask_lim && tries < 70; bmask++) {
                if (popcount_u32((uint32_t)bmask) != kb) continue;
                tries++;
                int bvars[6], fvars[5];
                int bi = 0, fi = 0;
                for (int idx = 0; idx < I; idx++) {
                    int v = order[idx];
                    if ((bmask >> idx) & 1) bvars[bi++] = v;
                    else fvars[fi++] = v;
                }
                int nb = 1 << kb;
                int nf = 1 << kf;
                uint32_t cols[64];
                uint32_t uniq[5];
                int n_uniq = 0;
                int col_cls[64];
                bool overflow = false;
                for (int bval = 0; bval < nb; bval++) {
                    int base_idx = 0;
                    for (int j = 0; j < kb; j++) if ((bval >> j) & 1) base_idx |= (1 << bvars[j]);
                    uint32_t col = 0;
                    for (int fval = 0; fval < nf; fval++) {
                        int full = base_idx;
                        for (int j = 0; j < kf; j++) if ((fval >> j) & 1) full |= (1 << fvars[j]);
                        if ((wc->orig_po_tt[0][full >> 6] >> (full & 63)) & 1ULL) col |= (1U << fval);
                    }
                    cols[bval] = col;
                    int cls = -1;
                    for (int u = 0; u < n_uniq; u++) {
                        if (uniq[u] == col) { cls = u; break; }
                    }
                    if (cls < 0) {
                        if (n_uniq >= 4) { overflow = true; break; }
                        cls = n_uniq++;
                        uniq[cls] = col;
                    }
                    col_cls[bval] = cls;
                }
                if (overflow) continue;
                if (n_uniq <= 2 && kf <= 5) {
                    /* Exact 2-LUT collapse: h(B) + g(h, F)! */
                    uint64_t h_tt = 0;
                    for (int bval = 0; bval < nb; bval++) if (col_cls[bval] & 1) h_tt |= (1ULL << bval);
                    uint64_t g_tt = 0;
                    for (int c = 0; c < n_uniq; c++) {
                        for (int fval = 0; fval < nf; fval++) {
                            if ((uniq[c] >> fval) & 1U) g_tt |= (1ULL << ((fval << 1) | c));
                        }
                    }
                    LocalLutNet cand;
                    memset(&cand, 0, sizeof(cand));
                    cand.n_pis = I; cand.n_pos = 1; cand.n_gates = 2;
                    cand.k[0] = kb;
                    for (int j = 0; j < kb; j++) cand.fi[0][j] = bvars[j];
                    cand.tt[0] = tt_replicate6(h_tt, kb);
                    cand.k[1] = kf + 1;
                    cand.fi[1][0] = I;
                    for (int j = 0; j < kf; j++) cand.fi[1][j + 1] = fvars[j];
                    cand.tt[1] = tt_replicate6(g_tt, kf + 1);
                    cand.po_wire[0] = I + 1;
                    local_lutnet_compact(&cand, wc->pi_arr);
                    if (verify_local_lutnet_exact(&cand, wc->pi_tt, wc->orig_po_tt)) {
                        if (cand_beats(&cand, &best_cand, found, wc->M, wc->orig_edges, wc->orig_max_arr, depth_mode)) {
                            best_cand = cand;
                            found = true;
                        }
                    }
                } else if (n_uniq <= 4 && kf <= 4 && wc->M >= 4) {
                    /* Exact 3-LUT collapse: h0(B), h1(B) + g(h0, h1, F)! */
                    uint64_t h0_tt = 0, h1_tt = 0;
                    for (int bval = 0; bval < nb; bval++) {
                        if (col_cls[bval] & 1) h0_tt |= (1ULL << bval);
                        if (col_cls[bval] & 2) h1_tt |= (1ULL << bval);
                    }
                    uint64_t g_tt = 0;
                    for (int c = 0; c < n_uniq; c++) {
                        for (int fval = 0; fval < nf; fval++) {
                            if ((uniq[c] >> fval) & 1U) g_tt |= (1ULL << ((fval << 2) | c));
                        }
                    }
                    LocalLutNet cand;
                    memset(&cand, 0, sizeof(cand));
                    cand.n_pis = I; cand.n_pos = 1; cand.n_gates = 3;
                    cand.k[0] = kb;
                    for (int j = 0; j < kb; j++) cand.fi[0][j] = bvars[j];
                    cand.tt[0] = tt_replicate6(h0_tt, kb);
                    cand.k[1] = kb;
                    for (int j = 0; j < kb; j++) cand.fi[1][j] = bvars[j];
                    cand.tt[1] = tt_replicate6(h1_tt, kb);
                    cand.k[2] = kf + 2;
                    cand.fi[2][0] = I;
                    cand.fi[2][1] = I + 1;
                    for (int j = 0; j < kf; j++) cand.fi[2][j + 2] = fvars[j];
                    cand.tt[2] = tt_replicate6(g_tt, kf + 2);
                    cand.po_wire[0] = I + 2;
                    local_lutnet_compact(&cand, wc->pi_arr);
                    if (verify_local_lutnet_exact(&cand, wc->pi_tt, wc->orig_po_tt)) {
                        if (cand_beats(&cand, &best_cand, found, wc->M, wc->orig_edges, wc->orig_max_arr, depth_mode)) {
                            best_cand = cand;
                            found = true;
                        }
                    }
                }
            }
        }
    }

    /* Case B: Multi-Output (O >= 2) Shared 1-LUT Algebraic Divisor Catalyst h(B)! */
    if (wc->O >= 2 && wc->I <= 10 && wc->M >= wc->O + 2) {
        int I = wc->I;
        int O = wc->O;
        int out_sm[MAX_WIN_O];
        for (int o = 0; o < O; o++) {
            out_sm[o] = mw_support_mask(wc->orig_po_tt[o], I);
        }
        /* Find candidate bound set B of size 3..6 from variables shared by >= 2 outputs */
        int v_cnt[MAX_WIN_I] = {0};
        for (int i = 0; i < I; i++) {
            for (int o = 0; o < O; o++) if ((out_sm[o] >> i) & 1) v_cnt[i]++;
        }
        int shared_vars[MAX_WIN_I], n_sv = 0;
        for (int i = 0; i < I; i++) if (v_cnt[i] >= 2) shared_vars[n_sv++] = i;
        if (n_sv >= 2) {
            int kb = (n_sv <= 6) ? n_sv : 6;
            /* Check if all outputs have <= 5 private variables outside B! */
            int bmask = 0;
            for (int j = 0; j < kb; j++) bmask |= (1 << shared_vars[j]);
            bool ok_priv = true;
            for (int o = 0; o < O; o++) {
                if (popcount_u32((uint32_t)(out_sm[o] & ~bmask)) > 5) { ok_priv = false; break; }
            }
            if (ok_priv) {
                /* Compute joint 2-class compatibility of B across ALL O outputs! */
                int nb = 1 << kb;
                int bvars[6];
                for (int j = 0; j < kb; j++) bvars[j] = shared_vars[j];
                /* Check if for every output o, columns indexed by B have <= 2 classes AND share the same partition! */
                int joint_cls[64];
                bool first_set = false;
                bool all_match = true;
                uint32_t out_uniq[MAX_WIN_O][2];
                int out_kf[MAX_WIN_O];
                int out_fvars[MAX_WIN_O][5];
                for (int o = 0; o < O; o++) {
                    int pm = out_sm[o] & ~bmask;
                    int kf = 0;
                    for (int v = 0; v < I; v++) if ((pm >> v) & 1) out_fvars[o][kf++] = v;
                    out_kf[o] = kf;
                    int nf = 1 << kf;
                    uint32_t uq[2];
                    int nu = 0;
                    int cls_o[64];
                    for (int bval = 0; bval < nb; bval++) {
                        int base_idx = 0;
                        for (int j = 0; j < kb; j++) if ((bval >> j) & 1) base_idx |= (1 << bvars[j]);
                        uint32_t col = 0;
                        for (int fval = 0; fval < nf; fval++) {
                            int full = base_idx;
                            for (int j = 0; j < kf; j++) if ((fval >> j) & 1) full |= (1 << out_fvars[o][j]);
                            if ((wc->orig_po_tt[o][full >> 6] >> (full & 63)) & 1ULL) col |= (1U << fval);
                        }
                        int cid = -1;
                        for (int u = 0; u < nu; u++) if (uq[u] == col) { cid = u; break; }
                        if (cid < 0) {
                            if (nu >= 2) { all_match = false; break; }
                            cid = nu++;
                            uq[cid] = col;
                        }
                        cls_o[bval] = cid;
                    }
                    if (!all_match) break;
                    if (nu == 1) {
                        out_uniq[o][0] = uq[0];
                        out_uniq[o][1] = uq[0];
                        continue;
                    }
                    if (!first_set) {
                        memcpy(joint_cls, cls_o, sizeof(joint_cls));
                        out_uniq[o][0] = uq[0];
                        out_uniq[o][1] = uq[1];
                        first_set = true;
                    } else {
                        /* Check if cls_o matches joint_cls (or its complement) */
                        bool same = true, comp = true;
                        for (int bval = 0; bval < nb; bval++) {
                            if (cls_o[bval] != joint_cls[bval]) same = false;
                            if (cls_o[bval] != (joint_cls[bval] ^ 1)) comp = false;
                        }
                        if (same) {
                            out_uniq[o][0] = uq[0];
                            out_uniq[o][1] = uq[1];
                        } else if (comp) {
                            out_uniq[o][0] = uq[1];
                            out_uniq[o][1] = uq[0];
                        } else {
                            all_match = false;
                            break;
                        }
                    }
                }
                if (all_match && first_set) {
                    /* Synthesize 1 shared catalyst h(B) + O consumer LUTs = (O + 1) LUTs! */
                    uint64_t h_tt = 0;
                    for (int bval = 0; bval < nb; bval++) if (joint_cls[bval]) h_tt |= (1ULL << bval);
                    LocalLutNet cand;
                    memset(&cand, 0, sizeof(cand));
                    cand.n_pis = I; cand.n_pos = O; cand.n_gates = O + 1;
                    cand.k[0] = kb;
                    for (int j = 0; j < kb; j++) cand.fi[0][j] = bvars[j];
                    cand.tt[0] = tt_replicate6(h_tt, kb);
                    for (int o = 0; o < O; o++) {
                        int kf = out_kf[o];
                        int nf = 1 << kf;
                        uint64_t g_tt = 0;
                        for (int c = 0; c < 2; c++) {
                            for (int fval = 0; fval < nf; fval++) {
                                if ((out_uniq[o][c] >> fval) & 1U) g_tt |= (1ULL << ((fval << 1) | c));
                            }
                        }
                        cand.k[1 + o] = kf + 1;
                        cand.fi[1 + o][0] = I;
                        for (int j = 0; j < kf; j++) cand.fi[1 + o][j + 1] = out_fvars[o][j];
                        cand.tt[1 + o] = tt_replicate6(g_tt, kf + 1);
                        cand.po_wire[o] = I + 1 + o;
                    }
                    local_lutnet_compact(&cand, wc->pi_arr);
                    if (verify_local_lutnet_exact(&cand, wc->pi_tt, wc->orig_po_tt)) {
                        if (cand_beats(&cand, &best_cand, found, wc->M, wc->orig_edges, wc->orig_max_arr, depth_mode)) {
                            best_cand = cand;
                            found = true;
                        }
                    }
                }
            }
        }
    }

    if (found) *out = best_cand;
    return found;
}

/* Rule 4 (CAT_NEUTRAL_EVAC): Exact Shannon/Davio Cofactor Split & Arrival Breaker */
static bool try_rule4_cat_neutral_evac(const WinCtx *wc, bool depth_mode, LocalLutNet *out) {
    if (wc->O != 1 || wc->I > 10 || wc->M < 3) return false;
    int I = wc->I;
    int nw = tt_nwords(I);
    bool found = false;
    LocalLutNet best_cand;
    memset(&best_cand, 0, sizeof(best_cand));
    uint64_t f0[MAX_WORDS], f1[MAX_WORDS], fd[MAX_WORDS];

    for (int v = 0; v < I; v++) {
        mw_cofactor(wc->orig_po_tt[0], I, v, 0, f0);
        mw_cofactor(wc->orig_po_tt[0], I, v, 1, f1);
        for (int w = 0; w < nw; w++) fd[w] = f0[w] ^ f1[w];

        int m0 = mw_support_mask(f0, I);
        int m1 = mw_support_mask(f1, I);
        int md = mw_support_mask(fd, I);
        int s0 = popcount_u32((uint32_t)m0);
        int s1 = popcount_u32((uint32_t)m1);
        int sd = popcount_u32((uint32_t)md);

        /* Mode 0: Shannon (~v & f0) | (v & f1), Mode 1: Davio-P f0 ^ (v & fd), Mode 2: Davio-N f1 ^ (~v & fd) */
        for (int mode = 0; mode < 3; mode++) {
            const uint64_t *fa = (mode == 2) ? f1 : f0;
            const uint64_t *fb = (mode == 0) ? f1 : fd;
            int ma = (mode == 2) ? m1 : m0;
            int mb = (mode == 0) ? m1 : md;
            int sa = (mode == 2) ? s1 : s0;
            int sb = (mode == 0) ? s1 : sd;
            if (sa > 6 || sb > 6) continue;

            LocalLutNet cand;
            memset(&cand, 0, sizeof(cand));
            cand.n_pis = I; cand.n_pos = 1;
            int ng = 0;

            int32_t w_a, w_b;
            int32_t fi_a[MAX_K], fi_b[MAX_K];
            int ka = 0, kb = 0;
            uint64_t tta = mw_extract_lut6(fa, I, ma, fi_a, &ka);
            uint64_t ttb = mw_extract_lut6(fb, I, mb, fi_b, &kb);

            if (ka == 1 && (tta & 3ULL) == 2ULL) {
                w_a = fi_a[0];
            } else {
                cand.k[ng] = ka;
                memcpy(cand.fi[ng], fi_a, (size_t)ka * sizeof(int32_t));
                cand.tt[ng] = tta;
                w_a = I + ng++;
            }
            if (kb == 1 && (ttb & 3ULL) == 2ULL) {
                w_b = fi_b[0];
            } else {
                cand.k[ng] = kb;
                memcpy(cand.fi[ng], fi_b, (size_t)kb * sizeof(int32_t));
                cand.tt[ng] = ttb;
                w_b = I + ng++;
            }
            /* Combine root LUT (v, w_a, w_b) */
            cand.k[ng] = 3;
            cand.fi[ng][0] = v;
            cand.fi[ng][1] = w_a;
            cand.fi[ng][2] = w_b;
            uint64_t mv = VAR_MASK[0], mwa = VAR_MASK[1], mwb = VAR_MASK[2];
            if (mode == 0) cand.tt[ng] = (~mv & mwa) | (mv & mwb);
            else if (mode == 1) cand.tt[ng] = mwa ^ (mv & mwb);
            else cand.tt[ng] = mwa ^ (~mv & mwb);
            cand.po_wire[0] = I + ng++;
            cand.n_gates = ng;

            local_lutnet_compact(&cand, wc->pi_arr);
            if (verify_local_lutnet_exact(&cand, wc->pi_tt, wc->orig_po_tt)) {
                if (cand_beats(&cand, &best_cand, found, wc->M, wc->orig_edges, wc->orig_max_arr, depth_mode)) {
                    best_cand = cand;
                    found = true;
                }
            }
        }
    }
    if (found) *out = best_cand;
    return found;
}

/* ============================================================================
 * 7. Convex Window Extraction & In-Place Safe Chip Splicing
 * ============================================================================ */

static bool extract_convex_window(const ChipNet *c, const ChipTopo *topo,
                                  int orig_n_gates, int orig_n_nets, const uint8_t *net_locked,
                                  int32_t seed_gid, int max_m, int max_i, int max_o,
                                  bool allow_siblings, WinCtx *wc) {
    if (seed_gid < 0 || seed_gid >= orig_n_gates || !c->gates[seed_gid].alive) return false;
    if (c->gates[seed_gid].out_net >= orig_n_nets || net_locked[c->gates[seed_gid].out_net]) return false;
    int32_t W[MAX_WIN_M];
    int wn = 0;
    W[wn++] = seed_gid;

    /* Optional Phase 0: Pull 1-2 strongly-shared-input siblings (1-hop OR 2-hop fanin overlap)
     * to form coupled O=2..3 reconvergent knots! */
    if (allow_siblings && max_o >= 2) {
        const ChipGate *sg = &c->gates[seed_gid];
        /* Collect 1-hop and 2-hop boundary nets of seed_gid */
        int32_t seed_nets[64];
        int n_sn = 0;
        for (int j = 0; j < sg->k && n_sn < 64; j++) {
            int32_t u = sg->fi[j];
            if (u >= orig_n_nets || net_locked[u]) continue;
            bool s0 = false;
            for (int q = 0; q < n_sn; q++) if (seed_nets[q] == u) { s0 = true; break; }
            if (!s0 && n_sn < 64) seed_nets[n_sn++] = u;
            int32_t du = c->net_driver[u];
            if (du >= 0 && du < orig_n_gates && c->gates[du].alive) {
                for (int p = 0; p < c->gates[du].k && n_sn < 64; p++) {
                    int32_t u2 = c->gates[du].fi[p];
                    if (u2 >= orig_n_nets || net_locked[u2]) continue;
                    bool seen = false;
                    for (int q = 0; q < n_sn; q++) if (seed_nets[q] == u2) { seen = true; break; }
                    if (!seen && n_sn < 64) seed_nets[n_sn++] = u2;
                }
            }
        }
        int32_t cand_sib[48];
        int cand_ov[48];
        int n_cs = 0;
        for (int j = 0; j < n_sn; j++) {
            int32_t u = seed_nets[j];
            if (topo->net_fanout[u] > 48) continue;
            for (int e = topo->fo_head[u]; e != -1; e = topo->fo_next[e]) {
                int32_t v = topo->fo_to[e];
                if (v == seed_gid || v >= orig_n_gates || !c->gates[v].alive || c->gates[v].k < 2) continue;
                /* Climb 1 hop if v has single consumer (e.g. sibling cone output!) */
                int32_t target = v;
                if (topo->net_fanout[c->gates[v].out_net] == 1 && topo->po_ref_cnt[c->gates[v].out_net] == 0) {
                    int e2 = topo->fo_head[c->gates[v].out_net];
                    if (e2 != -1 && topo->fo_to[e2] != seed_gid && topo->fo_to[e2] < orig_n_gates &&
                        c->gates[topo->fo_to[e2]].alive) {
                        target = topo->fo_to[e2];
                    }
                }
                if (target == seed_gid || target >= orig_n_gates) continue;
                if (c->gates[target].out_net >= orig_n_nets || net_locked[c->gates[target].out_net]) continue;
                bool related = false;
                for (int p = 0; p < c->gates[target].k; p++) if (c->gates[target].fi[p] == sg->out_net) related = true;
                for (int p = 0; p < sg->k; p++) if (sg->fi[p] == c->gates[target].out_net) related = true;
                if (related) continue;
                int idx = -1;
                for (int q = 0; q < n_cs; q++) if (cand_sib[q] == target) { idx = q; break; }
                if (idx >= 0) cand_ov[idx]++;
                else if (n_cs < 48) { cand_sib[n_cs] = target; cand_ov[n_cs] = 1; n_cs++; }
            }
        }
        /* Add up to 2 distinct siblings sharing >= 2 inputs/2-hop inputs with seed */
        for (int add = 0; add < 2 && wn < max_m; add++) {
            int best_idx = -1, best_ov = 1;
            for (int q = 0; q < n_cs; q++) {
                if (cand_ov[q] > best_ov) { best_ov = cand_ov[q]; best_idx = q; }
            }
            if (best_idx < 0) break;
            int32_t sib_g = cand_sib[best_idx];
            cand_ov[best_idx] = -1;
            bool dup = false;
            for (int q = 0; q < wn; q++) if (W[q] == sib_g) { dup = true; break; }
            if (!dup) W[wn++] = sib_g;
        }
    }

    /* Helper lambda-style checks using small fixed arrays */
    for (int step = 0; step < max_m - 1; step++) {
        /* Collect candidate fanin gates (and sibling gates sharing >= 2 inputs in W) */
        int32_t best_cand = -1;
        int best_sc = -10000;

        /* Current W net membership */
        for (int wi = 0; wi < wn; wi++) {
            const ChipGate *cg = &c->gates[W[wi]];
            for (int j = 0; j < cg->k; j++) {
                int32_t fnet = cg->fi[j];
                if (fnet >= orig_n_nets || net_locked[fnet]) continue;
                int32_t u = c->net_driver[fnet];
                if (u < 0 || u >= orig_n_gates || !c->gates[u].alive) continue;
                if (c->gates[u].out_net >= orig_n_nets || net_locked[c->gates[u].out_net]) continue;
                bool in_w = false;
                for (int t = 0; t < wn; t++) if (W[t] == u) { in_w = true; break; }
                if (in_w) continue;

                /* Quick convexity check: every consumer of u outside W must NOT feed into W!
                 * Sufficient exact condition: if u's fanout == count inside W, ALWAYS convex!
                 * Or if topo_pos[u] < min_topo(W), ALWAYS convex!
                 * General check: check if any path from u leaves W and returns to W (via 2-hop / topo check). */
                int cnt_in_w = 0;
                for (int t = 0; t < wn; t++) {
                    const ChipGate *tg = &c->gates[W[t]];
                    for (int p = 0; p < tg->k; p++) if (tg->fi[p] == c->gates[u].out_net) cnt_in_w++;
                }
                bool is_fo_closed = (cnt_in_w == topo->net_fanout[c->gates[u].out_net] && topo->po_ref_cnt[c->gates[u].out_net] == 0);
                int min_t = topo->gate_topo_pos[W[0]];
                for (int t = 1; t < wn; t++) {
                    if (topo->gate_topo_pos[W[t]] < min_t) min_t = topo->gate_topo_pos[W[t]];
                }
                if (!is_fo_closed && topo->gate_topo_pos[u] >= min_t) continue;

                /* Compute resulting I and O if u is added */
                int32_t pis[MAX_WIN_I + 8];
                int npi = 0;
                int npo = 0;
                int32_t Wtmp[MAX_WIN_M];
                for (int t = 0; t < wn; t++) Wtmp[t] = W[t];
                Wtmp[wn] = u;
                int wtn = wn + 1;

                bool overflow_i = false;
                for (int t = 0; t < wtn && !overflow_i; t++) {
                    const ChipGate *tg = &c->gates[Wtmp[t]];
                    for (int p = 0; p < tg->k; p++) {
                        int32_t net = tg->fi[p];
                        int32_t drv = c->net_driver[net];
                        bool drv_in = false;
                        if (drv >= 0) {
                            for (int q = 0; q < wtn; q++) if (Wtmp[q] == drv) { drv_in = true; break; }
                        }
                        if (!drv_in) {
                            bool seen = false;
                            for (int q = 0; q < npi; q++) if (pis[q] == net) { seen = true; break; }
                            if (!seen) {
                                if (npi >= max_i) { overflow_i = true; break; }
                                pis[npi++] = net;
                            }
                        }
                    }
                    /* Check if tg->out_net is an external PO of Wtmp */
                    int in_use = 0;
                    for (int q = 0; q < wtn; q++) {
                        const ChipGate *qg = &c->gates[Wtmp[q]];
                        for (int p = 0; p < qg->k; p++) if (qg->fi[p] == tg->out_net) in_use++;
                    }
                    if (in_use < topo->net_fanout[tg->out_net] || topo->po_ref_cnt[tg->out_net] > 0) npo++;
                }
                if (overflow_i || npo > max_o) continue;

                /* Score candidate: strongly prefer reconvergent / fo-closed / small I growth */
                int sc = (is_fo_closed ? 40 : 15) + cnt_in_w * 18 - npi * 4 - npo * 8;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_cand = u;
                }
            }
        }
        if (best_cand < 0) break;
        W[wn++] = best_cand;
    }

    if (wn < 3) return false;

    /* Sort W by topological order */
    for (int i = 0; i < wn; i++) {
        for (int j = i + 1; j < wn; j++) {
            if (topo->gate_topo_pos[W[j]] < topo->gate_topo_pos[W[i]]) {
                int32_t t = W[i]; W[i] = W[j]; W[j] = t;
            }
        }
    }

    /* Final MANDATORY exact arrival-bounded forward-BFS convexity check (works for ANY chip size!)
     * A set W is convex iff no path leaves W and returns to W. Since net_arr strictly increases
     * along every directed edge (k>=1 non-buffer), any node x with net_arr[x] >= max_arr(W) can
     * NEVER reach back into W. Conservatively reject if external BFS visits > 256 nodes. */
    {
        int max_a = 0;
        for (int i = 0; i < wn; i++) {
            int a = topo->net_arr[c->gates[W[i]].out_net];
            if (a > max_a) max_a = a;
        }
        int32_t bfs_q[260];
        int qh = 0, qt = 0;
        /* Seed BFS with external direct consumers of W */
        for (int i = 0; i < wn; i++) {
            int32_t onet = c->gates[W[i]].out_net;
            for (int e = topo->fo_head[onet]; e != -1; e = topo->fo_next[e]) {
                int32_t v = topo->fo_to[e];
                if (v < 0 || v >= orig_n_gates || !c->gates[v].alive) continue;
                bool in_w = false;
                for (int q = 0; q < wn; q++) if (W[q] == v) { in_w = true; break; }
                if (in_w) continue;
                if (topo->net_arr[c->gates[v].out_net] > max_a) continue;
                bool seen = false;
                for (int q = 0; q < qt; q++) if (bfs_q[q] == v) { seen = true; break; }
                if (!seen) {
                    if (qt >= 256) return false; /* conservative reject */
                    bfs_q[qt++] = v;
                }
            }
        }
        while (qh < qt) {
            int32_t u = bfs_q[qh++];
            int32_t onet = c->gates[u].out_net;
            for (int e = topo->fo_head[onet]; e != -1; e = topo->fo_next[e]) {
                int32_t v = topo->fo_to[e];
                if (v < 0 || v >= orig_n_gates || !c->gates[v].alive) continue;
                for (int q = 0; q < wn; q++) if (W[q] == v) return false; /* escaped W and returned! */
                if (topo->net_arr[c->gates[v].out_net] > max_a) continue;
                bool seen = false;
                for (int q = 0; q < qt; q++) if (bfs_q[q] == v) { seen = true; break; }
                if (!seen) {
                    if (qt >= 256) return false; /* conservative reject */
                    bfs_q[qt++] = v;
                }
            }
        }
    }

    /* Ensure NO gate or boundary net in W is locked from an earlier commit in this pass */
    for (int i = 0; i < wn; i++) {
        const ChipGate *cg = &c->gates[W[i]];
        if (cg->out_net >= orig_n_nets || net_locked[cg->out_net]) return false;
        for (int j = 0; j < cg->k; j++) {
            if (cg->fi[j] >= orig_n_nets || net_locked[cg->fi[j]]) return false;
        }
    }

    /* Populate WinCtx */
    memset(wc, 0, sizeof(*wc));
    wc->M = wn;
    for (int i = 0; i < wn; i++) wc->gate_ids[i] = W[i];

    int npi = 0, npo = 0, edges = 0;
    for (int i = 0; i < wn; i++) {
        const ChipGate *cg = &c->gates[W[i]];
        edges += cg->k;
        wc->orig_k[i] = cg->k;
        wc->orig_tt[i] = cg->tt;
        for (int j = 0; j < cg->k; j++) {
            int32_t net = cg->fi[j];
            int32_t drv = c->net_driver[net];
            int idx_in_w = -1;
            if (drv >= 0) {
                for (int q = 0; q < wn; q++) if (W[q] == drv) { idx_in_w = q; break; }
            }
            if (idx_in_w >= 0) {
                wc->orig_fi[i][j] = -1 - idx_in_w; /* placeholder, remapped after I known */
            } else {
                int pi_i = -1;
                for (int q = 0; q < npi; q++) if (wc->pi_nets[q] == net) { pi_i = q; break; }
                if (pi_i < 0) {
                    if (npi >= max_i) return false;
                    pi_i = npi++;
                    wc->pi_nets[pi_i] = net;
                    wc->pi_arr[pi_i] = topo->net_arr[net];
                }
                wc->orig_fi[i][j] = pi_i;
            }
        }
        int in_use = 0;
        for (int q = 0; q < wn; q++) {
            const ChipGate *qg = &c->gates[W[q]];
            for (int p = 0; p < qg->k; p++) if (qg->fi[p] == cg->out_net) in_use++;
        }
        if (in_use < topo->net_fanout[cg->out_net] || topo->po_ref_cnt[cg->out_net] > 0) {
            if (npo >= max_o) return false;
            wc->po_nets[npo] = cg->out_net;
            wc->orig_po_wire[npo] = i; /* remapped after I known */
            npo++;
        }
    }
    if (npi == 0 || npo == 0) return false;
    wc->I = npi;
    wc->O = npo;
    wc->orig_edges = edges;

    int32_t loc_arr[MAX_WIN_I + MAX_WIN_M];
    for (int i = 0; i < npi; i++) loc_arr[i] = wc->pi_arr[i];
    for (int i = 0; i < wn; i++) {
        int a = 0;
        for (int j = 0; j < wc->orig_k[i]; j++) {
            if (wc->orig_fi[i][j] < 0) wc->orig_fi[i][j] = npi + (-1 - wc->orig_fi[i][j]);
            if (loc_arr[wc->orig_fi[i][j]] > a) a = loc_arr[wc->orig_fi[i][j]];
        }
        loc_arr[npi + i] = a + ((wc->orig_k[i] >= 1) ? 1 : 0);
    }
    int ma = 0;
    for (int o = 0; o < npo; o++) {
        wc->orig_po_wire[o] += npi;
        if (loc_arr[wc->orig_po_wire[o]] > ma) ma = loc_arr[wc->orig_po_wire[o]];
    }
    wc->orig_max_arr = ma;

    /* Compute exact 2^I truth tables for all window POs! */
    init_pi_tt(wc->I, wc->pi_tt);
    int nw = tt_nwords(wc->I);
    static uint64_t g_tt[MAX_WIN_I + MAX_WIN_M][MAX_WORDS];
    for (int i = 0; i < wc->I; i++) memcpy(g_tt[i], wc->pi_tt[i], (size_t)nw * sizeof(uint64_t));
    for (int g = 0; g < wc->M; g++) {
        int k = wc->orig_k[g];
        uint64_t in_w[MAX_K];
        for (int w = 0; w < nw; w++) {
            for (int j = 0; j < k; j++) in_w[j] = g_tt[wc->orig_fi[g][j]][w];
            g_tt[wc->I + g][w] = eval_lut6_word(k, wc->orig_tt[g], in_w);
        }
    }
    for (int o = 0; o < wc->O; o++) {
        memcpy(wc->orig_po_tt[o], g_tt[wc->orig_po_wire[o]], (size_t)nw * sizeof(uint64_t));
    }
    return true;
}

static void commit_window_replacement(ChipNet *c, const WinCtx *wc, const LocalLutNet *cand) {
    /* Kill old window gates */
    for (int i = 0; i < wc->M; i++) {
        int32_t gid = wc->gate_ids[i];
        c->gates[gid].alive = false;
        c->net_driver[c->gates[gid].out_net] = -2;
    }

    /* Map local wires (0..I-1 = wc->pi_nets, I+g = new nets or reused wc->po_nets) */
    int32_t wire_to_net[MAX_WIN_I + MAX_WIN_M * 3];
    for (int i = 0; i < wc->I; i++) wire_to_net[i] = wc->pi_nets[i];

    /* Determine which candidate gates directly drive which wc->po_nets */
    int32_t po_claimed_by[MAX_WIN_O];
    for (int o = 0; o < wc->O; o++) po_claimed_by[o] = -1;

    for (int g = 0; g < cand->n_gates; g++) {
        int32_t out_n = -1;
        for (int o = 0; o < wc->O; o++) {
            if (cand->po_wire[o] == wc->I + g && po_claimed_by[o] < 0) {
                out_n = wc->po_nets[o];
                po_claimed_by[o] = g;
                break;
            }
        }
        if (out_n < 0) out_n = chip_new_tmp_net(c);
        wire_to_net[wc->I + g] = out_n;
    }

    for (int g = 0; g < cand->n_gates; g++) {
        int32_t nfi[MAX_K] = {0};
        for (int j = 0; j < cand->k[g]; j++) nfi[j] = wire_to_net[cand->fi[g][j]];
        chip_add_gate(c, cand->k[g], nfi, cand->tt[g], wire_to_net[wc->I + g]);
    }

    /* For any wc->po_net driven directly by a PI or shared gate wire, emit a 1-in buffer gate
     * (global cleanup will immediately absorb it safely!) */
    for (int o = 0; o < wc->O; o++) {
        if (po_claimed_by[o] >= 0) continue;
        int32_t src_n = wire_to_net[cand->po_wire[o]];
        int32_t dst_n = wc->po_nets[o];
        if (src_n != dst_n) {
            int32_t bfi[MAX_K] = {src_n, 0, 0, 0, 0, 0};
            chip_add_gate(c, 1, bfi, VAR_MASK[0], dst_n);
        }
    }
}

/* ============================================================================
 * 8. Whole-Chip Move 37 Driver & Bit-Parallel Self-Verification
 * ============================================================================ */

typedef struct {
    int orig_luts, orig_edges, orig_lev;
    int final_luts, final_edges, final_lev;
    int windows_scanned;
    int rule1_wins;
    int rule2_wins;
    int rule3_wins;
    int rule4_wins;
    int cleanup_saved;
    int passes_run;
    bool sim_equiv_pass;
    double wall_ms;
} Move37Stats;

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static bool chip_sim_eval(ChipNet *c, int n_words, uint64_t seed, uint64_t *po_out) {
    ChipTopo topo;
    if (!chip_build_topo(c, &topo)) {
        topo_free(&topo);
        return false;
    }
    uint64_t *vals = (uint64_t *)xcalloc((size_t)c->n_nets * (size_t)n_words, sizeof(uint64_t));
    uint64_t rng = seed;
    for (int i = 0; i < c->n_pis; i++) {
        int32_t pn = c->pi_nets[i];
        for (int w = 0; w < n_words; w++) vals[(size_t)pn * (size_t)n_words + (size_t)w] = xorshift64(&rng);
    }
    for (int ti = 0; ti < topo.n_topo; ti++) {
        const ChipGate *g = &c->gates[topo.topo_gates[ti]];
        uint64_t *dst = &vals[(size_t)g->out_net * (size_t)n_words];
        uint64_t in_w[MAX_K];
        for (int w = 0; w < n_words; w++) {
            for (int j = 0; j < g->k; j++) in_w[j] = vals[(size_t)g->fi[j] * (size_t)n_words + (size_t)w];
            dst[w] = eval_lut6_word(g->k, g->tt, in_w);
        }
    }
    for (int o = 0; o < c->n_pos; o++) {
        memcpy(&po_out[(size_t)o * (size_t)n_words],
               &vals[(size_t)c->po_nets[o] * (size_t)n_words],
               (size_t)n_words * sizeof(uint64_t));
    }
    free(vals);
    topo_free(&topo);
    return true;
}

static void run_move37_on_chip(ChipNet *c, bool depth_mode, int max_passes, int max_win_m, Move37Stats *st) {
    double t0 = now_ms();
    memset(st, 0, sizeof(*st));

    ChipTopo topo0;
    chip_build_topo(c, &topo0);
    st->orig_luts = topo0.live_luts;
    st->orig_edges = topo0.live_edges;
    st->orig_lev = topo0.max_lev;
    topo_free(&topo0);

    /* Capture baseline 4096-pattern simulation signature (64 words) */
    const int SIM_W = 64;
    uint64_t *ref_sig = (uint64_t *)xcalloc((size_t)(c->n_pos + 1) * (size_t)SIM_W, sizeof(uint64_t));
    chip_sim_eval(c, SIM_W, 0x9E3779B97F4A7C15ULL, ref_sig);

    for (int pass = 0; pass < max_passes; pass++) {
        st->passes_run = pass + 1;
        int cs = chip_global_cleanup(c);
        st->cleanup_saved += cs;

        ChipTopo topo;
        if (!chip_build_topo(c, &topo)) {
            topo_free(&topo);
            break;
        }

        /* Rank candidate seed gates */
        int n_cand = topo.n_topo;
        int32_t *seeds = (int32_t *)xmalloc((size_t)(n_cand + 1) * sizeof(int32_t));
        int *score = (int *)xmalloc((size_t)(n_cand + 1) * sizeof(int));
        int ns = 0;
        for (int ti = topo.n_topo - 1; ti >= 0; ti--) {
            int32_t gid = topo.topo_gates[ti];
            const ChipGate *g = &c->gates[gid];
            if (!g->alive || g->k < 2) continue;
            int slack = topo.max_lev - (topo.net_arr[g->out_net] + topo.net_down[g->out_net]);
            if (depth_mode && slack > 1) continue;
            /* Prioritize fo>=2 knots, high-k LUTs, and critical-path gates */
            int fo_fi = 0;
            for (int j = 0; j < g->k; j++) {
                if (topo.net_fanout[g->fi[j]] >= 2) fo_fi++;
            }
            int sc = g->k * 5 + fo_fi * 12 + (depth_mode ? (2 - slack) * 40 : 0);
            seeds[ns] = gid;
            score[ns] = sc;
            ns++;
        }

        /* Partial sort: top K seeds per pass for blazing millisecond speed */
        int max_seeds = depth_mode ? 550 : (topo.live_luts > 4000 ? 900 : (topo.live_luts > 1000 ? 750 : ns));
        if (max_seeds > ns) max_seeds = ns;
        for (int i = 0; i < max_seeds; i++) {
            int best_j = i;
            for (int j = i + 1; j < ns; j++) {
                if (score[j] > score[best_j]) best_j = j;
            }
            if (best_j != i) {
                int32_t tg = seeds[i]; seeds[i] = seeds[best_j]; seeds[best_j] = tg;
                int ts = score[i]; score[i] = score[best_j]; score[best_j] = ts;
            }
        }

        int orig_n_gates = c->n_gates;
        int orig_n_nets = c->n_nets;
        uint8_t *touched = (uint8_t *)xcalloc((size_t)(orig_n_gates + 1), 1);
        uint8_t *net_locked = (uint8_t *)xcalloc((size_t)(orig_n_nets + 1), 1);
        int pass_wins = 0;

        for (int si = 0; si < max_seeds; si++) {
            int32_t sg = seeds[si];
            if (sg >= orig_n_gates || !c->gates[sg].alive || touched[sg]) continue;

            for (int wmode = 0; wmode < 2; wmode++) {
                if (!c->gates[sg].alive || touched[sg]) break;
                bool sib_mode = (wmode == 1);
                if (depth_mode && sib_mode) continue;
                WinCtx wc;
                if (!extract_convex_window(c, &topo, orig_n_gates, orig_n_nets, net_locked,
                                           sg, max_win_m, MAX_WIN_I, MAX_WIN_O, sib_mode, &wc)) continue;
                bool clash = false;
                for (int i = 0; i < wc.M; i++) if (touched[wc.gate_ids[i]]) { clash = true; break; }
                if (clash) continue;

                st->windows_scanned++;
                LocalLutNet best_c;
                memset(&best_c, 0, sizeof(best_c));
                bool has_win = false;
                int win_rule = 0;

                LocalLutNet cand;
                if (try_rule1_cat_linear_xor(&wc, depth_mode, &cand)) {
                    if (cand_beats(&cand, &best_c, has_win, wc.M, wc.orig_edges, wc.orig_max_arr, depth_mode)) {
                        best_c = cand; has_win = true; win_rule = 1;
                    }
                }
                if (try_rule2_cat_fo2_peel_xag(&wc, depth_mode, &cand)) {
                    if (cand_beats(&cand, &best_c, has_win, wc.M, wc.orig_edges, wc.orig_max_arr, depth_mode)) {
                        best_c = cand; has_win = true; win_rule = 2;
                    }
                }
                if (try_rule3_cat_joint_divisor(&wc, depth_mode, &cand)) {
                    if (cand_beats(&cand, &best_c, has_win, wc.M, wc.orig_edges, wc.orig_max_arr, depth_mode)) {
                        best_c = cand; has_win = true; win_rule = 3;
                    }
                }
                if (try_rule4_cat_neutral_evac(&wc, depth_mode, &cand)) {
                    if (cand_beats(&cand, &best_c, has_win, wc.M, wc.orig_edges, wc.orig_max_arr, depth_mode)) {
                        best_c = cand; has_win = true; win_rule = 4;
                    }
                }

                if (has_win) {
                    for (int i = 0; i < wc.M; i++) {
                        touched[wc.gate_ids[i]] = 1;
                        int32_t on = c->gates[wc.gate_ids[i]].out_net;
                        if (on < orig_n_nets) net_locked[on] = 1;
                    }
                    for (int i = 0; i < wc.I; i++) if (wc.pi_nets[i] < orig_n_nets) net_locked[wc.pi_nets[i]] = 1;
                    for (int o = 0; o < wc.O; o++) if (wc.po_nets[o] < orig_n_nets) net_locked[wc.po_nets[o]] = 1;
                    commit_window_replacement(c, &wc, &best_c);
                    pass_wins++;
                    if (win_rule == 1) st->rule1_wins++;
                    else if (win_rule == 2) st->rule2_wins++;
                    else if (win_rule == 3) st->rule3_wins++;
                    else if (win_rule == 4) st->rule4_wins++;
                    break;
                }
            }
        }

        free(seeds);
        free(score);
        free(touched);
        free(net_locked);
        topo_free(&topo);

        if (pass_wins == 0 && cs == 0) break;
    }

    st->cleanup_saved += chip_global_cleanup(c);
    ChipTopo topoF;
    chip_build_topo(c, &topoF);
    st->final_luts = topoF.live_luts;
    st->final_edges = topoF.live_edges;
    st->final_lev = topoF.max_lev;
    topo_free(&topoF);

    /* Whole-chip 4096-pattern simulation equivalence check */
    uint64_t *new_sig = (uint64_t *)xcalloc((size_t)(c->n_pos + 1) * (size_t)SIM_W, sizeof(uint64_t));
    bool sim_ok = chip_sim_eval(c, SIM_W, 0x9E3779B97F4A7C15ULL, new_sig);
    if (sim_ok) {
        if (memcmp(ref_sig, new_sig, (size_t)c->n_pos * (size_t)SIM_W * sizeof(uint64_t)) != 0) sim_ok = false;
    }
    st->sim_equiv_pass = sim_ok;
    st->wall_ms = now_ms() - t0;

    free(ref_sig);
    free(new_sig);
}

/* ============================================================================
 * 9. Built-In --self-test (Verifies All 4 Catalyst Rules + 2^I Soundness)
 * ============================================================================ */

static bool run_self_test(void) {
    printf("[Move 37 --self-test] Running 5 synthetic post-M35 verification tests...\n");

    /* Test 1: Reconvergent XOR parity cancellation across fo=2 knot (Rule 1 / Rule 2)
     * x0..x6 (7 inputs):
     *   g0 = x0 ^ x1 ^ x2 ^ x3 ^ x4  (5-LUT)
     *   g1 = x2 ^ x3 ^ x5            (3-LUT)
     *   g2 = x4 ^ x5 ^ x6            (3-LUT)
     *   g3 = g0 ^ g1 ^ g2  == x0 ^ x1 ^ x6 (collapses 4 LUTs -> 1 LUT!) */
    {
        ChipNet c;
        chip_init(&c, "test1_reconv_xor");
        c.n_pis = 7; c.pi_nets = (int32_t *)xmalloc(7 * sizeof(int32_t));
        for (int i = 0; i < 7; i++) {
            char b[8]; snprintf(b, sizeof(b), "x%d", i);
            c.pi_nets[i] = chip_intern_net(&c, b);
            c.net_driver[c.pi_nets[i]] = -1;
        }
        int32_t n0 = chip_intern_net(&c, "g0"), n1 = chip_intern_net(&c, "g1");
        int32_t n2 = chip_intern_net(&c, "g2"), n3 = chip_intern_net(&c, "y0");
        int32_t f0[MAX_K] = {0,1,2,3,4,0};
        uint64_t t0 = VAR_MASK[0]^VAR_MASK[1]^VAR_MASK[2]^VAR_MASK[3]^VAR_MASK[4];
        chip_add_gate(&c, 5, f0, t0, n0);
        int32_t f1[MAX_K] = {2,3,5,0,0,0};
        chip_add_gate(&c, 3, f1, VAR_MASK[0]^VAR_MASK[1]^VAR_MASK[2], n1);
        int32_t f2[MAX_K] = {4,5,6,0,0,0};
        chip_add_gate(&c, 3, f2, VAR_MASK[0]^VAR_MASK[1]^VAR_MASK[2], n2);
        int32_t f3[MAX_K] = {n0,n1,n2,0,0,0};
        chip_add_gate(&c, 3, f3, VAR_MASK[0]^VAR_MASK[1]^VAR_MASK[2], n3);
        c.n_pos = 1; c.po_nets = (int32_t *)xmalloc(sizeof(int32_t)); c.po_nets[0] = n3;
        c.po_names = (char **)xmalloc(sizeof(char *)); c.po_names[0] = xstrdup("y0");

        Move37Stats st;
        run_move37_on_chip(&c, false, 4, 12, &st);
        printf("  Test 1 (Reconvergent XOR Cancel): %d -> %d LUTs, equiv=%s\n",
               st.orig_luts, st.final_luts, st.sim_equiv_pass ? "PASS" : "FAIL");
        chip_free(&c);
        if (!st.sim_equiv_pass || st.final_luts >= st.orig_luts) return false;
    }

    /* Test 2: fo=2 shared-fanin LUT6 knot (6 LUTs -> <=3 LUTs via Rule 2 XAG peel)
     *   a = (x0 & x1) ^ x2
     *   b = (x0 & x1) ^ x3
     *   c = (a ^ b) & x4 ^ x5   ==> (x2 ^ x3) & x4 ^ x5 (4 LUTs -> 1 LUT!) */
    {
        ChipNet c;
        chip_init(&c, "test2_fo2_peel");
        c.n_pis = 8; c.pi_nets = (int32_t *)xmalloc(8 * sizeof(int32_t));
        for (int i = 0; i < 8; i++) {
            char b[8]; snprintf(b, sizeof(b), "x%d", i);
            c.pi_nets[i] = chip_intern_net(&c, b);
            c.net_driver[c.pi_nets[i]] = -1;
        }
        int32_t ga = chip_intern_net(&c, "ga"), gb = chip_intern_net(&c, "gb");
        int32_t gc = chip_intern_net(&c, "gc"), gd = chip_intern_net(&c, "y0");
        int32_t fa[MAX_K] = {0,1,2,6,7,0};
        uint64_t p = (VAR_MASK[0] & VAR_MASK[1]) ^ (VAR_MASK[3] & VAR_MASK[4]);
        chip_add_gate(&c, 5, fa, p ^ VAR_MASK[2], ga);
        int32_t fb[MAX_K] = {0,1,3,6,7,0};
        chip_add_gate(&c, 5, fb, p ^ VAR_MASK[2], gb);
        int32_t fc[MAX_K] = {ga,gb,4,0,0,0};
        chip_add_gate(&c, 3, fc, (VAR_MASK[0] ^ VAR_MASK[1]) & VAR_MASK[2], gc);
        int32_t fd[MAX_K] = {gc,5,0,0,0,0};
        chip_add_gate(&c, 2, fd, VAR_MASK[0] ^ VAR_MASK[1], gd);
        c.n_pos = 1; c.po_nets = (int32_t *)xmalloc(sizeof(int32_t)); c.po_nets[0] = gd;
        c.po_names = (char **)xmalloc(sizeof(char *)); c.po_names[0] = xstrdup("y0");

        Move37Stats st;
        run_move37_on_chip(&c, false, 4, 12, &st);
        printf("  Test 2 (fo=2 XAG Peel):           %d -> %d LUTs, equiv=%s\n",
               st.orig_luts, st.final_luts, st.sim_equiv_pass ? "PASS" : "FAIL");
        chip_free(&c);
        if (!st.sim_equiv_pass || st.final_luts >= st.orig_luts) return false;
    }

    /* Test 3: 8-input Ashenhurst-Curtis bound-set catalyst (4 LUTs -> 2 LUTs via Rule 3)
     *   h = (x0 & x1) | (x2 ^ x3 ^ x4)
     *   split suboptimally across 4 LUTs -> collapses to 2 LUTs! */
    {
        ChipNet c;
        chip_init(&c, "test3_ac_catalyst");
        c.n_pis = 8; c.pi_nets = (int32_t *)xmalloc(8 * sizeof(int32_t));
        for (int i = 0; i < 8; i++) {
            char b[8]; snprintf(b, sizeof(b), "x%d", i);
            c.pi_nets[i] = chip_intern_net(&c, b);
            c.net_driver[c.pi_nets[i]] = -1;
        }
        int32_t g0 = chip_intern_net(&c, "g0"), g1 = chip_intern_net(&c, "g1");
        int32_t g2 = chip_intern_net(&c, "g2"), y0 = chip_intern_net(&c, "y0");
        int32_t f0[MAX_K] = {0,1,2,3,4,5};
        /* h = (x0&x1)|(x2^x3^x4), g0 = h & x5, g1 = h & x6, g2 = ~h & x7, y0 = g0 | g1 | g2 */
        uint64_t h = (VAR_MASK[0] & VAR_MASK[1]) | (VAR_MASK[2] ^ VAR_MASK[3] ^ VAR_MASK[4]);
        chip_add_gate(&c, 6, f0, h & VAR_MASK[5], g0);
        int32_t f1[MAX_K] = {0,1,2,3,4,6};
        chip_add_gate(&c, 6, f1, h & VAR_MASK[5], g1);
        int32_t f2[MAX_K] = {0,1,2,3,4,7};
        chip_add_gate(&c, 6, f2, (~h) & VAR_MASK[5], g2);
        int32_t fy[MAX_K] = {g0,g1,g2,0,0,0};
        chip_add_gate(&c, 3, fy, VAR_MASK[0] | VAR_MASK[1] | VAR_MASK[2], y0);
        c.n_pos = 1; c.po_nets = (int32_t *)xmalloc(sizeof(int32_t)); c.po_nets[0] = y0;
        c.po_names = (char **)xmalloc(sizeof(char *)); c.po_names[0] = xstrdup("y0");

        Move37Stats st;
        run_move37_on_chip(&c, false, 4, 12, &st);
        printf("  Test 3 (AC Joint Catalyst):       %d -> %d LUTs, equiv=%s\n",
               st.orig_luts, st.final_luts, st.sim_equiv_pass ? "PASS" : "FAIL");
        chip_free(&c);
        if (!st.sim_equiv_pass || st.final_luts > 2) return false;
    }

    /* Test 4: Depth-mode Shannon/Davio arrival breaker (4 levels -> <=3 levels via Rule 4) */
    {
        ChipNet c;
        chip_init(&c, "test4_depth_break");
        c.n_pis = 9; c.pi_nets = (int32_t *)xmalloc(9 * sizeof(int32_t));
        for (int i = 0; i < 9; i++) {
            char b[8]; snprintf(b, sizeof(b), "x%d", i);
            c.pi_nets[i] = chip_intern_net(&c, b);
            c.net_driver[c.pi_nets[i]] = -1;
        }
        /* Build a 4-level chain on x0..x8 where x8 is at level 0 and x0..x7 can be pre-computed */
        int32_t g0 = chip_intern_net(&c, "g0"), g1 = chip_intern_net(&c, "g1");
        int32_t g2 = chip_intern_net(&c, "g2"), y0 = chip_intern_net(&c, "y0");
        int32_t f0[MAX_K] = {0,1,2,3,0,0};
        chip_add_gate(&c, 4, f0, (VAR_MASK[0] & VAR_MASK[1]) ^ (VAR_MASK[2] | VAR_MASK[3]), g0);
        int32_t f1[MAX_K] = {g0,4,5,0,0,0};
        chip_add_gate(&c, 3, f1, (VAR_MASK[0] ^ VAR_MASK[1]) & VAR_MASK[2], g1);
        int32_t f2[MAX_K] = {g1,6,7,0,0,0};
        chip_add_gate(&c, 3, f2, (VAR_MASK[0] & VAR_MASK[1]) | VAR_MASK[2], g2);
        int32_t fy[MAX_K] = {g2,8,0,0,0,0};
        chip_add_gate(&c, 2, fy, VAR_MASK[0] ^ VAR_MASK[1], y0);
        c.n_pos = 1; c.po_nets = (int32_t *)xmalloc(sizeof(int32_t)); c.po_nets[0] = y0;
        c.po_names = (char **)xmalloc(sizeof(char *)); c.po_names[0] = xstrdup("y0");

        Move37Stats st;
        run_move37_on_chip(&c, true, 4, 12, &st);
        printf("  Test 4 (Depth-Mode Breaker):      %d/%dL -> %d/%dL, equiv=%s\n",
               st.orig_luts, st.orig_lev, st.final_luts, st.final_lev, st.sim_equiv_pass ? "PASS" : "FAIL");
        chip_free(&c);
        if (!st.sim_equiv_pass || st.final_lev >= st.orig_lev) return false;
    }

    /* Test 5: Multi-Output (O=2) Joint Shared-Bound-Set Catalyst (Rule 3 Case B)
     *   h = (x0 & x1) ^ (x2 | x3) ^ x4  (5 inputs)
     *   y0 = (h & x5) | (~h & x6)   [encoded via 3 LUTs]
     *   y1 = (h ^ x7) & x8          [encoded via 2 LUTs] -> 5 LUTs -> collapses to 3 LUTs! */
    {
        ChipNet c;
        chip_init(&c, "test5_multiout_joint");
        c.n_pis = 9; c.pi_nets = (int32_t *)xmalloc(9 * sizeof(int32_t));
        for (int i = 0; i < 9; i++) {
            char b[8]; snprintf(b, sizeof(b), "x%d", i);
            c.pi_nets[i] = chip_intern_net(&c, b);
            c.net_driver[c.pi_nets[i]] = -1;
        }
        uint64_t h = (VAR_MASK[0] & VAR_MASK[1]) ^ (VAR_MASK[2] | VAR_MASK[3]) ^ VAR_MASK[4];
        int32_t g0 = chip_intern_net(&c, "g0"), g1 = chip_intern_net(&c, "g1");
        int32_t g2 = chip_intern_net(&c, "g2"), g3 = chip_intern_net(&c, "g3");
        int32_t y0 = chip_intern_net(&c, "y0"), y1 = chip_intern_net(&c, "y1");
        int32_t f0[MAX_K] = {0,1,2,3,4,5}; chip_add_gate(&c, 6, f0, h & VAR_MASK[5], g0);
        int32_t f1[MAX_K] = {0,1,2,3,4,6}; chip_add_gate(&c, 6, f1, (~h) & VAR_MASK[5], g1);
        int32_t fy0[MAX_K] = {g0,g1,0,0,0,0}; chip_add_gate(&c, 2, fy0, VAR_MASK[0] | VAR_MASK[1], y0);
        int32_t f2[MAX_K] = {0,1,2,3,4,7}; chip_add_gate(&c, 6, f2, h ^ VAR_MASK[5], g2);
        int32_t f3[MAX_K] = {0,1,2,3,4,8}; chip_add_gate(&c, 6, f3, VAR_MASK[5], g3);
        int32_t fy1[MAX_K] = {g2,g3,0,0,0,0}; chip_add_gate(&c, 2, fy1, VAR_MASK[0] & VAR_MASK[1], y1);
        c.n_pos = 2;
        c.po_nets = (int32_t *)xmalloc(2 * sizeof(int32_t)); c.po_nets[0] = y0; c.po_nets[1] = y1;
        c.po_names = (char **)xmalloc(2 * sizeof(char *)); c.po_names[0] = xstrdup("y0"); c.po_names[1] = xstrdup("y1");

        Move37Stats st;
        run_move37_on_chip(&c, false, 6, 12, &st);
        printf("  Test 5 (O=2 Joint Divisor):       %d -> %d LUTs, equiv=%s\n",
               st.orig_luts, st.final_luts, st.sim_equiv_pass ? "PASS" : "FAIL");
        chip_free(&c);
        if (!st.sim_equiv_pass || st.final_luts > 3) return false;
    }

    printf("[Move 37 --self-test] ALL 5 TESTS PASSED!\n");
    return true;
}

/* ============================================================================
 * 10. CLI Entrypoint
 * ============================================================================ */

static void print_usage(const char *prog) {
    printf("Usage: %s --in <in.blif> --out <out.blif> [--mode size|depth] [--max-passes N] [--window-max M] [--json-stats <path>]\n", prog);
    printf("   or: %s --self-test\n", prog);
}

int main(int argc, char **argv) {
    const char *in_path = NULL;
    const char *out_path = NULL;
    const char *json_path = NULL;
    bool depth_mode = false;
    bool self_test = false;
    int max_passes = 8;
    int max_win_m = 12;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) {
            self_test = true;
        } else if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) {
            in_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            const char *m = argv[++i];
            if (strcmp(m, "depth") == 0) depth_mode = true;
            else if (strcmp(m, "size") == 0 || strcmp(m, "area") == 0) depth_mode = false;
            else { fprintf(stderr, "Unknown --mode %s\n", m); return 1; }
        } else if (strcmp(argv[i], "--max-passes") == 0 && i + 1 < argc) {
            max_passes = atoi(argv[++i]);
            if (max_passes < 1) max_passes = 1;
        } else if (strcmp(argv[i], "--window-max") == 0 && i + 1 < argc) {
            max_win_m = atoi(argv[++i]);
            if (max_win_m < 4) max_win_m = 4;
            if (max_win_m > MAX_WIN_M) max_win_m = MAX_WIN_M;
        } else if (strcmp(argv[i], "--json-stats") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (!in_path) {
            in_path = argv[i];
        } else if (!out_path) {
            out_path = argv[i];
        } else {
            fprintf(stderr, "Unknown argument: %s\n", argv[i]);
            return 1;
        }
    }

    if (self_test) {
        return run_self_test() ? 0 : 1;
    }
    if (!in_path || !out_path) {
        print_usage(argv[0]);
        return 1;
    }

    ChipNet chip;
    if (!chip_parse_blif(in_path, &chip)) {
        fprintf(stderr, "ERROR: Failed to parse BLIF %s\n", in_path);
        return 1;
    }

    Move37Stats st;
    run_move37_on_chip(&chip, depth_mode, max_passes, max_win_m, &st);
    if (!st.sim_equiv_pass) {
        fprintf(stderr, "FATAL: Internal equivalence self-check failed!\n");
        chip_free(&chip);
        return 2;
    }

    if (!chip_write_blif(&chip, out_path)) {
        fprintf(stderr, "ERROR: Failed to write BLIF %s\n", out_path);
        chip_free(&chip);
        return 1;
    }

    if (json_path) {
        FILE *jf = fopen(json_path, "w");
        if (jf) {
            fprintf(jf,
                "{\n"
                "  \"mode\": \"%s\",\n"
                "  \"orig_luts\": %d, \"orig_edges\": %d, \"orig_lev\": %d,\n"
                "  \"final_luts\": %d, \"final_edges\": %d, \"final_lev\": %d,\n"
                "  \"dLUT\": %d, \"dEdge\": %d, \"dLev\": %d,\n"
                "  \"windows_scanned\": %d,\n"
                "  \"rule1_cat_linear_xor\": %d,\n"
                "  \"rule2_cat_fo2_peel_xag\": %d,\n"
                "  \"rule3_cat_joint_divisor\": %d,\n"
                "  \"rule4_cat_neutral_evac\": %d,\n"
                "  \"global_cleanup_saved\": %d,\n"
                "  \"passes_run\": %d,\n"
                "  \"sim_equiv_pass\": %s,\n"
                "  \"wall_ms\": %.2f\n"
                "}\n",
                depth_mode ? "depth" : "size",
                st.orig_luts, st.orig_edges, st.orig_lev,
                st.final_luts, st.final_edges, st.final_lev,
                st.final_luts - st.orig_luts, st.final_edges - st.orig_edges, st.final_lev - st.orig_lev,
                st.windows_scanned,
                st.rule1_wins, st.rule2_wins, st.rule3_wins, st.rule4_wins,
                st.cleanup_saved, st.passes_run,
                st.sim_equiv_pass ? "true" : "false",
                st.wall_ms
            );
            fclose(jf);
        }
    }

    chip_free(&chip);
    return 0;
}
