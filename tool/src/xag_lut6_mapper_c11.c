/*
 * xag_lut6_mapper_c11.c — Native XOR-Preserving XAG/DAG -> LUT-6 Direct Cut Mapper
 * =================================================================================
 * Reads ANY BLIF containing {AND2, XOR2, INV, CONST, arbitrary k<=6 .names}
 * WITHOUT calling ABC `strash` (never expands XOR2 into 3 AND2s!).
 *
 * Pipeline:
 *   1. General BLIF parser (ON-set/OFF-set .names, k<=6 + wide-cube decomposition,
 *      line continuations, constants, buffers, inverters, PO aliases).
 *   2. Canonical XOR-preserving structural hashing (complemented edges, bit-0
 *      normalization, vacuous-pin elimination, a^a=0, a&~a=0).
 *   3. Multi-topology XOR-cone restructuring portfolio:
 *        - Variant 0: Canonical hashed original XAG
 *        - Variant 1: Arrival-balanced Huffman XOR trees (depth-optimal)
 *        - Variant 2: Cross-layer Global Paar linear CSE (maximal XOR sharing)
 *        - Variant 3: Cross-layer Depth-aware Paar CSE + direct k<=6 XOR supernodes
 *   4. Native K=6 priority-cut enumeration with exact 64-bit TT propagation,
 *      bloom-signature O(1) filtering, cut dominance pruning, and automatic
 *      vacuous-leaf shrinkage (reconvergent XOR cancellation inside cuts!).
 *   5. Multi-pass DP mapping: depth-optimal pass -> area-flow recovery ->
 *      exact-area MFFC ref/deref recovery (both delay-constrained and area-first).
 *   6. Post-mapping LUT-6 compaction (0/1-input absorption, global LUT CSE with
 *      polarity folding, full fanout-set collapse into K<=6 consumers, and
 *      zero-overhead inverted-PO polarity push).
 *   7. Built-in equivalence self-check (exhaustive 2^I for I<=12, 4096-pattern
 *      bit-parallel simulation for I>12) before writing BLIF.
 *
 * Compile:
 *   cc -O3 -std=c11 -Wall -Wextra -Werror tool/src/xag_lut6_mapper_c11.c -o bin/xag_lut6_mapper_c11 -lm
 */

#include <ctype.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAX_K 6
#define MAX_CUTS_CAP 48
#define INF_DEPTH 1000000

static const uint64_t VAR_MASK[6] = {
    0xAAAAAAAAAAAAAAAAULL,
    0xCCCCCCCCCCCCCCCCULL,
    0xF0F0F0F0F0F0F0F0ULL,
    0xFF00FF00FF00FF00ULL,
    0xFFFF0000FFFF0000ULL,
    0xFFFFFFFF00000000ULL
};

/* ============================================================================
 * 1. Utility & 64-bit Truth Table Primitives
 * ============================================================================ */

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) {
        fprintf(stderr, "FATAL: out of memory (%zu bytes)\n", n);
        exit(1);
    }
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) {
        fprintf(stderr, "FATAL: out of memory (%zu x %zu)\n", n, sz);
        exit(1);
    }
    return p;
}

static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) {
        fprintf(stderr, "FATAL: out of memory (%zu bytes)\n", n);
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

static inline uint64_t tt_flip_var(uint64_t tt, int var) {
    uint64_t m = VAR_MASK[var];
    int s = 1 << var;
    return ((tt & m) >> s) | ((tt & ~m) << s);
}

static inline bool tt_var_vacuous(uint64_t tt, int var) {
    uint64_t m = VAR_MASK[var];
    int s = 1 << var;
    return ((tt & m) >> s) == (tt & ~m);
}

static inline uint64_t tt_drop_vacuous_var(uint64_t tt, int var) {
    uint64_t out = 0;
    for (int m = 0; m < 64; m++) {
        int low = m & ((1 << var) - 1);
        int high = (m >> var) << (var + 1);
        int src = low | high;
        if (src < 64 && ((tt >> src) & 1ULL)) {
            out |= (1ULL << m);
        }
    }
    return out;
}

static inline uint64_t tt_expand(uint64_t tt, int k_old, const int pos[MAX_K]) {
    if (k_old == 0) {
        return (tt & 1ULL) ? ~0ULL : 0ULL;
    }
    if (k_old == 1) {
        uint64_t v = VAR_MASK[pos[0]];
        uint64_t b0 = (tt & 1ULL) ? ~0ULL : 0ULL;
        uint64_t b1 = ((tt >> 1) & 1ULL) ? ~0ULL : 0ULL;
        return (b0 & ~v) | (b1 & v);
    }
    if (k_old == 2) {
        uint64_t v0 = VAR_MASK[pos[0]];
        uint64_t v1 = VAR_MASK[pos[1]];
        uint64_t out = 0;
        if (tt & 1ULL) out |= (~v0 & ~v1);
        if (tt & 2ULL) out |= (v0 & ~v1);
        if (tt & 4ULL) out |= (~v0 & v1);
        if (tt & 8ULL) out |= (v0 & v1);
        return out;
    }
    uint64_t out = 0;
    uint64_t pmask[MAX_K];
    for (int i = 0; i < k_old; i++) pmask[i] = VAR_MASK[pos[i]];
    int n_min = 1 << k_old;
    for (int m = 0; m < n_min; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        uint64_t term = ~0ULL;
        for (int i = 0; i < k_old; i++) {
            term &= ((m >> i) & 1) ? pmask[i] : ~pmask[i];
        }
        out |= term;
    }
    return out;
}

static void shrink_support_inplace(int32_t leaves[MAX_K], int *k_io, uint64_t *tt_io) {
    int k = *k_io;
    uint64_t tt = *tt_io;
    for (int i = k - 1; i >= 0; i--) {
        if (tt_var_vacuous(tt, i)) {
            tt = tt_drop_vacuous_var(tt, i);
            for (int j = i; j < k - 1; j++) {
                leaves[j] = leaves[j + 1];
            }
            k--;
        }
    }
    if (k == 0) {
        tt = (tt & 1ULL) ? ~0ULL : 0ULL;
    }
    *k_io = k;
    *tt_io = tt;
}

static uint8_t canonicalize_gate(int32_t leaves[MAX_K], int *k_io, uint64_t *tt_io) {
    int k = *k_io;
    uint64_t tt = *tt_io;

    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            if (leaves[i] == leaves[j]) {
                uint64_t ntt = 0;
                int n_min = 1 << k;
                for (int m = 0; m < n_min; m++) {
                    int bi = (m >> i) & 1;
                    int bj = (m >> j) & 1;
                    if (bi != bj) continue;
                    if ((tt >> m) & 1ULL) {
                        ntt |= (1ULL << m);
                        ntt |= (1ULL << (m ^ (1 << j)));
                    }
                }
                for (int b = n_min; b < 64; b <<= 1) ntt |= (ntt << b);
                tt = tt_drop_vacuous_var(ntt, j);
                for (int t = j; t < k - 1; t++) leaves[t] = leaves[t + 1];
                k--;
                j--;
            }
        }
    }

    shrink_support_inplace(leaves, &k, &tt);

    if (k > 1) {
        int orig_idx[MAX_K];
        int32_t sorted[MAX_K];
        for (int i = 0; i < k; i++) {
            sorted[i] = leaves[i];
            orig_idx[i] = i;
        }
        bool need_perm = false;
        for (int i = 1; i < k; i++) {
            int32_t key = sorted[i];
            int ki = orig_idx[i];
            int j = i - 1;
            while (j >= 0 && sorted[j] > key) {
                sorted[j + 1] = sorted[j];
                orig_idx[j + 1] = orig_idx[j];
                j--;
                need_perm = true;
            }
            sorted[j + 1] = key;
            orig_idx[j + 1] = ki;
        }
        if (need_perm) {
            int new_pos[MAX_K];
            for (int new_i = 0; new_i < k; new_i++) {
                new_pos[orig_idx[new_i]] = new_i;
            }
            tt = tt_expand(tt, k, new_pos);
            for (int i = 0; i < k; i++) leaves[i] = sorted[i];
        }
    }

    uint8_t out_inv = (uint8_t)(tt & 1ULL);
    if (out_inv) tt = ~tt;

    *k_io = k;
    *tt_io = tt;
    return out_inv;
}

static bool is_pure_xor_tt(int k, uint64_t tt) {
    if (k < 2) return false;
    uint64_t expect = 0;
    for (int i = 0; i < k; i++) expect ^= VAR_MASK[i];
    return (tt == expect);
}

static uint64_t pure_xor_tt(int k) {
    uint64_t t = 0;
    for (int i = 0; i < k; i++) t ^= VAR_MASK[i];
    return t;
}

static inline uint64_t compose_tt(int k, uint64_t ntt, bool is_xor, const uint64_t g[MAX_K]) {
    if (k == 2) {
        if (ntt == 0x8888888888888888ULL) return g[0] & g[1];
        if (ntt == 0x6666666666666666ULL) return g[0] ^ g[1];
        if (ntt == 0xEEEEEEEEEEEEEEEEULL) return g[0] | g[1];
        uint64_t out = 0;
        if (ntt & 1ULL) out |= (~g[0] & ~g[1]);
        if (ntt & 2ULL) out |= (g[0] & ~g[1]);
        if (ntt & 4ULL) out |= (~g[0] & g[1]);
        if (ntt & 8ULL) out |= (g[0] & g[1]);
        return out;
    }
    if (is_xor) {
        uint64_t out = 0;
        for (int i = 0; i < k; i++) out ^= g[i];
        return out;
    }
    if (k == 1) {
        uint64_t out = 0;
        if (ntt & 1ULL) out |= ~g[0];
        if (ntt & 2ULL) out |= g[0];
        return out;
    }
    if (k == 0) {
        return (ntt & 1ULL) ? ~0ULL : 0ULL;
    }
    uint64_t out = 0;
    int n_min = 1 << k;
    for (int m = 0; m < n_min; m++) {
        if (!((ntt >> m) & 1ULL)) continue;
        uint64_t term = ~0ULL;
        for (int i = 0; i < k; i++) {
            term &= ((m >> i) & 1) ? g[i] : ~g[i];
        }
        out |= term;
    }
    return out;
}

/* ============================================================================
 * 2. String Hash Table
 * ============================================================================ */

typedef struct {
    char *key;
    int32_t val;
    bool used;
} StrEntry;

typedef struct {
    StrEntry *entries;
    size_t cap;
    size_t size;
} StrMap;

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    while (*s) {
        h ^= (uint8_t)(*s++);
        h *= 1099511628211ULL;
    }
    return h;
}

static void strmap_init(StrMap *m, size_t init_cap) {
    size_t c = 64;
    while (c < init_cap) c <<= 1;
    m->cap = c;
    m->size = 0;
    m->entries = (StrEntry *)xcalloc(c, sizeof(StrEntry));
}

static void strmap_free(StrMap *m) {
    for (size_t i = 0; i < m->cap; i++) {
        if (m->entries[i].used) free(m->entries[i].key);
    }
    free(m->entries);
    m->entries = NULL;
    m->cap = m->size = 0;
}

static void strmap_grow(StrMap *m) {
    size_t old_cap = m->cap;
    StrEntry *old = m->entries;
    m->cap = old_cap * 2;
    m->entries = (StrEntry *)xcalloc(m->cap, sizeof(StrEntry));
    m->size = 0;
    for (size_t i = 0; i < old_cap; i++) {
        if (!old[i].used) continue;
        size_t idx = (size_t)(fnv1a_str(old[i].key) & (m->cap - 1));
        while (m->entries[idx].used) idx = (idx + 1) & (m->cap - 1);
        m->entries[idx] = old[i];
        m->size++;
    }
    free(old);
}

static int32_t strmap_get(const StrMap *m, const char *key) {
    size_t idx = (size_t)(fnv1a_str(key) & (m->cap - 1));
    while (m->entries[idx].used) {
        if (strcmp(m->entries[idx].key, key) == 0) return m->entries[idx].val;
        idx = (idx + 1) & (m->cap - 1);
    }
    return -1;
}

static void strmap_put(StrMap *m, const char *key, int32_t val) {
    if ((m->size + 1) * 2 >= m->cap) strmap_grow(m);
    size_t idx = (size_t)(fnv1a_str(key) & (m->cap - 1));
    while (m->entries[idx].used) {
        if (strcmp(m->entries[idx].key, key) == 0) {
            m->entries[idx].val = val;
            return;
        }
        idx = (idx + 1) & (m->cap - 1);
    }
    m->entries[idx].key = xstrdup(key);
    m->entries[idx].val = val;
    m->entries[idx].used = true;
    m->size++;
}

/* ============================================================================
 * 3. Raw BLIF Parser & Topological Canonical DAG
 * ============================================================================ */

typedef struct {
    int32_t *fis;
    int n_fi;
    uint64_t tt;
    char **cubes;
    char *cube_outs;
    int n_cubes;
    bool defined;
} RawGate;

typedef struct {
    char *model_name;
    char **names;
    int n_sigs;
    int cap_sigs;
    StrMap name_to_id;

    int32_t *pis;
    int n_pis;
    int32_t *pos;
    int n_pos;

    RawGate *gates;
    int cap_gates;
} RawBlif;

static int32_t raw_intern(RawBlif *rb, const char *name) {
    int32_t id = strmap_get(&rb->name_to_id, name);
    if (id >= 0) return id;
    if (rb->n_sigs >= rb->cap_sigs) {
        rb->cap_sigs = rb->cap_sigs ? rb->cap_sigs * 2 : 256;
        rb->names = (char **)xrealloc(rb->names, (size_t)rb->cap_sigs * sizeof(char *));
        int old_cg = rb->cap_gates;
        rb->cap_gates = rb->cap_sigs;
        rb->gates = (RawGate *)xrealloc(rb->gates, (size_t)rb->cap_gates * sizeof(RawGate));
        memset(rb->gates + old_cg, 0, (size_t)(rb->cap_gates - old_cg) * sizeof(RawGate));
    }
    id = rb->n_sigs++;
    rb->names[id] = xstrdup(name);
    strmap_put(&rb->name_to_id, name, id);
    return id;
}

static void raw_blif_free(RawBlif *rb) {
    free(rb->model_name);
    for (int i = 0; i < rb->n_sigs; i++) {
        free(rb->names[i]);
        free(rb->gates[i].fis);
        for (int c = 0; c < rb->gates[i].n_cubes; c++) free(rb->gates[i].cubes[c]);
        free(rb->gates[i].cubes);
        free(rb->gates[i].cube_outs);
    }
    free(rb->names);
    free(rb->gates);
    free(rb->pis);
    free(rb->pos);
    strmap_free(&rb->name_to_id);
}

static char *read_logical_line(FILE *fp) {
    size_t cap = 256, len = 0;
    char *buf = (char *)xmalloc(cap);
    bool got_any = false;

    while (1) {
        size_t lcap = 256, llen = 0;
        char *phys = (char *)xmalloc(lcap);
        int ch = EOF;
        while ((ch = fgetc(fp)) != EOF) {
            got_any = true;
            if (ch == '\n') break;
            if (ch == '\r') continue;
            if (llen + 2 > lcap) {
                lcap *= 2;
                phys = (char *)xrealloc(phys, lcap);
            }
            phys[llen++] = (char)ch;
        }
        if (llen == 0 && ch == EOF) {
            free(phys);
            if (!got_any) {
                free(buf);
                return NULL;
            }
            break;
        }
        phys[llen] = '\0';
        char *hash = strchr(phys, '#');
        if (hash) {
            *hash = '\0';
            llen = (size_t)(hash - phys);
        }
        bool cont = false;
        while (llen > 0 && (phys[llen - 1] == ' ' || phys[llen - 1] == '\t')) llen--;
        if (llen > 0 && phys[llen - 1] == '\\') {
            cont = true;
            phys[--llen] = '\0';
        } else {
            phys[llen] = '\0';
        }
        if (len + llen + 2 > cap) {
            while (len + llen + 2 > cap) cap *= 2;
            buf = (char *)xrealloc(buf, cap);
        }
        if (len > 0) buf[len++] = ' ';
        memcpy(buf + len, phys, llen);
        len += llen;
        buf[len] = '\0';
        free(phys);
        if (!cont) break;
    }
    return buf;
}

static int tokenize_line(char *line, char ***toks_out) {
    int cap = 16, n = 0;
    char **toks = (char **)xmalloc((size_t)cap * sizeof(char *));
    char *p = line;
    while (*p) {
        while (*p && isspace((unsigned char)*p)) p++;
        if (!*p) break;
        char *start = p;
        while (*p && !isspace((unsigned char)*p)) p++;
        if (*p) *p++ = '\0';
        if (n >= cap) {
            cap *= 2;
            toks = (char **)xrealloc(toks, (size_t)cap * sizeof(char *));
        }
        toks[n++] = start;
    }
    *toks_out = toks;
    return n;
}

static bool parse_blif_file(const char *path, RawBlif *rb) {
    memset(rb, 0, sizeof(*rb));
    strmap_init(&rb->name_to_id, 256);
    FILE *fp = fopen(path, "r");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open BLIF file: %s\n", path);
        return false;
    }

    int cur_gate_out = -1;
    bool cur_is_offset = false;
    bool cur_saw_cube = false;
    int cap_pis = 0, cap_pos = 0;

    char *line = NULL;
    while ((line = read_logical_line(fp)) != NULL) {
        char **toks = NULL;
        int nt = tokenize_line(line, &toks);
        if (nt == 0) {
            free(toks);
            free(line);
            continue;
        }

        if (toks[0][0] == '.') {
            cur_gate_out = -1;
            if (strcmp(toks[0], ".model") == 0) {
                free(rb->model_name);
                rb->model_name = (nt >= 2) ? xstrdup(toks[1]) : xstrdup("top");
            } else if (strcmp(toks[0], ".inputs") == 0) {
                for (int i = 1; i < nt; i++) {
                    int32_t id = raw_intern(rb, toks[i]);
                    if (rb->n_pis >= cap_pis) {
                        cap_pis = cap_pis ? cap_pis * 2 : 32;
                        rb->pis = (int32_t *)xrealloc(rb->pis, (size_t)cap_pis * sizeof(int32_t));
                    }
                    rb->pis[rb->n_pis++] = id;
                }
            } else if (strcmp(toks[0], ".outputs") == 0) {
                for (int i = 1; i < nt; i++) {
                    int32_t id = raw_intern(rb, toks[i]);
                    if (rb->n_pos >= cap_pos) {
                        cap_pos = cap_pos ? cap_pos * 2 : 32;
                        rb->pos = (int32_t *)xrealloc(rb->pos, (size_t)cap_pos * sizeof(int32_t));
                    }
                    rb->pos[rb->n_pos++] = id;
                }
            } else if (strcmp(toks[0], ".names") == 0 && nt >= 2) {
                int k = nt - 2;
                int32_t oid = raw_intern(rb, toks[nt - 1]);
                RawGate *g = &rb->gates[oid];
                free(g->fis);
                for (int c = 0; c < g->n_cubes; c++) free(g->cubes[c]);
                free(g->cubes);
                free(g->cube_outs);
                memset(g, 0, sizeof(*g));
                g->defined = true;
                g->n_fi = k;
                g->tt = 0;
                if (k > 0) {
                    g->fis = (int32_t *)xmalloc((size_t)k * sizeof(int32_t));
                    for (int i = 0; i < k; i++) g->fis[i] = raw_intern(rb, toks[1 + i]);
                }
                cur_gate_out = oid;
                cur_is_offset = false;
                cur_saw_cube = false;
            } else if (strcmp(toks[0], ".end") == 0) {
                free(toks);
                free(line);
                break;
            }
        } else if (cur_gate_out >= 0) {
            RawGate *g = &rb->gates[cur_gate_out];
            if (g->n_fi == 0) {
                if (toks[0][0] == '1') g->tt = ~0ULL;
                else g->tt = 0ULL;
            } else if (nt >= 2) {
                const char *pat = toks[0];
                char outc = toks[1][0];
                if (!cur_saw_cube) {
                    cur_saw_cube = true;
                    cur_is_offset = (outc == '0');
                    if (cur_is_offset && g->n_fi <= 6) g->tt = ~0ULL;
                }
                if (g->n_fi <= 6) {
                    uint64_t cube_mask = ~0ULL;
                    for (int i = 0; i < g->n_fi; i++) {
                        if (pat[i] == '1') cube_mask &= VAR_MASK[i];
                        else if (pat[i] == '0') cube_mask &= ~VAR_MASK[i];
                    }
                    if (cur_is_offset) g->tt &= ~cube_mask;
                    else g->tt |= cube_mask;
                } else {
                    g->cubes = (char **)xrealloc(g->cubes, (size_t)(g->n_cubes + 1) * sizeof(char *));
                    g->cube_outs = (char *)xrealloc(g->cube_outs, (size_t)(g->n_cubes + 1));
                    g->cubes[g->n_cubes] = xstrdup(pat);
                    g->cube_outs[g->n_cubes] = outc;
                    g->n_cubes++;
                }
            }
        }
        free(toks);
        free(line);
    }

    fclose(fp);
    if (!rb->model_name) rb->model_name = xstrdup("top");
    return true;
}

/* ============================================================================
 * 4. Canonical XAG / K<=6 DAG Structure with Structural Hashing
 * ============================================================================ */

typedef struct {
    int32_t fi[MAX_K];
    uint64_t tt;
    uint8_t k;
    bool is_pi;
    bool is_xor;
    int32_t level;
} DagNode;

typedef struct {
    uint64_t key_hash;
    int32_t node_id;
    bool used;
} HashSlot;

typedef struct {
    DagNode *nodes;
    int n_nodes;
    int cap_nodes;

    int n_pis;
    int n_pos;
    int32_t *po_lit;

    HashSlot *htab;
    size_t hcap;
    size_t hsize;
} Dag;

static void dag_init(Dag *d, int n_pis, int n_pos) {
    memset(d, 0, sizeof(*d));
    d->n_pis = n_pis;
    d->n_pos = n_pos;
    d->cap_nodes = (n_pis + 1) * 2 + 128;
    d->nodes = (DagNode *)xcalloc((size_t)d->cap_nodes, sizeof(DagNode));
    d->po_lit = (int32_t *)xcalloc((size_t)(n_pos ? n_pos : 1), sizeof(int32_t));

    d->nodes[0].k = 0;
    d->nodes[0].tt = 0;
    d->nodes[0].is_pi = false;
    d->nodes[0].level = 0;

    for (int i = 0; i < n_pis; i++) {
        d->nodes[1 + i].k = 0;
        d->nodes[1 + i].is_pi = true;
        d->nodes[1 + i].level = 0;
    }
    d->n_nodes = 1 + n_pis;

    d->hcap = 256;
    d->hsize = 0;
    d->htab = (HashSlot *)xcalloc(d->hcap, sizeof(HashSlot));
}

static void dag_free(Dag *d) {
    free(d->nodes);
    free(d->po_lit);
    free(d->htab);
    memset(d, 0, sizeof(*d));
}

static uint64_t hash_gate_key(int k, const int32_t fi[MAX_K], uint64_t tt) {
    uint64_t h = tt ^ 0x9e3779b97f4a7c15ULL;
    h ^= (uint64_t)k * 0xbf58476d1ce4e5b9ULL;
    for (int i = 0; i < k; i++) {
        h ^= (uint64_t)(uint32_t)fi[i] * 0x94d049bb133111ebULL;
        h = (h << 13) | (h >> 51);
    }
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    return h ? h : 1;
}

static void dag_htab_grow(Dag *d) {
    size_t old_cap = d->hcap;
    HashSlot *old = d->htab;
    d->hcap = old_cap * 2;
    d->htab = (HashSlot *)xcalloc(d->hcap, sizeof(HashSlot));
    d->hsize = 0;
    for (size_t i = 0; i < old_cap; i++) {
        if (!old[i].used) continue;
        size_t idx = (size_t)(old[i].key_hash & (d->hcap - 1));
        while (d->htab[idx].used) idx = (idx + 1) & (d->hcap - 1);
        d->htab[idx] = old[i];
        d->hsize++;
    }
    free(old);
}

static int32_t dag_add_gate(Dag *d, int k, const int32_t *fi_lits, uint64_t tt) {
    int32_t leaves[MAX_K];
    int nk = 0;
    uint64_t cur_tt = tt;
    for (int i = 0; i < k; i++) {
        int32_t nid = fi_lits[i] >> 1;
        int inv = fi_lits[i] & 1;
        if (nid == 0) {
            uint64_t m = VAR_MASK[nk];
            int s = 1 << nk;
            if (inv) {
                cur_tt = ((cur_tt & m) >> s) | (cur_tt & m);
            } else {
                cur_tt = (cur_tt & ~m) | ((cur_tt & ~m) << s);
            }
            cur_tt = tt_drop_vacuous_var(cur_tt, nk);
        } else {
            if (inv) cur_tt = tt_flip_var(cur_tt, nk);
            leaves[nk++] = nid;
        }
    }

    uint8_t out_inv = canonicalize_gate(leaves, &nk, &cur_tt);

    if (nk == 0) return (0 << 1) | out_inv;
    if (nk == 1) return (leaves[0] << 1) | out_inv;

    uint64_t kh = hash_gate_key(nk, leaves, cur_tt);
    size_t idx = (size_t)(kh & (d->hcap - 1));
    while (d->htab[idx].used) {
        int32_t cid = d->htab[idx].node_id;
        DagNode *cn = &d->nodes[cid];
        if (cn->k == nk && cn->tt == cur_tt &&
            memcmp(cn->fi, leaves, (size_t)nk * sizeof(int32_t)) == 0) {
            return (cid << 1) | out_inv;
        }
        idx = (idx + 1) & (d->hcap - 1);
    }

    if (d->n_nodes >= d->cap_nodes) {
        d->cap_nodes *= 2;
        d->nodes = (DagNode *)xrealloc(d->nodes, (size_t)d->cap_nodes * sizeof(DagNode));
    }
    int32_t nid = d->n_nodes++;
    DagNode *nd = &d->nodes[nid];
    memset(nd, 0, sizeof(*nd));
    nd->k = (uint8_t)nk;
    nd->tt = cur_tt;
    nd->is_pi = false;
    nd->is_xor = is_pure_xor_tt(nk, cur_tt);
    int32_t max_l = 0;
    for (int i = 0; i < nk; i++) {
        nd->fi[i] = leaves[i];
        if (d->nodes[leaves[i]].level > max_l) max_l = d->nodes[leaves[i]].level;
    }
    nd->level = max_l + 1;

    if ((d->hsize + 1) * 2 >= d->hcap) {
        dag_htab_grow(d);
        idx = (size_t)(kh & (d->hcap - 1));
        while (d->htab[idx].used) idx = (idx + 1) & (d->hcap - 1);
    }
    d->htab[idx].key_hash = kh;
    d->htab[idx].node_id = nid;
    d->htab[idx].used = true;
    d->hsize++;

    return (nid << 1) | out_inv;
}

static inline int32_t dag_add_and2(Dag *d, int32_t a, int32_t b) {
    int32_t fis[2] = {a, b};
    return dag_add_gate(d, 2, fis, 0x8888888888888888ULL);
}

static inline int32_t dag_add_or2(Dag *d, int32_t a, int32_t b) {
    int32_t fis[2] = {a, b};
    return dag_add_gate(d, 2, fis, 0xEEEEEEEEEEEEEEEEULL);
}

static inline int32_t dag_add_xor2(Dag *d, int32_t a, int32_t b) {
    int32_t fis[2] = {a, b};
    return dag_add_gate(d, 2, fis, 0x6666666666666666ULL);
}

static inline int32_t dag_add_xork(Dag *d, int k, const int32_t *lits) {
    return dag_add_gate(d, k, lits, pure_xor_tt(k));
}

static bool build_dag_from_raw(const RawBlif *rb, Dag *dag) {
    dag_init(dag, rb->n_pis, rb->n_pos);

    int32_t *sig_lit = (int32_t *)xmalloc((size_t)rb->n_sigs * sizeof(int32_t));
    uint8_t *state = (uint8_t *)xcalloc((size_t)rb->n_sigs, 1);
    for (int i = 0; i < rb->n_sigs; i++) sig_lit[i] = 0;

    for (int i = 0; i < rb->n_pis; i++) {
        sig_lit[rb->pis[i]] = ((1 + i) << 1);
        state[rb->pis[i]] = 2;
    }

    int32_t *stack = (int32_t *)xmalloc((size_t)(rb->n_sigs + 16) * sizeof(int32_t));
    int *child_idx = (int *)xmalloc((size_t)(rb->n_sigs + 16) * sizeof(int));

    for (int p = 0; p < rb->n_pos; p++) {
        int32_t root = rb->pos[p];
        if (state[root] == 2) continue;
        int sp = 0;
        stack[sp] = root;
        child_idx[sp] = 0;
        state[root] = 1;
        sp++;
        while (sp > 0) {
            int32_t u = stack[sp - 1];
            const RawGate *rg = &rb->gates[u];
            if (!rg->defined) {
                sig_lit[u] = 0;
                state[u] = 2;
                sp--;
                continue;
            }
            if (child_idx[sp - 1] < rg->n_fi) {
                int32_t v = rg->fis[child_idx[sp - 1]++];
                if (state[v] == 0) {
                    state[v] = 1;
                    stack[sp] = v;
                    child_idx[sp] = 0;
                    sp++;
                } else if (state[v] == 1) {
                    fprintf(stderr, "ERROR: combinational cycle detected at signal %s\n", rb->names[v]);
                    free(stack); free(child_idx); free(sig_lit); free(state);
                    return false;
                }
            } else {
                if (rg->n_fi <= 6) {
                    int32_t flits[MAX_K];
                    for (int i = 0; i < rg->n_fi; i++) flits[i] = sig_lit[rg->fis[i]];
                    sig_lit[u] = dag_add_gate(dag, rg->n_fi, flits, rg->tt);
                } else {
                    if (rg->n_cubes == 0) {
                        sig_lit[u] = 0;
                    } else {
                        bool is_off = (rg->cube_outs[0] == '0');
                        int32_t *clits = (int32_t *)xmalloc((size_t)rg->n_cubes * sizeof(int32_t));
                        for (int c = 0; c < rg->n_cubes; c++) {
                            int32_t *tlits = (int32_t *)xmalloc((size_t)rg->n_fi * sizeof(int32_t));
                            int nt = 0;
                            for (int i = 0; i < rg->n_fi; i++) {
                                char ch = rg->cubes[c][i];
                                if (ch == '1') tlits[nt++] = sig_lit[rg->fis[i]];
                                else if (ch == '0') tlits[nt++] = sig_lit[rg->fis[i]] ^ 1;
                            }
                            if (nt == 0) {
                                clits[c] = 1;
                            } else {
                                while (nt > 1) {
                                    int nn = 0;
                                    for (int i = 0; i < nt; i += 2) {
                                        if (i + 1 < nt) tlits[nn++] = dag_add_and2(dag, tlits[i], tlits[i + 1]);
                                        else tlits[nn++] = tlits[i];
                                    }
                                    nt = nn;
                                }
                                clits[c] = tlits[0];
                            }
                            free(tlits);
                        }
                        int nc = rg->n_cubes;
                        while (nc > 1) {
                            int nn = 0;
                            for (int i = 0; i < nc; i += 2) {
                                if (i + 1 < nc) clits[nn++] = dag_add_or2(dag, clits[i], clits[i + 1]);
                                else clits[nn++] = clits[i];
                            }
                            nc = nn;
                        }
                        sig_lit[u] = is_off ? (clits[0] ^ 1) : clits[0];
                        free(clits);
                    }
                }
                state[u] = 2;
                sp--;
            }
        }
    }

    for (int p = 0; p < rb->n_pos; p++) {
        dag->po_lit[p] = sig_lit[rb->pos[p]];
    }

    free(stack);
    free(child_idx);
    free(sig_lit);
    free(state);
    return true;
}

/* ============================================================================
 * 5. Cross-Layer XOR-Cone Flattening & Global Paar CSE
 * ============================================================================ */

typedef struct {
    int32_t *terms;   /* sorted IDs; negative = src_id not yet translated; positive = dst_id */
    int len;
    int cap;
    uint8_t parity;
} XorVec;

static void xorvec_free(XorVec *v) {
    free(v->terms);
    v->terms = NULL;
    v->len = v->cap = 0;
    v->parity = 0;
}

static XorVec xorvec_symdiff(const XorVec *a, const XorVec *b) {
    XorVec r;
    r.cap = a->len + b->len;
    r.terms = (int32_t *)xmalloc((size_t)(r.cap ? r.cap : 1) * sizeof(int32_t));
    r.len = 0;
    r.parity = (uint8_t)(a->parity ^ b->parity);
    int i = 0, j = 0;
    while (i < a->len && j < b->len) {
        if (a->terms[i] < b->terms[j]) r.terms[r.len++] = a->terms[i++];
        else if (b->terms[j] < a->terms[i]) r.terms[r.len++] = b->terms[j++];
        else { i++; j++; }
    }
    while (i < a->len) r.terms[r.len++] = a->terms[i++];
    while (j < b->len) r.terms[r.len++] = b->terms[j++];
    return r;
}

static void xorvec_toggle_sorted(XorVec *v, int32_t val) {
    int pos = v->len;
    while (pos > 0 && v->terms[pos - 1] > val) pos--;
    if (pos > 0 && v->terms[pos - 1] == val) {
        for (int s = pos - 1; s < v->len - 1; s++) v->terms[s] = v->terms[s + 1];
        v->len--;
    } else {
        if (v->len >= v->cap) {
            v->cap = v->cap ? v->cap * 2 : 8;
            v->terms = (int32_t *)xrealloc(v->terms, (size_t)v->cap * sizeof(int32_t));
        }
        for (int s = v->len; s > pos; s--) v->terms[s] = v->terms[s - 1];
        v->terms[pos] = val;
        v->len++;
    }
}

static bool xorvec_contains(const XorVec *v, int32_t val) {
    int lo = 0, hi = v->len - 1;
    while (lo <= hi) {
        int mid = (lo + hi) >> 1;
        if (v->terms[mid] == val) return true;
        if (v->terms[mid] < val) lo = mid + 1;
        else hi = mid - 1;
    }
    return false;
}

typedef struct {
    uint64_t key;
    int32_t count;
    bool used;
} PairSlot;

static inline uint64_t pack_pair(int32_t a, int32_t b) {
    if (a > b) { int32_t t = a; a = b; b = t; }
    return (((uint64_t)(uint32_t)a) << 32) | (uint64_t)(uint32_t)b;
}

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x ? x : 1;
}

/* Cross-layer XOR restructuring:
 *  mode == 1: arrival-balanced Huffman XOR trees
 *  mode == 2: global cross-layer Paar CSE across ALL active cones + Huffman finish
 *  mode == 3: depth-aware cross-layer Paar CSE + direct k<=6 XOR supernodes
 */
static void rebuild_dag_xor_mode(const Dag *src, Dag *dst, int mode) {
    dag_init(dst, src->n_pis, src->n_pos);
    int N = src->n_nodes;

    /* Flattened XOR expansion over src non-XOR roots */
    XorVec *xexp = (XorVec *)xcalloc((size_t)N, sizeof(XorVec));
    for (int i = 1; i <= src->n_pis; i++) {
        xexp[i].terms = (int32_t *)xmalloc(sizeof(int32_t));
        xexp[i].terms[0] = i;
        xexp[i].len = 1;
        xexp[i].cap = 1;
    }
    for (int i = 1 + src->n_pis; i < N; i++) {
        const DagNode *nd = &src->nodes[i];
        if (nd->is_xor) {
            XorVec acc = {NULL, 0, 0, 0};
            for (int j = 0; j < nd->k; j++) {
                XorVec tmp = xorvec_symdiff(&acc, &xexp[nd->fi[j]]);
                xorvec_free(&acc);
                acc = tmp;
            }
            xexp[i] = acc;
        } else {
            xexp[i].terms = (int32_t *)xmalloc(sizeof(int32_t));
            xexp[i].terms[0] = i;
            xexp[i].len = 1;
            xexp[i].cap = 1;
        }
    }

    int32_t *src_to_dst = (int32_t *)xmalloc((size_t)N * sizeof(int32_t));
    for (int i = 0; i < N; i++) src_to_dst[i] = -1;
    src_to_dst[0] = 0;
    for (int i = 1; i <= src->n_pis; i++) src_to_dst[i] = (i << 1);

    /* Non-XOR depth of every node in src */
    int *and_lev = (int *)xcalloc((size_t)N, sizeof(int));
    int max_and_lev = 0;
    for (int i = 1 + src->n_pis; i < N; i++) {
        const DagNode *nd = &src->nodes[i];
        int ml = 0;
        for (int j = 0; j < nd->k; j++) {
            if (and_lev[nd->fi[j]] > ml) ml = and_lev[nd->fi[j]];
        }
        and_lev[i] = nd->is_xor ? ml : (ml + 1);
        if (and_lev[i] > max_and_lev) max_and_lev = and_lev[i];
    }

    /* Collect ALL needed XOR cones across the ENTIRE circuit! */
    bool *need_xor = (bool *)xcalloc((size_t)N, sizeof(bool));
    for (int i = 1 + src->n_pis; i < N; i++) {
        if (src->nodes[i].is_xor) continue;
        for (int j = 0; j < src->nodes[i].k; j++) {
            int32_t u = src->nodes[i].fi[j];
            if (src->nodes[u].is_xor) need_xor[u] = true;
        }
    }
    for (int p = 0; p < src->n_pos; p++) {
        int32_t u = src->po_lit[p] >> 1;
        if (src->nodes[u].is_xor) need_xor[u] = true;
    }

    int n_all = 0;
    for (int i = 1 + src->n_pis; i < N; i++) {
        if (need_xor[i]) n_all++;
    }
    int32_t *all_ids = (int32_t *)xmalloc((size_t)(n_all ? n_all : 1) * sizeof(int32_t));
    int *all_due_lev = (int *)xmalloc((size_t)(n_all ? n_all : 1) * sizeof(int));
    bool *all_done = (bool *)xcalloc((size_t)(n_all ? n_all : 1), sizeof(bool));
    /* For each cone q:
     *   ready[q] holds dst node IDs already built (and_lev <= L)
     *   pending[q] holds src node IDs not yet built (and_lev > L) */
    XorVec *ready = (XorVec *)xcalloc((size_t)(n_all ? n_all : 1), sizeof(XorVec));
    XorVec *pending = (XorVec *)xcalloc((size_t)(n_all ? n_all : 1), sizeof(XorVec));

    int qi = 0;
    for (int i = 1 + src->n_pis; i < N; i++) {
        if (!need_xor[i]) continue;
        all_ids[qi] = i;
        all_due_lev[qi] = and_lev[i];
        const XorVec *xv = &xexp[i];
        ready[qi].parity = xv->parity;
        for (int t = 0; t < xv->len; t++) {
            int32_t sroot = xv->terms[t];
            if (and_lev[sroot] == 0) {
                int32_t dlit = src_to_dst[sroot];
                ready[qi].parity ^= (uint8_t)(dlit & 1);
                if ((dlit >> 1) != 0) xorvec_toggle_sorted(&ready[qi], dlit >> 1);
            } else {
                xorvec_toggle_sorted(&pending[qi], sroot);
            }
        }
        qi++;
    }

    for (int L = 0; L <= max_and_lev; L++) {
        /* 1. Build all non-XOR gates at and_lev == L (for L >= 1) and promote them
         *    from pending[] -> ready[] across ALL unfinished cones! */
        if (L >= 1) {
            for (int i = 1 + src->n_pis; i < N; i++) {
                if (src->nodes[i].is_xor || and_lev[i] != L) continue;
                const DagNode *nd = &src->nodes[i];
                int32_t flits[MAX_K];
                for (int j = 0; j < nd->k; j++) flits[j] = src_to_dst[nd->fi[j]];
                src_to_dst[i] = dag_add_gate(dst, nd->k, flits, nd->tt);
            }
            for (int q = 0; q < n_all; q++) {
                if (all_done[q] || pending[q].len == 0) continue;
                int w = 0;
                for (int t = 0; t < pending[q].len; t++) {
                    int32_t sr = pending[q].terms[t];
                    if (and_lev[sr] <= L && src_to_dst[sr] >= 0) {
                        int32_t dlit = src_to_dst[sr];
                        ready[q].parity ^= (uint8_t)(dlit & 1);
                        if ((dlit >> 1) != 0) xorvec_toggle_sorted(&ready[q], dlit >> 1);
                    } else {
                        pending[q].terms[w++] = sr;
                    }
                }
                pending[q].len = w;
            }
        }

        /* 2. Cross-layer Global Paar CSE over ALL unfinished cones' ready[] terms!
         *    Every extracted pair z = a ^ b only depends on nodes already in dst
         *    (and_lev <= L), so sharing z across ALL future layers L..max_and_lev
         *    is 100% acyclic! */
        if ((mode == 2 || mode == 3 || mode == 4) && n_all >= 2) {
            int max_paar_steps = 160;
            for (int step = 0; step < max_paar_steps; step++) {
                size_t total_pairs = 0;
                for (int q = 0; q < n_all; q++) {
                    if (all_done[q] || (mode == 4 && all_due_lev[q] != L)) continue;
                    int m = ready[q].len;
                    if (m >= 2 && m <= 48) total_pairs += (size_t)(m * (m - 1) / 2);
                }
                if (total_pairs == 0) break;
                size_t pcap = 1024;
                while (pcap < total_pairs * 4) pcap <<= 1;
                if (pcap > 262144) pcap = 262144;
                PairSlot *ptab = (PairSlot *)xcalloc(pcap, sizeof(PairSlot));
                size_t pused = 0;

                int32_t best_a = -1, best_b = -1;
                int64_t best_score = 0;
                int32_t best_freq = 1;

                for (int q = 0; q < n_all; q++) {
                    if (all_done[q] || (mode == 4 && all_due_lev[q] != L)) continue;
                    int m = ready[q].len;
                    if (m < 2 || m > 48) continue;
                    for (int i = 0; i < m; i++) {
                        for (int j = i + 1; j < m; j++) {
                            uint64_t pk = pack_pair(ready[q].terms[i], ready[q].terms[j]);
                            size_t idx = (size_t)(hash_u64(pk) & (pcap - 1));
                            while (ptab[idx].used && ptab[idx].key != pk) {
                                idx = (idx + 1) & (pcap - 1);
                            }
                            if (!ptab[idx].used) {
                                if (pused * 2 >= pcap) continue;
                                ptab[idx].used = true;
                                ptab[idx].key = pk;
                                ptab[idx].count = 1;
                                pused++;
                            } else {
                                ptab[idx].count++;
                            }
                            int32_t cnt = ptab[idx].count;
                            if (cnt >= 2) {
                                int32_t a = ready[q].terms[i];
                                int32_t b = ready[q].terms[j];
                                int max_lv = dst->nodes[a].level > dst->nodes[b].level
                                                 ? dst->nodes[a].level
                                                 : dst->nodes[b].level;
                                int64_t sc = (mode == 3)
                                                 ? ((int64_t)cnt * 16 - (int64_t)max_lv)
                                                 : ((int64_t)cnt * 1024 - (int64_t)max_lv);
                                if (sc > best_score || (sc == best_score && cnt > best_freq)) {
                                    best_score = sc;
                                    best_freq = cnt;
                                    best_a = a;
                                    best_b = b;
                                }
                            }
                        }
                    }
                }
                free(ptab);

                if (best_a < 0 || best_freq < 2) break;
                int32_t zlit = dag_add_xor2(dst, best_a << 1, best_b << 1);
                int32_t znid = zlit >> 1;
                uint8_t zinv = (uint8_t)(zlit & 1);
                for (int q = 0; q < n_all; q++) {
                    if (all_done[q] || (mode == 4 && all_due_lev[q] != L)) continue;
                    if (xorvec_contains(&ready[q], best_a) && xorvec_contains(&ready[q], best_b)) {
                        xorvec_toggle_sorted(&ready[q], best_a);
                        xorvec_toggle_sorted(&ready[q], best_b);
                        if (znid != 0) xorvec_toggle_sorted(&ready[q], znid);
                        ready[q].parity ^= zinv;
                    }
                }
            }
        }

        /* 3. Finalize all XOR cones whose due layer == L */
        for (int q = 0; q < n_all; q++) {
            if (all_done[q] || all_due_lev[q] != L) continue;
            int m = ready[q].len;
            uint8_t par = ready[q].parity;
            int32_t res_lit = 0;
            if (m == 0) {
                res_lit = par;
            } else if (m == 1) {
                res_lit = (ready[q].terms[0] << 1) | par;
            } else if (mode == 3 && m <= 6) {
                int32_t flits[MAX_K];
                for (int i = 0; i < m; i++) flits[i] = ready[q].terms[i] << 1;
                res_lit = dag_add_xork(dst, m, flits) ^ par;
            } else {
                int32_t *pool = (int32_t *)xmalloc((size_t)m * sizeof(int32_t));
                for (int i = 0; i < m; i++) pool[i] = ready[q].terms[i] << 1;
                int pm = m;
                while (pm > 1) {
                    if (mode == 3 && pm <= 6) {
                        res_lit = dag_add_xork(dst, pm, pool) ^ par;
                        pm = 0;
                        break;
                    }
                    int i0 = 0, i1 = 1;
                    if (dst->nodes[pool[i1] >> 1].level < dst->nodes[pool[i0] >> 1].level) {
                        i0 = 1; i1 = 0;
                    }
                    for (int i = 2; i < pm; i++) {
                        int lv = dst->nodes[pool[i] >> 1].level;
                        if (lv < dst->nodes[pool[i0] >> 1].level) {
                            i1 = i0; i0 = i;
                        } else if (lv < dst->nodes[pool[i1] >> 1].level) {
                            i1 = i;
                        }
                    }
                    int32_t nl = dag_add_xor2(dst, pool[i0], pool[i1]);
                    int lo = i0 < i1 ? i0 : i1;
                    int hi = i0 < i1 ? i1 : i0;
                    pool[lo] = nl;
                    pool[hi] = pool[--pm];
                }
                if (pm == 1) res_lit = pool[0] ^ par;
                free(pool);
            }
            src_to_dst[all_ids[q]] = res_lit;
            all_done[q] = true;
        }
    }

    for (int p = 0; p < src->n_pos; p++) {
        int32_t snid = src->po_lit[p] >> 1;
        uint8_t sinv = (uint8_t)(src->po_lit[p] & 1);
        dst->po_lit[p] = src_to_dst[snid] ^ sinv;
    }

    for (int q = 0; q < n_all; q++) {
        xorvec_free(&ready[q]);
        xorvec_free(&pending[q]);
    }
    free(ready);
    free(pending);
    free(all_ids);
    free(all_due_lev);
    free(all_done);
    for (int i = 0; i < N; i++) xorvec_free(&xexp[i]);
    free(xexp);
    free(src_to_dst);
    free(and_lev);
    free(need_xor);
}

/* ============================================================================
 * 6. Native K=6 Priority-Cut Enumeration & DP Mapper
 * ============================================================================ */

typedef struct {
    uint64_t tt;
    uint64_t sig;
    int32_t leaves[MAX_K];
    uint8_t n_leaves;
    uint8_t pad;
    int32_t depth;
    float area_flow;
} Cut;

typedef struct {
    Cut cuts[MAX_CUTS_CAP];
    int n_cuts;
} CutSet;

typedef struct {
    int32_t fi[MAX_K];
    uint64_t tt;
    uint8_t k;
} LutGate;

typedef struct {
    int n_pis;
    int n_pos;
    LutGate *luts;
    int n_luts;
    int32_t *po_lit;
    int blif_nodes;    /* exact BLIF .names count including any PO aliases/invs */
    int max_depth;
    int total_edges;
} LutNet;

static void lutnet_free(LutNet *net) {
    free(net->luts);
    free(net->po_lit);
    memset(net, 0, sizeof(*net));
}

static inline uint64_t calc_cut_sig(const int32_t *leaves, int n) {
    uint64_t s = 0;
    for (int i = 0; i < n; i++) s |= (1ULL << (leaves[i] & 63));
    return s;
}

static inline bool cut_is_subset(const Cut *a, const Cut *b) {
    if (a->n_leaves > b->n_leaves) return false;
    if ((a->sig & ~b->sig) != 0) return false;
    int i = 0, j = 0;
    while (i < a->n_leaves && j < b->n_leaves) {
        if (a->leaves[i] == b->leaves[j]) { i++; j++; }
        else if (b->leaves[j] < a->leaves[i]) j++;
        else return false;
    }
    return i == a->n_leaves;
}

static inline int merge_leaves(const int32_t *a, int na, const int32_t *b, int nb, int32_t out[MAX_K]) {
    int i = 0, j = 0, k = 0;
    while (i < na && j < nb) {
        int32_t v;
        if (a[i] < b[j]) v = a[i++];
        else if (b[j] < a[i]) v = b[j++];
        else { v = a[i++]; j++; }
        if (k >= MAX_K) return -1;
        out[k++] = v;
    }
    while (i < na) {
        if (k >= MAX_K) return -1;
        out[k++] = a[i++];
    }
    while (j < nb) {
        if (k >= MAX_K) return -1;
        out[k++] = b[j++];
    }
    return k;
}

static inline void map_leaf_positions(const int32_t *sub, int nsub, const int32_t *sup, int nsup, int pos[MAX_K]) {
    int j = 0;
    for (int i = 0; i < nsub; i++) {
        while (j < nsup && sup[j] < sub[i]) j++;
        pos[i] = j;
    }
}

static void eval_cut_metrics(Cut *c, const int32_t *arr, const float *aflow, const float *est_refs) {
    if (c->n_leaves == 0) {
        c->depth = 0;
        c->area_flow = 0.0f;
        return;
    }
    if (c->n_leaves == 1) {
        int32_t lf = c->leaves[0];
        c->depth = arr[lf];
        float er = est_refs[lf] > 1.0f ? est_refs[lf] : 1.0f;
        c->area_flow = aflow[lf] / er;
        return;
    }
    int32_t md = 0;
    float af = 1.0f;
    for (int i = 0; i < c->n_leaves; i++) {
        int32_t lf = c->leaves[i];
        if (arr[lf] > md) md = arr[lf];
        float er = est_refs[lf] > 1.0f ? est_refs[lf] : 1.0f;
        af += aflow[lf] / er;
    }
    c->depth = md + 1;
    c->area_flow = af;
}

static bool cut_better(const Cut *a, const Cut *b, bool depth_first) {
    if (depth_first) {
        if (a->depth != b->depth) return a->depth < b->depth;
        if (fabsf(a->area_flow - b->area_flow) > 1e-4f) return a->area_flow < b->area_flow;
        return a->n_leaves < b->n_leaves;
    } else {
        if (fabsf(a->area_flow - b->area_flow) > 1e-4f) return a->area_flow < b->area_flow;
        if (a->n_leaves != b->n_leaves) return a->n_leaves < b->n_leaves;
        return a->depth < b->depth;
    }
}

static void cutset_insert(CutSet *cs, const Cut *cand, int max_cuts, bool depth_first) {
    for (int i = 0; i < cs->n_cuts; i++) {
        if (cut_is_subset(&cs->cuts[i], cand)) return;
    }
    int w = 0;
    for (int i = 0; i < cs->n_cuts; i++) {
        if (!cut_is_subset(cand, &cs->cuts[i])) cs->cuts[w++] = cs->cuts[i];
    }
    cs->n_cuts = w;

    int pos = cs->n_cuts;
    while (pos > 0 && cut_better(cand, &cs->cuts[pos - 1], depth_first)) pos--;
    if (pos >= max_cuts) return;
    int lim = cs->n_cuts < max_cuts ? cs->n_cuts : max_cuts - 1;
    for (int i = lim; i > pos; i--) cs->cuts[i] = cs->cuts[i - 1];
    cs->cuts[pos] = *cand;
    if (cs->n_cuts < max_cuts) cs->n_cuts++;
}

static void enumerate_node_cuts(
    const Dag *dag,
    int32_t nid,
    const CutSet *all_cuts,
    CutSet *out_cs,
    const int32_t *arr,
    const float *aflow,
    const float *est_refs,
    int max_cuts,
    bool depth_first
) {
    const DagNode *nd = &dag->nodes[nid];
    out_cs->n_cuts = 0;

    if (nd->k == 2) {
        const CutSet *cs0 = &all_cuts[nd->fi[0]];
        const CutSet *cs1 = &all_cuts[nd->fi[1]];
        for (int i = 0; i < cs0->n_cuts; i++) {
            const Cut *c0 = &cs0->cuts[i];
            for (int j = 0; j < cs1->n_cuts; j++) {
                const Cut *c1 = &cs1->cuts[j];
                if (__builtin_popcountll(c0->sig | c1->sig) > MAX_K) continue;
                Cut cand;
                int nk = merge_leaves(c0->leaves, c0->n_leaves, c1->leaves, c1->n_leaves, cand.leaves);
                if (nk < 0) continue;
                int p0[MAX_K], p1[MAX_K];
                map_leaf_positions(c0->leaves, c0->n_leaves, cand.leaves, nk, p0);
                map_leaf_positions(c1->leaves, c1->n_leaves, cand.leaves, nk, p1);
                uint64_t g[MAX_K];
                g[0] = tt_expand(c0->tt, c0->n_leaves, p0);
                g[1] = tt_expand(c1->tt, c1->n_leaves, p1);
                uint64_t tt = compose_tt(2, nd->tt, nd->is_xor, g);
                shrink_support_inplace(cand.leaves, &nk, &tt);
                cand.n_leaves = (uint8_t)nk;
                cand.tt = tt;
                cand.sig = calc_cut_sig(cand.leaves, nk);
                eval_cut_metrics(&cand, arr, aflow, est_refs);
                cutset_insert(out_cs, &cand, max_cuts, depth_first);
            }
        }
    } else {
        {
            Cut direct;
            for (int i = 0; i < nd->k; i++) direct.leaves[i] = nd->fi[i];
            int nk = nd->k;
            uint64_t tt = nd->tt;
            shrink_support_inplace(direct.leaves, &nk, &tt);
            direct.n_leaves = (uint8_t)nk;
            direct.tt = tt;
            direct.sig = calc_cut_sig(direct.leaves, nk);
            eval_cut_metrics(&direct, arr, aflow, est_refs);
            cutset_insert(out_cs, &direct, max_cuts, depth_first);
        }

        typedef struct {
            int32_t leaves[MAX_K];
            uint64_t sig;
            uint8_t n_leaves;
            uint8_t choice[MAX_K];
        } PartialCut;

        int max_part = max_cuts * 2;
        if (max_part > 96) max_part = 96;
        PartialCut *cur = (PartialCut *)xmalloc((size_t)max_part * sizeof(PartialCut));
        PartialCut *nxt = (PartialCut *)xmalloc((size_t)max_part * sizeof(PartialCut));
        int n_cur = 0;

        const CutSet *cs0 = &all_cuts[nd->fi[0]];
        int lim0 = cs0->n_cuts < 8 ? cs0->n_cuts : 8;
        for (int i = 0; i < lim0 && n_cur < max_part; i++) {
            cur[n_cur].n_leaves = cs0->cuts[i].n_leaves;
            cur[n_cur].sig = cs0->cuts[i].sig;
            memcpy(cur[n_cur].leaves, cs0->cuts[i].leaves, sizeof(cur[n_cur].leaves));
            cur[n_cur].choice[0] = (uint8_t)i;
            n_cur++;
        }

        for (int f = 1; f < nd->k; f++) {
            const CutSet *csf = &all_cuts[nd->fi[f]];
            int limf = csf->n_cuts < 8 ? csf->n_cuts : 8;
            int n_nxt = 0;
            for (int a = 0; a < n_cur; a++) {
                for (int b = 0; b < limf; b++) {
                    const Cut *cb = &csf->cuts[b];
                    if (__builtin_popcountll(cur[a].sig | cb->sig) > MAX_K) continue;
                    int32_t merged[MAX_K];
                    int nk = merge_leaves(cur[a].leaves, cur[a].n_leaves, cb->leaves, cb->n_leaves, merged);
                    if (nk < 0) continue;
                    if (n_nxt < max_part) {
                        nxt[n_nxt].n_leaves = (uint8_t)nk;
                        nxt[n_nxt].sig = calc_cut_sig(merged, nk);
                        memcpy(nxt[n_nxt].leaves, merged, (size_t)nk * sizeof(int32_t));
                        memcpy(nxt[n_nxt].choice, cur[a].choice, (size_t)f);
                        nxt[n_nxt].choice[f] = (uint8_t)b;
                        n_nxt++;
                    }
                }
            }
            PartialCut *tmp = cur; cur = nxt; nxt = tmp;
            n_cur = n_nxt;
            if (n_cur == 0) break;
        }

        for (int p = 0; p < n_cur; p++) {
            Cut cand;
            int nk = cur[p].n_leaves;
            memcpy(cand.leaves, cur[p].leaves, (size_t)nk * sizeof(int32_t));
            uint64_t g[MAX_K];
            for (int f = 0; f < nd->k; f++) {
                const Cut *cf = &all_cuts[nd->fi[f]].cuts[cur[p].choice[f]];
                int pos[MAX_K];
                map_leaf_positions(cf->leaves, cf->n_leaves, cand.leaves, nk, pos);
                g[f] = tt_expand(cf->tt, cf->n_leaves, pos);
            }
            uint64_t tt = compose_tt(nd->k, nd->tt, nd->is_xor, g);
            shrink_support_inplace(cand.leaves, &nk, &tt);
            cand.n_leaves = (uint8_t)nk;
            cand.tt = tt;
            cand.sig = calc_cut_sig(cand.leaves, nk);
            eval_cut_metrics(&cand, arr, aflow, est_refs);
            cutset_insert(out_cs, &cand, max_cuts, depth_first);
        }
        free(cur);
        free(nxt);
    }

    if (out_cs->n_cuts < MAX_CUTS_CAP) {
        Cut unit;
        unit.n_leaves = 1;
        unit.leaves[0] = nid;
        unit.tt = VAR_MASK[0];
        unit.sig = calc_cut_sig(unit.leaves, 1);
        unit.depth = out_cs->n_cuts > 0 ? out_cs->cuts[0].depth : 1;
        unit.area_flow = out_cs->n_cuts > 0 ? out_cs->cuts[0].area_flow : 1.0f;
        out_cs->cuts[out_cs->n_cuts++] = unit;
    }
}

static int cut_deref_rec(int32_t nid, const Cut *best_cut, int *map_refs, int n_pis) {
    if (nid <= n_pis) return 0;
    const Cut *c = &best_cut[nid];
    int area = (c->n_leaves >= 2) ? 1 : 0;
    for (int i = 0; i < c->n_leaves; i++) {
        int32_t lf = c->leaves[i];
        if (lf <= n_pis) continue;
        if (--map_refs[lf] == 0) area += cut_deref_rec(lf, best_cut, map_refs, n_pis);
    }
    return area;
}

static int cut_ref_rec(int32_t nid, const Cut *best_cut, int *map_refs, int n_pis) {
    if (nid <= n_pis) return 0;
    const Cut *c = &best_cut[nid];
    int area = (c->n_leaves >= 2) ? 1 : 0;
    for (int i = 0; i < c->n_leaves; i++) {
        int32_t lf = c->leaves[i];
        if (lf <= n_pis) continue;
        if (map_refs[lf]++ == 0) area += cut_ref_rec(lf, best_cut, map_refs, n_pis);
    }
    return area;
}

static int eval_cut_exact_area(const Cut *c, const Cut *best_cut, int *map_refs, int n_pis) {
    if (c->n_leaves == 0) return 0;
    int area = (c->n_leaves >= 2) ? 1 : 0;
    for (int i = 0; i < c->n_leaves; i++) {
        int32_t lf = c->leaves[i];
        if (lf <= n_pis) continue;
        if (map_refs[lf]++ == 0) area += cut_ref_rec(lf, best_cut, map_refs, n_pis);
    }
    for (int i = 0; i < c->n_leaves; i++) {
        int32_t lf = c->leaves[i];
        if (lf <= n_pis) continue;
        if (--map_refs[lf] == 0) cut_deref_rec(lf, best_cut, map_refs, n_pis);
    }
    return area;
}

static void compute_required_times(
    const Dag *dag,
    const Cut *best_cut,
    const int *map_refs,
    int32_t *req,
    int32_t global_limit
) {
    int N = dag->n_nodes;
    for (int i = 0; i < N; i++) req[i] = INF_DEPTH;
    for (int p = 0; p < dag->n_pos; p++) {
        int32_t u = dag->po_lit[p] >> 1;
        if (global_limit < req[u]) req[u] = global_limit;
    }
    for (int i = N - 1; i > dag->n_pis; i--) {
        if (map_refs[i] == 0 || req[i] >= INF_DEPTH) continue;
        const Cut *c = &best_cut[i];
        int32_t child_req = (c->n_leaves >= 2) ? (req[i] - 1) : req[i];
        for (int j = 0; j < c->n_leaves; j++) {
            int32_t lf = c->leaves[j];
            if (child_req < req[lf]) req[lf] = child_req;
        }
    }
}

/* Push PO inversions directly into driving LUTs (flipping LUT TT & consumer pins)
 * so ZERO extra inverter/duplicate LUTs are emitted for single-polarity POs! */
static void lutnet_push_po_polarities(LutNet *net) {
    int base = 1 + net->n_pis;
    int N = net->n_luts;
    if (N == 0) return;

    int *pos_cnt = (int *)xcalloc((size_t)N, sizeof(int));
    int *neg_cnt = (int *)xcalloc((size_t)N, sizeof(int));
    for (int p = 0; p < net->n_pos; p++) {
        int32_t w = net->po_lit[p] >> 1;
        if (w >= base) {
            if (net->po_lit[p] & 1) neg_cnt[w - base]++;
            else pos_cnt[w - base]++;
        }
    }

    for (int i = 0; i < N; i++) {
        if (neg_cnt[i] > 0 && pos_cnt[i] == 0) {
            /* Flip LUT i's TT and invert its pin in all downstream LUTs & POs! */
            net->luts[i].tt = ~net->luts[i].tt;
            int32_t w = base + i;
            for (int v = i + 1; v < N; v++) {
                LutGate *gv = &net->luts[v];
                for (int j = 0; j < gv->k; j++) {
                    if (gv->fi[j] == w) {
                        gv->tt = tt_flip_var(gv->tt, j);
                    }
                }
            }
            for (int p = 0; p < net->n_pos; p++) {
                if ((net->po_lit[p] >> 1) == w) net->po_lit[p] ^= 1;
            }
        }
    }

    free(pos_cnt);
    free(neg_cnt);
}

static void lutnet_compute_stats(LutNet *net) {
    int base = 1 + net->n_pis;
    int *arr = (int *)xcalloc((size_t)(base + net->n_luts), sizeof(int));
    int edges = 0;
    for (int i = 0; i < net->n_luts; i++) {
        const LutGate *g = &net->luts[i];
        edges += g->k;
        int md = 0;
        for (int j = 0; j < g->k; j++) {
            if (arr[g->fi[j]] > md) md = arr[g->fi[j]];
        }
        arr[base + i] = md + 1;
    }
    int max_d = 0;
    int extra_nodes = 0;
    bool *lut_claimed = (bool *)xcalloc((size_t)(net->n_luts ? net->n_luts : 1), sizeof(bool));
    for (int p = 0; p < net->n_pos; p++) {
        int32_t w = net->po_lit[p] >> 1;
        uint8_t inv = (uint8_t)(net->po_lit[p] & 1);
        int d = arr[w];
        if (w == 0) {
            extra_nodes++;
        } else if (w < base) {
            if (inv) { extra_nodes++; if (d + 1 > max_d) max_d = d + 1; }
        } else {
            int li = w - base;
            if (!lut_claimed[li] && inv == 0) {
                lut_claimed[li] = true;
            } else if (inv == 1) {
                extra_nodes++;
            }
        }
        if (d > max_d) max_d = d;
    }
    net->blif_nodes = net->n_luts + extra_nodes;
    net->max_depth = max_d;
    net->total_edges = edges;
    free(arr);
    free(lut_claimed);
}

static void extract_lutnet(const Dag *dag, const Cut *best_cut, LutNet *net) {
    int N = dag->n_nodes;
    int n_pis = dag->n_pis;
    int base = 1 + n_pis;

    bool *live = (bool *)xcalloc((size_t)N, sizeof(bool));
    for (int p = 0; p < dag->n_pos; p++) {
        int32_t u = dag->po_lit[p] >> 1;
        if (u > n_pis) live[u] = true;
    }
    for (int i = N - 1; i > n_pis; i--) {
        if (!live[i]) continue;
        const Cut *c = &best_cut[i];
        for (int j = 0; j < c->n_leaves; j++) {
            if (c->leaves[j] > n_pis) live[c->leaves[j]] = true;
        }
    }

    int32_t *node_to_lit = (int32_t *)xmalloc((size_t)N * sizeof(int32_t));
    node_to_lit[0] = 0;
    for (int i = 1; i <= n_pis; i++) node_to_lit[i] = (i << 1);

    int cap_luts = 64, n_luts = 0;
    LutGate *luts = (LutGate *)xmalloc((size_t)cap_luts * sizeof(LutGate));

    for (int i = 1 + n_pis; i < N; i++) {
        if (!live[i]) continue;
        const Cut *c = &best_cut[i];
        int k = c->n_leaves;
        uint64_t tt = c->tt;
        int32_t flits[MAX_K];
        for (int j = 0; j < k; j++) flits[j] = node_to_lit[c->leaves[j]];

        int32_t leaves[MAX_K];
        int nk = 0;
        for (int j = 0; j < k; j++) {
            int32_t w = flits[j] >> 1;
            int inv = flits[j] & 1;
            if (w == 0) {
                uint64_t m = VAR_MASK[nk];
                int s = 1 << nk;
                if (inv) tt = ((tt & m) >> s) | (tt & m);
                else tt = (tt & ~m) | ((tt & ~m) << s);
                tt = tt_drop_vacuous_var(tt, nk);
            } else {
                if (inv) tt = tt_flip_var(tt, nk);
                leaves[nk++] = w;
            }
        }
        uint8_t out_inv = canonicalize_gate(leaves, &nk, &tt);
        if (nk == 0) {
            node_to_lit[i] = out_inv;
        } else if (nk == 1) {
            node_to_lit[i] = (leaves[0] << 1) | out_inv;
        } else {
            if (n_luts >= cap_luts) {
                cap_luts *= 2;
                luts = (LutGate *)xrealloc(luts, (size_t)cap_luts * sizeof(LutGate));
            }
            luts[n_luts].k = (uint8_t)nk;
            luts[n_luts].tt = tt;
            for (int j = 0; j < nk; j++) luts[n_luts].fi[j] = leaves[j];
            node_to_lit[i] = ((base + n_luts) << 1) | out_inv;
            n_luts++;
        }
    }

    net->n_pis = n_pis;
    net->n_pos = dag->n_pos;
    net->n_luts = n_luts;
    net->luts = luts;
    net->po_lit = (int32_t *)xmalloc((size_t)(dag->n_pos ? dag->n_pos : 1) * sizeof(int32_t));
    for (int p = 0; p < dag->n_pos; p++) {
        int32_t snid = dag->po_lit[p] >> 1;
        uint8_t sinv = (uint8_t)(dag->po_lit[p] & 1);
        net->po_lit[p] = node_to_lit[snid] ^ sinv;
    }

    free(live);
    free(node_to_lit);
    lutnet_compute_stats(net);
}

/* ============================================================================
 * 7. Post-Mapping LUT-6 Compaction (Zero Strash!): CSE + Fanout Collapse
 * ============================================================================ */

static bool lutnet_cse_sweep(LutNet *net) {
    int base = 1 + net->n_pis;
    int old_n = net->n_luts;
    if (old_n == 0) return false;

    int32_t *remap = (int32_t *)xmalloc((size_t)(base + old_n) * sizeof(int32_t));
    for (int i = 0; i < base; i++) remap[i] = (i << 1);

    size_t hcap = 64;
    while (hcap < (size_t)(old_n * 4 + 16)) hcap <<= 1;
    HashSlot *htab = (HashSlot *)xcalloc(hcap, sizeof(HashSlot));

    LutGate *nluts = (LutGate *)xmalloc((size_t)old_n * sizeof(LutGate));
    int nn = 0;

    for (int i = 0; i < old_n; i++) {
        const LutGate *g = &net->luts[i];
        int32_t leaves[MAX_K];
        int nk = 0;
        uint64_t tt = g->tt;
        for (int j = 0; j < g->k; j++) {
            int32_t rlit = remap[g->fi[j]];
            int32_t rw = rlit >> 1;
            int rinv = rlit & 1;
            if (rw == 0) {
                uint64_t m = VAR_MASK[nk];
                int s = 1 << nk;
                if (rinv) tt = ((tt & m) >> s) | (tt & m);
                else tt = (tt & ~m) | ((tt & ~m) << s);
                tt = tt_drop_vacuous_var(tt, nk);
            } else {
                if (rinv) tt = tt_flip_var(tt, nk);
                leaves[nk++] = rw;
            }
        }
        uint8_t out_inv = canonicalize_gate(leaves, &nk, &tt);
        if (nk == 0) {
            remap[base + i] = out_inv;
            continue;
        }
        if (nk == 1) {
            remap[base + i] = (leaves[0] << 1) | out_inv;
            continue;
        }
        uint64_t kh = hash_gate_key(nk, leaves, tt);
        size_t idx = (size_t)(kh & (hcap - 1));
        int found = -1;
        while (htab[idx].used) {
            int ci = htab[idx].node_id;
            if (nluts[ci].k == nk && nluts[ci].tt == tt &&
                memcmp(nluts[ci].fi, leaves, (size_t)nk * sizeof(int32_t)) == 0) {
                found = ci;
                break;
            }
            idx = (idx + 1) & (hcap - 1);
        }
        if (found >= 0) {
            remap[base + i] = ((base + found) << 1) | out_inv;
        } else {
            nluts[nn].k = (uint8_t)nk;
            nluts[nn].tt = tt;
            for (int j = 0; j < nk; j++) nluts[nn].fi[j] = leaves[j];
            htab[idx].used = true;
            htab[idx].key_hash = kh;
            htab[idx].node_id = nn;
            remap[base + i] = ((base + nn) << 1) | out_inv;
            nn++;
        }
    }

    int32_t *new_po = (int32_t *)xmalloc((size_t)(net->n_pos ? net->n_pos : 1) * sizeof(int32_t));
    for (int p = 0; p < net->n_pos; p++) {
        int32_t w = net->po_lit[p] >> 1;
        uint8_t inv = (uint8_t)(net->po_lit[p] & 1);
        new_po[p] = remap[w] ^ inv;
    }

    bool *live = (bool *)xcalloc((size_t)nn, sizeof(bool));
    for (int p = 0; p < net->n_pos; p++) {
        int32_t w = new_po[p] >> 1;
        if (w >= base) live[w - base] = true;
    }
    for (int i = nn - 1; i >= 0; i--) {
        if (!live[i]) continue;
        for (int j = 0; j < nluts[i].k; j++) {
            int32_t w = nluts[i].fi[j];
            if (w >= base) live[w - base] = true;
        }
    }

    int32_t *pack = (int32_t *)xmalloc((size_t)(base + nn) * sizeof(int32_t));
    for (int i = 0; i < base; i++) pack[i] = i;
    int fn = 0;
    for (int i = 0; i < nn; i++) {
        if (!live[i]) continue;
        nluts[fn] = nluts[i];
        for (int j = 0; j < nluts[fn].k; j++) nluts[fn].fi[j] = pack[nluts[fn].fi[j]];
        pack[base + i] = base + fn;
        fn++;
    }
    for (int p = 0; p < net->n_pos; p++) {
        int32_t w = new_po[p] >> 1;
        uint8_t inv = (uint8_t)(new_po[p] & 1);
        new_po[p] = (pack[w] << 1) | inv;
    }

    bool changed = (fn < old_n);
    free(net->luts);
    free(net->po_lit);
    net->luts = nluts;
    net->n_luts = fn;
    net->po_lit = new_po;

    free(remap);
    free(htab);
    free(live);
    free(pack);
    lutnet_compute_stats(net);
    return changed;
}

static bool lutnet_collapse_pass(LutNet *net) {
    int base = 1 + net->n_pis;
    int N = net->n_luts;
    if (N == 0) return false;

    bool *is_po = (bool *)xcalloc((size_t)N, sizeof(bool));
    for (int p = 0; p < net->n_pos; p++) {
        int32_t w = net->po_lit[p] >> 1;
        if (w >= base) is_po[w - base] = true;
    }

    int *fo_cnt = (int *)xcalloc((size_t)N, sizeof(int));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < net->luts[i].k; j++) {
            int32_t w = net->luts[i].fi[j];
            if (w >= base) fo_cnt[w - base]++;
        }
    }
    int *fo_off = (int *)xmalloc((size_t)(N + 1) * sizeof(int));
    fo_off[0] = 0;
    for (int i = 0; i < N; i++) fo_off[i + 1] = fo_off[i] + fo_cnt[i];
    int *fo_list = (int *)xmalloc((size_t)(fo_off[N] ? fo_off[N] : 1) * sizeof(int));
    int *fo_cur = (int *)xcalloc((size_t)N, sizeof(int));
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < net->luts[i].k; j++) {
            int32_t w = net->luts[i].fi[j];
            if (w >= base) {
                int u = w - base;
                fo_list[fo_off[u] + fo_cur[u]++] = i;
            }
        }
    }
    free(fo_cur);

    bool any_collapsed = false;

    for (int u = 0; u < N; u++) {
        if (is_po[u] || fo_cnt[u] == 0) continue;
        const LutGate *gu = &net->luts[u];
        int32_t u_wire = base + u;

        bool ok = true;
        for (int fi = fo_off[u]; fi < fo_off[u + 1]; fi++) {
            int v = fo_list[fi];
            const LutGate *gv = &net->luts[v];
            int32_t rest[MAX_K];
            int nr = 0;
            for (int j = 0; j < gv->k; j++) {
                if (gv->fi[j] != u_wire) rest[nr++] = gv->fi[j];
            }
            int32_t merged[MAX_K];
            if (merge_leaves(rest, nr, gu->fi, gu->k, merged) < 0) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;

        for (int fi = fo_off[u]; fi < fo_off[u + 1]; fi++) {
            int v = fo_list[fi];
            LutGate *gv = &net->luts[v];
            int32_t rest[MAX_K];
            int nr = 0;
            int u_pin = -1;
            for (int j = 0; j < gv->k; j++) {
                if (gv->fi[j] == u_wire) u_pin = j;
                else rest[nr++] = gv->fi[j];
            }
            if (u_pin < 0) continue;

            int32_t merged[MAX_K];
            int nk = merge_leaves(rest, nr, gu->fi, gu->k, merged);
            int pos_u[MAX_K];
            map_leaf_positions(gu->fi, gu->k, merged, nk, pos_u);
            uint64_t g_arr[MAX_K];
            for (int j = 0; j < gv->k; j++) {
                if (j == u_pin) {
                    g_arr[j] = tt_expand(gu->tt, gu->k, pos_u);
                } else {
                    int p = 0;
                    while (merged[p] != gv->fi[j]) p++;
                    g_arr[j] = VAR_MASK[p];
                }
            }
            uint64_t ntt = compose_tt(gv->k, gv->tt, false, g_arr);
            shrink_support_inplace(merged, &nk, &ntt);
            gv->k = (uint8_t)nk;
            gv->tt = ntt;
            for (int j = 0; j < nk; j++) gv->fi[j] = merged[j];
        }
        any_collapsed = true;
        break;
    }

    free(is_po);
    free(fo_cnt);
    free(fo_off);
    free(fo_list);

    if (any_collapsed) lutnet_cse_sweep(net);
    return any_collapsed;
}

static void lutnet_compact(LutNet *net) {
    lutnet_cse_sweep(net);
    int guard = 0;
    while (guard++ < 512) {
        bool c1 = lutnet_collapse_pass(net);
        bool c2 = lutnet_cse_sweep(net);
        if (!c1 && !c2) break;
    }
    lutnet_push_po_polarities(net);
    lutnet_compute_stats(net);
}

static void map_dag_to_lutnet(
    const Dag *dag,
    int max_cuts,
    int exact_rounds,
    bool delay_constrained,
    int depth_slack,
    bool depth_first_cuts,
    LutNet *out_net
) {
    int N = dag->n_nodes;
    int n_pis = dag->n_pis;

    CutSet *all_cuts = (CutSet *)xcalloc((size_t)N, sizeof(CutSet));
    Cut *best_cut = (Cut *)xcalloc((size_t)N, sizeof(Cut));
    int32_t *arr = (int32_t *)xcalloc((size_t)N, sizeof(int32_t));
    int32_t *req = (int32_t *)xmalloc((size_t)N * sizeof(int32_t));
    float *aflow = (float *)xcalloc((size_t)N, sizeof(float));
    float *est_refs = (float *)xmalloc((size_t)N * sizeof(float));
    int *map_refs = (int *)xcalloc((size_t)N, sizeof(int));

    int *raw_fo = (int *)xcalloc((size_t)N, sizeof(int));
    for (int i = 1 + n_pis; i < N; i++) {
        for (int j = 0; j < dag->nodes[i].k; j++) raw_fo[dag->nodes[i].fi[j]]++;
    }
    for (int p = 0; p < dag->n_pos; p++) raw_fo[dag->po_lit[p] >> 1]++;
    for (int i = 0; i < N; i++) {
        est_refs[i] = raw_fo[i] > 1 ? (float)raw_fo[i] : 1.0f;
        req[i] = INF_DEPTH;
    }

    all_cuts[0].n_cuts = 1;
    all_cuts[0].cuts[0].n_leaves = 0;
    all_cuts[0].cuts[0].tt = 0;
    all_cuts[0].cuts[0].sig = 0;
    all_cuts[0].cuts[0].depth = 0;
    all_cuts[0].cuts[0].area_flow = 0.0f;
    best_cut[0] = all_cuts[0].cuts[0];

    for (int i = 1; i <= n_pis; i++) {
        all_cuts[i].n_cuts = 1;
        all_cuts[i].cuts[0].n_leaves = 1;
        all_cuts[i].cuts[0].leaves[0] = i;
        all_cuts[i].cuts[0].tt = VAR_MASK[0];
        all_cuts[i].cuts[0].sig = calc_cut_sig(all_cuts[i].cuts[0].leaves, 1);
        all_cuts[i].cuts[0].depth = 0;
        all_cuts[i].cuts[0].area_flow = 0.0f;
        best_cut[i] = all_cuts[i].cuts[0];
    }

    for (int i = 1 + n_pis; i < N; i++) {
        enumerate_node_cuts(dag, i, all_cuts, &all_cuts[i], arr, aflow, est_refs, max_cuts, depth_first_cuts);
        best_cut[i] = all_cuts[i].cuts[0];
        arr[i] = best_cut[i].depth;
        aflow[i] = best_cut[i].area_flow;
        int last = all_cuts[i].n_cuts - 1;
        if (last >= 0 && all_cuts[i].cuts[last].n_leaves == 1 && all_cuts[i].cuts[last].leaves[0] == i) {
            all_cuts[i].cuts[last].depth = arr[i];
            all_cuts[i].cuts[last].area_flow = aflow[i];
        }
    }

    int32_t min_global_depth = 0;
    for (int p = 0; p < dag->n_pos; p++) {
        int32_t u = dag->po_lit[p] >> 1;
        if (arr[u] > min_global_depth) min_global_depth = arr[u];
        if (u > n_pis) {
            if (map_refs[u]++ == 0) cut_ref_rec(u, best_cut, map_refs, n_pis);
        }
    }

    int32_t global_req = delay_constrained ? (min_global_depth + depth_slack) : INF_DEPTH;

    for (int af_pass = 0; af_pass < 2; af_pass++) {
        compute_required_times(dag, best_cut, map_refs, req, global_req);
        for (int i = 0; i < N; i++) {
            float mr = (float)map_refs[i];
            est_refs[i] = 0.5f * est_refs[i] + 0.5f * (mr > 1.0f ? mr : 1.0f);
        }
        for (int i = 1 + n_pis; i < N; i++) {
            enumerate_node_cuts(dag, i, all_cuts, &all_cuts[i], arr, aflow, est_refs, max_cuts, false);
            int best_idx = 0;
            bool found_feas = false;
            int n_cands = all_cuts[i].n_cuts;
            if (n_cands > 1 && all_cuts[i].cuts[n_cands - 1].n_leaves == 1 &&
                all_cuts[i].cuts[n_cands - 1].leaves[0] == i) {
                n_cands--;
            }
            for (int c = 0; c < n_cands; c++) {
                Cut *ct = &all_cuts[i].cuts[c];
                eval_cut_metrics(ct, arr, aflow, est_refs);
                bool feas = (ct->depth <= req[i]);
                if (!found_feas) {
                    if (feas || ct->depth < all_cuts[i].cuts[best_idx].depth) {
                        best_idx = c;
                        if (feas) found_feas = true;
                    }
                } else if (feas) {
                    if (cut_better(ct, &all_cuts[i].cuts[best_idx], false)) {
                        best_idx = c;
                    }
                }
            }
            best_cut[i] = all_cuts[i].cuts[best_idx];
            arr[i] = best_cut[i].depth;
            aflow[i] = best_cut[i].area_flow;
            int last = all_cuts[i].n_cuts - 1;
            if (last >= 0 && all_cuts[i].cuts[last].n_leaves == 1 && all_cuts[i].cuts[last].leaves[0] == i) {
                all_cuts[i].cuts[last].depth = arr[i];
                all_cuts[i].cuts[last].area_flow = aflow[i];
            }
        }
        memset(map_refs, 0, (size_t)N * sizeof(int));
        for (int p = 0; p < dag->n_pos; p++) {
            int32_t u = dag->po_lit[p] >> 1;
            if (u > n_pis && map_refs[u]++ == 0) cut_ref_rec(u, best_cut, map_refs, n_pis);
        }
    }

    for (int er = 0; er < exact_rounds; er++) {
        compute_required_times(dag, best_cut, map_refs, req, global_req);
        for (int i = 1 + n_pis; i < N; i++) {
            int n_cands = all_cuts[i].n_cuts;
            if (n_cands > 1 && all_cuts[i].cuts[n_cands - 1].n_leaves == 1 &&
                all_cuts[i].cuts[n_cands - 1].leaves[0] == i) {
                n_cands--;
            }
            if (n_cands == 0) continue;

            bool was_mapped = (map_refs[i] > 0);
            if (was_mapped) cut_deref_rec(i, best_cut, map_refs, n_pis);

            int best_idx = 0;
            int best_exact = INF_DEPTH;
            int best_edges = INF_DEPTH;
            int best_dep = INF_DEPTH;

            for (int c = 0; c < n_cands; c++) {
                Cut *ct = &all_cuts[i].cuts[c];
                int32_t md = 0;
                for (int j = 0; j < ct->n_leaves; j++) {
                    if (arr[ct->leaves[j]] > md) md = arr[ct->leaves[j]];
                }
                int dep = (ct->n_leaves >= 2) ? (md + 1) : (ct->n_leaves == 1 ? md : 0);
                ct->depth = dep;
                if (dep > req[i] && best_exact < INF_DEPTH) continue;

                int ex = eval_cut_exact_area(ct, best_cut, map_refs, n_pis);
                int ed = ct->n_leaves;
                bool better = false;
                if (best_exact == INF_DEPTH) {
                    better = true;
                } else if (dep <= req[i] && best_dep > req[i]) {
                    better = true;
                } else if ((dep <= req[i]) == (best_dep <= req[i])) {
                    if (ex != best_exact) better = (ex < best_exact);
                    else if (ed != best_edges) better = (ed < best_edges);
                    else if (dep != best_dep) better = (dep < best_dep);
                }
                if (better) {
                    best_idx = c;
                    best_exact = ex;
                    best_edges = ed;
                    best_dep = dep;
                }
            }
            best_cut[i] = all_cuts[i].cuts[best_idx];
            arr[i] = best_cut[i].depth;
            if (was_mapped) cut_ref_rec(i, best_cut, map_refs, n_pis);
        }
    }

    extract_lutnet(dag, best_cut, out_net);
    lutnet_compact(out_net);

    free(all_cuts);
    free(best_cut);
    free(arr);
    free(req);
    free(aflow);
    free(est_refs);
    free(map_refs);
    free(raw_fo);
}

/* ============================================================================
 * 8. Built-in Exact / Bit-Parallel Equivalence Self-Check
 * ============================================================================ */

static uint64_t eval_gate_words(int k, uint64_t tt, const uint64_t vals[MAX_K]) {
    if (k == 0) return (tt & 1ULL) ? ~0ULL : 0ULL;
    if (k == 1) return ((tt & 1ULL) ? ~vals[0] : 0ULL) | (((tt >> 1) & 1ULL) ? vals[0] : 0ULL);
    if (k == 2) {
        if (tt == 0x8888888888888888ULL) return vals[0] & vals[1];
        if (tt == 0x6666666666666666ULL) return vals[0] ^ vals[1];
        if (tt == 0xEEEEEEEEEEEEEEEEULL) return vals[0] | vals[1];
    }
    uint64_t out = 0;
    int n_min = 1 << k;
    for (int m = 0; m < n_min; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        uint64_t term = ~0ULL;
        for (int i = 0; i < k; i++) {
            term &= ((m >> i) & 1) ? vals[i] : ~vals[i];
        }
        out |= term;
    }
    return out;
}

static bool verify_equiv(const Dag *orig, const LutNet *net) {
    int n_pis = orig->n_pis;
    int n_pos = orig->n_pos;
    if (n_pis != net->n_pis || n_pos != net->n_pos) return false;

    uint64_t *dval = (uint64_t *)xmalloc((size_t)orig->n_nodes * sizeof(uint64_t));
    uint64_t *lval = (uint64_t *)xmalloc((size_t)(1 + n_pis + net->n_luts) * sizeof(uint64_t));

    int n_chunks = (n_pis <= 12) ? ((1 << n_pis) + 63) / 64 : 64;
    if (n_chunks < 1) n_chunks = 1;
    uint64_t rng = 0x20261226cafeULL;

    bool ok = true;
    for (int ch = 0; ch < n_chunks && ok; ch++) {
        dval[0] = 0;
        lval[0] = 0;
        uint64_t valid_mask = ~0ULL;
        if (n_pis <= 12) {
            int start = ch * 64;
            int total = 1 << n_pis;
            if (start + 64 > total) {
                int rem = total - start;
                valid_mask = (rem >= 64) ? ~0ULL : ((1ULL << rem) - 1ULL);
            }
            for (int i = 0; i < n_pis; i++) {
                uint64_t w = 0;
                for (int b = 0; b < 64; b++) {
                    if (((start + b) >> i) & 1) w |= (1ULL << b);
                }
                dval[1 + i] = w;
                lval[1 + i] = w;
            }
        } else {
            for (int i = 0; i < n_pis; i++) {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                dval[1 + i] = rng;
                lval[1 + i] = rng;
            }
        }

        for (int i = 1 + n_pis; i < orig->n_nodes; i++) {
            const DagNode *nd = &orig->nodes[i];
            uint64_t fv[MAX_K];
            for (int j = 0; j < nd->k; j++) fv[j] = dval[nd->fi[j]];
            dval[i] = eval_gate_words(nd->k, nd->tt, fv);
        }
        int base = 1 + n_pis;
        for (int i = 0; i < net->n_luts; i++) {
            const LutGate *g = &net->luts[i];
            uint64_t fv[MAX_K];
            for (int j = 0; j < g->k; j++) fv[j] = lval[g->fi[j]];
            lval[base + i] = eval_gate_words(g->k, g->tt, fv);
        }
        for (int p = 0; p < n_pos; p++) {
            uint64_t v1 = dval[orig->po_lit[p] >> 1];
            if (orig->po_lit[p] & 1) v1 = ~v1;
            uint64_t v2 = lval[net->po_lit[p] >> 1];
            if (net->po_lit[p] & 1) v2 = ~v2;
            if (((v1 ^ v2) & valid_mask) != 0) {
                ok = false;
                break;
            }
        }
    }

    free(dval);
    free(lval);
    return ok;
}

/* ============================================================================
 * 9. BLIF Writer
 * ============================================================================ */

static void write_tt_cubes(FILE *fp, int k, uint64_t tt) {
    int n_min = 1 << k;
    int ones = 0;
    for (int m = 0; m < n_min; m++) {
        if ((tt >> m) & 1ULL) ones++;
    }
    if (ones == 0) return;
    if (ones == n_min) {
        for (int i = 0; i < k; i++) fputc('-', fp);
        fputs(" 1\n", fp);
        return;
    }
    char pat[MAX_K + 1];
    pat[k] = '\0';
    for (int m = 0; m < n_min; m++) {
        if (!((tt >> m) & 1ULL)) continue;
        for (int i = 0; i < k; i++) pat[i] = ((m >> i) & 1) ? '1' : '0';
        fprintf(fp, "%s 1\n", pat);
    }
}

static bool write_lutnet_blif(const char *path, const RawBlif *rb, const LutNet *net) {
    FILE *fp = fopen(path, "w");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot write BLIF file: %s\n", path);
        return false;
    }

    fprintf(fp, ".model %s\n", rb->model_name);
    fprintf(fp, ".inputs");
    for (int i = 0; i < rb->n_pis; i++) fprintf(fp, " %s", rb->names[rb->pis[i]]);
    fprintf(fp, "\n.outputs");
    for (int i = 0; i < rb->n_pos; i++) fprintf(fp, " %s", rb->names[rb->pos[i]]);
    fprintf(fp, "\n");

    int base = 1 + net->n_pis;
    int total_wires = base + net->n_luts;

    char **wire_names = (char **)xcalloc((size_t)total_wires, sizeof(char *));
    bool *po_handled = (bool *)xcalloc((size_t)(net->n_pos ? net->n_pos : 1), sizeof(bool));

    for (int i = 0; i < net->n_pis; i++) {
        wire_names[1 + i] = xstrdup(rb->names[rb->pis[i]]);
    }

    for (int p = 0; p < net->n_pos; p++) {
        int32_t w = net->po_lit[p] >> 1;
        uint8_t inv = (uint8_t)(net->po_lit[p] & 1);
        if (w < base || inv != 0) continue;
        if (wire_names[w] != NULL) continue;
        const char *pname = rb->names[rb->pos[p]];
        bool collides_pi = false;
        for (int i = 0; i < net->n_pis; i++) {
            if (strcmp(pname, rb->names[rb->pis[i]]) == 0) { collides_pi = true; break; }
        }
        if (collides_pi) continue;
        wire_names[w] = xstrdup(pname);
        po_handled[p] = true;
    }

    for (int i = 0; i < net->n_luts; i++) {
        if (!wire_names[base + i]) {
            char tmp[64];
            snprintf(tmp, sizeof(tmp), "_xl6_%d", i);
            wire_names[base + i] = xstrdup(tmp);
        }
    }

    for (int i = 0; i < net->n_luts; i++) {
        const LutGate *g = &net->luts[i];
        fprintf(fp, ".names");
        for (int j = 0; j < g->k; j++) fprintf(fp, " %s", wire_names[g->fi[j]]);
        fprintf(fp, " %s\n", wire_names[base + i]);
        write_tt_cubes(fp, g->k, g->tt);
    }

    for (int p = 0; p < net->n_pos; p++) {
        if (po_handled[p]) continue;
        const char *pname = rb->names[rb->pos[p]];
        int32_t w = net->po_lit[p] >> 1;
        uint8_t inv = (uint8_t)(net->po_lit[p] & 1);
        if (w == 0) {
            fprintf(fp, ".names %s\n", pname);
            if (inv) fprintf(fp, "1\n");
        } else if (w < base) {
            if (inv == 0 && strcmp(wire_names[w], pname) == 0) continue;
            fprintf(fp, ".names %s %s\n", wire_names[w], pname);
            fprintf(fp, "%d 1\n", inv ? 0 : 1);
        } else {
            int li = w - base;
            if (inv == 1) {
                const LutGate *g = &net->luts[li];
                fprintf(fp, ".names");
                for (int j = 0; j < g->k; j++) fprintf(fp, " %s", wire_names[g->fi[j]]);
                fprintf(fp, " %s\n", pname);
                write_tt_cubes(fp, g->k, ~g->tt);
            } else {
                fprintf(fp, ".names %s %s\n1 1\n", wire_names[w], pname);
            }
        }
    }

    fprintf(fp, ".end\n");
    fclose(fp);

    for (int i = 0; i < total_wires; i++) free(wire_names[i]);
    free(wire_names);
    free(po_handled);
    return true;
}

/* ============================================================================
 * 10. Portfolio Objective Comparison & Main Entry
 * ============================================================================ */

typedef enum {
    OBJ_AREA = 0,
    OBJ_DEPTH = 1,
    OBJ_BALANCED = 2
} ObjectiveMode;

static bool lutnet_is_better(const LutNet *cand, const LutNet *best, ObjectiveMode obj) {
    if (obj == OBJ_DEPTH) {
        if (cand->max_depth != best->max_depth) return cand->max_depth < best->max_depth;
        if (cand->blif_nodes != best->blif_nodes) return cand->blif_nodes < best->blif_nodes;
        return cand->total_edges < best->total_edges;
    } else if (obj == OBJ_BALANCED) {
        int sc_c = cand->blif_nodes * 4 + cand->max_depth * 3;
        int sc_b = best->blif_nodes * 4 + best->max_depth * 3;
        if (sc_c != sc_b) return sc_c < sc_b;
        if (cand->blif_nodes != best->blif_nodes) return cand->blif_nodes < best->blif_nodes;
        return cand->max_depth < best->max_depth;
    } else {
        if (cand->blif_nodes != best->blif_nodes) return cand->blif_nodes < best->blif_nodes;
        if (cand->max_depth != best->max_depth) return cand->max_depth < best->max_depth;
        return cand->total_edges < best->total_edges;
    }
}

static double now_ms_c11(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --in <in.blif> --out <out.blif> [options]\n"
            "   or: %s <in.blif> <out.blif> [options]\n"
            "   or: %s --self-test\n"
            "Options:\n"
            "  --in <path>                      Input BLIF file\n"
            "  --out <path>                     Output LUT-6 BLIF file\n"
            "  --mode area|size|depth|balanced  Mapping objective (default: area)\n"
            "  --cuts N                         Priority cuts per node (default: 24, max: %d)\n"
            "  --rounds N                       Exact-area MFFC rounds (default: 4)\n"
            "  --no-xor-opt                     Disable XOR-cone restructuring variants\n"
            "  --json-stats <path>              Write JSON mapping statistics\n"
            "  --self-test                      Run built-in equivalence & compaction self-tests\n"
            "  --quiet                          Minimal stdout logging\n",
            prog, prog, prog, MAX_CUTS_CAP);
}

static void raw_add_gate_simple(RawBlif *rb, const char **ins, int n_ins,
                                const char *out_name, const char **cubes, int n_cubes) {
    int32_t fi_ids[MAX_K];
    for (int i = 0; i < n_ins; i++) fi_ids[i] = raw_intern(rb, ins[i]);
    int32_t oid = raw_intern(rb, out_name);
    RawGate *g = &rb->gates[oid];
    g->defined = true;
    g->n_fi = n_ins;
    g->fis = (int32_t *)xmalloc((size_t)(n_ins > 0 ? n_ins : 1) * sizeof(int32_t));
    for (int i = 0; i < n_ins; i++) g->fis[i] = fi_ids[i];
    g->n_cubes = n_cubes;
    g->cubes = (char **)xmalloc((size_t)(n_cubes > 0 ? n_cubes : 1) * sizeof(char *));
    g->cube_outs = (char *)xmalloc((size_t)(n_cubes > 0 ? n_cubes : 1));
    uint64_t tt = 0ULL;
    for (int c = 0; c < n_cubes; c++) {
        g->cubes[c] = xstrdup(cubes[c]);
        g->cube_outs[c] = '1';
        int rows = 1 << n_ins;
        for (int m = 0; m < rows; m++) {
            bool match = true;
            for (int j = 0; j < n_ins; j++) {
                char ch = cubes[c][j];
                if (ch == '0' && ((m >> j) & 1)) { match = false; break; }
                if (ch == '1' && !((m >> j) & 1)) { match = false; break; }
            }
            if (match) tt |= (1ULL << m);
        }
    }
    g->tt = tt;
}

static void raw_init_basic(RawBlif *rb, const char *model,
                           const char **pis, int n_pis,
                           const char **pos, int n_pos) {
    memset(rb, 0, sizeof(*rb));
    rb->model_name = xstrdup(model);
    strmap_init(&rb->name_to_id, 64);
    rb->n_pis = n_pis;
    rb->pis = (int32_t *)xmalloc((size_t)(n_pis > 0 ? n_pis : 1) * sizeof(int32_t));
    for (int i = 0; i < n_pis; i++) rb->pis[i] = raw_intern(rb, pis[i]);
    rb->n_pos = n_pos;
    rb->pos = (int32_t *)xmalloc((size_t)(n_pos > 0 ? n_pos : 1) * sizeof(int32_t));
    for (int i = 0; i < n_pos; i++) rb->pos[i] = raw_intern(rb, pos[i]);
}

static bool run_single_selftest(const char *tag, const RawBlif *rb,
                                ObjectiveMode obj, int max_expected_luts,
                                int max_expected_lev) {
    Dag orig_dag;
    if (!build_dag_from_raw(rb, &orig_dag)) {
        fprintf(stderr, "[SELF-TEST FAIL] %s: build_dag_from_raw failed\n", tag);
        return false;
    }
    int orig_xors = 0;
    for (int i = 1 + orig_dag.n_pis; i < orig_dag.n_nodes; i++) {
        if (orig_dag.nodes[i].is_xor) orig_xors++;
    }
    int n_topos = (orig_xors > 0) ? 5 : 1;
    Dag topos[5];
    topos[0] = orig_dag;
    for (int t = 1; t < n_topos; t++) rebuild_dag_xor_mode(&orig_dag, &topos[t], t);

    LutNet best;
    memset(&best, 0, sizeof(best));
    bool have_best = false;
    const bool sd[3] = {false, true, true};
    const int ss[3] = {0, 0, 1};
    const bool df[3] = {false, true, false};

    for (int t = 0; t < n_topos; t++) {
        for (int s = 0; s < 3; s++) {
            LutNet cand;
            map_dag_to_lutnet(&topos[t], 24, 4, sd[s], ss[s], df[s], &cand);
            if (!verify_equiv(&orig_dag, &cand)) {
                fprintf(stderr, "[SELF-TEST FAIL] %s: equiv mismatch on topo=%d sched=%d\n", tag, t, s);
                lutnet_free(&cand);
                if (have_best) lutnet_free(&best);
                for (int k = 1; k < n_topos; k++) dag_free(&topos[k]);
                dag_free(&orig_dag);
                return false;
            }
            if (!have_best || lutnet_is_better(&cand, &best, obj)) {
                if (have_best) lutnet_free(&best);
                best = cand;
                have_best = true;
            } else {
                lutnet_free(&cand);
            }
        }
    }

    bool ok = have_best && best.blif_nodes <= max_expected_luts && best.max_depth <= max_expected_lev;
    printf("[SELF-TEST %s] %-22s lut=%d (<=%d) lev=%d (<=%d) edge=%d\n",
           ok ? "PASS" : "FAIL", tag,
           best.blif_nodes, max_expected_luts, best.max_depth, max_expected_lev, best.total_edges);

    if (have_best) lutnet_free(&best);
    for (int t = 1; t < n_topos; t++) dag_free(&topos[t]);
    dag_free(&orig_dag);
    return ok;
}

static int run_self_tests(void) {
    double t0 = now_ms_c11();
    const char *xor2[2] = {"10", "01"};
    const char *and2[1] = {"11"};
    const char *maj3[3] = {"11-", "1-1", "-11"};
    bool all_ok = true;

    /* Test 1: 6-input parity chain (5 XOR2s -> 1 LUT-6, depth 1) */
    {
        RawBlif rb;
        const char *pis[6] = {"x0", "x1", "x2", "x3", "x4", "x5"};
        const char *pos[1] = {"y"};
        raw_init_basic(&rb, "st_xor6", pis, 6, pos, 1);
        const char *g1[2] = {"x0", "x1"}; raw_add_gate_simple(&rb, g1, 2, "t1", xor2, 2);
        const char *g2[2] = {"t1", "x2"}; raw_add_gate_simple(&rb, g2, 2, "t2", xor2, 2);
        const char *g3[2] = {"t2", "x3"}; raw_add_gate_simple(&rb, g3, 2, "t3", xor2, 2);
        const char *g4[2] = {"t3", "x4"}; raw_add_gate_simple(&rb, g4, 2, "t4", xor2, 2);
        const char *g5[2] = {"t4", "x5"}; raw_add_gate_simple(&rb, g5, 2, "y", xor2, 2);
        if (!run_single_selftest("xor6_collapse", &rb, OBJ_AREA, 1, 1)) all_ok = false;
        raw_blif_free(&rb);
    }

    /* Test 2: Reconvergent XOR cancellation ((x0^x1)^(x1^x2)) & (x3^x4) -> 1 LUT-6 */
    {
        RawBlif rb;
        const char *pis[5] = {"x0", "x1", "x2", "x3", "x4"};
        const char *pos[1] = {"y"};
        raw_init_basic(&rb, "st_reconv_xor", pis, 5, pos, 1);
        const char *g1[2] = {"x0", "x1"}; raw_add_gate_simple(&rb, g1, 2, "a", xor2, 2);
        const char *g2[2] = {"x1", "x2"}; raw_add_gate_simple(&rb, g2, 2, "b", xor2, 2);
        const char *g3[2] = {"a", "b"};   raw_add_gate_simple(&rb, g3, 2, "c", xor2, 2);
        const char *g4[2] = {"x3", "x4"}; raw_add_gate_simple(&rb, g4, 2, "d", xor2, 2);
        const char *g5[2] = {"c", "d"};   raw_add_gate_simple(&rb, g5, 2, "y", and2, 1);
        if (!run_single_selftest("reconv_xor_cancel", &rb, OBJ_AREA, 1, 1)) all_ok = false;
        raw_blif_free(&rb);
    }

    /* Test 3: 9-input XAG+MAJ3 hybrid cone -> <= 3 LUT-6, depth <= 2 */
    {
        RawBlif rb;
        const char *pis[9] = {"x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8"};
        const char *pos[1] = {"y"};
        raw_init_basic(&rb, "st_xag_maj9", pis, 9, pos, 1);
        const char *g1[2] = {"x0", "x1"}; raw_add_gate_simple(&rb, g1, 2, "p1", xor2, 2);
        const char *g2[2] = {"p1", "x2"}; raw_add_gate_simple(&rb, g2, 2, "p2", xor2, 2);
        const char *g3[2] = {"x3", "x4"}; raw_add_gate_simple(&rb, g3, 2, "q1", xor2, 2);
        const char *g4[2] = {"q1", "x5"}; raw_add_gate_simple(&rb, g4, 2, "q2", xor2, 2);
        const char *g5[3] = {"x6", "x7", "x8"}; raw_add_gate_simple(&rb, g5, 3, "m0", maj3, 3);
        const char *g6[3] = {"p2", "q2", "m0"}; raw_add_gate_simple(&rb, g6, 3, "y", maj3, 3);
        if (!run_single_selftest("xag_maj3_9in", &rb, OBJ_DEPTH, 3, 2)) all_ok = false;
        raw_blif_free(&rb);
    }

    /* Test 4: Shared multi-output linear XOR matrix (8 PIs, 2 POs sharing 5-var XOR) */
    {
        RawBlif rb;
        const char *pis[8] = {"x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7"};
        const char *pos[2] = {"y0", "y1"};
        raw_init_basic(&rb, "st_shared_xor", pis, 8, pos, 2);
        const char *g1[2] = {"x0", "x1"}; raw_add_gate_simple(&rb, g1, 2, "s1", xor2, 2);
        const char *g2[2] = {"s1", "x2"}; raw_add_gate_simple(&rb, g2, 2, "s2", xor2, 2);
        const char *g3[2] = {"s2", "x3"}; raw_add_gate_simple(&rb, g3, 2, "s3", xor2, 2);
        const char *g4[2] = {"s3", "x4"}; raw_add_gate_simple(&rb, g4, 2, "s4", xor2, 2);
        const char *g5[2] = {"s4", "x5"}; raw_add_gate_simple(&rb, g5, 2, "t5", xor2, 2);
        const char *g6[2] = {"t5", "x6"}; raw_add_gate_simple(&rb, g6, 2, "y0", xor2, 2);
        const char *g7[2] = {"s4", "x6"}; raw_add_gate_simple(&rb, g7, 2, "u6", xor2, 2);
        const char *g8[2] = {"u6", "x7"}; raw_add_gate_simple(&rb, g8, 2, "y1", xor2, 2);
        if (!run_single_selftest("shared_multiout_xor", &rb, OBJ_AREA, 3, 2)) all_ok = false;
        raw_blif_free(&rb);
    }

    printf("[XAG_LUT6_MAPPER SELF-TEST] %s (%.2f ms)\n",
           all_ok ? "PASS" : "FAIL", now_ms_c11() - t0);
    return all_ok ? 0 : 1;
}

static void write_json_escaped(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') {
            fputc('\\', fp);
            fputc((int)*p, fp);
        } else if (*p >= 32) {
            fputc((int)*p, fp);
        }
    }
    fputc('"', fp);
}

int main(int argc, char **argv) {
    const char *in_path = NULL;
    const char *out_path = NULL;
    const char *json_path = NULL;
    const char *mode_str = "area";
    ObjectiveMode obj = OBJ_AREA;
    int max_cuts = 24;
    int exact_rounds = 4;
    bool use_xor_opt = true;
    bool quiet = false;
    bool do_self_test = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) {
            do_self_test = true;
        } else if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) {
            in_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(argv[i], "--json-stats") == 0 && i + 1 < argc) {
            json_path = argv[++i];
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode_str = argv[++i];
            if (strcmp(mode_str, "area") == 0 || strcmp(mode_str, "size") == 0) obj = OBJ_AREA;
            else if (strcmp(mode_str, "depth") == 0) obj = OBJ_DEPTH;
            else if (strcmp(mode_str, "balanced") == 0) obj = OBJ_BALANCED;
            else { fprintf(stderr, "Unknown mode: %s\n", mode_str); return 1; }
        } else if (strcmp(argv[i], "--cuts") == 0 && i + 1 < argc) {
            max_cuts = atoi(argv[++i]);
            if (max_cuts < 4) max_cuts = 4;
            if (max_cuts > MAX_CUTS_CAP) max_cuts = MAX_CUTS_CAP;
        } else if (strcmp(argv[i], "--rounds") == 0 && i + 1 < argc) {
            exact_rounds = atoi(argv[++i]);
            if (exact_rounds < 0) exact_rounds = 0;
        } else if (strcmp(argv[i], "--no-xor-opt") == 0) {
            use_xor_opt = false;
        } else if (strcmp(argv[i], "--quiet") == 0) {
            quiet = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else if (argv[i][0] != '-') {
            if (!in_path) in_path = argv[i];
            else if (!out_path) out_path = argv[i];
            else { fprintf(stderr, "Unexpected positional arg: %s\n", argv[i]); return 1; }
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 1;
        }
    }

    if (do_self_test) {
        return run_self_tests();
    }
    if (!in_path || !out_path) {
        print_usage(argv[0]);
        return 1;
    }

    double t0 = now_ms_c11();
    RawBlif rb;
    if (!parse_blif_file(in_path, &rb)) return 1;

    Dag orig_dag;
    if (!build_dag_from_raw(&rb, &orig_dag)) {
        raw_blif_free(&rb);
        return 1;
    }

    int orig_xors = 0, orig_nonxors = 0;
    for (int i = 1 + orig_dag.n_pis; i < orig_dag.n_nodes; i++) {
        if (orig_dag.nodes[i].is_xor) orig_xors++;
        else orig_nonxors++;
    }

    int n_topos = (use_xor_opt && orig_xors > 0) ? 5 : 1;
    Dag topos[5];
    const char *topo_names[5] = {"orig_hash", "huffman_xor", "xlayer_paar", "xlayer_paar_k6", "layer_paar"};
    topos[0] = orig_dag;
    for (int t = 1; t < n_topos; t++) {
        rebuild_dag_xor_mode(&orig_dag, &topos[t], t);
    }

    LutNet best_net;
    memset(&best_net, 0, sizeof(best_net));
    bool have_best = false;
    const char *best_tag = "none";

    const bool sched_delay[3] = {false, true, true};
    const int sched_slack[3] = {0, 0, 1};
    const bool sched_df[3] = {false, true, false};
    const char *sched_names[3] = {"area", "delay0", "delay1"};

    for (int t = 0; t < n_topos; t++) {
        for (int s = 0; s < 3; s++) {
            LutNet cand;
            map_dag_to_lutnet(&topos[t], max_cuts, exact_rounds,
                              sched_delay[s], sched_slack[s], sched_df[s], &cand);
            if (!verify_equiv(&orig_dag, &cand)) {
                fprintf(stderr, "WARNING: equiv self-check failed on %s/%s - skipping\n",
                        topo_names[t], sched_names[s]);
                lutnet_free(&cand);
                continue;
            }
            if (!have_best || lutnet_is_better(&cand, &best_net, obj)) {
                if (have_best) lutnet_free(&best_net);
                best_net = cand;
                have_best = true;
                best_tag = topo_names[t];
            } else {
                lutnet_free(&cand);
            }
        }
    }

    if (!have_best) {
        fprintf(stderr, "ERROR: no valid mapping produced\n");
        for (int t = 1; t < n_topos; t++) dag_free(&topos[t]);
        dag_free(&orig_dag);
        raw_blif_free(&rb);
        return 1;
    }

    if (!write_lutnet_blif(out_path, &rb, &best_net)) {
        lutnet_free(&best_net);
        for (int t = 1; t < n_topos; t++) dag_free(&topos[t]);
        dag_free(&orig_dag);
        raw_blif_free(&rb);
        return 1;
    }

    double wall_ms = now_ms_c11() - t0;

    if (json_path) {
        FILE *jf = fopen(json_path, "w");
        if (jf) {
            fprintf(jf, "{\n");
            fprintf(jf, "  \"model\": "); write_json_escaped(jf, rb.model_name); fprintf(jf, ",\n");
            fprintf(jf, "  \"in_path\": "); write_json_escaped(jf, in_path); fprintf(jf, ",\n");
            fprintf(jf, "  \"out_path\": "); write_json_escaped(jf, out_path); fprintf(jf, ",\n");
            fprintf(jf, "  \"mode\": "); write_json_escaped(jf, mode_str); fprintf(jf, ",\n");
            fprintf(jf, "  \"in_nodes\": %d,\n", orig_dag.n_nodes - 1 - orig_dag.n_pis);
            fprintf(jf, "  \"in_xors\": %d,\n", orig_xors);
            fprintf(jf, "  \"in_nonxors\": %d,\n", orig_nonxors);
            fprintf(jf, "  \"best_topo\": "); write_json_escaped(jf, best_tag); fprintf(jf, ",\n");
            fprintf(jf, "  \"luts\": %d,\n", best_net.blif_nodes);
            fprintf(jf, "  \"edges\": %d,\n", best_net.total_edges);
            fprintf(jf, "  \"lev\": %d,\n", best_net.max_depth);
            fprintf(jf, "  \"wall_ms\": %.3f\n", wall_ms);
            fprintf(jf, "}\n");
            fclose(jf);
        }
    }

    if (!quiet) {
        printf("XAG_LUT6_MAP ok=%s in_nodes=%d(xor=%d,nonxor=%d) best=%s lut=%d lev=%d edge=%d wall_ms=%.2f\n",
               rb.model_name, orig_dag.n_nodes - 1 - orig_dag.n_pis,
               orig_xors, orig_nonxors, best_tag,
               best_net.blif_nodes, best_net.max_depth, best_net.total_edges, wall_ms);
    }

    lutnet_free(&best_net);
    for (int t = 1; t < n_topos; t++) dag_free(&topos[t]);
    dag_free(&orig_dag);
    raw_blif_free(&rb);
    return 0;
}
