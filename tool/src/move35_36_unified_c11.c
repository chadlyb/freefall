/*
 * move35_36_unified_c11.c — Freefall Unified O(N) C11 LUT-6 Rewriter
 * =========================================================================
 * Single-binary multi-pass fixed-point C11 engine (zero external solver dependencies),
 * unifying:
 *   1. Move 35D0 (Direct & Cancellation-Drop Absorption, |U| <= 10)
 *   2. Move 35A  (PASDC: 1-Parent Absorption Sensitivity-Dominance Catalysis)
 *   3. Move 35B  (CFDC: Dual-Hub 2->1 |S| <= 6 & Cofactor-Wire |S| <= 7 + CSE)
 *   4. Move 35C  (BSAPC: Bijective Split-Absorb Pair Collapse + CSE)
 *   5. Move 35D  (SSCC: Shared-Side-Input Chain Collapse 7 <= |S| <= 10 + CSE)
 *   6. Move 36A  (XOR-CFDC: 64-bit TFI-SDC + Full-Support Wire Shear + 18-op ANF
 *                 Linear-Wire Shear + Generalized Existing-Gate Shear)
 *   7. 35B_P_EXACT (Zero-SAT 1- & 2-Level Local Tautology Patched CFDC with
 *                   Exact Minimal Odd-Cycle Pruning, Per-Parent d_patch Reuse,
 *                   TFI-SDC, and 100% Bit-Exact Self-Verification)
 *   8. Move 36B  (PASDC-2: 2-Parent Cooperative Absorption + Sound 2-Hop
 *                 Reconvergent TFO ODC Care-Mask Absorption & Catalysis)
 *   9. Move 36C  (Coupled Sibling CFDC 3->2 over 7 <= |S| <= 11 with O(nr_b)
 *                 K3-triangle pruning & O(1)-rep Stage 2)
 *  10. Move 36D  (4-Color DSATUR + Kempe-Chain Repair 3->2 / 3->1 over |S| <= 6)
 *
 * Performance Guarantee:
 *   - Dynamic KeySet rehashing (load factor <= 0.5) preserves O(N) amortized
 *     deduplication on deeply chained arithmetic networks.
 *
 * Build:
 *   cc -O3 -mcpu=native -pthread tool/src/move35_36_unified_c11.c -o bin/move35_36_unified_c11 -lm
 *   clang -O3 -std=c11 -Wall -Wextra -Werror tool/src/move35_36_unified_c11.c -o bin/move35_36_unified_c11 -lm
 */

#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <ctype.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *p = (char *)malloc(n);
    if (p) memcpy(p, s, n);
    return p;
}

/* ==================== String Table ==================== */
typedef struct {
    char **names;
    int count, cap;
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
    t->names[id] = xstrdup(s);
    t->ht[h] = id;
    return id;
}

/* ==================== LUT-6 Netlist ==================== */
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
    int *topo, n_topo, *topo_pos;
    int *arr, *req, max_lev;
} CNet;

static void cnet_ensure(CNet *n, int need) {
    if (need <= n->cap) return;
    int old = n->cap, nc = old ? old : 4096;
    while (nc < need) nc *= 2;
    n->is_pi    = (uint8_t *)realloc(n->is_pi, (size_t)nc);
    n->is_po    = (uint8_t *)realloc(n->is_po, (size_t)nc);
    n->has_lut  = (uint8_t *)realloc(n->has_lut, (size_t)nc);
    n->k        = (int *)realloc(n->k, (size_t)nc * sizeof(int));
    n->ins      = (int *)realloc(n->ins, (size_t)nc * 6 * sizeof(int));
    n->tt       = (uint64_t *)realloc(n->tt, (size_t)nc * sizeof(uint64_t));
    n->fo       = (int *)realloc(n->fo, (size_t)nc * sizeof(int));
    n->topo     = (int *)realloc(n->topo, (size_t)nc * sizeof(int));
    n->topo_pos = (int *)realloc(n->topo_pos, (size_t)nc * sizeof(int));
    n->arr      = (int *)realloc(n->arr, (size_t)nc * sizeof(int));
    n->req      = (int *)realloc(n->req, (size_t)nc * sizeof(int));
    memset(n->is_pi + old, 0, (size_t)(nc - old));
    memset(n->is_po + old, 0, (size_t)(nc - old));
    memset(n->has_lut + old, 0, (size_t)(nc - old));
    memset(n->k + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->tt + old, 0, (size_t)(nc - old) * sizeof(uint64_t));
    memset(n->fo + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->arr + old, 0, (size_t)(nc - old) * sizeof(int));
    memset(n->req + old, 0, (size_t)(nc - old) * sizeof(int));
    for (int i = old; i < nc; i++) n->topo_pos[i] = -1;
    n->cap = nc;
}

static void cnet_init(CNet *n) {
    memset(n, 0, sizeof(*n));
    strcpy(n->model, "top");
    stab_init(&n->stab);
    cnet_ensure(n, 4096);
}

static void cnet_free(CNet *n) {
    stab_free(&n->stab);
    free(n->pis); free(n->pos);
    free(n->is_pi); free(n->is_po); free(n->has_lut);
    free(n->k); free(n->ins); free(n->tt);
    free(n->fo); free(n->fo_off); free(n->fo_list);
    free(n->topo); free(n->topo_pos); free(n->arr); free(n->req);
}

static int cnet_intern(CNet *n, const char *s) {
    int id = stab_get(&n->stab, s);
    cnet_ensure(n, id + 2);
    return id;
}

static int cnet_new_node(CNet *n) {
    char buf[64];
    for (;;) {
        snprintf(buf, sizeof(buf), "m35_%d", n->new_idx++);
        int old_cnt = n->stab.count;
        int id = cnet_intern(n, buf);
        if (n->stab.count > old_cnt) return id;
    }
}

static inline uint64_t mask_k(int k) {
    return (k == 6) ? ~0ULL : ((1ULL << (1 << k)) - 1ULL);
}

static inline int is_touched(const uint8_t *touched, int buf_cap, int id) {
    return (id >= 0 && id < buf_cap) ? (int)touched[id] : 1;
}

static inline void mark_touched(uint8_t *touched, int buf_cap, int id) {
    if (id >= 0 && id < buf_cap) touched[id] = 1;
}

/* ==================== 18-Op Bitwise Mobius ANF (6-bit) ==================== */
static inline uint64_t anf6(uint64_t f) {
    f ^= (f & 0x5555555555555555ULL) << 1;
    f ^= (f & 0x3333333333333333ULL) << 2;
    f ^= (f & 0x0F0F0F0F0F0F0F0FULL) << 4;
    f ^= (f & 0x00FF00FF00FF00FFULL) << 8;
    f ^= (f & 0x0000FFFF0000FFFFULL) << 16;
    f ^= (f & 0x00000000FFFFFFFFULL) << 32;
    return f;
}

/* ==================== LUT Canonicalization & Trimming ==================== */
static void trim_lut(int *pk, int ins[6], uint64_t *ptt) {
    int k = *pk; uint64_t tt = *ptt & mask_k(k);
    if (k == 0) { *ptt = tt & 1ULL; return; }
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            if (ins[i] == ins[j]) {
                uint64_t ntt = 0; int nk = k - 1;
                for (int m = 0; m < (1 << nk); m++) {
                    int om = 0, b = 0;
                    for (int p = 0; p < k; p++) {
                        if (p == j) continue;
                        if ((m >> b) & 1) om |= (1 << p);
                        b++;
                    }
                    if ((om >> i) & 1) om |= (1 << j);
                    if ((tt >> om) & 1ULL) ntt |= (1ULL << m);
                }
                for (int p = j; p < nk; p++) ins[p] = ins[p + 1];
                k = nk; tt = ntt; j--;
            }
        }
    }
    int ess[6], ne = 0;
    for (int j = 0; j < k; j++) {
        int dep = 0;
        for (int m = 0; m < (1 << k); m++) {
            if (!(m & (1 << j))) {
                if (((tt >> m) & 1ULL) != ((tt >> (m | (1 << j))) & 1ULL)) { dep = 1; break; }
            }
        }
        if (dep) ess[ne++] = j;
    }
    if (ne < k) {
        uint64_t ntt = 0;
        for (int m = 0; m < (1 << ne); m++) {
            int om = 0;
            for (int j = 0; j < ne; j++) if ((m >> j) & 1) om |= (1 << ess[j]);
            if ((tt >> om) & 1ULL) ntt |= (1ULL << m);
        }
        int nins[6];
        for (int j = 0; j < ne; j++) nins[j] = ins[ess[j]];
        memcpy(ins, nins, (size_t)ne * sizeof(int));
        k = ne; tt = ntt;
    }
    *pk = k; *ptt = tt & mask_k(k);
}

static void canonicalize_lut_key(int k, const int ins[6], uint64_t tt,
                                 int out_ins[6], uint64_t *out_tt, int *out_inv) {
    int ord[6] = {0, 1, 2, 3, 4, 5};
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            if (ins[ord[j]] < ins[ord[i]]) {
                int tmp = ord[i]; ord[i] = ord[j]; ord[j] = tmp;
            }
        }
    }
    for (int i = 0; i < k; i++) out_ins[i] = ins[ord[i]];
    uint64_t ptt = 0;
    for (int m = 0; m < (1 << k); m++) {
        int om = 0;
        for (int j = 0; j < k; j++) if ((m >> j) & 1) om |= (1 << ord[j]);
        if ((tt >> om) & 1ULL) ptt |= (1ULL << m);
    }
    ptt &= mask_k(k);
    if (ptt & 1ULL) {
        *out_tt = (~ptt) & mask_k(k);
        *out_inv = 1;
    } else {
        *out_tt = ptt;
        *out_inv = 0;
    }
}

static uint64_t flip_pin_tt(uint64_t tt, int k, int pin) {
    uint64_t ntt = 0;
    int nr = 1 << k;
    for (int m = 0; m < nr; m++) {
        if ((tt >> (m ^ (1 << pin))) & 1ULL) ntt |= (1ULL << m);
    }
    return ntt;
}

/* ==================== BLIF I/O ==================== */
static int cnet_read_blif(CNet *n, const char *path) {
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    size_t lcap = 65536;
    char *line = (char *)malloc(lcap), *full = (char *)malloc(lcap);
    size_t flen = 0, fcap = lcap;
    int cur_g = -1, cur_k = 0, cur_inv = 0;
    uint64_t cur_tt = 0;
    while (fgets(line, (int)lcap, fp)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len-1] == '\n' || line[len-1] == '\r')) line[--len] = 0;
        int cont = (len > 0 && line[len-1] == '\\');
        if (cont) line[--len] = 0;
        if (flen + len + 2 > fcap) { fcap = (flen + len + 2) * 2; full = (char *)realloc(full, fcap); }
        memcpy(full + flen, line, len); flen += len; full[flen] = 0;
        if (cont) { full[flen++] = ' '; full[flen] = 0; continue; }
        char *s = full; while (*s && isspace((unsigned char)*s)) s++;
        if (*s == 0 || *s == '#') { flen = 0; continue; }
        if (*s == '.') {
            if (cur_g >= 0) {
                uint64_t mask = mask_k(cur_k);
                if (cur_inv) cur_tt = (~cur_tt) & mask;
                n->tt[cur_g] = cur_tt; cur_g = -1;
            }
            if (strncmp(s, ".model ", 7) == 0) {
                char *p = s + 7; while (*p && isspace((unsigned char)*p)) p++;
                strncpy(n->model, p, sizeof(n->model) - 1);
                n->model[sizeof(n->model) - 1] = 0;
            } else if (strncmp(s, ".inputs ", 8) == 0) {
                char *tok = strtok(s + 8, " \t");
                while (tok) {
                    int id = cnet_intern(n, tok);
                    if (!n->is_pi[id]) {
                        n->is_pi[id] = 1;
                        if (n->n_pi >= n->pi_cap) {
                            n->pi_cap = n->pi_cap ? n->pi_cap * 2 : 256;
                            n->pis = (int *)realloc(n->pis, (size_t)n->pi_cap * sizeof(int));
                        }
                        n->pis[n->n_pi++] = id;
                    }
                    tok = strtok(NULL, " \t");
                }
            } else if (strncmp(s, ".outputs ", 9) == 0) {
                char *tok = strtok(s + 9, " \t");
                while (tok) {
                    int id = cnet_intern(n, tok);
                    n->is_po[id] = 1;
                    if (n->n_po >= n->po_cap) {
                        n->po_cap = n->po_cap ? n->po_cap * 2 : 256;
                        n->pos = (int *)realloc(n->pos, (size_t)n->po_cap * sizeof(int));
                    }
                    n->pos[n->n_po++] = id;
                    tok = strtok(NULL, " \t");
                }
            } else if (strncmp(s, ".names", 6) == 0 && (s[6] == 0 || isspace((unsigned char)s[6]))) {
                int ids[16], cnt = 0;
                char *tok = strtok(s + 6, " \t");
                while (tok && cnt < 16) { ids[cnt++] = cnet_intern(n, tok); tok = strtok(NULL, " \t"); }
                if (cnt >= 1 && cnt - 1 <= 6) {
                    int out_id = ids[cnt - 1];
                    cur_g = out_id; cur_k = cnt - 1; cur_inv = 0; cur_tt = 0;
                    n->has_lut[out_id] = 1;
                    n->k[out_id] = cur_k;
                    for (int j = 0; j < cur_k; j++) n->ins[out_id * 6 + j] = ids[j];
                } else if (cnt - 1 > 6) {
                    fprintf(stderr, "ERROR: gate with k=%d > 6 in %s\n", cnt - 1, path);
                    free(line); free(full); fclose(fp);
                    return -2;
                }
            } else if (strncmp(s, ".end", 4) == 0) {
                flen = 0; break;
            }
        } else if (cur_g >= 0) {
            if (cur_k == 0) {
                if (*s == '1') cur_tt = 1ULL;
                else if (*s == '0') { cur_inv = 1; cur_tt = 1ULL; }
            } else {
                char *t1 = strtok(s, " \t");
                char *t2 = strtok(NULL, " \t");
                if (t1 && t2 && (int)strlen(t1) == cur_k) {
                    if (t2[0] == '0') cur_inv = 1;
                    int nr = 1 << cur_k;
                    for (int m = 0; m < nr; m++) {
                        int ok = 1;
                        for (int j = 0; j < cur_k; j++) {
                            if (t1[j] == '0' && ((m >> j) & 1)) { ok = 0; break; }
                            if (t1[j] == '1' && !((m >> j) & 1)) { ok = 0; break; }
                        }
                        if (ok) cur_tt |= (1ULL << m);
                    }
                }
            }
        }
        flen = 0;
    }
    if (cur_g >= 0) {
        uint64_t mask = mask_k(cur_k);
        if (cur_inv) cur_tt = (~cur_tt) & mask;
        n->tt[cur_g] = cur_tt;
    }
    free(line); free(full); fclose(fp);
    return 0;
}

static int cnet_write_blif(const CNet *n, const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) return -1;
    fprintf(fp, ".model %s\n", n->model);
    fprintf(fp, ".inputs");
    for (int i = 0; i < n->n_pi; i++) fprintf(fp, " %s", n->stab.names[n->pis[i]]);
    fprintf(fp, "\n.outputs");
    for (int i = 0; i < n->n_po; i++) fprintf(fp, " %s", n->stab.names[n->pos[i]]);
    fprintf(fp, "\n");
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i];
        int ku = n->k[u];
        uint64_t ttu = n->tt[u] & mask_k(ku);
        fprintf(fp, ".names");
        for (int j = 0; j < ku; j++) fprintf(fp, " %s", n->stab.names[n->ins[u * 6 + j]]);
        fprintf(fp, " %s\n", n->stab.names[u]);
        if (ku == 0) {
            if (ttu & 1ULL) fprintf(fp, "1\n");
        } else {
            int nr = 1 << ku;
            int ones = __builtin_popcountll(ttu);
            int inv = (ones > nr / 2 && ones < nr);
            char pat[8]; pat[ku] = 0;
            for (int m = 0; m < nr; m++) {
                int bit = (int)((ttu >> m) & 1ULL);
                if (bit == (inv ? 0 : 1)) {
                    for (int j = 0; j < ku; j++) pat[j] = ((m >> j) & 1) ? '1' : '0';
                    fprintf(fp, "%s %c\n", pat, inv ? '0' : '1');
                }
            }
        }
    }
    fprintf(fp, ".end\n");
    fclose(fp);
    return 0;
}

/* ==================== Rebuild, Pruning, Topo, Arrival/Required ==================== */
static int cnet_rebuild(CNet *n) {
    int nv = n->stab.count;
    for (int u = 0; u < nv; u++) {
        if (n->has_lut[u]) trim_lut(&n->k[u], &n->ins[u * 6], &n->tt[u]);
    }
    uint8_t *live = (uint8_t *)calloc((size_t)nv, 1);
    int *stk = (int *)malloc((size_t)(nv + 4) * sizeof(int));
    int top = 0;
    for (int i = 0; i < n->n_po; i++) {
        int po = n->pos[i];
        if (!live[po]) { live[po] = 1; stk[top++] = po; }
    }
    while (top > 0) {
        int u = stk[--top];
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            if (!live[w]) { live[w] = 1; stk[top++] = w; }
        }
    }
    for (int u = 0; u < nv; u++) if (n->has_lut[u] && !live[u]) n->has_lut[u] = 0;

    memset(n->fo, 0, (size_t)nv * sizeof(int));
    int *indeg = (int *)calloc((size_t)nv, sizeof(int));
    int tot_e = 0, n_live_luts = 0;
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) continue;
        n_live_luts++;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            n->fo[w]++; tot_e++;
            if (n->has_lut[w]) indeg[u]++;
        }
    }
    free(n->fo_off); free(n->fo_list);
    n->fo_off = (int *)malloc((size_t)(nv + 1) * sizeof(int));
    n->fo_list = (int *)malloc((size_t)(tot_e + 1) * sizeof(int));
    n->fo_off[0] = 0;
    for (int u = 0; u < nv; u++) n->fo_off[u + 1] = n->fo_off[u] + n->fo[u];
    int *cur = (int *)malloc((size_t)nv * sizeof(int));
    memcpy(cur, n->fo_off, (size_t)nv * sizeof(int));
    for (int u = 0; u < nv; u++) {
        if (!n->has_lut[u]) continue;
        for (int j = 0; j < n->k[u]; j++) {
            int w = n->ins[u * 6 + j];
            n->fo_list[cur[w]++] = u;
        }
    }
    free(cur);

    int *q = stk, qh = 0, qt = 0;
    n->n_topo = 0;
    memset(n->topo_pos, -1, (size_t)nv * sizeof(int));
    for (int u = 0; u < nv; u++) if (n->has_lut[u] && indeg[u] == 0) q[qt++] = u;
    while (qh < qt) {
        int u = q[qh++];
        n->topo_pos[u] = n->n_topo;
        n->topo[n->n_topo++] = u;
        for (int p = n->fo_off[u]; p < n->fo_off[u + 1]; p++) {
            int v = n->fo_list[p];
            if (--indeg[v] == 0) q[qt++] = v;
        }
    }
    int acyclic = (n->n_topo == n_live_luts);
    free(indeg); free(live); free(stk);
    if (!acyclic) return -1;

    memset(n->arr, 0, (size_t)nv * sizeof(int));
    n->max_lev = 0;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i], ma = 0;
        for (int j = 0; j < n->k[u]; j++) {
            int a = n->arr[n->ins[u * 6 + j]];
            if (a > ma) ma = a;
        }
        int d = (n->k[u] >= 2) ? 1 : 0;
        n->arr[u] = ma + d;
        if (n->arr[u] > n->max_lev) n->max_lev = n->arr[u];
    }
    for (int u = 0; u < nv; u++) n->req[u] = n->max_lev;
    for (int i = n->n_topo - 1; i >= 0; i--) {
        int u = n->topo[i];
        int ru = n->max_lev;
        for (int p = n->fo_off[u]; p < n->fo_off[u + 1]; p++) {
            int v = n->fo_list[p];
            int dv = (n->k[v] >= 2) ? 1 : 0;
            int rv = n->req[v] - dv;
            if (rv < ru) ru = rv;
        }
        n->req[u] = ru;
    }
    return 0;
}

static int cnet_stats(const CNet *n, int *out_edges) {
    int luts = 0, edges = 0;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i];
        if (n->k[u] >= 2) { luts++; edges += n->k[u]; }
    }
    if (out_edges) *out_edges = edges;
    return luts;
}

static int fold_internal_trivial(CNet *n) {
    int folded = 0;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i];
        if (!n->has_lut[u] || n->is_po[u] || n->k[u] >= 2) continue;
        int ku = n->k[u];
        int cval = (int)(n->tt[u] & 1ULL);
        int rep_w = (ku == 1) ? n->ins[u * 6] : -1;
        int flip = (ku == 1 && (n->tt[u] & 3ULL) == 1ULL) ? 1 : 0;
        for (int p_idx = n->fo_off[u]; p_idx < n->fo_off[u + 1]; p_idx++) {
            int p = n->fo_list[p_idx];
            if (!n->has_lut[p]) continue;
            int kp = n->k[p];
            for (int j = 0; j < kp; j++) {
                if (n->ins[p * 6 + j] != u) continue;
                if (ku == 0) {
                    uint64_t ntt = 0;
                    int nk = kp - 1;
                    for (int m = 0; m < (1 << nk); m++) {
                        int om = 0, b = 0;
                        for (int q = 0; q < kp; q++) {
                            if (q == j) { if (cval) om |= (1 << q); }
                            else { if ((m >> b) & 1) om |= (1 << q); b++; }
                        }
                        if ((n->tt[p] >> om) & 1ULL) ntt |= (1ULL << m);
                    }
                    for (int q = j; q < nk; q++) n->ins[p * 6 + q] = n->ins[p * 6 + q + 1];
                    n->k[p] = nk; n->tt[p] = ntt;
                    trim_lut(&n->k[p], &n->ins[p * 6], &n->tt[p]);
                    kp = n->k[p]; j--;
                } else {
                    n->ins[p * 6 + j] = rep_w;
                    if (flip) n->tt[p] = flip_pin_tt(n->tt[p], kp, j);
                    trim_lut(&n->k[p], &n->ins[p * 6], &n->tt[p]);
                    kp = n->k[p];
                    break;
                }
            }
        }
        n->has_lut[u] = 0;
        folded++;
    }
    return folded;
}

/* ==================== Global Canonical 6-LUT Hash Table ==================== */
typedef struct {
    int k;
    int ins[6];
    uint64_t tt;
    int node;
    int inv;
} LutHashEnt;

typedef struct {
    LutHashEnt *tab;
    int cap;
} LutHash;

static uint64_t lut_key_hash(int k, const int ins[6], uint64_t tt) {
    uint64_t h = (uint64_t)k * 0x9e3779b97f4a7c15ULL ^ tt;
    for (int i = 0; i < k; i++) {
        h ^= (uint64_t)(uint32_t)ins[i] * 0xbf58476d1ce4e5b9ULL;
        h = (h ^ (h >> 30)) * 0x94d049bb133111ebULL;
    }
    return h ^ (h >> 31);
}

static void lhash_build(LutHash *lh, const CNet *n) {
    int nc = 1024;
    while (nc < n->n_topo * 3) nc *= 2;
    lh->cap = nc;
    lh->tab = (LutHashEnt *)malloc((size_t)nc * sizeof(LutHashEnt));
    for (int i = 0; i < nc; i++) lh->tab[i].node = -1;
    int mask = nc - 1;
    for (int i = 0; i < n->n_topo; i++) {
        int u = n->topo[i];
        if (n->k[u] < 2) continue;
        int cins[6]; uint64_t ctt; int cinv;
        canonicalize_lut_key(n->k[u], &n->ins[u * 6], n->tt[u], cins, &ctt, &cinv);
        uint64_t h = lut_key_hash(n->k[u], cins, ctt) & (uint64_t)mask;
        while (lh->tab[h].node != -1) {
            if (lh->tab[h].k == n->k[u] && lh->tab[h].tt == ctt &&
                memcmp(lh->tab[h].ins, cins, (size_t)n->k[u] * sizeof(int)) == 0) {
                if (n->topo_pos[u] < n->topo_pos[lh->tab[h].node]) {
                    lh->tab[h].node = u;
                    lh->tab[h].inv = cinv;
                }
                break;
            }
            h = (h + 1) & (uint64_t)mask;
        }
        if (lh->tab[h].node == -1) {
            lh->tab[h].k = n->k[u];
            memcpy(lh->tab[h].ins, cins, (size_t)n->k[u] * sizeof(int));
            lh->tab[h].tt = ctt;
            lh->tab[h].node = u;
            lh->tab[h].inv = cinv;
        }
    }
}

static void lhash_free(LutHash *lh) {
    free(lh->tab); lh->tab = NULL; lh->cap = 0;
}

static int lhash_find(const LutHash *lh, int k, const int ins[6], uint64_t tt, int *out_flip) {
    if (k < 2 || !lh->tab) return -1;
    int cins[6]; uint64_t ctt; int cinv;
    canonicalize_lut_key(k, ins, tt, cins, &ctt, &cinv);
    int mask = lh->cap - 1;
    uint64_t h = lut_key_hash(k, cins, ctt) & (uint64_t)mask;
    while (lh->tab[h].node != -1) {
        if (lh->tab[h].k == k && lh->tab[h].tt == ctt &&
            memcmp(lh->tab[h].ins, cins, (size_t)k * sizeof(int)) == 0) {
            *out_flip = (lh->tab[h].inv ^ cinv);
            return lh->tab[h].node;
        }
        h = (h + 1) & (uint64_t)mask;
    }
    return -1;
}

/* ==================== Dynamic Rehashing Pair & Triple Deduplication Hash ==================== */
typedef struct {
    uint64_t *keys;
    int count;
    int cap;
    int rehashes;
} KeySet;

static void kset_init(KeySet *ks, int est) {
    int nc = 1024;
    while (nc < est * 3) nc *= 2;
    ks->count = 0;
    ks->cap = nc;
    ks->rehashes = 0;
    ks->keys = (uint64_t *)calloc((size_t)nc, sizeof(uint64_t));
}

static void kset_free(KeySet *ks) {
    free(ks->keys);
    ks->keys = NULL;
    ks->count = 0;
    ks->cap = 0;
}

static void kset_rehash(KeySet *ks, int nc) {
    uint64_t *nkeys = (uint64_t *)calloc((size_t)nc, sizeof(uint64_t));
    int mask = nc - 1;
    for (int i = 0; i < ks->cap; i++) {
        uint64_t key = ks->keys[i];
        if (key == 0ULL) continue;
        uint64_t h = (key ^ (key >> 33)) * 0xff51afd7ed558ccdULL;
        h = (h ^ (h >> 33)) * 0xc4ceb9fe1a85ec53ULL;
        int idx = (int)(h & (uint64_t)mask);
        while (nkeys[idx] != 0ULL) idx = (idx + 1) & mask;
        nkeys[idx] = key;
    }
    free(ks->keys);
    ks->keys = nkeys;
    ks->cap = nc;
    ks->rehashes++;
}

static int kset_insert(KeySet *ks, uint64_t key) {
    if (key == 0ULL) key = 0xFFFFFFFFFFFFFFFFULL;
    if ((ks->count + 1) * 2 >= ks->cap) kset_rehash(ks, ks->cap * 2);
    uint64_t h = (key ^ (key >> 33)) * 0xff51afd7ed558ccdULL;
    h = (h ^ (h >> 33)) * 0xc4ceb9fe1a85ec53ULL;
    int mask = ks->cap - 1;
    int idx = (int)(h & (uint64_t)mask);
    while (ks->keys[idx] != 0ULL) {
        if (ks->keys[idx] == key) return 0;
        idx = (idx + 1) & mask;
    }
    ks->keys[idx] = key;
    ks->count++;
    return 1;
}

static inline uint64_t pair_key(int a, int b) {
    if (a > b) { int t = a; a = b; b = t; }
    return (((uint64_t)(uint32_t)(a + 1)) << 32) | (uint64_t)(uint32_t)(b + 1);
}

static inline uint64_t triple_key(int a, int b, int c) {
    if (a > b) { int t = a; a = b; b = t; }
    if (b > c) { int t = b; b = c; c = t; }
    if (a > b) { int t = a; a = b; b = t; }
    return (((uint64_t)(uint32_t)(a + 1)) << 42) |
           (((uint64_t)(uint32_t)(b + 1)) << 21) |
           (uint64_t)(uint32_t)(c + 1);
}

/* ==================== Exact TFO Reachability Guard ==================== */
static int is_in_tfo(const CNet *n, int src, int dst, int *stamp, int *cur_stamp, int *qbuf) {
    if (src == dst) return 1;
    if (!n->has_lut[dst]) return 0;
    if (n->topo_pos[src] < 0 || n->topo_pos[dst] < 0) return 0;
    if (n->topo_pos[src] >= n->topo_pos[dst]) return 0;
    int st = ++(*cur_stamp);
    int qh = 0, qt = 0;
    stamp[src] = st;
    qbuf[qt++] = src;
    int dst_tp = n->topo_pos[dst];
    while (qh < qt) {
        int u = qbuf[qh++];
        for (int p = n->fo_off[u]; p < n->fo_off[u + 1]; p++) {
            int v = n->fo_list[p];
            if (v == dst) return 1;
            if (stamp[v] != st && n->topo_pos[v] >= 0 && n->topo_pos[v] < dst_tp) {
                stamp[v] = st;
                qbuf[qt++] = v;
            }
        }
    }
    return 0;
}

/* ==================== 64-Vertex BFS 2-Coloring + Odd-Cycle Isolator & 4-Color DSATUR ==================== */
static int bfs_2color64_odd_cycle(int n_v, const uint64_t adj[64], uint64_t *out_color,
                                  int out_cyc[64], int *out_cyc_len) {
    uint64_t vis = 0ULL, col = 0ULL;
    int par[64], dep[64], q[64];
    for (int s = 0; s < n_v; s++) {
        if ((vis >> s) & 1ULL) continue;
        int qh = 0, qt = 0;
        vis |= (1ULL << s);
        par[s] = -1;
        dep[s] = 0;
        q[qt++] = s;
        while (qh < qt) {
            int u = q[qh++];
            int cu = (int)((col >> u) & 1ULL);
            uint64_t nb = adj[u];
            uint64_t vis_nb = nb & vis;
            if (vis_nb) {
                uint64_t same = cu ? (vis_nb & col) : (vis_nb & ~col);
                if (same) {
                    if (out_cyc && out_cyc_len) {
                        int v = __builtin_ctzll(same);
                        int pu[64], pv[64], lu = 0, lv = 0;
                        int a = u, b = v;
                        while (dep[a] > dep[b] && a >= 0) { pu[lu++] = a; a = par[a]; }
                        while (dep[b] > dep[a] && b >= 0) { pv[lv++] = b; b = par[b]; }
                        while (a != b && a >= 0 && b >= 0) {
                            pu[lu++] = a; a = par[a];
                            pv[lv++] = b; b = par[b];
                        }
                        int cl = 0;
                        for (int i = 0; i < lu; i++) out_cyc[cl++] = pu[i];
                        if (a >= 0) out_cyc[cl++] = a;
                        for (int i = lv - 1; i >= 0; i--) out_cyc[cl++] = pv[i];
                        *out_cyc_len = cl;
                    }
                    return 0;
                }
            }
            uint64_t unvis = nb & ~vis;
            while (unvis) {
                int v = __builtin_ctzll(unvis);
                unvis &= unvis - 1;
                vis |= (1ULL << v);
                if (!cu) col |= (1ULL << v);
                par[v] = u;
                dep[v] = dep[u] + 1;
                q[qt++] = v;
            }
        }
    }
    *out_color = col;
    return 1;
}

static inline int bfs_2color64(int n_v, const uint64_t adj[64], uint64_t *out_color) {
    return bfs_2color64_odd_cycle(n_v, adj, out_color, NULL, NULL);
}

static int dsatur_4color_kempe64(int n_v, const uint64_t adj[64], uint8_t out_col[64]) {
    int8_t col[64];
    uint8_t sat[64];
    int deg[64];
    for (int i = 0; i < n_v; i++) {
        col[i] = -1; sat[i] = 0;
        deg[i] = __builtin_popcountll(adj[i]);
    }
    for (int step = 0; step < n_v; step++) {
        int best = -1, best_s = -1, best_d = -1;
        for (int u = 0; u < n_v; u++) {
            if (col[u] != -1) continue;
            int sc = __builtin_popcount((unsigned)sat[u]);
            if (sc > best_s || (sc == best_s && deg[u] > best_d)) {
                best_s = sc; best_d = deg[u]; best = u;
            }
        }
        int u = best;
        int chosen = -1;
        for (int c = 0; c < 4; c++) {
            if (!((sat[u] >> c) & 1)) { chosen = c; break; }
        }
        if (chosen < 0) {
            for (int c1 = 0; c1 < 4 && chosen < 0; c1++) {
                for (int c2 = c1 + 1; c2 < 4 && chosen < 0; c2++) {
                    uint64_t nb = adj[u];
                    int start = -1;
                    while (nb) {
                        int v = __builtin_ctzll(nb); nb &= nb - 1;
                        if (col[v] == c1) { start = v; break; }
                    }
                    if (start < 0) continue;
                    uint64_t comp = 1ULL << start;
                    int q[64], qh = 0, qt = 0;
                    q[qt++] = start;
                    while (qh < qt) {
                        int x = q[qh++];
                        int want = (col[x] == c1) ? c2 : c1;
                        uint64_t nx = adj[x] & ~comp;
                        while (nx) {
                            int y = __builtin_ctzll(nx); nx &= nx - 1;
                            if (col[y] == want) { comp |= (1ULL << y); q[qt++] = y; }
                        }
                    }
                    uint64_t nb2 = adj[u] & comp;
                    int conflict = 0;
                    while (nb2) {
                        int y = __builtin_ctzll(nb2); nb2 &= nb2 - 1;
                        if (col[y] == c2) { conflict = 1; break; }
                    }
                    if (conflict) continue;
                    uint64_t m = comp;
                    while (m) {
                        int x = __builtin_ctzll(m); m &= m - 1;
                        col[x] = (int8_t)((col[x] == c1) ? c2 : c1);
                    }
                    for (int x = 0; x < n_v; x++) {
                        if (col[x] != -1) continue;
                        uint8_t sm = 0;
                        uint64_t nx = adj[x];
                        while (nx) {
                            int y = __builtin_ctzll(nx); nx &= nx - 1;
                            if (col[y] >= 0) sm |= (uint8_t)(1U << col[y]);
                        }
                        sat[x] = sm;
                    }
                    if (!((sat[u] >> c1) & 1)) chosen = c1;
                }
            }
            if (chosen < 0) return 0;
        }
        col[u] = (int8_t)chosen;
        uint64_t nb = adj[u];
        while (nb) {
            int v = __builtin_ctzll(nb); nb &= nb - 1;
            sat[v] |= (uint8_t)(1U << chosen);
        }
    }
    for (int u = 0; u < n_v; u++) {
        uint64_t nb = adj[u];
        while (nb) {
            int v = __builtin_ctzll(nb); nb &= nb - 1;
            if (col[u] == col[v]) return 0;
        }
        out_col[u] = (uint8_t)col[u];
    }
    return 1;
}

/* ==================== Exact 64-bit TFI-SDC Reachability Mask ==================== */
static uint64_t compute_tfi_sdc_reach64(const CNet *n, int ns, const int S[6],
                                        const uint8_t *touched, int buf_cap,
                                        int exp_gates[6], int *out_nexp) {
    int nr = 1 << ns;
    uint64_t full = (ns == 6) ? ~0ULL : ((1ULL << nr) - 1ULL);
    *out_nexp = 0;
    if (ns < 2 || ns > 6) return full;

    int cand[6], nc = 0;
    for (int i = 0; i < ns; i++) {
        int w = S[i];
        if (n->has_lut[w] && n->k[w] >= 2 && !is_touched(touched, buf_cap, w)) {
            cand[nc++] = i;
        }
    }
    if (nc == 0) return full;
    for (int i = 0; i < nc; i++) {
        for (int j = i + 1; j < nc; j++) {
            if (n->topo_pos[S[cand[j]]] > n->topo_pos[S[cand[i]]]) {
                int tmp = cand[i]; cand[i] = cand[j]; cand[j] = tmp;
            }
        }
    }

    int cur_nodes[16], cur_n = ns;
    memcpy(cur_nodes, S, (size_t)ns * sizeof(int));
    int exp_ord[6], nexp = 0;

    for (int ci = 0; ci < nc; ci++) {
        int si = cand[ci];
        int w = S[si];
        int add_cnt = 0, overlap = 0;
        for (int j = 0; j < n->k[w]; j++) {
            int f = n->ins[w * 6 + j];
            int found = 0;
            for (int t = 0; t < cur_n; t++) if (cur_nodes[t] == f) { found = 1; break; }
            if (found) overlap++;
            else add_cnt++;
        }
        if (overlap == 0) {
            int sh_other = 0;
            for (int cj = ci + 1; cj < nc; cj++) {
                int w2 = S[cand[cj]];
                int sh = 0;
                for (int a = 0; a < n->k[w]; a++)
                    for (int b = 0; b < n->k[w2]; b++)
                        if (n->ins[w * 6 + a] == n->ins[w2 * 6 + b]) sh++;
                if (sh >= 2) { sh_other = 1; break; }
            }
            if (!sh_other) continue;
        }
        int new_n = cur_n - 1 + add_cnt;
        if (new_n > 10) continue;
        int pos = -1;
        for (int t = 0; t < cur_n; t++) if (cur_nodes[t] == w) { pos = t; break; }
        if (pos < 0) continue;
        for (int t = pos; t < cur_n - 1; t++) cur_nodes[t] = cur_nodes[t + 1];
        cur_n--;
        for (int j = 0; j < n->k[w]; j++) {
            int f = n->ins[w * 6 + j];
            int found = 0;
            for (int t = 0; t < cur_n; t++) if (cur_nodes[t] == f) { found = 1; break; }
            if (!found) cur_nodes[cur_n++] = f;
        }
        exp_ord[nexp++] = si;
    }
    if (nexp == 0) return full;

    for (int i = 0; i < nexp / 2; i++) {
        int tmp = exp_ord[i]; exp_ord[i] = exp_ord[nexp - 1 - i]; exp_ord[nexp - 1 - i] = tmp;
    }
    int all_w[16], n_all = cur_n;
    memcpy(all_w, cur_nodes, (size_t)cur_n * sizeof(int));
    int exp_slot[6], exp_fpos[6][6];
    for (int ei = 0; ei < nexp; ei++) {
        int w = S[exp_ord[ei]];
        exp_gates[ei] = w;
        exp_slot[ei] = n_all;
        for (int j = 0; j < n->k[w]; j++) {
            int f = n->ins[w * 6 + j];
            exp_fpos[ei][j] = 0;
            for (int t = 0; t < n_all; t++) if (all_w[t] == f) { exp_fpos[ei][j] = t; break; }
        }
        all_w[n_all++] = w;
    }
    int s_slot[6];
    for (int i = 0; i < ns; i++) {
        s_slot[i] = 0;
        for (int t = 0; t < n_all; t++) if (all_w[t] == S[i]) { s_slot[i] = t; break; }
    }

    uint64_t reach = 0ULL;
    int n_leaf_rows = 1 << cur_n;
    for (int m = 0; m < n_leaf_rows; m++) {
        int bits = m;
        for (int ei = 0; ei < nexp; ei++) {
            int w = exp_gates[ei];
            int kw = n->k[w], gm = 0;
            for (int j = 0; j < kw; j++) if ((bits >> exp_fpos[ei][j]) & 1) gm |= (1 << j);
            if ((n->tt[w] >> gm) & 1ULL) bits |= (1 << exp_slot[ei]);
        }
        int sv = 0;
        for (int i = 0; i < ns; i++) if ((bits >> s_slot[i]) & 1) sv |= (1 << i);
        reach |= (1ULL << sv);
    }
    if (reach == full) { *out_nexp = 0; return full; }
    *out_nexp = nexp;
    return reach;
}

/* ==================== Exact Absorb (Direct + Cancellation-Drop up to 10 vars) ==================== */
static int compute_absorb_exact(const CNet *n, int p, int u, int depth_mode,
                                int out_ins[6], int *out_k, uint64_t *out_tt, int *out_arr) {
    int S[12], ns = 0;
    for (int j = 0; j < n->k[p]; j++) {
        int x = n->ins[p * 6 + j];
        if (x == u) continue;
        S[ns++] = x;
    }
    for (int j = 0; j < n->k[u]; j++) {
        int x = n->ins[u * 6 + j];
        int dup = 0;
        for (int t = 0; t < ns; t++) if (S[t] == x) { dup = 1; break; }
        if (!dup) {
            if (ns >= 10) return 0;
            S[ns++] = x;
        }
    }
    int upos[6], ppos[6], pu_pin = -1;
    for (int j = 0; j < n->k[u]; j++) {
        upos[j] = 0;
        for (int t = 0; t < ns; t++) if (S[t] == n->ins[u * 6 + j]) { upos[j] = t; break; }
    }
    for (int j = 0; j < n->k[p]; j++) {
        if (n->ins[p * 6 + j] == u) { pu_pin = j; ppos[j] = -1; }
        else {
            ppos[j] = 0;
            for (int t = 0; t < ns; t++) if (S[t] == n->ins[p * 6 + j]) { ppos[j] = t; break; }
        }
    }
    if (pu_pin < 0) return 0;

    int nr = 1 << ns;
    uint64_t val[16];
    int nw = (nr + 63) >> 6;
    memset(val, 0, (size_t)nw * sizeof(uint64_t));
    int ku = n->k[u], kp = n->k[p];
    uint64_t ttu = n->tt[u], ttp = n->tt[p];

    for (int m = 0; m < nr; m++) {
        int um = 0;
        for (int j = 0; j < ku; j++) if ((m >> upos[j]) & 1) um |= (1 << j);
        int uv = (int)((ttu >> um) & 1ULL);
        int pm = uv ? (1 << pu_pin) : 0;
        for (int j = 0; j < kp; j++) {
            if (j == pu_pin) continue;
            if ((m >> ppos[j]) & 1) pm |= (1 << j);
        }
        if ((ttp >> pm) & 1ULL) val[m >> 6] |= (1ULL << (m & 63));
    }

    int ess[10], ne = 0;
    for (int v = 0; v < ns; v++) {
        int dep = 0, bit = 1 << v;
        for (int m = 0; m < nr; m++) {
            if (!(m & bit)) {
                int m1 = m | bit;
                if (((val[m >> 6] >> (m & 63)) & 1ULL) != ((val[m1 >> 6] >> (m1 & 63)) & 1ULL)) {
                    dep = 1; break;
                }
            }
        }
        if (dep) {
            if (ne >= 6) return 0;
            ess[ne++] = v;
        }
    }
    int nins[6];
    for (int j = 0; j < ne; j++) nins[j] = S[ess[j]];
    int ma = 0;
    for (int j = 0; j < ne; j++) if (n->arr[nins[j]] > ma) ma = n->arr[nins[j]];
    int arr_new = ma + (ne >= 2 ? 1 : 0);
    if (depth_mode && arr_new > n->req[p]) return 0;

    uint64_t ntt = 0;
    for (int m = 0; m < (1 << ne); m++) {
        int om = 0;
        for (int j = 0; j < ne; j++) if ((m >> j) & 1) om |= (1 << ess[j]);
        if ((val[om >> 6] >> (om & 63)) & 1ULL) ntt |= (1ULL << m);
    }
    for (int m = 0; m < nr; m++) {
        int em = 0;
        for (int j = 0; j < ne; j++) if ((m >> ess[j]) & 1) em |= (1 << j);
        if (((ntt >> em) & 1ULL) != ((val[m >> 6] >> (m & 63)) & 1ULL)) return 0;
    }
    memcpy(out_ins, nins, (size_t)ne * sizeof(int));
    *out_k = ne;
    *out_tt = ntt & mask_k(ne);
    if (out_arr) *out_arr = arr_new;
    return 1;
}

/* ==================== Unified Telemetry Struct ==================== */
typedef struct {
    /* Move 35 */
    int c_35d0_direct;
    int c_35d0_cancel;
    int c_35a_pasdc;
    int c_35a_pasdc_sdc;
    int c_35b1_cfdc;
    int c_35b2_cofactor;
    int c_35b_cse_bonus;
    int c_35c_bsapc;
    int c_35d_sscc;
    int c_35d_cse_bonus;
    int c_trivial_fold;
    /* Move 36A */
    int c_36a_wire_shear;
    int c_36a_anf_lin;
    int c_36a_ext_shear;
    int c_36a_tfi_sdc;
    int c_36a_cse_bonus;
    /* Zero-SAT 35B_P_EXACT */
    int c_35bp_exact_lvl1;
    int c_35bp_exact_lvl2;
    int c_35bp_exact_in_s;
    int c_35bp_cse_bonus;
    /* Move 36B */
    int c_36b_coop2;
    int c_36b_odc_abs;
    int c_36b_odc_pasdc2;
    /* Move 36C & 36D */
    int c_36c_coupled;
    int c_36c_tri_2col;
    int c_36d_dsatur4;
    int c_36cd_cse_bonus;
    /* KeySet dynamic rehash telemetry */
    int kset_rehashes;
    int kset_max_cap;
    int passes_run;
} UnifiedStats;

/* ============================================================================
 * PART 1: MOVE 35 LOCAL REWRITE RULES (35D0, 35A, 35B, 35C, 35D)
 * ============================================================================ */

/* ==================== Rule 35D0: Direct & Cancellation-Drop Absorption ==================== */
static int run_rule_35d0(CNet *n, int depth_mode, uint8_t *touched, int buf_cap,
                         int *need_rebuild, UnifiedStats *st) {
    int hits = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!n->has_lut[u] || n->is_po[u] || n->k[u] < 2) continue;
        if (is_touched(touched, buf_cap, u)) continue;
        int m = n->fo[u];
        if (m < 1 || m > 6) continue;
        int ps[6];
        int ok = 1;
        for (int i = 0; i < m; i++) {
            int p = n->fo_list[n->fo_off[u] + i];
            if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) { ok = 0; break; }
            for (int q = 0; q < i; q++) if (ps[q] == p) { ok = 0; break; }
            ps[i] = p;
        }
        if (!ok) continue;

        int new_ins[6][6], new_k[6], new_arr[6];
        uint64_t new_tt[6];
        int any_cancel = 0, burns = 0;
        for (int i = 0; i < m; i++) {
            int p = ps[i];
            int raw_u = n->k[p] - 1;
            for (int j = 0; j < n->k[u]; j++) {
                int x = n->ins[u * 6 + j], found = 0;
                for (int q = 0; q < n->k[p]; q++) if (n->ins[p * 6 + q] == x) { found = 1; break; }
                if (!found) raw_u++;
            }
            if (raw_u > 6) any_cancel = 1;
            if (!compute_absorb_exact(n, p, u, depth_mode, new_ins[i], &new_k[i], &new_tt[i], &new_arr[i])) {
                ok = 0; break;
            }
            if (depth_mode && new_arr[i] > n->arr[p]) burns = 1;
        }
        if (!ok) continue;

        mark_touched(touched, buf_cap, u);
        n->has_lut[u] = 0;
        for (int i = 0; i < m; i++) {
            int p = ps[i];
            mark_touched(touched, buf_cap, p);
            n->k[p] = new_k[i];
            memcpy(&n->ins[p * 6], new_ins[i], (size_t)new_k[i] * sizeof(int));
            n->tt[p] = new_tt[i];
        }
        if (any_cancel) st->c_35d0_cancel++; else st->c_35d0_direct++;
        hits++;
        if (burns) { *need_rebuild = 1; return hits; }
    }
    return hits;
}

/* ==================== Rule 35A: PASDC (Parent-Absorption Sensitivity-Dominance Catalysis) ==================== */
static int try_sub_parent_catalyst(const CNet *n, int u, int p_a, int arr_a, int p_j,
                                   int depth_mode, int use_sdc,
                                   int out_ins[6], int *out_k, uint64_t *out_tt, int *out_arr) {
    int Zj[6], nzj = 0, pj_u = -1;
    for (int i = 0; i < n->k[p_j]; i++) {
        int x = n->ins[p_j * 6 + i];
        if (x == u) pj_u = i;
        else Zj[nzj++] = x;
    }
    if (pj_u < 0) return 0;

    int Za[6], nza = 0, pa_u = -1;
    for (int i = 0; i < n->k[p_a]; i++) {
        int x = n->ins[p_a * 6 + i];
        if (x == u) pa_u = i;
        else Za[nza++] = x;
    }
    if (pa_u < 0) return 0;

    int Zex[6], nzex = 0;
    for (int i = 0; i < nza; i++) {
        int f = 0;
        for (int q = 0; q < nzj; q++) if (Zj[q] == Za[i]) { f = 1; break; }
        if (!f) Zex[nzex++] = Za[i];
    }

    int spare = 6 - (nzj + 1);
    if (spare < 0) return 0;
    int max_e = (nzex < spare) ? nzex : spare;

    int W[16], nw = 0;
    for (int i = 0; i < nzj; i++) W[nw++] = Zj[i];
    for (int i = 0; i < nzex; i++) W[nw++] = Zex[i];
    if (use_sdc) {
        for (int i = 0; i < n->k[u]; i++) {
            int x = n->ins[u * 6 + i], f = 0;
            for (int q = 0; q < nw; q++) if (W[q] == x) { f = 1; break; }
            if (!f) {
                if (nw >= 10) return 0;
                W[nw++] = x;
            }
        }
    }
    if (nw > 10) return 0;

    int pa_pos[6], pj_pos[6], u_pos[6];
    for (int i = 0; i < n->k[p_a]; i++) {
        if (i == pa_u) pa_pos[i] = -1;
        else { pa_pos[i] = 0; for (int q = 0; q < nw; q++) if (W[q] == n->ins[p_a * 6 + i]) { pa_pos[i] = q; break; } }
    }
    for (int i = 0; i < n->k[p_j]; i++) {
        if (i == pj_u) pj_pos[i] = -1;
        else { pj_pos[i] = 0; for (int q = 0; q < nw; q++) if (W[q] == n->ins[p_j * 6 + i]) { pj_pos[i] = q; break; } }
    }
    if (use_sdc) {
        for (int i = 0; i < n->k[u]; i++) {
            u_pos[i] = 0;
            for (int q = 0; q < nw; q++) if (W[q] == n->ins[u * 6 + i]) { u_pos[i] = q; break; }
        }
    }

    int nr = 1 << nw;
    int kpa = n->k[p_a], kpj = n->k[p_j], ku = n->k[u];
    uint64_t ttpa = n->tt[p_a], ttpj = n->tt[p_j], ttu = n->tt[u];

    uint8_t va_buf[2048], vj_buf[2048];
    int n_sim = use_sdc ? nr : (2 * nr);
    for (int m = 0; m < nr; m++) {
        int pam_base = 0, pjm_base = 0;
        for (int i = 0; i < kpa; i++) if (i != pa_u && ((m >> pa_pos[i]) & 1)) pam_base |= (1 << i);
        for (int i = 0; i < kpj; i++) if (i != pj_u && ((m >> pj_pos[i]) & 1)) pjm_base |= (1 << i);
        if (use_sdc) {
            int um = 0;
            for (int i = 0; i < ku; i++) if ((m >> u_pos[i]) & 1) um |= (1 << i);
            int uv = (int)((ttu >> um) & 1ULL);
            int pam = pam_base | (uv ? (1 << pa_u) : 0);
            int pjm = pjm_base | (uv ? (1 << pj_u) : 0);
            va_buf[m] = (uint8_t)((ttpa >> pam) & 1ULL);
            vj_buf[m] = (uint8_t)((ttpj >> pjm) & 1ULL);
        } else {
            va_buf[2 * m]     = (uint8_t)((ttpa >> pam_base) & 1ULL);
            vj_buf[2 * m]     = (uint8_t)((ttpj >> pjm_base) & 1ULL);
            va_buf[2 * m + 1] = (uint8_t)((ttpa >> (pam_base | (1 << pa_u))) & 1ULL);
            vj_buf[2 * m + 1] = (uint8_t)((ttpj >> (pjm_base | (1 << pj_u))) & 1ULL);
        }
    }

    for (int ec = 0; ec <= max_e; ec++) {
        int max_mask = 1 << nzex;
        for (int emask = 0; emask < max_mask; emask++) {
            if (__builtin_popcount((unsigned)emask) != ec) continue;
            int cand[6], nk = 0, c_wpos[6];
            for (int i = 0; i < nzj; i++) { cand[nk] = Zj[i]; c_wpos[nk] = i; nk++; }
            for (int i = 0; i < nzex; i++) {
                if ((emask >> i) & 1) { cand[nk] = Zex[i]; c_wpos[nk] = nzj + i; nk++; }
            }
            cand[nk] = p_a; c_wpos[nk] = -1; nk++;

            uint64_t seen0 = 0ULL, seen1 = 0ULL;
            int conflict = 0;
            for (int s = 0; s < n_sim; s++) {
                int m = use_sdc ? s : (s >> 1);
                int idx = 0;
                for (int b = 0; b < nk - 1; b++) if ((m >> c_wpos[b]) & 1) idx |= (1 << b);
                if (va_buf[s]) idx |= (1 << (nk - 1));
                uint64_t bit = 1ULL << idx;
                if (vj_buf[s]) {
                    if (seen0 & bit) { conflict = 1; break; }
                    seen1 |= bit;
                } else {
                    if (seen1 & bit) { conflict = 1; break; }
                    seen0 |= bit;
                }
            }
            if (conflict) continue;

            uint64_t ntt = seen1;
            int tins[6], tk = nk;
            memcpy(tins, cand, (size_t)nk * sizeof(int));
            trim_lut(&tk, tins, &ntt);

            int ma = 0;
            for (int b = 0; b < tk; b++) {
                int a = (tins[b] == p_a) ? arr_a : n->arr[tins[b]];
                if (a > ma) ma = a;
            }
            int arr_new = ma + (tk >= 2 ? 1 : 0);
            if (depth_mode && arr_new > n->req[p_j]) continue;

            int t_wpos[6];
            for (int b = 0; b < tk; b++) {
                if (tins[b] == p_a) t_wpos[b] = -1;
                else {
                    t_wpos[b] = 0;
                    for (int q = 0; q < nw; q++) if (W[q] == tins[b]) { t_wpos[b] = q; break; }
                }
            }
            int v_ok = 1;
            for (int s = 0; s < n_sim; s++) {
                int m = use_sdc ? s : (s >> 1);
                int idx = 0;
                for (int b = 0; b < tk; b++) {
                    int bv = (t_wpos[b] < 0) ? (int)va_buf[s] : ((m >> t_wpos[b]) & 1);
                    if (bv) idx |= (1 << b);
                }
                if ((int)((ntt >> idx) & 1ULL) != (int)vj_buf[s]) { v_ok = 0; break; }
            }
            if (!v_ok) continue;

            memcpy(out_ins, tins, (size_t)tk * sizeof(int));
            *out_k = tk;
            *out_tt = ntt;
            if (out_arr) *out_arr = arr_new;
            return 1;
        }
    }
    return 0;
}

static int run_rule_35a_pasdc(CNet *n, int depth_mode, uint8_t *touched, int buf_cap,
                              int *stamp, int *cur_stamp, int *qbuf,
                              int *need_rebuild, UnifiedStats *st) {
    int hits = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!n->has_lut[u] || n->is_po[u] || n->k[u] < 2) continue;
        if (is_touched(touched, buf_cap, u)) continue;
        int m = n->fo[u];
        if (m < 2 || m > 8) continue;

        int ps[8], ok = 1;
        for (int i = 0; i < m; i++) {
            int p = n->fo_list[n->fo_off[u] + i];
            if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) { ok = 0; break; }
            for (int q = 0; q < i; q++) if (ps[q] == p) { ok = 0; break; }
            ps[i] = p;
        }
        if (!ok) continue;

        int can_abs[8], abs_k[8], abs_arr[8], abs_ins[8][6];
        uint64_t abs_tt[8];
        int n_abs = 0;
        for (int i = 0; i < m; i++) {
            can_abs[i] = compute_absorb_exact(n, ps[i], u, depth_mode,
                                              abs_ins[i], &abs_k[i], &abs_tt[i], &abs_arr[i]);
            if (can_abs[i]) n_abs++;
        }
        if (n_abs == 0) continue;

        int committed = 0;
        for (int ai = 0; ai < m && !committed; ai++) {
            if (!can_abs[ai]) continue;
            int p_a = ps[ai];
            int arr_a = abs_arr[ai];
            int new_ins[8][6], new_k[8], new_arr[8];
            uint64_t new_tt[8];
            int all_ok = 1, any_back_edge = 0, used_sdc = 0, burns = 0;
            if (depth_mode && arr_a > n->arr[p_a]) burns = 1;

            for (int j = 0; j < m; j++) {
                if (j == ai) {
                    new_k[j] = abs_k[ai];
                    memcpy(new_ins[j], abs_ins[ai], (size_t)abs_k[ai] * sizeof(int));
                    new_tt[j] = abs_tt[ai];
                    new_arr[j] = arr_a;
                    continue;
                }
                if (can_abs[j]) {
                    new_k[j] = abs_k[j];
                    memcpy(new_ins[j], abs_ins[j], (size_t)abs_k[j] * sizeof(int));
                    new_tt[j] = abs_tt[j];
                    new_arr[j] = abs_arr[j];
                    if (depth_mode && new_arr[j] > n->arr[ps[j]]) burns = 1;
                    continue;
                }
                int p_j = ps[j];
                if (n->topo_pos[p_a] > n->topo_pos[p_j]) {
                    if (is_in_tfo(n, p_j, p_a, stamp, cur_stamp, qbuf)) { all_ok = 0; break; }
                }
                int got = try_sub_parent_catalyst(n, u, p_a, arr_a, p_j, depth_mode, 0,
                                                  new_ins[j], &new_k[j], &new_tt[j], &new_arr[j]);
                if (!got) {
                    got = try_sub_parent_catalyst(n, u, p_a, arr_a, p_j, depth_mode, 1,
                                                  new_ins[j], &new_k[j], &new_tt[j], &new_arr[j]);
                    if (got) used_sdc = 1;
                }
                if (!got) { all_ok = 0; break; }
                if (depth_mode && new_arr[j] > n->arr[p_j]) burns = 1;
                int uses_pa = 0;
                for (int b = 0; b < new_k[j]; b++) if (new_ins[j][b] == p_a) { uses_pa = 1; break; }
                if (uses_pa && n->topo_pos[p_a] > n->topo_pos[p_j]) any_back_edge = 1;
            }
            if (!all_ok) continue;

            mark_touched(touched, buf_cap, u);
            n->has_lut[u] = 0;
            for (int j = 0; j < m; j++) {
                int p = ps[j];
                mark_touched(touched, buf_cap, p);
                n->k[p] = new_k[j];
                memcpy(&n->ins[p * 6], new_ins[j], (size_t)new_k[j] * sizeof(int));
                n->tt[p] = new_tt[j];
            }
            if (used_sdc) st->c_35a_pasdc_sdc++; else st->c_35a_pasdc++;
            hits++;
            committed = 1;
            if (any_back_edge || burns) {
                *need_rebuild = 1;
                return hits;
            }
        }
    }
    return hits;
}

/* ==================== Rule 35B: CFDC (Co-Fanin / Dual-Hub 2->1 & Cofactor-Wire) ==================== */
static int try_cfdc_pair(CNet *n, const LutHash *lh, int u1, int u2, int allow_b2,
                         int depth_mode, uint8_t *touched, int buf_cap,
                         int *need_rebuild, UnifiedStats *st) {
    if (u1 == u2) return 0;
    if (!n->has_lut[u1] || !n->has_lut[u2] || n->is_po[u1] || n->is_po[u2]) return 0;
    if (n->k[u1] < 2 || n->k[u2] < 2 || is_touched(touched, buf_cap, u1) || is_touched(touched, buf_cap, u2)) return 0;

    int is_chain = 0;
    for (int j = 0; j < n->k[u2]; j++) if (n->ins[u2 * 6 + j] == u1) { is_chain = 1; break; }
    if (!is_chain) {
        for (int j = 0; j < n->k[u1]; j++) if (n->ins[u1 * 6 + j] == u2) {
            int tmp = u1; u1 = u2; u2 = tmp; is_chain = 1; break;
        }
    }

    int max_s = allow_b2 ? 7 : 6;
    int S[12], ns = 0;
    for (int j = 0; j < n->k[u1]; j++) S[ns++] = n->ins[u1 * 6 + j];
    for (int j = 0; j < n->k[u2]; j++) {
        int x = n->ins[u2 * 6 + j];
        if (x == u1) continue;
        int dup = 0;
        for (int q = 0; q < ns; q++) if (S[q] == x) { dup = 1; break; }
        if (!dup) {
            if (ns >= max_s) return 0;
            S[ns++] = x;
        }
    }
    if (ns < 2 || ns > max_s) return 0;

    int P[16], np = 0;
    for (int i = 0; i < n->fo[u1]; i++) {
        int p = n->fo_list[n->fo_off[u1] + i];
        if (p == u2) continue;
        if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) return 0;
        int dup = 0;
        for (int q = 0; q < np; q++) if (P[q] == p) { dup = 1; break; }
        if (!dup) { if (np >= 12) return 0; P[np++] = p; }
    }
    for (int i = 0; i < n->fo[u2]; i++) {
        int p = n->fo_list[n->fo_off[u2] + i];
        if (p == u1) return 0;
        if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) return 0;
        int dup = 0;
        for (int q = 0; q < np; q++) if (P[q] == p) { dup = 1; break; }
        if (!dup) { if (np >= 12) return 0; P[np++] = p; }
    }
    if (np == 0) return 0;

    int min_p_tp = n->n_topo + 1;
    for (int i = 0; i < np; i++) if (n->topo_pos[P[i]] < min_p_tp) min_p_tp = n->topo_pos[P[i]];
    for (int i = 0; i < ns; i++) {
        if (n->has_lut[S[i]] && n->topo_pos[S[i]] >= min_p_tp) return 0;
    }

    int u1_pos[6], u2_pos[6], u2_u1_pin = -1;
    for (int j = 0; j < n->k[u1]; j++) {
        u1_pos[j] = 0;
        for (int q = 0; q < ns; q++) if (S[q] == n->ins[u1 * 6 + j]) { u1_pos[j] = q; break; }
    }
    for (int j = 0; j < n->k[u2]; j++) {
        if (n->ins[u2 * 6 + j] == u1) { u2_u1_pin = j; u2_pos[j] = -1; }
        else {
            u2_pos[j] = 0;
            for (int q = 0; q < ns; q++) if (S[q] == n->ins[u2 * 6 + j]) { u2_pos[j] = q; break; }
        }
    }
    int nr = 1 << ns;
    uint8_t v1[128], v2[128];
    for (int s = 0; s < nr; s++) {
        int m1 = 0;
        for (int j = 0; j < n->k[u1]; j++) if ((s >> u1_pos[j]) & 1) m1 |= (1 << j);
        v1[s] = (uint8_t)((n->tt[u1] >> m1) & 1ULL);
        int m2 = (u2_u1_pin >= 0 && v1[s]) ? (1 << u2_u1_pin) : 0;
        for (int j = 0; j < n->k[u2]; j++) {
            if (j == u2_u1_pin) continue;
            if ((s >> u2_pos[j]) & 1) m2 |= (1 << j);
        }
        v2[s] = (uint8_t)((n->tt[u2] >> m2) & 1ULL);
    }

    /* Sub-rule 35B-1: Pure 2 -> 1 Single-Helper Collapse (|S| <= 6) */
    if (ns <= 6) {
        uint64_t adj[64];
        memset(adj, 0, (size_t)nr * sizeof(uint64_t));

        int p_sp_mask[12], p_nr[12], p_ns[12];
        int p_sp_idx[12][6], p_rp_wire[12][6];
        uint32_t p_cof[12][64];
        int ok1 = 1;

        for (int pi = 0; pi < np; pi++) {
            int p = P[pi];
            int sp_mask = 0, nsp = 0, nrp = 0;
            int pin_kind[6], pin_idx[6];
            for (int j = 0; j < n->k[p]; j++) {
                int w = n->ins[p * 6 + j];
                if (w == u1) { pin_kind[j] = 0; pin_idx[j] = 0; }
                else if (w == u2) { pin_kind[j] = 1; pin_idx[j] = 0; }
                else {
                    int sidx = -1;
                    for (int q = 0; q < ns; q++) if (S[q] == w) { sidx = q; break; }
                    if (sidx >= 0) {
                        pin_kind[j] = 2; pin_idx[j] = sidx;
                        sp_mask |= (1 << sidx);
                        p_sp_idx[pi][nsp++] = sidx;
                    } else {
                        pin_kind[j] = 3; pin_idx[j] = nrp;
                        p_rp_wire[pi][nrp++] = w;
                    }
                }
            }
            if (nsp + nrp + 1 > 6) { ok1 = 0; break; }
            p_sp_mask[pi] = sp_mask;
            p_ns[pi] = nsp;
            p_nr[pi] = nrp;

            int r_rows = 1 << nrp;
            uint64_t ttp = n->tt[p];
            int kp = n->k[p];
            for (int s = 0; s < nr; s++) {
                uint32_t cof = 0;
                int base_m = 0;
                for (int j = 0; j < kp; j++) {
                    if (pin_kind[j] == 0 && v1[s]) base_m |= (1 << j);
                    else if (pin_kind[j] == 1 && v2[s]) base_m |= (1 << j);
                    else if (pin_kind[j] == 2 && ((s >> pin_idx[j]) & 1)) base_m |= (1 << j);
                }
                for (int r = 0; r < r_rows; r++) {
                    int pm = base_m;
                    for (int j = 0; j < kp; j++) {
                        if (pin_kind[j] == 3 && ((r >> pin_idx[j]) & 1)) pm |= (1 << j);
                    }
                    if ((ttp >> pm) & 1ULL) cof |= (1U << r);
                }
                p_cof[pi][s] = cof;
            }
            for (int s1 = 0; s1 < nr; s1++) {
                int k1 = s1 & sp_mask;
                uint32_t c1 = p_cof[pi][s1];
                for (int s2 = s1 + 1; s2 < nr; s2++) {
                    if ((s2 & sp_mask) == k1 && p_cof[pi][s2] != c1) {
                        adj[s1] |= (1ULL << s2);
                        adj[s2] |= (1ULL << s1);
                    }
                }
            }
        }

        uint64_t h_tt = 0ULL;
        if (ok1 && bfs_2color64(nr, adj, &h_tt)) {
            int h_ins[6], hk = ns;
            memcpy(h_ins, S, (size_t)ns * sizeof(int));
            uint64_t h_tt_trim = h_tt & mask_k(ns);
            trim_lut(&hk, h_ins, &h_tt_trim);

            int cse_w = -1, cse_flip = 0;
            if (hk >= 2) {
                int fw_flip = 0;
                int fw = lhash_find(lh, hk, h_ins, h_tt_trim, &fw_flip);
                if (fw >= 0 && fw != u1 && fw != u2 && !is_touched(touched, buf_cap, fw) &&
                    n->topo_pos[fw] < min_p_tp) {
                    cse_w = fw;
                    cse_flip = fw_flip;
                }
            }
            int h_arr = 0;
            if (cse_w >= 0) h_arr = n->arr[cse_w];
            else {
                int ma = 0;
                for (int j = 0; j < hk; j++) if (n->arr[h_ins[j]] > ma) ma = n->arr[h_ins[j]];
                h_arr = ma + (hk >= 2 ? 1 : 0);
            }

            int h_wire_rep = -100, h_const = -1;
            if (cse_w >= 0) h_wire_rep = cse_w;
            else if (hk == 0) h_const = (int)(h_tt_trim & 1ULL);
            else if (hk == 1) {
                h_wire_rep = h_ins[0];
                if ((h_tt_trim & 3ULL) == 1ULL) cse_flip = 1;
            }

            int new_p_ins[12][6], new_p_k[12], burns = 0;
            uint64_t new_p_tt[12];
            int all_p_ok = 1;

            for (int pi = 0; pi < np; pi++) {
                int p = P[pi];
                int nsp = p_ns[pi], nrp = p_nr[pi];
                int cins[6], ck = 0;
                for (int j = 0; j < nrp; j++) cins[ck++] = p_rp_wire[pi][j];
                for (int j = 0; j < nsp; j++) cins[ck++] = S[p_sp_idx[pi][j]];
                int h_pin = -1;
                if (h_const < 0) { h_pin = ck; cins[ck++] = h_wire_rep; }

                uint64_t ntt = 0ULL, filled = 0ULL;
                int r_rows = 1 << nrp;
                for (int s = 0; s < nr; s++) {
                    int hb = (int)((h_tt >> s) & 1ULL) ^ cse_flip;
                    int sp_bits = 0;
                    for (int j = 0; j < nsp; j++) if ((s >> p_sp_idx[pi][j]) & 1) sp_bits |= (1 << j);
                    uint32_t cof = p_cof[pi][s];
                    for (int r = 0; r < r_rows; r++) {
                        int idx = r | (sp_bits << nrp);
                        if (h_pin >= 0 && hb) idx |= (1 << h_pin);
                        int bit = (int)((cof >> r) & 1U);
                        if ((filled >> idx) & 1ULL) {
                            if ((int)((ntt >> idx) & 1ULL) != bit) { all_p_ok = 0; break; }
                        } else {
                            filled |= (1ULL << idx);
                            if (bit) ntt |= (1ULL << idx);
                        }
                    }
                    if (!all_p_ok) break;
                }
                if (!all_p_ok) break;
                trim_lut(&ck, cins, &ntt);
                if (depth_mode) {
                    int ma = 0;
                    for (int j = 0; j < ck; j++) {
                        int a = (cins[j] == -100) ? h_arr : n->arr[cins[j]];
                        if (a > ma) ma = a;
                    }
                    int na = ma + (ck >= 2 ? 1 : 0);
                    if (na > n->req[p]) { all_p_ok = 0; break; }
                    if (na > n->arr[p]) burns = 1;
                }
                memcpy(new_p_ins[pi], cins, (size_t)ck * sizeof(int));
                new_p_k[pi] = ck;
                new_p_tt[pi] = ntt;
            }

            if (all_p_ok) {
                int need_new_h = 0;
                for (int pi = 0; pi < np; pi++)
                    for (int j = 0; j < new_p_k[pi]; j++)
                        if (new_p_ins[pi][j] == -100) need_new_h = 1;

                int h_id = -1;
                if (need_new_h) {
                    h_id = cnet_new_node(n);
                    n->has_lut[h_id] = 1;
                    n->k[h_id] = hk;
                    memcpy(&n->ins[h_id * 6], h_ins, (size_t)hk * sizeof(int));
                    n->tt[h_id] = h_tt_trim;
                }
                mark_touched(touched, buf_cap, u1);
                mark_touched(touched, buf_cap, u2);
                n->has_lut[u1] = 0; n->has_lut[u2] = 0;
                for (int pi = 0; pi < np; pi++) {
                    int p = P[pi];
                    mark_touched(touched, buf_cap, p);
                    for (int j = 0; j < new_p_k[pi]; j++) {
                        if (new_p_ins[pi][j] == -100) new_p_ins[pi][j] = h_id;
                    }
                    n->k[p] = new_p_k[pi];
                    memcpy(&n->ins[p * 6], new_p_ins[pi], (size_t)new_p_k[pi] * sizeof(int));
                    n->tt[p] = new_p_tt[pi];
                }
                st->c_35b1_cfdc++;
                if (!need_new_h) st->c_35b_cse_bonus++;
                if (burns) *need_rebuild = 1;
                return 1;
            }
        }
    }

    /* Sub-rule 35B-2: Cofactor-Wire Factoring {u1, u2} -> {h(S\{x}), x} (|S| <= 7) */
    if (allow_b2 && ns >= 3 && ns <= 7) {
        int ns2 = ns - 1;
        int nr2 = 1 << ns2;
        for (int xi = 0; xi < ns; xi++) {
            int xw = S[xi];
            int S2[6], q2 = 0;
            for (int j = 0; j < ns; j++) if (j != xi) S2[q2++] = S[j];

            int p_sp_mask[12], p_nr[12], p_ns[12];
            int p_sp_idx[12][6], p_rp_wire[12][6];
            int p_pin_kind[12][6], p_pin_idx[12][6];
            int ok2 = 1;
            for (int pi = 0; pi < np; pi++) {
                int p = P[pi];
                int sp_mask = 0, nsp = 0, nrp = 0;
                for (int j = 0; j < n->k[p]; j++) {
                    int w = n->ins[p * 6 + j];
                    if (w == u1) { p_pin_kind[pi][j] = 0; p_pin_idx[pi][j] = 0; }
                    else if (w == u2) { p_pin_kind[pi][j] = 1; p_pin_idx[pi][j] = 0; }
                    else if (w == xw) { p_pin_kind[pi][j] = 4; p_pin_idx[pi][j] = 0; }
                    else {
                        int sidx = -1;
                        for (int q = 0; q < ns2; q++) if (S2[q] == w) { sidx = q; break; }
                        if (sidx >= 0) {
                            p_pin_kind[pi][j] = 2; p_pin_idx[pi][j] = sidx;
                            sp_mask |= (1 << sidx);
                            p_sp_idx[pi][nsp++] = sidx;
                        } else {
                            p_pin_kind[pi][j] = 3; p_pin_idx[pi][j] = nrp;
                            p_rp_wire[pi][nrp++] = w;
                        }
                    }
                }
                if (nsp + nrp + 2 > 6) { ok2 = 0; break; }
                p_sp_mask[pi] = sp_mask;
                p_ns[pi] = nsp;
                p_nr[pi] = nrp;
            }
            if (!ok2) continue;

            uint64_t adj[64];
            memset(adj, 0, (size_t)nr2 * sizeof(uint64_t));
            uint64_t p_cof[12][64];

            for (int pi = 0; pi < np; pi++) {
                int p = P[pi];
                int nrp = p_nr[pi], sp_mask = p_sp_mask[pi];
                int r_rows = 1 << nrp;
                uint64_t ttp = n->tt[p];
                int kp = n->k[p];
                for (int s2 = 0; s2 < nr2; s2++) {
                    int s_low = s2 & ((1 << xi) - 1);
                    int s_hi  = s2 >> xi;
                    int s_x0  = s_low | (s_hi << (xi + 1));
                    int s_x1  = s_x0 | (1 << xi);
                    uint64_t cof = 0ULL;
                    for (int xv = 0; xv < 2; xv++) {
                        int sf = xv ? s_x1 : s_x0;
                        int base_m = 0;
                        for (int j = 0; j < kp; j++) {
                            int pk = p_pin_kind[pi][j];
                            if (pk == 0 && v1[sf]) base_m |= (1 << j);
                            else if (pk == 1 && v2[sf]) base_m |= (1 << j);
                            else if (pk == 2 && ((s2 >> p_pin_idx[pi][j]) & 1)) base_m |= (1 << j);
                            else if (pk == 4 && xv) base_m |= (1 << j);
                        }
                        for (int r = 0; r < r_rows; r++) {
                            int pm = base_m;
                            for (int j = 0; j < kp; j++) {
                                if (p_pin_kind[pi][j] == 3 && ((r >> p_pin_idx[pi][j]) & 1)) pm |= (1 << j);
                            }
                            if ((ttp >> pm) & 1ULL) cof |= (1ULL << (r | (xv << nrp)));
                        }
                    }
                    p_cof[pi][s2] = cof;
                }
                for (int a = 0; a < nr2; a++) {
                    int ka = a & sp_mask;
                    uint64_t ca = p_cof[pi][a];
                    for (int b = a + 1; b < nr2; b++) {
                        if ((b & sp_mask) == ka && p_cof[pi][b] != ca) {
                            adj[a] |= (1ULL << b);
                            adj[b] |= (1ULL << a);
                        }
                    }
                }
            }

            uint64_t h_tt = 0ULL;
            if (!bfs_2color64(nr2, adj, &h_tt)) continue;

            int h_ins[6], hk = ns2;
            memcpy(h_ins, S2, (size_t)ns2 * sizeof(int));
            uint64_t h_tt_trim = h_tt & mask_k(ns2);
            trim_lut(&hk, h_ins, &h_tt_trim);

            int cse_w = -1, cse_flip = 0;
            if (hk >= 2) {
                int fw_flip = 0;
                int fw = lhash_find(lh, hk, h_ins, h_tt_trim, &fw_flip);
                if (fw >= 0 && fw != u1 && fw != u2 && !is_touched(touched, buf_cap, fw) &&
                    n->topo_pos[fw] < min_p_tp) {
                    cse_w = fw;
                    cse_flip = fw_flip;
                }
            }
            int h_arr = 0;
            if (cse_w >= 0) h_arr = n->arr[cse_w];
            else {
                int ma = 0;
                for (int j = 0; j < hk; j++) if (n->arr[h_ins[j]] > ma) ma = n->arr[h_ins[j]];
                h_arr = ma + (hk >= 2 ? 1 : 0);
            }

            int h_wire_rep = -100, h_const = -1;
            if (cse_w >= 0) h_wire_rep = cse_w;
            else if (hk == 0) h_const = (int)(h_tt_trim & 1ULL);
            else if (hk == 1) {
                h_wire_rep = h_ins[0];
                if ((h_tt_trim & 3ULL) == 1ULL) cse_flip = 1;
            }

            int new_p_ins[12][6], new_p_k[12], burns = 0;
            uint64_t new_p_tt[12];
            int all_p_ok = 1;
            for (int pi = 0; pi < np; pi++) {
                int p = P[pi];
                int nsp = p_ns[pi], nrp = p_nr[pi];
                int cins[6], ck = 0;
                for (int j = 0; j < nrp; j++) cins[ck++] = p_rp_wire[pi][j];
                cins[ck++] = xw;
                for (int j = 0; j < nsp; j++) cins[ck++] = S2[p_sp_idx[pi][j]];
                int h_pin = -1;
                if (h_const < 0) { h_pin = ck; cins[ck++] = h_wire_rep; }

                uint64_t ntt = 0ULL, filled = 0ULL;
                int rx_rows = 1 << (nrp + 1);
                for (int s2 = 0; s2 < nr2; s2++) {
                    int hb = (int)((h_tt >> s2) & 1ULL) ^ cse_flip;
                    int sp_bits = 0;
                    for (int j = 0; j < nsp; j++) if ((s2 >> p_sp_idx[pi][j]) & 1) sp_bits |= (1 << j);
                    uint64_t cof = p_cof[pi][s2];
                    for (int rx = 0; rx < rx_rows; rx++) {
                        int idx = rx | (sp_bits << (nrp + 1));
                        if (h_pin >= 0 && hb) idx |= (1 << h_pin);
                        int bit = (int)((cof >> rx) & 1ULL);
                        if ((filled >> idx) & 1ULL) {
                            if ((int)((ntt >> idx) & 1ULL) != bit) { all_p_ok = 0; break; }
                        } else {
                            filled |= (1ULL << idx);
                            if (bit) ntt |= (1ULL << idx);
                        }
                    }
                    if (!all_p_ok) break;
                }
                if (!all_p_ok) break;
                trim_lut(&ck, cins, &ntt);
                if (depth_mode) {
                    int ma = 0;
                    for (int j = 0; j < ck; j++) {
                        int a = (cins[j] == -100) ? h_arr : n->arr[cins[j]];
                        if (a > ma) ma = a;
                    }
                    int na = ma + (ck >= 2 ? 1 : 0);
                    if (na > n->req[p]) { all_p_ok = 0; break; }
                    if (na > n->arr[p]) burns = 1;
                }
                memcpy(new_p_ins[pi], cins, (size_t)ck * sizeof(int));
                new_p_k[pi] = ck;
                new_p_tt[pi] = ntt;
            }
            if (!all_p_ok) continue;

            int need_new_h = 0;
            for (int pi = 0; pi < np; pi++)
                for (int j = 0; j < new_p_k[pi]; j++)
                    if (new_p_ins[pi][j] == -100) need_new_h = 1;

            int h_id = -1;
            if (need_new_h) {
                h_id = cnet_new_node(n);
                n->has_lut[h_id] = 1;
                n->k[h_id] = hk;
                memcpy(&n->ins[h_id * 6], h_ins, (size_t)hk * sizeof(int));
                n->tt[h_id] = h_tt_trim;
            }
            mark_touched(touched, buf_cap, u1);
            mark_touched(touched, buf_cap, u2);
            n->has_lut[u1] = 0; n->has_lut[u2] = 0;
            for (int pi = 0; pi < np; pi++) {
                int p = P[pi];
                mark_touched(touched, buf_cap, p);
                for (int j = 0; j < new_p_k[pi]; j++) {
                    if (new_p_ins[pi][j] == -100) new_p_ins[pi][j] = h_id;
                }
                n->k[p] = new_p_k[pi];
                memcpy(&n->ins[p * 6], new_p_ins[pi], (size_t)new_p_k[pi] * sizeof(int));
                n->tt[p] = new_p_tt[pi];
            }
            st->c_35b2_cofactor++;
            if (!need_new_h) st->c_35b_cse_bonus++;
            if (burns) *need_rebuild = 1;
            return 1;
        }
    }
    return 0;
}

typedef struct {
    uint64_t key;
    int nodes[12];
    int cnt;
} TripBucket;

static int run_rule_35b_cfdc(CNet *n, const LutHash *lh, int depth_mode, uint8_t *touched,
                             int buf_cap, int *need_rebuild, UnifiedStats *st) {
    int hits = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int p = n->topo[ti];
        if (!n->has_lut[p] || n->k[p] < 2 || is_touched(touched, buf_cap, p)) continue;
        int kp = n->k[p], pins[6];
        memcpy(pins, &n->ins[p * 6], (size_t)kp * sizeof(int));
        for (int a = 0; a < kp; a++) {
            int u1 = pins[a];
            if (!n->has_lut[u1] || n->is_po[u1] || is_touched(touched, buf_cap, u1)) continue;
            for (int b = a + 1; b < kp; b++) {
                int u2 = pins[b];
                if (!n->has_lut[u2] || n->is_po[u2] || is_touched(touched, buf_cap, u2)) continue;
                if (try_cfdc_pair(n, lh, u1, u2, 1, depth_mode, touched, buf_cap, need_rebuild, st)) {
                    hits++;
                    if (*need_rebuild) return hits;
                    break;
                }
            }
            if (is_touched(touched, buf_cap, p)) break;
        }
    }

    for (int ti = 0; ti < n->n_topo; ti++) {
        int u2 = n->topo[ti];
        if (!n->has_lut[u2] || n->is_po[u2] || n->k[u2] < 2 || is_touched(touched, buf_cap, u2)) continue;
        int k2 = n->k[u2], pins[6];
        memcpy(pins, &n->ins[u2 * 6], (size_t)k2 * sizeof(int));
        for (int j = 0; j < k2; j++) {
            int u1 = pins[j];
            if (!n->has_lut[u1] || n->is_po[u1] || is_touched(touched, buf_cap, u1) || n->fo[u1] > 4) continue;
            if (try_cfdc_pair(n, lh, u1, u2, 1, depth_mode, touched, buf_cap, need_rebuild, st)) {
                hits++;
                if (*need_rebuild) return hits;
                break;
            }
        }
    }

    int hcap = 4096;
    while (hcap < n->n_topo * 8) hcap *= 2;
    TripBucket *ht = (TripBucket *)calloc((size_t)hcap, sizeof(TripBucket));
    int hmask = hcap - 1;

    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!n->has_lut[u] || n->is_po[u] || is_touched(touched, buf_cap, u) || n->k[u] < 3 || n->fo[u] > 4) continue;
        int ku = n->k[u], s_ins[6];
        memcpy(s_ins, &n->ins[u * 6], (size_t)ku * sizeof(int));
        for (int i = 0; i < ku; i++)
            for (int j = i + 1; j < ku; j++)
                if (s_ins[j] < s_ins[i]) { int t = s_ins[i]; s_ins[i] = s_ins[j]; s_ins[j] = t; }

        int seen_v[64], n_seen = 0;
        for (int a = 0; a < ku && !is_touched(touched, buf_cap, u); a++) {
            for (int b = a + 1; b < ku && !is_touched(touched, buf_cap, u); b++) {
                for (int c = b + 1; c < ku && !is_touched(touched, buf_cap, u); c++) {
                    uint64_t key = triple_key(s_ins[a], s_ins[b], s_ins[c]);
                    uint64_t h = ((key * 0x9e3779b97f4a7c15ULL) >> 32) ^ (key * 0xbf58476d1ce4e5b9ULL);
                    h &= (uint64_t)hmask;
                    int probe = 0;
                    while (ht[h].cnt > 0 && ht[h].key != key && probe < 12) {
                        h = (h + 1) & (uint64_t)hmask;
                        probe++;
                    }
                    if (ht[h].cnt > 0 && ht[h].key == key) {
                        for (int bi = 0; bi < ht[h].cnt && !is_touched(touched, buf_cap, u); bi++) {
                            int v = ht[h].nodes[bi];
                            if (v == u || is_touched(touched, buf_cap, v) || !n->has_lut[v]) continue;
                            int dup = 0;
                            for (int q = 0; q < n_seen; q++) if (seen_v[q] == v) { dup = 1; break; }
                            if (dup) continue;
                            if (n_seen < 64) seen_v[n_seen++] = v;
                            if (try_cfdc_pair(n, lh, v, u, 0, depth_mode, touched, buf_cap, need_rebuild, st)) {
                                hits++;
                                if (*need_rebuild) { free(ht); return hits; }
                                break;
                            }
                        }
                        if (!is_touched(touched, buf_cap, u) && ht[h].cnt < 12) ht[h].nodes[ht[h].cnt++] = u;
                    } else if (ht[h].cnt == 0) {
                        ht[h].key = key;
                        ht[h].nodes[0] = u;
                        ht[h].cnt = 1;
                    }
                }
            }
        }
    }
    free(ht);
    return hits;
}

/* ==================== Rule 35C: BSAPC (Bijective Split-Absorb Pair Collapse) ==================== */
static int run_rule_35c_bsapc(CNet *n, const LutHash *lh, int depth_mode, uint8_t *touched, int buf_cap,
                              int *stamp, int *cur_stamp, int *qbuf,
                              int *need_rebuild, UnifiedStats *st) {
    int hits = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int p_a = n->topo[ti];
        if (!n->has_lut[p_a] || n->k[p_a] < 3 || is_touched(touched, buf_cap, p_a)) continue;
        int kpa = n->k[p_a], pa_pins[6];
        memcpy(pa_pins, &n->ins[p_a * 6], (size_t)kpa * sizeof(int));

        for (int i1 = 0; i1 < kpa && !is_touched(touched, buf_cap, p_a); i1++) {
            int u1 = pa_pins[i1];
            if (!n->has_lut[u1] || n->is_po[u1] || is_touched(touched, buf_cap, u1) || n->k[u1] < 2) continue;
            int m = n->fo[u1];
            if (m < 2 || m > 6) continue;
            int lin1 = 1;
            for (int rm = 0; rm < (1 << kpa); rm++) {
                if (!(rm & (1 << i1))) {
                    if (((n->tt[p_a] >> rm) & 1ULL) == ((n->tt[p_a] >> (rm | (1 << i1))) & 1ULL)) {
                        lin1 = 0; break;
                    }
                }
            }
            if (!lin1) continue;

            for (int i2 = i1 + 1; i2 < kpa && !is_touched(touched, buf_cap, p_a) && !is_touched(touched, buf_cap, u1); i2++) {
                int u2 = pa_pins[i2];
                if (!n->has_lut[u2] || n->is_po[u2] || is_touched(touched, buf_cap, u2) || n->k[u2] < 2) continue;
                if (n->fo[u2] != m) continue;
                int lin2 = 1;
                for (int rm = 0; rm < (1 << kpa); rm++) {
                    if (!(rm & (1 << i2))) {
                        if (((n->tt[p_a] >> rm) & 1ULL) == ((n->tt[p_a] >> (rm | (1 << i2))) & 1ULL)) {
                            lin2 = 0; break;
                        }
                    }
                }
                if (!lin2) continue;

                int edge12 = 0;
                for (int q = 0; q < n->k[u1]; q++) if (n->ins[u1 * 6 + q] == u2) edge12 = 1;
                for (int q = 0; q < n->k[u2]; q++) if (n->ins[u2 * 6 + q] == u1) edge12 = 1;
                if (edge12) continue;

                int P[6], same_p = 1;
                for (int q = 0; q < m; q++) {
                    int p = n->fo_list[n->fo_off[u1] + q];
                    if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) { same_p = 0; break; }
                    P[q] = p;
                }
                if (!same_p) continue;
                for (int q = 0; q < m; q++) {
                    int p = n->fo_list[n->fo_off[u2] + q], found = 0;
                    for (int r = 0; r < m; r++) if (P[r] == p) { found = 1; break; }
                    if (!found) { same_p = 0; break; }
                }
                if (!same_p) continue;

                int W[4], nw = 0, w_pin[4];
                for (int q = 0; q < kpa; q++) {
                    if (q == i1 || q == i2) continue;
                    W[nw] = pa_pins[q]; w_pin[nw] = q; nw++;
                }
                int all_co_ok = 1, any_back = 0;
                for (int q = 0; q < m; q++) {
                    int pj = P[q];
                    if (pj == p_a) continue;
                    for (int wi = 0; wi < nw; wi++) {
                        int found = 0;
                        for (int r = 0; r < n->k[pj]; r++) if (n->ins[pj * 6 + r] == W[wi]) { found = 1; break; }
                        if (!found) { all_co_ok = 0; break; }
                    }
                    if (!all_co_ok) break;
                    if (n->topo_pos[p_a] > n->topo_pos[pj]) {
                        if (is_in_tfo(n, pj, p_a, stamp, cur_stamp, qbuf)) { all_co_ok = 0; break; }
                        any_back = 1;
                    }
                }
                if (!all_co_ok) continue;

                uint8_t d[16];
                for (int wm = 0; wm < (1 << nw); wm++) {
                    int pm = 0;
                    for (int wi = 0; wi < nw; wi++) if ((wm >> wi) & 1) pm |= (1 << w_pin[wi]);
                    d[wm] = (uint8_t)((n->tt[p_a] >> pm) & 1ULL);
                }

                int done_pair = 0;
                for (int swap = 0; swap < 2 && !done_pair; swap++) {
                    int a_u1 = swap ? u2 : u1;
                    int a_u2 = swap ? u1 : u2;
                    for (int amask = 0; amask < (1 << nw) && !done_pair; amask++) {
                        int bmask = ((1 << nw) - 1) ^ amask;
                        int sep = 1;
                        for (int wm = 0; wm < (1 << nw); wm++) {
                            int am = wm & amask, bm = wm & bmask;
                            if ((d[wm] ^ d[am] ^ d[bm] ^ d[0]) != 0) { sep = 0; break; }
                        }
                        if (!sep) continue;

                        int h_ins[12], hk = 0;
                        for (int q = 0; q < n->k[a_u1]; q++) h_ins[hk++] = n->ins[a_u1 * 6 + q];
                        for (int wi = 0; wi < nw; wi++) {
                            if ((amask >> wi) & 1) {
                                int dup = 0;
                                for (int q = 0; q < hk; q++) if (h_ins[q] == W[wi]) { dup = 1; break; }
                                if (!dup) h_ins[hk++] = W[wi];
                            }
                        }
                        if (hk > 6) continue;

                        int pa_new_ins[12], pak = 0;
                        for (int q = 0; q < n->k[a_u2]; q++) pa_new_ins[pak++] = n->ins[a_u2 * 6 + q];
                        for (int wi = 0; wi < nw; wi++) {
                            if ((bmask >> wi) & 1) {
                                int dup = 0;
                                for (int q = 0; q < pak; q++) if (pa_new_ins[q] == W[wi]) { dup = 1; break; }
                                if (!dup) pa_new_ins[pak++] = W[wi];
                            }
                        }
                        if (pak + 1 > 6) continue;

                        int u1_hp[6], w_hp[4];
                        for (int q = 0; q < n->k[a_u1]; q++) {
                            u1_hp[q] = 0;
                            for (int r = 0; r < hk; r++) if (h_ins[r] == n->ins[a_u1 * 6 + q]) { u1_hp[q] = r; break; }
                        }
                        for (int wi = 0; wi < nw; wi++) {
                            w_hp[wi] = -1;
                            if ((amask >> wi) & 1) {
                                for (int r = 0; r < hk; r++) if (h_ins[r] == W[wi]) { w_hp[wi] = r; break; }
                            }
                        }
                        uint64_t h_tt = 0ULL;
                        for (int hm = 0; hm < (1 << hk); hm++) {
                            int um = 0;
                            for (int q = 0; q < n->k[a_u1]; q++) if ((hm >> u1_hp[q]) & 1) um |= (1 << q);
                            int uv = (int)((n->tt[a_u1] >> um) & 1ULL);
                            int am = 0;
                            for (int wi = 0; wi < nw; wi++) if (w_hp[wi] >= 0 && ((hm >> w_hp[wi]) & 1)) am |= (1 << wi);
                            if (uv ^ d[am] ^ d[0]) h_tt |= (1ULL << hm);
                        }
                        trim_lut(&hk, h_ins, &h_tt);

                        int min_p_tp = n->n_topo + 1;
                        for (int q = 0; q < m; q++) if (n->topo_pos[P[q]] < min_p_tp) min_p_tp = n->topo_pos[P[q]];
                        int cse_w = -1, cse_flip = 0;
                        if (hk >= 2) {
                            int fw_flip = 0;
                            int fw = lhash_find(lh, hk, h_ins, h_tt, &fw_flip);
                            if (fw >= 0 && fw != u1 && fw != u2 && !is_touched(touched, buf_cap, fw) && n->topo_pos[fw] < min_p_tp) {
                                cse_w = fw;
                                cse_flip = fw_flip;
                            }
                        }
                        int h_arr = 0;
                        if (cse_w >= 0) h_arr = n->arr[cse_w];
                        else {
                            int ma = 0;
                            for (int q = 0; q < hk; q++) if (n->arr[h_ins[q]] > ma) ma = n->arr[h_ins[q]];
                            h_arr = ma + (hk >= 2 ? 1 : 0);
                        }

                        int h_rep = (cse_w >= 0) ? cse_w : -100;
                        int h_pin_pa = pak;
                        pa_new_ins[pak++] = h_rep;
                        int u2_pp[6], w_pp[4];
                        for (int q = 0; q < n->k[a_u2]; q++) {
                            u2_pp[q] = 0;
                            for (int r = 0; r < pak; r++) if (pa_new_ins[r] == n->ins[a_u2 * 6 + q]) { u2_pp[q] = r; break; }
                        }
                        for (int wi = 0; wi < nw; wi++) {
                            w_pp[wi] = -1;
                            if ((bmask >> wi) & 1) {
                                for (int r = 0; r < pak; r++) if (pa_new_ins[r] == W[wi]) { w_pp[wi] = r; break; }
                            }
                        }
                        uint64_t pa_new_tt = 0ULL;
                        for (int pm = 0; pm < (1 << pak); pm++) {
                            int hv = ((pm >> h_pin_pa) & 1) ^ cse_flip;
                            int um = 0;
                            for (int q = 0; q < n->k[a_u2]; q++) if ((pm >> u2_pp[q]) & 1) um |= (1 << q);
                            int uv = (int)((n->tt[a_u2] >> um) & 1ULL);
                            int bm = 0;
                            for (int wi = 0; wi < nw; wi++) if (w_pp[wi] >= 0 && ((pm >> w_pp[wi]) & 1)) bm |= (1 << wi);
                            if (hv ^ uv ^ d[bm]) pa_new_tt |= (1ULL << pm);
                        }
                        trim_lut(&pak, pa_new_ins, &pa_new_tt);

                        int pa_arr = 0;
                        for (int q = 0; q < pak; q++) {
                            int a = (pa_new_ins[q] == -100) ? h_arr : n->arr[pa_new_ins[q]];
                            if (a > pa_arr) pa_arr = a;
                        }
                        pa_arr += (pak >= 2 ? 1 : 0);
                        if (depth_mode && pa_arr > n->req[p_a]) continue;
                        int burns = (depth_mode && pa_arr > n->arr[p_a]);

                        int new_pj_ins[6][6], new_pj_k[6];
                        uint64_t new_pj_tt[6];
                        int co_ok = 1;
                        for (int qi = 0; qi < m; qi++) {
                            int pj = P[qi];
                            if (pj == p_a) continue;
                            int kpj = n->k[pj];
                            int cins[6], p_a1 = -1, p_a2 = -1, w_jp[4];
                            memcpy(cins, &n->ins[pj * 6], (size_t)kpj * sizeof(int));
                            for (int r = 0; r < kpj; r++) {
                                if (cins[r] == a_u1) { p_a1 = r; cins[r] = h_rep; }
                                else if (cins[r] == a_u2) { p_a2 = r; cins[r] = p_a; }
                            }
                            if (p_a1 < 0 || p_a2 < 0) { co_ok = 0; break; }
                            for (int wi = 0; wi < nw; wi++) {
                                w_jp[wi] = -1;
                                for (int r = 0; r < kpj; r++) if (n->ins[pj * 6 + r] == W[wi]) { w_jp[wi] = r; break; }
                                if (w_jp[wi] < 0) { co_ok = 0; break; }
                            }
                            if (!co_ok) break;

                            uint64_t ntt = 0ULL;
                            for (int nm = 0; nm < (1 << kpj); nm++) {
                                int hv = ((nm >> p_a1) & 1) ^ cse_flip;
                                int pav = (nm >> p_a2) & 1;
                                int am = 0, bm = 0;
                                for (int wi = 0; wi < nw; wi++) {
                                    if ((nm >> w_jp[wi]) & 1) {
                                        if ((amask >> wi) & 1) am |= (1 << wi);
                                        else bm |= (1 << wi);
                                    }
                                }
                                int rec_u1 = hv ^ d[am] ^ d[0];
                                int rec_u2 = pav ^ hv ^ d[bm];
                                int om = nm & ~(1 << p_a1) & ~(1 << p_a2);
                                if (rec_u1) om |= (1 << p_a1);
                                if (rec_u2) om |= (1 << p_a2);
                                if ((n->tt[pj] >> om) & 1ULL) ntt |= (1ULL << nm);
                            }
                            int ck = kpj;
                            trim_lut(&ck, cins, &ntt);
                            if (depth_mode) {
                                int ma = 0;
                                for (int r = 0; r < ck; r++) {
                                    int a = (cins[r] == -100) ? h_arr :
                                            (cins[r] == p_a) ? pa_arr : n->arr[cins[r]];
                                    if (a > ma) ma = a;
                                }
                                int na = ma + (ck >= 2 ? 1 : 0);
                                if (na > n->req[pj]) { co_ok = 0; break; }
                                if (na > n->arr[pj]) burns = 1;
                            }
                            memcpy(new_pj_ins[qi], cins, (size_t)ck * sizeof(int));
                            new_pj_k[qi] = ck;
                            new_pj_tt[qi] = ntt;
                        }
                        if (!co_ok) continue;

                        int h_id = (cse_w >= 0) ? cse_w : cnet_new_node(n);
                        if (cse_w < 0) {
                            n->has_lut[h_id] = 1;
                            n->k[h_id] = hk;
                            memcpy(&n->ins[h_id * 6], h_ins, (size_t)hk * sizeof(int));
                            n->tt[h_id] = h_tt;
                        }
                        mark_touched(touched, buf_cap, u1);
                        mark_touched(touched, buf_cap, u2);
                        n->has_lut[u1] = 0; n->has_lut[u2] = 0;

                        mark_touched(touched, buf_cap, p_a);
                        for (int q = 0; q < pak; q++) if (pa_new_ins[q] == -100) pa_new_ins[q] = h_id;
                        n->k[p_a] = pak;
                        memcpy(&n->ins[p_a * 6], pa_new_ins, (size_t)pak * sizeof(int));
                        n->tt[p_a] = pa_new_tt;

                        for (int qi = 0; qi < m; qi++) {
                            int pj = P[qi];
                            if (pj == p_a) continue;
                            mark_touched(touched, buf_cap, pj);
                            for (int r = 0; r < new_pj_k[qi]; r++) {
                                if (new_pj_ins[qi][r] == -100) new_pj_ins[qi][r] = h_id;
                            }
                            n->k[pj] = new_pj_k[qi];
                            memcpy(&n->ins[pj * 6], new_pj_ins[qi], (size_t)new_pj_k[qi] * sizeof(int));
                            n->tt[pj] = new_pj_tt[qi];
                        }
                        st->c_35c_bsapc++;
                        hits++;
                        done_pair = 1;
                        if (any_back || burns) { *need_rebuild = 1; return hits; }
                    }
                }
            }
        }
    }
    return hits;
}

/* ==================== Rule 35D: SSCC (Shared-Side-Input Chain Collapse u -> v -> P) ==================== */
static int run_rule_35d_sscc(CNet *n, const LutHash *lh, int depth_mode, uint8_t *touched, int buf_cap,
                             int *need_rebuild, UnifiedStats *st) {
    int hits = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti];
        if (!n->has_lut[v] || n->is_po[v] || n->k[v] < 2 || is_touched(touched, buf_cap, v)) continue;
        int np = n->fo[v];
        if (np < 1 || np > 6) continue;

        int P[6], p_ok = 1;
        for (int i = 0; i < np; i++) {
            int p = n->fo_list[n->fo_off[v] + i];
            if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) { p_ok = 0; break; }
            for (int q = 0; q < i; q++) if (P[q] == p) { p_ok = 0; break; }
            P[i] = p;
        }
        if (!p_ok) continue;

        int kv = n->k[v], v_pins[6];
        memcpy(v_pins, &n->ins[v * 6], (size_t)kv * sizeof(int));

        for (int ui = 0; ui < kv && !is_touched(touched, buf_cap, v); ui++) {
            int u = v_pins[ui];
            if (!n->has_lut[u] || n->is_po[u] || n->fo[u] != 1 || n->k[u] < 2 || is_touched(touched, buf_cap, u)) continue;

            int S[12], ns = 0;
            for (int j = 0; j < kv; j++) if (j != ui) S[ns++] = v_pins[j];
            for (int j = 0; j < n->k[u]; j++) {
                int x = n->ins[u * 6 + j], dup = 0;
                for (int q = 0; q < ns; q++) if (S[q] == x) { dup = 1; break; }
                if (!dup) { if (ns >= 10) { ns = 11; break; } S[ns++] = x; }
            }
            if (ns < 7 || ns > 10) continue;

            int com_mask = 0;
            for (int si = 0; si < ns; si++) {
                int in_all = 1;
                for (int pi = 0; pi < np; pi++) {
                    int p = P[pi], f = 0;
                    for (int j = 0; j < n->k[p]; j++) if (n->ins[p * 6 + j] == S[si]) { f = 1; break; }
                    if (!f) { in_all = 0; break; }
                }
                if (in_all) com_mask |= (1 << si);
            }
            int spare = (np == 1) ? (6 - n->k[P[0]]) : 0;
            int n_com = __builtin_popcount((unsigned)com_mask);
            if (n_com + spare == 0) continue;
            if (ns - n_com - spare > 6) continue;

            int u_pos[6], v_pos[6];
            for (int j = 0; j < n->k[u]; j++) {
                u_pos[j] = 0;
                for (int q = 0; q < ns; q++) if (S[q] == n->ins[u * 6 + j]) { u_pos[j] = q; break; }
            }
            for (int j = 0; j < kv; j++) {
                if (j == ui) v_pos[j] = -1;
                else {
                    v_pos[j] = 0;
                    for (int q = 0; q < ns; q++) if (S[q] == v_pins[j]) { v_pos[j] = q; break; }
                }
            }
            int nr = 1 << ns;
            uint64_t val[16];
            memset(val, 0, sizeof(val));
            int ku = n->k[u];
            uint64_t ttu = n->tt[u], ttv = n->tt[v];
            for (int m = 0; m < nr; m++) {
                int um = 0;
                for (int j = 0; j < ku; j++) if ((m >> u_pos[j]) & 1) um |= (1 << j);
                int uv = (int)((ttu >> um) & 1ULL);
                int vm = uv ? (1 << ui) : 0;
                for (int j = 0; j < kv; j++) if (j != ui && ((m >> v_pos[j]) & 1)) vm |= (1 << j);
                if ((ttv >> vm) & 1ULL) val[m >> 6] |= (1ULL << (m & 63));
            }

            int full_mask = (1 << ns) - 1;
            int found_b = 0;
            int min_p_tp = n->n_topo + 1;
            for (int pi = 0; pi < np; pi++) if (n->topo_pos[P[pi]] < min_p_tp) min_p_tp = n->topo_pos[P[pi]];

            for (int bmask = 1; bmask <= full_mask && !found_b; bmask++) {
                int kb = __builtin_popcount((unsigned)bmask);
                if (kb < 2 || kb > 6) continue;
                int f_priv_mask = full_mask ^ bmask;
                if (f_priv_mask == 0) continue;
                int extra_mask = f_priv_mask & ~com_mask;
                if (__builtin_popcount((unsigned)extra_mask) > spare) continue;

                int ov_mask = bmask & com_mask;
                int f_tot_mask = f_priv_mask | ov_mask;
                if (__builtin_popcount((unsigned)f_tot_mask) > 5) {
                    int n_fp = __builtin_popcount((unsigned)f_priv_mask);
                    if (n_fp > 5) continue;
                    int keep_ov = 5 - n_fp;
                    int tmp = ov_mask, new_ov = 0;
                    while (tmp && keep_ov > 0) {
                        int bit = tmp & -tmp;
                        new_ov |= bit;
                        tmp ^= bit;
                        keep_ov--;
                    }
                    ov_mask = new_ov;
                    f_tot_mask = f_priv_mask | ov_mask;
                }

                int b_vars[6], fp_vars[6], ov_b_mask = 0;
                int nb = 0, nfp = 0;
                for (int si = 0; si < ns; si++) {
                    if ((bmask >> si) & 1) {
                        if ((ov_mask >> si) & 1) ov_b_mask |= (1 << nb);
                        b_vars[nb++] = si;
                    } else {
                        fp_vars[nfp++] = si;
                    }
                }
                int b_rows = 1 << nb, fp_rows = 1 << nfp;
                uint32_t col_sig[64];
                for (int bm = 0; bm < b_rows; bm++) {
                    int base = 0;
                    for (int j = 0; j < nb; j++) if ((bm >> j) & 1) base |= (1 << b_vars[j]);
                    uint32_t cs = 0;
                    for (int fm = 0; fm < fp_rows; fm++) {
                        int m = base;
                        for (int j = 0; j < nfp; j++) if ((fm >> j) & 1) m |= (1 << fp_vars[j]);
                        if ((val[m >> 6] >> (m & 63)) & 1ULL) cs |= (1U << fm);
                    }
                    col_sig[bm] = cs;
                }

                uint64_t adj[64];
                memset(adj, 0, (size_t)b_rows * sizeof(uint64_t));
                for (int a = 0; a < b_rows; a++) {
                    int ka = a & ov_b_mask;
                    uint32_t ca = col_sig[a];
                    for (int b = a + 1; b < b_rows; b++) {
                        if ((b & ov_b_mask) == ka && col_sig[b] != ca) {
                            adj[a] |= (1ULL << b);
                            adj[b] |= (1ULL << a);
                        }
                    }
                }
                uint64_t h_tt = 0ULL;
                if (!bfs_2color64(b_rows, adj, &h_tt)) continue;

                int f_vars[6], nf = 0;
                for (int si = 0; si < ns; si++) if ((f_tot_mask >> si) & 1) f_vars[nf++] = si;
                uint64_t g_tt = 0ULL, g_fill = 0ULL;
                int g_ok = 1;
                for (int m = 0; m < nr; m++) {
                    int bm = 0;
                    for (int j = 0; j < nb; j++) if ((m >> b_vars[j]) & 1) bm |= (1 << j);
                    int hb = (int)((h_tt >> bm) & 1ULL);
                    int gm = hb ? (1 << nf) : 0;
                    for (int j = 0; j < nf; j++) if ((m >> f_vars[j]) & 1) gm |= (1 << j);
                    int ev = (int)((val[m >> 6] >> (m & 63)) & 1ULL);
                    if ((g_fill >> gm) & 1ULL) {
                        if ((int)((g_tt >> gm) & 1ULL) != ev) { g_ok = 0; break; }
                    } else {
                        g_fill |= (1ULL << gm);
                        if (ev) g_tt |= (1ULL << gm);
                    }
                }
                if (!g_ok) continue;

                int h_ins[6], hk = nb;
                for (int j = 0; j < nb; j++) h_ins[j] = S[b_vars[j]];
                uint64_t h_tt_trim = h_tt & mask_k(nb);
                trim_lut(&hk, h_ins, &h_tt_trim);

                int cse_w = -1, cse_flip = 0;
                if (hk >= 2) {
                    int fw_flip = 0;
                    int fw = lhash_find(lh, hk, h_ins, h_tt_trim, &fw_flip);
                    if (fw >= 0 && fw != u && fw != v && !is_touched(touched, buf_cap, fw) && n->topo_pos[fw] < min_p_tp) {
                        cse_w = fw;
                        cse_flip = fw_flip;
                    }
                }
                int h_arr = 0;
                if (cse_w >= 0) h_arr = n->arr[cse_w];
                else {
                    int ma = 0;
                    for (int j = 0; j < hk; j++) if (n->arr[h_ins[j]] > ma) ma = n->arr[h_ins[j]];
                    h_arr = ma + (hk >= 2 ? 1 : 0);
                }
                int h_wire_rep = (cse_w >= 0) ? cse_w : -100;
                if (hk == 1 && cse_w < 0) {
                    h_wire_rep = h_ins[0];
                    if ((h_tt_trim & 3ULL) == 1ULL) cse_flip = 1;
                }
                if (cse_flip) g_tt = flip_pin_tt(g_tt, nf + 1, nf);

                int new_p_ins[6][6], new_p_k[6], burns = 0;
                uint64_t new_p_tt[6];
                int all_p_ok = 1;
                for (int pi = 0; pi < np; pi++) {
                    int p = P[pi];
                    int cins[12], ck = 0, v_pin = -1;
                    for (int j = 0; j < n->k[p]; j++) {
                        int w = n->ins[p * 6 + j];
                        if (w == v) v_pin = j;
                        else cins[ck++] = w;
                    }
                    if (v_pin < 0) { all_p_ok = 0; break; }
                    for (int j = 0; j < nf; j++) {
                        int fw = S[f_vars[j]], dup = 0;
                        for (int q = 0; q < ck; q++) if (cins[q] == fw) { dup = 1; break; }
                        if (!dup) cins[ck++] = fw;
                    }
                    int h_pin = -1;
                    if (hk > 0) {
                        int dup = 0;
                        for (int q = 0; q < ck; q++) if (cins[q] == h_wire_rep) { h_pin = q; dup = 1; break; }
                        if (!dup) { h_pin = ck; cins[ck++] = h_wire_rep; }
                    }
                    if (ck > 6) { all_p_ok = 0; break; }

                    int f_cpos[6], p_cpos[6];
                    for (int j = 0; j < nf; j++) {
                        f_cpos[j] = 0;
                        for (int q = 0; q < ck; q++) if (cins[q] == S[f_vars[j]]) { f_cpos[j] = q; break; }
                    }
                    for (int j = 0; j < n->k[p]; j++) {
                        if (j == v_pin) p_cpos[j] = -1;
                        else {
                            p_cpos[j] = 0;
                            for (int q = 0; q < ck; q++) if (cins[q] == n->ins[p * 6 + j]) { p_cpos[j] = q; break; }
                        }
                    }

                    uint64_t ntt = 0ULL;
                    for (int cm = 0; cm < (1 << ck); cm++) {
                        int hb = (hk == 0) ? (int)(h_tt_trim & 1ULL) : ((cm >> h_pin) & 1);
                        int gm = hb ? (1 << nf) : 0;
                        for (int j = 0; j < nf; j++) if ((cm >> f_cpos[j]) & 1) gm |= (1 << j);
                        int gv = (int)((g_tt >> gm) & 1ULL);
                        int pm = gv ? (1 << v_pin) : 0;
                        for (int j = 0; j < n->k[p]; j++) {
                            if (j == v_pin) continue;
                            if ((cm >> p_cpos[j]) & 1) pm |= (1 << j);
                        }
                        if ((n->tt[p] >> pm) & 1ULL) ntt |= (1ULL << cm);
                    }
                    trim_lut(&ck, cins, &ntt);
                    if (depth_mode) {
                        int ma = 0;
                        for (int j = 0; j < ck; j++) {
                            int a = (cins[j] == -100) ? h_arr : n->arr[cins[j]];
                            if (a > ma) ma = a;
                        }
                        int na = ma + (ck >= 2 ? 1 : 0);
                        if (na > n->req[p]) { all_p_ok = 0; break; }
                        if (na > n->arr[p]) burns = 1;
                    }
                    memcpy(new_p_ins[pi], cins, (size_t)ck * sizeof(int));
                    new_p_k[pi] = ck;
                    new_p_tt[pi] = ntt;
                }
                if (!all_p_ok) continue;

                int need_new_h = 0;
                for (int pi = 0; pi < np; pi++)
                    for (int j = 0; j < new_p_k[pi]; j++)
                        if (new_p_ins[pi][j] == -100) need_new_h = 1;

                int h_id = -1;
                if (need_new_h) {
                    h_id = cnet_new_node(n);
                    n->has_lut[h_id] = 1;
                    n->k[h_id] = hk;
                    memcpy(&n->ins[h_id * 6], h_ins, (size_t)hk * sizeof(int));
                    n->tt[h_id] = h_tt_trim;
                }
                mark_touched(touched, buf_cap, u);
                mark_touched(touched, buf_cap, v);
                n->has_lut[u] = 0; n->has_lut[v] = 0;
                for (int pi = 0; pi < np; pi++) {
                    int p = P[pi];
                    mark_touched(touched, buf_cap, p);
                    for (int j = 0; j < new_p_k[pi]; j++) {
                        if (new_p_ins[pi][j] == -100) new_p_ins[pi][j] = h_id;
                    }
                    n->k[p] = new_p_k[pi];
                    memcpy(&n->ins[p * 6], new_p_ins[pi], (size_t)new_p_k[pi] * sizeof(int));
                    n->tt[p] = new_p_tt[pi];
                }
                st->c_35d_sscc++;
                if (!need_new_h) st->c_35d_cse_bonus++;
                hits++;
                found_b = 1;
                if (burns) { *need_rebuild = 1; return hits; }
            }
        }
    }
    return hits;
}

/* ============================================================================
 * PART 2: MOVE 36A (XOR-CFDC) + ZERO-SAT 35B_P_EXACT (1- & 2-LEVEL PATCHED CFDC)
 * ============================================================================ */

static int commit_pair_with_shear(CNet *n, const LutHash *lh, int u1, int u2,
                                  int ns, const int S[6], uint64_t reach64,
                                  int np, const int P[12], int min_p_tp,
                                  const int p_ns[12], const int p_nr[12],
                                  const int p_sp_idx[12][6], const int p_rp_wire[12][6],
                                  const uint32_t p_cof[12][64],
                                  uint64_t h_tt_raw, int shear_wire, uint64_t shear_val_mask,
                                  int depth_mode, uint8_t *touched, int buf_cap,
                                  const int exp_gates[6], int nexp,
                                  int *need_rebuild, int *out_cse_bonus) {
    int nr = 1 << ns;
    int h_ins[6], hk = ns;
    memcpy(h_ins, S, (size_t)ns * sizeof(int));
    uint64_t h_tt_trim = h_tt_raw & mask_k(ns);
    trim_lut(&hk, h_ins, &h_tt_trim);

    int cse_w = -1, cse_flip = 0;
    if (hk >= 2) {
        int fw_flip = 0;
        int fw = lhash_find(lh, hk, h_ins, h_tt_trim, &fw_flip);
        if (fw >= 0 && fw != u1 && fw != u2 && !is_touched(touched, buf_cap, fw) &&
            n->topo_pos[fw] < min_p_tp) {
            cse_w = fw; cse_flip = fw_flip;
        }
    }
    int h_arr = 0;
    if (cse_w >= 0) h_arr = n->arr[cse_w];
    else {
        int ma = 0;
        for (int j = 0; j < hk; j++) if (n->arr[h_ins[j]] > ma) ma = n->arr[h_ins[j]];
        h_arr = ma + (hk >= 2 ? 1 : 0);
    }
    int h_wire_rep = -100, h_const = -1;
    if (cse_w >= 0) h_wire_rep = cse_w;
    else if (hk == 0) h_const = (int)(h_tt_trim & 1ULL);
    else if (hk == 1) {
        h_wire_rep = h_ins[0];
        if ((h_tt_trim & 3ULL) == 1ULL) cse_flip = 1;
    }

    int new_p_ins[12][6], new_p_k[12], burns = 0;
    uint64_t new_p_tt[12];
    for (int pi = 0; pi < np; pi++) {
        int p = P[pi];
        int nsp = p_ns[pi], nrp = p_nr[pi];
        int cins[8], ck = 0;
        for (int j = 0; j < nrp; j++) cins[ck++] = p_rp_wire[pi][j];
        int sw_pin = -1;
        for (int j = 0; j < nsp; j++) {
            int w = S[p_sp_idx[pi][j]];
            if (shear_wire >= 0 && w == shear_wire) sw_pin = ck;
            cins[ck++] = w;
        }
        if (shear_wire >= 0 && sw_pin < 0) {
            for (int j = 0; j < nrp; j++) if (cins[j] == shear_wire) { sw_pin = j; break; }
            if (sw_pin < 0) { sw_pin = ck; cins[ck++] = shear_wire; }
        }
        int h_pin = -1;
        if (h_const < 0) { h_pin = ck; cins[ck++] = h_wire_rep; }
        if (ck > 6) return 0;

        uint64_t ntt = 0ULL, filled = 0ULL;
        int r_rows = 1 << nrp;
        for (int s = 0; s < nr; s++) {
            if (!((reach64 >> s) & 1ULL)) continue;
            int hb = (int)((h_tt_raw >> s) & 1ULL) ^ cse_flip;
            int sp_bits = 0;
            for (int j = 0; j < nsp; j++) if ((s >> p_sp_idx[pi][j]) & 1) sp_bits |= (1 << j);
            int sv = (shear_wire >= 0) ? (int)((shear_val_mask >> s) & 1ULL) : 0;
            uint32_t cof = p_cof[pi][s];
            for (int r = 0; r < r_rows; r++) {
                int idx = r | (sp_bits << nrp);
                if (shear_wire >= 0 && sw_pin >= nrp + nsp) {
                    if (sv) idx |= (1 << sw_pin);
                }
                if (h_pin >= 0 && hb) idx |= (1 << h_pin);
                int bit = (int)((cof >> r) & 1U);
                if ((filled >> idx) & 1ULL) {
                    if ((int)((ntt >> idx) & 1ULL) != bit) return 0;
                } else {
                    filled |= (1ULL << idx);
                    if (bit) ntt |= (1ULL << idx);
                }
            }
        }
        trim_lut(&ck, cins, &ntt);
        if (ck > 6) return 0;

        int pin_src[6], pin_arg[6];
        for (int j = 0; j < ck; j++) {
            int w = cins[j];
            if (w == h_wire_rep && h_const < 0) { pin_src[j] = 0; pin_arg[j] = 0; }
            else if (shear_wire >= 0 && w == shear_wire) { pin_src[j] = 1; pin_arg[j] = 0; }
            else {
                int found = 0;
                for (int q = 0; q < ns; q++) if (S[q] == w) { pin_src[j] = 2; pin_arg[j] = q; found = 1; break; }
                if (!found) {
                    for (int q = 0; q < nrp; q++) if (p_rp_wire[pi][q] == w) { pin_src[j] = 3; pin_arg[j] = q; found = 1; break; }
                }
                if (!found) return 0;
            }
        }
        for (int s = 0; s < nr; s++) {
            if (!((reach64 >> s) & 1ULL)) continue;
            int hm = 0;
            for (int q = 0; q < hk; q++) {
                int sq = 0;
                for (int z = 0; z < ns; z++) if (S[z] == h_ins[q]) { sq = z; break; }
                if ((s >> sq) & 1) hm |= (1 << q);
            }
            int hv = ((int)((h_tt_trim >> hm) & 1ULL)) ^ cse_flip;
            int sv = (shear_wire >= 0) ? (int)((shear_val_mask >> s) & 1ULL) : 0;
            uint32_t cof = p_cof[pi][s];
            for (int r = 0; r < r_rows; r++) {
                int pm = 0;
                for (int j = 0; j < ck; j++) {
                    int b = 0;
                    if (pin_src[j] == 0) b = hv;
                    else if (pin_src[j] == 1) b = sv;
                    else if (pin_src[j] == 2) b = (s >> pin_arg[j]) & 1;
                    else b = (r >> pin_arg[j]) & 1;
                    if (b) pm |= (1 << j);
                }
                if (((ntt >> pm) & 1ULL) != ((uint64_t)((cof >> r) & 1U))) return 0;
            }
        }

        if (depth_mode) {
            int ma = 0;
            for (int j = 0; j < ck; j++) {
                int a = (cins[j] == -100) ? h_arr : n->arr[cins[j]];
                if (a > ma) ma = a;
            }
            int na = ma + (ck >= 2 ? 1 : 0);
            if (na > n->req[p]) return 0;
            if (na > n->arr[p]) burns = 1;
        }
        memcpy(new_p_ins[pi], cins, (size_t)ck * sizeof(int));
        new_p_k[pi] = ck;
        new_p_tt[pi] = ntt;
    }

    int need_new_h = 0;
    for (int pi = 0; pi < np; pi++)
        for (int j = 0; j < new_p_k[pi]; j++)
            if (new_p_ins[pi][j] == -100) need_new_h = 1;
    int h_id = -1;
    if (need_new_h) {
        h_id = cnet_new_node(n);
        n->has_lut[h_id] = 1;
        n->k[h_id] = hk;
        memcpy(&n->ins[h_id * 6], h_ins, (size_t)hk * sizeof(int));
        n->tt[h_id] = h_tt_trim;
    }
    mark_touched(touched, buf_cap, u1);
    mark_touched(touched, buf_cap, u2);
    if (shear_wire >= 0) mark_touched(touched, buf_cap, shear_wire);
    for (int ei = 0; ei < nexp; ei++) mark_touched(touched, buf_cap, exp_gates[ei]);
    n->has_lut[u1] = 0;
    n->has_lut[u2] = 0;
    for (int pi = 0; pi < np; pi++) {
        int p = P[pi];
        mark_touched(touched, buf_cap, p);
        for (int j = 0; j < new_p_k[pi]; j++)
            if (new_p_ins[pi][j] == -100) new_p_ins[pi][j] = h_id;
        n->k[p] = new_p_k[pi];
        memcpy(&n->ins[p * 6], new_p_ins[pi], (size_t)new_p_k[pi] * sizeof(int));
        n->tt[p] = new_p_tt[pi];
    }
    if (!need_new_h && out_cse_bonus) (*out_cse_bonus)++;
    if (burns) *need_rebuild = 1;
    return 1;
}

/* ==================== Zero-SAT 35B_P_EXACT (1- & 2-Level Local Tautology Patched CFDC) ==================== */
static int eval_and_commit_35b_p_exact(
    CNet *n, const LutHash *lh, int u1, int u2,
    int ns, const int S[6], uint64_t reach64,
    int np, const int P[12], int min_p_tp,
    const int p_sp_mask[12], const int p_ns[12], const int p_nr[12],
    const int p_sp_idx[12][6], const int p_rp_wire[12][6],
    const uint32_t p_cof[12][64],
    int d_patch, const uint8_t reach_sdc[64],
    const int can_use_d[12], const int d_in_rp[12],
    const int sub_g[6], int n_sub,
    const int exp_gates[6], int nexp,
    int depth_mode, uint8_t *touched, int buf_cap,
    int *need_rebuild, int *out_cse_bonus
) {
    int nr = 1 << ns;
    uint64_t adj[64];
    memset(adj, 0, (size_t)nr * sizeof(uint64_t));

    for (int pi = 0; pi < np; pi++) {
        int spm = p_sp_mask[pi];
        int use_d = can_use_d[pi];
        int rp_idx = d_in_rp[pi];
        uint32_t rmask0 = 0, rmask1 = 0;
        if (rp_idx >= 0) {
            int r_rows = 1 << p_nr[pi];
            for (int r = 0; r < r_rows; r++) {
                if ((r >> rp_idx) & 1) rmask1 |= (1U << r);
                else rmask0 |= (1U << r);
            }
        }
        for (int s1 = 0; s1 < nr; s1++) {
            uint8_t r1 = reach_sdc[s1];
            if (!r1) continue;
            int k1 = s1 & spm;
            uint32_t c1 = p_cof[pi][s1];
            for (int s2 = s1 + 1; s2 < nr; s2++) {
                uint8_t r2 = reach_sdc[s2];
                if (!r2 || (s2 & spm) != k1) continue;
                uint32_t c2 = p_cof[pi][s2];
                if (c1 == c2) continue;
                int conflict = 0;
                if (!use_d) {
                    conflict = 1;
                } else {
                    uint8_t shared = r1 & r2;
                    if (rp_idx >= 0) {
                        if ((shared & 1u) && ((c1 & rmask0) != (c2 & rmask0))) conflict = 1;
                        if ((shared & 2u) && ((c1 & rmask1) != (c2 & rmask1))) conflict = 1;
                    } else {
                        if (shared != 0) conflict = 1;
                    }
                }
                if (conflict) {
                    adj[s1] |= (1ULL << s2);
                    adj[s2] |= (1ULL << s1);
                }
            }
        }
    }

    uint64_t h_tt = 0ULL;
    if (!bfs_2color64(nr, adj, &h_tt)) return 0;

    int h_ins[6], hk = ns;
    memcpy(h_ins, S, (size_t)ns * sizeof(int));
    uint64_t h_tt_trim = h_tt & mask_k(ns);
    trim_lut(&hk, h_ins, &h_tt_trim);

    int cse_w = -1, cse_flip = 0;
    if (hk >= 2 && lh) {
        int fw_flip = 0;
        int fw = lhash_find(lh, hk, h_ins, h_tt_trim, &fw_flip);
        if (fw >= 0 && fw != u1 && fw != u2 && !is_touched(touched, buf_cap, fw) &&
            n->topo_pos[fw] < min_p_tp) {
            cse_w = fw;
            cse_flip = fw_flip;
        }
    }
    int h_arr = 0;
    if (cse_w >= 0) h_arr = n->arr[cse_w];
    else {
        int ma = 0;
        for (int j = 0; j < hk; j++) if (n->arr[h_ins[j]] > ma) ma = n->arr[h_ins[j]];
        h_arr = ma + (hk >= 2 ? 1 : 0);
    }

    int h_wire_rep = -100, h_const = -1;
    if (cse_w >= 0) h_wire_rep = cse_w;
    else if (hk == 0) h_const = (int)(h_tt_trim & 1ULL);
    else if (hk == 1) {
        h_wire_rep = h_ins[0];
        if ((h_tt_trim & 3ULL) == 1ULL) cse_flip = 1;
    }

    int new_p_ins[12][6], new_p_k[12], burns = 0, any_back = 0;
    uint64_t new_p_tt[12];

    for (int pi = 0; pi < np; pi++) {
        int p = P[pi];
        int nsp = p_ns[pi], nrp = p_nr[pi];
        int use_d = can_use_d[pi];
        int rp_idx = d_in_rp[pi];

        int cins[8], ck = 0;
        for (int j = 0; j < nrp; j++) cins[ck++] = p_rp_wire[pi][j];
        for (int j = 0; j < nsp; j++) cins[ck++] = S[p_sp_idx[pi][j]];
        int h_pin = -1, d_pin = -1;
        if (h_const < 0) {
            int dup = -1;
            for (int q = 0; q < ck; q++) if (cins[q] == h_wire_rep) { dup = q; break; }
            if (dup >= 0) h_pin = dup;
            else { h_pin = ck; cins[ck++] = h_wire_rep; }
        }
        if (use_d) {
            if (rp_idx >= 0) d_pin = rp_idx;
            else {
                int dup = -1;
                for (int q = 0; q < ck; q++) if (cins[q] == d_patch) { dup = q; break; }
                if (dup >= 0) d_pin = dup;
                else {
                    if (ck >= 6) return 0;
                    d_pin = ck; cins[ck++] = d_patch;
                }
            }
        }
        if (ck > 6) return 0;

        uint64_t ntt = 0ULL, filled = 0ULL;
        int r_rows = 1 << nrp;
        for (int s = 0; s < nr; s++) {
            uint8_t rmask = reach_sdc[s];
            if (!rmask) continue;
            int hb = (int)((h_tt >> s) & 1ULL) ^ cse_flip;
            int sp_bits = 0;
            for (int j = 0; j < nsp; j++) if ((s >> p_sp_idx[pi][j]) & 1) sp_bits |= (1 << j);
            uint32_t cof = p_cof[pi][s];

            for (int dv = 0; dv < (use_d ? 2 : 1); dv++) {
                if (use_d && !((rmask >> dv) & 1u)) continue;
                for (int r = 0; r < r_rows; r++) {
                    if (use_d && rp_idx >= 0 && (((r >> rp_idx) & 1) != dv)) continue;
                    int idx = r | (sp_bits << nrp);
                    if (h_pin >= nrp + nsp && hb) idx |= (1 << h_pin);
                    if (use_d && d_pin >= nrp + nsp && d_pin != h_pin && dv) idx |= (1 << d_pin);
                    int bit = (int)((cof >> r) & 1U);
                    if ((filled >> idx) & 1ULL) {
                        if ((int)((ntt >> idx) & 1ULL) != bit) return 0;
                    } else {
                        filled |= (1ULL << idx);
                        if (bit) ntt |= (1ULL << idx);
                    }
                }
            }
        }
        trim_lut(&ck, cins, &ntt);
        if (ck > 6) return 0;

        /* 100% Bit-Exact Self-Verification across ALL reachable (s, dv, r)! */
        int pin_src[6], pin_arg[6];
        for (int j = 0; j < ck; j++) {
            int w = cins[j];
            if (w == h_wire_rep && h_const < 0) {
                pin_src[j] = (w == d_patch) ? 4 : 0;
                pin_arg[j] = 0;
            } else if (w == d_patch) {
                pin_src[j] = 1; pin_arg[j] = 0;
            } else {
                int found = 0;
                for (int q = 0; q < ns; q++) if (S[q] == w) { pin_src[j] = 2; pin_arg[j] = q; found = 1; break; }
                if (!found) {
                    for (int q = 0; q < nrp; q++) if (p_rp_wire[pi][q] == w) { pin_src[j] = 3; pin_arg[j] = q; found = 1; break; }
                }
                if (!found) return 0;
            }
        }
        for (int s = 0; s < nr; s++) {
            if (!((reach64 >> s) & 1ULL)) continue;
            uint8_t rmask = reach_sdc[s];
            if (!rmask) continue;
            int hm = 0;
            for (int q = 0; q < hk; q++) {
                int sq = 0;
                for (int z = 0; z < ns; z++) if (S[z] == h_ins[q]) { sq = z; break; }
                if ((s >> sq) & 1) hm |= (1 << q);
            }
            int hv = ((int)((h_tt_trim >> hm) & 1ULL)) ^ cse_flip;
            uint32_t cof = p_cof[pi][s];
            for (int dv = 0; dv < 2; dv++) {
                if (!((rmask >> dv) & 1u)) continue;
                for (int r = 0; r < r_rows; r++) {
                    if (use_d && rp_idx >= 0 && (((r >> rp_idx) & 1) != dv)) continue;
                    int pm = 0;
                    for (int j = 0; j < ck; j++) {
                        int b = 0;
                        if (pin_src[j] == 0) b = hv;
                        else if (pin_src[j] == 1) b = dv;
                        else if (pin_src[j] == 2) b = (s >> pin_arg[j]) & 1;
                        else if (pin_src[j] == 3) b = (r >> pin_arg[j]) & 1;
                        else {
                            if (hv != dv) return 0;
                            b = hv;
                        }
                        if (b) pm |= (1 << j);
                    }
                    if (((ntt >> pm) & 1ULL) != ((uint64_t)((cof >> r) & 1U))) return 0;
                }
            }
        }

        if (depth_mode) {
            int ma = 0;
            for (int j = 0; j < ck; j++) {
                int a = (cins[j] == -100) ? h_arr : n->arr[cins[j]];
                if (a > ma) ma = a;
            }
            int na = ma + (ck >= 2 ? 1 : 0);
            if (na > n->req[p]) return 0;
            if (na > n->arr[p]) burns = 1;
        }
        for (int j = 0; j < ck; j++) {
            if (cins[j] == d_patch && n->has_lut[d_patch] && n->topo_pos[d_patch] >= n->topo_pos[p]) {
                any_back = 1;
            }
        }
        memcpy(new_p_ins[pi], cins, (size_t)ck * sizeof(int));
        new_p_k[pi] = ck;
        new_p_tt[pi] = ntt;
    }

    int need_new_h = 0;
    for (int pi = 0; pi < np; pi++)
        for (int j = 0; j < new_p_k[pi]; j++)
            if (new_p_ins[pi][j] == -100) need_new_h = 1;
    int h_id = -1;
    if (need_new_h) {
        h_id = cnet_new_node(n);
        n->has_lut[h_id] = 1;
        n->k[h_id] = hk;
        memcpy(&n->ins[h_id * 6], h_ins, (size_t)hk * sizeof(int));
        n->tt[h_id] = h_tt_trim;
    }

    mark_touched(touched, buf_cap, u1);
    mark_touched(touched, buf_cap, u2);
    mark_touched(touched, buf_cap, d_patch);
    for (int si = 0; si < n_sub; si++) mark_touched(touched, buf_cap, sub_g[si]);
    for (int ei = 0; ei < nexp; ei++) mark_touched(touched, buf_cap, exp_gates[ei]);
    n->has_lut[u1] = 0;
    n->has_lut[u2] = 0;
    for (int pi = 0; pi < np; pi++) {
        int p = P[pi];
        mark_touched(touched, buf_cap, p);
        for (int j = 0; j < new_p_k[pi]; j++)
            if (new_p_ins[pi][j] == -100) new_p_ins[pi][j] = h_id;
        n->k[p] = new_p_k[pi];
        memcpy(&n->ins[p * 6], new_p_ins[pi], (size_t)new_p_k[pi] * sizeof(int));
        n->tt[p] = new_p_tt[pi];
    }
    if (!need_new_h && out_cse_bonus) (*out_cse_bonus)++;
    if (burns || any_back) *need_rebuild = 1;
    return 1;
}

static int try_35b_p_exact_for_pair(
    CNet *n, const LutHash *lh, int u1, int u2,
    int ns, const int S[6], uint64_t reach64,
    int np, const int P[12], int min_p_tp,
    const int p_sp_mask[12], const int p_ns[12], const int p_nr[12],
    const int p_sp_idx[12][6], const int p_rp_wire[12][6],
    const uint32_t p_cof[12][64],
    const int cyc[64], int cyc_len,
    const int exp_gates[6], int nexp,
    int depth_mode, uint8_t *touched, int buf_cap,
    int *stamp, int *cur_stamp, int *qbuf,
    int *need_rebuild, UnifiedStats *st
) {
    int nr = 1 << ns;
    int d_cands[128], n_dc = 0;
    int hop1_g[64], n_hop1 = 0;

    /* Helper lambda-like inline check for duplicate d_cand */
    #define ADD_DCAND(w_id) do { \
        int _w = (w_id); \
        if (_w >= 0 && _w != u1 && _w != u2 && !is_touched(touched, buf_cap, _w) && n_dc < 128) { \
            int _in_p = 0; \
            for (int _pi = 0; _pi < np; _pi++) if (P[_pi] == _w) { _in_p = 1; break; } \
            if (!_in_p) { \
                int _dup = 0; \
                for (int _q = 0; _q < n_dc; _q++) if (d_cands[_q] == _w) { _dup = 1; break; } \
                if (!_dup) d_cands[n_dc++] = _w; \
            } \
        } \
    } while (0)

    /* 1. Wires in S (catches partial-parent wire shear when some parents are saturated!) */
    for (int q = 0; q < ns; q++) ADD_DCAND(S[q]);

    /* 2. Existing R_p wires of parents P (0 extra pins!) */
    for (int pi = 0; pi < np; pi++) {
        for (int j = 0; j < p_nr[pi]; j++) {
            int w = p_rp_wire[pi][j];
            if (n->has_lut[w] && n->k[w] >= 1) ADD_DCAND(w);
        }
    }

    /* 3. 1-hop fanout LUTs of S (bounded fo <= 64, prioritizing >= 2 inputs in S!) */
    for (int pass_ov = 0; pass_ov < 2; pass_ov++) {
        for (int si = 0; si < ns && n_hop1 < 64 && n_dc < 96; si++) {
            int x = S[si];
            if (n->fo[x] > 64) continue;
            for (int fi = n->fo_off[x]; fi < n->fo_off[x + 1] && n_hop1 < 64 && n_dc < 96; fi++) {
                int g = n->fo_list[fi];
                if (g == u1 || g == u2 || !n->has_lut[g] || n->k[g] < 2 || is_touched(touched, buf_cap, g)) continue;
                int in_p = 0;
                for (int pi = 0; pi < np; pi++) if (P[pi] == g) { in_p = 1; break; }
                if (in_p) continue;
                int ov = 0;
                for (int j = 0; j < n->k[g]; j++) {
                    int f = n->ins[g * 6 + j];
                    for (int q = 0; q < ns; q++) if (S[q] == f) { ov++; break; }
                }
                if (pass_ov == 0 && ov < 2) continue;
                if (pass_ov == 1 && ov != 1) continue;
                int dup_h = 0;
                for (int q = 0; q < n_hop1; q++) if (hop1_g[q] == g) { dup_h = 1; break; }
                if (!dup_h) hop1_g[n_hop1++] = g;
                if (ns + n->k[g] - ov <= 10) ADD_DCAND(g);
            }
        }
    }

    /* 4. 2-hop fanout LUTs of 1-hop LUTs (catches 2-level cross-cone patches!) */
    for (int hi = 0; hi < n_hop1 && n_dc < 128; hi++) {
        int g = hop1_g[hi];
        if (n->fo[g] > 24) continue;
        for (int fi = n->fo_off[g]; fi < n->fo_off[g + 1] && n_dc < 128; fi++) {
            int d = n->fo_list[fi];
            if (d == u1 || d == u2 || !n->has_lut[d] || n->k[d] < 2 || is_touched(touched, buf_cap, d)) continue;
            ADD_DCAND(d);
        }
    }
    #undef ADD_DCAND

    for (int ci = 0; ci < n_dc; ci++) {
        int d_patch = d_cands[ci];
        int can_use_d[12], d_in_rp[12];
        int any_can = 0, any_in_rp = 0;
        for (int pi = 0; pi < np; pi++) {
            can_use_d[pi] = 0;
            d_in_rp[pi] = -1;
            int in_sp = 0;
            for (int j = 0; j < p_ns[pi]; j++) {
                if (S[p_sp_idx[pi][j]] == d_patch) { in_sp = 1; break; }
            }
            if (in_sp) continue;
            for (int j = 0; j < p_nr[pi]; j++) {
                if (p_rp_wire[pi][j] == d_patch) { d_in_rp[pi] = j; break; }
            }
            if (d_in_rp[pi] >= 0) {
                can_use_d[pi] = 1; any_can = 1; any_in_rp = 1;
            } else if (p_ns[pi] + p_nr[pi] + 2 <= 6) {
                if (!depth_mode || n->arr[d_patch] <= n->req[P[pi]] - 1) {
                    if (!is_in_tfo(n, P[pi], d_patch, stamp, cur_stamp, qbuf)) {
                        can_use_d[pi] = 1; any_can = 1;
                    }
                }
            }
        }
        if (!any_can) continue;

        /* Case A: d_patch in S */
        int d_in_s = -1;
        for (int q = 0; q < ns; q++) if (S[q] == d_patch) { d_in_s = q; break; }
        if (d_in_s >= 0) {
            /* Fast odd-cycle check */
            int breaks = 0;
            for (int i = 0; i < cyc_len; i++) {
                int va = cyc[i], vb = cyc[(i + 1) % cyc_len];
                if (((va >> d_in_s) & 1) != ((vb >> d_in_s) & 1)) { breaks = 1; break; }
            }
            if (!breaks) continue;
            uint8_t reach_sdc[64];
            for (int s = 0; s < nr; s++) {
                if (!((reach64 >> s) & 1ULL)) reach_sdc[s] = 0;
                else reach_sdc[s] = ((s >> d_in_s) & 1) ? 2u : 1u;
            }
            if (eval_and_commit_35b_p_exact(n, lh, u1, u2, ns, S, reach64, np, P, min_p_tp,
                                            p_sp_mask, p_ns, p_nr, p_sp_idx, p_rp_wire, p_cof,
                                            d_patch, reach_sdc, can_use_d, d_in_rp,
                                            NULL, 0, exp_gates, nexp, depth_mode, touched, buf_cap,
                                            need_rebuild, &st->c_35bp_cse_bonus)) {
                st->c_35bp_exact_in_s++;
                return 1;
            }
            continue;
        }

        if (!n->has_lut[d_patch] || n->k[d_patch] < 1) continue;
        int kd = n->k[d_patch];
        uint64_t ttd = n->tt[d_patch];

        /* Case B: 1-level local tautology expansion |S U ins(d_patch)| <= 10 */
        {
            int U[12], nu = ns, d_pos[6], ok1 = 1;
            for (int q = 0; q < ns; q++) U[q] = S[q];
            for (int j = 0; j < kd; j++) {
                int x = n->ins[d_patch * 6 + j], f = -1;
                for (int q = 0; q < nu; q++) if (U[q] == x) { f = q; break; }
                if (f < 0) {
                    if (nu >= 10) { ok1 = 0; break; }
                    f = nu; U[nu++] = x;
                }
                d_pos[j] = f;
            }
            if (ok1) {
                int n_ext = nu - ns;
                int ext_rows = 1 << n_ext;
                /* Necessary-condition odd-cycle filter (only evaluates <= cyc_len vertices!) */
                int may_break = any_in_rp;
                if (!may_break && cyc_len >= 3) {
                    uint8_t cyc_r[64];
                    for (int i = 0; i < cyc_len; i++) {
                        int s = cyc[i];
                        uint8_t r = 0;
                        for (int ex = 0; ex < ext_rows; ex++) {
                            int m = s | (ex << ns);
                            int dm = 0;
                            for (int j = 0; j < kd; j++) if ((m >> d_pos[j]) & 1) dm |= (1 << j);
                            r |= (uint8_t)(1u << ((ttd >> dm) & 1ULL));
                            if (r == 3) break;
                        }
                        cyc_r[i] = r;
                    }
                    for (int i = 0; i < cyc_len; i++) {
                        if ((cyc_r[i] & cyc_r[(i + 1) % cyc_len]) == 0) { may_break = 1; break; }
                    }
                }
                if (may_break) {
                    uint8_t reach_sdc[64];
                    for (int s = 0; s < nr; s++) {
                        if (!((reach64 >> s) & 1ULL)) { reach_sdc[s] = 0; continue; }
                        uint8_t r = 0;
                        for (int ex = 0; ex < ext_rows; ex++) {
                            int m = s | (ex << ns);
                            int dm = 0;
                            for (int j = 0; j < kd; j++) if ((m >> d_pos[j]) & 1) dm |= (1 << j);
                            r |= (uint8_t)(1u << ((ttd >> dm) & 1ULL));
                            if (r == 3) break;
                        }
                        reach_sdc[s] = r;
                    }
                    if (eval_and_commit_35b_p_exact(n, lh, u1, u2, ns, S, reach64, np, P, min_p_tp,
                                                    p_sp_mask, p_ns, p_nr, p_sp_idx, p_rp_wire, p_cof,
                                                    d_patch, reach_sdc, can_use_d, d_in_rp,
                                                    NULL, 0, exp_gates, nexp, depth_mode, touched, buf_cap,
                                                    need_rebuild, &st->c_35bp_cse_bonus)) {
                        st->c_35bp_exact_lvl1++;
                        return 1;
                    }
                }
            }
        }

        /* Case C: 2-level local tautology expansion |S U leaves2(d_patch)| <= 10 */
        {
            int U2[12], nu2 = ns;
            for (int q = 0; q < ns; q++) U2[q] = S[q];
            int exp_flag[6], sub_g[6], n_sub = 0, ok2 = 1;
            memset(exp_flag, 0, sizeof(exp_flag));

            for (int j = 0; j < kd; j++) {
                int x = n->ins[d_patch * 6 + j];
                int in_s = 0;
                for (int q = 0; q < ns; q++) if (S[q] == x) { in_s = 1; break; }
                if (in_s) continue;
                int x_forbid = (x == u1 || x == u2 || is_touched(touched, buf_cap, x));
                if (!x_forbid) {
                    for (int pi = 0; pi < np; pi++) if (P[pi] == x) { x_forbid = 1; break; }
                }
                if (!x_forbid && n->has_lut[x] && n->k[x] >= 1 && n_sub < 6) {
                    int ov_x = 0, tmp_nu = nu2, add_ok = 1;
                    for (int r = 0; r < n->k[x]; r++) {
                        int y = n->ins[x * 6 + r], f = 0;
                        for (int q = 0; q < tmp_nu; q++) if (U2[q] == y) { f = 1; break; }
                        if (f) ov_x++;
                        else {
                            if (tmp_nu >= 10) { add_ok = 0; break; }
                            U2[tmp_nu++] = y;
                        }
                    }
                    if (add_ok && ov_x > 0) {
                        nu2 = tmp_nu;
                        exp_flag[j] = 1;
                        sub_g[n_sub++] = x;
                        continue;
                    }
                }
                int f = 0;
                for (int q = 0; q < nu2; q++) if (U2[q] == x) { f = 1; break; }
                if (!f) {
                    if (nu2 >= 10) { ok2 = 0; break; }
                    U2[nu2++] = x;
                }
            }
            if (ok2 && n_sub > 0) {
                int sub_pos[6][6], d_src_sub[6], d_pos2[6];
                for (int si = 0; si < n_sub; si++) {
                    int g = sub_g[si];
                    for (int r = 0; r < n->k[g]; r++) {
                        sub_pos[si][r] = 0;
                        for (int q = 0; q < nu2; q++) if (U2[q] == n->ins[g * 6 + r]) { sub_pos[si][r] = q; break; }
                    }
                }
                for (int j = 0; j < kd; j++) {
                    d_src_sub[j] = -1;
                    d_pos2[j] = 0;
                    if (exp_flag[j]) {
                        for (int si = 0; si < n_sub; si++) if (sub_g[si] == n->ins[d_patch * 6 + j]) { d_src_sub[j] = si; break; }
                    } else {
                        for (int q = 0; q < nu2; q++) if (U2[q] == n->ins[d_patch * 6 + j]) { d_pos2[j] = q; break; }
                    }
                }
                int n_ext = nu2 - ns;
                int ext_rows = 1 << n_ext;

                /* Necessary-condition odd-cycle filter on 2-level expansion */
                int may_break = any_in_rp;
                if (!may_break && cyc_len >= 3) {
                    uint8_t cyc_r[64];
                    for (int i = 0; i < cyc_len; i++) {
                        int s = cyc[i];
                        uint8_t r = 0;
                        for (int ex = 0; ex < ext_rows; ex++) {
                            int m = s | (ex << ns);
                            int dm = 0;
                            for (int j = 0; j < kd; j++) {
                                int bv;
                                if (d_src_sub[j] >= 0) {
                                    int si = d_src_sub[j], g = sub_g[si], gm = 0;
                                    for (int rr = 0; rr < n->k[g]; rr++) if ((m >> sub_pos[si][rr]) & 1) gm |= (1 << rr);
                                    bv = (int)((n->tt[g] >> gm) & 1ULL);
                                } else {
                                    bv = (m >> d_pos2[j]) & 1;
                                }
                                if (bv) dm |= (1 << j);
                            }
                            r |= (uint8_t)(1u << ((ttd >> dm) & 1ULL));
                            if (r == 3) break;
                        }
                        cyc_r[i] = r;
                    }
                    for (int i = 0; i < cyc_len; i++) {
                        if ((cyc_r[i] & cyc_r[(i + 1) % cyc_len]) == 0) { may_break = 1; break; }
                    }
                }
                if (may_break) {
                    uint8_t reach_sdc[64];
                    for (int s = 0; s < nr; s++) {
                        if (!((reach64 >> s) & 1ULL)) { reach_sdc[s] = 0; continue; }
                        uint8_t r = 0;
                        for (int ex = 0; ex < ext_rows; ex++) {
                            int m = s | (ex << ns);
                            int dm = 0;
                            for (int j = 0; j < kd; j++) {
                                int bv;
                                if (d_src_sub[j] >= 0) {
                                    int si = d_src_sub[j], g = sub_g[si], gm = 0;
                                    for (int rr = 0; rr < n->k[g]; rr++) if ((m >> sub_pos[si][rr]) & 1) gm |= (1 << rr);
                                    bv = (int)((n->tt[g] >> gm) & 1ULL);
                                } else {
                                    bv = (m >> d_pos2[j]) & 1;
                                }
                                if (bv) dm |= (1 << j);
                            }
                            r |= (uint8_t)(1u << ((ttd >> dm) & 1ULL));
                            if (r == 3) break;
                        }
                        reach_sdc[s] = r;
                    }
                    if (eval_and_commit_35b_p_exact(n, lh, u1, u2, ns, S, reach64, np, P, min_p_tp,
                                                    p_sp_mask, p_ns, p_nr, p_sp_idx, p_rp_wire, p_cof,
                                                    d_patch, reach_sdc, can_use_d, d_in_rp,
                                                    sub_g, n_sub, exp_gates, nexp, depth_mode, touched, buf_cap,
                                                    need_rebuild, &st->c_35bp_cse_bonus)) {
                        st->c_35bp_exact_lvl2++;
                        return 1;
                    }
                }
            }
        }
    }
    return 0;
}

static int try_xor_and_pcfdc_pair(CNet *n, const LutHash *lh, int u1, int u2,
                                  int en_36a, int en_pcfdc, int depth_mode,
                                  uint8_t *touched, int buf_cap,
                                  int *stamp, int *cur_stamp, int *qbuf,
                                  int *need_rebuild, UnifiedStats *st) {
    if (u1 == u2) return 0;
    if (!n->has_lut[u1] || !n->has_lut[u2] || n->is_po[u1] || n->is_po[u2]) return 0;
    if (n->k[u1] < 2 || n->k[u2] < 2 || is_touched(touched, buf_cap, u1) || is_touched(touched, buf_cap, u2)) return 0;

    int is_chain = 0;
    for (int j = 0; j < n->k[u2]; j++) if (n->ins[u2 * 6 + j] == u1) { is_chain = 1; break; }
    if (!is_chain) {
        for (int j = 0; j < n->k[u1]; j++) if (n->ins[u1 * 6 + j] == u2) {
            int tmp = u1; u1 = u2; u2 = tmp; is_chain = 1; break;
        }
    }

    int S[12], ns = 0;
    for (int j = 0; j < n->k[u1]; j++) S[ns++] = n->ins[u1 * 6 + j];
    for (int j = 0; j < n->k[u2]; j++) {
        int x = n->ins[u2 * 6 + j];
        if (x == u1) continue;
        int dup = 0;
        for (int q = 0; q < ns; q++) if (S[q] == x) { dup = 1; break; }
        if (!dup) { if (ns >= 6) return 0; S[ns++] = x; }
    }
    if (ns < 2 || ns > 6) return 0;

    int P[12], np = 0;
    for (int i = 0; i < n->fo[u1]; i++) {
        int p = n->fo_list[n->fo_off[u1] + i];
        if (p == u2) continue;
        if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) return 0;
        int dup = 0;
        for (int q = 0; q < np; q++) if (P[q] == p) { dup = 1; break; }
        if (!dup) { if (np >= 12) return 0; P[np++] = p; }
    }
    for (int i = 0; i < n->fo[u2]; i++) {
        int p = n->fo_list[n->fo_off[u2] + i];
        if (p == u1) return 0;
        if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) return 0;
        int dup = 0;
        for (int q = 0; q < np; q++) if (P[q] == p) { dup = 1; break; }
        if (!dup) { if (np >= 12) return 0; P[np++] = p; }
    }
    if (np == 0) return 0;

    int min_p_tp = n->n_topo + 1;
    for (int i = 0; i < np; i++) if (n->topo_pos[P[i]] < min_p_tp) min_p_tp = n->topo_pos[P[i]];
    for (int i = 0; i < ns; i++) if (n->has_lut[S[i]] && n->topo_pos[S[i]] >= min_p_tp) return 0;

    int u1_pos[6], u2_pos[6], u2_u1_pin = -1;
    for (int j = 0; j < n->k[u1]; j++) {
        u1_pos[j] = 0;
        for (int q = 0; q < ns; q++) if (S[q] == n->ins[u1 * 6 + j]) { u1_pos[j] = q; break; }
    }
    for (int j = 0; j < n->k[u2]; j++) {
        if (n->ins[u2 * 6 + j] == u1) { u2_u1_pin = j; u2_pos[j] = -1; }
        else {
            u2_pos[j] = 0;
            for (int q = 0; q < ns; q++) if (S[q] == n->ins[u2 * 6 + j]) { u2_pos[j] = q; break; }
        }
    }
    int nr = 1 << ns;
    uint64_t v1_tt = 0ULL, v2_tt = 0ULL;
    uint8_t v1[64], v2[64];
    for (int s = 0; s < nr; s++) {
        int m1 = 0;
        for (int j = 0; j < n->k[u1]; j++) if ((s >> u1_pos[j]) & 1) m1 |= (1 << j);
        v1[s] = (uint8_t)((n->tt[u1] >> m1) & 1ULL);
        if (v1[s]) v1_tt |= (1ULL << s);
        int m2 = (u2_u1_pin >= 0 && v1[s]) ? (1 << u2_u1_pin) : 0;
        for (int j = 0; j < n->k[u2]; j++) {
            if (j == u2_u1_pin) continue;
            if ((s >> u2_pos[j]) & 1) m2 |= (1 << j);
        }
        v2[s] = (uint8_t)((n->tt[u2] >> m2) & 1ULL);
        if (v2[s]) v2_tt |= (1ULL << s);
    }

    int exp_gates[6], nexp = 0;
    uint64_t reach64 = compute_tfi_sdc_reach64(n, ns, S, touched, buf_cap, exp_gates, &nexp);
    uint64_t full64 = (ns == 6) ? ~0ULL : ((1ULL << nr) - 1ULL);

    int p_sp_mask[12], p_ns[12], p_nr[12];
    int p_sp_idx[12][6], p_rp_wire[12][6];
    uint32_t p_cof[12][64];
    uint64_t adj[64];
    memset(adj, 0, (size_t)nr * sizeof(uint64_t));

    for (int pi = 0; pi < np; pi++) {
        int p = P[pi];
        int sp_mask = 0, nsp = 0, nrp = 0;
        int pin_kind[6], pin_idx[6];
        for (int j = 0; j < n->k[p]; j++) {
            int w = n->ins[p * 6 + j];
            if (w == u1) { pin_kind[j] = 0; pin_idx[j] = 0; }
            else if (w == u2) { pin_kind[j] = 1; pin_idx[j] = 0; }
            else {
                int sidx = -1;
                for (int q = 0; q < ns; q++) if (S[q] == w) { sidx = q; break; }
                if (sidx >= 0) {
                    pin_kind[j] = 2; pin_idx[j] = sidx;
                    sp_mask |= (1 << sidx);
                    p_sp_idx[pi][nsp++] = sidx;
                } else {
                    pin_kind[j] = 3; pin_idx[j] = nrp;
                    p_rp_wire[pi][nrp++] = w;
                }
            }
        }
        if (nsp + nrp + 1 > 6) return 0;
        p_sp_mask[pi] = sp_mask; p_ns[pi] = nsp; p_nr[pi] = nrp;
        int r_rows = 1 << nrp;
        uint64_t ttp = n->tt[p]; int kp = n->k[p];
        for (int s = 0; s < nr; s++) {
            if (!((reach64 >> s) & 1ULL)) { p_cof[pi][s] = 0; continue; }
            uint32_t cof = 0;
            int base_m = 0;
            for (int j = 0; j < kp; j++) {
                if (pin_kind[j] == 0 && v1[s]) base_m |= (1 << j);
                else if (pin_kind[j] == 1 && v2[s]) base_m |= (1 << j);
                else if (pin_kind[j] == 2 && ((s >> pin_idx[j]) & 1)) base_m |= (1 << j);
            }
            for (int r = 0; r < r_rows; r++) {
                int pm = base_m;
                for (int j = 0; j < kp; j++) if (pin_kind[j] == 3 && ((r >> pin_idx[j]) & 1)) pm |= (1 << j);
                if ((ttp >> pm) & 1ULL) cof |= (1U << r);
            }
            p_cof[pi][s] = cof;
        }
        for (int s1 = 0; s1 < nr; s1++) {
            if (!((reach64 >> s1) & 1ULL)) continue;
            int k1 = s1 & sp_mask; uint32_t c1 = p_cof[pi][s1];
            for (int s2 = s1 + 1; s2 < nr; s2++) {
                if (!((reach64 >> s2) & 1ULL)) continue;
                if ((s2 & sp_mask) == k1 && p_cof[pi][s2] != c1) {
                    adj[s1] |= (1ULL << s2);
                    adj[s2] |= (1ULL << s1);
                }
            }
        }
    }

    uint64_t h_tt = 0ULL;
    int cyc[64], cyc_len = 0;
    if (bfs_2color64_odd_cycle(nr, adj, &h_tt, cyc, &cyc_len)) {
        if (en_36a && commit_pair_with_shear(n, lh, u1, u2, ns, S, reach64, np, P, min_p_tp,
                                             p_ns, p_nr, p_sp_idx, p_rp_wire, p_cof,
                                             h_tt, -1, 0ULL, depth_mode, touched, buf_cap,
                                             exp_gates, nexp, need_rebuild, &st->c_36a_cse_bonus)) {
            st->c_36a_tfi_sdc++;
            return 1;
        }
        return 0;
    }

    if (en_36a) {
        /* 36A-1: Full-Support Wire Shear {u1, u2} -> {h(S), x_i} */
        for (int xi = 0; xi < ns; xi++) {
            int xw = S[xi];
            int pin_ok = 1;
            for (int pi = 0; pi < np; pi++) {
                int extra = ((p_sp_mask[pi] >> xi) & 1) ? 0 : 1;
                if (p_ns[pi] + p_nr[pi] + 1 + extra > 6) { pin_ok = 0; break; }
            }
            if (!pin_ok) continue;
            uint64_t p1 = 0ULL;
            for (int s = 0; s < nr; s++) if ((s >> xi) & 1) p1 |= (1ULL << s);
            uint64_t p0 = full64 ^ p1;
            uint64_t adj_sh[64];
            for (int s = 0; s < nr; s++) adj_sh[s] = adj[s] & (((p1 >> s) & 1ULL) ? p1 : p0);
            if (bfs_2color64(nr, adj_sh, &h_tt)) {
                if (commit_pair_with_shear(n, lh, u1, u2, ns, S, reach64, np, P, min_p_tp,
                                           p_ns, p_nr, p_sp_idx, p_rp_wire, p_cof,
                                           h_tt, xw, p1, depth_mode, touched, buf_cap,
                                           exp_gates, nexp, need_rebuild, &st->c_36a_cse_bonus)) {
                    st->c_36a_wire_shear++;
                    return 1;
                }
            }
        }

        /* 36A-2: 18-op Bitwise Mobius ANF Existing-Linear-Wire Shear */
        uint64_t a1 = anf6(v1_tt), a2 = anf6(v2_tt);
        int lin1 = 0, lin2 = 0;
        for (int i = 0; i < ns; i++) {
            if ((a1 >> (1 << i)) & 1ULL) lin1 |= (1 << i);
            if ((a2 >> (1 << i)) & 1ULL) lin2 |= (1 << i);
        }
        int cand_masks[64], ncm = 0;
        uint64_t seen_m = 0ULL;
        int pref[3] = {lin1, lin2, lin1 ^ lin2};
        for (int i = 0; i < 3; i++) {
            int m = pref[i];
            if (__builtin_popcount((unsigned)m) >= 2 && !((seen_m >> m) & 1ULL)) {
                cand_masks[ncm++] = m; seen_m |= (1ULL << m);
            }
        }
        for (int m = 3; m < nr; m++) {
            if (__builtin_popcount((unsigned)m) >= 2 && !((seen_m >> m) & 1ULL)) {
                cand_masks[ncm++] = m; seen_m |= (1ULL << m);
            }
        }
        for (int ci = 0; ci < ncm; ci++) {
            int alpha = cand_masks[ci];
            int l_ins[6], lk = 0;
            for (int j = 0; j < ns; j++) if ((alpha >> j) & 1) l_ins[lk++] = S[j];
            uint64_t l_tt = 0ULL;
            for (int m = 0; m < (1 << lk); m++) if (__builtin_parity((unsigned)m)) l_tt |= (1ULL << m);
            int l_flip = 0;
            int lw = lhash_find(lh, lk, l_ins, l_tt, &l_flip);
            if (lw < 0 || lw == u1 || lw == u2 || is_touched(touched, buf_cap, lw) ||
                n->topo_pos[lw] >= min_p_tp) continue;
            int pin_ok = 1;
            for (int pi = 0; pi < np; pi++) {
                int has_w = 0;
                for (int j = 0; j < p_nr[pi]; j++) if (p_rp_wire[pi][j] == lw) { has_w = 1; break; }
                if (p_ns[pi] + p_nr[pi] + 1 + (has_w ? 0 : 1) > 6) { pin_ok = 0; break; }
            }
            if (!pin_ok) continue;
            uint64_t p1 = 0ULL;
            for (int s = 0; s < nr; s++) if (__builtin_parity((unsigned)(s & alpha))) p1 |= (1ULL << s);
            uint64_t p0 = full64 ^ p1;
            uint64_t adj_sh[64];
            for (int s = 0; s < nr; s++) adj_sh[s] = adj[s] & (((p1 >> s) & 1ULL) ? p1 : p0);
            if (!bfs_2color64(nr, adj_sh, &h_tt)) continue;
            uint64_t l_val = l_flip ? (full64 ^ p1) : p1;
            if (commit_pair_with_shear(n, lh, u1, u2, ns, S, reach64, np, P, min_p_tp,
                                       p_ns, p_nr, p_sp_idx, p_rp_wire, p_cof,
                                       h_tt, lw, l_val, depth_mode, touched, buf_cap,
                                       exp_gates, nexp, need_rebuild, &st->c_36a_cse_bonus)) {
                st->c_36a_anf_lin++;
                return 1;
            }
        }

        /* 36A-3: Generalized Existing-Gate Shear over S (ins(w) subset S) */
        int cand_w[24], ncw = 0;
        for (int si = 0; si < ns && ncw < 24; si++) {
            int x = S[si];
            if (n->fo[x] > 64) continue;
            for (int fi = n->fo_off[x]; fi < n->fo_off[x + 1] && ncw < 24; fi++) {
                int w = n->fo_list[fi];
                if (w == u1 || w == u2 || !n->has_lut[w] || n->k[w] < 2) continue;
                if (is_touched(touched, buf_cap, w) || n->topo_pos[w] >= min_p_tp) continue;
                int dup = 0;
                for (int q = 0; q < ncw; q++) if (cand_w[q] == w) { dup = 1; break; }
                if (dup) continue;
                int all_in = 1;
                for (int j = 0; j < n->k[w]; j++) {
                    int f = n->ins[w * 6 + j], ok = 0;
                    for (int q = 0; q < ns; q++) if (S[q] == f) { ok = 1; break; }
                    if (!ok) { all_in = 0; break; }
                }
                if (all_in) cand_w[ncw++] = w;
            }
        }
        for (int wi = 0; wi < ncw; wi++) {
            int w = cand_w[wi];
            int pin_ok = 1;
            for (int pi = 0; pi < np; pi++) {
                int has_w = 0;
                for (int j = 0; j < p_nr[pi]; j++) if (p_rp_wire[pi][j] == w) { has_w = 1; break; }
                if (p_ns[pi] + p_nr[pi] + 1 + (has_w ? 0 : 1) > 6) { pin_ok = 0; break; }
            }
            if (!pin_ok) continue;
            int kw = n->k[w], wpos[6];
            for (int j = 0; j < kw; j++) {
                wpos[j] = 0;
                for (int q = 0; q < ns; q++) if (S[q] == n->ins[w * 6 + j]) { wpos[j] = q; break; }
            }
            uint64_t p1 = 0ULL;
            for (int s = 0; s < nr; s++) {
                int wm = 0;
                for (int j = 0; j < kw; j++) if ((s >> wpos[j]) & 1) wm |= (1 << j);
                if ((n->tt[w] >> wm) & 1ULL) p1 |= (1ULL << s);
            }
            uint64_t p0 = full64 ^ p1;
            uint64_t adj_sh[64];
            for (int s = 0; s < nr; s++) adj_sh[s] = adj[s] & (((p1 >> s) & 1ULL) ? p1 : p0);
            if (bfs_2color64(nr, adj_sh, &h_tt)) {
                if (commit_pair_with_shear(n, lh, u1, u2, ns, S, reach64, np, P, min_p_tp,
                                           p_ns, p_nr, p_sp_idx, p_rp_wire, p_cof,
                                           h_tt, w, p1, depth_mode, touched, buf_cap,
                                           exp_gates, nexp, need_rebuild, &st->c_36a_cse_bonus)) {
                    st->c_36a_ext_shear++;
                    return 1;
                }
            }
        }
    }

    /* 35B_P_EXACT: Zero-SAT 1- & 2-Level Local Tautology Patched CFDC! */
    if (en_pcfdc && cyc_len >= 3) {
        if (try_35b_p_exact_for_pair(n, lh, u1, u2, ns, S, reach64, np, P, min_p_tp,
                                     p_sp_mask, p_ns, p_nr, p_sp_idx, p_rp_wire, p_cof,
                                     cyc, cyc_len, exp_gates, nexp,
                                     depth_mode, touched, buf_cap,
                                     stamp, cur_stamp, qbuf, need_rebuild, st)) {
            return 1;
        }
    }
    return 0;
}

static int run_rule_36a_and_pcfdc(CNet *n, const LutHash *lh, int en_36a, int en_pcfdc,
                                  int depth_mode, uint8_t *touched, int buf_cap,
                                  int *stamp, int *cur_stamp, int *qbuf,
                                  int *need_rebuild, UnifiedStats *st) {
    int hits = 0;
    KeySet ks;
    kset_init(&ks, n->n_topo * 8 + 1024);

    for (int ti = 0; ti < n->n_topo; ti++) {
        int p = n->topo[ti];
        if (!n->has_lut[p] || n->k[p] < 2) continue;
        int kp = n->k[p];
        int pins[6];
        memcpy(pins, &n->ins[p * 6], (size_t)kp * sizeof(int));
        for (int i = 0; i < kp; i++) {
            int u1 = pins[i];
            if (!n->has_lut[u1] || n->is_po[u1] || n->k[u1] < 2) continue;
            if (!n->is_po[p] && kset_insert(&ks, pair_key(u1, p))) {
                if (try_xor_and_pcfdc_pair(n, lh, u1, p, en_36a, en_pcfdc, depth_mode,
                                           touched, buf_cap, stamp, cur_stamp, qbuf, need_rebuild, st)) {
                    hits++;
                    if (*need_rebuild) {
                        st->kset_rehashes += ks.rehashes;
                        if (ks.cap > st->kset_max_cap) st->kset_max_cap = ks.cap;
                        kset_free(&ks);
                        return hits;
                    }
                }
            }
            for (int j = i + 1; j < kp; j++) {
                int u2 = pins[j];
                if (!n->has_lut[u2] || n->is_po[u2] || n->k[u2] < 2) continue;
                if (kset_insert(&ks, pair_key(u1, u2))) {
                    if (try_xor_and_pcfdc_pair(n, lh, u1, u2, en_36a, en_pcfdc, depth_mode,
                                               touched, buf_cap, stamp, cur_stamp, qbuf, need_rebuild, st)) {
                        hits++;
                        if (*need_rebuild) {
                            st->kset_rehashes += ks.rehashes;
                            if (ks.cap > st->kset_max_cap) st->kset_max_cap = ks.cap;
                            kset_free(&ks);
                            return hits;
                        }
                    }
                }
            }
        }
    }

    int hcap = 1024;
    while (hcap < n->n_topo * 16) hcap *= 2;
    uint64_t *ht_k = (uint64_t *)calloc((size_t)hcap, sizeof(uint64_t));
    int *ht_g = (int *)malloc((size_t)hcap * sizeof(int));
    int hmask = hcap - 1;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!n->has_lut[u] || n->is_po[u] || n->k[u] < 3 || is_touched(touched, buf_cap, u)) continue;
        int ku = n->k[u];
        int ins_s[6]; memcpy(ins_s, &n->ins[u * 6], (size_t)ku * sizeof(int));
        for (int a = 0; a < ku; a++)
            for (int b = a + 1; b < ku; b++)
                if (ins_s[b] < ins_s[a]) { int t = ins_s[a]; ins_s[a] = ins_s[b]; ins_s[b] = t; }
        for (int a = 0; a < ku; a++) {
            for (int b = a + 1; b < ku; b++) {
                for (int c = b + 1; c < ku; c++) {
                    uint64_t tk = triple_key(ins_s[a], ins_s[b], ins_s[c]);
                    uint64_t h = (tk ^ (tk >> 33)) * 0xff51afd7ed558ccdULL;
                    int idx = (int)(h & (uint64_t)hmask);
                    int tries = 0;
                    while (ht_k[idx] != 0ULL && tries < 16) {
                        if (ht_k[idx] == tk) {
                            int v = ht_g[idx];
                            if (v != u && kset_insert(&ks, pair_key(u, v))) {
                                if (try_xor_and_pcfdc_pair(n, lh, u, v, en_36a, en_pcfdc, depth_mode,
                                                           touched, buf_cap, stamp, cur_stamp, qbuf, need_rebuild, st)) {
                                    hits++;
                                    if (*need_rebuild) {
                                        st->kset_rehashes += ks.rehashes;
                                        if (ks.cap > st->kset_max_cap) st->kset_max_cap = ks.cap;
                                        free(ht_k); free(ht_g); kset_free(&ks);
                                        return hits;
                                    }
                                }
                            }
                        }
                        idx = (idx + 1) & hmask;
                        tries++;
                    }
                    if (ht_k[idx] == 0ULL) { ht_k[idx] = tk; ht_g[idx] = u; }
                }
            }
        }
    }
    st->kset_rehashes += ks.rehashes;
    if (ks.cap > st->kset_max_cap) st->kset_max_cap = ks.cap;
    free(ht_k); free(ht_g);
    kset_free(&ks);
    return hits;
}

/* ============================================================================
 * PART 3: MOVE 36B (PASDC-2: 2-HOP RECONV TFO ODC + 2-PARENT COOP ABSORPTION)
 * ============================================================================ */

static int compute_odc_care_mask10(const CNet *n, int pj, int u_wire, int u_in_U,
                                   int nu, const int U[10], const uint8_t *touched, int buf_cap,
                                   const int *P, const int *can_abs_P, int np,
                                   uint64_t out_care[16], int out_q_touch[48], int *out_nqt) {
    int nq = n->fo[pj];
    if (n->is_po[pj] || nq < 1 || nq > 4) return 0;
    int nr = 1 << nu;
    int nw = (nr + 63) >> 6;
    int nqt = 0;

    int qs[4];
    for (int qi = 0; qi < nq; qi++) {
        int q = n->fo_list[n->fo_off[pj] + qi];
        if (!n->has_lut[q] || n->k[q] < 2 || is_touched(touched, buf_cap, q)) return 0;
        for (int pi = 0; pi < np; pi++) {
            if (P[pi] == q && (!can_abs_P || !can_abs_P[pi])) return 0;
        }
        if (q == u_wire) return 0;
        for (int j = 0; j < n->k[q]; j++) {
            int w = n->ins[q * 6 + j];
            if (w != pj && is_touched(touched, buf_cap, w)) return 0;
        }
        qs[qi] = q;
        if (nqt < 48) out_q_touch[nqt++] = q;
        for (int j = 0; j < n->k[q]; j++) {
            int w = n->ins[q * 6 + j];
            if (w != pj && nqt < 48) out_q_touch[nqt++] = w;
        }
    }

    uint64_t u_val[16];
    memset(u_val, 0, (size_t)nw * sizeof(uint64_t));
    int has_u_eval = 0;
    if (u_wire >= 0 && !u_in_U && n->has_lut[u_wire]) {
        int upos[6], ok_u = 1;
        for (int j = 0; j < n->k[u_wire]; j++) {
            int f = n->ins[u_wire * 6 + j], pos = -1;
            for (int t = 0; t < nu; t++) if (U[t] == f) { pos = t; break; }
            if (pos < 0) { ok_u = 0; break; }
            upos[j] = pos;
        }
        if (ok_u) {
            has_u_eval = 1;
            int ku = n->k[u_wire]; uint64_t ttu = n->tt[u_wire];
            for (int m = 0; m < nr; m++) {
                int um = 0;
                for (int j = 0; j < ku; j++) if ((m >> upos[j]) & 1) um |= (1 << j);
                if ((ttu >> um) & 1ULL) u_val[m >> 6] |= (1ULL << (m & 63));
            }
        }
    }

    memset(out_care, 0, (size_t)nw * sizeof(uint64_t));
    for (int qi = 0; qi < nq; qi++) {
        int q = qs[qi];
        int kq = n->k[q];
        uint64_t ttq = n->tt[q];
        int pj_pin = -1;
        int pkind[6], parg[6];
        uint64_t sib_val[6][16];
        int n_ext = 0;
        for (int j = 0; j < kq; j++) {
            int w = n->ins[q * 6 + j];
            if (w == pj) { pkind[j] = 0; parg[j] = 0; pj_pin = j; continue; }
            int pos = -1;
            for (int t = 0; t < nu; t++) if (U[t] == w) { pos = t; break; }
            if (pos >= 0) { pkind[j] = 1; parg[j] = pos; continue; }
            if (has_u_eval && w == u_wire) { pkind[j] = 2; parg[j] = 0; continue; }
            if (n->has_lut[w] && n->k[w] >= 1 && !is_touched(touched, buf_cap, w)) {
                int wpos[6], w_is_u[6], ok_w = 1;
                for (int b = 0; b < n->k[w]; b++) {
                    int f = n->ins[w * 6 + b];
                    int fp = -1;
                    for (int t = 0; t < nu; t++) if (U[t] == f) { fp = t; break; }
                    if (fp >= 0) { wpos[b] = fp; w_is_u[b] = 0; }
                    else if (has_u_eval && f == u_wire) { wpos[b] = -1; w_is_u[b] = 1; }
                    else { ok_w = 0; break; }
                }
                if (ok_w) {
                    pkind[j] = 3; parg[j] = j;
                    memset(sib_val[j], 0, (size_t)nw * sizeof(uint64_t));
                    int kw = n->k[w]; uint64_t ttw = n->tt[w];
                    for (int m = 0; m < nr; m++) {
                        int wm = 0;
                        int uv = (int)((u_val[m >> 6] >> (m & 63)) & 1ULL);
                        for (int b = 0; b < kw; b++) {
                            int bit = w_is_u[b] ? uv : ((m >> wpos[b]) & 1);
                            if (bit) wm |= (1 << b);
                        }
                        if ((ttw >> wm) & 1ULL) sib_val[j][m >> 6] |= (1ULL << (m & 63));
                    }
                    continue;
                }
            }
            pkind[j] = 4; parg[j] = n_ext++;
        }
        if (pj_pin < 0) return 0;

        uint64_t diff_tt = 0ULL;
        int bit_pj = 1 << pj_pin;
        for (int qm = 0; qm < (1 << kq); qm++) {
            if (!(qm & bit_pj)) {
                if (((ttq >> qm) & 1ULL) != ((ttq >> (qm | bit_pj)) & 1ULL)) {
                    diff_tt |= (1ULL << qm);
                }
            }
        }
        int e_rows = 1 << n_ext;
        for (int m = 0; m < nr; m++) {
            if ((out_care[m >> 6] >> (m & 63)) & 1ULL) continue;
            int base = 0;
            for (int j = 0; j < kq; j++) {
                if (pkind[j] == 1 && ((m >> parg[j]) & 1)) base |= (1 << j);
                else if (pkind[j] == 2 && ((u_val[m >> 6] >> (m & 63)) & 1ULL)) base |= (1 << j);
                else if (pkind[j] == 3 && ((sib_val[j][m >> 6] >> (m & 63)) & 1ULL)) base |= (1 << j);
            }
            int obs = 0;
            for (int e = 0; e < e_rows; e++) {
                int qm = base;
                for (int j = 0; j < kq; j++) if (pkind[j] == 4 && ((e >> parg[j]) & 1)) qm |= (1 << j);
                if ((diff_tt >> qm) & 1ULL) { obs = 1; break; }
            }
            if (obs) out_care[m >> 6] |= (1ULL << (m & 63));
        }
    }

    for (int ui = 0; ui < nu; ui++) {
        int w = U[ui];
        if (!n->has_lut[w] || n->k[w] < 1 || is_touched(touched, buf_cap, w)) continue;
        int wpos[6], all_in = 1;
        for (int j = 0; j < n->k[w]; j++) {
            int f = n->ins[w * 6 + j], fp = -1;
            for (int t = 0; t < nu; t++) if (U[t] == f) { fp = t; break; }
            if (fp < 0) { all_in = 0; break; }
            wpos[j] = fp;
        }
        if (!all_in) continue;
        if (nqt < 48) out_q_touch[nqt++] = w;
        int kw = n->k[w]; uint64_t ttw = n->tt[w];
        for (int m = 0; m < nr; m++) {
            int wm = 0;
            for (int j = 0; j < kw; j++) if ((m >> wpos[j]) & 1) wm |= (1 << j);
            int wv = (int)((ttw >> wm) & 1ULL);
            if (((m >> ui) & 1) != wv) {
                out_care[m >> 6] &= ~(1ULL << (m & 63));
            }
        }
    }

    int any_dc = 0;
    for (int w = 0; w < nw; w++) {
        uint64_t expected = (w == nw - 1 && (nr & 63)) ? ((1ULL << (nr & 63)) - 1ULL) : ~0ULL;
        if ((out_care[w] & expected) != expected) { any_dc = 1; break; }
    }
    if (!any_dc) return 0;

    *out_nqt = nqt;
    return 1;
}

static int find_odc_subset6(const CNet *n, int p, int nu, const int U[10],
                            const uint64_t val[16], const uint64_t care[16],
                            int pref_mask, int depth_mode,
                            int out_ins[6], int *out_k, uint64_t *out_tt, int *out_arr) {
    int nr = 1 << nu;
    int must_mask = 0, n_must = 0;
    for (int v = 0; v < nu; v++) {
        int bit = 1 << v, must = 0;
        for (int m = 0; m < nr; m++) {
            if (m & bit) continue;
            int m1 = m | bit;
            if (((care[m >> 6] >> (m & 63)) & 1ULL) && ((care[m1 >> 6] >> (m1 & 63)) & 1ULL)) {
                if (((val[m >> 6] >> (m & 63)) & 1ULL) != ((val[m1 >> 6] >> (m1 & 63)) & 1ULL)) {
                    must = 1; break;
                }
            }
        }
        if (must) {
            must_mask |= bit;
            n_must++;
            if (n_must > 6) return 0;
        }
    }

    int cands[256], nc = 0;
    if (pref_mask >= 0 && (pref_mask & must_mask) == must_mask && __builtin_popcount((unsigned)pref_mask) <= 6) {
        cands[nc++] = pref_mask;
    }
    int opt[10], n_opt = 0;
    for (int v = 0; v < nu; v++) if (!((must_mask >> v) & 1)) opt[n_opt++] = v;
    int need = 6 - n_must;
    if (need > n_opt) need = n_opt;
    if (nc == 0 || pref_mask != must_mask) cands[nc++] = must_mask;
    for (int sz = 1; sz <= need && nc < 256; sz++) {
        if (sz == 1) {
            for (int a = 0; a < n_opt && nc < 256; a++) cands[nc++] = must_mask | (1 << opt[a]);
        } else if (sz == 2) {
            for (int a = 0; a < n_opt && nc < 256; a++)
                for (int b = a + 1; b < n_opt && nc < 256; b++)
                    cands[nc++] = must_mask | (1 << opt[a]) | (1 << opt[b]);
        } else if (sz == 3) {
            for (int a = 0; a < n_opt && nc < 256; a++)
                for (int b = a + 1; b < n_opt && nc < 256; b++)
                    for (int c = b + 1; c < n_opt && nc < 256; c++)
                        cands[nc++] = must_mask | (1 << opt[a]) | (1 << opt[b]) | (1 << opt[c]);
        } else if (sz == 4) {
            for (int a = 0; a < n_opt && nc < 256; a++)
                for (int b = a + 1; b < n_opt && nc < 256; b++)
                    for (int c = b + 1; c < n_opt && nc < 256; c++)
                        for (int d = c + 1; d < n_opt && nc < 256; d++)
                            cands[nc++] = must_mask | (1 << opt[a]) | (1 << opt[b]) | (1 << opt[c]) | (1 << opt[d]);
        } else {
            for (int mask = 0; mask < (1 << n_opt) && nc < 256; mask++) {
                if (__builtin_popcount((unsigned)mask) != sz) continue;
                int cm = must_mask;
                for (int j = 0; j < n_opt; j++) if ((mask >> j) & 1) cm |= (1 << opt[j]);
                cands[nc++] = cm;
            }
        }
    }

    for (int ci = 0; ci < nc; ci++) {
        int kmask = cands[ci];
        int kpos[6], ck = 0;
        for (int v = 0; v < nu; v++) if ((kmask >> v) & 1) kpos[ck++] = v;
        if (ck > 6) continue;
        if (depth_mode) {
            int ma = 0;
            for (int j = 0; j < ck; j++) if (n->arr[U[kpos[j]]] > ma) ma = n->arr[U[kpos[j]]];
            if (ma + (ck >= 2 ? 1 : 0) > n->req[p]) continue;
        }
        uint64_t on = 0ULL, off = 0ULL;
        int ok = 1;
        for (int m = 0; m < nr; m++) {
            if (!((care[m >> 6] >> (m & 63)) & 1ULL)) continue;
            int idx = 0;
            for (int j = 0; j < ck; j++) if ((m >> kpos[j]) & 1) idx |= (1 << j);
            if ((val[m >> 6] >> (m & 63)) & 1ULL) on |= (1ULL << idx);
            else off |= (1ULL << idx);
            if (on & off) { ok = 0; break; }
        }
        if (!ok) continue;

        int nins[6];
        for (int j = 0; j < ck; j++) nins[j] = U[kpos[j]];
        uint64_t ntt = on & mask_k(ck);
        trim_lut(&ck, nins, &ntt);
        int ma = 0;
        for (int j = 0; j < ck; j++) if (n->arr[nins[j]] > ma) ma = n->arr[nins[j]];
        int arr_new = ma + (ck >= 2 ? 1 : 0);
        if (depth_mode && arr_new > n->req[p]) continue;

        int npos[6];
        for (int j = 0; j < ck; j++) {
            npos[j] = 0;
            for (int v = 0; v < nu; v++) if (U[v] == nins[j]) { npos[j] = v; break; }
        }
        int ver_ok = 1;
        for (int m = 0; m < nr; m++) {
            if (!((care[m >> 6] >> (m & 63)) & 1ULL)) continue;
            int idx = 0;
            for (int j = 0; j < ck; j++) if ((m >> npos[j]) & 1) idx |= (1 << j);
            if (((ntt >> idx) & 1ULL) != ((val[m >> 6] >> (m & 63)) & 1ULL)) { ver_ok = 0; break; }
        }
        if (!ver_ok) continue;
        memcpy(out_ins, nins, (size_t)ck * sizeof(int));
        *out_k = ck; *out_tt = ntt; *out_arr = arr_new;
        return 1;
    }
    return 0;
}

static int try_sub_catalyst_gen(const CNet *n, int u, int p_a, int arr_a, int p_b, int arr_b,
                                int p_j, int depth_mode, int use_sdc,
                                const uint64_t *care_opt, int care_nu, const int *care_U,
                                int out_ins[6], int *out_k, uint64_t *out_tt, int *out_arr) {
    int n_cat = (p_b >= 0) ? 2 : 1;
    int U[12], nu = 0;
    if (care_opt) {
        nu = care_nu;
        memcpy(U, care_U, (size_t)nu * sizeof(int));
    } else {
        if (!use_sdc) {
            U[nu++] = u;
        } else {
            for (int j = 0; j < n->k[u]; j++) U[nu++] = n->ins[u * 6 + j];
        }
        int srcs[3] = {p_j, p_a, p_b};
        for (int si = 0; si < (p_b >= 0 ? 3 : 2); si++) {
            int g = srcs[si];
            for (int j = 0; j < n->k[g]; j++) {
                int x = n->ins[g * 6 + j];
                if (x == u) continue;
                int dup = 0;
                for (int t = 0; t < nu; t++) if (U[t] == x) { dup = 1; break; }
                if (!dup) { if (nu >= 10) return 0; U[nu++] = x; }
            }
        }
    }

    int base[6], n_base = 0;
    for (int j = 0; j < n->k[p_j]; j++) {
        int x = n->ins[p_j * 6 + j];
        if (x != u && x != p_a && x != p_b) base[n_base++] = x;
    }
    if (n_base + n_cat > 6) return 0;
    int spare_max = 6 - (n_base + n_cat);

    int extra[10], n_ext = 0;
    int cats[2] = {p_a, p_b};
    for (int ci = 0; ci < n_cat; ci++) {
        int g = cats[ci];
        for (int j = 0; j < n->k[g]; j++) {
            int x = n->ins[g * 6 + j];
            if (x == u || x == p_a || x == p_b) continue;
            int dup = 0;
            for (int t = 0; t < n_base; t++) if (base[t] == x) { dup = 1; break; }
            for (int t = 0; t < n_ext; t++) if (extra[t] == x) { dup = 1; break; }
            if (!dup && n_ext < 10) extra[n_ext++] = x;
        }
    }

    int u_idx = -1, u_pos[6], pa_pos[6], pb_pos[6], pj_pos[6];
    for (int t = 0; t < nu; t++) if (U[t] == u) { u_idx = t; break; }
    if (u_idx < 0) {
        for (int j = 0; j < n->k[u]; j++) {
            u_pos[j] = -1;
            for (int t = 0; t < nu; t++) if (U[t] == n->ins[u * 6 + j]) { u_pos[j] = t; break; }
            if (u_pos[j] < 0) return 0;
        }
    }
    for (int j = 0; j < n->k[p_a]; j++) {
        int f = n->ins[p_a * 6 + j];
        if (f == u) pa_pos[j] = -1;
        else {
            pa_pos[j] = -2;
            for (int t = 0; t < nu; t++) if (U[t] == f) { pa_pos[j] = t; break; }
            if (pa_pos[j] < -1) return 0;
        }
    }
    if (p_b >= 0) {
        for (int j = 0; j < n->k[p_b]; j++) {
            int f = n->ins[p_b * 6 + j];
            if (f == u) pb_pos[j] = -1;
            else {
                pb_pos[j] = -2;
                for (int t = 0; t < nu; t++) if (U[t] == f) { pb_pos[j] = t; break; }
                if (pb_pos[j] < -1) return 0;
            }
        }
    }
    for (int j = 0; j < n->k[p_j]; j++) {
        int f = n->ins[p_j * 6 + j];
        if (f == u) pj_pos[j] = -1;
        else {
            pj_pos[j] = -2;
            for (int t = 0; t < nu; t++) if (U[t] == f) { pj_pos[j] = t; break; }
            if (pj_pos[j] < -1) return 0;
        }
    }

    int nr = 1 << nu;
    uint8_t va_arr[1024], vb_arr[1024], vj_arr[1024];
    int ku = n->k[u], kpa = n->k[p_a], kpb = (p_b >= 0) ? n->k[p_b] : 0, kpj = n->k[p_j];
    uint64_t ttu = n->tt[u], ttpa = n->tt[p_a], ttpb = (p_b >= 0) ? n->tt[p_b] : 0ULL, ttpj = n->tt[p_j];
    for (int m = 0; m < nr; m++) {
        int uv;
        if (u_idx >= 0) uv = (m >> u_idx) & 1;
        else {
            int um = 0;
            for (int j = 0; j < ku; j++) if ((m >> u_pos[j]) & 1) um |= (1 << j);
            uv = (int)((ttu >> um) & 1ULL);
        }
        int ma = 0;
        for (int j = 0; j < kpa; j++) {
            int b = (pa_pos[j] < 0) ? uv : ((m >> pa_pos[j]) & 1);
            if (b) ma |= (1 << j);
        }
        va_arr[m] = (uint8_t)((ttpa >> ma) & 1ULL);
        if (p_b >= 0) {
            int mb = 0;
            for (int j = 0; j < kpb; j++) {
                int b = (pb_pos[j] < 0) ? uv : ((m >> pb_pos[j]) & 1);
                if (b) mb |= (1 << j);
            }
            vb_arr[m] = (uint8_t)((ttpb >> mb) & 1ULL);
        } else vb_arr[m] = 0;
        int mj = 0;
        for (int j = 0; j < kpj; j++) {
            int b = (pj_pos[j] < 0) ? uv : ((m >> pj_pos[j]) & 1);
            if (b) mj |= (1 << j);
        }
        vj_arr[m] = (uint8_t)((ttpj >> mj) & 1ULL);
    }

    int base_pos[6], ext_pos[10];
    for (int j = 0; j < n_base; j++) {
        base_pos[j] = 0;
        for (int t = 0; t < nu; t++) if (U[t] == base[j]) { base_pos[j] = t; break; }
    }
    for (int j = 0; j < n_ext; j++) {
        ext_pos[j] = 0;
        for (int t = 0; t < nu; t++) if (U[t] == extra[j]) { ext_pos[j] = t; break; }
    }

    int max_sp = spare_max < n_ext ? spare_max : n_ext;
    if (max_sp > 2) max_sp = 2;
    for (int sp = 0; sp <= max_sp; sp++) {
        int n_comb = (sp == 0) ? 1 : (sp == 1 ? n_ext : (n_ext * (n_ext - 1)) / 2);
        int e1 = 0, e2 = 1;
        for (int ci = 0; ci < n_comb; ci++) {
            int sel[2], nsel = sp;
            if (sp == 1) sel[0] = ci;
            else if (sp == 2) {
                sel[0] = e1; sel[1] = e2;
                e2++;
                if (e2 >= n_ext) { e1++; e2 = e1 + 1; }
            }
            int cins[6], ck = 0;
            for (int j = 0; j < n_base; j++) cins[ck++] = base[j];
            for (int j = 0; j < nsel; j++) cins[ck++] = extra[sel[j]];
            int pa_pin = ck; cins[ck++] = p_a;
            int pb_pin = -1;
            if (p_b >= 0) { pb_pin = ck; cins[ck++] = p_b; }

            if (depth_mode) {
                int ma = arr_a;
                if (p_b >= 0 && arr_b > ma) ma = arr_b;
                for (int j = 0; j < n_base; j++) if (n->arr[base[j]] > ma) ma = n->arr[base[j]];
                for (int j = 0; j < nsel; j++) if (n->arr[extra[sel[j]]] > ma) ma = n->arr[extra[sel[j]]];
                if (ma + (ck >= 2 ? 1 : 0) > n->req[p_j]) continue;
            }

            uint64_t on = 0ULL, off = 0ULL;
            int ok = 1;
            for (int m = 0; m < nr; m++) {
                if (care_opt && !((care_opt[m >> 6] >> (m & 63)) & 1ULL)) continue;
                int idx = 0;
                for (int j = 0; j < n_base; j++) if ((m >> base_pos[j]) & 1) idx |= (1 << j);
                for (int j = 0; j < nsel; j++) if ((m >> ext_pos[sel[j]]) & 1) idx |= (1 << (n_base + j));
                if (va_arr[m]) idx |= (1 << pa_pin);
                if (pb_pin >= 0 && vb_arr[m]) idx |= (1 << pb_pin);
                if (vj_arr[m]) on |= (1ULL << idx);
                else off |= (1ULL << idx);
                if (on & off) { ok = 0; break; }
            }
            if (!ok) continue;

            uint64_t ntt = on & mask_k(ck);
            trim_lut(&ck, cins, &ntt);
            int ma = 0;
            for (int j = 0; j < ck; j++) {
                int a = (cins[j] == p_a) ? arr_a : ((p_b >= 0 && cins[j] == p_b) ? arr_b : n->arr[cins[j]]);
                if (a > ma) ma = a;
            }
            int arr_new = ma + (ck >= 2 ? 1 : 0);
            if (depth_mode && arr_new > n->req[p_j]) continue;

            int ck_src[6], ck_arg[6];
            for (int j = 0; j < ck; j++) {
                if (cins[j] == p_a) { ck_src[j] = 1; ck_arg[j] = 0; }
                else if (p_b >= 0 && cins[j] == p_b) { ck_src[j] = 2; ck_arg[j] = 0; }
                else {
                    ck_src[j] = 0; ck_arg[j] = 0;
                    for (int t = 0; t < nu; t++) if (U[t] == cins[j]) { ck_arg[j] = t; break; }
                }
            }
            int ver_ok = 1;
            for (int m = 0; m < nr; m++) {
                if (care_opt && !((care_opt[m >> 6] >> (m & 63)) & 1ULL)) continue;
                int idx = 0;
                for (int j = 0; j < ck; j++) {
                    int b = (ck_src[j] == 1) ? va_arr[m] : ((ck_src[j] == 2) ? vb_arr[m] : ((m >> ck_arg[j]) & 1));
                    if (b) idx |= (1 << j);
                }
                if ((int)((ntt >> idx) & 1ULL) != (int)vj_arr[m]) { ver_ok = 0; break; }
            }
            if (!ver_ok) continue;

            memcpy(out_ins, cins, (size_t)ck * sizeof(int));
            *out_k = ck; *out_tt = ntt; *out_arr = arr_new;
            return 1;
        }
    }
    return 0;
}

static int run_rule_36b_pasdc2(CNet *n, int depth_mode, uint8_t *touched, int buf_cap,
                               int *stamp, int *cur_stamp, int *qbuf,
                               int *need_rebuild, UnifiedStats *st) {
    int hits = 0;
    for (int ti = 0; ti < n->n_topo; ti++) {
        int u = n->topo[ti];
        if (!n->has_lut[u] || n->is_po[u] || n->k[u] < 2) continue;
        if (is_touched(touched, buf_cap, u)) continue;
        int m = n->fo[u];
        if (m < 1 || m > 8) continue;

        int ps[8], ok = 1;
        for (int i = 0; i < m; i++) {
            int p = n->fo_list[n->fo_off[u] + i];
            if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) { ok = 0; break; }
            for (int q = 0; q < i; q++) if (ps[q] == p) { ok = 0; break; }
            ps[i] = p;
        }
        if (!ok) continue;

        int can_abs[8], abs_k[8], abs_arr[8], abs_ins[8][6];
        uint64_t abs_tt[8];
        int n_abs = 0;
        for (int i = 0; i < m; i++) {
            can_abs[i] = compute_absorb_exact(n, ps[i], u, depth_mode,
                                              abs_ins[i], &abs_k[i], &abs_tt[i], &abs_arr[i]);
            if (can_abs[i]) n_abs++;
        }

        /* 36B-1: 2-Parent Cooperative Absorption */
        if (m >= 3 && n_abs >= 2 && n_abs < m) {
            int committed = 0;
            for (int ai = 0; ai < m && !committed; ai++) {
                if (!can_abs[ai]) continue;
                for (int bi = ai + 1; bi < m && !committed; bi++) {
                    if (!can_abs[bi]) continue;
                    int p_a = ps[ai], p_b = ps[bi];
                    int new_ins[8][6], new_k[8], new_arr[8];
                    uint64_t new_tt[8];
                    int all_ok = 1, any_back = 0, burns = 0;
                    for (int j = 0; j < m; j++) {
                        if (can_abs[j]) {
                            new_k[j] = abs_k[j];
                            memcpy(new_ins[j], abs_ins[j], (size_t)abs_k[j] * sizeof(int));
                            new_tt[j] = abs_tt[j];
                            new_arr[j] = abs_arr[j];
                            if (depth_mode && new_arr[j] > n->arr[ps[j]]) burns = 1;
                            continue;
                        }
                        int p_j = ps[j];
                        if (n->topo_pos[p_a] > n->topo_pos[p_j] && is_in_tfo(n, p_j, p_a, stamp, cur_stamp, qbuf)) {
                            all_ok = 0; break;
                        }
                        if (n->topo_pos[p_b] > n->topo_pos[p_j] && is_in_tfo(n, p_j, p_b, stamp, cur_stamp, qbuf)) {
                            all_ok = 0; break;
                        }
                        int got = try_sub_catalyst_gen(n, u, p_a, abs_arr[ai], p_b, abs_arr[bi], p_j,
                                                       depth_mode, 0, NULL, 0, NULL,
                                                       new_ins[j], &new_k[j], &new_tt[j], &new_arr[j]);
                        if (!got) {
                            got = try_sub_catalyst_gen(n, u, p_a, abs_arr[ai], p_b, abs_arr[bi], p_j,
                                                       depth_mode, 1, NULL, 0, NULL,
                                                       new_ins[j], &new_k[j], &new_tt[j], &new_arr[j]);
                        }
                        if (!got) { all_ok = 0; break; }
                        if (depth_mode && new_arr[j] > n->arr[p_j]) burns = 1;
                        for (int b = 0; b < new_k[j]; b++) {
                            if ((new_ins[j][b] == p_a && n->topo_pos[p_a] > n->topo_pos[p_j]) ||
                                (new_ins[j][b] == p_b && n->topo_pos[p_b] > n->topo_pos[p_j])) {
                                any_back = 1;
                            }
                        }
                    }
                    if (!all_ok) continue;
                    mark_touched(touched, buf_cap, u);
                    n->has_lut[u] = 0;
                    for (int j = 0; j < m; j++) {
                        int p = ps[j];
                        mark_touched(touched, buf_cap, p);
                        n->k[p] = new_k[j];
                        memcpy(&n->ins[p * 6], new_ins[j], (size_t)new_k[j] * sizeof(int));
                        n->tt[p] = new_tt[j];
                    }
                    st->c_36b_coop2++;
                    hits++;
                    committed = 1;
                    if (any_back || burns) { *need_rebuild = 1; return hits; }
                }
            }
            if (committed) continue;
        }

        /* 36B-2a: Reconvergent 2-Hop TFO ODC Direct Absorption / Pin-Drop */
        if (n_abs == m - 1) {
            int ji = -1;
            for (int i = 0; i < m; i++) if (!can_abs[i]) { ji = i; break; }
            int pj = ps[ji];
            if (!n->is_po[pj] && n->fo[pj] >= 1 && n->fo[pj] <= 4) {
                int U[10], nu = 0;
                for (int j = 0; j < n->k[pj]; j++) if (n->ins[pj * 6 + j] != u) U[nu++] = n->ins[pj * 6 + j];
                int pref_mask = (1 << nu) - 1;
                int ok_u = 1;
                for (int j = 0; j < n->k[u]; j++) {
                    int x = n->ins[u * 6 + j], dup = 0;
                    for (int t = 0; t < nu; t++) if (U[t] == x) { dup = 1; break; }
                    if (!dup) { if (nu >= 10) { ok_u = 0; break; } U[nu++] = x; }
                }
                uint64_t care[16];
                int q_touch[48], nqt = 0;
                if (ok_u && compute_odc_care_mask10(n, pj, u, 0, nu, U, touched, buf_cap, ps, can_abs, m, care, q_touch, &nqt)) {
                    int nr = 1 << nu, nw = (nr + 63) >> 6;
                    uint64_t val[16];
                    memset(val, 0, (size_t)nw * sizeof(uint64_t));
                    int upos[6], ppos[6], pu_pin = -1;
                    for (int j = 0; j < n->k[u]; j++) {
                        upos[j] = 0;
                        for (int t = 0; t < nu; t++) if (U[t] == n->ins[u * 6 + j]) { upos[j] = t; break; }
                    }
                    for (int j = 0; j < n->k[pj]; j++) {
                        if (n->ins[pj * 6 + j] == u) { pu_pin = j; ppos[j] = -1; }
                        else {
                            ppos[j] = 0;
                            for (int t = 0; t < nu; t++) if (U[t] == n->ins[pj * 6 + j]) { ppos[j] = t; break; }
                        }
                    }
                    int ku = n->k[u], kpj = n->k[pj];
                    uint64_t ttu = n->tt[u], ttpj = n->tt[pj];
                    for (int mv = 0; mv < nr; mv++) {
                        if (!((care[mv >> 6] >> (mv & 63)) & 1ULL)) continue;
                        int um = 0;
                        for (int j = 0; j < ku; j++) if ((mv >> upos[j]) & 1) um |= (1 << j);
                        int uv = (int)((ttu >> um) & 1ULL);
                        int pm = uv ? (1 << pu_pin) : 0;
                        for (int j = 0; j < kpj; j++) if (j != pu_pin && ((mv >> ppos[j]) & 1)) pm |= (1 << j);
                        if ((ttpj >> pm) & 1ULL) val[mv >> 6] |= (1ULL << (mv & 63));
                    }
                    int o_ins[6], o_k = 0, o_arr = 0;
                    uint64_t o_tt = 0ULL;
                    if (find_odc_subset6(n, pj, nu, U, val, care, pref_mask, depth_mode, o_ins, &o_k, &o_tt, &o_arr)) {
                        int burns = (depth_mode && o_arr > n->arr[pj]);
                        for (int i = 0; i < m; i++) if (i != ji && depth_mode && abs_arr[i] > n->arr[ps[i]]) burns = 1;
                        mark_touched(touched, buf_cap, u);
                        n->has_lut[u] = 0;
                        for (int i = 0; i < m; i++) {
                            int p = ps[i];
                            mark_touched(touched, buf_cap, p);
                            if (i == ji) {
                                n->k[p] = o_k;
                                memcpy(&n->ins[p * 6], o_ins, (size_t)o_k * sizeof(int));
                                n->tt[p] = o_tt;
                            } else {
                                n->k[p] = abs_k[i];
                                memcpy(&n->ins[p * 6], abs_ins[i], (size_t)abs_k[i] * sizeof(int));
                                n->tt[p] = abs_tt[i];
                            }
                        }
                        for (int qi = 0; qi < nqt; qi++) mark_touched(touched, buf_cap, q_touch[qi]);
                        st->c_36b_odc_abs++;
                        hits++;
                        if (burns) { *need_rebuild = 1; return hits; }
                        continue;
                    }
                }
            }
        }

        /* 36B-2b: ODC PASDC-2 Catalysis */
        if (m >= 2 && n_abs >= 1 && n_abs < m) {
            int committed = 0;
            for (int ai = 0; ai < m && !committed; ai++) {
                if (!can_abs[ai]) continue;
                int p_a = ps[ai], arr_a = abs_arr[ai];
                int new_ins[8][6], new_k[8], new_arr[8];
                uint64_t new_tt[8];
                int fail_idx = -1, n_fail = 0, any_back = 0, burns = (depth_mode && arr_a > n->arr[p_a]);
                for (int j = 0; j < m; j++) {
                    if (can_abs[j]) {
                        new_k[j] = abs_k[j];
                        memcpy(new_ins[j], abs_ins[j], (size_t)abs_k[j] * sizeof(int));
                        new_tt[j] = abs_tt[j];
                        new_arr[j] = abs_arr[j];
                        if (depth_mode && new_arr[j] > n->arr[ps[j]]) burns = 1;
                        continue;
                    }
                    int p_j = ps[j];
                    int cyc = (n->topo_pos[p_a] > n->topo_pos[p_j] && is_in_tfo(n, p_j, p_a, stamp, cur_stamp, qbuf));
                    int got = 0;
                    if (!cyc) {
                        got = try_sub_catalyst_gen(n, u, p_a, arr_a, -1, 0, p_j, depth_mode, 0, NULL, 0, NULL,
                                                   new_ins[j], &new_k[j], &new_tt[j], &new_arr[j]);
                        if (!got) {
                            got = try_sub_catalyst_gen(n, u, p_a, arr_a, -1, 0, p_j, depth_mode, 1, NULL, 0, NULL,
                                                       new_ins[j], &new_k[j], &new_tt[j], &new_arr[j]);
                        }
                    }
                    if (got) {
                        if (depth_mode && new_arr[j] > n->arr[p_j]) burns = 1;
                        for (int b = 0; b < new_k[j]; b++)
                            if (new_ins[j][b] == p_a && n->topo_pos[p_a] > n->topo_pos[p_j]) any_back = 1;
                    } else {
                        fail_idx = j; n_fail++;
                        if (n_fail > 1) break;
                    }
                }
                if (n_fail != 1) continue;
                int p_j = ps[fail_idx];
                if (n->is_po[p_j] || n->fo[p_j] < 1 || n->fo[p_j] > 4) continue;
                if (n->topo_pos[p_a] > n->topo_pos[p_j] && is_in_tfo(n, p_j, p_a, stamp, cur_stamp, qbuf)) continue;

                for (int use_sdc = 0; use_sdc <= 1 && !committed; use_sdc++) {
                    int U[10], nu = 0, ok_u = 1;
                    if (!use_sdc) { U[nu++] = u; }
                    else {
                        for (int j = 0; j < n->k[u]; j++) U[nu++] = n->ins[u * 6 + j];
                    }
                    int srcs[2] = {p_j, p_a};
                    for (int si = 0; si < 2 && ok_u; si++) {
                        int g = srcs[si];
                        for (int j = 0; j < n->k[g]; j++) {
                            int x = n->ins[g * 6 + j];
                            if (x == u) continue;
                            int dup = 0;
                            for (int t = 0; t < nu; t++) if (U[t] == x) { dup = 1; break; }
                            if (!dup) { if (nu >= 10) { ok_u = 0; break; } U[nu++] = x; }
                        }
                    }
                    if (!ok_u) continue;
                    uint64_t care[16];
                    int q_touch[48], nqt = 0;
                    if (!compute_odc_care_mask10(n, p_j, u, !use_sdc, nu, U, touched, buf_cap, ps, can_abs, m, care, q_touch, &nqt))
                        continue;

                    if (try_sub_catalyst_gen(n, u, p_a, arr_a, -1, 0, p_j, depth_mode, use_sdc,
                                             care, nu, U,
                                             new_ins[fail_idx], &new_k[fail_idx], &new_tt[fail_idx], &new_arr[fail_idx])) {
                        if (depth_mode && new_arr[fail_idx] > n->arr[p_j]) burns = 1;
                        for (int b = 0; b < new_k[fail_idx]; b++)
                            if (new_ins[fail_idx][b] == p_a && n->topo_pos[p_a] > n->topo_pos[p_j]) any_back = 1;
                        mark_touched(touched, buf_cap, u);
                        n->has_lut[u] = 0;
                        for (int j = 0; j < m; j++) {
                            int p = ps[j];
                            mark_touched(touched, buf_cap, p);
                            n->k[p] = new_k[j];
                            memcpy(&n->ins[p * 6], new_ins[j], (size_t)new_k[j] * sizeof(int));
                            n->tt[p] = new_tt[j];
                        }
                        for (int qi = 0; qi < nqt; qi++) mark_touched(touched, buf_cap, q_touch[qi]);
                        st->c_36b_odc_pasdc2++;
                        hits++;
                        committed = 1;
                        if (any_back || burns) { *need_rebuild = 1; return hits; }
                    }
                }
            }
        }
    }
    return hits;
}

/* ============================================================================
 * PART 4: MOVE 36C (COUPLED SIBLING CFDC 3->2) & MOVE 36D (4-COLOR DSATUR 3->2)
 * ============================================================================ */

static int try_triple_collapse(CNet *n, const LutHash *lh, int u1, int u2, int u3,
                               int en_36c, int en_36d, int depth_mode,
                               uint8_t *touched, int buf_cap, int *need_rebuild, UnifiedStats *st) {
    if (u1 == u2 || u1 == u3 || u2 == u3) return 0;
    int U3[3] = {u1, u2, u3};
    for (int i = 0; i < 3; i++) {
        int u = U3[i];
        if (!n->has_lut[u] || n->is_po[u] || n->k[u] < 2 || is_touched(touched, buf_cap, u)) return 0;
    }
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            if (n->topo_pos[U3[j]] < n->topo_pos[U3[i]]) { int t = U3[i]; U3[i] = U3[j]; U3[j] = t; }

    int S[16], ns = 0;
    for (int i = 0; i < 3; i++) {
        int u = U3[i];
        for (int j = 0; j < n->k[u]; j++) {
            int f = n->ins[u * 6 + j];
            if (f == U3[0] || f == U3[1] || f == U3[2]) continue;
            int dup = 0;
            for (int q = 0; q < ns; q++) if (S[q] == f) { dup = 1; break; }
            if (!dup) { if (ns >= 11) return 0; S[ns++] = f; }
        }
    }
    if (ns < 2 || ns > 11) return 0;

    int P[12], np = 0;
    for (int i = 0; i < 3; i++) {
        int u = U3[i];
        for (int fi = 0; fi < n->fo[u]; fi++) {
            int p = n->fo_list[n->fo_off[u] + fi];
            if (p == U3[0] || p == U3[1] || p == U3[2]) continue;
            if (is_touched(touched, buf_cap, p) || !n->has_lut[p] || n->k[p] < 2) return 0;
            int dup = 0;
            for (int q = 0; q < np; q++) if (P[q] == p) { dup = 1; break; }
            if (!dup) { if (np >= 12) return 0; P[np++] = p; }
        }
    }
    if (np == 0) return 0;

    int min_p_tp = n->n_topo + 1;
    for (int i = 0; i < np; i++) if (n->topo_pos[P[i]] < min_p_tp) min_p_tp = n->topo_pos[P[i]];
    for (int i = 0; i < ns; i++) if (n->has_lut[S[i]] && n->topo_pos[S[i]] >= min_p_tp) return 0;

    int b_masks[6], nbm = 0;
    if (ns >= 7) {
        if (!en_36c) return 0;
        for (int i = 0; i < 3; i++) {
            for (int j = i + 1; j < 3; j++) {
                int bm = 0;
                for (int a = 0; a < n->k[U3[i]]; a++) {
                    int f = n->ins[U3[i] * 6 + a];
                    for (int q = 0; q < ns; q++) if (S[q] == f) bm |= (1 << q);
                }
                for (int a = 0; a < n->k[U3[j]]; a++) {
                    int f = n->ins[U3[j] * 6 + a];
                    for (int q = 0; q < ns; q++) if (S[q] == f) bm |= (1 << q);
                }
                int nb = __builtin_popcount((unsigned)bm);
                if (nb >= 2 && nb <= 6 && (ns - nb) <= 5) {
                    int dup = 0;
                    for (int q = 0; q < nbm; q++) if (b_masks[q] == bm) dup = 1;
                    if (!dup && nbm < 6) b_masks[nbm++] = bm;
                }
            }
        }
        for (int i = 0; i < 3; i++) {
            int bm = 0;
            for (int a = 0; a < n->k[U3[i]]; a++) {
                int f = n->ins[U3[i] * 6 + a];
                for (int q = 0; q < ns; q++) if (S[q] == f) bm |= (1 << q);
            }
            int nb = __builtin_popcount((unsigned)bm);
            if (nb >= 2 && nb <= 6 && (ns - nb) <= 5) {
                int dup = 0;
                for (int q = 0; q < nbm; q++) if (b_masks[q] == bm) dup = 1;
                if (!dup && nbm < 6) b_masks[nbm++] = bm;
            }
        }
        if (nbm == 0) return 0;
        for (int pi = 0; pi < np; pi++) {
            int p = P[pi], rem = 0;
            for (int j = 0; j < n->k[p]; j++) {
                int w = n->ins[p * 6 + j];
                if (w != U3[0] && w != U3[1] && w != U3[2]) rem++;
            }
            if (rem + 1 > 6) return 0;
        }
    } else if (!en_36d) {
        return 0;
    }

    int nr = 1 << ns;
    int u_fkind[3][6], u_farg[3][6];
    for (int i = 0; i < 3; i++) {
        int u = U3[i];
        for (int j = 0; j < n->k[u]; j++) {
            int f = n->ins[u * 6 + j];
            if (f == U3[0]) { u_fkind[i][j] = 1; u_farg[i][j] = 0; }
            else if (f == U3[1]) { u_fkind[i][j] = 1; u_farg[i][j] = 1; }
            else if (f == U3[2]) { u_fkind[i][j] = 1; u_farg[i][j] = 2; }
            else {
                u_fkind[i][j] = 0; u_farg[i][j] = 0;
                for (int q = 0; q < ns; q++) if (S[q] == f) { u_farg[i][j] = q; break; }
            }
        }
    }
    uint8_t vu[3][2048];
    for (int s = 0; s < nr; s++) {
        for (int i = 0; i < 3; i++) {
            int u = U3[i], ku = n->k[u], um = 0;
            for (int j = 0; j < ku; j++) {
                int b = (u_fkind[i][j] == 0) ? ((s >> u_farg[i][j]) & 1) : (int)vu[u_farg[i][j]][s];
                if (b) um |= (1 << j);
            }
            vu[i][s] = (uint8_t)((n->tt[u] >> um) & 1ULL);
        }
    }

    /* CASE 1: |S| <= 6 -> 3->1 (BFS 2-color) OR 3->2 (4-Color DSATUR + Kempe-Chain) */
    if (ns <= 6 && en_36d) {
        int exp_gates[6], nexp = 0;
        uint64_t reach64 = compute_tfi_sdc_reach64(n, ns, S, touched, buf_cap, exp_gates, &nexp);
        int p_sp_mask[12], p_ns[12], p_nr[12];
        int p_sp_idx[12][6], p_rp_wire[12][6];
        uint32_t p_cof[12][64];
        uint64_t adj[64];
        memset(adj, 0, (size_t)nr * sizeof(uint64_t));
        int ok_1bit = 1, ok_2bit = 1;

        for (int pi = 0; pi < np; pi++) {
            int p = P[pi];
            int sp_mask = 0, nsp = 0, nrp = 0;
            int pin_kind[6], pin_idx[6];
            for (int j = 0; j < n->k[p]; j++) {
                int w = n->ins[p * 6 + j];
                if (w == U3[0]) { pin_kind[j] = 0; pin_idx[j] = 0; }
                else if (w == U3[1]) { pin_kind[j] = 0; pin_idx[j] = 1; }
                else if (w == U3[2]) { pin_kind[j] = 0; pin_idx[j] = 2; }
                else {
                    int sidx = -1;
                    for (int q = 0; q < ns; q++) if (S[q] == w) { sidx = q; break; }
                    if (sidx >= 0) {
                        pin_kind[j] = 1; pin_idx[j] = sidx;
                        sp_mask |= (1 << sidx);
                        p_sp_idx[pi][nsp++] = sidx;
                    } else {
                        pin_kind[j] = 2; pin_idx[j] = nrp;
                        p_rp_wire[pi][nrp++] = w;
                    }
                }
            }
            if (nsp + nrp + 1 > 6) ok_1bit = 0;
            if (nsp + nrp + 2 > 6) ok_2bit = 0;
            p_sp_mask[pi] = sp_mask; p_ns[pi] = nsp; p_nr[pi] = nrp;
            int r_rows = 1 << nrp;
            uint64_t ttp = n->tt[p]; int kp = n->k[p];
            for (int s = 0; s < nr; s++) {
                if (!((reach64 >> s) & 1ULL)) { p_cof[pi][s] = 0; continue; }
                uint32_t cof = 0; int base_m = 0;
                for (int j = 0; j < kp; j++) {
                    if (pin_kind[j] == 0 && vu[pin_idx[j]][s]) base_m |= (1 << j);
                    else if (pin_kind[j] == 1 && ((s >> pin_idx[j]) & 1)) base_m |= (1 << j);
                }
                for (int r = 0; r < r_rows; r++) {
                    int pm = base_m;
                    for (int j = 0; j < kp; j++) if (pin_kind[j] == 2 && ((r >> pin_idx[j]) & 1)) pm |= (1 << j);
                    if ((ttp >> pm) & 1ULL) cof |= (1U << r);
                }
                p_cof[pi][s] = cof;
            }
            for (int s1 = 0; s1 < nr; s1++) {
                if (!((reach64 >> s1) & 1ULL)) continue;
                int k1 = s1 & sp_mask; uint32_t c1 = p_cof[pi][s1];
                for (int s2 = s1 + 1; s2 < nr; s2++) {
                    if (!((reach64 >> s2) & 1ULL)) continue;
                    if ((s2 & sp_mask) == k1 && p_cof[pi][s2] != c1) {
                        adj[s1] |= (1ULL << s2);
                        adj[s2] |= (1ULL << s1);
                    }
                }
            }
        }

        uint64_t h0_tt = 0ULL, h1_tt = 0ULL;
        int n_bits = 0;
        if (ok_1bit && bfs_2color64(nr, adj, &h0_tt)) {
            n_bits = 1;
        } else if (ok_2bit) {
            uint8_t col4[64];
            if (dsatur_4color_kempe64(nr, adj, col4)) {
                h0_tt = 0ULL; h1_tt = 0ULL;
                for (int s = 0; s < nr; s++) {
                    if (col4[s] & 1) h0_tt |= (1ULL << s);
                    if (col4[s] & 2) h1_tt |= (1ULL << s);
                }
                n_bits = 2;
            }
        }

        if (n_bits > 0) {
            int hk[2], h_ins[2][6], cse_w[2] = {-1, -1}, cse_fl[2] = {0, 0}, h_arr[2] = {0, 0};
            int h_rep[2] = {-100, -101}, h_const[2] = {-1, -1};
            uint64_t h_trim[2] = {h0_tt & mask_k(ns), h1_tt & mask_k(ns)};
            for (int bi = 0; bi < n_bits; bi++) {
                hk[bi] = ns;
                memcpy(h_ins[bi], S, (size_t)ns * sizeof(int));
                trim_lut(&hk[bi], h_ins[bi], &h_trim[bi]);
                if (hk[bi] >= 2) {
                    int fl = 0;
                    int fw = lhash_find(lh, hk[bi], h_ins[bi], h_trim[bi], &fl);
                    if (fw >= 0 && fw != U3[0] && fw != U3[1] && fw != U3[2] &&
                        !is_touched(touched, buf_cap, fw) && n->topo_pos[fw] < min_p_tp) {
                        cse_w[bi] = fw; cse_fl[bi] = fl;
                    }
                }
                if (cse_w[bi] >= 0) { h_arr[bi] = n->arr[cse_w[bi]]; h_rep[bi] = cse_w[bi]; }
                else if (hk[bi] == 0) { h_const[bi] = (int)(h_trim[bi] & 1ULL); }
                else if (hk[bi] == 1) {
                    h_rep[bi] = h_ins[bi][0];
                    if ((h_trim[bi] & 3ULL) == 1ULL) cse_fl[bi] = 1;
                    h_arr[bi] = n->arr[h_rep[bi]];
                } else {
                    int ma = 0;
                    for (int j = 0; j < hk[bi]; j++) if (n->arr[h_ins[bi][j]] > ma) ma = n->arr[h_ins[bi][j]];
                    h_arr[bi] = ma + 1;
                }
            }

            int new_p_ins[12][6], new_p_k[12], burns = 0, all_ok = 1;
            uint64_t new_p_tt[12];
            for (int pi = 0; pi < np && all_ok; pi++) {
                int p = P[pi], nsp = p_ns[pi], nrp = p_nr[pi];
                int cins[8], ck = 0;
                for (int j = 0; j < nrp; j++) cins[ck++] = p_rp_wire[pi][j];
                for (int j = 0; j < nsp; j++) cins[ck++] = S[p_sp_idx[pi][j]];
                int hp[2] = {-1, -1};
                for (int bi = 0; bi < n_bits; bi++) {
                    if (h_const[bi] < 0) { hp[bi] = ck; cins[ck++] = h_rep[bi]; }
                }
                if (ck > 6) { all_ok = 0; break; }

                uint64_t ntt = 0ULL, filled = 0ULL;
                int r_rows = 1 << nrp;
                for (int s = 0; s < nr && all_ok; s++) {
                    if (!((reach64 >> s) & 1ULL)) continue;
                    int hb[2];
                    hb[0] = (int)((h0_tt >> s) & 1ULL) ^ cse_fl[0];
                    hb[1] = (n_bits == 2) ? ((int)((h1_tt >> s) & 1ULL) ^ cse_fl[1]) : 0;
                    int sp_bits = 0;
                    for (int j = 0; j < nsp; j++) if ((s >> p_sp_idx[pi][j]) & 1) sp_bits |= (1 << j);
                    uint32_t cof = p_cof[pi][s];
                    for (int r = 0; r < r_rows; r++) {
                        int idx = r | (sp_bits << nrp);
                        if (hp[0] >= 0 && hb[0]) idx |= (1 << hp[0]);
                        if (hp[1] >= 0 && hb[1]) idx |= (1 << hp[1]);
                        int bit = (int)((cof >> r) & 1U);
                        if ((filled >> idx) & 1ULL) {
                            if ((int)((ntt >> idx) & 1ULL) != bit) { all_ok = 0; break; }
                        } else {
                            filled |= (1ULL << idx);
                            if (bit) ntt |= (1ULL << idx);
                        }
                    }
                }
                if (!all_ok) break;
                trim_lut(&ck, cins, &ntt);
                if (ck > 6) { all_ok = 0; break; }

                int pin_src[6], pin_arg[6];
                for (int j = 0; j < ck; j++) {
                    int w = cins[j];
                    if (w == h_rep[0] && h_const[0] < 0) { pin_src[j] = 0; pin_arg[j] = 0; }
                    else if (n_bits == 2 && w == h_rep[1] && h_const[1] < 0) { pin_src[j] = 0; pin_arg[j] = 1; }
                    else {
                        int found = 0;
                        for (int q = 0; q < ns; q++) if (S[q] == w) { pin_src[j] = 1; pin_arg[j] = q; found = 1; break; }
                        if (!found) {
                            for (int q = 0; q < nrp; q++) if (p_rp_wire[pi][q] == w) { pin_src[j] = 2; pin_arg[j] = q; found = 1; break; }
                        }
                        if (!found) { all_ok = 0; break; }
                    }
                }
                if (!all_ok) break;
                for (int s = 0; s < nr && all_ok; s++) {
                    if (!((reach64 >> s) & 1ULL)) continue;
                    int hv[2] = {0, 0};
                    for (int bi = 0; bi < n_bits; bi++) {
                        int hm = 0;
                        for (int q = 0; q < hk[bi]; q++) {
                            int sq = 0;
                            for (int z = 0; z < ns; z++) if (S[z] == h_ins[bi][q]) { sq = z; break; }
                            if ((s >> sq) & 1) hm |= (1 << q);
                        }
                        hv[bi] = ((int)((h_trim[bi] >> hm) & 1ULL)) ^ cse_fl[bi];
                    }
                    uint32_t cof = p_cof[pi][s];
                    for (int r = 0; r < r_rows; r++) {
                        int pm = 0;
                        for (int j = 0; j < ck; j++) {
                            int b = (pin_src[j] == 0) ? hv[pin_arg[j]] :
                                    ((pin_src[j] == 1) ? ((s >> pin_arg[j]) & 1) : ((r >> pin_arg[j]) & 1));
                            if (b) pm |= (1 << j);
                        }
                        if (((ntt >> pm) & 1ULL) != ((uint64_t)((cof >> r) & 1U))) { all_ok = 0; break; }
                    }
                }
                if (!all_ok) break;
                if (depth_mode) {
                    int ma = 0;
                    for (int j = 0; j < ck; j++) {
                        int a = (cins[j] == -100) ? h_arr[0] : ((cins[j] == -101) ? h_arr[1] : n->arr[cins[j]]);
                        if (a > ma) ma = a;
                    }
                    int na = ma + (ck >= 2 ? 1 : 0);
                    if (na > n->req[p]) { all_ok = 0; break; }
                    if (na > n->arr[p]) burns = 1;
                }
                memcpy(new_p_ins[pi], cins, (size_t)ck * sizeof(int));
                new_p_k[pi] = ck; new_p_tt[pi] = ntt;
            }
            if (all_ok) {
                int need_h[2] = {0, 0}, h_id[2] = {-1, -1};
                for (int pi = 0; pi < np; pi++)
                    for (int j = 0; j < new_p_k[pi]; j++) {
                        if (new_p_ins[pi][j] == -100) need_h[0] = 1;
                        if (new_p_ins[pi][j] == -101) need_h[1] = 1;
                    }
                for (int bi = 0; bi < n_bits; bi++) {
                    if (need_h[bi]) {
                        h_id[bi] = cnet_new_node(n);
                        n->has_lut[h_id[bi]] = 1;
                        n->k[h_id[bi]] = hk[bi];
                        memcpy(&n->ins[h_id[bi] * 6], h_ins[bi], (size_t)hk[bi] * sizeof(int));
                        n->tt[h_id[bi]] = h_trim[bi];
                    } else {
                        st->c_36cd_cse_bonus++;
                    }
                }
                for (int i = 0; i < 3; i++) { mark_touched(touched, buf_cap, U3[i]); n->has_lut[U3[i]] = 0; }
                for (int ei = 0; ei < nexp; ei++) mark_touched(touched, buf_cap, exp_gates[ei]);
                for (int pi = 0; pi < np; pi++) {
                    int p = P[pi];
                    mark_touched(touched, buf_cap, p);
                    for (int j = 0; j < new_p_k[pi]; j++) {
                        if (new_p_ins[pi][j] == -100) new_p_ins[pi][j] = h_id[0];
                        else if (new_p_ins[pi][j] == -101) new_p_ins[pi][j] = h_id[1];
                    }
                    n->k[p] = new_p_k[pi];
                    memcpy(&n->ins[p * 6], new_p_ins[pi], (size_t)new_p_k[pi] * sizeof(int));
                    n->tt[p] = new_p_tt[pi];
                }
                if (n_bits == 1) st->c_36c_tri_2col++; else st->c_36d_dsatur4++;
                if (burns) *need_rebuild = 1;
                return 1;
            }
        }
    }

    /* CASE 2: 7 <= |S| <= 11 -> Two-Stage Coupled Sibling CFDC (3 -> 2) */
    if (!en_36c || ns < 7 || ns > 11 || nbm == 0) return 0;

    int p_s_mask[12], p_ns[12], p_nr[12];
    int p_s_idx[12][6], p_rp_wire[12][6];
    int p_pkind[12][6], p_pidx[12][6];
    for (int pi = 0; pi < np; pi++) {
        int p = P[pi], sm = 0, nsp = 0, nrp = 0;
        for (int j = 0; j < n->k[p]; j++) {
            int w = n->ins[p * 6 + j];
            if (w == U3[0]) { p_pkind[pi][j] = 0; p_pidx[pi][j] = 0; }
            else if (w == U3[1]) { p_pkind[pi][j] = 0; p_pidx[pi][j] = 1; }
            else if (w == U3[2]) { p_pkind[pi][j] = 0; p_pidx[pi][j] = 2; }
            else {
                int sidx = -1;
                for (int q = 0; q < ns; q++) if (S[q] == w) { sidx = q; break; }
                if (sidx >= 0) {
                    p_pkind[pi][j] = 1; p_pidx[pi][j] = sidx;
                    sm |= (1 << sidx); p_s_idx[pi][nsp++] = sidx;
                } else {
                    p_pkind[pi][j] = 2; p_pidx[pi][j] = nrp; p_rp_wire[pi][nrp++] = w;
                }
            }
        }
        if (nsp + nrp + 1 > 6) return 0;
        p_s_mask[pi] = sm; p_ns[pi] = nsp; p_nr[pi] = nrp;
    }

    uint32_t *p_cof_full[12];
    uint32_t cof_pool[12 * 2048];
    uint8_t cof_ready[12];
    memset(cof_ready, 0, sizeof(cof_ready));
    for (int pi = 0; pi < np; pi++) p_cof_full[pi] = &cof_pool[pi * 2048];

    for (int bmi = 0; bmi < nbm; bmi++) {
        int bm = b_masks[bmi];
        int B_idx[6], F_idx[5], nb = 0, nf = 0;
        int B_wire[6], F_wire[5];
        for (int q = 0; q < ns; q++) {
            if ((bm >> q) & 1) { B_idx[nb] = q; B_wire[nb] = S[q]; nb++; }
            else { F_idx[nf] = q; F_wire[nf] = S[q]; nf++; }
        }
        int nr_b = 1 << nb, nr_f = 1 << nf;

        int bf_to_s[64][32];
        for (int b = 0; b < nr_b; b++) {
            int sb = 0;
            for (int j = 0; j < nb; j++) if ((b >> j) & 1) sb |= (1 << B_idx[j]);
            for (int f = 0; f < nr_f; f++) {
                int sf = sb;
                for (int j = 0; j < nf; j++) if ((f >> j) & 1) sf |= (1 << F_idx[j]);
                bf_to_s[b][f] = sf;
            }
        }

        int exp_b[6], nexp_b = 0;
        uint64_t reach_b = compute_tfi_sdc_reach64(n, nb, B_wire, touched, buf_cap, exp_b, &nexp_b);
        uint64_t adj_b[64];
        memset(adj_b, 0, (size_t)nr_b * sizeof(uint64_t));
        int stage1_ok = 1;

        for (int pi = 0; pi < np && stage1_ok; pi++) {
            if (!cof_ready[pi]) {
                int p = P[pi], nrp = p_nr[pi], r_rows = 1 << nrp;
                uint64_t ttp = n->tt[p]; int kp = n->k[p];
                for (int s = 0; s < nr; s++) {
                    uint32_t cof = 0; int base_m = 0;
                    for (int j = 0; j < kp; j++) {
                        if (p_pkind[pi][j] == 0 && vu[p_pidx[pi][j]][s]) base_m |= (1 << j);
                        else if (p_pkind[pi][j] == 1 && ((s >> p_pidx[pi][j]) & 1)) base_m |= (1 << j);
                    }
                    for (int r = 0; r < r_rows; r++) {
                        int pm = base_m;
                        for (int j = 0; j < kp; j++) if (p_pkind[pi][j] == 2 && ((r >> p_pidx[pi][j]) & 1)) pm |= (1 << j);
                        if ((ttp >> pm) & 1ULL) cof |= (1U << r);
                    }
                    p_cof_full[pi][s] = cof;
                }
                cof_ready[pi] = 1;
            }
            int sp_b_mask = 0;
            for (int j = 0; j < nb; j++) if ((p_s_mask[pi] >> B_idx[j]) & 1) sp_b_mask |= (1 << j);

            uint64_t h_sig[64];
            int grp_rep[64][2];
            uint64_t grp_mask[64][2];
            int grp_cnt[64];
            memset(grp_cnt, 0, sizeof(grp_cnt));
            for (int b = 0; b < nr_b; b++) {
                if (!((reach_b >> b) & 1ULL)) { h_sig[b] = 0; continue; }
                uint64_t hv = 14695981039346656037ULL;
                for (int f = 0; f < nr_f; f++) {
                    hv ^= (uint64_t)p_cof_full[pi][bf_to_s[b][f]];
                    hv *= 1099511628211ULL;
                }
                h_sig[b] = hv;
                int kb = b & sp_b_mask;
                int matched = -1;
                for (int gi = 0; gi < grp_cnt[kb]; gi++) {
                    int rb = grp_rep[kb][gi];
                    if (h_sig[rb] == hv) {
                        int eq = 1;
                        for (int f = 0; f < nr_f; f++) {
                            if (p_cof_full[pi][bf_to_s[b][f]] != p_cof_full[pi][bf_to_s[rb][f]]) { eq = 0; break; }
                        }
                        if (eq) { matched = gi; break; }
                    }
                }
                if (matched >= 0) {
                    grp_mask[kb][matched] |= (1ULL << b);
                } else {
                    if (grp_cnt[kb] >= 2) { stage1_ok = 0; break; }
                    int gi = grp_cnt[kb]++;
                    grp_rep[kb][gi] = b;
                    grp_mask[kb][gi] = (1ULL << b);
                }
            }
            if (!stage1_ok) break;
            for (int kb = 0; kb < nr_b; kb++) {
                if (grp_cnt[kb] == 2) {
                    uint64_t m0 = grp_mask[kb][0], m1 = grp_mask[kb][1];
                    uint64_t t = m0;
                    while (t) { int b = __builtin_ctzll(t); t &= t - 1; adj_b[b] |= m1; }
                    t = m1;
                    while (t) { int b = __builtin_ctzll(t); t &= t - 1; adj_b[b] |= m0; }
                }
            }
        }
        if (!stage1_ok) continue;
        uint64_t h1_tt_raw = 0ULL;
        if (!bfs_2color64(nr_b, adj_b, &h1_tt_raw)) continue;

        int nr2 = 1 << (1 + nf);
        int rep_b[2] = {-1, -1};
        for (int b = 0; b < nr_b; b++) {
            if (!((reach_b >> b) & 1ULL)) continue;
            int hb = (int)((h1_tt_raw >> b) & 1ULL);
            if (rep_b[hb] < 0) rep_b[hb] = b;
        }
        if (rep_b[0] < 0 && rep_b[1] < 0) continue;

        uint64_t adj2[64];
        memset(adj2, 0, (size_t)nr2 * sizeof(uint64_t));
        uint8_t p_use_h1[12];
        int stage2_ok = 1;

        for (int pi = 0; pi < np && stage2_ok; pi++) {
            p_use_h1[pi] = (uint8_t)((p_ns[pi] + p_nr[pi] + 2 <= 6) ? 1 : 0);
            int sp_b_mask = 0, sp_f_mask = 0;
            for (int j = 0; j < nb; j++) if ((p_s_mask[pi] >> B_idx[j]) & 1) sp_b_mask |= (1 << j);
            for (int j = 0; j < nf; j++) if ((p_s_mask[pi] >> F_idx[j]) & 1) sp_f_mask |= (1 << j);
            int sp2_mask = (sp_f_mask << 1) | (p_use_h1[pi] ? 1 : 0);

            int n_kb = 0;
            int rep_kb[64][2];
            int kb_to_slot[64];
            memset(kb_to_slot, -1, sizeof(kb_to_slot));
            for (int b = 0; b < nr_b; b++) {
                if (!((reach_b >> b) & 1ULL)) continue;
                int kb = b & sp_b_mask;
                int slot = kb_to_slot[kb];
                if (slot < 0) {
                    slot = n_kb++;
                    kb_to_slot[kb] = slot;
                    rep_kb[slot][0] = -1;
                    rep_kb[slot][1] = -1;
                }
                int hb = (int)((h1_tt_raw >> b) & 1ULL);
                if (rep_kb[slot][hb] < 0) rep_kb[slot][hb] = b;
            }
            for (int v1 = 0; v1 < nr2; v1++) {
                int h1_1 = v1 & 1, f1 = v1 >> 1;
                for (int v2 = v1 + 1; v2 < nr2; v2++) {
                    if ((v2 & sp2_mask) != (v1 & sp2_mask)) continue;
                    int h1_2 = v2 & 1, f2 = v2 >> 1;
                    int diff = 0;
                    for (int slot = 0; slot < n_kb; slot++) {
                        int b1 = rep_kb[slot][h1_1];
                        int b2 = rep_kb[slot][h1_2];
                        if (b1 < 0 || b2 < 0) continue;
                        if (p_cof_full[pi][bf_to_s[b1][f1]] != p_cof_full[pi][bf_to_s[b2][f2]]) {
                            diff = 1; break;
                        }
                    }
                    if (diff) { adj2[v1] |= (1ULL << v2); adj2[v2] |= (1ULL << v1); }
                }
            }
        }
        if (!stage2_ok) continue;

        uint64_t h2_tt_raw = 0ULL;
        if (!bfs_2color64(nr2, adj2, &h2_tt_raw)) continue;

        int h1_ins[6], h1_k = nb;
        memcpy(h1_ins, B_wire, (size_t)nb * sizeof(int));
        uint64_t h1_tt = h1_tt_raw & mask_k(nb);
        trim_lut(&h1_k, h1_ins, &h1_tt);
        int h1_cse = -1, h1_fl = 0, h1_arr = 0, h1_rep = -100, h1_const = -1;
        if (h1_k >= 2) {
            int fl = 0;
            int fw = lhash_find(lh, h1_k, h1_ins, h1_tt, &fl);
            if (fw >= 0 && fw != U3[0] && fw != U3[1] && fw != U3[2] &&
                !is_touched(touched, buf_cap, fw) && n->topo_pos[fw] < min_p_tp) {
                h1_cse = fw; h1_fl = fl;
            }
        }
        if (h1_cse >= 0) { h1_rep = h1_cse; h1_arr = n->arr[h1_cse]; }
        else if (h1_k == 0) { h1_const = (int)(h1_tt & 1ULL); }
        else if (h1_k == 1) {
            h1_rep = h1_ins[0];
            if ((h1_tt & 3ULL) == 1ULL) h1_fl = 1;
            h1_arr = n->arr[h1_rep];
        } else {
            int ma = 0;
            for (int j = 0; j < h1_k; j++) if (n->arr[h1_ins[j]] > ma) ma = n->arr[h1_ins[j]];
            h1_arr = ma + 1;
        }

        int h2_ins[6], h2_k = 0;
        uint64_t h2_tt = 0ULL;
        if (h1_const >= 0) {
            h2_k = nf;
            for (int j = 0; j < nf; j++) h2_ins[j] = F_wire[j];
            for (int f = 0; f < nr_f; f++) {
                int v = (f << 1) | h1_const;
                if ((h2_tt_raw >> v) & 1ULL) h2_tt |= (1ULL << f);
            }
        } else {
            h2_ins[0] = h1_rep;
            for (int j = 0; j < nf; j++) h2_ins[1 + j] = F_wire[j];
            h2_k = 1 + nf;
            for (int m = 0; m < nr2; m++) {
                int hb = (m & 1) ^ h1_fl;
                int v = (m & ~1) | hb;
                if ((h2_tt_raw >> v) & 1ULL) h2_tt |= (1ULL << m);
            }
        }
        trim_lut(&h2_k, h2_ins, &h2_tt);
        int h2_cse = -1, h2_fl = 0, h2_arr = 0, h2_rep = -101, h2_const = -1;
        if (h2_k >= 2 && h1_rep >= 0) {
            int fl = 0;
            int fw = lhash_find(lh, h2_k, h2_ins, h2_tt, &fl);
            if (fw >= 0 && fw != U3[0] && fw != U3[1] && fw != U3[2] &&
                !is_touched(touched, buf_cap, fw) && n->topo_pos[fw] < min_p_tp) {
                h2_cse = fw; h2_fl = fl;
            }
        }
        if (h2_cse >= 0) { h2_rep = h2_cse; h2_arr = n->arr[h2_cse]; }
        else if (h2_k == 0) { h2_const = (int)(h2_tt & 1ULL); }
        else if (h2_k == 1) {
            h2_rep = h2_ins[0];
            if ((h2_tt & 3ULL) == 1ULL) h2_fl = 1;
            h2_arr = (h2_rep == -100) ? h1_arr : n->arr[h2_rep];
        } else {
            int ma = 0;
            for (int j = 0; j < h2_k; j++) {
                int a = (h2_ins[j] == -100) ? h1_arr : n->arr[h2_ins[j]];
                if (a > ma) ma = a;
            }
            h2_arr = ma + 1;
        }

        uint8_t h1_ev[2048], h2_ev[2048];
        int h1_spos[6], h2_spos[6];
        for (int j = 0; j < h1_k; j++) {
            h1_spos[j] = 0;
            for (int q = 0; q < ns; q++) if (S[q] == h1_ins[j]) { h1_spos[j] = q; break; }
        }
        for (int j = 0; j < h2_k; j++) {
            if (h2_ins[j] == h1_rep && h1_const < 0) h2_spos[j] = -1;
            else {
                h2_spos[j] = 0;
                for (int q = 0; q < ns; q++) if (S[q] == h2_ins[j]) { h2_spos[j] = q; break; }
            }
        }
        for (int s = 0; s < nr; s++) {
            int m1 = 0;
            for (int j = 0; j < h1_k; j++) if ((s >> h1_spos[j]) & 1) m1 |= (1 << j);
            h1_ev[s] = (uint8_t)((h1_k == 0) ? (h1_tt & 1ULL) : (((h1_tt >> m1) & 1ULL) ^ (uint64_t)h1_fl));
            int m2 = 0;
            for (int j = 0; j < h2_k; j++) {
                int b = (h2_spos[j] < 0) ? (int)h1_ev[s] : ((s >> h2_spos[j]) & 1);
                if (b) m2 |= (1 << j);
            }
            h2_ev[s] = (uint8_t)((h2_k == 0) ? (h2_tt & 1ULL) : (((h2_tt >> m2) & 1ULL) ^ (uint64_t)h2_fl));
        }

        int new_p_ins[12][6], new_p_k[12], burns = 0, all_ok = 1;
        uint64_t new_p_tt[12];
        for (int pi = 0; pi < np && all_ok; pi++) {
            int p = P[pi], nsp = p_ns[pi], nrp = p_nr[pi];
            int cins[8], ck = 0;
            for (int j = 0; j < nrp; j++) cins[ck++] = p_rp_wire[pi][j];
            for (int j = 0; j < nsp; j++) cins[ck++] = S[p_s_idx[pi][j]];
            int h1p = -1, h2p = -1;
            if (p_use_h1[pi] && h1_const < 0) {
                int dup = -1;
                for (int j = 0; j < ck; j++) if (cins[j] == h1_rep) { dup = j; break; }
                if (dup >= 0) h1p = dup; else { h1p = ck; cins[ck++] = h1_rep; }
            }
            if (h2_const < 0) {
                int dup = -1;
                for (int j = 0; j < ck; j++) if (cins[j] == h2_rep) { dup = j; break; }
                if (dup >= 0) h2p = dup; else { h2p = ck; cins[ck++] = h2_rep; }
            }
            if (ck > 6) { all_ok = 0; break; }

            uint64_t ntt = 0ULL, filled = 0ULL;
            int r_rows = 1 << nrp;
            for (int b = 0; b < nr_b && all_ok; b++) {
                if (!((reach_b >> b) & 1ULL)) continue;
                for (int f = 0; f < nr_f && all_ok; f++) {
                    int s = bf_to_s[b][f];
                    int sp_bits = 0;
                    for (int j = 0; j < nsp; j++) if ((s >> p_s_idx[pi][j]) & 1) sp_bits |= (1 << j);
                    uint32_t cof = p_cof_full[pi][s];
                    for (int r = 0; r < r_rows; r++) {
                        int idx = r | (sp_bits << nrp);
                        if (h1p >= nrp + nsp && h1_ev[s]) idx |= (1 << h1p);
                        if (h2p >= nrp + nsp && h2_ev[s]) idx |= (1 << h2p);
                        int bit = (int)((cof >> r) & 1U);
                        if ((filled >> idx) & 1ULL) {
                            if ((int)((ntt >> idx) & 1ULL) != bit) { all_ok = 0; break; }
                        } else {
                            filled |= (1ULL << idx);
                            if (bit) ntt |= (1ULL << idx);
                        }
                    }
                }
            }
            if (!all_ok) break;
            trim_lut(&ck, cins, &ntt);
            if (ck > 6) { all_ok = 0; break; }

            int pin_src[6], pin_arg[6];
            for (int j = 0; j < ck; j++) {
                int w = cins[j];
                if (w == h1_rep && h1_const < 0) { pin_src[j] = 0; pin_arg[j] = 0; }
                else if (w == h2_rep && h2_const < 0) { pin_src[j] = 1; pin_arg[j] = 0; }
                else {
                    int found = 0;
                    for (int q = 0; q < ns; q++) if (S[q] == w) { pin_src[j] = 2; pin_arg[j] = q; found = 1; break; }
                    if (!found) {
                        for (int q = 0; q < nrp; q++) if (p_rp_wire[pi][q] == w) { pin_src[j] = 3; pin_arg[j] = q; found = 1; break; }
                    }
                    if (!found) { all_ok = 0; break; }
                }
            }
            if (!all_ok) break;
            for (int b = 0; b < nr_b && all_ok; b++) {
                if (!((reach_b >> b) & 1ULL)) continue;
                for (int f = 0; f < nr_f && all_ok; f++) {
                    int s = bf_to_s[b][f];
                    uint32_t cof = p_cof_full[pi][s];
                    for (int r = 0; r < r_rows; r++) {
                        int pm = 0;
                        for (int j = 0; j < ck; j++) {
                            int bit = (pin_src[j] == 0) ? (int)h1_ev[s] :
                                      ((pin_src[j] == 1) ? (int)h2_ev[s] :
                                       ((pin_src[j] == 2) ? ((s >> pin_arg[j]) & 1) : ((r >> pin_arg[j]) & 1)));
                            if (bit) pm |= (1 << j);
                        }
                        if (((ntt >> pm) & 1ULL) != ((uint64_t)((cof >> r) & 1U))) { all_ok = 0; break; }
                    }
                }
            }
            if (!all_ok) break;
            if (depth_mode) {
                int ma = 0;
                for (int j = 0; j < ck; j++) {
                    int a = (cins[j] == -100) ? h1_arr : ((cins[j] == -101) ? h2_arr : n->arr[cins[j]]);
                    if (a > ma) ma = a;
                }
                int na = ma + (ck >= 2 ? 1 : 0);
                if (na > n->req[p]) { all_ok = 0; break; }
                if (na > n->arr[p]) burns = 1;
            }
            memcpy(new_p_ins[pi], cins, (size_t)ck * sizeof(int));
            new_p_k[pi] = ck; new_p_tt[pi] = ntt;
        }
        if (!all_ok) continue;

        int need_h1 = 0, need_h2 = 0;
        for (int pi = 0; pi < np; pi++)
            for (int j = 0; j < new_p_k[pi]; j++) {
                if (new_p_ins[pi][j] == -100) need_h1 = 1;
                if (new_p_ins[pi][j] == -101) need_h2 = 1;
            }
        if (need_h2) {
            for (int j = 0; j < h2_k; j++) if (h2_ins[j] == -100) need_h1 = 1;
        }
        int h1_id = -1, h2_id = -1;
        if (need_h1) {
            h1_id = cnet_new_node(n);
            n->has_lut[h1_id] = 1;
            n->k[h1_id] = h1_k;
            memcpy(&n->ins[h1_id * 6], h1_ins, (size_t)h1_k * sizeof(int));
            n->tt[h1_id] = h1_tt;
        } else st->c_36cd_cse_bonus++;
        if (need_h2) {
            for (int j = 0; j < h2_k; j++) if (h2_ins[j] == -100) h2_ins[j] = h1_id;
            h2_id = cnet_new_node(n);
            n->has_lut[h2_id] = 1;
            n->k[h2_id] = h2_k;
            memcpy(&n->ins[h2_id * 6], h2_ins, (size_t)h2_k * sizeof(int));
            n->tt[h2_id] = h2_tt;
        } else st->c_36cd_cse_bonus++;

        for (int i = 0; i < 3; i++) { mark_touched(touched, buf_cap, U3[i]); n->has_lut[U3[i]] = 0; }
        for (int ei = 0; ei < nexp_b; ei++) mark_touched(touched, buf_cap, exp_b[ei]);
        for (int pi = 0; pi < np; pi++) {
            int p = P[pi];
            mark_touched(touched, buf_cap, p);
            for (int j = 0; j < new_p_k[pi]; j++) {
                if (new_p_ins[pi][j] == -100) new_p_ins[pi][j] = h1_id;
                else if (new_p_ins[pi][j] == -101) new_p_ins[pi][j] = h2_id;
            }
            n->k[p] = new_p_k[pi];
            memcpy(&n->ins[p * 6], new_p_ins[pi], (size_t)new_p_k[pi] * sizeof(int));
            n->tt[p] = new_p_tt[pi];
        }
        st->c_36c_coupled++;
        if (burns) *need_rebuild = 1;
        return 1;
    }
    return 0;
}

static int run_rule_36cd_triples(CNet *n, const LutHash *lh, int en_36c, int en_36d,
                                 int depth_mode, uint8_t *touched, int buf_cap,
                                 int *need_rebuild, UnifiedStats *st) {
    int hits = 0;
    KeySet ks;
    kset_init(&ks, n->n_topo * 12 + 2048);

    for (int ti = 0; ti < n->n_topo; ti++) {
        int v = n->topo[ti];
        if (!n->has_lut[v] || n->k[v] < 2 || is_touched(touched, buf_cap, v)) continue;

        int kv = n->k[v], v_pins[6];
        memcpy(v_pins, &n->ins[v * 6], (size_t)kv * sizeof(int));
        for (int i = 0; i < kv && !is_touched(touched, buf_cap, v); i++) {
            int u1 = v_pins[i];
            if (!n->has_lut[u1] || n->is_po[u1] || n->k[u1] < 2 || is_touched(touched, buf_cap, u1)) continue;
            for (int j = i + 1; j < kv && !is_touched(touched, buf_cap, v) && !is_touched(touched, buf_cap, u1); j++) {
                int u2 = v_pins[j];
                if (!n->has_lut[u2] || n->is_po[u2] || n->k[u2] < 2 || is_touched(touched, buf_cap, u2)) continue;
                if (!n->is_po[v] && kset_insert(&ks, triple_key(u1, u2, v))) {
                    if (try_triple_collapse(n, lh, u1, u2, v, en_36c, en_36d, depth_mode,
                                            touched, buf_cap, need_rebuild, st)) {
                        hits++;
                        if (*need_rebuild) {
                            st->kset_rehashes += ks.rehashes;
                            if (ks.cap > st->kset_max_cap) st->kset_max_cap = ks.cap;
                            kset_free(&ks);
                            return hits;
                        }
                    }
                }
                for (int r = j + 1; r < kv && !is_touched(touched, buf_cap, v) &&
                                            !is_touched(touched, buf_cap, u1) &&
                                            !is_touched(touched, buf_cap, u2); r++) {
                    int u3 = v_pins[r];
                    if (!n->has_lut[u3] || n->is_po[u3] || n->k[u3] < 2 || is_touched(touched, buf_cap, u3)) continue;
                    if (kset_insert(&ks, triple_key(u1, u2, u3))) {
                        if (try_triple_collapse(n, lh, u1, u2, u3, en_36c, en_36d, depth_mode,
                                                touched, buf_cap, need_rebuild, st)) {
                            hits++;
                            if (*need_rebuild) {
                                st->kset_rehashes += ks.rehashes;
                                if (ks.cap > st->kset_max_cap) st->kset_max_cap = ks.cap;
                                kset_free(&ks);
                                return hits;
                            }
                        }
                    }
                }
            }
            if (!n->is_po[v] && !is_touched(touched, buf_cap, v) && !is_touched(touched, buf_cap, u1)) {
                int ku1 = n->k[u1], u1_pins[6];
                memcpy(u1_pins, &n->ins[u1 * 6], (size_t)ku1 * sizeof(int));
                for (int a = 0; a < ku1 && !is_touched(touched, buf_cap, v) && !is_touched(touched, buf_cap, u1); a++) {
                    int w = u1_pins[a];
                    if (!n->has_lut[w] || n->is_po[w] || n->k[w] < 2 || is_touched(touched, buf_cap, w)) continue;
                    if (kset_insert(&ks, triple_key(w, u1, v))) {
                        if (try_triple_collapse(n, lh, w, u1, v, en_36c, en_36d, depth_mode,
                                                touched, buf_cap, need_rebuild, st)) {
                            hits++;
                            if (*need_rebuild) {
                                st->kset_rehashes += ks.rehashes;
                                if (ks.cap > st->kset_max_cap) st->kset_max_cap = ks.cap;
                                kset_free(&ks);
                                return hits;
                            }
                        }
                    }
                }
            }
        }

        if (!n->is_po[v] && !is_touched(touched, buf_cap, v) && n->fo[v] >= 2 && n->fo[v] <= 6) {
            int fv = n->fo[v], fos[6];
            for (int i = 0; i < fv; i++) fos[i] = n->fo_list[n->fo_off[v] + i];
            for (int i = 0; i < fv && !is_touched(touched, buf_cap, v); i++) {
                int p1 = fos[i];
                if (!n->has_lut[p1] || n->is_po[p1] || n->k[p1] < 2 || is_touched(touched, buf_cap, p1)) continue;
                for (int j = i + 1; j < fv && !is_touched(touched, buf_cap, v) && !is_touched(touched, buf_cap, p1); j++) {
                    int p2 = fos[j];
                    if (!n->has_lut[p2] || n->is_po[p2] || n->k[p2] < 2 || is_touched(touched, buf_cap, p2)) continue;
                    if (kset_insert(&ks, triple_key(v, p1, p2))) {
                        if (try_triple_collapse(n, lh, v, p1, p2, en_36c, en_36d, depth_mode,
                                                touched, buf_cap, need_rebuild, st)) {
                            hits++;
                            if (*need_rebuild) {
                                st->kset_rehashes += ks.rehashes;
                                if (ks.cap > st->kset_max_cap) st->kset_max_cap = ks.cap;
                                kset_free(&ks);
                                return hits;
                            }
                        }
                    }
                }
            }
        }
    }
    st->kset_rehashes += ks.rehashes;
    if (ks.cap > st->kset_max_cap) st->kset_max_cap = ks.cap;
    kset_free(&ks);
    return hits;
}

/* ==================== Main Unified Fixed-Point Driver ==================== */
static void print_usage(FILE *f, const char *prog) {
    fprintf(f,
            "Usage: %s <in.blif> <out.blif> [options]\n"
            "   or: %s --in <in.blif> --out <out.blif> [options]\n"
            "Options:\n"
            "  --mode area|size|depth   Optimization mode (default: area)\n"
            "  --max-passes N           Max outer fixed-point passes (alias: --rounds N, default: 20)\n"
            "  --json-stats <path>      Write JSON telemetry report\n"
            "  --no-m35                 Disable Move 35 (D0/A/B/C/D)\n"
            "  --no-m36                 Disable Move 36 (A/B/C/D)\n"
            "  --no-pcfdc               Disable Zero-SAT 35B_P_EXACT\n"
            "  --no-36c                 Disable Move 36C\n"
            "  --no-36d                 Disable Move 36D\n"
            "  -h, --help               Show this help message\n",
            prog, prog);
}

int main(int argc, char **argv) {
    const char *in_p = NULL, *out_p = NULL;
    const char *json_p = NULL;
    int depth_mode = 0, max_passes = 20;
    int en_m35 = 1, en_36a = 1, en_pcfdc = 1, en_36b = 1, en_36c = 1, en_36d = 1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(stdout, argv[0]);
            return 0;
        } else if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) {
            in_p = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_p = argv[++i];
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            i++;
            if (strcmp(argv[i], "depth") == 0) depth_mode = 1;
            else if (strcmp(argv[i], "area") == 0 || strcmp(argv[i], "size") == 0) depth_mode = 0;
            else {
                fprintf(stderr, "ERROR: unknown --mode %s (expected area|size|depth)\n", argv[i]);
                return 1;
            }
        } else if ((strcmp(argv[i], "--max-passes") == 0 || strcmp(argv[i], "--rounds") == 0) && i + 1 < argc) {
            max_passes = atoi(argv[++i]);
            if (max_passes < 1) max_passes = 1;
        } else if (strcmp(argv[i], "--json-stats") == 0 && i + 1 < argc) {
            json_p = argv[++i];
        } else if (strcmp(argv[i], "--no-m35") == 0) {
            en_m35 = 0;
        } else if (strcmp(argv[i], "--no-m36") == 0) {
            en_36a = 0; en_36b = 0; en_36c = 0; en_36d = 0;
        } else if (strcmp(argv[i], "--no-pcfdc") == 0) {
            en_pcfdc = 0;
        } else if (strcmp(argv[i], "--no-36c") == 0) {
            en_36c = 0;
        } else if (strcmp(argv[i], "--no-36d") == 0) {
            en_36d = 0;
        } else if (argv[i][0] != '-' && !in_p) {
            in_p = argv[i];
        } else if (argv[i][0] != '-' && !out_p) {
            out_p = argv[i];
        } else {
            fprintf(stderr, "ERROR: unknown or incomplete argument: %s\n", argv[i]);
            print_usage(stderr, argv[0]);
            return 1;
        }
    }
    if (!in_p || !out_p) {
        print_usage(stderr, argv[0]);
        return 1;
    }

    double t0 = now_sec();
    CNet net;
    cnet_init(&net);
    if (cnet_read_blif(&net, in_p) != 0) {
        fprintf(stderr, "ERROR: failed to read %s\n", in_p);
        cnet_free(&net);
        return 1;
    }
    if (cnet_rebuild(&net) != 0) {
        fprintf(stderr, "ERROR: cyclic input netlist %s\n", in_p);
        cnet_free(&net);
        return 1;
    }

    int e0 = 0, l0 = cnet_stats(&net, &e0), lev0 = net.max_lev;
    UnifiedStats st;
    memset(&st, 0, sizeof(st));

    int cur_stamp = 0;
    int buf_cap = net.cap * 2 + 4096;
    uint8_t *touched = (uint8_t *)calloc((size_t)buf_cap, 1);
    int *stamp = (int *)calloc((size_t)buf_cap, sizeof(int));
    int *qbuf  = (int *)malloc((size_t)buf_cap * sizeof(int));

    #define ENSURE_BUFS() do { \
        if (net.cap + 2048 > buf_cap) { \
            buf_cap = net.cap * 2 + 4096; \
            touched = (uint8_t *)realloc(touched, (size_t)buf_cap); \
            stamp   = (int *)realloc(stamp, (size_t)buf_cap * sizeof(int)); \
            qbuf    = (int *)realloc(qbuf, (size_t)buf_cap * sizeof(int)); \
            memset(stamp, 0, (size_t)buf_cap * sizeof(int)); \
            cur_stamp = 0; \
        } \
        memset(touched, 0, (size_t)net.stab.count); \
    } while (0)

    #define DO_REBUILD() do { \
        if (cnet_rebuild(&net) != 0) { \
            fprintf(stderr, "FATAL: cycle detected after unified commit!\n"); \
            free(touched); free(stamp); free(qbuf); cnet_free(&net); \
            return 2; \
        } \
        int _tf = fold_internal_trivial(&net); \
        if (_tf > 0) { \
            st.c_trivial_fold += _tf; \
            if (cnet_rebuild(&net) != 0) { \
                fprintf(stderr, "FATAL: cycle detected after trivial fold!\n"); \
                free(touched); free(stamp); free(qbuf); cnet_free(&net); \
                return 2; \
            } \
        } \
    } while (0)

    for (int pass = 0; pass < max_passes; pass++) {
        int pass_hits = 0;
        st.passes_run = pass + 1;

        /* Phase 1: Move 35D0 (Direct & Cancel-Drop Absorption) */
        if (en_m35) {
            for (int sub = 0; sub < 32; sub++) {
                ENSURE_BUFS();
                int need_reb = 0;
                int h = run_rule_35d0(&net, depth_mode, touched, buf_cap, &need_reb, &st);
                pass_hits += h;
                if (h == 0) break;
                DO_REBUILD();
                if (!need_reb) break;
            }

            /* Phase 2: Move 35B (CFDC Dual-Hub 2->1 & Cofactor-Wire) */
            for (int sub = 0; sub < 32; sub++) {
                ENSURE_BUFS();
                LutHash lh = {NULL, 0};
                lhash_build(&lh, &net);
                int need_reb = 0;
                int h = run_rule_35b_cfdc(&net, &lh, depth_mode, touched, buf_cap, &need_reb, &st);
                lhash_free(&lh);
                pass_hits += h;
                if (h == 0) break;
                DO_REBUILD();
                if (!need_reb) break;
            }

            /* Phase 3: Move 35D (SSCC Shared-Side Chain Collapse) */
            for (int sub = 0; sub < 32; sub++) {
                ENSURE_BUFS();
                LutHash lh = {NULL, 0};
                lhash_build(&lh, &net);
                int need_reb = 0;
                int h = run_rule_35d_sscc(&net, &lh, depth_mode, touched, buf_cap, &need_reb, &st);
                lhash_free(&lh);
                pass_hits += h;
                if (h == 0) break;
                DO_REBUILD();
                if (!need_reb) break;
            }

            /* Phase 4: Move 35A (PASDC 1-Parent Absorption Catalyst) */
            for (int sub = 0; sub < 64; sub++) {
                ENSURE_BUFS();
                int need_reb = 0;
                int h = run_rule_35a_pasdc(&net, depth_mode, touched, buf_cap,
                                           stamp, &cur_stamp, qbuf, &need_reb, &st);
                pass_hits += h;
                if (h == 0) break;
                DO_REBUILD();
                if (!need_reb) break;
            }

            /* Phase 5: Move 35C (BSAPC Bijective Split-Absorb Pair) */
            for (int sub = 0; sub < 64; sub++) {
                ENSURE_BUFS();
                LutHash lh = {NULL, 0};
                lhash_build(&lh, &net);
                int need_reb = 0;
                int h = run_rule_35c_bsapc(&net, &lh, depth_mode, touched, buf_cap,
                                           stamp, &cur_stamp, qbuf, &need_reb, &st);
                lhash_free(&lh);
                pass_hits += h;
                if (h == 0) break;
                DO_REBUILD();
                if (!need_reb) break;
            }
        }

        /* Phase 6: Move 36A (XOR-CFDC) + Zero-SAT 35B_P_EXACT (1- & 2-Level Patched CFDC) */
        if (en_36a || en_pcfdc) {
            for (int sub = 0; sub < 32; sub++) {
                ENSURE_BUFS();
                LutHash lh = {NULL, 0};
                lhash_build(&lh, &net);
                int need_reb = 0;
                int h = run_rule_36a_and_pcfdc(&net, &lh, en_36a, en_pcfdc, depth_mode,
                                               touched, buf_cap, stamp, &cur_stamp, qbuf, &need_reb, &st);
                lhash_free(&lh);
                pass_hits += h;
                if (h == 0) break;
                DO_REBUILD();
                if (!need_reb) break;
            }
        }

        /* Phase 7: Move 36B (PASDC-2: 2-Hop Reconvergent TFO ODC + 2-Parent Coop Absorption) */
        if (en_36b) {
            for (int sub = 0; sub < 64; sub++) {
                ENSURE_BUFS();
                int need_reb = 0;
                int h = run_rule_36b_pasdc2(&net, depth_mode, touched, buf_cap,
                                            stamp, &cur_stamp, qbuf, &need_reb, &st);
                pass_hits += h;
                if (h == 0) break;
                DO_REBUILD();
                if (!need_reb) break;
            }
        }

        /* Phase 8: Move 36C (Coupled Sibling CFDC 3->2) & Move 36D (4-Color DSATUR+Kempe 3->2) */
        if (en_36c || en_36d) {
            for (int sub = 0; sub < 32; sub++) {
                ENSURE_BUFS();
                LutHash lh = {NULL, 0};
                lhash_build(&lh, &net);
                int need_reb = 0;
                int h = run_rule_36cd_triples(&net, &lh, en_36c, en_36d, depth_mode,
                                              touched, buf_cap, &need_reb, &st);
                lhash_free(&lh);
                pass_hits += h;
                if (h == 0) break;
                DO_REBUILD();
                if (!need_reb) break;
            }
        }

        if (pass_hits == 0) break;
    }

    if (cnet_write_blif(&net, out_p) != 0) {
        fprintf(stderr, "ERROR: failed to write %s\n", out_p);
        free(touched); free(stamp); free(qbuf); cnet_free(&net);
        return 1;
    }
    int e1 = 0, l1 = cnet_stats(&net, &e1), lev1 = net.max_lev;
    double ms = (now_sec() - t0) * 1000.0;

    int tot_35a = st.c_35a_pasdc + st.c_35a_pasdc_sdc;
    int tot_35b = st.c_35b1_cfdc + st.c_35b2_cofactor;
    int tot_35d0 = st.c_35d0_direct + st.c_35d0_cancel;
    int tot_36a = st.c_36a_wire_shear + st.c_36a_anf_lin + st.c_36a_ext_shear + st.c_36a_tfi_sdc;
    int tot_35bp = st.c_35bp_exact_in_s + st.c_35bp_exact_lvl1 + st.c_35bp_exact_lvl2;
    int tot_36b = st.c_36b_odc_abs + st.c_36b_odc_pasdc2 + st.c_36b_coop2;
    int tot_36c = st.c_36c_coupled + st.c_36c_tri_2col;

    printf("[MOVE35-36] mode=%s | %d/%dL(%de) -> %d/%dL(%de) | dLUT=%+d dLev=%+d dEdge=%+d | "
           "35D0=%d 35A=%d 35B=%d(cof=%d) 35C=%d 35D=%d | "
           "36A=%d(w=%d,anf=%d,ext=%d,sdc=%d) 35BP_EXACT=%d(s=%d,l1=%d,l2=%d) "
           "36B=%d(abs=%d,p2=%d,coop=%d) 36C=%d 36D=%d | kset_rehash=%d | %.2fms\n",
           depth_mode ? "depth" : "area",
           l0, lev0, e0, l1, lev1, e1,
           l1 - l0, lev1 - lev0, e1 - e0,
           tot_35d0, tot_35a, tot_35b, st.c_35b2_cofactor, st.c_35c_bsapc, st.c_35d_sscc,
           tot_36a, st.c_36a_wire_shear, st.c_36a_anf_lin, st.c_36a_ext_shear, st.c_36a_tfi_sdc,
           tot_35bp, st.c_35bp_exact_in_s, st.c_35bp_exact_lvl1, st.c_35bp_exact_lvl2,
           tot_36b, st.c_36b_odc_abs, st.c_36b_odc_pasdc2, st.c_36b_coop2,
           tot_36c, st.c_36d_dsatur4,
           st.kset_rehashes, ms);

    if (json_p) {
        FILE *jf = fopen(json_p, "w");
        if (jf) {
            fprintf(jf,
                    "{\n"
                    "  \"mode\": \"%s\",\n"
                    "  \"in_lut\": %d, \"in_edge\": %d, \"in_lev\": %d,\n"
                    "  \"out_lut\": %d, \"out_edge\": %d, \"out_lev\": %d,\n"
                    "  \"d_lut\": %d, \"d_edge\": %d, \"d_lev\": %d,\n"
                    "  \"wall_ms\": %.2f, \"passes\": %d,\n"
                    "  \"kset_rehashes\": %d, \"kset_max_cap\": %d,\n"
                    "  \"rules\": {\n"
                    "    \"35D0_direct\": %d, \"35D0_cancel\": %d,\n"
                    "    \"35A_pasdc\": %d, \"35A_pasdc_sdc\": %d,\n"
                    "    \"35B1_cfdc\": %d, \"35B2_cofactor\": %d, \"35B_cse\": %d,\n"
                    "    \"35C_bsapc\": %d, \"35D_sscc\": %d, \"35D_cse\": %d,\n"
                    "    \"36A_wire\": %d, \"36A_anf\": %d, \"36A_ext\": %d, \"36A_tfi_sdc\": %d, \"36A_cse\": %d,\n"
                    "    \"35B_P_EXACT_in_s\": %d, \"35B_P_EXACT_lvl1\": %d, \"35B_P_EXACT_lvl2\": %d, \"35B_P_EXACT_cse\": %d,\n"
                    "    \"36B_coop2\": %d, \"36B_odc_abs\": %d, \"36B_odc_pasdc2\": %d,\n"
                    "    \"36C_coupled\": %d, \"36C_tri2\": %d, \"36D_dsatur4\": %d, \"36CD_cse\": %d\n"
                    "  }\n"
                    "}\n",
                    depth_mode ? "depth" : "area",
                    l0, e0, lev0, l1, e1, lev1,
                    l1 - l0, e1 - e0, lev1 - lev0,
                    ms, st.passes_run,
                    st.kset_rehashes, st.kset_max_cap,
                    st.c_35d0_direct, st.c_35d0_cancel,
                    st.c_35a_pasdc, st.c_35a_pasdc_sdc,
                    st.c_35b1_cfdc, st.c_35b2_cofactor, st.c_35b_cse_bonus,
                    st.c_35c_bsapc, st.c_35d_sscc, st.c_35d_cse_bonus,
                    st.c_36a_wire_shear, st.c_36a_anf_lin, st.c_36a_ext_shear, st.c_36a_tfi_sdc, st.c_36a_cse_bonus,
                    st.c_35bp_exact_in_s, st.c_35bp_exact_lvl1, st.c_35bp_exact_lvl2, st.c_35bp_cse_bonus,
                    st.c_36b_coop2, st.c_36b_odc_abs, st.c_36b_odc_pasdc2,
                    st.c_36c_coupled, st.c_36c_tri_2col, st.c_36d_dsatur4, st.c_36cd_cse_bonus);
            fclose(jf);
        }
    }

    free(touched); free(stamp); free(qbuf);
    cnet_free(&net);
    return 0;
}
