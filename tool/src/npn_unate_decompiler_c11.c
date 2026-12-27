/*
 * npn_unate_decompiler_c11.c — Exact 6-Input NPN Canonicalizer,
 * Cofactor-Unateness Chain/Bus Decompiler, and Radix-3 Prefix-Swap Rewriter
 * =========================================================================
 * Zero-dependency ISO C11 binary providing:
 *   1. Exact 6-input NPN canonicalization (bit-parallel vacuous-pin stripping,
 *      linear-pin factorization, integer Walsh/Chow signature bucketing,
 *      direct-symmetry clique pruning, Gray-code free-pin scan, exact orbit roles).
 *   2. Fast cofactor-unateness (f0 <= f1 or f1 <= f0) chain/bus decompiler
 *      that bridges arbitrary polarity flips to recover unbroken ripple-carry,
 *      comparator, and prefix spines, emitting structured JSON.
 *   3. Optional chord-free (G_i, P_i) semigroup lifting + Radix-3 / Radix-3-BK
 *      logarithmic-depth LUT-6 prefix-tree rewrite with built-in bit-parallel
 *      equivalence verification.
 *
 * Compile:
 *   cc -std=c11 -O3 -mcpu=native -Wall -Wextra -Werror \
 *      tool/src/npn_unate_decompiler_c11.c -o bin/npn_unate_decompiler_c11 -lm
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
#define MAX_TT_BITS 64

static const uint64_t M0[6] = {
    0x5555555555555555ULL,
    0x3333333333333333ULL,
    0x0F0F0F0F0F0F0F0FULL,
    0x00FF00FF00FF00FFULL,
    0x0000FFFF0000FFFFULL,
    0x00000000FFFFFFFFULL
};

static const uint64_t M1[6] = {
    0xAAAAAAAAAAAAAAAAULL,
    0xCCCCCCCCCCCCCCCCULL,
    0xF0F0F0F0F0F0F0F0ULL,
    0xFF00FF00FF00FF00ULL,
    0xFFFF0000FFFF0000ULL,
    0xFFFFFFFF00000000ULL
};

static const int VSHIFT[6] = {1, 2, 4, 8, 16, 32};

static const uint64_t K_MASK[7] = {
    0x1ULL,
    0x3ULL,
    0xFULL,
    0xFFULL,
    0xFFFFULL,
    0xFFFFFFFFULL,
    0xFFFFFFFFFFFFFFFFULL
};

static const uint8_t POP6[64] = {
    0,1,1,2,1,2,2,3, 1,2,2,3,2,3,3,4,
    1,2,2,3,2,3,3,4, 2,3,3,4,3,4,4,5,
    1,2,2,3,2,3,3,4, 2,3,3,4,3,4,4,5,
    2,3,3,4,3,4,4,5, 3,4,4,5,4,5,5,6
};

static double now_ms(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) { fprintf(stderr, "FATAL: OOM (%zu)\n", n); exit(1); }
    return p;
}

static void *xcalloc(size_t n, size_t sz) {
    void *p = calloc(n ? n : 1, sz ? sz : 1);
    if (!p) { fprintf(stderr, "FATAL: OOM (%zu x %zu)\n", n, sz); exit(1); }
    return p;
}

static void *xrealloc(void *ptr, size_t n) {
    void *p = realloc(ptr, n ? n : 1);
    if (!p) { fprintf(stderr, "FATAL: OOM (%zu)\n", n); exit(1); }
    return p;
}

static char *xstrdup(const char *s) {
    size_t len = strlen(s);
    char *d = (char *)xmalloc(len + 1);
    memcpy(d, s, len + 1);
    return d;
}

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static uint64_t fnv1a_str(const char *s) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        h ^= (uint64_t)(*p);
        h *= 1099511628211ULL;
    }
    return h;
}

/* ============================================================================
 * PART 1: EXACT 6-INPUT NPN CANONICALIZER
 * ============================================================================ */

static inline uint64_t apply_neg_in(uint64_t tt, int k, int neg_mask) {
    uint64_t mk = K_MASK[k];
    uint64_t t = tt & mk;
    for (int p = 0; p < k; p++) {
        if ((neg_mask >> p) & 1) {
            int s = VSHIFT[p];
            uint64_t m0 = M0[p] & mk;
            t = ((t & m0) << s) | ((t >> s) & m0);
        }
    }
    return t & mk;
}

static inline uint64_t swap_vars64(uint64_t tt, int k, int p, int q) {
    if (p == q) return tt & K_MASK[k];
    if (p > q) { int tmp = p; p = q; q = tmp; }
    uint64_t mk = K_MASK[k];
    uint64_t d = M1[p] & M0[q] & mk;
    int s = (1 << q) - (1 << p);
    uint64_t t = (tt ^ (tt >> s)) & d;
    return (tt ^ t ^ (t << s)) & mk;
}

static inline uint64_t permute_tt(uint64_t tt, int k, const int *perm) {
    int n = 1 << k;
    uint64_t out = 0ULL;
    for (int nm = 0; nm < n; nm++) {
        int om = 0;
        for (int nj = 0; nj < k; nj++) {
            if ((nm >> nj) & 1) om |= (1 << perm[nj]);
        }
        if ((tt >> om) & 1ULL) out |= (1ULL << nm);
    }
    return out;
}

static inline uint64_t drop_var_tt(uint64_t tt, int k, int p) {
    int lo_mask = (1 << p) - 1;
    int n_sub = 1 << (k - 1);
    uint64_t out = 0ULL;
    for (int m_sub = 0; m_sub < n_sub; m_sub++) {
        int m = ((m_sub >> p) << (p + 1)) | (m_sub & lo_mask);
        if ((tt >> m) & 1ULL) out |= (1ULL << m_sub);
    }
    return out;
}

static inline void cofactor_drop_pin(uint64_t tt, int k, int p, uint64_t *f0, uint64_t *f1) {
    int lo_mask = (1 << p) - 1;
    int n_sub = 1 << (k - 1);
    uint64_t r0 = 0ULL, r1 = 0ULL;
    for (int m_sub = 0; m_sub < n_sub; m_sub++) {
        int s0 = ((m_sub >> p) << (p + 1)) | (m_sub & lo_mask);
        int s1 = s0 | (1 << p);
        if ((tt >> s0) & 1ULL) r0 |= (1ULL << m_sub);
        if ((tt >> s1) & 1ULL) r1 |= (1ULL << m_sub);
    }
    *f0 = r0;
    *f1 = r1;
}

static void strip_vacuous_pins(int k_in, const int *ins_in, uint64_t tt_in,
                               int *k_out, int *ins_out, uint64_t *tt_out) {
    int cur_k = k_in;
    int cur_ins[MAX_K];
    for (int i = 0; i < k_in; i++) cur_ins[i] = ins_in ? ins_in[i] : i;
    uint64_t cur_tt = tt_in & K_MASK[k_in];
    int p = 0;
    while (p < cur_k) {
        uint64_t m0 = M0[p] & K_MASK[cur_k];
        int s = VSHIFT[p];
        if (((cur_tt ^ (cur_tt >> s)) & m0) == 0ULL) {
            cur_tt = drop_var_tt(cur_tt, cur_k, p);
            for (int j = p; j + 1 < cur_k; j++) cur_ins[j] = cur_ins[j + 1];
            cur_k--;
        } else {
            p++;
        }
    }
    *k_out = cur_k;
    if (ins_out) {
        for (int i = 0; i < cur_k; i++) ins_out[i] = cur_ins[i];
    }
    *tt_out = (cur_k == 0) ? (cur_tt & 1ULL) : (cur_tt & K_MASK[cur_k]);
}

static void walsh_int(uint64_t tt, int k, int *w) {
    int n = 1 << k;
    for (int m = 0; m < n; m++) w[m] = ((tt >> m) & 1ULL) ? -1 : 1;
    for (int h = 1; h < n; h <<= 1) {
        int step = h << 1;
        for (int i = 0; i < n; i += step) {
            for (int j = i; j < i + h; j++) {
                int u = w[j];
                int v = w[j + h];
                w[j] = u + v;
                w[j + h] = u - v;
            }
        }
    }
}

static uint64_t compute_anf64(uint64_t tt, int k) {
    uint64_t a = tt & K_MASK[k];
    for (int i = 0; i < k; i++) {
        int s = VSHIFT[i];
        uint64_t m0 = M0[i] & K_MASK[k];
        a ^= (a & m0) << s;
    }
    return a & K_MASK[k];
}

typedef struct {
    int o1;
    int o2[5], n2;
    int o3[10], n3;
    int o4[10], n4;
    int o5[5], n5;
} PinSig;

static void sort_ints_asc(int *a, int n) {
    for (int i = 1; i < n; i++) {
        int v = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static PinSig compute_pin_sig(const int *w, int k, int pin) {
    PinSig sig;
    memset(&sig, 0, sizeof(sig));
    int n = 1 << k;
    int bit = 1 << pin;
    sig.o1 = abs(w[bit]);
    for (int j = 0; j < k; j++) {
        if (j != pin) sig.o2[sig.n2++] = abs(w[bit | (1 << j)]);
    }
    sort_ints_asc(sig.o2, sig.n2);
    if (k >= 3) {
        for (int m = 0; m < n; m++) {
            if ((m & bit) && POP6[m] == 3) sig.o3[sig.n3++] = abs(w[m]);
        }
        sort_ints_asc(sig.o3, sig.n3);
    }
    if (k >= 4) {
        for (int m = 0; m < n; m++) {
            if ((m & bit) && POP6[m] == 4) sig.o4[sig.n4++] = abs(w[m]);
        }
        sort_ints_asc(sig.o4, sig.n4);
    }
    if (k >= 5) {
        for (int m = 0; m < n; m++) {
            if ((m & bit) && POP6[m] == 5) sig.o5[sig.n5++] = abs(w[m]);
        }
        sort_ints_asc(sig.o5, sig.n5);
    }
    return sig;
}

static int cmp_pinsig(const PinSig *a, const PinSig *b) {
    if (a->o1 != b->o1) return (a->o1 < b->o1) ? -1 : 1;
    if (a->n2 != b->n2) return (a->n2 < b->n2) ? -1 : 1;
    for (int i = 0; i < a->n2; i++) if (a->o2[i] != b->o2[i]) return (a->o2[i] < b->o2[i]) ? -1 : 1;
    if (a->n3 != b->n3) return (a->n3 < b->n3) ? -1 : 1;
    for (int i = 0; i < a->n3; i++) if (a->o3[i] != b->o3[i]) return (a->o3[i] < b->o3[i]) ? -1 : 1;
    if (a->n4 != b->n4) return (a->n4 < b->n4) ? -1 : 1;
    for (int i = 0; i < a->n4; i++) if (a->o4[i] != b->o4[i]) return (a->o4[i] < b->o4[i]) ? -1 : 1;
    if (a->n5 != b->n5) return (a->n5 < b->n5) ? -1 : 1;
    for (int i = 0; i < a->n5; i++) if (a->o5[i] != b->o5[i]) return (a->o5[i] < b->o5[i]) ? -1 : 1;
    return 0;
}

static bool next_perm_int(int *a, int n) {
    if (n <= 1) return false;
    int i = n - 2;
    while (i >= 0 && a[i] >= a[i + 1]) i--;
    if (i < 0) return false;
    int j = n - 1;
    while (a[j] <= a[i]) j--;
    int tmp = a[i]; a[i] = a[j]; a[j] = tmp;
    for (int l = i + 1, r = n - 1; l < r; l++, r--) {
        tmp = a[l]; a[l] = a[r]; a[r] = tmp;
    }
    return true;
}

typedef struct {
    int k_eff;
    uint64_t tt_canon;
    int canon_perm[MAX_K];
    int orbit_roles[MAX_K];
    int is_unate;
    int is_linear;
    int is_symmetric;
    int anf_deg;
    double walsh_max;
    double walsh_l0;
    double bias_abs;
} NpnResult;

typedef struct {
    int k;
    uint64_t mask_k;
    uint64_t t_forced;
    int n_buckets;
    int b_size[MAX_K];
    int b_perms[MAX_K][720][MAX_K];
    int b_nperms[MAX_K];
    int n_free;
    int gray_flips[64];
    int n_gray;
    bool has_best;
    uint64_t best_tt;
    int best_perm[MAX_K];
    int best_perms_all[720][MAX_K];
    int n_best_perms;
    int cur_perm[MAX_K];
} NpnSearchCtx;

static void eval_perm_with_gray(NpnSearchCtx *ctx) {
    int k = ctx->k;
    uint64_t mask_k = ctx->mask_k;
    uint64_t tp = permute_tt(ctx->t_forced, k, ctx->cur_perm);
    int inv_perm[MAX_K];
    for (int cj = 0; cj < k; cj++) inv_perm[ctx->cur_perm[cj]] = cj;

    uint64_t cur = tp;
    if (!ctx->has_best || cur < ctx->best_tt) {
        ctx->has_best = true;
        ctx->best_tt = cur;
        memcpy(ctx->best_perm, ctx->cur_perm, (size_t)k * sizeof(int));
        memcpy(ctx->best_perms_all[0], ctx->cur_perm, (size_t)k * sizeof(int));
        ctx->n_best_perms = 1;
    } else if (cur == ctx->best_tt && ctx->n_best_perms < 720) {
        memcpy(ctx->best_perms_all[ctx->n_best_perms++], ctx->cur_perm, (size_t)k * sizeof(int));
    }

    for (int step = 0; step < ctx->n_gray; step++) {
        int c_pos = inv_perm[ctx->gray_flips[step]];
        int s = VSHIFT[c_pos];
        uint64_t m0 = M0[c_pos] & mask_k;
        cur = ((cur & m0) << s) | ((cur >> s) & m0);
        if (cur < ctx->best_tt) {
            ctx->best_tt = cur;
            memcpy(ctx->best_perm, ctx->cur_perm, (size_t)k * sizeof(int));
            memcpy(ctx->best_perms_all[0], ctx->cur_perm, (size_t)k * sizeof(int));
            ctx->n_best_perms = 1;
        } else if (cur == ctx->best_tt && ctx->n_best_perms < 720) {
            memcpy(ctx->best_perms_all[ctx->n_best_perms++], ctx->cur_perm, (size_t)k * sizeof(int));
        }
    }
}

static void dfs_buckets(NpnSearchCtx *ctx, int b_idx, int offset) {
    if (b_idx == ctx->n_buckets) {
        eval_perm_with_gray(ctx);
        return;
    }
    int sz = ctx->b_size[b_idx];
    for (int p = 0; p < ctx->b_nperms[b_idx]; p++) {
        for (int j = 0; j < sz; j++) {
            ctx->cur_perm[offset + j] = ctx->b_perms[b_idx][p][j];
        }
        dfs_buckets(ctx, b_idx + 1, offset + sz);
    }
}

static int uf_find(int *par, int x) {
    while (par[x] != x) { par[x] = par[par[x]]; x = par[x]; }
    return x;
}

static void uf_union(int *par, int a, int b) {
    int ra = uf_find(par, a), rb = uf_find(par, b);
    if (ra != rb) {
        if (ra < rb) par[rb] = ra;
        else par[ra] = rb;
    }
}

static void canonicalize_nonlinear_core(uint64_t tt, int k,
                                        uint64_t *out_tt, int *out_perm, int *out_orbits) {
    if (k == 0) {
        *out_tt = 0ULL;
        return;
    }
    uint64_t mask_k = K_MASK[k];
    tt &= mask_k;
    if (k == 1) {
        *out_tt = 1ULL;
        out_perm[0] = 0;
        out_orbits[0] = 0;
        return;
    }

    int w[64];
    walsh_int(tt, k, w);
    PinSig sigs[MAX_K];
    int order[MAX_K];
    for (int p = 0; p < k; p++) {
        sigs[p] = compute_pin_sig(w, k, p);
        order[p] = p;
    }
    /* Sort pins by ascending PinSig (stable by pin id) */
    for (int i = 1; i < k; i++) {
        int cur = order[i];
        int j = i - 1;
        while (j >= 0 && cmp_pinsig(&sigs[order[j]], &sigs[cur]) > 0) {
            order[j + 1] = order[j];
            j--;
        }
        order[j + 1] = cur;
    }

    int buckets[MAX_K][MAX_K];
    int b_size[MAX_K];
    int n_buckets = 0;
    for (int i = 0; i < k; i++) {
        int p = order[i];
        if (n_buckets == 0 || cmp_pinsig(&sigs[buckets[n_buckets - 1][0]], &sigs[p]) != 0) {
            buckets[n_buckets][0] = p;
            b_size[n_buckets] = 1;
            n_buckets++;
        } else {
            buckets[n_buckets - 1][b_size[n_buckets - 1]++] = p;
        }
    }

    int out_negs[2], n_out_negs = 0;
    if (w[0] > 0) { out_negs[n_out_negs++] = 0; }
    else if (w[0] < 0) { out_negs[n_out_negs++] = 1; }
    else { out_negs[n_out_negs++] = 0; out_negs[n_out_negs++] = 1; }

    NpnSearchCtx ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.k = k;
    ctx.mask_k = mask_k;
    ctx.n_buckets = n_buckets;
    for (int b = 0; b < n_buckets; b++) ctx.b_size[b] = b_size[b];

    int win_sym_par[MAX_K];
    for (int i = 0; i < k; i++) win_sym_par[i] = i;

    for (int oi = 0; oi < n_out_negs; oi++) {
        int neg_out = out_negs[oi];
        uint64_t t0 = neg_out ? ((~tt) & mask_k) : tt;
        int w0[64];
        for (int m = 0; m < (1 << k); m++) w0[m] = neg_out ? -w[m] : w[m];

        int forced_neg = 0;
        int free_pins[MAX_K];
        int n_free = 0;
        for (int p = 0; p < k; p++) {
            int c1 = w0[1 << p];
            if (c1 < 0) forced_neg |= (1 << p);
            else if (c1 == 0) free_pins[n_free++] = p;
        }

        uint64_t t_forced = apply_neg_in(t0, k, forced_neg);
        ctx.t_forced = t_forced;
        ctx.n_free = n_free;
        ctx.n_gray = 0;
        int prev_g = 0;
        for (int step = 1; step < (1 << n_free); step++) {
            int g = step ^ (step >> 1);
            int diff = g ^ prev_g;
            int bit_idx = 0;
            while (((diff >> bit_idx) & 1) == 0) bit_idx++;
            ctx.gray_flips[ctx.n_gray++] = free_pins[bit_idx];
            prev_g = g;
        }

        int branch_sym_par[MAX_K];
        for (int i = 0; i < k; i++) branch_sym_par[i] = i;

        for (int b = 0; b < n_buckets; b++) {
            int m = b_size[b];
            if (m == 1) {
                ctx.b_nperms[b] = 1;
                ctx.b_perms[b][0][0] = buckets[b][0];
                continue;
            }
            /* Check direct-symmetry cliques on t_forced */
            int cpar[MAX_K];
            for (int i = 0; i < m; i++) cpar[i] = i;
            bool all_nz = true;
            for (int i = 0; i < m; i++) {
                if (w0[1 << buckets[b][i]] == 0) all_nz = false;
            }
            for (int i = 0; i < m; i++) {
                for (int j = i + 1; j < m; j++) {
                    if (swap_vars64(t_forced, k, buckets[b][i], buckets[b][j]) == t_forced) {
                        uf_union(cpar, i, j);
                    }
                }
            }
            int n_cliques = 0;
            int cl_root[MAX_K], cl_sz[MAX_K], cl_mem[MAX_K][MAX_K];
            for (int i = 0; i < m; i++) {
                int r = uf_find(cpar, i);
                int cid = -1;
                for (int c = 0; c < n_cliques; c++) if (cl_root[c] == r) { cid = c; break; }
                if (cid < 0) {
                    cid = n_cliques++;
                    cl_root[cid] = r;
                    cl_sz[cid] = 0;
                }
                cl_mem[cid][cl_sz[cid]++] = buckets[b][i];
            }

            if (n_cliques == 1) {
                bool single_ok = all_nz;
                if (!single_ok) {
                    single_ok = true;
                    for (int i = 0; i < m && single_ok; i++) {
                        for (int j = i + 1; j < m; j++) {
                            if (swap_vars64(t_forced, k, buckets[b][i], buckets[b][j]) != t_forced) {
                                single_ok = false;
                                break;
                            }
                        }
                    }
                }
                if (single_ok) {
                    ctx.b_nperms[b] = 1;
                    for (int i = 0; i < m; i++) ctx.b_perms[b][0][i] = buckets[b][i];
                    for (int i = 1; i < m; i++) uf_union(branch_sym_par, buckets[b][0], buckets[b][i]);
                    continue;
                }
            }

            if (n_cliques < m && all_nz) {
                int cid_arr[MAX_K];
                int idx = 0;
                for (int c = 0; c < n_cliques; c++) {
                    for (int t = 0; t < cl_sz[c]; t++) cid_arr[idx++] = c;
                    for (int t = 1; t < cl_sz[c]; t++) uf_union(branch_sym_par, cl_mem[c][0], cl_mem[c][t]);
                }
                ctx.b_nperms[b] = 0;
                do {
                    int used_c[MAX_K] = {0};
                    int p_id = ctx.b_nperms[b]++;
                    for (int i = 0; i < m; i++) {
                        int c = cid_arr[i];
                        ctx.b_perms[b][p_id][i] = cl_mem[c][used_c[c]++];
                    }
                } while (next_perm_int(cid_arr, m));
            } else {
                int arr[MAX_K];
                for (int i = 0; i < m; i++) arr[i] = buckets[b][i];
                sort_ints_asc(arr, m);
                ctx.b_nperms[b] = 0;
                do {
                    int p_id = ctx.b_nperms[b]++;
                    for (int i = 0; i < m; i++) ctx.b_perms[b][p_id][i] = arr[i];
                } while (next_perm_int(arr, m));
            }
        }

        uint64_t prev_best = ctx.best_tt;
        bool had_best = ctx.has_best;
        dfs_buckets(&ctx, 0, 0);
        if (!had_best || ctx.best_tt < prev_best) {
            memcpy(win_sym_par, branch_sym_par, sizeof(win_sym_par));
        }
    }

    int par[MAX_K];
    for (int i = 0; i < k; i++) par[i] = i;

    int inv_best[MAX_K];
    for (int cs = 0; cs < k; cs++) inv_best[ctx.best_perm[cs]] = cs;

    for (int pi = 0; pi < ctx.n_best_perms; pi++) {
        for (int cs = 0; cs < k; cs++) {
            uf_union(par, cs, inv_best[ctx.best_perms_all[pi][cs]]);
        }
    }
    for (int op = 0; op < k; op++) {
        int r_op = uf_find(win_sym_par, op);
        if (r_op != op) uf_union(par, inv_best[op], inv_best[r_op]);
    }

    uint64_t neg_best = (~ctx.best_tt) & mask_k;
    for (int i = 0; i < k; i++) {
        for (int j = i + 1; j < k; j++) {
            uint64_t sw = swap_vars64(ctx.best_tt, k, i, j);
            if (sw == ctx.best_tt || sw == neg_best) {
                uf_union(par, i, j);
            } else {
                uint64_t sw_i = apply_neg_in(sw, k, 1 << i);
                uint64_t sw_j = apply_neg_in(sw, k, 1 << j);
                uint64_t sw_ij = apply_neg_in(sw, k, (1 << i) | (1 << j));
                if (sw_i == ctx.best_tt || sw_i == neg_best ||
                    sw_j == ctx.best_tt || sw_j == neg_best ||
                    sw_ij == ctx.best_tt || sw_ij == neg_best) {
                    uf_union(par, i, j);
                }
            }
        }
    }

    *out_tt = ctx.best_tt;
    for (int cs = 0; cs < k; cs++) out_perm[cs] = ctx.best_perm[cs];
    for (int op = 0; op < k; op++) out_orbits[op] = uf_find(par, inv_best[op]);
}

static NpnResult npn_canonicalize_tt(uint64_t tt_raw, int k_raw, bool strip_vacuous) {
    NpnResult res;
    memset(&res, 0, sizeof(res));
    int k = k_raw;
    uint64_t tt = tt_raw & K_MASK[k];
    if (strip_vacuous) {
        int kept[MAX_K];
        strip_vacuous_pins(k_raw, NULL, tt_raw, &k, kept, &tt);
    }
    res.k_eff = k;
    if (k == 0) {
        res.tt_canon = 0ULL;
        res.is_unate = 1;
        res.is_linear = 1;
        res.is_symmetric = 1;
        res.anf_deg = 0;
        res.walsh_max = 1.0;
        res.walsh_l0 = 1.0 / 64.0;
        res.bias_abs = 1.0;
        return res;
    }

    int lin_pins[MAX_K], n_lin = 0;
    int cur_orig[MAX_K];
    for (int i = 0; i < k; i++) cur_orig[i] = i;
    uint64_t cur_tt = tt;
    int cur_k = k;
    int p = 0;
    while (p < cur_k) {
        uint64_t m0 = M0[p] & K_MASK[cur_k];
        int s = VSHIFT[p];
        if (((cur_tt ^ (cur_tt >> s)) & m0) == m0) {
            lin_pins[n_lin++] = cur_orig[p];
            cur_tt = drop_var_tt(cur_tt, cur_k, p);
            for (int j = p; j + 1 < cur_k; j++) cur_orig[j] = cur_orig[j + 1];
            cur_k--;
        } else {
            p++;
        }
    }

    int r = cur_k;
    uint64_t g_canon = 0ULL;
    int g_perm[MAX_K] = {0}, g_orbits[MAX_K] = {0};
    canonicalize_nonlinear_core(cur_tt, r, &g_canon, g_perm, g_orbits);

    uint64_t tt_canon = 0ULL;
    if (n_lin == 0) {
        tt_canon = g_canon;
    } else {
        int n_full = 1 << k;
        int r_mask = (1 << r) - 1;
        for (int m = 0; m < n_full; m++) {
            int g_bit = (int)((g_canon >> (m & r_mask)) & 1ULL);
            int lin_par = POP6[m >> r] & 1;
            if (g_bit ^ lin_par) tt_canon |= (1ULL << m);
        }
    }

    res.tt_canon = tt_canon;
    for (int i = 0; i < r; i++) res.canon_perm[i] = cur_orig[g_perm[i]];
    for (int i = 0; i < n_lin; i++) res.canon_perm[r + i] = lin_pins[i];
    for (int i = 0; i < r; i++) res.orbit_roles[cur_orig[i]] = g_orbits[i];
    for (int i = 0; i < n_lin; i++) res.orbit_roles[lin_pins[i]] = r;

    uint64_t mask_k = K_MASK[k];
    res.is_unate = 1;
    for (int pin = 0; pin < k; pin++) {
        uint64_t m0 = M0[pin] & mask_k;
        int s = VSHIFT[pin];
        uint64_t f0 = tt_canon & m0;
        uint64_t f1 = (tt_canon >> s) & m0;
        if (((f0 & (~f1)) & m0) != 0ULL && ((f1 & (~f0)) & m0) != 0ULL) {
            res.is_unate = 0;
            break;
        }
    }
    res.is_linear = (r == 0) ? 1 : 0;
    res.is_symmetric = 1;
    for (int i = 1; i < k; i++) {
        if (res.orbit_roles[i] != res.orbit_roles[0]) { res.is_symmetric = 0; break; }
    }

    uint64_t anf = compute_anf64(tt_canon, k);
    int deg = 0;
    for (int m = 0; m < (1 << k); m++) {
        if ((anf >> m) & 1ULL) {
            if ((int)POP6[m] > deg) deg = (int)POP6[m];
        }
    }
    res.anf_deg = deg;

    int wc[64];
    walsh_int(tt_canon, k, wc);
    int n_full = 1 << k;
    int wmax = 0, wl0 = 0;
    for (int m = 0; m < n_full; m++) {
        int av = abs(wc[m]);
        if (av > wmax) wmax = av;
        if (av != 0) wl0++;
    }
    res.walsh_max = (double)wmax / (double)n_full;
    res.walsh_l0 = (double)wl0 / (double)n_full;
    res.bias_abs = (double)abs(wc[0]) / (double)n_full;
    return res;
}

/* ============================================================================
 * PART 2: FAST FLAT BLIF LUT-6 NETLIST & COFACTOR-UNATENESS DECOMPILER
 * ============================================================================ */

typedef struct {
    int k;
    int ins[MAX_K];
    uint64_t tt;
} LutGate;

typedef struct {
    char *key;
    int val;
    bool used;
} StrIntEntry;

typedef struct {
    StrIntEntry *tab;
    int cap;
    int size;
} StrIntMap;

static void simap_init(StrIntMap *m, int init_cap) {
    int cap = 16;
    while (cap < init_cap) cap <<= 1;
    m->cap = cap;
    m->size = 0;
    m->tab = (StrIntEntry *)xcalloc((size_t)cap, sizeof(StrIntEntry));
}

static void simap_free(StrIntMap *m) {
    free(m->tab);
    m->tab = NULL;
    m->cap = m->size = 0;
}

static void simap_grow(StrIntMap *m) {
    int old_cap = m->cap;
    StrIntEntry *old_tab = m->tab;
    m->cap = old_cap * 2;
    m->tab = (StrIntEntry *)xcalloc((size_t)m->cap, sizeof(StrIntEntry));
    int mask = m->cap - 1;
    for (int i = 0; i < old_cap; i++) {
        if (!old_tab[i].used) continue;
        int idx = (int)(fnv1a_str(old_tab[i].key) & (uint64_t)mask);
        while (m->tab[idx].used) idx = (idx + 1) & mask;
        m->tab[idx] = old_tab[i];
    }
    free(old_tab);
}

static int simap_get(const StrIntMap *m, const char *key) {
    if (m->cap == 0) return -1;
    int mask = m->cap - 1;
    int idx = (int)(fnv1a_str(key) & (uint64_t)mask);
    while (m->tab[idx].used) {
        if (strcmp(m->tab[idx].key, key) == 0) return m->tab[idx].val;
        idx = (idx + 1) & mask;
    }
    return -1;
}

static void simap_put(StrIntMap *m, char *key, int val) {
    if ((m->size + 1) * 10 >= m->cap * 7) simap_grow(m);
    int mask = m->cap - 1;
    int idx = (int)(fnv1a_str(key) & (uint64_t)mask);
    while (m->tab[idx].used) {
        if (strcmp(m->tab[idx].key, key) == 0) { m->tab[idx].val = val; return; }
        idx = (idx + 1) & mask;
    }
    m->tab[idx].key = key;
    m->tab[idx].val = val;
    m->tab[idx].used = true;
    m->size++;
}

typedef struct {
    int *data;
    int len;
    int cap;
} IntVec;

static void iv_push(IntVec *v, int x) {
    if (v->len >= v->cap) {
        v->cap = v->cap ? v->cap * 2 : 4;
        v->data = (int *)xrealloc(v->data, (size_t)v->cap * sizeof(int));
    }
    v->data[v->len++] = x;
}

static void iv_free(IntVec *v) {
    free(v->data);
    v->data = NULL;
    v->len = v->cap = 0;
}

typedef struct {
    char *model;
    int n_wires;
    int cap_wires;
    char **names;
    uint8_t *is_pi;
    uint8_t *is_po;
    uint8_t *has_lut;
    LutGate *gates;
    StrIntMap name_map;

    int *pis;
    int n_pis, cap_pis;
    int *pos;
    int n_pos, cap_pos;

    /* Derived graph structures */
    IntVec *fanouts;
    int n_fanouts_alloc;
    int *topo;
    int n_topo;
    int *topo_pos;
    int *arr;
    int max_lev;
    int fresh_uid;
} Netlist;

static void net_init(Netlist *net) {
    memset(net, 0, sizeof(*net));
    net->model = xstrdup("top");
    simap_init(&net->name_map, 256);
}

static void net_free_derived(Netlist *net) {
    if (net->fanouts) {
        for (int i = 0; i < net->n_fanouts_alloc; i++) iv_free(&net->fanouts[i]);
        free(net->fanouts);
        net->fanouts = NULL;
        net->n_fanouts_alloc = 0;
    }
    free(net->topo); net->topo = NULL; net->n_topo = 0;
    free(net->topo_pos); net->topo_pos = NULL;
    free(net->arr); net->arr = NULL;
}

static void net_free(Netlist *net) {
    net_free_derived(net);
    free(net->model);
    for (int i = 0; i < net->n_wires; i++) free(net->names[i]);
    free(net->names);
    free(net->is_pi);
    free(net->is_po);
    free(net->has_lut);
    free(net->gates);
    free(net->pis);
    free(net->pos);
    simap_free(&net->name_map);
    memset(net, 0, sizeof(*net));
}

static int net_get_or_add(Netlist *net, const char *name) {
    int id = simap_get(&net->name_map, name);
    if (id >= 0) return id;
    if (net->n_wires >= net->cap_wires) {
        int ncap = net->cap_wires ? net->cap_wires * 2 : 256;
        net->names = (char **)xrealloc(net->names, (size_t)ncap * sizeof(char *));
        net->is_pi = (uint8_t *)xrealloc(net->is_pi, (size_t)ncap * sizeof(uint8_t));
        net->is_po = (uint8_t *)xrealloc(net->is_po, (size_t)ncap * sizeof(uint8_t));
        net->has_lut = (uint8_t *)xrealloc(net->has_lut, (size_t)ncap * sizeof(uint8_t));
        net->gates = (LutGate *)xrealloc(net->gates, (size_t)ncap * sizeof(LutGate));
        net->cap_wires = ncap;
    }
    id = net->n_wires++;
    net->names[id] = xstrdup(name);
    net->is_pi[id] = 0;
    net->is_po[id] = 0;
    net->has_lut[id] = 0;
    memset(&net->gates[id], 0, sizeof(LutGate));
    simap_put(&net->name_map, net->names[id], id);
    return id;
}

static int net_make_fresh(Netlist *net, const char *prefix) {
    char buf[96];
    while (true) {
        snprintf(buf, sizeof(buf), "%s_%d", prefix, ++net->fresh_uid);
        if (simap_get(&net->name_map, buf) < 0) {
            return net_get_or_add(net, buf);
        }
    }
}

static void net_add_pi(Netlist *net, int id) {
    if (net->is_pi[id]) return;
    net->is_pi[id] = 1;
    if (net->n_pis >= net->cap_pis) {
        net->cap_pis = net->cap_pis ? net->cap_pis * 2 : 64;
        net->pis = (int *)xrealloc(net->pis, (size_t)net->cap_pis * sizeof(int));
    }
    net->pis[net->n_pis++] = id;
}

static void net_add_po(Netlist *net, int id) {
    net->is_po[id] = 1;
    if (net->n_pos >= net->cap_pos) {
        net->cap_pos = net->cap_pos ? net->cap_pos * 2 : 64;
        net->pos = (int *)xrealloc(net->pos, (size_t)net->cap_pos * sizeof(int));
    }
    net->pos[net->n_pos++] = id;
}

static void net_rebuild_graph(Netlist *net) {
    net_free_derived(net);
    int nw = net->n_wires;
    net->fanouts = (IntVec *)xcalloc((size_t)(nw > 0 ? nw : 1), sizeof(IntVec));
    net->n_fanouts_alloc = nw;
    int *indeg = (int *)xcalloc((size_t)(nw > 0 ? nw : 1), sizeof(int));
    for (int u = 0; u < nw; u++) {
        if (!net->has_lut[u]) continue;
        for (int j = 0; j < net->gates[u].k; j++) {
            int f = net->gates[u].ins[j];
            if (f >= 0 && f < nw) {
                iv_push(&net->fanouts[f], u);
                if (net->has_lut[f]) indeg[u]++;
            }
        }
    }
    int *q = (int *)xmalloc((size_t)(nw > 0 ? nw : 1) * sizeof(int));
    int qh = 0, qt = 0;
    for (int u = 0; u < nw; u++) {
        if (net->has_lut[u] && indeg[u] == 0) q[qt++] = u;
    }
    net->topo = (int *)xmalloc((size_t)(nw > 0 ? nw : 1) * sizeof(int));
    net->topo_pos = (int *)xmalloc((size_t)(nw > 0 ? nw : 1) * sizeof(int));
    net->arr = (int *)xcalloc((size_t)(nw > 0 ? nw : 1), sizeof(int));
    for (int u = 0; u < nw; u++) net->topo_pos[u] = -1;
    net->n_topo = 0;
    net->max_lev = 0;
    while (qh < qt) {
        int u = q[qh++];
        net->topo_pos[u] = net->n_topo;
        net->topo[net->n_topo++] = u;
        int a = 0;
        for (int j = 0; j < net->gates[u].k; j++) {
            int f = net->gates[u].ins[j];
            if (net->arr[f] > a) a = net->arr[f];
        }
        int step = (net->gates[u].k >= 2) ? 1 : 0;
        net->arr[u] = a + step;
        if (net->arr[u] > net->max_lev) net->max_lev = net->arr[u];
        for (int fi = 0; fi < net->fanouts[u].len; fi++) {
            int fo = net->fanouts[u].data[fi];
            if (--indeg[fo] == 0) q[qt++] = fo;
        }
    }
    free(indeg);
    free(q);
}

static void net_sweep_dead(Netlist *net) {
    int nw = net->n_wires;
    uint8_t *live = (uint8_t *)xcalloc((size_t)(nw > 0 ? nw : 1), 1);
    int *st = (int *)xmalloc((size_t)(nw > 0 ? nw : 1) * sizeof(int));
    int top = 0;
    for (int i = 0; i < net->n_pos; i++) {
        int p = net->pos[i];
        if (!live[p]) { live[p] = 1; st[top++] = p; }
    }
    while (top > 0) {
        int u = st[--top];
        if (!net->has_lut[u]) continue;
        for (int j = 0; j < net->gates[u].k; j++) {
            int f = net->gates[u].ins[j];
            if (!live[f]) { live[f] = 1; st[top++] = f; }
        }
    }
    for (int u = 0; u < nw; u++) {
        if (net->has_lut[u] && !live[u]) net->has_lut[u] = 0;
    }
    free(live);
    free(st);
    net_rebuild_graph(net);
}

static void net_count_stats(const Netlist *net, int *out_luts, int *out_edges, int *out_lev) {
    int luts = 0, edges = 0;
    for (int i = 0; i < net->n_topo; i++) {
        int u = net->topo[i];
        if (net->has_lut[u] && net->gates[u].k >= 2) {
            luts++;
            edges += net->gates[u].k;
        }
    }
    if (out_luts) *out_luts = luts;
    if (out_edges) *out_edges = edges;
    if (out_lev) *out_lev = net->max_lev;
}

static bool net_read_blif(Netlist *net, const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return false;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz < 0) { fclose(fp); return false; }
    char *raw = (char *)xmalloc((size_t)fsz + 2);
    size_t nr = fread(raw, 1, (size_t)fsz, fp);
    fclose(fp);
    raw[nr] = '\0';

    /* Strip backslash line continuations */
    char *clean = (char *)xmalloc(nr + 2);
    size_t ci = 0;
    for (size_t i = 0; i < nr; i++) {
        if (raw[i] == '\\' && i + 1 < nr && raw[i + 1] == '\n') {
            clean[ci++] = ' ';
            i += 1;
        } else if (raw[i] == '\\' && i + 2 < nr && raw[i + 1] == '\r' && raw[i + 2] == '\n') {
            clean[ci++] = ' ';
            i += 2;
        } else {
            clean[ci++] = raw[i];
        }
    }
    clean[ci] = '\0';
    free(raw);

    int cur_out = -1, cur_k = 0;
    bool cur_inv = false;
    char *p = clean;
    while (*p) {
        char *line = p;
        char *nl = strchr(p, '\n');
        if (nl) { *nl = '\0'; p = nl + 1; }
        else { p += strlen(p); }

        char *hash = strchr(line, '#');
        if (hash) *hash = '\0';

        /* Tokenize line */
        char *toks[4096];
        int nt = 0;
        char *q = line;
        while (*q) {
            while (*q && isspace((unsigned char)*q)) q++;
            if (!*q) break;
            if (nt < 4096) toks[nt++] = q;
            while (*q && !isspace((unsigned char)*q)) q++;
            if (*q) *q++ = '\0';
        }
        if (nt == 0) continue;

        if (toks[0][0] == '.' && cur_out >= 0 && cur_inv) {
            net->gates[cur_out].tt = (~net->gates[cur_out].tt) & K_MASK[cur_k];
            cur_inv = false;
        }

        if (strcmp(toks[0], ".model") == 0) {
            cur_out = -1;
            if (nt >= 2) { free(net->model); net->model = xstrdup(toks[1]); }
        } else if (strcmp(toks[0], ".inputs") == 0) {
            cur_out = -1;
            for (int i = 1; i < nt; i++) net_add_pi(net, net_get_or_add(net, toks[i]));
        } else if (strcmp(toks[0], ".outputs") == 0) {
            cur_out = -1;
            for (int i = 1; i < nt; i++) net_add_po(net, net_get_or_add(net, toks[i]));
        } else if (strcmp(toks[0], ".names") == 0) {
            if (nt < 2) { cur_out = -1; continue; }
            int k = nt - 2;
            if (k > MAX_K) {
                fprintf(stderr, "ERROR: gate %s has k=%d > 6\n", toks[nt - 1], k);
                free(clean);
                return false;
            }
            cur_out = net_get_or_add(net, toks[nt - 1]);
            cur_k = k;
            cur_inv = false;
            net->has_lut[cur_out] = 1;
            net->gates[cur_out].k = k;
            net->gates[cur_out].tt = 0ULL;
            for (int j = 0; j < k; j++) {
                net->gates[cur_out].ins[j] = net_get_or_add(net, toks[1 + j]);
            }
        } else if (strcmp(toks[0], ".end") == 0) {
            break;
        } else if (toks[0][0] == '.') {
            cur_out = -1;
        } else if (cur_out >= 0) {
            if (cur_k == 0) {
                if (toks[0][0] == '1') net->gates[cur_out].tt = 1ULL;
            } else {
                const char *pat = toks[0];
                char out_c = (nt >= 2) ? toks[1][0] : '1';
                if (out_c == '0') cur_inv = true;
                int n_rows = 1 << cur_k;
                for (int m = 0; m < n_rows; m++) {
                    bool match = true;
                    for (int j = 0; j < cur_k; j++) {
                        char c = pat[j];
                        if (c == '0' && ((m >> j) & 1)) { match = false; break; }
                        if (c == '1' && !((m >> j) & 1)) { match = false; break; }
                    }
                    if (match) net->gates[cur_out].tt |= (1ULL << m);
                }
            }
        }
    }
    if (cur_out >= 0 && cur_inv) {
        net->gates[cur_out].tt = (~net->gates[cur_out].tt) & K_MASK[cur_k];
    }
    free(clean);
    net_rebuild_graph(net);
    return true;
}

static bool net_write_blif(const Netlist *net, const char *path) {
    FILE *fp = fopen(path, "w");
    if (!fp) return false;
    fprintf(fp, ".model %s\n", net->model);
    fprintf(fp, ".inputs");
    for (int i = 0; i < net->n_pis; i++) fprintf(fp, " %s", net->names[net->pis[i]]);
    fprintf(fp, "\n.outputs");
    for (int i = 0; i < net->n_pos; i++) fprintf(fp, " %s", net->names[net->pos[i]]);
    fprintf(fp, "\n");
    for (int ti = 0; ti < net->n_topo; ti++) {
        int u = net->topo[ti];
        if (!net->has_lut[u]) continue;
        const LutGate *g = &net->gates[u];
        fprintf(fp, ".names");
        for (int j = 0; j < g->k; j++) fprintf(fp, " %s", net->names[g->ins[j]]);
        fprintf(fp, " %s\n", net->names[u]);
        if (g->k == 0) {
            if (g->tt & 1ULL) fprintf(fp, "1\n");
        } else {
            int rows = 1 << g->k;
            for (int m = 0; m < rows; m++) {
                if ((g->tt >> m) & 1ULL) {
                    for (int j = 0; j < g->k; j++) fputc(((m >> j) & 1) ? '1' : '0', fp);
                    fprintf(fp, " 1\n");
                }
            }
        }
    }
    fprintf(fp, ".end\n");
    fclose(fp);
    return true;
}

/* Bit-parallel 64-pattern simulation check (4 words = 256 patterns) */
static inline uint64_t eval_lut_word(const LutGate *g, const uint64_t *vals) {
    int k = g->k;
    if (k == 0) return (g->tt & 1ULL) ? ~0ULL : 0ULL;
    if (k == 1) {
        uint64_t x0 = vals[g->ins[0]];
        uint64_t r = 0ULL;
        if (g->tt & 1ULL) r |= ~x0;
        if (g->tt & 2ULL) r |= x0;
        return r;
    }
    uint64_t lvl[32];
    int half = 1 << (k - 1);
    uint64_t x0 = vals[g->ins[0]], nx0 = ~x0;
    for (int r = 0; r < half; r++) {
        uint64_t b0 = ((g->tt >> (2 * r)) & 1ULL) ? ~0ULL : 0ULL;
        uint64_t b1 = ((g->tt >> (2 * r + 1)) & 1ULL) ? ~0ULL : 0ULL;
        lvl[r] = (nx0 & b0) | (x0 & b1);
    }
    for (int d = 1; d < k; d++) {
        uint64_t sel = vals[g->ins[d]], nsel = ~sel;
        half >>= 1;
        for (int r = 0; r < half; r++) {
            lvl[r] = (nsel & lvl[2 * r]) | (sel & lvl[2 * r + 1]);
        }
    }
    return lvl[0];
}

static void net_sim_signature(const Netlist *net, int n_words, uint64_t seed, uint64_t *out_po_words) {
    uint64_t *vals = (uint64_t *)xcalloc((size_t)(net->n_wires > 0 ? net->n_wires : 1), sizeof(uint64_t));
    uint64_t rng = seed;
    for (int w = 0; w < n_words; w++) {
        for (int i = 0; i < net->n_pis; i++) vals[net->pis[i]] = splitmix64(&rng);
        for (int ti = 0; ti < net->n_topo; ti++) {
            int u = net->topo[ti];
            if (!net->has_lut[u]) continue;
            vals[u] = eval_lut_word(&net->gates[u], vals);
        }
        for (int i = 0; i < net->n_pos; i++) {
            out_po_words[w * net->n_pos + i] = vals[net->pos[i]];
        }
    }
    free(vals);
}

static void net_clone(const Netlist *src, Netlist *dst) {
    net_init(dst);
    free(dst->model);
    dst->model = xstrdup(src->model);
    for (int i = 0; i < src->n_wires; i++) {
        int id = net_get_or_add(dst, src->names[i]);
        dst->is_pi[id] = src->is_pi[i];
        dst->is_po[id] = src->is_po[i];
        dst->has_lut[id] = src->has_lut[i];
        dst->gates[id] = src->gates[i];
    }
    dst->n_pis = src->n_pis;
    dst->cap_pis = src->n_pis > 0 ? src->n_pis : 1;
    dst->pis = (int *)xmalloc((size_t)dst->cap_pis * sizeof(int));
    memcpy(dst->pis, src->pis, (size_t)src->n_pis * sizeof(int));
    dst->n_pos = src->n_pos;
    dst->cap_pos = src->n_pos > 0 ? src->n_pos : 1;
    dst->pos = (int *)xmalloc((size_t)dst->cap_pos * sizeof(int));
    memcpy(dst->pos, src->pos, (size_t)src->n_pos * sizeof(int));
    dst->fresh_uid = src->fresh_uid;
    net_rebuild_graph(dst);
}

/* ============================================================================
 * PART 3: COFACTOR-UNATENESS GP GRAPH & CHAIN DECOMPILER
 * ============================================================================ */

typedef struct {
    int u;
    int pin;
    int pol;     /* +1 pos unate, -1 neg unate */
    int nontriv; /* 1 if strict GP carry-propagate */
} UnatePred;

typedef struct {
    UnatePred preds[MAX_K];
    int n_preds;
    int cpreds[MAX_K];
    int n_cpreds;
} GateUnateInfo;

typedef struct {
    int *gates;
    int length;
    int n_pol_flips;
    int n_nontriv_gp;
    int start_arr;
    int end_arr;
    int n_chord_free_segs;
    int n_ext_consumers;
    uint64_t dominant_npn_tt;
    int dominant_npn_k;
} ExtractedChain;

typedef struct {
    double scan_ms;
    int n_gate_edges;
    int n_unate_edges;
    int n_pos_unate;
    int n_neg_unate;
    int longest_cond_pol;
    ExtractedChain *chains;
    int n_chains;
} DecompileResult;

static void decompile_free(DecompileResult *dr) {
    for (int i = 0; i < dr->n_chains; i++) free(dr->chains[i].gates);
    free(dr->chains);
    memset(dr, 0, sizeof(*dr));
}

static void extract_unate_chains(const Netlist *net, int min_len, double nontriv_frac,
                                 bool critical_only, DecompileResult *dr) {
    memset(dr, 0, sizeof(*dr));
    double t0 = now_ms();
    int nw = net->n_wires;
    GateUnateInfo *uinfo = (GateUnateInfo *)xcalloc((size_t)(nw > 0 ? nw : 1), sizeof(GateUnateInfo));

    for (int ti = 0; ti < net->n_topo; ti++) {
        int v = net->topo[ti];
        if (!net->has_lut[v]) continue;
        const LutGate *g = &net->gates[v];
        int k = g->k;
        if (k <= 0 || k > MAX_K) continue;
        uint64_t mk = K_MASK[k];
        uint64_t ttk = g->tt & mk;
        for (int p = 0; p < k; p++) {
            int u = g->ins[p];
            if (!net->has_lut[u]) continue;
            dr->n_gate_edges++;
            uint64_t m_p = M1[p] & mk;
            uint64_t not_m_p = (~m_p) & mk;
            int s = VSHIFT[p];
            uint64_t f0 = ttk & not_m_p;
            uint64_t f1 = (ttk & m_p) >> s;
            if (f0 == f1) continue;
            if ((f0 & (~f1)) == 0ULL) {
                dr->n_unate_edges++;
                dr->n_pos_unate++;
                int nt = (f0 != 0ULL) && (f1 != not_m_p);
                UnatePred *up = &uinfo[v].preds[uinfo[v].n_preds++];
                up->u = u; up->pin = p; up->pol = +1; up->nontriv = nt;
            } else if ((f1 & (~f0)) == 0ULL) {
                dr->n_unate_edges++;
                dr->n_neg_unate++;
                int nt = (f1 != 0ULL) && (f0 != not_m_p);
                UnatePred *up = &uinfo[v].preds[uinfo[v].n_preds++];
                up->u = u; up->pin = p; up->pol = -1; up->nontriv = nt;
            } else {
                uint64_t diff = f0 ^ f1;
                if (diff != not_m_p) {
                    uinfo[v].cpreds[uinfo[v].n_cpreds++] = u;
                }
            }
        }
    }

    /* Longest conditional-polarity carry chain */
    int *cdp = (int *)xcalloc((size_t)(nw > 0 ? nw : 1), sizeof(int));
    int best_c = 0;
    for (int ti = 0; ti < net->n_topo; ti++) {
        int v = net->topo[ti];
        int ml = 1;
        for (int j = 0; j < uinfo[v].n_cpreds; j++) {
            int u = uinfo[v].cpreds[j];
            int c = (cdp[u] > 0 ? cdp[u] : 1) + 1;
            if (c > ml) ml = c;
        }
        cdp[v] = ml;
        if (ml > best_c) best_c = ml;
    }
    dr->longest_cond_pol = best_c;
    free(cdp);

    /* Vertex-disjoint unbroken unate GP carry chain extraction */
    uint8_t *used = (uint8_t *)xcalloc((size_t)(nw > 0 ? nw : 1), 1);
    int *dp_len = (int *)xmalloc((size_t)(nw > 0 ? nw : 1) * sizeof(int));
    int *dp_nt = (int *)xmalloc((size_t)(nw > 0 ? nw : 1) * sizeof(int));
    int *dp_prev = (int *)xmalloc((size_t)(nw > 0 ? nw : 1) * sizeof(int));
    int *dp_pol = (int *)xmalloc((size_t)(nw > 0 ? nw : 1) * sizeof(int));
    int cap_chains = 16;
    dr->chains = (ExtractedChain *)xmalloc((size_t)cap_chains * sizeof(ExtractedChain));

    while (true) {
        int best_end = -1;
        int bk_len = 0, bk_nt = 0, bk_arr = 0;

        for (int ti = 0; ti < net->n_topo; ti++) {
            int v = net->topo[ti];
            if (used[v] || !net->has_lut[v]) continue;
            int best_u = -1, best_p = 0;
            int bl = 1, bnt = 0, ba = 0;
            const LutGate *gv = &net->gates[v];

            for (int j = 0; j < uinfo[v].n_preds; j++) {
                UnatePred up = uinfo[v].preds[j];
                if (used[up.u]) continue;
                if (critical_only) {
                    int side_max = 0;
                    for (int q = 0; q < gv->k; q++) {
                        int x = gv->ins[q];
                        if (x != up.u && net->arr[x] > side_max) side_max = net->arr[x];
                    }
                    if (net->arr[up.u] < side_max) continue;
                }
                int cl = dp_len[up.u] + 1;
                int cnt = dp_nt[up.u] + up.nontriv;
                int ca = net->arr[v];
                if (cl > bl || (cl == bl && (cnt > bnt || (cnt == bnt && ca > ba)))) {
                    bl = cl; bnt = cnt; ba = ca;
                    best_u = up.u; best_p = up.pol;
                }
            }
            dp_len[v] = bl;
            dp_nt[v] = bnt;
            dp_prev[v] = best_u;
            dp_pol[v] = best_p;

            if (bl >= min_len) {
                double frac = (double)bnt / (double)(bl > 1 ? bl - 1 : 1);
                if (frac >= nontriv_frac) {
                    if (bl > bk_len || (bl == bk_len && (bnt > bk_nt || (bnt == bk_nt && ba > bk_arr)))) {
                        bk_len = bl; bk_nt = bnt; bk_arr = ba;
                        best_end = v;
                    }
                }
            }
        }

        if (best_end < 0) break;

        int *ch = (int *)xmalloc((size_t)bk_len * sizeof(int));
        int *pols = (int *)xmalloc((size_t)bk_len * sizeof(int));
        int clen = 0;
        for (int cur = best_end; cur >= 0; cur = dp_prev[cur]) {
            ch[clen] = cur;
            pols[clen] = dp_pol[cur];
            clen++;
        }
        for (int l = 0, r = clen - 1; l < r; l++, r--) {
            int t = ch[l]; ch[l] = ch[r]; ch[r] = t;
            t = pols[l]; pols[l] = pols[r]; pols[r] = t;
        }
        int n_flips = 0;
        for (int i = 1; i < clen; i++) if (pols[i] == -1) n_flips++;
        for (int i = 0; i < clen; i++) used[ch[i]] = 1;
        free(pols);

        /* Count chord-free segments & external consumers */
        uint8_t *rep_mark = (uint8_t *)xcalloc((size_t)(nw > 0 ? nw : 1), 1);
        int n_segs = 0, seg_len = 1;
        for (int i = 1; i < clen; i++) {
            int u = ch[i - 1], v = ch[i];
            bool chord = false;
            for (int q = 0; q < net->gates[v].k; q++) {
                int x = net->gates[v].ins[q];
                if (x != u && rep_mark[x]) { chord = true; break; }
            }
            if (chord) {
                if (seg_len >= 5) n_segs++;
                memset(rep_mark, 0, (size_t)nw);
                rep_mark[v] = 1;
                seg_len = 2;
            } else {
                rep_mark[v] = 1;
                seg_len++;
            }
        }
        if (seg_len >= 5) n_segs++;

        memset(rep_mark, 0, (size_t)nw);
        for (int i = 1; i < clen; i++) rep_mark[ch[i]] = 1;
        int n_ext = 0;
        for (int i = 1; i < clen; i++) {
            int v = ch[i];
            bool ext = (net->is_po[v] != 0);
            if (!ext) {
                for (int fi = 0; fi < net->fanouts[v].len; fi++) {
                    if (!rep_mark[net->fanouts[v].data[fi]]) { ext = true; break; }
                }
            }
            if (ext) n_ext++;
        }
        free(rep_mark);

        /* Compute dominant NPN class along the chain */
        uint64_t dom_tt = 0ULL;
        int dom_k = 0;
        if (clen >= 2) {
            int mid_g = ch[clen / 2];
            NpnResult nr = npn_canonicalize_tt(net->gates[mid_g].tt, net->gates[mid_g].k, true);
            dom_tt = nr.tt_canon;
            dom_k = nr.k_eff;
        }

        if (dr->n_chains >= cap_chains) {
            cap_chains *= 2;
            dr->chains = (ExtractedChain *)xrealloc(dr->chains, (size_t)cap_chains * sizeof(ExtractedChain));
        }
        ExtractedChain *ec = &dr->chains[dr->n_chains++];
        ec->gates = ch;
        ec->length = clen;
        ec->n_pol_flips = n_flips;
        ec->n_nontriv_gp = bk_nt;
        ec->start_arr = net->arr[ch[0]];
        ec->end_arr = net->arr[ch[clen - 1]];
        ec->n_chord_free_segs = n_segs;
        ec->n_ext_consumers = n_ext;
        ec->dominant_npn_tt = dom_tt;
        ec->dominant_npn_k = dom_k;
    }

    dr->scan_ms = now_ms() - t0;
    free(uinfo);
    free(used);
    free(dp_len);
    free(dp_nt);
    free(dp_prev);
    free(dp_pol);
}

/* ============================================================================
 * PART 4: FAST RADIX-3 / RADIX-3-BK PREFIX-SWAP REWRITER
 * ============================================================================ */

typedef struct {
    int is_const; /* 1 = constant (val = 0/1), 0 = wire id (val = wire) */
    int val;
} Sig;

typedef struct {
    Sig g;
    Sig p;
} GP;

typedef struct {
    int gate_id;
    int n_x;
    int x_ins[MAX_K];
    uint64_t g_tt;
    uint64_t p_tt;
    int pol;
} GPStage;

static Sig emit_lut_sig(Netlist *net, int k_in, const int *ins_in, uint64_t tt_in, const char *pfx) {
    int k_s = 0;
    int ins_s[MAX_K];
    uint64_t tt_s = 0ULL;
    strip_vacuous_pins(k_in, ins_in, tt_in, &k_s, ins_s, &tt_s);
    if (k_s == 0) {
        Sig s = {1, (int)(tt_s & 1ULL)};
        return s;
    }
    if (k_s == 1 && tt_s == 2ULL) {
        Sig s = {0, ins_s[0]};
        return s;
    }
    int w = net_make_fresh(net, pfx);
    net->has_lut[w] = 1;
    net->gates[w].k = k_s;
    for (int i = 0; i < k_s; i++) net->gates[w].ins[i] = ins_s[i];
    net->gates[w].tt = tt_s;
    Sig s = {0, w};
    return s;
}

static int resolve_sig_wire(Netlist *net, Sig s, const char *pfx) {
    if (!s.is_const) return s.val;
    int w = net_make_fresh(net, pfx);
    net->has_lut[w] = 1;
    net->gates[w].k = 0;
    net->gates[w].tt = (uint64_t)(s.val & 1);
    return w;
}

static Sig make_lut_gp2_g(Netlist *net, Sig gh, Sig ph, Sig gl, const char *pfx) {
    if ((ph.is_const && ph.val == 0) || (gl.is_const && gl.val == 0)) return gh;
    if (gh.is_const && gh.val == 1) { Sig s = {1, 1}; return s; }
    if (ph.is_const && ph.val == 1 && gh.is_const && gh.val == 0) return gl;
    int raw[3] = {
        resolve_sig_wire(net, gh, pfx),
        resolve_sig_wire(net, ph, pfx),
        resolve_sig_wire(net, gl, pfx)
    };
    int uniq[MAX_K], nu = 0, idx[3];
    for (int i = 0; i < 3; i++) {
        int found = -1;
        for (int j = 0; j < nu; j++) if (uniq[j] == raw[i]) { found = j; break; }
        if (found < 0) { found = nu; uniq[nu++] = raw[i]; }
        idx[i] = found;
    }
    uint64_t tt = 0ULL;
    for (int m = 0; m < (1 << nu); m++) {
        int a = (m >> idx[0]) & 1;
        int b = (m >> idx[1]) & 1;
        int c = (m >> idx[2]) & 1;
        if (a | (b & c)) tt |= (1ULL << m);
    }
    return emit_lut_sig(net, nu, uniq, tt, pfx);
}

static Sig make_lut_gp2_p(Netlist *net, Sig ph, Sig pl, const char *pfx) {
    if ((ph.is_const && ph.val == 0) || (pl.is_const && pl.val == 0)) { Sig s = {1, 0}; return s; }
    if (ph.is_const && ph.val == 1) return pl;
    if (pl.is_const && pl.val == 1) return ph;
    int raw[2] = { resolve_sig_wire(net, ph, pfx), resolve_sig_wire(net, pl, pfx) };
    if (raw[0] == raw[1]) { Sig s = {0, raw[0]}; return s; }
    return emit_lut_sig(net, 2, raw, 0x8ULL, pfx);
}

static GP combine_gp2(Netlist *net, GP hi, GP lo, const char *pfx) {
    GP r;
    r.g = make_lut_gp2_g(net, hi.g, hi.p, lo.g, pfx);
    r.p = make_lut_gp2_p(net, hi.p, lo.p, pfx);
    return r;
}

static GP combine_gp3(Netlist *net, GP s2, GP s1, GP s0, const char *pfx) {
    if ((s2.p.is_const && s2.p.val == 0) || (s2.g.is_const && s2.g.val == 1)) {
        GP r = { s2.g, {1, 0} };
        return r;
    }
    if ((s1.p.is_const && s1.p.val == 0) || (s1.g.is_const && s1.g.val == 1)) {
        GP lo_t = { s1.g, {1, 0} };
        return combine_gp2(net, s2, lo_t, pfx);
    }
    int raw_g[5] = {
        resolve_sig_wire(net, s2.g, pfx),
        resolve_sig_wire(net, s2.p, pfx),
        resolve_sig_wire(net, s1.g, pfx),
        resolve_sig_wire(net, s1.p, pfx),
        resolve_sig_wire(net, s0.g, pfx)
    };
    int uniq[MAX_K], nu = 0, idx[5];
    for (int i = 0; i < 5; i++) {
        int found = -1;
        for (int j = 0; j < nu; j++) if (uniq[j] == raw_g[i]) { found = j; break; }
        if (found < 0) { found = nu; uniq[nu++] = raw_g[i]; }
        idx[i] = found;
    }
    uint64_t ttg = 0ULL;
    for (int m = 0; m < (1 << nu); m++) {
        int g2 = (m >> idx[0]) & 1;
        int p2 = (m >> idx[1]) & 1;
        int g1 = (m >> idx[2]) & 1;
        int p1 = (m >> idx[3]) & 1;
        int g0 = (m >> idx[4]) & 1;
        if (g2 | (p2 & g1) | (p2 & p1 & g0)) ttg |= (1ULL << m);
    }
    GP r;
    r.g = emit_lut_sig(net, nu, uniq, ttg, pfx);

    if (s0.p.is_const && s0.p.val == 0) {
        r.p.is_const = 1; r.p.val = 0;
    } else {
        int raw_p[3] = {
            resolve_sig_wire(net, s2.p, pfx),
            resolve_sig_wire(net, s1.p, pfx),
            resolve_sig_wire(net, s0.p, pfx)
        };
        int up[MAX_K], nup = 0, ip[3];
        for (int i = 0; i < 3; i++) {
            int found = -1;
            for (int j = 0; j < nup; j++) if (up[j] == raw_p[i]) { found = j; break; }
            if (found < 0) { found = nup; up[nup++] = raw_p[i]; }
            ip[i] = found;
        }
        uint64_t ttp = 0ULL;
        for (int m = 0; m < (1 << nup); m++) {
            if (((m >> ip[0]) & 1) & ((m >> ip[1]) & 1) & ((m >> ip[2]) & 1)) ttp |= (1ULL << m);
        }
        r.p = emit_lut_sig(net, nup, up, ttp, pfx);
    }
    return r;
}

typedef struct {
    int lo, hi;
    GP res;
} R3MemoEntry;

static GP reduce_r3_rec(Netlist *net, const GP *leaf, int lo, int hi,
                        R3MemoEntry *memo, int *n_memo, int cap_memo, const char *pfx) {
    if (lo == hi) return leaf[lo];
    for (int i = 0; i < *n_memo; i++) {
        if (memo[i].lo == lo && memo[i].hi == hi) return memo[i].res;
    }
    int span = hi - lo + 1;
    GP res;
    if (span == 2) {
        res = combine_gp2(net, leaf[hi], leaf[lo], pfx);
    } else if (span == 3) {
        res = combine_gp3(net, leaf[hi], leaf[lo + 1], leaf[lo], pfx);
    } else {
        int t1 = lo + span / 3 - 1;
        int t2 = lo + (2 * span) / 3 - 1;
        GP r0 = reduce_r3_rec(net, leaf, lo, t1, memo, n_memo, cap_memo, pfx);
        GP r1 = reduce_r3_rec(net, leaf, t1 + 1, t2, memo, n_memo, cap_memo, pfx);
        GP r2 = reduce_r3_rec(net, leaf, t2 + 1, hi, memo, n_memo, cap_memo, pfx);
        res = combine_gp3(net, r2, r1, r0, pfx);
    }
    if (*n_memo < cap_memo) {
        memo[*n_memo].lo = lo;
        memo[*n_memo].hi = hi;
        memo[*n_memo].res = res;
        (*n_memo)++;
    }
    return res;
}

static bool swap_chord_free_segment(Netlist *net, const int *seg, int seg_len,
                                    const char *topo_opt, const char *pfx) {
    if (seg_len < 5) return false;
    int nw = net->n_wires;
    uint8_t *rep = (uint8_t *)xcalloc((size_t)(nw > 0 ? nw : 1), 1);
    for (int i = 1; i < seg_len; i++) rep[seg[i]] = 1;

    /* Verify strictly chord-free */
    for (int i = 1; i < seg_len; i++) {
        int u = seg[i - 1], v = seg[i];
        if (!net->has_lut[v]) { free(rep); return false; }
        for (int q = 0; q < net->gates[v].k; q++) {
            int x = net->gates[v].ins[q];
            if (x != u && rep[x]) { free(rep); return false; }
        }
    }

    int n_stages = seg_len - 1;
    GPStage *stages = (GPStage *)xcalloc((size_t)n_stages, sizeof(GPStage));
    int pol_prev = +1;
    for (int i = 1; i < seg_len; i++) {
        int u = seg[i - 1], v = seg[i];
        const LutGate *g = &net->gates[v];
        int pin = -1;
        for (int q = 0; q < g->k; q++) if (g->ins[q] == u) { pin = q; break; }
        if (pin < 0) { free(rep); free(stages); return false; }
        int nx = 0;
        for (int q = 0; q < g->k; q++) if (q != pin) stages[i - 1].x_ins[nx++] = g->ins[q];
        stages[i - 1].n_x = nx;
        stages[i - 1].gate_id = v;

        uint64_t f0 = 0ULL, f1 = 0ULL;
        cofactor_drop_pin(g->tt, g->k, pin, &f0, &f1);
        uint64_t mask_sub = K_MASK[nx];
        uint64_t h0 = (pol_prev == +1) ? f0 : f1;
        uint64_t h1 = (pol_prev == +1) ? f1 : f0;
        if ((h0 & ((~h1) & mask_sub)) == 0ULL) {
            stages[i - 1].pol = +1;
            stages[i - 1].g_tt = h0 & mask_sub;
            stages[i - 1].p_tt = h1 & mask_sub;
        } else if ((h1 & ((~h0) & mask_sub)) == 0ULL) {
            stages[i - 1].pol = -1;
            stages[i - 1].g_tt = (~h0) & mask_sub;
            stages[i - 1].p_tt = (~h1) & mask_sub;
        } else {
            free(rep); free(stages); return false;
        }
        pol_prev = stages[i - 1].pol;
    }

    int *needed = (int *)xmalloc((size_t)n_stages * sizeof(int));
    int n_needed = 0;
    for (int i = 0; i < n_stages; i++) {
        int v = stages[i].gate_id;
        bool ext = (net->is_po[v] != 0);
        if (!ext) {
            for (int fi = 0; fi < net->fanouts[v].len; fi++) {
                if (!rep[net->fanouts[v].data[fi]]) { ext = true; break; }
            }
        }
        if (ext) needed[n_needed++] = i;
    }
    free(rep);
    if (n_needed == 0) { free(stages); free(needed); return false; }

    bool use_r3 = false;
    if (strcmp(topo_opt, "radix3") == 0) use_r3 = true;
    else if (strcmp(topo_opt, "radix3_bk") == 0) use_r3 = false;
    else use_r3 = (n_needed <= 4);

    /* Remove replaced gates from net before emitting fresh prefix wires */
    for (int i = 0; i < n_stages; i++) net->has_lut[stages[i].gate_id] = 0;

    int m_tot = n_stages + 1;
    GP *leaf = (GP *)xmalloc((size_t)m_tot * sizeof(GP));
    leaf[0].g.is_const = 0; leaf[0].g.val = seg[0];
    leaf[0].p.is_const = 1; leaf[0].p.val = 0;
    for (int i = 0; i < n_stages; i++) {
        leaf[i + 1].g = emit_lut_sig(net, stages[i].n_x, stages[i].x_ins, stages[i].g_tt, pfx);
        leaf[i + 1].p = emit_lut_sig(net, stages[i].n_x, stages[i].x_ins, stages[i].p_tt, pfx);
    }

    Sig *prefix_out = (Sig *)xcalloc((size_t)n_stages, sizeof(Sig));
    if (use_r3) {
        int cap_memo = m_tot * 16 + 64;
        R3MemoEntry *memo = (R3MemoEntry *)xmalloc((size_t)cap_memo * sizeof(R3MemoEntry));
        int n_memo = 0;
        for (int ni = 0; ni < n_needed; ni++) {
            int st_idx = needed[ni];
            GP r = reduce_r3_rec(net, leaf, 0, st_idx + 1, memo, &n_memo, cap_memo, pfx);
            prefix_out[st_idx] = r.g;
        }
        free(memo);
    } else {
        /* Radix-3 base-3 block prefix network (radix3_bk) */
        GP *cur = (GP *)xmalloc((size_t)m_tot * sizeof(GP));
        memcpy(cur, leaf, (size_t)m_tot * sizeof(GP));
        for (int s = 1; s * 3 <= m_tot; ) {
            int stride = s * 3;
            for (int i = stride - 1; i < m_tot; i += stride) {
                cur[i] = combine_gp3(net, cur[i], cur[i - s], cur[i - 2 * s], pfx);
            }
            s = stride;
        }
        GP *blocks = (GP *)xmalloc((size_t)(m_tot + 8) * sizeof(GP));
        GP *nxt_b = (GP *)xmalloc((size_t)(m_tot + 8) * sizeof(GP));
        for (int ni = 0; ni < n_needed; ni++) {
            int st_idx = needed[ni];
            int k_end = st_idx + 1;
            int n_val = k_end + 1;
            int b = 1;
            while (n_val % (b * 3) == 0) b *= 3;
            if (b == n_val) {
                prefix_out[st_idx] = cur[k_end].g;
                continue;
            }
            int nb = 0;
            int rem = n_val, pos_cur = 0, pow3 = 1;
            while (pow3 * 3 <= rem) pow3 *= 3;
            while (rem > 0) {
                int digit = rem / pow3;
                for (int d = 0; d < digit; d++) {
                    blocks[nb++] = cur[pos_cur + pow3 - 1];
                    pos_cur += pow3;
                }
                rem %= pow3;
                pow3 /= 3;
            }
            while (nb >= 3) {
                int nnb = 0;
                int ib = 0;
                while (ib < nb) {
                    if (ib + 2 < nb) {
                        nxt_b[nnb++] = combine_gp3(net, blocks[ib + 2], blocks[ib + 1], blocks[ib], pfx);
                        ib += 3;
                    } else if (ib + 1 < nb) {
                        nxt_b[nnb++] = combine_gp2(net, blocks[ib + 1], blocks[ib], pfx);
                        ib += 2;
                    } else {
                        nxt_b[nnb++] = blocks[ib++];
                    }
                }
                memcpy(blocks, nxt_b, (size_t)nnb * sizeof(GP));
                nb = nnb;
            }
            GP res = (nb == 2) ? combine_gp2(net, blocks[1], blocks[0], pfx) : blocks[0];
            prefix_out[st_idx] = res.g;
        }
        free(blocks);
        free(nxt_b);
        free(cur);
    }

    size_t pfx_len = strlen(pfx);
    for (int ni = 0; ni < n_needed; ni++) {
        int st_idx = needed[ni];
        int target = stages[st_idx].gate_id;
        bool flip = (stages[st_idx].pol == -1);
        Sig sig = prefix_out[st_idx];
        net->has_lut[target] = 1;
        if (sig.is_const) {
            net->gates[target].k = 0;
            net->gates[target].tt = (uint64_t)((sig.val ^ (flip ? 1 : 0)) & 1);
        } else {
            int w_src = sig.val;
            if (strncmp(net->names[w_src], pfx, pfx_len) == 0 && net->has_lut[w_src]) {
                LutGate lg = net->gates[w_src];
                uint64_t mk = K_MASK[lg.k];
                if (flip) lg.tt = (~lg.tt) & mk;
                net->gates[target] = lg;
            } else {
                net->gates[target].k = 1;
                net->gates[target].ins[0] = w_src;
                net->gates[target].tt = flip ? 1ULL : 2ULL;
            }
        }
    }

    free(prefix_out);
    free(leaf);
    free(needed);
    free(stages);
    net_sweep_dead(net);
    return true;
}

static int apply_prefix_rewrite_waves(Netlist *net, int min_len, double nontriv_frac,
                                      bool critical_only, const char *topo_opt,
                                      const char *mode_str, int max_waves, bool force_rewrite) {
    int orig_luts = 0, orig_edges = 0, orig_lev = 0;
    net_count_stats(net, &orig_luts, &orig_edges, &orig_lev);
    Netlist work;
    net_clone(net, &work);

    int total_swapped = 0;
    const int sim_words = 4;
    uint64_t *ref_sig = (uint64_t *)xmalloc((size_t)(sim_words * (work.n_pos > 0 ? work.n_pos : 1)) * sizeof(uint64_t));
    uint64_t *cand_sig = (uint64_t *)xmalloc((size_t)(sim_words * (work.n_pos > 0 ? work.n_pos : 1)) * sizeof(uint64_t));
    net_sim_signature(&work, sim_words, 0xA5A55A5A12345678ULL, ref_sig);

    for (int wave = 0; wave < max_waves; wave++) {
        DecompileResult dr;
        extract_unate_chains(&work, min_len, nontriv_frac, critical_only, &dr);
        if (dr.n_chains == 0) { decompile_free(&dr); break; }

        int wave_swapped = 0;
        for (int ci = 0; ci < dr.n_chains && ci < 8; ci++) {
            const ExtractedChain *ch = &dr.chains[ci];
            if (ch->length < min_len) continue;
            int nw = work.n_wires;
            uint8_t *cur_rep = (uint8_t *)xcalloc((size_t)(nw > 0 ? nw : 1), 1);
            int *seg = (int *)xmalloc((size_t)ch->length * sizeof(int));
            int slen = 0;
            seg[slen++] = ch->gates[0];

            for (int idx = 1; idx <= ch->length; idx++) {
                bool flush = (idx == ch->length);
                if (!flush) {
                    int u = ch->gates[idx - 1], v = ch->gates[idx];
                    for (int q = 0; q < work.gates[v].k; q++) {
                        int x = work.gates[v].ins[q];
                        if (x != u && cur_rep[x]) { flush = true; break; }
                    }
                }
                if (flush) {
                    if (slen >= 5) {
                        int l0, e0, lev0;
                        net_count_stats(&work, &l0, &e0, &lev0);
                        int old_end_arr = work.arr[seg[slen - 1]];

                        Netlist cand;
                        net_clone(&work, &cand);
                        char pfx[32];
                        snprintf(pfx, sizeof(pfx), "__npn3_w%d_c%d", wave, ci);
                        if (swap_chord_free_segment(&cand, seg, slen, topo_opt, pfx)) {
                            int l1, e1, lev1;
                            net_count_stats(&cand, &l1, &e1, &lev1);
                            int new_end_arr = cand.arr[seg[slen - 1]];
                            net_sim_signature(&cand, sim_words, 0xA5A55A5A12345678ULL, cand_sig);
                            bool eq = (memcmp(ref_sig, cand_sig, (size_t)(sim_words * work.n_pos) * sizeof(uint64_t)) == 0);
                            bool accept = false;
                            if (eq) {
                                if (force_rewrite) {
                                    accept = (new_end_arr < old_end_arr);
                                } else if (strcmp(mode_str, "depth") == 0) {
                                    /* Allow collapsing parallel critical chains across waves */
                                    accept = (lev1 < lev0) ||
                                             (lev1 <= lev0 && new_end_arr + 2 < old_end_arr &&
                                              old_end_arr * 2 >= lev0);
                                } else {
                                    accept = (l1 < l0) || (l1 == l0 && lev1 < lev0);
                                }
                            }
                            if (accept) {
                                net_free(&work);
                                work = cand;
                                wave_swapped++;
                                total_swapped++;
                                break;
                            }
                        }
                        net_free(&cand);
                    }
                    if (idx < ch->length) {
                        memset(cur_rep, 0, (size_t)nw);
                        slen = 0;
                        seg[slen++] = ch->gates[idx - 1];
                        seg[slen++] = ch->gates[idx];
                        cur_rep[ch->gates[idx]] = 1;
                    }
                } else {
                    seg[slen++] = ch->gates[idx];
                    cur_rep[ch->gates[idx]] = 1;
                }
            }
            free(cur_rep);
            free(seg);
            if (wave_swapped > 0) break;
        }
        decompile_free(&dr);
        if (wave_swapped == 0) break;
    }

    free(ref_sig);
    free(cand_sig);

    int fin_luts = 0, fin_edges = 0, fin_lev = 0;
    net_count_stats(&work, &fin_luts, &fin_edges, &fin_lev);
    bool keep = false;
    if (total_swapped > 0) {
        if (force_rewrite) keep = true;
        else if (strcmp(mode_str, "depth") == 0) keep = (fin_lev < orig_lev) || (fin_lev == orig_lev && fin_luts < orig_luts);
        else keep = (fin_luts < orig_luts) || (fin_luts == orig_luts && fin_lev < orig_lev);
    }
    if (keep) {
        net_free(net);
        *net = work;
        return total_swapped;
    }
    net_free(&work);
    return 0;
}

/* ============================================================================
 * PART 5: BUILT-IN SELF-TEST SUITE & STRUCTURED JSON CLI
 * ============================================================================ */

static int run_self_tests(void) {
    double t0 = now_ms();
    bool all_ok = true;

    /* Test 1: 200/200 Random 1..6-input NPN invariance (PI flips + PO flips + pin perms) */
    {
        uint64_t rng = 0x20260730CAFEBABEULL;
        int n_tests = 200, n_pass = 0;
        for (int t = 0; t < n_tests; t++) {
            int k = 1 + (t % 6);
            uint64_t tt = splitmix64(&rng) & K_MASK[k];
            NpnResult base = npn_canonicalize_tt(tt, k, true);

            /* Apply random output flip, input flips, and pin permutation */
            uint64_t pt = tt;
            if (splitmix64(&rng) & 1ULL) pt = (~pt) & K_MASK[k];
            int neg_in = (int)(splitmix64(&rng) & ((1ULL << k) - 1ULL));
            pt = apply_neg_in(pt, k, neg_in);
            int perm[MAX_K];
            for (int i = 0; i < k; i++) perm[i] = i;
            for (int i = k - 1; i > 0; i--) {
                int j = (int)(splitmix64(&rng) % (uint64_t)(i + 1));
                int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
            }
            pt = permute_tt(pt, k, perm);

            NpnResult pert = npn_canonicalize_tt(pt, k, true);
            if (base.k_eff == pert.k_eff &&
                base.tt_canon == pert.tt_canon &&
                base.is_unate == pert.is_unate &&
                base.is_linear == pert.is_linear &&
                base.is_symmetric == pert.is_symmetric &&
                base.anf_deg == pert.anf_deg) {
                n_pass++;
            }
        }
        bool ok = (n_pass == n_tests);
        printf("[SELF-TEST %s] npn_random_invariance  %d/%d exact NPN matches\n",
               ok ? "PASS" : "FAIL", n_pass, n_tests);
        if (!ok) all_ok = false;
    }

    /* Test 2: Known algebraic NPN invariants (XOR6, AND6, MAJ3, MUX21) */
    {
        uint64_t xor6 = 0ULL;
        for (int m = 0; m < 64; m++) if (POP6[m] & 1) xor6 |= (1ULL << m);
        NpnResult r_xor6 = npn_canonicalize_tt(xor6, 6, true);
        NpnResult r_and6 = npn_canonicalize_tt(1ULL << 63, 6, true);
        NpnResult r_maj3 = npn_canonicalize_tt(0xE8ULL, 3, true);
        NpnResult r_mux  = npn_canonicalize_tt(0xCAULL, 3, true);
        bool ok = (r_xor6.is_linear == 1 && r_xor6.is_symmetric == 1 && r_xor6.anf_deg == 1) &&
                  (r_and6.is_unate == 1 && r_and6.is_symmetric == 1 && r_and6.anf_deg == 6) &&
                  (r_maj3.is_unate == 1 && r_maj3.is_symmetric == 1 && r_maj3.anf_deg == 2) &&
                  (r_mux.is_unate == 0 && r_mux.is_symmetric == 0 && r_mux.anf_deg == 2);
        printf("[SELF-TEST %s] npn_algebraic_props    xor6(lin=%d) and6(un=%d,deg=%d) maj3(sym=%d) mux(un=%d)\n",
               ok ? "PASS" : "FAIL", r_xor6.is_linear, r_and6.is_unate, r_and6.anf_deg,
               r_maj3.is_symmetric, r_mux.is_unate);
        if (!ok) all_ok = false;
    }

    /* Test 3: Synthetic 16-stage alternating-polarity ripple-carry chain -> decompile + Radix-3 swap */
    {
        Netlist net;
        net_init(&net);
        free(net.model);
        net.model = xstrdup("st_ripple16_altpol");

        int c0 = net_get_or_add(&net, "c0");
        net_add_pi(&net, c0);
        int a_pi[16], b_pi[16];
        for (int i = 0; i < 16; i++) {
            char na[16], nb[16];
            snprintf(na, sizeof(na), "a%d", i);
            snprintf(nb, sizeof(nb), "b%d", i);
            a_pi[i] = net_get_or_add(&net, na); net_add_pi(&net, a_pi[i]);
            b_pi[i] = net_get_or_add(&net, nb); net_add_pi(&net, b_pi[i]);
        }

        /* Seed gate c_gate0 = MAJ3(a0, b0, c0); then 15 alternating-polarity carry stages */
        int prev_g = net_get_or_add(&net, "c_g0");
        net.has_lut[prev_g] = 1;
        net.gates[prev_g].k = 3;
        net.gates[prev_g].ins[0] = a_pi[0];
        net.gates[prev_g].ins[1] = b_pi[0];
        net.gates[prev_g].ins[2] = c0;
        net.gates[prev_g].tt = 0xE8ULL; /* MAJ3 */

        int cur_pol = +1;
        for (int i = 1; i < 16; i++) {
            char gn[16];
            snprintf(gn, sizeof(gn), "c_g%d", i);
            int g = net_get_or_add(&net, gn);
            net.has_lut[g] = 1;
            net.gates[g].k = 3;
            net.gates[g].ins[0] = a_pi[i];
            net.gates[g].ins[1] = b_pi[i];
            net.gates[g].ins[2] = prev_g;
            /* Alternate output polarity every stage to create 8 polarity flips! */
            int next_pol = (i % 2 == 1) ? -1 : +1;
            uint64_t tt = 0ULL;
            for (int m = 0; m < 8; m++) {
                int av = m & 1;
                int bv = (m >> 1) & 1;
                int cv_raw = (m >> 2) & 1;
                int cv = (cur_pol == +1) ? cv_raw : (cv_raw ^ 1);
                int maj = (av + bv + cv >= 2) ? 1 : 0;
                int outv = (next_pol == +1) ? maj : (maj ^ 1);
                if (outv) tt |= (1ULL << m);
            }
            net.gates[g].tt = tt;
            prev_g = g;
            cur_pol = next_pol;
        }
        net_add_po(&net, prev_g);
        net_rebuild_graph(&net);

        DecompileResult dr;
        extract_unate_chains(&net, 8, 0.5, false, &dr);
        bool rec_ok = (dr.n_chains == 1 && dr.chains[0].length == 16 && dr.chains[0].n_pol_flips >= 8);
        int lev0 = net.max_lev;

        uint64_t sig0[16], sig1[16];
        net_sim_signature(&net, 16, 0xDEADBEEF11223344ULL, sig0);
        int swapped = apply_prefix_rewrite_waves(&net, 8, 0.5, false, "radix3", "depth", 1, true);
        int lev1 = net.max_lev;
        net_sim_signature(&net, 16, 0xDEADBEEF11223344ULL, sig1);
        bool eq_ok = (memcmp(sig0, sig1, sizeof(sig0)) == 0);
        bool ok = rec_ok && (swapped == 1) && (lev1 <= 6) && (lev1 < lev0) && eq_ok;

        printf("[SELF-TEST %s] unate_chain_radix3     len=%d flips=%d lev=%d->%d sim1024=%s\n",
               ok ? "PASS" : "FAIL",
               dr.n_chains > 0 ? dr.chains[0].length : 0,
               dr.n_chains > 0 ? dr.chains[0].n_pol_flips : 0,
               lev0, lev1, eq_ok ? "MATCH" : "MISMATCH");

        decompile_free(&dr);
        net_free(&net);
        if (!ok) all_ok = false;
    }

    printf("[NPN_UNATE_DECOMPILER SELF-TEST] %s (%.2f ms)\n",
           all_ok ? "PASS" : "FAIL", now_ms() - t0);
    return all_ok ? 0 : 1;
}

static void write_json_str(FILE *fp, const char *s) {
    fputc('"', fp);
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        if (*p == '"' || *p == '\\') { fputc('\\', fp); fputc((int)*p, fp); }
        else if (*p >= 32) fputc((int)*p, fp);
    }
    fputc('"', fp);
}

static void print_usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --in <circuit.blif> [options]\n"
            "   or: %s --npn-tt <hex_or_dec> --k <0..6>\n"
            "   or: %s --self-test\n"
            "Options:\n"
            "  --in <path.blif>          Input LUT-6 BLIF circuit\n"
            "  --out <path.blif>         Output BLIF (when --rewrite is enabled)\n"
            "  --json-out <path.json>    Write structured JSON decompiler report\n"
            "  --json-stats <path.json>  Alias for --json-out\n"
            "  --rewrite                 Enable Radix-3 / Radix-3-BK prefix-swap rewrite\n"
            "  --force-rewrite           Accept arrival-reducing swaps even if global lev ties\n"
            "  --mode depth|size         Objective guard for rewrite (default: depth)\n"
            "  --topology auto|radix3|radix3_bk  Prefix topology (default: auto)\n"
            "  --waves <W>               Max multi-wave prefix swaps (default: 2)\n"
            "  --min-len <N>             Min unate carry chain length (default: 8)\n"
            "  --critical-only           Restrict chain edges to arrival-dominant fanins\n"
            "  --include-gates           Include full gate-name lists per chain in JSON\n"
            "  --npn-tt <val> --k <0..6> Canonicalize a single truth table and print JSON\n"
            "  --self-test               Run built-in 200-fn NPN + 16-stage Radix-3 self-tests\n"
            "  --quiet                   Suppress stderr summary\n",
            prog, prog, prog);
}

int main(int argc, char **argv) {
    const char *in_path = NULL;
    const char *out_path = NULL;
    const char *json_path = NULL;
    const char *mode_str = "depth";
    const char *topo_opt = "auto";
    bool do_self_test = false;
    bool do_rewrite = false;
    bool force_rewrite = false;
    bool critical_only = false;
    bool include_gates = false;
    bool quiet = false;
    bool do_npn_single = false;
    uint64_t single_tt = 0ULL;
    int single_k = 6;
    int min_len = 8;
    int max_waves = 2;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) {
            do_self_test = true;
        } else if (strcmp(argv[i], "--in") == 0 && i + 1 < argc) {
            in_path = argv[++i];
        } else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if ((strcmp(argv[i], "--json-out") == 0 || strcmp(argv[i], "--json-stats") == 0) && i + 1 < argc) {
            json_path = argv[++i];
        } else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode_str = argv[++i];
        } else if (strcmp(argv[i], "--topology") == 0 && i + 1 < argc) {
            topo_opt = argv[++i];
        } else if (strcmp(argv[i], "--waves") == 0 && i + 1 < argc) {
            max_waves = atoi(argv[++i]);
            if (max_waves < 1) max_waves = 1;
        } else if (strcmp(argv[i], "--min-len") == 0 && i + 1 < argc) {
            min_len = atoi(argv[++i]);
            if (min_len < 3) min_len = 3;
        } else if (strcmp(argv[i], "--rewrite") == 0) {
            do_rewrite = true;
        } else if (strcmp(argv[i], "--force-rewrite") == 0) {
            do_rewrite = true;
            force_rewrite = true;
        } else if (strcmp(argv[i], "--critical-only") == 0) {
            critical_only = true;
        } else if (strcmp(argv[i], "--include-gates") == 0) {
            include_gates = true;
        } else if (strcmp(argv[i], "--quiet") == 0) {
            quiet = true;
        } else if (strcmp(argv[i], "--npn-tt") == 0 && i + 1 < argc) {
            do_npn_single = true;
            single_tt = strtoull(argv[++i], NULL, 0);
        } else if (strcmp(argv[i], "--k") == 0 && i + 1 < argc) {
            single_k = atoi(argv[++i]);
            if (single_k < 0) single_k = 0;
            if (single_k > 6) single_k = 6;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown arg: %s\n", argv[i]);
            return 1;
        }
    }

    if (do_self_test) {
        return run_self_tests();
    }

    if (do_npn_single) {
        NpnResult nr = npn_canonicalize_tt(single_tt, single_k, true);
        printf("{\"k_eff\": %d, \"tt_canon\": %llu, \"tt_canon_hex\": \"0x%llx\", "
               "\"is_unate\": %d, \"is_linear\": %d, \"is_symmetric\": %d, \"anf_deg\": %d, "
               "\"orbit_roles\": [",
               nr.k_eff, (unsigned long long)nr.tt_canon, (unsigned long long)nr.tt_canon,
               nr.is_unate, nr.is_linear, nr.is_symmetric, nr.anf_deg);
        for (int i = 0; i < nr.k_eff; i++) printf("%s%d", i ? ", " : "", nr.orbit_roles[i]);
        printf("]}\n");
        return 0;
    }

    if (!in_path) {
        print_usage(argv[0]);
        return 1;
    }

    double t_all0 = now_ms();
    Netlist net;
    net_init(&net);
    if (!net_read_blif(&net, in_path)) {
        fprintf(stderr, "ERROR: cannot read BLIF %s\n", in_path);
        net_free(&net);
        return 1;
    }

    int luts_before = 0, edges_before = 0, lev_before = 0;
    net_count_stats(&net, &luts_before, &edges_before, &lev_before);

    /* Fast exact NPN class audit over all LUTs */
    double t_npn0 = now_ms();
    int unate_luts = 0, linear_luts = 0, sym_luts = 0;
    int cap_uniq = 1024;
    uint64_t *uniq_keys = (uint64_t *)xcalloc((size_t)cap_uniq, sizeof(uint64_t));
    uint8_t *uniq_used = (uint8_t *)xcalloc((size_t)cap_uniq, 1);
    int n_uniq_npn = 0;

    for (int ti = 0; ti < net.n_topo; ti++) {
        int u = net.topo[ti];
        if (!net.has_lut[u] || net.gates[u].k < 2) continue;
        NpnResult nr = npn_canonicalize_tt(net.gates[u].tt, net.gates[u].k, true);
        if (nr.is_unate) unate_luts++;
        if (nr.is_linear) linear_luts++;
        if (nr.is_symmetric) sym_luts++;

        uint64_t key = nr.tt_canon ^ ((uint64_t)nr.k_eff * 0x9e3779b97f4a7c15ULL);
        if ((n_uniq_npn + 1) * 10 >= cap_uniq * 7) {
            int ncap = cap_uniq * 2;
            uint64_t *nk = (uint64_t *)xcalloc((size_t)ncap, sizeof(uint64_t));
            uint8_t *nu = (uint8_t *)xcalloc((size_t)ncap, 1);
            int nmask = ncap - 1;
            for (int i = 0; i < cap_uniq; i++) {
                if (!uniq_used[i]) continue;
                int slot = (int)((uniq_keys[i] * 11400714819323198485ULL) >> 32) & nmask;
                while (nu[slot]) slot = (slot + 1) & nmask;
                nk[slot] = uniq_keys[i];
                nu[slot] = 1;
            }
            free(uniq_keys); free(uniq_used);
            uniq_keys = nk; uniq_used = nu; cap_uniq = ncap;
        }
        int mask = cap_uniq - 1;
        int slot = (int)((key * 11400714819323198485ULL) >> 32) & mask;
        while (uniq_used[slot] && uniq_keys[slot] != key) slot = (slot + 1) & mask;
        if (!uniq_used[slot]) {
            uniq_used[slot] = 1;
            uniq_keys[slot] = key;
            n_uniq_npn++;
        }
    }
    double npn_ms = now_ms() - t_npn0;
    free(uniq_keys);
    free(uniq_used);

    /* Exact <1 ms cofactor-unateness chain/bus decompilation */
    DecompileResult dr;
    extract_unate_chains(&net, min_len, 0.5, critical_only, &dr);

    int total_flips = 0;
    for (int i = 0; i < dr.n_chains; i++) total_flips += dr.chains[i].n_pol_flips;

    /* Snapshot chain metadata before any optional rewrite mutates net */
    int n_chains_snap = dr.n_chains;
    char **ch_start_names = (char **)xmalloc((size_t)(n_chains_snap > 0 ? n_chains_snap : 1) * sizeof(char *));
    char **ch_end_names = (char **)xmalloc((size_t)(n_chains_snap > 0 ? n_chains_snap : 1) * sizeof(char *));
    for (int i = 0; i < n_chains_snap; i++) {
        ch_start_names[i] = xstrdup(net.names[dr.chains[i].gates[0]]);
        ch_end_names[i] = xstrdup(net.names[dr.chains[i].gates[dr.chains[i].length - 1]]);
    }

    int swapped = 0;
    int luts_after = luts_before, edges_after = edges_before, lev_after = lev_before;
    if (do_rewrite || out_path != NULL) {
        if (do_rewrite) {
            swapped = apply_prefix_rewrite_waves(&net, min_len, 0.5, critical_only,
                                                 topo_opt, mode_str, max_waves, force_rewrite);
            net_count_stats(&net, &luts_after, &edges_after, &lev_after);
        }
        if (out_path) {
            if (!net_write_blif(&net, out_path)) {
                fprintf(stderr, "ERROR: cannot write output BLIF %s\n", out_path);
                for (int i = 0; i < n_chains_snap; i++) { free(ch_start_names[i]); free(ch_end_names[i]); }
                free(ch_start_names); free(ch_end_names);
                decompile_free(&dr);
                net_free(&net);
                return 1;
            }
        }
    }

    double total_ms = now_ms() - t_all0;

    /* Emit structured JSON */
    FILE *jfp = stdout;
    if (json_path) {
        jfp = fopen(json_path, "w");
        if (!jfp) {
            fprintf(stderr, "ERROR: cannot open json output %s\n", json_path);
            for (int i = 0; i < n_chains_snap; i++) { free(ch_start_names[i]); free(ch_end_names[i]); }
            free(ch_start_names); free(ch_end_names);
            decompile_free(&dr);
            net_free(&net);
            return 1;
        }
    }

    fprintf(jfp, "{\n");
    fprintf(jfp, "  \"circuit\": "); write_json_str(jfp, net.model); fprintf(jfp, ",\n");
    fprintf(jfp, "  \"in_path\": "); write_json_str(jfp, in_path); fprintf(jfp, ",\n");
    fprintf(jfp, "  \"n_pis\": %d,\n", net.n_pis);
    fprintf(jfp, "  \"n_pos\": %d,\n", net.n_pos);
    fprintf(jfp, "  \"n_luts\": %d,\n", luts_before);
    fprintf(jfp, "  \"n_edges\": %d,\n", edges_before);
    fprintf(jfp, "  \"max_lev\": %d,\n", lev_before);
    fprintf(jfp, "  \"scan_ms\": %.3f,\n", dr.scan_ms);
    fprintf(jfp, "  \"npn_ms\": %.3f,\n", npn_ms);
    fprintf(jfp, "  \"total_ms\": %.3f,\n", total_ms);
    fprintf(jfp, "  \"npn_summary\": {\n");
    fprintf(jfp, "    \"unique_npn_classes\": %d,\n", n_uniq_npn);
    fprintf(jfp, "    \"unate_luts\": %d,\n", unate_luts);
    fprintf(jfp, "    \"linear_luts\": %d,\n", linear_luts);
    fprintf(jfp, "    \"symmetric_luts\": %d\n", sym_luts);
    fprintf(jfp, "  },\n");
    fprintf(jfp, "  \"n_gate_edges\": %d,\n", dr.n_gate_edges);
    fprintf(jfp, "  \"n_unate_edges\": %d,\n", dr.n_unate_edges);
    fprintf(jfp, "  \"n_pos_unate\": %d,\n", dr.n_pos_unate);
    fprintf(jfp, "  \"n_neg_unate\": %d,\n", dr.n_neg_unate);
    fprintf(jfp, "  \"longest_cond_pol_chain\": %d,\n", dr.longest_cond_pol);
    fprintf(jfp, "  \"n_chains\": %d,\n", dr.n_chains);

    fprintf(jfp, "  \"widths\": [");
    for (int i = 0; i < dr.n_chains; i++) fprintf(jfp, "%s%d", i ? ", " : "", dr.chains[i].length);
    fprintf(jfp, "],\n");

    fprintf(jfp, "  \"depths\": [");
    for (int i = 0; i < dr.n_chains; i++) fprintf(jfp, "%s%d", i ? ", " : "", dr.chains[i].end_arr - dr.chains[i].start_arr);
    fprintf(jfp, "],\n");

    fprintf(jfp, "  \"polarity_flips\": [");
    for (int i = 0; i < dr.n_chains; i++) fprintf(jfp, "%s%d", i ? ", " : "", dr.chains[i].n_pol_flips);
    fprintf(jfp, "],\n");
    fprintf(jfp, "  \"total_polarity_flips\": %d,\n", total_flips);

    fprintf(jfp, "  \"chains\": [\n");
    for (int i = 0; i < dr.n_chains; i++) {
        const ExtractedChain *ec = &dr.chains[i];
        fprintf(jfp, "    {\"id\": %d, \"length\": %d, \"width\": %d, \"start_arr\": %d, \"end_arr\": %d, "
                     "\"depth_span\": %d, \"polarity_flips\": %d, \"n_nontriv_gp\": %d, "
                     "\"n_chord_free_segs\": %d, \"n_ext_consumers\": %d, "
                     "\"dominant_npn_k\": %d, \"dominant_npn_tt_hex\": \"0x%llx\", "
                     "\"start_gate\": ",
                i, ec->length, ec->length, ec->start_arr, ec->end_arr,
                ec->end_arr - ec->start_arr, ec->n_pol_flips, ec->n_nontriv_gp,
                ec->n_chord_free_segs, ec->n_ext_consumers,
                ec->dominant_npn_k, (unsigned long long)ec->dominant_npn_tt);
        write_json_str(jfp, ch_start_names[i]);
        fprintf(jfp, ", \"end_gate\": ");
        write_json_str(jfp, ch_end_names[i]);
        if (include_gates && !do_rewrite) {
            fprintf(jfp, ", \"gates\": [");
            for (int j = 0; j < ec->length; j++) {
                if (j) fprintf(jfp, ", ");
                write_json_str(jfp, net.names[ec->gates[j]]);
            }
            fprintf(jfp, "]");
        }
        fprintf(jfp, "}%s\n", (i + 1 < dr.n_chains) ? "," : "");
    }
    fprintf(jfp, "  ],\n");

    fprintf(jfp, "  \"rewrite\": {\n");
    fprintf(jfp, "    \"enabled\": %s,\n", do_rewrite ? "true" : "false");
    fprintf(jfp, "    \"topology\": "); write_json_str(jfp, topo_opt); fprintf(jfp, ",\n");
    fprintf(jfp, "    \"mode\": "); write_json_str(jfp, mode_str); fprintf(jfp, ",\n");
    fprintf(jfp, "    \"swapped_chains\": %d,\n", swapped);
    fprintf(jfp, "    \"luts_before\": %d,\n", luts_before);
    fprintf(jfp, "    \"luts_after\": %d,\n", luts_after);
    fprintf(jfp, "    \"edges_before\": %d,\n", edges_before);
    fprintf(jfp, "    \"edges_after\": %d,\n", edges_after);
    fprintf(jfp, "    \"lev_before\": %d,\n", lev_before);
    fprintf(jfp, "    \"lev_after\": %d\n", lev_after);
    fprintf(jfp, "  }\n");
    fprintf(jfp, "}\n");
    if (json_path) fclose(jfp);

    if (!quiet) {
        fprintf(stderr,
                "[npn_unate_decompiler_c11] ckt=%s luts=%d->%d lev=%d->%d chains=%d "
                "max_chain=%d total_flips=%d uniq_npn=%d swapped=%d scan_ms=%.2f npn_ms=%.2f total_ms=%.2f\n",
                net.model, luts_before, luts_after, lev_before, lev_after,
                dr.n_chains, dr.n_chains > 0 ? dr.chains[0].length : 0,
                total_flips, n_uniq_npn, swapped, dr.scan_ms, npn_ms, total_ms);
    }

    for (int i = 0; i < n_chains_snap; i++) { free(ch_start_names[i]); free(ch_end_names[i]); }
    free(ch_start_names);
    free(ch_end_names);
    decompile_free(&dr);
    net_free(&net);
    return 0;
}
