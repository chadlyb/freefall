#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static inline void eval_lut6_vec(int k, const uint64_t *in_p[6], uint64_t tt, int nw, uint64_t valid_w0, uint64_t *dst) {
    if (k == 0) {
        uint64_t v = (tt & 1ULL) ? ~0ULL : 0ULL;
        for (int w = 0; w < nw; w++) dst[w] = v;
        dst[0] &= valid_w0;
        return;
    }
    if (k == 1) {
        uint64_t m0 = (tt & 1ULL) ? ~0ULL : 0ULL;
        uint64_t m1 = ((tt >> 1) & 1ULL) ? ~0ULL : 0ULL;
        const uint64_t *p0 = in_p[0];
        for (int w = 0; w < nw; w++) dst[w] = (m0 & ~p0[w]) | (m1 & p0[w]);
        dst[0] &= valid_w0;
        return;
    }
    for (int w = 0; w < nw; w++) {
        uint64_t l0[32];
        int nh = 1 << (k - 1);
        uint64_t x0 = in_p[0][w], nx0 = ~x0;
        for (int m = 0; m < nh; m++) {
            uint64_t b0 = ((tt >> (2 * m))     & 1ULL) ? ~0ULL : 0ULL;
            uint64_t b1 = ((tt >> (2 * m + 1)) & 1ULL) ? ~0ULL : 0ULL;
            l0[m] = (b0 & nx0) | (b1 & x0);
        }
        int cur = nh;
        for (int j = 1; j < k; j++) {
            uint64_t xj = in_p[j][w], nxj = ~xj;
            int nxt = cur >> 1;
            for (int m = 0; m < nxt; m++) l0[m] = (l0[2 * m] & nxj) | (l0[2 * m + 1] & xj);
            cur = nxt;
        }
        dst[w] = l0[0];
    }
    dst[0] &= valid_w0;
}

static void init_input_basis(int K, int nw, uint64_t *buf) {
    static const uint64_t B6[6] = {
        0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL, 0xF0F0F0F0F0F0F0F0ULL,
        0xFF00FF00FF00FF00ULL, 0xFFFF0000FFFF0000ULL, 0xFFFFFFFF00000000ULL
    };
    uint64_t vw0 = (K >= 6) ? ~0ULL : ((1ULL << (1 << K)) - 1ULL);
    for (int j = 0; j < K; j++) {
        uint64_t *dst = buf + (size_t)j * nw;
        if (j < 6) {
            for (int w = 0; w < nw; w++) dst[w] = B6[j];
            dst[0] &= vw0;
        } else {
            int bit = j - 6;
            for (int w = 0; w < nw; w++) dst[w] = ((w >> bit) & 1) ? ~0ULL : 0ULL;
        }
    }
}

/* 100%-SOUND ZERO-SAT EXACT LOCAL RECONVERGENT-DIAMOND ODC (W <= 14)!
   Inputs:
     W: total external inputs X_d to the diamond (2 <= W <= 14).
        Indices 0..k_v-1 are the fanins of target node v!
     v_loc: local index (= W) of target node v.
     n_win: number of downstream TFO diamond nodes (local indices W+1 .. W+n_win).
     fk/fi/tt: LUT definitions of v (index 0) and win (indices 1..n_win).
     n_esc, esc_loc: local indices of escape outputs of the diamond.
   Computes exact 64-bit observability care mask on v fanins (0..k_v-1):
     bit alpha is 1 iff there exists SOME assignment to remaining diamond inputs
     where flipping v changes at least one escape output! */
uint64_t trackA_exact_local_reconv_odc64(
    int W,
    int k_v,
    int n_win,
    const int *fk,      /* [1 + n_win] */
    const int *fi,      /* [(1 + n_win) * 6] */
    const uint64_t *tt, /* [1 + n_win] */
    int n_esc,
    const int *esc_loc
) {
    if (W < 2 || W > 14 || k_v < 1 || k_v > 6 || n_esc <= 0) {
        return (k_v == 6) ? ~0ULL : ((1ULL << (1 << k_v)) - 1ULL);
    }
    int nw = (W >= 6) ? (1 << (W - 6)) : 1;
    uint64_t vw0 = (W >= 6) ? ~0ULL : ((1ULL << (1 << W)) - 1ULL);
    int tot = W + 1 + n_win;
    uint64_t *bufA = (uint64_t *)calloc((size_t)tot * nw, sizeof(uint64_t));
    uint64_t *bufB = (uint64_t *)calloc((size_t)tot * nw, sizeof(uint64_t));
    if (!bufA || !bufB) { free(bufA); free(bufB); return ~0ULL; }

    init_input_basis(W, nw, bufA);
    memcpy(bufB, bufA, (size_t)W * nw * sizeof(uint64_t));

    /* Evaluate v normally in bufA, and INVERTED in bufB */
    const uint64_t *inp[6];
    for (int j = 0; j < fk[0]; j++) inp[j] = bufA + (size_t)fi[j] * nw;
    eval_lut6_vec(fk[0], inp, tt[0], nw, vw0, bufA + (size_t)W * nw);
    for (int w = 0; w < nw; w++) bufB[(size_t)W * nw + w] = (~bufA[(size_t)W * nw + w]);
    bufB[(size_t)W * nw] &= vw0;

    /* Evaluate diamond TFO nodes in both bufA and bufB */
    for (int i = 1; i <= n_win; i++) {
        int k = fk[i];
        const int *f = fi + i * 6;
        for (int j = 0; j < k; j++) inp[j] = bufA + (size_t)f[j] * nw;
        eval_lut6_vec(k, inp, tt[i], nw, vw0, bufA + (size_t)(W + i) * nw);
        for (int j = 0; j < k; j++) inp[j] = bufB + (size_t)f[j] * nw;
        eval_lut6_vec(k, inp, tt[i], nw, vw0, bufB + (size_t)(W + i) * nw);
    }

    /* Project OR_{e in esc} (bufA[e] ^ bufB[e]) onto the first k_v bits (0..k_v-1)!
       Because inputs 0..k_v-1 are the LOWEST k_v bits of x in 0..2^W-1,
       every 64-bit word holds 64 consecutive values of x, so bits (0..k_v-1) are simply
       folded inside each 64-bit word by ORing all words together and folding 64 -> 2^k_v! */
    uint64_t diff_or = 0ULL;
    for (int w = 0; w < nw; w++) {
        uint64_t d = 0ULL;
        for (int e = 0; e < n_esc; e++) {
            int el = esc_loc[e];
            d |= (bufA[(size_t)el * nw + w] ^ bufB[(size_t)el * nw + w]);
        }
        diff_or |= d;
    }
    free(bufA); free(bufB);

    /* Fold 64 bits down to 2^k_v bits */
    int n_a = 1 << k_v;
    if (k_v == 6) return diff_or;
    uint64_t care = 0ULL;
    uint64_t mask = (1ULL << n_a) - 1ULL;
    for (int s = 0; s < 64; s += n_a) {
        care |= (diff_or >> s) & mask;
    }
    return care;
}

/* Compute exact 2^K SDC bitmask for a box cut X (K <= 12) from a local backward cone of leaves (L <= 14)! */
void trackA_exact_box_sdc(
    int L, int K,
    int n_int,
    const int *fk, const int *fi, const uint64_t *tt,
    const int *x_loc, /* [K] local indices of box cut wires */
    uint64_t *out_sdc /* [max(1, (1<<K)/64)] */
) {
    int nw_K = (K >= 6) ? (1 << (K - 6)) : 1;
    memset(out_sdc, 0, (size_t)nw_K * sizeof(uint64_t));
    if (L < 1 || L > 14 || K < 1 || K > 12) {
        memset(out_sdc, 0xFF, (size_t)nw_K * sizeof(uint64_t));
        if (K < 6) out_sdc[0] = (1ULL << (1 << K)) - 1ULL;
        return;
    }
    int nw_L = (L >= 6) ? (1 << (L - 6)) : 1;
    uint64_t vw0 = (L >= 6) ? ~0ULL : ((1ULL << (1 << L)) - 1ULL);
    int tot = L + n_int;
    uint64_t *buf = (uint64_t *)calloc((size_t)tot * nw_L, sizeof(uint64_t));
    if (!buf) { memset(out_sdc, 0xFF, (size_t)nw_K * sizeof(uint64_t)); return; }
    init_input_basis(L, nw_L, buf);
    const uint64_t *inp[6];
    for (int i = 0; i < n_int; i++) {
        int k = fk[i];
        const int *f = fi + i * 6;
        for (int j = 0; j < k; j++) inp[j] = buf + (size_t)f[j] * nw_L;
        eval_lut6_vec(k, inp, tt[i], nw_L, vw0, buf + (size_t)(L + i) * nw_L);
    }
    int n_pts = 1 << L;
    for (int x = 0; x < n_pts; x++) {
        int w = x >> 6, b = x & 63;
        int pat = 0;
        for (int j = 0; j < K; j++) {
            pat |= (int)(((buf[(size_t)x_loc[j] * nw_L + w] >> b) & 1ULL) << j);
        }
        out_sdc[pat >> 6] |= (1ULL << (pat & 63));
    }
    free(buf);
}

/* Exact 2-coloring & 4-coloring returning vertex colors col[64] */
static int exact_2color(int n_v, const uint64_t adj[64], int col[64]) {
    uint64_t vis = 0ULL, col1 = 0ULL;
    for (int i = 0; i < n_v; i++) { if ((adj[i] >> i) & 1ULL) return 0; col[i] = 0; }
    for (int r = 0; r < n_v; r++) {
        uint64_t rb = 1ULL << r;
        if ((vis & rb) || !adj[r]) { vis |= rb; continue; }
        vis |= rb;
        uint64_t q = rb;
        while (q) {
            int u = __builtin_ctzll(q); q &= q - 1ULL;
            int cu = (int)((col1 >> u) & 1ULL);
            uint64_t nbrs = adj[u], seen = nbrs & vis;
            if (cu) { if (seen & col1) return 0; }
            else    { if (seen & ~col1) return 0; }
            uint64_t unv = nbrs & ~vis;
            if (unv) { vis |= unv; if (!cu) col1 |= unv; q |= unv; }
        }
    }
    for (int i = 0; i < n_v; i++) col[i] = (int)((col1 >> i) & 1ULL);
    return 1;
}

typedef struct { int n_v; const uint64_t *adj; int col[64]; int steps; } C4;
static int c4_dfs(C4 *ctx, uint64_t uncol, int used) {
    if (!uncol) return 1;
    if (++ctx->steps > 4000) return 0;
    int best = -1, best_sat = -1, best_deg = -1, bm = 0;
    uint64_t t = uncol;
    while (t) {
        int v = __builtin_ctzll(t); t &= t - 1ULL;
        uint64_t cn = ctx->adj[v] & ~uncol;
        int cm = 0;
        while (cn) { int w = __builtin_ctzll(cn); cn &= cn - 1ULL; cm |= (1 << ctx->col[w]); }
        int sat = __builtin_popcount((unsigned)cm);
        if (sat >= 4) return 0;
        int deg = __builtin_popcountll(ctx->adj[v] & uncol);
        if (sat > best_sat || (sat == best_sat && deg > best_deg)) {
            best_sat = sat; best_deg = deg; best = v; bm = cm;
            if (sat == 3) break;
        }
    }
    int lim = (used < 4) ? (used + 1) : 4;
    for (int c = 0; c < lim; c++) {
        if ((bm >> c) & 1) continue;
        ctx->col[best] = c;
        if (c4_dfs(ctx, uncol & ~(1ULL << best), (c == used) ? (used + 1) : used)) return 1;
    }
    ctx->col[best] = -1;
    return 0;
}
static int exact_4color(int n_v, const uint64_t adj[64], int col[64]) {
    uint64_t act = 0ULL;
    for (int i = 0; i < n_v; i++) {
        if ((adj[i] >> i) & 1ULL) return 0;
        col[i] = 0;
        if (adj[i]) act |= (1ULL << i);
    }
    C4 ctx; ctx.n_v = n_v; ctx.adj = adj; ctx.steps = 0;
    for (int i = 0; i < 64; i++) ctx.col[i] = 0;
    if (!c4_dfs(&ctx, act, 0)) return 0;
    memcpy(col, ctx.col, 64 * sizeof(int));
    return 1;
}

static int care_essential_support(int K, const uint64_t *tt, const uint64_t *sdc) {
    int nw = (K >= 6) ? (1 << (K - 6)) : 1;
    uint64_t cur0[64], cur1[64];
    for (int w = 0; w < nw; w++) {
        cur1[w] = tt[w] & sdc[w];
        cur0[w] = (~tt[w]) & sdc[w];
    }
    int kept = (1 << K) - 1;
    int n_pts = 1 << K;
    for (int v = 0; v < K; v++) {
        int step = 1 << v;
        int conf = 0;
        for (int x = 0; x < n_pts && !conf; x++) {
            if (x & step) continue;
            int y = x | step;
            int x0 = (int)((cur0[x >> 6] >> (x & 63)) & 1ULL);
            int x1 = (int)((cur1[x >> 6] >> (x & 63)) & 1ULL);
            int y0 = (int)((cur0[y >> 6] >> (y & 63)) & 1ULL);
            int y1 = (int)((cur1[y >> 6] >> (y & 63)) & 1ULL);
            if ((x0 && y1) || (x1 && y0)) conf = 1;
        }
        if (!conf) {
            kept &= ~(1 << v);
            for (int x = 0; x < n_pts; x++) {
                if (x & step) continue;
                int y = x | step;
                int m0 = ((cur0[x >> 6] >> (x & 63)) & 1ULL) | ((cur0[y >> 6] >> (y & 63)) & 1ULL);
                int m1 = ((cur1[x >> 6] >> (x & 63)) & 1ULL) | ((cur1[y >> 6] >> (y & 63)) & 1ULL);
                if (m0) { cur0[x >> 6] |= (1ULL << (x & 63)); cur0[y >> 6] |= (1ULL << (y & 63)); }
                if (m1) { cur1[x >> 6] |= (1ULL << (x & 63)); cur1[y >> 6] |= (1ULL << (y & 63)); }
            }
        }
    }
    return kept;
}

/* Full synthesizing Non-Disjoint + Zero-SAT-SDC exact box solver (K <= 12, M <= 6)!
   Respects arrival times when enforce_depth == 1 (in_arr[K], out_req[M]).
   Emits exact LUT netlist:
     - out_n_enc encoders (indices K .. K+n_enc-1), each with k, ins[6], tt
     - M outputs (each either direct wire/const or 1 synthesized LUT on encoders + B_m)
   Returns 1 if strictly fewer LUTs (< old_luts) AND depth-legal! */
int trackA_synth_box_nondisjoint_sdc(
    int K, int M, int old_luts,
    const uint64_t *all_tt, /* [M * nw] */
    const uint64_t *sdc,    /* [nw], NULL -> all 1s */
    int enforce_depth,
    const int *in_arr,      /* [K] */
    const int *out_req,     /* [M] */
    int *out_n_luts,
    int *out_n_enc,
    int *out_enc_k,         /* [2] */
    int *out_enc_ins,       /* [2 * 6] */
    uint64_t *out_enc_tt,   /* [2] */
    int *out_y_k,           /* [M] */
    int *out_y_ins,         /* [M * 6] (0..K-1 = cut, K..K+b-1 = enc) */
    uint64_t *out_y_tt      /* [M] */
) {
    if (K < 2 || K > 12 || M < 1 || M > 6) return 0;
    int nw = (K >= 6) ? (1 << (K - 6)) : 1;
    uint64_t full_sdc[64];
    if (sdc) {
        memcpy(full_sdc, sdc, (size_t)nw * sizeof(uint64_t));
    } else {
        for (int w = 0; w < nw; w++) full_sdc[w] = ~0ULL;
        if (K < 6) full_sdc[0] = (1ULL << (1 << K)) - 1ULL;
    }

    int supp[6], supp_cnt[6];
    int direct_luts = 0;
    int need_m[6], n_need = 0;
    int n_pts = 1 << K;
    for (int m = 0; m < M; m++) {
        supp[m] = care_essential_support(K, all_tt + (size_t)m * nw, full_sdc);
        supp_cnt[m] = __builtin_popcount((unsigned)supp[m]);
        int ok_direct = (supp_cnt[m] <= 6);
        if (ok_direct && enforce_depth && supp_cnt[m] >= 2) {
            for (int v = 0; v < K; v++) if (((supp[m] >> v) & 1) && in_arr[v] + 1 > out_req[m]) ok_direct = 0;
        }
        if (ok_direct && enforce_depth && supp_cnt[m] == 1) {
            for (int v = 0; v < K; v++) if (((supp[m] >> v) & 1) && in_arr[v] > out_req[m]) ok_direct = 0;
        }
        if (ok_direct) {
            if (supp_cnt[m] >= 2) direct_luts++;
        } else {
            need_m[n_need++] = m;
        }
    }

    /* Case 0: All outputs fit directly in <= 6 pins! */
    if (n_need == 0 && direct_luts < old_luts) {
        *out_n_luts = direct_luts;
        *out_n_enc = 0;
        for (int m = 0; m < M; m++) {
            int sc = supp_cnt[m];
            int pins[6], p = 0;
            for (int v = 0; v < K; v++) if ((supp[m] >> v) & 1) pins[p++] = v;
            uint64_t gtt = 0ULL;
            const uint64_t *ttm = all_tt + (size_t)m * nw;
            for (int x = 0; x < n_pts; x++) {
                if (!((full_sdc[x >> 6] >> (x & 63)) & 1ULL)) continue;
                int idx = 0;
                for (int j = 0; j < sc; j++) idx |= (((x >> pins[j]) & 1) << j);
                if ((ttm[x >> 6] >> (x & 63)) & 1ULL) gtt |= (1ULL << idx);
            }
            out_y_k[m] = sc;
            for (int j = 0; j < 6; j++) out_y_ins[m * 6 + j] = (j < sc) ? pins[j] : 0;
            out_y_tt[m] = gtt;
        }
        return 1;
    }

    if (n_need == 0 || K < 7) return 0;

    /* Helper: synthesize direct outputs cleanly when a solution is found */
    int best_luts = old_luts;
    int found = 0;

    int na = 6;
    int a_comb[6] = {0, 1, 2, 3, 4, 5};
    while (1) {
        int mask_A = 0;
        int max_a_arr = 0;
        for (int j = 0; j < na; j++) {
            mask_A |= (1 << a_comb[j]);
            if (in_arr[a_comb[j]] > max_a_arr) max_a_arr = in_arr[a_comb[j]];
        }
        int enc_arr = max_a_arr + 1;

        for (int b = 1; b <= 2; b++) {
            int tot_luts = direct_luts + n_need + b;
            if (tot_luts >= best_luts) continue;
            int max_nb = 6 - b;
            int feas = 1;
            int B_m[6][6], nb_m[6];
            for (int ii = 0; ii < n_need; ii++) {
                int m = need_m[ii];
                if (enforce_depth && enc_arr + 1 > out_req[m]) { feas = 0; break; }
                int rem = supp[m] & ~mask_A;
                int rc = __builtin_popcount((unsigned)rem);
                if (rc > max_nb) { feas = 0; break; }
                int p = 0;
                for (int v = 0; v < K; v++) {
                    if ((rem >> v) & 1) {
                        if (enforce_depth && in_arr[v] + 1 > out_req[m]) { feas = 0; break; }
                        B_m[ii][p++] = v;
                    }
                }
                if (!feas) break;
                nb_m[ii] = p;
            }
            if (!feas) continue;

            uint64_t adj_joint[64];
            memset(adj_joint, 0, sizeof(adj_joint));
            int ok = 1;
            for (int ii = 0; ii < n_need; ii++) {
                int m = need_m[ii];
                const uint64_t *ttm = all_tt + (size_t)m * nw;
                int nb = nb_m[ii];
                int n_b = 1 << nb;
                uint64_t col0[64], col1[64], adj_m[64];
                memset(col0, 0, (size_t)n_b * sizeof(uint64_t));
                memset(col1, 0, (size_t)n_b * sizeof(uint64_t));
                memset(adj_m, 0, sizeof(adj_m));
                for (int x = 0; x < n_pts; x++) {
                    if (!((full_sdc[x >> 6] >> (x & 63)) & 1ULL)) continue;
                    int a = 0;
                    for (int j = 0; j < na; j++) a |= (((x >> a_comb[j]) & 1) << j);
                    int bv = 0;
                    for (int j = 0; j < nb; j++) bv |= (((x >> B_m[ii][j]) & 1) << j);
                    if ((ttm[x >> 6] >> (x & 63)) & 1ULL) col1[bv] |= (1ULL << a);
                    else                                  col0[bv] |= (1ULL << a);
                }
                for (int bv = 0; bv < n_b; bv++) {
                    uint64_t m0 = col0[bv], m1 = col1[bv];
                    if (m0 & m1) { ok = 0; break; }
                    if (!m0 || !m1) continue;
                    uint64_t t = m0; while (t) { int a = __builtin_ctzll(t); adj_m[a] |= m1; t &= t - 1ULL; }
                    t = m1; while (t) { int a = __builtin_ctzll(t); adj_m[a] |= m0; t &= t - 1ULL; }
                }
                if (!ok) break;

                /* Pack dark pins of output m with overlap vars from A! */
                int free_i = max_nb - nb;
                int used_ov = 0;
                for (int st = 0; st < free_i; st++) {
                    int best_j = -1, best_rem = 1000000, cur_e = 0;
                    for (int u = 0; u < 64; u++) cur_e += __builtin_popcountll(adj_m[u]);
                    if (cur_e == 0) break;
                    for (int j = 0; j < na; j++) {
                        if ((used_ov >> j) & 1) continue;
                        if (!((supp[m] >> a_comb[j]) & 1)) continue;
                        if (enforce_depth && in_arr[a_comb[j]] + 1 > out_req[m]) continue;
                        uint64_t bm = 0ULL;
                        for (int u = 0; u < 64; u++) if ((u >> j) & 1) bm |= (1ULL << u);
                        uint64_t nbm = ~bm;
                        int re = 0;
                        for (int u = 0; u < 64; u++) {
                            uint64_t keep = ((u >> j) & 1) ? bm : nbm;
                            re += __builtin_popcountll(adj_m[u] & keep);
                        }
                        if (re < best_rem) { best_rem = re; best_j = j; }
                    }
                    if (best_j < 0 || best_rem == cur_e) break;
                    used_ov |= (1 << best_j);
                    B_m[ii][nb_m[ii]++] = a_comb[best_j];
                    uint64_t bm = 0ULL;
                    for (int u = 0; u < 64; u++) if ((u >> best_j) & 1) bm |= (1ULL << u);
                    uint64_t nbm = ~bm;
                    for (int u = 0; u < 64; u++) {
                        uint64_t keep = ((u >> best_j) & 1) ? bm : nbm;
                        adj_m[u] &= keep;
                    }
                }
                for (int u = 0; u < 64; u++) adj_joint[u] |= adj_m[u];
            }
            if (!ok) continue;

            int col[64];
            int sat = (b == 1) ? exact_2color(64, adj_joint, col) : exact_4color(64, adj_joint, col);
            if (!sat) continue;

            /* Verify & synthesize exact output LUTs! */
            int tmp_yk[6], tmp_yins[36];
            uint64_t tmp_ytt[6];
            int all_valid = 1;
            for (int m = 0; m < M; m++) {
                const uint64_t *ttm = all_tt + (size_t)m * nw;
                int is_need = -1;
                for (int ii = 0; ii < n_need; ii++) if (need_m[ii] == m) { is_need = ii; break; }
                if (is_need < 0) {
                    int sc = supp_cnt[m], pins[6], p = 0;
                    for (int v = 0; v < K; v++) if ((supp[m] >> v) & 1) pins[p++] = v;
                    uint64_t gtt = 0ULL, gseen = 0ULL;
                    for (int x = 0; x < n_pts; x++) {
                        if (!((full_sdc[x >> 6] >> (x & 63)) & 1ULL)) continue;
                        int idx = 0;
                        for (int j = 0; j < sc; j++) idx |= (((x >> pins[j]) & 1) << j);
                        int bit = (int)((ttm[x >> 6] >> (x & 63)) & 1ULL);
                        if ((gseen >> idx) & 1ULL) { if (((int)((gtt >> idx) & 1ULL)) != bit) { all_valid = 0; break; } }
                        else { gseen |= (1ULL << idx); if (bit) gtt |= (1ULL << idx); }
                    }
                    tmp_yk[m] = sc;
                    for (int j = 0; j < 6; j++) tmp_yins[m * 6 + j] = (j < sc) ? pins[j] : 0;
                    tmp_ytt[m] = gtt;
                } else {
                    int nb = nb_m[is_need];
                    int tk = b + nb;
                    uint64_t gtt = 0ULL, gseen = 0ULL;
                    for (int x = 0; x < n_pts; x++) {
                        if (!((full_sdc[x >> 6] >> (x & 63)) & 1ULL)) continue;
                        int a = 0;
                        for (int j = 0; j < na; j++) a |= (((x >> a_comb[j]) & 1) << j);
                        int idx = col[a];
                        for (int j = 0; j < nb; j++) idx |= (((x >> B_m[is_need][j]) & 1) << (b + j));
                        int bit = (int)((ttm[x >> 6] >> (x & 63)) & 1ULL);
                        if ((gseen >> idx) & 1ULL) { if (((int)((gtt >> idx) & 1ULL)) != bit) { all_valid = 0; break; } }
                        else { gseen |= (1ULL << idx); if (bit) gtt |= (1ULL << idx); }
                    }
                    tmp_yk[m] = tk;
                    for (int j = 0; j < b; j++) tmp_yins[m * 6 + j] = K + j;
                    for (int j = 0; j < nb; j++) tmp_yins[m * 6 + b + j] = B_m[is_need][j];
                    for (int j = tk; j < 6; j++) tmp_yins[m * 6 + j] = 0;
                    tmp_ytt[m] = gtt;
                }
                if (!all_valid) break;
            }
            if (all_valid) {
                best_luts = tot_luts;
                found = 1;
                *out_n_luts = tot_luts;
                *out_n_enc = b;
                for (int e = 0; e < b; e++) {
                    uint64_t ett = 0ULL;
                    for (int a = 0; a < 64; a++) if ((col[a] >> e) & 1) ett |= (1ULL << a);
                    out_enc_k[e] = na;
                    for (int j = 0; j < 6; j++) out_enc_ins[e * 6 + j] = a_comb[j];
                    out_enc_tt[e] = ett;
                }
                memcpy(out_y_k, tmp_yk, (size_t)M * sizeof(int));
                memcpy(out_y_ins, tmp_yins, (size_t)M * 6 * sizeof(int));
                memcpy(out_y_tt, tmp_ytt, (size_t)M * sizeof(uint64_t));
            }
        }

        int i = na - 1;
        while (i >= 0 && a_comb[i] == K - na + i) i--;
        if (i < 0) break;
        a_comb[i]++;
        for (int j = i + 1; j < na; j++) a_comb[j] = a_comb[j - 1] + 1;
    }
    return found;
}
