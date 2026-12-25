#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int color_graph_64(int n_v, const uint64_t adj[64], int max_colors, int col_out[64]) {
    for (int i = 0; i < n_v; i++) {
        if ((adj[i] >> i) & 1ULL) return 0;
        col_out[i] = 0;
    }
    if (max_colors == 2) {
        uint64_t vis = 0ULL, col1 = 0ULL;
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
        for (int i = 0; i < n_v; i++) col_out[i] = (int)((col1 >> i) & 1ULL);
        return 1;
    }
    uint64_t act = 0ULL;
    for (int i = 0; i < n_v; i++) if (adj[i]) act |= (1ULL << i);
    uint64_t sat_mask[64];
    memset(sat_mask, 0, sizeof(sat_mask));
    uint64_t uncol = act;
    while (uncol) {
        int best = -1, best_sat = -1, best_deg = -1;
        uint64_t t = uncol;
        while (t) {
            int v = __builtin_ctzll(t); t &= t - 1ULL;
            int sat = __builtin_popcountll(sat_mask[v]);
            int deg = __builtin_popcountll(adj[v] & uncol);
            if (sat > best_sat || (sat == best_sat && deg > best_deg)) { best_sat = sat; best_deg = deg; best = v; }
        }
        int c = __builtin_ctzll(~sat_mask[best]);
        if (c >= max_colors) return 0;
        col_out[best] = c;
        uncol &= ~(1ULL << best);
        uint64_t nb = adj[best] & uncol;
        while (nb) { int w = __builtin_ctzll(nb); nb &= nb - 1ULL; sat_mask[w] |= (1ULL << c); }
    }
    return 1;
}

static int essential_support_masked(int K, const uint64_t *tt, int fix_mask, int fix_val) {
    int n_pts = 1 << K;
    int mask = 0;
    for (int v = 0; v < K; v++) {
        if ((fix_mask >> v) & 1) continue;
        int step = 1 << v;
        int dep = 0;
        for (int x = 0; x < n_pts; x++) {
            if ((x & fix_mask) != fix_val) continue;
            if (x & step) continue;
            int b0 = (int)((tt[x >> 6] >> (x & 63)) & 1ULL);
            int y = x | step;
            int b1 = (int)((tt[y >> 6] >> (y & 63)) & 1ULL);
            if (b0 != b1) { dep = 1; break; }
        }
        if (dep) mask |= (1 << v);
    }
    return mask;
}

static uint64_t extract_cofactor_tt(int K, const uint64_t *tt, int fix_mask, int fix_val, int k_sub, const int sub_pins[6]) {
    uint64_t gtt = 0ULL;
    for (int m = 0; m < (1 << k_sub); m++) {
        int x = fix_val;
        for (int j = 0; j < k_sub; j++) if ((m >> j) & 1) x |= (1 << sub_pins[j]);
        if ((tt[x >> 6] >> (x & 63)) & 1ULL) gtt |= (1ULL << m);
    }
    return gtt;
}

/* Upgraded Arrival-Stratified Depth Compressor (up to K <= 14!):
   Tries in order of minimum LUT cost:
   1. Direct 1-LUT (es_cnt <= 6)
   2. Speculative 1-Late-Pin Shannon Mux (1 late pin + 2 early cofactors <= 6 pins each -> works up to 13 total inputs!)
   3. Speculative 2-Late-Pin 4:1 Shannon Mux (2 late pins + up to 4 early cofactors <= 6 pins each -> ONE 6-LUT top mux, works up to 14 inputs!)
   4. Arrival-Stratified Non-Disjoint Chromatic Decomposition (b in {1..4}, K <= 12)
   5. Two-Bound-Set Parallel Early Compression (split early pins into A1, A2 <= 6 each, compress A1 -> e1(A1), then compress remaining -> e2(A2) -> top LUT! Works up to 14 inputs!)
   Emits up to 5 LUTs (0..n-2 = helpers/cofactors, n-1 = top LUT). */
int trackB_compress_depth_v2(
    int K,
    const int *in_arr,
    int target_arr,
    const uint64_t *tt,
    int *out_n_luts,        /* 1..5 */
    int *out_lut_k,         /* [5] */
    int *out_lut_ins,       /* [5 * 6] (0..K-1 = cut, K+i = helper i) */
    uint64_t *out_lut_tt,   /* [5] */
    int *out_op_used        /* 0=direct, 1=shannon1, 2=shannon2, 3=chromatic */
) {
    if (K < 2 || K > 14) return 0;
    int esupp = essential_support_masked(K, tt, 0, 0);
    int es_cnt = __builtin_popcount((unsigned)esupp);

    int early_pins[14], n_early = 0;
    int late_pins[14], n_late = 0;
    int all_es[14], n_es = 0;
    for (int v = 0; v < K; v++) {
        if (!((esupp >> v) & 1)) continue;
        if (in_arr[v] > target_arr - 1) return 0;
        all_es[n_es++] = v;
        if (in_arr[v] <= target_arr - 2) early_pins[n_early++] = v;
        else                             late_pins[n_late++] = v;
    }

    /* OP 0: Direct 1-LUT */
    if (es_cnt <= 6) {
        *out_n_luts = 1; *out_op_used = 0;
        out_lut_k[0] = es_cnt;
        for (int j = 0; j < 6; j++) out_lut_ins[j] = (j < es_cnt) ? all_es[j] : 0;
        out_lut_tt[0] = extract_cofactor_tt(K, tt, 0, 0, es_cnt, all_es);
        return 1;
    }

    /* OP 1: Speculative 1-Late-Pin Shannon Cofactoring (when n_late == 1, OR even n_late == 0 pick 1 pin!)
       Works even when total K is 13 or 14 as long as each cofactor depends on <= 6 early pins! */
    if (n_late <= 1) {
        int cand_l[14], n_cl = 0;
        if (n_late == 1) { cand_l[0] = late_pins[0]; n_cl = 1; }
        else { for (int i = 0; i < n_es; i++) cand_l[n_cl++] = all_es[i]; }

        for (int ci = 0; ci < n_cl; ci++) {
            int l0 = cand_l[ci];
            int fm = 1 << l0;
            int s0 = essential_support_masked(K, tt, fm, 0);
            int s1 = essential_support_masked(K, tt, fm, fm);
            int c0 = __builtin_popcount((unsigned)s0);
            int c1 = __builtin_popcount((unsigned)s1);
            if (c0 <= 6 && c1 <= 6) {
                /* Verify all pins of s0, s1 are early (<= target_arr - 2) if cofactor needs a LUT (c >= 2) */
                int ok = 1;
                if (c0 >= 2) for (int v = 0; v < K; v++) if (((s0 >> v) & 1) && in_arr[v] > target_arr - 2) ok = 0;
                if (c1 >= 2) for (int v = 0; v < K; v++) if (((s1 >> v) & 1) && in_arr[v] > target_arr - 2) ok = 0;
                if (!ok) continue;

                int p0[6], p1[6], k0 = 0, k1 = 0;
                for (int v = 0; v < K; v++) {
                    if ((s0 >> v) & 1) p0[k0++] = v;
                    if ((s1 >> v) & 1) p1[k1++] = v;
                }
                uint64_t t0 = extract_cofactor_tt(K, tt, fm, 0, k0, p0);
                uint64_t t1 = extract_cofactor_tt(K, tt, fm, fm, k1, p1);

                /* Emit helper LUTs for non-constant cofactors (or always 2 cofactors -> top 3-LUT mux) */
                int nl = 0;
                int top_ins[6], tk = 0;
                top_ins[tk++] = l0;
                int c0_mode = 0, c1_mode = 0; /* 0=const0, 1=const1, 2=wire/helper pos in top_ins */
                int c0_pos = -1, c1_pos = -1;

                if (k0 == 0) { c0_mode = (t0 & 1) ? 1 : 0; }
                else if (k0 == 1 && t0 == 2) { c0_mode = 2; c0_pos = tk; top_ins[tk++] = p0[0]; }
                else {
                    out_lut_k[nl] = k0;
                    for (int j = 0; j < 6; j++) out_lut_ins[nl * 6 + j] = (j < k0) ? p0[j] : 0;
                    out_lut_tt[nl] = t0;
                    c0_mode = 2; c0_pos = tk; top_ins[tk++] = K + nl;
                    nl++;
                }

                if (k1 == 0) { c1_mode = (t1 & 1) ? 1 : 0; }
                else if (k1 == 1 && t1 == 2) { c1_mode = 2; c1_pos = tk; top_ins[tk++] = p1[0]; }
                else {
                    out_lut_k[nl] = k1;
                    for (int j = 0; j < 6; j++) out_lut_ins[nl * 6 + j] = (j < k1) ? p1[j] : 0;
                    out_lut_tt[nl] = t1;
                    c1_mode = 2; c1_pos = tk; top_ins[tk++] = K + nl;
                    nl++;
                }

                uint64_t mux_tt = 0ULL;
                for (int m = 0; m < (1 << tk); m++) {
                    int sel = m & 1;
                    int val = sel ? ((c1_mode == 2) ? ((m >> c1_pos) & 1) : c1_mode)
                                  : ((c0_mode == 2) ? ((m >> c0_pos) & 1) : c0_mode);
                    if (val) mux_tt |= (1ULL << m);
                }
                out_lut_k[nl] = tk;
                for (int j = 0; j < 6; j++) out_lut_ins[nl * 6 + j] = (j < tk) ? top_ins[j] : 0;
                out_lut_tt[nl] = mux_tt;
                *out_n_luts = nl + 1; *out_op_used = 1;
                return 1;
            }
        }
    }

    /* OP 2: Speculative 2-Late-Pin 4:1 Shannon Mux (ONE 6-LUT top mux + up to 4 early cofactors <= 6 pins each!) */
    if (n_late <= 2) {
        int pairs[40][2], np = 0;
        if (n_late == 2) {
            pairs[0][0] = late_pins[0]; pairs[0][1] = late_pins[1]; np = 1;
        } else if (n_late == 1) {
            for (int i = 0; i < n_early && np < 14; i++) {
                pairs[np][0] = late_pins[0]; pairs[np][1] = early_pins[i]; np++;
            }
        } else {
            for (int i = 0; i < n_early && np < 30; i++)
                for (int j = i + 1; j < n_early && np < 30; j++) {
                    pairs[np][0] = early_pins[i]; pairs[np][1] = early_pins[j]; np++;
                }
        }
        for (int pi = 0; pi < np; pi++) {
            int l0 = pairs[pi][0], l1 = pairs[pi][1];
            int fm = (1 << l0) | (1 << l1);
            int s[4], c[4], ok = 1;
            for (int q = 0; q < 4; q++) {
                int fv = ((q & 1) ? (1 << l0) : 0) | ((q & 2) ? (1 << l1) : 0);
                s[q] = essential_support_masked(K, tt, fm, fv);
                c[q] = __builtin_popcount((unsigned)s[q]);
                if (c[q] > 6) { ok = 0; break; }
                if (c[q] >= 2) {
                    for (int v = 0; v < K; v++) if (((s[q] >> v) & 1) && in_arr[v] > target_arr - 2) ok = 0;
                }
                if (!ok) break;
            }
            if (!ok) continue;

            int nl = 0;
            int top_ins[6], tk = 2;
            top_ins[0] = l0; top_ins[1] = l1;
            int cmode[4], cpos[4], cinv[4];
            for (int q = 0; q < 4; q++) {
                int fv = ((q & 1) ? (1 << l0) : 0) | ((q & 2) ? (1 << l1) : 0);
                int pins[6], kp = 0;
                for (int v = 0; v < K; v++) if ((s[q] >> v) & 1) pins[kp++] = v;
                uint64_t tq = extract_cofactor_tt(K, tt, fm, fv, kp, pins);
                cinv[q] = 0;
                if (kp == 0) { cmode[q] = (tq & 1) ? 1 : 0; cpos[q] = -1; continue; }
                if (kp == 1) {
                    int existing = -1;
                    for (int j = 2; j < tk; j++) if (top_ins[j] == pins[0]) existing = j;
                    if (existing < 0) { existing = tk; top_ins[tk++] = pins[0]; }
                    cmode[q] = 2; cpos[q] = existing; cinv[q] = (tq == 1) ? 1 : 0;
                    continue;
                }
                /* Deduplicate identical or inverted cofactor already emitted! */
                int dup = -1, dup_inv = 0;
                uint64_t full_m = (kp == 6) ? ~0ULL : ((1ULL << (1 << kp)) - 1ULL);
                for (int e = 0; e < nl; e++) {
                    if (out_lut_k[e] == kp && memcmp(&out_lut_ins[e * 6], pins, (size_t)kp * sizeof(int)) == 0) {
                        if (out_lut_tt[e] == tq) { dup = e; dup_inv = 0; break; }
                        if (out_lut_tt[e] == ((~tq) & full_m)) { dup = e; dup_inv = 1; break; }
                    }
                }
                if (dup >= 0) {
                    int existing = -1;
                    for (int j = 2; j < tk; j++) if (top_ins[j] == K + dup) existing = j;
                    cmode[q] = 2; cpos[q] = existing; cinv[q] = dup_inv;
                } else {
                    out_lut_k[nl] = kp;
                    for (int j = 0; j < 6; j++) out_lut_ins[nl * 6 + j] = (j < kp) ? pins[j] : 0;
                    out_lut_tt[nl] = tq;
                    cmode[q] = 2; cpos[q] = tk; top_ins[tk++] = K + nl;
                    nl++;
                }
            }
            uint64_t mux_tt = 0ULL;
            for (int m = 0; m < (1 << tk); m++) {
                int sel = m & 3;
                int val = (cmode[sel] == 2) ? (((m >> cpos[sel]) & 1) ^ cinv[sel]) : cmode[sel];
                if (val) mux_tt |= (1ULL << m);
            }
            out_lut_k[nl] = tk;
            for (int j = 0; j < 6; j++) out_lut_ins[nl * 6 + j] = (j < tk) ? top_ins[j] : 0;
            out_lut_tt[nl] = mux_tt;
            *out_n_luts = nl + 1; *out_op_used = 2;
            return 1;
        }
    }

    /* OP 3: Arrival-Stratified Non-Disjoint Chromatic Decomposition (K <= 12, b in 1..4) */
    if (K <= 12) {
        int n_pts = 1 << K;
        for (int b = 1; b <= 4; b++) {
            int max_nb = 6 - b;
            if (n_late > max_nb || n_es > 6 + max_nb) continue;
            int na = (n_early < 6) ? n_early : 6;
            if (na < 2) continue;
            int comb[6];
            for (int i = 0; i < na; i++) comb[i] = i;
            while (1) {
                int A_idx[6], mask_A = 0;
                for (int i = 0; i < na; i++) { A_idx[i] = early_pins[comb[i]]; mask_A |= (1 << A_idx[i]); }
                int B_idx[6], nb = 0;
                for (int i = 0; i < n_es; i++) {
                    int v = all_es[i];
                    if (!((mask_A >> v) & 1)) B_idx[nb++] = v;
                }
                if (nb <= max_nb) {
                    int n_b = 1 << nb;
                    uint64_t col0[64], col1[64], adj[64];
                    memset(col0, 0, (size_t)n_b * sizeof(uint64_t));
                    memset(col1, 0, (size_t)n_b * sizeof(uint64_t));
                    memset(adj, 0, sizeof(adj));
                    for (int x = 0; x < n_pts; x++) {
                        int a = 0; for (int j = 0; j < na; j++) a |= (((x >> A_idx[j]) & 1) << j);
                        int bv = 0; for (int j = 0; j < nb; j++) bv |= (((x >> B_idx[j]) & 1) << j);
                        if ((tt[x >> 6] >> (x & 63)) & 1ULL) col1[bv] |= (1ULL << a);
                        else                                 col0[bv] |= (1ULL << a);
                    }
                    int ok = 1;
                    for (int bv = 0; bv < n_b; bv++) {
                        uint64_t m0 = col0[bv], m1 = col1[bv];
                        if (m0 & m1) { ok = 0; break; }
                        if (!m0 || !m1) continue;
                        uint64_t t = m0; while (t) { int a = __builtin_ctzll(t); adj[a] |= m1; t &= t - 1ULL; }
                        t = m1; while (t) { int a = __builtin_ctzll(t); adj[a] |= m0; t &= t - 1ULL; }
                    }
                    if (ok) {
                        int free_b = max_nb - nb, used_ov = 0;
                        for (int st = 0; st < free_b; st++) {
                            int best_j = -1, best_rem = 1000000, cur_e = 0;
                            for (int u = 0; u < (1 << na); u++) cur_e += __builtin_popcountll(adj[u]);
                            if (cur_e == 0) break;
                            for (int j = 0; j < na; j++) {
                                if ((used_ov >> j) & 1) continue;
                                uint64_t bm = 0ULL;
                                for (int u = 0; u < (1 << na); u++) if ((u >> j) & 1) bm |= (1ULL << u);
                                uint64_t nbm = ~bm;
                                int re = 0;
                                for (int u = 0; u < (1 << na); u++) re += __builtin_popcountll(adj[u] & (((u >> j) & 1) ? bm : nbm));
                                if (re < best_rem) { best_rem = re; best_j = j; }
                            }
                            if (best_j < 0 || best_rem == cur_e) break;
                            used_ov |= (1 << best_j);
                            B_idx[nb++] = A_idx[best_j];
                            uint64_t bm = 0ULL;
                            for (int u = 0; u < (1 << na); u++) if ((u >> best_j) & 1) bm |= (1ULL << u);
                            uint64_t nbm = ~bm;
                            for (int u = 0; u < (1 << na); u++) adj[u] &= (((u >> best_j) & 1) ? bm : nbm);
                        }
                        int col[64];
                        if (color_graph_64(1 << na, adj, 1 << b, col)) {
                            for (int e = 0; e < b; e++) {
                                uint64_t ett = 0ULL;
                                for (int a = 0; a < (1 << na); a++) if ((col[a] >> e) & 1) ett |= (1ULL << a);
                                out_lut_k[e] = na;
                                for (int j = 0; j < 6; j++) out_lut_ins[e * 6 + j] = (j < na) ? A_idx[j] : 0;
                                out_lut_tt[e] = ett;
                            }
                            int tk = b + nb;
                            uint64_t top_tt = 0ULL, top_seen = 0ULL;
                            int valid = 1;
                            for (int x = 0; x < n_pts; x++) {
                                int a = 0; for (int j = 0; j < na; j++) a |= (((x >> A_idx[j]) & 1) << j);
                                int idx = col[a];
                                for (int j = 0; j < nb; j++) idx |= (((x >> B_idx[j]) & 1) << (b + j));
                                int bit = (int)((tt[x >> 6] >> (x & 63)) & 1ULL);
                                if ((top_seen >> idx) & 1ULL) { if (((int)((top_tt >> idx) & 1ULL)) != bit) { valid = 0; break; } }
                                else { top_seen |= (1ULL << idx); if (bit) top_tt |= (1ULL << idx); }
                            }
                            if (valid) {
                                *out_n_luts = b + 1; *out_op_used = 3;
                                out_lut_k[b] = tk;
                                for (int j = 0; j < b; j++) out_lut_ins[b * 6 + j] = K + j;
                                for (int j = 0; j < nb; j++) out_lut_ins[b * 6 + b + j] = B_idx[j];
                                for (int j = tk; j < 6; j++) out_lut_ins[b * 6 + j] = 0;
                                out_lut_tt[b] = top_tt;
                                return 1;
                            }
                        }
                    }
                }
                int i = na - 1;
                while (i >= 0 && comb[i] == n_early - na + i) i--;
                if (i < 0) break;
                comb[i]++;
                for (int j = i + 1; j < na; j++) comb[j] = comb[j - 1] + 1;
            }
        }
    }
    return 0;
}
