#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define WORDS 512

/* Project a node u (k inputs, tt) with 32k-vec sim and 32k-vec ODC care mask onto its 64 input minterms.
   Outputs:
     care64[0] = bitmask of reachable+observable minterms where u=0
     care64[1] = bitmask of reachable+observable minterms where u=1
     sdc64     = bitmask of ALL reachable minterms (ignoring ODC)
   Returns minimal essential pin count under care64 (0=const, 1=wire/inv, 2..k=reduced pins). */
int probe4_project_node_care(
    int k,
    const int ins[6],
    uint64_t tt,
    const uint64_t *sim,
    const uint64_t *odc_care, /* NULL -> all 1s */
    uint64_t *out_s0,
    uint64_t *out_s1,
    uint64_t *out_sdc
) {
    uint64_t s0 = 0ULL, s1 = 0ULL, sdc = 0ULL;
    const uint64_t *ptrs[6];
    for (int j = 0; j < k; j++) ptrs[j] = sim + (size_t)ins[j] * WORDS;

    for (int w = 0; w < WORDS; w++) {
        uint64_t care = odc_care ? odc_care[w] : ~0ULL;
        /* Partition all 64 bits across k inputs for sdc, and care bits for s0/s1 */
        int act_a[64]; uint64_t act_m[64];
        act_a[0] = 0; act_m[0] = ~0ULL; int na = 1;
        for (int j = 0; j < k; j++) {
            uint64_t x = ptrs[j][w];
            if (!x) continue;
            int bit = 1 << j;
            if (x == ~0ULL) { for (int i = 0; i < na; i++) act_a[i] |= bit; continue; }
            uint64_t nx = ~x;
            int nn = 0, na_arr[64]; uint64_t nm_arr[64];
            for (int i = 0; i < na; i++) {
                uint64_t m0 = act_m[i] & nx, m1 = act_m[i] & x;
                if (m0) { na_arr[nn] = act_a[i]; nm_arr[nn] = m0; nn++; }
                if (m1) { na_arr[nn] = act_a[i] | bit; nm_arr[nn] = m1; nn++; }
            }
            memcpy(act_a, na_arr, (size_t)nn * sizeof(int));
            memcpy(act_m, nm_arr, (size_t)nn * sizeof(uint64_t));
            na = nn;
        }
        for (int i = 0; i < na; i++) {
            int a = act_a[i];
            uint64_t ab = 1ULL << a;
            sdc |= ab;
            if (act_m[i] & care) {
                if ((tt >> a) & 1ULL) s1 |= ab;
                else                  s0 |= ab;
            }
        }
    }
    *out_s0 = s0;
    *out_s1 = s1;
    *out_sdc = sdc;

    /* Compute greedy minimal support size under (s0, s1) */
    if (!s0 || !s1) return 0; /* constant! */
    int kept = (1 << k) - 1;
    uint64_t cur0 = s0, cur1 = s1;
    for (int j = 0; j < k; j++) {
        /* Test if dropping input j causes cur0 & flip(cur1) collision */
        uint64_t mask_lo = 0ULL;
        for (int a = 0; a < (1 << k); a++) if (!((a >> j) & 1)) mask_lo |= (1ULL << a);
        uint64_t sh = 1ULL << j;
        uint64_t f0 = ((cur0 & mask_lo) << sh) | ((cur0 & ~mask_lo) >> sh);
        if (!(f0 & cur1)) {
            uint64_t f1 = ((cur1 & mask_lo) << sh) | ((cur1 & ~mask_lo) >> sh);
            cur0 |= f0;
            cur1 |= f1;
            kept &= ~(1 << j);
        }
    }
    return __builtin_popcount((unsigned)kept);
}

/* Given exact 2^L truth tables of k <= 6 fanin wires of a node u over a local backward cone cut of size L <= 14,
   compute the 100%-EXACT local reachable minterm bitmask (64 bits) of those k fanins! */
uint64_t probe4_exact_local_sdc64(int K_leaf, int k_fanin, const uint64_t *fanin_tt) {
    int n_pts = 1 << K_leaf;
    int nw = (K_leaf >= 6) ? (1 << (K_leaf - 6)) : 1;
    uint64_t reach = 0ULL;
    for (int x = 0; x < n_pts; x++) {
        int w = x >> 6, b = x & 63;
        int pat = 0;
        for (int j = 0; j < k_fanin; j++) {
            pat |= (int)(((fanin_tt[(size_t)j * nw + w] >> b) & 1ULL) << j);
        }
        reach |= (1ULL << pat);
        if (reach == ((k_fanin == 6) ? ~0ULL : ((1ULL << (1 << k_fanin)) - 1ULL))) break;
    }
    return reach;
}
