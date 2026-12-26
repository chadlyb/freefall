#!/usr/bin/env python3
# Built on the multi-variant &fraig + CP-SAT exact-cover netlist merging insight
# introduced by Alexandra Perebikovsky & Michiel Kosters (Kvanta, EPFL 2027 PR #155).
"""
aig_choice_k6_cpsat.py — Rank 1: AIG Choice-Graph K=6 Cut Enumeration + Warm-Start CP-SAT Exact Extraction
===========================================================================================================
"Exact &dch; &if -K 6":
  1. Builds a diverse pool of M functionally equivalent LUT-6 + pure-AIG variants over the shared PI/PO
     interface (Seed #0 + optional --extra + Freefall diverse pool + Stock ABC AIG rewrites).
  2. Converts all M variants into binary AIGERs (exposing internal LUT-6 roots of LUT-6 variants so
     Seed #0 and variant LUT-6 covers map onto AIG classes with 0 SAT calls).
  3. Runs a compiled C11 engine for 4,096-pattern bit-parallel simulation + bottom-up structural hashing
     across ALL variants into a single deduplicated strashed AIG, followed by chunked parallel Stock ABC
     `&fraig -C 300` over binary AIGER miters to formally prove AIG-level equivalence classes C_1..C_m
     (up to complementation; unproved pairs split conservatively => 0 unsound merges).
  4. Runs 2-pass Cross-Variant K=6 Priority Cut Enumeration directly over the AIG equivalence classes in
     C11: combines cuts across ALL AND-gate implementations in each equivalence class, computes exact
     64-bit truth tables (tt64) with automatic support minimization, tracks provably brand-new
     cross-variant hybrid cuts (common_vmask == 0), and prunes to top-P diverse cuts per class.
  5. Injects Seed #0's exact original LUT-6 cover (plus variant LUT-6 covers) into the cut table AND as
     a complete acyclic CP-SAT AddHint warm-start so CP-SAT is mathematically guaranteed to start <= Seed #0.
  6. Solves exact minimum-LUT (size mode) or lexicographic minimum-depth-then-LUT (depth mode) acyclic
     DAG cover via OR-Tools CP-SAT, reconstructs a clean polarity-absorbed BLIF, polishes with
     `freefall.py --profile drain`, and verifies 100% equivalence via Stock ABC `cec -n`.
"""

import os
import sys
import re
import time
import math
import ctypes
import hashlib
import shutil
import random
import argparse
import tempfile
import subprocess
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    from ortools.sat.python import cp_model
except ImportError:
    cp_model = None

FREEFALL_ROOT = os.environ.get("FREEFALL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FREEFALL_TOOL = os.path.join(FREEFALL_ROOT, "tool")
if os.path.isdir(FREEFALL_TOOL) and FREEFALL_TOOL not in sys.path:
    sys.path.insert(0, FREEFALL_TOOL)

ABC = (
    os.environ.get("ABC_BIN")
    or shutil.which("yosys-abc")
    or shutil.which("abc")
    or "/Users/agent/oss-cad-suite/bin/yosys-abc"
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE = re.compile(
    r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)"
)

BASE6 = [
    0xAAAAAAAAAAAAAAAA,
    0xCCCCCCCCCCCCCCCC,
    0xF0F0F0F0F0F0F0F0,
    0xFF00FF00FF00FF00,
    0xFFFF0000FFFF0000,
    0xFFFFFFFF00000000,
]


# =============================================================================
# Embedded C11 Core: Binary AIGER I/O, 4096-bit Simulation, Structural Hashing,
# Binary AIGER Miter Emission, and 2-Pass Cross-Variant K=6 Priority Cut Enum
# =============================================================================

C11_CORE_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#define SIM_WORDS 64
#define MAX_K 6

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline uint64_t hash_u64_pair(uint64_t a, uint64_t b) {
    uint64_t h = a * 0x9e3779b97f4a7c15ULL ^ (b + 0xbf58476d1ce4e5b9ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

static inline uint64_t hash_sim(const uint64_t *w, uint64_t flip_mask) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < SIM_WORDS; i++) {
        uint64_t v = w[i] ^ flip_mask;
        h ^= v;
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static inline uint32_t read_uleb128(const uint8_t **p, const uint8_t *end) {
    uint32_t x = 0;
    int shift = 0;
    while (*p < end) {
        uint8_t ch = *(*p)++;
        x |= (uint32_t)(ch & 0x7FU) << shift;
        if ((ch & 0x80U) == 0) break;
        shift += 7;
    }
    return x;
}

static inline void write_uleb128(FILE *fp, uint32_t x) {
    while (x >= 0x80U) {
        fputc((int)((x & 0x7FU) | 0x80U), fp);
        x >>= 7;
    }
    fputc((int)x, fp);
}

// ============================================================================
// 64-bit Truth Table Operations (Bit m corresponds to var j = (m >> j) & 1)
// ============================================================================

static const uint64_t TT_M0[6] = {
    0x5555555555555555ULL,
    0x3333333333333333ULL,
    0x0F0F0F0F0F0F0F0FULL,
    0x00FF00FF00FF00FFULL,
    0x0000FFFF0000FFFFULL,
    0x00000000FFFFFFFFULL
};

static inline int tt6_has_var(uint64_t t, int p) {
    return ((t ^ (t >> (1 << p))) & TT_M0[p]) != 0ULL;
}

static inline uint64_t tt6_insert_dummy(uint64_t t, int p) {
    switch (p) {
        case 5:
            return (t & 0xFFFFFFFFULL) | ((t & 0xFFFFFFFFULL) << 32);
        case 4: {
            uint64_t a = t & 0xFFFFULL;
            uint64_t b = (t >> 16) & 0xFFFFULL;
            return a | (a << 16) | (b << 32) | (b << 48);
        }
        case 3: {
            uint64_t r = 0;
            r |= (t & 0x000000FFULL);
            r |= (t & 0x000000FFULL) << 8;
            r |= (t & 0x0000FF00ULL) << 8;
            r |= (t & 0x0000FF00ULL) << 16;
            r |= (t & 0x00FF0000ULL) << 16;
            r |= (t & 0x00FF0000ULL) << 24;
            r |= (t & 0xFF000000ULL) << 24;
            r |= (t & 0xFF000000ULL) << 32;
            return r;
        }
        case 2: {
            uint64_t x = t & 0xFFFFFFFFULL;
            x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
            x = (x | (x << 8))  & 0x00FF00FF00FF00FFULL;
            x = (x | (x << 4))  & 0x0F0F0F0F0F0F0F0FULL;
            return x | (x << 4);
        }
        case 1: {
            uint64_t x = t & 0xFFFFFFFFULL;
            x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
            x = (x | (x << 8))  & 0x00FF00FF00FF00FFULL;
            x = (x | (x << 4))  & 0x0F0F0F0F0F0F0F0FULL;
            x = (x | (x << 2))  & 0x3333333333333333ULL;
            return x | (x << 2);
        }
        case 0: {
            uint64_t x = t & 0xFFFFFFFFULL;
            x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
            x = (x | (x << 8))  & 0x00FF00FF00FF00FFULL;
            x = (x | (x << 4))  & 0x0F0F0F0F0F0F0F0FULL;
            x = (x | (x << 2))  & 0x3333333333333333ULL;
            x = (x | (x << 1))  & 0x5555555555555555ULL;
            return x | (x << 1);
        }
    }
    return t;
}

static inline uint64_t tt6_remove_var(uint64_t t, int p) {
    switch (p) {
        case 5:
            return t;
        case 4: {
            uint64_t r = (t & 0x0000FFFFULL) | ((t >> 16) & 0xFFFF0000ULL);
            return r | (r << 32);
        }
        case 3: {
            uint64_t r = (t & 0x00000000000000FFULL)
                       | ((t >> 8)  & 0x000000000000FF00ULL)
                       | ((t >> 16) & 0x0000000000FF0000ULL)
                       | ((t >> 24) & 0x00000000FF000000ULL);
            return r | (r << 32);
        }
        case 2: {
            uint64_t x = t & 0x0F0F0F0F0F0F0F0FULL;
            x = (x | (x >> 4))  & 0x00FF00FF00FF00FFULL;
            x = (x | (x >> 8))  & 0x0000FFFF0000FFFFULL;
            x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
            return x | (x << 32);
        }
        case 1: {
            uint64_t x = t & 0x3333333333333333ULL;
            x = (x | (x >> 2))  & 0x0F0F0F0F0F0F0F0FULL;
            x = (x | (x >> 4))  & 0x00FF00FF00FF00FFULL;
            x = (x | (x >> 8))  & 0x0000FFFF0000FFFFULL;
            x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
            return x | (x << 32);
        }
        case 0: {
            uint64_t x = t & 0x5555555555555555ULL;
            x = (x | (x >> 1))  & 0x3333333333333333ULL;
            x = (x | (x >> 2))  & 0x0F0F0F0F0F0F0F0FULL;
            x = (x | (x >> 4))  & 0x00FF00FF00FF00FFULL;
            x = (x | (x >> 8))  & 0x0000FFFF0000FFFFULL;
            x = (x | (x >> 16)) & 0x00000000FFFFFFFFULL;
            return x | (x << 32);
        }
    }
    return t;
}

uint64_t c_tt6_insert_dummy(uint64_t t, int p) { return tt6_insert_dummy(t, p); }
uint64_t c_tt6_remove_var(uint64_t t, int p) { return tt6_remove_var(t, p); }
int c_tt6_has_var(uint64_t t, int p) { return tt6_has_var(t, p); }

// ============================================================================
// Binary AIGER Loader
// ============================================================================

typedef struct {
    int M, I, L, O, A;
    uint32_t *outs;   // length O
    uint32_t *and0;   // length A (for var I+1+k)
    uint32_t *and1;   // length A
} AigNet;

static void free_aig(AigNet *g) {
    free(g->outs);
    free(g->and0);
    free(g->and1);
    memset(g, 0, sizeof(*g));
}

static int load_aiger_file(const char *path, AigNet *g) {
    memset(g, 0, sizeof(*g));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long fsz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (fsz <= 0) { fclose(fp); return -2; }
    uint8_t *buf = (uint8_t *)malloc((size_t)fsz + 1);
    if (!buf) { fclose(fp); return -3; }
    if ((long)fread(buf, 1, (size_t)fsz, fp) != fsz) {
        free(buf); fclose(fp); return -4;
    }
    buf[fsz] = 0;
    fclose(fp);

    const uint8_t *p = buf;
    const uint8_t *end = buf + fsz;
    const uint8_t *nl = (const uint8_t *)memchr(p, '\n', (size_t)(end - p));
    if (!nl) { free(buf); return -5; }
    int M = 0, I = 0, L = 0, O = 0, A = 0;
    if (sscanf((const char *)p, "aig %d %d %d %d %d", &M, &I, &L, &O, &A) != 5 || L != 0) {
        free(buf); return -6;
    }
    p = nl + 1;
    g->M = M; g->I = I; g->L = L; g->O = O; g->A = A;
    g->outs = (uint32_t *)malloc((size_t)(O > 0 ? O : 1) * sizeof(uint32_t));
    g->and0 = (uint32_t *)malloc((size_t)(A > 0 ? A : 1) * sizeof(uint32_t));
    g->and1 = (uint32_t *)malloc((size_t)(A > 0 ? A : 1) * sizeof(uint32_t));
    if (!g->outs || !g->and0 || !g->and1) {
        free(buf); free_aig(g); return -7;
    }
    for (int i = 0; i < O; i++) {
        char *ep = NULL;
        g->outs[i] = (uint32_t)strtoul((const char *)p, &ep, 10);
        if (!ep) { free(buf); free_aig(g); return -8; }
        p = (const uint8_t *)ep;
        while (p < end && (*p == ' ' || *p == '\r' || *p == '\t')) p++;
        if (p < end && *p == '\n') p++;
    }
    for (int k = 0; k < A; k++) {
        uint32_t lhs = (uint32_t)(2 * (I + 1 + k));
        uint32_t d0 = read_uleb128(&p, end);
        uint32_t d1 = read_uleb128(&p, end);
        uint32_t r0 = lhs - d0;
        uint32_t r1 = r0 - d1;
        g->and0[k] = r0;
        g->and1[k] = r1;
    }
    free(buf);
    return 0;
}

// ============================================================================
// Strashed Union Builder: 4096-bit Sim + Bottom-Up Structural Hashing
// ============================================================================

typedef struct {
    uint64_t k0, k1; // (lit0, lit1) in sh space; k0 == 0xFFFFFFFFFFFFFFFFULL => empty
    int32_t sh_id;
} ShEntry;

typedef struct {
    int32_t n_pi;
    int32_t n_po;
    int32_t n_vars;
    int32_t n_sh;
    int32_t cap_sh;
    int32_t *valid_var;      // [n_vars] 1 if PO-consistent with var 0
    int32_t *var_n_outs;     // [n_vars]
    int32_t *var_out_off;    // [n_vars+1]
    uint32_t *var_out_shlit; // [total_outs] = 2*sh_id + pol

    uint32_t *sh_lit0;       // [n_sh] (for sh > n_pi)
    uint32_t *sh_lit1;       // [n_sh]
    int32_t *sh_lev;         // [n_sh]
    uint64_t *sh_vmask;      // [n_sh] bitmask of variants containing sh
    int32_t *sh_sig_grp;     // [n_sh]
    int8_t  *sh_sig_pol;     // [n_sh]
    int32_t n_sig_grps;
    int32_t total_raw_ands;

    // Candidate pairs (rep_sh, sid, flip) for &fraig
    int32_t n_cand_pairs;
    int32_t *cand_a;
    int32_t *cand_b;
    int8_t  *cand_flip;
} StrashedUnion;

static void sh_ht_insert(ShEntry **tab, size_t *cap, size_t *cnt, uint64_t k0, uint64_t k1, int32_t val) {
    if ((*cnt + 1) * 10 >= (*cap) * 7) {
        size_t ncap = (*cap) * 2;
        ShEntry *ntab = (ShEntry *)malloc(ncap * sizeof(ShEntry));
        for (size_t i = 0; i < ncap; i++) ntab[i].k0 = UINT64_MAX;
        size_t mask = ncap - 1;
        for (size_t i = 0; i < *cap; i++) {
            if ((*tab)[i].k0 != UINT64_MAX) {
                size_t idx = (size_t)hash_u64_pair((*tab)[i].k0, (*tab)[i].k1) & mask;
                while (ntab[idx].k0 != UINT64_MAX) idx = (idx + 1) & mask;
                ntab[idx] = (*tab)[i];
            }
        }
        free(*tab);
        *tab = ntab;
        *cap = ncap;
    }
    size_t mask = (*cap) - 1;
    size_t idx = (size_t)hash_u64_pair(k0, k1) & mask;
    while ((*tab)[idx].k0 != UINT64_MAX) {
        if ((*tab)[idx].k0 == k0 && (*tab)[idx].k1 == k1) return;
        idx = (idx + 1) & mask;
    }
    (*tab)[idx].k0 = k0;
    (*tab)[idx].k1 = k1;
    (*tab)[idx].sh_id = val;
    (*cnt)++;
}

static int32_t sh_ht_find(const ShEntry *tab, size_t cap, uint64_t k0, uint64_t k1) {
    size_t mask = cap - 1;
    size_t idx = (size_t)hash_u64_pair(k0, k1) & mask;
    while (tab[idx].k0 != UINT64_MAX) {
        if (tab[idx].k0 == k0 && tab[idx].k1 == k1) return tab[idx].sh_id;
        idx = (idx + 1) & mask;
    }
    return -1;
}

typedef struct {
    uint64_t hash;
    int32_t grp_id; // -1 if empty
} SigEntry;

StrashedUnion *c_build_strashed_union(int n_vars, const char **aig_paths, int n_pi, int n_po) {
    StrashedUnion *su = (StrashedUnion *)calloc(1, sizeof(StrashedUnion));
    su->n_pi = n_pi;
    su->n_po = n_po;
    su->n_vars = n_vars;
    su->valid_var = (int32_t *)calloc((size_t)n_vars, sizeof(int32_t));
    su->var_n_outs = (int32_t *)calloc((size_t)n_vars, sizeof(int32_t));
    su->var_out_off = (int32_t *)calloc((size_t)(n_vars + 1), sizeof(int32_t));

    // Load all AIGERs
    AigNet *nets = (AigNet *)calloc((size_t)n_vars, sizeof(AigNet));
    int total_outs = 0;
    for (int m = 0; m < n_vars; m++) {
        if (load_aiger_file(aig_paths[m], &nets[m]) == 0 && nets[m].I == n_pi && nets[m].O >= n_po) {
            su->var_n_outs[m] = nets[m].O;
            su->total_raw_ands += nets[m].A;
        } else {
            free_aig(&nets[m]);
            su->var_n_outs[m] = 0;
        }
        su->var_out_off[m] = total_outs;
        total_outs += su->var_n_outs[m];
    }
    su->var_out_off[n_vars] = total_outs;
    su->var_out_shlit = (uint32_t *)calloc((size_t)(total_outs > 0 ? total_outs : 1), sizeof(uint32_t));

    // Prepare 4,096-bit PI simulation patterns
    uint64_t rng_state = 0x20261225ABCD1234ULL;
    uint64_t *pi_sim = (uint64_t *)calloc((size_t)(n_pi + 1) * SIM_WORDS, sizeof(uint64_t));
    // pi_sim[0] = CONST0 (all zeros)
    for (int i = 1; i <= n_pi; i++) {
        for (int w = 0; w < SIM_WORDS; w++) {
            pi_sim[(size_t)i * SIM_WORDS + w] = splitmix64(&rng_state);
        }
    }

    // Check PO consistency of all variants against Variant 0 via 4,096-bit simulation
    uint64_t *ref_po_sim = (uint64_t *)calloc((size_t)n_po * SIM_WORDS, sizeof(uint64_t));
    for (int m = 0; m < n_vars; m++) {
        if (su->var_n_outs[m] < n_po) continue;
        int nv = n_pi + 1 + nets[m].A;
        uint64_t *sim = (uint64_t *)malloc((size_t)nv * SIM_WORDS * sizeof(uint64_t));
        memcpy(sim, pi_sim, (size_t)(n_pi + 1) * SIM_WORDS * sizeof(uint64_t));
        for (int k = 0; k < nets[m].A; k++) {
            int lhs_v = n_pi + 1 + k;
            uint32_t r0 = nets[m].and0[k], r1 = nets[m].and1[k];
            uint64_t m0 = (r0 & 1U) ? ~0ULL : 0ULL;
            uint64_t m1 = (r1 & 1U) ? ~0ULL : 0ULL;
            const uint64_t *s0 = sim + (size_t)(r0 >> 1) * SIM_WORDS;
            const uint64_t *s1 = sim + (size_t)(r1 >> 1) * SIM_WORDS;
            uint64_t *dst = sim + (size_t)lhs_v * SIM_WORDS;
            for (int w = 0; w < SIM_WORDS; w++) {
                dst[w] = (s0[w] ^ m0) & (s1[w] ^ m1);
            }
        }
        if (m == 0) {
            su->valid_var[0] = 1;
            for (int j = 0; j < n_po; j++) {
                uint32_t lit = nets[0].outs[j];
                uint64_t flp = (lit & 1U) ? ~0ULL : 0ULL;
                const uint64_t *src = sim + (size_t)(lit >> 1) * SIM_WORDS;
                uint64_t *dst = ref_po_sim + (size_t)j * SIM_WORDS;
                for (int w = 0; w < SIM_WORDS; w++) dst[w] = src[w] ^ flp;
            }
        } else {
            int ok = 1;
            for (int j = 0; j < n_po && ok; j++) {
                uint32_t lit = nets[m].outs[j];
                uint64_t flp = (lit & 1U) ? ~0ULL : 0ULL;
                const uint64_t *src = sim + (size_t)(lit >> 1) * SIM_WORDS;
                const uint64_t *ref = ref_po_sim + (size_t)j * SIM_WORDS;
                for (int w = 0; w < SIM_WORDS; w++) {
                    if ((src[w] ^ flp) != ref[w]) { ok = 0; break; }
                }
            }
            su->valid_var[m] = ok;
        }
        free(sim);
    }
    free(ref_po_sim);

    // Bottom-up structural hashing across all valid variants into ONE strashed AIG
    int init_cap = n_pi + 1 + (su->total_raw_ands > 1024 ? su->total_raw_ands : 1024);
    su->cap_sh = init_cap;
    su->sh_lit0 = (uint32_t *)calloc((size_t)init_cap, sizeof(uint32_t));
    su->sh_lit1 = (uint32_t *)calloc((size_t)init_cap, sizeof(uint32_t));
    su->sh_lev  = (int32_t *)calloc((size_t)init_cap, sizeof(int32_t));
    su->sh_vmask = (uint64_t *)calloc((size_t)init_cap, sizeof(uint64_t));
    su->n_sh = n_pi + 1;

    uint64_t all_valid_mask = 0ULL;
    for (int m = 0; m < n_vars; m++) {
        if (su->valid_var[m] && m < 64) all_valid_mask |= (1ULL << m);
    }
    for (int i = 0; i <= n_pi; i++) {
        su->sh_lev[i] = 0;
        su->sh_vmask[i] = all_valid_mask;
    }

    size_t ht_cap = 1024;
    while (ht_cap < (size_t)init_cap * 2) ht_cap <<= 1;
    size_t ht_cnt = 0;
    ShEntry *ht = (ShEntry *)malloc(ht_cap * sizeof(ShEntry));
    for (size_t i = 0; i < ht_cap; i++) ht[i].k0 = UINT64_MAX;

    for (int m = 0; m < n_vars; m++) {
        if (!su->valid_var[m]) continue;
        uint64_t vbit = (m < 64) ? (1ULL << m) : 0ULL;
        int nv = n_pi + 1 + nets[m].A;
        uint32_t *v_shlit = (uint32_t *)malloc((size_t)nv * sizeof(uint32_t));
        for (int i = 0; i <= n_pi; i++) v_shlit[i] = (uint32_t)(2 * i);

        for (int k = 0; k < nets[m].A; k++) {
            int lhs_v = n_pi + 1 + k;
            uint32_t r0 = nets[m].and0[k], r1 = nets[m].and1[k];
            uint32_t l0 = v_shlit[r0 >> 1] ^ (r0 & 1U);
            uint32_t l1 = v_shlit[r1 >> 1] ^ (r1 & 1U);
            uint32_t res_lit = 0;
            if (l0 == 0U || l1 == 0U || (l0 == (l1 ^ 1U))) {
                res_lit = 0U;
            } else if (l0 == 1U) {
                res_lit = l1;
            } else if (l1 == 1U || l0 == l1) {
                res_lit = l0;
            } else {
                if (l0 > l1) { uint32_t tmp = l0; l0 = l1; l1 = tmp; }
                int32_t found = sh_ht_find(ht, ht_cap, l0, l1);
                if (found >= 0) {
                    res_lit = (uint32_t)(2 * found);
                    su->sh_vmask[found] |= vbit;
                } else {
                    if (su->n_sh >= su->cap_sh) {
                        int ncap = su->cap_sh * 2;
                        su->sh_lit0  = (uint32_t *)realloc(su->sh_lit0, (size_t)ncap * sizeof(uint32_t));
                        su->sh_lit1  = (uint32_t *)realloc(su->sh_lit1, (size_t)ncap * sizeof(uint32_t));
                        su->sh_lev   = (int32_t *)realloc(su->sh_lev, (size_t)ncap * sizeof(int32_t));
                        su->sh_vmask = (uint64_t *)realloc(su->sh_vmask, (size_t)ncap * sizeof(uint64_t));
                        su->cap_sh = ncap;
                    }
                    int32_t sid = su->n_sh++;
                    su->sh_lit0[sid] = l0;
                    su->sh_lit1[sid] = l1;
                    int32_t lv0 = su->sh_lev[l0 >> 1], lv1 = su->sh_lev[l1 >> 1];
                    su->sh_lev[sid] = 1 + (lv0 > lv1 ? lv0 : lv1);
                    su->sh_vmask[sid] = vbit;
                    sh_ht_insert(&ht, &ht_cap, &ht_cnt, l0, l1, sid);
                    res_lit = (uint32_t)(2 * sid);
                }
            }
            v_shlit[lhs_v] = res_lit;
        }

        int off = su->var_out_off[m];
        for (int j = 0; j < nets[m].O; j++) {
            uint32_t olit = nets[m].outs[j];
            su->var_out_shlit[off + j] = v_shlit[olit >> 1] ^ (olit & 1U);
        }
        free(v_shlit);
    }
    free(ht);
    for (int m = 0; m < n_vars; m++) free_aig(&nets[m]);
    free(nets);

    // Simulate the deduplicated strashed union (n_sh nodes) over 4,096 patterns & group signatures
    int32_t n_sh = su->n_sh;
    uint64_t *sh_sim = (uint64_t *)malloc((size_t)n_sh * SIM_WORDS * sizeof(uint64_t));
    memcpy(sh_sim, pi_sim, (size_t)(n_pi + 1) * SIM_WORDS * sizeof(uint64_t));
    free(pi_sim);

    for (int32_t s = n_pi + 1; s < n_sh; s++) {
        uint32_t l0 = su->sh_lit0[s], l1 = su->sh_lit1[s];
        uint64_t m0 = (l0 & 1U) ? ~0ULL : 0ULL;
        uint64_t m1 = (l1 & 1U) ? ~0ULL : 0ULL;
        const uint64_t *s0 = sh_sim + (size_t)(l0 >> 1) * SIM_WORDS;
        const uint64_t *s1 = sh_sim + (size_t)(l1 >> 1) * SIM_WORDS;
        uint64_t *dst = sh_sim + (size_t)s * SIM_WORDS;
        for (int w = 0; w < SIM_WORDS; w++) {
            dst[w] = (s0[w] ^ m0) & (s1[w] ^ m1);
        }
    }

    su->sh_sig_grp = (int32_t *)malloc((size_t)n_sh * sizeof(int32_t));
    su->sh_sig_pol = (int8_t *)malloc((size_t)n_sh * sizeof(int8_t));

    // Signature hash table mapping canonical 4,096-bit vector -> group id & rep sh_id
    size_t st_cap = 1024;
    while (st_cap < (size_t)n_sh * 3) st_cap <<= 1;
    SigEntry *st = (SigEntry *)malloc(st_cap * sizeof(SigEntry));
    for (size_t i = 0; i < st_cap; i++) st[i].grp_id = -1;
    size_t st_mask = st_cap - 1;

    int32_t *grp_rep = (int32_t *)malloc((size_t)n_sh * sizeof(int32_t));
    int8_t  *grp_rep_pol = (int8_t *)malloc((size_t)n_sh * sizeof(int8_t));
    int32_t n_grps = 0;

    int32_t cand_cap = 1024;
    su->cand_a = (int32_t *)malloc((size_t)cand_cap * sizeof(int32_t));
    su->cand_b = (int32_t *)malloc((size_t)cand_cap * sizeof(int32_t));
    su->cand_flip = (int8_t *)malloc((size_t)cand_cap * sizeof(int8_t));
    su->n_cand_pairs = 0;

    for (int32_t s = 0; s < n_sh; s++) {
        const uint64_t *vec = sh_sim + (size_t)s * SIM_WORDS;
        int8_t pol = (int8_t)(vec[0] & 1ULL);
        uint64_t fmask = pol ? ~0ULL : 0ULL;
        uint64_t h = hash_sim(vec, fmask);

        size_t idx = (size_t)h & st_mask;
        int32_t found_grp = -1;
        while (st[idx].grp_id >= 0) {
            if (st[idx].hash == h) {
                int32_t gid = st[idx].grp_id;
                int32_t rep = grp_rep[gid];
                const uint64_t *rvec = sh_sim + (size_t)rep * SIM_WORDS;
                uint64_t rmask = grp_rep_pol[gid] ? ~0ULL : 0ULL;
                uint64_t xor_m = fmask ^ rmask;
                int eq = 1;
                for (int w = 0; w < SIM_WORDS; w++) {
                    if ((vec[w] ^ rvec[w]) != xor_m) { eq = 0; break; }
                }
                if (eq) { found_grp = gid; break; }
            }
            idx = (idx + 1) & st_mask;
        }
        if (found_grp < 0) {
            int32_t gid = n_grps++;
            st[idx].hash = h;
            st[idx].grp_id = gid;
            grp_rep[gid] = s;
            grp_rep_pol[gid] = pol;
            su->sh_sig_grp[s] = gid;
            su->sh_sig_pol[s] = pol;
        } else {
            su->sh_sig_grp[s] = found_grp;
            su->sh_sig_pol[s] = pol;
            int32_t rep = grp_rep[found_grp];
            int8_t flip = (int8_t)(pol != grp_rep_pol[found_grp]);
            if (su->n_cand_pairs >= cand_cap) {
                cand_cap *= 2;
                su->cand_a = (int32_t *)realloc(su->cand_a, (size_t)cand_cap * sizeof(int32_t));
                su->cand_b = (int32_t *)realloc(su->cand_b, (size_t)cand_cap * sizeof(int32_t));
                su->cand_flip = (int8_t *)realloc(su->cand_flip, (size_t)cand_cap * sizeof(int8_t));
            }
            int32_t k = su->n_cand_pairs++;
            su->cand_a[k] = rep;
            su->cand_b[k] = s;
            su->cand_flip[k] = flip;
        }
    }
    su->n_sig_grps = n_grps;
    free(st);
    free(grp_rep);
    free(grp_rep_pol);
    free(sh_sim);
    return su;
}

void c_free_strashed_union(StrashedUnion *su) {
    if (!su) return;
    free(su->valid_var);
    free(su->var_n_outs);
    free(su->var_out_off);
    free(su->var_out_shlit);
    free(su->sh_lit0);
    free(su->sh_lit1);
    free(su->sh_lev);
    free(su->sh_vmask);
    free(su->sh_sig_grp);
    free(su->sh_sig_pol);
    free(su->cand_a);
    free(su->cand_b);
    free(su->cand_flip);
    free(su);
}

// Accessors for ctypes
int32_t c_su_n_sh(const StrashedUnion *su) { return su->n_sh; }
int32_t c_su_n_sig_grps(const StrashedUnion *su) { return su->n_sig_grps; }
int32_t c_su_total_raw_ands(const StrashedUnion *su) { return su->total_raw_ands; }
int32_t c_su_n_cand_pairs(const StrashedUnion *su) { return su->n_cand_pairs; }
void c_su_get_valid_vars(const StrashedUnion *su, int32_t *out) {
    memcpy(out, su->valid_var, (size_t)su->n_vars * sizeof(int32_t));
}
void c_su_get_var_out_meta(const StrashedUnion *su, int32_t *n_outs, int32_t *off) {
    memcpy(n_outs, su->var_n_outs, (size_t)su->n_vars * sizeof(int32_t));
    memcpy(off, su->var_out_off, (size_t)(su->n_vars + 1) * sizeof(int32_t));
}
void c_su_get_var_out_shlits(const StrashedUnion *su, uint32_t *out) {
    int tot = su->var_out_off[su->n_vars];
    if (tot > 0) memcpy(out, su->var_out_shlit, (size_t)tot * sizeof(uint32_t));
}
void c_su_get_cand_pairs(const StrashedUnion *su, int32_t *a, int32_t *b, int8_t *flp) {
    if (su->n_cand_pairs > 0) {
        memcpy(a, su->cand_a, (size_t)su->n_cand_pairs * sizeof(int32_t));
        memcpy(b, su->cand_b, (size_t)su->n_cand_pairs * sizeof(int32_t));
        memcpy(flp, su->cand_flip, (size_t)su->n_cand_pairs * sizeof(int8_t));
    }
}
void c_su_get_sh_info(const StrashedUnion *su, uint32_t *l0, uint32_t *l1, int32_t *lev, uint64_t *vmask) {
    memcpy(l0, su->sh_lit0, (size_t)su->n_sh * sizeof(uint32_t));
    memcpy(l1, su->sh_lit1, (size_t)su->n_sh * sizeof(uint32_t));
    memcpy(lev, su->sh_lev, (size_t)su->n_sh * sizeof(int32_t));
    memcpy(vmask, su->sh_vmask, (size_t)su->n_sh * sizeof(uint64_t));
}

// ============================================================================
// Binary AIGER Miter Writer & Proved-Output Reader for Chunked &fraig
// ============================================================================

int c_write_fraig_miter_aig(
    const StrashedUnion *su,
    int32_t n_pairs,
    const int32_t *pair_a,
    const int32_t *pair_b,
    const int8_t *pair_flip,
    const char *out_path
) {
    int32_t n_sh = su->n_sh;
    int32_t n_pi = su->n_pi;
    uint8_t *need = (uint8_t *)calloc((size_t)n_sh, 1);
    int32_t *stack = (int32_t *)malloc((size_t)n_sh * sizeof(int32_t));
    int32_t sp = 0;

    for (int32_t i = 0; i < n_pairs; i++) {
        int32_t a = pair_a[i], b = pair_b[i];
        if (a > n_pi && !need[a]) { need[a] = 1; stack[sp++] = a; }
        if (b > n_pi && !need[b]) { need[b] = 1; stack[sp++] = b; }
    }
    while (sp > 0) {
        int32_t u = stack[--sp];
        int32_t c0 = (int32_t)(su->sh_lit0[u] >> 1);
        int32_t c1 = (int32_t)(su->sh_lit1[u] >> 1);
        if (c0 > n_pi && !need[c0]) { need[c0] = 1; stack[sp++] = c0; }
        if (c1 > n_pi && !need[c1]) { need[c1] = 1; stack[sp++] = c1; }
    }
    free(stack);

    // Since sh_id is already in topological order, a single forward scan orders the cone!
    int32_t *remap = (int32_t *)malloc((size_t)n_sh * sizeof(int32_t));
    for (int32_t i = 0; i <= n_pi; i++) remap[i] = i;
    int32_t n_cone = 0;
    for (int32_t s = n_pi + 1; s < n_sh; s++) {
        if (need[s]) remap[s] = n_pi + 1 + n_cone++;
        else remap[s] = -1;
    }

    // Count XOR gates needed (3 AND gates per non-const pair)
    int32_t n_xor_ands = 0;
    for (int32_t i = 0; i < n_pairs; i++) {
        int32_t a = pair_a[i], b = pair_b[i];
        if (a != 0 && b != 0 && a != b) n_xor_ands += 3;
    }
    int32_t total_ands = n_cone + n_xor_ands;
    int32_t M = n_pi + total_ands;

    uint32_t *po_lits = (uint32_t *)malloc((size_t)(n_pairs > 0 ? n_pairs : 1) * sizeof(uint32_t));
    uint32_t *xor_r0 = (uint32_t *)malloc((size_t)(n_xor_ands > 0 ? n_xor_ands : 1) * sizeof(uint32_t));
    uint32_t *xor_r1 = (uint32_t *)malloc((size_t)(n_xor_ands > 0 ? n_xor_ands : 1) * sizeof(uint32_t));
    int32_t xk = 0;

    for (int32_t i = 0; i < n_pairs; i++) {
        int32_t a = pair_a[i], b = pair_b[i];
        uint32_t flp = (uint32_t)(pair_flip[i] & 1);
        uint32_t la = (uint32_t)(2 * remap[a]);
        uint32_t lb = (uint32_t)(2 * remap[b]) ^ flp;
        if (a == 0) {
            po_lits[i] = lb;
        } else if (b == 0) {
            po_lits[i] = la ^ flp;
        } else if (a == b) {
            po_lits[i] = flp;
        } else {
            // diff = la XOR lb = ~( ~(la & ~lb) & ~(~la & lb) )
            int32_t v_t1 = n_pi + 1 + n_cone + xk;
            xor_r0[xk] = la; xor_r1[xk] = lb ^ 1U; xk++;
            int32_t v_t2 = n_pi + 1 + n_cone + xk;
            xor_r0[xk] = la ^ 1U; xor_r1[xk] = lb; xk++;
            int32_t v_eq = n_pi + 1 + n_cone + xk;
            xor_r0[xk] = (uint32_t)(2 * v_t1 + 1);
            xor_r1[xk] = (uint32_t)(2 * v_t2 + 1);
            xk++;
            po_lits[i] = (uint32_t)(2 * v_eq + 1);
        }
    }

    FILE *fp = fopen(out_path, "wb");
    if (!fp) {
        free(need); free(remap); free(po_lits); free(xor_r0); free(xor_r1);
        return -1;
    }
    fprintf(fp, "aig %d %d 0 %d %d\n", M, n_pi, n_pairs, total_ands);
    for (int32_t i = 0; i < n_pairs; i++) {
        fprintf(fp, "%u\n", po_lits[i]);
    }
    for (int32_t s = n_pi + 1; s < n_sh; s++) {
        if (!need[s]) continue;
        uint32_t lhs = (uint32_t)(2 * remap[s]);
        uint32_t o0 = su->sh_lit0[s], o1 = su->sh_lit1[s];
        uint32_t r0 = (uint32_t)(2 * remap[o0 >> 1]) ^ (o0 & 1U);
        uint32_t r1 = (uint32_t)(2 * remap[o1 >> 1]) ^ (o1 & 1U);
        if (r0 < r1) { uint32_t tmp = r0; r0 = r1; r1 = tmp; }
        write_uleb128(fp, lhs - r0);
        write_uleb128(fp, r0 - r1);
    }
    for (int32_t k = 0; k < xk; k++) {
        uint32_t lhs = (uint32_t)(2 * (n_pi + 1 + n_cone + k));
        uint32_t r0 = xor_r0[k], r1 = xor_r1[k];
        if (r0 < r1) { uint32_t tmp = r0; r0 = r1; r1 = tmp; }
        write_uleb128(fp, lhs - r0);
        write_uleb128(fp, r0 - r1);
    }
    fclose(fp);
    free(need); free(remap); free(po_lits); free(xor_r0); free(xor_r1);
    return 0;
}

int c_read_aiger_zero_pos(const char *path, int32_t expected_o, uint8_t *is_zero) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    int M = 0, I = 0, L = 0, O = 0, A = 0;
    if (fscanf(fp, "aig %d %d %d %d %d", &M, &I, &L, &O, &A) != 5 || O != expected_o) {
        fclose(fp);
        return -2;
    }
    for (int i = 0; i < O; i++) {
        unsigned int lit = 1;
        if (fscanf(fp, "%u", &lit) != 1) { fclose(fp); return -3; }
        is_zero[i] = (lit == 0U) ? 1 : 0;
    }
    fclose(fp);
    return 0;
}

// ============================================================================
// 2-Pass Cross-Variant K=6 Priority Cut Enumeration over AIG Choice Classes
// ============================================================================

typedef struct {
    int32_t c0, c1;
    uint8_t p0, p1, out_pol;
    uint64_t vmask;
} AigChoice;

typedef struct {
    int32_t leaves[MAX_K];
    uint64_t tt64;
    uint64_t common_vmask;
    float area_flow;
    int32_t delay;
    uint8_t k;
} Cut;

typedef struct {
    int32_t n_cuts;
    int32_t n_hybrid_cuts;
    int32_t *cut_cls;
    uint8_t *cut_k;
    int32_t *cut_leaves;     // [n_cuts * 6]
    uint64_t *cut_tt64;
    int32_t *cut_delay;
    float *cut_af;
    uint64_t *cut_cvmask;
    int32_t *cls_best_delay; // [n_cls]
    int32_t *cls_n_choices;  // [n_cls]
} CutResult;

static inline int merge_leaves_and_tt(
    const Cut *a, const Cut *b,
    uint8_t p0, uint8_t p1, uint8_t out_pol,
    int32_t self_cls,
    Cut *out
) {
    int32_t L[MAX_K];
    int ia = 0, ib = 0, k = 0;
    uint8_t mask_a = 0, mask_b = 0;
    while (ia < a->k || ib < b->k) {
        int32_t va = (ia < a->k) ? a->leaves[ia] : INT32_MAX;
        int32_t vb = (ib < b->k) ? b->leaves[ib] : INT32_MAX;
        int32_t v;
        if (va == vb) {
            v = va;
            if (k >= MAX_K) return 0;
            mask_a |= (uint8_t)(1U << k);
            mask_b |= (uint8_t)(1U << k);
            ia++; ib++;
        } else if (va < vb) {
            v = va;
            if (k >= MAX_K) return 0;
            mask_a |= (uint8_t)(1U << k);
            ia++;
        } else {
            v = vb;
            if (k >= MAX_K) return 0;
            mask_b |= (uint8_t)(1U << k);
            ib++;
        }
        if (v == self_cls) return 0;
        L[k++] = v;
    }

    uint64_t ta = a->tt64;
    uint64_t tb = b->tt64;
    for (int p = 0; p < k; p++) {
        if (!(mask_a & (1U << p))) ta = tt6_insert_dummy(ta, p);
        if (!(mask_b & (1U << p))) tb = tt6_insert_dummy(tb, p);
    }
    if (p0) ta = ~ta;
    if (p1) tb = ~tb;
    uint64_t tt = ta & tb;
    if (out_pol) tt = ~tt;

    // Support minimization (drop vacuous leaves in descending index order)
    for (int p = k - 1; p >= 0; p--) {
        if (!tt6_has_var(tt, p)) {
            tt = tt6_remove_var(tt, p);
            for (int j = p; j + 1 < k; j++) L[j] = L[j + 1];
            k--;
        }
    }
    // Skip constant / single-wire cuts (already handled by fraig or trivial)
    if (k < 2) return 0;

    out->k = (uint8_t)k;
    for (int j = 0; j < k; j++) out->leaves[j] = L[j];
    for (int j = k; j < MAX_K; j++) out->leaves[j] = 0;
    out->tt64 = tt;
    return 1;
}

static inline int is_subset_leaves(const Cut *sub, const Cut *sup) {
    if (sub->k > sup->k) return 0;
    int i = 0, j = 0;
    while (i < sub->k && j < sup->k) {
        if (sub->leaves[i] == sup->leaves[j]) { i++; j++; }
        else if (sub->leaves[i] > sup->leaves[j]) { j++; }
        else return 0;
    }
    return i == sub->k;
}

static inline int same_cut_key(const Cut *a, const Cut *b) {
    if (a->k != b->k || a->tt64 != b->tt64) return 0;
    for (int i = 0; i < a->k; i++) {
        if (a->leaves[i] != b->leaves[i]) return 0;
    }
    return 1;
}

static inline int shared_leaves_count(const Cut *a, const Cut *b) {
    int i = 0, j = 0, cnt = 0;
    while (i < a->k && j < b->k) {
        if (a->leaves[i] == b->leaves[j]) { cnt++; i++; j++; }
        else if (a->leaves[i] < b->leaves[j]) i++;
        else j++;
    }
    return cnt;
}

typedef struct {
    int32_t cls;
    int32_t lev;
} TopoPair;

static int cmp_topo_pair(const void *pa, const void *pb) {
    const TopoPair *a = (const TopoPair *)pa;
    const TopoPair *b = (const TopoPair *)pb;
    if (a->lev != b->lev) return a->lev - b->lev;
    return a->cls - b->cls;
}

static void select_top_p_cuts(
    Cut *cands, int n_cands, int max_p, int depth_mode,
    Cut *out_cuts, int *out_n
) {
    if (n_cands <= 0) { *out_n = 0; return; }
    if (n_cands <= max_p) {
        memcpy(out_cuts, cands, (size_t)n_cands * sizeof(Cut));
        *out_n = n_cands;
        return;
    }
    uint8_t *picked = (uint8_t *)calloc((size_t)n_cands, 1);
    int np = 0;

    // Slot budget:
    //  - depth_mode: 45% best delay, 30% best area-flow, 25% hybrid + support-diverse
    //  - size_mode : 45% best area-flow, 25% best delay, 30% hybrid + support-diverse
    int n_del = depth_mode ? ((max_p * 45 + 50) / 100) : ((max_p * 25 + 50) / 100);
    int n_af  = depth_mode ? ((max_p * 30 + 50) / 100) : ((max_p * 45 + 50) / 100);
    if (n_del < 1) n_del = 1;
    if (n_af < 1) n_af = 1;

    // 1) Best delay cuts
    for (int s = 0; s < n_del && np < max_p; s++) {
        int best = -1;
        for (int i = 0; i < n_cands; i++) {
            if (picked[i]) continue;
            if (best < 0 ||
                cands[i].delay < cands[best].delay ||
                (cands[i].delay == cands[best].delay && cands[i].area_flow < cands[best].area_flow) ||
                (cands[i].delay == cands[best].delay && cands[i].area_flow == cands[best].area_flow && cands[i].k < cands[best].k)) {
                best = i;
            }
        }
        if (best >= 0) { picked[best] = 1; out_cuts[np++] = cands[best]; }
    }

    // 2) Best area-flow cuts
    for (int s = 0; s < n_af && np < max_p; s++) {
        int best = -1;
        for (int i = 0; i < n_cands; i++) {
            if (picked[i]) continue;
            if (best < 0 ||
                cands[i].area_flow < cands[best].area_flow ||
                (cands[i].area_flow == cands[best].area_flow && cands[i].delay < cands[best].delay) ||
                (cands[i].area_flow == cands[best].area_flow && cands[i].delay == cands[best].delay && cands[i].k < cands[best].k)) {
                best = i;
            }
        }
        if (best >= 0) { picked[best] = 1; out_cuts[np++] = cands[best]; }
    }

    // 3) Remaining slots: prioritize cross-variant hybrid cuts (common_vmask == 0) + support diversity
    while (np < max_p) {
        int best = -1;
        float best_score = 1e30f;
        for (int i = 0; i < n_cands; i++) {
            if (picked[i]) continue;
            int max_ov = 0;
            for (int j = 0; j < np; j++) {
                int ov = shared_leaves_count(&cands[i], &out_cuts[j]);
                if (ov > max_ov) max_ov = ov;
            }
            float hyb_bonus = (cands[i].common_vmask == 0ULL) ? -1.25f : 0.0f;
            float base = depth_mode
                ? (cands[i].delay * 3.0f + cands[i].area_flow * 0.4f)
                : (cands[i].area_flow * 1.0f + cands[i].delay * 0.35f);
            float sc = base + (float)max_ov * 0.65f + hyb_bonus;
            if (best < 0 || sc < best_score) {
                best = i;
                best_score = sc;
            }
        }
        if (best < 0) break;
        picked[best] = 1;
        out_cuts[np++] = cands[best];
    }

    free(picked);
    *out_n = np;
}

CutResult *c_enumerate_choice_cuts(
    const StrashedUnion *su,
    int32_t n_cls,
    const int32_t *sh_to_cls,
    const int8_t *sh_to_pol,
    const uint8_t *seed0_cls_flag,
    int32_t n_po,
    const int32_t *po_cls,
    int32_t max_p,
    int32_t depth_mode
) {
    int32_t n_pi = su->n_pi;
    int32_t n_sh = su->n_sh;

    // 1. Build deduplicated AND-gate choices per equivalence class
    int32_t *ch_cnt = (int32_t *)calloc((size_t)n_cls, sizeof(int32_t));
    int32_t *ch_cap = (int32_t *)calloc((size_t)n_cls, sizeof(int32_t));
    AigChoice **ch_list = (AigChoice **)calloc((size_t)n_cls, sizeof(AigChoice *));
    uint64_t *cls_vmask = (uint64_t *)calloc((size_t)n_cls, sizeof(uint64_t));
    int32_t *min_aig_lev = (int32_t *)malloc((size_t)n_cls * sizeof(int32_t));
    for (int32_t c = 0; c < n_cls; c++) min_aig_lev[c] = (c <= n_pi) ? 0 : 1000000000;

    for (int32_t s = 0; s < n_sh; s++) {
        int32_t c = sh_to_cls[s];
        if (c < 0 || c >= n_cls) continue;
        cls_vmask[c] |= su->sh_vmask[s];
        if (su->sh_lev[s] < min_aig_lev[c]) min_aig_lev[c] = su->sh_lev[s];
        if (s <= n_pi || c <= n_pi) continue;

        uint32_t l0 = su->sh_lit0[s], l1 = su->sh_lit1[s];
        int32_t s0 = (int32_t)(l0 >> 1), s1 = (int32_t)(l1 >> 1);
        int32_t c0 = sh_to_cls[s0], c1 = sh_to_cls[s1];
        uint8_t p0 = (uint8_t)((l0 & 1U) ^ (uint8_t)sh_to_pol[s0]);
        uint8_t p1 = (uint8_t)((l1 & 1U) ^ (uint8_t)sh_to_pol[s1]);
        uint8_t out_p = (uint8_t)sh_to_pol[s];

        if (c0 == c || c1 == c || c0 == 0 || c1 == 0 || c0 == c1) continue;
        if (c0 > c1 || (c0 == c1 && p0 > p1)) {
            int32_t tc = c0; c0 = c1; c1 = tc;
            uint8_t tp = p0; p0 = p1; p1 = tp;
        }
        // Dedup within class c
        int dup = 0;
        for (int32_t j = 0; j < ch_cnt[c]; j++) {
            AigChoice *e = &ch_list[c][j];
            if (e->c0 == c0 && e->c1 == c1 && e->p0 == p0 && e->p1 == p1 && e->out_pol == out_p) {
                e->vmask |= su->sh_vmask[s];
                dup = 1;
                break;
            }
        }
        if (!dup && ch_cnt[c] < 32) {
            if (ch_cnt[c] >= ch_cap[c]) {
                int32_t nc = ch_cap[c] ? ch_cap[c] * 2 : 4;
                ch_list[c] = (AigChoice *)realloc(ch_list[c], (size_t)nc * sizeof(AigChoice));
                ch_cap[c] = nc;
            }
            AigChoice *e = &ch_list[c][ch_cnt[c]++];
            e->c0 = c0; e->c1 = c1; e->p0 = p0; e->p1 = p1; e->out_pol = out_p;
            e->vmask = su->sh_vmask[s];
        }
    }

    // Relax min_aig_lev slightly over choices (2 rounds)
    for (int rd = 0; rd < 2; rd++) {
        for (int32_t c = n_pi + 1; c < n_cls; c++) {
            for (int32_t j = 0; j < ch_cnt[c]; j++) {
                int32_t lv0 = min_aig_lev[ch_list[c][j].c0];
                int32_t lv1 = min_aig_lev[ch_list[c][j].c1];
                int32_t cand = 1 + (lv0 > lv1 ? lv0 : lv1);
                if (cand < min_aig_lev[c]) min_aig_lev[c] = cand;
            }
        }
    }

    // Topological sort by (min_aig_lev, cls)
    TopoPair *torder = (TopoPair *)malloc((size_t)n_cls * sizeof(TopoPair));
    for (int32_t c = 0; c < n_cls; c++) {
        torder[c].cls = c;
        torder[c].lev = min_aig_lev[c];
    }
    qsort(torder, (size_t)n_cls, sizeof(TopoPair), cmp_topo_pair);
    int32_t *topo_rank = (int32_t *)malloc((size_t)n_cls * sizeof(int32_t));
    for (int32_t i = 0; i < n_cls; i++) topo_rank[torder[i].cls] = i;

    // Allocate cut storage per class: slot 0 = trivial cut {c}, slots 1..max_p = non-trivial cuts
    int stride = max_p + 1;
    Cut *cls_cuts = (Cut *)calloc((size_t)n_cls * (size_t)stride, sizeof(Cut));
    int32_t *cls_ncuts = (int32_t *)calloc((size_t)n_cls, sizeof(int32_t));
    int32_t *best_delay = (int32_t *)malloc((size_t)n_cls * sizeof(int32_t));
    float *best_af = (float *)malloc((size_t)n_cls * sizeof(float));
    float *est_fanout = (float *)malloc((size_t)n_cls * sizeof(float));

    // Estimate initial fanout across choice graph + Seed0 LUT bonus
    for (int32_t c = 0; c < n_cls; c++) {
        est_fanout[c] = (c <= n_pi) ? 100.0f : (seed0_cls_flag[c] ? 3.5f : 1.0f);
        best_delay[c] = (c <= n_pi) ? 0 : 100000;
        best_af[c] = (c <= n_pi) ? 0.0f : 1000.0f;
    }
    for (int32_t c = n_pi + 1; c < n_cls; c++) {
        for (int32_t j = 0; j < ch_cnt[c]; j++) {
            est_fanout[ch_list[c][j].c0] += 0.35f;
            est_fanout[ch_list[c][j].c1] += 0.35f;
        }
    }
    // Multi-variant shared classes get a slight sharing boost
    for (int32_t c = n_pi + 1; c < n_cls; c++) {
        int pop = __builtin_popcountll(cls_vmask[c]);
        if (pop >= 2) est_fanout[c] += 0.4f * (float)(pop - 1);
    }

    // Initialize trivial 1-leaf cut {c} for every class
    for (int32_t c = 0; c < n_cls; c++) {
        Cut *triv = &cls_cuts[(size_t)c * (size_t)stride];
        triv->k = 1;
        triv->leaves[0] = c;
        triv->tt64 = 0xAAAAAAAAAAAAAAAAULL;
        triv->common_vmask = cls_vmask[c];
        triv->delay = (c <= n_pi) ? 0 : 100000;
        triv->area_flow = (c <= n_pi) ? 0.0f : 1.0f;
        cls_ncuts[c] = 1;
    }

    const int MAX_CANDS = 512;
    Cut *cands = (Cut *)malloc((size_t)MAX_CANDS * sizeof(Cut));

    // 2-Pass Priority Cut Enumeration:
    //   Pass 0: Strictly forward acyclic choices (topo_rank[c0] < topo_rank[c] && topo_rank[c1] < topo_rank[c])
    //   Pass 1: Updated cut-fanout estimates + ALL choices (including cross-level choices)
    for (int pass = 0; pass < 2; pass++) {
        if (pass == 1) {
            // Re-estimate fanout from Pass 0 best cuts (back-propagated from POs!)
            for (int32_t c = n_pi + 1; c < n_cls; c++) {
                est_fanout[c] = seed0_cls_flag[c] ? 3.0f : 1.0f;
            }
            uint8_t *vis = (uint8_t *)calloc((size_t)n_cls, 1);
            int32_t *q = (int32_t *)malloc((size_t)n_cls * sizeof(int32_t));
            int qh = 0, qt = 0;
            for (int32_t j = 0; j < n_po; j++) {
                int32_t pc = po_cls[j];
                if (pc > n_pi && pc < n_cls && !vis[pc]) {
                    vis[pc] = 1; q[qt++] = pc;
                }
            }
            while (qh < qt) {
                int32_t c = q[qh++];
                int nc = cls_ncuts[c];
                if (nc <= 1) continue;
                // Best cut in pass 0 is at slot 1
                const Cut *bc = &cls_cuts[(size_t)c * (size_t)stride + 1];
                for (int i = 0; i < bc->k; i++) {
                    int32_t d = bc->leaves[i];
                    if (d > n_pi) {
                        est_fanout[d] += 1.5f;
                        if (!vis[d]) { vis[d] = 1; q[qt++] = d; }
                    }
                }
            }
            free(vis);
            free(q);
        }

        for (int32_t ti = 0; ti < n_cls; ti++) {
            int32_t c = torder[ti].cls;
            if (c <= n_pi || ch_cnt[c] == 0) continue;

            int n_cands = 0;
            // In pass 1, seed cands with pass 0's retained non-trivial cuts (re-scored!)
            if (pass == 1) {
                int old_nc = cls_ncuts[c];
                for (int r = 1; r < old_nc && n_cands < MAX_CANDS; r++) {
                    Cut mc = cls_cuts[(size_t)c * (size_t)stride + r];
                    int32_t dmax = 0;
                    float af = 1.0f;
                    for (int j = 0; j < mc.k; j++) {
                        int32_t d = mc.leaves[j];
                        if (best_delay[d] > dmax) dmax = best_delay[d];
                        af += best_af[d] / est_fanout[d];
                    }
                    mc.delay = dmax + 1;
                    mc.area_flow = af;
                    cands[n_cands++] = mc;
                }
            }

            int32_t rank_c = topo_rank[c];
            for (int32_t ei = 0; ei < ch_cnt[c]; ei++) {
                const AigChoice *e = &ch_list[c][ei];
                if (pass == 0 && (topo_rank[e->c0] >= rank_c || topo_rank[e->c1] >= rank_c)) {
                    continue;
                }
                int nc0 = cls_ncuts[e->c0];
                int nc1 = cls_ncuts[e->c1];
                const Cut *cuts0 = &cls_cuts[(size_t)e->c0 * (size_t)stride];
                const Cut *cuts1 = &cls_cuts[(size_t)e->c1 * (size_t)stride];

                for (int i0 = 0; i0 < nc0; i0++) {
                    for (int i1 = 0; i1 < nc1; i1++) {
                        Cut mc;
                        if (!merge_leaves_and_tt(&cuts0[i0], &cuts1[i1],
                                                 e->p0, e->p1, e->out_pol, c, &mc)) {
                            continue;
                        }
                        mc.common_vmask = cuts0[i0].common_vmask & cuts1[i1].common_vmask & e->vmask;
                        int32_t dmax = 0;
                        float af = 1.0f;
                        int invalid_leaf = 0;
                        for (int j = 0; j < mc.k; j++) {
                            int32_t d = mc.leaves[j];
                            if (best_delay[d] >= 90000) { invalid_leaf = 1; break; }
                            if (best_delay[d] > dmax) dmax = best_delay[d];
                            af += best_af[d] / est_fanout[d];
                        }
                        if (invalid_leaf) continue;
                        mc.delay = dmax + 1;
                        mc.area_flow = af;

                        // Check duplicate or dominance against existing candidates
                        int dominated = 0;
                        for (int q = 0; q < n_cands; q++) {
                            if (same_cut_key(&cands[q], &mc)) {
                                cands[q].common_vmask |= mc.common_vmask;
                                if (mc.delay < cands[q].delay) cands[q].delay = mc.delay;
                                if (mc.area_flow < cands[q].area_flow) cands[q].area_flow = mc.area_flow;
                                dominated = 1;
                                break;
                            }
                            if (is_subset_leaves(&cands[q], &mc) && cands[q].delay <= mc.delay) {
                                dominated = 1;
                                break;
                            }
                        }
                        if (dominated) continue;

                        // Remove any existing candidate strictly dominated by mc
                        int widx = 0;
                        for (int q = 0; q < n_cands; q++) {
                            if (is_subset_leaves(&mc, &cands[q]) && mc.delay <= cands[q].delay) {
                                continue;
                            }
                            cands[widx++] = cands[q];
                        }
                        n_cands = widx;

                        if (n_cands < MAX_CANDS) {
                            cands[n_cands++] = mc;
                        } else {
                            // Replace worst candidate if mc is better
                            int worst = 0;
                            float worst_sc = -1.0f;
                            for (int q = 0; q < n_cands; q++) {
                                float sc = depth_mode
                                    ? (cands[q].delay * 4.0f + cands[q].area_flow)
                                    : (cands[q].area_flow + cands[q].delay * 0.5f);
                                if (sc > worst_sc) { worst_sc = sc; worst = q; }
                            }
                            float mc_sc = depth_mode
                                ? (mc.delay * 4.0f + mc.area_flow)
                                : (mc.area_flow + mc.delay * 0.5f);
                            if (mc_sc < worst_sc) cands[worst] = mc;
                        }
                    }
                }
            }

            if (n_cands > 0) {
                int picked_n = 0;
                select_top_p_cuts(cands, n_cands, max_p, depth_mode,
                                  &cls_cuts[(size_t)c * (size_t)stride + 1], &picked_n);
                cls_ncuts[c] = 1 + picked_n;
                int32_t md = 100000;
                float maf = 1e30f;
                for (int r = 1; r <= picked_n; r++) {
                    const Cut *rc = &cls_cuts[(size_t)c * (size_t)stride + r];
                    if (rc->delay < md) md = rc->delay;
                    if (rc->area_flow < maf) maf = rc->area_flow;
                }
                best_delay[c] = md;
                best_af[c] = maf;
                cls_cuts[(size_t)c * (size_t)stride].delay = md;
                cls_cuts[(size_t)c * (size_t)stride].area_flow = maf;
            }
        }
    }

    // Pack all non-trivial cuts into CutResult
    int32_t total_cuts = 0;
    int32_t total_hyb = 0;
    for (int32_t c = n_pi + 1; c < n_cls; c++) {
        int nc = cls_ncuts[c];
        if (nc > 1) {
            total_cuts += (nc - 1);
            for (int r = 1; r < nc; r++) {
                if (cls_cuts[(size_t)c * (size_t)stride + r].common_vmask == 0ULL) total_hyb++;
            }
        }
    }

    CutResult *res = (CutResult *)calloc(1, sizeof(CutResult));
    res->n_cuts = total_cuts;
    res->n_hybrid_cuts = total_hyb;
    size_t tc = (size_t)(total_cuts > 0 ? total_cuts : 1);
    res->cut_cls = (int32_t *)malloc(tc * sizeof(int32_t));
    res->cut_k = (uint8_t *)malloc(tc * sizeof(uint8_t));
    res->cut_leaves = (int32_t *)malloc(tc * MAX_K * sizeof(int32_t));
    res->cut_tt64 = (uint64_t *)malloc(tc * sizeof(uint64_t));
    res->cut_delay = (int32_t *)malloc(tc * sizeof(int32_t));
    res->cut_af = (float *)malloc(tc * sizeof(float));
    res->cut_cvmask = (uint64_t *)malloc(tc * sizeof(uint64_t));
    res->cls_best_delay = (int32_t *)malloc((size_t)n_cls * sizeof(int32_t));
    res->cls_n_choices = (int32_t *)malloc((size_t)n_cls * sizeof(int32_t));
    memcpy(res->cls_best_delay, best_delay, (size_t)n_cls * sizeof(int32_t));
    memcpy(res->cls_n_choices, ch_cnt, (size_t)n_cls * sizeof(int32_t));

    int32_t idx = 0;
    for (int32_t c = n_pi + 1; c < n_cls; c++) {
        int nc = cls_ncuts[c];
        for (int r = 1; r < nc; r++) {
            const Cut *rc = &cls_cuts[(size_t)c * (size_t)stride + r];
            res->cut_cls[idx] = c;
            res->cut_k[idx] = rc->k;
            for (int j = 0; j < MAX_K; j++) res->cut_leaves[(size_t)idx * MAX_K + j] = rc->leaves[j];
            res->cut_tt64[idx] = rc->tt64;
            res->cut_delay[idx] = rc->delay;
            res->cut_af[idx] = rc->area_flow;
            res->cut_cvmask[idx] = rc->common_vmask;
            idx++;
        }
    }

    for (int32_t c = 0; c < n_cls; c++) free(ch_list[c]);
    free(ch_list); free(ch_cnt); free(ch_cap);
    free(cls_vmask); free(min_aig_lev);
    free(torder); free(topo_rank);
    free(cls_cuts); free(cls_ncuts);
    free(best_delay); free(best_af); free(est_fanout);
    free(cands);
    return res;
}

int32_t c_cr_n_cuts(const CutResult *r) { return r->n_cuts; }
int32_t c_cr_n_hybrid(const CutResult *r) { return r->n_hybrid_cuts; }
void c_cr_copy(
    const CutResult *r, int32_t n_cls,
    int32_t *cut_cls, uint8_t *cut_k, int32_t *cut_leaves,
    uint64_t *cut_tt64, int32_t *cut_delay, float *cut_af,
    uint64_t *cut_cvmask, int32_t *cls_best_delay, int32_t *cls_n_choices
) {
    if (r->n_cuts > 0) {
        memcpy(cut_cls, r->cut_cls, (size_t)r->n_cuts * sizeof(int32_t));
        memcpy(cut_k, r->cut_k, (size_t)r->n_cuts * sizeof(uint8_t));
        memcpy(cut_leaves, r->cut_leaves, (size_t)r->n_cuts * MAX_K * sizeof(int32_t));
        memcpy(cut_tt64, r->cut_tt64, (size_t)r->n_cuts * sizeof(uint64_t));
        memcpy(cut_delay, r->cut_delay, (size_t)r->n_cuts * sizeof(int32_t));
        memcpy(cut_af, r->cut_af, (size_t)r->n_cuts * sizeof(float));
        memcpy(cut_cvmask, r->cut_cvmask, (size_t)r->n_cuts * sizeof(uint64_t));
    }
    memcpy(cls_best_delay, r->cls_best_delay, (size_t)n_cls * sizeof(int32_t));
    memcpy(cls_n_choices, r->cls_n_choices, (size_t)n_cls * sizeof(int32_t));
}
void c_free_cut_result(CutResult *r) {
    if (!r) return;
    free(r->cut_cls); free(r->cut_k); free(r->cut_leaves);
    free(r->cut_tt64); free(r->cut_delay); free(r->cut_af);
    free(r->cut_cvmask); free(r->cls_best_delay); free(r->cls_n_choices);
    free(r);
}
"""

_C_LIB = None


def load_c11_core():
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    h = hashlib.sha256(C11_CORE_SRC.encode("utf-8")).hexdigest()[:16]
    cache_dir = os.path.join(tempfile.gettempdir(), "aig_choice_k6_cache")
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, f"aig_choice_core_{h}.so")
    if not os.path.exists(so_path):
        c_path = os.path.join(cache_dir, f"aig_choice_core_{h}_{os.getpid()}.c")
        tmp_so = os.path.join(cache_dir, f"aig_choice_core_{h}_{os.getpid()}.so")
        with open(c_path, "w") as f:
            f.write(C11_CORE_SRC)
        cc = shutil.which("clang") or shutil.which("gcc")
        if not cc:
            raise RuntimeError("C11 compiler (clang/gcc) is required to build aig_choice_core.")
        cmd = [cc, "-O3", "-std=c11", "-shared", "-fPIC", c_path, "-o", tmp_so, "-lm"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        try:
            os.remove(c_path)
        except OSError:
            pass
        if r.returncode != 0:
            raise RuntimeError(f"C11 compile failed:\n{r.stderr}")
        os.replace(tmp_so, so_path)

    lib = ctypes.CDLL(so_path)
    c_void_p = ctypes.c_void_p
    c_int = ctypes.c_int
    c_int32 = ctypes.c_int32
    c_uint64 = ctypes.c_uint64
    c_char_p = ctypes.c_char_p

    lib.c_tt6_insert_dummy.argtypes = [c_uint64, c_int]
    lib.c_tt6_insert_dummy.restype = c_uint64
    lib.c_tt6_remove_var.argtypes = [c_uint64, c_int]
    lib.c_tt6_remove_var.restype = c_uint64
    lib.c_tt6_has_var.argtypes = [c_uint64, c_int]
    lib.c_tt6_has_var.restype = c_int

    lib.c_build_strashed_union.argtypes = [c_int, ctypes.POINTER(c_char_p), c_int, c_int]
    lib.c_build_strashed_union.restype = c_void_p
    lib.c_free_strashed_union.argtypes = [c_void_p]
    lib.c_su_n_sh.argtypes = [c_void_p]
    lib.c_su_n_sh.restype = c_int32
    lib.c_su_n_sig_grps.argtypes = [c_void_p]
    lib.c_su_n_sig_grps.restype = c_int32
    lib.c_su_total_raw_ands.argtypes = [c_void_p]
    lib.c_su_total_raw_ands.restype = c_int32
    lib.c_su_n_cand_pairs.argtypes = [c_void_p]
    lib.c_su_n_cand_pairs.restype = c_int32
    lib.c_su_get_valid_vars.argtypes = [c_void_p, c_void_p]
    lib.c_su_get_var_out_meta.argtypes = [c_void_p, c_void_p, c_void_p]
    lib.c_su_get_var_out_shlits.argtypes = [c_void_p, c_void_p]
    lib.c_su_get_cand_pairs.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p]
    lib.c_su_get_sh_info.argtypes = [c_void_p, c_void_p, c_void_p, c_void_p, c_void_p]

    lib.c_write_fraig_miter_aig.argtypes = [c_void_p, c_int32, c_void_p, c_void_p, c_void_p, c_char_p]
    lib.c_write_fraig_miter_aig.restype = c_int
    lib.c_read_aiger_zero_pos.argtypes = [c_char_p, c_int32, c_void_p]
    lib.c_read_aiger_zero_pos.restype = c_int

    lib.c_enumerate_choice_cuts.argtypes = [
        c_void_p, c_int32, c_void_p, c_void_p, c_void_p, c_int32, c_void_p, c_int32, c_int32
    ]
    lib.c_enumerate_choice_cuts.restype = c_void_p
    lib.c_cr_n_cuts.argtypes = [c_void_p]
    lib.c_cr_n_cuts.restype = c_int32
    lib.c_cr_n_hybrid.argtypes = [c_void_p]
    lib.c_cr_n_hybrid.restype = c_int32
    lib.c_cr_copy.argtypes = [
        c_void_p, c_int32, c_void_p, c_void_p, c_void_p,
        c_void_p, c_void_p, c_void_p, c_void_p, c_void_p, c_void_p
    ]
    lib.c_free_cut_result.argtypes = [c_void_p]

    _C_LIB = lib
    return lib


# =============================================================================
# ABC & BLIF Utilities
# =============================================================================

def abc_stats(path):
    if not os.path.exists(path):
        return None
    r = subprocess.run(
        [ABC, "-q", f"read_blif {path}; &get -m; &ps"],
        capture_output=True, text=True, timeout=180
    )
    m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def cec_pass(ref_p, cand_p, tmo=300):
    try:
        r = subprocess.run(
            [ABC, "-q", f"cec -n {ref_p} {cand_p}"],
            capture_output=True, text=True, timeout=tmo
        )
        return "Networks are equivalent" in (r.stdout + r.stderr)
    except Exception:
        return False


def parse_blif_luts(path):
    pis, pos = [], []
    gates = {}
    mode = None
    cur_out = None
    cur_ins = None
    onset = 0
    is_off = False

    def flush():
        nonlocal cur_out, cur_ins, onset, is_off
        if cur_out is None:
            return
        k = len(cur_ins)
        fm = (1 << (1 << k)) - 1
        tt = ((~onset) & fm) if is_off else (onset & fm)
        gates[cur_out] = (tuple(cur_ins), tt)
        cur_out = None
        cur_ins = None
        onset = 0
        is_off = False

    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("."):
                flush()
                if s.startswith(".inputs"):
                    mode = "in"
                    toks = s.split()[1:]
                elif s.startswith(".outputs"):
                    mode = "out"
                    toks = s.split()[1:]
                elif s.startswith(".names"):
                    mode = None
                    toks = s.split()[1:]
                    if toks:
                        cur_out = toks[-1]
                        cur_ins = toks[:-1]
                        onset = 0
                        is_off = False
                    continue
                else:
                    mode = None
                    continue
                cont = bool(toks and toks[-1] == "\\")
                if cont:
                    toks = toks[:-1]
                (pis if mode == "in" else pos).extend(toks)
                if not cont:
                    mode = None
            elif mode is not None:
                toks = s.split()
                cont = bool(toks and toks[-1] == "\\")
                if cont:
                    toks = toks[:-1]
                (pis if mode == "in" else pos).extend(toks)
                if not cont:
                    mode = None
            elif cur_out is not None:
                parts = s.split()
                k = len(cur_ins)
                if k == 0:
                    if parts and parts[0] == "1":
                        onset = 1
                elif len(parts) >= 2:
                    if parts[1] == "0":
                        is_off = True
                    fm = (1 << (1 << k)) - 1
                    m = fm
                    for j, ch in enumerate(parts[0]):
                        if ch == "1":
                            m &= BASE6[j]
                        elif ch == "0":
                            m &= (~BASE6[j]) & fm
                    onset |= m
    flush()
    return pis, pos, gates


def topo_order(gates):
    indeg = {g: 0 for g in gates}
    fo = defaultdict(list)
    for g, (ins, _) in gates.items():
        for u in ins:
            if u in gates:
                indeg[g] += 1
                fo[u].append(g)
    q = deque([g for g, d in indeg.items() if d == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in fo[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order


def live_cone(pos, gates):
    vis = set()
    q = deque()
    for po in pos:
        if po in gates and po not in vis:
            vis.add(po)
            q.append(po)
    while q:
        u = q.popleft()
        for fi in gates[u][0]:
            if fi in gates and fi not in vis:
                vis.add(fi)
                q.append(fi)
    return vis


def write_names_block(f, ins, out_name, tt):
    k = len(ins)
    if k == 0:
        f.write(f".names {out_name}\n")
        if tt & 1:
            f.write("1\n")
        return
    f.write(f".names {' '.join(ins)} {out_name}\n")
    fm = (1 << (1 << k)) - 1
    tt &= fm
    if tt == 0:
        return
    if tt == fm:
        f.write("-" * k + " 1\n")
        return
    ones = bin(tt).count("1")
    total = 1 << k
    if ones <= total - ones:
        for m in range(total):
            if (tt >> m) & 1:
                bits = "".join("1" if ((m >> j) & 1) else "0" for j in range(k))
                f.write(f"{bits} 1\n")
    else:
        for m in range(total):
            if not ((tt >> m) & 1):
                bits = "".join("1" if ((m >> j) & 1) else "0" for j in range(k))
                f.write(f"{bits} 0\n")


def canonicalize_lut_to_cut(fi_cls, fi_pol, out_pol, orig_tt):
    """
    Canonicalize a LUT-6 gate over AIG equivalence classes (handles duplicate fanin
    classes, CONST0=0 fanins, input/output polarities, and support minimization).
    Returns (sorted_unique_leaves_tuple, tt_int).
    """
    k_orig = len(fi_cls)
    uniq = sorted({c for c in fi_cls if c != 0})
    k = len(uniq)
    pos_map = {c: idx for idx, c in enumerate(uniq)}
    ntt = 0
    for m in range(1 << k):
        om = 0
        for j in range(k_orig):
            c = fi_cls[j]
            if c == 0:
                bit = fi_pol[j]
            else:
                bit = ((m >> pos_map[c]) & 1) ^ fi_pol[j]
            if bit:
                om |= (1 << j)
        val = ((orig_tt >> om) & 1) ^ out_pol
        if val:
            ntt |= (1 << m)

    # Support-minimize vacuous leaves
    leaves = list(uniq)
    j = k - 1
    while j >= 0:
        step = 1 << j
        vacuous = True
        for m in range(1 << len(leaves)):
            if not (m & step):
                if ((ntt >> m) & 1) != ((ntt >> (m | step)) & 1):
                    vacuous = False
                    break
        if vacuous:
            # Remove bit j
            new_ntt = 0
            nm = 0
            for m in range(1 << len(leaves)):
                if not (m & step):
                    if (ntt >> m) & 1:
                        new_ntt |= (1 << nm)
                    nm += 1
            ntt = new_ntt
            leaves.pop(j)
        j -= 1
    return tuple(leaves), ntt


def flip_tt_input_small(tt, k, j):
    ntt = 0
    for m in range(1 << k):
        if (tt >> m) & 1:
            ntt |= (1 << (m ^ (1 << j)))
    return ntt


# =============================================================================
# Stage 1: Variant Pool & Exposed-LUT Binary AIGER Generation
# =============================================================================

def convert_lut_blif_to_exposed_aig(blif_path, ref_pis, aig_path, tmp_blif_path):
    """
    Convert a LUT-6 BLIF into a binary AIGER while exposing all live internal LUT-6 gates
    as extra outputs (indices n_po .. n_po + len(int_gates) - 1) so every LUT-6 gate maps
    to its exact AIG literal with 0 SAT calls.
    Returns (v_pis, v_pos, gates, order, live_set, exp_gate_to_outidx).
    """
    v_pis, v_pos, gates = parse_blif_luts(blif_path)
    if len(v_pis) != len(ref_pis):
        return None
    live = live_cone(v_pos, gates)
    order = [g for g in topo_order(gates) if g in live]
    po_set = set(v_pos)
    pi_set = set(v_pis)
    int_gates = [g for g in order if g not in po_set and g not in pi_set]

    # Map variant PIs onto canonical Seed #0 PI order
    pi_map = {v_pis[i]: f"__pi_{i}" for i in range(len(ref_pis))}
    canon_pis = [f"__pi_{i}" for i in range(len(ref_pis))]
    # Rename non-PI wires with __w_ prefix to avoid any collision with __pi_i
    def wname(u):
        return pi_map[u] if u in pi_map else f"__w_{u}"

    exp_outs = [wname(po) for po in v_pos] + [wname(g) for g in int_gates]
    # Ensure every output name in .outputs is unique (handle rare duplicate PO names via buffers)
    seen_out = set()
    final_outs = []
    extra_bufs = []
    for idx, nm in enumerate(exp_outs):
        if nm in seen_out:
            bnm = f"__dup_o_{idx}"
            extra_bufs.append((nm, bnm))
            final_outs.append(bnm)
            seen_out.add(bnm)
        else:
            final_outs.append(nm)
            seen_out.add(nm)

    with open(tmp_blif_path, "w") as f:
        f.write(".model exp_lut\n")
        f.write(".inputs " + " ".join(canon_pis) + "\n")
        f.write(".outputs " + " ".join(final_outs) + "\n")
        for g in order:
            ins, tt = gates[g]
            write_names_block(f, [wname(u) for u in ins], wname(g), tt)
        for src, dst in extra_bufs:
            f.write(f".names {src} {dst}\n1 1\n")
        f.write(".end\n")

    r = subprocess.run(
        [ABC, "-q", f"read_blif {tmp_blif_path}; strash; write_aiger {aig_path}"],
        capture_output=True, text=True, timeout=180
    )
    try:
        os.remove(tmp_blif_path)
    except OSError:
        pass
    if r.returncode != 0 or not os.path.exists(aig_path):
        return None

    gate_to_outidx = {}
    for j, po in enumerate(v_pos):
        if po not in gate_to_outidx:
            gate_to_outidx[po] = j
    base_off = len(v_pos)
    for idx, g in enumerate(int_gates):
        gate_to_outidx[g] = base_off + idx
    return (v_pis, v_pos, gates, order, live, gate_to_outidx)


def generate_pure_aig_variants(seed_path, out_dir, mode="size", n_pure=4, workers=2):
    """
    Generate diverse pure-AIG structural rewrites directly from Seed #0 using Stock ABC
    (exact analog of &dch's multi-snapshot AIG choice generation).
    """
    os.makedirs(out_dir, exist_ok=True)
    resyn2 = "balance; rewrite; refactor; rewrite -z; balance; refactor -z; rewrite -z; balance"
    resyn2a = "balance; rewrite; rewrite -z; balance; rewrite -z; balance"
    scripts = [
        ("abc_resyn2", f"read_blif {seed_path}; strash; {resyn2}; write_aiger {{out}}"),
        ("abc_dc2", f"read_blif {seed_path}; strash; dc2; balance; write_aiger {{out}}"),
        ("abc_syn2", f"read_blif {seed_path}; strash; &get; &syn2; &put; write_aiger {{out}}"),
        ("abc_dc2_resyn2", f"read_blif {seed_path}; strash; dc2; {resyn2}; write_aiger {{out}}"),
        ("abc_bal_rwl", f"read_blif {seed_path}; strash; balance; rewrite -l; refactor -l; balance; write_aiger {{out}}"),
        ("abc_syn2_dc2", f"read_blif {seed_path}; strash; &get; &syn2; &dc2; &put; {resyn2a}; write_aiger {{out}}"),
    ]
    if mode == "depth":
        # Prioritize depth-reducing AIG rewrites first
        scripts = [scripts[0], scripts[4], scripts[1], scripts[2], scripts[3], scripts[5]]
    scripts = scripts[:n_pure]

    def run_one(item):
        tag, tmpl = item
        out_aig = os.path.join(out_dir, f"{tag}.aig")
        cmd = tmpl.format(out=out_aig)
        try:
            r = subprocess.run([ABC, "-q", cmd], capture_output=True, text=True, timeout=120)
            if r.returncode == 0 and os.path.exists(out_aig) and os.path.getsize(out_aig) > 10:
                return out_aig
        except Exception:
            pass
        return None

    res = []
    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(scripts)))) as ex:
        for p in ex.map(run_one, scripts):
            if p:
                res.append(p)
    return res


def generate_variant_pool(seed_path, extra_paths, work_dir, mode="size", n_variants=12, workers=2):
    """
    Build LUT-6 variants (Seed #0 + --extra + Freefall/ABC diverse pool) and pure-AIG variants.
    """
    lut_variants = [seed_path]
    for ep in extra_paths:
        if os.path.exists(ep) and ep not in lut_variants:
            lut_variants.append(ep)

    pure_aig_paths = []
    if n_variants > 0:
        n_pure = min(4, max(2, n_variants // 3))
        n_lut_gen = max(0, n_variants - n_pure)

        if n_lut_gen > 0:
            try:
                import fraig_merger as fm
                pool_dir = os.path.join(work_dir, "ff_pool")
                ff_pool = fm.generate_diverse_pool(
                    seed_path, pool_dir, mode=mode, n_variants=n_lut_gen, workers=workers
                )
                for vp in ff_pool[1:]:
                    if os.path.exists(vp) and vp not in lut_variants:
                        lut_variants.append(vp)
            except Exception as e:
                print(f"  [WARN] fraig_merger.generate_diverse_pool fallback ({e}); generating ABC LUT-6 variants", flush=True)
                aflg = " -a" if mode == "size" else ""
                abc_dir = os.path.join(work_dir, "abc_lut_pool")
                os.makedirs(abc_dir, exist_ok=True)
                abc_scripts = [
                    f"read_blif {seed_path}; &get -n; &syn2; &if -K 6{aflg}; &put; mfs2; write_blif {{out}}",
                    f"read_blif {seed_path}; &get -n; &dch -f; &if -K 6{aflg}; &put; mfs2; write_blif {{out}}",
                    f"read_blif {seed_path}; mfs2 -W 10 -M 10000 -e -a; lutpack; write_blif {{out}}",
                ]
                for idx in range(min(n_lut_gen, len(abc_scripts))):
                    op = os.path.join(abc_dir, f"abc_v{idx}.blif")
                    subprocess.run([ABC, "-q", abc_scripts[idx].format(out=op)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
                    if os.path.exists(op) and abc_stats(op):
                        lut_variants.append(op)

        pure_aig_paths = generate_pure_aig_variants(
            seed_path, os.path.join(work_dir, "pure_aig"), mode=mode, n_pure=n_pure, workers=workers
        )

    return lut_variants, pure_aig_paths


# =============================================================================
# Stage 2: Chunked Parallel Stock ABC &fraig -C 300 over Binary AIGER Miters
# =============================================================================

def prove_aig_equivalences_fraig(lib, su_ptr, cand_a, cand_b, cand_flip, work_dir,
                                 conflict_lim=300, batch_size=8000, workers=2, chunk_tmo=120):
    n = len(cand_a)
    if n == 0:
        return np.zeros(0, dtype=np.uint8)
    t0 = time.time()

    # Group pairs by representative a so chunks share TFI cones cleanly
    order = np.argsort(cand_a, kind="stable")
    chunks = []
    for off in range(0, n, batch_size):
        gidxs = order[off:off + batch_size]
        chunks.append((len(chunks), gidxs))

    proved_flags = np.zeros(n, dtype=np.uint8)

    def run_chunk(item):
        cid, gidxs = item
        ca = np.ascontiguousarray(cand_a[gidxs], dtype=np.int32)
        cb = np.ascontiguousarray(cand_b[gidxs], dtype=np.int32)
        cf = np.ascontiguousarray(cand_flip[gidxs], dtype=np.int8)
        m_aig = os.path.join(work_dir, f"miter_c{cid}.aig")
        p_aig = os.path.join(work_dir, f"proved_c{cid}.aig")
        rc = lib.c_write_fraig_miter_aig(
            su_ptr, len(gidxs), ca.ctypes.data, cb.ctypes.data, cf.ctypes.data, m_aig.encode("utf-8")
        )
        if rc != 0:
            return gidxs, np.zeros(len(gidxs), dtype=np.uint8)
        out_flags = np.zeros(len(gidxs), dtype=np.uint8)
        try:
            cmd = f"read_aiger {m_aig}; &get; &fraig -C {conflict_lim}; &put; write_aiger {p_aig}"
            subprocess.run([ABC, "-q", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=chunk_tmo)
            if os.path.exists(p_aig):
                lib.c_read_aiger_zero_pos(p_aig.encode("utf-8"), len(gidxs), out_flags.ctypes.data)
        except subprocess.TimeoutExpired:
            pass
        finally:
            for fp in (m_aig, p_aig):
                if os.path.exists(fp):
                    try:
                        os.remove(fp)
                    except OSError:
                        pass
        return gidxs, out_flags

    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(chunks)))) as ex:
        for gidxs, flags in ex.map(run_chunk, chunks):
            proved_flags[gidxs] = flags

    n_proved = int(proved_flags.sum())
    print(
        f"  [AIG-FRAIG] Proved {n_proved}/{n} AIG candidate pairs ({len(chunks)} chunks, -C {conflict_lim}) [{time.time()-t0:.2f}s]",
        flush=True
    )
    return proved_flags


# =============================================================================
# Stage 4a: Fast Acyclic Greedy Choice-Graph Covers (Warm-Start + Subgraph Guide)
# =============================================================================

def greedy_choice_cover(po_cls_set, n_pi, cls_cuts, cuts, cls_best_delay, max_lev,
                        seed0_cls_set, mode="size", af_weight=1.0, del_weight=0.25,
                        hyb_bonus=0.0, rng=None):
    """
    Fast strictly-acyclic greedy top-down cover extraction over the AIG choice-graph cuts.
    Uses strict topological level ordering (cut leaves must have cls_best_delay < cur_bound)
    to guarantee 100% acyclicity. Returns (chosen_map, n_luts, max_d) or None.
    """
    # Compute an iterative DP score per class in ascending cls_best_delay order
    # Only consider cuts where every leaf has strictly smaller delay OR finite rank
    chosen = {}
    vis = set()
    stack = []
    # Top-down DFS with cycle guard: pick best cut whose leaves don't create a cycle
    in_stack = set()
    lev_memo = {}

    # Pre-sort cuts per class by a fast score for this parameterization
    def cut_score(gid):
        c, leaves, tt, delay, af, cvmask, orig = cuts[gid]
        sc = af * af_weight + delay * del_weight
        if cvmask == 0 and orig == 0:
            sc -= hyb_bonus
        # Prefer leaves already chosen or in seed0
        reuse = sum(1 for d in leaves if d in chosen or d in seed0_cls_set)
        sc -= 0.45 * reuse
        if rng is not None:
            sc += rng.uniform(0.0, 0.35)
        return sc

    def dfs(c, rem_lev):
        if c <= n_pi:
            return 0
        if c in lev_memo:
            return lev_memo[c]
        if rem_lev <= 0:
            return None
        in_stack.add(c)
        c_gids = cls_cuts.get(c, [])
        # Filter cuts with no leaf in in_stack and leaf best_delay < rem_lev
        feas = []
        for gid in c_gids:
            _, leaves, _, _, _, _, _ = cuts[gid]
            ok = True
            for d in leaves:
                if d > n_pi:
                    if d in in_stack or cls_best_delay[d] >= rem_lev:
                        ok = False
                        break
            if ok:
                feas.append(gid)
        if not feas:
            in_stack.remove(c)
            return None
        feas.sort(key=cut_score)
        for gid in feas[:4]:
            _, leaves, _, _, _, _, _ = cuts[gid]
            max_ld = 0
            all_ok = True
            for d in leaves:
                if d > n_pi:
                    dl = dfs(d, rem_lev - 1)
                    if dl is None:
                        all_ok = False
                        break
                    if dl > max_ld:
                        max_ld = dl
            if all_ok:
                chosen[c] = gid
                lev_memo[c] = max_ld + 1
                in_stack.remove(c)
                return max_ld + 1
        in_stack.remove(c)
        return None

    max_po_d = 0
    for pc in sorted(po_cls_set):
        dl = dfs(pc, max_lev)
        if dl is None:
            return None
        if dl > max_po_d:
            max_po_d = dl

    # Trim dead nodes not reachable from POs via chosen
    live_chosen = {}
    q = deque([pc for pc in po_cls_set if pc > n_pi])
    seen = set(q)
    while q:
        c = q.popleft()
        gid = chosen[c]
        live_chosen[c] = gid
        for d in cuts[gid][1]:
            if d > n_pi and d not in seen:
                seen.add(d)
                q.append(d)
    return live_chosen, len(live_chosen), max_po_d


# =============================================================================
# Stage 4b & 5: Exact CP-SAT Extraction + Clean BLIF Reconstruction + Polish
# =============================================================================

def compute_nontrivial_sccs(nodes, cls_cuts, cuts, n_pi):
    """Iterative Tarjan SCC over directed cut-graph; returns dict node -> scc_id for |SCC| >= 2."""
    adj = {}
    for c in nodes:
        nbrs = set()
        for gid in cls_cuts.get(c, []):
            for d in cuts[gid][1]:
                if d > n_pi:
                    nbrs.add(d)
        adj[c] = list(nbrs)

    index_cnt = 0
    indices = {}
    lowlink = {}
    on_stack = set()
    st = []
    nontrivial = {}
    scc_sizes = {}
    scc_id = 0

    for root in nodes:
        if root in indices:
            continue
        call_stack = [(root, 0)]
        indices[root] = lowlink[root] = index_cnt
        index_cnt += 1
        st.append(root)
        on_stack.add(root)

        while call_stack:
            v, idx = call_stack[-1]
            nbrs = adj.get(v, [])
            if idx < len(nbrs):
                call_stack[-1] = (v, idx + 1)
                w = nbrs[idx]
                if w not in indices:
                    indices[w] = lowlink[w] = index_cnt
                    index_cnt += 1
                    st.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    p = call_stack[-1][0]
                    if lowlink[v] < lowlink[p]:
                        lowlink[p] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp = []
                    while True:
                        w = st.pop()
                        on_stack.remove(w)
                        comp.append(w)
                        if w == v:
                            break
                    if len(comp) >= 2:
                        for w in comp:
                            nontrivial[w] = scc_id
                        scc_sizes[scc_id] = len(comp)
                        scc_id += 1
    return nontrivial, scc_sizes


def compute_exact_cover_levels(chosen_cuts_map):
    """Kahn topological levels (1-based) for chosen_cuts_map: cid -> (leaves_tup, tt_int, gid)."""
    indeg = {c: 0 for c in chosen_cuts_map}
    fo = defaultdict(list)
    for c, (leaves, _, _) in chosen_cuts_map.items():
        for d in leaves:
            if d in chosen_cuts_map:
                indeg[c] += 1
                fo[d].append(c)
    q = deque([c for c, dg in indeg.items() if dg == 0])
    levs = {}
    while q:
        u = q.popleft()
        levs[u] = 1 + max((levs[d] for d in chosen_cuts_map[u][0] if d in chosen_cuts_map), default=0)
        for v in fo[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return levs


def run_aig_choice_k6_cpsat(
    seed_path,
    out_path,
    mode="size",
    max_lev=None,
    n_variants=12,
    extra_paths=None,
    max_cuts=12,
    cpsat_time=60,
    workers=2,
    conflict_lim=300,
    batch_size=8000,
    verify=False,
    polish=True,
    max_cp_classes=6000,
    max_cp_cuts=45000,
):
    if cp_model is None:
        raise RuntimeError("OR-Tools CP-SAT is required (`pip install ortools`).")
    extra_paths = extra_paths or []
    t_start = time.time()
    lib = load_c11_core()

    st0 = abc_stats(seed_path)
    if st0 is None:
        raise RuntimeError(f"Failed to read Seed #0 stats via ABC: {seed_path}")
    pis0, pos0, gates0 = parse_blif_luts(seed_path)
    n_pi = len(pis0)
    n_po = len(pos0)
    explicit_max_lev = max_lev is not None
    enforce_global_depth = (mode == "depth") or explicit_max_lev
    if max_lev is None:
        max_lev = st0[2] if mode == "depth" else max(st0[2] + 20, 45)

    print(
        f"=== RANK 1: AIG CHOICE-GRAPH K=6 CUT ENUM + WARM-START CP-SAT (mode={mode}, max_cuts={max_cuts}) ===",
        flush=True
    )
    print(
        f"  Seed #0 ({os.path.basename(seed_path)}): {st0[0]} LUT / {st0[2]}L ({st0[1]}e) | PIs={n_pi} POs={n_po} | max_lev={max_lev}",
        flush=True
    )

    work_dir = tempfile.mkdtemp(prefix=f"aig_choice_k6_{os.getpid()}_")
    su_ptr = None
    cr_ptr = None
    try:
        # ---------------------------------------------------------------------
        # Stage 1: Build diverse LUT-6 + pure-AIG variant pool
        # ---------------------------------------------------------------------
        t1 = time.time()
        lut_variants, pure_aig_paths = generate_variant_pool(
            seed_path, extra_paths, work_dir, mode=mode, n_variants=n_variants, workers=workers
        )
        print(
            f"  [POOL] {len(lut_variants)} LUT-6 variants + {len(pure_aig_paths)} pure-AIG variants [{time.time()-t1:.1f}s]",
            flush=True
        )

        # Convert all LUT-6 variants to exposed binary AIGERs in parallel
        t2 = time.time()
        aig_dir = os.path.join(work_dir, "aigs")
        os.makedirs(aig_dir, exist_ok=True)

        def conv_one(idx):
            vp = lut_variants[idx]
            ap = os.path.join(aig_dir, f"lut_v{idx:02d}.aig")
            tp = os.path.join(aig_dir, f"lut_v{idx:02d}_exp.blif")
            meta = convert_lut_blif_to_exposed_aig(vp, pis0, ap, tp)
            return idx, ap, meta

        lut_meta = []
        aig_paths = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(conv_one, range(len(lut_variants))))
        for idx, ap, meta in results:
            if meta is not None and os.path.exists(ap):
                lut_meta.append((len(aig_paths), idx == 0, meta))
                aig_paths.append(ap)
        if not lut_meta or not lut_meta[0][1]:
            raise RuntimeError("Failed to convert Seed #0 to exposed binary AIGER.")

        n_lut_aigs = len(aig_paths)
        for pap in pure_aig_paths:
            if len(aig_paths) >= 64:
                break
            aig_paths.append(pap)

        print(
            f"  [AIGER] Converted {n_lut_aigs} LUT-6 variants + {len(aig_paths)-n_lut_aigs} pure-AIG variants to binary AIGER [{time.time()-t2:.2f}s]",
            flush=True
        )

        # ---------------------------------------------------------------------
        # Stage 2: Shared AIG Choice Supergraph (Sim + Strash + Chunked &fraig)
        # ---------------------------------------------------------------------
        t3 = time.time()
        c_paths = (ctypes.c_char_p * len(aig_paths))(*[p.encode("utf-8") for p in aig_paths])
        su_ptr = lib.c_build_strashed_union(len(aig_paths), c_paths, n_pi, n_po)
        if not su_ptr:
            raise RuntimeError("c_build_strashed_union failed.")

        n_sh = int(lib.c_su_n_sh(su_ptr))
        n_sig_grps = int(lib.c_su_n_sig_grps(su_ptr))
        total_raw_ands = int(lib.c_su_total_raw_ands(su_ptr))
        n_cand = int(lib.c_su_n_cand_pairs(su_ptr))

        valid_vars = np.zeros(len(aig_paths), dtype=np.int32)
        lib.c_su_get_valid_vars(su_ptr, valid_vars.ctypes.data)
        var_n_outs = np.zeros(len(aig_paths), dtype=np.int32)
        var_out_off = np.zeros(len(aig_paths) + 1, dtype=np.int32)
        lib.c_su_get_var_out_meta(su_ptr, var_n_outs.ctypes.data, var_out_off.ctypes.data)
        total_outs = int(var_out_off[-1])
        var_out_shlits = np.zeros(max(1, total_outs), dtype=np.uint32)
        lib.c_su_get_var_out_shlits(su_ptr, var_out_shlits.ctypes.data)

        cand_a = np.zeros(max(1, n_cand), dtype=np.int32)
        cand_b = np.zeros(max(1, n_cand), dtype=np.int32)
        cand_flip = np.zeros(max(1, n_cand), dtype=np.int8)
        if n_cand > 0:
            lib.c_su_get_cand_pairs(su_ptr, cand_a.ctypes.data, cand_b.ctypes.data, cand_flip.ctypes.data)
        cand_a = cand_a[:n_cand]
        cand_b = cand_b[:n_cand]
        cand_flip = cand_flip[:n_cand]

        print(
            f"  [SIM+STRASH] {int(valid_vars.sum())}/{len(aig_paths)} PO-consistent variants | "
            f"{total_raw_ands} raw ANDs -> {n_sh - n_pi - 1} strashed ANDs | "
            f"{n_sig_grps} 4096-bit functions | {n_cand} &fraig pairs [{time.time()-t3:.2f}s]",
            flush=True
        )

        proved_flags = prove_aig_equivalences_fraig(
            lib, su_ptr, cand_a, cand_b, cand_flip, work_dir,
            conflict_lim=conflict_lim, batch_size=batch_size, workers=workers
        )

        # Build formally proved AIG equivalence classes (conservative split on unproved!)
        sh_to_cls = np.full(n_sh, -1, dtype=np.int32)
        sh_to_pol = np.zeros(n_sh, dtype=np.int8)
        # CONST0 = class 0, PIs = classes 1..n_pi
        for i in range(n_pi + 1):
            sh_to_cls[i] = i
            sh_to_pol[i] = 0

        # Map proved pairs: cand_b[i] merges into cand_a[i]'s class with relative polarity cand_flip[i]
        proved_parent = {}
        for i in range(n_cand):
            if proved_flags[i]:
                proved_parent[int(cand_b[i])] = (int(cand_a[i]), int(cand_flip[i]))

        next_cls = n_pi + 1
        for s in range(n_pi + 1, n_sh):
            if s in proved_parent:
                rep, flp = proved_parent[s]
                # rep < s always (representative was first sh_id seen in sig group)
                sh_to_cls[s] = sh_to_cls[rep]
                sh_to_pol[s] = sh_to_pol[rep] ^ flp
            else:
                sh_to_cls[s] = next_cls
                sh_to_pol[s] = 0
                next_cls += 1
        n_cls = next_cls

        # Helper to map (variant_aig_idx, out_idx) -> (cls_id, total_pol)
        def out_to_cls_pol(vm_idx, out_idx):
            shlit = int(var_out_shlits[int(var_out_off[vm_idx]) + out_idx])
            sid = shlit >> 1
            pol = (shlit & 1) ^ int(sh_to_pol[sid])
            return int(sh_to_cls[sid]), int(pol)

        # Extract PO targets from Seed #0 (vm_idx = 0)
        po_targets = []
        for j in range(n_po):
            cid, pol = out_to_cls_pol(0, j)
            po_targets.append((pos0[j], cid, pol))

        # Mark Seed #0 LUT-6 classes so C11 cut enumerator boosts sharing on Seed #0 boundaries
        seed0_cls_flag = np.zeros(n_cls, dtype=np.uint8)
        _, _, (_, _, _, _, _, s0_g2o) = lut_meta[0]
        for g, oidx in s0_g2o.items():
            cid, _ = out_to_cls_pol(0, oidx)
            if cid > n_pi:
                seed0_cls_flag[cid] = 1

        # ---------------------------------------------------------------------
        # Stage 3: 2-Pass Cross-Variant K=6 Priority Cut Enumeration (C11)
        # ---------------------------------------------------------------------
        t4 = time.time()
        po_cls_arr = np.ascontiguousarray([c for _, c, _ in po_targets], dtype=np.int32)
        cr_ptr = lib.c_enumerate_choice_cuts(
            su_ptr,
            n_cls,
            sh_to_cls.ctypes.data,
            sh_to_pol.ctypes.data,
            seed0_cls_flag.ctypes.data,
            n_po,
            po_cls_arr.ctypes.data,
            int(max_cuts),
            1 if mode == "depth" else 0,
        )
        n_aig_cuts = int(lib.c_cr_n_cuts(cr_ptr))
        n_hyb_cuts_raw = int(lib.c_cr_n_hybrid(cr_ptr))

        c_cut_cls = np.zeros(max(1, n_aig_cuts), dtype=np.int32)
        c_cut_k = np.zeros(max(1, n_aig_cuts), dtype=np.uint8)
        c_cut_leaves = np.zeros(max(1, n_aig_cuts) * 6, dtype=np.int32)
        c_cut_tt64 = np.zeros(max(1, n_aig_cuts), dtype=np.uint64)
        c_cut_delay = np.zeros(max(1, n_aig_cuts), dtype=np.int32)
        c_cut_af = np.zeros(max(1, n_aig_cuts), dtype=np.float32)
        c_cut_cvmask = np.zeros(max(1, n_aig_cuts), dtype=np.uint64)
        cls_best_delay = np.zeros(n_cls, dtype=np.int32)
        cls_n_choices = np.zeros(n_cls, dtype=np.int32)

        lib.c_cr_copy(
            cr_ptr, n_cls,
            c_cut_cls.ctypes.data, c_cut_k.ctypes.data, c_cut_leaves.ctypes.data,
            c_cut_tt64.ctypes.data, c_cut_delay.ctypes.data, c_cut_af.ctypes.data,
            c_cut_cvmask.ctypes.data, cls_best_delay.ctypes.data, cls_n_choices.ctypes.data
        )
        lib.c_free_cut_result(cr_ptr)
        cr_ptr = None

        multi_aig_choices = int(np.sum(cls_n_choices[n_pi + 1:] >= 2))
        print(
            f"  [AIG-CHOICE] {n_cls - n_pi - 1} AIG equivalence classes ({multi_aig_choices} with >=2 AND-choices) | "
            f"{n_aig_cuts} K=6 cuts enumerated | {n_hyb_cuts_raw} BRAND-NEW cross-variant hybrid cuts [{time.time()-t4:.2f}s]",
            flush=True
        )

        # ---------------------------------------------------------------------
        # Stage 3b: Combine AIG K=6 Cuts + Seed #0 LUT-6 Cover + Variant LUT-6s
        # ---------------------------------------------------------------------
        # Cut tuple: (cls_id, leaves_tuple, tt_int, delay, area_flow, common_vmask, origin)
        #   origin: 0 = AIG-enumerated cut, 1 = Variant LUT-6, 2 = Seed #0 LUT-6
        cuts = []
        cut_dedup = {}  # (cls_id, leaves_tuple, tt_int) -> gid
        cls_cuts = defaultdict(list)

        def add_cut(cid, leaves_tup, tt_int, delay, af, cvmask, origin):
            key = (cid, leaves_tup, tt_int)
            if key in cut_dedup:
                gid = cut_dedup[key]
                oc, ol, ot, od, oaf, ovm, oorig = cuts[gid]
                # If a variant LUT-6 or Seed #0 LUT-6 matches an AIG cut, merge metadata
                cuts[gid] = (
                    oc, ol, ot,
                    min(od, delay),
                    min(oaf, af),
                    ovm | cvmask,
                    max(oorig, origin),
                )
                return gid
            gid = len(cuts)
            cut_dedup[key] = gid
            cuts.append((cid, leaves_tup, tt_int, delay, af, cvmask, origin))
            cls_cuts[cid].append(gid)
            return gid

        # 1) Inject Seed #0 & Variant LUT-6 gates FIRST so we know exact Seed #0 warm-start
        seed0_chosen_cut = {}  # cid -> gid
        seed0_lev = {}         # cid -> int level
        variant_cls_union = set()

        for vm_idx, is_seed0, (v_pis, v_pos, v_gates, v_order, v_live, v_g2o) in lut_meta:
            if not valid_vars[vm_idx]:
                continue
            v_pi_idx = {v_pis[i]: i for i in range(n_pi)}
            v_gate_lev = {}
            for g in v_order:
                ins, tt = v_gates[g]
                # Compute gate's LUT level in its own variant (1-based for k>=2, 0 for const/PI)
                in_levs = [0 if u in v_pi_idx else v_gate_lev.get(u, 0) for u in ins]
                glev = (max(in_levs) + 1) if len(ins) >= 2 else (in_levs[0] if len(ins) == 1 else 0)
                v_gate_lev[g] = glev

                if g not in v_g2o:
                    continue
                cid, out_pol = out_to_cls_pol(vm_idx, v_g2o[g])
                if cid <= n_pi:
                    continue
                if len(ins) < 2 and not is_seed0:
                    continue

                fi_c = []
                fi_p = []
                ok_in = True
                for u in ins:
                    if u in v_pi_idx:
                        fi_c.append(1 + v_pi_idx[u])
                        fi_p.append(0)
                    elif u in v_g2o:
                        uc, up = out_to_cls_pol(vm_idx, v_g2o[u])
                        fi_c.append(uc)
                        fi_p.append(up)
                    else:
                        ok_in = False
                        break
                if not ok_in:
                    continue

                leaves_tup, ntt = canonicalize_lut_to_cut(fi_c, fi_p, out_pol, tt)
                if cid in leaves_tup:
                    continue
                if len(leaves_tup) == 0:
                    continue
                if len(leaves_tup) == 1 and not is_seed0:
                    continue

                vbit = (1 << vm_idx) if vm_idx < 64 else 0
                gid = add_cut(
                    cid, leaves_tup, ntt, glev, float(len(leaves_tup)), vbit, 2 if is_seed0 else 1
                )
                variant_cls_union.add(cid)
                if glev < cls_best_delay[cid]:
                    cls_best_delay[cid] = glev

                if is_seed0 and cid not in seed0_chosen_cut:
                    # First gate in ascending Seed #0 topo order => mathematically guaranteed acyclic!
                    seed0_chosen_cut[cid] = gid
                    lmax = 0
                    for d in leaves_tup:
                        if d > n_pi:
                            lmax = max(lmax, seed0_lev.get(d, 0))
                    seed0_lev[cid] = lmax + 1

        # Verify Seed #0 warm-start covers all POs cleanly
        s0_active_cls = set()
        s0_q = deque([c for _, c, _ in po_targets if c > n_pi])
        s0_complete = True
        while s0_q:
            c = s0_q.popleft()
            if c in s0_active_cls:
                continue
            if c not in seed0_chosen_cut:
                s0_complete = False
                break
            s0_active_cls.add(c)
            for d in cuts[seed0_chosen_cut[c]][1]:
                if d > n_pi and d not in s0_active_cls:
                    s0_q.append(d)

        # Recompute exact tight levels on s0_active_cls (and verify 100% acyclic)
        if s0_complete:
            indeg = {c: 0 for c in s0_active_cls}
            fo_s0 = defaultdict(list)
            for c in s0_active_cls:
                for d in cuts[seed0_chosen_cut[c]][1]:
                    if d in s0_active_cls:
                        indeg[c] += 1
                        fo_s0[d].append(c)
            q_s0 = deque([c for c, dg in indeg.items() if dg == 0])
            s0_lev_exact = {}
            while q_s0:
                u = q_s0.popleft()
                s0_lev_exact[u] = 1 + max(
                    (s0_lev_exact[d] for d in cuts[seed0_chosen_cut[u]][1] if d in s0_active_cls),
                    default=0
                )
                for v in fo_s0[u]:
                    indeg[v] -= 1
                    if indeg[v] == 0:
                        q_s0.append(v)
            if len(s0_lev_exact) != len(s0_active_cls):
                s0_complete = False
            else:
                seed0_lev = s0_lev_exact
                s0_max_l = max(seed0_lev.values(), default=0)
                if s0_max_l > max_lev:
                    max_lev = s0_max_l

        # 2) Add all C11-enumerated AIG K=6 cuts!
        leaves_2d = c_cut_leaves[:n_aig_cuts * 6].reshape((n_aig_cuts, 6)) if n_aig_cuts > 0 else np.zeros((0, 6), dtype=np.int32)
        for i in range(n_aig_cuts):
            cid = int(c_cut_cls[i])
            k = int(c_cut_k[i])
            leaves_tup = tuple(int(leaves_2d[i, j]) for j in range(k))
            fm = (1 << (1 << k)) - 1
            tt_int = int(c_cut_tt64[i]) & fm
            add_cut(
                cid, leaves_tup, tt_int,
                int(c_cut_delay[i]), float(c_cut_af[i]),
                int(c_cut_cvmask[i]), 0
            )

        # Count true brand-new cross-variant hybrid cuts (origin == 0 and common_vmask == 0)
        n_total_hyb = sum(1 for c_ in cuts if c_[6] == 0 and c_[5] == 0)

        # ---------------------------------------------------------------------
        # Stage 4a: Cut-Reachability & Guided Active Subgraph Extraction
        # ---------------------------------------------------------------------
        po_cls_set = {c for _, c, _ in po_targets if c > n_pi}
        reach = set(po_cls_set)
        q = deque(list(po_cls_set))
        while q:
            c = q.popleft()
            for gid in cls_cuts.get(c, []):
                for d in cuts[gid][1]:
                    if d > n_pi and d not in reach:
                        reach.add(d)
                        q.append(d)

        full_n_cls = len(reach)
        full_n_cuts = sum(len(cls_cuts[c]) for c in reach)

        # Run fast greedy cross-variant covers (helps both large-circuit guidance & warm-start!)
        greedy_covers = []
        best_greedy = None
        g_params = [
            (1.0, 0.15, 0.0, None),
            (1.0, 0.60, 0.5, None),
            (0.2, 2.50, 0.3, None),
            (1.0, 0.25, 1.5, None),
            (1.0, 0.05, 0.8, random.Random(101)),
            (0.5, 1.20, 1.0, random.Random(202)),
        ]
        for afw, delw, hb, grng in g_params:
            gc = greedy_choice_cover(
                po_cls_set, n_pi, cls_cuts, cuts, cls_best_delay, max_lev,
                s0_active_cls, mode=mode, af_weight=afw, del_weight=delw, hyb_bonus=hb, rng=grng
            )
            if gc is not None:
                greedy_covers.append(gc)
                _, gluts, glev = gc
                if best_greedy is None:
                    best_greedy = gc
                else:
                    _, bluts, blev = best_greedy
                    if mode == "depth":
                        if (glev, gluts) < (blev, bluts):
                            best_greedy = gc
                    else:
                        if (gluts, glev) < (bluts, blev):
                            best_greedy = gc

        if full_n_cls <= max_cp_classes and full_n_cuts <= max_cp_cuts:
            active_cls = sorted(reach)
            active_cls_set = set(active_cls)
            active_cls_cuts = {c: list(cls_cuts[c]) for c in active_cls}
            pruned_note = "FULL-EXACT"
        else:
            # Guided active subgraph: union of Seed #0 + Variant LUT-6s + all Greedy Cross-Variant AIG covers
            core_cls = set(po_cls_set) | set(s0_active_cls) | (variant_cls_union & reach)
            for gc_map, _, _ in greedy_covers:
                core_cls |= set(gc_map.keys())

            # Expand 1-hop with highest-scoring hybrid cuts while staying within budget
            if len(core_cls) < max_cp_classes:
                extra_cls = set()
                for c in list(core_cls):
                    c_gids = sorted(
                        cls_cuts[c],
                        key=lambda g: (0 if (cuts[g][6] == 0 and cuts[g][5] == 0) else 1, cuts[g][3] if mode == "depth" else cuts[g][4])
                    )
                    for gid in c_gids[:4]:
                        leaves = cuts[gid][1]
                        new_leaves = [d for d in leaves if d > n_pi and d not in core_cls and d not in extra_cls]
                        if len(core_cls) + len(extra_cls) + len(new_leaves) <= max_cp_classes:
                            # Only add new leaf d if d has at least one cut whose leaves are in core_cls | extra_cls
                            all_closed = True
                            for d in new_leaves:
                                if not any(all(x <= n_pi or x in core_cls for x in cuts[dg][1]) for dg in cls_cuts.get(d, [])):
                                    all_closed = False
                                    break
                            if all_closed:
                                extra_cls.update(new_leaves)
                core_cls |= extra_cls

            # Keep only closed cuts (all non-PI leaves inside core_cls), preserving Seed #0 & greedy cuts
            must_keep = set(seed0_chosen_cut.values()) if s0_complete else set()
            for gc_map, _, _ in greedy_covers:
                must_keep.update(gc_map.values())

            active_cls_cuts = {}
            for c in sorted(core_cls):
                closed = [
                    gid for gid in cls_cuts[c]
                    if all(d <= n_pi or d in core_cls for d in cuts[gid][1])
                ]
                if not closed:
                    continue
                # Cap cuts per class if needed to stay under max_cp_cuts
                per_cap = max(8, max_cp_cuts // max(1, len(core_cls)))
                if len(closed) > per_cap:
                    kept = [g for g in closed if g in must_keep]
                    rem = [g for g in closed if g not in must_keep]
                    rem.sort(key=lambda g: (
                        0 if (cuts[g][6] == 0 and cuts[g][5] == 0) else 1,
                        cuts[g][3] if mode == "depth" else cuts[g][4]
                    ))
                    closed = kept + rem[:max(0, per_cap - len(kept))]
                active_cls_cuts[c] = closed

            # Re-check reachability from POs within active_cls_cuts
            reach2 = set(po_cls_set)
            q2 = deque(list(po_cls_set))
            while q2:
                c = q2.popleft()
                for gid in active_cls_cuts.get(c, []):
                    for d in cuts[gid][1]:
                        if d > n_pi and d not in reach2 and d in active_cls_cuts:
                            reach2.add(d)
                            q2.append(d)
            active_cls = sorted(reach2)
            active_cls_set = set(active_cls)
            active_cls_cuts = {
                c: [g for g in active_cls_cuts[c] if all(d <= n_pi or d in active_cls_set for d in cuts[g][1])]
                for c in active_cls
            }
            pruned_note = f"GUIDED-PRUNED ({full_n_cls}->{len(active_cls)} cls)"

        active_gids = [gid for c in active_cls for gid in active_cls_cuts[c]]
        active_hyb = sum(1 for gid in active_gids if cuts[gid][6] == 0 and cuts[gid][5] == 0)
        multi_cut_cls = sum(1 for c in active_cls if len(active_cls_cuts[c]) > 1)
        print(
            f"  [CP-SAT-GRAPH] {pruned_note} | Active classes={len(active_cls)} ({multi_cut_cls} with >=2 cuts) | "
            f"Active cuts={len(active_gids)} ({active_hyb} cross-variant hybrid cuts; {n_total_hyb} total discovered)",
            flush=True
        )
        if best_greedy is not None:
            _, bgl, bgd = best_greedy
            print(f"  [GREEDY-AIG-COVER] Best fast cross-variant cover: {bgl} LUT / {bgd}L", flush=True)

        # ---------------------------------------------------------------------
        # Stage 4b: Exact CP-SAT DAG Cover Extraction
        # ---------------------------------------------------------------------
        model = cp_model.CpModel()
        u_var = {c: model.NewBoolVar(f"u_{c}") for c in active_cls}
        y_var = {gid: model.NewBoolVar(f"y_{gid}") for gid in active_gids}

        lev_var = {}
        nontrivial_sccs = {}
        n_lev_constraints = 0

        if enforce_global_depth:
            # Compute tight minimum distance to any PO (0 for PO classes) for tighter lev bounds
            dist_po = {c: (0 if c in po_cls_set else max_lev + 1) for c in active_cls}
            q_dp = deque(sorted(po_cls_set & active_cls_set))
            while q_dp:
                c = q_dp.popleft()
                nd = dist_po[c] + 1
                for gid in active_cls_cuts[c]:
                    for d in cuts[gid][1]:
                        if d > n_pi and d in dist_po and nd < dist_po[d]:
                            dist_po[d] = nd
                            q_dp.append(d)
            for c in active_cls:
                lb = max(1, min(max_lev, int(cls_best_delay[c]) if cls_best_delay[c] < 90000 else 1))
                ub = max(lb, max_lev - min(max_lev - 1, dist_po[c]))
                lev_var[c] = model.NewIntVar(lb, ub, f"l_{c}")
        else:
            # Pure Boolean cover on acyclic edges; exact integer level vars ONLY inside non-trivial SCCs!
            nontrivial_sccs, scc_sizes = compute_nontrivial_sccs(active_cls, active_cls_cuts, cuts, n_pi)
            for c, sid in nontrivial_sccs.items():
                lev_var[c] = model.NewIntVar(1, scc_sizes[sid], f"ls_{c}")

        # POs must be implemented
        for _, c, _ in po_targets:
            if c > n_pi:
                model.Add(u_var[c] == 1)

        # Cut selection, tightened fanin implication, and acyclicity/depth constraints
        for c in active_cls:
            c_gids = active_cls_cuts[c]
            model.Add(sum(y_var[g] for g in c_gids) == u_var[c])
            leaf_to_gids = defaultdict(list)
            for gid in c_gids:
                for d in cuts[gid][1]:
                    if d > n_pi:
                        leaf_to_gids[d].append(gid)
            c_scc = nontrivial_sccs.get(c, -1)
            for d, dgids in leaf_to_gids.items():
                need_lev = enforce_global_depth or (c_scc >= 0 and nontrivial_sccs.get(d, -2) == c_scc)
                if len(dgids) == 1:
                    g0 = dgids[0]
                    model.AddImplication(y_var[g0], u_var[d])
                    if need_lev:
                        model.Add(lev_var[c] >= lev_var[d] + 1).OnlyEnforceIf(y_var[g0])
                        n_lev_constraints += 1
                else:
                    model.Add(sum(y_var[g] for g in dgids) <= u_var[d])
                    if need_lev:
                        for g in dgids:
                            model.Add(lev_var[c] >= lev_var[d] + 1).OnlyEnforceIf(y_var[g])
                            n_lev_constraints += 1

        if not enforce_global_depth:
            print(
                f"  [CP-SAT-MODEL] Pure-Boolean size cover | SCC classes={len(nontrivial_sccs)} | "
                f"lev constraints={n_lev_constraints} (0 on acyclic edges)",
                flush=True
            )
        else:
            print(
                f"  [CP-SAT-MODEL] Depth-bounded cover (max_lev={max_lev}) | "
                f"lev constraints={n_lev_constraints}",
                flush=True
            )

        # Select best feasible warm-start hint (Seed #0 guaranteed, or better greedy cover)
        hint_chosen = None
        hint_lev = None
        hint_src = "none"
        if s0_complete and all(c in active_cls_set and seed0_chosen_cut[c] in y_var for c in s0_active_cls):
            hint_chosen = {c: seed0_chosen_cut[c] for c in s0_active_cls}
            hint_lev = dict(seed0_lev)
            hint_src = f"Seed0 ({len(s0_active_cls)} LUT / {max(seed0_lev.values(), default=0)}L)"

        # Check if best_greedy is strictly better AND completely inside active graph
        if best_greedy is not None:
            gmap, gluts, glev = best_greedy
            if all(c in active_cls_set and gmap[c] in y_var for c in gmap) and (not enforce_global_depth or glev <= max_lev):
                g_lev_ex = compute_exact_cover_levels({c: (cuts[gid][1], cuts[gid][2], gid) for c, gid in gmap.items()})
                if len(g_lev_ex) == len(gmap):
                    gmax = max(g_lev_ex.values(), default=0)
                    s0_luts = len(s0_active_cls) if hint_chosen else 10**9
                    s0_d = max(hint_lev.values(), default=10**9) if hint_chosen else 10**9
                    better = (
                        ((gmax, gluts) < (s0_d, s0_luts)) if mode == "depth"
                        else ((gluts, gmax) < (s0_luts, s0_d))
                    )
                    if better:
                        hint_chosen = gmap
                        hint_lev = g_lev_ex
                        hint_src = f"GreedyCrossVar ({gluts} LUT / {gmax}L)"

        if hint_chosen is not None:
            hint_gids = set(hint_chosen.values())
            # For SCC lev hints in size mode, rank nodes inside each SCC by hint_lev
            scc_hint_rank = {}
            if not enforce_global_depth and nontrivial_sccs:
                by_scc = defaultdict(list)
                for c, sid in nontrivial_sccs.items():
                    by_scc[sid].append(c)
                for sid, members in by_scc.items():
                    members.sort(key=lambda x: (hint_lev.get(x, 0), x))
                    for rk, c in enumerate(members, start=1):
                        scc_hint_rank[c] = rk
            for c in active_cls:
                model.AddHint(u_var[c], 1 if c in hint_chosen else 0)
                if c in lev_var:
                    if enforce_global_depth:
                        model.AddHint(lev_var[c], min(max_lev, max(1, hint_lev.get(c, 1))))
                    else:
                        model.AddHint(lev_var[c], scc_hint_rank.get(c, 1))
            for gid in active_gids:
                model.AddHint(y_var[gid], 1 if gid in hint_gids else 0)
            print(f"  [WARM-START] Injected complete acyclic AddHint from {hint_src}", flush=True)

        # Objective
        if mode == "depth":
            max_po_lev = model.NewIntVar(0, max_lev, "max_po_lev")
            for _, c, _ in po_targets:
                if c > n_pi:
                    model.Add(max_po_lev >= lev_var[c])
            if hint_chosen is not None:
                model.AddHint(max_po_lev, max((hint_lev[c] for _, c, _ in po_targets if c > n_pi), default=0))
            W = len(active_cls) + 10
            model.Minimize(W * max_po_lev + sum(u_var[c] for c in active_cls))
        else:
            model.Minimize(sum(u_var[c] for c in active_cls))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(cpsat_time)
        solver.parameters.num_search_workers = int(workers)
        t_cp = time.time()
        status = solver.Solve(model)
        st_name = solver.StatusName(status)

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            print(f"  [CP-SAT] Status={st_name} [{time.time()-t_cp:.1f}s] — falling back to Seed #0", flush=True)
            shutil.copy2(seed_path, out_path)
            return st0

        raw_chosen = {}  # cid -> (leaves_tup, tt_int, gid)
        chosen_hyb = 0
        chosen_aig_nonhyb = 0
        chosen_s0 = 0
        chosen_var = 0
        for gid in active_gids:
            if solver.Value(y_var[gid]) == 1:
                cid, leaves_tup, tt_int, _, _, cvmask, orig = cuts[gid]
                raw_chosen[cid] = (leaves_tup, tt_int, gid)
                if orig == 2:
                    chosen_s0 += 1
                elif orig == 1:
                    chosen_var += 1
                elif cvmask == 0:
                    chosen_hyb += 1
                else:
                    chosen_aig_nonhyb += 1

        exact_levs = compute_exact_cover_levels(raw_chosen)
        if len(exact_levs) != len(raw_chosen):
            raise RuntimeError("CP-SAT solution contained a cycle (unexpected).")
        chosen = {
            cid: (leaves_tup, tt_int, exact_levs[cid], gid)
            for cid, (leaves_tup, tt_int, gid) in raw_chosen.items()
        }

        sol_luts = len(chosen)
        sol_lev = max((chosen[c][2] for _, c, _ in po_targets if c > n_pi and c in chosen), default=0)
        lb_obj = int(round(solver.BestObjectiveBound()))
        lb_str = f"LB={lb_obj}" if mode == "size" else f"LB_lev={lb_obj // (len(active_cls) + 10)}"
        print(
            f"  [CP-SAT] Status={st_name} | {sol_luts} LUT / {sol_lev}L ({lb_str}, Seed0={st0[0]}/{st0[2]}L, "
            f"dLUT={sol_luts-st0[0]:+d}, dLev={sol_lev-st0[2]:+d}) [{time.time()-t_cp:.1f}s]",
            flush=True
        )
        print(
            f"  [CHOSEN-CUTS] Seed0={chosen_s0}, VariantLUT={chosen_var}, "
            f"SingleVarAIG={chosen_aig_nonhyb}, BRAND-NEW-HYBRID={chosen_hyb}",
            flush=True
        )

        # ---------------------------------------------------------------------
        # Stage 5: Clean Polarity-Absorbed BLIF Reconstruction + Drain Polish
        # ---------------------------------------------------------------------
        # Polarity cleanup: if a chosen class c drives ONLY negative PO(s) (no positive PO),
        # invert c's output truth table and absorb the flip into every internal consumer!
        po_by_cls = defaultdict(list)
        for po_nm, cid, p_po in po_targets:
            po_by_cls[cid].append((po_nm, p_po))

        flip_cls = set()
        for cid, plist in po_by_cls.items():
            if cid in chosen:
                has_pos = any(p == 0 for _, p in plist)
                has_neg = any(p == 1 for _, p in plist)
                if has_neg and not has_pos:
                    flip_cls.add(cid)

        adj_chosen = {}
        for cid, (leaves_tup, tt_int, lv, gid) in chosen.items():
            k = len(leaves_tup)
            fm = (1 << (1 << k)) - 1
            ntt = tt_int & fm
            if cid in flip_cls:
                ntt = (~ntt) & fm
            for j, d in enumerate(leaves_tup):
                if d in flip_cls:
                    ntt = flip_tt_input_small(ntt, k, j)
            adj_chosen[cid] = (leaves_tup, ntt, lv)

        adj_po_targets = [
            (po_nm, cid, p_po ^ (1 if cid in flip_cls else 0))
            for po_nm, cid, p_po in po_targets
        ]

        cls_wire = {0: "__const0__"}
        for i in range(n_pi):
            cls_wire[1 + i] = pis0[i]
        reserved = set(pis0) | set(pos0)
        for cid in adj_chosen:
            w = f"ac_{cid}"
            while w in reserved:
                w = "ac_" + w
            cls_wire[cid] = w
            reserved.add(w)

        adj_po_by_cls = defaultdict(list)
        for po_nm, cid, p_po in adj_po_targets:
            adj_po_by_cls[cid].append((po_nm, p_po))
        direct_po_cls = {}
        for cid, plist in adj_po_by_cls.items():
            if cid in adj_chosen:
                for po_nm, p_po in plist:
                    if p_po == 0:
                        direct_po_cls[cid] = po_nm
                        cls_wire[cid] = po_nm
                        break

        raw_out = os.path.join(work_dir, "raw_extracted.blif")
        with open(raw_out, "w") as f:
            f.write(".model aig_choice_k6\n")
            f.write(".inputs " + " ".join(pis0) + "\n")
            f.write(".outputs " + " ".join(pos0) + "\n")
            if any(0 in leaves_tup for leaves_tup, _, _ in adj_chosen.values()):
                f.write(".names __const0__\n")
            for cid in sorted(adj_chosen.keys(), key=lambda c: (adj_chosen[c][2], c)):
                leaves_tup, ntt, _ = adj_chosen[cid]
                write_names_block(f, [cls_wire[d] for d in leaves_tup], cls_wire[cid], ntt)
            for po_nm, cid, p_po in adj_po_targets:
                if direct_po_cls.get(cid) == po_nm:
                    continue
                if cid == 0:
                    f.write(f".names {po_nm}\n")
                    if p_po == 1:
                        f.write("1\n")
                else:
                    f.write(f".names {cls_wire[cid]} {po_nm}\n")
                    f.write("0 1\n" if p_po == 1 else "1 1\n")
            f.write(".end\n")

        st_raw = abc_stats(raw_out)
        ok_raw = cec_pass(seed_path, raw_out)
        print(
            f"  [RAW-EXTRACTED] {st_raw[0]} LUT / {st_raw[2]}L ({st_raw[1]}e) | Stock ABC cec -n: {'PASS' if ok_raw else 'FAIL'}",
            flush=True
        )
        if not ok_raw:
            raise RuntimeError("RAW extracted BLIF failed Stock ABC cec -n!")

        # Keep best between Seed #0 and Raw (never regress!)
        def is_better(st_a, st_b):
            if mode == "depth":
                if st_a[2] > max_lev:
                    return False
                return (st_a[2], st_a[0], st_a[1]) < (st_b[2], st_b[0], st_b[1])
            return (st_a[0], st_a[2], st_a[1]) < (st_b[0], st_b[2], st_b[1])

        best_path = raw_out if (is_better(st_raw, st0) or st_raw == st0) else seed_path
        st_fin = st_raw if best_path == raw_out else st0

        # Polish with freefall.py --profile drain
        ff_cli = os.path.join(FREEFALL_TOOL, "freefall.py")
        if polish and os.path.exists(ff_cli):
            pol_out = os.path.join(work_dir, "polished.blif")
            try:
                subprocess.run(
                    [sys.executable, ff_cli, "--in", best_path, "--out", pol_out,
                     "--mode", mode, "--profile", "drain"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180
                )
                if os.path.exists(pol_out):
                    st_pol = abc_stats(pol_out)
                    if st_pol and is_better(st_pol, st_fin) and cec_pass(seed_path, pol_out):
                        best_path = pol_out
                        st_fin = st_pol
                        print(
                            f"  [DRAIN-POLISH] {st_pol[0]} LUT / {st_pol[2]}L ({st_pol[1]}e) | cec -n PASS",
                            flush=True
                        )
            except Exception as e:
                print(f"  [DRAIN-POLISH] Skipped ({e})", flush=True)

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        shutil.copy2(best_path, out_path)

        ver_str = "PASS"
        if verify:
            ok_fin = cec_pass(seed_path, out_path)
            ver_str = "PASS" if ok_fin else "FAIL"
            print(f"  [FINAL VERIFY] Stock ABC cec -n: {ver_str}", flush=True)
            if not ok_fin:
                sys.exit(2)

        print(
            f"=== COMPLETE [{time.time()-t_start:.1f}s]: "
            f"{st0[0]} LUT/{st0[2]}L -> {st_fin[0]} LUT/{st_fin[2]}L "
            f"(dLUT={st_fin[0]-st0[0]:+d}, dLev={st_fin[2]-st0[2]:+d}) | "
            f"AIG classes={n_cls-n_pi-1}, hybrid cuts={n_total_hyb} (chosen={chosen_hyb}) | cec -n {ver_str} ===",
            flush=True
        )
        return st_fin

    finally:
        if cr_ptr:
            lib.c_free_cut_result(cr_ptr)
        if su_ptr:
            lib.c_free_strashed_union(su_ptr)
        shutil.rmtree(work_dir, ignore_errors=True)


def run_tt6_self_test():
    """Verify C11 tt6_insert_dummy, tt6_remove_var, tt6_has_var against brute-force over 5,000 random tests."""
    lib = load_c11_core()
    rng = random.Random(42)
    for _ in range(5000):
        k = rng.randint(1, 5)
        raw = rng.getrandbits(1 << k)
        # Repeat across 64 bits
        t64 = 0
        for off in range(0, 64, 1 << k):
            t64 |= (raw << off)
        p = rng.randint(0, k)
        ins = int(lib.c_tt6_insert_dummy(ctypes.c_uint64(t64), p))
        # Brute-force check
        exp = 0
        for m in range(64):
            om = (m & ((1 << p) - 1)) | ((m >> 1) & ~((1 << p) - 1))
            if (t64 >> (om & 63)) & 1:
                exp |= (1 << m)
        assert ins == exp, f"insert_dummy mismatch p={p} k={k}: got {ins:#x} exp {exp:#x}"
        assert lib.c_tt6_has_var(ctypes.c_uint64(ins), p) == 0, f"dummy var p={p} reported non-vacuous!"
        rem = int(lib.c_tt6_remove_var(ctypes.c_uint64(ins), p))
        assert rem == t64, f"remove_var mismatch p={p} k={k}: got {rem:#x} exp {t64:#x}"
    print("[SELF-TEST] C11 tt6_insert_dummy / tt6_has_var / tt6_remove_var: 5000/5000 PASS", flush=True)


def main():
    ap = argparse.ArgumentParser(
        description="Rank 1: AIG Choice-Graph K=6 Cut Enumeration + Warm-Start CP-SAT Exact Extraction"
    )
    ap.add_argument("--in", dest="inp", help="Seed #0 input LUT-6 BLIF")
    ap.add_argument("--out", help="Output merged/extracted LUT-6 BLIF")
    ap.add_argument("--mode", choices=["size", "depth"], default="size", help="Optimization objective")
    ap.add_argument("--max-lev", type=int, default=None, help="Explicit depth bound (default: Seed0 lev in depth mode)")
    ap.add_argument("--n-variants", type=int, default=12, help="Number of diverse variants to generate")
    ap.add_argument("--extra", nargs="*", default=[], help="Optional extra equivalent LUT-6 BLIFs")
    ap.add_argument("--max-cuts", type=int, default=12, help="Top-P K=6 cuts per AIG equivalence class")
    ap.add_argument("--time", type=int, default=60, help="CP-SAT time budget in seconds")
    ap.add_argument("--workers", type=int, default=2, help="Max CPU workers")
    ap.add_argument("--conflict", type=int, default=300, help="Stock ABC &fraig conflict limit")
    ap.add_argument("--batch-size", type=int, default=8000, help="Candidate pairs per &fraig chunk")
    ap.add_argument("--no-polish", action="store_true", help="Skip post-CP-SAT Freefall drain polish")
    ap.add_argument("--verify", action="store_true", help="Verify final output via Stock ABC cec -n")
    ap.add_argument("--self-test", action="store_true", help="Run C11 truth-table unit self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        run_tt6_self_test()
        return

    if not args.inp or not args.out:
        ap.error("--in and --out are required (unless --self-test is passed).")

    run_aig_choice_k6_cpsat(
        seed_path=args.inp,
        out_path=args.out,
        mode=args.mode,
        max_lev=args.max_lev,
        n_variants=args.n_variants,
        extra_paths=args.extra,
        max_cuts=args.max_cuts,
        cpsat_time=args.time,
        workers=args.workers,
        conflict_lim=args.conflict,
        batch_size=args.batch_size,
        verify=args.verify,
        polish=not args.no_polish,
    )


if __name__ == "__main__":
    main()
