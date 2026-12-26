#!/usr/bin/env python3
# Built on the multi-variant &fraig + CP-SAT exact-cover netlist merging insight
# introduced by Alexandra Perebikovsky & Michiel Kosters (Kvanta, EPFL 2027 PR #155).
"""
cmsa_depth_fusion.py — Freefall v6.2 Closed-Loop CMSA + Tight [a_min, r_max] Depth-Budget Fusion
================================================================================================
Implements:
  - Rank 3 (Closed-Loop CMSA):
      * Persistent Semantic Choice Archive across CMSA iterations with incremental Stock ABC
        `&fraig` equivalence proving (0 SAT calls for structurally congruent cones).
      * Choice Aging: newly observed & incumbent/CP-SAT-selected implementations reset age=0;
        unselected archive choices increment age and are purged when age > max_age (incumbent
        cover protected for monotone progress).
      * Generator Credit Assignment: tracks source generator families per implementation,
        credits families whose choices are selected by CP-SAT (with extra weight on novel
        selected choices), and adapts per-iteration sampling probabilities.
  - Rank 7 (Tight [a_min, r_max] Domain Collapse + Fat-Depth / Slim-Area Hybrid Fusion):
      * Exact forward fixed-point relaxation (Knuth hyperpath) for earliest achievable arrival
        a_min[c], combined with exact backward fixed-point relaxation + mandatory-dominator
        tightening from POs (r_max[po] = D_target) iterated to fixed point.
      * Pre-prunes every implementation i of class c with 1 + max_{d in FI(i)} a_min[d] > r_max[c],
        collapses CP-SAT level domains directly to lev[c] in [a_min[c], r_max[c]] (constants when
        a_min[c] == r_max[c]), and drops automatically-satisfied level indicator constraints.
      * Optional --try-depth-drop: tests D_target = orig_lev - 1 feasibility via instant
        [a_min, r_max] domain collapse + CP-SAT before falling back to orig_lev.
      * Fat-Depth + Slim-Area Hybrid Pool Construction: deliberately pairs aggressive depth-only
        generators (ABC `if -K 6` without `-a`, `&sopb; &if -K 6`, `resyn2; if -K 6`,
        `dc2; if -K 6`, `level_breaker_v7_c11`, Freefall depth-mode `GNN-10.2`) with compact
        area-only generators (`if -K 6 -a; mfs2 -e -a; lutpack`, Freefall size-mode
        `GNN-10.2 + Move 8 Fission`, `Move 32 v3 --rotate`, `Anchored E-Graph`) in the SAME
        choice supergraph.
"""

import argparse
import heapq
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

try:
    from ortools.sat.python import cp_model
except ImportError:
    cp_model = None

FREEFALL_ROOT = os.environ.get("FREEFALL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(FREEFALL_ROOT, "bin")
WT_DIR = os.path.join(FREEFALL_ROOT, "weights")
TOOL_DIR = os.path.join(FREEFALL_ROOT, "tool")
ABC = (
    os.environ.get("ABC_BIN")
    or shutil.which("yosys-abc")
    or shutil.which("abc")
    or "/Users/agent/oss-cad-suite/bin/yosys-abc"
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

BASE6 = [
    0xAAAAAAAAAAAAAAAA,
    0xCCCCCCCCCCCCCCCC,
    0xF0F0F0F0F0F0F0F0,
    0xFF00FF00FF00FF00,
    0xFFFF0000FFFF0000,
    0xFFFFFFFF00000000,
]

# Expanded Berkeley ABC resyn2 (does not rely on abc.rc alias)
ABC_RESYN2 = "balance; rewrite; refactor; balance; rewrite; rewrite -z; balance; refactor -z; rewrite -z; balance"

# 8 Orthogonal Generator Families: 4 Fat-Depth + 4 Slim-Area
FAT_DEPTH_FAMILIES = [
    "fat_abc_if_depth",
    "fat_abc_resyn2_dc2_depth",
    "fat_level_breaker",
    "fat_gnn10_depth",
]
SLIM_AREA_FAMILIES = [
    "slim_abc_area",
    "slim_gnn10_fission",
    "slim_move32_rotate",
    "slim_egraph",
]
ALL_GEN_FAMILIES = FAT_DEPTH_FAMILIES + SLIM_AREA_FAMILIES

INF_LEV = 10**9


# ---------------------------------------------------------------------------
# Stock ABC helpers & BLIF I/O
# ---------------------------------------------------------------------------

def abc_stats(path):
    if not path or not os.path.exists(path):
        return None
    try:
        r = subprocess.run(
            [ABC, "-q", f"read_blif {path}; &get -m; &ps"],
            capture_output=True, text=True, timeout=120,
        )
        m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
        return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except Exception:
        return None


def cec_pass(ref_p, cand_p, tmo=240):
    try:
        r = subprocess.run(
            [ABC, "-q", f"cec -n {ref_p} {cand_p}"],
            capture_output=True, text=True, timeout=tmo,
        )
        return "Networks are equivalent" in (r.stdout + r.stderr)
    except Exception:
        return False


def parse_blif_luts(path):
    """Parse BLIF into (pis, pos, gates_dict) where gates_dict[out] = (fanins_tuple, tt_int).
    Handles backslash line continuations for .inputs, .outputs, and .names headers.
    """
    pis, pos = [], []
    gates = {}
    mode = None
    names_toks = None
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
                names_toks = None
                if s.startswith(".inputs"):
                    mode = "in"
                    toks = s.split()[1:]
                elif s.startswith(".outputs"):
                    mode = "out"
                    toks = s.split()[1:]
                elif s.startswith(".names"):
                    mode = "names"
                    toks = s.split()[1:]
                    cont = bool(toks and toks[-1] == "\\")
                    if cont:
                        toks = toks[:-1]
                    if cont:
                        names_toks = list(toks)
                    else:
                        mode = None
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
                if mode == "names":
                    names_toks.extend(toks)
                    if not cont:
                        mode = None
                        if names_toks:
                            cur_out = names_toks[-1]
                            cur_ins = names_toks[:-1]
                            onset = 0
                            is_off = False
                        names_toks = None
                else:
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


def topo_order(pis, gates):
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


def eval_lut_words(tt, k, fi_words, nwords):
    ALL = (1 << (64 * nwords)) - 1
    if k == 0:
        return ALL if (tt & 1) else 0
    if k == 1:
        if tt == 0:
            return 0
        if tt == 3:
            return ALL
        if tt == 2:
            return fi_words[0]
        return ALL ^ fi_words[0]
    res = 0
    for m in range(1 << k):
        if (tt >> m) & 1:
            term = ALL
            for j in range(k):
                if (m >> j) & 1:
                    term &= fi_words[j]
                else:
                    term &= (ALL ^ fi_words[j])
            res |= term
    return res


def flip_tt_input(tt, k, j):
    ntt = 0
    for m in range(1 << k):
        if (tt >> m) & 1:
            ntt |= (1 << (m ^ (1 << j)))
    return ntt


def reduce_and_canonicalize_impl(fi_ids, fi_pols, out_pol, tt, const_id=0):
    """
    Absorb input/output polarities into `tt`, cofactor out any constant-0 fanins (`const_id`)
    and duplicate fanin IDs, remove vacuous inputs if any, and sort fanins canonically.
    Returns (new_fi_tuple, new_tt).
    """
    k = len(fi_ids)
    fm = (1 << (1 << k)) - 1
    tt &= fm
    if out_pol:
        tt = (~tt) & fm
    for j, p in enumerate(fi_pols):
        if p:
            tt = flip_tt_input(tt, k, j)

    # Map distinct non-const fanins in sorted order
    unique_fi = sorted(set(x for x in fi_ids if x != const_id))
    nk = len(unique_fi)
    pos_map = {x: idx for idx, x in enumerate(unique_fi)}

    # Evaluate reduced truth table by matching old positions to new positions (const_id -> 0)
    ntt = 0
    for nm in range(1 << nk):
        om = 0
        for j, x in enumerate(fi_ids):
            if x != const_id and ((nm >> pos_map[x]) & 1):
                om |= (1 << j)
        if (tt >> om) & 1:
            ntt |= (1 << nm)

    # Drop vacuous fanins (inputs that tt does not depend on) for cleaner choice graph
    if nk > 0:
        keep = []
        for j in range(nk):
            bit = 1 << j
            depends = False
            for m in range(1 << nk):
                if (m & bit) == 0:
                    if ((ntt >> m) & 1) != ((ntt >> (m | bit)) & 1):
                        depends = True
                        break
            if depends:
                keep.append(j)
        if len(keep) < nk:
            fk = len(keep)
            ftt = 0
            for fm_idx in range(1 << fk):
                om = 0
                for nj, oj in enumerate(keep):
                    if (fm_idx >> nj) & 1:
                        om |= (1 << oj)
                if (ntt >> om) & 1:
                    ftt |= (1 << fm_idx)
            unique_fi = [unique_fi[oj] for oj in keep]
            ntt = ftt

    return tuple(unique_fi), ntt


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


# ---------------------------------------------------------------------------
# Stock ABC chunked parallel &fraig prover
# ---------------------------------------------------------------------------

def _prove_fraig_chunk(chunk_id, pis, variants, chunk_pairs, global_indices, work_dir, conflict_lim, chunk_tmo):
    miter_p = os.path.join(work_dir, f"miter_c{chunk_id}.blif")
    proved_p = os.path.join(work_dir, f"proved_c{chunk_id}.blif")

    need_nodes = set()
    for (vm_a, na), (vm_b, nb), _ in chunk_pairs:
        if vm_a >= 0:
            need_nodes.add((vm_a, na))
        if vm_b >= 0:
            need_nodes.add((vm_b, nb))

    used_by_v = defaultdict(set)
    for vm, nd in need_nodes:
        used_by_v[vm].add(nd)

    for vm, nds in list(used_by_v.items()):
        v_pis, v_pos, gates, order = variants[vm]
        q = deque(list(nds))
        while q:
            u = q.popleft()
            if u in gates:
                for fi in gates[u][0]:
                    if fi in gates and fi not in nds:
                        nds.add(fi)
                        q.append(fi)

    pi_maps = {}
    for vm in used_by_v:
        v_pis = variants[vm][0]
        pi_maps[vm] = {v_pis[i]: pis[i] for i in range(len(pis))}

    with open(miter_p, "w") as f:
        f.write(".model fraig_miter\n")
        f.write(".inputs " + " ".join(pis) + "\n")
        diff_names = [f"__d_{idx}" for idx in range(len(chunk_pairs))]
        f.write(".outputs " + " ".join(diff_names) + "\n")
        for vm in sorted(used_by_v.keys()):
            v_pis, v_pos, gates, order = variants[vm]
            nds = used_by_v[vm]
            pmap = pi_maps[vm]
            for g in order:
                if g not in nds:
                    continue
                ins, tt = gates[g]
                mapped_ins = [pmap[u] if u in pmap else f"v{vm}_{u}" for u in ins]
                write_names_block(f, mapped_ins, f"v{vm}_{g}", tt)
        for idx, ((vm_a, na), (vm_b, nb), flip) in enumerate(chunk_pairs):
            pmap_b = pi_maps[vm_b]
            wb = pmap_b[nb] if nb in pmap_b else f"v{vm_b}_{nb}"
            if vm_a == -1:
                write_names_block(f, [wb], diff_names[idx], 1 if flip else 2)
                continue
            pmap_a = pi_maps[vm_a]
            wa = pmap_a[na] if na in pmap_a else f"v{vm_a}_{na}"
            if wa == wb:
                f.write(f".names {diff_names[idx]}\n")
                if flip:
                    f.write("1\n")
            else:
                write_names_block(f, [wa, wb], diff_names[idx], 9 if flip else 6)
        f.write(".end\n")

    cmd = f"read_blif {miter_p}; strash; &get; &fraig -C {conflict_lim}; &put; write_blif {proved_p}"
    proved = set()
    try:
        subprocess.run([ABC, "-q", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=chunk_tmo)
        if os.path.exists(proved_p):
            _, p_pos, pgates = parse_blif_luts(proved_p)
            if len(p_pos) == len(diff_names):
                for idx, pn in enumerate(p_pos):
                    if pn in pgates:
                        ins, tt = pgates[pn]
                        if len(ins) == 0 and tt == 0:
                            proved.add(global_indices[idx])
    except subprocess.TimeoutExpired:
        pass
    finally:
        for fp in (miter_p, proved_p):
            if os.path.exists(fp):
                os.remove(fp)
    return proved


def prove_equivalences_fraig(pis, variants, cand_pairs, work_dir, conflict_lim=500, batch_size=6000, workers=2, chunk_tmo=120):
    if not cand_pairs:
        return set()
    t0 = time.time()
    n = len(cand_pairs)
    if n <= batch_size:
        proved = _prove_fraig_chunk(
            0, pis, variants, cand_pairs, list(range(n)), work_dir, conflict_lim, max(chunk_tmo, 180)
        )
        print(
            f"  [FRAIG] Proved {len(proved)}/{n} new candidate pairs via Stock ABC &fraig -C {conflict_lim} [{time.time()-t0:.1f}s]",
            flush=True,
        )
        return proved

    indexed = sorted(range(n), key=lambda i: (cand_pairs[i][1][0], cand_pairs[i][0][0]))
    chunks = []
    for off in range(0, n, batch_size):
        gidxs = indexed[off : off + batch_size]
        cpairs = [cand_pairs[i] for i in gidxs]
        chunks.append((len(chunks), cpairs, gidxs))

    proved = set()
    with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
        futs = [
            ex.submit(_prove_fraig_chunk, cid, pis, variants, cp, gi, work_dir, conflict_lim, chunk_tmo)
            for cid, cp, gi in chunks
        ]
        for fu in futs:
            proved |= fu.result()
    print(
        f"  [FRAIG] Proved {len(proved)}/{n} new candidate pairs ({len(chunks)} chunks, -C {conflict_lim}) [{time.time()-t0:.1f}s]",
        flush=True,
    )
    return proved


# ---------------------------------------------------------------------------
# Rank 3: Persistent Semantic Choice Archive with Incremental &fraig & Aging
# ---------------------------------------------------------------------------

class ImplRecord:
    __slots__ = ("iid", "cid", "fi", "tt", "age", "sources")

    def __init__(self, iid, cid, fi, tt, source):
        self.iid = iid
        self.cid = cid
        self.fi = fi
        self.tt = tt
        self.age = 0
        self.sources = {source} if source else set()


class PersistentChoiceArchive:
    """
    Maintains a persistent proved semantic choice graph across CMSA iterations:
      - Canonical polarity convention: input pattern 0 is all-zeros, so bit 0 of every
        node's 4096-bit signature is f(0,...,0). Every equivalence class `cid` represents
        the 0-preserving function f_cid(0,...,0) == 0 (CONST_CLS = 0, PI_CLS = 1..n_pi).
      - Structural congruence table `impl_to_cls[(fi_cls_tuple, canon_tt)] -> cid` resolves
        previously proved cones in O(1) with ZERO &fraig SAT calls on future iterations.
      - Witness store `cls_witness[cid] = (vid, node_name, pol)` keeps one grounded acyclic
        combinational cone per class for incremental `&fraig` proving of new batch nodes.
      - Tracks `age` and `sources` (generator family tags) per active LUT-6 implementation,
        and protects the current incumbent's exact cover from aging purge.
    """

    def __init__(self, seed0_path, nwords=64, sim_seed=20261225):
        self.seed0_path = seed0_path
        pis0, pos0, gates0 = parse_blif_luts(seed0_path)
        order0 = topo_order(pis0, gates0)
        if len(order0) != len(gates0):
            raise RuntimeError("Seed #0 BLIF is cyclic or invalid.")

        self.pis0 = pis0
        self.pos0 = pos0
        self.n_pi = len(pis0)
        self.CONST_CLS = 0
        self.PI_CLS = {i: 1 + i for i in range(self.n_pi)}
        self.next_cls = 1 + self.n_pi

        # 4,096-pattern random simulation with pattern 0 == all-zeros
        self.nwords = nwords
        self.nbits = 64 * nwords
        self.ALL = (1 << self.nbits) - 1
        rng = random.Random(sim_seed)
        self.pi_sigs = [(rng.getrandbits(self.nbits) & ~1) for _ in range(self.n_pi)]

        # Witness variant store: list of (v_pis, v_pos, gates, order)
        self.variants = []
        # Canonical signature -> primary proved class ID
        self.sig_to_rep = {0: self.CONST_CLS}
        for i in range(self.n_pi):
            self.sig_to_rep[self.pi_sigs[i]] = self.PI_CLS[i]

        # cls_witness[cid] = (vid, node_name, pol) for cid > n_pi
        self.cls_witness = {}
        # Persistent congruence cache: (sorted_fi_cids, zero_preserving_tt) -> cid
        self.impl_to_cls = {}

        # Active implementations in archive
        self.next_iid = 0
        self.active_impls = {}       # iid -> ImplRecord
        self.key_to_iid = {}         # (cid, fi, tt) -> iid
        self.cls_impls = defaultdict(set)  # cid -> set of active iids

        # PO targets (resolved when ingesting Seed #0)
        self.po_sigs0 = None
        self.po_targets = None  # list of (po_name, cid, pol)

        # Incumbent cover protection & warm-start tracking
        self.incumbent_impls = set()   # set of iids forming the current best incumbent
        self.incumbent_cls = set()
        self.incumbent_lev = {}        # cid -> lev in incumbent

    def canon_sig(self, val):
        return ((self.ALL ^ val), 1) if (val & 1) else (val, 0)

    def _simulate_variant(self, v_pis, v_pos, gates, order):
        if len(v_pis) != self.n_pi or len(v_pos) != len(self.pos0) or len(order) != len(gates):
            return None
        vals = {}
        sig_info = {}
        for i, pin in enumerate(v_pis):
            vals[pin] = self.pi_sigs[i]
            sig_info[pin] = (self.pi_sigs[i], 0)
        for g in order:
            ins, tt = gates[g]
            if any(u not in vals for u in ins):
                return None
            v = eval_lut_words(tt, len(ins), [vals[u] for u in ins], self.nwords)
            vals[g] = v
            sig_info[g] = self.canon_sig(v)
        if any(po not in sig_info for po in v_pos):
            return None
        po_sigs = [sig_info[po] for po in v_pos]
        if self.po_sigs0 is None:
            self.po_sigs0 = po_sigs
        elif po_sigs != self.po_sigs0:
            return None
        return sig_info

    def ingest_batch(self, tagged_paths, work_dir, conflict_lim=500, batch_size=6000, workers=2,
                     record_as_incumbent=False):
        """
        Incrementally parse, simulate, structurally deduplicate, `&fraig`-prove, and merge
        a batch of `(blif_path, source_gen)` variants into the persistent archive.
        Returns a summary dict + list of variant IDs ingested.
        """
        t0 = time.time()
        batch_vids = []
        batch_sources = {}
        batch_sigs = {}

        for path, src in tagged_paths:
            if not path or not os.path.exists(path):
                continue
            try:
                v_pis, v_pos, gates = parse_blif_luts(path)
                order = topo_order(v_pis, gates)
                sig_info = self._simulate_variant(v_pis, v_pos, gates, order)
            except Exception:
                sig_info = None
            if sig_info is None:
                continue
            vid = len(self.variants)
            self.variants.append((v_pis, v_pos, gates, order))
            batch_vids.append(vid)
            batch_sources[vid] = src
            batch_sigs[vid] = sig_info

        if not batch_vids:
            return {
                "valid": 0, "total": len(tagged_paths), "congruence_hits": 0,
                "fraig_pairs": 0, "fraig_proved": 0, "new_impls": 0, "rediscovered": 0,
                "vids": [],
            }

        # Pass A: Bottom-up structural congruence against archive + batch structural dedup
        node_cls = {}            # (vid, node) -> (cid, pol) when resolved
        node_sh = {}             # (vid, node) -> (sh_id, pol) when unresolved
        batch_sh_table = {}      # (fi_rep_tuple, canon_tt) -> sh_id
        next_sh = 0
        congruence_hits = 0
        unresolved_by_cs = defaultdict(list)  # cs -> [(vid, g, pol, sh_id)]

        for vid in batch_vids:
            v_pis, v_pos, gates, order = self.variants[vid]
            sig_info = batch_sigs[vid]
            cur_rep = {}  # node -> (("C", cid) or ("S", sh_id), pol)
            for i, pin in enumerate(v_pis):
                cid = self.PI_CLS[i]
                node_cls[(vid, pin)] = (cid, 0)
                cur_rep[pin] = (("C", cid), 0)

            for g in order:
                ins, tt = gates[g]
                k = len(ins)
                if k == 0:
                    p = tt & 1
                    node_cls[(vid, g)] = (self.CONST_CLS, p)
                    cur_rep[g] = (("C", self.CONST_CLS), p)
                    continue
                if k == 1:
                    r0, p0 = cur_rep[ins[0]]
                    if tt == 0:
                        node_cls[(vid, g)] = (self.CONST_CLS, 0)
                        cur_rep[g] = (("C", self.CONST_CLS), 0)
                    elif tt == 3:
                        node_cls[(vid, g)] = (self.CONST_CLS, 1)
                        cur_rep[g] = (("C", self.CONST_CLS), 1)
                    elif tt == 2:
                        if r0[0] == "C":
                            node_cls[(vid, g)] = (r0[1], p0)
                        else:
                            node_sh[(vid, g)] = (r0[1], p0)
                        cur_rep[g] = (r0, p0)
                    else:
                        np = 1 - p0
                        if r0[0] == "C":
                            node_cls[(vid, g)] = (r0[1], np)
                        else:
                            node_sh[(vid, g)] = (r0[1], np)
                        cur_rep[g] = (r0, np)
                    continue

                fi_reps = [cur_rep[u][0] for u in ins]
                fi_pols = [cur_rep[u][1] for u in ins]
                all_resolved = all(r[0] == "C" for r in fi_reps)

                if all_resolved:
                    fi_c = [r[1] for r in fi_reps]
                    new_fi, new_tt = reduce_and_canonicalize_impl(fi_c, fi_pols, 0, tt, const_id=self.CONST_CLS)
                    if len(new_fi) == 0:
                        p = new_tt & 1
                        node_cls[(vid, g)] = (self.CONST_CLS, p)
                        cur_rep[g] = (("C", self.CONST_CLS), p)
                        congruence_hits += 1
                        continue
                    if len(new_fi) == 1:
                        p = 0 if new_tt == 2 else 1
                        node_cls[(vid, g)] = (new_fi[0], p)
                        cur_rep[g] = (("C", new_fi[0]), p)
                        congruence_hits += 1
                        continue
                    out_p = new_tt & 1
                    if out_p:
                        new_tt = (~new_tt) & ((1 << (1 << len(new_fi))) - 1)
                    hit_cid = self.impl_to_cls.get((new_fi, new_tt))
                    if hit_cid is not None:
                        node_cls[(vid, g)] = (hit_cid, out_p)
                        cur_rep[g] = (("C", hit_cid), out_p)
                        congruence_hits += 1
                        continue
                    # Not yet in archive: assign batch sh_id
                    sh_key = (tuple(("C", c) for c in new_fi), new_tt)
                else:
                    # Mix of ("C", cid) and ("S", sh_id)
                    new_fi, new_tt = reduce_and_canonicalize_impl(fi_reps, fi_pols, 0, tt, const_id=("C", self.CONST_CLS))
                    if len(new_fi) == 0:
                        p = new_tt & 1
                        node_cls[(vid, g)] = (self.CONST_CLS, p)
                        cur_rep[g] = (("C", self.CONST_CLS), p)
                        continue
                    if len(new_fi) == 1:
                        p = 0 if new_tt == 2 else 1
                        r0 = new_fi[0]
                        if r0[0] == "C":
                            node_cls[(vid, g)] = (r0[1], p)
                        else:
                            node_sh[(vid, g)] = (r0[1], p)
                        cur_rep[g] = (r0, p)
                        continue
                    out_p = new_tt & 1
                    if out_p:
                        new_tt = (~new_tt) & ((1 << (1 << len(new_fi))) - 1)
                    sh_key = (new_fi, new_tt)

                if sh_key not in batch_sh_table:
                    batch_sh_table[sh_key] = next_sh
                    next_sh += 1
                sid = batch_sh_table[sh_key]
                node_sh[(vid, g)] = (sid, out_p)
                cur_rep[g] = (("S", sid), out_p)
                cs, sim_pol = sig_info[g]
                unresolved_by_cs[cs].append((vid, g, sim_pol, sid))

        # Pass B: Queue ONE &fraig pair per distinct unresolved sh_id per signature group
        cand_pairs = []
        pair_meta = []  # (cs, sid, target_cid_or_None, batch_rep_sid_or_None)
        sh_nodes = defaultdict(list)  # (cs, sid) -> [(vid, g, sim_pol)]
        batch_new_rep = {}  # cs -> (rep_sid, rep_vid, rep_g, rep_pol)

        for cs, items in unresolved_by_cs.items():
            for vid, g, sim_pol, sid in items:
                sh_nodes[(cs, sid)].append((vid, g, sim_pol))

            seen_sids = set()
            if cs in self.sig_to_rep:
                rep_cid = self.sig_to_rep[cs]
                if rep_cid == self.CONST_CLS:
                    rep_ref = (-1, "__CONST0__")
                    rep_pol = 0
                elif rep_cid <= self.n_pi:
                    pi_idx = rep_cid - 1
                    rep_ref = (0, self.variants[0][0][pi_idx])
                    rep_pol = 0
                else:
                    w_vid, w_nd, w_pol = self.cls_witness[rep_cid]
                    rep_ref = (w_vid, w_nd)
                    rep_pol = w_pol
                for vid, g, sim_pol, sid in items:
                    if sid in seen_sids:
                        continue
                    seen_sids.add(sid)
                    cand_pairs.append((rep_ref, (vid, g), int(sim_pol != rep_pol)))
                    pair_meta.append((cs, sid, rep_cid, None))
            else:
                # Brand-new signature: pick first distinct sh_id as representative
                items_sorted = sorted(items, key=lambda x: (x[0], x[1]))
                r_vid, r_g, r_pol, r_sid = items_sorted[0]
                batch_new_rep[cs] = (r_sid, r_vid, r_g, r_pol)
                seen_sids.add(r_sid)
                for vid, g, sim_pol, sid in items_sorted[1:]:
                    if sid in seen_sids:
                        continue
                    seen_sids.add(sid)
                    cand_pairs.append(((r_vid, r_g), (vid, g), int(sim_pol != r_pol)))
                    pair_meta.append((cs, sid, None, r_sid))

        proved_idx = prove_equivalences_fraig(
            self.pis0, self.variants, cand_pairs, work_dir,
            conflict_lim=conflict_lim, batch_size=batch_size, workers=workers,
        )

        # Pass C: Allocate classes for brand-new representatives & apply proved merges
        # 1. Allocate new classes for brand-new signature reps
        batch_rep_cid = {}
        for cs, (r_sid, r_vid, r_g, r_pol) in batch_new_rep.items():
            cid = self.next_cls
            self.next_cls += 1
            self.sig_to_rep[cs] = cid
            self.cls_witness[cid] = (r_vid, r_g, r_pol)
            batch_rep_cid[cs] = cid
            for vid, g, sim_pol in sh_nodes[(cs, r_sid)]:
                node_cls[(vid, g)] = (cid, sim_pol)

        # 2. Apply proved merges
        for idx in proved_idx:
            cs, sid, target_cid, _ = pair_meta[idx]
            cid = target_cid if target_cid is not None else batch_rep_cid[cs]
            for vid, g, sim_pol in sh_nodes[(cs, sid)]:
                node_cls[(vid, g)] = (cid, sim_pol)

        # 3. Conservatively split any unproved sh_id into its own fresh class (zero unsound merges)
        unproved_sh_cls = {}
        for (cs, sid), nlist in sh_nodes.items():
            for vid, g, sim_pol in nlist:
                if (vid, g) in node_cls:
                    continue
                if sid not in unproved_sh_cls:
                    cid = self.next_cls
                    self.next_cls += 1
                    self.cls_witness[cid] = (vid, g, sim_pol)
                    unproved_sh_cls[sid] = cid
                cid = unproved_sh_cls[sid]
                node_cls[(vid, g)] = (cid, sim_pol)

        # Resolve any 1-input buffer/inv gates whose fanin was unresolved in Pass A
        for vid in batch_vids:
            v_pis, v_pos, gates, order = self.variants[vid]
            for g in order:
                if (vid, g) in node_cls:
                    continue
                ins, tt = gates[g]
                if len(ins) == 0:
                    node_cls[(vid, g)] = (self.CONST_CLS, tt & 1)
                elif len(ins) == 1:
                    fc, fp = node_cls[(vid, ins[0])]
                    if tt == 0:
                        node_cls[(vid, g)] = (self.CONST_CLS, 0)
                    elif tt == 3:
                        node_cls[(vid, g)] = (self.CONST_CLS, 1)
                    elif tt == 2:
                        node_cls[(vid, g)] = (fc, fp)
                    else:
                        node_cls[(vid, g)] = (fc, 1 - fp)
                else:
                    cid = self.next_cls
                    self.next_cls += 1
                    _, sim_pol = batch_sigs[vid][g]
                    self.cls_witness[cid] = (vid, g, sim_pol)
                    node_cls[(vid, g)] = (cid, sim_pol)

        # Initialize PO targets on very first ingest (Seed #0)
        if self.po_targets is None:
            v0_pos = self.variants[0][1]
            self.po_targets = [(self.pos0[j], *node_cls[(0, po0)]) for j, po0 in enumerate(v0_pos)]

        # Extract canonical LUT-6 implementations into persistent archive & update congruence cache
        new_impls = 0
        rediscovered = 0
        for vid in batch_vids:
            v_pis, v_pos, gates, order = self.variants[vid]
            src = batch_sources[vid]
            # Restrict to PO-reachable gates of this variant so dead gates don't pollute archive
            vis = set(v_pos)
            q = deque(list(v_pos))
            while q:
                u = q.popleft()
                if u in gates:
                    for fi in gates[u][0]:
                        if fi not in vis:
                            vis.add(fi)
                            q.append(fi)

            var_used_impls = set()
            var_used_cls = set()
            var_lev = {}
            for pin in v_pis:
                var_lev[pin] = 0

            for g in order:
                ins, tt = gates[g]
                if len(ins) == 0:
                    var_lev[g] = 0
                    continue
                if len(ins) == 1:
                    var_lev[g] = var_lev.get(ins[0], 0)
                    continue
                var_lev[g] = 1 + max((var_lev.get(u, 0) for u in ins), default=0)
                if g not in vis:
                    continue
                cid, out_pol = node_cls[(vid, g)]
                if cid <= self.n_pi:
                    continue
                fi_c = [node_cls[(vid, u)][0] for u in ins]
                fi_p = [node_cls[(vid, u)][1] for u in ins]
                new_fi, new_tt = reduce_and_canonicalize_impl(fi_c, fi_p, out_pol, tt, const_id=self.CONST_CLS)
                if len(new_fi) < 2 or cid in new_fi:
                    continue
                # Register congruence for future 0-SAT resolution
                if (new_fi, new_tt) not in self.impl_to_cls:
                    self.impl_to_cls[(new_fi, new_tt)] = cid

                key = (cid, new_fi, new_tt)
                if key in self.key_to_iid:
                    iid = self.key_to_iid[key]
                    rec = self.active_impls[iid]
                    rec.age = 0
                    if src:
                        rec.sources.add(src)
                    rediscovered += 1
                else:
                    iid = self.next_iid
                    self.next_iid += 1
                    rec = ImplRecord(iid, cid, new_fi, new_tt, src)
                    self.active_impls[iid] = rec
                    self.key_to_iid[key] = iid
                    self.cls_impls[cid].add(iid)
                    new_impls += 1

                if record_as_incumbent and cid not in var_used_cls:
                    var_used_cls.add(cid)
                    var_used_impls.add(iid)
                    self.incumbent_lev[cid] = var_lev[g]

            if record_as_incumbent:
                self.incumbent_impls = var_used_impls
                self.incumbent_cls = var_used_cls
                for iid in self.incumbent_impls:
                    if iid in self.active_impls:
                        self.active_impls[iid].age = 0

        print(
            f"  [ARCHIVE] +{len(batch_vids)}/{len(tagged_paths)} PO-valid variants | "
            f"congruence_hits={congruence_hits} (0 SAT) | "
            f"+{new_impls} new impls, {rediscovered} refreshed | "
            f"total_active={len(self.active_impls)} [{time.time()-t0:.1f}s]",
            flush=True,
        )
        return {
            "valid": len(batch_vids),
            "total": len(tagged_paths),
            "congruence_hits": congruence_hits,
            "fraig_pairs": len(cand_pairs),
            "fraig_proved": len(proved_idx),
            "new_impls": new_impls,
            "rediscovered": rediscovered,
            "vids": batch_vids,
        }

    def age_and_prune(self, selected_iids, max_age):
        """
        CMSA Choice Aging:
          - Reset age=0 for CP-SAT-selected impls and incumbent-protected impls.
          - Increment age += 1 for all other active impls.
          - Purge impls with age > max_age (never purging incumbent-protected impls).
        """
        protected = set(selected_iids) | set(self.incumbent_impls)
        purged = 0
        age_hist = Counter()
        for iid in list(self.active_impls.keys()):
            rec = self.active_impls[iid]
            if iid in protected:
                rec.age = 0
                age_hist[0] += 1
            else:
                rec.age += 1
                if rec.age > max_age:
                    del self.active_impls[iid]
                    self.key_to_iid.pop((rec.cid, rec.fi, rec.tt), None)
                    self.cls_impls[rec.cid].discard(iid)
                    if not self.cls_impls[rec.cid]:
                        del self.cls_impls[rec.cid]
                    purged += 1
                else:
                    age_hist[rec.age] += 1
        return purged, dict(sorted(age_hist.items()))


# ---------------------------------------------------------------------------
# Rank 7: Tight [a_min, r_max] Bidirectional Bound Propagation & Domain Collapse
# ---------------------------------------------------------------------------

def collapse_domains_bidirectional(archive, d_target):
    """
    Runs iterative exact forward + backward + mandatory-dominator bound propagation
    to fixed point over the archive's PO-reachable choice graph under depth budget `d_target`.

    1. Forward fixed-point (Knuth exact shortest hyperpath):
         a_min[c] = 0 for c <= n_pi
         a_min[c] = min_{i in I(c)} (1 + max_{d in FI(i)} a_min[d])
    2. Mandatory-dominator tightening:
         Every PO class c > n_pi is mandatory (u[c] == 1, mand_ub[c] <= d_target).
         If mandatory class c has common fanin d in intersection_{i in I(c)} FI(i)
         (in particular whenever |I(c)| == 1), then d is also mandatory and
         mand_ub[d] = min(mand_ub[d], mand_ub[c] - 1).
    3. Backward fixed-point (OR-AND choice-graph sound upper bound):
         r_max[po] = mand_ub[po] for PO classes
         r_max[d]  = max { min(r_max[p] - 1, mand_ub[d]) |
                           exists feasible impl i in I(p) with d in FI(i)
                           and 1 + max_{x in FI(i)} a_min[x] <= r_max[p] }
    4. Pre-prunes every impl i of class p where 1 + max_{d in FI(i)} a_min[d] > r_max[p]
       and every class c where a_min[c] > r_max[c] or no surviving impls remain.
    5. Repeats (1)-(4) until fixed point!

    Returns dict with surviving `active_cls`, `surviving_cls_impls`, `a_min`, `r_max`,
    `mandatory`, `feasible`, and detailed pruning statistics.
    """
    t0 = time.time()
    n_pi = archive.n_pi
    po_internal = sorted(set(c for _, c, _ in archive.po_targets if c > n_pi))

    # Step 0: Collect initial PO-reachable subgraph from active archive impls
    reach = set(c for _, c, _ in archive.po_targets)
    q = deque(list(reach))
    while q:
        c = q.popleft()
        for iid in archive.cls_impls.get(c, ()):
            for d in archive.active_impls[iid].fi:
                if d not in reach:
                    reach.add(d)
                    q.append(d)

    init_cls = sorted(c for c in reach if c > n_pi)
    surv_cls = set(init_cls)
    surv_impls = {c: [iid for iid in archive.cls_impls.get(c, ())] for c in init_cls}
    before_cls = len(init_cls)
    before_impls = sum(len(v) for v in surv_impls.values())

    # Quick check: every internal PO must have >= 1 active impl
    for po in po_internal:
        if not surv_impls.get(po):
            return {
                "feasible": False,
                "reason": f"PO class {po} has 0 active implementations",
                "before_cls": before_cls,
                "before_impls": before_impls,
                "after_cls": 0,
                "after_impls": 0,
                "elapsed": time.time() - t0,
            }

    mandatory = set(po_internal)
    mand_ub = {c: d_target for c in surv_cls}
    a_min = {}
    r_max = {}
    rounds = 0

    while True:
        rounds += 1

        # (1) Forward exact fixed-point via Knuth shortest-hyperpath (handles arbitrary cycles!)
        a_min = {}
        fo_impls = defaultdict(list)  # d -> list of iid
        unsettled = {}
        impl_max_fi = {}
        heap = []
        finalized = set()

        for c in range(n_pi + 1):
            a_min[c] = 0
            heapq.heappush(heap, (0, c))
        for c in surv_cls:
            a_min[c] = INF_LEV

        for c in surv_cls:
            for iid in surv_impls[c]:
                fi = archive.active_impls[iid].fi
                unsettled[iid] = len(fi)
                impl_max_fi[iid] = 0
                for d in fi:
                    fo_impls[d].append(iid)

        while heap:
            val, d = heapq.heappop(heap)
            if d in finalized:
                continue
            finalized.add(d)
            for iid in fo_impls.get(d, ()):
                if val > impl_max_fi[iid]:
                    impl_max_fi[iid] = val
                unsettled[iid] -= 1
                if unsettled[iid] == 0:
                    owner = archive.active_impls[iid].cid
                    cand = impl_max_fi[iid] + 1
                    if cand < a_min[owner]:
                        a_min[owner] = cand
                        heapq.heappush(heap, (cand, owner))

        # Check feasibility of mandatory classes after forward pass
        for mc in mandatory:
            if mc not in surv_cls or a_min.get(mc, INF_LEV) > mand_ub.get(mc, d_target):
                return {
                    "feasible": False,
                    "reason": f"mandatory class {mc} has a_min={a_min.get(mc, INF_LEV)} > mand_ub={mand_ub.get(mc, d_target)} (D_target={d_target})",
                    "before_cls": before_cls,
                    "before_impls": before_impls,
                    "after_cls": 0,
                    "after_impls": 0,
                    "rounds": rounds,
                    "elapsed": time.time() - t0,
                }

        # (2) Mandatory-dominator tightening (intersection of surviving feasible impl fanins)
        mand_changed = True
        while mand_changed:
            mand_changed = False
            for c in list(mandatory):
                if c not in surv_cls:
                    continue
                ub_c = mand_ub[c]
                feas_fis = []
                for iid in surv_impls[c]:
                    fi = archive.active_impls[iid].fi
                    if 1 + max(a_min.get(d, INF_LEV) for d in fi) <= ub_c:
                        feas_fis.append(fi)
                if not feas_fis:
                    return {
                        "feasible": False,
                        "reason": f"mandatory class {c} has 0 feasible impls under mand_ub={ub_c} (D_target={d_target})",
                        "before_cls": before_cls,
                        "before_impls": before_impls,
                        "after_cls": 0,
                        "after_impls": 0,
                        "rounds": rounds,
                        "elapsed": time.time() - t0,
                    }
                common = set(feas_fis[0])
                for fi in feas_fis[1:]:
                    common.intersection_update(fi)
                    if not common:
                        break
                for d in common:
                    if d <= n_pi:
                        continue
                    if d not in mandatory:
                        mandatory.add(d)
                        mand_changed = True
                    new_ub = ub_c - 1
                    if new_ub < mand_ub.get(d, d_target):
                        mand_ub[d] = new_ub
                        mand_changed = True
                        if a_min.get(d, INF_LEV) > new_ub:
                            return {
                                "feasible": False,
                                "reason": f"mandatory dominator {d} collapsed: a_min={a_min.get(d, INF_LEV)} > mand_ub={new_ub}",
                                "before_cls": before_cls,
                                "before_impls": before_impls,
                                "after_cls": 0,
                                "after_impls": 0,
                                "rounds": rounds,
                                "elapsed": time.time() - t0,
                            }

        # (3) Backward exact fixed-point relaxation from POs using max-heap (strictly decreasing -1 per hop)
        r_max = {c: -1 for c in surv_cls}
        bheap = []
        for po in po_internal:
            ub = mand_ub[po]
            r_max[po] = ub
            heapq.heappush(bheap, (-ub, po))

        while bheap:
            neg_u, p = heapq.heappop(bheap)
            u = -neg_u
            if u < r_max[p]:
                continue
            if u < a_min[p]:
                continue
            for iid in surv_impls[p]:
                fi = archive.active_impls[iid].fi
                if 1 + max(a_min.get(d, INF_LEV) for d in fi) > u:
                    continue
                for d in fi:
                    if d <= n_pi or d not in surv_cls:
                        continue
                    cand = u - 1
                    if cand > mand_ub[d]:
                        cand = mand_ub[d]
                    if cand > r_max[d]:
                        r_max[d] = cand
                        heapq.heappush(bheap, (-cand, d))

        # (4) Prune infeasible classes and infeasible implementations
        changed = False
        new_surv_cls = set()
        new_surv_impls = {}
        for c in surv_cls:
            if a_min[c] == INF_LEV or r_max[c] < a_min[c]:
                changed = True
                continue
            rc = r_max[c]
            kept = []
            for iid in surv_impls[c]:
                fi = archive.active_impls[iid].fi
                ok = True
                max_fi_a = 0
                for d in fi:
                    if d > n_pi:
                        ad = a_min.get(d, INF_LEV)
                        rd = r_max.get(d, -1)
                        if ad == INF_LEV or rd < ad or ad + 1 > rc:
                            ok = False
                            break
                        if ad > max_fi_a:
                            max_fi_a = ad
                if ok and (max_fi_a + 1 <= rc):
                    kept.append(iid)
                else:
                    changed = True
            if kept:
                new_surv_cls.add(c)
                new_surv_impls[c] = kept
            else:
                changed = True

        # Verify POs still survived
        for po in po_internal:
            if po not in new_surv_cls:
                return {
                    "feasible": False,
                    "reason": f"PO class {po} pruned as infeasible at D_target={d_target}",
                    "before_cls": before_cls,
                    "before_impls": before_impls,
                    "after_cls": 0,
                    "after_impls": 0,
                    "rounds": rounds,
                    "elapsed": time.time() - t0,
                }

        surv_cls = new_surv_cls
        surv_impls = new_surv_impls
        if not changed:
            break

    active_cls = sorted(surv_cls)
    after_cls = len(active_cls)
    after_impls = sum(len(surv_impls[c]) for c in active_cls)
    pruned_cls = before_cls - after_cls
    pruned_impls = before_impls - after_impls
    pruned_impl_pct = (100.0 * pruned_impls / before_impls) if before_impls > 0 else 0.0
    singleton_cls = sum(1 for c in active_cls if a_min[c] == r_max[c])
    avg_width = (sum(r_max[c] - a_min[c] + 1 for c in active_cls) / after_cls) if after_cls > 0 else 0.0
    max_po_amin = max((a_min[po] for po in po_internal), default=0)

    return {
        "feasible": True,
        "active_cls": active_cls,
        "surviving_cls_impls": surv_impls,
        "a_min": a_min,
        "r_max": r_max,
        "mandatory": mandatory & surv_cls,
        "before_cls": before_cls,
        "after_cls": after_cls,
        "pruned_cls": pruned_cls,
        "before_impls": before_impls,
        "after_impls": after_impls,
        "pruned_impls": pruned_impls,
        "pruned_impl_pct": pruned_impl_pct,
        "singleton_cls": singleton_cls,
        "avg_width": avg_width,
        "max_po_amin": max_po_amin,
        "rounds": rounds,
        "elapsed": time.time() - t0,
    }


# ---------------------------------------------------------------------------
# CP-SAT Solver with [a_min, r_max] Collapsed Domains & Warm-Start
# ---------------------------------------------------------------------------

def solve_collapsed_cpsat(archive, collapsed, d_target, cpsat_time=60, workers=2):
    if cp_model is None:
        raise RuntimeError("OR-Tools CP-SAT is required (`pip install ortools`).")
    if not collapsed["feasible"]:
        return None

    active_cls = collapsed["active_cls"]
    surv_impls = collapsed["surviving_cls_impls"]
    a_min = collapsed["a_min"]
    r_max = collapsed["r_max"]
    mandatory = collapsed["mandatory"]
    n_pi = archive.n_pi

    active_impls = [iid for c in active_cls for iid in surv_impls[c]]
    multi_choice = sum(1 for c in active_cls if len(surv_impls[c]) > 1)

    model = cp_model.CpModel()
    u_var = {}
    lev_var = {}
    for c in range(n_pi + 1):
        u_var[c] = model.NewConstant(1)
        lev_var[c] = model.NewConstant(0)

    non_const_u = set()
    non_const_lev = set()
    for c in active_cls:
        if c in mandatory:
            u_var[c] = model.NewConstant(1)
        else:
            u_var[c] = model.NewBoolVar(f"u_{c}")
            non_const_u.add(c)
        if a_min[c] == r_max[c]:
            lev_var[c] = model.NewConstant(a_min[c])
        else:
            lev_var[c] = model.NewIntVar(a_min[c], r_max[c], f"l_{c}")
            non_const_lev.add(c)

    x_var = {}
    forced_impls = 0
    for c in active_cls:
        c_iids = surv_impls[c]
        if c in mandatory and len(c_iids) == 1:
            x_var[c_iids[0]] = model.NewConstant(1)
            forced_impls += 1
        else:
            for iid in c_iids:
                x_var[iid] = model.NewBoolVar(f"x_{iid}")

    skipped_lev_edges = 0
    total_lev_edges = 0

    for c in active_cls:
        c_iids = surv_impls[c]
        if not (c in mandatory and len(c_iids) == 1):
            model.Add(sum(x_var[i] for i in c_iids) == u_var[c])
        for iid in c_iids:
            xi = x_var[iid]
            is_forced = (c in mandatory and len(c_iids) == 1)
            for d in archive.active_impls[iid].fi:
                if d <= n_pi:
                    continue
                if d not in mandatory:
                    if is_forced:
                        model.Add(u_var[d] == 1)
                    else:
                        model.Add(u_var[d] >= xi)
                total_lev_edges += 1
                # If a_min[c] >= r_max[d] + 1, lev[c] >= lev[d] + 1 holds unconditionally!
                if a_min[c] >= r_max[d] + 1:
                    skipped_lev_edges += 1
                elif is_forced:
                    model.Add(lev_var[c] >= lev_var[d] + 1)
                else:
                    model.Add(lev_var[c] >= lev_var[d] + 1).OnlyEnforceIf(xi)

    # Warm-start hint from current incumbent (for surviving vars)
    for c in non_const_u:
        model.AddHint(u_var[c], 1 if c in archive.incumbent_cls else 0)
    for c in non_const_lev:
        lv = archive.incumbent_lev.get(c)
        if lv is not None and a_min[c] <= lv <= r_max[c]:
            model.AddHint(lev_var[c], lv)
    for c in active_cls:
        c_iids = surv_impls[c]
        if c in mandatory and len(c_iids) == 1:
            continue
        for iid in c_iids:
            model.AddHint(x_var[iid], 1 if iid in archive.incumbent_impls else 0)

    model.Minimize(sum(x_var[iid] for iid in active_impls))

    print(
        f"  [COLLAPSE D<={d_target}] cls: {collapsed['before_cls']}->{collapsed['after_cls']} "
        f"(mand={len(mandatory)}, singleton_lev={collapsed['singleton_cls']}, avg_dom={collapsed['avg_width']:.2f} vs {d_target}) | "
        f"impls: {collapsed['before_impls']}->{collapsed['after_impls']} "
        f"(pruned {collapsed['pruned_impls']} = {collapsed['pruned_impl_pct']:.1f}%, forced={forced_impls}, multi={multi_choice}) | "
        f"lev_edges_skipped={skipped_lev_edges}/{total_lev_edges} [{collapsed['elapsed']*1000:.1f}ms, {collapsed['rounds']}r]",
        flush=True,
    )

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(cpsat_time)
    solver.parameters.num_search_workers = int(workers)
    t_cp = time.time()
    status = solver.Solve(model)
    st_name = solver.StatusName(status)
    elapsed = time.time() - t_cp
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f"  [CP-SAT D<={d_target}] Status={st_name} [{elapsed:.1f}s]", flush=True)
        return {"status": st_name, "feasible": False, "elapsed": elapsed}

    obj = int(round(solver.ObjectiveValue()))
    lb = int(round(solver.BestObjectiveBound()))
    chosen = {}
    chosen_iids = set()
    for iid in active_impls:
        if solver.Value(x_var[iid]) == 1:
            rec = archive.active_impls[iid]
            chosen[rec.cid] = (rec.fi, rec.tt, solver.Value(lev_var[rec.cid]))
            chosen_iids.add(iid)

    print(
        f"  [CP-SAT D<={d_target}] Status={st_name} | Obj={obj} LUTs (LB={lb}) [{elapsed:.1f}s]",
        flush=True,
    )
    return {
        "status": st_name,
        "feasible": True,
        "obj": obj,
        "lb": lb,
        "chosen": chosen,
        "chosen_iids": chosen_iids,
        "elapsed": elapsed,
    }


def write_chosen_blif(archive, chosen, out_path):
    pis0 = archive.pis0
    pos0 = archive.pos0
    cls_wire = {archive.CONST_CLS: "__const0__"}
    for i in range(archive.n_pi):
        cls_wire[archive.PI_CLS[i]] = pis0[i]

    reserved = set(pis0) | set(pos0)
    for cid in chosen:
        w = f"m_{cid}"
        while w in reserved:
            w = "m_" + w
        cls_wire[cid] = w
        reserved.add(w)

    po_by_cls = defaultdict(list)
    for po_nm, cid, p_po in archive.po_targets:
        po_by_cls[cid].append((po_nm, p_po))

    direct_po_cls = {}
    for cid, plist in po_by_cls.items():
        if cid in chosen:
            for po_nm, p_po in plist:
                if p_po == 0:
                    direct_po_cls[cid] = po_nm
                    cls_wire[cid] = po_nm
                    break

    with open(out_path, "w") as f:
        f.write(".model freefall_cmsa_merged\n")
        f.write(".inputs " + " ".join(pis0) + "\n")
        f.write(".outputs " + " ".join(pos0) + "\n")
        if any(archive.CONST_CLS in fi_c for fi_c, _, _ in chosen.values()):
            f.write(".names __const0__\n")
        for cid in sorted(chosen.keys(), key=lambda c: (chosen[c][2], c)):
            fi_c, adj_tt, _ = chosen[cid]
            write_names_block(f, [cls_wire[d] for d in fi_c], cls_wire[cid], adj_tt)
        for po_nm, cid, p_po in archive.po_targets:
            if direct_po_cls.get(cid) == po_nm:
                continue
            if cid == archive.CONST_CLS:
                f.write(f".names {po_nm}\n")
                if p_po == 1:
                    f.write("1\n")
            else:
                f.write(f".names {cls_wire[cid]} {po_nm}\n")
                f.write("0 1\n" if p_po == 1 else "1 1\n")
        f.write(".end\n")


# ---------------------------------------------------------------------------
# Rank 7 + Rank 3: Fat-Depth + Slim-Area Hybrid Generators & Credit Assignment
# ---------------------------------------------------------------------------

def run_drain(inp, outp, mode, timeout=120):
    subprocess.run(
        [sys.executable, os.path.join(TOOL_DIR, "freefall.py"),
         "--in", inp, "--out", outp, "--mode", mode, "--profile", "drain"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout,
    )


def run_generator_family(family, seed_p, outp, work_dir, idx, it_num, mode, rng_seed, fam_occ=0):
    """Execute one variant from the specified Fat-Depth or Slim-Area generator family."""
    t1 = os.path.join(work_dir, f"t1_i{it_num}_{idx:02d}.blif")
    t2 = os.path.join(work_dir, f"t2_i{it_num}_{idx:02d}.blif")

    g10 = os.path.join(BIN_DIR, "freefall_gnn_v10")
    m10 = os.path.join(WT_DIR, "freefall_gnn_v10_iter6.bin")
    p4h = os.path.join(WT_DIR, "freefall_policy_v10_4h.bin")
    lb_bin = os.path.join(BIN_DIR, "level_breaker_v7_c11")
    m32 = os.path.join(BIN_DIR, "move32_v3_core_brot_c11")
    m33 = os.path.join(BIN_DIR, "move33_fanout_peel_collapse_c11")

    sub = fam_occ
    try:
        # ---- FAT-DEPTH FAMILIES (aggressive shallow critical cones, even 1.5-2x area) ----
        if family == "fat_abc_if_depth":
            scripts = [
                f"read_blif {seed_p}; &get -n; &sopb; &if -K 6; &put; write_blif {outp}",
                f"read_blif {seed_p}; strash; dch; if -K 6 -C 16 -F 0; write_blif {outp}",
                f"read_blif {seed_p}; strash; if -K 6; write_blif {outp}",
                f"read_blif {seed_p}; &get -n; &if -K 6; &put; write_blif {outp}",
            ]
            subprocess.run([ABC, "-q", scripts[sub % len(scripts)]],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)

        elif family == "fat_abc_resyn2_dc2_depth":
            scripts = [
                f"read_blif {seed_p}; strash; {ABC_RESYN2}; if -K 6; write_blif {outp}",
                f"read_blif {seed_p}; strash; dc2; if -K 6; write_blif {outp}",
                f"read_blif {seed_p}; &get -n; &syn2; &sopb; &if -K 6; &put; write_blif {outp}",
                f"read_blif {seed_p}; &get -n; &dch -f; &if -K 6; &put; write_blif {outp}",
            ]
            subprocess.run([ABC, "-q", scripts[sub % len(scripts)]],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)

        elif family == "fat_level_breaker":
            if os.path.exists(lb_bin):
                budget = [400, 650, 900][sub % 3]
                rounds = [4, 6, 8][sub % 3]
                subprocess.run(
                    [lb_bin, "--in", seed_p, "--out", t1, "--budget", str(budget), "--rounds", str(rounds)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90,
                )
                if os.path.exists(t1):
                    # Alternate raw level_breaker vs depth-drained level_breaker
                    if sub % 2 == 0:
                        shutil.copy2(t1, outp)
                    else:
                        run_drain(t1, outp, "depth", timeout=90)

        elif family == "fat_gnn10_depth":
            if os.path.exists(g10) and os.path.exists(m10):
                temp = [0.45, 0.70, 0.95][sub % 3]
                fis = [6, 10, 14][sub % 3]
                pflag = ["--policy4", p4h] if os.path.exists(p4h) else []
                subprocess.run(
                    [g10, "--play", m10, seed_p, t1, "--rounds", "8",
                     "--sa-temp", f"{temp:.2f}", "--target-frac", "0.80",
                     "--fission", str(fis), "--seed", str(rng_seed)] + pflag + ["--depth"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90,
                )
                if os.path.exists(t1):
                    run_drain(t1, outp, "depth", timeout=90)

        # ---- SLIM-AREA FAMILIES (ultra-compact area-only cones for off-path fusion) ----
        elif family == "slim_abc_area":
            scripts = [
                f"read_blif {seed_p}; strash; if -K 6 -a; mfs2 -W 10 -M 10000 -e -a; lutpack; write_blif {t1}",
                f"read_blif {seed_p}; mfs2 -W 10 -M 10000 -e -a; lutpack; write_blif {t1}",
                f"read_blif {seed_p}; &get -n; &syn2; &if -K 6 -a; &put; mfs2 -W 10 -M 10000 -e -a; write_blif {t1}",
                f"read_blif {seed_p}; &get -n; &dch -f; &if -K 6 -a; &put; mfs2 -W 10 -M 10000 -e -a; write_blif {t1}",
            ]
            subprocess.run([ABC, "-q", scripts[sub % len(scripts)]],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
            if os.path.exists(t1):
                run_drain(t1, outp, "size", timeout=90)

        elif family == "slim_gnn10_fission":
            if os.path.exists(g10) and os.path.exists(m10):
                temp = [0.45, 0.65, 0.85, 1.00][sub % 4]
                fis = [8, 12, 16, 20][sub % 4]
                pflag = ["--policy4", p4h] if os.path.exists(p4h) else []
                subprocess.run(
                    [g10, "--play", m10, seed_p, t1, "--rounds", "8",
                     "--sa-temp", f"{temp:.2f}", "--target-frac", "0.80",
                     "--fission", str(fis), "--seed", str(rng_seed)] + pflag,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90,
                )
                src = t1 if os.path.exists(t1) else seed_p
                subprocess.run(
                    [g10, "--play", m10, src, t2, "--rounds", "6",
                     "--sa-temp", f"{max(0.15, temp - 0.30):.2f}", "--target-frac", "0.65",
                     "--fission", str(max(4, fis // 2)), "--seed", str(rng_seed + 17)] + pflag,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90,
                )
                if os.path.exists(t2):
                    run_drain(t2, outp, "size", timeout=90)

        elif family == "slim_move32_rotate":
            if os.path.exists(m32) and os.path.exists(m33):
                m_mode = "size" if (mode == "size" or sub % 2 == 0) else "depth"
                subprocess.run(
                    [m32, "--in", seed_p, "--out", t1, "--mode", m_mode,
                     "--rotate", "--rounds", "8", "--seed", str(rng_seed)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                )
                src = t1 if os.path.exists(t1) else seed_p
                subprocess.run(
                    [m33, "--in", src, "--out", t2, "--mode", m_mode,
                     "--neutral", "--rounds", "8", "--seed", str(rng_seed + 9)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                )
                if os.path.exists(t2):
                    run_drain(t2, outp, "size", timeout=90)

        elif family == "slim_egraph":
            wsize = [20, 26, 30][sub % 3]
            subprocess.run(
                [sys.executable, os.path.join(TOOL_DIR, "freefall.py"),
                 "--in", seed_p, "--out", outp, "--mode", "size", "--profile", "egraph",
                 "--win-size", str(wsize), "--n-windows", "45", "--workers", "1"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90,
            )
    except Exception:
        pass
    finally:
        for fp in (t1, t2):
            if os.path.exists(fp):
                os.remove(fp)

    st = abc_stats(outp)
    return (outp, family, st) if (os.path.exists(outp) and st is not None) else None


def sample_generator_batch(credit_weights, batch_size, it_num, mode, rng):
    """
    Low-variance credit-weighted sampling across the 8 Fat-Depth + Slim-Area generator families.
      - Iteration 1 (uniform init): stratified round-robin guarantees full coverage of all
        Fat-Depth & Slim-Area families when batch_size >= len(ALL_GEN_FAMILIES).
      - Iteration >= 2: systematic resampling proportional to credit weights, while preserving
        hybrid Fat-Depth + Slim-Area representation (at least 1 Fat-Depth and 1 Slim-Area
        when batch_size >= 2 in depth mode).
    """
    fams = list(ALL_GEN_FAMILIES)
    if it_num == 1:
        # Interleave Fat-Depth and Slim-Area for guaranteed hybrid balance even for small batch sizes
        interleaved = []
        for a, b in zip(FAT_DEPTH_FAMILIES, SLIM_AREA_FAMILIES):
            interleaved.append(a)
            interleaved.append(b)
        return [interleaved[i % len(interleaved)] for i in range(batch_size)]

    total_w = sum(credit_weights[g] for g in fams)
    probs = [credit_weights[g] / total_w for g in fams]

    # Systematic low-variance resampling
    u0 = rng.random() / batch_size
    chosen = []
    cdf = 0.0
    j = 0
    for i in range(batch_size):
        target = u0 + i / batch_size
        while j < len(fams) - 1 and cdf + probs[j] < target:
            cdf += probs[j]
            j += 1
        chosen.append(fams[j])

    # In depth mode, enforce hybrid Fat-Depth + Slim-Area representation
    if mode == "depth" and batch_size >= 2:
        has_fat = any(g in FAT_DEPTH_FAMILIES for g in chosen)
        has_slim = any(g in SLIM_AREA_FAMILIES for g in chosen)
        if not has_fat:
            best_fat = max(FAT_DEPTH_FAMILIES, key=lambda g: credit_weights[g])
            chosen[-1] = best_fat
        if not has_slim:
            best_slim = max(SLIM_AREA_FAMILIES, key=lambda g: credit_weights[g])
            chosen[0] = best_slim

    return chosen


def update_generator_credits(credit_weights, archive, chosen_iids, prev_incumbent_iids):
    """
    Credit assignment based on CP-SAT selection counts (with 65% weight on novel selected
    implementations not in previous incumbent, and 35% on total selected implementations).
    """
    gen_set = set(ALL_GEN_FAMILIES)
    total_sel = {g: 0.0 for g in ALL_GEN_FAMILIES}
    novel_sel = {g: 0.0 for g in ALL_GEN_FAMILIES}

    for iid in chosen_iids:
        rec = archive.active_impls.get(iid)
        if rec is None:
            continue
        gs = [s for s in rec.sources if s in gen_set]
        if not gs:
            continue
        share = 1.0 / len(gs)
        is_novel = iid not in prev_incumbent_iids
        for g in gs:
            total_sel[g] += share
            if is_novel:
                novel_sel[g] += share

    sum_total = sum(total_sel.values())
    sum_novel = sum(novel_sel.values())
    n_fams = len(ALL_GEN_FAMILIES)

    for g in ALL_GEN_FAMILIES:
        if sum_novel > 0.0:
            r_g = 0.65 * (novel_sel[g] / sum_novel) + 0.35 * (total_sel[g] / max(sum_total, 1e-9))
        elif sum_total > 0.0:
            r_g = total_sel[g] / sum_total
        else:
            r_g = 1.0 / n_fams
        target_w = 0.25 + n_fams * r_g
        credit_weights[g] = 0.55 * credit_weights[g] + 0.45 * target_w

    total_w = sum(credit_weights.values())
    probs = {g: credit_weights[g] / total_w for g in ALL_GEN_FAMILIES}
    return total_sel, novel_sel, probs


# ---------------------------------------------------------------------------
# Main Closed-Loop CMSA + Tight [a_min, r_max] Depth-Budget Fusion Loop
# ---------------------------------------------------------------------------

def is_better(cand_st, best_st, mode, d_target):
    """Compare (lut, edge, lev) strictly respecting d_target."""
    if cand_st is None:
        return False
    c_lut, c_edge, c_lev = cand_st
    b_lut, b_edge, b_lev = best_st
    if mode == "depth":
        if c_lev > d_target:
            return False
        if c_lev < b_lev:
            return True
        if c_lev > b_lev:
            return False
        return (c_lut, c_edge) < (b_lut, b_edge)
    else:
        if c_lev > d_target:
            return False
        return (c_lut, c_lev, c_edge) < (b_lut, b_lev, b_edge)


def run_cmsa_depth_fusion(args):
    t_all = time.time()
    if cp_model is None:
        raise RuntimeError("OR-Tools CP-SAT is required (`pip install ortools`).")
    if not os.path.exists(args.inp):
        raise FileNotFoundError(f"Input BLIF not found: {args.inp}")

    st0 = abc_stats(args.inp)
    if st0 is None:
        raise RuntimeError(f"Failed to read ABC stats for {args.inp}")

    orig_lut, orig_edge, orig_lev = st0
    if args.max_lev is not None:
        d_target = args.max_lev
    elif args.mode == "depth":
        d_target = orig_lev
    else:
        d_target = max(orig_lev + 20, 45)

    print(
        f"=== FREEFALL v6.2 CMSA + [a_min, r_max] DEPTH-BUDGET FUSION "
        f"(mode={args.mode}, iters={args.iters}, batch={args.batch}, max_age={args.max_age}, "
        f"try_depth_drop={args.try_depth_drop}, workers={args.workers}) ===",
        flush=True,
    )
    print(
        f"  IN : {os.path.basename(args.inp)} -> {orig_lut} LUT / {orig_lev}L ({orig_edge}e) | D_target={d_target}",
        flush=True,
    )

    wdir = f"/tmp/ff_cmsa_{os.getpid()}"
    os.makedirs(wdir, exist_ok=True)
    rng = random.Random(args.seed)

    incumbent_path = os.path.join(wdir, "incumbent.blif")
    shutil.copy2(args.inp, incumbent_path)
    best_st = st0

    try:
        # Initialize Persistent Choice Archive with Seed #0
        archive = PersistentChoiceArchive(args.inp)
        archive.ingest_batch(
            [(args.inp, "seed0")],
            work_dir=wdir,
            conflict_lim=args.conflict,
            batch_size=args.batch_size,
            workers=args.workers,
            record_as_incumbent=True,
        )

        # Ingest optional --extra peer BLIF variants
        extra_tagged = [(ep, "extra") for ep in args.extra if os.path.exists(ep) and os.path.abspath(ep) != os.path.abspath(args.inp)]
        if extra_tagged:
            print(f"  [EXTRA] Ingesting {len(extra_tagged)} peer BLIF variant(s)...", flush=True)
            archive.ingest_batch(
                extra_tagged,
                work_dir=wdir,
                conflict_lim=args.conflict,
                batch_size=args.batch_size,
                workers=args.workers,
                record_as_incumbent=False,
            )

        # Initialize uniform generator credit weights and per-family invocation counters
        credit_weights = {g: 1.0 for g in ALL_GEN_FAMILIES}
        fam_call_cnt = {g: 0 for g in ALL_GEN_FAMILIES}

        for it in range(1, args.iters + 1):
            t_it = time.time()
            iter_dir = os.path.join(wdir, f"iter_{it:02d}")
            os.makedirs(iter_dir, exist_ok=True)

            # 1. CONSTRUCT: Sample credit-weighted Fat-Depth + Slim-Area batch
            plan = sample_generator_batch(credit_weights, args.batch, it, args.mode, rng)
            fam_counts = Counter(plan)
            fat_n = sum(fam_counts[g] for g in FAT_DEPTH_FAMILIES)
            slim_n = sum(fam_counts[g] for g in SLIM_AREA_FAMILIES)
            print(
                f"\n--- [CMSA ITER {it}/{args.iters}] Incumbent={best_st[0]} LUT / {best_st[2]}L ({best_st[1]}e) | "
                f"D_target={d_target} | Batch={args.batch} (fat={fat_n}, slim={slim_n}) ---",
                flush=True,
            )
            print(f"  [SAMPLE] {dict(fam_counts)}", flush=True)

            t_gen = time.time()
            jobs = []
            for idx, fam in enumerate(plan):
                outp = os.path.join(iter_dir, f"var_{idx:02d}_{fam}.blif")
                sd = args.seed + it * 10007 + idx * 313
                occ = fam_call_cnt[fam]
                fam_call_cnt[fam] += 1
                # Launch from current best incumbent (closed-loop!)
                jobs.append((fam, incumbent_path, outp, iter_dir, idx, it, args.mode, sd, occ))

            generated = []
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(run_generator_family, *jb) for jb in jobs]
                for fu in futs:
                    res = fu.result()
                    if res is not None:
                        generated.append(res)

            gen_summary = ", ".join(f"{fam}:{st[0]}/{st[2]}L" for _, fam, st in generated)
            print(f"  [GEN] {len(generated)}/{args.batch} variants ready [{time.time()-t_gen:.1f}s] -> {gen_summary}", flush=True)

            # 2. MERGE: Incrementally &fraig-prove new variants into persistent choice archive
            tagged_batch = [(p, fam) for p, fam, _ in generated]
            archive.ingest_batch(
                tagged_batch,
                work_dir=iter_dir,
                conflict_lim=args.conflict,
                batch_size=args.batch_size,
                workers=args.workers,
                record_as_incumbent=False,
            )

            # 3. SOLVE: Tight [a_min, r_max] Domain Collapse + CP-SAT
            prev_incumbent_iids = set(archive.incumbent_impls)
            sol = None
            solved_d_target = d_target

            # Optional Rank 7 depth-drop attempt (orig_lev - 1 or current d_target - 1)
            if args.try_depth_drop and args.mode == "depth" and d_target > 1:
                drop_d = d_target - 1
                print(f"  [DEPTH-DROP] Testing feasibility of D_target={drop_d} via [a_min, r_max] collapse...", flush=True)
                col_drop = collapse_domains_bidirectional(archive, drop_d)
                if not col_drop["feasible"]:
                    print(
                        f"  [DEPTH-DROP] Provably INFEASIBLE at D<={drop_d} in {col_drop['elapsed']*1000:.1f}ms "
                        f"({col_drop['reason']})",
                        flush=True,
                    )
                else:
                    drop_time = max(10, int(args.time * 0.45))
                    sol_drop = solve_collapsed_cpsat(archive, col_drop, drop_d, cpsat_time=drop_time, workers=args.workers)
                    if sol_drop and sol_drop["feasible"]:
                        raw_drop = os.path.join(iter_dir, "raw_drop.blif")
                        write_chosen_blif(archive, sol_drop["chosen"], raw_drop)
                        st_drop = abc_stats(raw_drop)
                        if st_drop and st_drop[2] <= drop_d and cec_pass(args.inp, raw_drop):
                            print(
                                f"  [DEPTH-DROP] SUCCESS! Verified {st_drop[0]} LUT / {st_drop[2]}L ({st_drop[1]}e) "
                                f"at D<={drop_d} (cec -n PASS)!",
                                flush=True,
                            )
                            sol = sol_drop
                            solved_d_target = drop_d
                            d_target = drop_d
                        else:
                            print(f"  [DEPTH-DROP] Candidate failed verification/depth check; falling back to D<={d_target}", flush=True)

            if sol is None:
                col = collapse_domains_bidirectional(archive, d_target)
                if not col["feasible"]:
                    print(f"  [COLLAPSE] Unexpected infeasibility at D<={d_target}: {col['reason']}", flush=True)
                else:
                    sol = solve_collapsed_cpsat(archive, col, d_target, cpsat_time=args.time, workers=args.workers)
                    solved_d_target = d_target

            chosen_iids = set()
            if sol and sol["feasible"]:
                chosen_iids = sol["chosen_iids"]
                raw_p = os.path.join(iter_dir, "raw_merged.blif")
                write_chosen_blif(archive, sol["chosen"], raw_p)
                st_raw = abc_stats(raw_p)
                ok_raw = cec_pass(args.inp, raw_p)
                print(
                    f"  [RAW-MERGED] {st_raw[0]} LUT / {st_raw[2]}L ({st_raw[1]}e) | Stock ABC cec -n: {'PASS' if ok_raw else 'FAIL'}",
                    flush=True,
                )

                if ok_raw and st_raw is not None:
                    # Polish with Freefall drain
                    pol_p = os.path.join(iter_dir, "pol_merged.blif")
                    cand_p = raw_p
                    cand_st = st_raw
                    try:
                        run_drain(raw_p, pol_p, args.mode, timeout=180)
                        if os.path.exists(pol_p):
                            st_pol = abc_stats(pol_p)
                            if st_pol and is_better(st_pol, st_raw, args.mode, solved_d_target):
                                if cec_pass(args.inp, pol_p):
                                    cand_p = pol_p
                                    cand_st = st_pol
                                    print(
                                        f"  [DRAIN-POLISH] {st_raw[0]}/{st_raw[2]}L -> {st_pol[0]}/{st_pol[2]}L "
                                        f"({st_pol[1]}e) | cec -n PASS",
                                        flush=True,
                                    )
                    except Exception:
                        pass

                    if is_better(cand_st, best_st, args.mode, solved_d_target):
                        print(
                            f"  [INCUMBENT IMPROVED] {best_st[0]}/{best_st[2]}L -> {cand_st[0]}/{cand_st[2]}L "
                            f"(dLUT={cand_st[0]-best_st[0]:+d}, dLev={cand_st[2]-best_st[2]:+d})",
                            flush=True,
                        )
                        shutil.copy2(cand_p, incumbent_path)
                        best_st = cand_st
                        # Re-ingest improved polished incumbent into archive & protect its cover
                        archive.ingest_batch(
                            [(incumbent_path, "incumbent_drain")],
                            work_dir=iter_dir,
                            conflict_lim=args.conflict,
                            batch_size=args.batch_size,
                            workers=args.workers,
                            record_as_incumbent=True,
                        )

            # 4. ADAPT & PRUNE: Update Generator Credits + Age & Purge Archive
            total_sel, novel_sel, probs = update_generator_credits(
                credit_weights, archive, chosen_iids, prev_incumbent_iids
            )
            purged, age_hist = archive.age_and_prune(chosen_iids, max_age=args.max_age)

            cred_str = " | ".join(
                f"{g}:w={credit_weights[g]:.2f}(p={probs[g]*100:.1f}%,sel={total_sel[g]:.1f},nov={novel_sel[g]:.1f})"
                for g in ALL_GEN_FAMILIES
            )
            print(f"  [CREDIT] {cred_str}", flush=True)
            print(
                f"  [AGING] active={len(archive.active_impls)} | purged={purged} (max_age={args.max_age}) | "
                f"age_hist={age_hist} | iter_time={time.time()-t_it:.1f}s",
                flush=True,
            )

            shutil.rmtree(iter_dir, ignore_errors=True)

        # Write final output BLIF
        out_dir = os.path.dirname(os.path.abspath(args.out))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        shutil.copy2(incumbent_path, args.out)
        fin_st = abc_stats(args.out)

        print(
            f"\n=== CMSA COMPLETE [{time.time()-t_all:.1f}s]: "
            f"{orig_lut}/{orig_lev}L ({orig_edge}e) -> {fin_st[0]}/{fin_st[2]}L ({fin_st[1]}e) | "
            f"dLUT={fin_st[0]-orig_lut:+d}, dLev={fin_st[2]-orig_lev:+d}, dEdge={fin_st[1]-orig_edge:+d} ===",
            flush=True,
        )

        if args.verify:
            ok = cec_pass(args.inp, args.out, tmo=600)
            print(f"[VERIFY] Stock ABC cec -n: {'PASS' if ok else 'FAIL'}", flush=True)
            if not ok:
                sys.exit(2)

    finally:
        shutil.rmtree(wdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(
        description="Freefall v6.2 Closed-Loop CMSA + Tight [a_min, r_max] Depth-Budget Fusion"
    )
    ap.add_argument("--in", dest="inp", required=True, help="Input LUT-6 BLIF file")
    ap.add_argument("--out", required=True, help="Output merged LUT-6 BLIF file")
    ap.add_argument("--mode", choices=["size", "depth"], default="size", help="Optimization objective")
    ap.add_argument("--iters", type=int, default=3, help="Number of CMSA outer iterations")
    ap.add_argument("--batch", type=int, default=8, help="Variants generated per CMSA iteration")
    ap.add_argument("--max-age", type=int, default=2, help="Purge unselected archive impls with age > max-age")
    ap.add_argument("--try-depth-drop", action="store_true", help="Attempt orig_lev - 1 feasibility in depth mode")
    ap.add_argument("--extra", nargs="*", default=[], help="Optional extra equivalent BLIF variants")
    ap.add_argument("--time", type=int, default=60, help="CP-SAT time budget per iteration (seconds)")
    ap.add_argument("--workers", type=int, default=2, help="Parallel worker threads")
    ap.add_argument("--verify", action="store_true", help="Verify final output equivalence with Stock ABC cec -n")
    ap.add_argument("--max-lev", type=int, default=None, help="Optional explicit depth budget override")
    ap.add_argument("--conflict", type=int, default=500, help="Stock ABC &fraig conflict limit")
    ap.add_argument("--batch-size", type=int, default=6000, help="Candidate pairs per &fraig chunk")
    ap.add_argument("--seed", type=int, default=20261226, help="Base random seed")
    args = ap.parse_args()
    run_cmsa_depth_fusion(args)


if __name__ == "__main__":
    main()
