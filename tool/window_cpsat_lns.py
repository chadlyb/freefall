#!/usr/bin/env python3
# Built on the multi-variant &fraig + CP-SAT exact-cover netlist merging insight
# introduced by Alexandra Perebikovsky & Michiel Kosters (Kvanta, EPFL 2027 PR #155).
"""
window_cpsat_lns.py — Convex Hot-Window Hierarchical LNS / Destroy-and-Repair with CP-SAT
=========================================================================================
Scales Freefall's `&fraig + CP-SAT` exact-cover semantic merging linearly to 3k-666k LUT
circuits (including deep arithmetic circuits where global `&fraig` or global CP-SAT times out).

Pipeline:
  1. Load any LUT-6 BLIF; compute exact global topological order, arr_global[], req_global[],
     fanout counts fo[], and O(|V|) local reconvergence scores.
  2. Adaptive Large Neighborhood Search (ALNS) hot-spot seed selection across 4 complementary
     neighborhoods (crystal_fo3, reconvergence, slack_rich, critical_path) with adaptive
     weights updated across sliding overlapping passes (`--passes K`).
  3. Extract pairwise-disjoint, MFFC-closed, strictly topologically CONVEX windows W using
     backward-first convexity closure (100% cycle-free splice guarantee).
  4. Inside each convex window W (~400-800 LUTs):
     - Export W.blif + exact global boundary sidecar W.bounds (arr_global[I_W], req_global[O_W], ext_fo[O_W]).
     - Generate diverse equivalent sub-variants (Freefall GNN-10.2 + Policy-4H + Move 8 Fission
       with --bounds, Move 32 v3 --rotate, Move 33 --neutral, Anchored E-Graph, Stock ABC
       mfs2/&syn2/&dch, GNN-7, and exact local Drain).
     - Run 4,096-pattern bit-parallel simulation -> structural-hash dedup -> chunked Stock ABC
       `&fraig -C` formal equivalence proof -> sound cofactor/alias reduction -> exact
       **boundary-pinned CP-SAT** enforcing `lev[PI_i] = arr_global[PI_i]` and
       `lev[PO_j] <= req_global[PO_j]` for EVERY window PO in depth mode.
  5. Gate every winning window W' with local Stock ABC `cec -n W.blif W'.blif` + exact global
     timing propagation check + structural integrity check, splice all certified winners back
     preserving verbatim untouched covers, and run sliding overlapping passes + final verification.
"""
import argparse
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from ortools.sat.python import cp_model
except ImportError:
    cp_model = None

FREEFALL_ROOT = os.environ.get("FREEFALL_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(FREEFALL_ROOT, "bin")
WT_DIR = os.path.join(FREEFALL_ROOT, "weights")
TOOL_DIR = os.path.join(FREEFALL_ROOT, "tool")
VERIFY_DIR = os.path.join(TOOL_DIR, "verify")

if VERIFY_DIR not in sys.path:
    sys.path.insert(0, VERIFY_DIR)
import certify_hyp_fast as chf  # noqa: E402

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

# Fast drain for variant polishing; full drain for final window polish
FAST_DRAIN_STEPS = [
    ("move33_fanout_peel_collapse_c11", ["--rounds", "6"]),
    ("move25_v2b_nd_mffc_c11", ["--rounds", "8"]),
    ("move26_v2_joint_mffc_c11", ["--rounds", "8"]),
    ("move27_free_catalyst_mffc_c11", ["--rounds", "6"]),
    ("move28_joint_freecat_c11", ["--rounds", "6"]),
    ("move29_wide12_tree_mffc_c11", ["--rounds", "6"]),
    ("move31_v2_sdc_odc_c11", ["--rounds", "6", "--max-c1", "11", "--max-c2", "9"]),
    ("move32_v3_core_brot_c11", ["--rounds", "4"]),
]

FULL_DRAIN_STEPS = [
    ("move33_fanout_peel_collapse_c11", ["--rounds", "8"]),
    ("move25_v2b_nd_mffc_c11", ["--rounds", "10"]),
    ("move26_v2_joint_mffc_c11", ["--rounds", "12"]),
    ("move27_free_catalyst_mffc_c11", ["--rounds", "10"]),
    ("move28_joint_freecat_c11", ["--rounds", "10"]),
    ("move29_wide12_tree_mffc_c11", ["--rounds", "10"]),
    ("move31_v2_sdc_odc_c11", ["--rounds", "8", "--max-c1", "11", "--max-c2", "9"]),
    ("move15_border_secant_c11", ["--rounds", "6"]),
    ("move32_v3_core_brot_c11", ["--rounds", "6"]),
    ("move34_triple_index_joint_c11", ["--rounds", "4"]),
    ("move25_v4_bistar_c11", ["--rounds", "6"]),
    ("move33_fanout_peel_collapse_c11", ["--rounds", "6"]),
    ("move25_v2b_nd_mffc_c11", ["--rounds", "8"]),
]

ALNS_OPS = ("crystal_fo3", "reconvergence", "slack_rich", "critical_path")


# ---------------------------------------------------------------------------
# Basic ABC, BLIF, Graph, and Timing Helpers
# ---------------------------------------------------------------------------

def abc_stats(path, tmo=120):
    if not os.path.exists(path):
        return None
    try:
        r = subprocess.run(
            [ABC, "-q", f"read_blif {path}; &get -m; &ps"],
            capture_output=True, text=True, timeout=tmo,
        )
        m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
        return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except Exception:
        return None


def abc_cec_local(w_ref, w_opt, tmo=30):
    try:
        r = subprocess.run(
            [ABC, "-q", f"cec -n {w_ref} {w_opt}"],
            capture_output=True, text=True, timeout=tmo,
        )
        out = r.stdout + r.stderr
        if "Networks are equivalent" in out:
            return True, "PASS"
        return False, "NOT_EQUIV"
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT({tmo}s)"
    except Exception as e:
        return False, f"ERR({e})"


def parse_blif_luts(path):
    """Parse BLIF into (pis, pos, gates_dict) where gates_dict[out] = (fanins_tuple, tt_int)."""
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


def write_blif_wrapped(path, pis, pos, gates, model="win"):
    """Write BLIF with wrapped .inputs/.outputs (<=12 per line) so C11 fgets buffers never truncate."""
    with open(path, "w") as f:
        f.write(f".model {model}\n")
        f.write(".inputs")
        for i, x in enumerate(pis):
            if i > 0 and i % 12 == 0:
                f.write(" \\\n ")
            f.write(" " + x)
        f.write("\n.outputs")
        for i, y in enumerate(pos):
            if i > 0 and i % 12 == 0:
                f.write(" \\\n ")
            f.write(" " + y)
        f.write("\n")
        for g, (ins, rows) in gates.items():
            f.write(".names " + " ".join(ins) + (" " if ins else "") + g + "\n")
            for r in rows:
                f.write(r + "\n")
        f.write(".end\n")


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


def build_graph_info(pis, pos, gates):
    """Compute exact global topological order, fanouts, arr[], req[], and max_lev."""
    indeg = {u: 0 for u in gates}
    fouts = {u: [] for u in gates}
    fo_all = {}
    for u, (ins, _) in gates.items():
        for x in ins:
            fo_all[x] = fo_all.get(x, 0) + 1
            if x in gates:
                indeg[u] += 1
                fouts[x].append(u)
    q = deque([u for u, d in indeg.items() if d == 0])
    topo = []
    topo_pos = {}
    while q:
        u = q.popleft()
        topo_pos[u] = len(topo)
        topo.append(u)
        for v in fouts[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(topo) != len(gates):
        raise RuntimeError(f"Global graph has a cycle: topo={len(topo)} != gates={len(gates)}")

    arr = {x: 0 for x in pis}
    max_lev = 0
    for u in topo:
        ins, _ = gates[u]
        ma = 0
        for x in ins:
            ax = arr.get(x, 0)
            if ax > ma:
                ma = ax
        d = 1 if len(ins) >= 2 else 0
        arr[u] = ma + d
        if arr[u] > max_lev:
            max_lev = arr[u]

    req = {u: max_lev for u in gates}
    for u in reversed(topo):
        ru = max_lev
        for v in fouts[u]:
            dv = 1 if len(gates[v][0]) >= 2 else 0
            rv = req[v] - dv
            if rv < ru:
                ru = rv
        req[u] = ru
    return topo, topo_pos, fouts, fo_all, arr, req, max_lev


def check_window_timing(w_pis, w_pos, w_gates_opt, global_arr, global_req):
    """Exact global arrival-time propagation inside W_opt: verifies acyclic + arr_new[y] <= req_global[y]."""
    indeg = {u: 0 for u in w_gates_opt}
    fouts = {u: [] for u in w_gates_opt}
    for u, (ins, _) in w_gates_opt.items():
        for x in ins:
            if x in w_gates_opt:
                indeg[u] += 1
                fouts[x].append(u)
    q = deque([u for u, d in indeg.items() if d == 0])
    arr_w = {x: global_arr.get(x, 0) for x in w_pis}
    seen = 0
    while q:
        u = q.popleft()
        seen += 1
        ins, _ = w_gates_opt[u]
        ma = 0
        for x in ins:
            ax = arr_w.get(x, 0)
            if ax > ma:
                ma = ax
        arr_w[u] = ma + (1 if len(ins) >= 2 else 0)
        for v in fouts[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if seen != len(w_gates_opt):
        return False, 999999
    max_viol = 0
    for y in w_pos:
        ay = arr_w.get(y, global_arr.get(y, 0))
        ry = global_req[y]
        if ay > ry:
            max_viol = max(max_viol, ay - ry)
    return (max_viol == 0), max_viol


def validate_window_integrity(w_pis, w_pos, wg_opt):
    """Ensure wg_opt defines all w_pos, redefines no w_pis, has no dangling wires, and is acyclic."""
    pi_set = set(w_pis)
    gate_set = set(wg_opt.keys())
    if gate_set & pi_set:
        return False, "redefines_pi"
    if not all((y in gate_set or y in pi_set) for y in w_pos):
        return False, "missing_po"
    valid_wires = pi_set | gate_set
    for u, (ins, _) in wg_opt.items():
        if len(ins) > 6:
            return False, f"fanin>6({u})"
        for x in ins:
            if x not in valid_wires:
                return False, f"dangling({x})"
    if len(topo_order(wg_opt)) != len(wg_opt):
        return False, "cyclic"
    return True, "ok"


# ---------------------------------------------------------------------------
# Adaptive LNS Hot-Spot Scoring + Backward-First Convex Window Extraction
# ---------------------------------------------------------------------------

class ALNSState:
    """Tracks adaptive operator weights and per-node cooldowns across sliding passes."""

    def __init__(self, mode="size"):
        if mode == "depth":
            self.weights = {
                "crystal_fo3": 1.0,
                "reconvergence": 1.1,
                "slack_rich": 1.4,
                "critical_path": 1.2,
            }
        else:
            self.weights = {
                "crystal_fo3": 1.3,
                "reconvergence": 1.3,
                "slack_rich": 0.9,
                "critical_path": 1.0,
            }
        self.node_visits = Counter()
        self.node_last_win_pass = {}

    def record_pass_results(self, pass_idx, op_stats, rho=0.35):
        """Update ALNS operator weights from pass rewards (dLUT saved per window attempted)."""
        for op, (n_att, n_wins, dlut_saved) in op_stats.items():
            if n_att <= 0:
                continue
            avg_reward = (dlut_saved + 1.5 * n_wins) / float(n_att)
            # Smoothly scale reward into [0.35, 4.0]
            target = min(4.0, max(0.35, 0.5 + 0.35 * avg_reward))
            self.weights[op] = (1.0 - rho) * self.weights[op] + rho * target

    def record_window_nodes(self, pass_idx, W, improved):
        for u in W:
            self.node_visits[u] += 1
            if improved:
                self.node_last_win_pass[u] = pass_idx


def compute_local_features(topo, gates, fouts, fo_all, arr, req, max_lev, rng):
    """Compute O(|V|) local crystal density and 2-hop reconvergence scores (subsampled if >120k)."""
    n_gates = len(topo)
    if n_gates > 120000:
        pool = rng.sample(topo, 60000)
    else:
        pool = topo

    reconv = {}
    crys_nbr = {}
    for u in pool:
        ins, _ = gates[u]
        if len(ins) < 2:
            continue
        # 2-hop TFI reconvergence count: repeated ancestors across distinct fanin branches
        anc_counts = {}
        cn = 0
        for x in ins:
            if fo_all.get(x, 0) in (2, 3):
                cn += 1
            anc_counts[x] = anc_counts.get(x, 0) + 1
            if x in gates:
                for a in gates[x][0]:
                    anc_counts[a] = anc_counts.get(a, 0) + 1
        for v in fouts[u][:8]:
            if fo_all.get(v, 0) in (2, 3):
                cn += 1
        rc = 0
        for cnt in anc_counts.values():
            if cnt >= 2:
                rc += cnt - 1
        reconv[u] = rc
        crys_nbr[u] = cn
    return pool, reconv, crys_nbr


def extract_convex_window(seed, gates, po_set, topo_pos, arr, req, fouts, fo_all, claimed,
                          target_sz=500, op="crystal_fo3", min_win=40):
    """Grow an MFFC-closed, strictly CONVEX induced sub-DAG W around seed (backward-first closure)."""
    W = {seed}
    q = deque([(seed, 0)])
    max_dist = 10 if target_sz >= 300 else 8

    # 1. Operator-guided localized TFI + TFO BFS expansion up to target_sz
    while q and len(W) < target_sz:
        u, dist = q.popleft()
        if dist >= max_dist:
            continue
        nbrs = []
        for x in gates[u][0]:
            if x in gates:
                nbrs.append(x)
        fo_cap = 14 if op == "reconvergence" else 12
        if len(fouts[u]) <= fo_cap:
            nbrs.extend(fouts[u])

        if op == "critical_path" and len(nbrs) > 1:
            nbrs.sort(key=lambda v: (req[v] - arr[v], fo_all.get(v, 0)))
        elif op == "slack_rich" and len(nbrs) > 1:
            nbrs.sort(key=lambda v: -(req[v] - arr[v]))
        elif op == "crystal_fo3" and len(nbrs) > 1:
            nbrs.sort(key=lambda v: (0 if fo_all.get(v, 0) == 3 else (1 if fo_all.get(v, 0) == 2 else 2)))

        for v in nbrs:
            if v not in W and v not in claimed:
                W.add(v)
                q.append((v, dist + 1))
                if len(W) >= target_sz:
                    break

    # 2. MFFC closure: absorb fo==1 internal fanins whose sole consumer is in W
    added = True
    mffc_cap = int(target_sz * 1.25)
    while added and len(W) < mffc_cap:
        added = False
        for u in list(W):
            for x in gates[u][0]:
                if x in gates and x not in W and x not in claimed and x not in po_set:
                    if fo_all.get(x, 0) == 1:
                        W.add(x)
                        added = True

    # 3. Strict Convexity Closure (BACKWARD BFS first, then FORWARD strictly inside bwd!)
    #    Invariant: no outside node x lies on a directed path W -> x -> W.
    #    Guarantees replacing W -> W' is 100% cycle-free in the global DAG.
    is_convex = False
    for _ in range(8):
        if len(W) < min_win:
            return None
        min_tp = min(topo_pos[u] for u in W)
        max_tp = max(topo_pos[u] for u in W)
        min_ar = min(arr[u] for u in W)
        max_ar = max(arr[u] for u in W)

        # Backward reach from W down to (min_tp, min_ar): fanin <= 6 so bounded & fast!
        bwd = set(W)
        bq = deque(W)
        aborted = False
        max_bwd = max(30000, target_sz * 35)
        while bq:
            u = bq.popleft()
            for x in gates[u][0]:
                if x in gates and x not in bwd and topo_pos[x] >= min_tp and arr[x] >= min_ar:
                    bwd.add(x)
                    bq.append(x)
                    if len(bwd) > max_bwd:
                        aborted = True
                        break
            if aborted:
                break
        if aborted:
            return None

        # Forward reach from W STRICTLY INSIDE bwd up to (max_tp, max_ar)
        fwd = set(W)
        fq = deque(W)
        while fq:
            u = fq.popleft()
            for v in fouts[u]:
                if v in bwd and v not in fwd and topo_pos[v] <= max_tp and arr[v] <= max_ar:
                    fwd.add(v)
                    fq.append(v)

        between = fwd - W
        if not between:
            is_convex = True
            break

        if len(W) + len(between) <= int(target_sz * 1.55) and not (between & claimed):
            W |= between
        else:
            drop_q = deque(between)
            drop_vis = set(between)
            while drop_q:
                u = drop_q.popleft()
                for v in fouts[u]:
                    if v not in drop_vis and topo_pos[v] <= max_tp:
                        drop_vis.add(v)
                        drop_q.append(v)
            W -= drop_vis
            if len(W) < min_win:
                return None

    if not is_convex or len(W) < min_win:
        return None

    # Compute exact Window PIs & Window POs
    w_pis = set()
    w_pos = set()
    for u in W:
        for x in gates[u][0]:
            if x not in W:
                w_pis.add(x)
        if u in po_set or any(v not in W for v in fouts[u]):
            w_pos.add(u)
    if not w_pis or not w_pos or len(w_pis) > 700 or len(w_pos) > 700:
        return None
    return W, sorted(w_pis), sorted(w_pos)


def select_alns_windows(pis, pos, gates, po_set, topo, topo_pos, fouts, fo_all, arr, req, max_lev,
                        mode, win_size, n_windows, alns, pass_idx, seed):
    """Select pairwise-disjoint strictly convex windows across ALNS neighborhoods."""
    # Fast path for small circuits that fit cleanly inside a single window
    if len(gates) <= int(win_size * 1.15):
        W = set(gates.keys())
        used_pis = set()
        for u in W:
            for x in gates[u][0]:
                if x not in W:
                    used_pis.add(x)
        w_pis = [x for x in pis if x in used_pis] + sorted(used_pis - set(pis))
        seen_po = set()
        w_pos = []
        for y in pos:
            if y in W and y not in seen_po:
                w_pos.append(y)
                seen_po.add(y)
        if w_pis and w_pos:
            return [(0, "full_circuit", W, w_pis, w_pos)]
        return []

    rng = random.Random(seed + pass_idx * 10007)
    pool, reconv, crys_nbr = compute_local_features(topo, gates, fouts, fo_all, arr, req, max_lev, rng)

    # Score candidates per ALNS operator
    op_cands = {op: [] for op in ALNS_OPS}
    for u in pool:
        ins, _ = gates[u]
        if len(ins) < 2:
            continue
        fo = fo_all.get(u, 0)
        sl = req[u] - arr[u]
        rc = reconv.get(u, 0)
        cn = crys_nbr.get(u, 0)

        # Sliding-pass diversity: penalize recently visited nodes unless they produced a win
        vis = alns.node_visits.get(u, 0)
        won_recently = (alns.node_last_win_pass.get(u, -99) == pass_idx - 1)
        cd_pen = (0.45 * vis) - (0.6 if won_recently else 0.0)
        noise = rng.random() * 1.35

        # 1. crystal_fo3: high fo==3/2 density + unsaturated fanins
        sc_crys = (2.8 if fo == 3 else (2.0 if fo == 2 else (1.0 if fo == 1 else 0.2)))
        sc_crys += 0.45 * min(6, cn) + (0.5 if len(ins) <= 5 else 0.0)
        op_cands["crystal_fo3"].append((sc_crys - cd_pen + noise, u))

        # 2. reconvergence: shared-ancestor diamonds where &fraig + CP-SAT thrives
        sc_rec = 1.15 * min(8, rc) + (1.2 if fo in (2, 3, 4) else 0.3) + 0.25 * min(6, cn)
        op_cands["reconvergence"].append((sc_rec - cd_pen + noise, u))

        # 3. slack_rich: high timing slack cones (crucial in depth mode for aggressive melting)
        sc_sl = min(3.5, sl * 0.30) + (1.6 if fo in (2, 3) else 0.5) + 0.3 * min(6, rc)
        op_cands["slack_rich"].append((sc_sl - cd_pen + noise, u))

        # 4. critical_path: near-critical cones & deep arithmetic spine
        crit_bonus = max(0.0, 3.0 - 0.5 * sl)
        mid_depth = 1.0 - abs((arr[u] / max(1.0, float(max_lev))) - 0.5) * 1.4
        sc_crit = crit_bonus + max(0.0, mid_depth) + 0.5 * min(6, rc) + (0.8 if fo in (2, 3) else 0.2)
        op_cands["critical_path"].append((sc_crit - cd_pen + noise, u))

    for op in ALNS_OPS:
        op_cands[op].sort(reverse=True)

    # Interleave operator extraction slots proportionally to ALNS weights
    op_idx = {op: 0 for op in ALNS_OPS}
    min_win = min(60, max(20, win_size // 6))
    claimed = set()
    windows = []
    tot_attempts = 0
    max_attempts = max(80, n_windows * 10)

    # Build deterministic-yet-adaptive operator schedule for this pass
    op_list = list(ALNS_OPS)
    w_list = [alns.weights[op] for op in op_list]

    while len(windows) < n_windows and tot_attempts < max_attempts:
        # First pass round-robin over all operators to guarantee coverage, then weighted ALNS sampling
        if len(windows) < len(ALNS_OPS):
            op = op_list[len(windows)]
        else:
            op = rng.choices(op_list, weights=w_list, k=1)[0]

        cands = op_cands[op]
        picked = None
        while op_idx[op] < len(cands):
            _, u = cands[op_idx[op]]
            op_idx[op] += 1
            if u not in claimed:
                picked = u
                break
        if picked is None:
            tot_attempts += 1
            continue

        tot_attempts += 1
        res = extract_convex_window(
            picked, gates, po_set, topo_pos, arr, req, fouts, fo_all, claimed,
            target_sz=win_size, op=op, min_win=min_win,
        )
        if res is None:
            continue
        W, w_pis, w_pos = res
        claimed |= W
        windows.append((len(windows), op, W, w_pis, w_pos))

    return windows


# ---------------------------------------------------------------------------
# Local Fast/Full Exact Drain + Boundary-Pinned Multi-Variant Generator
# ---------------------------------------------------------------------------

def run_drain(inp, outp, mode, full=False, step_tmo=25):
    steps = FULL_DRAIN_STEPS if full else FAST_DRAIN_STEPS
    cur = inp
    tmps = []
    for i, (bname, extra) in enumerate(steps):
        b = os.path.join(BIN_DIR, bname)
        if not os.path.exists(b):
            continue
        nxt = f"{outp}.d{i}.blif"
        try:
            r = subprocess.run(
                [b, "--in", cur, "--out", nxt, "--mode", mode] + extra,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=step_tmo,
            )
            if r.returncode == 0 and os.path.exists(nxt):
                cur = nxt
                tmps.append(nxt)
        except Exception:
            pass
    shutil.copy2(cur, outp)
    for fp in tmps:
        if os.path.exists(fp):
            os.remove(fp)


def generate_window_variants(w_ref, w_bnd, vdir, mode="size", n_variants=16, sub_workers=1, seed=42):
    """Generate structurally diverse equivalent sub-variants inside a convex window W."""
    os.makedirs(vdir, exist_ok=True)
    g10 = os.path.join(BIN_DIR, "freefall_gnn_v10")
    g7 = os.path.join(BIN_DIR, "freefall_gnn_v7")
    m10 = os.path.join(WT_DIR, "freefall_gnn_v10_iter6.bin")
    m7 = os.path.join(WT_DIR, "freefall_gnn_v7_iter5.bin")
    p4h = os.path.join(WT_DIR, "freefall_policy_v10_4h.bin")
    m32 = os.path.join(BIN_DIR, "move32_v3_core_brot_c11")
    m33 = os.path.join(BIN_DIR, "move33_fanout_peel_collapse_c11")
    egraph_py = os.path.join(TOOL_DIR, "egraph_window_opt.py")

    dflag = ["--depth"] if mode == "depth" else []
    bflag = ["--bounds", w_bnd] if (w_bnd and os.path.exists(w_bnd)) else []
    pflag = ["--policy4", p4h] if os.path.exists(p4h) else []

    def gen_one(idx):
        outp = os.path.join(vdir, f"var_{idx:02d}.blif")
        t1 = os.path.join(vdir, f"t1_{idx:02d}.blif")
        t2 = os.path.join(vdir, f"t2_{idx:02d}.blif")
        sd = seed + 22000 + idx * 257
        try:
            # Variant 0: direct full local exact drain (fast baseline harvest)
            if idx == 0:
                run_drain(w_ref, outp, mode, full=True)
                return outp if os.path.exists(outp) else None

            arm = (idx - 1) % 10
            if arm < 4 and os.path.exists(g10) and os.path.exists(m10):
                # GNN-10.2 + Policy-4H + Move 8 Fission + --bounds (exact global boundary timing!)
                temp = [0.45, 0.70, 0.90, 1.05][arm]
                fis = [6, 10, 14, 18][arm]
                subprocess.run(
                    [g10, "--play", m10, w_ref, t1, "--rounds", "8",
                     "--sa-temp", f"{temp:.2f}", "--target-frac", "0.85",
                     "--fission", str(fis), "--seed", str(sd)] + pflag + bflag + dflag,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
                )
                src = t1 if os.path.exists(t1) else w_ref
                subprocess.run(
                    [g10, "--play", m10, src, t2, "--rounds", "6",
                     "--sa-temp", f"{max(0.15, temp - 0.35):.2f}", "--target-frac", "0.70",
                     "--fission", str(max(4, fis // 2)), "--seed", str(sd + 17)] + pflag + bflag + dflag,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
                )
                if os.path.exists(t2):
                    run_drain(t2, outp, mode, full=False)
                elif os.path.exists(t1):
                    run_drain(t1, outp, mode, full=False)

            elif arm < 6 and os.path.exists(m32) and os.path.exists(m33):
                # Move 32 v3 --rotate + Move 33 --neutral structural perturbation
                subprocess.run(
                    [m32, "--in", w_ref, "--out", t1, "--mode", mode,
                     "--rotate", "--rounds", "8", "--seed", str(sd)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
                )
                src = t1 if os.path.exists(t1) else w_ref
                subprocess.run(
                    [m33, "--in", src, "--out", t2, "--mode", mode,
                     "--neutral", "--rounds", "8"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30,
                )
                if os.path.exists(t2):
                    run_drain(t2, outp, mode, full=False)
                elif os.path.exists(t1):
                    run_drain(t1, outp, mode, full=False)

            elif arm == 6 and os.path.exists(egraph_py):
                # Anchored E-Graph algebraic rewrite (XOR/MUX/AND cut extraction)
                wsize = 18 + ((idx // 10) % 3) * 6
                subprocess.run(
                    [sys.executable, egraph_py, "--in", w_ref, "--out", outp,
                     "--mode", mode, "--win-size", str(wsize), "--n-windows", "35", "--workers", "1"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60,
                )

            elif arm < 9:
                # Stock ABC structural diversity (mfs2, &syn2, &dch; both delay & area cuts in depth mode!)
                if mode == "depth":
                    scripts = [
                        f"read_blif {w_ref}; mfs2 -W 10 -M 10000 -e; lutpack; write_blif {t1}",
                        f"read_blif {w_ref}; &get -n; &syn2; &if -K 6; &put; mfs2; write_blif {t1}",
                        f"read_blif {w_ref}; &get -n; &dch -f; &if -K 6; &put; write_blif {t1}",
                        f"read_blif {w_ref}; &get -n; &syn2; &if -K 6 -a; &put; mfs2 -e -a; write_blif {t1}",
                    ]
                else:
                    scripts = [
                        f"read_blif {w_ref}; mfs2 -W 10 -M 10000 -e -a; lutpack; write_blif {t1}",
                        f"read_blif {w_ref}; &get -n; &syn2; &if -K 6 -a; &put; mfs2; write_blif {t1}",
                        f"read_blif {w_ref}; &get -n; &dch -f; &if -K 6 -a; &put; mfs2; write_blif {t1}",
                    ]
                subprocess.run(
                    [ABC, "-q", scripts[(idx + arm) % len(scripts)]],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
                )
                if os.path.exists(t1):
                    run_drain(t1, outp, mode, full=False)

            elif os.path.exists(g7) and os.path.exists(m7):
                # GNN-7 diverse trajectory
                subprocess.run(
                    [g7, "--play", m7, w_ref, t1, "--rounds", "8",
                     "--sa-temp", "0.80", "--target-frac", "0.85", "--seed", str(sd)] + dflag,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
                )
                if os.path.exists(t1):
                    run_drain(t1, outp, mode, full=False)
            else:
                # Fallback Stock ABC &dch
                aflg = " -a" if mode == "size" else ""
                subprocess.run(
                    [ABC, "-q", f"read_blif {w_ref}; &get -n; &dch; &if -K 6{aflg}; &put; write_blif {t1}"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45,
                )
                if os.path.exists(t1):
                    run_drain(t1, outp, mode, full=False)
        except Exception:
            pass
        finally:
            for fp in (t1, t2):
                if os.path.exists(fp):
                    os.remove(fp)
        return outp if (os.path.exists(outp) and os.path.getsize(outp) > 0) else None

    pool = [w_ref]
    if sub_workers <= 1:
        for i in range(n_variants):
            vp = gen_one(i)
            if vp:
                pool.append(vp)
    else:
        with ThreadPoolExecutor(max_workers=sub_workers) as ex:
            for vp in ex.map(gen_one, range(n_variants)):
                if vp:
                    pool.append(vp)
    return pool


# ---------------------------------------------------------------------------
# Bit-Parallel Simulation, Truth-Table Cofactoring, Chunked &fraig, Boundary-Pinned CP-SAT
# ---------------------------------------------------------------------------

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


def reduce_and_canonicalize_impl(fi_c, fi_p, out_pol, tt, const_cls=0):
    """Apply polarities, substitute const_cls=0, collapse duplicate fanins, drop vacuous inputs, sort canonically."""
    k = len(fi_c)
    fm = (1 << (1 << k)) - 1
    tt &= fm
    if out_pol:
        tt = (~tt) & fm
    for j, p in enumerate(fi_p):
        if p:
            tt = flip_tt_input(tt, k, j)

    uniq = []
    seen = set()
    for c in fi_c:
        if c == const_cls:
            continue
        if c not in seen:
            seen.add(c)
            uniq.append(c)

    sorted_cls = sorted(uniq)
    cls_to_sorted = {c: pos for pos, c in enumerate(sorted_cls)}
    nk = len(sorted_cls)

    ntt = 0
    for nm in range(1 << nk):
        om = 0
        for j, c in enumerate(fi_c):
            if c != const_cls:
                if (nm >> cls_to_sorted[c]) & 1:
                    om |= (1 << j)
        if (tt >> om) & 1:
            ntt |= (1 << nm)

    # Drop vacuous inputs
    keep = []
    for j in range(nk):
        bit = 1 << j
        vac = True
        for m in range(1 << nk):
            if (m & bit) == 0:
                if ((ntt >> m) & 1) != ((ntt >> (m | bit)) & 1):
                    vac = False
                    break
        if not vac:
            keep.append(j)

    if len(keep) < nk:
        fk = len(keep)
        ftt = 0
        for nm in range(1 << fk):
            om = 0
            for nj, oj in enumerate(keep):
                if (nm >> nj) & 1:
                    om |= (1 << oj)
            if (ntt >> om) & 1:
                ftt |= (1 << nm)
        return tuple(sorted_cls[oj] for oj in keep), ftt

    return tuple(sorted_cls), ntt


def _prove_fraig_chunk(chunk_id, pis, variants, chunk_pairs, global_indices, work_dir, conflict_lim, chunk_tmo):
    miter_p = os.path.join(work_dir, f"miter_c{chunk_id}.blif")
    proved_p = os.path.join(work_dir, f"proved_c{chunk_id}.blif")

    need_nodes = set()
    for (vm_a, na), (vm_b, nb), _ in chunk_pairs:
        if vm_a >= 0:
            need_nodes.add((vm_a, na))
        if vm_b >= 0:
            need_nodes.add((vm_b, nb))

    used_by_v = [set() for _ in range(len(variants))]
    for vm, nd in need_nodes:
        used_by_v[vm].add(nd)
    for vm, (v_pis, v_pos, gates, order) in enumerate(variants):
        if not used_by_v[vm]:
            continue
        q = deque(list(used_by_v[vm]))
        while q:
            u = q.popleft()
            if u in gates:
                for fi in gates[u][0]:
                    if fi in gates and fi not in used_by_v[vm]:
                        used_by_v[vm].add(fi)
                        q.append(fi)

    with open(miter_p, "w") as f:
        f.write(".model fraig_miter\n")
        f.write(".inputs " + " ".join(pis) + "\n")
        diff_names = [f"__d_{idx}" for idx in range(len(chunk_pairs))]
        f.write(".outputs " + " ".join(diff_names) + "\n")
        for vm, (v_pis, v_pos, gates, order) in enumerate(variants):
            if not used_by_v[vm]:
                continue
            pi_map = {v_pis[i]: pis[i] for i in range(len(pis))}
            for g in order:
                if g not in used_by_v[vm]:
                    continue
                ins, tt = gates[g]
                mapped_ins = [pi_map[u] if u in pi_map else f"v{vm}_{u}" for u in ins]
                write_names_block(f, mapped_ins, f"v{vm}_{g}", tt)
        for idx, ((vm_a, na), (vm_b, nb), flip) in enumerate(chunk_pairs):
            pi_map_b = {variants[vm_b][0][i]: pis[i] for i in range(len(pis))}
            wb = pi_map_b[nb] if nb in pi_map_b else f"v{vm_b}_{nb}"
            if vm_a == -1:
                write_names_block(f, [wb], diff_names[idx], 1 if flip else 2)
                continue
            pi_map_a = {variants[vm_a][0][i]: pis[i] for i in range(len(pis))}
            wa = pi_map_a[na] if na in pi_map_a else f"v{vm_a}_{na}"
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


def prove_equivalences_fraig(pis, variants, cand_pairs, work_dir, conflict_lim=500, batch_size=4000,
                             sub_workers=1, chunk_tmo=45):
    if not cand_pairs:
        return set()
    n = len(cand_pairs)
    if n <= batch_size:
        return _prove_fraig_chunk(0, pis, variants, cand_pairs, list(range(n)), work_dir, conflict_lim, chunk_tmo)

    indexed = sorted(range(n), key=lambda i: (cand_pairs[i][1][0], cand_pairs[i][0][0]))
    chunks = []
    for off in range(0, n, batch_size):
        gidxs = indexed[off:off + batch_size]
        cpairs = [cand_pairs[i] for i in gidxs]
        chunks.append((len(chunks), cpairs, gidxs))

    proved = set()
    if sub_workers <= 1:
        for cid, cp, gi in chunks:
            proved |= _prove_fraig_chunk(cid, pis, variants, cp, gi, work_dir, conflict_lim, chunk_tmo)
    else:
        with ThreadPoolExecutor(max_workers=min(sub_workers, len(chunks))) as ex:
            futs = [
                ex.submit(_prove_fraig_chunk, cid, pis, variants, cp, gi, work_dir, conflict_lim, chunk_tmo)
                for cid, cp, gi in chunks
            ]
            for fu in futs:
                proved |= fu.result()
    return proved


def boundary_pinned_fraig_cpsat(
    variant_paths,
    out_path,
    mode="size",
    pi_arr=None,
    po_req=None,
    cpsat_time=20,
    sub_workers=1,
    conflict_lim=500,
    batch_size=4000,
    fraig_tmo=45,
    work_dir="/tmp/ff_wmerge",
):
    """
    Exact boundary-pinned `&fraig + CP-SAT` choice-graph extraction over equivalent variants.

    In depth mode, enforces exact per-PI arrival times and exact per-PO required times:
      - lev[CONST_CLS] = 0
      - lev[PI_CLS[i]] = pi_arr[i]
      - For every chosen k>=2 LUT impl of class c with fanin d: lev[c] >= lev[d] + 1
      - For every window PO j with class c > n_pi: lev[c] <= po_req[j]

    Returns dict with solve summary or None if infeasible/invalid.
    """
    if cp_model is None:
        raise RuntimeError("OR-Tools CP-SAT is required (`pip install ortools`).")
    os.makedirs(work_dir, exist_ok=True)
    t_start = time.time()

    pis0, pos0, gates0 = parse_blif_luts(variant_paths[0])
    n_pi = len(pis0)
    n_po = len(pos0)
    pis0_set = set(pis0)
    pos0_set = set(pos0)

    # Parse all variants, aligning PI/PO ordering by name when names match
    variants = []
    for p in variant_paths:
        try:
            v_pis, v_pos, gates = parse_blif_luts(p)
        except Exception:
            continue
        if len(v_pis) != n_pi or len(v_pos) != n_po:
            continue
        if set(v_pis) == pis0_set:
            v_pis = list(pis0)
        if set(v_pos) == pos0_set:
            v_pos = list(pos0)
        order = topo_order(gates)
        if len(order) != len(gates):
            continue
        variants.append((v_pis, v_pos, gates, order))

    if not variants:
        return None
    M = len(variants)

    # Compute Seed #0 exact arrival times with boundary pi_arr
    eff_pi_arr = [0] * n_pi if (mode != "depth" or pi_arr is None) else [int(x) for x in pi_arr]
    arr0 = {pis0[i]: eff_pi_arr[i] for i in range(n_pi)}
    for g in variants[0][3]:
        ins, _ = variants[0][2][g]
        ma = max((arr0.get(u, 0) for u in ins), default=0)
        arr0[g] = ma + (1 if len(ins) >= 2 else 0)
    max_arr0 = max(arr0.values(), default=0)
    seed0_luts = sum(1 for _, (ins, _) in variants[0][2].items() if len(ins) >= 2)

    if mode == "depth":
        if po_req is None:
            eff_po_req = [max_arr0] * n_po
        else:
            eff_po_req = [int(r) for r in po_req]
        # Shift domain by min(eff_pi_arr) when safe? Keep exact values (0 for const!) so CONST_CLS=0 is exact.
        lev_ub = max(max(eff_po_req, default=1), max_arr0, 1)
    else:
        eff_po_req = None
        lev_ub = max(max_arr0 + 40, min(len(variants[0][2]) + 30, 600))

    # Step 1: 4,096-pattern bit-parallel random simulation
    NWORDS = 64
    NBITS = 64 * NWORDS
    ALL = (1 << NBITS) - 1
    rng = random.Random(20261226)
    pi_sigs = [rng.getrandbits(NBITS) for _ in range(n_pi)]

    def canon_sig(val):
        return ((ALL ^ val), 1) if (val & 1) else (val, 0)

    sig_groups = defaultdict(list)
    sig_groups[0].append((-1, "__CONST0__", 0))
    for i in range(n_pi):
        cs, pol = canon_sig(pi_sigs[i])
        sig_groups[cs].append((-2, f"__PI_{i}__", pol))

    node_sig_info = {}
    for vm, (v_pis, v_pos, gates, order) in enumerate(variants):
        vals = {}
        for i, pin in enumerate(v_pis):
            vals[pin] = pi_sigs[i]
            node_sig_info[(vm, pin)] = canon_sig(pi_sigs[i])
        ok_v = True
        for g in order:
            ins, tt = gates[g]
            if any(u not in vals for u in ins):
                ok_v = False
                break
            v = eval_lut_words(tt, len(ins), [vals[u] for u in ins], NWORDS)
            vals[g] = v
            cs, pol = canon_sig(v)
            node_sig_info[(vm, g)] = (cs, pol)
            if len(ins) >= 2:
                sig_groups[cs].append((vm, g, pol))
        if not ok_v or any((vm, po) not in node_sig_info for po in v_pos):
            node_sig_info[(vm, "__INVALID__")] = True

    valid_variants = [0]
    po_sigs0 = [node_sig_info[(0, po)] for po in variants[0][1]]
    for vm in range(1, M):
        if (vm, "__INVALID__") in node_sig_info:
            continue
        if [node_sig_info[(vm, po)] for po in variants[vm][1]] == po_sigs0:
            valid_variants.append(vm)
    valid_set = set(valid_variants)

    # Step 2: Bottom-up structural hash dedup (0 SAT calls for identical cones)
    sh_table = {}
    sh_id_cnt = 1 + n_pi
    node_sh = {}
    for vm in valid_variants:
        v_pis, v_pos, gates, order = variants[vm]
        for i, pin in enumerate(v_pis):
            node_sh[(vm, pin)] = (1 + i, 0)
        for g in order:
            ins, tt = gates[g]
            k = len(ins)
            if k == 0:
                node_sh[(vm, g)] = (0, tt & 1)
            elif k == 1:
                fc, fp = node_sh[(vm, ins[0])]
                if tt == 0:
                    node_sh[(vm, g)] = (0, 0)
                elif tt == 3:
                    node_sh[(vm, g)] = (0, 1)
                elif tt == 2:
                    node_sh[(vm, g)] = (fc, fp)
                else:
                    node_sh[(vm, g)] = (fc, 1 - fp)
            else:
                fi_s = [node_sh[(vm, u)][0] for u in ins]
                fi_p = [node_sh[(vm, u)][1] for u in ins]
                new_fi, new_tt = reduce_and_canonicalize_impl(fi_s, fi_p, 0, tt, const_cls=0)
                nk = len(new_fi)
                if nk == 0:
                    node_sh[(vm, g)] = (0, new_tt & 1)
                elif nk == 1:
                    node_sh[(vm, g)] = (new_fi[0], 1 if new_tt == 1 else 0)
                else:
                    if new_tt & 1:
                        new_tt = (~new_tt) & ((1 << (1 << nk)) - 1)
                        out_p = 1
                    else:
                        out_p = 0
                    key = (new_fi, new_tt)
                    if key not in sh_table:
                        sh_table[key] = sh_id_cnt
                        sh_id_cnt += 1
                    node_sh[(vm, g)] = (sh_table[key], out_p)

    # Step 3: Queue ONE pair per distinct structural-hash sh_id per sig_group for formal &fraig proof
    cand_pairs = []
    pair_meta = []
    group_rep = {}
    sh_to_nodes = defaultdict(list)

    for cs, members in sig_groups.items():
        mems = [m for m in members if m[0] < 0 or m[0] in valid_set]
        if not mems:
            continue
        mems.sort(key=lambda x: (x[0], x[1]))
        rep_vm, rep_nd, rep_pol = mems[0]
        if rep_vm == -1:
            rep_sh = -1
        elif rep_vm == -2:
            rep_sh = 1 + int(rep_nd[5:-2])
        else:
            rep_sh = node_sh[(rep_vm, rep_nd)][0]
        group_rep[cs] = (rep_vm, rep_nd, rep_pol, rep_sh)
        seen_sh = {rep_sh}
        for vm, nd, pol in mems[1:]:
            if vm < 0:
                continue
            sid = node_sh[(vm, nd)][0]
            sh_to_nodes[(cs, sid)].append((vm, nd, pol))
            if sid in seen_sh:
                continue
            seen_sh.add(sid)
            if rep_vm == -2:
                pi_idx = int(rep_nd[5:-2])
                cand_pairs.append(((0, variants[0][0][pi_idx]), (vm, nd), int(pol != rep_pol)))
                pair_meta.append((cs, sid, vm, nd, pol))
            elif rep_vm == -1:
                cand_pairs.append(((-1, "__CONST0__"), (vm, nd), int(pol != 0)))
                pair_meta.append((cs, sid, vm, nd, pol))
            else:
                cand_pairs.append(((rep_vm, rep_nd), (vm, nd), int(pol != rep_pol)))
                pair_meta.append((cs, sid, vm, nd, pol))

    t_fr = time.time()
    proved_idx = prove_equivalences_fraig(
        pis0, variants, cand_pairs, work_dir,
        conflict_lim=conflict_lim, batch_size=batch_size,
        sub_workers=sub_workers, chunk_tmo=fraig_tmo,
    )
    dt_fraig = time.time() - t_fr

    # Step 4: Assign proved semantic equivalence classes
    CONST_CLS = 0
    PI_CLS = {i: 1 + i for i in range(n_pi)}
    next_cls = 1 + n_pi

    node_cls = {}
    for vm in valid_variants:
        for i, pin in enumerate(variants[vm][0]):
            node_cls[(vm, pin)] = (PI_CLS[i], 0)

    rep_cls_id = {}
    for cs, (rep_vm, rep_nd, rep_pol, rep_sh) in group_rep.items():
        if rep_vm == -1:
            cid = CONST_CLS
            rep_cls_id[cs] = (CONST_CLS, 0)
        elif rep_vm == -2:
            pi_idx = int(rep_nd[5:-2])
            cid = PI_CLS[pi_idx]
            rep_cls_id[cs] = (cid, rep_pol)
        else:
            cid = next_cls
            next_cls += 1
            rep_cls_id[cs] = (cid, rep_pol)
            node_cls[(rep_vm, rep_nd)] = (cid, 0)
        for vm, nd, pol in sh_to_nodes.get((cs, rep_sh), []):
            node_cls[(vm, nd)] = (cid, int(pol != rep_pol))

    for idx in proved_idx:
        cs, sid, vm0, nd0, pol0 = pair_meta[idx]
        cid, rep_pol = rep_cls_id[cs]
        for vm, nd, pol in sh_to_nodes.get((cs, sid), []):
            node_cls[(vm, nd)] = (cid, int(pol != rep_pol))

    sh_fallback_cls = {}
    for (cs, sid), nlist in sh_to_nodes.items():
        for vm, nd, pol in nlist:
            if (vm, nd) in node_cls:
                continue
            if sid not in sh_fallback_cls:
                sh_fallback_cls[sid] = (next_cls, pol)
                next_cls += 1
            cid, fpol = sh_fallback_cls[sid]
            node_cls[(vm, nd)] = (cid, int(pol != fpol))

    for vm in valid_variants:
        v_pis, v_pos, gates, order = variants[vm]
        for g in order:
            if (vm, g) in node_cls:
                continue
            ins, tt = gates[g]
            if len(ins) == 0:
                node_cls[(vm, g)] = (CONST_CLS, tt & 1)
            elif len(ins) == 1:
                fc, fp = node_cls[(vm, ins[0])]
                if tt == 0:
                    node_cls[(vm, g)] = (CONST_CLS, 0)
                elif tt == 3:
                    node_cls[(vm, g)] = (CONST_CLS, 1)
                elif tt == 2:
                    node_cls[(vm, g)] = (fc, fp)
                else:
                    node_cls[(vm, g)] = (fc, 1 - fp)
            else:
                cid = next_cls
                next_cls += 1
                node_cls[(vm, g)] = (cid, 0)

    # Step 4b: Sound algebraic propagation of 0/1-input collapses after proved fanin merges (Union-Find)
    uf_parent = list(range(next_cls))
    uf_pol = [0] * next_cls

    def uf_find(c):
        p = 0
        cur = c
        path = []
        while uf_parent[cur] != cur:
            path.append(cur)
            p ^= uf_pol[cur]
            cur = uf_parent[cur]
        root = cur
        acc = p
        for nd in path:
            nxt_p = uf_pol[nd]
            uf_parent[nd] = root
            uf_pol[nd] = acc
            acc ^= nxt_p
        return root, p

    def uf_union(c1, c2, rel_pol):
        r1, p1 = uf_find(c1)
        r2, p2 = uf_find(c2)
        if r1 == r2:
            return False
        # Smaller class ID (CONST_CLS=0, PI_CLS=1..n_pi) is always the root!
        if r1 > r2:
            r1, r2 = r2, r1
            p1, p2 = p2, p1
        uf_parent[r2] = r1
        uf_pol[r2] = p1 ^ p2 ^ rel_pol
        return True

    for _ in range(4):
        merged_any = False
        for vm in valid_variants:
            v_pis, v_pos, gates, order = variants[vm]
            for g in order:
                ins, tt = gates[g]
                if len(ins) < 2:
                    continue
                cid0, op0 = node_cls[(vm, g)]
                cid, cp = uf_find(cid0)
                out_p = op0 ^ cp
                if cid <= n_pi:
                    continue
                fi_c, fi_p = [], []
                for u in ins:
                    uc0, up0 = node_cls[(vm, u)]
                    uc, ucp = uf_find(uc0)
                    fi_c.append(uc)
                    fi_p.append(up0 ^ ucp)
                new_fi, new_tt = reduce_and_canonicalize_impl(fi_c, fi_p, out_p, tt, const_cls=CONST_CLS)
                if len(new_fi) == 0:
                    if uf_union(cid, CONST_CLS, new_tt & 1):
                        merged_any = True
                elif len(new_fi) == 1 and new_fi[0] != cid:
                    if new_tt in (1, 2):
                        if uf_union(cid, new_fi[0], 1 if new_tt == 1 else 0):
                            merged_any = True
        if not merged_any:
            break

    # Resolve node_cls through Union-Find
    for k_nd, (c0, p0) in list(node_cls.items()):
        rc, rp = uf_find(c0)
        node_cls[k_nd] = (rc, p0 ^ rp)

    # Step 5: Build canonical choice graph implementations
    po_targets = [(pos0[j], *node_cls[(0, po0)]) for j, po0 in enumerate(variants[0][1])]

    impls = []
    impl_dedup = {}
    cls_impls = defaultdict(list)

    for vm in valid_variants:
        v_pis, v_pos, gates, order = variants[vm]
        for g in order:
            ins, tt = gates[g]
            if len(ins) < 2:
                continue
            cid, out_pol = node_cls[(vm, g)]
            if cid <= n_pi:
                continue
            fi_c = [node_cls[(vm, u)][0] for u in ins]
            fi_p = [node_cls[(vm, u)][1] for u in ins]
            new_fi, new_tt = reduce_and_canonicalize_impl(fi_c, fi_p, out_pol, tt, const_cls=CONST_CLS)
            if len(new_fi) < 2 or cid in new_fi:
                continue
            key = (cid, new_fi, new_tt)
            if key not in impl_dedup:
                iid = len(impls)
                impl_dedup[key] = iid
                impls.append((cid, new_fi, new_tt, vm == 0))
                cls_impls[cid].append(iid)
            elif vm == 0:
                iid = impl_dedup[key]
                c_, f_, t_, _ = impls[iid]
                impls[iid] = (c_, f_, t_, True)

    reach = set(c for _, c, _ in po_targets)
    q = deque(list(reach))
    while q:
        c = q.popleft()
        for iid in cls_impls.get(c, []):
            for d in impls[iid][1]:
                if d not in reach:
                    reach.add(d)
                    q.append(d)

    active_cls = sorted([c for c in reach if c > n_pi])
    if any(not cls_impls.get(c) for c in active_cls):
        return None
    active_impls = [iid for c in active_cls for iid in cls_impls[c]]
    multi_choice = sum(1 for c in active_cls if len(cls_impls[c]) > 1)

    # Step 6: Build exact Boundary-Pinned CP-SAT Model
    model = cp_model.CpModel()
    u_var = {}
    lev_var = {}
    for c in reach:
        if c == CONST_CLS:
            u_var[c] = model.NewConstant(1)
            lev_var[c] = model.NewConstant(0)
        elif c <= n_pi:
            u_var[c] = model.NewConstant(1)
            lev_var[c] = model.NewConstant(eff_pi_arr[c - 1])
        else:
            u_var[c] = model.NewBoolVar(f"u_{c}")
            lev_var[c] = model.NewIntVar(1, lev_ub, f"l_{c}")

    x_var = {iid: model.NewBoolVar(f"x_{iid}") for iid in active_impls}

    # Window PO coverage + exact per-PO required time constraint in depth mode!
    for j, (_, c, _) in enumerate(po_targets):
        if c > n_pi:
            model.Add(u_var[c] == 1)
            if mode == "depth":
                model.Add(lev_var[c] <= eff_po_req[j])
        elif mode == "depth":
            # Constant (0) or PI (eff_pi_arr[c-1]) directly feeding PO j
            arr_c = 0 if c == CONST_CLS else eff_pi_arr[c - 1]
            if arr_c > eff_po_req[j]:
                return None

    # Exact choice selection + acyclicity & exact arrival-time propagation (INCLUDING PI fanins!)
    for c in active_cls:
        c_iids = cls_impls[c]
        model.Add(sum(x_var[i] for i in c_iids) == u_var[c])
        for iid in c_iids:
            xi = x_var[iid]
            max_fixed_fi = -1
            for d in impls[iid][1]:
                if d > n_pi:
                    model.Add(u_var[d] >= xi)
                    model.Add(lev_var[c] >= lev_var[d] + 1).OnlyEnforceIf(xi)
                else:
                    da = 0 if d == CONST_CLS else eff_pi_arr[d - 1]
                    if da > max_fixed_fi:
                        max_fixed_fi = da
            if max_fixed_fi >= 0:
                model.Add(lev_var[c] >= max_fixed_fi + 1).OnlyEnforceIf(xi)

    # Step 7: Feasible Warm-Start Hint from Seed #0 (pick earliest arr0 gate per class)
    v0_pis, v0_pos, gates0_d, order0 = variants[0]
    s0_q = deque(list(v0_pos))
    s0_vis = set(v0_pos)
    while s0_q:
        g = s0_q.popleft()
        if g in gates0_d:
            for fi in gates0_d[g][0]:
                if fi not in s0_vis:
                    s0_vis.add(fi)
                    s0_q.append(fi)

    # Pick earliest (arr0, topo_idx) gate per equivalence class for acyclic, timing-safe hint
    topo0_idx = {g: i for i, g in enumerate(order0)}
    best_s0_gate_for_cls = {}
    for g in order0:
        if g not in s0_vis:
            continue
        ins, tt = gates0_d[g]
        if len(ins) < 2:
            continue
        cid, out_pol = node_cls[(0, g)]
        if cid <= n_pi or cid not in reach:
            continue
        fi_c = [node_cls[(0, u)][0] for u in ins]
        fi_p = [node_cls[(0, u)][1] for u in ins]
        new_fi, new_tt = reduce_and_canonicalize_impl(fi_c, fi_p, out_pol, tt, const_cls=CONST_CLS)
        if len(new_fi) < 2 or cid in new_fi:
            continue
        key = (cid, new_fi, new_tt)
        if key not in impl_dedup:
            continue
        rank = (arr0[g], topo0_idx[g])
        if cid not in best_s0_gate_for_cls or rank < best_s0_gate_for_cls[cid][0]:
            best_s0_gate_for_cls[cid] = (rank, impl_dedup[key], arr0[g])

    # Mark only classes reachable under Seed #0's chosen hints
    seed0_used_cls = set()
    seed0_chosen_impls = set()
    seed0_lev_hint = {}
    hq = deque([c for _, c, _ in po_targets if c > n_pi])
    while hq:
        c = hq.popleft()
        if c in seed0_used_cls or c not in best_s0_gate_for_cls:
            continue
        seed0_used_cls.add(c)
        _, iid, lval = best_s0_gate_for_cls[c]
        seed0_chosen_impls.add(iid)
        seed0_lev_hint[c] = min(lev_ub, max(1, lval))
        for d in impls[iid][1]:
            if d > n_pi and d not in seed0_used_cls:
                hq.append(d)

    for c in active_cls:
        model.AddHint(u_var[c], 1 if c in seed0_used_cls else 0)
        if c in seed0_lev_hint:
            model.AddHint(lev_var[c], seed0_lev_hint[c])
    for iid in active_impls:
        model.AddHint(x_var[iid], 1 if iid in seed0_chosen_impls else 0)

    model.Minimize(sum(x_var[iid] for iid in active_impls))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(cpsat_time)
    solver.parameters.num_search_workers = int(max(1, sub_workers))
    t_cp = time.time()
    status = solver.Solve(model)
    dt_cp = time.time() - t_cp
    st_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {
            "ok": False,
            "status": st_name,
            "n_valid_vars": len(valid_variants),
            "proved": len(proved_idx),
            "cands": len(cand_pairs),
            "active_cls": len(active_cls),
            "multi_choice": multi_choice,
            "dt_fraig": dt_fraig,
            "dt_cp": dt_cp,
            "dt_total": time.time() - t_start,
        }

    obj = int(round(solver.ObjectiveValue()))
    lb = int(round(solver.BestObjectiveBound()))

    # Step 8: Reconstruct merged BLIF
    chosen = {}
    for iid in active_impls:
        if solver.Value(x_var[iid]) == 1:
            cid, fi_c, adj_tt, _ = impls[iid]
            chosen[cid] = (fi_c, adj_tt, solver.Value(lev_var[cid]))

    cls_wire = {CONST_CLS: "__const0__"}
    for i in range(n_pi):
        cls_wire[PI_CLS[i]] = pis0[i]
    reserved = set(pis0) | set(pos0)
    for cid in chosen:
        w = f"m_{cid}"
        while w in reserved:
            w = "m_" + w
        cls_wire[cid] = w
        reserved.add(w)

    po_by_cls = defaultdict(list)
    for po_nm, cid, p_po in po_targets:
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
        f.write(".model w_cpsat\n")
        f.write(".inputs")
        for i, x in enumerate(pis0):
            if i > 0 and i % 12 == 0:
                f.write(" \\\n ")
            f.write(" " + x)
        f.write("\n.outputs")
        for i, y in enumerate(pos0):
            if i > 0 and i % 12 == 0:
                f.write(" \\\n ")
            f.write(" " + y)
        f.write("\n")
        if any(CONST_CLS in fi_c for fi_c, _, _ in chosen.values()):
            f.write(".names __const0__\n")
        for cid in sorted(chosen.keys(), key=lambda c: (chosen[c][2], c)):
            fi_c, adj_tt, _ = chosen[cid]
            write_names_block(f, [cls_wire[d] for d in fi_c], cls_wire[cid], adj_tt)
        for po_nm, cid, p_po in po_targets:
            if direct_po_cls.get(cid) == po_nm:
                continue
            if cid == CONST_CLS:
                f.write(f".names {po_nm}\n")
                if p_po == 1:
                    f.write("1\n")
            else:
                f.write(f".names {cls_wire[cid]} {po_nm}\n")
                f.write("0 1\n" if p_po == 1 else "1 1\n")
        f.write(".end\n")

    return {
        "ok": True,
        "status": st_name,
        "obj": obj,
        "lb": lb,
        "seed0_luts": seed0_luts,
        "n_valid_vars": len(valid_variants),
        "proved": len(proved_idx),
        "cands": len(cand_pairs),
        "active_cls": len(active_cls),
        "multi_choice": multi_choice,
        "dt_fraig": dt_fraig,
        "dt_cp": dt_cp,
        "dt_total": time.time() - t_start,
    }


# ---------------------------------------------------------------------------
# End-to-End Convex Window Optimization & Global Splicing
# ---------------------------------------------------------------------------

def optimize_window_lns(
    pass_idx,
    wid,
    op_name,
    W,
    w_pis,
    w_pos,
    gates,
    global_arr,
    global_req,
    global_fouts,
    global_names,
    mode,
    work_dir,
    n_variants,
    cpsat_time,
    sub_workers,
    conflict_lim,
    batch_size,
    fraig_tmo,
    cec_tmo,
    seed,
):
    """Run boundary-pinned variant generation + &fraig + CP-SAT + local cec -n inside one convex window W."""
    t0 = time.time()
    wdir = os.path.join(work_dir, f"p{pass_idx}_w{wid}")
    os.makedirs(wdir, exist_ok=True)
    w_ref = os.path.join(wdir, "w_ref.blif")
    w_bnd = os.path.join(wdir, "w.bounds")
    w_raw = os.path.join(wdir, "w_cpsat.blif")
    w_pol = os.path.join(wdir, "w_pol.blif")

    w_gates_init = {u: gates[u] for u in W}
    write_blif_wrapped(w_ref, w_pis, w_pos, w_gates_init)
    with open(w_bnd, "w") as fb:
        for x in w_pis:
            fb.write(f"PI {x} {global_arr.get(x, 0)}\n")
        for y in w_pos:
            ext_fo = sum(1 for v in global_fouts.get(y, []) if v not in W)
            fb.write(f"PO {y} {global_req.get(y, 0)} {max(1, ext_fo)}\n")

    st0 = abc_stats(w_ref)
    if st0 is None:
        shutil.rmtree(wdir, ignore_errors=True)
        return wid, op_name, 0, None

    pi_arr = [global_arr.get(x, 0) for x in w_pis]
    po_req = [global_req[y] for y in w_pos]

    # 1. Generate structurally diverse local variants inside W
    t_gen = time.time()
    vdir = os.path.join(wdir, "vars")
    pool = generate_window_variants(
        w_ref, w_bnd, vdir, mode=mode, n_variants=n_variants,
        sub_workers=sub_workers, seed=seed + pass_idx * 997 + wid * 53,
    )
    dt_gen = time.time() - t_gen

    # 2. Boundary-pinned &fraig + CP-SAT exact-cover extraction
    res = boundary_pinned_fraig_cpsat(
        pool,
        w_raw,
        mode=mode,
        pi_arr=pi_arr,
        po_req=po_req,
        cpsat_time=cpsat_time,
        sub_workers=sub_workers,
        conflict_lim=conflict_lim,
        batch_size=batch_size,
        fraig_tmo=fraig_tmo,
        work_dir=os.path.join(wdir, "fraig"),
    )

    # Evaluate candidates: CP-SAT raw, CP-SAT + local drain polish, and best individual timing-valid variant
    cand_paths = []
    if res and res.get("ok") and os.path.exists(w_raw):
        cand_paths.append(("cpsat", w_raw))
        run_drain(w_raw, w_pol, mode, full=True)
        if os.path.exists(w_pol):
            cand_paths.append(("cpsat+drain", w_pol))

    # Also check best individual variant from pool in case CP-SAT timed out before finding a single-variant win
    best_var_p = None
    best_var_st = st0
    for vp in pool[1:]:
        vst = abc_stats(vp)
        if vst is None:
            continue
        if vst[0] < best_var_st[0] or (vst[0] == best_var_st[0] and vst[1] < best_var_st[1]):
            if mode == "depth":
                _, _, vgates = chf.parse_blif(vp)
                tok, _ = check_window_timing(w_pis, w_pos, vgates, global_arr, global_req)
                if not tok:
                    continue
            best_var_st = vst
            best_var_p = vp
    if best_var_p is not None:
        cand_paths.append(("best_var", best_var_p))

    best_cand = None
    best_st = st0
    best_src = None
    best_gates = None

    for src_tag, cp in cand_paths:
        st_c = abc_stats(cp)
        if st_c is None:
            continue
        # Prefer strictly fewer LUTs, breaking ties by fewer edges (final splice still requires dLUT < 0)
        if st_c[0] > best_st[0] or (st_c[0] == best_st[0] and st_c[1] >= best_st[1]):
            continue
        _, _, wg_c = chf.parse_blif(cp)
        ok_int, why_int = validate_window_integrity(w_pis, w_pos, wg_c)
        if not ok_int:
            continue
        if mode == "depth":
            t_ok, viol = check_window_timing(w_pis, w_pos, wg_c, global_arr, global_req)
            if not t_ok:
                continue
        ok_cec, why_cec = abc_cec_local(w_ref, cp, tmo=cec_tmo)
        if not ok_cec:
            print(f"  [P{pass_idx} W{wid:02d} {op_name}] {src_tag} dLUT={st_c[0]-st0[0]:+d} REJECTED by local cec -n ({why_cec})", flush=True)
            continue
        best_st = st_c
        best_cand = cp
        best_src = src_tag
        best_gates = wg_c

    dt = time.time() - t0
    if best_cand is None or best_st[0] >= st0[0]:
        cp_info = (
            f"CP={res['status']}({res.get('obj', '?')}/LB={res.get('lb', '?')}, "
            f"fraig={res['proved']}/{res['cands']} in {res['dt_fraig']:.1f}s, cp={res['dt_cp']:.1f}s)"
            if res else "CP=SKIP"
        )
        print(
            f"  [P{pass_idx} W{wid:02d} {op_name:<13s}] |W|={len(W):4d} ({st0[0]} LUT) | "
            f"vars={len(pool)-1} ({dt_gen:.1f}s) | {cp_info} | dLUT=0 | {dt:.1f}s",
            flush=True,
        )
        shutil.rmtree(wdir, ignore_errors=True)
        return wid, op_name, 0, None

    # Safe collision-free wire renaming for global splice
    w_pi_set = set(w_pis)
    w_po_set = set(w_pos)
    tag = f"wc{os.getpid() % 10000}_p{pass_idx}_w{wid}"
    ren = {}
    used_local = set(global_names)
    for u in best_gates:
        if u not in w_po_set and u not in w_pi_set and u not in W:
            cand_nm = f"{tag}_{u}"
            while cand_nm in used_local:
                cand_nm = cand_nm + "_x"
            ren[u] = cand_nm
            used_local.add(cand_nm)

    renamed_gates = {}
    for u, (ins, rows) in best_gates.items():
        nu = ren.get(u, u)
        nins = [ren.get(x, x) for x in ins]
        renamed_gates[nu] = (nins, rows)

    dlut = best_st[0] - st0[0]
    dedge = best_st[1] - st0[1]
    cp_info = (
        f"CP={res['status']}(fraig={res['proved']}/{res['cands']} {res['dt_fraig']:.1f}s, cp={res['dt_cp']:.1f}s)"
        if res else "CP=SKIP"
    )
    print(
        f"  [P{pass_idx} W{wid:02d} {op_name:<13s}] CERTIFIED CEC PASS ({best_src}): "
        f"{st0[0]} -> {best_st[0]} (dLUT={dlut:+d}, dEdge={dedge:+d}) | |W|={len(W)} | "
        f"vars={len(pool)-1} ({dt_gen:.1f}s) | {cp_info} | {dt:.1f}s",
        flush=True,
    )
    shutil.rmtree(wdir, ignore_errors=True)
    return wid, op_name, dlut, (W, renamed_gates)


def splice_windows(base_blif, pis, pos, gates, splices, out_blif, work_dir):
    """Splice certified disjoint convex windows back into global BLIF, preserving verbatim untouched covers."""
    new_gates = dict(gates)
    for W, ren_g in splices:
        for u in W:
            if u in new_gates:
                del new_gates[u]
        new_gates.update(ren_g)

    raw_out = os.path.join(work_dir, "global_spliced_raw.blif")
    chf.write_blif(raw_out, pis, pos, new_gates)

    patch_py = os.path.join(VERIFY_DIR, "patch_preserve_blif.py")
    if os.path.exists(patch_py):
        subprocess.run(
            [sys.executable, patch_py, base_blif, raw_out, out_blif],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    if not os.path.exists(out_blif) or os.path.getsize(out_blif) == 0:
        shutil.copy2(raw_out, out_blif)
    if os.path.exists(raw_out):
        os.remove(raw_out)


def verify_global(ref_blif, cand_blif, st_out, work_dir, tmo=600):
    """Verify final global equivalence: Stock ABC `cec -n` for <=15k LUTs; GIA &cec / certify_hyp_fast for >15k."""
    if st_out[0] <= 15000:
        t0 = time.time()
        ok, why = abc_cec_local(ref_blif, cand_blif, tmo=tmo)
        print(f"[VERIFY] Global Stock ABC cec -n: {why} [{time.time()-t0:.1f}s]", flush=True)
        return ok

    # For >15k LUTs: try GIA &cec first (fast when patch_preserve_blif preserved verbatim covers!)
    t0 = time.time()
    aig1 = os.path.join(work_dir, "verify_ref.aig")
    aig2 = os.path.join(work_dir, "verify_cand.aig")
    try:
        chf.build_aig(ref_blif, aig1)
        chf.build_aig(cand_blif, aig2)
        status, dt = chf.run_gia_cec(aig1, aig2, tmo=min(tmo, 240))
        if status == "PASS":
            print(f"[VERIFY] Global Stock ABC GIA &cec: PASS [{dt:.1f}s]", flush=True)
            return True
    except Exception:
        pass
    finally:
        for fp in (aig1, aig2):
            if os.path.exists(fp):
                os.remove(fp)

    # Fallback: certify_hyp_fast connected-component verification
    cert_out = os.path.join(work_dir, "verify_cert.blif")
    cert_py = os.path.join(VERIFY_DIR, "certify_hyp_fast.py")
    r = subprocess.run(
        [sys.executable, cert_py, ref_blif, cand_blif, cert_out, "10", "90"],
        capture_output=True, text=True, timeout=tmo,
    )
    ok = (r.returncode == 0 and os.path.exists(cert_out) and abc_stats(cert_out) == st_out)
    print(f"[VERIFY] certify_hyp_fast.py (>15k LUTs): {'PASS' if ok else 'PARTIAL/FAIL'} [{time.time()-t0:.1f}s]", flush=True)
    if os.path.exists(cert_out):
        os.remove(cert_out)
    return ok


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Convex Hot-Window Hierarchical LNS / Destroy-and-Repair with Boundary-Pinned &fraig + CP-SAT"
    )
    ap.add_argument("--in", dest="inp", required=True, help="Input LUT-6 BLIF file")
    ap.add_argument("--out", dest="outp", required=True, help="Output LUT-6 BLIF file")
    ap.add_argument("--mode", choices=["size", "depth"], default="size", help="Optimization objective")
    ap.add_argument("--win-size", type=int, default=500, help="Target convex window size in LUTs (e.g. 400-1000)")
    ap.add_argument("--n-windows", type=int, default=8, help="Max disjoint convex windows per pass")
    ap.add_argument("--passes", type=int, default=1, help="Number of sliding overlapping ALNS passes")
    ap.add_argument("--n-variants", type=int, default=16, help="Diverse local variants generated per window")
    ap.add_argument("--time", type=int, default=20, help="CP-SAT time budget in seconds per window")
    ap.add_argument("--workers", type=int, default=2, help="Total CPU worker budget")
    ap.add_argument("--seed", type=int, default=42, help="Base random seed")
    ap.add_argument("--conflict", type=int, default=500, help="Stock ABC &fraig -C conflict limit")
    ap.add_argument("--batch-size", type=int, default=4000, help="Candidate pairs per &fraig batch")
    ap.add_argument("--fraig-timeout", type=int, default=45, help="Per-chunk &fraig timeout in seconds")
    ap.add_argument("--cec-timeout", type=int, default=30, help="Per-window local cec -n timeout in seconds")
    ap.add_argument("--verify", action="store_true", help="Verify final global equivalence (cec -n <=15k, else GIA/fast-cc)")
    args = ap.parse_args()

    if cp_model is None:
        print("ERROR: OR-Tools CP-SAT is not installed in this Python interpreter.", file=sys.stderr)
        sys.exit(1)

    t_global = time.time()
    work_dir = f"/tmp/ff_win_cpsat_lns_{os.getpid()}"
    os.makedirs(work_dir, exist_ok=True)

    try:
        st_init = abc_stats(args.inp)
        if st_init is None:
            print(f"ERROR: Could not read input BLIF stats via ABC: {args.inp}", file=sys.stderr)
            sys.exit(1)

        print(
            f"=== WINDOW CP-SAT LNS: {os.path.basename(args.inp)} "
            f"(mode={args.mode}, win={args.win_size}, N={args.n_windows}, passes={args.passes}, "
            f"vars={args.n_variants}, time={args.time}s/win, W={args.workers}) ===",
            flush=True,
        )
        print(f"  IN : {st_init[0]} LUT / {st_init[2]}L ({st_init[1]}e)", flush=True)

        cur_blif = os.path.join(work_dir, "cur_best.blif")
        shutil.copy2(args.inp, cur_blif)
        cur_st = st_init

        alns = ALNSState(mode=args.mode)
        total_windows_extracted = 0
        total_windows_spliced = 0

        for pass_idx in range(1, args.passes + 1):
            t_p = time.time()
            pis, pos, gates = chf.parse_blif(cur_blif)
            po_set = set(pos)
            topo, topo_pos, fouts, fo_all, arr, req, max_lev = build_graph_info(pis, pos, gates)
            global_names = set(pis) | set(pos) | set(gates.keys())

            windows = select_alns_windows(
                pis, pos, gates, po_set, topo, topo_pos, fouts, fo_all, arr, req, max_lev,
                mode=args.mode, win_size=args.win_size, n_windows=args.n_windows,
                alns=alns, pass_idx=pass_idx, seed=args.seed,
            )
            total_windows_extracted += len(windows)
            covered = sum(len(W) for _, _, W, _, _ in windows)
            op_counts = Counter(op for _, op, _, _, _ in windows)
            w_str = ", ".join(f"{k}:{alns.weights[k]:.2f}" for k in ALNS_OPS)
            print(
                f"\n[PASS {pass_idx}/{args.passes}] Extracted {len(windows)} disjoint convex MFFC-closed windows "
                f"covering {covered}/{len(gates)} gates ({dict(op_counts)}) | ALNS=[{w_str}]",
                flush=True,
            )
            if not windows:
                break

            # Strict concurrency budget: win_workers * sub_workers <= args.workers
            if len(windows) == 1 or args.workers <= 1:
                win_workers = 1
                sub_workers = max(1, args.workers)
            elif args.workers <= 3:
                win_workers = min(len(windows), args.workers)
                sub_workers = 1
            else:
                win_workers = min(len(windows), max(1, args.workers // 2))
                sub_workers = max(1, args.workers // win_workers)

            splices = []
            op_stats = {op: [0, 0, 0] for op in ALNS_OPS}
            win_map = {wid: W for wid, _, W, _, _ in windows}

            with ThreadPoolExecutor(max_workers=win_workers) as ex:
                futs = [
                    ex.submit(
                        optimize_window_lns,
                        pass_idx, wid, op_name, W, w_pis, w_pos,
                        gates, arr, req, fouts, global_names,
                        args.mode, work_dir, args.n_variants, args.time,
                        sub_workers, args.conflict, args.batch_size,
                        args.fraig_timeout, args.cec_timeout, args.seed,
                    )
                    for wid, op_name, W, w_pis, w_pos in windows
                ]
                for fu in as_completed(futs):
                    wid, op_name, dlut, payload = fu.result()
                    if op_name in op_stats:
                        op_stats[op_name][0] += 1
                    improved = payload is not None and dlut < 0
                    alns.record_window_nodes(pass_idx, win_map[wid], improved)
                    if improved:
                        splices.append(payload)
                        if op_name in op_stats:
                            op_stats[op_name][1] += 1
                            op_stats[op_name][2] += -dlut

            alns.record_pass_results(pass_idx, op_stats)

            if not splices:
                print(f"[PASS {pass_idx}/{args.passes}] 0 improving windows [{time.time()-t_p:.1f}s]", flush=True)
                continue

            nxt_blif = os.path.join(work_dir, f"pass_{pass_idx}.blif")
            splice_windows(args.inp, pis, pos, gates, splices, nxt_blif, work_dir)
            st_nxt = abc_stats(nxt_blif)
            if st_nxt is None:
                print(f"[PASS {pass_idx}/{args.passes}] WARNING: ABC failed to parse spliced netlist; reverting pass.", flush=True)
                continue

            # Guard global depth invariant strictly in depth mode
            if args.mode == "depth" and st_nxt[2] > st_init[2]:
                print(
                    f"[PASS {pass_idx}/{args.passes}] WARNING: global Lev increased {st_init[2]} -> {st_nxt[2]}; reverting pass.",
                    flush=True,
                )
                continue

            if st_nxt[0] < cur_st[0] or (st_nxt[0] == cur_st[0] and st_nxt[1] < cur_st[1]):
                shutil.copy2(nxt_blif, cur_blif)
                cur_st = st_nxt
                total_windows_spliced += len(splices)
                print(
                    f"[PASS {pass_idx}/{args.passes}] Spliced {len(splices)}/{len(windows)} windows -> "
                    f"{cur_st[0]} LUT / {cur_st[2]}L ({cur_st[1]}e) | "
                    f"cum dLUT={cur_st[0]-st_init[0]:+d} dLev={cur_st[2]-st_init[2]:+d} [{time.time()-t_p:.1f}s]",
                    flush=True,
                )
            else:
                print(
                    f"[PASS {pass_idx}/{args.passes}] No net global gain ({st_nxt[0]} vs {cur_st[0]}); keeping previous [{time.time()-t_p:.1f}s]",
                    flush=True,
                )

        # Write final output (ensure verbatim base preservation against args.inp if changed)
        os.makedirs(os.path.dirname(os.path.abspath(args.outp)), exist_ok=True)
        shutil.copy2(cur_blif, args.outp)
        st_out = abc_stats(args.outp)

        print(
            f"\n=== WINDOW CP-SAT LNS COMPLETE ({total_windows_spliced}/{total_windows_extracted} windows spliced, "
            f"{time.time()-t_global:.1f}s) ===",
            flush=True,
        )
        print(f"  IN : {st_init[0]} LUT / {st_init[2]}L ({st_init[1]}e)", flush=True)
        print(
            f"  OUT: {st_out[0]} LUT / {st_out[2]}L ({st_out[1]}e) | "
            f"dLUT={st_out[0]-st_init[0]:+d} dLev={st_out[2]-st_init[2]:+d} dEdge={st_out[1]-st_init[1]:+d}",
            flush=True,
        )

        if args.verify:
            ok_v = verify_global(args.inp, args.outp, st_out, work_dir)
            if not ok_v:
                sys.exit(2)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
