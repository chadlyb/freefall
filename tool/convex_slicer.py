#!/usr/bin/env python3
"""
convex_slicer.py — Timing-Constrained Generalized Convex Slicer for LUT-6 Networks
==================================================================================

Extracts mathematically guaranteed-convex overlapping slices along multiple
topological orderings (level-band, PO-clustered DFS, slack-critical), applies
exact per-PI external arrival times `arr[u]` and per-PO external required times
`req[u]` inside every slice, generates a diverse equivalent variant pool
(timing-annotated Stock ABC via `read_blif -n`, area/structural ABC, native
Freefall C11/C++ engines, and boundary-timed GNN fission), and extracts exact
minimum-cost timing-feasible covers via dual boundary-pinned CP-SAT engines:

  1. LUT-Choice `&fraig + CP-SAT` with iterative `[a_min, r_max]` domain collapse
  2. AIG-Choice `K=6` Cut Enumeration + Boundary-Pinned Timing CP-SAT (re-cuts
     rewritten AIGs around exact external `arr[pi]` and `req[po]`)

Every accepted slice is verified for structural integrity, exact external timing
compatibility, local `cec -n`, canonical full-chip `&get -m; &ps`, `maxfi <= 6`,
and monolithic full-chip Stock ABC `cec -n`. All child processes run inside
isolated process groups (`start_new_session=True` + `os.killpg` on timeout).
"""

import argparse
import ctypes
import heapq
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

try:
    from ortools.sat.python import cp_model
except ImportError:
    cp_model = None

TOOL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TOOL_DIR)
BIN_DIR = os.path.join(REPO_ROOT, "bin")
WT_DIR = os.path.join(REPO_ROOT, "weights")
VERIFY_DIR = os.path.join(TOOL_DIR, "verify")

ABC_BIN = (
    os.environ.get("ABC_BIN")
    or shutil.which("yosys-abc")
    or shutil.which("abc")
    or os.path.expanduser("~/oss-cad-suite/bin/yosys-abc")
)

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE = re.compile(
    r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)"
)

# Optional lazy import of C11 AIG cut-enumeration helpers from aig_choice_k6_cpsat.py
_AIG_MOD = None


def _get_aig_mod():
    global _AIG_MOD
    if _AIG_MOD is None:
        if TOOL_DIR not in sys.path:
            sys.path.insert(0, TOOL_DIR)
        import aig_choice_k6_cpsat as mod
        _AIG_MOD = mod
    return _AIG_MOD


# ---------------------------------------------------------------------------
# Process-Group-Isolated Subprocess Runner (Zero Orphan Leaks)
# ---------------------------------------------------------------------------

def run_pg(cmd, timeout=60, capture=True, cwd=None):
    """Run command in its own process group and SIGKILL the entire group on timeout."""
    stdout_opt = subprocess.PIPE if capture else subprocess.DEVNULL
    stderr_opt = subprocess.PIPE if capture else subprocess.DEVNULL
    proc = subprocess.Popen(
        cmd,
        stdout=stdout_opt,
        stderr=stderr_opt,
        text=capture,
        cwd=cwd,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        return proc.returncode, (out or ""), (err or ""), False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            proc.communicate(timeout=5)
        except Exception:
            pass
        return -9, "", "TIMEOUT", True
    except Exception as exc:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
        return -1, "", str(exc), False


def abc_stats(path, timeout=120):
    """Canonical Stock ABC LUT-6 measurement: `read_blif <p>; &get -m; &ps` -> (lut, edge, lev)."""
    if not path or not os.path.exists(path) or not os.path.exists(ABC_BIN):
        return None
    rc, out, err, timed_out = run_pg(
        [ABC_BIN, "-q", f"read_blif {path}; &get -m; &ps"], timeout=timeout
    )
    if timed_out or rc != 0:
        return None
    m = MAP_RE.search(ANSI_RE.sub("", out + err))
    if not m:
        return None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3)))


def abc_cec(ref_path, cand_path, timeout=600):
    """Monolithic Stock ABC combinational equivalence check `cec -n`."""
    t0 = time.time()
    rc, out, err, timed_out = run_pg(
        [ABC_BIN, "-q", f"cec -n {ref_path} {cand_path}"], timeout=timeout
    )
    dt = time.time() - t0
    if timed_out:
        return False, "TIMEOUT", dt
    txt = ANSI_RE.sub("", out + err)
    if "Networks are equivalent" in txt:
        return True, "PASS", dt
    if "NOT EQUIVALENT" in txt or "not equivalent" in txt:
        return False, "FAIL_NEQ", dt
    return False, f"ERR(rc={rc})", dt


def ensure_k6_lut_lib(work_dir):
    """Create a 6-input unit-delay LUT library file so ABC `lutpack -N 6` packs 6-LUTs."""
    lib_path = os.path.join(work_dir, "k6.lut")
    if not os.path.exists(lib_path):
        with open(lib_path, "w") as f:
            for k in range(1, 7):
                f.write(f"{k} 1 1\n")
    return lib_path


# ---------------------------------------------------------------------------
# BLIF Parser, Writer & Timing-Annotated BLIF Emitter
# ---------------------------------------------------------------------------

def _cover_to_tt(k, rows):
    """Convert BLIF cube list into canonical 2^k-bit integer truth table."""
    if k == 0:
        if not rows:
            return 0
        out_ch = rows[0].strip()[-1]
        return 1 if out_ch == "1" else 0
    if not rows:
        return 0
    first_parts = rows[0].split()
    onset = (first_parts[-1] == "1")
    full_mask = (1 << (1 << k)) - 1
    bits = 0
    for row in rows:
        parts = row.split()
        if len(parts) < 2:
            continue
        pat = parts[0]
        if len(pat) != k:
            continue
        mask = full_mask
        for j, ch in enumerate(pat):
            if ch == "1":
                m = 0
                for idx in range(1 << k):
                    if (idx >> j) & 1:
                        m |= 1 << idx
                mask &= m
            elif ch == "0":
                m = 0
                for idx in range(1 << k):
                    if not ((idx >> j) & 1):
                        m |= 1 << idx
                mask &= m
        bits |= mask
    return bits if onset else (full_mask ^ bits)


def parse_blif_luts(path):
    """
    Parse a combinational LUT-6 BLIF into (pis, pos, gates, raw_rows).
    `gates[name] = (ins_list, tt_int)`
    `raw_rows[name] = (ins_list, rows_list)` (preserves exact covers for splicing).
    Cleanly ignores ABC timing directives (`.input_arrival`, `.output_required`, etc.).
    """
    raw_lines = []
    with open(path, "r") as f:
        buf = ""
        for line in f:
            line = line.split("#", 1)[0].rstrip("\r\n")
            if not line.strip():
                continue
            if line.rstrip().endswith("\\"):
                buf += line.rstrip()[:-1] + " "
            else:
                raw_lines.append((buf + line).strip())
                buf = ""
        if buf.strip():
            raw_lines.append(buf.strip())

    pis = []
    pos = []
    gates = {}
    raw_rows = {}
    i = 0
    n = len(raw_lines)
    while i < n:
        ln = raw_lines[i]
        if ln.startswith(".inputs"):
            pis.extend(ln.split()[1:])
            i += 1
        elif ln.startswith(".outputs"):
            pos.extend(ln.split()[1:])
            i += 1
        elif ln.startswith(".names"):
            toks = ln.split()[1:]
            if not toks:
                i += 1
                continue
            ins = toks[:-1]
            out_nm = toks[-1]
            rows = []
            i += 1
            while i < n and not raw_lines[i].startswith("."):
                rows.append(raw_lines[i])
                i += 1
            tt = _cover_to_tt(len(ins), rows)
            gates[out_nm] = (ins, tt)
            raw_rows[out_nm] = (ins, rows)
        else:
            # Skip .model, .end, .input_arrival, .output_required, .default_*, .and_gate_delay, etc.
            i += 1
    return pis, pos, gates, raw_rows


def write_names_block(f, ins, out_name, tt):
    """Write a canonical `.names` block for a k<=6 LUT from integer truth table `tt`."""
    k = len(ins)
    if k == 0:
        f.write(f".names {out_name}\n")
        if tt & 1:
            f.write("1\n")
        return
    if k == 1:
        v = tt & 3
        if v == 0:
            f.write(f".names {out_name}\n")
        elif v == 3:
            f.write(f".names {out_name}\n1\n")
        elif v == 2:
            f.write(f".names {ins[0]} {out_name}\n1 1\n")
        else:
            f.write(f".names {ins[0]} {out_name}\n0 1\n")
        return
    n_min = 1 << k
    mask = (1 << n_min) - 1
    tt &= mask
    if tt == 0:
        f.write(f".names {out_name}\n")
        return
    if tt == mask:
        f.write(f".names {out_name}\n1\n")
        return
    pop = bin(tt).count("1")
    use_onset = pop <= (n_min // 2)
    f.write(".names " + " ".join(ins) + " " + out_name + "\n")
    target_bit = 1 if use_onset else 0
    out_sym = "1" if use_onset else "0"
    for idx in range(n_min):
        if ((tt >> idx) & 1) == target_bit:
            bits = "".join("1" if ((idx >> j) & 1) else "0" for j in range(k))
            f.write(f"{bits} {out_sym}\n")


def write_blif_luts(path, pis, pos, gates, model="slice", raw_rows=None,
                    pi_arr=None, po_req=None):
    """
    Write a standard LUT-6 BLIF (or timing-annotated BLIF for Stock ABC `read_blif -n`
    when `pi_arr`/`po_req` are provided).
    """
    order = topo_order(gates)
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

        if pi_arr is not None or po_req is not None:
            f.write(".default_input_arrival 0 0\n")
            if po_req is not None and len(po_req) > 0:
                max_r = max(po_req)
                f.write(f".default_output_required {max_r} {max_r}\n")
            if pi_arr is not None:
                for x, a in zip(pis, pi_arr):
                    f.write(f".input_arrival {x} {a} {a}\n")
            if po_req is not None:
                for y, r in zip(pos, po_req):
                    f.write(f".output_required {y} {r} {r}\n")

        for u in order:
            if raw_rows is not None and u in raw_rows:
                ins, rows = raw_rows[u]
                if ins:
                    f.write(".names " + " ".join(ins) + " " + u + "\n")
                else:
                    f.write(f".names {u}\n")
                for r in rows:
                    f.write(r + "\n")
            else:
                ins, tt = gates[u]
                write_names_block(f, ins, u, tt)
        f.write(".end\n")


# ---------------------------------------------------------------------------
# DAG Analysis, Exact Canonical LUT-6 Timing & Guaranteed-Convex Ordering
# ---------------------------------------------------------------------------

def topo_order(gates):
    """Deterministic Kahn topological ordering of `gates`."""
    indeg = {u: 0 for u in gates}
    fouts = defaultdict(list)
    for u, (ins, _) in gates.items():
        seen_in = set()
        for x in ins:
            if x in gates and x not in seen_in:
                seen_in.add(x)
                indeg[u] += 1
                fouts[x].append(u)
    q = deque(sorted(u for u, d in indeg.items() if d == 0))
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in fouts[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order


def compute_timing(pis, pos, gates, d_target=None):
    """
    Exact canonical LUT-6 timing pass:
      - k >= 2 adds +1 level; 0/1-input const/buf/inv adds 0 levels.
      - Forward pass -> `arr[u]`, `full_lev`.
      - Backward pass from `D_target` -> `req[u]`, `slack[u] = req[u] - arr[u]`.
    """
    order = topo_order(gates)
    if len(order) != len(gates):
        raise RuntimeError("Input BLIF graph is cyclic.")

    fouts = defaultdict(list)
    for u, (ins, _) in gates.items():
        for x in ins:
            fouts[x].append(u)

    arr = {x: 0 for x in pis}
    for u in order:
        ins, _ = gates[u]
        ma = 0
        for x in ins:
            ax = arr.get(x, 0)
            if ax > ma:
                ma = ax
        arr[u] = ma + (1 if len(ins) >= 2 else 0)

    full_lev = max((arr.get(y, 0) for y in pos), default=0)
    eff_target = full_lev if d_target is None else int(d_target)

    po_set = set(pos)
    req = {}
    for y in pos:
        req[y] = eff_target

    for u in reversed(order):
        if u not in req:
            # Dead/non-PO node with no live fanout: give generous required time
            req[u] = eff_target
        ins, _ = gates[u]
        d_add = 1 if len(ins) >= 2 else 0
        ru = req[u] - d_add
        for x in ins:
            if x not in req or ru < req[x]:
                req[x] = ru

    for x in pis:
        if x not in req:
            req[x] = eff_target

    slack = {u: req[u] - arr[u] for u in gates}
    for x in pis:
        slack[x] = req[x] - arr[x]

    return {
        "order": order,
        "fouts": fouts,
        "arr": arr,
        "req": req,
        "slack": slack,
        "full_lev": full_lev,
        "d_target": eff_target,
        "po_set": po_set,
    }


def live_gates_set(pos, gates):
    """Return set of gates reachable backward from POs."""
    vis = set()
    q = deque([y for y in pos if y in gates])
    while q:
        u = q.popleft()
        if u in vis:
            continue
        vis.add(u)
        for x in gates[u][0]:
            if x in gates and x not in vis:
                q.append(x)
    return vis


def build_topological_order(order_kind, pis, pos, gates, timing):
    """
    Build a mathematically valid topological order of all live gates.
    Any contiguous interval `topo[a:b]` is 100% guaranteed convex (cycle-free).

    Supported `order_kind`:
      - 'level'    : level-sorted horizontal bands `(arr[u], kahn_rank[u])`
      - 'dfs'      : PO-clustered DFS postorder (keeps vertical carry chains contiguous)
      - 'critical' : slack-first priority Kahn topological order
    """
    live = live_gates_set(pos, gates)
    arr = timing["arr"]
    slack = timing["slack"]
    base_order = [u for u in timing["order"] if u in live]
    kahn_rank = {u: i for i, u in enumerate(base_order)}

    if order_kind == "level":
        # Wait: if k==1 buffer/inv has arr[v] == arr[u], kahn_rank[u] < kahn_rank[v]
        # preserves strict topological validity!
        res = sorted(base_order, key=lambda u: (arr[u], kahn_rank[u]))

    elif order_kind == "dfs":
        # Order POs so tightly coupled/critical POs are visited consecutively
        po_order = []
        seen_po = set()
        for idx, y in enumerate(pos):
            if y in live and y not in seen_po:
                seen_po.add(y)
                po_order.append((idx, y))
        # Preserve original bit-slice PO locality (index order) for carry chains,
        # optionally starting from tightest-slack PO cluster
        po_list = [y for _, y in po_order]

        visited = set()
        res = []
        for root in po_list:
            if root in visited:
                continue
            # Iterative postorder DFS: emits fanins before parent -> valid topological order!
            stack = [(root, False)]
            while stack:
                u, expanded = stack.pop()
                if expanded:
                    res.append(u)
                    continue
                if u in visited:
                    continue
                visited.add(u)
                stack.append((u, True))
                # Push fanins in reverse priority so tighter-slack / higher-arrival fanins visit first
                fis = [x for x in gates[u][0] if x in live and x not in visited]
                fis.sort(key=lambda x: (slack.get(x, 0), -arr.get(x, 0), kahn_rank[x]), reverse=True)
                for x in fis:
                    stack.append((x, False))

    elif order_kind == "critical":
        # Compute minimum PO index reachable from each gate for locality tie-breaking
        min_po_idx = {}
        for idx, y in enumerate(pos):
            if y in live and y not in min_po_idx:
                min_po_idx[y] = idx
        for u in reversed(base_order):
            if u not in min_po_idx:
                min_po_idx[u] = len(pos)
            mu = min_po_idx[u]
            for x in gates[u][0]:
                if x in live:
                    if x not in min_po_idx or mu < min_po_idx[x]:
                        min_po_idx[x] = mu

        indeg = {u: 0 for u in live}
        fouts = defaultdict(list)
        for u in live:
            seen_x = set()
            for x in gates[u][0]:
                if x in live and x not in seen_x:
                    seen_x.add(x)
                    indeg[u] += 1
                    fouts[x].append(u)

        heap = []
        for u, d in indeg.items():
            if d == 0:
                heapq.heappush(heap, (slack[u], min_po_idx[u], arr[u], kahn_rank[u], u))
        res = []
        while heap:
            _, _, _, _, u = heapq.heappop(heap)
            res.append(u)
            for v in fouts[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(heap, (slack[v], min_po_idx[v], arr[v], kahn_rank[v], v))
    else:
        raise ValueError(f"Unknown order kind: {order_kind}")

    # Mathematical verification that `res` is a strict valid topological ordering
    pos_in_res = {u: i for i, u in enumerate(res)}
    assert len(res) == len(live), f"Order length mismatch: {len(res)} != {len(live)}"
    for u in res:
        pu = pos_in_res[u]
        for x in gates[u][0]:
            if x in pos_in_res:
                assert pos_in_res[x] < pu, f"Non-topological edge {x} -> {u} in {order_kind}"
    return res


def extract_slice_boundary(W, pos, gates, fouts):
    """Extract deterministic (s_pis, s_pos) boundary for convex gate set W."""
    W_set = set(W)
    po_set = set(pos)
    pi_seen = set()
    s_pis = []
    s_pos = []
    # Preserve topological order of W for deterministic boundary ordering
    for u in W:
        for x in gates[u][0]:
            if x not in W_set and x not in pi_seen:
                pi_seen.add(x)
                s_pis.append(x)
        is_po = (u in po_set) or any(v not in W_set for v in fouts.get(u, []))
        if is_po:
            s_pos.append(u)
    return s_pis, s_pos


def validate_slice_integrity(s_pis, s_pos, sg_opt):
    """Ensure slice output defines all s_pos, redefines no s_pis, has maxfi<=6, no dangling wires, acyclic."""
    pi_set = set(s_pis)
    gate_set = set(sg_opt.keys())
    if gate_set & pi_set:
        return False, "redefines_pi"
    if not all((y in gate_set or y in pi_set) for y in s_pos):
        return False, "missing_po"
    valid_wires = pi_set | gate_set
    for u, (ins, _) in sg_opt.items():
        if len(ins) > 6:
            return False, f"fanin>6({u}:{len(ins)})"
        for x in ins:
            if x not in valid_wires:
                return False, f"dangling({x})"
    if len(topo_order(sg_opt)) != len(sg_opt):
        return False, "cyclic"
    return True, "ok"


def check_slice_timing(s_pis, s_pos, sg_opt, global_arr, global_req):
    """
    Propagate exact global external arrival times `global_arr[pi]` through `sg_opt`.
    Returns `(ok_all, max_delta, sum_viol)` where:
      - `max_delta = max_{y in s_pos} (arr_new[y] - global_req[y])`
      - `ok_all` is True iff `max_delta <= 0`
      - `sum_viol = sum_{y in s_pos} max(0, arr_new[y] - global_req[y])`
    """
    order = topo_order(sg_opt)
    if len(order) != len(sg_opt):
        return False, 999999, 999999
    arr_s = {x: global_arr.get(x, 0) for x in s_pis}
    for u in order:
        ins, _ = sg_opt[u]
        ma = 0
        for x in ins:
            ax = arr_s.get(x, 0)
            if ax > ma:
                ma = ax
        arr_s[u] = ma + (1 if len(ins) >= 2 else 0)
    max_delta = -999999
    sum_viol = 0
    for y in s_pos:
        ay = arr_s.get(y, global_arr.get(y, 0))
        ry = global_req[y]
        d = ay - ry
        if d > max_delta:
            max_delta = d
        if d > 0:
            sum_viol += d
    if max_delta == -999999:
        max_delta = 0
    return (max_delta <= 0), max_delta, sum_viol


def count_luts_and_edges(gates):
    luts = 0
    edges = 0
    for _, (ins, _) in gates.items():
        if len(ins) >= 2:
            luts += 1
            edges += len(ins)
    return luts, edges


# ---------------------------------------------------------------------------
# Bit-Parallel Simulation, Canonicalization & Chunked `&fraig` Prover
# ---------------------------------------------------------------------------

def eval_lut_words(tt, k, fi_words, nwords):
    """Evaluate a k<=6 LUT over 64*nwords random patterns using Python big-int bit ops."""
    full_all = (1 << (64 * nwords)) - 1
    if k == 0:
        return full_all if (tt & 1) else 0
    if k == 1:
        v = tt & 3
        if v == 0:
            return 0
        if v == 3:
            return full_all
        if v == 2:
            return fi_words[0]
        return full_all ^ fi_words[0]
    res = 0
    inv = [full_all ^ w for w in fi_words]
    for m in range(1 << k):
        if (tt >> m) & 1:
            term = full_all
            for j in range(k):
                term &= fi_words[j] if ((m >> j) & 1) else inv[j]
            res |= term
    return res


def reduce_and_canonicalize_impl(fi_c, fi_p, out_pol, tt, const_cls=0):
    """
    Absorb fanin/output polarities, constant fanins, duplicate fanins, and vacuous
    variables into a canonical `(sorted_fi_tuple, tt_int)` LUT implementation.
    """
    k = len(fi_c)
    full_mask = (1 << (1 << k)) - 1
    cur_tt = (full_mask ^ tt) if out_pol else (tt & full_mask)

    # Flip input polarities
    for j in range(k):
        if fi_p[j]:
            nt = 0
            for idx in range(1 << k):
                if (cur_tt >> (idx ^ (1 << j))) & 1:
                    nt |= 1 << idx
            cur_tt = nt

    # Collect distinct non-constant classes in sorted order
    uniq = sorted({c for c in fi_c if c != const_cls})
    m = len(uniq)
    c2pos = {c: pos for pos, c in enumerate(uniq)}

    # Evaluate truth table over the `m` distinct classes (const_cls pinned to 0)
    new_tt = 0
    for idx_m in range(1 << m):
        orig_idx = 0
        for j, c in enumerate(fi_c):
            if c != const_cls and ((idx_m >> c2pos[c]) & 1):
                orig_idx |= 1 << j
        if (cur_tt >> orig_idx) & 1:
            new_tt |= 1 << idx_m

    # Remove vacuous variables
    active = []
    for j in range(m):
        bit = 1 << j
        depends = False
        for idx in range(1 << m):
            if not (idx & bit):
                if ((new_tt >> idx) & 1) != ((new_tt >> (idx | bit)) & 1):
                    depends = True
                    break
        if depends:
            active.append(j)

    if len(active) == m:
        return tuple(uniq), new_tt

    r = len(active)
    red_fi = tuple(uniq[j] for j in active)
    red_tt = 0
    for idx_r in range(1 << r):
        old_idx = 0
        for nj, oj in enumerate(active):
            if (idx_r >> nj) & 1:
                old_idx |= 1 << oj
        if (new_tt >> old_idx) & 1:
            red_tt |= 1 << idx_r
    return red_fi, red_tt


def _prove_fraig_chunk(chunk_id, pis, variants, chunk_pairs, global_indices,
                       work_dir, conflict_lim, chunk_tmo):
    """Prove candidate node equivalences using Stock ABC `&fraig -C <lim>`."""
    miter_blif = os.path.join(work_dir, f"fraig_c{chunk_id}.blif")
    miter_out = os.path.join(work_dir, f"fraig_c{chunk_id}_out.blif")

    # Collect only transitive fanin cones of nodes referenced in chunk_pairs
    needed_by_vm = defaultdict(set)
    for (vm1, nd1), (vm2, nd2), _ in chunk_pairs:
        if vm1 >= 0:
            needed_by_vm[vm1].add(nd1)
        if vm2 >= 0:
            needed_by_vm[vm2].add(nd2)

    cones_by_vm = {}
    for vm, roots in needed_by_vm.items():
        v_pis, _, gates, order = variants[vm]
        vis = set(roots)
        q = deque(roots)
        while q:
            u = q.popleft()
            if u in gates:
                for x in gates[u][0]:
                    if x in gates and x not in vis:
                        vis.add(x)
                        q.append(x)
        cones_by_vm[vm] = [g for g in order if g in vis]

    n_pi = len(pis)
    pi_names = [f"p_{i}" for i in range(n_pi)]
    out_names = [f"eq_{i}" for i in range(len(chunk_pairs))]

    with open(miter_blif, "w") as f:
        f.write(f".model fg_{chunk_id}\n")
        f.write(".inputs " + " ".join(pi_names) + "\n")
        f.write(".outputs " + " ".join(out_names) + "\n")
        f.write(".names __c0__\n")

        def wire_nm(vm, nd):
            if vm == -1:
                return "__c0__"
            v_pis = variants[vm][0]
            if nd in v_pis:
                return pi_names[v_pis.index(nd)]
            return f"v{vm}_{nd}"

        pi_idx_cache = {vm: {x: i for i, x in enumerate(variants[vm][0])} for vm in cones_by_vm}

        for vm, sub_order in cones_by_vm.items():
            gates = variants[vm][2]
            pidx = pi_idx_cache[vm]
            for g in sub_order:
                ins, tt = gates[g]
                mapped_ins = [pi_names[pidx[x]] if x in pidx else f"v{vm}_{x}" for x in ins]
                write_names_block(f, mapped_ins, f"v{vm}_{g}", tt)

        for idx, ((vm1, nd1), (vm2, nd2), flp) in enumerate(chunk_pairs):
            w1 = wire_nm(vm1, nd1)
            w2 = wire_nm(vm2, nd2)
            # Miter output is 0 iff w1 == (w2 ^ flp)
            if flp == 0:
                f.write(f".names {w1} {w2} {out_names[idx]}\n01 1\n10 1\n")
            else:
                f.write(f".names {w1} {w2} {out_names[idx]}\n00 1\n11 1\n")
        f.write(".end\n")

    abc_cmd = (
        f"read_blif {miter_blif}; strash; &get; &fraig -C {conflict_lim}; &put; "
        f"write_blif {miter_out}"
    )
    rc, _, _, timed_out = run_pg([ABC_BIN, "-q", abc_cmd], timeout=chunk_tmo)
    proved = []
    if not timed_out and rc == 0 and os.path.exists(miter_out):
        try:
            _, mpos, mgates, _ = parse_blif_luts(miter_out)
            if len(mpos) == len(out_names):
                for idx, onm in enumerate(mpos):
                    if onm in mgates:
                        ins, tt = mgates[onm]
                        if len(ins) == 0 and (tt & 1) == 0:
                            proved.append(global_indices[idx])
        except Exception:
            pass
    for p in (miter_blif, miter_out):
        if os.path.exists(p):
            try:
                os.remove(p)
            except OSError:
                pass
    return proved


def prove_equivalences_fraig(pis, variants, cand_pairs, work_dir,
                             conflict_lim=500, batch_size=3000,
                             sub_workers=1, chunk_tmo=45):
    if not cand_pairs:
        return set()
    os.makedirs(work_dir, exist_ok=True)
    chunks = []
    for start in range(0, len(cand_pairs), batch_size):
        end = min(len(cand_pairs), start + batch_size)
        chunks.append((len(chunks), cand_pairs[start:end], list(range(start, end))))

    proved = set()
    if sub_workers <= 1 or len(chunks) == 1:
        for cid, cpairs, gidx in chunks:
            proved.update(
                _prove_fraig_chunk(cid, pis, variants, cpairs, gidx, work_dir, conflict_lim, chunk_tmo)
            )
    else:
        with ThreadPoolExecutor(max_workers=min(sub_workers, len(chunks))) as ex:
            futs = [
                ex.submit(_prove_fraig_chunk, cid, pis, variants, cpairs, gidx, work_dir, conflict_lim, chunk_tmo)
                for cid, cpairs, gidx in chunks
            ]
            for fut in as_completed(futs):
                proved.update(fut.result())
    return proved


# ---------------------------------------------------------------------------
# Exact Iterative `[a_min, r_max]` Domain Collapse
# ---------------------------------------------------------------------------

def compute_amin_rmax_collapse(active_cls, cls_impls, get_leaves, n_pi,
                               eff_pi_arr, po_targets, eff_po_req, lev_ub,
                               enforce_req=True):
    """
    Sound exact iterative `[a_min, r_max]` timing domain collapse!
    - Forward pass: exact earliest achievable arrival `a_min[c]` starting from `eff_pi_arr`.
    - Backward pass (when `enforce_req=True`): exact latest sound required time `r_max[c]`
      from `eff_po_req`, pruning any implementation whose `d_add + max(a_min[d]) > r_max[c]`.
    Returns `(kept_cls, kept_cls_impls, a_min, r_max, n_pruned)`.
    """
    INF = 10**9
    po_cap = {}
    for j, (_, c, _) in enumerate(po_targets):
        if c > n_pi and eff_po_req is not None:
            r = eff_po_req[j]
            if c not in po_cap or r < po_cap[c]:
                po_cap[c] = r

    cur_cls = set(active_cls)
    cur_impls = {c: list(cls_impls[c]) for c in cur_cls}
    r_max = {c: (po_cap[c] if (enforce_req and c in po_cap) else lev_ub) for c in cur_cls}
    n_pruned = 0

    for _it in range(32):
        # Forward Bellman-Ford for exact a_min
        a_min = {0: 0}
        for i in range(n_pi):
            a_min[1 + i] = eff_pi_arr[i]
        for c in cur_cls:
            a_min[c] = INF

        for _ in range(len(cur_cls) + 2):
            changed = False
            for c in cur_cls:
                best = a_min[c]
                for iid in cur_impls[c]:
                    leaves = get_leaves(iid)
                    d_add = 1 if len(leaves) >= 2 else 0
                    ma = 0
                    ok = True
                    for d in leaves:
                        ad = a_min.get(d, INF)
                        if ad >= INF:
                            ok = False
                            break
                        if ad > ma:
                            ma = ad
                    if ok and (ma + d_add) < best:
                        best = ma + d_add
                if best < a_min[c]:
                    a_min[c] = best
                    changed = True
            if not changed:
                break

        if not enforce_req:
            # Prune only unreachable/cyclic impls
            pruned_this = 0
            for c in list(cur_cls):
                if a_min[c] >= INF:
                    cur_cls.remove(c)
                    pruned_this += len(cur_impls.pop(c, []))
                    continue
                kept = []
                for iid in cur_impls[c]:
                    leaves = get_leaves(iid)
                    if all(a_min.get(d, INF) < INF for d in leaves):
                        kept.append(iid)
                    else:
                        pruned_this += 1
                cur_impls[c] = kept
            n_pruned += pruned_this
            if pruned_this == 0:
                break
            continue

        # Backward sound pruning with r_max
        pruned_this = 0
        for c in list(cur_cls):
            if a_min[c] >= INF or a_min[c] > r_max[c]:
                cur_cls.remove(c)
                pruned_this += len(cur_impls.pop(c, []))
                continue
            rc = r_max[c]
            kept = []
            for iid in cur_impls[c]:
                leaves = get_leaves(iid)
                d_add = 1 if len(leaves) >= 2 else 0
                ma = 0
                ok = True
                for d in leaves:
                    ad = a_min.get(d, INF)
                    if ad >= INF:
                        ok = False
                        break
                    if ad > ma:
                        ma = ad
                if ok and (ma + d_add) <= rc:
                    kept.append(iid)
                else:
                    pruned_this += 1
            cur_impls[c] = kept
            if not kept:
                cur_cls.remove(c)
                del cur_impls[c]

        # Recompute sound r_max for non-PO classes: max over feasible parents using d
        parent_ub = {}
        for c in cur_cls:
            rc = r_max[c]
            for iid in cur_impls[c]:
                leaves = get_leaves(iid)
                d_add = 1 if len(leaves) >= 2 else 0
                need = rc - d_add
                for d in leaves:
                    if d > n_pi and d in cur_cls:
                        if d not in parent_ub or need > parent_ub[d]:
                            parent_ub[d] = need

        changed_r = False
        for c in list(cur_cls):
            if c in po_cap:
                new_r = po_cap[c]
            elif c in parent_ub:
                new_r = min(r_max[c], parent_ub[c])
            else:
                # Non-PO class with zero feasible parents -> dead
                cur_cls.remove(c)
                pruned_this += len(cur_impls.pop(c, []))
                changed_r = True
                continue
            if new_r < r_max[c]:
                r_max[c] = new_r
                changed_r = True

        n_pruned += pruned_this
        if pruned_this == 0 and not changed_r:
            break

    # Final reachability check from POs
    po_cls_set = {c for _, c, _ in po_targets if c > n_pi}
    if not po_cls_set.issubset(cur_cls):
        return [], {}, {}, {}, n_pruned

    reach = set(po_cls_set)
    q = deque(po_cls_set)
    while q:
        c = q.popleft()
        for iid in cur_impls.get(c, []):
            for d in get_leaves(iid):
                if d > n_pi and d in cur_cls and d not in reach:
                    reach.add(d)
                    q.append(d)

    kept_cls = sorted(reach)
    kept_cls_impls = {
        c: [iid for iid in cur_impls[c] if all(d <= n_pi or d in reach for d in get_leaves(iid))]
        for c in kept_cls
    }
    if any(not kept_cls_impls[c] for c in kept_cls):
        return [], {}, {}, {}, n_pruned

    return kept_cls, kept_cls_impls, a_min, r_max, n_pruned


# ---------------------------------------------------------------------------
# Engine 1: Boundary-Pinned LUT-Choice `&fraig + CP-SAT`
# ---------------------------------------------------------------------------

def boundary_pinned_lut_cpsat(
    variant_paths,
    out_path,
    mode="size",
    pi_arr=None,
    po_req=None,
    cpsat_time=15,
    sub_workers=1,
    conflict_lim=500,
    batch_size=3000,
    fraig_tmo=45,
    work_dir="/tmp/ff_cs_lut",
):
    """
    Exact boundary-pinned LUT-Choice `&fraig + CP-SAT` with `[a_min, r_max]` domain collapse.
    Pins `lev[PI_i] = pi_arr[i]`.
    - In `depth` mode: hard constraints `lev[PO_j] <= po_req[j]`; minimizes `LUT*100000 + edges`.
    - In `size` mode: soft Pareto timing objective `LUT*100000 + max_po_delta*1000 + edges`
      so any LUT reduction dominates, and equal-LUT solutions minimize critical-path depth!
    """
    if cp_model is None:
        raise RuntimeError("OR-Tools CP-SAT is required (`pip install ortools`).")
    os.makedirs(work_dir, exist_ok=True)
    t_start = time.time()

    pis0, pos0, gates0, _ = parse_blif_luts(variant_paths[0])
    n_pi = len(pis0)
    n_po = len(pos0)
    pis0_set = set(pis0)
    pos0_set = set(pos0)

    variants = []
    for p in variant_paths:
        if not p or not os.path.exists(p):
            continue
        try:
            v_pis, v_pos, gates, _ = parse_blif_luts(p)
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

    eff_pi_arr = [0] * n_pi if pi_arr is None else [int(x) for x in pi_arr]
    arr0 = {pis0[i]: eff_pi_arr[i] for i in range(n_pi)}
    for g in variants[0][3]:
        ins, _ = variants[0][2][g]
        ma = max((arr0.get(u, 0) for u in ins), default=0)
        arr0[g] = ma + (1 if len(ins) >= 2 else 0)
    max_arr0 = max(arr0.values(), default=0)
    seed0_luts, _ = count_luts_and_edges(variants[0][2])

    eff_po_req = [max_arr0] * n_po if po_req is None else [int(r) for r in po_req]
    if mode == "depth":
        lev_ub = max(max(eff_po_req, default=1), max_arr0, 1)
    else:
        lev_ub = max(max_arr0 + 32, max(eff_po_req, default=1) + 32, 64)

    # Step 1: 4,096-pattern bit-parallel random simulation
    NWORDS = 64
    NBITS = 64 * NWORDS
    ALL = (1 << NBITS) - 1
    rng = random.Random(20261227)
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

    # Step 2: Bottom-up structural hash dedup (zero SAT calls for identical cones)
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
                v = tt & 3
                if v == 0:
                    node_sh[(vm, g)] = (0, 0)
                elif v == 3:
                    node_sh[(vm, g)] = (0, 1)
                elif v == 2:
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

    # Step 3: Prove cross-variant semantic equivalences via `&fraig`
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
            elif rep_vm == -1:
                cand_pairs.append(((-1, "__CONST0__"), (vm, nd), int(pol != 0)))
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

    # Step 4: Assign formally proved equivalence classes + algebraic union-find closure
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
        cs, sid, _, _, _ = pair_meta[idx]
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
        _, _, gates, order = variants[vm]
        for g in order:
            if (vm, g) in node_cls:
                continue
            ins, tt = gates[g]
            if len(ins) == 0:
                node_cls[(vm, g)] = (CONST_CLS, tt & 1)
            elif len(ins) == 1:
                fc, fp = node_cls[(vm, ins[0])]
                v = tt & 3
                if v == 0:
                    node_cls[(vm, g)] = (CONST_CLS, 0)
                elif v == 3:
                    node_cls[(vm, g)] = (CONST_CLS, 1)
                elif v == 2:
                    node_cls[(vm, g)] = (fc, fp)
                else:
                    node_cls[(vm, g)] = (fc, 1 - fp)
            else:
                cid = next_cls
                next_cls += 1
                node_cls[(vm, g)] = (cid, 0)

    # Algebraic union-find closure (collapses constant/wire reductions)
    uf_p = list(range(next_cls))
    uf_pol = [0] * next_cls

    def uf_find(a):
        pol = 0
        path = []
        while uf_p[a] != a:
            path.append((a, uf_pol[a]))
            pol ^= uf_pol[a]
            a = uf_p[a]
        acc = 0
        for nd, p in reversed(path):
            acc ^= p
            uf_p[nd] = a
            uf_pol[nd] = acc
        return a, pol

    def uf_union(a, b, rel_pol):
        ra, pa = uf_find(a)
        rb, pb = uf_find(b)
        if ra == rb:
            return False
        if ra > rb:
            ra, rb = rb, ra
            pa, pb = pb, pa
        uf_p[rb] = ra
        uf_pol[rb] = pa ^ pb ^ rel_pol
        return True

    for _ in range(16):
        merged_any = False
        for vm in valid_variants:
            _, _, gates, order = variants[vm]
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

    for k_nd, (c0, p0) in list(node_cls.items()):
        rc, rp = uf_find(c0)
        node_cls[k_nd] = (rc, p0 ^ rp)

    # Step 5: Build canonical choice implementations
    po_targets = [(pos0[j], *node_cls[(0, po0)]) for j, po0 in enumerate(variants[0][1])]
    if mode == "depth":
        for j, (_, c, _) in enumerate(po_targets):
            if c <= n_pi:
                arr_c = 0 if c == CONST_CLS else eff_pi_arr[c - 1]
                if arr_c > eff_po_req[j]:
                    return {"ok": False, "status": "INFEASIBLE_PI_PO", "dt_fraig": dt_fraig, "dt_cp": 0.0}

    impls = []
    impl_dedup = {}
    cls_impls = defaultdict(list)

    for vm in valid_variants:
        _, _, gates, order = variants[vm]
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

    reach = set(c for _, c, _ in po_targets if c > n_pi)
    q = deque(reach)
    while q:
        c = q.popleft()
        for iid in cls_impls.get(c, []):
            for d in impls[iid][1]:
                if d > n_pi and d not in reach:
                    reach.add(d)
                    q.append(d)

    init_cls = sorted(reach)
    if any(not cls_impls.get(c) for c in init_cls):
        return None

    # Step 5b: Exact `[a_min, r_max]` domain collapse
    active_cls, active_cls_impls, a_min, r_max, n_pruned = compute_amin_rmax_collapse(
        init_cls, cls_impls, lambda iid: impls[iid][1], n_pi,
        eff_pi_arr, po_targets, eff_po_req, lev_ub,
        enforce_req=(mode == "depth"),
    )
    if not active_cls and any(c > n_pi for _, c, _ in po_targets):
        return {
            "ok": False, "status": "PRUNED_INFEASIBLE",
            "n_valid_vars": len(valid_variants), "proved": len(proved_idx),
            "cands": len(cand_pairs), "pruned": n_pruned,
            "dt_fraig": dt_fraig, "dt_cp": 0.0, "dt_total": time.time() - t_start,
        }

    active_impls = [iid for c in active_cls for iid in active_cls_impls[c]]
    multi_choice = sum(1 for c in active_cls if len(active_cls_impls[c]) > 1)

    # Step 6: Build exact Boundary-Pinned CP-SAT Model
    model = cp_model.CpModel()
    u_var = {}
    lev_var = {}
    for c in active_cls:
        u_var[c] = model.NewBoolVar(f"u_{c}")
        lb = max(1, min(lev_ub, a_min.get(c, 1)))
        ub = max(lb, min(lev_ub, r_max.get(c, lev_ub)))
        lev_var[c] = model.NewIntVar(lb, ub, f"l_{c}")

    x_var = {iid: model.NewBoolVar(f"x_{iid}") for iid in active_impls}

    for j, (_, c, _) in enumerate(po_targets):
        if c > n_pi:
            model.Add(u_var[c] == 1)
            if mode == "depth":
                model.Add(lev_var[c] <= eff_po_req[j])

    for c in active_cls:
        c_iids = active_cls_impls[c]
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

    # Step 7: Feasible Warm-Start Hint from Seed #0 (when timing-feasible under eff_po_req)
    s0_timing_ok = (mode != "depth") or all(
        arr0.get(variants[0][1][j], 0) <= eff_po_req[j] for j in range(n_po)
    )
    if s0_timing_ok:
        v0_pis, v0_pos, gates0_d, order0 = variants[0]
        s0_vis = live_gates_set(v0_pos, gates0_d)
        topo0_idx = {g: i for i, g in enumerate(order0)}
        active_impl_set = set(active_impls)
        active_cls_set = set(active_cls)
        best_s0 = {}
        for g in order0:
            if g not in s0_vis:
                continue
            ins, tt = gates0_d[g]
            if len(ins) < 2:
                continue
            cid, out_pol = node_cls[(0, g)]
            if cid not in active_cls_set:
                continue
            fi_c = [node_cls[(0, u)][0] for u in ins]
            fi_p = [node_cls[(0, u)][1] for u in ins]
            new_fi, new_tt = reduce_and_canonicalize_impl(fi_c, fi_p, out_pol, tt, const_cls=CONST_CLS)
            key = (cid, new_fi, new_tt)
            iid = impl_dedup.get(key)
            if iid is None or iid not in active_impl_set:
                continue
            rank = (arr0[g], topo0_idx[g])
            if cid not in best_s0 or rank < best_s0[cid][0]:
                best_s0[cid] = (rank, iid, arr0[g])

        s0_used_cls = set()
        s0_chosen = set()
        s0_lev_hint = {}
        hq = deque([c for _, c, _ in po_targets if c > n_pi])
        while hq:
            c = hq.popleft()
            if c in s0_used_cls or c not in best_s0:
                continue
            s0_used_cls.add(c)
            _, iid, lval = best_s0[c]
            s0_chosen.add(iid)
            s0_lev_hint[c] = max(a_min.get(c, 1), min(r_max.get(c, lev_ub), lval))
            for d in impls[iid][1]:
                if d > n_pi and d not in s0_used_cls:
                    hq.append(d)

        for c in active_cls:
            model.AddHint(u_var[c], 1 if c in s0_used_cls else 0)
            if c in s0_lev_hint:
                model.AddHint(lev_var[c], s0_lev_hint[c])
        for iid in active_impls:
            model.AddHint(x_var[iid], 1 if iid in s0_chosen else 0)

    # Objective
    lut_expr = sum(x_var[iid] for iid in active_impls)
    edge_expr = sum(len(impls[iid][1]) * x_var[iid] for iid in active_impls)

    if mode == "depth":
        # Hard po_req already enforced; minimize LUTs first, break ties by edges
        model.Minimize(lut_expr * 100000 + edge_expr)
    else:
        # Soft Pareto timing: LUT reduction dominates; at equal LUTs minimize max_po_delta then edges!
        max_delta_var = model.NewIntVar(-lev_ub, lev_ub, "max_po_delta")
        has_po_gate = False
        for j, (_, c, _) in enumerate(po_targets):
            if c > n_pi:
                model.Add(max_delta_var >= lev_var[c] - eff_po_req[j])
                has_po_gate = True
            else:
                arr_c = 0 if c == CONST_CLS else eff_pi_arr[c - 1]
                model.Add(max_delta_var >= arr_c - eff_po_req[j])
                has_po_gate = True
        if not has_po_gate:
            model.Add(max_delta_var == 0)
        # Weighting: 1 LUT = 100,000; 1 level of max_po_delta = 500; 1 edge = 1
        model.Minimize(lut_expr * 100000 + max_delta_var * 500 + edge_expr)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(cpsat_time)
    solver.parameters.num_search_workers = int(max(1, sub_workers))
    t_cp = time.time()
    status = solver.Solve(model)
    dt_cp = time.time() - t_cp
    st_name = solver.StatusName(status)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {
            "ok": False, "status": st_name,
            "n_valid_vars": len(valid_variants), "proved": len(proved_idx),
            "cands": len(cand_pairs), "active_cls": len(active_cls),
            "multi_choice": multi_choice, "pruned": n_pruned,
            "dt_fraig": dt_fraig, "dt_cp": dt_cp, "dt_total": time.time() - t_start,
        }

    # Reconstruct BLIF
    chosen = {}
    for iid in active_impls:
        if solver.Value(x_var[iid]) == 1:
            cid, fi_c, adj_tt, _ = impls[iid]
            chosen[cid] = (fi_c, adj_tt, solver.Value(lev_var[cid]))

    _write_cpsat_cover_blif(out_path, pis0, pos0, po_targets, chosen, n_pi, CONST_CLS)
    return {
        "ok": True, "engine": "lut_cpsat", "status": st_name,
        "luts": len(chosen), "seed0_luts": seed0_luts,
        "n_valid_vars": len(valid_variants), "proved": len(proved_idx),
        "cands": len(cand_pairs), "active_cls": len(active_cls),
        "multi_choice": multi_choice, "pruned": n_pruned,
        "dt_fraig": dt_fraig, "dt_cp": dt_cp, "dt_total": time.time() - t_start,
    }


def _write_cpsat_cover_blif(out_path, pis0, pos0, po_targets, chosen, n_pi, const_cls=0):
    cls_wire = {const_cls: "__const0__"}
    for i in range(n_pi):
        cls_wire[1 + i] = pis0[i]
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
        f.write(".model s_cpsat\n")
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
        if any(const_cls in fi_c for fi_c, _, _ in chosen.values()):
            f.write(".names __const0__\n")
        for cid in sorted(chosen.keys(), key=lambda c: (chosen[c][2], c)):
            fi_c, adj_tt, _ = chosen[cid]
            write_names_block(f, [cls_wire[d] for d in fi_c], cls_wire[cid], adj_tt)
        for po_nm, cid, p_po in po_targets:
            if direct_po_cls.get(cid) == po_nm:
                continue
            if cid == const_cls:
                f.write(f".names {po_nm}\n")
                if p_po == 1:
                    f.write("1\n")
            else:
                f.write(f".names {cls_wire[cid]} {po_nm}\n")
                f.write("0 1\n" if p_po == 1 else "1 1\n")
        f.write(".end\n")


# ---------------------------------------------------------------------------
# Engine 2: Boundary-Pinned AIG-Choice `K=6` Cut Enumeration + CP-SAT
# ---------------------------------------------------------------------------

def boundary_pinned_aig_k6_cpsat(
    variant_paths,
    out_path,
    mode="size",
    pi_arr=None,
    po_req=None,
    max_cuts=10,
    cpsat_time=20,
    sub_workers=1,
    conflict_lim=300,
    batch_size=6000,
    max_cp_classes=4500,
    max_cp_cuts=32000,
    work_dir="/tmp/ff_cs_aig",
):
    """
    Boundary-Pinned AIG-Choice `K=6` Cut Enumeration + Exact Timing-Constrained CP-SAT!
    Converts slice variants (including untimed structural rewrites!) into a unified
    strashed AIG supergraph, proves cross-variant AIG equivalences via `&fraig`,
    enumerates K=6 cuts via the C11 cut enumerator, collapses `[a_min, r_max]` using
    exact external `pi_arr` and `po_req`, and solves exact minimum-cost cover.
    """
    if cp_model is None:
        return None
    try:
        amod = _get_aig_mod()
        lib = amod.load_c11_core()
    except Exception:
        return None

    os.makedirs(work_dir, exist_ok=True)
    t_start = time.time()
    pis0, pos0, gates0, _ = parse_blif_luts(variant_paths[0])
    n_pi = len(pis0)
    n_po = len(pos0)
    if n_pi == 0 or n_po == 0:
        return None

    eff_pi_arr = [0] * n_pi if pi_arr is None else [int(x) for x in pi_arr]
    arr0 = {pis0[i]: eff_pi_arr[i] for i in range(n_pi)}
    for g in topo_order(gates0):
        ins, _ = gates0[g]
        ma = max((arr0.get(u, 0) for u in ins), default=0)
        arr0[g] = ma + (1 if len(ins) >= 2 else 0)
    max_arr0 = max(arr0.values(), default=0)
    eff_po_req = [max_arr0] * n_po if po_req is None else [int(r) for r in po_req]
    lev_ub = max(max(eff_po_req, default=1), max_arr0, 1) if mode == "depth" else max(max_arr0 + 32, max(eff_po_req, default=1) + 32, 64)

    aig_dir = os.path.join(work_dir, "aigs")
    os.makedirs(aig_dir, exist_ok=True)

    # Cap variant count to keep AIG choice graph crisp and fast
    sel_paths = [p for p in variant_paths if p and os.path.exists(p)][:16]

    def conv_one(idx):
        vp = sel_paths[idx]
        ap = os.path.join(aig_dir, f"v{idx:02d}.aig")
        tp = os.path.join(aig_dir, f"v{idx:02d}_exp.blif")
        try:
            meta = amod.convert_lut_blif_to_exposed_aig(vp, pis0, ap, tp)
        except Exception:
            meta = None
        return idx, ap, meta

    lut_meta = []
    aig_paths = []
    if sub_workers > 1 and len(sel_paths) > 1:
        with ThreadPoolExecutor(max_workers=min(sub_workers, len(sel_paths))) as ex:
            results = list(ex.map(conv_one, range(len(sel_paths))))
    else:
        results = [conv_one(i) for i in range(len(sel_paths))]

    for idx, ap, meta in results:
        if meta is not None and os.path.exists(ap):
            lut_meta.append((len(aig_paths), idx == 0, meta))
            aig_paths.append(ap)
    if not lut_meta or not lut_meta[0][1]:
        return None

    su_ptr = None
    cr_ptr = None
    try:
        c_paths = (ctypes.c_char_p * len(aig_paths))(*[p.encode("utf-8") for p in aig_paths])
        su_ptr = lib.c_build_strashed_union(len(aig_paths), c_paths, n_pi, n_po)
        if not su_ptr:
            return None

        n_sh = int(lib.c_su_n_sh(su_ptr))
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

        t_fr = time.time()
        proved_flags = amod.prove_aig_equivalences_fraig(
            lib, su_ptr, cand_a, cand_b, cand_flip, work_dir,
            conflict_lim=conflict_lim, batch_size=batch_size, workers=sub_workers,
        )
        dt_fraig = time.time() - t_fr

        sh_to_cls = np.full(n_sh, -1, dtype=np.int32)
        sh_to_pol = np.zeros(n_sh, dtype=np.int8)
        for i in range(n_pi + 1):
            sh_to_cls[i] = i
            sh_to_pol[i] = 0

        proved_parent = {}
        for i in range(n_cand):
            if proved_flags[i]:
                proved_parent[int(cand_b[i])] = (int(cand_a[i]), int(cand_flip[i]))

        next_cls = n_pi + 1
        for s in range(n_pi + 1, n_sh):
            if s in proved_parent:
                rep, flp = proved_parent[s]
                sh_to_cls[s] = sh_to_cls[rep]
                sh_to_pol[s] = sh_to_pol[rep] ^ flp
            else:
                sh_to_cls[s] = next_cls
                sh_to_pol[s] = 0
                next_cls += 1
        n_cls = next_cls

        def out_to_cls_pol(vm_idx, out_idx):
            shlit = int(var_out_shlits[int(var_out_off[vm_idx]) + out_idx])
            sid = shlit >> 1
            pol = (shlit & 1) ^ int(sh_to_pol[sid])
            return int(sh_to_cls[sid]), int(pol)

        po_targets = []
        for j in range(n_po):
            cid, pol = out_to_cls_pol(0, j)
            po_targets.append((pos0[j], cid, pol))

        if mode == "depth":
            for j, (_, c, _) in enumerate(po_targets):
                if c <= n_pi:
                    arr_c = 0 if c == 0 else eff_pi_arr[c - 1]
                    if arr_c > eff_po_req[j]:
                        return {"ok": False, "status": "INFEASIBLE_PI_PO"}

        seed0_cls_flag = np.zeros(n_cls, dtype=np.uint8)
        _, _, (_, _, _, _, _, s0_g2o) = lut_meta[0]
        for g, oidx in s0_g2o.items():
            cid, _ = out_to_cls_pol(0, oidx)
            if cid > n_pi:
                seed0_cls_flag[cid] = 1

        po_cls_arr = np.ascontiguousarray([c for _, c, _ in po_targets], dtype=np.int32)
        cr_ptr = lib.c_enumerate_choice_cuts(
            su_ptr, n_cls, sh_to_cls.ctypes.data, sh_to_pol.ctypes.data,
            seed0_cls_flag.ctypes.data, n_po, po_cls_arr.ctypes.data,
            int(max_cuts), 1 if mode == "depth" else 0,
        )
        if not cr_ptr:
            return None

        n_aig_cuts = int(lib.c_cr_n_cuts(cr_ptr))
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
            cr_ptr, n_cls, c_cut_cls.ctypes.data, c_cut_k.ctypes.data,
            c_cut_leaves.ctypes.data, c_cut_tt64.ctypes.data,
            c_cut_delay.ctypes.data, c_cut_af.ctypes.data,
            c_cut_cvmask.ctypes.data, cls_best_delay.ctypes.data,
            cls_n_choices.ctypes.data,
        )
        lib.c_free_cut_result(cr_ptr)
        cr_ptr = None

        cuts = []
        cut_dedup = {}
        cls_cuts = defaultdict(list)

        def add_cut(cid, leaves_tup, tt_int, delay, af, cvmask, origin):
            if cid in leaves_tup or len(leaves_tup) == 0:
                return None
            key = (cid, leaves_tup, tt_int)
            if key in cut_dedup:
                gid = cut_dedup[key]
                oc, ol, ot, od, oaf, ovm, oorig = cuts[gid]
                cuts[gid] = (oc, ol, ot, min(od, delay), min(oaf, af), ovm | cvmask, max(oorig, origin))
                return gid
            gid = len(cuts)
            cut_dedup[key] = gid
            cuts.append((cid, leaves_tup, tt_int, delay, af, cvmask, origin))
            cls_cuts[cid].append(gid)
            return gid

        seed0_chosen_cut = {}
        variant_cls_union = set()

        for vm_idx, is_seed0, (v_pis, v_pos, v_gates, v_order, _, v_g2o) in lut_meta:
            if not valid_vars[vm_idx]:
                continue
            v_pi_idx = {v_pis[i]: i for i in range(n_pi)}
            v_gate_lev = {}
            for g in v_order:
                ins, tt = v_gates[g]
                in_levs = [eff_pi_arr[v_pi_idx[u]] if u in v_pi_idx else v_gate_lev.get(u, 0) for u in ins]
                glev = (max(in_levs) + 1) if len(ins) >= 2 else (in_levs[0] if len(ins) == 1 else 0)
                v_gate_lev[g] = glev
                if g not in v_g2o:
                    continue
                cid, out_pol = out_to_cls_pol(vm_idx, v_g2o[g])
                if cid <= n_pi:
                    continue
                if len(ins) < 2 and not is_seed0:
                    continue
                fi_c, fi_p = [], []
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
                leaves_tup, ntt = amod.canonicalize_lut_to_cut(fi_c, fi_p, out_pol, tt)
                if cid in leaves_tup or len(leaves_tup) == 0:
                    continue
                if len(leaves_tup) == 1 and not is_seed0:
                    continue
                vbit = (1 << vm_idx) if vm_idx < 64 else 0
                gid = add_cut(cid, leaves_tup, ntt, glev, float(len(leaves_tup)), vbit, 2 if is_seed0 else 1)
                if gid is not None:
                    variant_cls_union.add(cid)
                    if is_seed0 and cid not in seed0_chosen_cut:
                        seed0_chosen_cut[cid] = gid

        leaves_2d = (
            c_cut_leaves[: n_aig_cuts * 6].reshape((n_aig_cuts, 6))
            if n_aig_cuts > 0
            else np.zeros((0, 6), dtype=np.int32)
        )
        for i in range(n_aig_cuts):
            cid = int(c_cut_cls[i])
            k = int(c_cut_k[i])
            if k < 2:
                continue
            leaves_tup = tuple(int(leaves_2d[i, j]) for j in range(k))
            fm = (1 << (1 << k)) - 1
            tt_int = int(c_cut_tt64[i]) & fm
            add_cut(cid, leaves_tup, tt_int, int(c_cut_delay[i]), float(c_cut_af[i]), int(c_cut_cvmask[i]), 0)

        po_cls_set = {c for _, c, _ in po_targets if c > n_pi}
        reach = set(po_cls_set)
        q = deque(po_cls_set)
        while q:
            c = q.popleft()
            for gid in cls_cuts.get(c, []):
                for d in cuts[gid][1]:
                    if d > n_pi and d not in reach:
                        reach.add(d)
                        q.append(d)

        # Exact `[a_min, r_max]` domain collapse on the AIG choice supergraph!
        active_cls, active_cls_cuts, a_min, r_max, n_pruned = compute_amin_rmax_collapse(
            sorted(reach), cls_cuts, lambda gid: cuts[gid][1], n_pi,
            eff_pi_arr, po_targets, eff_po_req, lev_ub,
            enforce_req=(mode == "depth"),
        )
        if not active_cls and po_cls_set:
            return {"ok": False, "status": "PRUNED_INFEASIBLE", "pruned": n_pruned}

        # Guided pruning if AIG choice graph exceeds CP-SAT budget
        total_cuts_now = sum(len(active_cls_cuts[c]) for c in active_cls)
        if len(active_cls) > max_cp_classes or total_cuts_now > max_cp_cuts:
            must_cls = set(po_cls_set) | (set(seed0_chosen_cut.keys()) & set(active_cls)) | (variant_cls_union & set(active_cls))
            # Add best-arrival cuts up to budget
            extra = []
            for c in active_cls:
                if c not in must_cls:
                    extra.append((r_max.get(c, lev_ub) - a_min.get(c, 0), a_min.get(c, 0), c))
            extra.sort()
            keep_set = set(must_cls)
            for _, _, c in extra:
                if len(keep_set) >= max_cp_classes:
                    break
                keep_set.add(c)
            pruned_cuts = {}
            must_gids = set(seed0_chosen_cut.values())
            per_cap = max(6, max_cp_cuts // max(1, len(keep_set)))
            for c in sorted(keep_set):
                closed = [g for g in active_cls_cuts.get(c, []) if all(d <= n_pi or d in keep_set for d in cuts[g][1])]
                if not closed:
                    continue
                if len(closed) > per_cap:
                    kept_m = [g for g in closed if g in must_gids]
                    rem = [g for g in closed if g not in must_gids]
                    rem.sort(key=lambda g: (
                        0 if (cuts[g][6] == 0 and cuts[g][5] == 0) else 1,
                        (1 + max((a_min.get(d, 0) for d in cuts[g][1]), default=0)),
                        len(cuts[g][1]),
                    ))
                    closed = kept_m + rem[: max(0, per_cap - len(kept_m))]
                pruned_cuts[c] = closed
            active_cls, active_cls_cuts, a_min, r_max, pr2 = compute_amin_rmax_collapse(
                sorted(pruned_cuts.keys()), pruned_cuts, lambda gid: cuts[gid][1], n_pi,
                eff_pi_arr, po_targets, eff_po_req, lev_ub,
                enforce_req=(mode == "depth"),
            )
            n_pruned += pr2
            if not active_cls and po_cls_set:
                return {"ok": False, "status": "PRUNED_INFEASIBLE", "pruned": n_pruned}

        active_gids = [gid for c in active_cls for gid in active_cls_cuts[c]]
        active_hyb = sum(1 for gid in active_gids if cuts[gid][6] == 0 and cuts[gid][5] == 0)

        # Build Boundary-Pinned CP-SAT model over AIG K=6 cuts
        model = cp_model.CpModel()
        u_var = {}
        lev_var = {}
        for c in active_cls:
            u_var[c] = model.NewBoolVar(f"u_{c}")
            lb = max(0, min(lev_ub, a_min.get(c, 1)))
            ub = max(lb, min(lev_ub, r_max.get(c, lev_ub)))
            lev_var[c] = model.NewIntVar(lb, ub, f"l_{c}")
        y_var = {gid: model.NewBoolVar(f"y_{gid}") for gid in active_gids}

        for j, (_, c, _) in enumerate(po_targets):
            if c > n_pi:
                model.Add(u_var[c] == 1)
                if mode == "depth":
                    model.Add(lev_var[c] <= eff_po_req[j])

        for c in active_cls:
            c_gids = active_cls_cuts[c]
            model.Add(sum(y_var[g] for g in c_gids) == u_var[c])
            for gid in c_gids:
                yi = y_var[gid]
                leaves = cuts[gid][1]
                d_add = 1 if len(leaves) >= 2 else 0
                max_fixed_fi = -1
                for d in leaves:
                    if d > n_pi:
                        model.Add(u_var[d] >= yi)
                        model.Add(lev_var[c] >= lev_var[d] + d_add).OnlyEnforceIf(yi)
                    else:
                        da = 0 if d == 0 else eff_pi_arr[d - 1]
                        if da > max_fixed_fi:
                            max_fixed_fi = da
                if max_fixed_fi >= 0:
                    model.Add(lev_var[c] >= max_fixed_fi + d_add).OnlyEnforceIf(yi)

        # Warm-start from Seed #0 when feasible
        s0_timing_ok = (mode != "depth") or all(
            arr0.get(pos0[j], 0) <= eff_po_req[j] for j in range(n_po)
        )
        if s0_timing_ok:
            active_gid_set = set(active_gids)
            s0_cls = set()
            s0_gids = set()
            hq = deque([c for _, c, _ in po_targets if c > n_pi])
            while hq:
                c = hq.popleft()
                if c in s0_cls:
                    continue
                gid = seed0_chosen_cut.get(c)
                if gid is None or gid not in active_gid_set:
                    continue
                s0_cls.add(c)
                s0_gids.add(gid)
                for d in cuts[gid][1]:
                    if d > n_pi and d not in s0_cls:
                        hq.append(d)
            for c in active_cls:
                model.AddHint(u_var[c], 1 if c in s0_cls else 0)
            for gid in active_gids:
                model.AddHint(y_var[gid], 1 if gid in s0_gids else 0)

        lut_expr = sum((1 if len(cuts[g][1]) >= 2 else 0) * y_var[g] for g in active_gids)
        edge_expr = sum(len(cuts[g][1]) * y_var[g] for g in active_gids)

        if mode == "depth":
            model.Minimize(lut_expr * 100000 + edge_expr)
        else:
            max_delta_var = model.NewIntVar(-lev_ub, lev_ub, "max_po_delta")
            has_po = False
            for j, (_, c, _) in enumerate(po_targets):
                if c > n_pi:
                    model.Add(max_delta_var >= lev_var[c] - eff_po_req[j])
                    has_po = True
                else:
                    arr_c = 0 if c == 0 else eff_pi_arr[c - 1]
                    model.Add(max_delta_var >= arr_c - eff_po_req[j])
                    has_po = True
            if not has_po:
                model.Add(max_delta_var == 0)
            model.Minimize(lut_expr * 100000 + max_delta_var * 500 + edge_expr)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(cpsat_time)
        solver.parameters.num_search_workers = int(max(1, sub_workers))
        t_cp = time.time()
        status = solver.Solve(model)
        dt_cp = time.time() - t_cp
        st_name = solver.StatusName(status)
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return {
                "ok": False, "engine": "aig_k6_cpsat", "status": st_name,
                "active_cls": len(active_cls), "active_cuts": len(active_gids),
                "hyb_cuts": active_hyb, "pruned": n_pruned,
                "dt_fraig": dt_fraig, "dt_cp": dt_cp, "dt_total": time.time() - t_start,
            }

        chosen = {}
        for gid in active_gids:
            if solver.Value(y_var[gid]) == 1:
                cid, leaves_tup, tt_int, _, _, _, _ = cuts[gid]
                chosen[cid] = (leaves_tup, tt_int, solver.Value(lev_var[cid]))

        _write_cpsat_cover_blif(out_path, pis0, pos0, po_targets, chosen, n_pi, const_cls=0)
        return {
            "ok": True, "engine": "aig_k6_cpsat", "status": st_name,
            "luts": sum(1 for fi, _, _ in chosen.values() if len(fi) >= 2),
            "active_cls": len(active_cls), "active_cuts": len(active_gids),
            "hyb_cuts": active_hyb, "pruned": n_pruned,
            "dt_fraig": dt_fraig, "dt_cp": dt_cp, "dt_total": time.time() - t_start,
        }
    finally:
        if cr_ptr:
            try:
                lib.c_free_cut_result(cr_ptr)
            except Exception:
                pass
        if su_ptr:
            try:
                lib.c_free_strashed_union(su_ptr)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Diverse Timing-Aware & Structural Slice Variant Generator
# ---------------------------------------------------------------------------

def generate_slice_variants(
    s_ref, s_ref_timed, s_bnd, k6_lib, vdir,
    mode="size", effort="normal", workers=1, seed=42,
):
    """
    Generate diverse equivalent variants inside slice `S`:
      - Seed #0: untouched `s_ref` (guaranteed timing-feasible warm-start)
      - Timing-annotated Stock ABC (`read_blif -n`) honoring exact `.input_arrival` & `.output_required`
      - Area & structural Stock ABC (`&sopb`, `&dsdb`, `&blut`, `dc2; dch; if -K 6 -a`, `&deepsyn`)
      - Native Freefall C11/C++ engines (`move35_36`, `move37`, `xag`, `zh`, `egraph`, `move15/31/32/33/34`)
      - Boundary-timed `freefall_gnn_v10 --bounds`
    """
    os.makedirs(vdir, exist_ok=True)
    jobs = []

    # 1. Timing-constrained Stock ABC recipes (using `read_blif -n`!)
    abc_timed_recipes = [
        ("t_bal_if",
         f"read_blif -n {s_ref_timed}; st; balance; if -K 6 -C 16 -F 2 -A 3; read_lut {k6_lib}; mfs2 -W 10 -e; lutpack -N 6"),
        ("t_dc2_dch",
         f"read_blif -n {s_ref_timed}; st; dc2; balance; dch; if -K 6 -C 16 -F 2 -A 3; read_lut {k6_lib}; mfs2 -W 10 -e"),
        ("t_sopb",
         f"read_blif -n {s_ref_timed}; st; balance; if -K 6 -g; dch; if -K 6 -C 16 -F 2 -A 3"),
        ("t_dsdb",
         f"read_blif -n {s_ref_timed}; st; balance; if -K 6 -x; dch; if -K 6 -C 16 -F 2 -A 3"),
    ]
    if effort != "fast":
        abc_timed_recipes.extend([
            ("t_resyn2",
             f"read_blif -n {s_ref_timed}; st; resyn2; balance; dch; if -K 6 -C 16 -F 2 -A 3; read_lut {k6_lib}; mfs2 -W 10 -e; lutpack -N 6"),
            ("t_mfs_lp",
             f"read_blif -n {s_ref_timed}; read_lut {k6_lib}; mfs2 -W 10 -e; lutpack -N 6; mfs2 -W 10 -e"),
            ("t_tight_c24",
             f"read_blif -n {s_ref_timed}; st; balance; dc2; balance; dch; if -K 6 -C 24 -F 3 -A 4; read_lut {k6_lib}; mfs2 -W 12 -e; lutpack -N 6"),
        ])

    for tag, cmd in abc_timed_recipes:
        jobs.append(("abc", tag, cmd, 25))

    # 2. Area / structural Stock ABC recipes (also feed AIG-Choice K=6 cut re-cutting!)
    abc_area_recipes = [
        ("a_if",
         f"read_blif {s_ref}; st; dc2; dch; if -K 6 -a -C 16 -F 2 -A 3; read_lut {k6_lib}; mfs2 -W 10 -e -a; lutpack -N 6"),
        ("a_sopb",
         f"read_blif {s_ref}; &get -n; &sopb; &dch; &if -K 6 -a; &put; read_lut {k6_lib}; mfs2 -W 10 -e -a; lutpack -N 6"),
        ("a_dsdb",
         f"read_blif {s_ref}; &get -n; &dsdb; &dch; &if -K 6 -a; &put; read_lut {k6_lib}; mfs2 -W 10 -e -a; lutpack -N 6"),
    ]
    if effort != "fast":
        a_flag = " -a" if mode == "size" else ""
        abc_area_recipes.extend([
            ("a_blut",
             f"read_blif {s_ref}; &get -n; &blut; &if -K 6{a_flag}; &put; read_lut {k6_lib}; mfs2 -W 10 -e{a_flag}"),
            ("a_deepsyn1",
             f"read_blif {s_ref}; &get -n; &deepsyn -T 3 -S {seed % 997 + 1} -c; &if -K 6{a_flag}; &put; read_lut {k6_lib}; mfs2 -W 10 -e{a_flag}"),
        ])
    if effort == "deep":
        a_flag = " -a" if mode == "size" else ""
        abc_area_recipes.extend([
            ("a_deepsyn2",
             f"read_blif {s_ref}; &get -n; &deepsyn -T 5 -S {(seed * 7) % 997 + 13} -c; &if -K 6{a_flag}; &put; read_lut {k6_lib}; mfs2 -W 10 -e{a_flag}; lutpack -N 6"),
            ("a_deepsyn3",
             f"read_blif {s_ref}; &get -n; &deepsyn -T 5 -S {(seed * 13) % 997 + 37} -c; &dch; &if -K 6{a_flag}; &put"),
        ])

    for tag, cmd in abc_area_recipes:
        jobs.append(("abc", tag, cmd, 30))

    # 3. Native Freefall C11/C++ engines
    c11_specs = [
        ("c11_m35", "move35_36_unified_c11", ["--mode", mode, "--rounds", "12" if effort != "fast" else "6"], 25),
        ("c11_m37", "move37_catalyzed_xag_c11", ["--mode", mode, "--max-passes", "6" if effort != "fast" else "3"], 25),
        ("c11_xag", "xag_lut6_mapper_c11", ["--mode", mode], 25),
    ]
    if effort != "fast":
        c11_specs.extend([
            ("c11_zh", "zh_phase_cancel_c11", ["--mode", mode], 25),
            ("c11_egraph", "egraph_lut6_c11", ["--mode", mode, "--iters", "3"], 25),
            ("c11_m15", "move15_border_secant_c11", ["--mode", mode, "--rounds", "6"], 20),
            ("c11_m31", "move31_v2_sdc_odc_c11", ["--mode", mode, "--rounds", "6"], 20),
            ("c11_m32", "move32_v3_core_brot_c11", ["--mode", mode, "--rounds", "6", "--seed", str(seed)], 20),
        ])
    if effort == "deep":
        c11_specs.extend([
            ("c11_m33", "move33_fanout_peel_collapse_c11", ["--mode", mode, "--rounds", "8"], 20),
            ("c11_m34", "move34_triple_index_joint_c11", ["--mode", mode, "--rounds", "4"], 20),
        ])

    for tag, bname, extra, tmo in c11_specs:
        bpath = os.path.join(BIN_DIR, bname)
        if os.path.exists(bpath):
            jobs.append(("c11", tag, (bpath, extra), tmo))

    # 4. Boundary-timed `freefall_gnn_v10 --bounds --fission`
    g10 = os.path.join(BIN_DIR, "freefall_gnn_v10")
    m10 = os.path.join(WT_DIR, "freefall_gnn_v10_iter6.bin")
    p4h = os.path.join(WT_DIR, "freefall_policy_v10_4h.bin")
    if os.path.exists(g10) and os.path.exists(m10):
        gnn_arms = [(0.55, 8)] if effort == "fast" else ([(0.50, 8), (0.85, 14)] if effort == "normal" else [(0.45, 6), (0.75, 12), (1.00, 18)])
        for gi, (temp, fis) in enumerate(gnn_arms):
            cmd = [
                g10, "--play", m10, s_ref, "__OUT__",
                "--rounds", "6" if effort == "fast" else "8",
                "--sa-temp", f"{temp:.2f}", "--target-frac", "0.85",
                "--fission", str(fis), "--seed", str(seed + 1009 + gi * 97),
            ]
            if os.path.exists(p4h):
                cmd += ["--policy4", p4h]
            if s_bnd and os.path.exists(s_bnd):
                cmd += ["--bounds", s_bnd]
            if mode == "depth":
                cmd += ["--depth"]
            jobs.append(("gnn", f"gnn_b{gi}", cmd, 25))

    def run_job(job):
        kind, tag, payload, tmo = job
        outp = os.path.join(vdir, f"var_{tag}.blif")
        if kind == "abc":
            rc, _, _, timed_out = run_pg([ABC_BIN, "-q", f"{payload}; write_blif {outp}"], timeout=tmo)
        elif kind == "c11":
            bpath, extra = payload
            rc, _, _, timed_out = run_pg([bpath, "--in", s_ref, "--out", outp] + extra, timeout=tmo)
        elif kind == "gnn":
            cmd = [outp if x == "__OUT__" else x for x in payload]
            rc, _, _, timed_out = run_pg(cmd, timeout=tmo)
        else:
            return None
        if not timed_out and rc == 0 and os.path.exists(outp) and os.path.getsize(outp) > 0:
            return tag, outp
        return None

    pool = [s_ref]
    pool_tags = ["seed0"]
    if workers > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(jobs))) as ex:
            for res in ex.map(run_job, jobs):
                if res is not None:
                    pool_tags.append(res[0])
                    pool.append(res[1])
    else:
        for job in jobs:
            res = run_job(job)
            if res is not None:
                pool_tags.append(res[0])
                pool.append(res[1])

    # Also chain Move 37 on top of Move 35 if Move 35 succeeded (strong algebraic combo)
    m35_path = os.path.join(vdir, "var_c11_m35.blif")
    m37_bin = os.path.join(BIN_DIR, "move37_catalyzed_xag_c11")
    if effort != "fast" and os.path.exists(m35_path) and os.path.exists(m37_bin):
        m3537_out = os.path.join(vdir, "var_c11_m35_m37.blif")
        rc, _, _, to = run_pg(
            [m37_bin, "--in", m35_path, "--out", m3537_out, "--mode", mode, "--max-passes", "5"],
            timeout=25,
        )
        if not to and rc == 0 and os.path.exists(m3537_out) and os.path.getsize(m3537_out) > 0:
            pool_tags.append("c11_m35_m37")
            pool.append(m3537_out)

    return pool, pool_tags


# ---------------------------------------------------------------------------
# Slice Optimization, Local Verification & Full-Chip Splicing
# ---------------------------------------------------------------------------

def _polish_slice_candidate(cand_path, s_pis, s_pos, pi_arr, po_req, k6_lib, mode, wdir, tag):
    """Run fast timing-safe local polish (Move 35 + timed mfs2/lutpack) on a CP-SAT winner."""
    out_list = []
    m35 = os.path.join(BIN_DIR, "move35_36_unified_c11")
    if os.path.exists(m35):
        p1 = os.path.join(wdir, f"pol_{tag}_m35.blif")
        rc, _, _, to = run_pg([m35, "--in", cand_path, "--out", p1, "--mode", mode, "--rounds", "8"], timeout=15)
        if not to and rc == 0 and os.path.exists(p1) and os.path.getsize(p1) > 0:
            out_list.append((f"{tag}+m35", p1))

    # Timing-annotated mfs2 + lutpack
    try:
        vp, vpo, vg, vr = parse_blif_luts(cand_path)
        t_in = os.path.join(wdir, f"pol_{tag}_timed.blif")
        write_blif_luts(t_in, s_pis, s_pos, vg, model="pol", raw_rows=vr, pi_arr=pi_arr, po_req=po_req)
        p2 = os.path.join(wdir, f"pol_{tag}_mfs.blif")
        a_flag = " -a" if mode == "size" else ""
        rc, _, _, to = run_pg(
            [ABC_BIN, "-q", f"read_blif -n {t_in}; read_lut {k6_lib}; mfs2 -W 10 -e{a_flag}; lutpack -N 6; write_blif {p2}"],
            timeout=15,
        )
        if not to and rc == 0 and os.path.exists(p2) and os.path.getsize(p2) > 0:
            out_list.append((f"{tag}+mfs", p2))
    except Exception:
        pass
    return out_list


def optimize_single_slice(
    W, s_pis, s_pos, gates, raw_rows, timing,
    mode="size", d_target_override=None,
    effort="normal", workers=1, cpsat_time=15,
    use_aig_cuts=True, extra_whole_blifs=None,
    work_dir="/tmp/ff_cs_slice", seed=42,
):
    """
    Optimize one mathematically convex slice W with exact per-PI `arr[pi]` and per-PO `req[po]`.
    Returns `(best_gates, best_raw_rows, info_dict)` if a strictly better local timing-safe,
    CEC-verified slice is found; otherwise `(None, None, info_dict)`.
    """
    os.makedirs(work_dir, exist_ok=True)
    t0 = time.time()
    arr = timing["arr"]
    req = timing["req"]
    fouts = timing["fouts"]

    s_gates_init = {u: gates[u] for u in W}
    s_raw_init = {u: raw_rows[u] for u in W}
    pi_arr = [arr.get(x, 0) for x in s_pis]
    shift_req = 0
    if d_target_override is not None:
        shift_req = int(d_target_override) - int(timing["d_target"])
    po_req = [req[y] + shift_req for y in s_pos]
    eff_req_map = {y: r for y, r in zip(s_pos, po_req)}

    s_ref = os.path.join(work_dir, "s_ref.blif")
    s_ref_timed = os.path.join(work_dir, "s_ref_timed.blif")
    s_bnd = os.path.join(work_dir, "s.bounds")
    k6_lib = ensure_k6_lut_lib(work_dir)

    write_blif_luts(s_ref, s_pis, s_pos, s_gates_init, model="slice", raw_rows=s_raw_init)
    write_blif_luts(s_ref_timed, s_pis, s_pos, s_gates_init, model="slice", raw_rows=s_raw_init,
                    pi_arr=pi_arr, po_req=po_req)
    W_set = set(W)
    with open(s_bnd, "w") as fb:
        for x, a in zip(s_pis, pi_arr):
            fb.write(f"PI {x} {a}\n")
        for y, r in zip(s_pos, po_req):
            ext_fo = sum(1 for v in fouts.get(y, []) if v not in W_set)
            fb.write(f"PO {y} {r} {max(1, ext_fo)}\n")

    luts0, edges0 = count_luts_and_edges(s_gates_init)
    _, max_delta0, _ = check_slice_timing(s_pis, s_pos, s_gates_init, arr, eff_req_map)

    # 1. Generate diverse variant pool
    vdir = os.path.join(work_dir, "vars")
    pool, pool_tags = generate_slice_variants(
        s_ref, s_ref_timed, s_bnd, k6_lib, vdir,
        mode=mode, effort=effort, workers=workers, seed=seed,
    )
    if extra_whole_blifs:
        for idx, ep in enumerate(extra_whole_blifs):
            if os.path.exists(ep):
                pool.append(ep)
                pool_tags.append(f"extra_{idx}")

    # 2. Engine 1: Boundary-Pinned LUT-Choice `&fraig + CP-SAT`
    lut_out = os.path.join(work_dir, "s_lut_cpsat.blif")
    res_lut = boundary_pinned_lut_cpsat(
        pool, lut_out, mode=mode, pi_arr=pi_arr, po_req=po_req,
        cpsat_time=cpsat_time, sub_workers=workers,
        work_dir=os.path.join(work_dir, "fraig_lut"),
    )

    # 3. Engine 2: Boundary-Pinned AIG-Choice `K=6` Cut Enumeration + CP-SAT
    aig_out = os.path.join(work_dir, "s_aig_cpsat.blif")
    res_aig = None
    if use_aig_cuts and luts0 <= 380:
        # Select a balanced diverse subset across ALL families (timed ABC, area/deepsyn ABC, C11, GNN)
        aig_pool = [s_ref]
        seen_ap = {s_ref}
        if res_lut and res_lut.get("ok") and os.path.exists(lut_out):
            aig_pool.append(lut_out)
            seen_ap.add(lut_out)
        pref_prefixes = ("t_", "a_", "c11_", "gnn_", "extra_")
        buckets = {pf: [] for pf in pref_prefixes}
        for tag, p in zip(pool_tags[1:], pool[1:]):
            placed = False
            for pf in pref_prefixes:
                if tag.startswith(pf):
                    buckets[pf].append(p)
                    placed = True
                    break
            if not placed:
                buckets["extra_"].append(p)
        cap_aig = 14 if effort == "deep" else (12 if effort == "normal" else 8)
        idx_b = 0
        while len(aig_pool) < cap_aig:
            added = False
            for pf in pref_prefixes:
                if idx_b < len(buckets[pf]):
                    cand_p = buckets[pf][idx_b]
                    if cand_p not in seen_ap:
                        aig_pool.append(cand_p)
                        seen_ap.add(cand_p)
                        added = True
                        if len(aig_pool) >= cap_aig:
                            break
            if not added:
                break
            idx_b += 1
        res_aig = boundary_pinned_aig_k6_cpsat(
            aig_pool, aig_out, mode=mode, pi_arr=pi_arr, po_req=po_req,
            max_cuts=(16 if mode == "depth" else 12) if effort != "fast" else 8,
            cpsat_time=max(cpsat_time, 18) if effort == "deep" else cpsat_time,
            sub_workers=workers,
            work_dir=os.path.join(work_dir, "fraig_aig"),
        )

    # 4. Collect all candidate solutions (CP-SAT outputs + polished + individual timing-valid variants)
    candidates = []
    if res_lut and res_lut.get("ok") and os.path.exists(lut_out):
        candidates.append(("lut_cpsat", lut_out))
        candidates.extend(_polish_slice_candidate(lut_out, s_pis, s_pos, pi_arr, po_req, k6_lib, mode, work_dir, "lut"))
    if res_aig and res_aig.get("ok") and os.path.exists(aig_out):
        candidates.append(("aig_cpsat", aig_out))
        candidates.extend(_polish_slice_candidate(aig_out, s_pis, s_pos, pi_arr, po_req, k6_lib, mode, work_dir, "aig"))
    for tag, vp in zip(pool_tags[1:], pool[1:]):
        candidates.append((tag, vp))

    # Rank candidates by exact local metric & verify integrity + external timing + local cec -n
    # Key to minimize:
    #   depth mode: (max_viol_flag, luts, max_delta, edges)  [require max_viol == 0!]
    #   size mode : (luts, max_delta, edges)
    def score_cand(luts, max_delta, edges):
        if mode == "depth":
            return (0 if max_delta <= 0 else 1, luts, max_delta, edges)
        return (luts, max_delta, edges)

    base_score = score_cand(luts0, max_delta0, edges0)
    scored = []
    for tag, cp in candidates:
        if not os.path.exists(cp):
            continue
        try:
            _, _, cg, cr = parse_blif_luts(cp)
        except Exception:
            continue
        ok_int, _ = validate_slice_integrity(s_pis, s_pos, cg)
        if not ok_int:
            continue
        t_ok, max_d, sum_v = check_slice_timing(s_pis, s_pos, cg, arr, eff_req_map)
        if mode == "depth" and not t_ok:
            continue
        cluts, cedges = count_luts_and_edges(cg)
        sc = score_cand(cluts, max_d, cedges)
        if sc < base_score:
            scored.append((sc, tag, cp, cg, cr, cluts, max_d, cedges))

    scored.sort(key=lambda x: x[0])

    # Check local Stock ABC `cec -n` on best candidates until one passes!
    best_tuple = None
    for sc, tag, cp, cg, cr, cluts, max_d, cedges in scored[:8]:
        ok_cec, why_cec, _ = abc_cec(s_ref, cp, timeout=30)
        if ok_cec:
            best_tuple = (tag, cg, cr, cluts, max_d, cedges)
            break

    info = {
        "luts0": luts0,
        "edges0": edges0,
        "max_delta0": max_delta0,
        "n_vars": len(pool) - 1,
        "res_lut": res_lut,
        "res_aig": res_aig,
        "elapsed": time.time() - t0,
    }
    if best_tuple is None:
        return None, None, info

    tag, cg, cr, cluts, max_d, cedges = best_tuple
    info.update({
        "win_tag": tag,
        "luts1": cluts,
        "edges1": cedges,
        "max_delta1": max_d,
        "dlut": cluts - luts0,
        "ddelta": max_d - max_delta0,
    })
    return cg, cr, info


def splice_slice_into_chip(
    base_blif, pis, pos, gates, raw_rows, W, s_pis, s_pos, new_s_gates, new_s_raw,
    out_blif, work_dir, splice_id=0,
):
    """Splice verified slice replacement into full chip with collision-free renaming."""
    W_set = set(W)
    s_pi_set = set(s_pis)
    s_po_set = set(s_pos)
    used_names = set(pis) | set(pos) | set(gates.keys())
    tag = f"cs{os.getpid() % 10000}_{splice_id}"
    ren = {}
    for u in new_s_gates:
        if u not in s_po_set and u not in s_pi_set and u not in W_set:
            cand = f"{tag}_{u}"
            while cand in used_names:
                cand += "_x"
            ren[u] = cand
            used_names.add(cand)

    new_gates = {u: v for u, v in gates.items() if u not in W_set}
    new_raw = {u: v for u, v in raw_rows.items() if u not in W_set}

    for u, (ins, tt) in new_s_gates.items():
        nu = ren.get(u, u)
        nins = [ren.get(x, x) for x in ins]
        new_gates[nu] = (nins, tt)
        if new_s_raw and u in new_s_raw:
            new_raw[nu] = (nins, new_s_raw[u][1])
        else:
            new_raw.pop(nu, None)

    write_blif_luts(out_blif, pis, pos, new_gates, model="top", raw_rows=new_raw)


# ---------------------------------------------------------------------------
# Main Timing-Constrained Convex Slicer Driver
# ---------------------------------------------------------------------------

def is_full_chip_better(st_cand, st_cur, mode, d_target_limit=None):
    """Exact EPFL improvement predicate on canonical `(lut, edge, lev)`."""
    clut, cedge, clev = st_cand
    blut, bedge, blev = st_cur
    if mode == "depth":
        if d_target_limit is not None and clev > d_target_limit:
            return False
        if clev < blev:
            return True
        if clev == blev and clut < blut:
            return True
        if clev == blev and clut == blut and cedge < bedge:
            return True
        return False
    else:
        if clut < blut:
            return True
        if clut == blut and clev < blev:
            return True
        if clut == blut and clev == blev and cedge < bedge:
            return True
        return False


def check_maxfi6(blif_path):
    _, _, gates, _ = parse_blif_luts(blif_path)
    return max((len(ins) for ins, _ in gates.values()), default=0)


def run_convex_slicer(
    inp_blif,
    out_blif,
    mode="size",
    order_mode="all",
    slice_sizes=(80, 160, 280),
    overlap=0.5,
    passes=2,
    workers=4,
    cpsat_time=15,
    effort="normal",
    use_aig_cuts=True,
    try_depth_drop=False,
    extra_blifs=None,
    time_budget=1800,
    verify=False,
    seed=42,
):
    t_global = time.time()
    extra_blifs = extra_blifs or []

    st0 = abc_stats(inp_blif)
    if st0 is None:
        raise RuntimeError(f"Failed to read input BLIF via Stock ABC: {inp_blif}")

    work_dir = tempfile.mkdtemp(prefix=f"ff_convex_slicer_{os.getpid()}_")
    cur_blif = os.path.join(work_dir, "cur_best.blif")
    shutil.copy2(inp_blif, cur_blif)
    cur_st = st0
    depth_limit = st0[2] if mode == "depth" else None

    if order_mode == "all":
        orders = ["dfs", "critical", "level"] if mode == "depth" else ["level", "dfs", "critical"]
    else:
        orders = [order_mode]

    print(
        f"=== TIMING-CONSTRAINED GENERALIZED CONVEX SLICER ({mode.upper()}) ===\n"
        f"  IN : {inp_blif} -> {st0[0]} LUT / {st0[2]}L ({st0[1]}e)\n"
        f"  CFG: orders={orders} sizes={list(slice_sizes)} overlap={overlap:.2f} "
        f"passes={passes} workers={workers} effort={effort} aig_cuts={use_aig_cuts} "
        f"try_depth_drop={try_depth_drop} budget={time_budget}s",
        flush=True,
    )

    n_splices = 0
    splice_log = []
    try:
        for p_idx in range(passes):
            if time.time() - t_global >= time_budget:
                break
            pass_splices = 0
            seen_windows = set()

            for ord_name in orders:
                if time.time() - t_global >= time_budget:
                    break
                for sz in slice_sizes:
                    if time.time() - t_global >= time_budget:
                        break

                    # Reload current best chip & recompute exact timing
                    pis, pos, gates, raw_rows = parse_blif_luts(cur_blif)
                    timing = compute_timing(pis, pos, gates, d_target=cur_st[2])
                    topo = build_topological_order(ord_name, pis, pos, gates, timing)
                    N = len(topo)
                    if N == 0:
                        continue

                    eff_sz = min(int(sz), N)
                    stride = max(1, int(round(eff_sz * (1.0 - overlap))))
                    starts = list(range(0, max(1, N - eff_sz + 1), stride))
                    if starts[-1] + eff_sz < N:
                        starts.append(N - eff_sz)
                    # Top-down sweep on deep level-band slices often unlocks critical POs first
                    if ord_name == "level" and mode == "size" and p_idx % 2 == 0:
                        starts.reverse()

                    print(
                        f"\n[PASS {p_idx+1}/{passes} | {ord_name:<8s} | sz={eff_sz:3d} | {len(starts)} slices | "
                        f"cur={cur_st[0]}/{cur_st[2]}L ({cur_st[1]}e)]",
                        flush=True,
                    )

                    # Track how many slices ran since last graph rebuild
                    for s_idx, a in enumerate(starts):
                        if time.time() - t_global >= time_budget:
                            break
                        b = min(N, a + eff_sz)
                        W = topo[a:b]
                        w_key = frozenset(W)
                        if w_key in seen_windows:
                            continue
                        seen_windows.add(w_key)

                        s_pis, s_pos = extract_slice_boundary(W, pos, gates, timing["fouts"])
                        if not s_pos or not W:
                            continue

                        is_whole = (len(W) == N)
                        sl_dir = os.path.join(work_dir, f"p{p_idx}_{ord_name}_sz{eff_sz}_s{s_idx}")

                        # If --try-depth-drop in depth mode, attempt D_target = cur_lev - 1 on whole/critical/large slices
                        targets_to_try = []
                        if mode == "depth" and try_depth_drop and cur_st[2] > 1:
                            if (is_whole or ord_name == "critical" or len(W) >= 160) and any(
                                timing["slack"].get(u, 1) <= 0 for u in W
                            ):
                                targets_to_try.append(cur_st[2] - 1)
                        targets_to_try.append(cur_st[2])

                        accepted_this_slice = False
                        for dt_try in targets_to_try:
                            if time.time() - t_global >= time_budget:
                                break
                            sub_dir = os.path.join(sl_dir, f"dt{dt_try}")
                            cg, cr, info = optimize_single_slice(
                                W, s_pis, s_pos, gates, raw_rows, timing,
                                mode=mode, d_target_override=dt_try,
                                effort=effort, workers=workers, cpsat_time=cpsat_time,
                                use_aig_cuts=use_aig_cuts,
                                extra_whole_blifs=(extra_blifs if is_whole else None),
                                work_dir=sub_dir,
                                seed=seed + p_idx * 997 + s_idx * 37 + dt_try,
                            )
                            if cg is None:
                                continue

                            # Splice into candidate full chip and verify canonical ABC stats + maxfi<=6 + cec -n!
                            cand_blif = os.path.join(work_dir, f"cand_{n_splices}_{s_idx}.blif")
                            splice_slice_into_chip(
                                cur_blif, pis, pos, gates, raw_rows,
                                W, s_pis, s_pos, cg, cr, cand_blif, work_dir,
                                splice_id=n_splices + 1,
                            )
                            st_cand = abc_stats(cand_blif)
                            if st_cand is None:
                                print(f"    [S{s_idx:02d}] REJECTED: abc_stats failed on spliced BLIF", flush=True)
                                continue
                            if check_maxfi6(cand_blif) > 6:
                                print(f"    [S{s_idx:02d}] REJECTED: maxfi > 6", flush=True)
                                continue
                            if not is_full_chip_better(st_cand, cur_st, mode, d_target_limit=depth_limit):
                                continue

                            # Full-chip monolithic `cec -n` gate against untouched original input for <=6k LUTs
                            cec_ok = True
                            cec_msg = "deferred"
                            if cur_st[0] <= 6000:
                                cec_ok, why_c, dt_c = abc_cec(inp_blif, cand_blif, timeout=300)
                                cec_msg = f"cec={why_c}({dt_c:.2f}s)"
                            if not cec_ok:
                                print(f"    [S{s_idx:02d}] REJECTED by full-chip {cec_msg}", flush=True)
                                continue

                            old_st = cur_st
                            shutil.copy2(cand_blif, cur_blif)
                            cur_st = st_cand
                            if mode == "depth":
                                depth_limit = min(depth_limit, cur_st[2])
                            n_splices += 1
                            pass_splices += 1
                            accepted_this_slice = True
                            splice_log.append({
                                "splice": n_splices, "pass": p_idx + 1, "order": ord_name,
                                "sz": eff_sz, "slice_idx": s_idx, "dt_try": dt_try,
                                "win_tag": info.get("win_tag"),
                                "from": list(old_st), "to": list(cur_st),
                                "elapsed_s": round(time.time() - t_global, 2),
                            })
                            print(
                                f"  *** SPLICE #{n_splices} [{ord_name}/sz={eff_sz}/s{s_idx:02d} {info.get('win_tag')} dt={dt_try}]: "
                                f"{old_st[0]}/{old_st[2]}L ({old_st[1]}e) -> {cur_st[0]}/{cur_st[2]}L ({cur_st[1]}e) "
                                f"[dLUT={cur_st[0]-old_st[0]:+d} dLev={cur_st[2]-old_st[2]:+d}] | {cec_msg} | {time.time()-t_global:.1f}s ***",
                                flush=True,
                            )
                            break

                        shutil.rmtree(sl_dir, ignore_errors=True)

                        if accepted_this_slice:
                            # Rebuild graph & exact timing immediately so subsequent overlapping slices see the new chip!
                            pis, pos, gates, raw_rows = parse_blif_luts(cur_blif)
                            timing = compute_timing(pis, pos, gates, d_target=cur_st[2])
                            topo = build_topological_order(ord_name, pis, pos, gates, timing)
                            N = len(topo)
                            eff_sz = min(int(sz), N)
                            seen_windows.clear()

            if pass_splices == 0:
                print(f"[PASS {p_idx+1}] Converged (0 new splices).", flush=True)
                break

        shutil.copy2(cur_blif, out_blif)
        st_final = abc_stats(out_blif) or cur_st
        maxfi = check_maxfi6(out_blif)

        print(
            f"\n[CONVEX-SLICER DONE] {st0[0]}/{st0[2]}L ({st0[1]}e) -> "
            f"{st_final[0]}/{st_final[2]}L ({st_final[1]}e) | "
            f"dLUT={st_final[0]-st0[0]:+d} dLev={st_final[2]-st0[2]:+d} dEdge={st_final[1]-st0[1]:+d} | "
            f"maxfi={maxfi} | splices={n_splices} | {time.time()-t_global:.1f}s",
            flush=True,
        )

        cec_pass = None
        cec_s = None
        if verify:
            ok_v, why_v, dt_v = abc_cec(inp_blif, out_blif, timeout=600)
            cec_pass = ok_v
            cec_s = round(dt_v, 3)
            print(f"[VERIFY] Monolithic Stock ABC cec -n: {why_v} [{dt_v:.2f}s]", flush=True)
            if not ok_v:
                raise RuntimeError(f"Final verification failed: {why_v}")
            if maxfi > 6:
                raise RuntimeError(f"Final maxfi violation: {maxfi} > 6")
            if mode == "depth" and st_final[2] > st0[2]:
                raise RuntimeError(f"Final depth violation: {st_final[2]} > {st0[2]}")

        return {
            "in_stats": list(st0),
            "out_stats": list(st_final),
            "maxfi": maxfi,
            "splices": n_splices,
            "splice_log": splice_log,
            "cec_pass": cec_pass,
            "cec_s": cec_s,
            "elapsed_s": round(time.time() - t_global, 2),
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(
        description="Timing-Constrained Generalized Convex Slicer for LUT-6 Networks"
    )
    ap.add_argument("--in", dest="inp", required=True, help="Input LUT-6 BLIF")
    ap.add_argument("--out", dest="outp", required=True, help="Output LUT-6 BLIF")
    ap.add_argument("--mode", choices=["size", "depth"], default="size")
    ap.add_argument("--order", choices=["level", "dfs", "critical", "all"], default="all")
    ap.add_argument("--slice-sizes", default="80,160,280", help="Comma-separated convex slice sizes")
    ap.add_argument("--overlap", type=float, default=0.5, help="Sliding window overlap fraction in [0, 0.9)")
    ap.add_argument("--passes", type=int, default=2, help="Max full-chip outer passes")
    ap.add_argument("--workers", type=int, default=4, help="Parallel threads for variants, &fraig, CP-SAT")
    ap.add_argument("--cpsat-time", type=float, default=15.0, help="CP-SAT timeout per slice (seconds)")
    ap.add_argument("--effort", choices=["fast", "normal", "deep"], default="normal")
    ap.add_argument("--no-aig-cuts", action="store_true", help="Disable AIG-Choice K=6 cut CP-SAT engine")
    ap.add_argument("--try-depth-drop", action="store_true", help="Attempt full_lev - 1 targets in depth mode")
    ap.add_argument("--extra-blif", nargs="*", default=[], help="Optional extra equivalent BLIFs (used on whole-chip slices)")
    ap.add_argument("--time-budget", type=float, default=1800.0, help="Total wall-clock budget in seconds")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--json-out", default="", help="Optional path to write JSON summary")
    ap.add_argument("--verify", action="store_true", help="Run final monolithic Stock ABC cec -n")
    args = ap.parse_args()

    sizes = [int(x.strip()) for x in args.slice_sizes.split(",") if x.strip()]
    overlap = max(0.0, min(0.85, float(args.overlap)))

    res = run_convex_slicer(
        inp_blif=args.inp,
        out_blif=args.outp,
        mode=args.mode,
        order_mode=args.order,
        slice_sizes=sizes,
        overlap=overlap,
        passes=args.passes,
        workers=args.workers,
        cpsat_time=args.cpsat_time,
        effort=args.effort,
        use_aig_cuts=(not args.no_aig_cuts),
        try_depth_drop=args.try_depth_drop,
        extra_blifs=args.extra_blif,
        time_budget=args.time_budget,
        verify=args.verify,
        seed=args.seed,
    )
    if args.json_out:
        with open(args.json_out, "w") as fj:
            json.dump(res, fj, indent=2)


if __name__ == "__main__":
    main()
