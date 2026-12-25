#!/usr/bin/env python3
"""
T2.3 — Localized Side-Exit-Preserving Window Unmap -> AIG/DSD/SOP/MFS2 -> Exact-Arrival LUT-6 Remap!
Carves bounded connected subcircuits W (15..160 LUTs) inside a saturated LUT-6 netlist,
exposing EVERY node in W that has any fanout outside W (or is a PO) as a window PO
(so every non-PO node of W is 100% exclusively owned by W!).
Attacks W with an aggressive ABC multi-level AIG/DSD/SOP/dch/mfs2/if-K6 portfolio
using exact .input_arrival times; accepts ONLY rewrites with:
  1. Strict LUT reduction (new_luts < old_luts),
  2. Strict per-output Theorem 7 arrival invariant in depth mode (new_arr[o] <= old_arr[o] for ALL o in win_pos),
  3. 100% local Stock ABC `cec -n win_in win_out` PASS!
Commits accepted windows non-overlappingly per round and runs FULL-CIRCUIT Stock ABC `cec -n` at the end!
"""
import collections
import os
import re
import shutil
import subprocess
import sys
import time

sys.setrecursionlimit(500000)
ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"
PATCH = "/Users/agent/atg_lab/poly_lut_lab/milestone_v1/scripts/patch_preserve_blif.py"


def parse_blif(path):
    model = "top"
    pis, pos = [], []
    lut_order, lut_ins, lut_body = [], {}, {}
    cur, in_exdc = None, False
    with open(path) as f:
        raw = f.readlines()
    lines, buf = [], ""
    for ln in raw:
        if ln.endswith("\\\n"):
            buf += ln[:-2] + " "
        else:
            lines.append(buf + ln); buf = ""
    if buf:
        lines.append(buf)
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("."):
            if s.startswith(".exdc"): in_exdc = True; cur = None; continue
            if in_exdc: continue
            if s.startswith(".model"):
                t = s.split(); model = t[1] if len(t) > 1 else "top"; cur = None
            elif s.startswith(".inputs"): pis.extend(s.split()[1:]); cur = None
            elif s.startswith(".outputs"): pos.extend(s.split()[1:]); cur = None
            elif s.startswith(".names"):
                t = s.split()[1:]; out = t[-1]
                if out not in lut_ins: lut_order.append(out)
                lut_ins[out] = t[:-1]; lut_body[out] = []; cur = out
            elif s.startswith(".end"): break
            else: cur = None
        elif not in_exdc and cur is not None:
            lut_body[cur].append(s)
    return model, pis, pos, lut_order, lut_ins, lut_body


def is_buf_or_const(u, lut_ins, lut_body):
    ins = lut_ins.get(u)
    if ins is None or len(ins) == 0:
        return True
    return len(ins) == 1 and lut_body[u] == ["1 1"]


def build_graph(pos, lut_order, lut_ins, lut_body):
    arr = {}
    fo = collections.defaultdict(list)
    for u in lut_order:
        for w in lut_ins[u]:
            fo[w].append(u)
    def get_a(u):
        if u in arr: return arr[u]
        if u not in lut_ins: arr[u] = 0; return 0
        ma = max((get_a(w) for w in lut_ins[u]), default=0)
        a = ma if is_buf_or_const(u, lut_ins, lut_body) else ma + 1
        arr[u] = a; return a
    for p in pos: get_a(p)
    for u in lut_order: get_a(u)
    ml = max((arr.get(p, 0) for p in pos), default=0)
    return ml, arr, fo


def carve_mffc_window(seed, lut_ins, lut_body, fo, po_set, target_sz=60):
    """Grow a connected window W starting from seed by greedily pulling in fanin LUTs
    whose fanouts are mostly ALREADY inside W (minimizing side-exits -> maximizing exclusive MFFC mass!)."""
    W = {seed}
    # Start by pulling seed's immediate MFFC (nodes whose fanouts are all in W)
    changed = True
    while changed and len(W) < target_sz:
        changed = False
        # Candidate fanins of W
        cands = []
        for u in list(W):
            for w in lut_ins.get(u, []):
                if w in W or w not in lut_ins or is_buf_or_const(w, lut_ins, lut_body):
                    continue
                # Count external fanouts of w (outside W)
                ext = sum(1 for v in fo[w] if v not in W) + (1 if w in po_set else 0)
                cands.append((ext, -len(lut_ins[w]), w))
        if not cands:
            break
        cands.sort()
        best_ext, _, bw = cands[0]
        if best_ext <= 2 or len(W) < 16:
            W.add(bw)
            changed = True
            # Also greedily pull any fanout of bw whose inputs are mostly in W (captures diamonds / fo==2-3 stars!)
            if best_ext > 0 and len(W) < target_sz:
                for v in fo[bw]:
                    if v not in W and v in lut_ins and not is_buf_or_const(v, lut_ins, lut_body):
                        in_W = sum(1 for x in lut_ins[v] if x in W)
                        if in_W >= 2 and len(W) < target_sz:
                            W.add(v)
        else:
            break

    # Compute exact side-exit POs and external PIs of W
    win_pos = []
    for u in W:
        if u in po_set or any(v not in W for v in fo[u]):
            win_pos.append(u)
    win_pis_set = set()
    for u in W:
        for w in lut_ins[u]:
            if w not in W:
                win_pis_set.add(w)
    # Remove any window node that can't reach win_pos (cleanliness)
    reach = set(win_pos)
    q = list(win_pos)
    while q:
        u = q.pop()
        for w in lut_ins.get(u, []):
            if w in W and w not in reach:
                reach.add(w); q.append(w)
    W = reach
    win_pis = sorted(w for u in W for w in lut_ins[u] if w not in W)
    win_pis = sorted(set(win_pis))
    # Recompute win_pos sorted deterministically
    win_pos = sorted(u for u in W if (u in po_set or any(v not in W for v in fo[u])))
    # Check acyclicity: no win_pi may depend on any win_po! (guaranteed if W is convex; verify via quick bounded check!)
    return W, win_pis, win_pos


def check_convex(W, win_pis, lut_ins, arr):
    """A window W is guaranteed cycle-free to replace iff no wire in win_pis is reachable from W.
    Fast exact check: any pi with arr[pi] <= min_{u in W} arr[u] cannot depend on W; for others, bounded DFS."""
    min_a = min(arr.get(u, 0) for u in W)
    suspects = [p for p in win_pis if arr.get(p, 0) > min_a and p in lut_ins]
    if not suspects:
        return True
    vis = set()
    stk = list(suspects)
    while stk:
        u = stk.pop()
        if u in W:
            return False
        if u in vis or arr.get(u, 0) <= min_a:
            continue
        vis.add(u)
        for w in lut_ins.get(u, []):
            if w not in vis:
                stk.append(w)
    return True


def eval_win(blif_path, orig_pis, orig_pos, orig_arr):
    _, w_pis, w_pos, w_order, w_ins, w_body = parse_blif(blif_path)
    if len(w_pis) != len(orig_pis) or len(w_pos) != len(orig_pos):
        return None
    arr = {wp: orig_arr.get(op, 0) for wp, op in zip(w_pis, orig_pis)}
    def get_a(u):
        if u in arr: return arr[u]
        if u not in w_ins: arr[u] = 0; return 0
        ma = max((get_a(w) for w in w_ins[u]), default=0)
        a = ma if is_buf_or_const(u, w_ins, w_body) else ma + 1
        arr[u] = a; return a
    out_arr = {op: get_a(wp) for wp, op in zip(w_pos, orig_pos)}
    real_luts = sum(1 for u in w_order if not is_buf_or_const(u, w_ins, w_body))
    return real_luts, out_arr, (w_pis, w_pos, w_order, w_ins, w_body)


def write_win_blif(path, win_pis, win_pos, win_nodes, lut_ins, lut_body, arr):
    base_a = min((arr.get(p, 0) for p in win_pis), default=0)
    with open(path, "w") as f:
        f.write(".model win\n.inputs " + " ".join(win_pis) + "\n.outputs " + " ".join(win_pos) + "\n")
        for p in win_pis:
            rel = max(0, arr.get(p, 0) - base_a)
            f.write(f".input_arrival {p} {rel}.0 {rel}.0\n")
        for u in win_nodes:
            f.write(".names " + " ".join(lut_ins[u]) + " " + u + "\n")
            for b in lut_body[u]:
                f.write(b + "\n")
        f.write(".end\n")


def abc_score(blif):
    r = subprocess.run([ABC, "-q", f"read_blif {blif}; &get -m; &ps"], capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if "Mapping (K=6)" in ln:
            clean = re.sub(r"\x1b\[[0-9;]*m", "", ln)
            m = re.search(r"lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)", clean)
            if m:
                return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return (999999, 999999, 999999)


def run_mffc_resynth(name, in_blif, out_blif, mode="size", max_wins=120, target_sz=65, tmp_dir="tranche2_eval/t2_mffc_tmp"):
    os.makedirs(tmp_dir, exist_ok=True)
    t0 = time.time()
    model, pis, pos, lut_order, lut_ins, lut_body = parse_blif(in_blif)
    po_set = set(pos)
    ml, arr, fo = build_graph(pos, lut_order, lut_ins, lut_body)
    init_sc = abc_score(in_blif)

    # Recipes tailored for Size vs Depth!
    if mode == "depth":
        recipes = [
            ("dch_if6_a",    "strash; resyn2; dch; if -K 6 -a; mfs2; write_blif {out}"),
            ("synch2_if6_a", "strash; &get; &synch2; &if -K 6 -a; &put; mfs2; write_blif {out}"),
            ("dsdb_if6_a",   "strash; &get; &dsdb; &dch; &if -K 6 -a; &put; mfs2; write_blif {out}"),
            ("mfs2_if6",     "mfs2; strash; dch; if -K 6; mfs2; write_blif {out}"),
        ]
    else:
        recipes = [
            ("mfs2_dch_if6", "mfs2; strash; resyn2; dch -f; if -K 6 -a; mfs2; write_blif {out}"),
            ("synch2_mfs2",  "strash; &get; &synch2; &if -K 6 -a; &put; mfs2; write_blif {out}"),
            ("dsdb_if6_a",   "strash; &get; &dsdb; &synch2; &if -K 6 -a; &put; mfs2; write_blif {out}"),
            ("fx_dch_if6_a", "fx; strash; resyn2rs; dch; if -K 6 -a; mfs2; write_blif {out}"),
        ]

    # Rank candidate seeds: nodes with high MFFC/internal fanins (fo==1 children or fo==3 hubs)
    seeds = []
    for u in reversed(lut_order):
        if is_buf_or_const(u, lut_ins, lut_body):
            continue
        n_fo1 = sum(1 for w in lut_ins[u] if w in lut_ins and len(fo[w]) == 1)
        if n_fo1 >= 2 or len(fo[u]) >= 3 or u in po_set:
            seeds.append((-(n_fo1 * 3 + len(lut_ins[u])), u))
    seeds.sort()

    locked = set()
    accepted = []  # list of (W, orig_pis, orig_pos, win_parsed, saved)
    tried = 0
    total_saved = 0
    win_in = os.path.join(tmp_dir, f"{name}_in.blif")
    win_out = os.path.join(tmp_dir, f"{name}_out.blif")

    for _, seed in seeds:
        if tried >= max_wins:
            break
        if seed in locked:
            continue
        W, win_pis, win_pos = carve_mffc_window(seed, lut_ins, lut_body, fo, po_set, target_sz=target_sz)
        if len(W) < 12 or any(u in locked for u in W):
            continue
        # Only worth attacking if there is real internal (exclusive) LUT mass!
        n_excl = len(W) - len(win_pos)
        if n_excl < 4 or len(win_pis) > 120:
            continue
        if not check_convex(W, win_pis, lut_ins, arr):
            continue

        tried += 1
        win_nodes = [u for u in lut_order if u in W]
        old_real = sum(1 for u in win_nodes if not is_buf_or_const(u, lut_ins, lut_body))
        write_win_blif(win_in, win_pis, win_pos, win_nodes, lut_ins, lut_body, arr)

        best_luts = old_real
        best_parsed = None
        best_rname = None
        for rname, rcmd in recipes:
            if os.path.exists(win_out):
                os.remove(win_out)
            cmd = f"read_blif {win_in}; " + rcmd.format(out=win_out)
            try:
                res = subprocess.run([ABC, "-q", cmd], capture_output=True, text=True, timeout=10)
            except subprocess.TimeoutExpired:
                continue
            if res.returncode != 0 or not os.path.exists(win_out):
                continue
            ev = eval_win(win_out, win_pis, win_pos, arr)
            if ev is None:
                continue
            new_real, out_arr, parsed = ev
            if new_real >= best_luts:
                continue
            # Strict Theorem 7 depth invariant in depth mode: NO output of W may become later!
            if mode == "depth":
                if any(out_arr[o] > arr[o] for o in win_pos):
                    continue
            # Local exact CEC check (0.01s)!
            v = subprocess.run([ABC, "-q", f"cec -n {win_in} {win_out}"], capture_output=True, text=True, timeout=15)
            if "Networks are equivalent" not in v.stdout or "NOT EQUIVALENT" in v.stdout.upper():
                continue
            best_luts = new_real
            best_parsed = parsed
            best_rname = rname

        if best_parsed is not None and best_luts < old_real:
            saved = old_real - best_luts
            total_saved += saved
            accepted.append((W, win_pis, win_pos, best_parsed, saved, best_rname))
            locked.update(W)
            locked.update(win_pis)  # keep windows cleanly disjoint from each other's boundaries!
            print(f"    [WIN #{len(accepted)} {best_rname}] |W|={old_real}->{best_luts} (saved=-{saved}, excl={n_excl}, pi={len(win_pis)}, po={len(win_pos)})", flush=True)

    if not accepted:
        shutil.copyfile(in_blif, out_blif)
        print(f"  [MFFC-WIN {mode}] {name}: tried={tried}, 0 wins | {init_sc[0]}/{init_sc[2]}L({init_sc[1]}e) | {time.time()-t0:.1f}s", flush=True)
        return

    # Splice ALL non-overlapping accepted windows into the netlist!
    new_ins = dict(lut_ins)
    new_body = dict(lut_body)
    for idx, (W, orig_pis, orig_pos, (w_pis, w_pos, w_order, w_ins, w_body), saved, _) in enumerate(accepted):
        pi_map = {wp: op for wp, op in zip(w_pis, orig_pis)}
        po_map = {wp: op for wp, op in zip(w_pos, orig_pos)}
        pfx = f"mw{idx}"
        rename = {u: (po_map[u] if u in po_map else f"{pfx}_{u}") for u in w_order}
        for u in w_order:
            nu = rename[u]
            new_ins[nu] = [pi_map[x] if x in pi_map else rename.get(x, x) for x in w_ins[u]]
            new_body[nu] = list(w_body[u])
        for wp, op in po_map.items():
            if wp in pi_map and wp not in w_ins:
                new_ins[op] = [pi_map[wp]]
                new_body[op] = ["1 1"]

    # Garbage collect & topo sort
    live = set()
    q = list(pos)
    while q:
        u = q.pop()
        if u in live: continue
        live.add(u)
        if u in new_ins:
            for w in new_ins[u]:
                if w not in live: q.append(w)
    indeg = {u: 0 for u in live if u in new_ins}
    adj = collections.defaultdict(list)
    for u in indeg:
        for w in new_ins[u]:
            if w in indeg: indeg[u] += 1; adj[w].append(u)
    topo = []
    dq = collections.deque([u for u, d in indeg.items() if d == 0])
    while dq:
        u = dq.popleft(); topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0: dq.append(v)
    if len(topo) != len(indeg):
        print(f"  [MFFC-WIN] ERROR: CYCLE DETECTED on {name}, reverting!", flush=True)
        shutil.copyfile(in_blif, out_blif)
        return

    with open(out_blif, "w") as f:
        f.write(f".model {model}\n.inputs " + " ".join(pis) + "\n.outputs " + " ".join(pos) + "\n")
        for u in topo:
            f.write(".names " + " ".join(new_ins[u]) + " " + u + "\n")
            for b in new_body[u]:
                f.write(b + "\n")
        f.write(".end\n")

    fin_sc = abc_score(out_blif)
    pat = out_blif + ".pat.blif"
    subprocess.run(["python3", PATCH, in_blif, out_blif, pat], capture_output=True)
    v = subprocess.run([ABC, "-q", f"cec -n {in_blif} {pat}"], capture_output=True, text=True)
    ok = ("Networks are equivalent" in v.stdout) and ("NOT EQUIVALENT" not in v.stdout.upper())
    print(f"  >>> [MFFC-WIN {mode}] {name}: {init_sc[0]}/{init_sc[2]}L({init_sc[1]}e) -> {fin_sc[0]}/{fin_sc[2]}L({fin_sc[1]}e) (dLUT={fin_sc[0]-init_sc[0]:+d}, dLev={fin_sc[2]-init_sc[2]:+d}) | wins={len(accepted)}/{tried} | FULL_CEC={'PASS' if ok else 'FAIL'} | {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    out_dir = "tranche2_eval/t2_mffc"
    os.makedirs(out_dir, exist_ok=True)
    targets = [
        ("voter_size",       "test_v4/m6_voter_size_z.blif",               "size",  80, 65),
        ("sin_size",         "test_v5/v5_sin_size_fin.blif",               "size",  80, 65),
        ("mem_ctrl_size",    "tranche1_eval/t3_m11/mem_ctrl_size.blif",    "size", 100, 65),
        ("square_size",      "tranche1_eval/t3_m11/square_size.blif",      "size", 100, 65),
        ("mult_size",        "tranche1_eval/t3_m11/mult_size.blif",        "size", 100, 65),
        ("log2_size",        "tranche1_eval/t3_m11/log2_size.blif",        "size", 100, 65),
        ("square_depth",     "tranche1_eval/t3_m11/square_depth.blif",     "depth",100, 65),
        ("mult_depth",       "tranche1_eval/t3_m11/mult_depth.blif",       "depth",100, 65),
        ("log2_depth",       "tranche1_eval/t3_m11/log2_depth.blif",       "depth",120, 65),
        ("twentythree_size", "tranche1_eval/t3_m11/twentythree_size.blif", "size", 120, 65),
        ("twenty_size",      "tranche1_eval/t3_m11/twenty_size.blif",      "size", 120, 65),
        ("sixteen_size",     "tranche1_eval/t3_m11/sixteen_size.blif",     "size", 120, 65),
    ]
    for name, inp, mode, mw, tsz in targets:
        if os.path.exists(inp):
            print(f"\n=== [T2.3 MFFC-Window {mode}] {name} ===", flush=True)
            run_mffc_resynth(name, inp, os.path.join(out_dir, f"{name}.blif"), mode=mode, max_wins=mw, target_sz=tsz)
    print("\n=== T2.3 MFFC-Window Resynth COMPLETE ===", flush=True)
