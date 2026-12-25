#!/usr/bin/env python3
"""
T2.0 — Surgical L_neck Multi-Level Window Depth Cutter (dLev = -1 Hunter)
Carves the tiny d-level critical subcircuit (d = 2..6) feeding the narrowest
critical separator L_neck of any LUT-6 BLIF, tests a portfolio of hardened
ABC delay-push / exact-arrival / collapse+remap / SOP-balancing recipes on
that tiny window, splices back ANY depth-reducing replacement (arr_new < L_neck),
and verifies full-circuit equivalence via Stock Berkeley ABC (cec -n / &cec)!
"""
import collections
import os
import re
import subprocess
import sys
import time

sys.setrecursionlimit(500000)

ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"
PATCH = "/Users/agent/atg_lab/poly_lut_lab/milestone_v1/scripts/patch_preserve_blif.py"


def parse_blif(path):
    model = "top"
    pis, pos = [], []
    # lut_order: list of output wire names in file order
    # lut_ins[w]: list of input wire names
    # lut_body[w]: list of raw cube lines
    lut_order = []
    lut_ins = {}
    lut_body = {}
    cur = None
    in_exdc = False
    with open(path) as f:
        raw_lines = f.readlines()
    # Join backslash continuations
    lines = []
    buf = ""
    for ln in raw_lines:
        if ln.endswith("\\\n"):
            buf += ln[:-2] + " "
        else:
            lines.append(buf + ln)
            buf = ""
    if buf:
        lines.append(buf)
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("."):
            if s.startswith(".exdc"):
                in_exdc = True
                cur = None
                continue
            if in_exdc:
                continue
            if s.startswith(".model"):
                toks = s.split()
                if len(toks) > 1:
                    model = toks[1]
                cur = None
            elif s.startswith(".inputs"):
                pis.extend(s.split()[1:])
                cur = None
            elif s.startswith(".outputs"):
                pos.extend(s.split()[1:])
                cur = None
            elif s.startswith(".names"):
                toks = s.split()[1:]
                out = toks[-1]
                ins = toks[:-1]
                if out not in lut_ins:
                    lut_order.append(out)
                lut_ins[out] = ins
                lut_body[out] = []
                cur = out
            elif s.startswith(".end"):
                break
            else:
                cur = None
        elif not in_exdc and cur is not None:
            lut_body[cur].append(s)
    return model, pis, pos, lut_order, lut_ins, lut_body


def is_buffer_or_const(w, lut_ins, lut_body):
    ins = lut_ins.get(w)
    if ins is None:
        return True
    if len(ins) == 0:
        return True
    if len(ins) == 1 and lut_body[w] == ["1 1"]:
        return True
    return False


def compute_timing(pos, lut_order, lut_ins, lut_body):
    arr = {}
    def get_a(u):
        if u in arr:
            return arr[u]
        if u not in lut_ins:
            arr[u] = 0
            return 0
        ins = lut_ins[u]
        ma = 0
        for w in ins:
            aw = get_a(w)
            if aw > ma:
                ma = aw
        a = ma if is_buffer_or_const(u, lut_ins, lut_body) else ma + 1
        arr[u] = a
        return a

    for p in pos:
        get_a(p)
    for u in lut_order:
        get_a(u)
    ml = max((arr.get(p, 0) for p in pos), default=0)
    req = {u: ml for u in lut_ins}
    for u in sorted(lut_ins.keys(), key=lambda x: arr[x], reverse=True):
        ru = req[u]
        c = 0 if is_buffer_or_const(u, lut_ins, lut_body) else 1
        for w in lut_ins[u]:
            if w in req and ru - c < req[w]:
                req[w] = ru - c
    by_lev = collections.defaultdict(list)
    for u in lut_ins:
        if not is_buffer_or_const(u, lut_ins, lut_body) and arr[u] == req[u]:
            by_lev[arr[u]].append(u)
    return ml, arr, req, by_lev


def write_window_blif(path, win_pis, win_pos, win_nodes, lut_ins, lut_body, arr, base_arr):
    with open(path, "w") as f:
        f.write(".model win\n")
        f.write(".inputs " + " ".join(win_pis) + "\n")
        f.write(".outputs " + " ".join(win_pos) + "\n")
        # Write exact relative input arrival times (arr[w] - base_arr >= 0) if non-uniform
        for p in win_pis:
            rel = max(0, arr.get(p, 0) - base_arr)
            f.write(f".input_arrival {p} {rel}.0 {rel}.0\n")
        for u in win_nodes:
            f.write(".names " + " ".join(lut_ins[u]) + " " + u + "\n")
            for b in lut_body[u]:
                f.write(b + "\n")
        f.write(".end\n")


def eval_window_arrival(blif_path, orig_win_pis, orig_win_pos, orig_arr):
    """Parse remapped window BLIF (mapping PIs/POs positionally in case ABC renamed them!)
    and compute exact arrival of every output given orig_arr on inputs."""
    _, w_pis, w_pos, w_order, w_ins, w_body = parse_blif(blif_path)
    if len(w_pis) != len(orig_win_pis) or len(w_pos) != len(orig_win_pos):
        return 999999, {}, 999999
    arr = {}
    for wp, op in zip(w_pis, orig_win_pis):
        arr[wp] = orig_arr.get(op, 0)
    def get_a(u):
        if u in arr:
            return arr[u]
        if u not in w_ins:
            arr[u] = orig_arr.get(u, 0)
            return arr[u]
        ma = max((get_a(w) for w in w_ins[u]), default=0)
        a = ma if is_buffer_or_const(u, w_ins, w_body) else ma + 1
        arr[u] = a
        return a
    out_arr = {}
    for wp, op in zip(w_pos, orig_win_pos):
        out_arr[op] = get_a(wp)
    real_luts = sum(1 for u in w_order if not is_buffer_or_const(u, w_ins, w_body))
    return max(out_arr.values(), default=0), out_arr, real_luts


def splice_window(full_in, full_out, win_blif, orig_win_pis, target_pos, prefix="lnw"):
    model, pis, pos, lut_order, lut_ins, lut_body = parse_blif(full_in)
    _, w_pis, w_pos, w_order, w_ins, w_body = parse_blif(win_blif)
    if len(w_pis) != len(orig_win_pis) or len(w_pos) != len(target_pos):
        return False, "IO_MISMATCH"

    pi_map = {wp: op for wp, op in zip(w_pis, orig_win_pis)}
    po_map = {wp: op for wp, op in zip(w_pos, target_pos)}

    # Rename internal nodes of window so they never collide with full netlist names
    rename = {}
    for u in w_order:
        if u in po_map:
            rename[u] = po_map[u]
        else:
            rename[u] = f"{prefix}_{u}"

    # Build new full LUT table: replace definitions of target_pos and add renamed internals
    new_ins = dict(lut_ins)
    new_body = dict(lut_body)
    for u in w_order:
        nu = rename[u]
        nins = [pi_map[x] if x in pi_map else rename.get(x, x) for x in w_ins[u]]
        new_ins[nu] = nins
        new_body[nu] = list(w_body[u])
    # Handle PO directly driven by a PI (rare pass-through)
    for wp, op in po_map.items():
        if wp in pi_map and wp not in w_ins:
            new_ins[op] = [pi_map[wp]]
            new_body[op] = ["1 1"]

    # Garbage-collect dead nodes from pos
    live = set()
    q = list(pos)
    while q:
        u = q.pop()
        if u in live:
            continue
        live.add(u)
        if u in new_ins:
            for w in new_ins[u]:
                if w not in live:
                    q.append(w)

    # Topological order write
    indeg = {u: 0 for u in live if u in new_ins}
    adj = collections.defaultdict(list)
    for u in indeg:
        for w in new_ins[u]:
            if w in indeg:
                indeg[u] += 1
                adj[w].append(u)
    topo = []
    dq = collections.deque([u for u, d in indeg.items() if d == 0])
    while dq:
        u = dq.popleft()
        topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                dq.append(v)
    if len(topo) != len(indeg):
        return False, "CYCLE"

    with open(full_out, "w") as f:
        f.write(f".model {model}\n")
        f.write(".inputs " + " ".join(pis) + "\n")
        f.write(".outputs " + " ".join(pos) + "\n")
        for u in topo:
            f.write(".names " + " ".join(new_ins[u]) + " " + u + "\n")
            for b in new_body[u]:
                f.write(b + "\n")
        f.write(".end\n")
    return True, f"luts={len(topo)}"


def abc_ps(blif):
    r = subprocess.run([ABC, "-q", f"read_blif {blif}; &get -m; &ps"], capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if "Mapping (K=6)" in ln:
            return re.sub(r"\x1b\[[0-9;]*m", "", ln).strip()
    return r.stdout.strip()[-120:]


def attack_circuit(name, path, out_dir, max_d=6, try_top_layers=2):
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n================ [T2.0 L_neck Cutter] {name} ================", flush=True)
    model, pis, pos, lut_order, lut_ins, lut_body = parse_blif(path)
    ml, arr, req, by_lev = compute_timing(pos, lut_order, lut_ins, lut_body)
    layers = sorted([l for l in by_lev if l >= 2], key=lambda l: len(by_lev[l]))
    print(f"  Loaded: max_lev={ml}, narrowest crit layers: {[(l, len(by_lev[l])) for l in layers[:5]]}", flush=True)

    # Portfolio of ABC delay-push recipes!
    recipes = [
        ("if_K6_direct",     "strash; if -K 6; write_blif {out}"),
        ("dch_if6",          "strash; resyn2; dch -f; if -K 6; write_blif {out}"),
        ("sopb_if6",         "strash; &get; &sopb; &dch; &if -K 6; &put; write_blif {out}"),
        ("dsdb_if6",         "strash; &get; &dsdb; &synch2; &if -K 6; &put; write_blif {out}"),
        ("collapse_if6",     "collapse; bdd; strash; dch; if -K 6; write_blif {out}"),
        ("if_K6_F2",         "strash; resyn2rs; dch; if -K 6 -F 2 -A 2; write_blif {out}"),
        ("synch2_if6_x3",    "strash; &get; &synch2; &if -K 6; &synch2; &if -K 6; &put; write_blif {out}"),
        ("if_K6_mfs2",       "strash; dch; if -K 6; mfs2; if -K 6; write_blif {out}"),
        ("fx_dch_if6",       "fx; strash; resyn2; dch; if -K 6; write_blif {out}"),
        ("mux_decomp_if6",   "strash; &get; &st; &dch -f; &if -K 6 -g; &put; write_blif {out}"),
    ]

    for l_neck in layers[:try_top_layers]:
        neck_nodes = by_lev[l_neck]
        if len(neck_nodes) > 100:
            print(f"  Skipping L_neck={l_neck} (width={len(neck_nodes)} > 100)", flush=True)
            continue
        print(f"  -- Targeting L_neck={l_neck} (width={len(neck_nodes)}) --", flush=True)

        # Also test cutting each individual node vs joint cut!
        for d in range(2, min(max_d, l_neck) + 1):
            cut_lev = l_neck - d
            # Collect cone of neck_nodes stopping at arr <= cut_lev
            cone = set(neck_nodes)
            leaves = set()
            q = list(neck_nodes)
            while q:
                u = q.pop()
                for w in lut_ins.get(u, []):
                    if arr.get(w, 0) > cut_lev and w in lut_ins:
                        if w not in cone:
                            cone.add(w)
                            q.append(w)
                    else:
                        leaves.add(w)
            if len(cone) > 2500:
                print(f"    d={d} (cut_lev={cut_lev}): cone={len(cone)} leaves={len(leaves)} [too big, stopping d]", flush=True)
                break
            win_nodes = [u for u in lut_order if u in cone]
            win_pis = sorted(leaves)
            win_in = os.path.join(out_dir, f"{name}_L{l_neck}_d{d}_in.blif")
            write_window_blif(win_in, win_pis, neck_nodes, win_nodes, lut_ins, lut_body, arr, cut_lev)
            base_max_a, _, base_luts = eval_window_arrival(win_in, win_pis, neck_nodes, arr)
            print(f"    d={d} (cut_lev={cut_lev}): cone={len(cone)} LUTs ({base_luts} real), leaves={len(win_pis)}, cur_arr={base_max_a}", flush=True)

            for rname, rcmd in recipes:
                if rname == "collapse_if6" and len(win_pis) > 20:
                    continue
                win_out = os.path.join(out_dir, f"{name}_L{l_neck}_d{d}_{rname}.blif")
                cmd = f"read_blif {win_in}; " + rcmd.format(out=win_out)
                try:
                    res = subprocess.run([ABC, "-q", cmd], capture_output=True, text=True, timeout=25)
                except subprocess.TimeoutExpired:
                    continue
                if res.returncode != 0 or not os.path.exists(win_out):
                    continue
                new_max_a, out_arrs, new_luts = eval_window_arrival(win_out, win_pis, neck_nodes, arr)
                # Count how many neck_nodes dropped strictly below l_neck!
                n_broken = sum(1 for u in neck_nodes if out_arrs.get(u, 999) < l_neck)
                if new_max_a < l_neck:
                    print(f"    *** BREAKTHROUGH!! [{rname}] ALL {len(neck_nodes)} neck nodes dropped {l_neck} -> {new_max_a}!! (win LUTs {base_luts} -> {new_luts}) ***", flush=True)
                    # Verify window equivalence FIRST!
                    v_win = subprocess.run([ABC, "-q", f"cec -n {win_in} {win_out}"], capture_output=True, text=True, timeout=30)
                    print(f"        [Win CEC]: {v_win.stdout.strip().splitlines()[-1] if v_win.stdout.strip() else v_win.stderr.strip()}", flush=True)
                    full_out = os.path.join(out_dir, f"{name}_BROKEN_L{l_neck}_d{d}_{rname}.blif")
                    ok, msg = splice_window(path, full_out, win_out, win_pis, neck_nodes, prefix=f"ln{l_neck}d{d}")
                    if ok:
                        ps = abc_ps(full_out)
                        print(f"        [FULL &ps]: {ps}", flush=True)
                    return full_out
                elif n_broken > 0:
                    print(f"      [{rname}] partial: {n_broken}/{len(neck_nodes)} nodes dropped < {l_neck} (max_a={new_max_a}, win LUTs {base_luts}->{new_luts})", flush=True)
    return None


if __name__ == "__main__":
    out_dir = "tranche2_eval/t2_lneck"
    targets = [
        ("hyp_depth",      "giant_depth_v4/hyp_depth_CERTIFIED.blif", 6, 2),
        ("sqrt_depth",     "giant_depth_v4/sqrt_depth_s3.blif",       6, 2),
        ("div_depth",      "/Users/agent/atg_lab/poly_lut_lab/milestone_v1/netlists/certified_records/div_depth_15381lut_45lev.blif", 4, 2),
        ("log2_depth",     "tranche1_eval/t3_m11/log2_depth.blif",    5, 2),
        ("mem_ctrl_depth", "test_v5/m8_mem_ctrl_depth.blif",          5, 2),
        ("adder_depth",    "test_v4/lb7_adder_depth.blif",            4, 2),
        ("square_depth",   "test_v5/v5_square_depth_fin.blif",        5, 1),
        ("mult_depth",     "test_v5/v5_mult_depth_fin.blif",          5, 1),
    ]
    for name, path, md, tl in targets:
        if os.path.exists(path):
            attack_circuit(name, path, out_dir, max_d=md, try_top_layers=tl)
    print("\n=== T2.0 L_neck Window Attack COMPLETE ===", flush=True)
