#!/usr/bin/env python3
"""
hot_window_surgery.py — Freefall v6.1 Convex Hot-Window Neural Surgery for 15k-557k LUT Giants
==============================================================================================
Implements Carbon Pillar 5 / Exp #6:
  1. Loads a giant BLIF (15k-557k LUTs), computes exact topological order, global arr[], req[], fo[].
  2. Extracts pairwise-disjoint, MFFC-closed, strictly CONVEX ~1,200-LUT windows around high-crystal
     (fo==3 / fo==2 / slack-rich) hotspot seeds.
     * Convexity Theorem: replacing a convex sub-DAG W with any acyclic W_opt over the same
       (W_pis, W_pos) is 100% guaranteed acyclic in the global circuit!
  3. Runs full-intensity GNN-9.1 (--target-frac 1.0, --policy) + Fast & Deep Exact Basin Drain
     (M33, M25v2b, M26v2, M27, M28, M29, M30, M31v2, M32v3, M34, LBv7) inside each window in parallel!
  4. Enforces EXACT global timing invariant in depth mode: propagates arr_global[W_pis] through W_opt
     and verifies arr_new[y] <= req_global[y] for EVERY Window PO y!
  5. Certifies EVERY winning window locally via Stock ABC `cec -n W.blif W_opt.blif` (~0.05-2.0s!),
     then splices all certified winning windows into giant.blif and verifies global stats!
"""
import os, sys, shutil, re, time, shutil, random, argparse, subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(REPO_ROOT, "bin")
WT_DIR  = os.path.join(REPO_ROOT, "weights")
sys.path.insert(0, os.path.join(REPO_ROOT, "tool", "verify"))
import certify_hyp_fast as chf

ABC   = os.environ.get("ABC_BIN") or shutil.which("yosys-abc") or shutil.which("abc") or "/Users/agent/oss-cad-suite/bin/yosys-abc"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

GNN9   = os.path.join(BIN_DIR, "freefall_gnn_v10")
GNN9_2 = os.path.join(BIN_DIR, "freefall_gnn_v10")
GNN10  = os.path.join(BIN_DIR, "freefall_gnn_v10")
M_GNN8 = os.path.join(WT_DIR, "freefall_gnn_v10_iter6.bin")
M_GNN10= os.path.join(WT_DIR, "freefall_gnn_v10_iter6.bin")
M_POL  = os.path.join(WT_DIR, "freefall_policy_v10.bin") if os.path.exists(os.path.join(WT_DIR, "freefall_policy_v10.bin")) else os.path.join(WT_DIR, "freefall_policy_v10.bin")
M_POL4 = os.path.join(WT_DIR, "freefall_policy_v10_4h.bin")

DRAIN_STEPS = [
    (os.path.join(BIN_DIR, "move33_fanout_peel_collapse_c11"), ["--rounds", "8"]),
    (os.path.join(BIN_DIR, "move25_v2b_nd_mffc_c11"),          ["--rounds", "10"]),
    (os.path.join(BIN_DIR, "move26_v2_joint_mffc_c11"),        ["--rounds", "12"]),
    (os.path.join(BIN_DIR, "move27_free_catalyst_mffc_c11"),   ["--rounds", "10"]),
    (os.path.join(BIN_DIR, "move28_joint_freecat_c11"),        ["--rounds", "10"]),
    (os.path.join(BIN_DIR, "move29_wide12_tree_mffc_c11"),     ["--rounds", "10"]),
    (os.path.join(BIN_DIR, "move31_v2_sdc_odc_c11"),           ["--rounds", "10", "--max-c1", "11", "--max-c2", "9"]),
    (os.path.join(BIN_DIR, "move15_border_secant_c11"),        ["--rounds", "6"]),
    (os.path.join(BIN_DIR, "move32_v3_core_brot_c11"),         ["--rounds", "6"]),
    (os.path.join(BIN_DIR, "move34_triple_index_joint_c11"),   ["--rounds", "4"]),
    (os.path.join(BIN_DIR, "move25_v4_bistar_c11"),            ["--rounds", "6"]),
    (os.path.join(BIN_DIR, "move33_fanout_peel_collapse_c11"), ["--rounds", "6"]),
    (os.path.join(BIN_DIR, "move25_v2b_nd_mffc_c11"),          ["--rounds", "8"]),
]

def abc_stats(path):
    try:
        r = subprocess.run([ABC, "-q", f"read_blif {path}; &get -m; &ps"], capture_output=True, text=True, timeout=120)
        m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
        return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except Exception:
        return None

def abc_cec_local(w_ref, w_opt, tmo=30):
    try:
        r = subprocess.run([ABC, "-q", f"cec -n {w_ref} {w_opt}"], capture_output=True, text=True, timeout=tmo)
        out = r.stdout + r.stderr
        if "Networks are equivalent" in out:
            return True, "PASS"
        return False, "NOT_EQUIV"
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT({tmo}s)"
    except Exception as e:
        return False, f"ERR({e})"

def build_graph_info(pis, pos, gates):
    """Compute topological order, fanouts, arr[], req[] over gates."""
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
    assert len(topo) == len(gates), f"Graph has cycle: topo={len(topo)} != gates={len(gates)}"

    arr = {x: 0 for x in pis}
    max_lev = 0
    for u in topo:
        ins, _ = gates[u]
        ma = 0
        for x in ins:
            ax = arr.get(x, 0)
            if ax > ma: ma = ax
        d = 1 if len(ins) >= 2 else 0
        arr[u] = ma + d
        if arr[u] > max_lev: max_lev = arr[u]

    req = {u: max_lev for u in gates}
    for u in reversed(topo):
        ru = max_lev
        for v in fouts[u]:
            dv = 1 if len(gates[v][0]) >= 2 else 0
            rv = req[v] - dv
            if rv < ru: ru = rv
        req[u] = ru
    return topo, topo_pos, fouts, fo_all, arr, req, max_lev

def extract_convex_window(seed, gates, po_set, topo_pos, arr, fouts, fo_all, claimed, target_sz=1200):
    """Grow an MFFC-closed, strictly CONVEX induced sub-DAG W around seed."""
    W = {seed}
    q = deque([(seed, 0)])
    # 1. Grow balanced TFI + TFO BFS neighborhood up to target_sz
    while q and len(W) < target_sz:
        u, dist = q.popleft()
        if dist >= 9:
            continue
        nbrs = []
        for x in gates[u][0]:
            if x in gates: nbrs.append(x)
        # Cap fanout expansion on high-fanout hubs so window stays localized
        if len(fouts[u]) <= 12:
            nbrs.extend(fouts[u])
        for v in nbrs:
            if v not in W and v not in claimed:
                W.add(v)
                q.append((v, dist + 1))
                if len(W) >= target_sz:
                    break

    # 2. MFFC closure: pull in fo==1 internal fanins whose sole consumer is in W
    added = True
    while added and len(W) < int(target_sz * 1.25):
        added = False
        for u in list(W):
            for x in gates[u][0]:
                if x in gates and x not in W and x not in claimed and x not in po_set:
                    if fo_all.get(x, 0) == 1:
                        W.add(x)
                        added = True

    # 3. Strict Convexity Closure: eliminate any outside node x on a path W -> x -> W!
    # Run BACKWARD BFS FIRST (in-degree <= 6, tiny even on 557k-LUT sin_depth!), then FORWARD strictly inside bwd!
    is_convex = False
    for _ in range(6):
        min_tp = min(topo_pos[u] for u in W)
        max_tp = max(topo_pos[u] for u in W)
        min_ar = min(arr[u] for u in W)
        max_ar = max(arr[u] for u in W)
        # Backward reach from W down to (min_tp, min_ar): fanin <= 6 so always fast!
        bwd = set(W)
        bq = deque(W)
        aborted = False
        max_bwd = max(30000, target_sz * 30)
        while bq:
            u = bq.popleft()
            for x in gates[u][0]:
                if x in gates and x not in bwd and topo_pos[x] >= min_tp and arr[x] >= min_ar:
                    bwd.add(x); bq.append(x)
                    if len(bwd) > max_bwd:
                        aborted = True; break
            if aborted: break
        if aborted:
            return None
        # Forward reach from W STRICTLY INSIDE bwd up to (max_tp, max_ar)!
        fwd = set(W)
        fq = deque(W)
        while fq:
            u = fq.popleft()
            for v in fouts[u]:
                if v in bwd and v not in fwd and topo_pos[v] <= max_tp and arr[v] <= max_ar:
                    fwd.add(v); fq.append(v)
        between = fwd - W
        if not between:
            is_convex = True
            break
        # If small enough and disjoint from claimed, absorb `between` into W; else trim W!
        if len(W) + len(between) <= int(target_sz * 1.55) and not (between & claimed):
            W |= between
        else:
            drop_q = deque(between)
            drop_vis = set(between)
            while drop_q:
                u = drop_q.popleft()
                for v in fouts[u]:
                    if v not in drop_vis and topo_pos[v] <= max_tp:
                        drop_vis.add(v); drop_q.append(v)
            W -= drop_vis
            if len(W) < 40:
                return None

    if not is_convex or len(W) < 60:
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

def write_blif_wrapped(path, pis, pos, gates, model="win"):
    """Write BLIF with wrapped .inputs/.outputs (<=12 per line) so NO C11 fgets buffer ever truncates!"""
    with open(path, "w") as f:
        f.write(f".model {model}\n")
        f.write(".inputs")
        for i, x in enumerate(pis):
            if i > 0 and i % 12 == 0: f.write(" \\\n ")
            f.write(" " + x)
        f.write("\n.outputs")
        for i, y in enumerate(pos):
            if i > 0 and i % 12 == 0: f.write(" \\\n ")
            f.write(" " + y)
        f.write("\n")
        for g, (ins, rows) in gates.items():
            f.write(".names " + " ".join(ins) + (" " if ins else "") + g + "\n")
            for r in rows:
                f.write(r + "\n")
        f.write(".end\n")

def check_window_timing(w_pis, w_pos, w_gates_opt, global_arr, global_req):
    """Exact global arrival-time propagation inside W_opt: ensures arr_new[y] <= req_global[y] for ALL y in w_pos!"""
    indeg = {u: 0 for u in w_gates_opt}
    fouts = {u: [] for u in w_gates_opt}
    for u, (ins, _) in w_gates_opt.items():
        for x in ins:
            if x in w_gates_opt:
                indeg[u] += 1; fouts[x].append(u)
    q = deque([u for u, d in indeg.items() if d == 0])
    arr_w = {x: global_arr.get(x, 0) for x in w_pis}
    seen = 0
    while q:
        u = q.popleft(); seen += 1
        ins, _ = w_gates_opt[u]
        ma = 0
        for x in ins:
            ax = arr_w.get(x, 0)
            if ax > ma: ma = ax
        arr_w[u] = ma + (1 if len(ins) >= 2 else 0)
        for v in fouts[u]:
            indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    if seen != len(w_gates_opt):
        return False, 999999  # cyclic!
    max_viol = 0
    for y in w_pos:
        ay = arr_w.get(y, global_arr.get(y, 0))
        ry = global_req[y]
        if ay > ry:
            max_viol = max(max_viol, ay - ry)
    return (max_viol == 0), max_viol

def run_drain(inp, outp, mode):
    cur = inp; tmps = []
    for i, (b, args) in enumerate(DRAIN_STEPS):
        if not os.path.exists(b): continue
        nxt = f"{outp}.d{i}.blif"
        try:
            r = subprocess.run([b, "--in", cur, "--out", nxt, "--mode", mode] + args,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if r.returncode == 0 and os.path.exists(nxt):
                cur = nxt; tmps.append(nxt)
        except Exception:
            pass
    shutil.copy2(cur, outp)
    for f in tmps:
        if os.path.exists(f): os.remove(f)

def optimize_window(wid, W, w_pis, w_pos, gates, global_arr, global_req, global_fouts, mode, work_dir, cycles=4, fission=0, pol_path=None):
    """Run full-intensity GNN-10.2 (or GNN-9.2) + Policy-4H + --bounds + Exact Deep Drain inside a ~1,200-LUT convex window!"""
    t0 = time.time()
    w_ref = os.path.join(work_dir, f"w{wid}_ref.blif")
    w_best = os.path.join(work_dir, f"w{wid}_best.blif")
    w_cur  = os.path.join(work_dir, f"w{wid}_cur.blif")
    w_bnd  = os.path.join(work_dir, f"w{wid}.bounds")
    w_gates_init = {u: gates[u] for u in W}
    write_blif_wrapped(w_ref, w_pis, w_pos, w_gates_init)
    with open(w_bnd, "w") as fb:
        for x in w_pis:
            fb.write(f"PI {x} {global_arr.get(x, 0)}\n")
        for y in w_pos:
            ext_fo = sum(1 for v in global_fouts.get(y, []) if v not in W)
            fb.write(f"PO {y} {global_req.get(y, 0)} {max(1, ext_fo)}\n")
    shutil.copy2(w_ref, w_best)
    shutil.copy2(w_ref, w_cur)

    # First run baseline drain directly on W (catches Move 31v2 / Move 32v3 / Move 34 local wins!)
    st0 = abc_stats(w_ref)
    if st0 is None:
        return wid, 0, None
    best_st = st0
    cur_st = st0

    dflag = ["--depth"] if mode == "depth" else []
    use_v10 = (os.path.exists(GNN10) and os.path.exists(M_GNN10))
    if use_v10:
        pflag = ["--policy4", M_POL4] if os.path.exists(M_POL4) else (["--policy", "models/freefall_policy_v10.bin"] if os.path.exists("models/freefall_policy_v10.bin") else [])
        bflag = ["--bounds", w_bnd]
    else:
        eff_pol = pol_path if (pol_path and os.path.exists(pol_path)) else (M_POL if os.path.exists(M_POL) else None)
        pflag = ["--policy", eff_pol] if eff_pol else []
        bflag = []
    temps = [0.85, 0.45, 0.20, 0.00]
    if cycles > len(temps): temps = temps + [0.00] * (cycles - len(temps))

    for c in range(cycles):
        tmp1 = os.path.join(work_dir, f"w{wid}_c{c}_a.blif")
        tmp2 = os.path.join(work_dir, f"w{wid}_c{c}_b.blif")
        if c == 0:
            run_drain(w_cur, tmp1, mode)
        else:
            temp = temps[c - 1]
            seed = 77000 + wid * 31 + c * 17
            use_fis = (fission > 0 and (c % 2 == 1))
            if use_v10:
                bin_cmd, mod_cmd = GNN10, M_GNN10
                fflag = ["--fission", str(fission)] if use_fis else []
            else:
                bin_cmd, mod_cmd = (GNN9_2 if (use_fis and os.path.exists(GNN9_2)) else GNN9), M_GNN8
                fflag = ["--fission", str(fission)] if (use_fis and os.path.exists(GNN9_2)) else []
            try:
                subprocess.run([bin_cmd, "--play", mod_cmd, w_cur, tmp1, "--rounds", "6",
                                "--sa-temp", f"{temp:.2f}", "--target-frac", "1.00",
                                "--seed", str(seed)] + fflag + pflag + bflag + dflag,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
            except Exception:
                continue
            if not os.path.exists(tmp1):
                continue
            run_drain(tmp1, tmp2, mode)
            if os.path.exists(tmp2):
                os.replace(tmp2, tmp1)

        if not os.path.exists(tmp1): continue
        st1 = abc_stats(tmp1)
        if st1 is None:
            os.remove(tmp1); continue

        # Check EXACT global boundary timing before accepting!
        _, _, wg1 = chf.parse_blif(tmp1)
        if mode == "depth":
            t_ok, _ = check_window_timing(w_pis, w_pos, wg1, global_arr, global_req)
        else:
            t_ok = True

        if t_ok:
            if st1[0] < best_st[0] or (st1[0] == best_st[0] and st1[1] < best_st[1]):
                best_st = st1
                shutil.copy2(tmp1, w_best)
                shutil.copy2(tmp1, w_cur); cur_st = st1
            elif st1[0] <= best_st[0] + 1:
                shutil.copy2(tmp1, w_cur); cur_st = st1
        os.remove(tmp1)

    dlut = best_st[0] - st0[0]
    if dlut >= 0:
        return wid, 0, None

    # Mandatory local Stock ABC `cec -n` certification (~0.1-2s!)
    ok_cec, why_cec = abc_cec_local(w_ref, w_best, tmo=30)
    if not ok_cec:
        print(f"  [WIN {wid:02d}] dLUT={dlut:+d} REJECTED by local cec -n ({why_cec})!", flush=True)
        return wid, 0, None

    _, _, wg_best = chf.parse_blif(w_best)
    if mode == "depth":
        t_ok, viol = check_window_timing(w_pis, w_pos, wg_best, global_arr, global_req)
        if not t_ok:
            print(f"  [WIN {wid:02d}] dLUT={dlut:+d} REJECTED by boundary timing (viol=+{viol}L)!", flush=True)
            return wid, 0, None

    # Only namespace genuinely NEW gate names (keep unchanged internal names verbatim for fast global CEC!)
    w_pi_set = set(w_pis); w_po_set = set(w_pos)
    if not all((y in wg_best or y in w_pi_set) for y in w_po_set):
        return wid, 0, None
    tag = f"hw{os.getpid()%10000}_{wid}"
    ren = {}
    for u in wg_best:
        if u not in w_po_set and u not in w_pi_set and u not in W:
            ren[u] = f"{tag}_{u}"
    renamed_gates = {}
    for u, (ins, rows) in wg_best.items():
        nu = ren.get(u, u)
        nins = [ren.get(x, x) for x in ins]
        renamed_gates[nu] = (nins, rows)

    dt = time.time() - t0
    print(f"  [WIN {wid:02d}] CERTIFIED LOCAL CEC PASS: {st0[0]} -> {best_st[0]} (dLUT={dlut:+d}, dEdge={best_st[1]-st0[1]:+d}) | |W|={len(W)} | {dt:.1f}s", flush=True)
    return wid, dlut, (W, renamed_gates)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    ap.add_argument("--mode", choices=["size", "depth"], required=True)
    ap.add_argument("--win-size", type=int, default=1200)
    ap.add_argument("--n-windows", type=int, default=16)
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fission", type=int, default=0, help="Enable Move 8 Crystal Fission (freefall_gnn_v9_2) inside windows")
    ap.add_argument("--policy", type=str, default=None, help="Path to Policy P(u) binary")
    args = ap.parse_args()

    t0 = time.time()
    work_dir = f"v6_hotwin_{os.getpid()}"
    os.makedirs(work_dir, exist_ok=True)
    fis_str = f", fis={args.fission}" if args.fission > 0 else ""
    print(f"=== CONVEX HOT-WINDOW SURGERY: {args.inp} ({args.mode}, win={args.win_size}, N={args.n_windows}, cyc={args.cycles}, W={args.workers}{fis_str}) ===", flush=True)
    st_init = abc_stats(args.inp)
    print(f"  IN: {st_init[0]} LUT / {st_init[2]}L ({st_init[1]}e)", flush=True)

    pis, pos, gates = chf.parse_blif(args.inp)
    po_set = set(pos)
    topo, topo_pos, fouts, fo_all, arr, req, max_lev = build_graph_info(pis, pos, gates)

    # Rank hotspot seeds: prefer fo==3 / fo==2 crystals with high local fanout-free-pin slack!
    rng = random.Random(args.seed)
    cands = []
    for u in topo:
        ins, _ = gates[u]
        if len(ins) < 2 or u in po_set: continue
        fo = fo_all.get(u, 0)
        sc = (2.5 if fo == 3 else (1.8 if fo == 2 else (1.0 if fo == 1 else 0.2)))
        sc += (0.5 if len(ins) <= 5 else 0.0)
        if args.mode == "depth":
            sl = req[u] - arr[u]
            sc += min(1.5, sl * 0.25)  # slack-rich cones allow aggressive GNN9 crystal melting at dLev=0!
        sc += rng.random() * 1.5
        cands.append((sc, u))
    cands.sort(reverse=True)

    # Extract up to n_windows pairwise-disjoint strictly CONVEX windows!
    claimed = set()
    windows = []
    attempts = 0
    max_attempts = max(60, args.n_windows * 6)
    for _, u in cands:
        if len(windows) >= args.n_windows or attempts >= max_attempts:
            break
        if u in claimed:
            continue
        attempts += 1
        res = extract_convex_window(u, gates, po_set, topo_pos, arr, fouts, fo_all, claimed, target_sz=args.win_size)
        if res is None:
            continue
        W, w_pis, w_pos = res
        claimed |= W
        windows.append((len(windows), W, w_pis, w_pos))
    print(f"  Extracted {len(windows)} disjoint convex MFFC-closed windows covering {len(claimed)}/{len(gates)} gates ({time.time()-t0:.1f}s)", flush=True)

    tot_dlut = 0
    splices = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(optimize_window, wid, W, wp, wo, gates, arr, req, fouts, args.mode, work_dir, args.cycles, args.fission, args.policy)
                for wid, W, wp, wo in windows]
        for fu in as_completed(futs):
            wid, dlut, payload = fu.result()
            if payload is not None and dlut < 0:
                tot_dlut += dlut
                splices.append(payload)

    if not splices:
        shutil.copy2(args.inp, args.outp)
        print(f"=== HOT-WINDOW DONE: 0 improving windows ({time.time()-t0:.1f}s) ===", flush=True)
        shutil.rmtree(work_dir, ignore_errors=True)
        return

    # Splice all locally-certified disjoint convex windows into the global netlist!
    # Also preserve verbatim original cover formatting for untouched gates via patch_preserve_blif.py!
    new_gates = dict(gates)
    for W, ren_g in splices:
        for u in W:
            if u in new_gates: del new_gates[u]
        new_gates.update(ren_g)

    raw_out = os.path.join(work_dir, "global_raw.blif")
    chf.write_blif(raw_out, pis, pos, new_gates)
    PATCH = os.path.join(REPO_ROOT, "tool", "verify", "patch_preserve_blif.py")
    subprocess.run(["python3", PATCH, args.inp, raw_out, args.outp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not os.path.exists(args.outp):
        shutil.copy2(raw_out, args.outp)
    st_out = abc_stats(args.outp)
    print(f"=== HOT-WINDOW SURGERY COMPLETE ({len(splices)}/{len(windows)} windows spliced, {time.time()-t0:.1f}s) ===", flush=True)
    print(f"  IN : {st_init[0]} LUT / {st_init[2]}L ({st_init[1]}e)", flush=True)
    print(f"  OUT: {st_out[0]} LUT / {st_out[2]}L ({st_out[1]}e) | dLUT={st_out[0]-st_init[0]:+d} dLev={st_out[2]-st_init[2]:+d} dEdge={st_out[1]-st_init[1]:+d}", flush=True)
    shutil.rmtree(work_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
