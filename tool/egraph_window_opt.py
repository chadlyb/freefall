#!/usr/bin/env python3
"""
egraph_window_opt.py — T2.3b: Convex-Window XAG/MUX Equality-Saturation E-Graph Optimizer
=========================================================================================
Extracts small-to-medium strictly CONVEX arithmetic/symmetric windows (8-45 LUTs, 1-8 POs)
across a BLIF circuit, runs our pure-C11 Equality-Saturation E-Graph + Direct K=6 Cut
Enumeration Shared-DAG Extractor (`./egraph_lut6_c11`), polishes with exact C11 drain,
verifies EVERY candidate locally via Stock ABC `cec -n` (~0.05s) + global timing bounds,
and splices all certified wins!
"""
import os, sys, shutil, time, random, shutil, argparse, subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(REPO_ROOT, "bin")
sys.path.insert(0, os.path.join(REPO_ROOT, "tool"))
sys.path.insert(0, os.path.join(REPO_ROOT, "tool", "verify"))
import certify_hyp_fast as chf
import hot_window_surgery as hws

EG_BIN = os.path.join(BIN_DIR, "egraph_lut6_c11")

DRAIN = [
    (os.path.join(BIN_DIR, "move33_fanout_peel_collapse_c11"), ["--rounds", "6"]),
    (os.path.join(BIN_DIR, "move25_v2b_nd_mffc_c11"),          ["--rounds", "8"]),
    (os.path.join(BIN_DIR, "move26_v2_joint_mffc_c11"),        ["--rounds", "8"]),
    (os.path.join(BIN_DIR, "move27_free_catalyst_mffc_c11"),   ["--rounds", "6"]),
    (os.path.join(BIN_DIR, "move32_v3_core_brot_c11"),         ["--rounds", "4"]),
    (os.path.join(BIN_DIR, "move15_border_secant_c11"),        ["--rounds", "4"]),
]

def run_drain(inp, outp, mode):
    cur = inp; tmps = []
    for i, (b, args) in enumerate(DRAIN):
        if not os.path.exists(b): continue
        nxt = f"{outp}.d{i}.blif"
        try:
            r = subprocess.run([b, "--in", cur, "--out", nxt, "--mode", mode] + args,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
            if r.returncode == 0 and os.path.exists(nxt):
                cur = nxt; tmps.append(nxt)
        except Exception:
            pass
    shutil.copy2(cur, outp)
    for f in tmps:
        if os.path.exists(f): os.remove(f)

def extract_small_convex_windows(topo, topo_pos, gates, po_set, fouts, fo_all, arr, target_sz=24, n_win=60, seed=42):
    rng = random.Random(seed)
    cands = [u for u in topo if len(gates[u][0]) >= 2]
    rng.shuffle(cands)
    claimed = set()
    wins = []
    max_tries = max(2500, n_win * 25)
    for tries, u in enumerate(cands):
        if len(wins) >= n_win or tries >= max_tries: break
        if u in claimed: continue
        # Grow compact TFI+TFO cone around u
        W = {u}
        q = deque([(u, 0)])
        while q and len(W) < target_sz:
            x, d = q.popleft()
            if d >= 4: continue
            nbrs = [y for y in gates[x][0] if y in gates]
            if len(fouts[x]) <= 6: nbrs.extend(fouts[x])
            for y in nbrs:
                if y not in W and y not in claimed:
                    W.add(y); q.append((y, d + 1))
                    if len(W) >= target_sz: break
        if len(W) < 6: continue
        # Strict bwd-first convexity closure
        ok_conv = False
        for _ in range(4):
            min_tp = min(topo_pos[x] for x in W); max_tp = max(topo_pos[x] for x in W)
            min_ar = min(arr[x] for x in W);      max_ar = max(arr[x] for x in W)
            bwd = set(W); bq = deque(W)
            while bq and len(bwd) < 4000:
                x = bq.popleft()
                for y in gates[x][0]:
                    if y in gates and y not in bwd and topo_pos[y] >= min_tp and arr[y] >= min_ar:
                        bwd.add(y); bq.append(y)
            if len(bwd) >= 4000: break
            fwd = set(W); fq = deque(W)
            while fq:
                x = fq.popleft()
                for y in fouts[x]:
                    if y in bwd and y not in fwd and topo_pos[y] <= max_tp and arr[y] <= max_ar:
                        fwd.add(y); fq.append(y)
            between = fwd - W
            if not between: ok_conv = True; break
            if len(W) + len(between) <= int(target_sz * 1.6) and not (between & claimed):
                W |= between
            else:
                break
        if not ok_conv or len(W) < 5 or len(W) > 45: continue
        w_pis = sorted({x for g in W for x in gates[g][0] if x not in W})
        w_pos = sorted({g for g in W if g in po_set or any(v not in W for v in fouts[g])})
        if not w_pis or not w_pos or len(w_pis) > 52 or len(w_pos) > 20: continue
        claimed |= W
        wins.append((len(wins), W, w_pis, w_pos))
    return wins

def attack_win(wid, W, w_pis, w_pos, gates, global_arr, global_req, mode, work_dir, iters=3):
    t0 = time.time()
    w_ref = os.path.join(work_dir, f"eg{wid}_ref.blif")
    w_eg  = os.path.join(work_dir, f"eg{wid}_eg.blif")
    w_opt = os.path.join(work_dir, f"eg{wid}_opt.blif")
    hws.write_blif_wrapped(w_ref, w_pis, w_pos, {u: gates[u] for u in W})
    st0 = hws.abc_stats(w_ref)
    if not st0: return wid, 0, None
    try:
        r = subprocess.run([EG_BIN, "--in", w_ref, "--out", w_eg, "--iters", str(iters), "--mode", mode],
                           capture_output=True, text=True, timeout=15)
        if r.returncode != 0 or not os.path.exists(w_eg): return wid, 0, None
    except Exception:
        return wid, 0, None
    run_drain(w_eg, w_opt, mode)
    st1 = hws.abc_stats(w_opt)
    if not st1 or st1[0] >= st0[0]:
        return wid, 0, None
    _, _, wg1 = chf.parse_blif(w_opt)
    if mode == "depth":
        t_ok, _ = hws.check_window_timing(w_pis, w_pos, wg1, global_arr, global_req)
        if not t_ok: return wid, 0, None
    ok_cec, why = hws.abc_cec_local(w_ref, w_opt, tmo=20)
    if not ok_cec:
        print(f"  [EGRAPH {wid:02d}] dLUT={st1[0]-st0[0]:+d} REJECTED ({why})", flush=True)
        return wid, 0, None
    w_pi_set = set(w_pis); w_po_set = set(w_pos)
    if not all((y in wg1 or y in w_pi_set) for y in w_po_set):
        return wid, 0, None
    tag = f"eg{os.getpid()%10000}_{wid}"
    ren = {u: f"{tag}_{u}" for u in wg1 if u not in w_po_set and u not in w_pi_set and u not in W}
    ren_g = {ren.get(u, u): ([ren.get(x, x) for x in ins], rows) for u, (ins, rows) in wg1.items()}
    dlut = st1[0] - st0[0]
    print(f"  [EGRAPH {wid:02d}] CERTIFIED LOCAL CEC PASS: {st0[0]} -> {st1[0]} (dLUT={dlut:+d}, dEdge={st1[1]-st0[1]:+d}) | |W|={len(W)} | {time.time()-t0:.2f}s", flush=True)
    return wid, dlut, (W, ren_g)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    ap.add_argument("--mode", choices=["size", "depth"], required=True)
    ap.add_argument("--win-size", type=int, default=22)
    ap.add_argument("--n-windows", type=int, default=80)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = f"v6_eg_{os.getpid()}"
    os.makedirs(work_dir, exist_ok=True)
    st_init = hws.abc_stats(args.inp)
    pis, pos, gates = chf.parse_blif(args.inp)
    po_set = set(pos)
    topo, topo_pos, fouts, fo_all, arr, req, _ = hws.build_graph_info(pis, pos, gates)
    wins = extract_small_convex_windows(topo, topo_pos, gates, po_set, fouts, fo_all, arr,
                                        target_sz=args.win_size, n_win=args.n_windows, seed=args.seed)
    print(f"=== Anchored E-GRAPH LUT-6 SURGERY: {args.inp} ({args.mode}, {st_init[0]}/{st_init[2]}L, {len(wins)} windows, W={args.workers}) ===", flush=True)

    splices = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(attack_win, wid, W, wp, wo, gates, arr, req, args.mode, work_dir, args.iters)
                for wid, W, wp, wo in wins]
        for fu in as_completed(futs):
            wid, dlut, payload = fu.result()
            if payload is not None and dlut < 0:
                splices.append(payload)

    if not splices:
        shutil.copy2(args.inp, args.outp)
        print(f"=== E-GRAPH DONE: 0 wins ({time.time()-t0:.1f}s) ===", flush=True)
        shutil.rmtree(work_dir, ignore_errors=True)
        return

    new_gates = dict(gates)
    for W, ren_g in splices:
        for u in W:
            if u in new_gates: del new_gates[u]
        new_gates.update(ren_g)
    raw_out = os.path.join(work_dir, "global_raw.blif")
    chf.write_blif(raw_out, pis, pos, new_gates)
    PATCH = os.path.join(REPO_ROOT, "tool", "verify", "patch_preserve_blif.py")
    subprocess.run(["python3", PATCH, args.inp, raw_out, args.outp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not os.path.exists(args.outp): shutil.copy2(raw_out, args.outp)
    st_out = hws.abc_stats(args.outp)
    print(f"=== E-GRAPH COMPLETE ({len(splices)}/{len(wins)} windows spliced, {time.time()-t0:.1f}s) ===", flush=True)
    print(f"  IN : {st_init[0]} LUT / {st_init[2]}L ({st_init[1]}e)", flush=True)
    print(f"  OUT: {st_out[0]} LUT / {st_out[2]}L ({st_out[1]}e) | dLUT={st_out[0]-st_init[0]:+d} dLev={st_out[2]-st_init[2]:+d} dEdge={st_out[1]-st_init[1]:+d}", flush=True)
    shutil.rmtree(work_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
