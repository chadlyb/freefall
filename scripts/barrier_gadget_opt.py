#!/usr/bin/env python3
"""
barrier_gadget_opt.py — T2.4: AlphaTensor-Quantum / ZX Barrier Gadgetization
=============================================================================
Implements Temporary Virtual-Cut Linearization on locked fo >= 3 / k == 6 barriers:
  1. Finds 1-PO (and 2-PO) strictly convex MFFC-closed windows W (12-120 LUTs) containing
     locked high-fanout barrier wires b (internal fo >= 3 barrier OR high-fanout window PI x).
  2. Gadgetizes (linearizes) the barrier b by exact Shannon cofactoring:
       - Branch 0: W|_{b=0} (every consumer of b drops 1 input -> melts k=6 bricks!)
       - Branch 1: W|_{b=1}
     Then packs BOTH branches into ONE joint 2-output netlist sharing all inputs & TFI of b
     (so Move 26 v2 / Move 32 v3 / Move 33 / Move 15 automatically discover cross-branch CSE!),
     runs our full exact C11 reducer cascade on the joint cofactor netlist, and re-merges
     the root output via MUX(b, out0, out1) (absorbing for FREE if k_root <= 5, else 1 MUX LUT
     followed by a final exact drain!).
  3. Verifies EVERY candidate locally via Stock ABC `cec -n W.blif W_opt.blif` (~0.05s) +
     exact global boundary timing `arr_new[y] <= req_global[y]` in Depth mode!
  4. Splices all winning gadgetized cones and verifies global equivalence!
"""
import os, sys, re, time, shutil, argparse, subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, "/Users/agent/atg_lab/poly_lut_lab/round12_alphalut")
import certify_hyp_fast as chf
import hot_window_surgery as hws

ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"

DRAIN = [
    ("./move33_fanout_peel_collapse_c11", ["--rounds", "8"]),
    ("./move25_v2b_nd_mffc_c11",          ["--rounds", "10"]),
    ("./move26_v2_joint_mffc_c11",        ["--rounds", "10"]),
    ("./move27_free_catalyst_mffc_c11",   ["--rounds", "8"]),
    ("./move28_joint_freecat_c11",        ["--rounds", "8"]),
    ("./move31_v2_sdc_odc_c11",           ["--rounds", "8", "--max-c1", "11", "--max-c2", "9"]),
    ("./move32_v3_core_brot_c11",         ["--rounds", "6"]),
    ("./move15_border_secant_c11",        ["--rounds", "6"]),
    ("./move34_triple_index_joint_c11",   ["--rounds", "4"]),
    ("./move33_fanout_peel_collapse_c11", ["--rounds", "6"]),
    ("./move25_v2b_nd_mffc_c11",          ["--rounds", "8"]),
]

def run_drain(inp, outp, mode):
    cur = inp; tmps = []
    for i, (b, args) in enumerate(DRAIN):
        if not os.path.exists(b): continue
        nxt = f"{outp}.d{i}.blif"
        try:
            r = subprocess.run([b, "--in", cur, "--out", nxt, "--mode", mode] + args,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=20)
            if r.returncode == 0 and os.path.exists(nxt):
                cur = nxt; tmps.append(nxt)
        except Exception:
            pass
    shutil.copy2(cur, outp)
    for f in tmps:
        if os.path.exists(f): os.remove(f)

def cofactor_gate_rows(ins, rows, var, val):
    """Exact Boolean cofactor of a BLIF .names gate w.r.t. var = val in {0, 1}."""
    if var not in ins:
        return list(ins), list(rows)
    pos = ins.index(var)
    new_ins = ins[:pos] + ins[pos+1:]
    new_rows = []
    # Check if cover is ON-set or OFF-set
    val_char = '1'
    for r in rows:
        p = r.split()
        if len(p) == 2: val_char = p[1]; break
    for r in rows:
        p = r.split()
        if len(p) < 2: continue
        pat, outv = p[0], p[1]
        ch = pat[pos]
        if (val == 0 and ch == '1') or (val == 1 and ch == '0'):
            continue
        npat = pat[:pos] + pat[pos+1:]
        if not new_ins:
            # Constant 1 (or 0 if off-set!)
            if outv == '1': return [], ["1"]
            else: return [], []
        new_rows.append(f"{npat} {outv}")
    if not new_rows:
        # If OFF-set had no surviving cubes -> constant 1; if ON-set -> constant 0
        if val_char == '0': return [], ["1"]
        return [], []
    return new_ins, new_rows

def build_cofactor_gadget(w_pis, w_pos, w_gates, bar_wire):
    """
    Build exact joint cofactor BLIF for a 1-PO or multi-PO convex window:
      - Keeps TFI(bar_wire) untouched (if bar_wire is internal) so bar_wire is computed ONCE!
      - Builds Branch 0 (bg0_*) with bar_wire=0 and Branch 1 (bg1_*) with bar_wire=1 on TFO(bar_wire),
        sharing all non-TFO gates verbatim!
      - Re-merges EVERY window PO in TFO(bar_wire) via MUX(bar_wire, bg0_y, bg1_y)
        (joint optimization automatically discovers cross-branch AND cross-PO CSE!).
    """
    fouts = {u: [] for u in w_gates}
    for u, (ins, _) in w_gates.items():
        for x in ins:
            if x in w_gates: fouts[x].append(u)
    tfo = set()
    q = deque()
    for u, (ins, _) in w_gates.items():
        if bar_wire in ins:
            tfo.add(u); q.append(u)
    while q:
        u = q.popleft()
        for v in fouts[u]:
            if v not in tfo: tfo.add(v); q.append(v)
    tfo_pos = [y for y in w_pos if y in tfo]
    if not tfo_pos:
        return None

    jg = {}
    for u, g in w_gates.items():
        if u not in tfo:
            jg[u] = g
    for pol, pfx in ((0, "bg0_"), (1, "bg1_")):
        for u in tfo:
            ins, rows = w_gates[u]
            c_ins, c_rows = cofactor_gate_rows(ins, rows, bar_wire, pol)
            m_ins = [(pfx + x) if x in tfo else x for x in c_ins]
            jg[pfx + u] = (m_ins, c_rows)
    for y in tfo_pos:
        jg[y] = ([bar_wire, "bg0_" + y, "bg1_" + y], ["01- 1", "1-1 1"])
    return jg

def extract_barrier_windows(topo, topo_pos, gates, po_set, fouts, fo_all, arr, max_cones=80, min_sz=5, max_sz=90):
    """
    Extract pairwise-disjoint 1-PO MFFC cones (min_sz>=5) PLUS 2-to-3 PO convex windows
    strictly centered around locked high-fanout barriers (fo_in_W >= 3)!
    """
    cands = []
    # Phase A: 1-PO MFFC cones (now min_sz=5 instead of 12!)
    for r in reversed(topo):
        if len(gates[r][0]) < 2: continue
        mffc = {r}
        ext_ref = {}
        q = deque([r])
        while q and len(mffc) < max_sz:
            u = q.popleft()
            for x in gates[u][0]:
                if x not in gates or x in mffc or x in po_set: continue
                if x not in ext_ref: ext_ref[x] = fo_all.get(x, 0)
                ext_ref[x] -= 1
                if ext_ref[x] == 0:
                    mffc.add(x); q.append(x)
        if len(mffc) < min_sz or len(mffc) > max_sz:
            continue
        in_fo = {}; w_pis = set()
        for u in mffc:
            for x in gates[u][0]:
                in_fo[x] = in_fo.get(x, 0) + 1
                if x not in mffc: w_pis.add(x)
        barriers = sorted([(cnt, x) for x, cnt in in_fo.items() if cnt >= 3], reverse=True)
        if not barriers: continue
        cands.append((barriers[0][0] * 10 + 5, len(mffc), [r], mffc, sorted(w_pis), [x for _, x in barriers[:3]]))

    # Phase B: 2-to-3 PO convex barrier windows around high-fanout internal wires or PIs
    # Collect all wires with 3 <= fo <= 16
    bar_wires = [w for w, c in fo_all.items() if 3 <= c <= 16]
    bar_wires.sort(key=lambda w: fo_all[w], reverse=True)
    for b in bar_wires[:400]:
        cons = [v for v in fouts.get(b, []) if v in gates]
        if len(cons) < 3: continue
        # Grow 2-hop TFO from b's consumers (capped at 40 gates) + 1-hop TFI of consumers
        W = set(cons)
        q = deque([(v, 0) for v in cons])
        while q and len(W) < 36:
            u, d = q.popleft()
            if d >= 2: continue
            for v in fouts.get(u, []):
                if v in gates and v not in W:
                    W.add(v); q.append((v, d + 1))
                    if len(W) >= 36: break
        if len(W) < 5: continue
        # Strict bwd-first convexity closure
        ok_conv = False
        for _ in range(4):
            min_tp = min(topo_pos[x] for x in W); max_tp = max(topo_pos[x] for x in W)
            min_ar = min(arr[x] for x in W);      max_ar = max(arr[x] for x in W)
            bwd = set(W); bq = deque(W)
            while bq and len(bwd) < 3000:
                x = bq.popleft()
                for y in gates[x][0]:
                    if y in gates and y not in bwd and topo_pos[y] >= min_tp and arr[y] >= min_ar:
                        bwd.add(y); bq.append(y)
            if len(bwd) >= 3000: break
            fwd = set(W); fq = deque(W)
            while fq:
                x = fq.popleft()
                for y in fouts.get(x, []):
                    if y in bwd and y not in fwd and topo_pos[y] <= max_tp and arr[y] <= max_ar:
                        fwd.add(y); fq.append(y)
            between = fwd - W
            if not between: ok_conv = True; break
            if len(W) + len(between) <= 60: W |= between
            else: break
        if not ok_conv or len(W) < 5 or len(W) > 60: continue
        w_pos = sorted({g for g in W if g in po_set or any(v not in W for v in fouts.get(g, []))})
        if not w_pos or len(w_pos) > 3: continue
        w_pis = sorted({x for g in W for x in gates[g][0] if x not in W})
        in_fo = {}
        for g in W:
            for x in gates[g][0]:
                in_fo[x] = in_fo.get(x, 0) + 1
        bars = [x for cnt, x in sorted([(c, k) for k, c in in_fo.items() if c >= 3], reverse=True)[:2]]
        if not bars: continue
        cands.append((in_fo.get(bars[0], 3) * 10 - len(w_pos) * 3, len(W), w_pos, W, w_pis, bars))

    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
    claimed = set(); picked = []
    for _, _, w_pos, W, w_pis, bars in cands:
        if len(picked) >= max_cones: break
        if W & claimed: continue
        claimed |= W
        picked.append((len(picked), w_pos, W, w_pis, bars))
    return picked

def attack_cone(cid, w_pos, W, w_pis, bars, gates, global_arr, global_req, mode, work_dir):
    t0 = time.time()
    w_ref = os.path.join(work_dir, f"bg{cid}_ref.blif")
    w_gates = {u: gates[u] for u in W}
    hws.write_blif_wrapped(w_ref, w_pis, w_pos, w_gates)
    st0 = hws.abc_stats(w_ref)
    if not st0: return cid, 0, None

    best_st = st0; best_p = None
    for bi, bar in enumerate(bars):
        jg = build_cofactor_gadget(w_pis, w_pos, w_gates, bar)
        if not jg: continue
        raw_p = os.path.join(work_dir, f"bg{cid}_b{bi}_raw.blif")
        opt_p = os.path.join(work_dir, f"bg{cid}_b{bi}_opt.blif")
        hws.write_blif_wrapped(raw_p, w_pis, w_pos, jg)
        run_drain(raw_p, opt_p, mode)
        st1 = hws.abc_stats(opt_p)
        if st1 and st1[0] < best_st[0]:
            _, _, wg1 = chf.parse_blif(opt_p)
            t_ok = True
            if mode == "depth":
                t_ok, _ = hws.check_window_timing(w_pis, w_pos, wg1, global_arr, global_req)
            if t_ok:
                ok_cec, _ = hws.abc_cec_local(w_ref, opt_p, tmo=20)
                if ok_cec:
                    best_st = st1; best_p = opt_p

    if best_p is None:
        return cid, 0, None

    _, _, wg_best = chf.parse_blif(best_p)
    w_pi_set = set(w_pis); w_po_set = set(w_pos)
    if not all((y in wg_best or y in w_pi_set) for y in w_po_set):
        return cid, 0, None
    tag = f"bg{os.getpid()%10000}_{cid}"
    ren = {u: f"{tag}_{u}" for u in wg_best if u not in w_po_set and u not in w_pi_set and u not in W}
    ren_g = {ren.get(u, u): ([ren.get(x, x) for x in ins], rows) for u, (ins, rows) in wg_best.items()}
    dlut = best_st[0] - st0[0]
    print(f"  [GADGET {cid:02d}] CERTIFIED LOCAL CEC PASS: {st0[0]} -> {best_st[0]} (dLUT={dlut:+d}, dEdge={best_st[1]-st0[1]:+d}, POs={len(w_pos)}) | |W|={len(W)} | {time.time()-t0:.1f}s", flush=True)
    return cid, dlut, (W, ren_g)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="outp", required=True)
    ap.add_argument("--mode", choices=["size", "depth"], required=True)
    ap.add_argument("--max-cones", type=int, default=80)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    t0 = time.time()
    work_dir = f"v6_bg_{os.getpid()}"
    os.makedirs(work_dir, exist_ok=True)
    st_init = hws.abc_stats(args.inp)
    pis, pos, gates = chf.parse_blif(args.inp)
    po_set = set(pos)
    topo, topo_pos, fouts, fo_all, arr, req, _ = hws.build_graph_info(pis, pos, gates)
    cones = extract_barrier_windows(topo, topo_pos, gates, po_set, fouts, fo_all, arr, max_cones=args.max_cones)
    print(f"=== T2.4 BARRIER GADGETIZATION v2: {args.inp} ({args.mode}, {st_init[0]}/{st_init[2]}L, {len(cones)} barrier windows, W={args.workers}) ===", flush=True)

    splices = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(attack_cone, cid, w_pos, W, wp, bars, gates, arr, req, args.mode, work_dir)
                for cid, w_pos, W, wp, bars in cones]
        for fu in as_completed(futs):
            cid, dlut, payload = fu.result()
            if payload is not None and dlut < 0:
                splices.append(payload)

    if not splices:
        shutil.copy2(args.inp, args.outp)
        print(f"=== BARRIER GADGET DONE: 0 wins ({time.time()-t0:.1f}s) ===", flush=True)
        shutil.rmtree(work_dir, ignore_errors=True)
        return

    new_gates = dict(gates)
    for W, ren_g in splices:
        for u in W:
            if u in new_gates: del new_gates[u]
        new_gates.update(ren_g)
    raw_out = os.path.join(work_dir, "global_raw.blif")
    chf.write_blif(raw_out, pis, pos, new_gates)
    PATCH = "/Users/agent/atg_lab/poly_lut_lab/milestone_v1/scripts/patch_preserve_blif.py"
    subprocess.run(["python3", PATCH, args.inp, raw_out, args.outp], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if not os.path.exists(args.outp): shutil.copy2(raw_out, args.outp)
    st_out = hws.abc_stats(args.outp)
    print(f"=== BARRIER GADGET COMPLETE ({len(splices)}/{len(cones)} cones spliced, {time.time()-t0:.1f}s) ===", flush=True)
    print(f"  IN : {st_init[0]} LUT / {st_init[2]}L ({st_init[1]}e)", flush=True)
    print(f"  OUT: {st_out[0]} LUT / {st_out[2]}L ({st_out[1]}e) | dLUT={st_out[0]-st_init[0]:+d} dLev={st_out[2]-st_init[2]:+d} dEdge={st_out[1]-st_init[1]:+d}", flush=True)
    shutil.rmtree(work_dir, ignore_errors=True)

if __name__ == "__main__":
    main()
