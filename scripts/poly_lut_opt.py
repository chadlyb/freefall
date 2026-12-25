#!/usr/bin/env python3
"""
poly_lut_opt.py — Unified 5-Pillar Fixed-Point + Continuous-Potential Plateau Annealing Optimizer (Milestone v2.0)

Executes the O(N_LUT) 5-Pillar Outer Fixed-Point Loop:
  Cycle t = 1 .. max_cycles:
    Pillar 1 (zerosat_c11_v2)   : Local Care Sets (L<=14 SDC, W<=14 CODC) + K<=15 Non-Disjoint Chromatic
    Pillar 2 (k25_cegar_c11)    : K in [16..25] Single/Double-Layer Active-Fiber Micro-CEGAR
    Pillar 3 (nlb_cmi_c11)      : 100% Full-DAG Non-Local CMI Basis Discovery
    Pillar 4 (ib4_c11)          : Multi-Output Exact Boolean Information Bottleneck (M<=6, b<=3, |S|=1)
    Pillar 5 (plateau_pump_c11) : Continuous-Potential Iso-LUT Plateau Pumping & Metropolis SA
                                  (Exact 2-LUT Ashenhurst repartitioning + local-cone pin rebinding
                                  guided by Psi_fan, Psi_inf, Psi_tc, Psi_spec; strict dLUT<=0, dLev<=0),
                                  triggered on stall (or every cycle with --pump-every-cycle), followed
                                  by Pillars 1-4 cleanup; accepted ONLY if net score strictly improves!

Strict Contest Ranking Discipline:
  - `--mode size`  : accepts a stage iff (lut_new < lut_cur) or (lut_new == lut_cur and lev_new < lev_cur)
  - `--mode depth` : strictly rejects ANY stage with (lev_new > lev_cur); accepts iff (lev_new < lev_cur)
                     or (lev_new == lev_cur and lut_new < lut_cur)
  - Every outer cycle is verbatim-cover patched (`patch_preserve_blif.py`) and optionally certified
    link-by-link via Stock Berkeley ABC (`cec -n` or `&cec`).
"""
import argparse, os, re, shutil, subprocess, sys, tempfile, time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.dirname(SCRIPT_DIR)
BIN_DIR    = os.path.join(REPO_ROOT, "bin")
PATCHER    = os.path.join(SCRIPT_DIR, "patch_preserve_blif.py")
ABC_BIN    = os.environ.get("ABC_BIN", "/Users/agent/oss-cad-suite/bin/yosys-abc")

def abc_ps(blif_path):
    p = subprocess.run([ABC_BIN, "-c", f"read_blif {blif_path}; &get -m; &ps"],
                       text=True, capture_output=True)
    txt = re.sub(r"\x1b\[[0-9;]*m", "", p.stdout + "\n" + p.stderr)
    m = re.search(r"lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)", txt)
    if not m:
        raise RuntimeError(f"ABC &ps failed on {blif_path}: {txt[-300:]}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))

def abc_cec(base_blif, opt_blif, use_gia=False):
    t0 = time.time()
    if use_gia:
        with tempfile.TemporaryDirectory() as td:
            a1 = os.path.join(td, "b.aig"); a2 = os.path.join(td, "o.aig")
            subprocess.run([ABC_BIN, "-q", f"read_blif {base_blif}; strash; write_aiger {a1}"], check=True)
            subprocess.run([ABC_BIN, "-q", f"read_blif {opt_blif}; strash; write_aiger {a2}"], check=True)
            p = subprocess.run([ABC_BIN, "-q", f"&cec {a1} {a2}"], text=True, capture_output=True)
    else:
        p = subprocess.run([ABC_BIN, "-q", f"cec -n {base_blif} {opt_blif}"], text=True, capture_output=True)
    out = (p.stdout + "\n" + p.stderr).strip()
    ok = ("Networks are equivalent" in out) and ("NOT EQUIVALENT" not in out.upper())
    last = out.splitlines()[-1] if out else "ERR"
    return ok, time.time() - t0, last

def is_strictly_better(mode, old_lut, old_lev, new_lut, new_lev):
    if mode == "depth":
        if new_lev > old_lev: return False
        return (new_lev < old_lev) or (new_lut < old_lut)
    else:
        return (new_lut < old_lut) or (new_lut == old_lut and new_lev < old_lev)

def run_stage(name, cmd, cur_blif, out_blif, mode, cur_lut, cur_edge, cur_lev):
    t0 = time.time()
    p = subprocess.run(cmd, text=True, capture_output=True)
    dt = time.time() - t0
    if p.returncode != 0 or not os.path.exists(out_blif):
        print(f"    [{name:10s}] ERROR rc={p.returncode} ({dt:.1f}s): {p.stderr[:200]}", flush=True)
        return cur_blif, cur_lut, cur_edge, cur_lev, False
    nlut, nedge, nlev = abc_ps(out_blif)
    accept = is_strictly_better(mode, cur_lut, cur_lev, nlut, nlev)
    tag = "KEEP" if accept else ("REJ(dLev)" if (mode == "depth" and nlev > cur_lev) else "HOLD")
    print(f"    [{name:10s}] {cur_lut:6d}/{cur_lev:4d}L -> {nlut:6d}/{nlev:4d}L "
          f"(dLUT={nlut-cur_lut:+5d}, dEdge={nedge-cur_edge:+6d}, dLev={nlev-cur_lev:+3d}) | {dt:6.1f}s | {tag}",
          flush=True)
    if accept:
        return out_blif, nlut, nedge, nlev, True
    return cur_blif, cur_lut, cur_edge, cur_lev, False

def main():
    ap = argparse.ArgumentParser(description="Unified 5-Pillar O(N_LUT) LUT-6 Optimizer (v2.0)")
    ap.add_argument("--in", dest="inp", required=True, help="Input LUT-6 BLIF")
    ap.add_argument("--out", dest="out", required=True, help="Output LUT-6 BLIF (verbatim-patched)")
    ap.add_argument("--mode", choices=["size", "depth"], default="size")
    ap.add_argument("--cycles", type=int, default=3, help="Max outer fixed-point cycles")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=12000)
    ap.add_argument("--max-cone", type=int, default=16000, help="Max union TFI cone for nlb_cmi_c11")
    ap.add_argument("--anneal", action="store_true", help="Enable Pillar 5 Continuous-Potential Plateau Pumping + IB4 Neutral Escape on stall")
    ap.add_argument("--pump-obj", choices=["inf", "tc", "fan", "spec", "var", "combo"], default="fan",
                    help="Continuous potential for Pillar 5 plateau_pump_c11")
    ap.add_argument("--sa-temp", type=float, default=0.0, help="Iso-LUT Metropolis SA temperature for Pillar 5 (e.g. 0.12)")
    ap.add_argument("--pump-every-cycle", action="store_true", help="Run Pillar 5 continuous plateau pump inside every cycle")
    ap.add_argument("--cert", action="store_true", help="Certify every accepted cycle link with Stock ABC cec -n")
    ap.add_argument("--gia-cec", action="store_true", help="Use Gia &cec instead of cec -n when --cert is enabled")
    args = ap.parse_args()

    t_start = time.time()
    cur_lut, cur_edge, cur_lev = abc_ps(args.inp)
    orig_lut, orig_edge, orig_lev = cur_lut, cur_edge, cur_lev
    print(f"=== POLY-LUT-OPT v2.0 (5-Pillar Fixed-Point + Continuous Plateau Annealing | mode={args.mode} | threads={args.threads} | pump={args.pump_obj} T={args.sa_temp}) ===", flush=True)
    print(f"  Input : {os.path.basename(args.inp)} -> LUT={orig_lut}, Edge={orig_edge} ({orig_edge/max(1,orig_lut):.3f}/L), Lev={orig_lev}", flush=True)

    with tempfile.TemporaryDirectory(prefix="polylut_") as work:
        cur_blif = os.path.join(work, "cur.blif")
        shutil.copy2(args.inp, cur_blif)
        anneal_used = 0

        for cyc in range(1, args.cycles + 1):
            print(f"\n  --- Outer Cycle {cyc}/{args.cycles} (start: {cur_lut} LUT / {cur_lev}L, {cur_edge/max(1,cur_lut):.3f} edge/L) ---", flush=True)
            cyc_start_lut, cyc_start_lev = cur_lut, cur_lev
            cyc_base = os.path.join(work, f"c{cyc}_base.blif")
            shutil.copy2(cur_blif, cyc_base)

            # Optional per-cycle Pillar 5 Continuous Plateau Pump
            if args.pump_every_cycle:
                op = os.path.join(work, f"c{cyc}_p5.blif")
                t0 = time.time()
                subprocess.run([os.path.join(BIN_DIR, "plateau_pump_c11"),
                                "--in", cur_blif, "--out", op, "--obj", args.pump_obj,
                                "--mode", args.mode, "--rounds", "4",
                                "--sa-temp", str(args.sa_temp), "--seed", str(cyc * 17)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if os.path.exists(op):
                    pl, pe, plv = abc_ps(op)
                    if not (args.mode == "depth" and plv > cur_lev):
                        print(f"    [P5:{args.pump_obj:6s}] {cur_lut:6d}/{cur_lev:4d}L -> {pl:6d}/{plv:4d}L "
                              f"(dLUT={pl-cur_lut:+5d}, dEdge={pe-cur_edge:+6d}, dLev={plv-cur_lev:+3d}) | {time.time()-t0:6.1f}s | PUMP", flush=True)
                        cur_blif, cur_lut, cur_edge, cur_lev = op, pl, pe, plv

            # Pillar 1: Zero-SAT Local Care Sets + K<=15 Non-Disjoint Chromatic
            o1 = os.path.join(work, f"c{cyc}_p1.blif")
            cur_blif, cur_lut, cur_edge, cur_lev, _ = run_stage(
                "P1:C11v2", [os.path.join(BIN_DIR, "zerosat_c11_v2"),
                             "--in", cur_blif, "--out", o1, "--mode", args.mode,
                             "--rounds", "4", "--max-k", "15", "--threads", str(args.threads),
                             "--seeds", str(args.seeds)],
                cur_blif, o1, args.mode, cur_lut, cur_edge, cur_lev)

            # Pillar 2: K=16..25 Single/Double-Layer Active-Fiber Micro-CEGAR
            o2 = os.path.join(work, f"c{cyc}_p2.blif")
            cur_blif, cur_lut, cur_edge, cur_lev, _ = run_stage(
                "P2:K25", [os.path.join(BIN_DIR, "k25_cegar_c11"),
                           "--in", cur_blif, "--out", o2, "--mode", args.mode,
                           "--rounds", "3", "--max-k", "25", "--threads", str(args.threads),
                           "--seeds", str(max(4000, args.seeds // 2))],
                cur_blif, o2, args.mode, cur_lut, cur_edge, cur_lev)

            # Pillar 3: 100% Full-DAG Non-Local CMI Basis Discovery
            o3 = os.path.join(work, f"c{cyc}_p3.blif")
            cur_blif, cur_lut, cur_edge, cur_lev, _ = run_stage(
                "P3:NLB", [os.path.join(BIN_DIR, "nlb_cmi_c11"),
                           "--in", cur_blif, "--out", o3, "--mode", args.mode,
                           "--rounds", "4", "--threads", str(args.threads),
                           "--max-cone", str(args.max_cone), "--min-mffc", "2"],
                cur_blif, o3, args.mode, cur_lut, cur_edge, cur_lev)

            # Pillar 4: Multi-Output Exact Boolean Information-Bottleneck (M<=6, b<=3, |S|=1)
            o4 = os.path.join(work, f"c{cyc}_p4.blif")
            cur_blif, cur_lut, cur_edge, cur_lev, p4_won = run_stage(
                "P4:IB4", [os.path.join(BIN_DIR, "ib4_c11"),
                           "--in", cur_blif, "--out", o4, "--mode", args.mode,
                           "--rounds", "4", "--min-k", "10", "--max-k", "25",
                           "--max-kres", "15", "--max-m", "6", "--max-box", "26",
                           "--threads", str(args.threads), "--seeds", str(args.seeds)],
                cur_blif, o4, args.mode, cur_lut, cur_edge, cur_lev)

            if p4_won:
                o5 = os.path.join(work, f"c{cyc}_p1b.blif")
                cur_blif, cur_lut, cur_edge, cur_lev, _ = run_stage(
                    "P1b:C11v2", [os.path.join(BIN_DIR, "zerosat_c11_v2"),
                                  "--in", cur_blif, "--out", o5, "--mode", args.mode,
                                  "--rounds", "4", "--max-k", "15", "--threads", str(args.threads),
                                  "--seeds", str(args.seeds)],
                    cur_blif, o5, args.mode, cur_lut, cur_edge, cur_lev)

            improved = is_strictly_better(args.mode, cyc_start_lut, cyc_start_lev, cur_lut, cur_lev)

            # Stall Escape: Pillar 5 Continuous-Potential Plateau Pumping -> P1+P3+P4 (or IB4 Neutral Escape)!
            if (not improved) and args.anneal and anneal_used < 2:
                anneal_used += 1
                print(f"    [ANNEAL #{anneal_used} ] Stalled -> Pillar 5 Continuous Plateau Pump ({args.pump_obj}, T={args.sa_temp}) + IB4 neutral -> P1/P3/P4...", flush=True)
                op5 = os.path.join(work, f"c{cyc}_ann_p5.blif")
                oa  = os.path.join(work, f"c{cyc}_ann_ib4.blif")
                ob  = os.path.join(work, f"c{cyc}_ann_p1.blif")
                oc  = os.path.join(work, f"c{cyc}_ann_p3.blif")
                od  = os.path.join(work, f"c{cyc}_ann_p4.blif")
                subprocess.run([os.path.join(BIN_DIR, "plateau_pump_c11"),
                                "--in", cur_blif, "--out", op5, "--obj", args.pump_obj,
                                "--mode", args.mode, "--rounds", "4",
                                "--sa-temp", str(args.sa_temp), "--seed", str(anneal_used * 31)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                src_next = op5 if os.path.exists(op5) else cur_blif
                subprocess.run([os.path.join(BIN_DIR, "ib4_c11"),
                                "--in", src_next, "--out", oa, "--mode", args.mode,
                                "--rounds", "2", "--min-k", "10", "--max-k", "22",
                                "--max-kres", "15", "--max-m", "6", "--max-box", "24",
                                "--allow-neutral", "--threads", str(args.threads),
                                "--seeds", str(min(8000, args.seeds))],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if os.path.exists(oa):
                    al, ae, alv = abc_ps(oa)
                    print(f"    [ANN-STEP  ] Plateau state: {cur_lut}/{cur_lev}L ({cur_edge}e) -> {al}/{alv}L ({ae}e, dEdge={ae-cur_edge:+d})", flush=True)
                    if not (args.mode == "depth" and alv > cur_lev):
                        subprocess.run([os.path.join(BIN_DIR, "zerosat_c11_v2"),
                                        "--in", oa, "--out", ob, "--mode", args.mode,
                                        "--rounds", "4", "--max-k", "15", "--threads", str(args.threads),
                                        "--seeds", str(args.seeds)],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        subprocess.run([os.path.join(BIN_DIR, "nlb_cmi_c11"),
                                        "--in", ob, "--out", oc, "--mode", args.mode,
                                        "--rounds", "3", "--threads", str(args.threads),
                                        "--max-cone", str(args.max_cone), "--min-mffc", "2"],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        subprocess.run([os.path.join(BIN_DIR, "ib4_c11"),
                                        "--in", oc, "--out", od, "--mode", args.mode,
                                        "--rounds", "3", "--min-k", "10", "--max-k", "25",
                                        "--max-kres", "15", "--max-m", "6", "--max-box", "26",
                                        "--threads", str(args.threads), "--seeds", str(min(8000, args.seeds))],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                        cand = od if os.path.exists(od) else oc
                        cl, ce, clv = abc_ps(cand)
                        if is_strictly_better(args.mode, cur_lut, cur_lev, cl, clv):
                            print(f"    [ANN-WIN!  ] Escaped plateau: {cur_lut}/{cur_lev}L -> {cl}/{clv}L (dLUT={cl-cur_lut:+d}, dLev={clv-cur_lev:+d})!", flush=True)
                            cur_blif, cur_lut, cur_edge, cur_lev = cand, cl, ce, clv
                            improved = True
                        else:
                            print(f"    [ANN-HOLD  ] Post-plateau {cl}/{clv}L did not beat {cur_lut}/{cur_lev}L -> reverting.", flush=True)

            if improved:
                pat = os.path.join(work, f"c{cyc}_pat.blif")
                subprocess.run(["python3", PATCHER, cyc_base, cur_blif, pat], stdout=subprocess.DEVNULL, check=True)
                cur_blif = pat
                cur_lut, cur_edge, cur_lev = abc_ps(cur_blif)
                if args.cert:
                    ok_c, dt_c, msg = abc_cec(cyc_base, cur_blif, use_gia=args.gia_cec)
                    print(f"    [CERT c{cyc}  ] {'PASS' if ok_c else 'FAIL'} ({dt_c:.2f}s) | {msg}", flush=True)
                    if not ok_c:
                        print("    CRITICAL: CEC FAILED! Reverting cycle and aborting!", flush=True)
                        shutil.copy2(cyc_base, cur_blif)
                        cur_lut, cur_edge, cur_lev = abc_ps(cur_blif)
                        sys.exit(2)
            else:
                print(f"  --- Converged at fixed point after Cycle {cyc}! ---", flush=True)
                break

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        subprocess.run(["python3", PATCHER, args.inp, cur_blif, args.out], stdout=subprocess.DEVNULL, check=True)
        flut, fedge, flev = abc_ps(args.out)
        tot_dt = time.time() - t_start
        print(f"\n>>> FINAL: {orig_lut}/{orig_lev}L ({orig_edge}e) -> {flut}/{flev}L ({fedge}e) "
              f"(dLUT={flut-orig_lut:+d}, dLev={flev-orig_lev:+d}) | {tot_dt:.1f}s | out={args.out}", flush=True)

if __name__ == "__main__":
    main()
