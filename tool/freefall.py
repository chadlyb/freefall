#!/usr/bin/env python3
"""
freefall.py — Unified CLI for the Freefall LUT-6 Network Optimizer
==================================================================
Profiles:
  - drain     : Fast exact discrete basin drain (Move 33, 25v2b, 26v2, 27, 28, 29, 31v2, 15, 32v3, 34)
  - wave      : Full Wave 9 search (GNN-10.2 + Policy-4H + Move 8 Fission + Move 15 + Move 32 v3 + MAP-Elites)
  - giant     : Convex Hot-Window Neural Surgery v3 (--bounds + GNN-10.2 + Policy-4H + Move 15) for 15k-557k LUTs
  - egraph    : Anchored {XOR, AND, NOT, MUX} Equality-Saturation E-Graph + Direct K=6 Cut Extraction
  - merge     : Semantic Choice-Graph Merger (&fraig + CP-SAT Exact Cover; inspired by Kvanta PR #155)
  - cmsa      : Closed-Loop CMSA + [a_min, r_max] Depth-Budget Fusion (Fat-Depth + Slim-Area Hybrid)
  - lns       : Convex Hot-Window Hierarchical CP-SAT LNS (scales &fraig + CP-SAT to 3.8k-557k LUTs)
  - aig-merge : AIG Choice-Graph Cross-Variant K=6 Cut Enumeration + Warm-Start CP-SAT Exact Extraction

Examples:
  python3 tool/freefall.py --in circuit.blif --out opt.blif --mode size --profile drain --verify
  python3 tool/freefall.py --in circuit.blif --out opt.blif --mode depth --profile cmsa --workers 4 --verify
  python3 tool/freefall.py --in large.blif --out opt.blif --mode size --profile lns --workers 4 --verify
"""
import os, sys, shutil, re, time, argparse, subprocess

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR   = os.path.join(REPO_ROOT, "bin")
TOOL_DIR  = os.path.join(REPO_ROOT, "tool")
VERIFY_DIR= os.path.join(TOOL_DIR, "verify")
ABC       = os.environ.get("ABC_BIN") or shutil.which("yosys-abc") or shutil.which("abc") or "/Users/agent/oss-cad-suite/bin/yosys-abc"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

DRAIN_CASCADE = [
    ("move33_fanout_peel_collapse_c11", ["--rounds", "8"]),
    ("move25_v2b_nd_mffc_c11",          ["--rounds", "10"]),
    ("move26_v2_joint_mffc_c11",        ["--rounds", "12"]),
    ("move27_free_catalyst_mffc_c11",   ["--rounds", "10"]),
    ("move28_joint_freecat_c11",        ["--rounds", "10"]),
    ("move29_wide12_tree_mffc_c11",     ["--rounds", "10"]),
    ("move31_v2_sdc_odc_c11",           ["--rounds", "8", "--max-c1", "11", "--max-c2", "9"]),
    ("move15_border_secant_c11",        ["--rounds", "6"]),
    ("move32_v3_core_brot_c11",         ["--rounds", "6"]),
    ("move34_triple_index_joint_c11",   ["--rounds", "4"]),
    ("move25_v4_bistar_c11",            ["--rounds", "6"]),
    ("move33_fanout_peel_collapse_c11", ["--rounds", "6"]),
    ("move25_v2b_nd_mffc_c11",          ["--rounds", "8"]),
]

def abc_stats(path):
    if not os.path.exists(ABC):
        return None
    r = subprocess.run([ABC, "-q", f"read_blif {path}; &get -m; &ps"], capture_output=True, text=True, timeout=120)
    m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None

def run_drain(inp, outp, mode):
    cur = inp; tmps = []
    for idx, (name, extra) in enumerate(DRAIN_CASCADE):
        b = os.path.join(BIN_DIR, name)
        if not os.path.exists(b):
            raise FileNotFoundError(f"Missing binary {b}. Run `make` from repo root first.")
        nxt = f"{outp}.d{idx}.blif"
        r = subprocess.run([b, "--in", cur, "--out", nxt, "--mode", mode] + extra,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r.returncode == 0 and os.path.exists(nxt):
            cur = nxt; tmps.append(nxt)
    shutil.copy2(cur, outp)
    for f in tmps:
        if os.path.exists(f): os.remove(f)

def main():
    ap = argparse.ArgumentParser(description="Freefall LUT-6 Network Optimizer")
    ap.add_argument("--in", dest="inp", required=True, help="Input LUT-6 BLIF file")
    ap.add_argument("--out", dest="outp", required=True, help="Output LUT-6 BLIF file")
    ap.add_argument("--mode", choices=["size", "depth"], default="size", help="Optimization objective")
    ap.add_argument(
        "--profile",
        choices=["drain", "wave", "giant", "egraph", "merge", "cmsa", "lns", "aig-merge"],
        default="drain",
    )
    ap.add_argument("--workers", type=int, default=4, help="Parallel worker threads")
    ap.add_argument("--win-size", type=int, default=900, help="Window size for giant/egraph/lns profiles")
    ap.add_argument("--n-windows", type=int, default=20, help="Number of windows for giant/egraph/lns profiles")
    ap.add_argument("--passes", type=int, default=3, help="ALNS outer passes (lns profile)")
    ap.add_argument("--fission", type=int, default=6, help="Move 8 controlled +1 fission budget (giant profile)")
    ap.add_argument("--cycles", type=int, default=12, help="Search cycles (wave profile)")
    ap.add_argument("--n-variants", type=int, default=24, help="Diverse variants to generate (merge/lns/aig-merge)")
    ap.add_argument("--iters", type=int, default=3, help="CMSA outer iterations (cmsa profile)")
    ap.add_argument("--batch", type=int, default=8, help="Variants per CMSA iteration (cmsa profile)")
    ap.add_argument("--max-age", type=int, default=2, help="Archive aging threshold (cmsa profile)")
    ap.add_argument("--max-cuts", type=int, default=12, help="Top-P K=6 cuts per AIG class (aig-merge profile)")
    ap.add_argument("--extra", nargs="*", default=[], help="Extra equivalent BLIF variants (merge/cmsa/aig-merge)")
    ap.add_argument("--merge-time", type=int, default=90, help="CP-SAT time budget in seconds (merge/cmsa/lns/aig-merge)")
    ap.add_argument("--verify", action="store_true", help="Verify output equivalence with Stock ABC cec -n")
    args = ap.parse_args()

    t0 = time.time()
    st0 = abc_stats(args.inp)
    if st0:
        print(f"[FREEFALL {args.profile}/{args.mode}] IN : {st0[0]} LUT / {st0[2]}L ({st0[1]}e)", flush=True)

    if args.profile == "drain":
        run_drain(args.inp, args.outp, args.mode)
    elif args.profile == "giant":
        subprocess.run([
            sys.executable, "-u", os.path.join(TOOL_DIR, "hot_window_surgery.py"),
            "--in", args.inp, "--out", args.outp, "--mode", args.mode,
            "--win-size", str(args.win_size), "--n-windows", str(args.n_windows),
            "--workers", str(args.workers), "--fission", str(args.fission),
        ], check=True)
    elif args.profile == "egraph":
        wsz = args.win_size if args.win_size <= 45 else 24
        subprocess.run([
            sys.executable, "-u", os.path.join(TOOL_DIR, "egraph_window_opt.py"),
            "--in", args.inp, "--out", args.outp, "--mode", args.mode,
            "--win-size", str(wsz), "--n-windows", str(args.n_windows),
            "--workers", str(args.workers),
        ], check=True)
    elif args.profile == "merge":
        cmd = [
            sys.executable, "-u", os.path.join(TOOL_DIR, "fraig_merger.py"),
            "--in", args.inp, "--out", args.outp, "--mode", args.mode,
            "--n-variants", str(args.n_variants), "--time", str(args.merge_time),
            "--workers", str(args.workers),
        ]
        if args.extra:
            cmd += ["--extra"] + list(args.extra)
        subprocess.run(cmd, check=True)
    elif args.profile == "cmsa":
        cmd = [
            sys.executable, "-u", os.path.join(TOOL_DIR, "cmsa_depth_fusion.py"),
            "--in", args.inp, "--out", args.outp, "--mode", args.mode,
            "--iters", str(args.iters), "--batch", str(args.batch),
            "--max-age", str(args.max_age), "--time", str(args.merge_time),
            "--workers", str(args.workers),
        ]
        if args.extra:
            cmd += ["--extra"] + list(args.extra)
        subprocess.run(cmd, check=True)
    elif args.profile == "lns":
        wsz = args.win_size if args.win_size <= 800 else 600
        cmd = [
            sys.executable, "-u", os.path.join(TOOL_DIR, "window_cpsat_lns.py"),
            "--in", args.inp, "--out", args.outp, "--mode", args.mode,
            "--win-size", str(wsz), "--n-windows", str(args.n_windows),
            "--passes", str(args.passes), "--n-variants", str(args.n_variants),
            "--time", str(args.merge_time), "--workers", str(args.workers),
        ]
        subprocess.run(cmd, check=True)
    elif args.profile == "aig-merge":
        cmd = [
            sys.executable, "-u", os.path.join(TOOL_DIR, "aig_choice_k6_cpsat.py"),
            "--in", args.inp, "--out", args.outp, "--mode", args.mode,
            "--n-variants", str(args.n_variants), "--max-cuts", str(args.max_cuts),
            "--time", str(args.merge_time), "--workers", str(args.workers),
        ]
        if args.extra:
            cmd += ["--extra"] + list(args.extra)
        subprocess.run(cmd, check=True)
    elif args.profile == "wave":
        sys.path.insert(0, TOOL_DIR)
        import wave_search as ws
        work = f"/tmp/freefall_wave_{os.getpid()}"
        os.makedirs(work, exist_ok=True)
        name = os.path.splitext(os.path.basename(args.inp))[0]
        ws.assault_track(name, args.mode, args.inp, work, work, cycles=args.cycles)
        best_p = os.path.join(work, f"{name}_best.blif")
        shutil.copy2(best_p if os.path.exists(best_p) else args.inp, args.outp)
        shutil.rmtree(work, ignore_errors=True)

    st1 = abc_stats(args.outp)
    if st0 and st1:
        print(f"[FREEFALL {args.profile}/{args.mode}] OUT: {st1[0]} LUT / {st1[2]}L ({st1[1]}e) | "
              f"dLUT={st1[0]-st0[0]:+d} dLev={st1[2]-st0[2]:+d} dEdge={st1[1]-st0[1]:+d} | {time.time()-t0:.1f}s", flush=True)

    if args.verify:
        r = subprocess.run([ABC, "-q", f"cec -n {args.inp} {args.outp}"], capture_output=True, text=True, timeout=600)
        ok = "Networks are equivalent" in (r.stdout + r.stderr)
        print(f"[FREEFALL VERIFY] Stock ABC cec -n: {'PASS' if ok else 'FAIL'}", flush=True)
        if not ok:
            sys.exit(2)

if __name__ == "__main__":
    main()
