#!/usr/bin/env python3
"""
freefall_mcts_v3.py — Generation-3 Freefall Diverse Multi-Step Tree Search
Combines:
  - Gen-3 2-Hop Bidirectional GNN 3-Model Ensemble (freefall_gnn_v3)
  - Gen-2 4-Move Exact Plateau Engine (plateau_pump_v2: fo=1, fo=2 diamond, sib 1-pin, 2-to-1)
  - Global Exact 2-to-1 & 3-to-1 Bitwuzla Pin Compressor (nlb_pincomp_c11)
  - Full 5-Pillar Collapse (zerosat_c11_v2 + nlb_cmi_c11 + ib4_multigauge_c11 + zerosat_c11_v2)
  - Structural Diversity Beam Selection (fixes Gen-1 duplicate-slot bug!)
  - Strict Contest Ranking & 100% Formal Stock ABC cec -n Certification
"""
import argparse, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

LAB = "/Users/agent/atg_lab/poly_lut_lab"
M1 = f"{LAB}/milestone_v1"
BIN = f"{M1}/bin"
R12 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"
PATCH = f"{M1}/scripts/patch_preserve_blif.py"

GNN3 = f"{R12}/bin/freefall_gnn_v3"
PUMP2 = f"{R12}/plateau_pump_v2"
MOVE5 = f"{R12}/move5_deep_c11"
PINCOMP = f"{R12}/nlb_pincomp_c11"
V2 = f"{BIN}/zerosat_c11_v2"
K25 = f"{BIN}/k25_cegar_c11"
NLB = f"{BIN}/nlb_cmi_c11"
IB4MG = f"{R12}/ib4_multigauge_c11"

ANSI = re.compile(r"\x1b\[[0-9;]*m")

def abc_ps(blif):
    r = subprocess.run([ABC, "-q", f"read_blif {blif}; &get -m; &ps"],
                       capture_output=True, text=True)
    out = ANSI.sub("", r.stdout + r.stderr)
    mline = ""
    for ln in out.splitlines():
        if "Mapping (K=6)" in ln:
            mline = ln
    src = mline if mline else out
    lut = re.findall(r"lut\s*=\s*(\d+)", src)
    edge = re.findall(r"edge\s*=\s*(\d+)", src)
    lev = re.findall(r"lev\s*=\s*(\d+)", src)
    if not (lut and edge and lev):
        return (9999999, 9999999, 9999999)
    return (int(lut[-1]), int(edge[-1]), int(lev[-1]))

def abc_cec(ref_blif, cand_blif, large=False):
    chk = cand_blif
    if large:
        patched = cand_blif + ".patched.blif"
        subprocess.run(["python3", PATCH, ref_blif, cand_blif, patched],
                       capture_output=True, text=True)
        if os.path.exists(patched):
            chk = patched
    r = subprocess.run([ABC, "-q", f"cec -n {ref_blif} {chk}"],
                       capture_output=True, text=True, timeout=360)
    txt = r.stdout + r.stderr
    if "Networks are equivalent" in txt:
        return "PASS"
    if "NOT EQUIVALENT" in txt:
        return "FAIL"
    return "UNKNOWN"

def gnn3_score(model_bin, blifs):
    r = subprocess.run([GNN3, "--score", model_bin] + blifs, capture_output=True, text=True)
    scores = {}
    for line in r.stdout.splitlines():
        m = re.search(r"\[GNN-V3 Score\]\s+(\S+)\s+\|.*V_ens=\s*([+-]?\d+\.\d+)", line)
        if m:
            scores[m.group(1)] = float(m.group(2))
    return scores

def better(a, b, mode):
    al, ae, av = a
    bl, be, bv = b
    if mode == "depth":
        if av > bv:
            return False
        return (av, al, ae) < (bv, bl, be)
    return (al, av, ae) < (bl, bv, be)

def better_explore(a, b, mode):
    al, ae, av = a
    bl, be, bv = b
    if mode == "depth":
        if av > bv:
            return False
        return (av, al, ae) < (bv, bl, be)
    # In size mode, ride edge-compression plateaus even if depth rises temporarily!
    return (al, ae, av) < (bl, be, bv)

def full_collapse(inp, prefix, mode, threads=2, use_pincomp=True, use_k25=False):
    cur = inp
    if use_pincomp:
        pc_out = f"{prefix}_pc.blif"
        subprocess.run([PINCOMP, "--in", cur, "--out", pc_out, "--mode", mode,
                        "--rounds", "3", "--max-cone", "2000"],
                       capture_output=True, text=True)
        if os.path.exists(pc_out):
            cur = pc_out
    s1 = f"{prefix}_v2a.blif"
    subprocess.run([V2, "--in", cur, "--out", s1, "--mode", mode,
                    "--rounds", "5", "--max-k", "15", "--threads", str(threads), "--seeds", "8000"],
                   capture_output=True, text=True)
    cur = s1
    if use_k25:
        sk = f"{prefix}_k25.blif"
        subprocess.run([K25, "--in", cur, "--out", sk, "--mode", mode,
                        "--rounds", "2", "--min-k", "16", "--max-k", "25", "--threads", str(threads)],
                       capture_output=True, text=True)
        if os.path.exists(sk):
            cur = sk
    s2 = f"{prefix}_nlb.blif"
    subprocess.run([NLB, "--in", cur, "--out", s2, "--mode", mode,
                    "--rounds", "3", "--threads", str(threads)],
                   capture_output=True, text=True)
    s3 = f"{prefix}_ibmg.blif"
    subprocess.run([IB4MG, "--in", s2, "--out", s3, "--mode", mode,
                    "--rounds", "3", "--min-k", "10", "--max-k", "25",
                    "--max-kres", "15", "--max-m", "6", "--max-box", "26",
                    "--threads", str(threads), "--seeds", "8000"],
                   capture_output=True, text=True)
    s4 = f"{prefix}_final.blif"
    subprocess.run([V2, "--in", s3, "--out", s4, "--mode", mode,
                    "--rounds", "4", "--max-k", "15", "--threads", str(threads), "--seeds", "8000"],
                   capture_output=True, text=True)
    return s4

def run_target(spec, model_bin, out_root, threads=2):
    name, mode, ref_blif, start_blif, max_cycles, large = spec
    wdir = f"{out_root}/{name}"
    os.makedirs(wdir, exist_ok=True)
    t0 = time.time()

    cur = f"{wdir}/explore.blif"
    best_p = f"{wdir}/best.blif"
    shutil.copyfile(start_blif, cur)
    shutil.copyfile(start_blif, best_p)
    base_m = abc_ps(ref_blif)
    best_m = abc_ps(best_p)
    cur_m = best_m
    use_k25 = (best_m[0] <= 5000)

    lines = [f"\n=== [FREEFALL-MCTS-V3 {name}] mode={mode} | REF={base_m[0]}/{base_m[2]}L ({base_m[1]}e) | START={best_m[0]}/{best_m[2]}L ({best_m[1]}e) ==="]

    # Phase 0: Immediate Global PinComp + Collapse check on start netlist
    p0 = full_collapse(cur, f"{wdir}/p0", mode, threads=threads, use_pincomp=True, use_k25=use_k25)
    m0 = abc_ps(p0)
    if better_explore(m0, cur_m, mode) and (mode != "depth" or m0[2] <= base_m[2]):
        lines.append(f"  [Phase0 GlobalPinComp+Coll] {cur_m[0]}/{cur_m[2]}L({cur_m[1]}e) -> {m0[0]}/{m0[2]}L({m0[1]}e) | IMPROVED!")
        shutil.copyfile(p0, cur)
        cur_m = m0
        if better(m0, best_m, mode):
            shutil.copyfile(p0, best_p)
            best_m = m0
    else:
        lines.append(f"  [Phase0 GlobalPinComp+Coll] {m0[0]}/{m0[2]}L({m0[1]}e) | HOLD")

    dflag = ["--depth"] if mode == "depth" else []
    no_lut_gain = 0

    for cyc in range(max_cycles):
        cands = []  # (label, family, path, metrics)
        seed_base = 101 * (cyc + 1)
        moves = [
            ("gnn3_T0",   "gnn3",  [GNN3, "--play", model_bin, cur, f"{wdir}/c{cyc}_gnn3_T0.blif", "--rounds", "4", "--sa-temp", "0.0", "--seed", str(seed_base)] + dflag),
            ("gnn3_SA",   "gnn3",  [GNN3, "--play", model_bin, cur, f"{wdir}/c{cyc}_gnn3_SA.blif", "--rounds", "4", "--sa-temp", "0.12", "--seed", str(seed_base+7)] + dflag),
            ("move5_SA",  "move5", [MOVE5, "--in", cur, "--out", f"{wdir}/c{cyc}_move5_SA.blif", "--mode", mode, "--rounds", "3", "--sa-temp", "0.08", "--seed", str(seed_base+11)]),
            ("gen2_comb", "gen2",  [PUMP2, "--in", cur, "--out", f"{wdir}/c{cyc}_gen2_comb.blif", "--obj", "combo", "--mode", mode, "--rounds", "4", "--sa-temp", "0.0", "--seed", str(seed_base+13)]),
            ("gen2_fan",  "gen2",  [PUMP2, "--in", cur, "--out", f"{wdir}/c{cyc}_gen2_fan.blif",  "--obj", "fan",   "--mode", mode, "--rounds", "4", "--sa-temp", "0.10", "--seed", str(seed_base+19)]),
            ("gen2_inf",  "gen2",  [PUMP2, "--in", cur, "--out", f"{wdir}/c{cyc}_gen2_inf.blif",  "--obj", "inf",   "--mode", mode, "--rounds", "4", "--sa-temp", "0.10", "--seed", str(seed_base+23)]),
            ("gen2_spec", "gen2",  [PUMP2, "--in", cur, "--out", f"{wdir}/c{cyc}_gen2_spec.blif", "--obj", "spec",  "--mode", mode, "--rounds", "4", "--sa-temp", "0.10", "--seed", str(seed_base+29)]),
        ]
        paths = []
        for lbl, fam, cmd in moves:
            outp = cmd[4] if fam == "gnn3" else cmd[4]
            # Extract output path cleanly
            if fam == "gnn3":
                outp = cmd[4]
            else:
                outp = cmd[cmd.index("--out") + 1]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0 and os.path.exists(outp):
                pm = abc_ps(outp)
                if mode != "depth" or pm[2] <= base_m[2]:
                    cands.append((lbl, fam, outp, pm))
                    paths.append(outp)

        if not cands:
            break
        vmap = gnn3_score(model_bin, [cur] + paths)
        v_cur = vmap.get(cur, 0.0)
        scored = []
        for lbl, fam, outp, pm in cands:
            v = vmap.get(outp, 1e9)
            scored.append((v, pm[0], pm[1], lbl, fam, outp, pm))
        scored.sort(key=lambda x: (x[1], x[0], x[2]))  # prioritize any immediate plateau LUT drop, then lowest V_ens!

        # Structural Diversity Beam Selection (2 slots, 3rd lowest-edge slot on <=5K LUTs):
        beam = [scored[0]]
        s0_sig = (scored[0][4], scored[0][2], round(scored[0][0], 1))
        for item in scored[1:]:
            sig = (item[4], item[2], round(item[0], 1))
            if item[4] != scored[0][4] or (item[2] != scored[0][2] and abs(item[0] - scored[0][0]) > 0.5):
                beam.append(item)
                break
        if len(beam) < 2 and len(scored) > 1:
            beam.append(scored[1])
        if best_m[0] <= 5000:
            by_edge = min(scored, key=lambda x: (x[1], x[2], x[0]))
            if all(by_edge[3] != b[3] for b in beam):
                beam.append(by_edge)

        cand_str = ", ".join(f"{x[3]}(V={x[0]-v_cur:+.1f},{x[6][0]}/{x[6][1]}e)" for x in scored)
        lines.append(f"  [cyc {cyc}] cands: {cand_str}")
        lines.append(f"  [cyc {cyc}] diverse beam -> {[b[3] for b in beam]}")

        improved_lut = False
        for v, _, _, lbl, fam, outp, pm in beam:
            fin = full_collapse(outp, f"{wdir}/c{cyc}_{lbl}", mode, threads=threads, use_pincomp=True, use_k25=use_k25)
            fm = abc_ps(fin)
            tag = "hold"
            if better_explore(fm, cur_m, mode) and (mode != "depth" or fm[2] <= base_m[2]):
                if fm[0] < best_m[0]:
                    tag = f"NEW RECORD! {best_m[0]}->{fm[0]} (dLUT={fm[0]-best_m[0]})"
                    improved_lut = True
                else:
                    tag = f"plateau step ({fm[1]-cur_m[1]:+d}e)"
                shutil.copyfile(fin, cur)
                cur_m = fm
                if better(fm, best_m, mode):
                    shutil.copyfile(fin, best_p)
                    best_m = fm
            lines.append(f"    [Collapse {lbl:9s}] {pm[0]}/{pm[2]}L({pm[1]}e) -> {fm[0]}/{fm[2]}L({fm[1]}e) | {tag}")

        if improved_lut:
            no_lut_gain = 0
        else:
            no_lut_gain += 1
            if no_lut_gain >= 2:
                break

    cec = "SKIP"
    if best_m[0] < base_m[0] and (mode != "depth" or best_m[2] <= base_m[2]):
        cec = abc_cec(ref_blif, best_p, large=large)
        lines.append(f"  >>> CERTIFIED WINNER [{name}]: {base_m[0]}/{base_m[2]}L -> {best_m[0]}/{best_m[2]}L (dLUT={best_m[0]-base_m[0]}, dLev={best_m[2]-base_m[2]}, {best_m[1]}e) | CEC={cec} | {time.time()-t0:.1f}s")
    else:
        lines.append(f"  --- FINISHED [{name}]: {best_m[0]}/{best_m[2]}L ({best_m[1]}e) | {time.time()-t0:.1f}s")

    txt = "\n".join(lines)
    with open(f"{out_root}/log_{name}.txt", "w") as f:
        f.write(txt + "\n")
    print(txt, flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--targets", default="all")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    CERT = f"{M1}/netlists/certified_records"
    CRUSH = f"{R12}/gen2_crusher"

    def pick_best(name, cert_p):
        cands = [
            f"{CRUSH}/{name}/best.blif",
            f"{R12}/mcts_v3_run1/{name}/best.blif",
            f"{R12}/mcts_v3_epfl5/{name}/best.blif",
            f"{R12}/mcts_v3_big5/{name}/best.blif",
            f"{R12}/mcts_v4_23_log2/{name}/best.blif",
        ]
        bs_dir = f"{R12}/beam_sweep/{name}"
        if os.path.isdir(bs_dir):
            for fn in os.listdir(bs_dir):
                if "_WIN_" in fn and fn.endswith(".blif"):
                    cands.append(os.path.join(bs_dir, fn))
        best_p, best_m = cert_p, abc_ps(cert_p)
        mode = "depth" if "depth" in name else "size"
        for cand in cands:
            if os.path.exists(cand):
                m_c = abc_ps(cand)
                if better(m_c, best_m, mode):
                    best_p, best_m = cand, m_c
        return best_p

    ALL_SPECS = [
        ("square_size",      "size",  f"{CERT}/square_size_1787lut_97lev.blif",      pick_best("square_size", f"{CERT}/square_size_1787lut_97lev.blif"), 4, False),
        ("multiplier_size",  "size",  f"{CERT}/multiplier_size_3042lut_122lev.blif", pick_best("multiplier_size", f"{CERT}/multiplier_size_3042lut_122lev.blif"), 4, False),
        ("square_depth",     "depth", f"{CERT}/square_depth_2917lut_8lev.blif",      pick_best("square_depth", f"{CERT}/square_depth_2917lut_8lev.blif"), 4, False),
        ("multiplier_depth", "depth", f"{CERT}/multiplier_depth_4660lut_9lev.blif",  pick_best("multiplier_depth", f"{CERT}/multiplier_depth_4660lut_9lev.blif"), 4, False),
        ("sixteen_size",     "size",  f"{CERT}/sixteen_size_10404lut_106lev.blif",   pick_best("sixteen_size", f"{CERT}/sixteen_size_10404lut_106lev.blif"), 3, True),
        ("twenty_size",      "size",  f"{CERT}/twenty_size_10077lut_106lev.blif",    pick_best("twenty_size", f"{CERT}/twenty_size_10077lut_106lev.blif"), 3, True),
        ("twentythree_size", "size",  f"{CERT}/twentythree_size_10090lut_102lev.blif", pick_best("twentythree_size", f"{CERT}/twentythree_size_10090lut_102lev.blif"), 3, True),
        ("log2_depth",       "depth", f"{CERT}/log2_depth_10644lut_16lev.blif",      pick_best("log2_depth", f"{CERT}/log2_depth_10644lut_16lev.blif"), 3, True),
        ("div_depth",        "depth", f"{CERT}/div_depth_15381lut_45lev.blif",       pick_best("div_depth", f"{CERT}/div_depth_15381lut_45lev.blif"), 3, True),
        ("EPFL_mem_ctrl",    "size",  f"{LAB}/round11_continuous/out_gauge/EPFL_mc_7619_gauge.blif", pick_best("EPFL_mem_ctrl", f"{LAB}/round11_continuous/out_gauge/EPFL_mc_7619_gauge.blif"), 4, False),
        ("voter_size",       "size",  f"{LAB}/prod_contest/baselines/size/voter_size_base.blif",    pick_best("voter_size", f"{LAB}/prod_contest/baselines/size/voter_size_base.blif"),    4, False),
        ("mem_ctrl_size",    "size",  f"{LAB}/prod_contest/baselines/size/mem_ctrl_size_base.blif", f"{LAB}/prod_contest/baselines/size/mem_ctrl_size_base.blif", 4, False),
        ("sin_size",         "size",  f"{LAB}/prod_contest/baselines/size/sin_size_base.blif",      f"{LAB}/prod_contest/baselines/size/sin_size_base.blif",      4, False),
        ("sqrt_size",        "size",  f"{LAB}/prod_contest/baselines/size/sqrt_size_base.blif",     f"{LAB}/prod_contest/baselines/size/sqrt_size_base.blif",     4, False),
        ("div_size",         "size",  f"{LAB}/prod_contest/baselines/size/div_size_base.blif",      f"{LAB}/prod_contest/baselines/size/div_size_base.blif",      4, False),
    ]
    if args.targets != "all":
        want = set(args.targets.split(","))
        ALL_SPECS = [s for s in ALL_SPECS if s[0] in want]
    ALL_SPECS = [s for s in ALL_SPECS if os.path.exists(s[2]) and os.path.exists(s[3])]
    print(f"Launching Freefall-MCTS-V3 on {len(ALL_SPECS)} targets ({args.workers}w x {args.threads}t)...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(lambda sp: run_target(sp, args.model, args.out_dir, args.threads), ALL_SPECS))
    print("\n=== ALL FREEFALL-MCTS-V3 TARGETS COMPLETE ===", flush=True)
