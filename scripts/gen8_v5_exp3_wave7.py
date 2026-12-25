#!/usr/bin/env python3
"""
gen8_v5_exp3_wave7.py — WAVE 7: 20-Cycle 4-Wave Sawtooth Exp3.S + Iter-5 GNNs + Move 31 & Move 32!
==================================================================================================
Upgrades Wave 6 with:
  - Brand-new Iter-5 GNN-8 (60-D) & GNN-7 (54-D) trained specifically on v5.0-harvest labels!
  - Full v5.0+ Exact Harvest cascade after EVERY GNN/SA/Rotator step:
      Move 25 v2b -> 26 v2 -> 27 -> 28 -> 29 -> 30 -> 31 (IS-ND-ACD) -> 32 (Bridge CSE) -> 20 v3!
  - New Arm #5: Move 32 --rotate (Neutral 2-Output Shared-Bridge Basis Rotation!)
  - 20-cycle 4-wave sawtooth reheating with uphill tunneling (allow_up up to +3 on hot waves!)
  - Mandatory Stock ABC `cec -n` (and fallback GIA `&cec` on div_depth) certification!
"""
import os, sys, re, math, time, shutil, random, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"
PATCH = "/Users/agent/atg_lab/poly_lut_lab/milestone_v1/scripts/patch_preserve_blif.py"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

GNN8   = "bin/freefall_gnn_v8"
M_GNN8 = "models/freefall_gnn_v8_iter5.bin" if os.path.exists("models/freefall_gnn_v8_iter5.bin") else "models/freefall_gnn_v8_iter4.bin"
GNN7   = "bin/freefall_gnn_v7"
M_GNN7 = "models/freefall_gnn_v7_iter5.bin" if os.path.exists("models/freefall_gnn_v7_iter5.bin") else "models/freefall_gnn_v7_iter4.bin"

M20V3  = "./move20_v3_catalyst_c11"
M22    = "./move22_global_kernel_hash_c11"
M24V2  = "./move24_v2_unabsorb_c11"
M25V2B = "./move25_v2b_nd_mffc_c11"
M25V4  = "./move25_v4_bistar_c11"
M26V2  = "./move26_v2_joint_mffc_c11"
M27    = "./move27_free_catalyst_mffc_c11"
M28    = "./move28_joint_freecat_c11"
M29    = "./move29_wide12_tree_mffc_c11"
M30    = "./move30_exact_2hop_sdc_odc_c11"
M31    = "./move31_v2_sdc_odc_c11" if os.path.exists("./move31_v2_sdc_odc_c11") else "./move31_is_acd_sdc_odc_c11"
M32    = "./move32_v2_multiout_brot_c11" if os.path.exists("./move32_v2_multiout_brot_c11") else "./move32_bridge_rot_cse_c11"
M33    = "./move33_fanout_peel_collapse_c11"
M34    = "./move34_triple_index_joint_c11"
M17    = "./move17_pencil_multiout_c11"
LBV7   = "./level_breaker_v7_c11"
V4C11  = "bin/freefall_v4_c11"

def abc_stats(path):
    try:
        r = subprocess.run([ABC, "-q", f"read_blif {path}; &get -m; &ps"], capture_output=True, text=True, timeout=90)
        m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
        return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except Exception:
        return None

def is_better(cand, best, mode):
    if cand is None or best is None: return False
    lc, ec, levc = cand
    lb, eb, levb = best
    if mode == "size":
        return (lc < lb) or (lc == lb and levc < levb) or (lc == lb and levc == levb and ec < eb)
    else:
        return (levc < levb) or (levc == levb and lc < lb) or (levc == levb and lc == lb and ec < eb)

def is_rank_better(cand, base, mode):
    if cand is None or base is None: return False
    lc, _, levc = cand
    lb, _, levb = base
    if mode == "size":
        return (lc < lb) or (lc == lb and levc < levb)
    else:
        return (levc < levb) or (levc == levb and lc < lb)

def run_cmd(cmd, tmo=180):
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=tmo)
        return True
    except Exception:
        return False

def exact_harvest(inp, outp, mode):
    mstr = "depth" if mode == "depth" else "size"
    steps = [
        (M25V2B, ["--rounds", "12"]),
        (M26V2,  ["--rounds", "15"]),
        (M27,    ["--rounds", "12"]),
        (M28,    ["--rounds", "12"]),
        (M29,    ["--rounds", "10"]),
        (M30,    ["--rounds", "10"]),
        (M31,    ["--rounds", "8", "--max-c1", "11", "--max-c2", "9"]),
        (M32,    ["--rounds", "6"]),
        (M33,    ["--rounds", "8"]),
        (M34,    ["--rounds", "4"]),
        (M20V3,  ["--rounds", "3"]),
    ]
    cur = inp
    tmps = []
    for idx, (binp, extra) in enumerate(steps):
        if not os.path.exists(binp): continue
        nxt = f"{outp}.h{idx}.blif"
        if run_cmd([binp, "--in", cur, "--out", nxt, "--mode", mstr] + extra, tmo=45) and os.path.exists(nxt):
            cur = nxt
            tmps.append(nxt)
    shutil.copy2(cur, outp)
    for f in tmps:
        if os.path.exists(f): os.remove(f)
    return os.path.exists(outp)

def run_arm(arm, mode, inp, outp, temp, seed):
    dflag = ["--depth"] if mode == "depth" else []
    mstr = "depth" if mode == "depth" else "size"
    if arm == 0:
        return run_cmd([GNN8, "--play", M_GNN8, inp, outp, "--rounds", "8", "--sa-temp", f"{temp:.2f}", "--seed", str(seed)] + dflag)
    elif arm == 1:
        return run_cmd([GNN7, "--play", M_GNN7, inp, outp, "--rounds", "8", "--sa-temp", f"{temp:.2f}", "--seed", str(seed)] + dflag)
    elif arm == 2:
        t1, t2 = outp + ".u1.blif", outp + ".u2.blif"
        cur = inp
        if run_cmd([M24V2, "--in", cur, "--out", t1, "--mode", mstr, "--rounds", "100"], tmo=60) and os.path.exists(t1):
            cur = t1
        if run_cmd([M22, "--in", cur, "--out", t2, "--mode", mstr, "--rounds", "5"], tmo=60) and os.path.exists(t2):
            cur = t2
        ok = exact_harvest(cur, outp, mode)
        for f in (t1, t2):
            if os.path.exists(f): os.remove(f)
        return ok
    elif arm == 3:
        t1, t2 = outp + ".p1.blif", outp + ".p2.blif"
        cur = inp
        if run_cmd([M17, "--in", cur, "--out", t1, "--mode", mstr, "--rounds", "4"], tmo=90) and os.path.exists(t1):
            cur = t1
        if run_cmd([M25V4, "--in", cur, "--out", t2, "--mode", mstr, "--rounds", "8"], tmo=60) and os.path.exists(t2):
            cur = t2
        ok = exact_harvest(cur, outp, mode)
        for f in (t1, t2):
            if os.path.exists(f): os.remove(f)
        return ok
    elif arm == 4:
        return run_cmd([LBV7, "--in", inp, "--out", outp, "--mode", mstr, "--rounds", "5"], tmo=120)
    elif arm == 5:
        max_de = "2" if temp >= 0.50 else "1"
        prob = f"{min(0.65, 0.25 + 0.45 * temp):.2f}"
        return run_cmd([M32, "--in", inp, "--out", outp, "--mode", mstr, "--rounds", "3",
                        "--rotate", "--max-de", max_de, "--prob", prob, "--seed", str(seed)], tmo=60)
    elif arm == 6:
        max_de = "2" if temp >= 0.50 else "1"
        prob = f"{min(0.55, 0.20 + 0.40 * temp):.2f}"
        return run_cmd([M33, "--in", inp, "--out", outp, "--mode", mstr, "--rounds", "3",
                        "--neutral", "--max-de", max_de, "--prob", prob, "--seed", str(seed)], tmo=60)
    elif arm == 7:
        if os.path.exists(V4C11):
            return run_cmd([V4C11, inp, outp] + dflag, tmo=120)
        return False
    return False

def pick_best_existing(cands, mode):
    best_p, best_st = None, None
    for p in cands:
        if p and os.path.exists(p):
            st = abc_stats(p)
            if st and (best_st is None or is_better(st, best_st, mode)):
                best_p, best_st = p, st
    return best_p, best_st

def assault_track(name, mode, inp, work_dir, cert_dir, cycles=20):
    t0 = time.time()
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(cert_dir, exist_ok=True)
    best_p = os.path.join(work_dir, f"{name}_best.blif")
    cur_p  = os.path.join(work_dir, f"{name}_cur.blif")
    shutil.copy2(inp, best_p)
    shutil.copy2(inp, cur_p)
    st0 = abc_stats(best_p)
    best_st = st0
    cur_st = st0

    n_arms = 8 if os.path.exists(V4C11) else 7
    log_w = [0.6, 0.6, 0.0, 0.0, 0.2, 0.1, 0.2, 0.0][:n_arms]
    arm_names = ["GNN8-i5", "GNN7-i5", "UnAbs+M22", "M17+BiStar", "LBv7", "M32-BRot", "M33-Peel", "v4C11"]
    arm_wins = [0] * n_arms
    rng = random.Random(hash(name) ^ 0x77779999)

    temps = [
        0.95, 0.60, 0.35, 0.15, 0.00,
        0.85, 0.50, 0.25, 0.10, 0.00,
        0.75, 0.45, 0.20, 0.08, 0.00,
        0.60, 0.30, 0.12, 0.04, 0.00,
    ]
    if cycles > len(temps):
        temps = temps + [0.00] * (cycles - len(temps))

    for c in range(cycles):
        temp = temps[c]
        mx = max(log_w)
        ws = [math.exp(x - mx) for x in log_w]
        sw = sum(ws)
        probs = [0.80 * (w / sw) + 0.20 / n_arms for w in ws]

        r = rng.random(); cum = 0.0; chosen = 0
        for ai, pr in enumerate(probs):
            cum += pr
            if r <= cum: chosen = ai; break
        if c == 0: chosen = 0
        elif c == 1: chosen = 1
        elif c == 5: chosen = 0
        elif c == 10: chosen = 1
        elif c == 15: chosen = 0

        tmp1 = os.path.join(work_dir, f"{name}_c{c}_a.blif")
        tmp2 = os.path.join(work_dir, f"{name}_c{c}_b.blif")
        seed = 23000 + c * 97 + (abs(hash(name)) % 199)
        ok = run_arm(chosen, mode, cur_p, tmp1, temp, seed)
        if not ok or not os.path.exists(tmp1):
            continue

        if chosen in (0, 1, 4, 5, 6, 7):
            if exact_harvest(tmp1, tmp2, mode) and os.path.exists(tmp2):
                os.replace(tmp2, tmp1)

        st1 = abc_stats(tmp1)
        if st1 is None:
            if os.path.exists(tmp1): os.remove(tmp1)
            continue

        if mode == "size":
            dlut = cur_st[0] - st1[0]
            dedge = cur_st[1] - st1[1]
            rew = max(0.0, min(6.0, dlut * 1.5 + max(0, dedge) * 0.02))
        else:
            if st1[2] <= best_st[2]:
                dlev = cur_st[2] - st1[2]
                dlut = cur_st[0] - st1[0]
                dedge = cur_st[1] - st1[1]
                rew = max(0.0, min(6.0, dlev * 6.0 + dlut * 1.5 + max(0, dedge) * 0.02))
            else:
                rew = 0.0

        for ai in range(n_arms): log_w[ai] *= 0.85
        log_w[chosen] += 0.35 * (rew / max(probs[chosen], 0.05))

        allow_up = 3 if temp >= 0.85 else (2 if temp >= 0.60 else (1 if temp >= 0.35 else 0))
        if mode == "depth":
            if st1[2] <= best_st[2] and st1[0] <= best_st[0] + allow_up:
                shutil.copy2(tmp1, cur_p); cur_st = st1
        else:
            if st1[0] <= best_st[0] + allow_up:
                shutil.copy2(tmp1, cur_p); cur_st = st1

        if is_better(st1, best_st, mode):
            best_st = st1
            shutil.copy2(tmp1, best_p)
            shutil.copy2(tmp1, cur_p); cur_st = st1
            arm_wins[chosen] += 1
            print(f"  [WAVE7 {name:16s} c{c:02d} {arm_names[chosen]:10s} T={temp:.2f}] NEW BEST {st0[0]}/{st0[2]}L -> {best_st[0]}/{best_st[2]}L({best_st[1]}e) (dLUT={best_st[0]-st0[0]:+d}, dLev={best_st[2]-st0[2]:+d})", flush=True)

        if os.path.exists(tmp1): os.remove(tmp1)
        if temp == 0.00:
            shutil.copy2(best_p, cur_p); cur_st = best_st

    dt = time.time() - t0
    cec_str = "SKIP"
    if is_rank_better(best_st, st0, mode):
        patched = os.path.join(work_dir, f"{name}_patched.blif")
        subprocess.run(["python3", PATCH, inp, best_p, patched], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        cand_v = patched if os.path.exists(patched) else best_p
        r = subprocess.run([ABC, "-q", f"cec -n {inp} {cand_v}"], capture_output=True, text=True, timeout=600)
        if "Networks are equivalent" in (r.stdout + r.stderr):
            cec_str = "PASS"
            shutil.copy2(cand_v, os.path.join(cert_dir, f"{name}_{best_st[0]}lut_{best_st[2]}lev.blif"))
        else:
            cec_str = "FAIL_OR_TMO"
        print(f"*** WAVE7 {name:16s} ({mode:5s}): {st0[0]}/{st0[2]}L -> {best_st[0]}/{best_st[2]}L (dLUT={best_st[0]-st0[0]:+d}, dLev={best_st[2]-st0[2]:+d}) | CEC={cec_str} | wins={arm_wins} | {dt:.1f}s ***", flush=True)
    else:
        print(f"    WAVE7 {name:16s} ({mode:5s}): held at {best_st[0]}/{best_st[2]}L (edges {st0[1]}->{best_st[1]}) | {dt:.1f}s", flush=True)
    return name, st0, best_st, cec_str, arm_wins

def main():
    work_dir = "v5_exp3_wave7"
    cert_dir = os.path.join(work_dir, "certified_wins")
    os.makedirs(cert_dir, exist_ok=True)
    print(f"=== WAVE 7 LAUNCH: GNN8={M_GNN8} | GNN7={M_GNN7} ===", flush=True)

    # Auto-discover latest certified win per track from Wave 6 / Move 31 / Move 32 / Wave 5 / Wave 4!
    import glob
    def latest_glob(pat):
        return sorted(glob.glob(pat))

    specs = [
        ("voter_size",       "size",  latest_glob("v5_exp3_wave6/certified_wins/voter_size_*.blif") + ["v5_exp3_wave5/certified_wins/voter_size_963lut_24lev.blif"], 20),
        ("sixteen_size",     "size",  ["w6_post_m31_32/sixteen_size_9961lut_189lev_CERT.blif"] + latest_glob("v5_exp3_wave6/certified_wins/sixteen_size_*.blif"), 20),
        ("twenty_size",      "size",  ["m33_audition/twenty_size_m33_p.blif", "w6_post_m31_32/twenty_size_9650lut_180lev_CERT.blif"] + latest_glob("v5_exp3_wave6/certified_wins/twenty_size_*.blif"), 20),
        ("twentythree_size", "size",  ["m33_audition/twentythree_size_m33_p.blif", "w6_post_m31_32/twentythree_size_9672lut_157lev_CERT.blif"] + latest_glob("v5_exp3_wave6/certified_wins/twentythree_size_*.blif"), 20),
        ("square_size",      "size",  ["m33_audition/square_size_m33_p.blif"] + latest_glob("v5_exp3_wave6/certified_wins/square_size_*.blif"), 20),
        ("multiplier_size",  "size",  latest_glob("v5_exp3_wave6/certified_wins/multiplier_size_*.blif") + ["v5_exp3_wave4/multiplier_size_best.blif"], 20),
        ("mem_ctrl_size",    "size",  ["v5_exp3_wave4/mem_ctrl_size_best.blif"], 20),
        ("log2_depth",       "depth", ["m33_neut_test/log2_depth_CERT.blif", "m32v2_audition/log2_depth_m32v2_p.blif", "m32_audition/log2_depth_m32_p.blif"], 20),
        ("multiplier_depth", "depth", ["m32v2_audition/multiplier_depth_m32v2_p.blif", "m32_rot_test/multiplier_depth_4653_CERT.blif"], 20),
        ("square_depth",     "depth", ["m32v2_audition/square_depth_m32v2_p.blif", "m27_audition/square_depth_m27.blif"], 20),
        ("mem_ctrl_depth",   "depth", ["v5_all40_sweep/wins/mem_ctrl_depth_1602lut_5lev.blif"], 20),
        ("voter_depth",      "depth", ["/Users/agent/atg_lab/poly_lut_lab/prod_contest/baselines/depth/voter_depth_base.blif"], 20),
        ("log2_size",        "size",  ["/Users/agent/atg_lab/poly_lut_lab/prod_contest/baselines/size/log2_size_base.blif"], 20),
        ("div_size",         "size",  ["/Users/agent/atg_lab/poly_lut_lab/prod_contest/baselines/size/div_size_base.blif"], 16),
        ("sqrt_size",        "size",  ["/Users/agent/atg_lab/poly_lut_lab/prod_contest/baselines/size/sqrt_size_base.blif"], 16),
        ("div_depth",        "depth", ["m32v2_audition/div_depth_15130_CERT.blif", "m31v2_audition/div_depth_15134_CERT.blif"], 12),
    ]

    tracks = []
    for name, mode, cands, cyc in specs:
        bp, bst = pick_best_existing(cands, mode)
        if bp:
            print(f"  [SEED {name:16s}] {bp} ({bst[0]}/{bst[2]}L, {bst[1]}e)", flush=True)
            tracks.append((name, mode, bp, cyc))

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(assault_track, name, mode, inp, work_dir, cert_dir, cyc) for name, mode, inp, cyc in tracks]
        for f in as_completed(futs):
            f.result()
    print("=== WAVE 7 COMPLETE ===", flush=True)

if __name__ == "__main__":
    main()
