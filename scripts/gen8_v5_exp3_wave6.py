#!/usr/bin/env python3
"""
gen8_v5_exp3_wave6.py — WAVE 6: High-Yield 16-Cycle Exp3.S + Full v5.0 Exact Harvest (M25v2b/26v2/27/28/29/30)!
===============================================================================================================
Capitalizes on Wave 5's massive compounding breakthroughs (sixteen_size 9987, twenty_size 9679,
twentythree_size 9719, voter_size 963) with:
  - 16 cycles with 3 hot-tunneling SA heating waves (T=0.90, 0.80, 0.70)
  - Full Tier S++ Exact Harvest cascade after EVERY GNN/LBv7 tunneling step:
      Move 25 v2b -> Move 26 v2 -> Move 27 -> Move 28 -> Move 29 -> Move 30 -> Move 20 v3!
  - Mandatory Stock ABC `cec -n` verification on every improved track!
"""
import os, sys, re, math, time, shutil, random, subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"
PATCH = "/Users/agent/atg_lab/poly_lut_lab/milestone_v1/scripts/patch_preserve_blif.py"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

GNN8   = "bin/freefall_gnn_v8"
M_GNN8 = "models/freefall_gnn_v8_iter4.bin"
GNN7   = "bin/freefall_gnn_v7"
M_GNN7 = "models/freefall_gnn_v7_iter4.bin"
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
        if os.path.exists(V4C11):
            return run_cmd([V4C11, inp, outp] + dflag, tmo=120)
        return False
    return False

def assault_track(name, mode, inp, work_dir, cert_dir, cycles=16):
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

    n_arms = 6 if os.path.exists(V4C11) else 5
    log_w = [0.4, 0.7, 0.0, 0.0, 0.2, 0.0][:n_arms]
    arm_names = ["GNN8-60D", "GNN7-54D", "UnAbs+M22", "M17+BiStar", "LBv7", "v4C11"]
    arm_wins = [0] * n_arms
    rng = random.Random(hash(name) ^ 0x66668888)

    # 3-wave annealing: 16 cycles
    temps = [0.90, 0.55, 0.30, 0.12, 0.00, 0.80, 0.45, 0.22, 0.08, 0.00, 0.70, 0.40, 0.20, 0.08, 0.02, 0.00]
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
        if c == 0: chosen = 1
        elif c == 1: chosen = 0
        elif c == 5: chosen = 1
        elif c == 10: chosen = 0

        tmp1 = os.path.join(work_dir, f"{name}_c{c}_a.blif")
        tmp2 = os.path.join(work_dir, f"{name}_c{c}_b.blif")
        seed = 12000 + c * 79 + (abs(hash(name)) % 157)
        ok = run_arm(chosen, mode, cur_p, tmp1, temp, seed)
        if not ok or not os.path.exists(tmp1):
            continue

        if chosen in (0, 1, 4, 5):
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

        allow_up = 2 if temp >= 0.70 else (1 if temp >= 0.40 else 0)
        if mode == "depth":
            if st1[2] <= best_st[2] and st1[0] <= best_st[0] + allow_up:
                shutil.copy2(tmp1, cur_p); cur_st = st1
        else:
            if st1[0] <= best_st[0] + allow_up:
                shutil.copy2(tmp1, cur_p); cur_st = st1

        if c in (4, 9, 15) and not is_better(cur_st, best_st, mode):
            shutil.copy2(best_p, cur_p); cur_st = best_st

        if is_better(st1, best_st, mode):
            best_st = st1
            shutil.copy2(tmp1, best_p)
            shutil.copy2(tmp1, cur_p); cur_st = st1
            arm_wins[chosen] += 1
            print(f"  [WAVE6 {name:16s} c{c:02d} {arm_names[chosen]:10s} T={temp:.2f}] NEW BEST {st0[0]}/{st0[2]}L -> {best_st[0]}/{best_st[2]}L({best_st[1]}e) (dLUT={best_st[0]-st0[0]:+d}, dLev={best_st[2]-st0[2]:+d})", flush=True)

        for f in (tmp1, tmp2):
            if os.path.exists(f): os.remove(f)

    if is_rank_better(best_st, st0, mode):
        patched = os.path.join(work_dir, f"{name}_best_patched.blif")
        run_cmd(["python3", PATCH, inp, best_p, patched], tmo=60)
        vsrc = patched if os.path.exists(patched) else best_p
        try:
            rc = subprocess.run([ABC, "-q", f"cec -n {inp} {vsrc}"], capture_output=True, text=True, timeout=1200)
            ver = "PASS" if "Networks are equivalent" in (rc.stdout + rc.stderr) else "FAIL"
        except subprocess.TimeoutExpired:
            ver = "TIMEOUT"
        if ver == "PASS":
            out_cert = os.path.join(cert_dir, f"{name}_{best_st[0]}lut_{best_st[2]}lev.blif")
            shutil.copy2(vsrc, out_cert)
        print(f"*** WAVE6 {name:16s} ({mode:5s}): {st0[0]}/{st0[2]}L -> {best_st[0]}/{best_st[2]}L (dLUT={best_st[0]-st0[0]:+d}, dLev={best_st[2]-st0[2]:+d}) | CEC={ver} | wins={arm_wins} | {time.time()-t0:.1f}s ***", flush=True)
    else:
        print(f"    WAVE6 {name:16s} ({mode:5s}): held at {st0[0]}/{st0[2]}L (edges {st0[1]}->{best_st[1]}) | {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    W5 = "v5_exp3_wave5/certified_wins"
    W4 = "v5_exp3_wave4/certified_wins"
    work_dir = "v5_exp3_wave6"
    cert_dir = os.path.join(work_dir, "certified_wins")

    tracks = [
        ("voter_size",       "size",  f"{W5}/voter_size_963lut_21lev.blif",         16),
        ("sixteen_size",     "size",  f"{W5}/sixteen_size_9987lut_187lev.blif",     16),
        ("twenty_size",      "size",  f"{W5}/twenty_size_9679lut_174lev.blif",      16),
        ("twentythree_size", "size",  f"{W5}/twentythree_size_9719lut_181lev.blif", 16),
        ("log2_depth",       "depth", f"{W4}/log2_depth_10608lut_16lev.blif",       14),
        ("square_size",      "size",  "v5_exp3_wave4/square_size_best.blif",        14),
        ("multiplier_size",  "size",  "v5_exp3_wave4/multiplier_size_best.blif",    14),
        ("sin_size",         "size",  "/Users/agent/atg_lab/frontier_2027/size/sin_size_best.blif", 14),
    ]
    print("=== WAVE 6: 16-CYCLE EXP3.S + FULL v5.0 EXACT HARVEST (M25v2b/26v2/27/28/29/30) ===", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(assault_track, nm, md, ip, work_dir, cert_dir, cyc)
                for (nm, md, ip, cyc) in tracks if os.path.exists(ip)]
        for f in as_completed(futs):
            f.result()
    print("=== WAVE 6 EXP3.S COMPLETE ===", flush=True)
