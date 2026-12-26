#!/usr/bin/env python3
"""
gen10_v6_wave9.py — Freefall v6.2 WAVE 9 (Carbon-Complete + Cross-Domain):
  - GNN-10.2 (66-D MFFC/Peel/Core + m_out_max + exact 1-hop z_pre + Iter-6 TD(gamma)!)
  - Role-Conditioned 4-Head Causal Policy P(u, m) on 98-D [feat, h1_mean] (--policy4)!
  - T4.5 Move 15 Border-Rank / ODC-Secant Perturbation + Move 13 Crossing Cut!
  - Move 32 v3 (Core-Projected Multi-Output Bridge Engine) + Move 8 Crystal Fission!
  - CC Cherry-Picker + 3x3 MAP-Elites QD Archive & CC-Crossover!
  - Clean Sound Drain (buggy legacy M30 removed; strictly subsumed by M31V2)!
"""
import os, sys, shutil, re, math, time, glob, shutil, random, subprocess
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(REPO_ROOT, "bin")
WT_DIR  = os.path.join(REPO_ROOT, "weights")
sys.path.insert(0, os.path.join(REPO_ROOT, "tool", "verify"))
import certify_hyp_fast as chf

ABC   = os.environ.get("ABC_BIN") or shutil.which("yosys-abc") or shutil.which("abc") or "/Users/agent/oss-cad-suite/bin/yosys-abc"
PATCH = os.path.join(REPO_ROOT, "tool", "verify", "patch_preserve_blif.py")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

GNN10  = os.path.join(BIN_DIR, "freefall_gnn_v10")
GNN92  = os.path.join(BIN_DIR, "freefall_gnn_v9_2")
GNN7   = os.path.join(BIN_DIR, "freefall_gnn_v7")
M_GNN10 = os.path.join(WT_DIR, "freefall_gnn_v10_iter6.bin")
M_GNN8  = os.path.join(WT_DIR, "freefall_gnn_v8_iter5.bin")
M_GNN7  = os.path.join(WT_DIR, "freefall_gnn_v7_iter5.bin")
M_POL4  = os.path.join(WT_DIR, "freefall_policy_v10_4h.bin")
M_POL10 = os.path.join(WT_DIR, "freefall_policy_v10.bin")
M_POL92 = os.path.join(WT_DIR, "freefall_policy_v9_2.bin")

M15    = os.path.join(BIN_DIR, "move15_border_secant_c11")
M17    = os.path.join(BIN_DIR, "move17_pencil_multiout_c11")
M20V3  = os.path.join(BIN_DIR, "move20_v3_catalyst_c11")
M25V2B = os.path.join(BIN_DIR, "move25_v2b_nd_mffc_c11")
M25V4  = os.path.join(BIN_DIR, "move25_v4_bistar_c11")
M26V2  = os.path.join(BIN_DIR, "move26_v2_joint_mffc_c11")
M27    = os.path.join(BIN_DIR, "move27_free_catalyst_mffc_c11")
M28    = os.path.join(BIN_DIR, "move28_joint_freecat_c11")
M29    = os.path.join(BIN_DIR, "move29_wide12_tree_mffc_c11")
M31V2  = os.path.join(BIN_DIR, "move31_v2_sdc_odc_c11")
M32V3  = os.path.join(BIN_DIR, "move32_v3_core_brot_c11")
M33    = os.path.join(BIN_DIR, "move33_fanout_peel_collapse_c11")
M34    = os.path.join(BIN_DIR, "move34_triple_index_joint_c11")
LBV7   = os.path.join(BIN_DIR, "level_breaker_v7_c11")

def gnn_cmd_base():
    if os.path.exists(GNN10) and os.path.exists(M_GNN10):
        pflag = ["--policy4", M_POL4] if os.path.exists(M_POL4) else (
                ["--policy", M_POL10] if os.path.exists(M_POL10) else [])
        return GNN10, M_GNN10, pflag, "GNN10.2+4H" if os.path.exists(M_POL4) else "GNN10.2"
    pflag = ["--policy", M_POL92] if os.path.exists(M_POL92) else []
    return GNN92, M_GNN8, pflag, "GNN9.2+P92"

def abc_stats(path):
    try:
        r = subprocess.run([ABC, "-q", f"read_blif {path}; &get -m; &ps"], capture_output=True, text=True, timeout=90)
        m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
        return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except Exception:
        return None

def abc_gia_cec_fast(ref_p, cand_p, tmo=45):
    pid = os.getpid()
    tid = hash((ref_p, cand_p, time.time())) & 0xFFFFFF
    p_pat = f"/tmp/w9_pat_{pid}_{tid}.blif"
    a_ref = f"/tmp/w9_r_{pid}_{tid}.aig"
    a_cnd = f"/tmp/w9_c_{pid}_{tid}.aig"
    try:
        subprocess.run(["python3", PATCH, ref_p, cand_p, p_pat], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        cand_use = p_pat if os.path.exists(p_pat) else cand_p
        subprocess.run([ABC, "-q", f"read_blif {ref_p}; strash; &get; &w {a_ref}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        subprocess.run([ABC, "-q", f"read_blif {cand_use}; strash; &get; &w {a_cnd}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        if not (os.path.exists(a_ref) and os.path.exists(a_cnd)):
            return False, None
        r = subprocess.run([ABC, "-q", f"&r {a_ref}; &cec {a_cnd}"], capture_output=True, text=True, timeout=tmo)
        ok = "Networks are equivalent" in (r.stdout + r.stderr)
        return ok, (cand_use if ok else None)
    except Exception:
        return False, None
    finally:
        for f in (a_ref, a_cnd):
            if os.path.exists(f): os.remove(f)

def abc_cec_fast(ref_p, cand_p, tmo=60):
    try:
        r = subprocess.run([ABC, "-q", f"cec -n {ref_p} {cand_p}"], capture_output=True, text=True, timeout=tmo)
        return "Networks are equivalent" in (r.stdout + r.stderr)
    except Exception:
        return False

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
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=tmo)
        return r.returncode == 0
    except Exception:
        return False

def run_steps(inp, outp, mode, steps):
    mstr = "depth" if mode == "depth" else "size"
    cur = inp; tmps = []
    for idx, (binp, extra) in enumerate(steps):
        if not os.path.exists(binp): continue
        nxt = f"{outp}.s{idx}.blif"
        if run_cmd([binp, "--in", cur, "--out", nxt, "--mode", mstr] + extra, tmo=45) and os.path.exists(nxt):
            cur = nxt; tmps.append(nxt)
    shutil.copy2(cur, outp)
    for f in tmps:
        if os.path.exists(f): os.remove(f)
    return os.path.exists(outp)

def fast_drain(inp, outp, mode):
    return run_steps(inp, outp, mode, [
        (M33,    ["--rounds", "8"]),
        (M25V2B, ["--rounds", "10"]),
        (M26V2,  ["--rounds", "12"]),
        (M27,    ["--rounds", "10"]),
        (M32V3,  ["--rounds", "5"]),
        (M15,    ["--rounds", "4"]),
    ])

def deep_drain(inp, outp, mode):
    return run_steps(inp, outp, mode, [
        (M33,    ["--rounds", "8"]),
        (M25V2B, ["--rounds", "12"]),
        (M26V2,  ["--rounds", "14"]),
        (M27,    ["--rounds", "10"]),
        (M28,    ["--rounds", "10"]),
        (M29,    ["--rounds", "10"]),
        (M31V2,  ["--rounds", "8", "--max-c1", "11", "--max-c2", "9"]),
        (M15,    ["--rounds", "6"]),
        (M34,    ["--rounds", "4"]),
        (M25V4,  ["--rounds", "6"]),
        (M20V3,  ["--rounds", "3"]),
        (M33,    ["--rounds", "6"]),
        (M32V3,  ["--rounds", "4"]),
        (M25V2B, ["--rounds", "8"]),
    ])

def decompose_closed_ccs(r_g, c_g):
    changed = {g for g in c_g if g not in r_g or not chf.gates_equal(r_g[g], c_g[g])}
    deleted = {g for g in r_g if g not in c_g}
    diff = changed | deleted
    if not diff: return []
    adj = {g: set() for g in diff}
    for g in diff:
        for net in (r_g, c_g):
            if g in net:
                for x in net[g][0]:
                    if x in diff: adj[g].add(x); adj[x].add(g)
    vis = set(); ccs = []
    for g in diff:
        if g in vis: continue
        comp = set(); q = deque([g]); vis.add(g)
        while q:
            u = q.popleft(); comp.add(u)
            for v in adj[u]:
                if v not in vis: vis.add(v); q.append(v)
        r_luts = sum(1 for u in comp if u in r_g and len(r_g[u][0]) >= 2)
        c_luts = sum(1 for u in comp if u in c_g and len(c_g[u][0]) >= 2)
        r_e = sum(len(r_g[u][0]) for u in comp if u in r_g and len(r_g[u][0]) >= 2)
        c_e = sum(len(c_g[u][0]) for u in comp if u in c_g and len(c_g[u][0]) >= 2)
        ccs.append((c_luts - r_luts, c_e - r_e, comp))
    return ccs

def apply_ccs(pis, pos, r_g, c_g, comps, out_p):
    merged = dict(r_g)
    for comp in comps:
        for u in comp:
            if u in c_g: merged[u] = c_g[u]
            elif u in merged: del merged[u]
    indeg = {u: 0 for u in merged}; fouts = {u: [] for u in merged}
    for u, (ins, _) in merged.items():
        for x in ins:
            if x in merged: indeg[u] += 1; fouts[x].append(u)
    q = deque([u for u, d in indeg.items() if d == 0]); seen = 0
    while q:
        u = q.popleft(); seen += 1
        for v in fouts[u]:
            indeg[v] -= 1
            if indeg[v] == 0: q.append(v)
    if seen != len(merged): return False
    chf.write_blif(out_p, pis, pos, merged)
    return True

def cc_cherry_pick(best_p, cand_p, out_p, mode, best_st):
    try:
        pis, pos, r_g = chf.parse_blif(best_p)
        _, _, c_g = chf.parse_blif(cand_p)
        ccs = decompose_closed_ccs(r_g, c_g)
        win_ccs = [comp for dl, de, comp in ccs if dl < 0]
        if not win_ccs: return None
        if not apply_ccs(pis, pos, r_g, c_g, win_ccs, out_p): return None
        st = abc_stats(out_p)
        if not is_better(st, best_st, mode): return None
        if abc_cec_fast(best_p, out_p, tmo=30): return st
        if len(win_ccs) > 1:
            cur_g = dict(r_g); any_ok = False
            for comp in win_ccs:
                if apply_ccs(pis, pos, cur_g, c_g, [comp], out_p):
                    st1 = abc_stats(out_p)
                    if is_better(st1, best_st, mode) and abc_cec_fast(best_p, out_p, tmo=20):
                        _, _, cur_g = chf.parse_blif(out_p)
                        best_st = st1; any_ok = True
            if any_ok:
                chf.write_blif(out_p, pis, pos, cur_g)
                return abc_stats(out_p)
    except Exception:
        pass
    return None

def cc_crossover(pA, pB, out_p, mode):
    try:
        pis, pos, gA = chf.parse_blif(pA)
        _, _, gB = chf.parse_blif(pB)
        ccs = decompose_closed_ccs(gA, gB)
        pick = [comp for dl, de, comp in ccs if (dl < 0) or (dl == 0 and de < 0)]
        if not pick or len(pick) == len(ccs): return False
        if not apply_ccs(pis, pos, gA, gB, pick, out_p): return False
        return abc_cec_fast(pA, out_p, tmo=25)
    except Exception:
        return False

def graph_descriptors(path, ref_g):
    try:
        _, _, g = chf.parse_blif(path)
        fo = {}; n_lut = 0
        for u, (ins, _) in g.items():
            if len(ins) >= 2: n_lut += 1
            for x in ins: fo[x] = fo.get(x, 0) + 1
        n_fo3 = sum(1 for u, (ins, _) in g.items() if len(ins) >= 2 and fo.get(u, 0) == 3)
        fo3_f = n_fo3 / max(1, n_lut)
        diff = sum(1 for u in g if u not in ref_g or not chf.gates_equal(g[u], ref_g[u]))
        dist = diff / max(1, len(ref_g))
        b_fo3 = 0 if fo3_f < 0.38 else (1 if fo3_f < 0.50 else 2)
        b_dst = 0 if dist < 0.04 else (1 if dist < 0.12 else 2)
        return (b_fo3, b_dst)
    except Exception:
        return (1, 0)

def run_arm(arm, mode, inp, outp, temp, seed, n_luts):
    dflag = ["--depth"] if mode == "depth" else []
    mstr  = "depth" if mode == "depth" else "size"
    gbin, gmod, pflag, _ = gnn_cmd_base()
    base_frac = 1.00 if n_luts <= 4000 else (0.65 if n_luts <= 11500 else (0.20 if n_luts <= 16500 else 0.15))
    if arm == 0:
        return run_cmd([gbin, "--play", gmod, inp, outp, "--rounds", "7",
                        "--sa-temp", f"{temp:.2f}", "--target-frac", f"{base_frac:.2f}",
                        "--seed", str(seed)] + pflag + dflag)
    elif arm == 1:
        hot_frac = min(0.35, max(0.08, base_frac * 0.50))
        return run_cmd([gbin, "--play", gmod, inp, outp, "--rounds", "9",
                        "--sa-temp", f"{temp:.2f}", "--target-frac", f"{hot_frac:.2f}",
                        "--seed", str(seed)] + pflag + dflag)
    elif arm == 2:
        if n_luts <= 11500:
            return run_cmd([GNN7, "--play", M_GNN7, inp, outp, "--rounds", "7",
                            "--sa-temp", f"{temp:.2f}", "--seed", str(seed)] + dflag)
        else:
            hot_t = min(1.20, temp * 1.25 + 0.10)
            return run_cmd([gbin, "--play", gmod, inp, outp, "--rounds", "5",
                            "--sa-temp", f"{hot_t:.2f}", "--target-frac", f"{base_frac:.2f}",
                            "--seed", str(seed)] + pflag + dflag)
    elif arm == 3:
        return run_cmd([LBV7, "--in", inp, "--out", outp, "--mode", mstr, "--rounds", "5"], tmo=120)
    elif arm == 4:
        max_de = "2" if temp >= 0.50 else "1"
        prob = f"{min(0.55, 0.20 + 0.40 * temp):.2f}"
        return run_cmd([M32V3, "--in", inp, "--out", outp, "--mode", mstr, "--rounds", "3",
                        "--rotate", "--max-de", max_de, "--prob", prob, "--seed", str(seed)], tmo=60)
    elif arm == 5:
        max_de = "2" if temp >= 0.50 else "1"
        prob = f"{min(0.45, 0.15 + 0.35 * temp):.2f}"
        return run_cmd([M33, "--in", inp, "--out", outp, "--mode", mstr, "--rounds", "3",
                        "--neutral", "--max-de", max_de, "--prob", prob, "--seed", str(seed)], tmo=60)
    elif arm == 6:
        return run_cmd([M15, "--in", inp, "--out", outp, "--mode", mstr, "--rounds", "6"], tmo=60)
    elif arm == 7:
        fis_t = max(0.55, temp)
        return run_cmd([gbin, "--play", gmod, inp, outp, "--rounds", "6",
                        "--sa-temp", f"{fis_t:.2f}", "--target-frac", f"{base_frac:.2f}",
                        "--fission", "6", "--seed", str(seed)] + pflag + dflag)
    return False

def pick_best_existing(cands, mode):
    best_p, best_st = None, None
    for p in cands:
        if p and os.path.exists(p):
            st = abc_stats(p)
            if st and (best_st is None or is_better(st, best_st, mode)):
                best_p, best_st = p, st
    return best_p, best_st

def assault_track(name, mode, inp, work_dir, cert_dir, cycles=24):
    t0 = time.time()
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(cert_dir, exist_ok=True)
    arch_dir = os.path.join(work_dir, f"arch_{name}")
    os.makedirs(arch_dir, exist_ok=True)
    best_p = os.path.join(work_dir, f"{name}_best.blif")
    cur_p  = os.path.join(work_dir, f"{name}_cur.blif")
    shutil.copy2(inp, best_p); shutil.copy2(inp, cur_p)
    st0 = abc_stats(best_p); best_st = st0; cur_st = st0
    _, _, best_g = chf.parse_blif(best_p)

    archive = {}
    def update_archive(p_cand, st_cand):
        if st_cand is None: return
        if mode == "depth" and st_cand[2] > best_st[2]: return
        if st_cand[0] > best_st[0] + 1: return
        cell = graph_descriptors(p_cand, best_g)
        prev = archive.get(cell)
        if prev is None or is_better(st_cand, prev[1], mode):
            dst = os.path.join(arch_dir, f"cell_{cell[0]}_{cell[1]}.blif")
            shutil.copy2(p_cand, dst)
            archive[cell] = (dst, st_cand, 0 if prev is None else prev[2])
    update_archive(best_p, best_st)

    trans_cert = (st0[0] >= 8000)
    trans_certified_any = False

    n_arms = 8
    log_w = [1.0, 0.8, 0.3, 0.2, 0.5, 0.3, 0.4, 0.9]
    arm_names = ["GNN10-4H", "GNN10Hot", "GNN7-i5", "LBv7", "M32v3-CR", "M33-Peel", "M15-Sec", "GNN10-Fs"]
    arm_wins = [0] * n_arms
    cc_picks = 0
    rng = random.Random(hash(name) ^ 0x9999CCCC)

    temps = [
        0.95, 0.65, 0.40, 0.20, 0.08, 0.00,
        0.85, 0.55, 0.30, 0.15, 0.05, 0.00,
        0.75, 0.45, 0.25, 0.10, 0.03, 0.00,
        0.60, 0.35, 0.18, 0.08, 0.02, 0.00,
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
        forced = False
        if c == 0: chosen = 0; forced = True
        elif c == 1: chosen = 7; forced = True
        elif c == 6: chosen = 1; forced = True
        elif c == 12: chosen = 7; forced = True
        elif c == 18: chosen = 0; forced = True
        p_eff = 1.0 if forced else max(probs[chosen], 0.05)

        tmp1 = os.path.join(work_dir, f"{name}_c{c}_a.blif")
        tmp2 = os.path.join(work_dir, f"{name}_c{c}_b.blif")
        seed = 55000 + c * 127 + (abs(hash(name)) % 223)
        ok = run_arm(chosen, mode, cur_p, tmp1, temp, seed, cur_st[0])
        if not ok or not os.path.exists(tmp1):
            continue

        if fast_drain(tmp1, tmp2, mode) and os.path.exists(tmp2):
            os.replace(tmp2, tmp1)

        st_fast = abc_stats(tmp1)
        if st_fast is None:
            if os.path.exists(tmp1): os.remove(tmp1)
            continue

        if mode == "size":
            dlut = cur_st[0] - st_fast[0]; dedge = cur_st[1] - st_fast[1]
            rew = max(0.0, min(6.0, dlut * 1.5 + max(0, dedge) * 0.02))
        else:
            if st_fast[2] <= best_st[2]:
                dlev = cur_st[2] - st_fast[2]; dlut = cur_st[0] - st_fast[0]; dedge = cur_st[1] - st_fast[1]
                rew = max(0.0, min(6.0, dlev * 6.0 + dlut * 1.5 + max(0, dedge) * 0.02))
            else:
                rew = 0.0
        for ai in range(n_arms): log_w[ai] *= 0.85
        log_w[chosen] += 0.35 * (rew / p_eff)

        st1 = st_fast
        if temp <= 0.25 or is_better(st1, best_st, mode):
            if deep_drain(tmp1, tmp2, mode) and os.path.exists(tmp2):
                os.replace(tmp2, tmp1)
                st1 = abc_stats(tmp1) or st1

        if not is_better(st1, best_st, mode) and best_st[0] <= 12000:
            tmp_cc = os.path.join(work_dir, f"{name}_c{c}_cc.blif")
            st_cc = cc_cherry_pick(best_p, tmp1, tmp_cc, mode, best_st)
            if st_cc is not None and is_better(st_cc, best_st, mode):
                best_st = st_cc
                shutil.copy2(tmp_cc, best_p); shutil.copy2(tmp_cc, cur_p); cur_st = st_cc
                _, _, best_g = chf.parse_blif(best_p)
                cc_picks += 1; arm_wins[chosen] += 1
                print(f"  [WAVE9   {name:16s} c{c:02d} {arm_names[chosen]:8s} CC-PICK] NEW BEST {st0[0]}/{st0[2]}L -> {best_st[0]}/{best_st[2]}L({best_st[1]}e) (dLUT={best_st[0]-st0[0]:+d}, dLev={best_st[2]-st0[2]:+d})", flush=True)
            if os.path.exists(tmp_cc): os.remove(tmp_cc)

        allow_up = 3 if temp >= 0.85 else (2 if temp >= 0.55 else (1 if temp >= 0.30 else 0))
        depth_ok = (mode == "size") or (st1[2] <= best_st[2])
        want_best = is_better(st1, best_st, mode)
        want_cur = False
        if depth_ok:
            if is_better(st1, cur_st, mode):
                want_cur = True
            elif st1[0] <= best_st[0] + allow_up:
                dE = (st1[0] - cur_st[0]) * 2.0 + max(0, st1[1] - cur_st[1]) * 0.025
                if dE <= 0.0 or (temp > 1e-5 and rng.random() < math.exp(-dE / max(temp * 3.0, 0.15))):
                    want_cur = True

        step_ok = True; pat_file = None
        if trans_cert and (want_best or want_cur):
            step_ok, pat_file = abc_gia_cec_fast(cur_p, tmp1, tmo=45 if want_best else 20)
            if not step_ok: want_best = False; want_cur = False

        if step_ok:
            src_use = pat_file if (pat_file and os.path.exists(pat_file)) else tmp1
            if want_best or want_cur or not trans_cert:
                update_archive(src_use, st1)
            if want_cur:
                shutil.copy2(src_use, cur_p); cur_st = st1
            if want_best:
                best_st = st1
                shutil.copy2(src_use, best_p); shutil.copy2(src_use, cur_p); cur_st = st1
                _, _, best_g = chf.parse_blif(best_p)
                arm_wins[chosen] += 1
                if trans_cert and is_rank_better(best_st, st0, mode):
                    trans_certified_any = True
                    shutil.copy2(best_p, os.path.join(cert_dir, f"{name}_{best_st[0]}lut_{best_st[2]}lev.blif"))
                ctag = " [CERT]" if trans_cert else ""
                print(f"  [WAVE9   {name:16s} c{c:02d} {arm_names[chosen]:8s} T={temp:.2f}]{ctag} NEW BEST {st0[0]}/{st0[2]}L -> {best_st[0]}/{best_st[2]}L({best_st[1]}e) (dLUT={best_st[0]-st0[0]:+d}, dLev={best_st[2]-st0[2]:+d})", flush=True)
        if pat_file and os.path.exists(pat_file): os.remove(pat_file)
        if os.path.exists(tmp1): os.remove(tmp1)

        if temp == 0.00 and c + 1 < cycles:
            if c >= 17 or len(archive) <= 1:
                shutil.copy2(best_p, cur_p); cur_st = best_st
            else:
                cells = list(archive.keys())
                cells.sort(key=lambda k: (archive[k][2], -k[1]))
                pick_cell = cells[0]
                ep, est, vis = archive[pick_cell]
                archive[pick_cell] = (ep, est, vis + 1)
                xo_p = os.path.join(work_dir, f"{name}_c{c}_xo.blif")
                if best_st[0] <= 12000 and cc_crossover(best_p, ep, xo_p, mode):
                    st_xo = abc_stats(xo_p)
                    if st_xo and ((mode == "size") or (st_xo[2] <= best_st[2])):
                        shutil.copy2(xo_p, cur_p); cur_st = st_xo
                    else:
                        shutil.copy2(ep, cur_p); cur_st = est
                else:
                    shutil.copy2(ep, cur_p); cur_st = est
                if os.path.exists(xo_p): os.remove(xo_p)

    shutil.rmtree(arch_dir, ignore_errors=True)
    dt = time.time() - t0
    cec_str = "SKIP"
    if is_rank_better(best_st, st0, mode):
        if trans_cert and trans_certified_any:
            cec_str = "PASS_TRANSITIVE"
        else:
            patched = os.path.join(work_dir, f"{name}_patched.blif")
            subprocess.run(["python3", PATCH, inp, best_p, patched], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            cand_v = patched if os.path.exists(patched) else best_p
            r = subprocess.run([ABC, "-q", f"cec -n {inp} {cand_v}"], capture_output=True, text=True, timeout=900)
            if "Networks are equivalent" in (r.stdout + r.stderr):
                cec_str = "PASS"
                shutil.copy2(cand_v, os.path.join(cert_dir, f"{name}_{best_st[0]}lut_{best_st[2]}lev.blif"))
            else:
                cec_str = "FAIL_OR_TMO"
        print(f"*** WAVE9   {name:16s} ({mode:5s}): {st0[0]}/{st0[2]}L -> {best_st[0]}/{best_st[2]}L (dLUT={best_st[0]-st0[0]:+d}, dLev={best_st[2]-st0[2]:+d}) | CEC={cec_str} | wins={arm_wins} cc={cc_picks} arch={len(archive)} | {dt:.1f}s ***", flush=True)
    else:
        print(f"    WAVE9   {name:16s} ({mode:5s}): held at {best_st[0]}/{best_st[2]}L (edges {st0[1]}->{best_st[1]}) arch={len(archive)} | {dt:.1f}s", flush=True)
    return name, st0, best_st, cec_str, arm_wins

def main():
    subset = set(sys.argv[1].split(",")) if len(sys.argv) > 1 and sys.argv[1] != "all" else None
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    work_dir = "v6_wave9"
    cert_dir = "v6_wave8_5/certified_wins"
    os.makedirs(work_dir, exist_ok=True); os.makedirs(cert_dir, exist_ok=True)
    _, _, _, eng_tag = gnn_cmd_base()
    print(f"=== WAVE 9 (Freefall v6.2 Carbon-Complete): {eng_tag} + Move15 + Move32v3 + Fission + MAP-Elites (W={workers}) ===", flush=True)

    M_DIR = os.path.join(REPO_ROOT, "results", "certified_records")
    def gl(pat): return sorted(glob.glob(pat))
    def all_c(name, extra=None):
        res = (gl(f"v6_wave8_5/certified_wins/{name}_*.blif") +
               gl(f"v6_wave8/certified_wins/{name}_*.blif") +
               gl(f"v5_exp3_wave7/certified_wins/{name}_*.blif") +
               gl(f"{M_DIR}/{name}_*.blif"))
        if extra: res += extra
        return res

    specs = [
        ("voter_size",       "size",  all_c("voter_size"), 24),
        ("square_size",      "size",  all_c("square_size"), 24),
        ("multiplier_size",  "size",  all_c("multiplier_size"), 24),
        ("mem_ctrl_size",    "size",  all_c("mem_ctrl_size"), 24),
        ("mem_ctrl_depth",   "depth", all_c("mem_ctrl_depth"), 24),
        ("square_depth",     "depth", all_c("square_depth"), 24),
        ("multiplier_depth", "depth", all_c("multiplier_depth"), 24),
        ("log2_depth",       "depth", all_c("log2_depth"), 24),
        ("sixteen_size",     "size",  all_c("sixteen_size"), 18),
        ("twenty_size",      "size",  all_c("twenty_size"), 18),
        ("twentythree_size", "size",  all_c("twentythree_size"), 18),
    ]

    tracks = []
    for name, mode, cands, cyc in specs:
        if subset is not None and name not in subset: continue
        bp, bst = pick_best_existing(cands, mode)
        if bp:
            print(f"  [SEED {name:16s}] {bp} ({bst[0]}/{bst[2]}L, {bst[1]}e)", flush=True)
            tracks.append((name, mode, bp, cyc))

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(assault_track, name, mode, inp, work_dir, cert_dir, cyc) for name, mode, inp, cyc in tracks]
        for f in as_completed(futs):
            f.result()
    print("=== WAVE 9 COMPLETE ===", flush=True)

if __name__ == "__main__":
    main()
