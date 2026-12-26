#!/usr/bin/env python3
"""
gen_iter5_v5harvest.py — Gen-8 & Gen-7 Iter-5 Self-Play Dataset Re-Harvest + Retraining
=======================================================================================
1. Re-harvests all 127 Iter-4 rollout snapshots through the full v5.0 exact harvest cascade
   (Move 25 v2b -> Move 26 v2 -> Move 27 -> Move 28 -> Move 30), updating ground-truth labels
   to TRUE post-v5.0 LUT-6 counts!
2. Generates 48 fresh v5.0 self-play snapshots from our brand-new v5.0 frontiers
   (voter_size 953, sixteen_size 9987, twenty_size 9679, twentythree_size 9719,
    log2_depth 10608, square_depth 2909) and labels them with post-v5.0 exact harvest!
3. Trains `models/freefall_gnn_v8_iter5.bin` (60-D Anthropic+ATG+ETG) and
   `models/freefall_gnn_v7_iter5.bin` (54-D) with --epochs 160!
"""
import os, re, time, shutil, subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(REPO_ROOT, "bin")
ABC = os.environ.get("ABC_BIN") or shutil.which("yosys-abc") or shutil.which("abc") or "/Users/agent/oss-cad-suite/bin/yosys-abc"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

OUTDIR = "v5_iter5_v5harvest"
os.makedirs(OUTDIR, exist_ok=True)

def abc_lut(path):
    r = subprocess.run([ABC, "-q", f"read_blif {path}; &get -m; &ps"], capture_output=True, text=True, timeout=60)
    m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
    return int(m.group(1)) if m else None

def v5_harvest_lut(path, is_depth, tag):
    mstr = "depth" if is_depth else "size"
    cur = path
    tmps = []
    cmds = [
        (os.path.join(BIN_DIR, "move25_v2b_nd_mffc_c11"), ["--rounds", "12"]),
        (os.path.join(BIN_DIR, "move26_v2_joint_mffc_c11"), ["--rounds", "15"]),
        (os.path.join(BIN_DIR, "move27_free_catalyst_mffc_c11"), ["--rounds", "12"]),
        (os.path.join(BIN_DIR, "move28_joint_freecat_c11"), ["--rounds", "10"]),
        (os.path.join(BIN_DIR, "move30_exact_2hop_sdc_odc_c11"), ["--rounds", "10"]),
        (os.path.join(BIN_DIR, "move20_v3_catalyst_c11"), ["--rounds", "3"]),
    ]
    for i, (b, ex) in enumerate(cmds):
        nxt = os.path.join(OUTDIR, f"tmp_{tag}_{i}.blif")
        try:
            subprocess.run([b, "--in", cur, "--out", nxt, "--mode", mstr] + ex,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
            if os.path.exists(nxt):
                cur = nxt; tmps.append(nxt)
        except Exception:
            pass
    fl = abc_lut(cur)
    for f in tmps:
        if os.path.exists(f): os.remove(f)
    return fl

def reharvest_row(idx, gid, pl, old_fl, path):
    if not os.path.exists(path): return None
    is_depth = ("depth" in path)
    fl = v5_harvest_lut(path, is_depth, f"rh_{idx}")
    if fl is None: fl = old_fl
    return (gid, pl, min(fl, old_fl), path)

def gen_fresh_rollout(gid, name, mode, inp, r_idx, temp, seed):
    is_depth = (mode == "depth")
    outp = os.path.join(OUTDIR, f"v5roll_g{gid}_{name}_r{r_idx}.blif")
    dflag = ["--depth"] if is_depth else []
    binp = "bin/freefall_gnn_v8" if (r_idx % 2 == 0) else "bin/freefall_gnn_v7"
    modp = "models/freefall_gnn_v8_iter4.bin" if (r_idx % 2 == 0) else "models/freefall_gnn_v7_iter4.bin"
    try:
        subprocess.run([binp, "--play", modp, inp, outp, "--rounds", "5", "--sa-temp", f"{temp:.2f}", "--seed", str(seed)] + dflag,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
    except Exception:
        return None
    if not os.path.exists(outp): return None
    pl = abc_lut(outp)
    if pl is None: return None
    fl = v5_harvest_lut(outp, is_depth, f"fr_{gid}_{r_idx}")
    if fl is None: fl = pl
    return (gid, pl, min(fl, pl), os.path.abspath(outp))

def main():
    t0 = time.time()
    old_rows = []
    max_gid = 0
    with open("v4_iter4_v4harvest/rollouts_iter4_v4harvest.txt") as f:
        for line in f:
            p = line.strip().split()
            if len(p) >= 4:
                g = int(p[0]); max_gid = max(max_gid, g)
                old_rows.append((g, int(p[1]), int(p[2]), p[3]))

    fresh_specs = [
        ("voter_size",       "size",  "v5_exp3_wave6/certified_wins/voter_size_953lut_19lev.blif"),
        ("sixteen_size",     "size",  "v5_exp3_wave5/certified_wins/sixteen_size_9987lut_187lev.blif"),
        ("twenty_size",      "size",  "v5_exp3_wave5/certified_wins/twenty_size_9679lut_174lev.blif"),
        ("twentythree_size", "size",  "v5_exp3_wave5/certified_wins/twentythree_size_9719lut_181lev.blif"),
        ("log2_depth",       "depth", "v5_exp3_wave4/certified_wins/log2_depth_10608lut_16lev.blif"),
        ("square_depth",     "depth", "m27_audition/square_depth_m27.blif"),
    ]
    temps = [0.00, 0.15, 0.30, 0.50, 0.70, 0.90, 0.40, 0.80]

    print(f"=== ITER-5 V5-HARVEST: Re-harvesting {len(old_rows)} snaps + generating 48 fresh v5.0 rollouts (2 workers) ===", flush=True)
    out_rows = []
    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(reharvest_row, i, g, pl, fl, p) for i, (g, pl, fl, p) in enumerate(old_rows)]
        gid = max_gid + 1
        for nm, md, ip in fresh_specs:
            if not os.path.exists(ip): continue
            for ri, tp in enumerate(temps):
                futs.append(ex.submit(gen_fresh_rollout, gid, nm, md, ip, ri, tp, 55000 + gid * 100 + ri))
            gid += 1
        for f in as_completed(futs):
            res = f.result()
            if res: out_rows.append(res)

    out_rows.sort(key=lambda x: (x[0], x[3]))
    manifest = os.path.join(OUTDIR, "rollouts_iter5_v5harvest.txt")
    with open(manifest, "w") as f:
        for g, pl, fl, p in out_rows:
            f.write(f"{g} {pl} {fl} {p}\n")

    by_g = defaultdict(list)
    for g, pl, fl, _ in out_rows: by_g[g].append(fl)
    tot_pairs = sum(sum(1 for i in range(len(v)) for j in range(i+1, len(v)) if abs(v[i]-v[j]) >= 1) for v in by_g.values())
    print(f"=== ITER-5 DATASET READY: {len(out_rows)} snaps, {tot_pairs} pairs in {time.time()-t0:.1f}s -> {manifest} ===", flush=True)

    print("=== TRAINING Gen-8 60-D Iter-5 -> models/freefall_gnn_v8_iter5.bin ===", flush=True)
    subprocess.run(["bin/freefall_gnn_v8", "--train-manifest", manifest, "models/freefall_gnn_v8_iter5.bin", "--epochs", "160"], check=True)
    print("=== TRAINING Gen-7 54-D Iter-5 -> models/freefall_gnn_v7_iter5.bin ===", flush=True)
    subprocess.run(["bin/freefall_gnn_v7", "--train-manifest", manifest, "models/freefall_gnn_v7_iter5.bin", "--epochs", "160"], check=True)
    print(f"=== ITER-5 TRAINING COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)

if __name__ == "__main__":
    main()
