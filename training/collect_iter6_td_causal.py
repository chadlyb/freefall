#!/usr/bin/env python3
"""
collect_iter6_td_causal.py — Carbon Pillar 1.1 & 1.2 Full Self-Play Data Pipeline
=================================================================================
1. Collects fresh multi-step (T=6) sawtooth wave trajectories across 14 diverse EPFL Size & Depth
   circuits using our full v6.2 action space (GNN-9.2 Fission + Move 32 v3 + Move 33 + Move 34).
2. Computes exact discounted TD(gamma=0.85) returns R_t = sum_{k=0}^{T-1-t} 0.85^k * dLUT_{t+k}
   AND post-drain edge counts for soft plateau ranking pairs (Carbon Pillar 1.1).
3. Simultaneously extracts exact CAUSAL Pre-Play 4-Head supervision (Carbon Pillar 1.2):
     - M_play  = gates mutated during neutral play (cur_t -> mid_t)
     - C_drain = gates deleted/changed during exact harvest (mid_t -> post_t) when dLUT < 0
     - Labels gates on cur_t (pre-play!) into 4 role-specific heads:
         Head 0 (Peel/Fission) : child hubs fo in {2,3,4}
         Head 1 (Bridge/Diam)  : shared child hubs fo in {2,3} with sibling pin overlap
         Head 2 (Ash-fo1)      : parent roots with at least one fo==1 fanin
         Head 3 (Rebind)       : parent roots whose inputs changed or feed C_drain
       with weight 1.0 on M_play ∩ Ball_2(C_drain) and 0.35 on Ball_1(C_drain) \ M_play!
4. Trains:
     - `models/freefall_gnn_v10_iter6.bin` (66-D + m_out_max + TD(gamma) + post_edge + zero-leak Val)
     - `models/freefall_policy_v10_4h.bin` (98-D [feat, h1_mean] -> 32 -> 4 role-conditioned heads!)
"""
import os, sys, shutil, re, time, glob, shutil, subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR = os.path.join(REPO_ROOT, "bin")
WT_DIR  = os.path.join(REPO_ROOT, "weights")
sys.path.insert(0, os.path.join(REPO_ROOT, "tool", "verify"))
import certify_hyp_fast as chf

ABC = os.environ.get("ABC_BIN") or shutil.which("yosys-abc") or shutil.which("abc") or "/Users/agent/oss-cad-suite/bin/yosys-abc"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

OUT_DIR = "v6_iter6_td"
SNAP_DIR = os.path.join(OUT_DIR, "snaps")
MANIFEST_OUT = os.path.join(OUT_DIR, "rollouts_iter6_td.txt")
GNN10_BIN = os.path.join(WT_DIR, "freefall_gnn_v10_iter6.bin")
POL4_BIN  = os.path.join(WT_DIR, "freefall_policy_v10_4h.bin")
V5_MAN    = "v5_iter5_v5harvest/rollouts_iter5_v5harvest.txt"

GNN92  = os.path.join(BIN_DIR, "freefall_gnn_v9_2")
GNN10  = os.path.join(BIN_DIR, "freefall_gnn_v10")
M_GNN8 = os.path.join(WT_DIR, "freefall_gnn_v8_iter5.bin")
M_POL  = os.path.join(WT_DIR, "freefall_policy_v9_2.bin")

HARVEST = [
    (os.path.join(BIN_DIR, "move33_fanout_peel_collapse_c11"), ["--rounds", "6"]),
    (os.path.join(BIN_DIR, "move25_v2b_nd_mffc_c11"),          ["--rounds", "8"]),
    (os.path.join(BIN_DIR, "move26_v2_joint_mffc_c11"),        ["--rounds", "8"]),
    (os.path.join(BIN_DIR, "move27_free_catalyst_mffc_c11"),   ["--rounds", "6"]),
    (os.path.join(BIN_DIR, "move28_joint_freecat_c11"),        ["--rounds", "6"]),
    (os.path.join(BIN_DIR, "move32_v3_core_brot_c11"),         ["--rounds", "4"]),
    (os.path.join(BIN_DIR, "move34_triple_index_joint_c11"),   ["--rounds", "3"]),
]

def abc_stats(path):
    try:
        r = subprocess.run([ABC, "-q", f"read_blif {path}; &get -m; &ps"], capture_output=True, text=True, timeout=60)
        m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
        return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except Exception:
        return None

def run_harvest(inp, outp, mode):
    cur = inp; tmps = []
    for i, (b, args) in enumerate(HARVEST):
        if not os.path.exists(b): continue
        nxt = f"{outp}.h{i}.blif"
        try:
            r = subprocess.run([b, "--in", cur, "--out", nxt, "--mode", mode] + args,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=25)
            if r.returncode == 0 and os.path.exists(nxt):
                cur = nxt; tmps.append(nxt)
        except Exception:
            pass
    shutil.copy2(cur, outp)
    for f in tmps:
        if os.path.exists(f): os.remove(f)

def compute_causal_labels(cur_p, mid_p, post_p):
    """Compute Carbon Pillar 1.2 role-conditioned causal trigger labels on cur_p (pre-play)!"""
    _, _, g_cur  = chf.parse_blif(cur_p)
    _, _, g_mid  = chf.parse_blif(mid_p)
    _, _, g_post = chf.parse_blif(post_p)
    if len(g_post) >= len(g_cur):
        return None

    # M_play: gates mutated between cur -> mid
    m_play = {u for u in g_cur if u not in g_mid or not chf.gates_equal(g_cur[u], g_mid[u])}
    # C_drain: gates deleted or changed between mid -> post
    c_drain = ({u for u in g_mid if u not in g_post} |
               {u for u in g_post if u in g_mid and not chf.gates_equal(g_mid[u], g_post[u])})
    c_in_cur = c_drain & set(g_cur.keys())
    if not c_in_cur:
        return None

    # Build undirected 1-hop adjacency & directed fanouts on cur_p
    fouts = defaultdict(list)
    fo_cnt = defaultdict(int)
    adj = defaultdict(set)
    for u, (ins, _) in g_cur.items():
        for x in ins:
            fo_cnt[x] += 1
            if x in g_cur:
                fouts[x].append(u)
                adj[u].add(x); adj[x].add(u)

    ball1 = set(c_in_cur)
    for u in list(c_in_cur):
        ball1 |= adj[u]
    ball2 = set(ball1)
    for u in list(ball1):
        ball2 |= adj[u]

    causal = m_play & ball2
    part   = ball1 - m_play

    labels = {}
    for u, (ins, _) in g_cur.items():
        if len(ins) < 2: continue
        w = 1.0 if u in causal else (0.35 if u in part else 0.0)
        if w == 0.0:
            labels[u] = (0.0, 0.0, 0.0, 0.0)
            continue
        fo = fo_cnt[u]
        has_fo1_fi = any(x in g_cur and fo_cnt[x] == 1 for x in ins)
        # Check if fanouts of u share at least one other input (bridge candidate!)
        has_sib_ov = False
        if fo in (2, 3):
            fl = fouts[u]
            for a in range(len(fl)):
                sa = set(g_cur[fl[a]][0]) - {u}
                for b in range(a + 1, len(fl)):
                    if sa & (set(g_cur[fl[b]][0]) - {u}):
                        has_sib_ov = True; break
                if has_sib_ov: break
        y0 = w if fo in (2, 3, 4) else (0.35 * w if fo == 1 else 0.0)  # Peel / Fission child hub
        y1 = w if (fo in (2, 3) and has_sib_ov) else (0.35 * w if fo in (2, 3) else 0.0)  # Bridge / Diamond hub
        y2 = w if has_fo1_fi else 0.0  # Ashenhurst fo==1 parent root
        y3 = w if (u in m_play or u in c_in_cur) else (0.35 * w)  # Sibling / 2-to-1 rebind parent root
        labels[u] = (y0, y1, y2, y3)
    return labels

def rollout_circuit(spec):
    bid, name, mode, seed_path = spec
    dflag = ["--depth"] if mode == "depth" else []
    pflag = ["--policy", M_POL] if os.path.exists(M_POL) else []
    temps = [0.95, 0.65, 0.40, 0.20, 0.08, 0.00]
    manifest_rows = []
    causal_records = []  # (bid, mode, cur_p, labels_dict)

    for wave in range(2):
        cur = os.path.join(SNAP_DIR, f"b{bid}_{name}_w{wave}_init.blif")
        shutil.copy2(seed_path, cur)
        wave_steps = []  # (cur_p, lb, la, pe, dlut)
        for t, temp in enumerate(temps):
            cur_t  = os.path.join(SNAP_DIR, f"b{bid}_{name}_w{wave}_t{t}_pre.blif")
            mid_t  = os.path.join(SNAP_DIR, f"b{bid}_{name}_w{wave}_t{t}_mid.blif")
            post_t = os.path.join(SNAP_DIR, f"b{bid}_{name}_w{wave}_t{t}_post.blif")
            shutil.copy2(cur, cur_t)
            st0 = abc_stats(cur_t)
            if not st0: break

            # Diverse v6.2 play step: GNN9.2 Fission / Move 32 v3 rotate / Move 33 neutral
            sd = 60000 + bid * 997 + wave * 131 + t * 19
            fis = 5 if (temp >= 0.40 and (wave == 1 or t == 0)) else 0
            try:
                if t % 3 == 2 and os.path.exists(os.path.join(BIN_DIR, "move32_v3_core_brot_c11")):
                    subprocess.run([os.path.join(BIN_DIR, "move32_v3_core_brot_c11"), "--in", cur_t, "--out", mid_t, "--mode", mode,
                                    "--rounds", "3", "--rotate", "--max-de", "2", "--prob", "0.35", "--seed", str(sd)],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
                else:
                    fflag = ["--fission", str(fis)] if fis > 0 else []
                    subprocess.run([GNN92, "--play", M_GNN8, cur_t, mid_t, "--rounds", "4",
                                    "--sa-temp", f"{temp:.2f}", "--target-frac", "0.85",
                                    "--seed", str(sd)] + fflag + pflag + dflag,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=45)
            except Exception:
                shutil.copy2(cur_t, mid_t)
            if not os.path.exists(mid_t):
                shutil.copy2(cur_t, mid_t)

            run_harvest(mid_t, post_t, mode)
            st1 = abc_stats(post_t)
            if not st1:
                if os.path.exists(mid_t): os.remove(mid_t)
                if os.path.exists(post_t): os.remove(post_t)
                break

            dlut = st1[0] - st0[0]
            wave_steps.append((cur_t, st0[0], st1[0], st1[1], dlut))

            if dlut < 0:
                lbls = compute_causal_labels(cur_t, mid_t, post_t)
                if lbls:
                    causal_records.append((bid, mode, cur_t, lbls))

            # Advance wave state cleanly (allow modest +2 uphill on hot steps, else take best)
            if dlut <= 0 or (temp >= 0.40 and dlut <= 2):
                shutil.copy2(post_t, cur)
            os.remove(mid_t); os.remove(post_t)

        # Compute exact Carbon Pillar 1.1 Discounted TD(gamma=0.85) returns along wave!
        gamma = 0.85
        T = len(wave_steps)
        for t in range(T):
            cur_t, lb, la, pe, _ = wave_steps[t]
            ret = 0.0; pw = 1.0
            for k in range(t, T):
                ret += pw * float(wave_steps[k][4])
                pw *= gamma
            manifest_rows.append((bid, lb, la, os.path.abspath(cur_t), pe, ret))
        if os.path.exists(cur): os.remove(cur)

    print(f"  [ROLLOUT bid={bid:2d} {name:18s}] {len(manifest_rows)} TD snaps, {len(causal_records)} causal-collapse snaps", flush=True)
    return manifest_rows, causal_records

def main():
    t0 = time.time()
    os.makedirs(SNAP_DIR, exist_ok=True)
    M = os.path.join(REPO_ROOT, "results", "certified_records")
    B_S = os.path.join(os.environ.get("EPFL_BASELINES_DIR", os.path.join(REPO_ROOT, "results", "benchmarks", "epfl_baselines", "best_results")), "size")
    B_D = os.path.join(os.environ.get("EPFL_BASELINES_DIR", os.path.join(REPO_ROOT, "results", "benchmarks", "epfl_baselines", "best_results")), "depth")
    W = "v6_wave8_5/certified_wins"

    def first_ok(paths):
        for p in paths:
            if p and os.path.exists(p): return p
        return None

    # 14 diverse Size & Depth circuits (base_ids 20..33 so grouped val holds out 24, 29!)
    specs = [
        (20, "voter_size",       "size",  first_ok([f"{W}/voter_size_937lut_28lev.blif", f"{W}/voter_size_937lut_31lev.blif"])),
        (21, "square_size",      "size",  first_ok([f"{W}/square_size_1755lut_103lev.blif", f"{W}/square_size_1755lut_104lev.blif"])),
        (22, "multiplier_size",  "size",  first_ok([f"{W}/multiplier_size_3021lut_124lev.blif"])),
        (23, "mem_ctrl_size",    "size",  first_ok([f"{M}/mem_ctrl_size_1545lut_18lev.blif"])),
        (24, "log2_size",        "size",  first_ok([f"{B_S}/log2_size_base.blif"])),         # VAL (24 % 5 == 4)
        (25, "div_size",         "size",  first_ok([f"{B_S}/div_size_base.blif"])),
        (26, "sqrt_size",        "size",  first_ok([f"{B_S}/sqrt_size_base.blif"])),
        (27, "square_depth",     "depth", first_ok([f"{W}/square_depth_2908lut_8lev.blif"])),
        (28, "multiplier_depth", "depth", first_ok([f"{M}/multiplier_depth_4653lut_9lev.blif"])),
        (29, "mem_ctrl_depth",   "depth", first_ok([f"{M}/mem_ctrl_depth_1602lut_5lev.blif"])), # VAL (29 % 5 == 4)
        (30, "voter_depth",      "depth", first_ok([f"{B_D}/voter_depth_base.blif"])),
        (31, "sixteen_size",     "size",  first_ok([f"{W}/sixteen_size_9931lut_197lev.blif", f"{W}/sixteen_size_9933lut_197lev.blif"])),
        (32, "twenty_size",      "size",  first_ok([f"{W}/twenty_size_9626lut_175lev.blif"])),
        (33, "log2_depth",       "depth", first_ok([f"{W}/log2_depth_10604lut_16lev.blif"])),
    ]
    specs = [s for s in specs if s[3] is not None]
    print(f"=== ITER-6 TD(gamma=0.85) + 4-HEAD CAUSAL COLLECTOR ({len(specs)} circuits, W=3) ===", flush=True)

    all_rows = []
    all_causal = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(rollout_circuit, s) for s in specs]
        for fu in as_completed(futs):
            rows, crecs = fu.result()
            all_rows.extend(rows)
            all_causal.extend(crecs)

    # Merge with existing v5 manifest (clean 4-col rows; no pre-drain edge noise!)
    v5_rows = []
    if os.path.exists(V5_MAN):
        with open(V5_MAN) as f:
            for ln in f:
                s = ln.strip()
                if not s or s.startswith("#"): continue
                p = s.split()
                if len(p) >= 4 and os.path.exists(p[3]):
                    v5_rows.append((int(p[0]), int(p[1]), int(p[2]), p[3], -1, float(int(p[2]) - int(p[1]))))

    with open(MANIFEST_OUT, "w") as fo:
        for r in v5_rows + all_rows:
            fo.write(f"{r[0]} {r[1]} {r[2]} {r[3]} {r[4]} {r[5]:.4f}\n")

    print(f"[ITER-6 DATA] Wrote {len(v5_rows)} v5 + {len(all_rows)} new TD snaps = {len(v5_rows)+len(all_rows)} total ({len(all_causal)} causal collapses) in {time.time()-t0:.1f}s", flush=True)

    # 1. Train Carbon-Complete GNN-10.2 (66-D + m_out_max + TD(gamma) + post_edge + zero-leak grouped val!)
    print("=== TRAINING FREEFALL GNN-10.2 (Iter-6 TD) ===", flush=True)
    subprocess.run([GNN10, "--train-manifest", MANIFEST_OUT, GNN10_BIN, "--epochs", "120"], check=True)

    # 2. Extract 98-D [feat[u], h1_mean[u]] embeddings on ALL causal-collapse snapshots + v5 harvest snaps
    #    and train Carbon Pillar 1.2 Role-Conditioned 4-Head Causal Policy P(u, m)!
    print("=== BUILDING 98-D CAUSAL 4-HEAD POLICY DATASET ===", flush=True)
    tr_tsv = os.path.join(OUT_DIR, "pol4_train.tsv")
    va_tsv = os.path.join(OUT_DIR, "pol4_val.tsv")

    # Also include causal-role labels from v5 harvest-reducing snapshots so we have abundant positive examples!
    # (On v5 snaps where mid==cur, we still get exact role-polarized 4-head labels on 98-D [feat, h1_mean]!)
    extra_recs = []
    for bid, lb, la, path, _, _ in v5_rows:
        if la < lb:
            extra_recs.append((bid, "depth" if "depth" in path else "size", path))

    def dump_and_label_causal(args):
        idx, bid, mode, cur_p, lbls = args
        emb_p = os.path.join(OUT_DIR, f"emb_c_{idx}.tsv")
        out_p = os.path.join(OUT_DIR, f"p4_c_{idx}.tsv")
        dflag = ["--depth"] if mode == "depth" else []
        try:
            subprocess.run([GNN10, "--dump-emb", GNN10_BIN, cur_p, emb_p] + dflag,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
            if not os.path.exists(emb_p): return (bid, 0, None)
            cnt = 0
            with open(emb_p) as fi, open(out_p, "w") as fo:
                for ln in fi:
                    cols = ln.rstrip("\n").split("\t")
                    if len(cols) != 99: continue
                    y0, y1, y2, y3 = lbls.get(cols[0], (0.0, 0.0, 0.0, 0.0))
                    fo.write(f"{y0:.2f} {y1:.2f} {y2:.2f} {y3:.2f} " + " ".join(cols[1:]) + "\n")
                    cnt += 1
            return (bid, cnt, out_p)
        finally:
            if os.path.exists(emb_p): os.remove(emb_p)

    def dump_and_label_v5(args):
        idx, bid, mode, path = args
        post_p = os.path.join(OUT_DIR, f"v5post_{idx}.blif")
        emb_p  = os.path.join(OUT_DIR, f"emb_v5_{idx}.tsv")
        out_p  = os.path.join(OUT_DIR, f"p4_v5_{idx}.tsv")
        dflag = ["--depth"] if mode == "depth" else []
        try:
            run_harvest(path, post_p, mode)
            _, _, g0 = chf.parse_blif(path)
            _, _, g1 = chf.parse_blif(post_p)
            if len(g1) >= len(g0): return (bid, 0, None)
            hot = ({u for u in g0 if u not in g1} |
                   {u for u in g1 if u in g0 and not chf.gates_equal(g0[u], g1[u])})
            fouts = defaultdict(list); fo_cnt = defaultdict(int)
            for u, (ins, _) in g0.items():
                for x in ins:
                    fo_cnt[x] += 1
                    if x in g0: fouts[x].append(u)
            hot_ext = set(hot)
            for u in list(hot):
                if u in g0:
                    for x in g0[u][0]:
                        if x in g0: hot_ext.add(x)

            subprocess.run([GNN10, "--dump-emb", GNN10_BIN, path, emb_p] + dflag,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
            if not os.path.exists(emb_p): return (bid, 0, None)
            cnt = 0
            with open(emb_p) as fi, open(out_p, "w") as fo:
                for ln in fi:
                    cols = ln.rstrip("\n").split("\t")
                    if len(cols) != 99: continue
                    u = cols[0]
                    if u not in hot_ext or u not in g0:
                        y0 = y1 = y2 = y3 = 0.0
                    else:
                        w = 1.0 if u in hot else 0.35
                        fo_u = fo_cnt[u]
                        ins = g0[u][0]
                        has_fo1_fi = any(x in g0 and fo_cnt[x] == 1 for x in ins)
                        has_sib_ov = False
                        if fo_u in (2, 3):
                            fl = fouts[u]
                            for a in range(len(fl)):
                                sa = set(g0[fl[a]][0]) - {u}
                                for b in range(a + 1, len(fl)):
                                    if sa & (set(g0[fl[b]][0]) - {u}): has_sib_ov = True; break
                                if has_sib_ov: break
                        y0 = w if fo_u in (2, 3, 4) else 0.0
                        y1 = w if (fo_u in (2, 3) and has_sib_ov) else (0.35 * w if fo_u in (2, 3) else 0.0)
                        y2 = w if has_fo1_fi else 0.0
                        y3 = w if u in hot else 0.35 * w
                    fo.write(f"{y0:.2f} {y1:.2f} {y2:.2f} {y3:.2f} " + " ".join(cols[1:]) + "\n")
                    cnt += 1
            return (bid, cnt, out_p)
        finally:
            for p in (post_p, emb_p):
                if os.path.exists(p): os.remove(p)

    tr_ch, va_ch = [], []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = ([ex.submit(dump_and_label_causal, (i, b, m, p, l)) for i, (b, m, p, l) in enumerate(all_causal)] +
                [ex.submit(dump_and_label_v5, (i, b, m, p)) for i, (b, m, p) in enumerate(extra_recs[:80])])
        for fu in as_completed(futs):
            bid, cnt, ch = fu.result()
            if ch and cnt > 0:
                if (bid % 5) == 4: va_ch.append(ch)
                else: tr_ch.append(ch)

    with open(tr_tsv, "w") as fo:
        for ch in sorted(tr_ch):
            with open(ch) as fc: shutil.copyfileobj(fc, fo)
            os.remove(ch)
    with open(va_tsv, "w") as fo:
        for ch in sorted(va_ch):
            with open(ch) as fc: shutil.copyfileobj(fc, fo)
            os.remove(ch)

    print(f"=== TRAINING 4-HEAD CAUSAL POLICY P(u,m) ON 98-D [feat, h1] (train_ch={len(tr_ch)}, val_ch={len(va_ch)}) ===", flush=True)
    subprocess.run([GNN10, "--train-policy4", tr_tsv, POL4_BIN, "--val", va_tsv, "--epochs", "120"], check=True)
    for p in (tr_tsv, va_tsv):
        if os.path.exists(p): os.remove(p)
    print(f"=== ITER-6 TD + 4-HEAD CAUSAL PIPELINE COMPLETE in {time.time()-t0:.1f}s ===", flush=True)

if __name__ == "__main__":
    main()
