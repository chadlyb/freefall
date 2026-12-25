#!/usr/bin/env python3
"""
run_nonlocal_resub.py — Leveraging POC-2: Non-Local Global CMI Basis Rewriter!
Finds MFFC >= 2 nodes u expressible as an EXACT 1-LUT-6 function f(b0..b5) of non-local wires
scattered anywhere earlier in the DAG (respecting arr[b_j] <= arr[u] - 1 in depth mode for strict dLev=+0!).
Formally verifies every candidate with Bitwuzla (union TFI cone <= 1,500 LUTs) or verbatim-patched Stock ABC cec -n,
commits all verified LUT-saving rewrites, and audits final netlists with Stock ABC &ps + cec -n.
"""
import collections, concurrent.futures, ctypes, os, random, subprocess, sys, time

LAB = "/Users/agent/atg_lab/poly_lut_lab"
R8 = f"{LAB}/round8_infoflow"
PROD = f"{LAB}/prod_contest"
R52 = f"{LAB}/round5_c11_v2"
R7 = f"{LAB}/round7_k25_c11"
BITWUZLA = "/Users/agent/oss-cad-suite/bin/bitwuzla"
ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"

sys.path.insert(0, f"{LAB}/src")
sys.path.insert(0, PROD)
sys.path.insert(0, f"{LAB}/round4_cert")
from lab_core import tt64_to_cubes
from zerosat_prod import ProdNet, lk, abc_official_ps, shrink_redundant_pins
from patch_preserve_blif import patch_blif

os.makedirs(f"{R8}/out_nlb", exist_ok=True)

TARGETS = [
    ("div_depth_15463",     "depth", f"{LAB}/milestone_v1/netlists/certified_records/div_depth_15463lut_45lev.blif",   800),
    ("log2_depth_10665",    "depth", f"{LAB}/milestone_v1/netlists/certified_records/log2_depth_10665lut_16lev.blif",  600),
    ("mult_depth_4667",     "depth", f"{LAB}/milestone_v1/netlists/certified_records/multiplier_depth_4667lut_9lev.blif", 500),
    ("square_depth_2920",   "depth", f"{LAB}/milestone_v1/netlists/certified_records/square_depth_2920lut_8lev.blif",  400),
    ("sixteen_size_10408",  "size",  f"{LAB}/milestone_v1/netlists/certified_records/sixteen_size_10408lut_106lev.blif", 700),
    ("twenty_size_10081",   "size",  f"{LAB}/milestone_v1/netlists/certified_records/twenty_size_10081lut_106lev.blif",  700),
    ("twentythree_sz_10093","size",  f"{LAB}/milestone_v1/netlists/certified_records/twentythree_size_10093lut_102lev.blif", 700),
    ("hyp_size_21699",      "size",  f"{LAB}/milestone_v1/netlists/certified_records/hyp_size_21699lut_8257lev.blif",  600),
    ("EPFL_square_k25",     "size",  f"{R7}/out/EPFL_square_v2_k25.blif",                                              400),
    ("EPFL_mult_k25",       "size",  f"{R7}/out/EPFL_multiplier_v2_k25.blif",                                          400),
    ("EPFL_memc_k25",       "size",  f"{R7}/out/EPFL_mem_ctrl_v2_k25_sync.blif",                                       600),
]

def popcnt(x):
    return bin(x).count("1")

def lut_to_smt(in_names, tt):
    k = len(in_names)
    fm = (1 << (1 << k)) - 1
    tt &= fm
    if tt == 0: return "false"
    if tt == fm: return "true"
    use_neg = False
    if bin(tt).count("1") > (1 << (k - 1)):
        tt = (~tt) & fm; use_neg = True
    cubes = tt64_to_cubes(k, tt)
    terms = []
    for pat, _ in cubes:
        lits = [in_names[j] if ch == "1" else f"(not {in_names[j]})" for j, ch in enumerate(pat) if ch in ("0", "1")]
        if not lits: terms.append("true")
        elif len(lits) == 1: terms.append(lits[0])
        else: terms.append("(and " + " ".join(lits) + ")")
    expr = terms[0] if len(terms) == 1 else ("(or " + " ".join(terms) + ")")
    return f"(not {expr})" if use_neg else expr

def sim_prodnet(net, n_words=256, seed=314159):
    """Run liblab_kernels global SIMD simulation directly on ProdNet!"""
    n_pi = net.n_pi
    topo = net.topo
    n_nodes = len(topo)
    id2idx = {i: i for i in range(n_pi)}
    for idx, u in enumerate(topo):
        id2idx[u] = n_pi + idx
    fk = (ctypes.c_int * n_nodes)()
    fi = (ctypes.c_int * (n_nodes * 6))()
    ftt = (ctypes.c_uint64 * n_nodes)()
    for idx, u in enumerate(topo):
        ins, tt = net.nodes[u]
        fk[idx] = len(ins); ftt[idx] = tt
        for j, f in enumerate(ins):
            fi[idx * 6 + j] = id2idx[f]
    sim = (ctypes.c_uint64 * ((n_pi + n_nodes) * n_words))()
    lk.lab_sim_circuit(n_pi, n_nodes, fk, fi, ftt, seed, n_words, sim)
    return id2idx, sim

def compute_mffc_prod(net, root):
    mffc = {root}
    rem_fo = {}
    q = collections.deque([root])
    while q:
        u = q.popleft()
        for f in net.nodes[u][0]:
            if f < net.n_pi or f in mffc or f in net.po_set:
                continue
            rem_fo[f] = rem_fo.get(f, len(net.fanouts.get(f, ()))) - 1
            if rem_fo[f] == 0:
                mffc.add(f); q.append(f)
    return mffc

def prove_cone_bitwuzla(net, u, basis, tt_cand, max_cone=1500):
    cone = set()
    stk = [u] + list(basis)
    while stk:
        v = stk.pop()
        if v < net.n_pi or v in cone: continue
        cone.add(v)
        if len(cone) > max_cone:
            return "BIG"
        for f in net.nodes[v][0]:
            stk.append(f)
    pis = set()
    for v in cone:
        for f in net.nodes[v][0]:
            if f < net.n_pi: pis.add(f)
    for b in basis:
        if b < net.n_pi: pis.add(b)
    lines = ["(set-logic QF_UF)"]
    for p in sorted(pis): lines.append(f"(declare-const w_{p} Bool)")
    for v in sorted(cone, key=lambda x: net.topo_pos[x]):
        ins, tt = net.nodes[v]
        lines.append(f"(define-fun w_{v} () Bool {lut_to_smt([f'w_{f}' for f in ins], tt)})")
    lines.append(f"(define-fun f_new () Bool {lut_to_smt([f'w_{b}' for b in basis], tt_cand)})")
    lines.append(f"(assert (distinct w_{u} f_new))")
    lines.append("(check-sat)")
    try:
        r = subprocess.run([BITWUZLA], input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=6.0)
        first = (r.stdout.strip().splitlines() or ["err"])[0].strip()
        if first == "unsat": return "PROVEN"
        if first == "sat": return "REFUTED"
        return "ERR"
    except subprocess.TimeoutExpired:
        return "T/O"

def prove_single_swap_abc(cur_base_path, cand_net, work_dir, tag):
    tmp_raw = f"{work_dir}/{tag}_raw.blif"
    tmp_pat = f"{work_dir}/{tag}_pat.blif"
    cand_net.write_blif(tmp_raw)
    patch_blif(cur_base_path, tmp_raw, tmp_pat)
    try:
        r = subprocess.run([ABC, "-q", f"cec -n {cur_base_path} {tmp_pat}"], capture_output=True, text=True, timeout=20.0)
        out = r.stdout + r.stderr
        if "Networks are equivalent" in out: return "PROVEN"
        if "NOT EQUIVALENT" in out: return "REFUTED"
        return "T/O"
    except subprocess.TimeoutExpired:
        return "T/O"

def run_target(spec):
    name, mode, in_path, max_targets = spec
    t0 = time.time()
    net = ProdNet(in_path)
    orig_lut, orig_lev = abc_official_ps(in_path)
    work_dir = f"{R8}/out_nlb/work_{name}"
    os.makedirs(work_dir, exist_ok=True)
    cur_ref = f"{work_dir}/cur_ref.blif"
    net.write_blif(cur_ref)
    patch_blif(in_path, cur_ref, cur_ref + ".p")
    os.replace(cur_ref + ".p", cur_ref)

    W_DISC = 32; W_TOT = 256
    FULL_DISC = (1 << (64 * W_DISC)) - 1
    rng = random.Random(20261224)
    tot_wins = 0; tot_saved = 0; bz_ok = 0; abc_ok = 0; ref_cnt = 0

    for rnd in range(3):
        if time.time() - t0 > 240.0:
            break
        id2idx, sim = sim_prodnet(net, n_words=W_TOT, seed=314159 + rnd * 17)
        all_wires = list(range(net.n_pi)) + list(net.topo)
        disc_bits = {}
        for v in all_wires:
            base = id2idx[v] * W_TOT
            x = 0
            for w in range(W_DISC):
                x |= (int(sim[base + w]) << (64 * w))
            disc_bits[v] = x

        mffc_list = []
        for u in net.topo:
            if len(net.nodes[u][0]) < 2: continue
            m = compute_mffc_prod(net, u)
            if len(m) >= 2:
                mffc_list.append((len(m), u, m))
        mffc_list.sort(reverse=True)
        # Prioritize largest MFFCs first!
        cands_u = mffc_list[:min(len(mffc_list), max_targets)]
        rnd_wins = 0

        for mffc_sz, u, mffc_set in cands_u:
            if time.time() - t0 > 240.0:
                break
            if u not in net.nodes or len(net.nodes[u][0]) < 2:
                continue
            # Re-check MFFC in case earlier wins modified fanouts
            mffc_set = compute_mffc_prod(net, u)
            mffc_sz = len(mffc_set)
            if mffc_sz < 2:
                continue

            u_mask = disc_bits[u]
            u_ones = popcnt(u_mask)
            if u_ones == 0 or u_ones == 64 * W_DISC:
                continue

            u_pos = net.topo_pos[u]
            u_arr = net.arr[u]
            # Eligible earlier wires (strictly earlier topo_pos, not in mffc_set; in depth mode arr <= u_arr - 1!)
            earlier = [
                w for w in all_wires
                if net.topo_pos.get(w, 10**9) < u_pos
                and w not in mffc_set
                and (mode != "depth" or net.arr[w] <= u_arr - 1)
            ]
            if not earlier:
                continue
            if len(earlier) > 1600:
                # Include 2-hop + 1500 random global wires!
                hop1 = set(net.nodes[u][0])
                hop2 = set(hop1)
                for f in hop1:
                    if f >= net.n_pi and f in net.nodes: hop2 |= set(net.nodes[f][0])
                pool = list((hop2 & set(earlier)) | set(rng.sample(earlier, 1500)))
            else:
                pool = earlier

            N_VEC = 64 * W_DISC
            scored = []
            for w in pool:
                wm = disc_bits[w]
                c11 = popcnt(u_mask & wm)
                c01 = popcnt((~u_mask & FULL_DISC) & wm)
                c10 = u_ones - c11
                c00 = (N_VEC - u_ones) - c01
                n1 = c11 + c01; n0 = c10 + c00
                if n1 == 0 or n0 == 0: continue
                imp = (c11 * c01) / n1 + (c10 * c00) / n0
                scored.append((imp, w))
            scored.sort()
            top_cands = [w for _, w in scored[:96]]

            basis = []
            buckets = [(u_mask, (~u_mask) & FULL_DISC)]
            solved = False
            for _ in range(6):
                best_w, best_err = -1, 10**18
                for w in top_cands:
                    if w in basis: continue
                    wm = disc_bits[w]; nwm = (~wm) & FULL_DISC
                    err = 0
                    for on_b, off_b in buckets:
                        a1 = popcnt(on_b & wm); b1 = popcnt(off_b & wm)
                        a0 = popcnt(on_b & nwm); b0 = popcnt(off_b & nwm)
                        err += (a1 if a1 < b1 else b1) + (a0 if a0 < b0 else b0)
                    if err < best_err:
                        best_err = err; best_w = w
                        if err == 0: break
                if best_w < 0: break
                basis.append(best_w)
                wm = disc_bits[best_w]; nwm = (~wm) & FULL_DISC
                nb = []
                for on_b, off_b in buckets:
                    o0, z0 = on_b & nwm, off_b & nwm
                    o1, z1 = on_b & wm,  off_b & wm
                    if o0 and z0: nb.append((o0, z0))
                    if o1 and z1: nb.append((o1, z1))
                buckets = nb
                if not buckets:
                    solved = True; break
            if not solved:
                continue

            # Validate on ALL 16,384 vectors!
            k = len(basis)
            tt_cand = 0; seen_pat = 0; val_ok = True
            u_base = id2idx[u] * W_TOT
            b_bases = [id2idx[b] * W_TOT for b in basis]
            for wi in range(W_TOT):
                uw = int(sim[u_base + wi])
                bw = [int(sim[b_bases[j] + wi]) for j in range(k)]
                for pat in range(1 << k):
                    m = 0xFFFFFFFFFFFFFFFF
                    for j in range(k):
                        m &= bw[j] if ((pat >> j) & 1) else (~bw[j] & 0xFFFFFFFFFFFFFFFF)
                    if not m: continue
                    on_m = m & uw; off_m = m & (~uw & 0xFFFFFFFFFFFFFFFF)
                    if on_m and off_m: val_ok = False; break
                    bit_v = 1 if on_m else 0
                    if (seen_pat >> pat) & 1:
                        if ((tt_cand >> pat) & 1) != bit_v: val_ok = False; break
                    else:
                        seen_pat |= (1 << pat)
                        if bit_v: tt_cand |= (1 << pat)
                if not val_ok: break
            if not val_ok:
                continue

            # Shrink redundant pins and check strict depth/LUT gain!
            s_ins, s_tt = shrink_redundant_pins(basis, tt_cand)
            if mode == "depth":
                new_arr = (1 + max((net.arr[w] for w in s_ins), default=0)) if len(s_ins) >= 2 else (net.arr[s_ins[0]] if len(s_ins) == 1 else 0)
                if new_arr > u_arr:
                    continue

            # Formal equivalence check (Bitwuzla up to 1,500-LUT cone, else ABC single-swap CEC!)
            pst = prove_cone_bitwuzla(net, u, s_ins, s_tt, max_cone=1500)
            cand_net = None
            if pst == "BIG":
                cand_net = net.clone()
                cand_net.nodes[u] = (list(s_ins), int(s_tt))
                cand_net.refresh()
                if cand_net.lut_count < net.lut_count and (mode != "depth" or cand_net.max_level <= net.max_level):
                    pst = prove_single_swap_abc(cur_ref, cand_net, work_dir, f"r{rnd}_u{u}")
                    if pst == "PROVEN": abc_ok += 1
            elif pst == "PROVEN":
                bz_ok += 1

            if pst != "PROVEN":
                if pst == "REFUTED": ref_cnt += 1
                continue

            if cand_net is None:
                cand_net = net.clone()
                cand_net.nodes[u] = (list(s_ins), int(s_tt))
                cand_net.refresh()

            if cand_net.lut_count < net.lut_count and (mode != "depth" or cand_net.max_level <= net.max_level):
                gain = net.lut_count - cand_net.lut_count
                prev_l = net.lut_count
                net = cand_net
                tot_wins += 1; tot_saved += gain; rnd_wins += 1
                print(f"  [NLB-WIN!] {name}: u={net.names.get(u, u)} MFFC={mffc_sz} k={len(s_ins)} -> lut {prev_l}->{net.lut_count} (-{gain}, lev={net.max_level}L)", flush=True)
                # Break inner round to refresh sim indices cleanly after structural change
                net.write_blif(cur_ref)
                patch_blif(in_path, cur_ref, cur_ref + ".p")
                os.replace(cur_ref + ".p", cur_ref)
                break
        if rnd_wins == 0:
            break

    out_raw = f"{R8}/out_nlb/{name}_nlb_raw.blif"
    out_pat = f"{R8}/out_nlb/{name}_nlb.blif"
    net.write_blif(out_raw)
    patch_blif(in_path, out_raw, out_pat)
    nl, nv = abc_official_ps(out_pat)
    if nl == orig_lut and nv == orig_lev:
        cec_st = "SKIP(0)"
    else:
        r = subprocess.run([ABC, "-q", f"cec -n {in_path} {out_pat}"], capture_output=True, text=True, timeout=300)
        out = r.stdout + r.stderr
        cec_st = "ABC_CEC=PASS" if "Networks are equivalent" in out else ("ABC_CEC=FAIL!!!" if "NOT EQUIVALENT" in out else "ABC_CEC=UNDEC")
    return (
        f"NLB-RESUB {name:20s} | {mode:5s} | {orig_lut:6d}/{orig_lev:4d}L -> {nl:6d}/{nv:4d}L "
        f"(dLUT={nl-orig_lut:+4d}, dLev={nv-orig_lev:+3d}) | {cec_st:13s} | "
        f"wins={tot_wins:2d} (bz={bz_ok:2d},abc={abc_ok:2d},ref={ref_cnt:3d}) | {time.time()-t0:.1f}s"
    )

if __name__ == "__main__":
    print("=== STREAM A: NON-LOCAL GLOBAL CMI BASIS REWRITER + FORMAL PROOF (4 CORES) ===", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(run_target, TARGETS):
            print(res, flush=True)
