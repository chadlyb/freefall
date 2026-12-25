#!/usr/bin/env python3
"""
T2.2b — True Internal Equivalent-Cut Splicing (Sub-Cone Crossover Across Basins)!
Given a base circuit A and one or more formally equivalent donor circuits B_1..B_m:
  1. Simulates A and all B_i on the EXACT SAME 1024-bit deterministic PI vectors (seed = hash(pi_name)).
  2. Finds candidate equivalent internal cut pairs (u_A, u_B) where sim(u_A) == sim(u_B)
     (and u_A, u_B are NOT structurally identical).
  3. For each candidate pair (u_A, u_B):
     - Computes exact exclusive MFFC(u_A) in A (LUTs that die if u_A is replaced!).
     - Walks backward from u_B in B, STOPPING at every wire w_B whose exact simulation vector
       ALREADY exists as a strictly-earlier non-MFFC wire w_A in A (zero extra LUTs to reuse w_A!).
     - If |new_luts_from_B| < |MFFC(u_A)| (strict net LUT reduction!) AND (in depth mode,
       arr_new(u_A) <= arr_A(u_A)):
       - Verifies the tiny local cut replacement via Stock ABC `cec -n` (or builds a tentative
         full splice and verifies equivalence!).
  4. Commits all non-overlapping verified internal cut splices, scores with `yosys-abc &ps`,
     and verifies the final hybrid circuit with FULL Stock Berkeley ABC `cec -n`!
"""
import collections
import hashlib
import os
import re
import subprocess
import sys

sys.setrecursionlimit(500000)
ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"
PATCH = "/Users/agent/atg_lab/poly_lut_lab/milestone_v1/scripts/patch_preserve_blif.py"
NBITS = 4096
FULL_MASK = (1 << NBITS) - 1


def parse_blif(path):
    model = "top"
    pis, pos = [], []
    lut_order, lut_ins, lut_body = [], {}, {}
    cur, in_exdc = None, False
    with open(path) as f:
        raw = f.readlines()
    lines, buf = [], ""
    for ln in raw:
        if ln.endswith("\\\n"): buf += ln[:-2] + " "
        else: lines.append(buf + ln); buf = ""
    if buf: lines.append(buf)
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"): continue
        if s.startswith("."):
            if s.startswith(".exdc"): in_exdc = True; cur = None; continue
            if in_exdc: continue
            if s.startswith(".model"):
                t = s.split(); model = t[1] if len(t) > 1 else "top"; cur = None
            elif s.startswith(".inputs"): pis.extend(s.split()[1:]); cur = None
            elif s.startswith(".outputs"): pos.extend(s.split()[1:]); cur = None
            elif s.startswith(".names"):
                t = s.split()[1:]; out = t[-1]
                if out not in lut_ins: lut_order.append(out)
                lut_ins[out] = t[:-1]; lut_body[out] = []; cur = out
            elif s.startswith(".end"): break
            else: cur = None
        elif not in_exdc and cur is not None:
            lut_body[cur].append(s)
    return model, pis, pos, lut_order, lut_ins, lut_body


def is_buf_or_const(u, lut_ins, lut_body):
    ins = lut_ins.get(u)
    if ins is None or len(ins) == 0: return True
    return len(ins) == 1 and lut_body[u] == ["1 1"]


def pi_sim_vec(name):
    # Deterministic 4096-bit vector from SHA-256 chunks of PI name
    v = 0
    for c in range(16):
        h = hashlib.sha256(f"{name}#{c}".encode()).digest()
        v = (v << 256) | int.from_bytes(h, "little")
    return v & FULL_MASK


def eval_lut_sim(ins_vecs, body):
    k = len(ins_vecs)
    if k == 0:
        return FULL_MASK if (body and body[0].strip().startswith("1")) else 0
    on_mask, off_mask = 0, 0
    has_on, has_off = False, False
    for line in body:
        t = line.split()
        if len(t) < 2: continue
        pat, out = t[0], t[1]
        m = FULL_MASK
        for j, ch in enumerate(pat):
            if ch == "1": m &= ins_vecs[j]
            elif ch == "0": m &= (~ins_vecs[j]) & FULL_MASK
        if out == "1":
            on_mask |= m; has_on = True
        elif out == "0":
            off_mask |= m; has_off = True
    if has_on:
        return on_mask & FULL_MASK
    if has_off:
        return (~off_mask) & FULL_MASK
    return 0


def simulate_circuit(path, pi_vecs):
    model, pis, pos, lut_order, lut_ins, lut_body = parse_blif(path)
    sim = {}
    arr = {}
    fo = collections.defaultdict(list)
    for u in lut_order:
        for w in lut_ins[u]:
            fo[w].append(u)

    def get_sa(u):
        if u in sim: return sim[u], arr[u]
        if u in pi_vecs:
            sim[u] = pi_vecs[u]; arr[u] = 0; return sim[u], 0
        if u not in lut_ins:
            sim[u] = 0; arr[u] = 0; return 0, 0
        ins = lut_ins[u]
        ivs, ma = [], 0
        for w in ins:
            sv, av = get_sa(w)
            ivs.append(sv)
            if av > ma: ma = av
        sv = eval_lut_sim(ivs, lut_body[u])
        av = ma if is_buf_or_const(u, lut_ins, lut_body) else ma + 1
        sim[u] = sv; arr[u] = av
        return sv, av

    for p in pos: get_sa(p)
    for u in lut_order: get_sa(u)
    return model, pis, pos, lut_order, lut_ins, lut_body, sim, arr, fo


def compute_mffc(root, lut_ins, lut_body, fo, po_set):
    """Exact MFFC of root: set of real LUTs that become dead if root's definition is replaced."""
    mffc = {root}
    changed = True
    while changed:
        changed = False
        for u in list(mffc):
            for w in lut_ins.get(u, []):
                if w in mffc or w not in lut_ins or is_buf_or_const(w, lut_ins, lut_body):
                    continue
                if w in po_set:
                    continue
                if all(v in mffc for v in fo[w]):
                    mffc.add(w)
                    changed = True
    return mffc


def abc_score(blif):
    r = subprocess.run([ABC, "-q", f"read_blif {blif}; &get -m; &ps"], capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if "Mapping (K=6)" in ln:
            clean = re.sub(r"\x1b\[[0-9;]*m", "", ln)
            m = re.search(r"lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)", clean)
            if m: return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return (999999, 999999, 999999)


def write_blif(path, model, pis, pos, lut_ins, lut_body):
    live = set()
    q = list(pos)
    while q:
        u = q.pop()
        if u in live: continue
        live.add(u)
        if u in lut_ins:
            for w in lut_ins[u]:
                if w not in live: q.append(w)
    indeg = {u: 0 for u in live if u in lut_ins}
    adj = collections.defaultdict(list)
    for u in indeg:
        for w in lut_ins[u]:
            if w in indeg: indeg[u] += 1; adj[w].append(u)
    topo = []
    dq = collections.deque([u for u, d in indeg.items() if d == 0])
    while dq:
        u = dq.popleft(); topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0: dq.append(v)
    if len(topo) != len(indeg):
        return False
    with open(path, "w") as f:
        f.write(f".model {model}\n.inputs " + " ".join(pis) + "\n.outputs " + " ".join(pos) + "\n")
        for u in topo:
            f.write(".names " + " ".join(lut_ins[u]) + " " + u + "\n")
            for b in lut_body[u]:
                f.write(b + "\n")
        f.write(".end\n")
    return True


def internal_splice(name, base_path, donor_paths, mode, out_blif):
    if not os.path.exists(base_path):
        return
    m0, pis, pos, _, _, _ = parse_blif(base_path)
    pi_vecs = {p: pi_sim_vec(p) for p in pis}

    model, pis, pos, a_ord, a_ins, a_body, a_sim, a_arr, a_fo = simulate_circuit(base_path, pi_vecs)
    po_set = set(pos)
    # Map simulation vector -> earliest wire in A (for zero-cost reuse!)
    # NEVER index near-constant wires (popcount < 64 or > NBITS-64) to avoid random-sim aliasing!
    def is_informative(sv):
        bc = bin(sv).count("1")
        return 64 <= bc <= (NBITS - 64)

    sim_to_a = {}
    for p in pis:
        sim_to_a[pi_vecs[p]] = p
    for u in sorted(a_ord, key=lambda x: a_arr[x]):
        sv = a_sim[u]
        if is_informative(sv) and sv not in sim_to_a:
            sim_to_a[sv] = u

    # TFO check helper (ensure no spliced wire creates a cycle in A!)
    def get_tfo(root):
        vis = {root}
        q = [root]
        while q:
            x = q.pop()
            for v in a_fo[x]:
                if v not in vis:
                    vis.add(v); q.append(v)
        return vis

    base_sc = abc_score(base_path)
    cur_ins = dict(a_ins)
    cur_body = dict(a_body)
    locked_a = set()
    splices = 0
    est_saved = 0

    for d_idx, dp in enumerate(donor_paths):
        if not os.path.exists(dp) or dp == base_path:
            continue
        _, b_pis, b_pos, b_ord, b_ins, b_body, b_sim, b_arr, b_fo = simulate_circuit(dp, pi_vecs)
        if b_pos != pos:
            continue
        # Index donor nodes by sim vector
        b_by_sim = collections.defaultdict(list)
        for v in b_ord:
            if not is_buf_or_const(v, b_ins, b_body):
                b_by_sim[b_sim[v]].append(v)

        # Scan nodes of A from largest MFFC down (or top-down)
        cands = []
        for u in a_ord:
            if u in locked_a or is_buf_or_const(u, a_ins, a_body):
                continue
            sv = a_sim[u]
            if not is_informative(sv) or sv not in b_by_sim:
                continue
            mffc = compute_mffc(u, a_ins, a_body, a_fo, po_set)
            if len(mffc) < 2 or any(x in locked_a for x in mffc):
                continue
            cands.append((-len(mffc), u, mffc))
        cands.sort()

        for _, u_a, mffc in cands:
            if any(x in locked_a for x in mffc):
                continue
            tfo_a = get_tfo(u_a)
            best_sub = None
            best_gain = 0

            for u_b in b_by_sim[a_sim[u_a]]:
                # Walk backward in B from u_b, stopping whenever a wire's sim vector exists
                # in A OUTSIDE (mffc U tfo_a) with arr_A < arr_A[u_a] (in depth mode)!
                new_nodes = []
                wire_map = {}  # b_wire -> existing a_wire
                visited_b = set()
                ok_walk = True

                def walk_b(w):
                    nonlocal ok_walk
                    if not ok_walk: return 0
                    if w in wire_map: return a_arr[wire_map[w]]
                    if w in visited_b: return -1
                    # Can we reuse an existing wire in A? (Never reuse for the root u_b itself!)
                    if w != u_b:
                        cand_a = sim_to_a.get(b_sim[w])
                        if cand_a is not None and cand_a not in mffc and cand_a not in tfo_a:
                            if mode != "depth" or a_arr[cand_a] < a_arr[u_a]:
                                wire_map[w] = cand_a
                                return a_arr[cand_a]
                    if w not in b_ins or len(b_ins[w]) == 0:
                        if w in pi_vecs:
                            wire_map[w] = w
                            return 0
                        ok_walk = False; return 0
                    if is_buf_or_const(w, b_ins, b_body) and len(b_ins[w]) == 1:
                        return walk_b(b_ins[w][0])
                    if len(new_nodes) >= len(mffc):  # Already not saving LUTs!
                        ok_walk = False; return 0
                    visited_b.add(w)
                    ma = 0
                    for ch in b_ins[w]:
                        ca = walk_b(ch)
                        if not ok_walk: return 0
                        if ca > ma: ma = ca
                    new_nodes.append(w)
                    return ma + 1

                new_arr = walk_b(u_b)
                if not ok_walk or len(new_nodes) >= len(mffc):
                    continue
                if mode == "depth" and new_arr > a_arr[u_a]:
                    continue
                gain = len(mffc) - len(new_nodes)
                if gain > best_gain:
                    best_gain = gain
                    best_sub = (u_b, list(new_nodes), dict(wire_map))

            if best_sub is not None:
                u_b, new_nodes, wire_map = best_sub
                pfx = f"isp{d_idx}_{splices}"
                rename = {w: (u_a if w == u_b else f"{pfx}_{w}") for w in new_nodes}
                # Test commit in a copy and verify EXACTLY via Stock ABC cec -n before accepting!
                test_ins = dict(cur_ins)
                test_body = dict(cur_body)
                for w in new_nodes:
                    nw = rename[w]
                    nins = []
                    for ch in b_ins[w]:
                        while ch in b_ins and is_buf_or_const(ch, b_ins, b_body) and len(b_ins[ch]) == 1 and ch not in wire_map:
                            ch = b_ins[ch][0]
                        if ch in wire_map: nins.append(wire_map[ch])
                        else: nins.append(rename[ch])
                    test_ins[nw] = nins
                    test_body[nw] = list(b_body[w])
                tmp_cand = out_blif + ".tmp.blif"
                tmp_pat = out_blif + ".tmp.pat.blif"
                if write_blif(tmp_cand, model, pis, pos, test_ins, test_body):
                    subprocess.run(["python3", PATCH, base_path, tmp_cand, tmp_pat], capture_output=True)
                    vr = subprocess.run([ABC, "-q", f"cec -n {base_path} {tmp_pat}"], capture_output=True, text=True, timeout=30)
                    if "Networks are equivalent" in vr.stdout and "NOT EQUIVALENT" not in vr.stdout.upper():
                        cur_ins, cur_body = test_ins, test_body
                        locked_a.update(mffc)
                        locked_a.update(wire_map.values())
                        splices += 1
                        est_saved += best_gain
                        print(f"    [VERIFIED SPLICE #{splices}] {name}: u={u_a} mffc={len(mffc)}->{len(new_nodes)} (saved=-{best_gain}) | CEC=PASS", flush=True)

    if splices == 0:
        print(f"  [INT-SPLICE {mode}] {name}: 0 strictly cheaper internal cuts found across {len(donor_paths)} donors", flush=True)
        return

    if not write_blif(out_blif, model, pis, pos, cur_ins, cur_body):
        print(f"  [INT-SPLICE {mode}] {name}: CYCLE detected, skipped", flush=True)
        return
    sc = abc_score(out_blif)
    pat = out_blif + ".pat.blif"
    subprocess.run(["python3", PATCH, base_path, out_blif, pat], capture_output=True)
    v = subprocess.run([ABC, "-q", f"cec -n {base_path} {pat}"], capture_output=True, text=True)
    ok = ("Networks are equivalent" in v.stdout) and ("NOT EQUIVALENT" not in v.stdout.upper())
    print(f"  >>> [INT-SPLICE {mode}] {name}: {base_sc[0]}/{base_sc[2]}L({base_sc[1]}e) -> {sc[0]}/{sc[2]}L({sc[1]}e) (dLUT={sc[0]-base_sc[0]:+d}, dLev={sc[2]-base_sc[2]:+d}) | splices={splices} (est=-{est_saved}) | CEC={'PASS' if ok else 'FAIL'}", flush=True)


if __name__ == "__main__":
    out_dir = "tranche2_eval/t2_int_splice"
    os.makedirs(out_dir, exist_ok=True)
    M1 = "/Users/agent/atg_lab/poly_lut_lab/milestone_v1/netlists/certified_records"
    groups = [
        ("log2_depth", "depth", "tranche2_eval/t2_cascade/log2_depth/log2_depth_CERTIFIED.blif", [
            "tranche2_eval/t2_cascade/log2_depth/basinA/z2.blif",
            "tranche2_eval/t2_gnn6_play/log2_depth_fin.blif",
            "tranche1_eval/t3_m11/log2_depth.blif",
            f"{M1}/log2_depth_10636lut_16lev.blif",
        ]),
        ("square_depth", "depth", "tranche2_eval/t2_cascade/square_depth/square_depth_CERTIFIED.blif", [
            "tranche2_eval/t2_cascade/square_depth/basinA/z2.blif",
            "tranche2_eval/t2_gnn6_play/square_depth_fin.blif",
            "test_v5/v5_square_depth_fin.blif",
        ]),
        ("mult_depth", "depth", "tranche1_eval/t3_m11/mult_depth.blif", [
            "tranche2_eval/t2_cascade/mult_depth/basinA/z2.blif",
            "tranche2_eval/t2_cascade/mult_depth/basinB/z2.blif",
            "tranche2_eval/t2_gnn6_play/mult_depth_fin.blif",
        ]),
        ("square_size", "size", "tranche2_eval/t2_gnn6_play/square_size_fin.blif", [
            "tranche2_eval/t2_cascade/square_size/square_size_CERTIFIED.blif",
            "tranche2_eval/t2_cascade/square_size/basinA/z2.blif",
            "tranche1_eval/t3_m11/square_size.blif",
        ]),
        ("mult_size", "size", "tranche2_eval/t2_cascade/mult_size/mult_size_CERTIFIED.blif", [
            "tranche2_eval/t2_gnn6_play/mult_size_fin.blif",
            "tranche2_eval/t2_cascade/mult_size/basinB/z2.blif",
            "tranche1_eval/t3_m11/mult_size.blif",
        ]),
    ]
    for name, mode, base_p, donors in groups:
        internal_splice(name, base_p, donors, mode, os.path.join(out_dir, f"{name}_ispliced.blif"))
    print("\n=== T2.2b Internal Equivalent-Cut Splicing COMPLETE ===", flush=True)
