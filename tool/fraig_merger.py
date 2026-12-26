#!/usr/bin/env python3
"""
fraig_merger.py — Freefall v6.1 Semantic Choice-Graph Merger (&fraig + CP-SAT Exact Cover)
==========================================================================================
Incorporates the multi-variant `&fraig` + CP-SAT exact-cover netlist merging insight
introduced by Alexandra Perebikovsky & Michiel Kosters (Kvanta, EPFL 2027 PR #155),
integrated natively with Freefall's diverse LUT-6 variant generators (Drain, Anchored
E-Graph, GNN-10.2 + Policy-4H + Move 8 Fission, Move 32 v3 --rotate, Move 33 --neutral).

Pipeline:
  1. Parses M functionally equivalent LUT-6 BLIF variants over their shared PI/PO interface.
  2. Runs 4,096-pattern bit-parallel random simulation to group polarity-canonical candidate
     equivalence classes (<1s).
  3. Deduplicates structurally identical nodes bottom-up (0 SAT calls for identical cones).
  4. Formally proves remaining semantic equivalence pairs in chunked batches (default 8,000
     pairs/batch) via Stock Berkeley ABC `strash; &get; &fraig -C <lim>; &put; write_blif`
     — any unproved pair is split conservatively (zero unsound merges).
  5. Solves exact minimum-LUT acyclic depth-bounded choice-graph extraction via OR-Tools
     CP-SAT (with zero-cost polarity absorption inside LUT-6 truth tables and Variant 0
     warm-start hint).
  6. Reconstructs the merged BLIF, polishes with Freefall exact Harvesters, and verifies
     full-netlist equivalence via Stock Berkeley ABC `cec -n`.
"""
import os, sys, re, time, shutil, random, argparse, subprocess
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor

try:
    from ortools.sat.python import cp_model
except ImportError:
    cp_model = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR   = os.path.join(REPO_ROOT, "bin")
WT_DIR    = os.path.join(REPO_ROOT, "weights")
ABC       = os.environ.get("ABC_BIN") or shutil.which("yosys-abc") or shutil.which("abc") or "/Users/agent/oss-cad-suite/bin/yosys-abc"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

BASE6 = [
    0xAAAAAAAAAAAAAAAA, 0xCCCCCCCCCCCCCCCC, 0xF0F0F0F0F0F0F0F0,
    0xFF00FF00FF00FF00, 0xFFFF0000FFFF0000, 0xFFFFFFFF00000000,
]

def abc_stats(path):
    if not os.path.exists(path):
        return None
    r = subprocess.run([ABC, "-q", f"read_blif {path}; &get -m; &ps"], capture_output=True, text=True, timeout=120)
    m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None

def cec_pass(ref_p, cand_p, tmo=240):
    try:
        r = subprocess.run([ABC, "-q", f"cec -n {ref_p} {cand_p}"], capture_output=True, text=True, timeout=tmo)
        return "Networks are equivalent" in (r.stdout + r.stderr)
    except Exception:
        return False

def parse_blif_luts(path):
    """Parse BLIF into (pis, pos, gates_dict) where gates_dict[out] = (fanins_tuple, tt_int)."""
    pis, pos = [], []
    gates = {}
    mode = None
    cur_out = None
    cur_ins = None
    onset = 0
    is_off = False

    def flush():
        nonlocal cur_out, cur_ins, onset, is_off
        if cur_out is None:
            return
        k = len(cur_ins)
        fm = (1 << (1 << k)) - 1
        tt = ((~onset) & fm) if is_off else (onset & fm)
        gates[cur_out] = (tuple(cur_ins), tt)
        cur_out = None; cur_ins = None; onset = 0; is_off = False

    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("."):
                flush()
                if s.startswith(".inputs"):
                    mode = "in"; toks = s.split()[1:]
                elif s.startswith(".outputs"):
                    mode = "out"; toks = s.split()[1:]
                elif s.startswith(".names"):
                    mode = None
                    toks = s.split()[1:]
                    if toks:
                        cur_out = toks[-1]
                        cur_ins = toks[:-1]
                        onset = 0; is_off = False
                    continue
                else:
                    mode = None
                    continue
                cont = (toks and toks[-1] == "\\")
                if cont: toks = toks[:-1]
                (pis if mode == "in" else pos).extend(toks)
                if not cont: mode = None
            elif mode is not None:
                toks = s.split()
                cont = (toks and toks[-1] == "\\")
                if cont: toks = toks[:-1]
                (pis if mode == "in" else pos).extend(toks)
                if not cont: mode = None
            elif cur_out is not None:
                parts = s.split()
                k = len(cur_ins)
                if k == 0:
                    if parts and parts[0] == "1":
                        onset = 1
                elif len(parts) >= 2:
                    if parts[1] == "0":
                        is_off = True
                    fm = (1 << (1 << k)) - 1
                    m = fm
                    for j, ch in enumerate(parts[0]):
                        if ch == "1": m &= BASE6[j]
                        elif ch == "0": m &= (~BASE6[j]) & fm
                    onset |= m
    flush()
    return pis, pos, gates

def topo_order(pis, gates):
    indeg = {g: 0 for g in gates}
    fo = defaultdict(list)
    for g, (ins, _) in gates.items():
        for u in ins:
            if u in gates:
                indeg[g] += 1
                fo[u].append(g)
    q = deque([g for g, d in indeg.items() if d == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in fo[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    return order

def eval_lut_words(tt, k, fi_words, nwords):
    ALL = (1 << (64 * nwords)) - 1
    if k == 0:
        return ALL if (tt & 1) else 0
    if k == 1:
        if tt == 0: return 0
        if tt == 3: return ALL
        if tt == 2: return fi_words[0]
        return ALL ^ fi_words[0]
    res = 0
    for m in range(1 << k):
        if (tt >> m) & 1:
            term = ALL
            for j in range(k):
                if (m >> j) & 1:
                    term &= fi_words[j]
                else:
                    term &= (ALL ^ fi_words[j])
            res |= term
    return res

def flip_tt_input(tt, k, j):
    ntt = 0
    for m in range(1 << k):
        if (tt >> m) & 1:
            ntt |= (1 << (m ^ (1 << j)))
    return ntt

def canonicalize_impl(fi_classes, fi_pols, out_pol, tt):
    k = len(fi_classes)
    fm = (1 << (1 << k)) - 1
    if out_pol:
        tt = (~tt) & fm
    for j, p in enumerate(fi_pols):
        if p:
            tt = flip_tt_input(tt, k, j)
    order = sorted(range(k), key=lambda j: fi_classes[j])
    new_fi = tuple(fi_classes[j] for j in order)
    ntt = 0
    for nm in range(1 << k):
        om = 0
        for nj in range(k):
            if (nm >> nj) & 1:
                om |= (1 << order[nj])
        if (tt >> om) & 1:
            ntt |= (1 << nm)
    return new_fi, ntt

def write_names_block(f, ins, out_name, tt):
    k = len(ins)
    if k == 0:
        f.write(f".names {out_name}\n")
        if tt & 1:
            f.write("1\n")
        return
    f.write(f".names {' '.join(ins)} {out_name}\n")
    fm = (1 << (1 << k)) - 1
    tt &= fm
    if tt == 0:
        return
    if tt == fm:
        f.write("-" * k + " 1\n")
        return
    ones = bin(tt).count("1")
    total = 1 << k
    if ones <= total - ones:
        for m in range(total):
            if (tt >> m) & 1:
                bits = "".join("1" if ((m >> j) & 1) else "0" for j in range(k))
                f.write(f"{bits} 1\n")
    else:
        for m in range(total):
            if not ((tt >> m) & 1):
                bits = "".join("1" if ((m >> j) & 1) else "0" for j in range(k))
                f.write(f"{bits} 0\n")

def _prove_fraig_chunk(chunk_id, pis, variants, chunk_pairs, global_indices, work_dir, conflict_lim, chunk_tmo):
    miter_p  = os.path.join(work_dir, f"miter_c{chunk_id}.blif")
    proved_p = os.path.join(work_dir, f"proved_c{chunk_id}.blif")

    need_nodes = set()
    for (vm_a, na), (vm_b, nb), _ in chunk_pairs:
        if vm_a >= 0: need_nodes.add((vm_a, na))
        if vm_b >= 0: need_nodes.add((vm_b, nb))

    used_by_v = [set() for _ in range(len(variants))]
    for vm, nd in need_nodes:
        used_by_v[vm].add(nd)
    for vm, (v_pis, v_pos, gates, order) in enumerate(variants):
        if not used_by_v[vm]:
            continue
        q = deque(list(used_by_v[vm]))
        while q:
            u = q.popleft()
            if u in gates:
                for fi in gates[u][0]:
                    if fi in gates and fi not in used_by_v[vm]:
                        used_by_v[vm].add(fi)
                        q.append(fi)

    with open(miter_p, "w") as f:
        f.write(".model fraig_miter\n")
        f.write(".inputs " + " ".join(pis) + "\n")
        diff_names = [f"__d_{idx}" for idx in range(len(chunk_pairs))]
        f.write(".outputs " + " ".join(diff_names) + "\n")
        for vm, (v_pis, v_pos, gates, order) in enumerate(variants):
            if not used_by_v[vm]:
                continue
            pi_map = {v_pis[i]: pis[i] for i in range(len(pis))}
            for g in order:
                if g not in used_by_v[vm]:
                    continue
                ins, tt = gates[g]
                mapped_ins = [pi_map[u] if u in pi_map else f"v{vm}_{u}" for u in ins]
                write_names_block(f, mapped_ins, f"v{vm}_{g}", tt)
        for idx, ((vm_a, na), (vm_b, nb), flip) in enumerate(chunk_pairs):
            pi_map_b = {variants[vm_b][0][i]: pis[i] for i in range(len(pis))}
            wb = pi_map_b[nb] if nb in pi_map_b else f"v{vm_b}_{nb}"
            if vm_a == -1:
                write_names_block(f, [wb], diff_names[idx], 1 if flip else 2)
                continue
            pi_map_a = {variants[vm_a][0][i]: pis[i] for i in range(len(pis))}
            wa = pi_map_a[na] if na in pi_map_a else f"v{vm_a}_{na}"
            if wa == wb:
                f.write(f".names {diff_names[idx]}\n")
                if flip: f.write("1\n")
            else:
                write_names_block(f, [wa, wb], diff_names[idx], 9 if flip else 6)
        f.write(".end\n")

    cmd = f"read_blif {miter_p}; strash; &get; &fraig -C {conflict_lim}; &put; write_blif {proved_p}"
    proved = set()
    try:
        subprocess.run([ABC, "-q", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=chunk_tmo)
        if os.path.exists(proved_p):
            _, p_pos, pgates = parse_blif_luts(proved_p)
            if len(p_pos) == len(diff_names):
                for idx, pn in enumerate(p_pos):
                    if pn in pgates:
                        ins, tt = pgates[pn]
                        if len(ins) == 0 and tt == 0:
                            proved.add(global_indices[idx])
    except subprocess.TimeoutExpired:
        pass
    finally:
        for fp in (miter_p, proved_p):
            if os.path.exists(fp): os.remove(fp)
    return proved

def prove_equivalences_fraig(pis, variants, cand_pairs, work_dir, conflict_lim=500, batch_size=6000, workers=4, chunk_tmo=120):
    """Chunked parallel Stock ABC &fraig equivalence proving (scales to 10k-20k LUT circuits)."""
    if not cand_pairs:
        return set()
    t0 = time.time()
    n = len(cand_pairs)
    if n <= batch_size:
        proved = _prove_fraig_chunk(0, pis, variants, cand_pairs, list(range(n)), work_dir, conflict_lim, max(chunk_tmo, 180))
        print(f"  [FRAIG] Proved {len(proved)}/{n} candidate equivalences via Stock ABC &fraig -C {conflict_lim} [{time.time()-t0:.1f}s]", flush=True)
        return proved

    # Group pairs by variant_b so each chunk shares TFI cones cleanly (much smaller miters!)
    indexed = sorted(range(n), key=lambda i: (cand_pairs[i][1][0], cand_pairs[i][0][0]))
    chunks = []
    for off in range(0, n, batch_size):
        gidxs = indexed[off:off + batch_size]
        cpairs = [cand_pairs[i] for i in gidxs]
        chunks.append((len(chunks), cpairs, gidxs))

    proved = set()
    with ThreadPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
        futs = [ex.submit(_prove_fraig_chunk, cid, pis, variants, cp, gi, work_dir, conflict_lim, chunk_tmo)
                for cid, cp, gi in chunks]
        for fu in futs:
            proved |= fu.result()
    print(f"  [FRAIG] Proved {len(proved)}/{n} candidate equivalences ({len(chunks)} chunks, -C {conflict_lim}) [{time.time()-t0:.1f}s]", flush=True)
    return proved

def merge_variants(variant_paths, out_path, mode="size", max_lev=None, cpsat_time=90, workers=4,
                   conflict_lim=500, batch_size=6000, work_dir="/tmp/ff_merge"):
    if cp_model is None:
        raise RuntimeError("OR-Tools CP-SAT is required for fraig_merger.py (`pip install ortools`).")
    os.makedirs(work_dir, exist_ok=True)
    t_start = time.time()

    pis0, pos0, gates0 = parse_blif_luts(variant_paths[0])
    st0 = abc_stats(variant_paths[0])
    print(f"=== FREEFALL v6.1 SEMANTIC CHOICE-GRAPH MERGER ({len(variant_paths)} variants, mode={mode}) ===", flush=True)
    print(f"  Seed #0 ({os.path.basename(variant_paths[0])}): {st0[0]} LUT / {st0[2]}L ({st0[1]}e)", flush=True)

    variants = []
    for p in variant_paths:
        v_pis, v_pos, gates = parse_blif_luts(p)
        if len(v_pis) != len(pis0) or len(v_pos) != len(pos0):
            continue
        order = topo_order(v_pis, gates)
        variants.append((v_pis, v_pos, gates, order))

    n_pi = len(pis0)
    M = len(variants)
    if max_lev is None:
        max_lev = st0[2] if mode == "depth" else max(st0[2] + 20, 45)

    # Step 1: 4,096-pattern bit-parallel random simulation
    t_sim = time.time()
    NWORDS = 64
    NBITS = 64 * NWORDS
    ALL = (1 << NBITS) - 1
    rng = random.Random(20261225)
    pi_sigs = [rng.getrandbits(NBITS) for _ in range(n_pi)]

    def canon_sig(val):
        return ((ALL ^ val), 1) if (val & 1) else (val, 0)

    sig_groups = defaultdict(list)
    sig_groups[0].append((-1, "__CONST0__", 0))
    for i in range(n_pi):
        cs, pol = canon_sig(pi_sigs[i])
        sig_groups[cs].append((-2, f"__PI_{i}__", pol))

    node_sig_info = {}
    for vm, (v_pis, v_pos, gates, order) in enumerate(variants):
        vals = {}
        for i, pin in enumerate(v_pis):
            vals[pin] = pi_sigs[i]
            node_sig_info[(vm, pin)] = canon_sig(pi_sigs[i])
        for g in order:
            ins, tt = gates[g]
            if any(u not in vals for u in ins):
                vals = None
                break
            v = eval_lut_words(tt, len(ins), [vals[u] for u in ins], NWORDS)
            vals[g] = v
            cs, pol = canon_sig(v)
            node_sig_info[(vm, g)] = (cs, pol)
            if len(ins) >= 2:
                sig_groups[cs].append((vm, g, pol))
        if vals is None or len(order) != len(gates) or any((vm, po) not in node_sig_info for po in v_pos):
            node_sig_info[(vm, "__INVALID__")] = True

    valid_variants = [0]
    po_sigs0 = [node_sig_info[(0, po)] for po in variants[0][1]]
    for vm in range(1, M):
        if (vm, "__INVALID__") in node_sig_info:
            continue
        if [node_sig_info[(vm, po)] for po in variants[vm][1]] == po_sigs0:
            valid_variants.append(vm)
    valid_set = set(valid_variants)
    print(f"  [SIM] {len(valid_variants)}/{M} variants PO-consistent over {NBITS} patterns; {len(sig_groups)} unique functions [{time.time()-t_sim:.2f}s]", flush=True)

    # Step 2: Bottom-up structural hash dedup (0 SAT calls for structurally identical cones!)
    sh_table = {}
    sh_id_cnt = 1 + n_pi
    node_sh = {}
    for vm in valid_variants:
        v_pis, v_pos, gates, order = variants[vm]
        for i, pin in enumerate(v_pis):
            node_sh[(vm, pin)] = (1 + i, 0)
        for g in order:
            ins, tt = gates[g]
            k = len(ins)
            if k == 0:
                node_sh[(vm, g)] = (0, tt & 1)
            elif k == 1:
                fc, fp = node_sh[(vm, ins[0])]
                if tt == 0: node_sh[(vm, g)] = (0, 0)
                elif tt == 3: node_sh[(vm, g)] = (0, 1)
                elif tt == 2: node_sh[(vm, g)] = (fc, fp)
                else: node_sh[(vm, g)] = (fc, 1 - fp)
            else:
                fi_s = [node_sh[(vm, u)][0] for u in ins]
                fi_p = [node_sh[(vm, u)][1] for u in ins]
                new_fi, new_tt = canonicalize_impl(fi_s, fi_p, 0, tt)
                if new_tt & 1:
                    new_tt = (~new_tt) & ((1 << (1 << k)) - 1)
                    out_p = 1
                else:
                    out_p = 0
                key = (new_fi, new_tt)
                if key not in sh_table:
                    sh_table[key] = sh_id_cnt
                    sh_id_cnt += 1
                node_sh[(vm, g)] = (sh_table[key], out_p)

    # Queue ONE pair per distinct structural-hash sh_id per sig_group
    cand_pairs = []
    pair_meta = []
    group_rep = {}
    sh_to_nodes = defaultdict(list)

    for cs, members in sig_groups.items():
        mems = [m for m in members if m[0] < 0 or m[0] in valid_set]
        if not mems:
            continue
        mems.sort(key=lambda x: (x[0], x[1]))
        rep_vm, rep_nd, rep_pol = mems[0]
        rep_sh = (-1 if rep_vm == -1 else (1 + int(rep_nd[5:-2]) if rep_vm == -2 else node_sh[(rep_vm, rep_nd)][0]))
        group_rep[cs] = (rep_vm, rep_nd, rep_pol, rep_sh)
        seen_sh = {rep_sh}
        for vm, nd, pol in mems[1:]:
            if vm < 0:
                continue
            sid = node_sh[(vm, nd)][0]
            sh_to_nodes[(cs, sid)].append((vm, nd, pol))
            if sid in seen_sh:
                continue
            seen_sh.add(sid)
            if rep_vm == -2:
                pi_idx = int(rep_nd[5:-2])
                cand_pairs.append(((0, variants[0][0][pi_idx]), (vm, nd), int(pol != rep_pol)))
                pair_meta.append((cs, sid, vm, nd, pol))
            elif rep_vm == -1:
                cand_pairs.append(((-1, "__CONST0__"), (vm, nd), int(pol != 0)))
                pair_meta.append((cs, sid, vm, nd, pol))
            else:
                cand_pairs.append(((rep_vm, rep_nd), (vm, nd), int(pol != rep_pol)))
                pair_meta.append((cs, sid, vm, nd, pol))

    proved_idx = prove_equivalences_fraig(
        pis0, variants, cand_pairs, work_dir,
        conflict_lim=conflict_lim, batch_size=batch_size, workers=workers,
    )

    CONST_CLS = 0
    PI_CLS = {i: 1 + i for i in range(n_pi)}
    next_cls = 1 + n_pi

    node_cls = {}
    for vm in valid_variants:
        for i, pin in enumerate(variants[vm][0]):
            node_cls[(vm, pin)] = (PI_CLS[i], 0)

    rep_cls_id = {}
    for cs, (rep_vm, rep_nd, rep_pol, rep_sh) in group_rep.items():
        if rep_vm == -1:
            cid = CONST_CLS
            rep_cls_id[cs] = (CONST_CLS, 0)
        elif rep_vm == -2:
            pi_idx = int(rep_nd[5:-2])
            cid = PI_CLS[pi_idx]
            rep_cls_id[cs] = (cid, rep_pol)
        else:
            cid = next_cls; next_cls += 1
            rep_cls_id[cs] = (cid, rep_pol)
            node_cls[(rep_vm, rep_nd)] = (cid, 0)
        for vm, nd, pol in sh_to_nodes.get((cs, rep_sh), []):
            node_cls[(vm, nd)] = (cid, int(pol != rep_pol))

    for idx in proved_idx:
        cs, sid, vm0, nd0, pol0 = pair_meta[idx]
        cid, rep_pol = rep_cls_id[cs]
        for vm, nd, pol in sh_to_nodes.get((cs, sid), []):
            node_cls[(vm, nd)] = (cid, int(pol != rep_pol))

    sh_fallback_cls = {}
    for (cs, sid), nlist in sh_to_nodes.items():
        for vm, nd, pol in nlist:
            if (vm, nd) in node_cls:
                continue
            if sid not in sh_fallback_cls:
                sh_fallback_cls[sid] = (next_cls, pol)
                next_cls += 1
            cid, fpol = sh_fallback_cls[sid]
            node_cls[(vm, nd)] = (cid, int(pol != fpol))

    for vm in valid_variants:
        v_pis, v_pos, gates, order = variants[vm]
        for g in order:
            if (vm, g) in node_cls:
                continue
            ins, tt = gates[g]
            if len(ins) == 0:
                node_cls[(vm, g)] = (CONST_CLS, tt & 1)
            elif len(ins) == 1:
                fc, fp = node_cls[(vm, ins[0])]
                if tt == 0: node_cls[(vm, g)] = (CONST_CLS, 0)
                elif tt == 3: node_cls[(vm, g)] = (CONST_CLS, 1)
                elif tt == 2: node_cls[(vm, g)] = (fc, fp)
                else: node_cls[(vm, g)] = (fc, 1 - fp)
            else:
                cid = next_cls; next_cls += 1
                node_cls[(vm, g)] = (cid, 0)

    po_targets = [(pos0[j], *node_cls[(0, po0)]) for j, po0 in enumerate(variants[0][1])]

    impls = []
    impl_dedup = {}
    cls_impls = defaultdict(list)

    for vm in valid_variants:
        v_pis, v_pos, gates, order = variants[vm]
        for g in order:
            ins, tt = gates[g]
            if len(ins) < 2:
                continue
            cid, out_pol = node_cls[(vm, g)]
            if cid <= n_pi:
                continue
            fi_c = [node_cls[(vm, u)][0] for u in ins]
            fi_p = [node_cls[(vm, u)][1] for u in ins]
            if cid in fi_c or len(set(fi_c)) != len(fi_c):
                continue
            new_fi, new_tt = canonicalize_impl(fi_c, fi_p, out_pol, tt)
            key = (cid, new_fi, new_tt)
            if key not in impl_dedup:
                iid = len(impls)
                impl_dedup[key] = iid
                impls.append((cid, new_fi, new_tt, vm == 0))
                cls_impls[cid].append(iid)
            elif vm == 0:
                iid = impl_dedup[key]
                c_, f_, t_, _ = impls[iid]
                impls[iid] = (c_, f_, t_, True)

    reach = set(c for _, c, _ in po_targets)
    q = deque(list(reach))
    while q:
        c = q.popleft()
        for iid in cls_impls.get(c, []):
            for d in impls[iid][1]:
                if d not in reach:
                    reach.add(d)
                    q.append(d)

    active_cls = sorted([c for c in reach if c > n_pi])
    active_impls = [iid for c in active_cls for iid in cls_impls[c]]
    multi_choice = sum(1 for c in active_cls if len(cls_impls[c]) > 1)
    print(f"  [CHOICE-GRAPH] Active classes={len(active_cls)} ({multi_choice} with >=2 choices), unique LUT-6 impls={len(active_impls)}, max_lev={max_lev}", flush=True)

    model = cp_model.CpModel()
    u_var = {}
    lev_var = {}
    for c in reach:
        if c <= n_pi:
            u_var[c] = model.NewConstant(1)
            lev_var[c] = model.NewConstant(0)
        else:
            u_var[c] = model.NewBoolVar(f"u_{c}")
            lev_var[c] = model.NewIntVar(1, max_lev, f"l_{c}")

    x_var = {iid: model.NewBoolVar(f"x_{iid}") for iid in active_impls}

    for _, c, _ in po_targets:
        if c > n_pi:
            model.Add(u_var[c] == 1)

    for c in active_cls:
        c_iids = cls_impls[c]
        model.Add(sum(x_var[i] for i in c_iids) == u_var[c])
        for iid in c_iids:
            xi = x_var[iid]
            for d in impls[iid][1]:
                if d > n_pi:
                    model.Add(u_var[d] >= xi)
                    model.Add(lev_var[c] >= lev_var[d] + 1).OnlyEnforceIf(xi)

    # Warm-start hint from Seed #0
    v0_pis, v0_pos, gates0, order0 = variants[0]
    s0_q = deque(list(v0_pos))
    s0_vis = set(v0_pos)
    while s0_q:
        g = s0_q.popleft()
        if g in gates0:
            for fi in gates0[g][0]:
                if fi not in s0_vis:
                    s0_vis.add(fi)
                    s0_q.append(fi)
    seed0_used_cls = set()
    seed0_chosen_impls = set()
    for g in order0:
        if g not in s0_vis: continue
        ins, tt = gates0[g]
        if len(ins) < 2: continue
        cid, out_pol = node_cls[(0, g)]
        if cid <= n_pi: continue
        fi_c = [node_cls[(0, u)][0] for u in ins]
        fi_p = [node_cls[(0, u)][1] for u in ins]
        if cid in fi_c or len(set(fi_c)) != len(fi_c): continue
        key = (cid, *canonicalize_impl(fi_c, fi_p, out_pol, tt))
        if key in impl_dedup and cid not in seed0_used_cls:
            seed0_used_cls.add(cid)
            seed0_chosen_impls.add(impl_dedup[key])

    for c in active_cls:
        model.AddHint(u_var[c], 1 if c in seed0_used_cls else 0)
    for iid in active_impls:
        model.AddHint(x_var[iid], 1 if iid in seed0_chosen_impls else 0)

    model.Minimize(sum(x_var[iid] for iid in active_impls))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(cpsat_time)
    solver.parameters.num_search_workers = int(workers)
    t_cp = time.time()
    status = solver.Solve(model)
    st_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        print(f"  [CP-SAT] Status={st_name} [{time.time()-t_cp:.1f}s]", flush=True)
        return None
    obj = int(round(solver.ObjectiveValue()))
    lb  = int(round(solver.BestObjectiveBound()))
    print(f"  [CP-SAT] Status={st_name} | Obj={obj} LUTs (LB={lb}, Seed0={st0[0]}, dLUT={obj-st0[0]:+d}) [{time.time()-t_cp:.1f}s]", flush=True)

    chosen = {}
    for iid in active_impls:
        if solver.Value(x_var[iid]) == 1:
            cid, fi_c, adj_tt, _ = impls[iid]
            chosen[cid] = (fi_c, adj_tt, solver.Value(lev_var[cid]))

    cls_wire = {CONST_CLS: "__const0__"}
    for i in range(n_pi):
        cls_wire[PI_CLS[i]] = pis0[i]
    reserved = set(pis0) | set(pos0)
    for cid in chosen:
        w = f"m_{cid}"
        while w in reserved:
            w = "m_" + w
        cls_wire[cid] = w
        reserved.add(w)

    po_by_cls = defaultdict(list)
    for po_nm, cid, p_po in po_targets:
        po_by_cls[cid].append((po_nm, p_po))
    direct_po_cls = {}
    for cid, plist in po_by_cls.items():
        if cid in chosen:
            for po_nm, p_po in plist:
                if p_po == 0:
                    direct_po_cls[cid] = po_nm
                    cls_wire[cid] = po_nm
                    break

    raw_out = out_path + ".raw.blif"
    with open(raw_out, "w") as f:
        f.write(".model freefall_merged\n")
        f.write(".inputs " + " ".join(pis0) + "\n")
        f.write(".outputs " + " ".join(pos0) + "\n")
        if any(CONST_CLS in fi_c for fi_c, _, _ in chosen.values()):
            f.write(".names __const0__\n")
        for cid in sorted(chosen.keys(), key=lambda c: (chosen[c][2], c)):
            fi_c, adj_tt, _ = chosen[cid]
            write_names_block(f, [cls_wire[d] for d in fi_c], cls_wire[cid], adj_tt)
        for po_nm, cid, p_po in po_targets:
            if direct_po_cls.get(cid) == po_nm:
                continue
            if cid == CONST_CLS:
                f.write(f".names {po_nm}\n")
                if p_po == 1: f.write("1\n")
            else:
                f.write(f".names {cls_wire[cid]} {po_nm}\n")
                f.write("0 1\n" if p_po == 1 else "1 1\n")
        f.write(".end\n")

    st_raw = abc_stats(raw_out)
    ok_raw = cec_pass(variant_paths[0], raw_out)
    print(f"  [RAW-MERGED] {st_raw[0]} LUT / {st_raw[2]}L ({st_raw[1]}e) | Stock ABC cec -n: {'PASS' if ok_raw else 'FAIL'}", flush=True)
    if not ok_raw:
        return None

    pol_out = out_path + ".pol.blif"
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, "tool/freefall.py"),
                    "--in", raw_out, "--out", pol_out, "--mode", mode, "--profile", "drain"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    if os.path.exists(pol_out):
        st_pol = abc_stats(pol_out)
        if st_pol and (mode == "size" or st_pol[2] <= max_lev) and (st_pol[0] < st_raw[0] or (st_pol[0] == st_raw[0] and st_pol[2] < st_raw[2])):
            if cec_pass(variant_paths[0], pol_out):
                shutil.copy2(pol_out, out_path)
                st_fin = st_pol
            else:
                shutil.copy2(raw_out, out_path)
                st_fin = st_raw
        else:
            shutil.copy2(raw_out, out_path)
            st_fin = st_raw
    else:
        shutil.copy2(raw_out, out_path)
        st_fin = st_raw

    for fp in (raw_out, pol_out):
        if os.path.exists(fp): os.remove(fp)

    print(f"=== MERGE COMPLETE [{time.time()-t_start:.1f}s]: {st0[0]}/{st0[2]}L -> {st_fin[0]}/{st_fin[2]}L (dLUT={st_fin[0]-st0[0]:+d}, dLev={st_fin[2]-st0[2]:+d}) | cec -n PASS ===", flush=True)
    return st_fin

def generate_diverse_pool(seed_p, vdir, mode="size", n_variants=24, workers=4):
    """Generate structurally diverse equivalent LUT-6 variants using Freefall + Stock ABC."""
    os.makedirs(vdir, exist_ok=True)
    g10 = os.path.join(BIN_DIR, "freefall_gnn_v10")
    g7  = os.path.join(BIN_DIR, "freefall_gnn_v7")
    m10 = os.path.join(WT_DIR, "freefall_gnn_v10_iter6.bin")
    m7  = os.path.join(WT_DIR, "freefall_gnn_v7_iter5.bin")
    p4h = os.path.join(WT_DIR, "freefall_policy_v10_4h.bin")
    m32 = os.path.join(BIN_DIR, "move32_v3_core_brot_c11")
    m33 = os.path.join(BIN_DIR, "move33_fanout_peel_collapse_c11")

    def drain_one(inp, outp):
        subprocess.run([sys.executable, os.path.join(REPO_ROOT, "tool/freefall.py"),
                        "--in", inp, "--out", outp, "--mode", mode, "--profile", "drain"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)

    def gen_one(idx):
        outp = os.path.join(vdir, f"var_{idx:02d}.blif")
        t1   = os.path.join(vdir, f"t1_{idx:02d}.blif")
        t2   = os.path.join(vdir, f"t2_{idx:02d}.blif")
        dflag = ["--depth"] if mode == "depth" else []
        sd = 22000 + idx * 257
        try:
            arm = idx % 10
            if arm < 4 and os.path.exists(g10) and os.path.exists(m10):
                temp = [0.45, 0.65, 0.85, 1.00][arm]
                fis  = [6, 10, 14, 18][arm]
                pflag = ["--policy4", p4h] if os.path.exists(p4h) else []
                subprocess.run([g10, "--play", m10, seed_p, t1, "--rounds", "10",
                                "--sa-temp", f"{temp:.2f}", "--target-frac", "0.80",
                                "--fission", str(fis), "--seed", str(sd)] + pflag + dflag,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
                src = t1 if os.path.exists(t1) else seed_p
                subprocess.run([g10, "--play", m10, src, t2, "--rounds", "8",
                                "--sa-temp", f"{max(0.15, temp - 0.30):.2f}", "--target-frac", "0.65",
                                "--fission", str(max(4, fis // 2)), "--seed", str(sd + 17)] + pflag + dflag,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
                if os.path.exists(t2):
                    drain_one(t2, outp)
            elif arm < 6 and os.path.exists(m32) and os.path.exists(m33):
                subprocess.run([m32, "--in", seed_p, "--out", t1, "--mode", mode,
                                "--rotate", "--rounds", "8", "--seed", str(sd)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
                src = t1 if os.path.exists(t1) else seed_p
                subprocess.run([m33, "--in", src, "--out", t2, "--mode", mode,
                                "--neutral", "--rounds", "8", "--seed", str(sd + 9)],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=60)
                if os.path.exists(t2):
                    drain_one(t2, outp)
            elif arm == 6:
                wsize = 20 + ((idx // 10) % 3) * 6
                subprocess.run([sys.executable, os.path.join(REPO_ROOT, "tool/freefall.py"),
                                "--in", seed_p, "--out", outp, "--mode", mode, "--profile", "egraph",
                                "--win-size", str(wsize), "--n-windows", "90", "--workers", "1"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)
            elif arm < 9:
                aflg = " -a" if mode == "size" else ""
                scripts = [
                    f"read_blif {seed_p}; mfs2 -W 10 -M 10000 -e -a; lutpack; write_blif {t1}",
                    f"read_blif {seed_p}; &get -n; &syn2; &if -K 6{aflg}; &put; mfs2; write_blif {t1}",
                    f"read_blif {seed_p}; &get -n; &dch -f; &if -K 6{aflg}; &put; mfs2; write_blif {t1}",
                ]
                subprocess.run([ABC, "-q", scripts[(idx + arm) % len(scripts)]],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
                if os.path.exists(t1):
                    drain_one(t1, outp)
            elif os.path.exists(g7) and os.path.exists(m7):
                subprocess.run([g7, "--play", m7, seed_p, t1, "--rounds", "10",
                                "--sa-temp", "0.80", "--target-frac", "0.85", "--seed", str(sd)] + dflag,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=90)
                if os.path.exists(t1):
                    drain_one(t1, outp)
        except Exception:
            pass
        finally:
            for f in (t1, t2):
                if os.path.exists(f): os.remove(f)
        return outp if (os.path.exists(outp) and abc_stats(outp)) else None

    pool = [seed_p]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for vp in ex.map(gen_one, range(n_variants)):
            if vp:
                pool.append(vp)
    return pool

def main():
    ap = argparse.ArgumentParser(description="Freefall v6.1 Semantic Choice-Graph Merger (&fraig + CP-SAT)")
    ap.add_argument("--in", dest="inp", required=True, help="Seed #0 input BLIF")
    ap.add_argument("--out", required=True, help="Output merged BLIF")
    ap.add_argument("--mode", choices=["size", "depth"], default="size")
    ap.add_argument("--max-lev", type=int, default=None)
    ap.add_argument("--n-variants", type=int, default=24, help="Number of diverse Freefall+ABC variants to generate")
    ap.add_argument("--extra", nargs="*", default=[], help="Optional extra peer BLIF variants to include in pool")
    ap.add_argument("--time", type=int, default=90, help="CP-SAT time budget in seconds")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--conflict", type=int, default=500, help="Stock ABC &fraig conflict limit")
    ap.add_argument("--batch-size", type=int, default=6000, help="Candidate pairs per &fraig batch")
    args = ap.parse_args()

    wdir = f"/tmp/ff_merge_{os.getpid()}"
    try:
        pool = generate_diverse_pool(args.inp, os.path.join(wdir, "pool"), mode=args.mode,
                                     n_variants=args.n_variants, workers=args.workers)
        for ep in args.extra:
            if os.path.exists(ep) and ep not in pool:
                pool.append(ep)
        merge_variants(pool, args.out, mode=args.mode, max_lev=args.max_lev,
                       cpsat_time=args.time, workers=args.workers,
                       conflict_lim=args.conflict, batch_size=args.batch_size,
                       work_dir=os.path.join(wdir, "work"))
    finally:
        shutil.rmtree(wdir, ignore_errors=True)

if __name__ == "__main__":
    main()
