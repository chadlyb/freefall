#!/usr/bin/env python3
"""
p2_ib4_commit.py — Certifying Multi-Output Exact Boolean Information-Bottleneck Resynthesizer!
Features:
  - Persistent incremental Bitwuzla process per worker (`push`/`pop` + `(echo "SYNC")` barriers -> ~0.3ms/query!)
  - Multi-output convex window carving (K_in in 10..20, M in 1..6, |D| in 6..24)
  - Cross-cone Joint-ODC bottleneck discovery:
      * Disjoint b in {1, 2, 3} (chi <= 8, with exact unused-code SDC when chi < 2^b!)
      * Priority non-disjoint |S|=1 (1 encoder LUT when chi in {3, 4} and per-slice chi <= 2!)
  - Strict arrival-time guard (`dLev = +0`) in depth mode!
  - Commits disjoint winning rewrites round-by-round into a real LUT-6 BLIF, runs verbatim-cover
    patching (`patch_preserve_blif.py`), and formally certifies with Stock Berkeley ABC `cec -n`!
"""
import collections, ctypes, math, os, random, subprocess, sys, time

LAB = "/Users/agent/atg_lab/poly_lut_lab"
MILE = f"{LAB}/milestone_v1/netlists/certified_records"
OUT = f"{LAB}/round10_infobottleneck/out"
TRACKC_SO = f"{LAB}/trackC/libtrackC16.dylib"
BITWUZLA = "/Users/agent/oss-cad-suite/bin/bitwuzla"
ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"
PATCHER = f"{LAB}/round4_cert/patch_preserve_blif.py"
sys.path.insert(0, f"{LAB}/src")
sys.path.insert(0, f"{LAB}/prod_contest")
from lab_core import Net

MASK64 = 0xFFFFFFFFFFFFFFFF
BASE6 = [
    0xAAAAAAAAAAAAAAAA, 0xCCCCCCCCCCCCCCCC, 0xF0F0F0F0F0F0F0F0,
    0xFF00FF00FF00FF00, 0xFFFF0000FFFF0000, 0xFFFFFFFF00000000,
]

libC = ctypes.CDLL(TRACKC_SO)
libC.trackC_set_nondisjoint.argtypes = [ctypes.c_int]
libC.trackC_set_nondisjoint(1)
libC.atg_resynth_multi_output_box.argtypes = [
    ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
]
libC.atg_resynth_multi_output_box.restype = ctypes.c_int

class PersistentBitwuzla:
    def __init__(self):
        self.proc = subprocess.Popen(
            [BITWUZLA],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1
        )
        self.proc.stdin.write("(set-logic QF_BV)\n(set-option :produce-models true)\n")
        self.proc.stdin.flush()

    def query(self, smt_body, want_model_vars=None):
        """Run smt_body inside (push 1)...(pop 1) with deterministic ENDVAL/SYNC barriers."""
        buf = ["(push 1)", smt_body, "(check-sat)", '(echo "RESDONE")']
        self.proc.stdin.write("\n".join(buf) + "\n")
        self.proc.stdin.flush()
        res = "unknown"
        while True:
            ln = self.proc.stdout.readline()
            if not ln:
                return "err", {}
            s = ln.strip().strip('"')
            if s == "RESDONE":
                break
            if s in ("sat", "unsat", "unknown"):
                res = s
        vals = {}
        if res == "sat" and want_model_vars:
            self.proc.stdin.write("(get-value (" + " ".join(want_model_vars) + "))\n(echo \"ENDVAL\")\n")
            self.proc.stdin.flush()
            lines = []
            while True:
                ln = self.proc.stdout.readline()
                if not ln:
                    break
                s = ln.strip().strip('"')
                if s == "ENDVAL":
                    break
                lines.append(s)
            txt = " ".join(lines)
            for v in want_model_vars:
                vals[v] = (f"({v} true)" in txt)
        self.proc.stdin.write('(pop 1)\n(echo "SYNC")\n')
        self.proc.stdin.flush()
        while True:
            ln = self.proc.stdout.readline()
            if not ln or ln.strip().strip('"') == "SYNC":
                break
        return res, vals

    def close(self):
        try:
            self.proc.stdin.write("(exit)\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=2)
        except Exception:
            try: self.proc.kill()
            except Exception: pass

def eval_lut64(k, ws, tt):
    res = 0
    for m in range(1 << k):
        if not ((tt >> m) & 1): continue
        p = MASK64
        for j in range(k):
            p &= ws[j] if ((m >> j) & 1) else (~ws[j] & MASK64)
        res |= p
    return res

def smt_lut_expr(k, tt, fnames):
    ones = [m for m in range(1 << k) if (tt >> m) & 1]
    if not ones: return "false"
    if len(ones) == (1 << k): return "true"
    use_off = len(ones) > (1 << (k - 1))
    ms = [m for m in range(1 << k) if not ((tt >> m) & 1)] if use_off else ones
    terms = []
    for m in ms:
        lits = [fnames[j] if ((m >> j) & 1) else f"(not {fnames[j]})" for j in range(k)]
        terms.append(lits[0] if len(lits) == 1 else "(and " + " ".join(lits) + ")")
    expr = terms[0] if len(terms) == 1 else "(or " + " ".join(terms) + ")"
    return f"(not {expr})" if use_off else expr

def eval_window_fiber(net, D_topo, C_list, E_list, e_bits):
    val = {}
    for j, w in enumerate(C_list): val[w] = BASE6[j]
    for j, e in enumerate(E_list): val[e] = MASK64 if ((e_bits >> j) & 1) else 0
    n_pi = net.n_pi
    for u in D_topo:
        ni = u - n_pi
        val[u] = eval_lut64(net.fanin_cnt[ni], [val[f] for f in net.fanins_py[ni]], int(net.lut_tt[ni]))
    return val

def find_bottleneck_partition(net, D_topo, E_out, C_list, E_list, max_chi, rng):
    parts = [MASK64]
    n_E = len(E_list)
    n_fib = min(192, 1 << n_E) if n_E <= 8 else 192
    for fi in range(n_fib):
        eb = fi if (n_E <= 7) else rng.getrandbits(n_E)
        val = eval_window_fiber(net, D_topo, C_list, E_list, eb)
        for y in E_out:
            wy = val[y]
            new_p = []
            for p in parts:
                p1 = p & wy; p0 = p & (~wy & MASK64)
                if p1: new_p.append(p1)
                if p0: new_p.append(p0)
            parts = new_p
            if len(parts) > max_chi: return None
    return parts

def check_nd1(parts):
    """Check if there is a shared pin s in 0..5 such that BOTH s=0 and s=1 slices have <= 2 classes!"""
    if len(parts) not in (3, 4):
        return None
    for s in range(6):
        m1 = BASE6[s]
        m0 = ~m1 & MASK64
        c0 = [p & m0 for p in parts if (p & m0)]
        c1 = [p & m1 for p in parts if (p & m1)]
        if len(c0) <= 2 and len(c1) <= 2:
            # Build single 6-LUT encoder tt: bit=1 for c0[1] (if any) | c1[1] (if any)
            enc_tt = 0
            if len(c0) == 2: enc_tt |= c0[1]
            if len(c1) == 2: enc_tt |= c1[1]
            # 4 slots indexed by (s_val << 1) | e_val:
            #   (0,0)->c0[0], (0,1)->c0[1], (1,0)->c1[0], (1,1)->c1[1]
            slot_masks = [
                c0[0] if len(c0) >= 1 else 0,
                c0[1] if len(c0) >= 2 else 0,
                c1[0] if len(c1) >= 1 else 0,
                c1[1] if len(c1) >= 2 else 0,
            ]
            return s, enc_tt, slot_masks
    return None

def cegar_prove(bz, net, D_topo, E_out, C_list, E_list, parts, max_chi):
    """Persistent Bitwuzla Micro-CEGAR proof! Returns (parts, enc_tts, b, nd1_info) or None."""
    n_pi = net.n_pi
    d_set = set(D_topo)
    c_idx = {w: j for j, w in enumerate(C_list)}
    e_idx = {w: j for j, w in enumerate(E_list)}
    m = len(C_list)
    ca_names = [f"ca_{j}" for j in range(m)]
    cb_names = [f"cb_{j}" for j in range(m)]
    e_vars = [f"e_{j}" for j in range(len(E_list))]

    # Pre-build static two-copy D body (reused across CEGAR iterations!)
    static_lines = []
    for ev in e_vars: static_lines.append(f"(declare-const {ev} Bool)")
    for j in range(m):
        static_lines.append(f"(declare-const ca_{j} Bool)")
        static_lines.append(f"(declare-const cb_{j} Bool)")
    for pref, cpref in [("a", "ca"), ("b", "cb")]:
        for u in D_topo:
            ni = u - n_pi
            fnames = [f"{cpref}_{c_idx[f]}" if f in c_idx else (f"{pref}_{f}" if f in d_set else f"e_{e_idx[f]}") for f in net.fanins_py[ni]]
            static_lines.append(f"(define-fun {pref}_{u} () Bool {smt_lut_expr(net.fanin_cnt[ni], int(net.lut_tt[ni]), fnames)})")
    diffs = [f"(xor a_{y} b_{y})" for y in E_out]
    static_lines.append("(assert " + (diffs[0] if len(diffs) == 1 else "(or " + " ".join(diffs) + ")") + ")")
    static_str = "\n".join(static_lines)

    for _ in range(max_chi + 1):
        chi = len(parts)
        if chi > max_chi: return None
        b = max(1, math.ceil(math.log2(chi)))
        enc_tt = [0] * b
        for cid, pm in enumerate(parts):
            for bit in range(b):
                if (cid >> bit) & 1: enc_tt[bit] |= pm
        eq_lines = [static_str]
        for bit in range(b):
            eq_lines.append(f"(assert (= {smt_lut_expr(m, enc_tt[bit], ca_names)} {smt_lut_expr(m, enc_tt[bit], cb_names)}))")
        res, vals = bz.query("\n".join(eq_lines), want_model_vars=e_vars)
        if res == "unsat":
            nd1 = check_nd1(parts)
            return parts, enc_tt, b, nd1
        if res != "sat":
            return None
        e_bits = sum((1 << j) for j, ev in enumerate(e_vars) if vals.get(ev, False))
        val = eval_window_fiber(net, D_topo, C_list, E_list, e_bits)
        for y in E_out:
            wy = val[y]
            new_p = []
            for pm in parts:
                p1 = pm & wy; p0 = pm & (~wy & MASK64)
                if p1: new_p.append(p1)
                if p0: new_p.append(p0)
            parts = new_p
            if len(parts) > max_chi: return None
    return None

def synth_residual(net, D_topo, E_out, C_list, E_list, slot_masks, enc_in_arrs, enc_cost, is_depth):
    """
    Synthesize residual G(Z[0..nZ-1], E[0..nE-1]) -> E_out!
    slot_masks has length 2^nZ; slot_masks[z] == 0 -> exact unused-code SDC!
    Returns (n_gates, gate_k, gate_ins, gate_tt, y_sig, y_inv) or None.
    """
    nZ = len(enc_in_arrs)
    nE = len(E_list)
    K_res = nZ + nE
    M = len(E_out)
    if K_res > 15 or K_res < 2 or M > 6 or M < 1:
        return None
    in_arr_list = list(enc_in_arrs) + [net.arr[e] for e in E_list]
    out_req_list = [net.req[y] for y in E_out] if is_depth else [999] * M
    if is_depth and max(enc_in_arrs) > min(out_req_list):
        return None
    budget = len(D_topo) - enc_cost - 1
    if budget < 0:
        return None

    n_words = max(1, (1 << K_res) >> 6)
    target_on = (ctypes.c_uint64 * (M * n_words))()
    target_off = (ctypes.c_uint64 * (M * n_words))()
    n_pi = net.n_pi
    n_eblocks = max(1, (1 << nE) >> 6)
    ebits_in_blk = min(64, 1 << nE)

    for z_id, mask in enumerate(slot_masks):
        if mask == 0:
            continue  # Exact unused-code SDC (on=0, off=0)!
        a_rep = (mask & -mask).bit_length() - 1
        c_vals = [MASK64 if ((a_rep >> j) & 1) else 0 for j in range(len(C_list))]
        for blk in range(n_eblocks):
            val = {}
            for j, w in enumerate(C_list): val[w] = c_vals[j]
            for j, e in enumerate(E_list):
                val[e] = BASE6[j] if j < 6 else (MASK64 if ((blk >> (j - 6)) & 1) else 0)
            for u in D_topo:
                ni = u - n_pi
                val[u] = eval_lut64(net.fanin_cnt[ni], [val[f] for f in net.fanins_py[ni]], int(net.lut_tt[ni]))
            for m_i, y in enumerate(E_out):
                wy = val[y]; base_off = m_i * n_words
                for loc in range(ebits_in_blk):
                    idx = z_id | (((blk << 6) | loc) << nZ)
                    if (wy >> loc) & 1: target_on[base_off + (idx >> 6)] |= (1 << (idx & 63))
                    else: target_off[base_off + (idx >> 6)] |= (1 << (idx & 63))

    in_arr = (ctypes.c_int * K_res)(*in_arr_list)
    out_req = (ctypes.c_int * M)(*out_req_list)
    out_allow_inv = (ctypes.c_uint8 * M)(*([0] * M))
    out_n_gates = ctypes.c_int(0)
    out_gate_k = (ctypes.c_int * 64)()
    out_gate_ins = (ctypes.c_int * (64 * 6))()
    out_gate_tt = (ctypes.c_uint64 * 64)()
    out_y_sig = (ctypes.c_int * M)()
    out_y_inv = (ctypes.c_int * M)()
    ok = libC.atg_resynth_multi_output_box(
        K_res, in_arr, M, target_on, target_off, out_req, out_allow_inv,
        0 if is_depth else 1, budget,
        ctypes.byref(out_n_gates), out_gate_k, out_gate_ins, out_gate_tt,
        out_y_sig, out_y_inv
    )
    if ok:
        ng = out_n_gates.value
        if enc_cost + ng < len(D_topo):
            gates = []
            for gi in range(ng):
                gk = out_gate_k[gi]
                gins = [out_gate_ins[gi * 6 + j] for j in range(gk)]
                gates.append((gk, gins, int(out_gate_tt[gi])))
            ysigs = [(out_y_sig[i], out_y_inv[i]) for i in range(M)]
            return ng, gates, ysigs
    return None

def write_blif_with_rewrites(net, rewrites, out_path):
    """
    Apply a list of vertex-disjoint, live-acyclic rewrites to `net` and write a clean BLIF!
    Each rewrite: (D_set, E_out, C_list, E_list, enc_specs, res_gates, ysigs, res_in_wires)
      where enc_specs = [(tt64), ...] on C_list, and res_in_wires has placeholders for encoders (-1, -2, ...)
    """
    n_pi = net.n_pi
    deleted = set()
    new_defs = {}  # wire_name -> (in_names, tt64)
    # Map old node IDs to wire names
    id_to_name = list(net.names)
    # Check if any replaced E_out is a PO! Keep exact PO name!
    alias_map = {}  # old_y_id -> new_name (if replaced by existing wire/inv)
    extra_gates = []  # (name, in_names, tt64) in topological order

    seq = [0]
    used_names = set(net.names)
    def fresh(prefix="ib4_"):
        while True:
            seq[0] += 1
            nm = f"{prefix}{seq[0]}"
            if nm not in used_names:
                used_names.add(nm)
                return nm

    # Group rewrites by their earliest replaced node to emit cleanly, then topo-sort ALL gates!
    # Actually: build complete gate dictionary {wire_name: (in_names, tt64)}, then topological sort!
    for ni in range(net.n_nodes):
        u = n_pi + ni
        ins = [net.names[f] for f in net.fanins_py[ni]]
        new_defs[net.names[u]] = (ins, int(net.lut_tt[ni]))

    for rw in rewrites:
        D_set, E_out, C_list, E_list, enc_tts, nd1_pin, res_gates, ysigs = rw
        # Remove all nodes in D_set from new_defs
        for u in D_set:
            new_defs.pop(net.names[u], None)
        # Create encoder LUTs on C_list
        c_names = [net.names[w] for w in C_list]
        enc_names = []
        for ett in enc_tts:
            enm = fresh("ib4_enc_")
            new_defs[enm] = (c_names, ett)
            enc_names.append(enm)
        # Residual input names matching slot ordering!
        if nd1_pin is not None:
            # slot_id = (s_val << 1) | e_val -> bit 0 is enc_names[0], bit 1 is C_list[nd1_pin]!
            res_in_names = [enc_names[0], net.names[C_list[nd1_pin]]] + [net.names[e] for e in E_list]
        else:
            res_in_names = enc_names + [net.names[e] for e in E_list]

        K_res = len(res_in_names)
        # Residual internal gates
        g_names = []
        # Map final gate directly to E_out name if it drives ONLY 1 E_out without inversion!
        y_direct_gate = {}
        for m_i, (sig, inv) in enumerate(ysigs):
            if sig >= K_res and inv == 0:
                gi = sig - K_res
                if gi not in y_direct_gate:
                    y_direct_gate[gi] = net.names[E_out[m_i]]
        for gi in range(len(res_gates)):
            g_names.append(y_direct_gate.get(gi, fresh("ib4_g_")))
        for gi, (gk, gins, gtt) in enumerate(res_gates):
            in_nms = [res_in_names[idx] if idx < K_res else g_names[idx - K_res] for idx in gins]
            new_defs[g_names[gi]] = (in_nms, gtt)
        # Wire each E_out
        for m_i, y in enumerate(E_out):
            ynm = net.names[y]
            sig, inv = ysigs[m_i]
            if sig < 0:
                # Constant 0 or 1
                val = 1 if inv else 0
                new_defs[ynm] = ([], val)
            elif sig < K_res:
                src = res_in_names[sig]
                if src != ynm:
                    new_defs[ynm] = ([src], 1 if inv else 2)  # 0->1,1->0 = 1 (inv); 0->0,1->1 = 2 (buf)
            else:
                gi = sig - K_res
                src = g_names[gi]
                if src == ynm and inv == 0:
                    pass  # already defined directly!
                else:
                    new_defs[ynm] = ([src], 1 if inv else 2)

    # Dead-code prune from POs + topological sort!
    po_names = [net.names[p] for p in net.po_ids]
    pi_set = set(net.inputs)
    live = set()
    order = []
    temp = set()
    def dfs(nm):
        if nm in live or nm in pi_set: return True
        if nm in temp: return False  # cycle!
        if nm not in new_defs: return True
        temp.add(nm)
        ins, _ = new_defs[nm]
        for f in ins:
            if not dfs(f): return False
        temp.remove(nm)
        live.add(nm)
        order.append(nm)
        return True

    for po in po_names:
        if not dfs(po):
            return False

    with open(out_path, "w") as f:
        f.write(f".model {net.model}\n")
        f.write(".inputs " + " ".join(net.inputs) + "\n")
        f.write(".outputs " + " ".join(net.outputs) + "\n")
        for nm in order:
            ins, tt = new_defs[nm]
            k = len(ins)
            f.write(".names " + " ".join(ins + [nm]) + "\n")
            if k == 0:
                if tt & 1: f.write("1\n")
            else:
                for m in range(1 << k):
                    if (tt >> m) & 1:
                        pat = "".join("1" if ((m >> j) & 1) else "0" for j in range(k))
                        f.write(f"{pat} 1\n")
        f.write(".end\n")
    return True

def optimize_target(name, path, is_depth, time_budget=90.0, max_seeds=4000):
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    cur_path = path
    base_net = Net(path)
    orig_lut, orig_lev = base_net.lut_count, base_net.max_level
    tot_applied = 0
    bz = PersistentBitwuzla()

    for rnd in range(3):
        if time.time() - t0 > time_budget:
            break
        net = Net(cur_path)
        n_pi, n_nodes = net.n_pi, net.n_nodes

        def is_convex(D_set):
            X = {f for u in D_set for f in net.fanins_py[u - n_pi] if f not in D_set}
            min_l = min(net.arr[u] for u in D_set)
            vis = set()
            for x in X:
                if net.arr[x] <= min_l: continue
                stk = [x]
                while stk:
                    cur = stk.pop()
                    if cur in D_set: return False, None
                    if cur in vis or cur < n_pi or net.arr[cur] <= min_l: continue
                    vis.add(cur)
                    for f in net.fanins_py[cur - n_pi]:
                        if net.arr[f] >= min_l: stk.append(f)
            return True, X

        rng = random.Random(20261224 + rnd * 997)
        luts = [n_pi + ni for ni in range(n_nodes) if net.fanin_cnt[ni] >= 2]
        rng.shuffle(luts)

        locked = set()
        rewrites = []
        seen_D = set()
        n_win = 0; n_bz = 0

        for seed in luts[:max_seeds]:
            if time.time() - t0 > time_budget: break
            if seed in locked: continue
            D = {seed}
            for _ in range(28):
                if len(D) >= 22: break
                cands = set()
                for u in D:
                    for f in net.fanins_py[u - n_pi]:
                        if f >= n_pi and f not in D and f not in locked and net.fanin_cnt[f - n_pi] >= 2: cands.add(f)
                    for fo in net.fanouts[u]:
                        if fo not in D and fo not in locked and net.fanin_cnt[fo - n_pi] >= 2: cands.add(fo)
                if not cands: break
                cur_X = {f for u in D for f in net.fanins_py[u - n_pi] if f not in D}
                scored = []
                for c in list(cands)[:35]:
                    ins_c = net.fanins_py[c - n_pi]
                    new_in = sum(1 for f in ins_c if f not in D and f not in cur_X)
                    sh = sum(1 for f in ins_c if f in D or f in cur_X) + sum(1 for fo in net.fanouts[c] if fo in D)
                    scored.append((3 * sh - 4 * new_in, c))
                scored.sort(reverse=True)
                added = False
                for _, c in scored[:6]:
                    ok_c, X_try = is_convex(D | {c})
                    if ok_c: D = D | {c}; added = True; break
                if not added: break

                if 11 <= len(X_try) <= 20 and len(D) >= 6:
                    key = frozenset(D)
                    if key in seen_D: continue
                    seen_D.add(key)
                    if D & locked: continue
                    E_out = [u for u in sorted(D) if (u in net.po_set) or any(fo not in D for fo in net.fanouts[u])]
                    if not (1 <= len(E_out) <= 6): continue
                    D_topo = sorted(D); X_list = sorted(X_try)
                    n_win += 1

                    single_fi = {frozenset(net.fanins_py[u - n_pi]) for u in D_topo}
                    d_with_x = [(u, [f for f in net.fanins_py[u - n_pi] if f in X_try]) for u in D_topo]
                    d_with_x = [(u, xs) for u, xs in d_with_x if len(xs) >= 2]
                    co_sets = []
                    for i in range(min(len(d_with_x), 8)):
                        for j in range(i + 1, min(len(d_with_x), 8)):
                            uni = sorted(set(d_with_x[i][1]) | set(d_with_x[j][1]))
                            if len(uni) >= 6:
                                sub = tuple(sorted(uni[:6]))
                                if frozenset(sub) not in single_fi: co_sets.append(sub)
                    by_arr = tuple(sorted(sorted(X_list, key=lambda x: net.arr[x])[:6]))
                    if frozenset(by_arr) not in single_fi: co_sets.append(by_arr)

                    won = False
                    tried = set()
                    for C_tup in co_sets[:8]:
                        if C_tup in tried: continue
                        tried.add(C_tup)
                        C_list = list(C_tup)
                        E_list = [x for x in X_list if x not in C_tup]
                        max_b = min(3, 15 - len(E_list))
                        if max_b < 1: continue
                        max_chi = 1 << max_b
                        parts = find_bottleneck_partition(net, D_topo, E_out, C_list, E_list, max_chi, rng)
                        if parts is None: continue
                        res_p = cegar_prove(bz, net, D_topo, E_out, C_list, E_list, parts, max_chi)
                        if res_p is None: continue
                        n_bz += 1
                        p_prov, enc_tts, b, nd1 = res_p
                        enc_arr = 1 + max(net.arr[w] for w in C_list)

                        # Priority 1: Non-disjoint |S|=1 (1 encoder LUT instead of 2!)
                        if nd1 is not None and (2 + len(E_list) <= 15):
                            s_pin, nd_tt, slot_masks = nd1
                            rw = synth_residual(net, D_topo, E_out, C_list, E_list, slot_masks, [enc_arr, net.arr[C_list[s_pin]]], 1, is_depth)
                            if rw is not None:
                                ng, rgates, ysigs = rw
                                rewrites.append((set(D), E_out, C_list, E_list, [nd_tt], s_pin, rgates, ysigs))
                                locked.update(D); locked.update(X_try)
                                won = True; break

                        # Priority 2: Disjoint b in {1, 2, 3} with exact unused-code SDC!
                        slot_masks = list(p_prov) + [0] * ((1 << b) - len(p_prov))
                        rw = synth_residual(net, D_topo, E_out, C_list, E_list, slot_masks, [enc_arr] * b, b, is_depth)
                        if rw is not None:
                            ng, rgates, ysigs = rw
                            rewrites.append((set(D), E_out, C_list, E_list, enc_tts, None, rgates, ysigs))
                            locked.update(D); locked.update(X_try)
                            won = True; break
                    if won:
                        break

        if not rewrites:
            break
        # Commit round!
        raw_out = f"{OUT}/{name}_ib4_r{rnd}.blif"
        pat_out = f"{OUT}/{name}_ib4_r{rnd}_pat.blif"
        # Apply one-by-one if batch ever creates a cross-box cycle!
        ok_w = write_blif_with_rewrites(net, rewrites, raw_out)
        if not ok_w:
            # Fallback: commit valid subset greedily
            good = []
            for rw in rewrites:
                if write_blif_with_rewrites(net, good + [rw], raw_out):
                    good.append(rw)
            rewrites = good
            if not rewrites: break
            write_blif_with_rewrites(net, rewrites, raw_out)
        subprocess.run(["python3", PATCHER, cur_path, raw_out, pat_out], stdout=subprocess.DEVNULL, check=True)
        cur_path = pat_out
        tot_applied += len(rewrites)
        n_after = Net(cur_path)
        print(f"  [{name} r{rnd}] applied={len(rewrites)} (win={n_win}, bz={n_bz}) -> {n_after.lut_count}/{n_after.max_level}L ({time.time()-t0:.1f}s)", flush=True)

    bz.close()
    dt = time.time() - t0
    if tot_applied > 0:
        final_pat = f"{OUT}/{name}_ib4_final_pat.blif"
        subprocess.run(["python3", PATCHER, path, cur_path, final_pat], stdout=subprocess.DEVNULL, check=True)
        # Official Stock ABC &ps + cec -n!
        p_ps = subprocess.run([ABC, "-c", f"read_blif {final_pat}; &get -m; &ps"], text=True, capture_output=True)
        ps_ln = [ln.strip() for ln in (p_ps.stdout + p_ps.stderr).splitlines() if "lut =" in ln]
        p_cec = subprocess.run([ABC, "-q", f"cec -n {path} {final_pat}"], text=True, capture_output=True)
        cec_ln = (p_cec.stdout + p_cec.stderr).strip().splitlines()[-1] if (p_cec.stdout + p_cec.stderr).strip() else "ERR"
        print(f">>> [{name:15s}] {orig_lut}/{orig_lev}L -> {ps_ln[-1] if ps_ln else '?'} | applied={tot_applied} | {dt:.1f}s | CEC: {cec_ln}", flush=True)
    else:
        print(f">>> [{name:15s}] {orig_lut}/{orig_lev}L -> NO WIN | {dt:.1f}s", flush=True)

if __name__ == "__main__":
    target_name = sys.argv[1]
    specs = {
        "square_depth":    (f"{MILE}/square_depth_2920lut_8lev.blif",        True,  90.0),
        "mult_depth":      (f"{MILE}/multiplier_depth_4667lut_9lev.blif",    True,  90.0),
        "div_depth":       (f"{MILE}/div_depth_15410lut_45lev.blif",         True, 100.0),
        "log2_depth":      (f"{MILE}/log2_depth_10656lut_16lev.blif",        True,  90.0),
        "sixteen_size":    (f"{MILE}/sixteen_size_10408lut_106lev.blif",     False, 90.0),
        "twenty_size":     (f"{MILE}/twenty_size_10081lut_106lev.blif",      False, 90.0),
        "twentythree_sz":  (f"{MILE}/twentythree_size_10093lut_102lev.blif", False, 90.0),
        "EPFL_mem_ctrl":   (f"{LAB}/round9_nlb_c11/out/EPFL_mem_ctrl_v2_k25_sync_nlbc11_pat.blif", False, 90.0),
    }
    p, is_d, tb = specs[target_name]
    optimize_target(target_name, p, is_d, time_budget=tb, max_seeds=5000)
