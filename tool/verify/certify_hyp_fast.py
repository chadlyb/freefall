#!/usr/bin/env python3
"""
Fast LUT-Reducing Connected-Component GIA &cec Certifier (for giant hyp_depth / sqrt_depth).
1. Builds connected components of (changed_or_new + deleted) gates.
2. Filters to ONLY connected components that STRICTLY REDUCE LUT count (dLUT < 0)!
   (Skips hundreds of neutral dLUT=0 rewrites -> 10x faster certification!)
3. Pre-builds ref.aig ONCE per commit, runs Stock ABC GIA &cec with adaptive batch halving.
"""
import shutil
import sys, os, re, time, subprocess
from collections import defaultdict, deque

ABC = os.environ.get("ABC_BIN") or shutil.which("yosys-abc") or shutil.which("abc") or "/Users/agent/oss-cad-suite/bin/yosys-abc"
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

def parse_blif(path):
    lines = open(path).read().replace("\\\n", " ").splitlines()
    pis, pos, gates = [], [], {}
    cur = None
    for l in lines:
        s = l.strip()
        if not s or s.startswith("#"): continue
        if s.startswith(".inputs "): pis.extend(s.split()[1:])
        elif s.startswith(".outputs "): pos.extend(s.split()[1:])
        elif s.startswith(".names "):
            t = s.split()[1:]
            cur = t[-1]
            gates[cur] = (t[:-1], [])
        elif s.startswith("."): cur = None
        elif cur is not None: gates[cur][1].append(s)
    return pis, pos, gates

def write_blif(path, pis, pos, gates):
    # Prune dead gates unreachable from pos
    po_set = set(pos)
    live = set()
    st = [p for p in pos if p in gates]
    while st:
        u = st.pop()
        if u in live: continue
        live.add(u)
        for x in gates[u][0]:
            if x in gates and x not in live:
                st.append(x)
    with open(path, "w") as f:
        f.write(".model cert\n.inputs " + " ".join(pis) + "\n.outputs " + " ".join(pos) + "\n")
        for g, (ins, rows) in gates.items():
            if g not in live: continue
            f.write(".names " + " ".join(ins + [g]) + "\n")
            for r in rows: f.write(r + "\n")
        f.write(".end\n")
    return len(live)

def abc_stats(path):
    r = subprocess.run([ABC, "-q", f"read_blif {path}; &get -m; &ps"], capture_output=True, text=True)
    txt = ANSI_RE.sub("", r.stdout + r.stderr)
    m = MAP_RE.search(txt)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None

def build_aig(blif_p, aig_p):
    subprocess.run([ABC, "-q", f"read_blif {blif_p}; &get; &put; write_aiger {aig_p}"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def run_gia_cec(aig1, aig2, tmo):
    t0 = time.time()
    try:
        r = subprocess.run([ABC, "-q", f"&r {aig1}; &cec {aig2}"], capture_output=True, text=True, timeout=tmo)
        txt = r.stdout + r.stderr
        dt = time.time() - t0
        if "Networks are equivalent" in txt:
            return "PASS", dt
        return "FAIL", dt
    except subprocess.TimeoutExpired:
        return "TIMEOUT", time.time() - t0

def gate_tt(ins, rows):
    k = len(ins)
    if k == 0:
        return 1 if any(r.strip().startswith("1") for r in rows) else 0
    tt = 0
    inv = False
    n = 1 << k
    for r in rows:
        parts = r.split()
        if len(parts) < 2: continue
        pat, val = parts[0], parts[1]
        if val == "0": inv = True
        for m in range(n):
            ok = True
            for j in range(k):
                ch = pat[j]
                if ch == "1" and not ((m >> j) & 1): ok = False; break
                if ch == "0" and ((m >> j) & 1): ok = False; break
            if ok: tt |= (1 << m)
    if inv:
        tt = (~tt) & ((1 << n) - 1)
    return tt

def gates_equal(g1, g2):
    if g1 == g2: return True
    if g1[0] != g2[0]: return False
    return gate_tt(g1[0], g1[1]) == gate_tt(g2[0], g2[1])

def main():
    ref_p, cand_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
    bsz = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    tmo = int(sys.argv[5]) if len(sys.argv) > 5 else 90

    pis, pos, r_g = parse_blif(ref_p)
    _, _, c_g = parse_blif(cand_p)
    pi_set = set(pis)

    # Identify ONLY functionally changed or newly created gates (comparing exact 64-bit truth tables, not SOP text!)
    changed = {g for g in c_g if g not in r_g or not gates_equal(c_g[g], r_g[g])}
    deleted = {g for g in r_g if g not in c_g}
    print(f"[FAST-CC] ref={len(r_g)} cand={len(c_g)} changed={len(changed)} deleted={len(deleted)}", flush=True)

    # Build dependency graph among changed/deleted gates:
    # A changed gate g depends on any gate x in c_g[g][0] that is in changed,
    # and replaces any deleted gate x in r_g[g][0] (if g in r_g).
    adj = defaultdict(set)
    active = changed | deleted
    for g in changed:
        for x in c_g[g][0]:
            if x in active:
                adj[g].add(x); adj[x].add(g)
        if g in r_g:
            for x in r_g[g][0]:
                if x in active:
                    adj[g].add(x); adj[x].add(g)
    for g in deleted:
        for x in r_g[g][0]:
            if x in active:
                adj[g].add(x); adj[x].add(g)

    # Extract connected components
    vis = set()
    win_ccs = []
    for u in active:
        if u in vis: continue
        comp = []
        q = deque([u]); vis.add(u)
        while q:
            x = q.popleft(); comp.append(x)
            for y in adj[x]:
                if y not in vis: vis.add(y); q.append(y)
        # Keep ONLY CCs that contain at least one deleted gate (i.e. strictly reduce LUTs!)
        c_ch = [x for x in comp if x in changed]
        c_del = [x for x in comp if x in deleted]
        if c_del and c_ch:
            # Verify closedness: every input of every gate in c_ch must exist in r_g or c_ch or pi_set
            c_ch_set = set(c_ch)
            closed = all(all(inp in r_g or inp in c_ch_set or inp in pi_set for inp in c_g[g][0]) for g in c_ch)
            if closed:
                win_ccs.append((len(c_del), c_ch))

    # Sort SMALLEST c_ch first (clean 1-gate t0 collapses fly through GIA &cec in ~16s for 10 at a time!)
    order = sys.argv[6] if len(sys.argv) > 6 else "c4first"
    if order == "single":
        win_ccs.sort(key=lambda x: (len(x[1]), -x[0]))
    elif order == "c4first":
        def c4key(x):
            n_del, c_ch = x
            nc = len(c_ch)
            if nc == 4 and n_del == 4: prio = 0
            elif nc == 4 and n_del > 4: prio = 1
            elif nc == 3 and n_del >= 3: prio = 2
            elif nc in (5, 6): prio = 3
            elif nc == 2: prio = 4
            elif nc == 1: prio = 6
            else: prio = 5
            return (prio, nc, n_del)
        win_ccs.sort(key=c4key)
    else:
        win_ccs.sort(key=lambda x: (1 if len(x[1]) == 1 else 0, len(x[1]), -x[0]))
    tot_del = sum(x[0] for x in win_ccs)
    n_single = sum(1 for _, ch in win_ccs if len(ch) == 1)
    print(f"[FAST-CC] Found {len(win_ccs)} LUT-reducing CCs ({n_single} 1-gate) covering -{tot_del} deleted LUTs!", flush=True)

    cur_g = dict(r_g)
    pid = os.getpid()
    cur_blif = f"/tmp/fast_cc_{pid}_cur.blif"
    cand_blif = f"/tmp/fast_cc_{pid}_cand.blif"
    cur_aig = f"/tmp/fast_cc_{pid}_cur.aig"
    cand_aig = f"/tmp/fast_cc_{pid}_cand.aig"

    write_blif(cur_blif, pis, pos, cur_g)
    build_aig(cur_blif, cur_aig)
    st_ref = abc_stats(ref_p)
    print(f"[FAST-CC] REF: {st_ref[0]} LUT / {st_ref[2]}L ({st_ref[1]}e)", flush=True)

    # AIMD (TCP-style) dynamic batching: ramp batch size up on fast PASS, halve on TIMEOUT!
    rem = list(win_ccs)
    cur_bsz = bsz
    max_bsz = max(bsz * 4, 256)
    certified_ccs = 0
    step = 0
    while rem:
        take = min(cur_bsz, len(rem))
        batch = rem[:take]
        step += 1
        trial = dict(cur_g)
        n_del = sum(x[0] for x in batch)
        for _, c_ch in batch:
            for g in c_ch:
                trial[g] = c_g[g]
        live_cnt = write_blif(cand_blif, pis, pos, trial)
        build_aig(cand_blif, cand_aig)
        eff_tmo = tmo
        status, dt = run_gia_cec(cur_aig, cand_aig, eff_tmo)
        if status == "PASS":
            cur_g = trial
            os.replace(cand_aig, cur_aig)
            certified_ccs += len(batch)
            rem = rem[take:]
            write_blif(out_p, pis, pos, cur_g)
            print(f"  [step {step:02d}] PASS & COMMIT ({dt:.1f}s, ccs={len(batch)}, dLUT=-{n_del}) | live={live_cnt} | rem={len(rem)}", flush=True)
            if dt < tmo * 0.45 and cur_bsz < max_bsz:
                cur_bsz = min(max_bsz, cur_bsz * 2)
        elif status in ("TIMEOUT", "FAIL") and len(batch) > 1:
            cur_bsz = max(1, len(batch) // 2)
            print(f"  [step {step:02d}] {status} ({dt:.1f}s, ccs={len(batch)}) -> backoff bsz={cur_bsz}", flush=True)
        else:
            print(f"  [step {step:02d}] {status} ({dt:.1f}s, ccs={len(batch)}) -> skip", flush=True)
            rem = rem[1:]
            cur_bsz = 1

    write_blif(out_p, pis, pos, cur_g)
    st_out = abc_stats(out_p)
    print(f"\n=== FAST-CC DONE: {certified_ccs}/{len(win_ccs)} LUT-reducing CCs formally certified! ===", flush=True)
    print(f"  REF: {st_ref[0]} LUT / {st_ref[2]}L ({st_ref[1]}e)")
    print(f"  OUT: {st_out[0]} LUT / {st_out[2]}L ({st_out[1]}e) | dLUT={st_out[0]-st_ref[0]:+d} dLev={st_out[2]-st_ref[2]:+d}")

if __name__ == "__main__":
    main()
