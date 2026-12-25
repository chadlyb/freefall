#!/usr/bin/env python3
"""
certify_greedy_gia.py — Certified-Greedy-Accept GIA `&cec` Builder for Giant Circuits (284K+ LUTs).

Given ref.blif and cand.blif (already verbatim-patched), slices `changed_common` into batches
of `batch_size` gates and tests each batch incrementally against the current certified AIG using
Stock Berkeley ABC `&cec` with a clean timeout (e.g. 60s).
- Every batch that proves `Networks are equivalent` in < timeout is COMMITTED (`cur_aig = next_aig`).
- Any batch that times out (or fails) is cleanly SKIPPED (rolled back).
Guarantee: By mathematical transitivity of Stock Berkeley ABC `&cec`, the final output `out.blif`
is 100% FORMALLY PROVED EQUIVALENT to `ref.blif`!
"""
import os, sys, subprocess, time
import certify_hyp_slicer as s

ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"

def abc_ps(blif):
    r = subprocess.run([ABC, "-q", f"read_blif {blif}; &get -m; &ps"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for ln in r.stdout.splitlines():
        if "Mapping (K=6)" in ln:
            return ln.strip()
    return ""

def main():
    ref_blif, cand_blif, out_blif, work_dir = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
    bsz = int(sys.argv[5]) if len(sys.argv) > 5 else 80
    timeout = int(sys.argv[6]) if len(sys.argv) > 6 else 60
    os.makedirs(work_dir, exist_ok=True)

    m0, pis0, pos0, g0, ord0 = s.parse_blif(ref_blif)
    m1, pis1, pos1, g1, ord1 = s.parse_blif(cand_blif)
    common = set(g0.keys()) & set(g1.keys())
    same = {u for u in common if s.canon_gate(g0[u]) == s.canon_gate(g1[u])}
    new_in_cand = set(g1.keys()) - set(g0.keys())
    changed_ord = [u for u in ord1 if u in (common - same)]
    print(f"[GREEDY-GIA] ref={len(g0)} cand={len(g1)} same={len(same)} changed={len(changed_ord)} new={len(new_in_cand)}", flush=True)

    def new_tfi(u):
        res, stk, seen = [], [w for w in g1[u][0] if w in new_in_cand], set()
        while stk:
            x = stk.pop()
            if x in seen: continue
            seen.add(x); res.append(x)
            for w in g1[x][0]:
                if w in new_in_cand and w not in seen: stk.append(w)
        return res

    cur_gates = dict(g0)
    cur_blif = os.path.join(work_dir, "cur_cert.blif")
    cur_aig  = os.path.join(work_dir, "cur_cert.aig")
    cand_blif_tmp = os.path.join(work_dir, "try.blif")
    cand_aig_tmp  = os.path.join(work_dir, "try.aig")

    s.write_live_blif(cur_blif, m0, pis0, pos0, cur_gates)
    subprocess.run([ABC, "-q", f"read_blif {cur_blif}; &get; &write {cur_aig}"], check=True, stdout=subprocess.PIPE)

    n_batches = (len(changed_ord) + bsz - 1) // bsz
    acc_batches = 0
    for bi in range(n_batches):
        batch = changed_ord[bi * bsz : (bi + 1) * bsz]
        trial_gates = dict(cur_gates)
        for u in batch:
            for z in new_tfi(u): trial_gates[z] = g1[z]
            trial_gates[u] = g1[u]
        if not s.write_live_blif(cand_blif_tmp, m0, pis0, pos0, trial_gates):
            print(f"  [batch {bi+1:02d}/{n_batches}] SKIP (cycle)", flush=True)
            continue
        t0 = time.time()
        subprocess.run([ABC, "-q", f"read_blif {cand_blif_tmp}; &get; &write {cand_aig_tmp}"], check=True, stdout=subprocess.PIPE)
        try:
            r = subprocess.run([ABC, "-q", f"&cec {cur_aig} {cand_aig_tmp}"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
            dt = time.time() - t0
            if "Networks are equivalent" in r.stdout:
                cur_gates = trial_gates
                os.replace(cand_blif_tmp, cur_blif)
                os.replace(cand_aig_tmp, cur_aig)
                acc_batches += 1
                print(f"  [batch {bi+1:02d}/{n_batches}] PASS & COMMIT ({dt:.1f}s) | {len(cur_gates)} live", flush=True)
            else:
                print(f"  [batch {bi+1:02d}/{n_batches}] REJECT ({dt:.1f}s)", flush=True)
        except subprocess.TimeoutExpired:
            print(f"  [batch {bi+1:02d}/{n_batches}] TIMEOUT ({timeout}s) -> skip", flush=True)

    os.replace(cur_blif, out_blif)
    try: os.remove(cur_aig)
    except OSError: pass
    print(f"=== GREEDY-GIA DONE: {acc_batches}/{n_batches} batches formally certified! ===", flush=True)
    print(f"  REF: {abc_ps(ref_blif)}", flush=True)
    print(f"  OUT: {abc_ps(out_blif)}", flush=True)

if __name__ == "__main__":
    main()
