#!/usr/bin/env python3
"""Connected-Component Batch GIA &cec Certifier:
Groups coupled changed gates (e.g. Move 11 (u, z) / (u, z1, z2) pairs) into intact
connected components before batching for Stock ABC GIA `&cec` — zero split pairs!"""
import collections, os, re, subprocess, sys, time

ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"
PATCH = "/Users/agent/atg_lab/poly_lut_lab/milestone_v1/scripts/patch_preserve_blif.py"

def parse_blif(path):
    model, pis, pos, order, ins, body = "top", [], [], [], {}, {}
    cur, in_exdc = None, False
    with open(path) as f: raw = f.readlines()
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
            if s.startswith(".model"): t = s.split(); model = t[1] if len(t)>1 else "top"; cur = None
            elif s.startswith(".inputs"): pis.extend(s.split()[1:]); cur = None
            elif s.startswith(".outputs"): pos.extend(s.split()[1:]); cur = None
            elif s.startswith(".names"):
                t = s.split()[1:]; out = t[-1]
                if out not in ins: order.append(out)
                ins[out] = t[:-1]; body[out] = []; cur = out
            elif s.startswith(".end"): break
            else: cur = None
        elif not in_exdc and cur is not None:
            body[cur].append(s)
    return model, pis, pos, order, ins, body

def write_gc_blif(path, model, pis, pos, ins, body):
    live = set(); q = list(pos)
    while q:
        u = q.pop()
        if u in live: continue
        live.add(u)
        if u in ins:
            for w in ins[u]:
                if w not in live: q.append(w)
    indeg = {u: 0 for u in live if u in ins}
    adj = collections.defaultdict(list)
    for u in indeg:
        for w in ins[u]:
            if w in indeg: indeg[u] += 1; adj[w].append(u)
    topo = []; dq = collections.deque([u for u, d in indeg.items() if d == 0])
    while dq:
        u = dq.popleft(); topo.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0: dq.append(v)
    if len(topo) != len(indeg): return -1
    with open(path, "w") as f:
        f.write(f".model {model}\n.inputs " + " ".join(pis) + "\n.outputs " + " ".join(pos) + "\n")
        for u in topo:
            f.write(".names " + " ".join(ins[u]) + " " + u + "\n")
            for b in body[u]: f.write(b + "\n")
        f.write(".end\n")
    return len(topo)

def main():
    ref_p, cand_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
    bsz = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    tmo = int(sys.argv[5]) if len(sys.argv) > 5 else 60

    model, pis, pos, r_ord, r_ins, r_body = parse_blif(ref_p)
    _, _, _, c_ord, c_ins, c_body = parse_blif(cand_p)

    # Identify all nodes whose definition changed or is new in cand
    changed = set()
    for u in c_ord:
        if u not in r_ins or r_ins[u] != c_ins[u] or r_body[u] != c_body[u]:
            changed.add(u)
    print(f"[CC-GIA] ref={len(r_ord)} cand={len(c_ord)} changed_or_new={len(changed)}", flush=True)

    # Build undirected adjacency among changed nodes (using BOTH ref and cand edges!)
    adj = collections.defaultdict(set)
    for u in changed:
        for w in c_ins.get(u, []):
            if w in changed: adj[u].add(w); adj[w].add(u)
        for w in r_ins.get(u, []):
            if w in changed: adj[u].add(w); adj[w].add(u)

    vis = set(); comps = []
    for u in changed:
        if u in vis: continue
        comp = []; dq = collections.deque([u]); vis.add(u)
        while dq:
            x = dq.popleft(); comp.append(x)
            for y in adj[x]:
                if y not in vis: vis.add(y); dq.append(y)
        comps.append(comp)
    comps.sort(key=len)
    print(f"[CC-GIA] {len(comps)} connected components (max_cc={max((len(c) for c in comps), default=0)})", flush=True)

    # Pack whole connected components into batches of ~bsz
    batches, cur_b = [], []
    for c in comps:
        if cur_b and len(cur_b) + len(c) > bsz:
            batches.append(cur_b); cur_b = []
        cur_b.extend(c)
    if cur_b: batches.append(cur_b)

    cur_ins, cur_body = dict(r_ins), dict(r_body)
    cur_blif = out_p + ".cur.blif"
    cand_blif = out_p + ".try.blif"
    pat_blif = out_p + ".pat.blif"
    aig_a, aig_b = out_p + ".a.aig", out_p + ".b.aig"
    write_gc_blif(cur_blif, model, pis, pos, cur_ins, cur_body)
    subprocess.run([ABC, "-q", f"read_blif {cur_blif}; &get; &write {aig_a}"], capture_output=True)

    passed = 0
    for bi, batch in enumerate(batches):
        t0 = time.time()
        test_ins, test_body = dict(cur_ins), dict(cur_body)
        for u in batch:
            test_ins[u] = list(c_ins[u]); test_body[u] = list(c_body[u])
        n_live = write_gc_blif(cand_blif, model, pis, pos, test_ins, test_body)
        if n_live < 0:
            print(f"  [cc-batch {bi+1:02d}/{len(batches)}] CYCLE -> skip", flush=True)
            continue
        subprocess.run(["python3", PATCH, cur_blif, cand_blif, pat_blif], capture_output=True)
        subprocess.run([ABC, "-q", f"read_blif {pat_blif}; &get; &write {aig_b}"], capture_output=True)
        try:
            r = subprocess.run([ABC, "-q", f"&cec {aig_a} {aig_b}"], capture_output=True, text=True, timeout=tmo)
            ok = ("Networks are equivalent" in r.stdout) and ("NOT EQUIVALENT" not in r.stdout.upper())
        except subprocess.TimeoutExpired:
            print(f"  [cc-batch {bi+1:02d}/{len(batches)}] TIMEOUT ({tmo}s, sz={len(batch)}) -> skip", flush=True)
            continue
        dt = time.time() - t0
        if ok:
            cur_ins, cur_body = test_ins, test_body
            os.replace(cand_blif, cur_blif)
            os.replace(aig_b, aig_a)
            passed += 1
            print(f"  [cc-batch {bi+1:02d}/{len(batches)}] PASS & COMMIT ({dt:.1f}s, sz={len(batch)}) | {n_live} live", flush=True)
        else:
            print(f"  [cc-batch {bi+1:02d}/{len(batches)}] REJECT ({dt:.1f}s, sz={len(batch)})", flush=True)

    os.replace(cur_blif, out_p)
    for f in [cand_blif, pat_blif, aig_a, aig_b]:
        if os.path.exists(f): os.remove(f)
    print(f"=== CC-GIA DONE: {passed}/{len(batches)} batches formally certified! ===", flush=True)
    for tag, p in [("REF", ref_p), ("OUT", out_p)]:
        r = subprocess.run([ABC, "-q", f"read_blif {p}; &get -m; &ps"], capture_output=True, text=True)
        for ln in r.stdout.splitlines():
            if "Mapping (K=6)" in ln:
                clean = re.sub(r"\x1b\[[0-9;]*m", "", ln).strip(); print(f"  {tag}: {clean}", flush=True)

if __name__ == "__main__":
    main()
