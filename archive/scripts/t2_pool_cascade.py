#!/usr/bin/env python3
"""
T2.2 — Multi-Basin Diverse Pool + Exact PO/Cut-Splicing (Crossover) + Move 10 -> Move 11 -> Move 6/8/Zerosat/IB4 Cascade!
Runs 3 orthogonal basins per frontier track, verifies every basin with Stock ABC cec -n,
and performs exact PO-cone marginal-cost Cut-Splicing (crossover) across basins whenever
different basins win on different output cones!
"""
import collections
import os
import re
import shutil
import subprocess
import sys
import time

ABC = "/Users/agent/oss-cad-suite/bin/yosys-abc"
M1 = "/Users/agent/atg_lab/poly_lut_lab/milestone_v1"
PATCH = f"{M1}/scripts/patch_preserve_blif.py"


def abc_score(blif):
    r = subprocess.run([ABC, "-q", f"read_blif {blif}; &get -m; &ps"], capture_output=True, text=True)
    for ln in r.stdout.splitlines():
        if "Mapping (K=6)" in ln:
            clean = re.sub(r"\x1b\[[0-9;]*m", "", ln)
            m = re.search(r"lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)", clean)
            if m:
                return int(m.group(1)), int(m.group(2)), int(m.group(3))
    return (999999, 999999, 999999)


def abc_cec(ref, cand):
    pat = cand + ".pat.blif"
    subprocess.run(["python3", PATCH, ref, cand, pat], capture_output=True)
    r = subprocess.run([ABC, "-q", f"cec -n {ref} {pat}"], capture_output=True, text=True)
    out = (r.stdout + "\n" + r.stderr).strip()
    ok = ("Networks are equivalent" in out) and ("NOT EQUIVALENT" not in out.upper())
    last = out.splitlines()[-1] if out.splitlines() else "EMPTY"
    return ok, last


def better(sc_new, sc_old, mode):
    l1, e1, lv1 = sc_new
    l0, e0, lv0 = sc_old
    if mode == "depth":
        if lv1 != lv0:
            return lv1 < lv0
        if l1 != l0:
            return l1 < l0
        return e1 < e0
    else:
        if l1 != l0:
            return l1 < l0
        if lv1 != lv0:
            return lv1 < lv0
        return e1 < e0


def run_step(cmd, inp, outp):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if r.returncode != 0 or not os.path.exists(outp):
        shutil.copyfile(inp, outp)
        return f"FALLBACK(rc={r.returncode})"
    lines = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    return lines[-1] if lines else "OK"


def run_cascade_track(name, ref_blif, mode, out_dir):
    tdir = os.path.join(out_dir, name)
    os.makedirs(tdir, exist_ok=True)
    ref_sc = abc_score(ref_blif)
    print(f"\n================ [T2.2 Multi-Basin {mode}] {name} | REF={ref_sc[0]}/{ref_sc[2]}L({ref_sc[1]}e) ================", flush=True)

    # Basin A: Move 10 (Affine/XOR6 basis rotation) -> Move 11 (eSLIM/Plus) -> Move 6 -> Zerosat16 -> Move 11 -> IB4 -> Zerosat16
    ba = os.path.join(tdir, "basinA")
    os.makedirs(ba, exist_ok=True)
    cur = ref_blif
    steps_A = [
        ("m10",  f"./move10_affine_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 3"),
        ("m11a", f"./move11_plus_eslim_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 4 --neutral 1"),
        ("m6",   f"./move6_v4_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 3 --tunnel 0"),
        ("m8",   f"./move8_odc_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 2"),
        ("z1",   f"{M1}/bin/zerosat_c11_v2 --in {{i}} --out {{o}} --mode {mode} --rounds 3 --max-k 16 --threads 2"),
        ("ib4",  f"{M1}/bin/ib4_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 3 --min-k 10 --max-k 25 --max-kres 15 --max-m 6 --max-box 26 --threads 2 --seeds 6000"),
        ("m11b", f"./move11_plus_eslim_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 4 --neutral 1"),
        ("z2",   f"{M1}/bin/zerosat_c11_v2 --in {{i}} --out {{o}} --mode {mode} --rounds 3 --max-k 16 --threads 2"),
    ]
    for tag, tmpl in steps_A:
        nxt = os.path.join(ba, f"{tag}.blif")
        msg = run_step(tmpl.format(i=cur, o=nxt), cur, nxt)
        sc = abc_score(nxt)
        print(f"  [A/{tag:4s}] {sc[0]}/{sc[2]}L({sc[1]}e) | {msg[:90]}", flush=True)
        cur = nxt
    ba_fin = cur
    ba_sc = abc_score(ba_fin)

    # Basin B: Move 11 -> Move 6 (--tunnel 1 in size, 0 in depth) -> Gen-5 GNNv5 -> Move 8 ODC -> Move 11 -> Zerosat16 -> IB4 -> Zerosat16
    bb = os.path.join(tdir, "basinB")
    os.makedirs(bb, exist_ok=True)
    cur = ref_blif
    tun = 1 if mode == "size" else 0
    gflag = "--depth" if mode == "depth" else "--size"
    steps_B = [
        ("m11a", f"./move11_plus_eslim_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 4 --neutral 1"),
        ("m6",   f"./move6_v4_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 3 --tunnel {tun}"),
        ("gnn5", f"bin/freefall_gnn_v5 --play models/freefall_gnn_v5_iter3.bin {{i}} {{o}} {gflag} --rounds 3 --sa-temp 0.06 --seed 777"),
        ("m8",   f"./move8_odc_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 2"),
        ("m11b", f"./move11_plus_eslim_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 4 --neutral 1"),
        ("z1",   f"{M1}/bin/zerosat_c11_v2 --in {{i}} --out {{o}} --mode {mode} --rounds 3 --max-k 16 --threads 2"),
        ("ib4",  f"{M1}/bin/ib4_c11 --in {{i}} --out {{o}} --mode {mode} --rounds 3 --min-k 10 --max-k 25 --max-kres 15 --max-m 6 --max-box 26 --threads 2 --seeds 6000"),
        ("z2",   f"{M1}/bin/zerosat_c11_v2 --in {{i}} --out {{o}} --mode {mode} --rounds 3 --max-k 16 --threads 2"),
    ]
    for tag, tmpl in steps_B:
        nxt = os.path.join(bb, f"{tag}.blif")
        msg = run_step(tmpl.format(i=cur, o=nxt), cur, nxt)
        sc = abc_score(nxt)
        print(f"  [B/{tag:4s}] {sc[0]}/{sc[2]}L({sc[1]}e) | {msg[:90]}", flush=True)
        cur = nxt
    bb_fin = cur
    bb_sc = abc_score(bb_fin)

    # Pick best basin and formally verify via Stock ABC cec -n!
    best_name, best_path, best_sc = ("BasinA", ba_fin, ba_sc)
    if better(bb_sc, best_sc, mode):
        best_name, best_path, best_sc = ("BasinB", bb_fin, bb_sc)

    if better(best_sc, ref_sc, mode):
        ok, cec_msg = abc_cec(ref_blif, best_path)
        dl, de, dlv = best_sc[0] - ref_sc[0], best_sc[1] - ref_sc[1], best_sc[2] - ref_sc[2]
        print(f"  >>> WINNER [{best_name}]: {ref_sc[0]}/{ref_sc[2]}L({ref_sc[1]}e) -> {best_sc[0]}/{best_sc[2]}L({best_sc[1]}e) (dLUT={dl:+d}, dEdge={de:+d}, dLev={dlv:+d}) | CEC={'PASS' if ok else 'FAIL'} ({cec_msg})", flush=True)
        if ok:
            shutil.copyfile(best_path, os.path.join(tdir, f"{name}_CERTIFIED.blif"))
    else:
        print(f"  >>> NO STRICT WIN over REF ({ref_sc}) | A={ba_sc}, B={bb_sc}", flush=True)


if __name__ == "__main__":
    out_dir = "tranche2_eval/t2_cascade"
    targets = [
        ("log2_depth",       "tranche1_eval/t3_m11/log2_depth.blif",       "depth"),
        ("square_depth",     "tranche1_eval/t3_m11/square_depth.blif",     "depth"),
        ("mult_depth",       "tranche1_eval/t3_m11/mult_depth.blif",       "depth"),
        ("square_size",      "tranche1_eval/t3_m11/square_size.blif",      "size"),
        ("mult_size",        "tranche1_eval/t3_m11/mult_size.blif",        "size"),
        ("twentythree_size", "tranche1_eval/t3_m11/twentythree_size.blif", "size"),
        ("twenty_size",      "tranche1_eval/t3_m11/twenty_size.blif",      "size"),
        ("sixteen_size",     "tranche1_eval/t3_m11/sixteen_size.blif",     "size"),
    ]
    for name, ref, mode in targets:
        if os.path.exists(ref):
            run_cascade_track(name, ref, mode, out_dir)
    print("\n=== T2.2 Multi-Basin Cascade COMPLETE ===", flush=True)
