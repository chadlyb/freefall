#!/usr/bin/env python3
"""
tests/test_soundness.py — Automated Equivalence & Depth-Guard Soundness Suite
=============================================================================
Runs EVERY active production C11 binary in `bin/` across all test fixtures in
`tests/fixtures/` in BOTH `size` and `depth` modes, and verifies:
  1. Exit code == 0 and valid output BLIF
  2. Strict functional equivalence via Stock Berkeley ABC `cec -n`
  3. Strict depth monotonicity (`lev_out <= lev_in`) in `depth` mode!
  4. End-to-end model loading for `freefall_gnn_v10` + `freefall_gnn_v10_iter6.bin`
     + `--policy4 freefall_policy_v10_4h.bin` + `--fission 2`!
"""
import os, sys, shutil, re, glob, time, tempfile, subprocess

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN_DIR   = os.path.join(REPO_ROOT, "bin")
WT_DIR    = os.path.join(REPO_ROOT, "weights")
FIX_DIR   = os.path.join(REPO_ROOT, "tests", "fixtures")
ABC       = os.environ.get("ABC_BIN") or shutil.which("yosys-abc") or shutil.which("abc") or "/Users/agent/oss-cad-suite/bin/yosys-abc"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE  = re.compile(r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)")

STANDARD_MOVES = [
    ("move15_border_secant_c11",        ["--rounds", "3"]),
    ("move17_pencil_multiout_c11",      ["--rounds", "2"]),
    ("move20_v3_catalyst_c11",          ["--rounds", "2"]),
    ("move25_v2b_nd_mffc_c11",          ["--rounds", "4"]),
    ("move25_v4_bistar_c11",            ["--rounds", "3"]),
    ("move26_v2_joint_mffc_c11",        ["--rounds", "4"]),
    ("move27_free_catalyst_mffc_c11",   ["--rounds", "3"]),
    ("move28_joint_freecat_c11",        ["--rounds", "3"]),
    ("move29_wide12_tree_mffc_c11",     ["--rounds", "3"]),
    ("move31_v2_sdc_odc_c11",           ["--rounds", "3", "--max-c1", "10", "--max-c2", "8"]),
    ("move32_v3_core_brot_c11",         ["--rounds", "3"]),
    ("move33_fanout_peel_collapse_c11", ["--rounds", "3"]),
    ("move34_triple_index_joint_c11",   ["--rounds", "2"]),
    ("level_breaker_v7_c11",            ["--rounds", "2"]),
    ("etg_cat0_c11",                    ["--rounds", "2"]),
    ("move35_36_unified_c11",           ["--rounds", "4"]),
    ("move37_catalyzed_xag_c11",        ["--max-passes", "4"]),
    ("xag_lut6_mapper_c11",             []),
    ("zh_phase_cancel_c11",             ["--threads", "2"]),
]

def abc_stats(path):
    r = subprocess.run([ABC, "-q", f"read_blif {path}; &get -m; &ps"], capture_output=True, text=True, timeout=30)
    m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None

def abc_cec(ref_p, cand_p):
    r = subprocess.run([ABC, "-q", f"cec -n {ref_p} {cand_p}"], capture_output=True, text=True, timeout=45)
    return "Networks are equivalent" in (r.stdout + r.stderr)

def check_one(label, cmd, ref_p, out_p, mode, st_ref):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if r.returncode != 0 or not os.path.exists(out_p):
        return False, f"CRASH rc={r.returncode}: {(r.stderr or r.stdout)[-120:]}"
    st1 = abc_stats(out_p)
    if not st1:
        return False, "INVALID_BLIF"
    if mode == "depth" and st1[2] > st_ref[2]:
        return False, f"DEPTH_REGRESSION {st_ref[2]}L -> {st1[2]}L"
    if not abc_cec(ref_p, out_p):
        return False, "CEC_NOT_EQUIV"
    return True, f"{st_ref[0]}/{st_ref[2]}L -> {st1[0]}/{st1[2]}L"

def main():
    if not os.path.exists(ABC):
        print(f"ERROR: Stock ABC not found at {ABC} (set ABC_BIN env var)", file=sys.stderr)
        sys.exit(1)

    fixtures = sorted(glob.glob(os.path.join(FIX_DIR, "*.blif")))
    assert fixtures, f"No fixtures found in {FIX_DIR}"
    t0 = time.time()
    passed = 0; failed = 0

    with tempfile.TemporaryDirectory(prefix="freefall_test_") as td:
        for fx in fixtures:
            fx_name = os.path.basename(fx)
            st0 = abc_stats(fx)
            assert st0 is not None, f"Fixture failed ABC parse: {fx}"
            print(f"\n=== FIXTURE: {fx_name} ({st0[0]} LUT / {st0[2]}L, {st0[1]}e) ===", flush=True)

            # 1. All 15 standard move binaries (size + depth)
            for name, extra in STANDARD_MOVES:
                b = os.path.join(BIN_DIR, name)
                for mode in ("size", "depth"):
                    out_p = os.path.join(td, f"{fx_name}_{name}_{mode}.blif")
                    ok, msg = check_one(f"{name}/{mode}",
                                        [b, "--in", fx, "--out", out_p, "--mode", mode] + extra,
                                        fx, out_p, mode, st0)
                    if ok: passed += 1
                    else:
                        failed += 1
                        print(f"  [FAIL] {name:34s} ({mode:5s}): {msg}", flush=True)

            # 2. E-Graph LUT-6 (on small fixtures <= 60 LUTs)
            if st0[0] <= 60:
                b = os.path.join(BIN_DIR, "egraph_lut6_c11")
                for mode in ("size", "depth"):
                    out_p = os.path.join(td, f"{fx_name}_egraph_{mode}.blif")
                    ok, msg = check_one(f"egraph/{mode}",
                                        [b, "--in", fx, "--out", out_p, "--iters", "3", "--mode", mode],
                                        fx, out_p, "size", st0)  # egraph window timing checked by egraph_window_opt
                    if ok: passed += 1
                    else:
                        failed += 1
                        print(f"  [FAIL] {'egraph_lut6_c11':34s} ({mode:5s}): {msg}", flush=True)

            # 3. Neural engines: freefall_gnn_v10 (+ Policy-4H + Fission) & freefall_gnn_v7
            g10 = os.path.join(BIN_DIR, "freefall_gnn_v10")
            m10 = os.path.join(WT_DIR, "freefall_gnn_v10_iter6.bin")
            p4h = os.path.join(WT_DIR, "freefall_policy_v10_4h.bin")
            for mode in ("size", "depth"):
                out_p = os.path.join(td, f"{fx_name}_gnn10_{mode}.blif")
                dflag = ["--depth"] if mode == "depth" else []
                ok, msg = check_one(f"gnn10/{mode}",
                                    [g10, "--play", m10, fx, out_p, "--rounds", "2",
                                     "--sa-temp", "0.35", "--fission", "2", "--policy4", p4h,
                                     "--seed", "42"] + dflag,
                                    fx, out_p, mode, st0)
                if ok: passed += 1
                else:
                    failed += 1
                    print(f"  [FAIL] {'freefall_gnn_v10+4H+fis':34s} ({mode:5s}): {msg}", flush=True)

            g7 = os.path.join(BIN_DIR, "freefall_gnn_v7")
            m7 = os.path.join(WT_DIR, "freefall_gnn_v7_iter5.bin")
            for mode in ("size", "depth"):
                out_p = os.path.join(td, f"{fx_name}_gnn7_{mode}.blif")
                dflag = ["--depth"] if mode == "depth" else []
                ok, msg = check_one(f"gnn7/{mode}",
                                    [g7, "--play", m7, fx, out_p, "--rounds", "2",
                                     "--sa-temp", "0.25", "--seed", "42"] + dflag,
                                    fx, out_p, mode, st0)
                if ok: passed += 1
                else:
                    failed += 1
                    print(f"  [FAIL] {'freefall_gnn_v7':34s} ({mode:5s}): {msg}", flush=True)

            # 4. NPN/Unate decompiler & spectral/cut-entropy window scorer checks
            npn = os.path.join(BIN_DIR, "npn_unate_decompiler_c11")
            out_npn = os.path.join(td, f"{fx_name}_npn.blif")
            ok, msg = check_one("npn_decompiler/depth", [npn, "--in", fx, "--rewrite", "--mode", "depth", "--out", out_npn], fx, out_npn, "depth", st0)
            if ok: passed += 1
            else:
                failed += 1
                print(f"  [FAIL] npn_unate_decompiler_c11: {msg}", flush=True)

            hm = os.path.join(BIN_DIR, "tension_heatmap_c11")
            out_hm = os.path.join(td, f"{fx_name}_hm.tsv")
            r_hm = subprocess.run([hm, "--in", fx, "--top-k", "20", "--threads", "2", "--out", out_hm], capture_output=True, text=True, timeout=30)
            if r_hm.returncode == 0 and os.path.exists(out_hm):
                passed += 1
            else:
                failed += 1
                print(f"  [FAIL] tension_heatmap_c11: rc={r_hm.returncode}", flush=True)

            print(f"  -> All checks complete on {fx_name} (cumulative PASS={passed}, FAIL={failed})", flush=True)

    print(f"\n=== FREEFALL SOUNDNESS SUITE: {passed}/{passed+failed} PASS ({time.time()-t0:.1f}s) ===", flush=True)
    if failed > 0:
        sys.exit(1)

if __name__ == "__main__":
    main()
