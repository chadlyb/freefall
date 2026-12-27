#!/usr/bin/env python3
"""
stack_driver.py — Freefall Cross-Stacking Optimization Driver
=============================================================
Alternates the unified O(N) C11 engine (`bin/move35_36_unified_c11`)
with Stock Berkeley ABC (`mfs2`/`lutpack`), Move 31-34, Anchored LUT-6 E-Graph,
GNN v10, native C11/C++ algebraic engines (NPN/Unate Radix-3, ZH Phase-Cancel,
XAG LUT-6 Mapper, Move 37 Catalyzed XAG-CFDC), and Closed-Loop CMSA Choice Fusion
(`cmsa_depth_fusion.py`).

Guarantees:
  - Fully portable path discovery relative to `Path(__file__).resolve().parent.parent`.
  - Strict Pareto acceptance (`depth` mode strictly enforces `lev_out <= lev_in`).
  - Intermediate and final monolithic Stock ABC `cec -n` equivalence verification.
  - Clean temporary directory lifecycle (zero temp leakage on exit).

Example:
  python3 tool/stack_driver.py --in circuit.blif --out opt.blif \
      --mode size --rounds 2 --threads 4 --verify
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple


REPO_ROOT = Path(__file__).resolve().parent.parent
BIN_DIR = REPO_ROOT / "bin"
TOOL_DIR = REPO_ROOT / "tool"
WEIGHTS_DIR = REPO_ROOT / "weights"

ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
MAP_RE = re.compile(
    r"Mapping \(K=6\)\s*:\s*lut\s*=\s*(\d+)\s+edge\s*=\s*(\d+)\s+lev\s*=\s*(\d+)"
)


def discover_abc() -> Optional[Path]:
    """Locate Stock Berkeley ABC (`yosys-abc` or `abc`) via env var, PATH, or standard install."""
    env_candidates = [
        os.environ.get("FREEFALL_ABC"),
        os.environ.get("ABC_BIN"),
    ]
    for raw in env_candidates:
        if raw:
            p = Path(raw).expanduser()
            if p.is_file() and os.access(p, os.X_OK):
                return p

    for exe in ("yosys-abc", "abc"):
        found = shutil.which(exe)
        if found:
            return Path(found)

    fallback_candidates = [
        Path.home() / "oss-cad-suite" / "bin" / "yosys-abc",
    ]
    for p in fallback_candidates:
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def _python_has_module(py_exe: Path, module_name: str) -> bool:
    try:
        r = subprocess.run(
            [str(py_exe), "-c", f"import {module_name}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        return r.returncode == 0
    except Exception:
        return False


def discover_python_for_cpsat() -> Path:
    """Discover a Python interpreter with `ortools` available, falling back to `sys.executable`."""
    env_py = os.environ.get("FREEFALL_PYTHON")
    if env_py:
        p = Path(env_py).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p

    if importlib.util.find_spec("ortools") is not None:
        return Path(sys.executable)

    rel_candidates = [
        REPO_ROOT / ".venv" / "bin" / "python",
        REPO_ROOT / "venv" / "bin" / "python",
    ]
    for cand in rel_candidates:
        if cand.is_file() and os.access(cand, os.X_OK) and _python_has_module(cand, "ortools"):
            return cand
    return Path(sys.executable)


def discover_tools() -> Dict[str, Optional[Path]]:
    """Discover production C11/C++ binaries, weights, and Python drivers."""
    def _opt_exe(path: Path) -> Optional[Path]:
        return path if (path.is_file() and os.access(path, os.X_OK)) else None

    def _opt_file(path: Path) -> Optional[Path]:
        return path if path.is_file() else None

    return {
        "abc": discover_abc(),
        "python": discover_python_for_cpsat(),
        "m35_unified": _opt_exe(BIN_DIR / "move35_36_unified_c11"),
        "gnn_v10": _opt_exe(BIN_DIR / "freefall_gnn_v10"),
        "gnn_v10_weights": _opt_file(WEIGHTS_DIR / "freefall_gnn_v10_iter6.bin"),
        "move31": _opt_exe(BIN_DIR / "move31_v2_sdc_odc_c11"),
        "move32": _opt_exe(BIN_DIR / "move32_v3_core_brot_c11"),
        "move33": _opt_exe(BIN_DIR / "move33_fanout_peel_collapse_c11"),
        "move34": _opt_exe(BIN_DIR / "move34_triple_index_joint_c11"),
        "egraph": _opt_exe(BIN_DIR / "egraph_lut6_c11"),
        "cmsa": _opt_file(TOOL_DIR / "cmsa_depth_fusion.py"),
        "tension_heatmap": _opt_exe(BIN_DIR / "tension_heatmap_c11"),
        "zh_phase": _opt_exe(BIN_DIR / "zh_phase_cancel_c11"),
        "npn_decompiler": _opt_exe(BIN_DIR / "npn_unate_decompiler_c11"),
        "xag_mapper": _opt_exe(BIN_DIR / "xag_lut6_mapper_c11"),
        "move37": _opt_exe(BIN_DIR / "move37_catalyzed_xag_c11"),
    }


def lut6_stats(abc_bin: Path, path: Path, timeout: int = 120) -> Optional[Tuple[int, int, int]]:
    if not path or not path.is_file():
        return None
    try:
        r = subprocess.run(
            [str(abc_bin), "-q", f"read_blif {path}; &get -m; &ps"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        m = MAP_RE.search(ANSI_RE.sub("", r.stdout + r.stderr))
        if m:
            return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except Exception:
        pass
    return None


def cec_pass(abc_bin: Path, ref_path: Path, cand_path: Path, timeout: int = 240) -> bool:
    if not ref_path.is_file() or not cand_path.is_file():
        return False
    try:
        r = subprocess.run(
            [str(abc_bin), "-q", f"cec -n {ref_path} {cand_path}"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out = r.stdout + "\n" + r.stderr
        return "Networks are equivalent" in out
    except Exception:
        return False


def rank_key(
    st: Tuple[int, int, int],
    mode: str,
) -> Tuple[int, int, int]:
    """Lexicographic objective (lower is better). st = (lut, edge, lev)."""
    lut, edge, lev = st
    if mode == "depth":
        return (lev, lut, edge)
    return (lut, lev, edge)


def is_valid_and_better(
    new_st: Optional[Tuple[int, int, int]],
    cur_st: Tuple[int, int, int],
    depth_cap: int,
    mode: str,
) -> bool:
    if new_st is None:
        return False
    if mode == "depth" and new_st[2] > depth_cap:
        return False
    return rank_key(new_st, mode) < rank_key(cur_st, mode)


def is_working_accept(
    new_st: Optional[Tuple[int, int, int]],
    cur_st: Tuple[int, int, int],
    depth_cap: int,
    mode: str,
) -> bool:
    if new_st is None:
        return False
    if mode == "depth":
        return new_st[2] <= depth_cap and rank_key(new_st, mode) < rank_key(cur_st, mode)
    if new_st[0] < cur_st[0]:
        return True
    if new_st[0] == cur_st[0]:
        if new_st[2] < cur_st[2]:
            return True
        if new_st[1] < cur_st[1] and new_st[2] <= max(depth_cap, cur_st[2]) + 2:
            return True
    return False


def run_cmd_safe(
    cmd: List[str],
    cwd: Path,
    env: Dict[str, str],
    timeout: int = 90,
) -> Tuple[int, str, float]:
    t0 = time.monotonic()
    try:
        r = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return r.returncode, r.stdout + "\n" + r.stderr, round(time.monotonic() - t0, 3)
    except subprocess.TimeoutExpired:
        return -999, "TIMEOUT", round(time.monotonic() - t0, 3)
    except Exception as exc:
        return -998, str(exc), round(time.monotonic() - t0, 3)


def summarize_m35_rules(rules_dict: Dict[str, int]) -> str:
    parts = [f"{k}={v}" for k, v in rules_dict.items() if v > 0]
    return ", ".join(parts) if parts else "none"


def _run_move37_polish(
    in_blif: Path,
    orig_ref: Path,
    out_dir: Path,
    tag: str,
    mode: str,
    depth_cap: int,
    tools: Dict[str, Optional[Path]],
    abc_bin: Path,
    child_env: Dict[str, str],
    max_passes: int = 8,
    window_max: int = 8,
    log=None,
) -> Tuple[Path, Tuple[int, int, int], Dict[str, object]]:
    """Run Move 37 (Catalyzed XAG-CFDC) post-M35 polish + M35/mfs2 re-drain with strict CEC gating."""
    cur_p = in_blif
    cur_st = lut6_stats(abc_bin, cur_p)
    assert cur_st is not None
    info: Dict[str, object] = {"ran": False, "improved": False, "m37_stats": None, "post_drain": False}

    m37_bin = tools.get("move37")
    if not m37_bin or cur_st[0] > 12000:
        return cur_p, cur_st, info

    m37_out = out_dir / f"{tag}_m37.blif"
    m37_js = out_dir / f"{tag}_m37.json"
    m37_to = 120 if cur_st[0] > 2500 else 60
    rc, _, ws = run_cmd_safe(
        [
            str(m37_bin),
            "--in", str(cur_p),
            "--out", str(m37_out),
            "--mode", mode,
            "--max-passes", str(max_passes),
            "--window-max", str(window_max),
            "--json-stats", str(m37_js),
        ],
        cwd=REPO_ROOT,
        env=child_env,
        timeout=m37_to,
    )
    info["ran"] = True
    info["wall_s"] = ws
    if m37_js.is_file():
        try:
            info["m37_stats"] = json.loads(m37_js.read_text())
        except Exception:
            pass

    if rc == 0 and m37_out.is_file():
        st1 = lut6_stats(abc_bin, m37_out)
        if is_valid_and_better(st1, cur_st, depth_cap, mode):
            if cec_pass(abc_bin, orig_ref, m37_out, timeout=180):
                if log:
                    log(
                        f"  >>> [FULL {tag}_Move37] IMPROVED: {cur_st} -> {st1} "
                        f"(dLUT={st1[0]-cur_st[0]:+d}, dLev={st1[2]-cur_st[2]:+d}) [{ws:.2f}s]"
                    )
                cur_p, cur_st = m37_out, st1
                info["improved"] = True

                m35_bin = tools.get("m35_unified")
                if m35_bin:
                    m35_modes = ["depth"] if mode == "depth" else ["depth", "area"]
                    for vm in m35_modes:
                        p_out = out_dir / f"{tag}_postM37_m35_{vm}.blif"
                        m35_cmd = [
                            str(m35_bin), str(cur_p), str(p_out),
                            "--mode", vm, "--max-passes", "12",
                        ]
                        rc2, _, ws2 = run_cmd_safe(m35_cmd, cwd=REPO_ROOT, env=child_env, timeout=60)
                        if rc2 == 0 and p_out.is_file():
                            st2 = lut6_stats(abc_bin, p_out)
                            if is_valid_and_better(st2, cur_st, depth_cap, mode):
                                if cec_pass(abc_bin, orig_ref, p_out, timeout=180):
                                    if log:
                                        log(f"  >>> [FULL {tag}_postM37_M35_{vm}] {cur_st} -> {st2} [{ws2:.2f}s]")
                                    cur_p, cur_st = p_out, st2
                                    info["post_drain"] = True

                abc_p = out_dir / f"{tag}_postM37_mfs2.blif"
                rc3, _, ws3 = run_cmd_safe(
                    [str(abc_bin), "-q", f"read_blif {cur_p}; mfs2 -W 4 -M 500; write_blif {abc_p}"],
                    cwd=REPO_ROOT, env=child_env, timeout=45,
                )
                if rc3 == 0 and abc_p.is_file():
                    st3 = lut6_stats(abc_bin, abc_p)
                    if is_valid_and_better(st3, cur_st, depth_cap, mode):
                        if cec_pass(abc_bin, orig_ref, abc_p, timeout=180):
                            if log:
                                log(f"  >>> [FULL {tag}_postM37_mfs2] {cur_st} -> {st3} [{ws3:.2f}s]")
                            cur_p, cur_st = abc_p, st3
                            info["post_drain"] = True

    return cur_p, cur_st, info


def run_full_stack(
    inp: Path,
    outp: Path,
    mode: str = "size",
    rounds: int = 2,
    threads: int = 4,
    verify: bool = False,
    ref_path: Optional[Path] = None,
    extra_seeds: Optional[List[Path]] = None,
    enable_cmsa: bool = True,
    max_passes: int = 20,
    seed: int = 202600,
    quiet: bool = False,
) -> Dict[str, object]:
    """
    Zero-Regression Dual-Arm Native C11 Stack:
      - Arm A: Base unified stack + Move 37 (Catalyzed XAG-CFDC) post-M35 polish
      - Arm B: Algebraic frontend stack (NPN-Radix3 + ZH + XAG) + Move 37 post-M35 polish
      - Strict Pareto best-of gating guaranteeing zero regressions vs either arm
      - Monolithic Stock ABC cec -n formal verification
    """
    t_all0 = time.monotonic()
    tools = discover_tools()
    abc_bin = tools["abc"]
    if abc_bin is None:
        raise RuntimeError("Stock Berkeley ABC (`yosys-abc` or `abc`) not found.")
    if not inp.is_file():
        raise FileNotFoundError(f"Input BLIF not found: {inp}")

    orig_ref = ref_path if ref_path is not None else inp
    start_st = lut6_stats(abc_bin, inp)
    if start_st is None:
        raise RuntimeError(f"Failed to read input BLIF stats via ABC: {inp}")
    depth_cap = start_st[2]
    is_large = start_st[0] > 5000

    def log(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)

    threads_clamped = max(1, min(4, threads))
    child_env = os.environ.copy()
    child_env["FREEFALL_ABC"] = str(abc_bin)

    log(
        f"[FULL-STACK/{mode}] IN={inp.name} | {start_st[0]} LUT / {start_st[2]}L ({start_st[1]}e)"
        f" | rounds={rounds} threads={threads_clamped}"
    )

    with tempfile.TemporaryDirectory(prefix="freefall_full_") as td:
        wdir = Path(td)
        arm_a_out = wdir / "armA_base.blif"
        arm_b_out = wdir / "armB_alg.blif"

        t_a = max(1, threads_clamped // 2) if threads_clamped >= 2 else 1
        t_b = max(1, threads_clamped - t_a) if threads_clamped >= 2 else 1

        def _exec_arm_a() -> Dict[str, object]:
            return run_stack(
                inp=inp,
                outp=arm_a_out,
                mode=mode,
                rounds=rounds,
                threads=t_a,
                verify=False,
                ref_path=orig_ref,
                extra_seeds=extra_seeds,
                enable_cmsa=enable_cmsa,
                max_passes=max_passes,
                seed=seed,
                quiet=True,
                enable_algebraic=False,
                enable_full=False,
            )

        def _exec_arm_b() -> Dict[str, object]:
            return run_stack(
                inp=inp,
                outp=arm_b_out,
                mode=mode,
                rounds=rounds,
                threads=t_b,
                verify=False,
                ref_path=orig_ref,
                extra_seeds=extra_seeds,
                enable_cmsa=enable_cmsa,
                max_passes=max_passes,
                seed=seed,
                quiet=True,
                enable_algebraic=True,
                enable_full=False,
            )

        if threads_clamped >= 2:
            with ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(_exec_arm_a)
                fb = ex.submit(_exec_arm_b)
                res_a = fa.result()
                res_b = fb.result()
        else:
            res_a = _exec_arm_a()
            res_b = _exec_arm_b()

        st_a = tuple(res_a["out_stats"])
        st_b = tuple(res_b["out_stats"])
        log(f"  [FULL ArmA Base] {st_a} [{res_a['wall_s']:.2f}s]")
        log(f"  [FULL ArmB Alg] {st_b} [{res_b['wall_s']:.2f}s]")

        # Post-M35 Move 37 polish on BOTH arms (strictly gated, zero regressions)
        if threads_clamped >= 2:
            with ThreadPoolExecutor(max_workers=2) as ex:
                fm_a = ex.submit(
                    _run_move37_polish,
                    arm_a_out, orig_ref, wdir, "armA", mode, depth_cap, tools, abc_bin, child_env,
                    8, 8, log,
                )
                fm_b = ex.submit(
                    _run_move37_polish,
                    arm_b_out, orig_ref, wdir, "armB", mode, depth_cap, tools, abc_bin, child_env,
                    8, 8, log,
                )
                p_a_m37, st_a_m37, m37_a_info = fm_a.result()
                p_b_m37, st_b_m37, m37_b_info = fm_b.result()
        else:
            p_a_m37, st_a_m37, m37_a_info = _run_move37_polish(
                arm_a_out, orig_ref, wdir, "armA", mode, depth_cap, tools, abc_bin, child_env,
                max_passes=8, window_max=8, log=log,
            )
            p_b_m37, st_b_m37, m37_b_info = _run_move37_polish(
                arm_b_out, orig_ref, wdir, "armB", mode, depth_cap, tools, abc_bin, child_env,
                max_passes=8, window_max=8, log=log,
            )

        # Strict zero-regression best-of gate across Input, Arm A, Arm A+M37, Arm B, Arm B+M37
        candidates: List[Tuple[str, Path, Tuple[int, int, int]]] = [
            ("input", inp, start_st),
            ("armA_base", arm_a_out, st_a),
            ("armA_base_m37", p_a_m37, st_a_m37),
            ("armB_alg", arm_b_out, st_b),
            ("armB_alg_m37", p_b_m37, st_b_m37),
        ]

        valid_cands = [
            c for c in candidates
            if c[1].is_file() and (mode != "depth" or c[2][2] <= depth_cap)
        ]
        valid_cands.sort(key=lambda c: rank_key(c[2], mode))

        winner_tag, winner_path, winner_st = "input", inp, start_st
        for tag, cand_p, cand_st in valid_cands:
            if tag == "input" or cec_pass(abc_bin, orig_ref, cand_p, timeout=240):
                winner_tag, winner_path, winner_st = tag, cand_p, cand_st
                break

        outp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(winner_path, outp)

    final_st = lut6_stats(abc_bin, outp)
    if final_st is None:
        raise RuntimeError(f"Failed to read final output BLIF stats: {outp}")

    if mode == "depth" and final_st[2] > depth_cap:
        raise RuntimeError(f"Depth guard violated: {depth_cap}L -> {final_st[2]}L")

    mono_cec: Optional[bool] = None
    if verify:
        mono_to = 600 if is_large else 240
        mono_cec = cec_pass(abc_bin, orig_ref, outp, timeout=mono_to)
        log(f"[FULL-STACK VERIFY] Stock ABC cec -n: {'PASS' if mono_cec else 'FAIL'}")
        if not mono_cec:
            raise RuntimeError(f"Monolithic Stock ABC cec -n FAILED: {orig_ref} vs {outp}")

    wall_s = round(time.monotonic() - t_all0, 3)
    log(
        f"[FULL-STACK/{mode}] WINNER={winner_tag} | OUT={outp.name} | "
        f"{start_st[0]}/{start_st[2]}L({start_st[1]}e) -> "
        f"{final_st[0]}/{final_st[2]}L({final_st[1]}e)"
        f" | dLUT={final_st[0]-start_st[0]:+d} dLev={final_st[2]-start_st[2]:+d} "
        f"dEdge={final_st[1]-start_st[1]:+d} | {wall_s:.2f}s"
    )

    return {
        "in_path": str(inp),
        "out_path": str(outp),
        "ref_path": str(orig_ref),
        "mode": mode,
        "rounds": rounds,
        "threads": threads_clamped,
        "full_enabled": True,
        "full_winner_arm": winner_tag,
        "in_stats": list(start_st),
        "out_stats": list(final_st),
        "d_lut": final_st[0] - start_st[0],
        "d_edge": final_st[1] - start_st[1],
        "d_lev": final_st[2] - start_st[2],
        "monolithic_cec": mono_cec,
        "arm_a_base_stats": list(st_a),
        "arm_a_m37_stats": list(st_a_m37),
        "arm_b_alg_stats": list(st_b),
        "arm_b_m37_stats": list(st_b_m37),
        "move37_arm_a": m37_a_info,
        "move37_arm_b": m37_b_info,
        "algebraic_decompile": res_b.get("algebraic_decompile"),
        "wall_s": wall_s,
    }


def run_stack(
    inp: Path,
    outp: Path,
    mode: str = "size",
    rounds: int = 2,
    threads: int = 4,
    verify: bool = False,
    ref_path: Optional[Path] = None,
    extra_seeds: Optional[List[Path]] = None,
    enable_cmsa: bool = True,
    max_passes: int = 20,
    seed: int = 202600,
    quiet: bool = False,
    enable_algebraic: bool = False,
    enable_full: bool = False,
) -> Dict[str, object]:
    if enable_full:
        return run_full_stack(
            inp=inp,
            outp=outp,
            mode=mode,
            rounds=rounds,
            threads=threads,
            verify=verify,
            ref_path=ref_path,
            extra_seeds=extra_seeds,
            enable_cmsa=enable_cmsa,
            max_passes=max_passes,
            seed=seed,
            quiet=quiet,
        )
    """Run the Freefall cross-stacking driver and return a structured result dict."""
    t_all0 = time.monotonic()
    tools = discover_tools()
    abc_bin = tools["abc"]
    m35_bin = tools["m35_unified"]
    py_exe = tools["python"]

    if abc_bin is None:
        raise RuntimeError(
            "Stock ABC not found. Set FREEFALL_ABC or ABC_BIN, or ensure yosys-abc/abc is on PATH."
        )
    if m35_bin is None:
        raise FileNotFoundError(
            f"Missing unified C11 engine at {BIN_DIR / 'move35_36_unified_c11'}. "
            "Build it from repo root first."
        )
    if not inp.is_file():
        raise FileNotFoundError(f"Input BLIF not found: {inp}")

    orig_ref = ref_path if ref_path is not None else inp
    if not orig_ref.is_file():
        raise FileNotFoundError(f"Reference BLIF not found: {orig_ref}")

    threads = max(1, int(threads))
    rounds = max(1, int(rounds))

    child_env = os.environ.copy()
    child_env["FREEFALL_ABC"] = str(abc_bin)
    child_env["ABC_BIN"] = str(abc_bin)

    start_st = lut6_stats(abc_bin, inp)
    if start_st is None:
        raise RuntimeError(f"Stock ABC failed to parse input BLIF: {inp}")

    depth_cap = start_st[2]
    is_huge = start_st[0] > 10000
    is_large = start_st[0] > 3500
    is_med = start_st[0] > 600

    def log(msg: str) -> None:
        if not quiet:
            print(msg, flush=True)

    log(
        f"[STACK/{mode}] IN={inp.name} | {start_st[0]} LUT / {start_st[2]}L ({start_st[1]}e) | "
        f"rounds={rounds} threads={threads}"
    )

    stage_events: List[Dict[str, object]] = []
    m35_rule_totals: Dict[str, int] = {}
    m35_kset_rehashes = 0
    alg_decompile_summary: Optional[Dict[str, object]] = None

    with tempfile.TemporaryDirectory(prefix="freefall_stack_") as td_str:
        work_dir = Path(td_str)
        best_path = work_dir / "best.blif"
        work_path = work_dir / "work.blif"
        shutil.copy2(inp, best_path)
        shutil.copy2(inp, work_path)
        best_st = start_st
        work_st = start_st

        extra_pool: List[Path] = []
        for ep in (extra_seeds or []):
            if ep.is_file():
                extra_pool.append(ep)

        step_counter = [0]

        def verify_step(cand_p: Path, prev_p: Path) -> bool:
            if is_huge or is_large:
                return cec_pass(abc_bin, prev_p, cand_p, timeout=300)
            return cec_pass(abc_bin, orig_ref, cand_p, timeout=180)

        def register_variant(
            cand_p: Path,
            cand_st: Optional[Tuple[int, int, int]],
            rnd: int,
            stage_label: str,
            wall_s: float,
            note: str = "",
            rules_obj: Optional[Dict[str, int]] = None,
        ) -> Tuple[bool, bool]:
            nonlocal best_st, work_st, depth_cap
            if cand_st is None or not cand_p.is_file():
                return False, False
            if mode == "depth" and cand_st[2] > depth_cap:
                return False, False

            improved_best = is_valid_and_better(cand_st, best_st, depth_cap, mode)
            improved_work = is_working_accept(cand_st, work_st, depth_cap, mode)
            keep_pool = (
                (not is_huge)
                and (not is_large)
                and cand_st[0] <= best_st[0] + max(2, int(0.005 * best_st[0]))
                and (mode != "depth" or cand_st[2] <= depth_cap)
                and cand_st != work_st
            )
            if not (improved_best or improved_work or keep_pool):
                return False, False

            if not verify_step(cand_p, work_path):
                log(f"  [R{rnd} {stage_label}] REJECTED (cec FAIL) {cand_st}")
                return False, False

            step_counter[0] += 1
            snap = work_dir / f"var_{step_counter[0]:02d}_{stage_label}.blif"
            shutil.copy2(cand_p, snap)
            extra_pool.append(snap)

            if rules_obj and (improved_best or improved_work):
                for rk, rv in rules_obj.items():
                    if rv > 0:
                        m35_rule_totals[rk] = m35_rule_totals.get(rk, 0) + int(rv)

            if improved_best:
                prev = best_st
                shutil.copy2(cand_p, best_path)
                best_st = cand_st
                if enable_algebraic and mode == "depth" and best_st[2] < depth_cap:
                    depth_cap = best_st[2]
                ev: Dict[str, object] = {
                    "round": rnd,
                    "stage": stage_label,
                    "before": list(prev),
                    "after": list(cand_st),
                    "d_lut": cand_st[0] - prev[0],
                    "d_edge": cand_st[1] - prev[1],
                    "d_lev": cand_st[2] - prev[2],
                    "wall_s": wall_s,
                    "note": note,
                }
                if rules_obj:
                    ev["m35_rules"] = {k: v for k, v in rules_obj.items() if v > 0}
                stage_events.append(ev)
                log(
                    f"  >>> [R{rnd} {stage_label}] NEW BEST: {prev} -> {cand_st} "
                    f"(dLUT={cand_st[0]-prev[0]:+d}, dEdge={cand_st[1]-prev[1]:+d}, "
                    f"dLev={cand_st[2]-prev[2]:+d}) [{wall_s:.2f}s] {note}"
                )

            if improved_work or improved_best:
                shutil.copy2(cand_p, work_path)
                work_st = cand_st
                if not improved_best:
                    log(f"  [~] [R{rnd} {stage_label}] WORK MOVE: -> {cand_st} [{wall_s:.2f}s] {note}")

            return improved_best, improved_work

        def run_m35_unified(rnd: int, label_suffix: str = "") -> Tuple[bool, bool]:
            nonlocal m35_kset_rehashes
            modes_to_try = ["depth"] if mode == "depth" else ["depth", "area"]
            if is_huge and mode == "size":
                modes_to_try = ["area"]
            any_b, any_w = False, False
            for vmode in modes_to_try:
                out_cand = work_dir / f"m35_r{rnd}_{vmode}{label_suffix}.blif"
                j_p = work_dir / f"m35_r{rnd}_{vmode}{label_suffix}.json"
                m35_cmd = [
                    str(m35_bin),
                    str(work_path),
                    str(out_cand),
                    "--mode",
                    vmode,
                    "--max-passes",
                    str(max_passes),
                    "--json-stats",
                    str(j_p),
                ]
                rc, _, ws = run_cmd_safe(
                    m35_cmd,
                    cwd=REPO_ROOT,
                    env=child_env,
                    timeout=180 if is_huge else 60,
                )
                if rc == 0 and out_cand.is_file():
                    rules_obj = None
                    note = ""
                    if j_p.is_file():
                        try:
                            jd = json.loads(j_p.read_text())
                            rules_obj = jd.get("rules", {})
                            m35_kset_rehashes += int(jd.get("kset_rehashes", 0))
                            note = summarize_m35_rules(rules_obj)
                        except Exception:
                            pass
                    st = lut6_stats(abc_bin, out_cand)
                    b, w = register_variant(
                        out_cand, st, rnd, f"M35_{vmode}{label_suffix}", ws,
                        note=note, rules_obj=rules_obj,
                    )
                    any_b = any_b or b
                    any_w = any_w or w
            return any_b, any_w

        def run_algebraic_frontend(rnd: int) -> None:
            nonlocal alg_decompile_summary
            t_lim = min(4, max(1, threads))

            # 0a. Exact <1 ms NPN & Cofactor-Unateness Chain/Bus Decompiler (+ Radix-3 depth swap)
            if rnd == 1 and tools.get("npn_decompiler") and not is_huge:
                npn_js = work_dir / "alg_npn_r1.json"
                npn_out = work_dir / "alg_npn_r1.blif"
                npn_cmd = [
                    str(tools["npn_decompiler"]),
                    "--in", str(work_path),
                    "--json-out", str(npn_js),
                    "--quiet",
                ]
                if mode == "depth":
                    npn_cmd.extend([
                        "--rewrite", "--mode", "depth", "--waves", "4", "--out", str(npn_out)
                    ])
                rc, _, ws = run_cmd_safe(npn_cmd, cwd=REPO_ROOT, env=child_env, timeout=25)
                if rc == 0 and npn_js.is_file():
                    try:
                        jd = json.loads(npn_js.read_text())
                        alg_decompile_summary = {
                            "n_chains": jd.get("n_chains", 0),
                            "widths": jd.get("widths", [])[:8],
                            "total_polarity_flips": jd.get("total_polarity_flips", 0),
                            "unique_npn_classes": jd.get("npn_summary", {}).get("unique_npn_classes", 0),
                            "scan_ms": jd.get("scan_ms", 0.0),
                            "swapped_chains": jd.get("rewrite", {}).get("swapped_chains", 0),
                        }
                        if mode == "depth" and npn_out.is_file() and jd.get("rewrite", {}).get("swapped_chains", 0) > 0:
                            st = lut6_stats(abc_bin, npn_out)
                            register_variant(
                                npn_out, st, rnd, "Alg_NPN_Radix3", ws,
                                note=f"chains={jd.get('n_chains', 0)} swapped={jd['rewrite']['swapped_chains']}",
                            )
                    except Exception:
                        pass

            # 0b. Tension Heatmap + Boolean ZH / Z/8Z Phase-Gadget Cancellation
            if tools.get("zh_phase") and not is_huge:
                zh_passes = 2 if rnd == 1 else 1
                for zp in range(zh_passes):
                    hm_tsv = work_dir / f"alg_hm_r{rnd}_p{zp}.tsv"
                    zh_out = work_dir / f"alg_zh_r{rnd}_p{zp}.blif"
                    zh_js = work_dir / f"alg_zh_r{rnd}_p{zp}.json"
                    use_hm = False
                    if tools.get("tension_heatmap"):
                        rc_h, _, _ = run_cmd_safe(
                            [
                                str(tools["tension_heatmap"]),
                                "--in", str(work_path),
                                "--min-m", "3", "--max-m", "6",
                                "--max-i", "10", "--max-o", "2",
                                "--top-k", "300",
                                "--threads", str(t_lim),
                                "--seed", str(seed + rnd * 31 + zp * 7),
                                "--out", str(hm_tsv),
                            ],
                            cwd=REPO_ROOT, env=child_env, timeout=15,
                        )
                        use_hm = (rc_h == 0 and hm_tsv.is_file())
                    zh_cmd = [
                        str(tools["zh_phase"]),
                        "--in", str(work_path),
                        "--out", str(zh_out),
                        "--mode", mode,
                        "--threads", str(t_lim),
                        "--json-stats", str(zh_js),
                        "--quiet",
                    ]
                    if use_hm:
                        zh_cmd.extend(["--heatmap", str(hm_tsv)])
                    rc_z, _, ws_z = run_cmd_safe(zh_cmd, cwd=REPO_ROOT, env=child_env, timeout=30)
                    accepted_zh = 0
                    if rc_z == 0 and zh_out.is_file():
                        note_z = ""
                        if zh_js.is_file():
                            try:
                                jz = json.loads(zh_js.read_text())
                                accepted_zh = int(jz.get("accepted", 0))
                                note_z = f"acc={accepted_zh} dc_annih={jz.get('dc_annih_pct', 0.0):.1f}%"
                            except Exception:
                                pass
                        st = lut6_stats(abc_bin, zh_out)
                        b_z, w_z = register_variant(zh_out, st, rnd, f"Alg_ZH_p{zp}", ws_z, note=note_z)
                        if not (b_z or w_z) or accepted_zh < 4:
                            break
                    else:
                        break

            # 0c. Native XOR-Preserving XAG -> LUT-6 Direct Cut Remapper (Round 1)
            if rnd == 1 and tools.get("xag_mapper") and work_st[0] <= 8000:
                xag_out = work_dir / "alg_xag_r1.blif"
                xag_js = work_dir / "alg_xag_r1.json"
                xmode = "depth" if mode == "depth" else "area"
                xag_cmd = [
                    str(tools["xag_mapper"]),
                    "--in", str(work_path),
                    "--out", str(xag_out),
                    "--mode", xmode,
                    "--json-stats", str(xag_js),
                    "--quiet",
                ]
                rc_x, _, ws_x = run_cmd_safe(
                    xag_cmd,
                    cwd=REPO_ROOT, env=child_env, timeout=25,
                )
                if rc_x == 0 and xag_out.is_file():
                    st = lut6_stats(abc_bin, xag_out)
                    register_variant(xag_out, st, rnd, "Alg_XAG_Map", ws_x, note=f"mode={xmode}")

        for rnd in range(1, rounds + 1):
            round_start_best = best_st
            round_start_work = work_st
            log(f"--- Round {rnd}/{rounds} | best={best_st} | work={work_st} ---")

            if enable_algebraic:
                run_algebraic_frontend(rnd)

            # Stage 1: Unified Move 35 + Move 36A-D + Zero-SAT 35B_P_EXACT
            run_m35_unified(rnd)

            if is_huge:
                break

            # Stage 2: Structural Edge-to-LUT Converters (ABC mfs2/lutpack, Move 31-34, E-graph, GNN v10)
            s2_changed = False

            abc_out1 = work_dir / f"abc_mfs2_r{rnd}.blif"
            rc, _, ws = run_cmd_safe(
                [str(abc_bin), "-q", f"read_blif {work_path}; mfs2 -W 4 -M 500; write_blif {abc_out1}"],
                cwd=REPO_ROOT,
                env=child_env,
                timeout=45,
            )
            if rc == 0 and abc_out1.is_file():
                st = lut6_stats(abc_bin, abc_out1)
                b, w = register_variant(abc_out1, st, rnd, "ABC_mfs2", ws)
                s2_changed = s2_changed or b or w

            abc_out2 = work_dir / f"abc_lutpack_r{rnd}.blif"
            lp_cmd = (
                "lutpack -z; mfs2 -W 4 -M 500"
                if mode == "depth"
                else "lutpack -N 6; mfs2 -W 4 -M 500"
            )
            rc, _, ws = run_cmd_safe(
                [str(abc_bin), "-q", f"read_blif {work_path}; {lp_cmd}; write_blif {abc_out2}"],
                cwd=REPO_ROOT,
                env=child_env,
                timeout=45,
            )
            if rc == 0 and abc_out2.is_file():
                st = lut6_stats(abc_bin, abc_out2)
                b, w = register_variant(abc_out2, st, rnd, "ABC_lutpack_mfs2", ws)
                s2_changed = s2_changed or b or w

            c11_stages: List[Tuple[str, List[str], int]] = []
            if tools["move31"]:
                c11_stages.append((
                    "Move31_SDC_ODC",
                    [str(tools["move31"]), "--in", "{IN}", "--out", "{OUT}", "--mode", mode, "--rounds", "2"],
                    35,
                ))
            if tools["move33"]:
                c11_stages.append((
                    "Move33_Peel",
                    [str(tools["move33"]), "--in", "{IN}", "--out", "{OUT}", "--mode", mode, "--rounds", "2"],
                    35,
                ))
            if tools["move34"]:
                c11_stages.append((
                    "Move34_Triple",
                    [str(tools["move34"]), "--in", "{IN}", "--out", "{OUT}", "--mode", mode, "--rounds", "2"],
                    30,
                ))
            if tools["move32"]:
                c11_stages.append((
                    "Move32_Brot",
                    [str(tools["move32"]), "--in", "{IN}", "--out", "{OUT}", "--mode", mode, "--rounds", "2"],
                    30,
                ))
            if tools["egraph"] and not is_large:
                c11_stages.append((
                    "Egraph_LUT6",
                    [str(tools["egraph"]), "--in", "{IN}", "--out", "{OUT}", "--iters", "2", "--mode", mode],
                    25,
                ))
            if tools["gnn_v10"] and tools["gnn_v10_weights"]:
                gnn_cmd = [
                    str(tools["gnn_v10"]),
                    "--play",
                    str(tools["gnn_v10_weights"]),
                    "{IN}",
                    "{OUT}",
                    "--rounds",
                    "3",
                    "--seed",
                    str(seed + rnd * 19),
                ]
                if mode == "depth":
                    gnn_cmd.append("--depth")
                c11_stages.append(("GNN_v10", gnn_cmd, 30))

            for mlabel, mcmd_tpl, mto in c11_stages:
                out_cand = work_dir / f"{mlabel}_r{rnd}.blif"
                mcmd = [
                    str(work_path) if x == "{IN}" else (str(out_cand) if x == "{OUT}" else x)
                    for x in mcmd_tpl
                ]
                rc, _, ws = run_cmd_safe(mcmd, cwd=REPO_ROOT, env=child_env, timeout=mto)
                if rc == 0 and out_cand.is_file():
                    st = lut6_stats(abc_bin, out_cand)
                    b, w = register_variant(out_cand, st, rnd, mlabel, ws)
                    s2_changed = s2_changed or b or w

            if s2_changed:
                run_m35_unified(rnd, label_suffix="_postS2")

            # Stage 3: Closed-Loop CMSA Choice Fusion (`tool/cmsa_depth_fusion.py`)
            if enable_cmsa and tools["cmsa"] and py_exe is not None:
                extras: List[str] = []
                seen_ep = {best_path.resolve()}
                for ep in reversed(extra_pool):
                    rp = ep.resolve()
                    if rp not in seen_ep and ep.is_file():
                        extras.append(str(ep))
                        seen_ep.add(rp)
                    if len(extras) >= 4:
                        break

                cmsa_out = work_dir / f"cmsa_r{rnd}.blif"
                if not is_med:
                    c_iters, c_batch, c_time, c_to = 2, 4, 10, 60
                elif best_st[0] <= 2000:
                    c_iters, c_batch, c_time, c_to = 2, 3, 12, 85
                elif not is_large:
                    c_iters, c_batch, c_time, c_to = 1, 3, 12, 80
                else:
                    c_iters, c_batch, c_time, c_to = 1, 2, 14, 85

                cmsa_cmd = [
                    str(py_exe),
                    "-u",
                    str(tools["cmsa"]),
                    "--in",
                    str(best_path),
                    "--out",
                    str(cmsa_out),
                    "--mode",
                    mode,
                    "--iters",
                    str(c_iters),
                    "--batch",
                    str(c_batch),
                    "--time",
                    str(c_time),
                    "--workers",
                    str(threads),
                    "--seed",
                    str(seed + rnd * 41),
                ]
                if mode == "depth":
                    cmsa_cmd.extend(["--max-lev", str(depth_cap)])
                    if not is_med and rnd == 1:
                        cmsa_cmd.append("--try-depth-drop")
                if extras:
                    cmsa_cmd.append("--extra")
                    cmsa_cmd.extend(extras)

                rc, out_txt, ws = run_cmd_safe(cmsa_cmd, cwd=REPO_ROOT, env=child_env, timeout=c_to)
                if rc == 0 and cmsa_out.is_file():
                    st = lut6_stats(abc_bin, cmsa_out)
                    b, _ = register_variant(
                        cmsa_out, st, rnd, "CMSA", ws, note=f"extras={len(extras)}"
                    )
                    if b:
                        run_m35_unified(rnd, label_suffix="_postCMSA")
                elif "No module named 'ortools'" in out_txt:
                    log(f"  [R{rnd} CMSA] skipped (ortools not installed in {py_exe})")
                else:
                    log(f"  [R{rnd} CMSA] rc={rc} [{ws:.2f}s]")

            if best_st != round_start_best:
                shutil.copy2(best_path, work_path)
                work_st = best_st
            elif work_st == round_start_work:
                log(f"  [Round {rnd}] Fixed point reached; stopping early.")
                break

        outp.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_path, outp)

    final_st = lut6_stats(abc_bin, outp)
    if final_st is None:
        raise RuntimeError(f"Failed to read final output BLIF stats: {outp}")

    if mode == "depth" and final_st[2] > depth_cap:
        raise RuntimeError(f"Depth guard violated: {depth_cap}L -> {final_st[2]}L")

    mono_cec: Optional[bool] = None
    if verify:
        mono_to = 600 if is_large else 240
        mono_cec = cec_pass(abc_bin, orig_ref, outp, timeout=mono_to)
        log(f"[STACK VERIFY] Stock ABC cec -n: {'PASS' if mono_cec else 'FAIL'}")
        if not mono_cec:
            raise RuntimeError(f"Monolithic Stock ABC cec -n FAILED: {orig_ref} vs {outp}")

    wall_s = round(time.monotonic() - t_all0, 3)
    log(
        f"[STACK/{mode}] OUT={outp.name} | {start_st[0]}/{start_st[2]}L({start_st[1]}e) -> "
        f"{final_st[0]}/{final_st[2]}L({final_st[1]}e) | "
        f"dLUT={final_st[0]-start_st[0]:+d} dLev={final_st[2]-start_st[2]:+d} "
        f"dEdge={final_st[1]-start_st[1]:+d} | {wall_s:.2f}s"
    )

    return {
        "in_path": str(inp),
        "out_path": str(outp),
        "ref_path": str(orig_ref),
        "mode": mode,
        "rounds": rounds,
        "threads": threads,
        "in_stats": list(start_st),
        "out_stats": list(final_st),
        "d_lut": final_st[0] - start_st[0],
        "d_edge": final_st[1] - start_st[1],
        "d_lev": final_st[2] - start_st[2],
        "monolithic_cec": mono_cec,
        "m35_rule_totals": m35_rule_totals,
        "m35_kset_rehashes": m35_kset_rehashes,
        "algebraic_enabled": enable_algebraic,
        "algebraic_decompile": alg_decompile_summary,
        "discovered_tools": {k: (str(v) if v is not None else None) for k, v in tools.items()},
        "stage_events": stage_events,
        "wall_s": wall_s,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Freefall Cross-Stacking Optimization Driver"
    )
    ap.add_argument("--in", dest="inp", required=True, help="Input LUT-6 BLIF file")
    ap.add_argument("--out", dest="outp", required=True, help="Output LUT-6 BLIF file")
    ap.add_argument(
        "--mode",
        choices=["size", "depth"],
        default="size",
        help="Optimization objective (default: size)",
    )
    ap.add_argument("--rounds", type=int, default=2, help="Outer cross-stacking rounds (default: 2)")
    ap.add_argument("--threads", type=int, default=4, help="Max worker threads (default: 4)")
    ap.add_argument(
        "--verify",
        action="store_true",
        help="Verify final output with monolithic Stock ABC cec -n",
    )
    ap.add_argument(
        "--ref",
        default=None,
        help="Optional untouched reference BLIF for equivalence verification (default: --in)",
    )
    ap.add_argument(
        "--extra",
        nargs="*",
        default=[],
        help="Extra equivalent BLIF seeds for CMSA choice fusion",
    )
    ap.add_argument(
        "--max-passes",
        type=int,
        default=20,
        help="Max outer passes for move35_36_unified_c11 (default: 20)",
    )
    ap.add_argument("--no-cmsa", action="store_true", help="Skip CMSA choice fusion stage")
    ap.add_argument("--seed", type=int, default=202600, help="Deterministic RNG seed")
    ap.add_argument(
        "--algebraic",
        action="store_true",
        help="Enable algebraic C11/C++ frontend stages (NPN/Unate Radix-3, ZH Phase-Cancel, XAG Map)",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="Enable zero-regression dual-arm stack with Move 37 (Catalyzed XAG-CFDC)",
    )
    ap.add_argument("--json-out", default=None, help="Optional JSON summary output path")
    ap.add_argument("--quiet", action="store_true", help="Suppress stage progress output")
    args = ap.parse_args()

    try:
        res = run_stack(
            inp=Path(args.inp).resolve(),
            outp=Path(args.outp).resolve(),
            mode=args.mode,
            rounds=args.rounds,
            threads=args.threads,
            verify=args.verify,
            ref_path=Path(args.ref).resolve() if args.ref else None,
            extra_seeds=[Path(p).resolve() for p in args.extra],
            enable_cmsa=not args.no_cmsa,
            max_passes=args.max_passes,
            seed=args.seed,
            quiet=args.quiet,
            enable_algebraic=args.algebraic,
            enable_full=args.full,
        )
    except Exception as exc:
        print(f"[STACK ERROR] {exc}", file=sys.stderr, flush=True)
        return 2

    if args.json_out:
        jp = Path(args.json_out)
        jp.parent.mkdir(parents=True, exist_ok=True)
        jp.write_text(json.dumps(res, indent=2) + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
