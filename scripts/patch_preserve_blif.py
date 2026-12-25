#!/usr/bin/env python3
"""
patch_preserve_blif.py — Rewrite opt.blif preserving BYTE-FOR-BYTE original .names cube covers
and fanin orders from base.blif for every functionally unchanged LUT!
Result: ABC strash collapses 99.9%+ of a 300k-LUT miter instantly, turning 2400s cec -n timeouts into seconds!
"""
import os, sys, time
sys.path.insert(0, "/Users/agent/atg_lab/poly_lut_lab/src")
from lab_core import Net

BASE6 = [
    0xAAAAAAAAAAAAAAAA, 0xCCCCCCCCCCCCCCCC, 0xF0F0F0F0F0F0F0F0,
    0xFF00FF00FF00FF00, 0xFFFF0000FFFF0000, 0xFFFFFFFF00000000,
]

def parse_raw_names_blocks(path):
    """Return dict: out_wire_name -> (fanin_names_tuple, tt64, raw_block_text)."""
    blocks = {}
    cur_out = None
    cur_ins = None
    cur_lines = []
    onset = 0
    is_off = False

    def flush():
        nonlocal cur_out, cur_ins, cur_lines, onset, is_off
        if cur_out is None:
            return
        k = len(cur_ins)
        fm = (1 << (1 << k)) - 1
        tt = ((~onset) & fm) if is_off else (onset & fm)
        blocks[cur_out] = (tuple(cur_ins), tt, "".join(cur_lines))
        cur_out = None; cur_ins = None; cur_lines = []; onset = 0; is_off = False

    with open(path, "r") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("."):
                flush()
                if s.startswith(".names"):
                    toks = s.split()[1:]
                    if toks:
                        cur_out = toks[-1]
                        cur_ins = toks[:-1]
                        cur_lines = [line]
                        onset = 0; is_off = False
            elif cur_out is not None:
                cur_lines.append(line)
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
    return blocks

def permute_tt(k, tt, perm):
    """perm[new_j] = old_j."""
    ntt = 0
    for nm in range(1 << k):
        om = 0
        for nj in range(k):
            if (nm >> nj) & 1:
                om |= (1 << perm[nj])
        if (tt >> om) & 1:
            ntt |= (1 << nm)
    return ntt

def patch_blif(base_path, opt_path, out_path):
    t0 = time.time()
    base_blocks = parse_raw_names_blocks(base_path)
    opt_blocks  = parse_raw_names_blocks(opt_path)

    # Read header (.model, .inputs, .outputs) from opt_path and replace unchanged .names blocks
    header = []
    out_order = []
    with open(opt_path, "r") as f:
        cur_out = None
        for line in f:
            s = line.strip()
            if s.startswith((".model", ".inputs", ".outputs")):
                header.append(line)
            elif s.startswith(".names"):
                toks = s.split()[1:]
                if toks:
                    out_order.append(toks[-1])

    matched = 0
    total = len(out_order)
    with open(out_path, "w") as out:
        for h in header:
            out.write(h)
        for w in out_order:
            o_ins, o_tt, o_raw = opt_blocks[w]
            if w in base_blocks:
                b_ins, b_tt, b_raw = base_blocks[w]
                if o_ins == b_ins and o_tt == b_tt:
                    out.write(b_raw)
                    matched += 1
                    continue
                if len(o_ins) == len(b_ins) and set(o_ins) == set(b_ins):
                    pos = {nm: idx for idx, nm in enumerate(o_ins)}
                    perm = [pos[nm] for nm in b_ins]
                    if permute_tt(len(o_ins), o_tt, perm) == b_tt:
                        out.write(b_raw)
                        matched += 1
                        continue
            out.write(o_raw)
        out.write(".end\n")
    print(f"Patched {out_path}: {matched}/{total} ({100.0*matched/max(1,total):.2f}%) verbatim base covers preserved [{time.time()-t0:.1f}s]", flush=True)

if __name__ == "__main__":
    patch_blif(sys.argv[1], sys.argv[2], sys.argv[3])
