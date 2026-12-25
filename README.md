# Freefall — Milestone `v6.0` (Polynomial-Time Exact Algebra, Neural Potential Guidance & Equality Saturation for LUT-6 Networks)

> **19 Formally Certified `#1` EPFL 2027 Contest Records — `−27,757` LUT-6s below baseline (`−607` new certified LUT-6s across `14` tracks since `v5.0`), `100%` Stock Berkeley ABC `cec -n` / GIA `&cec` Verified, Zero Depth Regressions!**

*(See [WRITEUP.md](WRITEUP.md) for the draft technical paper covering the exact discrete collapse algebra, 66-D `GNN-10.2` potential, 98-D 4-head causal policy `Policy-4H`, ATG `Move 15` ODC-secant perturbation, and `{XOR, AND, NOT, MUX}` Equality-Saturation E-Graph $K=6$ extraction.)*

---

## 1. Formally Certified `#1` Contest Leaderboard (`v6.0`)

Every netlist in `netlists/certified_records/` matches its exact Stock Berkeley ABC `read_blif <f>; &get -m; &ps` score (verified `19/19` by `./scripts/audit_milestone.sh`) and is formally proved equivalent to the baseline via Stock ABC `cec -n` or transitive `c4`-first AIMD GIA `&cec`.

### Depth Tracks (11 `#1` Tracks — All `dLev = 0`)

| Track | Levels | Baseline | `v5.0` | **`v6.0` Certified** | `Δ vs v5.0` | `Δ vs Base` | Verified File |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`twentythree_depth`** | 9L | 335,809 | 328,841 | **328,841** | 0 | **−6,968** | `twentythree_depth_328841lut_9lev.blif` |
| **`twenty_depth`** | 9L | 294,480 | 288,103 | **288,103** | 0 | **−6,377** | `twenty_depth_288103lut_9lev.blif` |
| **`sixteen_depth`** | 9L | 274,159 | 267,953 | **267,953** | 0 | **−6,206** | `sixteen_depth_267953lut_9lev.blif` |
| **`sqrt_depth`** | 32L | 153,428 | 150,730 | **150,570** | **−160** | **−2,858** | `sqrt_depth_150570lut_32lev.blif` |
| **`hyp_depth`** | 59L | 284,461 | 282,885 | **282,668** | **−217** | **−1,793** | `hyp_depth_282668lut_59lev.blif` |
| **`sin_depth`** | 8L | 557,972 | 557,558 | **557,527** | **−31** | **−445** | `sin_depth_557527lut_8lev.blif` |
| **`div_depth`** | 45L | 15,909 | 15,130 | **15,054** | **−76** | **−855** | `div_depth_15054lut_45lev.blif` |
| **`log2_depth`** | 16L | 10,724 | 10,607 | **10,604** | **−3** | **−120** | `log2_depth_10604lut_16lev.blif` |
| **`multiplier_depth`** | 9L | 4,688 | 4,653 | **4,652** | **−1** | **−36** | `multiplier_depth_4652lut_9lev.blif` |
| **`square_depth`** | 8L | 2,924 | 2,909 | **2,908** | **−1** | **−16** | `square_depth_2908lut_8lev.blif` |
| **`mem_ctrl_depth`** | 5L | 1,603 | 1,602 | **1,602** | 0 | **−1** | `mem_ctrl_depth_1602lut_5lev.blif` |
| **Depth Subtotal (11)** | — | — | — | — | **−489** | **−25,675** | — |

### Size Tracks (8 `#1` Tracks — All `Stock ABC cec -n` / `&cec PASS`)

| Track | Baseline | `v5.0` | **`v6.0` Certified** | `Δ vs v5.0` | `Δ vs Base` | Verified File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sixteen_size`** | 10,589 | 9,958 / 189L | **9,930 / 197L** | **−28** | **−659** | `sixteen_size_9930lut_197lev.blif` |
| **`twenty_size`** | 10,248 | 9,646 / 180L | **9,624 / 175L** | **−22 (−5L)** | **−624** | `twenty_size_9624lut_175lev.blif` |
| **`twentythree_size`** | 10,232 | 9,666 / 156L | **9,639 / 169L** | **−27** | **−593** | `twentythree_size_9639lut_169lev.blif` |
| **`voter_size`** | 980 / 10L | 941 / 29L | **936 / 28L** | **−5 (−1L)** | **−44** | `voter_size_936lut_28lev.blif` |
| **`multiplier_size`** | 3,055 | 3,024 / 123L | **3,021 / 124L** | **−3** | **−34** | `multiplier_size_3021lut_124lev.blif` |
| **`square_size`** | 1,790 | 1,757 / 104L | **1,755 / 103L** | **−2 (−1L)** | **−35** | `square_size_1755lut_103lev.blif` |
| **`mem_ctrl_size`** | 1,545 / 19L | 1,545 / 18L | **1,545 / 18L** | 0 | **−1L tiebreak** | `mem_ctrl_size_1545lut_18lev.blif` |
| **`hyp_size`** | 21,750 | 21,688 / 8,257L | **21,657 / 8,259L** | **−31** | **−93** | `hyp_size_21657lut_8259lev.blif` |
| **Size Subtotal (8)** | — | — | — | **−118** | **−2,082** | — |
| **GRAND TOTAL (19 `#1`s)** | — | — | — | **−607** | **−27,757** | **14 tracks beaten since `v5.0`!** |

---

## 2. What's New in Milestone `v6.0` (48 Pure-C11 Binaries in `bin/`)

### A. Neural Potential `GNN-10.2` & 98-D 4-Head Causal Policy `Policy-4H` (`src/alphalut_gnn_v10.c`)
- **66-D MFFC / Peel / Core Features + `Wout_max` Fanout Max-Pooling:** Added `mffcSz, minFoFr, maxFoFr, peelFrc, sibCore, foArrSp` (`foArrSp = −0.20` emerged as the `#1` strongest learned weight!) + exact argmax backprop through `Wout_max` + exact 1-hop `z_pre` incremental cache (`add_1hop_zpre_delta`) + `--bounds` global timing sidecar.
- **Iter-6 `TD(gamma=0.85)` Training (`models/alphalut_gnn_v10_iter6.bin`):** `335` rollout snapshots (`977` pairs with post-drain edge tiebreakers, strict zero-leak circuit-grouped validation; Member 4 reached `60.0%` unseen grouped-val RankAcc).
- **98-D 4-Head Causal Policy `P(u, m)` (`models/alphalut_policy_v10_4h.bin`):** Trained on `480,050` nodes (`90,166` strictly unseen validation nodes) over `[feat[u], h1_mean[u]]`:
  - `Head 0 (Peel/Fission)`: **`44.3%` Top-10% (`4.43×` lift), `74.8%` Top-20% Recall**
  - `Head 1 (Bridge/Diamond)`: **`46.0%` Top-10% (`4.60×` lift), `77.4%` Top-20% Recall**
  - `Head 2 (Ash-fo1)`: **`39.1%` Top-10% (`3.91×` lift), `76.4%` Top-20% Recall**
  - `Head 3 (Rebind)`: `17.0%` Top-10% (`1.70×` lift), `30.3%` Top-20% Recall
- **Controlled `+1` LUT Crystal Fission (`Move 8`):** Collision-safe `fis_%d_%d` fission splitting locked `fo==3` crystals into `fo==2 + fo==1` for downstream collapse.

### B. New Cross-Domain Exact Engines (`T4.5`, `T2.3b`, `T2.4` + Core-Projected `Move 32 v3`)
- **`src/move15_border_secant_c11.c` (`T4.5`):** ATG Boolean Border-Rank / ODC-Secant Perturbation (`u -> u ^ E` absorbed by `fo<=2` parents with `arr`-safe timing guard) + Move 13 crossing midpoint cut. Monolithic `cec -n` proved sound (`div_depth −8` LUTs in `0.74s`); delivered **`−70` certified LUT-6s on `sqrt_depth @ 32L`** (`150,640 → 150,570`)!
- **`src/egraph_lut6_c11.c` + `scripts/egraph_window_opt.py` (`T2.3b`):** True `{XOR, AND, NOT, MUX}` Equality-Saturation E-Graph with $\mathbb{F}_2$ ring bridge, 64-bit simulation assertions, original-LUT-6-anchored acyclic ranking (zero bloat, `5/5` raw sanity `cec -n PASS`), and 4-pass area-flow direct $K=6$ shared-DAG cut extraction. Delivered **`−20` certified LUTs on `div_depth @ 45L`**, **`−2` on `twenty_size`**, and **`−1` on `sixteen_size`**!
- **`src/move32_v3_core_brot_c11.c`:** Private-variable core-projected multi-output bridge CSE (`<=10` core, `<=5` private `uint32_t`).
- **`scripts/barrier_gadget_opt.py` (`T2.4`):** Exact Shannon cofactor barrier gadgetizer audited across `257` barrier windows on 10 frontier tracks (`0` wins — clean negative result vs `+1`-LUT fission & `0`-LUT ODC-secant).

### C. Search, QD Archive & Giant-Circuit Convex Hot-Window Surgery (`scripts/`)
- **`scripts/gen10_v6_wave9.py` & `scripts/gen9_v6_wave8_5.py`:** Fixed ridge-walk & calibrated `Exp3.S` bandit, CC Cherry-Picker, `3×3 MAP-Elites` archive + CC-Crossover, buggy legacy `move30` removed from drains (subsumed by `move31_v2`).
- **`scripts/hot_window_surgery.py`:** `bwd`-first convexity closure (`3.4×` faster on `557k` `sin_depth`), `--bounds` global timing sidecar, `--fission`, and `Move 15` drain (`hyp_size 21,688 → 21,657`, `sin_depth 557,558 → 557,527`, `div_depth 15,062 → 15,054`).

---

## 3. Build & Verification

```bash
# Build all 48 pure-C11 binaries
make clean && make -j4

# Audit all 19 formally certified #1 netlists with Stock Berkeley ABC
./scripts/audit_milestone.sh
```

See [WRITEUP.md](WRITEUP.md), [docs/alphalut_move_audit_v5.md](docs/alphalut_move_audit_v5.md), and [docs/alphalut_v6_roadmap_todo.md](docs/alphalut_v6_roadmap_todo.md) for full theory, move audits, and research logs.
