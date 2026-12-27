# Freefall — Escaping Local Minima in Large-Scale `LUT-6` Synthesis via Neural-Guided Neutral Moves, Exact Collapse, and Semantic Choice-Graph Merging

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25644807.svg)](https://doi.org/10.5281/zenodo.25644807)

> **20 Formally Certified `#1` EPFL 2027 Contest Records — `−27,962` LUT-6s below pre-Freefall `2027` open-PR baselines (`PR #159` adds `−8` LUT-6s and `−14` levels beyond `PR #157/#158`, reclaiming `mem_ctrl` Size `#1 OVERALL` at `1,530/19L`), `100%` Stock Berkeley ABC `cec -n` / GIA `&cec` Verified, Zero Depth Regressions!**

> **Research Preview — Not Vetted for Production Use:** Freefall is an unrefereed research preview. Every netlist in `results/certified_records/` is independently verified via Stock Berkeley ABC (`cec -n` / `&cec`), but users should always formally verify outputs on new circuits.

**Technical Note & Paper (`v6.0.0` Zenodo Release):** Read [**`paper/paper.pdf`**](paper/paper.pdf) ([LaTeX source](paper/paper.tex)) — an intuitive-to-formal introduction to Freefall (Harvesters, Moves, Metrics, `GNN-10.2 + Policy-4H`, Convex Hot-Window Surgery, anchored `{XOR, AND, NOT, MUX}` E-Graph extraction, annotated widget catalog with prior-art attribution, and verified results). *(Quick Markdown overview also in [WRITEUP.md](WRITEUP.md).)*

---

## 1. Repository Layout

```text
freefall/
├── paper/              # Technical note & research preview (paper.tex + compiled paper.pdf)
├── tool/               # Runtime optimizer: 24 active native C11/C++20 engines (tool/src/),
│   │                   #   unified CLI (freefall.py), cross-stacking driver (stack_driver.py),
│   │                   #   Wave 9, Hot-Window v3, E-Graph, &fraig + CP-SAT mergers, & verify/
├── weights/            # Checked-in pre-trained weights (404 KB active) + MANIFEST.md
├── training/           # TD(gamma=0.85) rollout collector, 4-head causal trainer & splits.json
├── tests/              # Fast automated soundness & depth-guard suite (make test) + fixtures/
├── results/            # 20 formally certified #1 BLIF records, scoreboard.csv & fetch_epfl.sh
├── docs/               # Theory, move audit, and research roadmap
└── archive/            # Historical v1–v5 engines, legacy weights & audited negative results
```

---

## 2. Quick Start, Testing & Verification

```bash
# Build all 24 active native C11/C++20 engines into bin/ (requires cc and C++20 c++)
make clean && make -j4

# Run fast built-in engine self-tests (Move 37, XAG mapper, ZH phase-cancel, NPN/Radix-3)
make selftest

# Run the automated Stock ABC cec -n + depth-guard soundness suite (184 checks across all engines)
make test

# Audit all 20 formally certified #1 contest netlists in results/certified_records/
make audit

# Run Freefall on any LUT-6 BLIF
python3 tool/freefall.py --in circuit.blif --out opt.blif --mode size --profile full --workers 4 --verify
python3 tool/freefall.py --in circuit.blif --out opt.blif --mode size --profile drain --verify
python3 tool/freefall.py --in circuit.blif --out opt.blif --mode depth --profile algebraic --workers 4 --verify
python3 tool/freefall.py --in circuit.blif --out opt.blif --mode depth --profile cmsa --workers 4 --verify
python3 tool/freefall.py --in large.blif   --out opt.blif --mode size --profile lns --workers 4 --verify
python3 tool/freefall.py --in giant.blif   --out opt.blif --mode depth --profile giant --workers 4
```

### CLI Profiles (`tool/freefall.py --profile <name>`)

| Profile | Best For | What It Runs | Extra Deps |
| :--- | :--- | :--- | :---: |
| **`full`** | Default best-effort LUT-6 optimization (small–medium circuits, `<= 12k` LUTs) | Zero-regression dual-arm stack running both `stack` and `algebraic` in parallel, followed by post-M35 `move37` polish + Stock ABC `cec -n` best-of gating | `ortools` *(optional; pass `--no-cmsa` to skip)* |
| **`stack`** | Fast cross-stacking optimization without algebraic frontend | Alternates unified `Move 35/36` with Stock ABC (`mfs2`/`lutpack`), Moves 31–34, LUT-6 E-Graph, `GNN v10`, and closed-loop CMSA choice fusion | `ortools` *(optional with `--no-cmsa`)* |
| **`algebraic`** | XOR-heavy, arithmetic, and carry-chain circuits | Adds the native C11/C++20 algebraic frontend (`npn_unate_decompiler_c11` Radix-3 swap, `tension_heatmap_c11` + `zh_phase_cancel_c11`, and `xag_lut6_mapper_c11`) ahead of `stack` | `ortools` *(optional with `--no-cmsa`)* |
| **`drain`** | Ultra-fast deterministic `O(N)` cleanup pass (any circuit size) | Fixed-point cascade of pure-C11 exact harvesters (`move35_36_unified_c11`, `move33`, `move25..34`, `etg_cat0`, `level_breaker_v7`) | None |
| **`move37`** | Standalone post-`drain` local-minima escape (`<= 12k` LUTs) | Convex-window catalyzed XAG-CFDC + joint Ashenhurst-Curtis algebraic divisor rewriter (`move37_catalyzed_xag_c11`) with exhaustive `2^I` verification | None |
| **`zh-phase`** | Standalone spectral & phase-gadget cleanup | `tension_heatmap_c11` convex-window scoring paired with `zh_phase_cancel_c11` Boolean ZH / Z/8Z don't-care phase-gadget cancellation | None |
| **`wave`** | Plateau-breaking neural + evolutionary search (`<= 5k` LUTs) | Wave 9 search (`GNN-10.2 + Policy-4H`, `Move 8` fission, `Move 15`, `Move 32 v3`, `3x3 MAP-Elites` + CC-crossover) | None |
| **`egraph`** | Local algebraic/Boolean rewriting on small/medium cones | Anchored `{XOR, AND, NOT, MUX}` equality-saturation E-Graph window optimizer (`egraph_lut6_c11`) | None |
| **`merge`** | Combining 2+ equivalent BLIF variants into one smaller netlist | Semantic `&fraig` equivalence-class choice-graph merger with exact OR-Tools CP-SAT cover extraction (`--extra v1.blif v2.blif`) | `ortools` |
| **`cmsa`** | Depth-constrained and size fusion via adaptive choice archive | Closed-loop Construct-Merge-Solve-Adapt (`cmsa_depth_fusion.py`) with exact `[a_min, r_max]` timing domain collapse and choice aging | `ortools` |
| **`lns`** | Medium-to-large circuits (`3.8k–15k+` LUTs) | Convex hot-window hierarchical `&fraig` + CP-SAT Large Neighborhood Search (`window_cpsat_lns.py`) | `ortools` |
| **`slice`** | Deep arithmetic & tight depth-constrained circuits | Timing-constrained generalized convex slicer (`convex_slicer.py`) with `level`/`dfs`/`critical` slices, Stock ABC `read_blif -n` arrival/required propagation, and boundary-pinned LUT + AIG-cut CP-SAT | `ortools` |
| **`aig-merge`** | Synthesizing hybrid LUT-6 cuts across multiple equivalent variants | AIG choice-graph cross-variant `K=6` cut enumeration + warm-start CP-SAT extraction (`aig_choice_k6_cpsat.py`) | `ortools` |
| **`giant`** | Very large netlists (`50k–6M+` LUTs) | Backward-first convex hot-window surgery (`hot_window_surgery.py`) scaling linearly to multi-million-LUT circuits | None |

*(Optional: `make legacy` builds the 30 historical `v1–v5` engines into `bin/archive/`. Profiles requiring `ortools` need `pip install ortools`; `--profile stack`, `algebraic`, and `full` run cleanly without `ortools` when `--no-cmsa` is passed.)*

---

## 3. Formally Certified `#1` Contest Leaderboard (`PR #156` / `PR #157` / `PR #159`)

Every netlist in `results/certified_records/` matches its exact Stock Berkeley ABC `read_blif <f>; &get -m; &ps` score (verified `20/20` by `make audit`; machine-readable in [results/scoreboard.csv](results/scoreboard.csv)) and is formally proved equivalent to its baseline via Stock ABC `cec -n` or transitive `c4`-first AIMD GIA `&cec`.

### Depth Tracks (12 `#1` Tracks — All `dLev = 0`)

| Track | Levels | Pre-Freefall Base | `v6.0` (`PR #156`) | **`v6.2` Certified** | `Δ vs v6.0` | `Δ vs Base` | Verified File |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`twentythree_depth`** | 9L | 335,809 | 328,841 | **328,841** | 0 | **−6,968** | `twentythree_depth_328841lut_9lev.blif` |
| **`twenty_depth`** | 9L | 294,480 | 288,103 | **288,103** | 0 | **−6,377** | `twenty_depth_288103lut_9lev.blif` |
| **`sixteen_depth`** | 9L | 274,159 | 267,953 | **267,953** | 0 | **−6,206** | `sixteen_depth_267953lut_9lev.blif` |
| **`sqrt_depth`** | 32L | 153,428 | 150,570 | **150,570** | 0 | **−2,858** | `sqrt_depth_150570lut_32lev.blif` |
| **`hyp_depth`** | 59L | 284,461 | 282,526 | **282,526** | 0 | **−1,935** | `hyp_depth_282526lut_59lev.blif` |
| **`sin_depth`** | 8L | 557,972 | 557,527 | **557,527** | 0 | **−445** | `sin_depth_557527lut_8lev.blif` |
| **`div_depth`** | 45L | 15,909 | 15,054 | **15,054** | 0 | **−855** | `div_depth_15054lut_45lev.blif` |
| **`log2_depth`** | 16L | 10,724 | 10,604 | **10,604** | 0 | **−120** | `log2_depth_10604lut_16lev.blif` |
| **`multiplier_depth`** | 9L | 4,688 | 4,652 | **4,650** | **−2** | **−38** | `multiplier_depth_4650lut_9lev.blif` |
| **`square_depth`** | 8L | 2,924 | 2,908 | **2,905** | **−3** | **−19** | `square_depth_2905lut_8lev.blif` |
| **`mem_ctrl_depth`** | 5L | 1,603 (`#155`: 1,594) | 1,602 | **1,591** | **−11 (`−3` vs `#155`)** | **−12** | `mem_ctrl_depth_1591lut_5lev.blif` |
| **`max_depth`** | 5L | 942 (`PR #155`) | — | **934** | **−8 (vs `#155`)** | **−8** | `max_depth_934lut_5lev.blif` |
| **Depth Subtotal (12)** | — | — | — | — | **−16 (`−16` vs `#155/#156`)** | **−25,841** | — |

### Size Tracks (8 `#1` Tracks — All `Stock ABC cec -n` / `&cec PASS`)

| Track | Pre-Freefall Base | `v6.0` (`PR #156`) | **Latest Certified** | `Δ vs v6.0` | `Δ vs Base` | Verified File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`sixteen_size`** | 10,589 | 9,930 / 197L | **9,925 / 199L** | **−5** | **−664** | `sixteen_size_9925lut_199lev.blif` |
| **`twenty_size`** | 10,248 | 9,624 / 175L | **9,623 / 175L** | **−1** | **−625** | `twenty_size_9623lut_175lev.blif` |
| **`twentythree_size`** | 10,232 | 9,639 / 169L | **9,638 / 169L** | **−1** | **−594** | `twentythree_size_9638lut_169lev.blif` |
| **`voter_size`** | 980 / 10L | 936 / 28L | **936 / 27L** | **−1L tiebreak** | **−44** | `voter_size_936lut_27lev.blif` |
| **`multiplier_size`** | 3,055 | 3,021 / 124L | **3,012 / 124L** *(PR #159)* | **−9 (`−2` vs `#157`)** | **−43** | `multiplier_size_3012lut_124lev.blif` |
| **`square_size`** | 1,790 | 1,755 / 103L | **1,747 / 101L** *(PR #159)* | **−8 (`−6, −13L` vs `#157`)** | **−43** | `square_size_1747lut_101lev.blif` |
| **`mem_ctrl_size`** | 1,545 (`#158`: 1,530/20L) | 1,545 / 18L | **1,530 / 19L** *(PR #159)* | **−15 (`−1L, −159e` vs `#158`)** | **−15** | `mem_ctrl_size_1530lut_19lev.blif` |
| **`hyp_size`** | 21,750 | 21,657 / 8,259L | **21,657 / 8,259L** | 0 | **−93** | `hyp_size_21657lut_8259lev.blif` |
| **Size Subtotal (8)** | — | — | — | **−39 (`−8, −14L` vs `#157/#158`)** | **−2,121** | — |
| **GRAND TOTAL (20 `#1`s)** | — | — | — | **−41 vs `#155/#156` (`−8, −14L` vs `#157/#158`)** | **−27,962** | **3 records improved in `PR #159`** |

---

## 4. Performance, 5-Minute Anytime Trajectories & Scaling (Summary from `paper/paper.pdf`)

- **Off-the-Shelf Synthesizers (`18/18` Stock `ABC cec -n PASS`):** On freshly synthesized EPFL circuits, Freefall `v6.0` reduces LUT-6 count by an average of **−21.4%** beyond **`Yosys 0.72+34`** (`synth -flatten; abc -lut 6; opt_clean`, `5/5` benchmarks) and **−19.9%** beyond heavy **Stock Berkeley `ABC 1.01`** (`resyn2; dch; if -K 6 -a; mfs2; resyn2×2; if -K 6 -a; mfs2; lutpack`, `9/9` Size benchmarks; **−30.5%** on `voter`, **−26.0%** on `sqrt`, **−24.1%** on `square`) in `13s–6.5 min`.
- **Official `2026` EPFL Winning Models (5-Minute Budget, `14/14` Verified):** On SAT-exact `eSLIM` `2026` Size champions, exact Harvesters alone nearly stall (`−16` LUTs across 8 tracks), whereas Phase 2 unlocks **`−78` LUTs (`4.9×`)** and `−231` levels (`100% cec -n PASS`). On verified `2026` Depth champions (strict `dLev = 0`), Freefall cuts **`−518` LUTs (`−8.12%`)** on `multiplier_depth_2026` (`cec -n` in `6.1s`), **`−619` LUTs (`−6.59%`)** on `log2_depth_2026` (`cec -n` in `31.7s`), and **`−4,597` LUT-6s at `10L`** on `666,529`-LUT `sin_depth_2026` (`&cec PASS`).
- **Controlled Online Random-vs-Neural Ablation (`8/8` `eSLIM` `2026` Size Champions, `100% cec -n PASS`):** Under the identical `300s` budget and identical plateau-escape operators (Anchored E-Graph, neutral Moves, `Move 8` Fission), untrained random GNN targeting cuts `−45` LUTs (`−29` beyond Drain, `−166L`, `1,321s`), whereas trained **`GNN-10.2 + Policy-4H`** cuts **`−78` LUTs (`−62` beyond Drain = `2.14×` pure neural lift, `−231L`, `1,191s`)**—matching or beating random on `8/8` circuits in both LUT count and logic depth while running `9.8%` faster.
- **Single Apple M5 Max Core $O(N)$ Scaling Through `6.66M` LUT-6s:** On the raw `>10M`-gate EPFL MtM `if -K 6` netlists (`sixteen` `4.48M`, `twenty` `5.93M`, `twentythree` `6.66M` LUTs / `34.2M` edges), fast C11 Harvesters (`Move 33`, `Move 26 v2`, `Move 32 v3`) sustain constant **`283k–459k LUTs/s`** on a single Apple M5 Max core (`−118,085` LUTs in `4.75 min` on `4.48M`-LUT `sixteen`).

---

## 5. Engine Highlights

### New Native C11/C++20 Rewrite & Algebraic Widgets (`PR #159`)

- **Unified `O(N)` Local Rewriter (`tool/src/move35_36_unified_c11.c`):** Single-binary fixed-point C11 engine combining 10 zero-SAT rewrite rules (`Move 35D0/35A–D`, `Move 36A–D`, and zero-SAT `35B_P_EXACT` 1-/2-level local tautology patched CFDC with odd-cycle pruning and dynamic `KeySet` rehashing).
- **Catalyzed XAG-CFDC & Joint Algebraic Divisor Rewriter (`tool/src/move37_catalyzed_xag_c11.c`, `--profile move37`):** Windowed C11 rewriter (`I <= 12`) targeting post-Move-35 plateaus via linear-kernel XOR catalysis, `fo >= 2` LUT-wall XAG peeling, Ashenhurst-Curtis shared-bound-set catalysts, and Shannon/Davio arrival breaking, with exhaustive `2^I` verification before commit.
- **XOR-Preserving XAG/DAG-to-LUT-6 Mapper (`tool/src/xag_lut6_mapper_c11.c`):** Direct BLIF-to-LUT-6 cut mapper that avoids `strash` XOR2 expansion, exploring Huffman XOR trees and cross-layer global Paar linear CSE followed by `K=6` priority-cut DP and compaction.
- **Boolean ZH / Z/8Z Phase-Gadget Cancellation & Spectral Window Scorer (`tool/src/zh_phase_cancel_c11.cpp`, `tool/src/tension_heatmap_c11.c`, `--profile zh-phase`):** Multithreaded `O(N)` FWHT (`S_walsh_pg`) + 64-bit Witsenhausen cut-entropy (`E_cut_64b`) window scorer paired with C++20 local SDC/ODC phase-gadget annihilation and gflow / bipartite Ashenhurst-Curtis / parity-peel LUT-6 re-extraction.
- **Exact 6-Input NPN Canonicalizer & Cofactor-Unateness Radix-3 Rewriter (`tool/src/npn_unate_decompiler_c11.c`):** Exact 6-input NPN canonicalization, polarity-invariant cofactor-unateness ripple-carry/comparator chain recovery, and optional `(G_i, P_i)` Radix-3 / Radix-3-BK logarithmic-depth prefix-tree rewriting.
- **Zero-Regression Cross-Stacking Driver (`tool/stack_driver.py`, `--profile stack | algebraic | full`):** Orchestrates the new C11/C++20 widgets alongside Stock ABC, Moves 31–34, E-Graph, `GNN v10`, and CMSA with parallel dual-arm execution (`--full`) and strict Stock ABC `cec -n` gating (delivering `PR #159`: `mem_ctrl_size 1,530/19L`, `square_size 1,747/101L`, `multiplier_size 3,012/124L`).

### Choice-Graph & CP-SAT Merging Suite (`v6.1` / `v6.2`)

Building directly on the multi-variant `&fraig` + CP-SAT exact-cover netlist merging insight introduced by **Alexandra Perebikovsky & Michiel Kosters (Kvanta, EPFL 2027 `PR #155`)**, Freefall `v6.1`–`v6.2` integrates four complementary choice-graph engines natively with Freefall's neural and algebraic variant generators:

- **Semantic Choice-Graph Merger (`tool/fraig_merger.py`, `--profile merge`, `v6.1`):** Bottom-up structural-hash deduplication, chunked parallel Stock `ABC` `&fraig` equivalence proving, and zero-inverter polarity-absorbing OR-Tools CP-SAT exact-cover extraction (`mem_ctrl_size −1`, `multiplier_size −7`, `square_depth −3`, `multiplier_depth −2`, `square_size −2`).
- **Closed-Loop CMSA + `[a_min, r_max]` Depth-Budget Fusion (`tool/cmsa_depth_fusion.py`, `--profile cmsa`, `v6.2`):** Persistent semantic choice archive with choice aging and generator credit assignment, exact bidirectional `[a_min, r_max]` timing domain collapse (pruning infeasible implementations and skipping redundant level constraints), and Fat-Depth + Slim-Area hybrid variant pools (`max_depth 942 → 934 / 5L`, `mem_ctrl_depth 1,594 → 1,591 / 5L`).
- **Convex Hot-Window Hierarchical CP-SAT LNS (`tool/window_cpsat_lns.py`, `--profile lns`, `v6.2`):** `bwd`-first convex MFFC-closed window extraction with ALNS operator weights and exact per-PI arrival / per-PO required timing bounds, scaling `&fraig` + CP-SAT merging cleanly to `3.8k–15k+` LUT netlists (`sixteen_size −5`, `twenty_size −1`, `twentythree_size −1`).
- **AIG Choice-Graph Cross-Variant $K=6$ Cut CP-SAT (`tool/aig_choice_k6_cpsat.py`, `--profile aig-merge`, `v6.2`):** Auto-compiled C11 AIG choice-graph + cross-variant $K=6$ cut enumeration with Seed #0 warm-start CP-SAT exact extraction, synthesizing brand-new hybrid LUT-6s spanning multiple variants (`voter_size 936/28L → 936/27L`).

### Core Freefall `v6.0` Engines

- **Neural Potential `GNN-10.2` & 98-D 4-Head Causal Policy `Policy-4H` (`tool/src/freefall_gnn_v10.c`, `weights/`):** 66-D MFFC/Peel/Core features (`foArrSp = −0.20` `#1` learned weight), `Wout_max` fanout max-pooling, exact 1-hop `z_pre` incremental cache, `--bounds` global timing sidecar, and 98-D 4-head causal policy hitting **`46.0%` Top-10% (`4.60×` lift) / `77.4%` Top-20% recall** on `90,166` strictly unseen validation nodes.
- **Multi-Fanout ODC Error-Compensating Resubstitution (`tool/src/move15_border_secant_c11.c`, inspired by ATG border-rank secant cancellation):** Monolithically `cec -n` proved sound; delivered **`−70` certified LUT-6s on `sqrt_depth @ 32L`** (`150,640 → 150,570`).
- **True `{XOR, AND, NOT, MUX}` Equality-Saturation E-Graph + Anchored $K=6$ Cut Extraction (`tool/src/egraph_lut6_c11.c`, `tool/egraph_window_opt.py`):** Zero-bloat original-LUT-6-anchored ranking + 64-bit simulation checks; delivered **`−20` certified LUT-6s on `div_depth @ 45L`**, **`−2` on `twenty_size`**, and **`−1` on `sixteen_size`**.
- **Search, QD & Giant Surgery (`tool/wave_search.py`, `tool/hot_window_surgery.py`):** `Move 8` controlled `+1` LUT crystal fission, `Move 32 v3` core-projected bridges, CC Cherry-Picker, `3×3 MAP-Elites` + CC-Crossover, and `bwd`-first Convex Hot-Window Surgery v3 (`3.4×` faster on `557k` `sin_depth`).

See [WRITEUP.md](WRITEUP.md), [weights/MANIFEST.md](weights/MANIFEST.md), [training/README.md](training/README.md), [docs/freefall_move_audit_v5.md](docs/freefall_move_audit_v5.md), and [docs/freefall_v6_roadmap_todo.md](docs/freefall_v6_roadmap_todo.md) for full details.

---

## 6. Citation & License

- **License:** MIT License (see [LICENSE](LICENSE)).
- **Zenodo DOI:** [`10.5281/zenodo.25644807`](https://doi.org/10.5281/zenodo.25644807)
- **Citation:** See [CITATION.cff](CITATION.cff) and [.zenodo.json](.zenodo.json).
- **Portability Note:** All scripts auto-detect `yosys-abc` or `abc` on `$PATH` (override via `ABC_BIN=/path/to/yosys-abc`), and `Makefile` auto-selects `-mcpu=native` (ARM64) or `-march=native` (x86_64).
