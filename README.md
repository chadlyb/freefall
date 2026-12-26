# Freefall — Escaping Local Minima in Large-Scale `LUT-6` Synthesis via Neural-Guided Neutral Moves and Exact Collapse (`v6.0`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25644807.svg)](https://doi.org/10.5281/zenodo.25644807)

> **19 Formally Certified `#1` EPFL 2027 Contest Records — `−27,899` LUT-6s below baseline (`−749` new certified LUT-6s across `14` tracks since `v5.0`), `100%` Stock Berkeley ABC `cec -n` / GIA `&cec` Verified, Zero Depth Regressions!**

> **Research Preview — Not Vetted for Production Use:** Freefall is an unrefereed research preview. Every netlist in `results/certified_records/` is independently verified via Stock Berkeley ABC (`cec -n` / `&cec`), but users should always formally verify outputs on new circuits.

**Technical Note & Paper:** Read [**`paper/paper.pdf`**](paper/paper.pdf) ([LaTeX source](paper/paper.tex)) — an intuitive-to-formal introduction to Freefall (Harvesters, Moves, Metrics, `GNN-10.2 + Policy-4H`, Convex Hot-Window Surgery, anchored `{XOR, AND, NOT, MUX}` E-Graph extraction, annotated widget catalog with prior-art attribution, and verified results). *(Quick Markdown overview also in [WRITEUP.md](WRITEUP.md).)*

---

## 1. Repository Layout

```text
freefall/
├── paper/              # Technical note & research preview (paper.tex + compiled paper.pdf)
├── tool/               # Runtime optimizer: 18 active pure-C11 engines (tool/src/),
│   │                   #   unified CLI (freefall.py), Wave 9, Hot-Window v3, E-Graph, & verify/
├── weights/            # Checked-in pre-trained weights (404 KB active) + MANIFEST.md
├── training/           # TD(gamma=0.85) rollout collector, 4-head causal trainer & splits.json
├── tests/              # Fast automated soundness & depth-guard suite (make test) + fixtures/
├── results/            # 19 formally certified #1 BLIF records, scoreboard.csv & fetch_epfl.sh
├── docs/               # Theory, move audit, and research roadmap
└── archive/            # Historical v1–v5 engines, legacy weights & audited negative results
```

---

## 2. Quick Start, Testing & Verification

```bash
# Build all 18 active production pure-C11 engines into bin/
make clean && make -j4

# Run the automated Stock ABC cec -n + depth-guard soundness suite on all 18 engines
make test

# Audit all 19 formally certified #1 contest netlists in results/certified_records/
make audit

# Run Freefall on any LUT-6 BLIF (profiles: drain | wave | giant | egraph)
python3 tool/freefall.py --in circuit.blif --out opt.blif --mode size --profile drain --verify
python3 tool/freefall.py --in giant.blif --out opt.blif --mode depth --profile giant --workers 4
```

*(Optional: `make legacy` builds the 30 historical `v1–v5` engines into `bin/archive/`.)*

---

## 3. Formally Certified `#1` Contest Leaderboard (`v6.0`)

Every netlist in `results/certified_records/` matches its exact Stock Berkeley ABC `read_blif <f>; &get -m; &ps` score (verified `19/19` by `make audit`; machine-readable in [results/scoreboard.csv](results/scoreboard.csv)) and is formally proved equivalent to the baseline via Stock ABC `cec -n` or transitive `c4`-first AIMD GIA `&cec`.

### Depth Tracks (11 `#1` Tracks — All `dLev = 0`)

| Track | Levels | Baseline | `v5.0` | **`v6.0` Certified** | `Δ vs v5.0` | `Δ vs Base` | Verified File |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`twentythree_depth`** | 9L | 335,809 | 328,841 | **328,841** | 0 | **−6,968** | `twentythree_depth_328841lut_9lev.blif` |
| **`twenty_depth`** | 9L | 294,480 | 288,103 | **288,103** | 0 | **−6,377** | `twenty_depth_288103lut_9lev.blif` |
| **`sixteen_depth`** | 9L | 274,159 | 267,953 | **267,953** | 0 | **−6,206** | `sixteen_depth_267953lut_9lev.blif` |
| **`sqrt_depth`** | 32L | 153,428 | 150,730 | **150,570** | **−160** | **−2,858** | `sqrt_depth_150570lut_32lev.blif` |
| **`hyp_depth`** | 59L | 284,461 | 282,885 | **282,526** | **−359** | **−1,935** | `hyp_depth_282526lut_59lev.blif` |
| **`sin_depth`** | 8L | 557,972 | 557,558 | **557,527** | **−31** | **−445** | `sin_depth_557527lut_8lev.blif` |
| **`div_depth`** | 45L | 15,909 | 15,130 | **15,054** | **−76** | **−855** | `div_depth_15054lut_45lev.blif` |
| **`log2_depth`** | 16L | 10,724 | 10,607 | **10,604** | **−3** | **−120** | `log2_depth_10604lut_16lev.blif` |
| **`multiplier_depth`** | 9L | 4,688 | 4,653 | **4,652** | **−1** | **−36** | `multiplier_depth_4652lut_9lev.blif` |
| **`square_depth`** | 8L | 2,924 | 2,909 | **2,908** | **−1** | **−16** | `square_depth_2908lut_8lev.blif` |
| **`mem_ctrl_depth`** | 5L | 1,603 | 1,602 | **1,602** | 0 | **−1** | `mem_ctrl_depth_1602lut_5lev.blif` |
| **Depth Subtotal (11)** | — | — | — | — | **−631** | **−25,817** | — |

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
| **GRAND TOTAL (19 `#1`s)** | — | — | — | **−749** | **−27,899** | **14 tracks beaten since `v5.0`!** |

---

## 4. Performance, 5-Minute Anytime Trajectories & Scaling (Summary from `paper/paper.pdf`)

- **Off-the-Shelf Synthesizers (`18/18` Stock `ABC cec -n PASS`):** On freshly synthesized EPFL circuits, Freefall `v6.0` reduces LUT-6 count by an average of **−21.4%** beyond **`Yosys 0.72+34`** (`synth -flatten; abc -lut 6; opt_clean`, `5/5` benchmarks) and **−19.9%** beyond heavy **Stock Berkeley `ABC 1.01`** (`resyn2; dch; if -K 6 -a; mfs2; resyn2×2; if -K 6 -a; mfs2; lutpack`, `9/9` Size benchmarks; **−30.5%** on `voter`, **−26.0%** on `sqrt`, **−24.1%** on `square`) in `13s–6.5 min`.
- **Official `2026` EPFL Winning Models (5-Minute Budget, `14/14` Verified):** On SAT-exact `eSLIM` `2026` Size champions, exact Harvesters alone nearly stall (`−16` LUTs across 8 tracks), whereas Phase 2 unlocks **`−78` LUTs (`4.9×`)** and `−231` levels (`100% cec -n PASS`). On verified `2026` Depth champions (strict `dLev = 0`), Freefall cuts **`−518` LUTs (`−8.12%`)** on `multiplier_depth_2026` (`cec -n` in `6.1s`), **`−619` LUTs (`−6.59%`)** on `log2_depth_2026` (`cec -n` in `31.7s`), and **`−4,597` LUT-6s at `10L`** on `666,529`-LUT `sin_depth_2026` (`&cec PASS`).
- **Controlled Online Random-vs-Neural Ablation (`8/8` `eSLIM` `2026` Size Champions, `100% cec -n PASS`):** Under the identical `300s` budget and identical plateau-escape operators (Anchored E-Graph, neutral Moves, `Move 8` Fission), untrained random GNN targeting cuts `−45` LUTs (`−29` beyond Drain, `−166L`, `1,321s`), whereas trained **`GNN-10.2 + Policy-4H`** cuts **`−78` LUTs (`−62` beyond Drain = `2.14×` pure neural lift, `−231L`, `1,191s`)**—matching or beating random on `8/8` circuits in both LUT count and logic depth while running `9.8%` faster.
- **Single Apple M5 Max Core $O(N)$ Scaling Through `6.66M` LUT-6s:** On the raw `>10M`-gate EPFL MtM `if -K 6` netlists (`sixteen` `4.48M`, `twenty` `5.93M`, `twentythree` `6.66M` LUTs / `34.2M` edges), fast C11 Harvesters (`Move 33`, `Move 26 v2`, `Move 32 v3`) sustain constant **`283k–459k LUTs/s`** on a single Apple M5 Max core (`−118,085` LUTs in `4.75 min` on `4.48M`-LUT `sixteen`).

## 5. Highlights in `v6.0` & `v6.1` (Development)

- **Semantic Choice-Graph Merger (`tool/fraig_merger.py`, `--profile merge`, `v6.1`):** Incorporates the multi-variant `&fraig` + CP-SAT exact-cover netlist merging insight introduced by **Alexandra Perebikovsky & Michiel Kosters (Kvanta, EPFL 2027 `PR #155`)**, integrated natively with Freefall's diverse variant generators (`Drain`, `Anchored E-Graph`, `GNN-10.2 + Policy-4H + Move 8` Fission, `Move 32 v3 --rotate`, `Move 33 --neutral`), bottom-up structural-hash deduplication, chunked parallel Stock `ABC` `&fraig` equivalence proving, and zero-inverter polarity-absorbing OR-Tools CP-SAT exact-cover extraction (`pip install ortools`).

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
