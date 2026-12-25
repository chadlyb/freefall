# Freefall: Polynomial-Time Exact Algebra, Neural Potential Guidance, and Equality Saturation for Large LUT-6 Networks

*(Draft Technical Writeup — Milestone `v6.0`)*

---

## Abstract

Optimizing $K$-feasible Lookup Table (LUT-$K$, here $K=6$) logic networks at scale ($10^3$–$6 \times 10^5$ LUTs) is notoriously hard: standard technology mappers and local resynthesis engines rapidly stall on **saturated crystalline plateaus**—configurations where almost every node has $k=6$ full inputs and fanout $\mathrm{fo} \ge 3$, leaving zero immediate local LUT-reducing moves.

We present **Freefall**, a pure-C11 + Python polynomial-time LUT-6 optimization framework that breaks through saturated plateaus by framing logic optimization as a **two-phase dynamical system**:

1. **Exact Discrete Collapse Engines (Basin Drain):** A library of 48 pure-C11 exact local and non-local algebraic solvers—spanning non-disjoint star/bi-star/tree MFFC resynthesis, multi-output shared-bridge canonical CSE, 11-leaf bipartite-coloring SDC/ODC Ashenhurst-Curtis decomposition, fanout-peeling lookahead collapse, Arithmetic/Euclidean Tensor Geometry (ATG/ETG) ODC-secant perturbations (`Move 15`), and `{XOR, AND, NOT, MUX}` Equality-Saturation E-Graphs with original-LUT-anchored direct $K=6$ shared-DAG cut extraction.
2. **Neural Ridge-Walking & Controlled Crystal Fission (Freefall):** A 66-D dual-head (Size/Depth) 4-GNN potential ensemble (`GNN-10.2`) paired with a 98-D 4-head causal targeting policy $P(u, m)$ (`Policy-4H`) that guides neutral algebraic basis rotations, controlled `+1` LUT crystal fission (`Move 8`), `3×3 MAP-Elites` quality-diversity archives, and convex hot-window neural surgery across circuits up to `557,000+` LUT-6s.

Across **19 EPFL 2027 Combinational Contest tracks** (11 Depth, 8 Size), Freefall achieves **`100%` Stock Berkeley ABC formally verified** improvements totaling **`−27,899` LUT-6s below contest baselines** (**`−749` new certified LUT-6s across `14` tracks since `v5.0`**) with **zero depth regressions** (`dLev <= 0` on all 11 Depth tracks), including **`−76` LUTs on `div_depth @ 45L` (`15,054`)**, **`−160` LUTs on `sqrt_depth @ 32L` (`150,570`)**, **`−359` LUTs on `hyp_depth @ 59L` (`282,526`)**, **`−31` LUTs on `sin_depth @ 8L` (`557,527`)**, **`−31` LUTs on `hyp_size` (`21,657`)**, and **`936 LUT / 28L` on `voter_size`** since `v5.0` alone.

---

## 1. The Core Insight: Why LUT-6 Optimization Stalls (and How to Fall Out of Basins)

After standard exact rewriting (`mfs2`, `if -K 6`, local 2-to-1 / 3-to-2 MFFC collapse), a LUT-6 DAG enters a **jammed glass/crystal phase**:
- Nearly every internal LUT has full support ($k = 6$) and multiple external consumers ($\mathrm{fo} \ge 2$, dominated by $\mathrm{fo} = 3$ "crystal locks").
- Any single-step greedy LUT reduction is blocked because eliminating a node requires freeing pins across multiple fanout cones simultaneously.
- Purely random neutral perturbations destroy structure faster than they create merge opportunities, while unmapping to AIGs and remapping loses hard-won LUT-6 packing.

**Freefall** resolves this through three principles:

1. **Exactness & Speed in Native LUT-6 Space (`uint64_t`):** Every 6-LUT is a single 64-bit integer. All algebraic decompositions, Walsh-Hadamard transforms, bipartite incompatibility graphs, SDC/ODC projections, and E-Graph truth-table lifts run bit-parallel in pure C11 (`O(N)` to `O(N log N)` per sweep).
2. **Separating Discrete Collapse from Continuous Potential Guidance:** Exact algebraic engines drain any circuit state straight to the bottom of its local LUT-6 basin. A learned GNN value potential $V_\theta(G)$ and role-conditioned causal policy $P_\phi(u, m)$ operate *on top of* the basin-drain operator, selecting neutral moves and controlled `+1` LUT fissions that melt `fo==3` crystals and steer the DAG toward regions where the exact drain cascades into strictly deeper LUT basins.
3. **Formal Verification as a First-Class Invariant:** Every promoted netlist is formally proved equivalent to the baseline via Stock Berkeley ABC (`cec -n` or transitive `c4`-first AIMD GIA `&cec`), with zero unverified claims and exact global boundary timing verification (`arr_new[y] <= req_global[y]`) on all Depth tracks.

---

## 2. System Architecture

### 2.1 Exact Discrete Collapse Suite (`tool/src/*.c`, 48 Pure-C11 Binaries)

| Family | Key Engines | Mathematical Mechanism |
| :--- | :--- | :--- |
| **Non-Disjoint MFFC Solvers** | `move25_v2b`, `move25_v4`, `move26_v2`, `move29`, `move34` | Exhaustive non-disjoint star, bi-star (`2+1+1`), asymmetric 2/3-output joint MFFC, 12-leaf (`4,096`-row) tree MFFC, and 3-leaf-triple inverted-index non-local fusion with Zero-Burn-First depth scheduling. |
| **Free-Catalyst & Multi-Output Bridge CSE** | `move27`, `move28`, `move32_v3_core_brot` | Synthesizes new LUTs using already-existing network signals as free catalysts; `Move 32 v3` factors multi-output cones (`<=10` core + `<=5` private variables via `uint32_t` projection) into canonical global 6-LUT bridges + neutral `--rotate` basis rotations. |
| **Fanout-Peeling & Crystal Melting** | `move33_fanout_peel_collapse` | Exact partial fanout-peeling (`fo in {2,3,4}`) with lookahead MFFC collapse and `--neutral` crystal-melting moves. |
| **Exact Local SDC + ODC & Bipartite ACD** | `move31_v2_sdc_odc` | 11-leaf incompletely-specified non-disjoint ACD solved via 64-bit bipartite column-incompatibility coloring + 4-pass reconvergent SDC + 5-pin ODC + multi-hop free catalysts. |
| **ETG / ATG Tensor Geometry** | `etg_cat0`, `move12_tripod`, `move14_atg_dual`, `move15_border_secant`, `level_breaker_v7` | Global CAT(0) Weiszfeld geometric-median embedding ($\mathbb{R}^8$) + LSH non-local k-NN; 3-site Tucker tripod decomposition; 2-adic affine + real-sparse dual-error factoring; **Move 15** Boolean Border-Rank / ODC-Secant perturbation (`u -> u ^ E` absorbed by `fo<=2` parents) + Move 13 crossing midpoint cuts. |
| **Equality-Saturation E-Graph LUT-6 (`T2.3b`)** | `egraph_lut6_c11`, `egraph_window_opt.py` | Union-find E-Graph over `{XOR, AND, NOT, MUX}` with the $\mathbb{F}_2$ ring bridge $\mathrm{MUX}(s,t,f) \leftrightarrow f \oplus (s \land (t \oplus f))$, 64-bit simulation soundness assertions, original-LUT-6-anchored acyclic e-class ranking (guaranteed zero bloat), and 4-pass area-flow direct $K=6$ shared-DAG cut extraction. |

### 2.2 Neural Potential `GNN-10.2` & 4-Head Causal Policy `Policy-4H`

- **66-D Node Feature Representation (`freefall_gnn_v10.c`):** Combines Shannon/care-set entropy, boolean influence & spectral Walsh-Hadamard/ANF algebraic invariants, reconvergent ODC/SDC reducibility, ETG CAT(0) Weiszfeld frustration & Gromov hyperbolicity, ATG 2-adic valuation, and 6 structural crystal-peeling features (`mffcSz, minFoFr, maxFoFr, peelFrc, sibCore, foArrSp`).
- **Dual-Head 4-GNN Ensemble (`Wout_max` + Exact 1-Hop `z_pre` Cache):** Message passing incorporates explicit fanout max-pooling (`Wout_max` with exact argmax backprop) to detect critical-path / high-fanout bottlenecks, plus an incremental 1-hop adjoint cache (`add_1hop_zpre_delta`) that eliminates 1-hop `dV` scoring drift during rollouts.
- **Temporal-Difference Training (`TD(gamma=0.85)` + Grouped Validation):** Trained on `335` rollout snapshots (`977` pairwise outcome comparisons with true post-drain edge tiebreakers and zero-leak circuit-grouped validation). Member 4 reached `60.0%` grouped-val RankAcc on strictly unseen circuits, and our newly engineered **`foArrSp`** (fanout arrival spread) emerged as the `#1` strongest learned feature (`-0.20`).
- **98-D 4-Head Causal Policy $P(u, m)$ (`freefall_policy_v10_4h.bin`):** Trained on `480,050` nodes (`389,884` train / `90,166` strictly unseen validation nodes) over concatenated 98-D `[feat[u], h1_mean[u]]` GNN embeddings with separate causal heads per move family:
  - **Head 0 (`Peel / Fission`):** **`44.3%` Top-10% Recall (`4.43×` lift), `74.8%` Top-20% Recall**
  - **Head 1 (`Bridge / Diamond`):** **`46.0%` Top-10% Recall (`4.60×` lift), `77.4%` Top-20% Recall**
  - **Head 2 (`Ash-fo1`):** **`39.1%` Top-10% Recall (`3.91×` lift), `76.4%` Top-20% Recall**
  - **Head 3 (`Rebind`):** `17.0%` Top-10% Recall (`1.70×` lift), `30.3%` Top-20% Recall

### 2.3 Search, Quality-Diversity, and Scaling to `557k` LUTs

- **Controlled `+1` LUT Crystal Fission (`Move 8`):** Deliberately splits a locked `fo==3` crystal into `fo==2 + fo==1` at a temporary `+1` LUT cost, letting downstream exact drains collapse the freed fanout cones for a net `-1` to `-3` LUT win.
- **Wave 9 Search (`tool/wave_search.py`):** Sawtooth simulated annealing (`T: 0.95 -> 0.00`), calibrated `Exp3.S` multi-armed bandit over 8 complementary engines, **Connected-Component (CC) Cherry-Picking** (salvaging `dLUT < 0` closed CCs from net-uphill rollouts), and a **`3×3 MAP-Elites`** behavioral archive binned by `(fo3_frac, structural_distance)` with CC-Crossover restarts.
- **Convex Hot-Window Neural Surgery (`hot_window_surgery.py`):** Scales full-intensity neural search + fission + exact drain to `15k–557k`-LUT giants by extracting pairwise-disjoint, MFFC-closed, strictly **convex** sub-DAGs via `bwd`-first convexity closure (guaranteeing acyclicity upon splicing), passing exact global arrival/required bounds (`--bounds`) into the C11 engine, certifying each winning window locally with Stock ABC `cec -n` (`0.1–3s`), and globally verifying spliced diffs with `certify_hyp_fast.py` (AIMD GIA `&cec`) or monolithic `cec -n`.

---

## 3. Empirical Highlights & Key Ablations (Milestone `v6.0`)

*(Final audited numbers populated automatically at Milestone `v6.0` freeze — see `README.md` for the full 19-track certified leaderboard.)*

### What Worked Best in `v6.0`
1. **Role-Conditioned 4-Head Causal Policy (`Policy-4H` on 98-D `[feat, h1]`):** Jumped unseen Top-10% recall from `30.6%` (single-head 66-D) to **`46.0%` (`4.60×` lift)** and Top-20% recall to **`77.4%`**, directly powering Wave 9 (`voter_size 936 / 28L`, `multiplier_depth 4,652 / 9L`) and Hot-Window v3 (`div_depth 15,054 / 45L`, `hyp_size 21,657`, `sin_depth 557,527 / 8L`).
2. **True `{XOR, AND, NOT, MUX}` E-Graph + Anchored K=6 Cut Extraction (`T2.3b`):** Anchoring the acyclic e-class ranking on the original LUT-6 DAG eliminated bloat completely (`5/5` raw sanity `cec -n PASS`) and unlocked **`−20` certified LUTs on `div_depth @ 45L`** (`15,082 → 15,062`), **`−2` on `twenty_size`** (`9,624`), and **`−1` on `sixteen_size`** (`9,930`) on already-saturated frontiers.
3. **ATG ODC-Secant Perturbation (`T4.5` Move 15):** Proved `100%` sound under monolithic Stock ABC `cec -n` (`div_depth 15,082 → 15,074 @ 45L` in `0.74s`) and drove **`−70` certified LUTs on `sqrt_depth @ 32L`** (`150,640 → 150,570`, `−160` vs `v5.0`).
4. **Decisive Negative Result — Barrier Gadgetization (`T2.4`):** Exact Shannon cofactor gadgetization (`W|_{b=0}` + `W|_{b=1}` + joint drain + MUX re-merge) across `257` barrier windows on 10 frontier tracks yielded `0` wins, confirming that `2×` TFO cone duplication is too heavy on saturated LUT-6 frontiers compared to `Move 8` (`+1` LUT fission), `Move 15` (`0`-cost ODC-secant), and `T2.3b` E-Graph extraction.

---

## 4. Reproducibility & Verification

```bash
# Build all 18 active production pure-C11 engines (48 total including archived generations)
make clean && make -j4

# Audit all 19 formally certified #1 netlists via Stock Berkeley ABC
./tool/verify/audit_records.sh
```

Every netlist in `results/certified_records/` is independently auditable with Stock Berkeley ABC (`read_blif <f>; &get -m; &ps` and `cec -n` / `&cec`).
