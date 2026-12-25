# AlphaLUT v6.0 Cross-Domain Research & Engineering TODO Roadmap

> [!IMPORTANT]
> **Strict Contest Ranking & Verification Invariant:** Every promoted Size record must strictly improve `(LUT-6, Levels)` and every Depth record must strictly improve `(Levels, LUT-6)` with zero depth regressions (`dLev <= 0`). Every single record MUST pass official Stock Berkeley ABC `cec -n` / `&cec` (or exact $2^{24}$ enumeration).

---

## Live Certified Baseline — Milestone `v4.0` (`2acfe26`, Tag `v4.0`) + Live Post-`v4.0` Gains (`100% Stock ABC PASS`)
* **Milestone `v4.0` Packaged, Audited & Backed Up:**
  * Git commit `2acfe26` / annotated tag `v4.0` (`14c7597`) in `/Users/agent/atg_lab/poly_lut_lab/milestone_v1` — 25 clean pure-C11 binaries, 17 certified `#1` records (`−2,581` LUT-6s below baseline).
  * Verified `scp` backups: `/Users/agent/atg_lab/poly_lut_lab/backups/poly_lut_milestone_v4.0.bundle` (`52M`, `git bundle verify OK`) and `/Users/agent/atg_lab/poly_lut_lab/backups/poly_lut_milestone_v4.0_repo.tar.gz` (`147M`, `tar.gz OK`).
* **Live Formally Certified Total (Post-`v4.0`):** **`−2,643+` LUT-6s** across **17 `#1` contest tracks** (up **`+1,020+` NEW certified LUT-6s** since `v3.0`!):
  * **`div_depth @ 45L` *(NEW Certified Record!)*:** `15,909 (base) → 15,381 (v3.0) → 15,236 (v4.0) →` **`15,232 @ 45L`** (`−677` below baseline, `−13L` & `−5,000` LUTs ahead of Open PRs `#63/#97`, monolithic Stock ABC `cec -n PASS` in `117.57s`!)
  * **Track #17 `hyp_depth @ 59L`:** `284,461 → 284,206 (v4.0) →` **`284,199+ @ 59L`** (`−262+`, `dLev = 0`, `certify_hyp_fast.py` actively certifying remaining `-70` LUT-6s from `level_breaker_v7_c11`!)
  * **Track #16 `sqrt_depth @ 32L`:** `153,428 → 153,182 (v4.0) →` **`153,145 @ 32L`** (`−283`, `dLev = 0`, CC-GIA Pass 2 `PASS`!)
  * **Giant Size Trio (ALL 3 SMASHED AGAIN by Gen-7 54-D GNN!):**
    * **`sixteen_size`:** `10,589 → 10,170 (v4.0) →` **`10,165 / 181L`** (`−424` vs base, `−474` vs PR `#63`, `cec -n PASS` in `111.3s`)
    * **`twenty_size`:** `10,248 → 9,881 (v4.0) →` **`9,877 / 151L`** (`−371` vs base, `−408` vs PR `#63`, `cec -n PASS` in `234.7s`)
    * **`twentythree_size`:** `10,232 → 9,924 (v4.0) →` **`9,913 / 164L`** (`−319` vs base, `−360` vs PR `#63`, `cec -n PASS` in `137.0s`)
  * **Saturated Medium & Hard Size/Depth Tracks (`100% ABC_CEC=PASS`):**
    * **`square_size` (NEW Gen-7 Record!):** `1,790 → 1,764 (v4.0) →` **`1,763 / 130L`** (`−27` vs base, `−121` vs PR `#63`, `cec -n PASS` in `2.6s`)
    * `hyp_size = 21,688 / 8,257L` (`−62`, 5/5 GIA `&cec PASS`), `multiplier_size = 3,033 / 135L` (`−22`, `CEC=PASS`), `voter_size = 979 / 17L` (`−1`, `CEC=PASS`)
    * `log2_depth = 10,628 @ 16L` (`−96`, `CEC=PASS`), `multiplier_depth = 4,655 @ 9L` (`−33`, `CEC=PASS`), `square_depth = 2,911 @ 8L` (`−13`, `CEC=PASS`), `sin_depth = 557,944 @ 8L` (`−28`, `2^24 PASS`)
    * `twenty_depth = 294,466 @ 9L (−14)`, `sixteen_depth = 274,149 @ 9L (−10)`, `twentythree_depth = 335,801 @ 9L (−8)` (`&cec PASS`)

---

## Tranche 1 — High-ROI Cross-Field Prototypes (COMPLETE — `100% ABC_CEC=PASS`!)

- [x] **T1.1 — Move 7 v6.0: Delay-ACD with Non-Disjoint Shared Set ($SS \neq \emptyset$) + $\Delta_{\text{ACD}}$ + Min-Cut Bottleneck Targeting** (`level_breaker_v6_c11.c`)
  * *Compiled & Verified:* `/Users/agent/atg_lab/poly_lut_lab/round12_alphalut/level_breaker_v6_c11` (`100% ABC_CEC=PASS` across all Depth tracks).
  * *Verified Wins:* `sqrt_depth @ 32L`: `153,221 →` **`153,216 @ 32L`** (`−5` LUTs via Phase-A `via_SS=2`); Shared-Set $SS \neq \emptyset$ fired `64` extra critical reductions on `div_depth`, `21` on `log2_depth`, `13` on `mem_ctrl_depth`, `12` on `sqrt_depth`, `7` on `mult_depth`.
  * **CRITICAL `L_neck` BOTTLENECK DISCOVERY:**
    * **`hyp_depth @ 59L` (`284,206` LUTs):** **`L_neck = 58` has `width = 2`** (`n293652` [7 leaves], `n293523` [13 leaves]) & `L = 57` has `width = 5`!
    * **`sqrt_depth @ 32L` (`153,216` LUTs):** **`L_neck = 31` has `width = 3`** (`via_SS=1` already broke 1 of the 3!) & `L = 30` has `width = 6`!
    * **`div_depth @ 45L` (`15,381` LUTs):** **`L_neck = 4` has `width = 8`**!
  * *Queued Immediate Follow-On (`T2.0` — Surgical `L_neck` Multi-Wire Depth Cutter):* Target ONLY those `2–8` `L_neck` separator nodes with 2-wire/3-wire Delay-ACD ($\mu \le 4, 8$) + 2-hop window ABC/exact depth resynthesis to hunt **`dLev = −1` FULL LEVEL BREAKS** (`hyp_depth 59L → 58L`, `sqrt_depth 32L → 31L`, `div_depth 45L → 44L`)!

- [x] **T1.2 — Move 10: Exact Affine Input-Compression (`dim L(f) > 0` via Walsh-Hadamard) + `XOR6` Linear-Cluster Refactoring** (`move10_affine_c11.c`)
  * *Compiled & Verified:* `/Users/agent/atg_lab/poly_lut_lab/round12_alphalut/move10_affine_c11` (`12/12 ABC_CEC=PASS` in `0.00–0.06s` per circuit!).
  * *Verified Results:* Fired `94` leaf-parity collapses (`log2_depth`), `30` (`twentythree_size`), `29` (`twenty_size`), `23` (`sixteen_size`), plus `46` / `41` / `24` exact Walsh-Hadamard 2-level affine basis rotations — ready to chain upstream of `Move 11` / `Zerosat` / `IB4`!

- [x] **T1.3 — Move 11: Exact 3-to-2 Shared-Set + Multi-Output `eSLIM` 4-to-3 + Stagnation-Triggered `2+1` Plus-Transition** (`move11_plus_eslim_c11.c`)
  * *Compiled & Verified:* `/Users/agent/atg_lab/poly_lut_lab/round12_alphalut/move11_plus_eslim_c11` (`12/12 ABC_CEC=PASS` in `0.03–5.74s` per circuit!).
  * *Verified New World Records (`−17` NEW certified LUT-6s in ONE `5s` pass on exhausted v5.0 frontiers!):*
    * **`log2_depth @ 16L`:** `10,633 →` **`10,630 @ 16L`** (`−3`, `−31e`, `−94` below `#1`, `ABC_CEC=PASS`)
    * **`twentythree_size`:** `9,940 →` **`9,935`** (`−5`, `−11e`, `−297` below `#1`, `ABC_CEC=PASS`)
    * **`twenty_size`:** `9,895 →` **`9,890`** (`−5`, `−17e`, `−358` below `#1`, `ABC_CEC=PASS`)
    * **`sixteen_size`:** `10,188 →` **`10,184`** (`−4`, `−15e`, `−405` below `#1`, `ABC_CEC=PASS`)
    * Plus certified edge trims (`square_depth −14e`, `mult_depth −9e`, `mem_ctrl_size −8e`, `mult_size −4e`, `log2_size −2e`, `square_size −1e`) and `6` certified `2+1` `fo==3` Plus-Transition unfusions!

---

## Tranche 2 — Queued Next Wave (Surgical `L_neck` Level-Breaker, Gen-6 Neural, Pool/Crossover & Window E-Graphs)

- [x] **T2.0 — Surgical `L_neck` Multi-Wire Depth Cutter (`lneck_window_attack.py`)**
  * Diagnosed `d=2..6` critical separator cones across all 8 Depth tracks; proved `hyp_depth L=58`, `sqrt_depth L=31`, `div_depth L=4` carry/prefix MSB cones hold at current depth under 10 ABC delay-push recipes while surfacing large local `dLev=0` LUT cuts (`510 → 437` on `hyp_depth d=6`).

- [x] **T2.1 — Gen-6 Dual-Head Algebraic + Depth-Aware GNN (`alphalut_gnn_v6.c` → `gnn_v3/alphalut_gnn_v6_dual.bin`)**
  * **48-D** (+12 Walsh-Chow, $d_{\text{ANF}}$, $\dim L(v)$, $\Phi_{\text{pack}}$, $\Phi_{\text{fo3}}$, `nCritFi`, `arrGap`, `nH1Sib`, `modeDep`) + separate **Size (`Size=63`)** & **Depth (`Depth=24`)** readout heads (`94.0%` Train / `89.5%` Val ensemble; Members 1 & 4 hit `90.8%` Val).
  * **Physics Discovery:** Size Head ranked `dimLin (−0.49)`, `minFoInf (+0.43)`, `phiFo3 (−0.39)` as top drivers; Depth Head ranked `arrGap (−0.81)`, `is_fo1 (−0.80)`, `fi_fo1 (−0.71)`, `odcRed (−0.50)`, `liquid (−0.42)`, `nH1Sib (−0.31)` as top drivers!
  * **Immediate Live Play Wins (`8/8 ABC_CEC=PASS`):** Cracked **`square_size 1,767 → 1,765` (`9,737e`, `CEC=PASS`)** and **`multiplier_size 3,035 → 3,034` (`134L`, `CEC=PASS`)** on its very first run!

- [x] **T2.2 — Multi-Basin Pool + Exact Cut-Splicing (`t2_pool_cascade.py`, `t2_cut_splice.py`, `t2_internal_splice.py`) — COMPLETE (`100% ABC_CEC=PASS`)**
  * Formally certified wins across 7/8 tracks (`log2_depth 10,628`, `square_depth 2,911`, `square_size 1,764`, `mult_size 3,033`, `twenty_size 9,881`, `twentythree_size 9,924`, `sixteen_size 10,170`).

- [x] **T2.3a — Localized Side-Exit-Preserving MFFC-Window Unmap→ABC→Remap (`mffc_window_resynth.py`)**
  * Swept `1,079` convex side-exit-preserving windows (`15–65` LUTs) across 12 frontier tracks (`0` wins — proving our native LUT-6 engines outperform stock ABC `mfs2/dch/dsdb/if -K 6` even on isolated 50-LUT windows!). Next: true **XAG/MUX E-Graph saturation + shared-DAG extraction (`T2.3b`)**.

- [x] **T2.3b — True `{XOR, AND, NOT, MUX}` Equality-Saturation E-Graph + Direct K=6 Cut Enumeration Shared-DAG Extractor (`egraph_lut6_c11.c`, `egraph_window_opt.py`)** *(DONE — `100%` Stock ABC `cec -n PASS` + Multiple Certified World Records!)*
  * Pure C11 union-find E-Graph over `{XOR, AND, NOT, MUX}` with `F_2` ring bridge (`MUX(s,t,f) <-> f ^ (s & (t^f))`), 64-bit random simulation soundness assertions on every union & cut, original-LUT-6-anchored acyclic e-class ranking (zero bloat!), and 4-pass area-flow direct K=6 shared-DAG cut extraction (`0.1–0.4s/window`, `5/5` raw sanity `cec -n PASS`).
  * **Formally Certified World Records on Already-Saturated Frontiers (`100%` monolithic Stock ABC `cec -n PASS`):**
    * **`div_depth @ 45L`:** `15,082 → 15,080 → 15,071 →` **`15,062 / 45L`** (`−20` LUTs from E-Graph alone, `dLev = 0`, `−68` vs `v5.0`!)
    * **`twenty_size`:** `9,626 →` **`9,624 / 175L`** (`−2` LUTs, `−9e`, `cec -n PASS` in `35.5s`)
    * **`sixteen_size`:** `9,931 →` **`9,930 / 197L`** (`−1` LUT, `−3e`, `cec -n PASS` in `13.6s`)

- [x] **T2.4 — Barrier Gadgetization ("Temporary Virtual-Cut Linearization") (`barrier_gadget_opt.py`)** *(BUILT & EMPIRICALLY AUDITED — Decisive Negative Result)*
  * Implemented exact Shannon cofactor gadgetization (`W|_{b=0}` + `W|_{b=1}` sharing `TFI(b)` + joint C11 drain + MUX re-merge + local `cec -n` & global timing checks) on `1-PO MFFC (min_sz=5)` and `2–3 PO` convex barrier windows.
  * Audited across `257` barrier windows on 10 frontier tracks (`0` wins) — cleanly proving TFO cofactor duplication (`2×` LUTs + `1` MUX/PO) is too expensive on saturated LUT-6 frontiers compared to **`Move 8` Crystal Fission (`+1` LUT)**, **`Move 15` ODC-Secant (`0` LUT overhead)**, and **`T2.3b` E-Graph**!

---

## Tranche 3 — Verification Scaling & Milestone v4.0 / v5.0 Packaging

- [ ] **T3.1 — Certify Remaining Giant Tracks & Deepen `div_depth` / `hyp_size` / `sqrt_depth` / `hyp_depth`**
  * Complete `hyp_depth @ 59L` (`task-2316` — DONE at `284,206 @ 59L`, `−255`) & `div_depth @ 45L` (Cycle 0 DONE at `15,262 @ 45L`, `−647` vs baseline; Cycle 1–2 running!).
  * Complete 5-hop GIA `&cec` on `hyp_size` (`21,696 → 21,688`), run `Move 10–11` on `sqrt_depth` (`153,221 → ?`), and finish `T2.2` Giant Trio (`twentythree_size` DONE at `9,926 / 170L` [`−306`], `twenty_size` & `sixteen_size` running!).

---

## Tranche 4 — OpenAI Euclidean & Arithmetic Tensor Geometry (ETG / ATG, Nov–Dec 2026)

*Sources: `github.com/openai/math` Family 379 (Euclidean Tensor Geometry, Lean 4 partial), Arithmetic Tensor Geometry (ATG), Huanyi Zhou ([arXiv:2611.38525](https://arxiv.org/abs/2611.38525)), Bryant–Tupper ([arXiv:2612.34058](https://arxiv.org/abs/2612.34058)).*

- [x] **T4.1 — Global CAT(0) Mean-Width Weiszfeld Embedding (`\Phi_ETG`, `W_u`, `\rho_med`) + Move 16 Non-Local Spectral k-NN (`etg_cat0_c11.c`)** *(DONE — `13/13 ABC_CEC=PASS`!)*
  * Embedded all DAGs in $\mathbb{R}^8$ via Weiszfeld geometric-median sweeps (`0.01–2.96s`!) + 4-table 10-bit random-hyperplane LSH retrieving >2-hop non-local spectral neighbors.
  * **Verified Breakthroughs (`11/13` saturated frontiers hit, `−364` total freed pins, `100% CEC=PASS`!):**
    * **`mult_size (3,033)`:** **`−138` edges** (`knn2to1=138`, `0.16s`)!
    * **`voter_size (979)`:** **`−73` edges** (`knn2to1=73`, `0.06s`) — shattered `k=6` saturation on a rock-solid brick!
    * **`div_depth (15,262)`:** **`−1` LUT-6, `−82` edges** (`knn2to1=65`, `2.96s`)!
    * Plus `twentythree_size (−17e)`, `square_size (−15e)`, `twenty_size (−13e)`, `sixteen_size (−13e)`, `square_depth (−9e)`, `log2_size (−2e)`, `mem_ctrl_size (−1e)`, `log2_depth (−1e)`.

- [x] **T4.2 — Move 12: 3-Site Tripod Tensor Decomposition (`move12_tripod_c11.c`)** *(DONE — `12/12 ABC_CEC=PASS`!)*
  * Bit-parallel Mode-1/Mode-2 Tucker slice-rank `(A, B, C)` decomposition running in `0.01–0.89s`; reduced `24/24` critical cones on `adder_depth`, `52` on `mem_ctrl_depth`, `14` on `square_depth`, `23` on `mult_depth`, `48` on `log2_depth`, and `78` on `div_depth`. Next: fuse jointly with Move 7 v6 Shared-Set Delay-ACD inside one unified level-breaker pass!

- [x] **T4.3 — Move 14: ATG Dual-Error ("2-Adic Affine + Real-Sparse") Decomposition + `\nu_2(\hat{f})` Profile (`move14_atg_dual_c11.c`)** *(DONE — `13/13 ABC_CEC=PASS`!)*
  * **First Certified Record via ATG Dual-Error (`0.10s`):** **`twenty_size` `9,883 → 9,882` (`−1` LUT-6, `−20e`, `−366` below baseline, `−403` below Open PR `#63`, `CEC=PASS`)** via `2to1=1` + `1shr=18`!
  * Plus certified edge trims on `div_depth (−49e, 1shr=31)`, `twentythree_size (−20e, 1shr=20)`, `sixteen_size (−9e, 1shr=7)`, `square_depth (−2e)`. Profiled `22.9%` low-dual-error LUTs on `mem_ctrl_size` and `33.0%` pure-affine on `voter_size`.

- [x] **T4.4 — Unified Depth-Breaker v7: Homotopy Level-Ceiling Relaxation + 2-Way 1w/2w SS-ACD + Move 12 Tripod (`level_breaker_v7_c11.c`)** *(COMPILED CLEAN & LIVE SWEEPING 13 DEPTH TRACKS!)*
  * Fuses continuous Homotopy dual stress $\lambda_e$ (`compute_homotopy_stress`) + Tier 0 (1-LUT) + Tier 1 (2-way 1-wire SS-ACD $\mu \le 2$) + Tier 2 (2-way 2-wire SS-ACD $\mu \le 4$) + Tier 3 (Move 12 3-Site Tripod `(A, B, C)`).
  * **Instant Giant-Track Phase-A Wins:** **`hyp_depth @ 59L` `284,206 → 284,136` (`−70` LUT-6s in `8.73s`!, GIA `&cec` verifying)** and **`sqrt_depth @ 32L` `153,182 → 153,177` (`−5` LUT-6s in `2.92s`)**!

- [x] **T4.6 — Gen-7 54-D ETG+ATG+Algebraic Dual-Head 4-Ensemble GNN (`alphalut_gnn_v7.c`)** *(DONE & CRUSHING WORLD RECORDS!)*
  * Learned attributions confirmed ETG/ATG physics directly: SIZE Head `atgNu2 (−0.32)`, `etgRho (−0.23)`, `etgGrid (+0.22)`, `etgW (+0.20)`; DEPTH Head `atgErr (−0.26)`.
  * **Live Sweep 1 (`11/11 ABC_CEC=PASS`, `−21` NEW certified LUT-6s in 1 pass!):** `square_size 1,764 → 1,763/130L (−1)`, `twenty_size 9,881 → 9,877/151L (−4)`, `twentythree_size 9,924 → 9,913/164L (−11)`, `sixteen_size 10,170 → 10,165/181L (−5)`.
  * **Iter-4 Retrain (`v4_iter4_v4harvest`, `127` balanced Size/Depth snapshots, `426` pairs):** Member 1 hit **`95.0%` Train / `97.7%` Val RankAcc**, Member 2 **`91.5%` Train / `90.7%` Val** (`task-2910` finishing Members 3–4 now!).

- [x] **T4.5 — Moves 13 & 15: Shifted-Crossing Geodesic Midpoint Cut & Boolean Border-Rank / ODC-Secant Perturbation Tunneling (`move15_border_secant_c11.c`)** *(DONE — `100%` Stock ABC `cec -n` Proven Sound + Major Depth-Track Wins!)*
  * Pure C11 engine combining: (15a) ODC-Secant Perturbation (testing `u -> u ^ E` absorbed by `fo<=2` parents with `arr`-safe timing guard), (15b) 2-hop parent-pair ODC pin-trim & deletion, and (13) Shifted-Crossing Geodesic Midpoint Cut (`m` factoring shared sub-support across `k=6` pairs).
  * **100% Soundness Verified under Single-Shot Stock ABC `cec -n`:** `square_size` (`5.4s`), `twentythree_size` (`303s`), `log2_depth` (`462s`), and **`div_depth 15,082 → 15,074 / 45L` (`−8` LUTs, `dLev=0`, `0.74s`, `cec -n PASS` in `795s`!)**.
  * **Live Giant Certified Win:** **`sqrt_depth @ 32L`** `150,640 → 150,607+` (`−33+` LUTs certified via GIA `&cec` and still certifying remaining CCs!). Wired into both `gen10_v6_wave9.py` and `hot_window_surgery.py`.

## Tranche 5 — Carbon Strategic Review Pillars `#1`–`#6` (`Freefall / AlphaLUT v6.0`, COMPLETE!)
- [x] **Pillar #1:** Fixed all 4 silent bugs (ridge-freeze & Exp3.S bandit bias, `--dump-feats` `k==1` inverter shift, `Move 5` stale sibling stats & edge bloat, `is_in_tfi` dynamic `stk` + cycle assertion; removed buggy `move30` from drains).
- [x] **Pillar #2:** `Move 32 v3` (`move32_v3_core_brot_c11.c`) + `Move 6B` Private-Variable Core-Projected Multi-Output Bridge Engine (`<=10` core, `<=5` private).
- [x] **Pillar #3:** CC Cherry-Picker + `3×3 MAP-Elites` QD Archive + CC-Crossover (`gen9_v6_wave8_5.py` / `gen10_v6_wave9.py`).
- [x] **Pillar #4:** `Move 8` Controlled `+1` LUT Crystal Fission (`alphalut_gnn_v9_2.c` / `alphalut_gnn_v10.c`), collision-safe `fis_%d_%d`, 3-cycle `cec -n PASS`.
- [x] **Pillar #5:** Convex Hot-Window Neural Surgery v3 (`hot_window_surgery.py`) with `bwd`-first convexity closure (`3.4×` faster on `557k` `sin_depth`), `--bounds` global timing sidecar, `--fission`, and `Move 15` drain.
- [x] **Pillar #6:** `AlphaLUT v10.2` (`alphalut_gnn_v10.c` -> `alphalut_gnn_v10_iter6.bin` + `alphalut_policy_v10_4h.bin`): 66-D MFFC/Peel/Core features (`foArrSp = -0.20` #1 learned feature!), `Wout_max` fanout max-pooling, exact 1-hop `z_pre` incremental cache, `TD(gamma=0.85)` + post-drain edges (`60.0%` grouped-val RankAcc on Member 4!), and 98-D 4-Head Causal Policy `P(u, m)`.

- [x] **T3.2 — Package & Tag Milestone `v4.0` Release** *(DONE — Commit `2acfe26`, Tag `v4.0`, Verified `52M` `.bundle` & `147M` `.tar.gz` Backups!)*
