# AlphaLUT Move Audit & Unified Architecture (`v5.0 -> v6.0`)

> [!IMPORTANT]
> **Purpose:** Complete audit of all 44 pure-C11 engines built across Rounds 1–12 (`milestone_v1` through `Move 34`), classifying what to **Keep (Core)**, **Keep (Secondary)**, **Supersede**, or **Retire**, and mapping how **GNN-guided targeting** unifies our neutral moves (`fo==1..4`) with our exact algebraic reducers into one cohesive AlphaGo-style loop.

---

## 1. Executive Findings from the Audit

1. **Massive Consolidation Opportunity (`44` files -> `13` Core Production Engines):**
   Over 12 rounds of rapid R&D, we built 44 `.c` engines. Roughly half are earlier generations cleanly subsumed by strictly stronger successors (e.g., `Move 25 v2b` subsumes `v1/v2/Move 5/6`; `Move 32 v2` subsumes `Move 32 v1`; `Move 33` subsumes `Move 24 v1/v2`; `Move 31 v2` subsumes `Move 31 v1`; `Move 30` subsumes `Move 8/23`; `Level-Breaker v7` subsumes `LB v1/v6/Move 12/18/19`; `GNN v7/v8` subsume `v3..v6`).
2. **The Exact Structural Bottleneck Revealed by Our Frontier Census:**
   On our hardest saturated frontiers (`voter_size 941`, `square_size 1,757`, `multiplier_size 3,029`, `log2_depth 10,607`, `hyp_depth`), **`44%–58%` of ALL LUTs are `fo == 3` hubs** (and `65%–75%` are `fo ∈ {3, 4}`).
3. **The Missing Link in Our Current Loop (Why Target Guidance Matters Now):**
   - Today, **`GNN-7` / `GNN-8`** are **Value Networks** ($V(\text{net}) = \sum_u v_u$) that evaluate local $\Delta V$ on **only `fo == 1` and `fo == 2` neutral moves** (`Ashenhurst repartition`, `fo==2 diamond refactor`, `sibling swap`), sweeping all sites in topological order.
   - Meanwhile, our two newest crystal-melting neutral moves — **`Move 33 --neutral` (Partial Fanout-Peeling, `fo: 4->3->2->1`)** and **`Move 32 v2 --rotate` (`fo ∈ {2,3,4}` Shared-Bridge Basis Rotation)** — **can directly crack `fo == 3, 4` crystals**, and *already broke* `log2_depth` (`10,608 -> 10,607`) and helped push `voter_size` (`953 -> 941`), **even while running completely unguided (random `--prob`)!**
   - Unifying **`N4` (`Move 33 --neutral`)** and **`N5` (`Move 32 v2 --rotate`)** under **GNN $\Delta V$ + per-node frustration targeting (`node_v[u]`)** — and optionally adding a lightweight **Policy Head $P(u)$** trained on which nodes actually participate in post-harvest collapses — closes the last major gap in the AlphaGo analogy.

---

## 2. Complete Engine-by-Engine Audit

### A. Layer 1 — Exact Algebraic Reducers ("Basin Drainers", `100%` Exact, `0` False Positives)

| Engine | Role / Mechanism | Scope | Tier / Status | Verified Impact Highlights |
| :--- | :--- | :--- | :--- | :--- |
| **`move25_v2b_nd_mffc_c11`** | Exhaustive Non-Disjoint Star MFFC `c1..c5` (`ne<=11`) + Zero-Burn-First depth scheduling | 1-out `fo==1` cones | **KEEP — Core S++** | `−23,000+` certified LUT-6s (`sixteen/twenty/twentythree/sqrt/hyp/sin_depth`) |
| **`move26_v2_joint_mffc_c11`** | Asymmetric 2- & 3-output Joint ND-MFFC (`ne<=10`, `r1->r2`, `fo==3`, low-`fo` siblings) | 2/3-out shared cones | **KEEP — Core S++** | `hyp −321`, `sqrt −24`, `sin −14`, `twenty_depth −7`, `div −6` |
| **`move32_v2_multiout_brot_c11`** | Multi-output (`fo∈{2,3,4}`, `nl<=10`) Global Canonical 6-LUT Bridge CSE + strict edge trim + neutral rotator | `fo∈{2,3,4}` bridges | **KEEP — Core S++** | `div −4/−90e` (`CEC PASS`), `sin −9/−280e` (-> `−66` avalanche!), `hyp −60`, `mult_depth -> 4,653` |
| **`move33_fanout_peel_collapse_c11`** | Exact Partial Fanout-Peeling + Lookahead MFFC Collapse (`fo∈{2,3,4}`) + `--neutral` crystal melter | `fo∈{2,3,4}` crystals | **KEEP — Core S++** | `hyp −71` (`1.9s`), `twentythree −4`, `twenty −3`, `square_size −1`, `log2_depth 10,607` (`CEC PASS`) |
| **`move27_free_catalyst_mffc_c11`** | Exact 1-LUT & 2-LUT (`1` free catalyst + `1` new `H`) MFFC synthesis | 1-out + 1-hop catalysts | **KEEP — Core S+** | Hit `10/16` saturated frontiers in `25s` (`hyp −142`, `sqrt −37`, `sin −21`, `square_depth −1`) |
| **`move31_v2_sdc_odc_c11`** | 11-leaf Incompletely-Specified ND-ACD via 64-bit Bipartite Incompatibility Coloring + 4-pass `SDC` + 5-pin `ODC` + 3-wave Multi-Hop Catalysts | 1-out + `SDC/ODC` + multi-hop catalysts | **KEEP — Core S+** | `hyp −63` (`odc=15, mh=10`), `sqrt −15` (`odc=5`), `div −3` (`CEC PASS`), `sixteen −3`, `twenty −2`, `twentythree −2` |
| **`move28_joint_freecat_c11`** | Multi-output (`fo∈{2,3,4}`) Free-Catalyst Joint MFFC Synthesis | `fo∈{2,3,4}` + catalysts | **KEEP — Core S** | `hyp −78`, `sqrt −14`, `div −3` in `9s` |
| **`move30_exact_2hop_sdc_odc_c11`** | Exact 2-hop local `SDC+ODC` wire elimination (`fo<=4`) + per-edge pin-drop | `fo<=4` wires & edges | **KEEP — Core S** | `hyp −28`, `sqrt −11`, `div −3`, `twentythree −2`, `sixteen −1` (`CEC PASS`) |
| **`move25_v4_bistar_c11`** | Exact 2-bit-peeling Bi-Star MFFC (`b4: 2+1+1`, `b5`, `b6`) | Deep 1-out cones | **KEEP — Core A+** | Orthogonal to `v2b`; `hyp −154` (`b4=137`), `sqrt −3` |
| **`move29_wide12_tree_mffc_c11`** | Wide `ne<=12` (4,096-row) 64-bit Disjoint-Kernel Multi-Branch Tree MFFC | Wide 12-leaf cones | **KEEP — Core A+** | `hyp −86` (`t2=32, t3=45`), `div −1` (`&cec PASS`), `sin −1` |
| **`move34_triple_index_joint_c11`** | 3-Leaf-Triple Inverted-Index Non-Local 2-Output MFFC Fusion (no `fo<=8` cap!) + Global CSE | Disjoint `M>=2` pairs sharing high-`fo` PIs | **KEEP — Core A** | `hyp −9`, `sqrt −5`, `sin −1` (`&cec PASS`) in `5–12s` |
| **`move20_v3_catalyst_c11`** | Higher-order ETG arithmetic catalytic substitution | Local arithmetic cones | **KEEP — Secondary** | Fast cleanup; `mult_depth −1` (`4,654`), `log2` trims |
| **`move22_global_kernel_hash_c11`** | Zero-fanout-cap $O(N)$ global `(B, h(B))` kernel clustering | Global `k<=6` kernels | **KEEP — Secondary** | Bandit Arm `UnAbs+M22` |

### B. Layer 2 — Depth Breakers & Geometric / Algebraic Specialists

| Engine | Role / Mechanism | Tier / Status | Verified Impact Highlights |
| :--- | :--- | :--- | :--- |
| **`level_breaker_v7_c11`** | Homotopy dual stress $\lambda_e$ + 2-way 1w/2w Shared-Set Delay-ACD + Move 12 Tripod | **KEEP — Core Depth S** | `hyp −70` (`8.7s`), `sqrt −5`; slashes Size tiebreak levels (`voter −2L`, `twentythree −24L`, `square_size −24L`) |
| **`move17_pencil_multiout_c11`** | Multi-output shared Matrix-Pencil / joint flattening | **KEEP — Secondary** | Bandit arm; edge/tiebreak wins on `log2_depth` |
| **`etg_cat0_c11` (Move 16)** | Global CAT(0) Weiszfeld embedding ($\Phi_{\text{ETG}}, W_u, \rho_{\text{med}}$) + Spectral k-NN | **KEEP — Feature / Edge** | Shaved `−364` edges (`mult −138e`, `voter −73e`, `div −1/−82e`); powers GNN-7/8 features |
| **`move14_atg_dual_c11`** | ATG Dual-Error (`2-adic affine + real-sparse`) + $\nu_2(\hat{f})$ | **KEEP — Feature / Edge** | `twenty_size −1/−20e`; `atgNu2` is a top-5 GNN-8 SIZE weight (`−0.31`) |
| **`move10_affine_c11`** | Walsh-Hadamard affine input-compression & `XOR6` basis rotation | **KEEP — Feature / Prep** | `dimLin` (`−0.44`) & `isAff` (`+0.31`) are top GNN-8 drivers |

### C. Layer 3 — Neural Value & Neutral Move Engines

| Engine | Role / Mechanism | Tier / Status | Verified Impact Highlights |
| :--- | :--- | :--- | :--- |
| **`alphalut_gnn_v8` (`iter5`)** | 60-D Dual-Head 4-GNN Value Ensemble (ETG+ATG+Attribution) + inner SA (`N1–N3` neutral moves) | **KEEP — Core Neural S++** | `91.0%` Train / `86.4%` Val (Member 4 `93.2%`); drives `Wave 6/7` (`voter 941`, `sixteen 9,958`, `twenty 9,635`, `twentythree 9,657`, `square 1,757`) |
| **`alphalut_gnn_v7` (`iter5`)** | 54-D Dual-Head 4-GNN Value Ensemble (diverse architectural partner to `v8`) | **KEEP — Core Neural S++** | `88.6%` Train / `87.4%` Val; scored `7` of `10` wins on `voter_size 953 -> 941`! |

### D. Superseded or Retired Legacy Engines (`24` files -> Archive / Exclude from `v5.0` Production Build)

| Retired / Superseded File(s) | Superseded By / Reason |
| :--- | :--- |
| `move5_deep_c11`, `move6_v4_c11`, `move25_exact_nd_mffc`, `move25_v2_nd_mffc`, `move25_v3_tree_mffc` | Strictly subsumed by **`move25_v2b` + `move25_v4` + `move29`** |
| `move9_sib_ib4_c11`, `move11_plus_eslim_c11`, `move26_joint2_nd_mffc_c11` | Strictly subsumed by **`move26_v2` + `move34`** |
| `move8_odc_c11`, `move23_attr_odc_c11` | Strictly subsumed by **`move30` + `move31_v2`** |
| `move23_v2_global_odc_c11` | **RETIRE:** Random-pattern ODC produced false positives on decoders (`0` verified wins) |
| `move21_koszul_dickson_c11` | **RETIRE:** Clean negative result (`0` hits across all frontiers) |
| `move20_catalytic_borrow`, `move20_v2_catalyst`, `move20d_pin_compress`, `nlb_pincomp` | Strictly subsumed by **`move20_v3` + `move32_v2`** |
| `move24_unabsorb`, `move24_v2_unabsorb` | Strictly subsumed by **`move33_fanout_peel_collapse_c11`** (Case 2a = full unabsorb) |
| `move31_is_acd_sdc_odc_c11`, `move32_bridge_rot_cse_c11` | Strictly upgraded to **`move31_v2`** & **`move32_v2`** |
| `level_breaker_c11`, `level_breaker_v6_c11`, `move12_tripod_c11`, `move18_vsbr_port_spec`, `move19_ttn_radix3` | Unified & superseded by **`level_breaker_v7_c11`** |
| `alphalut_gnn_v3..v6`, `plateau_pump_v2`, `ib4_multigauge_c11` | Superseded by **`alphalut_gnn_v7` + `alphalut_gnn_v8` (`iter5`)** |

---

## 3. How Everything Fits Together: The Unified 4-Layer Architecture

```mermaid
flowchart TD
    S0["Current Frontier Netlist (Size or Depth)"] --> L3
    subgraph L3["Layer 3: Neural-Guided Neutral Exploration (Plateau Walking & Crystal Melting)"]
        G["GNN Value Net V(net) = Sum v_u + Optional Target Policy P(u)"]
        N13["N1-N3: fo=1 Repartition, fo=2 Diamond, Sibling Swap (GNN dV + inner SA T)"]
        N45["N4-N5 (UPGRADE): GNN-Guided Move 33 Crystal-Melting (fo=3,4->2,1) & Move 32 v2 Bridge Rotation"]
        G -->|"rank hot targets v_u / P(u)"| N13
        G -->|"score local dV < 0 or Metropolis"| N45
    end
    N13 --> L1A
    N45 --> L1A
    subgraph L1A["Layer 1A: Fast Exact Basin Drain (~0.1-2s/step)"]
        F1["Move 33 (Peel+Collapse) -> Move 25 v2b (ND-Star) -> Move 26 v2 (2/3-out Joint)"]
        F2["Move 27/28 (Free-Catalysts) -> Move 32 v2 (fo=2..4 Bridge CSE & Edge Trim)"]
        F1 --> F2
    end
    L1A --> L1B
    subgraph L1B["Layer 1B: Deep Exact Basin Drain (on improved / cooled basins)"]
        D1["Move 30 (2-hop SDC+ODC) -> Move 31 v2 (11-leaf Bipartite IS-ACD + Multi-Hop Cat)"]
        D2["Move 25 v4 (Bi-Star) -> Move 29 (Wide-12 Tree) -> Move 34 (3-Triple Joint) -> LBv7 (Tiebreak/Depth)"]
        D1 --> D2
    end
    L1B --> L4
    subgraph L4["Layer 4: Outer Sawtooth SA + Exp3.S Bandit + Verification & Self-Play Flywheel"]
        SA["4-Wave Sawtooth T (0.95 -> 0.00), Uphill Tunneling (allow_up <= +3), Exp3.S Arm Weights"]
        CERT["patch_preserve_blif + Stock ABC cec -n / Staged c4-first AIMD GIA &cec (100% PASS)"]
        TRAIN["Log (pre-harvest, post-harvest) + winning node IDs -> Retrain GNN Iter-k -> Iter-(k+1)"]
    end
    SA -->|"next cycle"| L3
    L4 --> CERT
    L4 --> TRAIN
    TRAIN -.-> G
```

### Three Concrete Architectural Upgrades This Audit Unlocks Next

1. **Upgrade 1 — GNN-Guided Crystal-Melting (`alphalut_gnn_v9` = `v8` + `N4/N5` under $\Delta V$):**
   - Fold **`Move 33 --neutral` (Partial Fanout-Peeling on `fo ∈ {2,3,4}`)** and **`Move 32 v2 --rotate` (`fo ∈ {2,3,4}` Bridge Rotation)** directly into the GNN play loop, gated by the **exact same cached local $\Delta V$ + inner SA temperature $T$**.
   - Why this is huge: `GNN-8`'s Size Head already gives negative (good) weight to `is_fo1 (−0.32)`, `fi_fo1 (−0.24)`, `dimLin (−0.44)`, `atgNu2 (−0.31)` and positive (bad) weight to `is_fo3 (+0.13)` — so it will *selectively* peel `fo == 3` crystals right where peeling creates harvestable `fo == 1/2` cones, without bloating edges everywhere else!
2. **Upgrade 2 — Per-Node Target Prioritization / Policy Head $P(u)$:**
   - Instead of sweeping every gate in topological order (which is slow on `15k–280k` LUT circuits and wastes moves on already-frozen subgraphs), rank candidate sites by **`node_v[u]`** (or a dedicated lightweight binary **Policy Head $P(u)$** trained from self-play logs of *which exact nodes `u` were deleted or modified during `dLUT < 0` harvests*!).
   - On giant Depth tracks (`div_depth`, `sqrt_depth`, `hyp_depth`), top-10% `P(u)` / `node_v[u]` surgical targeting finally lets our **neural neutral moves run on `150k–284k` LUT circuits in seconds**!
3. **Upgrade 3 — Two-Tier Harvest Scheduling (Fast vs Deep Drain):**
   - Currently `Wave 7` runs all 10 exact engines after every single hot SA step. Splitting into a **Fast Drain** (`M33 -> M25v2b -> M26v2 -> M27 -> M32v2`, ~`0.5s`) on hot steps and **Full Deep Drain** (`+ M28 -> M29 -> M30 -> M31v2 -> M34 -> M20v3 -> LBv7`) on cool/promising steps gives **~3x more SA cycles per minute** for the same CPU budget!
