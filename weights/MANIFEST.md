# Pre-Trained Freefall Weights (`weights/`)

These compact binary checkpoints (~404 KB total) are checked directly into git so anyone can run `freefall` out of the box without retraining.

| File | Size | Architecture | Training Data & Validation Metrics | Binary Magic |
| :--- | :---: | :--- | :--- | :---: |
| `freefall_gnn_v10_iter6.bin` | `202 KB` | 66-D Dual-Head (Size/Depth) 4-GNN Ensemble (`Wout_max` + exact 1-hop `z_pre` cache) | Iter-6 `TD(gamma=0.85)`: `335` snapshots, `977` pairwise outcome comparisons (`797` train / `180` zero-leak circuit-grouped val); Member 4 `60.0%` unseen grouped-val RankAcc; `#1` learned feature `foArrSp = -0.20` | `AL10` |
| `freefall_policy_v10_4h.bin` | `27 KB` | 98-D (`[feat[u], h1_mean[u]]`) 4-Head Role-Conditioned Causal Policy `P(u, m)` | `480,050` nodes (`389,884` train / `90,166` strictly unseen grouped-val): Head 0 (`Peel/Fis`) **44.3%** Top-10% (**4.43×**) / **74.8%** Top-20%; Head 1 (`Bridge/Diam`) **46.0%** (**4.60×**) / **77.4%**; Head 2 (`Ash-fo1`) **39.1%** (**3.91×**) / **76.4%**; Head 3 (`Rebind`) 17.0% (1.70×) | `ALP4` |
| `freefall_policy_v10.bin` | `18 KB` | 66-D Single-Head Causal Targeting Policy `P(u)` | Zero-leak circuit-grouped val: `30.6%` Top-10% Recall (`3.06×` lift) | `ALPP` |
| `freefall_gnn_v7_iter5.bin` | `157 KB` | 54-D ETG+ATG+Algebraic Dual-Head 4-GNN Ensemble (diversity arm in `wave_search.py`) | Iter-5 `v5.0`-harvest (`167` snapshots, `515` pairs): `91.0%` Train / `86.4%` Val RankAcc | `ALU7` |

*(Historical `v3–v9.2` weights are preserved in `archive/weights/`. Binary format magic bytes are preserved for backward compatibility with all existing `.bin` weights.)*
