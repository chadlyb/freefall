# Archived Research Prototypes, Legacy Weights & Negative Results (`archive/`)

This directory preserves earlier Freefall generations (`v1–v5`) for full research provenance without cluttering the production optimizer in `tool/`.

- **`archive/src/` (34 `.c` files):** Earlier GNN generations (`v3–v9.2`), early algebraic moves (`move5..14`, `move22`, `zerosat`, `ib4`, `k25_cegar`, `nlb_*`, `plateau_pump*`), and deprecated `move30_exact_2hop_sdc_odc_c11.c` *(known `1/12 NOT_EQUIV` bug on giant `hyp_size` windows — strictly superseded by `tool/src/move31_v2_sdc_odc_c11.c`!)*. Build optionally with `make legacy`.
- **`archive/weights/` (10 `.bin` files):** Legacy `v3–v9.2` checkpoints superseded by `weights/freefall_gnn_v10_iter6.bin` and `weights/freefall_policy_v10_4h.bin`.
- **`archive/scripts/` (15 `.py` files):** Earlier wave orchestrators (`wave6`, `wave7`, `wave8_5`), MCTS prototype, and audited negative-result experiments including `barrier_gadget_opt.py` (`T2.4` — audited across `257` windows on 10 frontier tracks, `0` wins vs `+1`-LUT fission and `0`-LUT ODC-secant).
- **`archive/netlists/`:** Early `EPFL_mem_ctrl` hardened ABC showcase BLIF.
