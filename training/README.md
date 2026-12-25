# Training Freefall Weights (`training/`)

Pre-trained weights are checked into `weights/` (`404 KB` total), so retraining is optional. To regenerate TD($\gamma=0.85$) rollout trajectories and retrain both `freefall_gnn_v10_iter6.bin` and `freefall_policy_v10_4h.bin` from scratch:

```bash
# 1. Build production binaries (freefall_gnn_v10 includes --train, --dump-emb, and --train-policy4)
make -j4

# 2. Run the end-to-end Iter-6 TD(gamma=0.85) + 98-D 4-Head Causal Policy pipeline
python3 -u training/collect_iter6_td_causal.py
```

### Zero-Leakage Validation Discipline
All GNN and Policy evaluations use **circuit-grouped splits** (see `training/splits.json`): entire circuits are held out during validation so Top-10%/Top-20% recall and pairwise RankAcc measure true cross-circuit generalization rather than memorizing node neighborhoods.
