# Overnight Colab bundle

Once `bundle/colab-20261129` is available on GitHub, open `training/colab/tuppi_bundle_20261129.ipynb` in Colab, select **A100 GPU** as the runtime, and choose **Run all**. For a private repository, add a Colab secret named `GH_TOKEN` with repository read access. Accept the Drive mount prompt.

The notebook expects `MyDrive/tuppi_training/runs/sym_preflight_v1/best_student.pt` and `MyDrive/tuppi_training/runs/teach_v1/teach/labels/shard_*.npz`. It finds the small network in the checkout and uses `MyDrive/tuppi_training/offer/offer_model.pt` for training when present.

| Part | Expected A100 time |
| --- | --- |
| Smoke | 6 min |
| P1 regression distillation | 1–1.5 h |
| P2 rank-canonical bake | 1–1.5 h |
| P3 equity refit | 0.3–0.5 h |
| P4 VRPO control | 2.5–3 h |
| P5 VRPO with heuristic sooli | 2.5–3 h |

Allow about 8–10 hours on an A100. An L4 can take about 1.7 times as long. Adjust `HOURS` in Settings if needed. A check for the deadline runs between work units, so the last training iteration or evaluation chunk may finish after it.

If smoke fails, fix the error and rerun it before starting any full part. If another part fails or reaches its deadline, rerun that cell to continue from Drive. To skip it on a new Run all, untick its `RUN_P*` flag in Settings. Run P4 and P5 with the same budget and offer model for the paired comparison.

Run **Summary** after the parts you want. Send the whole `MyDrive/tuppi_training/runs/bundle_20261129` directory back to the Mac, including `SUMMARY.json`, the per-part results and the checkpoints. For the score-dependent equity fit, use the exported `table` field directly or call `tuppi_train.equity_refit.load_table()` to pass it to `native.Env`. The release Python `Equity.load()` reconstructs the stationary model from the `model` field.
