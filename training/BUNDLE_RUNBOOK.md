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

## P4X Colab bundle · 1 December 2026

Once `bundle/colab-20261201` is available on GitHub, open `training/colab/tuppi_bundle_20261201.ipynb` in Colab, choose an **A100 GPU**, and run all cells. Use the same Drive and `GH_TOKEN` setup as above. Keep the P4 iteration-302 checkpoint slots and `best_actor.pt` under `MyDrive/tuppi_training/runs/bundle_20261129/p4/`. The notebook also needs the original parent in `runs/sym_preflight_v1/best_student.pt` and the P4 offer model in `offer/offer_model.pt`.

Allow about 1.3–1.8 A100 GPU-hours. Smoke must pass before training. If training or screening is interrupted or reaches its wall-clock allowance, rerun that cell to resume, increasing the per-cell allowance if needed. The training limit stays at one additional counted hour across sessions. A provenance mismatch stops the screen. Restore the inputs recorded in the seed manifest or move the conflicting cache aside and rerun with the original inputs. Use one Colab session per run directory.

Run **Summary** and return `MyDrive/tuppi_training/runs/bundle_20261201/` to the Mac. The summary rebuilds from the current part result and the completed paired chunks. See [the P4X bundle notes](BUNDLE_20261201.md) for the decision rule and files.

## Architecture test Colab bundle · 1 December 2026

Once `bundle/colab-arch-20261201` is available on GitHub, open `training/colab/tuppi_bundle_arch_20261201.ipynb` in Colab, select **A100 GPU**, and run all cells. Use the same Drive and `GH_TOKEN` setup as above. Keep P4's `best_actor.pt` and iteration-302 rotating checkpoint slots under `MyDrive/tuppi_training/runs/bundle_20261129/p4/`, the screen parent under `MyDrive/tuppi_training/runs/sym_preflight_v1/best_student.pt`, and the fast offer model under `MyDrive/tuppi_training/offer/offer_model.pt` (when present).

Allow an estimated **11–16.5 A100 wall hours** without compression (**12–21.5 A100 wall hours** with compression; A2 Cardformer and A2-teacher compression are uncalibrated until timed on the target A100) across 2 sessions (Session 1: Smoke + Distill A0/A1/A2 + VRPO A0; Session 2: VRPO A1/A2 + Screen + Decide + Summary). **Compression is off for this run** (`RUN_COMPRESS = False`): a winner that passes Rules 1 and 2 goes to the Mac as a test build without compression, and `SUMMARY.json` names it under `mac_test_build`. Full runs require an **A100 GPU** (stop with a clear message otherwise unless `ALLOW_OTHER_GPU = True` is set in Settings) and every arm's VRPO must run on the **same GPU model**. The first full part records the checked-out commit hash in `code_revision.txt` / `experiment_manifest.json` on Drive, and later sessions automatically check out that pinned commit (detached). Smoke must pass against the actual P4 best checkpoint and iteration-302 training state (exit code 0) before any full part runs. Each part writes Drive checkpoints every 10 minutes (plus at pause and budget end) to `MyDrive/tuppi_training/runs/bundle_arch_20261201/` and resumes cleanly on re-run after a wall-clock pause or `SIGTERM` (exit code 2 raises an exception in the notebook so **Run all** stops cleanly instead of advancing to later cells). Completed parts skip automatically after validating `experiment_manifest.json`; any arm that fails the distillation parity gate (`mean < -0.0005` vs P4 best) stops with `"distillation failure"` and its VRPO part is skipped. If compression is switched on, it runs only if a winner passes both Rules 1 and 2 (using the coordinator tie-break if both A1 and A2 pass Rule 1).

Run **Summary** to print the expected-vs-counted GPU budget table and rebuild `SUMMARY.json`, then return the entire `MyDrive/tuppi_training/runs/bundle_arch_20261201/` directory to the Mac. See [the architecture bundle notes](BUNDLE_ARCH_20261201.md) for the pre-registered rules, GPU breakdown, and handoff checklist.

## Training (e) first-session Colab bundle · 13 December 2026 (prepared, not run)

Once the owner approves pushing `bundle/colab-traine-20261213`, open `training/colab/tuppi_bundle_traine_20261213.ipynb` in Colab, select **A100 GPU**, and run all cells (or let the Colab queue run it; its config ships disabled). Use the same Drive and `GH_TOKEN` setup as above. Drive must hold `runs/bundle_arch_20261201/vrpo_a0/` (iteration-414 `ckpt/` slots and `best_actor.pt`; the default start since the A0-vs-P4 duplicate ended A0_BETTER) and `offer/offer_model.pt`; for `START = "p4"`, `runs/bundle_20261129/p4/` instead.

Smoke must pass first. Allow about **5.9 A100 hours (about 77-80 units)** with both arms to their 2.5-hour cap, about **2.6 hours (about 36 units)** if both stop at their first fresh-deal pass at 1.0 counted hour. Every part checkpoints to `MyDrive/tuppi_training/runs/bundle_traine_20261213/` every 10 minutes and resumes on re-run; a paused cell (exit code 2) raises "paused cleanly" so Run all stops. Decide `START`, `EARLY_STOP` and `RUN_VRPO_LAM` before the first full part: the runner freezes them. Return the whole run folder to the Mac. See [the training (e) bundle notes](BUNDLE_TRAINE_20261213.md).
