# Training (e), first A100 session · prepared 13 December 2026 (NOT run; needs the owner's go)

Notebook `training/colab/tuppi_bundle_traine_20261213.ipynb`, runner `training/tuppi_train/traine_bundle.py`,
tests `training/tests/test_traine_bundle.py`, Mac diagnostic `training/tuppi_train/traine_diag.py`. Design and
reasons: `audit_deliverables/tuppi_training_e_design_20261210/DESIGN_v3.md` (local, not in this repository).

## What it does

| Part | What | A100 wall (estimate) |
|---|---|---|
| `smoke` | Toy end-to-end on the GPU in a temporary folder: exact fork, exact null (actor lambda = critic lambda reproduces the original update), L changes only the actor, resume, horizons, attempts, compare, refusals | 0.05-0.1 h |
| `calibrate` | 3 full-size iterations per arm in a scratch fork (removed after), one attempt-sized duplicate chunk; records seconds per iteration, peak GPU memory and a unit estimate. No gate besides finite values | ~0.1 h |
| `vrpo_c0` | Control: P4's recipe continued from its full iteration-302 state | <= 2.68 h |
| `vrpo_l` | Actor lambda 0.8 on rows of trick 5 and later; critic unchanged | <= 2.68 h |
| `vrpo_lam` (off) | Actor lambda 0.8 on every row | <= 2.68 h |
| `compare` | Every frozen horizon checkpoint against P4 best on one common fresh bank; paired L - C0; nomination | ~0.1-0.25 h |
| `summary` | `SUMMARY.json` | - |

Full plan about 5.9 A100 h (about 77-80 units at 13.1 units/h); both arms stopping at 1.0 h about 2.6 h (about
36 units). One session if the A100 lasts about 6 h, else the next session resumes from Drive.

## Fork and schedule

- Source (default since 2026-12-13): `runs/bundle_arch_20261201/vrpo_a0/ckpt` at iteration 414 (`START = "a0"`). The
  pre-registered A0-vs-P4 Nelli 1.9 duplicate ended A0_BETTER: +0.00092 [+0.00054, +0.00129] per base deal at 21,504
  (audit_deliverables/tuppi_a0_vs_p4_20261213). `START = "p4"` forks `runs/bundle_20261129/p4/ckpt` at iteration 302.
- Reference (the network every frozen checkpoint must beat; monitor, attempts, compare): the start network's tested
  export, `runs/bundle_arch_20261201/vrpo_a0/best_actor.pt` (iteration 390, sha256 842999fd...), or P4 best for p4.
- Kept: actor, critic, both optimizers, EMA, native/torch/CUDA/sampler RNGs, absolute iteration, the self-play seed
  (both arms continue the source's own deal stream), P4's critic recipe and environment (solver sooli, fast offer
  model, score-visit starts).
- Reset per arm: counted-time clock (0), actor schedule origin, monitor best, guard, kill and health counters.
- Actor: cosine 3e-6 -> 1e-6 over 2.5 counted hours (`lr_clock = counted_gpu_seconds`), no ramp, KL cap 0.01, EMA 0.995.
- Monitor: every 25 iterations on its own clock (`eval_offset`), 2,048 base deals at 0-0, fixed seed, against
  the reference. Heuristic only.

## Pre-registered rules (13 December 2026, before any run)

- **Horizons:** the live actor is frozen at 1.0, 1.75 and 2.5 counted hours (`horizons/actor_h*.pt`).
- **Efficacy attempt** for each frozen checkpoint, fresh seeds (`ATTEMPT_SEED_BASE`, distinct per arm, horizon and
  mode): 32,768 match-weighted base deals (score visits) and 32,768 at 0-0, 8 games each, heuristic sooli, against
  the reference. Pass if the weighted z > z(0.025 / (arms x 3)) (2.638 for C0 + L), the 0-0 lower 95% bound > -0.0005 and
  at least 50 nonzero deals.
- **EARLY_STOP** (default on): an arm stops training at its first passing attempt. Off: both arms run 2.5 h.
- **Kill:** after 1.0 counted h, two consecutive monitor means below -0.0010 -> the arm stops (`killed`).
- **Guard:** P4's rule (3 monitor readings significantly below P4 best) -> `guard_stopped`.
- **Health:** any non-finite loss stops with an error (resumable); mean KL > 0.02 for 10 iterations or entropy
  down more than 30% from the first iteration -> `health_stopped`.
- **Compare / nomination:** at most one checkpoint goes to the Mac: among checkpoints whose own attempt passed,
  the highest weighted mean on the common attribution bank (`ATTRIBUTION_SEED`); ties -> later horizon, then c0,
  l, lam. None passed -> no candidate. L - C0 at each common horizon is reported (paired, 95% CI: "l better" /
  "l worse" / "not distinguished"); informational.
- The product decision is NOT made here: the Mac runs the nominated checkpoint in Nelli (DESIGN_v3.md, M1-M2).

## Resume and pause

Drive checkpoints every 10 minutes, at every horizon (the state is committed before the horizon file is
written), at a pause and at the end. Attempts and compare cache every 4,096-deal chunk with provenance (actor
and opponent sha256, seed). A SIGTERM / kernel interrupt pauses after the current iteration or chunk (exit 2 =
the cell's "paused cleanly" message). A complete arm is returned as recorded (horizon hashes checked).
`experiment_manifest.json` freezes START, the arm set, EARLY_STOP, seeds and input hashes; a later invocation with
other settings is refused. Both arms must train on the same GPU model (`ALLOW_OTHER_GPU` to override).

## Send back

The whole `MyDrive/tuppi_training/runs/bundle_traine_20261213/` folder (about 0.5 GB: two arm states, up to six
horizon actors, EMA and final actors, attempt and compare chunks). On the Mac: `audit_deliverables/tuppi_training_e_design_20261210/mac/`.

## Tests

`training/tests/test_traine_bundle.py` (CPU): trick detection (4 rows per trick), exact nulls, L touches only the
actor, eval offset, every rule, toy end-to-end (smoke), pause/resume, early stop on a pass.
On this Mac the training library must share torch's OpenMP runtime: build
`training/build/libtuppi_train_torchomp.so` (see DESIGN_v3.md) and set `TUPPI_NATIVE_LIBRARY` to it.
