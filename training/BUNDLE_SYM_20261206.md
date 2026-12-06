# Suit-consistency bundle · 6 December 2026

Notebook `training/colab/tuppi_bundle_sym_20261206.ipynb`, runner `training/tuppi_train/sym_bundle.py`,
tests `training/tests/test_sym_bundle.py`. Results: `MyDrive/tuppi_training/runs/bundle_sym_20261206/`.
It reads the architecture run in `runs/bundle_arch_20261201/` and never writes there.

## Purpose and hypothesis

The architecture bundle (commit 273894d) distilled three students from P4 on the same 50M-decision
teacher set and screened each against plain P4 on the same 32,768 paired 0-0 deals:

| | A0 768x4 MLP | A1 1536x6 MLP | A2 Cardformer |
|---|---|---|---|
| Parity vs P4 | −0.00029 | −0.00007 | +0.00019 |
| Held-out KL | 0.0555 | 0.0311 | 0.0589 |
| view24_all_agree | 0.744 | 0.813 | 0.896 |

The paired contrasts were A2 − A0 +0.00048 (z 8.7) and A1 − A0 +0.00022. The ranking follows
suit-relabelling consistency, not KL. The students learn the suit-averaged teacher (P4 averaged over the
4 exact views, and over all 24 suit arrangements in card play). The parity opponent is plain P4. The
hypothesis: a student that is itself consistent across suit relabellings keeps more of that averaging
gain.

S1 tests this at A0's size and cost. It is A0's exact recipe (768x4 MLP, same teacher and teacher chunks,
same seeds, so the same initial weights and data order, same 19,835-step schedule and optimizer), plus one
extra loss term. If S1 beats A0, a consistent MLP may get A2's benefit at A0's CPU cost, which the product
could use directly.

## The consistency loss

For each training row x the step draws one random non-identity suit view v:
- an exact symmetry (1..3) on showing rows, because a show depends on the card's colour;
- any of the other 23 arrangements (1..23) on card-play rows.

These are the same views the teacher averages over. The extra loss term is the symmetric KL
`0.5 * (KL(p||q) + KL(q||p))` between:
- the student's policy p on x;
- its policy q on the relabelled position, mapped back to the original action ids.

Both policies are taken over the legal actions, and gradients flow through both branches. The total
per-row loss is `KL(teacher || p) + λ * consistency`.

- **Same minimiser.** The teacher's targets are exactly invariant under these views, so the extra term has
  the same minimiser as the distillation loss. It changes which errors the student makes, not what it is
  asked to learn.
- **Permutations.** The views use the existing `symmetry.feature_perm` / `symmetry.action_perm`, as in
  `Symmetric`. A test checks them against `Symmetric.view_logits` and `symmetry.view_of`, and checks that
  they compose like suit relabellings.
- **Deterministic views.** Each step's views come from a CPU generator seeded by
  `SeedSequence([seed, 4, step])`, so a resumed run draws the same views as an uninterrupted one. This is
  tested to be bit-exact on the CPU.
- **Cost.** It adds a second student forward and backward per step, but no teacher work.

## Pre-registered choices (fixed 6 December 2026, before any run)

- **λ = 1.0, one arm (S1).**
  - *Rationale.* The two terms are in the same unit (nats per row). The extra term cannot pull S1 away
    from the teacher at the optimum, because the targets are invariant.
  - *Calibration on existing files.* A read-only check on the Mac CPU (0.5 s) used A0 and P4 from the arch
    run, on 256 rows of P4's measurement roll-outs.
    - A0's consistency KL is about 0.04 (exact views) and 0.05 (24 arrangements). That is about the size
      of its imitation KL (0.053 final, 0.056 held out). So λ = 1 makes consistency a co-equal objective,
      roughly doubling the pressure on the errors the hypothesis is about, without dominating.
    - P4's own consistency KL on the same rows is about 0.43, and its view24_all_agree is 0.49.
  - *Not tuned.* No other λ was tried or will be chosen after seeing results.
- **Single run.** There is one S1 run (one seed). The arch run's students also had one run each. The
  intervals cover deal and draw noise only, not run-to-run variation from distillation.
- **Optional replicate R0.** R0 is A0's recipe (λ = 0) on this bundle's GPU. It is off in the notebook. If
  it is run, it is descriptive only and does not enter the rule. It estimates how much a hardware or
  numerics change alone moves a 768x4 student.

### Decision rule (verbatim from `sym_bundle.PREREGISTERED_RULE`)

Pre-registered decision rule (6 December 2026, before any run): S1 passes if the paired S1 - A0 contrast
at 0-0 has a 95% lower bound above 0. The contrast is per base deal over the arch bundle's parity deals
(32,768 base deals, PARITY_SEED 2026120120 + chunk start, 8 games each, against plain P4 best), using A0's
stored per-deal values from runs/bundle_arch_20261201/distill_a0/parity_gate. If S1 passes, VRPO on S1 is
worth proposing. Reported alongside, not gating: S1 - A2 and S1 - A1 with 95% intervals, and whether S1 keeps
at least half of A2's head start, i.e. mean(S1 - A0) >= 0.5 * mean(A2 - A0) on the same deals. S1 must also
pass the arch bundle's parity gate (mean >= -0.0005 against P4); a failure there is a distillation failure
and S1 does not pass. The consistency weight lambda = 1.0 is fixed; there is one S1 run.

A2's head start on these deals is +0.00048, so "half" means mean(S1 − A0) ≥ about +0.00024.

## Parts

| Part | What | L4 hours (est.) |
|---|---|---|
| smoke | Every part at toy size on the GPU, against a toy arch root, with forced pauses and resumes. The loss is checked to vanish for an invariant network. | 0.05–0.12 |
| p4_consistency | P4's view4/view24 agreement and consistency KL; also Sym4(P4), Sym24(P4) (about 1.0 by construction, a check) and A0/A1/A2. All on one common row set: P4's own measurement roll-outs (`MEASURE_SEED`, 32 games, the first 1,024 choice rows, stored as `rows.npz`). | 0.01–0.05 |
| distill_s1 | S1 fit through the arch bundle's own `distill` path, then the same parity gate (32,768 paired 0-0 deals vs P4, per-deal values saved) and the same `measure_actor` measurements. | 0.35–0.75 |
| distill_r0 | Optional, off: λ = 0 replicate. | 0.30–0.60 |
| compare | Paired S1 − A0, S1 − A2 and S1 − A1 on the stored deals, plus the rule. Measurements side by side: held-out KL and argmax, view4/24 agreement, consistency on the common rows. Interleaved CPU ms/row of S1 vs A0 on the same VM. A replay of A0's first parity chunk (4,096 deals) on this GPU, to show how far stored A100 values carry over. | 0.03–0.10 |
| ceiling | Optional, on: Sym24(P4) vs plain P4 on the parity deals. This is the averaging gain G that a perfect student would keep. The summary reports each student's parity / G. | 0.08–0.25 |

The planning basis is the arch run on an A100. A0's distillation took 522 s counted (teacher collection
plus 19,835 steps), and its parity gate took 52 s.

The L4 estimates assume:
- the teacher's TF32 forward passes and the student steps run 2–3× slower on an L4;
- the second student pass adds about 40–60% to the student step time;
- the native self-play (CPU) is similar if the L4 VM has 8–12 vCPUs.

These assumptions are uncalibrated.

**Cost.**
- Including setup (Drive approval, build, check: about 0.1–0.2 h), one session is about 0.7–1.5 L4 hours.
- At about 5 units per hour, that is roughly 3.5–7.5 units, most likely about 4.5–5.5.
- Without the ceiling: about 3–6 units.

**GPU.**
- An L4 or an A100 is allowed (native BF16 required). `ALLOW_OTHER_GPU` admits any native-BF16 CUDA GPU.
- Every result records the GPU name.
- Parts are not locked to one GPU model across parts.
- Within a part, the arch bundle's runtime-fingerprint checks apply: a part resumed in a later session must
  get the same GPU model.
- The two distillation arms (S1, R0) must run on the same GPU model, because their teacher sets are checked
  to be identical.
- `ALLOW_RUNTIME_CHANGE` permits only torch, CUDA and cuDNN version changes.

**Saves and resume.**
- Saves to Drive every 10 minutes, at a pause, and at the end.
- SIGTERM or a kernel interrupt triggers a cooperative pause: the part checkpoints and exits with code 2,
  and the cell reports "paused cleanly".
- Finished parts are skipped on a rerun.

## Teacher-chunk check

The arch bundle's ledger hashes every teacher chunk: `trajectory_sha256` and `targets_sha256`, for 226
chunks plus the held-out set. S1 regenerates every chunk with the same seeds and compares each one with
A0's ledger on Drive (`distill_a0/fit/chunk_fingerprints.json`, read at run time from the mounted Drive
path). The result is in `distill_s1/fit/teacher_match.json` and in the summary of
`distill_s1/result.json`.

- **Always an error:** a different chunk seed, or a seed manifest different from A0's (a different
  recipe).
- **Strict mode** (`STRICT_TEACHER_MATCH = "auto"`):
  - On A0's exact runtime (A100-SXM4-80GB, the same torch, CUDA and cuDNN), any hash difference stops the
    run. A0, A1 and A2 regenerated identical chunks there.
  - On other hardware (an L4), rounding of the teacher's TF32 logits differs. The targets, and after
    near-ties the trajectories, then differ while the recipe is the same. Mismatches are recorded, not
    fatal, and S1 and A0 then trained on the same distribution rather than the same bytes.
- `always` and `never` override this.

## Caveats

- **Common opponent.** The comparison is through plain P4. It is valid for "which student does better
  against P4", but it is not transitive in general.
- **Stored values from another GPU.** On an L4, A0's stored values come from an A100. The deals and draws
  are identical (paired seeds), but P4's own moves can differ on near-ties, and S1's teacher chunks may
  differ. The A0 replay in `compare` quantifies the first effect.
- **One run per arm.** There is one run per arm (see above).
- **CPU timing.** The CPU numbers are multi-threaded PyTorch on the Colab VM: medians of 5 interleaved
  repeats of 64 calls. S1 has A0's architecture, so equal speed is expected. The timing confirms it on the
  same machine.

## Owner approvals needed before any run

1. **Push.** Push branch `bundle/colab-sym-20261206`. The notebook's `PINNED_COMMIT` names the runner
   commit, and the Code cell refuses anything else.
2. **Queue.** Enable the queue config
   `audit_deliverables/tuppi_colab_queue_20261202/queue_sym_20261206.json`:
   - it starts with `"enabled": false`;
   - set `notebook_sha256` if the notebook changes;
   - load the launchd job (or run the queue by hand).
   - **Do not enable the arch queue at the same time.**
