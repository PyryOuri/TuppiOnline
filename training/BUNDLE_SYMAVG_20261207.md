# Suit-averaging bundle · 7 December 2026

Notebook `training/colab/tuppi_bundle_symavg_20261207.ipynb`, runner `training/tuppi_train/symavg_bundle.py`,
tests `training/tests/test_symavg_bundle.py`. Results: `MyDrive/tuppi_training/runs/bundle_symavg_20261207/`.
It reads the sym bundle's stored ceiling in `runs/bundle_sym_20261206/ceiling/` and never writes there.
Nothing is trained.

## Purpose

P4 is the product network (Nelli 1.7 is the C1H_LOOK lite bot on P4's lite export). P4 is very
inconsistent across suit relabellings: on its own roll-outs only 48% of rows have the same greedy action in
all 24 suit arrangements. The sym bundle (branch `bundle/colab-sym-20261206`, run on an L4 on 7 December
2026) measured that averaging P4's logits over the 24 arrangements at inference, Sym24(P4), beats plain P4 by
**+0.00029 [+0.00018, +0.00040]** on the 32,768 paired 0-0 parity deals. Sym24 chose differently from P4 on
16% of rows.

The product does not average at inference: the lite bot encodes one row and plays the first maximum of one
forward pass (`ai/tuppi_ai/lite.py`, `greedy_action`). The native code has no suit permutations, and
TuppiAI uses suit permutations only as training augmentation (`value.py`).

This bundle answers three questions before any product work:
1. How many views are needed? This is the curve over K at 0-0.
2. Does the gain hold in match play? This is the match-weighted deals.
3. What does it cost per decision on a CPU?

## The view sets (fixed before any run)

Suit relabellings form the group of the 24 arrangements of the four suits.
- The rules make the colour-preserving relabellings exact symmetries: identity, swap the two red suits, swap
  the two black suits, or both (`symmetry.EXACT`, views 0-3).
- A shown card's colour matters, so on **showing (bidding) rows** only those 4 can be used.
- In card play the other arrangements are nearly but not exactly equivalent. Only shown cards keep a trace of
  colour.

The sets are **subgroups**, not random subsets. For a subgroup, SymK is exactly invariant: averaging over a
relabelled position gives the relabelled average, so SymK is itself suit-consistent on its views. A random
subset gives no such property. The tests check it.

| K | Card-play views | Showing views | What it is |
|---|---|---|---|
| 2 | {id, swap both pairs} (views 0, 3) | the same 2 | The order-2 subgroup of the exact symmetries that treats both colours alike |
| 4 | the 4 exact symmetries | the same 4 | The rules' own symmetry group (`sym:` in symmetry.load_net, `view4` in the measurements) |
| 8 | the stabiliser of the colour partition {reds}, {blacks}: the exact 4, plus swapping the two colours as blocks | the exact 4 | The only subgroup strictly between 4 and 24 |
| 24 | all 24 arrangements | the exact 4 | The sym bundle's Sym24, bit for bit (a reproducibility check) |

**Why these K.**
- The subgroups of the 24 arrangements that contain the exact symmetries are exactly 4, 8 and 24. So {4, 8, 24}
  is the complete chain from the rules' symmetries to all arrangements.
- K = 2 is the cheapest non-trivial exact subgroup.
- K = 6 has no such structure. The order-6 subgroups fix one suit and do not contain the exact symmetries, and
  6 coset representatives are not a group. It is not included.
- K = 24 reuses the stored ceiling's exact construction (`Symmetric(p4, views=EXACT, play_views=range(24))`,
  group 4). Its per-deal values must equal the stored ones; the evaluation was shown to be independent of the
  GPU (A0's A100 values replayed on an L4: 4,096 of 4,096 identical).

## Pre-registered rule (verbatim from `symavg_bundle.PREREGISTERED_RULE`)

Pre-registered decision rule (7 December 2026, before any run of this bundle): for each K in {2, 4, 8, 24},
SymK(P4) is worth integrating if (a) its paired 0-0 contrast against plain P4 on the 32,768 parity deals
(PARITY_SEED 2026120120 + chunk start, 8 games per base deal) has a 95% lower bound above 0, AND (b) its paired
match-weighted contrast against plain P4 on 32,768 weighted deals (the arch bundle's weighted screen bank, seed
2026122001 + chunk start, start scores drawn from the score-visit table with seed + chunk start + 1) has a 95%
lower bound above 0. The result is the smallest K that passes, or none. Intervals are normal 95% intervals over
base deals (lockstep.interval), unadjusted; a Bonferroni-adjusted bound over the four K is reported, not gating.
The CPU cost per decision of each K is reported alongside, not gating. SymK averages the logits over its views:
K views on card-play rows, and on showing rows the exact symmetries within the set (2 for K = 2, else 4). The
K = 24 0-0 result on these deals is already known from the sym bundle's ceiling (+0.00029 [+0.00018,
+0.00040]); its rerun is a reproducibility check, so for K = 24 only (b) is new evidence.

**Notes on the rule.**
- **Weighted runs for every K, not only "the best cheap K".** Choosing a K for the weighted deals after
  seeing the 0-0 curve would be a data-dependent choice. Running all four costs about 5 L4 minutes more and
  makes "smallest K that passes" well defined. `compare` needs both screens complete; if a K were missing
  from either, the rule's outcome would be "incomplete" and name no smallest K.
- **Multiplicity.** Four K are tested. The unadjusted rule is what was registered; the Bonferroni bound
  (z = 2.50) is shown next to it.
- **Reproducibility is not gating.** The check records both runtime fingerprints. Exact equality is expected
  on the stored ceiling's runtime (an L4, the same torch/CUDA/cuDNN). On another GPU or software stack, TF32
  rounding can flip near-ties: the A0 replay showed A100 values carrying over to an L4 for A0, which is
  evidence, not a guarantee for Sym24. A mismatch would be reported prominently. It would mean an environment
  difference, not a different conclusion for the other K.

## Parts

| Part | What | L4 hours (est.) |
|---|---|---|
| smoke | Every part at toy size on the GPU. Checks that the view sets are subgroups, that SymK is invariant under its group (max error < 1e-4), that K = 24 is bit-identical to the ceiling's network, a toy stored ceiling reproduced exactly, forced pauses and resumes, and a lost-chunk resume. | 0.01–0.05 |
| curve | SymK(P4) vs plain P4, K = 2, 4, 8, 24, on the 32,768 paired 0-0 parity deals, through the sym bundle's own `paired_zero_screen`. Per-deal values in `curve/kNN/zero_*.json`. | 0.12–0.25 |
| weighted | The same four K on 32,768 match-weighted deals (the arch screen's weighted mode and bank: `SCREEN_SEEDS["weighted"]` = 2026122001, start scores from the score-visit table). Per-deal values in `weighted/kNN/weighted_*.json`. | 0.12–0.25 |
| timing | See the timing method below. | 0.02–0.08 |
| compare | The rule, K-vs-K paired contrasts on the same deals, product cost per K, and the K = 24 reproducibility check against `runs/bundle_sym_20261206/ceiling/screen` (verified against its manifest and chunk provenance). | 0.005–0.03 |

**Timing method.**
- Rows: real rows from P4's own roll-outs (MEASURE_SEED, 32 games, 1,024 choice rows).
- The share of rows where SymK's greedy choice differs from P4's, per K.
- CPU ms per decision for plain P4 and SymK:
  - torch at 1 thread and at the VM's default thread count;
  - one decision (all K views stacked into one forward), 64 decisions per call, the network alone on K rows,
    and a showing decision;
  - the native C MLP (`tc_mlp_forward`, the product's network code) on 1 row vs K rows.
- Each configuration gets a warm-up, then blocks calibrated to at least 20 ms, then 25 interleaved rounds in
  rotating order. The statistic is the median of per-call means (p10/p90 and the minimum are kept).
- This replaces the earlier 8-call batch-1 timing, which was a scheduling artifact.

**Saves and resume.**
- Each screen writes every 4,096-deal chunk with full provenance (seed, score seed, actor id `symK:<P4 sha>`,
  view spec, equity, code revision, runtime fingerprint) and resumes from the chunks on Drive.
- SIGTERM or a kernel interrupt pauses cooperatively after the current chunk, and the cell reports
  "paused cleanly".
- Finished screens are skipped on a rerun (unless a chunk file has gone missing; then only it is recomputed).
  `compare` is recomputed on every call: it reads stored files only and takes seconds.
- A paused `timing` restarts from the beginning (it takes about a minute).
- A part resumed in a later session must get the same GPU model. `ALLOW_RUNTIME_CHANGE` permits only torch,
  CUDA and cuDNN version changes.

**Progress output.**
- A chunk takes 8–28 s on an L4 and prints a line when it finishes.
- `run_cmd` in the notebook prints a "still running" line after 20 s without output (`HEARTBEAT_SECONDS`). On
  the L4 the Mac-side link dropped after 45–75 s of silence.

**GPU.** An L4 or an A100 is allowed (`ALLOW_OTHER_GPU` admits any CUDA GPU). No BF16 is needed: nothing is
trained.

## Budget (L4, 2.73 units per hour)

**Per-chunk model.** Basis: the sym bundle on the L4.
- Sym24 vs P4 took 226 s counted for 32,768 deals (28.1 s per 4,096-deal chunk).
- Plain vs plain (A0's replay) took 7.6 s per chunk.
- Fitting t_chunk ≈ 5.8 s + 0.89 s × (views + 1) gives these times for 32,768 deals:

| K | s per chunk | 32,768 deals |
|---|---|---|
| 2 | 8.5 | 68 s |
| 4 | 10.3 | 82 s |
| 8 | 13.8 | 111 s |
| 24 | 28.1 | 225 s |

**Totals.**
- Curve ≈ 490 s and weighted ≈ 490 s. With process start and loading, each part is about 0.12–0.25 h.
- Timing takes about 1–3 minutes on the CPU. On the Mac the same code took 22 s at 1 and 4
  threads.
- Smoke and compare each take about 1 minute.
- Setup (Drive approval, clone, build, check) takes about 0.1–0.2 h.

| | L4 hours | Units |
|---|---|---|
| Total | 0.4–0.8 | 1.1–2.2 |
| Most likely | ≈ 0.5 | ≈ 1.4 |

One session is enough. At a balance of 12.67 the queue's floor (stop 3 + about 10 minutes of reserve) leaves
ample margin. An A100 would be faster per part but costs more units per hour.

## Mac preview (not a result of this bundle)

On the Mac CPU, the bundle's own timing code ran on P4 (sha cd11fcae…) and its own 1,024 roll-out rows.

**SymK's choice differs from P4's on:**
- K = 2: 13.6% of rows;
- K = 4: 13.3%;
- K = 8: 15.3%;
- K = 24: 16.0% (the sym bundle measured 16%).

So most of the disagreement is already present among the exact symmetries.

**Native C MLP (training build, 1 thread), per decision:**

| K | ms per decision | Multiple of plain |
|---|---|---|
| plain | 0.24 | 1.0 |
| 2 | 0.29 | 1.19 |
| 4 | 0.30 | 1.21 |
| 8 | 0.32 | 1.33 |
| 24 | 0.51 | 2.10 |

- The product's own library and P4 lite export gave 0.23 ms for 1 row, and 0.52 / 0.52 / 0.55 / 0.69 ms
  stacked (2.3–3.0×). That build takes a faster path for a single row than for a few stacked rows, so for
  K = 2 two separate 1-row calls (about 0.46 ms) would be as cheap as one stacked call.
- Torch at 1 thread: 0.34 ms plain and 0.85–1.05 ms for SymK.

**Product cost.** These are the costs of the network call at the root of one card decision. The hosted card
decision p95 of Nelli 1.6/1.7 is about 0.22 s, dominated by the look-ahead. So root averaging costs well
under 1% of a decision at any K. Averaging inside the look-ahead (the network ranking candidate cards, or
play-outs) would multiply that part instead.

## Not in this bundle: a product-like check

A check with averaging only at the root decision of the C1H_LOOK lite bot (Nelli 1.7) is **not included**.
- This repository's `ai/` is the Dan 1.1-era AI source. It has C1H but not the look-ahead (`tb_look_choose`,
  `LiteOptions.look`) or `MODEL_P4`.
- The Nelli 1.7 AI source branch was not pushed.

That check needs Mac or product-side work: a SymK root in `LiteAgent.greedy_action` (and in the look-ahead's
ranking, if wanted), then a paired duplicate screen with the native lite harness.

The greedy SymK-vs-P4 screens here measure the network-level gain, without the safety net or look-ahead. In
the product, those may already fix some of the same mistakes.

## Caveats

- **Common opponent.** The comparison is against plain P4 (greedy, plain sooli heuristic). It is not a test
  against the product's other bots or people.
- **K = 24 at 0-0 is not new evidence** (see the rule).
- **Paired with each other.** The four K share the same deals in each mode, so the K-vs-K contrasts are
  paired. They are reported, not gating.
- **No training-time variance.** P4 is fixed and nothing is fitted, so the intervals cover deal and draw
  noise fully.

## Owner approvals needed before any run

1. **Push.** Push branch `bundle/colab-symavg-20261207`. Both commits are needed: the notebook pins the runner
   commit.
2. **Queue.** Enable the queue config
   `audit_deliverables/tuppi_colab_queue_20261202/queue_symavg_20261207.json`:
   - it starts with `"enabled": false`;
   - load its launchd job or run the queue by hand;
   - approve Drive when an L4 arrives;
   - keep the other queues disabled.
