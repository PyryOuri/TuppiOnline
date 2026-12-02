# Architecture test Colab bundle · 1 December 2026

The two biggest recent network gains changed the network itself (`512×4 -> 768×4` and suit symmetry), while longer training of the same `768×4` network now yields about `+0.001` per round. Before spending more GPU hours on tuning, this bundle tests one question: **would a bigger network, or a network that reads the play in order, learn more from the same training?**

## Arms and protocol

All three arms start from fresh random initialization, distil from the same teacher — **P4 best** (`runs/bundle_20261129/p4/best_actor.pt`) averaged over 4 exact views for showing and 24 views for card play — on the exact same self-play seed stream (50 million raw decisions), and then receive P4's VRPO recipe for the **same counted GPU time (2.5 h)** with every arm's critic initialized from **P4's iteration-302 training state** (`runs/bundle_20261129/p4`, critic warm-up off). Shared inputs (P4 best hash, P4 iteration-302 state hash, parent hash, offer model presence/hash, equity table hash, score-visit table hash, VRPO budget, arm configs, seeds, and code revision) are frozen in `experiment_manifest.json` (and the checked-out commit hash is pinned in `code_revision.txt`) on the first full part and validated before reusing any completed part.

| Arm | Network | Parameters | Role |
| --- | --- | --- | --- |
| A0 | `768×4` residual MLP (`QNet`), fresh init | ~6.4 M | Control: measures what distillation alone loses so A1 and A2 are compared fairly |
| A1 | `1536×6` residual MLP (`QNet`) | ~31.6 M | Tests whether network capacity is still the bottleneck |
| A2 | `Cardformer` (`4` layers, width `256`, `8` heads; 52 card tokens + 1 context token read from encoder 2) | ~3.2 M | Tests whether reading the play as card-level structure beats the flat row |

1. **Smoke (`smoke`):** Immediately invalidates any prior smoke marker, exercises every part at toy size with forced pauses and resumes, and verifies bitwise that A0 (the declared full `768×4` `mlp` shape) with the actual P4 best checkpoint reproduces `QNet` logits. Full parts require smoke to have passed against the exact P4 hash, full A0 config, and code checkout (and refuse fallback-only smoke).
2. **Distillation & parity gate (`distill_a0`, `distill_a1`, `distill_a2`):** Trains each fresh student on 50 M teacher decisions (4,096 deals/chunk, batch 2,048, AdamW `1e-4` with cosine decay to `1e-5` and grad-norm clip `1.0`, native CUDA BF16 student forwards, shared `seed_manifest.json`, Drive checkpoints every 10 minutes plus pause/end). Records per-chunk teacher trajectory and target fingerprints (`chunk_fingerprints.json`) and verifies identical teacher trajectories across arms. Each student then plays a **parity gate**: a paired 0–0 duplicate screen of 32,768 base deals directly against P4 best on fresh recorded seeds (`live heuristic` sooli). The gate passes iff `mean >= -0.0005`. A failing arm stops with status `"distillation failure"` and its VRPO part is skipped.
3. **Equal-compute VRPO (`vrpo_a0`, `vrpo_a1`, `vrpo_a2`):** Verifies the live `student.pt` hash against the parity-approved hash and required `parity_gate/seed_manifest.json`, and enforces that every arm's VRPO runs on the same GPU model and compatible runtime fingerprint (A100 required unless `ALLOW_OTHER_GPU=True`; strict software-version matching by default, or set `ALLOW_RUNTIME_CHANGE=True` / `--allow-runtime-change` to allow Colab torch/CUDA/cuDNN version updates while still refusing any GPU model or TF32/precision/deterministic flag change). Runs P4's VRPO recipe (`65,536` deals/iter, `65,536` minibatch, privileged `512×4` critic initialized from P4's iteration-302 training state via `Config.critic_init` with `warmup_min=0` / `warmup_max=0` and `actor_ramp=0`, actor LR `1e-5` cosine to `1e-6` on the `counted_gpu_seconds` clock, `max_kl=0.01`, `ema_decay=0.995`, `sooli_play="solver"`, `eval_sooli_play="heuristic"`, `scores="visits:..."`), writing rotating Drive checkpoints every 10 minutes plus at pause and budget end. Saves the budget-reaching learner state before starting any extra terminal monitor evaluation (so a pause/signal resumes the terminal monitor cleanly), saves every monitor evaluation actor (`evaluations/actor_*.pt`), records `selected_checkpoint_sha256` and `overshoot_seconds`, and writes `equal_iter_actor.pt` when an arm reaches A0's iteration count. An arm ending before its counted budget for any reason other than the three-evaluation guard is incomplete and must not be screened; a guard-stopped arm is screened with its best checkpoint and records `"stopped by guard at X counted s"`.
4. **Fresh paired screen (`screen`):** Verifies VRPO completeness, GPU homogeneity, and selected checkpoint hashes, then screens every eligible arm's `best_actor.pt` and P4 `best_actor.pt` against `vrpo4sym_v1` on the same fresh seed banks: 32,768 base deals at 0–0, 32,768 match-weighted base deals, and 10,000 mirrored match pairs. Every chunk stores per-deal values with actor, parent, equity, score-visit, code-revision, runtime-fingerprint, and seed provenance plus per-chunk compute seconds. Also records non-gating measurements (4- and 24-view consistency and CPU inference latency, batch 1 and batch 64), writing each actor's measurement durably as it completes and isolating measurement failures so they never block committing `screen/result.json`.
5. **Pre-registered decision (`decide`):** Validates `screen/seed_manifest.json` against the expected screen configuration and committed VRPO selections, re-checks the screen runtime baseline against VRPO, loads all verified per-deal arrays (strict runtime-fingerprint matching by default; with `ALLOW_RUNTIME_CHANGE=True` / `--allow-runtime-change`, only torch/CUDA/cuDNN version changes are permitted, never GPU model or TF32/precision/deterministic flag changes), computes paired normal 95% intervals (`p4x.paired_contrasts` convention: `ci95` endpoints, match-win fraction of the two legs), applies the pre-registered rules and coordinator additions below, carries the winner's `selected_checkpoint_sha256` and `screen_manifest_sha256` forward, writes the formal decision first from screen results only, and then builds the supplemental equal-iteration report (largest monitored iteration reached by all completed arms, never falling back to an earlier iteration; honoring the deadline, stop flag, and GPU policy for any full-size checkpoint evaluation). Writes the rule text and coordinator additions verbatim into `decide/result.json` and `SUMMARY.json`.
6. **Conditional compression (`compress`):** Recomputes `screen/seed_manifest.json`'s SHA-256 and verifies it against `decide/result.json`'s `screen_manifest_sha256` before both the skip path and the completed/new compression path. Runs only if a winner passes both Rules 1 and 2, verifying that the live `vrpo_{winner}/best_actor.pt` matches the screened `winner_sha256` from `decide/result.json` and `screen/seed_manifest.json`. Distils the winner into a `768×4` MLP with the same distillation recipe (winner as 4/24-view teacher), then screens the compressed actor and P4 best on a separate fresh seed bank under the same three-part rule, recording `qualifies_for_mac_gates`.

## Pre-registered decision rules

Parity gate (pre-registered): each student, against P4, on a paired 0–0 screen of 32,768 deals, must reach a mean of at least −0.0005. An arm that fails is a distillation failure, not an architecture result, and stops there.

Decision rules (verbatim from the approved proposal):

1. **The architecture lever is open** if (A1 − A0) or (A2 − A0) has a paired weighted lower 95% bound > 0, a paired 0-0 lower bound > −0.0005, and a positive match-win contrast.
2. **Worth taking to the product** if that winner also beats P4 best under the same three conditions.
3. **Compression back to product size:**
   - distil the winner into a 768×4 MLP (the same recipe as Step 1, with the winner as teacher);
   - the compressed network must still beat P4 under the same rule;
   - only then does it enter the Mac's causal gates (Nelli 1.6 swap stages, match pairs, harm panel), exactly as P4 did.
4. **If neither arm beats A0, the architecture lever is closed** for this budget. Future GPU time then goes to robustness or human-facing work instead (below).

### Coordinator decisions (pre-registration additions)

- **Finding 8:** if A0 passes parity but A1 and A2 both fail it, or if A0 itself fails parity, the outcome is
  `"inconclusive: distillation failure"`, not `lever_closed`. `lever_closed` requires at least one challenger to have
  completed its VRPO budget and to have failed Rule 1.
- **Finding 9:** if both A1 and A2 pass Rule 1, the winner is the arm that passes Rule 2. If both pass Rule 2, the winner
  is the one with the higher paired weighted mean against P4. If neither passes Rule 2, there is no compression.
- **Finding 3 (selection):**
  - keep P4's best-monitor rule;
  - always run one monitor evaluation at the end of the counted budget, so the terminal actor is a candidate;
  - record the selected checkpoint's sha256, and carry it into the screen, the decision and the compression
    (fixes findings 4 and 10 too).
- **Finding 1:** an arm whose loop ends before its counted budget for any reason other than the guard is incomplete, and
  must not be screened. An arm stopped by the three-evaluation guard is screened with its best checkpoint, and the
  result records "stopped by guard at X counted s".
- **Finding 2:** the equal-iteration report uses exactly the same iteration number for every arm: the largest monitored
  iteration that all completed arms reached. If an arm has no monitor row at that number, evaluate its saved checkpoint
  at that iteration. If none exists, report it as missing rather than substituting.
- **Finding 13:**
  - the full runs require an A100 (stop with a clear message otherwise, unless `ALLOW_OTHER_GPU=True` is set in the
    settings cell);
  - record the GPU name in every part result;
  - every arm's VRPO must run on the same GPU model (check it, and refuse to compare otherwise).
- **Findings 14-15:** make Drive checkpoint writes time-based (every 10 minutes, plus at pause and budget end), and update
  the docs' GPU estimate with an explicit range and the A2 uncertainty. Keep the notebook's wall allowances generous
  enough that a part is never cut short by overhead (pause and resume are fine).

### Coordinator additions (2 December 2026, before any GPU run)

- **Finding H (exact ties):** if both A1 and A2 pass Rules 1 and 2 and have the exact same paired weighted mean
  against P4, break ties by higher paired 0–0 mean against P4, then higher paired match-win mean against P4,
  then A1.
- **Finding I (shared P4 iteration-302 critic initialization):** every arm's VRPO initializes its critic (and
  critic optimizer state) from P4's own training state at iteration 302 (`runs/bundle_20261129/p4`, verified at
  iteration 302 with EMA present, not warm, not stopped) via `Config.critic_init`, with critic-only warm-up
  disabled (`warmup_min = warmup_max = 0`, `actor_ramp = 0`).
- **Finding A (guard-only closure):** `lever_closed` requires at least one challenger that completed its counted
  VRPO budget and failed Rule 1. If Rule 1 has no passer and every screened challenger was guard-stopped (or did
  not complete its counted budget), the outcome is `"inconclusive: no challenger completed its budget"`.
- **Mac test build instead of compression:** this bundle does not run Rule 3 (`RUN_COMPRESS = False` in the
  notebook; the `compress` part stays in the code). If Rules 1 and 2 select a winner, its selected VRPO checkpoint
  (the decision's `winner_sha256`) goes straight to the Mac as a test build and enters the Nelli 1.6 causal gates
  (swap stages, match pairs, harm panel) through a Mac inference path for that architecture. Use in the product
  would need compression or native C/WASM kernels, decided separately later.

## GPU estimate and A2 uncertainty (~11.3–16.6 A100 wall hours without compress; ~12.1–21.6 h with compress)

**Calibration note:** A100 timings for **A2 (Cardformer)** and especially **A2-as-teacher compression** are uncalibrated estimates until timed on the target A100. Parameter count (~3.2 M) is not a proxy for FLOPs: A2's 53 tokens reuse linear weights across every token (~167 M linear MACs/row in its four transformer blocks before attention, vs ~6.3 M for A0). During VRPO, A2 will therefore complete materially fewer iterations per counted hour than A0 or A1, and if A2 wins and enters 24-view teacher compression (~0.9 B transformer forwards across 40 M choice rows), compression alone may take several hours across pause/resume sessions. The notebook wall allowances are deliberately generous (up to 3.5–4.0 h per invocation) so overhead never cuts a part short; interrupting a cell sends `SIGTERM` for a cooperative pause and checkpoint save (bounded to 10 minutes total).

| Part | Estimated A100 wall range | Notebook wall allowance | Timing scope & notes |
| --- | --- | --- | --- |
| `smoke` | 0.10–0.15 h | 0.25 h | Toy sizes, forced resume, A0 == QNet check on P4 best |
| `distill_a0` | 0.50–0.80 h | 2.00 h | 50 M decisions + 32,768-deal parity gate (10-min Drive saves) |
| `distill_a1` | 0.80–1.50 h | 2.50 h | 50 M decisions + 32,768-deal parity gate |
| `distill_a2` | 1.00–2.50 h | 3.50 h | Uncalibrated; 53-token Cardformer student |
| `vrpo_a0` | 2.70–3.10 h wall (2.50 h counted) | 3.50 h | Counted = rollout+update; wall adds monitor evals & 10-min Drive saves |
| `vrpo_a1` | 2.70–3.10 h wall (2.50 h counted) | 3.50 h | Counted = rollout+update; fewer iterations/h than A0 |
| `vrpo_a2` | 2.80–3.30 h wall (2.50 h counted) | 4.00 h | Uncalibrated; fewer iterations/h than A0/A1 |
| `screen` | 0.70–2.00 h | 2.50 h | Up to 4 actors × ~1.04 M games (~4.18 M games total, incl. mirrored matches); A2 inference uncertain |
| `decide` | 0.01–0.10 h | 0.25 h | Paired contrasts, rule evaluation, optional equal-iter checkpoint eval |
| `compress` | 0.80–5.00 h (conditional) | 4.00 h | ~0.8–1.5 h if A1 wins; up to 2.5–5.0+ h if A2 wins (24-view Cardformer teacher; resumable) |
| **Total (no compress)** | **11.3–16.5 h wall** (10.5+ h counted) | — | Typically **2–3 Colab sessions** depending on A2 throughput |
| **Total (with compress)** | **12.1–21.5 h wall** | — | Depends on whether A1 or A2 wins compression |

Suggested multi-session split (untick later `RUN_*` flags or simply pause/resume):
- **Session 1 (~5–7 h):** `smoke`, `distill_a0`, `distill_a1`, `distill_a2`, `vrpo_a0`.
- **Session 2 (~6–8 h):** `vrpo_a1`, `vrpo_a2`, `screen`, `decide`.
- **Compression is off for this run** (Mac test build, see the coordinator additions). `summary` runs at the end of session 2;
  it names the test-build candidate (`mac_test_build`) if one passed Rules 1 and 2.

Every run prints an expected-range vs counted-compute and accumulated-wall budget table and rebuilds `SUMMARY.json`.

## Return to the Mac

Send the entire `MyDrive/tuppi_training/runs/bundle_arch_20261201/` directory, including:

- `SUMMARY.json`, `experiment_manifest.json`, and `smoke/result.json`
- `distill_{a0,a1,a2}/{result.json,student.pt}` plus `fit/{seed_manifest.json,chunk_fingerprints.json,result.json}` and `parity_gate/{seed_manifest.json,zero_*.json}`
- `vrpo_{a0,a1,a2}/{result.json,fit.json,inputs.json,log.jsonl,best_actor.pt,ema_actor.pt,final_actor.pt}`, `equal_iter_actor.pt` (when reached), `evaluations/`, and `ckpt/`
- `screen/{result.json,seed_manifest.json,measurements.json}` and per-arm chunk directories `screen/{p4,a0,a1,a2}/`
- `decide/result.json`
- `compress/{result.json,seed_manifest.json,compressed_actor.pt}` and `compress/{distill,screen}/` (when compression ran)
