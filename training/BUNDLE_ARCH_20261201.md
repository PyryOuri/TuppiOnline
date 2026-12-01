# Architecture test Colab bundle · 1 December 2026

The two biggest recent network gains changed the network itself (`512×4 -> 768×4` and suit symmetry), while longer training of the same `768×4` network now yields about `+0.001` per round. Before spending more GPU hours on tuning, this bundle tests one question: **would a bigger network, or a network that reads the play in order, learn more from the same training?**

## Arms and protocol

All three arms start from fresh random initialization, distil from the same teacher — **P4 best** (`runs/bundle_20261129/p4/best_actor.pt`) averaged over 4 exact views for showing and 24 views for card play — on the exact same self-play seed stream (50 million raw decisions), and then receive P4's VRPO recipe for the **same counted GPU time (2.5 h)**.

| Arm | Network | Parameters | Role |
| --- | --- | --- | --- |
| A0 | `768×4` residual MLP (`QNet`), fresh init | ~6.4 M | Control: measures what distillation alone loses so A1 and A2 are compared fairly |
| A1 | `1536×6` residual MLP (`QNet`) | ~31.6 M | Tests whether network capacity is still the bottleneck |
| A2 | `Cardformer` (`4` layers, width `256`, `8` heads; 52 card tokens + 1 context token read from encoder 2) | ~3.2 M | Tests whether reading the play as card-level structure beats the flat row |

1. **Smoke (`smoke`):** Exercises every part at toy size with forced pauses and resumes, and verifies bitwise that A0 (`768×4` `mlp`) with P4/QNet weights reproduces `QNet` logits. Must pass before any full part runs.
2. **Distillation & parity gate (`distill_a0`, `distill_a1`, `distill_a2`):** Trains each fresh student on 50 M teacher decisions (4,096 deals/chunk, batch 2,048, AdamW `1e-4`, BF16 student forwards on CUDA, shared `seed_manifest.json`). Each student then plays a **parity gate**: a paired 0–0 duplicate screen of 32,768 base deals directly against P4 best on fresh recorded seeds (`live heuristic` sooli). The gate passes iff `mean >= -0.0005`. A failing arm stops with status `"distillation failure"` and its VRPO part is skipped.
3. **Equal-compute VRPO (`vrpo_a0`, `vrpo_a1`, `vrpo_a2`):** P4's VRPO recipe (`65,536` deals/iter, `65,536` minibatch, privileged `512×4` critic with `warmup_min=40` / `warmup_max=120`, actor LR `1e-5` cosine to `1e-6` on the `counted_gpu_seconds` clock, `max_kl=0.01`, `ema_decay=0.995`, `sooli_play="solver"`, `eval_sooli_play="heuristic"`, `scores="visits:..."`) stopped when `counted_gpu_seconds >= 2.5 * 3600` (or by the stop guard). Saves every monitor evaluation actor (`evaluations/actor_*.pt`), selects `best_actor.pt` by monitor mean as P4 did, records `equal_iter_actor.pt` if the arm reaches A0's iteration count, and reports monitor performance at the common iteration count `min(iter_arm, iter_a0)`.
4. **Fresh paired screen (`screen`):** Screens every passing arm's `best_actor.pt` and P4 `best_actor.pt` against `vrpo4sym_v1` on the same fresh seed banks: 32,768 base deals at 0–0, 32,768 match-weighted base deals, and 10,000 mirrored match pairs. Every chunk stores per-deal values with SHA-256 and seed provenance. Also records non-gating measurements: 4- and 24-view consistency and CPU inference latency (batch 1 and batch 64).
5. **Pre-registered decision (`decide`):** Loads all verified per-deal arrays, computes paired normal 95% intervals (`p4x.paired_contrasts` convention: `ci95` endpoints, match-win fraction of the two legs), applies the pre-registered rules below, and writes the rule text verbatim into `decide/result.json` and `SUMMARY.json`.
6. **Conditional compression (`compress`):** Runs only if a winner passes both rules 1 and 2. Distils the winner into a `768×4` MLP with the same distillation recipe (winner as 4/24-view teacher), then screens the compressed actor and P4 best on a separate fresh seed bank under the same three-part rule, recording `qualifies_for_mac_gates`.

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

## GPU estimate (~10–12 A100 hours, 1–2 sessions)

| Part | Expected A100 time | Notes |
| --- | --- | --- |
| `smoke` | 0.10 h (~6 min) | Toy sizes, forced resume, A0 == QNet check |
| `distill_a0` | 0.55 h | 50 M decisions + 32,768-deal parity gate |
| `distill_a1` | 0.85 h | 50 M decisions + 32,768-deal parity gate |
| `distill_a2` | 0.85 h | 50 M decisions + 32,768-deal parity gate |
| `vrpo_a0` | 2.50 h counted (~2.65 h wall) | Equal-compute stop at 2.5 h counted GPU time |
| `vrpo_a1` | 2.50 h counted (~2.65 h wall) | Equal-compute stop at 2.5 h counted GPU time |
| `vrpo_a2` | 2.50 h counted (~2.75 h wall) | Equal-compute stop at 2.5 h counted GPU time |
| `screen` | 0.65 h | 4 actors × (32,768 + 32,768 + 10,000) + consistency/CPU bench |
| `decide` | 0.01 h | Paired contrasts & rule evaluation |
| `compress` | 0.80 h (conditional) | Only if a winner passes rules 1 and 2 |
| **Total** | **10.51 h counted (~11.0 h wall)** (**11.31 h / ~11.8 h** with compress) | Cleanly splittable across two ~5.5–6 h Colab sessions |

Suggested two-session split:
- **Session 1 (~5.0 h):** `smoke`, `distill_a0`, `distill_a1`, `distill_a2`, `vrpo_a0`.
- **Session 2 (~6–7 h):** `vrpo_a1`, `vrpo_a2`, `screen`, `decide`, `compress`, `summary`.

Every run prints an expected-vs-counted GPU budget table and rebuilds `SUMMARY.json`.

## Return to the Mac

Send the entire `MyDrive/tuppi_training/runs/bundle_arch_20261201/` directory, including:

- `SUMMARY.json` and `smoke/result.json`
- `distill_{a0,a1,a2}/{result.json,student.pt}` plus `fit/{seed_manifest.json,result.json}` and `parity_gate/{seed_manifest.json,zero_*.json}`
- `vrpo_{a0,a1,a2}/{result.json,fit.json,inputs.json,log.jsonl,best_actor.pt,ema_actor.pt,final_actor.pt}`, `equal_iter_actor.pt` (when reached), `evaluations/`, and `ckpt/`
- `screen/{result.json,seed_manifest.json,measurements.json}` and per-arm chunk directories `screen/{p4,a0,a1,a2}/`
- `decide/result.json`
- `compress/{result.json,seed_manifest.json,compressed_actor.pt}` and `compress/{distill,screen}/` (when compression ran)
