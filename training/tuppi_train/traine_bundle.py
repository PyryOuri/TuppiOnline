"""Resumable Colab runner for training step (e), first A100 session: arms C0 and L.

Both arms fork the full VRPO training state of the start network: the architecture run's A0 at iteration 414
(default since 2026-12-13: the pre-registered A0-vs-P4 Nelli duplicate ended A0_BETTER, +0.00092 [+0.00054,
+0.00129] at 21,504 base deals), or P4 at iteration 302 with --start p4: actor, privileged critic, both
optimizers, EMA, every RNG and the absolute iteration (so both arms continue P4's own self-play deal
stream). Each arm gets its own counted-GPU-time origin and a new actor schedule (cosine 3e-6 -> 1e-6
over 2.5 counted hours, the critic recipe unchanged). The arms differ only in the actor's advantage:

- C0: the original update (privileged Q, lambda 0.95 for actor and critic);
- L:  the actor's trace uses lambda 0.8 on rows of trick 5 and later, 0.95 before; the critic is unchanged;
- lam (optional, off by default): lambda 0.8 for the actor on every row.

The in-training monitor (every 25 iterations, a fixed 2,048-deal bank against the reference) is a heuristic:
it drives the guard, the kill rule and the health checks, nothing else. Efficacy is decided only on
fresh deals for frozen checkpoints: at fixed counted horizons (1.0, 1.75 and 2.5 h) the live actor is
saved and tested against the reference (the start network's tested export: A0 iteration 390, or P4 best) on new seeds (32,768 match-weighted base deals plus a 0-0 harm guard),
with the one-sided 0.025 error split equally over every planned attempt (Bonferroni). With EARLY_STOP an
arm stops training at its first passing attempt. `compare` then values every horizon checkpoint on one
common fresh seed bank (paired L - C0 at common horizons) and nominates at most one checkpoint for the
Mac product test. See training/BUNDLE_TRAINE_20261213.md.
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import shutil
import signal
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import arch_bundle, bundle, checkpoint, device, lockstep, tn, vrpo_gpu
from .arch_bundle import (
    _accumulate_wall,
    _cpu_state_dict,
    _Deadline,
    _git_revision,
    _gpu_name,
    _StopFlag,
    check_runtime_fingerprint_compatible,
    configure_runtime,
)
from .bundle import read_json, sha256
from .equity_refit import write_json
from tuppi_ai import native
from tuppi_ai.best import EQUITY
from tuppi_ai.equity import Equity

ROOT = "runs/bundle_traine_20261213"
P4_BEST_REL = "runs/bundle_20261129/p4/best_actor.pt"
OFFER_REL = "offer/offer_model.pt"
SOURCES = {"p4": ("runs/bundle_20261129/p4", 302), "a0": ("runs/bundle_arch_20261201/vrpo_a0", 414)}
# The reference every frozen checkpoint must beat (monitor, attempts, compare): the start network's tested export.
# a0: the arch run's selected actor (iteration 390, sha256 842999fd..., the network of the A0-vs-P4 duplicate).
REFERENCES = {"p4": P4_BEST_REL, "a0": "runs/bundle_arch_20261201/vrpo_a0/best_actor.pt"}

ARMS = {
    "c0": dict(lam_actor=-1.0, lam_actor_from_trick=0),
    "l": dict(lam_actor=0.8, lam_actor_from_trick=5),
    "lam": dict(lam_actor=0.8, lam_actor_from_trick=0),
}
DEFAULT_ARMS = ("c0", "l")
ARM_ORDER = ("c0", "l", "lam")

# Pre-registered constants (13 December 2026, before any run).
BUDGET_HOURS = 2.5
HORIZONS = (1.0, 1.75, 2.5)                   # counted GPU hours; the last is the budget
TOY_HORIZON_ITERS = (2, 3, 4)                 # toy runs: iterations after the fork
ALPHA_TOTAL = 0.025                           # one-sided, split over every planned attempt
EFFICACY_N = 32768                            # base deals per mode and attempt (8 games each)
CHUNK = 4096
ZERO_HARM = -0.0005                           # 0-0 lower 95% bound must stay above this
MIN_NONZERO = 50
KILL_AFTER_HOURS = 1.0
KILL_MARGIN = -0.0010                         # two consecutive monitor means below this -> killed
HEALTH_KL, HEALTH_KL_STREAK, HEALTH_ENTROPY_DROP = 0.02, 10, 0.30
LR_ACTOR, LR_FINAL = 3e-6, 1e-6
MONITOR_SEED = 2026121310
ATTEMPT_SEED_BASE = 2026121400_000            # + 10^7 * arm index + 10^6 * horizon index (+ 5 * 10^5 for 0-0)
ATTRIBUTION_SEED = 2026121900_000
SAVE_MINUTES = 10.0
WALL_HOURS = dict(smoke=0.3, calibrate=0.4, vrpo_c0=3.2, vrpo_l=3.2, vrpo_lam=3.2, compare=0.6)
UNITS_PER_A100_HOUR = 13.1


# --------------------------------------------------------------------------------- statistics
def alpha_per_attempt(arms) -> float:
    return ALPHA_TOTAL / (len(tuple(arms)) * len(HORIZONS))


def z_critical(alpha: float) -> float:
    return statistics.NormalDist().inv_cdf(1.0 - alpha)


def describe(values: np.ndarray) -> dict:
    values = np.asarray(values, np.float64)
    n = len(values)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if n > 1 else 0.0
    se = sd / math.sqrt(n) if n > 1 else 0.0
    return dict(n=n, mean=mean, sd=sd, se=se, z=(mean / se if se > 0 else 0.0),
                ci95=[mean - 1.96 * se, mean + 1.96 * se], nonzero=int(np.count_nonzero(values)))


def attempt_verdict(weighted: dict, zero: dict, alpha: float) -> dict:
    """Pre-registered efficacy rule for one frozen checkpoint against the reference on fresh deals."""
    crit = z_critical(alpha)
    checks = dict(weighted_z=weighted["z"] > crit, zero_harm=zero["ci95"][0] > ZERO_HARM,
                  nonzero=weighted["nonzero"] >= MIN_NONZERO)
    return dict(passed=all(checks.values()), checks=checks, alpha=alpha, z_critical=crit)


def kill_update(streak: int, mean: float, counted_hours: float) -> int:
    """Consecutive monitor readings below KILL_MARGIN after KILL_AFTER_HOURS (earlier readings reset)."""
    if counted_hours < KILL_AFTER_HOURS:
        return 0
    return streak + 1 if mean < KILL_MARGIN else 0


def health_update(state: dict, row: dict) -> str:
    """Updates the persisted health counters with one training row; returns a stop reason or ''."""
    for key in ("critic_loss", "entropy", "adv_std"):
        if row.get(key) is not None and not math.isfinite(row[key]):
            raise RuntimeError(f"nonfinite {key} at iteration {row.get('iteration')}")
    if row.get("kl") is not None and not math.isfinite(row["kl"]):
        raise RuntimeError(f"nonfinite kl at iteration {row.get('iteration')}")
    if state.get("entropy0") is None:
        state["entropy0"] = row["entropy"]
    if row.get("kl") is not None:
        state["kl_streak"] = state.get("kl_streak", 0) + 1 if row["kl"] > HEALTH_KL else 0
    if state.get("kl_streak", 0) >= HEALTH_KL_STREAK:
        return f"health: mean KL above {HEALTH_KL} for {HEALTH_KL_STREAK} iterations"
    if row["entropy"] < (1.0 - HEALTH_ENTROPY_DROP) * state["entropy0"]:
        return f"health: entropy {row['entropy']:.4f} fell more than {HEALTH_ENTROPY_DROP:.0%} from {state['entropy0']:.4f}"
    return ""


def nominate(candidates: list[dict]) -> dict | None:
    """Pre-registered: among checkpoints whose own fresh attempt passed, the highest match-weighted mean
    on the common attribution deals; ties go to the later horizon, then to arm order c0, l, lam."""
    passed = [c for c in candidates if c.get("attempt_passed")]
    if not passed:
        return None
    return max(passed, key=lambda c: (c["attribution_weighted_mean"], c["horizon"], -ARM_ORDER.index(c["arm"])))


# --------------------------------------------------------------------------------- duplicates
def duplicate_values(actor: Path, opponent: Path, out: Path, mode: str, size: int, seed: int,
                     dev: torch.device, until, chunk: int) -> np.ndarray | None:
    """Per-base-deal values (8 games each, heuristic sooli) of `actor` against `opponent`, cached per chunk
    with provenance; None if the deadline came first (the cached chunks are kept for the resume)."""
    hashes = dict(actor_sha256=sha256(actor), parent_sha256=sha256(opponent))
    a, b = (arch_bundle.arch.load(path, dev) for path in (actor, opponent))
    if a.encoder != b.encoder:
        raise ValueError("duplicate networks differ in encoder")
    ca, cb = (lockstep.TorchGreedy(net, dev, a.encoder) for net in (a, b))
    env = native.Env(8 * min(size, chunk), 1, Equity.load(EQUITY).table, single_deal=True, encoder=a.encoder)
    env.set_sooli(play_heur=True)
    visits = lockstep.ScoreVisits(bundle.VISITS)
    out.mkdir(parents=True, exist_ok=True)
    values = []
    for start in range(0, size, chunk):
        n = min(chunk, size - start)
        path = out / f"{mode}_{start:06d}.json"
        provenance = bundle.chunk_provenance(hashes, mode, start, n, seed)
        data = read_json(path)
        if data is not None:
            bundle.check_chunk(path, data, provenance, mode)
        else:
            if until <= time.monotonic():
                return None
            score = visits.duplicate_scores(n, provenance["score_seed"]) if mode == "weighted" else (0, 0)
            v = lockstep.duplicate_eval(env, ca, cb, n, 3, C.c_uint64(provenance["seed"]), a.encoder, score=score)
            data = dict(values=v.tolist())
            write_json(path, dict(**data, provenance=provenance))
        values.extend(data["values"])
    return np.asarray(values)


def attempt_seed(arm: str, h_index: int, mode: str) -> int:
    return ATTEMPT_SEED_BASE + 10**7 * ARM_ORDER.index(arm) + 10**6 * h_index + (5 * 10**5 if mode == "zero" else 0)


# --------------------------------------------------------------------------------- learner
class TraineLearner(arch_bundle._BundledVRPOLearner):
    """The arch bundle's fingerprinted learner plus persisted health and kill counters."""

    def __init__(self, cfg, out, dev=None, *, runtime_fp=None, allow_runtime_change=False):
        self.traine = dict(kill_streak=0, kl_streak=0, entropy0=None)
        super().__init__(cfg, out, dev, runtime_fp=runtime_fp, allow_runtime_change=allow_runtime_change)

    def _checkpoint_extra(self) -> dict:
        return {**super()._checkpoint_extra(), "traine": dict(self.traine)}

    def _on_restore(self, saved: dict) -> None:
        super()._on_restore(saved)
        self.traine = {**dict(kill_streak=0, kl_streak=0, entropy0=None), **(saved.get("traine") or {})}


# --------------------------------------------------------------------------------- runner
class TraineBundle:
    def __init__(self, drive: Path, dev: torch.device, *, start: str = "a0", arms=DEFAULT_ARMS,
                 early_stop: bool = True, offer_model: str = "", p4_best: Path | None = None,
                 source: Path | None = None, source_iteration: int | None = None, toy: bool = False,
                 save_minutes: float = SAVE_MINUTES, stop_flag: _StopFlag | None = None,
                 allow_runtime_change: bool = False, allow_other_gpu: bool = False, root: Path | None = None):
        if start not in SOURCES:
            raise ValueError(f"start must be one of {sorted(SOURCES)}")
        arms = tuple(arms)
        if not arms or any(a not in ARMS for a in arms) or "c0" not in arms:
            raise ValueError("arms must include c0 and only c0, l, lam")
        self.drive, self.dev, self.start, self.arms, self.early_stop = Path(drive), dev, start, arms, early_stop
        self.root = Path(root) if root is not None else self.drive / ROOT
        self.offer = offer_model
        self.p4_best = Path(p4_best) if p4_best is not None else self.drive / REFERENCES[start]   # the reference
        rel, it = SOURCES[start]
        self.source = Path(source) if source is not None else self.drive / rel
        self.source_iteration = source_iteration if source_iteration is not None else it
        self.toy, self.save_minutes = toy, save_minutes
        self.stop_flag = stop_flag or _StopFlag()
        self.allow_runtime_change, self.allow_other_gpu = allow_runtime_change, allow_other_gpu
        self.n, self.chunk = (8, 4) if toy else (EFFICACY_N, CHUNK)
        self.alpha = alpha_per_attempt(arms)

    # ----------------------------------------------------------- manifest
    def manifest(self) -> dict:
        return dict(
            bundle="traine_20261213", code_revision=_git_revision(), start=self.start,
            source=str(self.source), source_iteration=self.source_iteration, arms=list(self.arms),
            early_stop=self.early_stop, toy=self.toy, budget_hours=BUDGET_HOURS, horizons=list(HORIZONS),
            alpha_total=ALPHA_TOTAL, alpha_per_attempt=self.alpha, efficacy_n=self.n, zero_harm=ZERO_HARM,
            lr_actor=LR_ACTOR, lr_final=LR_FINAL, monitor_seed=MONITOR_SEED,
            attempt_seed_base=ATTEMPT_SEED_BASE, attribution_seed=ATTRIBUTION_SEED,
            reference=str(self.p4_best), p4_best_sha256=sha256(self.p4_best), offer_sha256=sha256(self.offer) if self.offer else None,
            arm_settings={a: ARMS[a] for a in self.arms})

    def ensure_manifest(self) -> dict:
        path = self.root / "experiment_manifest.json"
        current = self.manifest()
        saved = read_json(path)
        if saved is None:
            self.root.mkdir(parents=True, exist_ok=True)
            write_json(path, current)
            (self.root / "code_revision.txt").write_text(current["code_revision"] + "\n")
            return current
        diffs = [k for k in sorted(set(saved) | set(current)) if saved.get(k) != current.get(k)]
        if diffs:
            raise ValueError(f"{path}: this invocation differs from the frozen run on {diffs}; "
                             "use the same settings (START, arms, EARLY_STOP, inputs) or a new run directory")
        return saved

    # ----------------------------------------------------------- arm config and fork
    def overrides(self, arm: str) -> dict:
        o = dict(
            init=str(self.p4_best), panel=str(self.p4_best), offer_model=self.offer, critic_init="",
            scores=f"visits:{bundle.VISITS}", lr_schedule="cosine", lr_actor=LR_ACTOR, lr_final=LR_FINAL,
            lr_clock="counted_gpu_seconds", lr_decay_hours=BUDGET_HOURS, actor_ramp=0, max_kl=0.01,
            ema_decay=0.995, warmup_min=0, warmup_max=0, eval_every=25, eval_base=2048, eval_seed=MONITOR_SEED,
            eval_offset=self.source_iteration, eval_sooli_play="heuristic", sooli_play="solver",
            stop_patience=3, save_minutes=1e9, milestone_every=0, games_per_iter=65536, minibatch=65536,
            collector="lockstep", actor_config=None, **ARMS[arm])
        if self.toy:
            o.update(eval_every=1, eval_base=8, games_per_iter=8, minibatch=64)
        return o

    def fork(self, arm: str, out: Path, runtime_fp: dict) -> dict:
        path, info = arch_bundle.resolve_p4_state(self.source, expected_iteration=self.source_iteration)
        state = torch.load(path, map_location="cpu", weights_only=False)
        if sha256(path) != info["sha256"]:
            raise ValueError(f"{path}: source state changed while loading")
        if bool(state["config"].get("offer_model")) != bool(self.offer):
            raise ValueError("supply the offer model the source run trained with (or none if it had none)")
        source_clock = dict(seconds=state["seconds"], counted_gpu_seconds=state.get("counted_gpu_seconds"),
                            actor_start_seconds=state.get("actor_start_seconds"))
        cfg = {**state["config"], **self.overrides(arm)}
        cfg = {k: v for k, v in cfg.items() if k in vrpo_gpu.Config.__dataclass_fields__}
        state.update(config=cfg, seconds=0.0, counted_gpu_seconds=0.0, actor_start_seconds=0.0,
                     best=dict(mean=None, iteration=None), below=0, stopped="", last_row=None,
                     runtime_fingerprint=runtime_fp, runtime_fingerprints=[runtime_fp],
                     traine=dict(kill_streak=0, kl_streak=0, entropy0=None))
        for key in ("format", "saved_at"):
            state.pop(key, None)
        checkpoint.Rotating(out / "ckpt").save(state)
        inputs = dict(arm=arm, start=self.start, source=info, source_clock=source_clock,
                      p4_best_sha256=sha256(self.p4_best), offer_sha256=sha256(self.offer) if self.offer else None,
                      gpu_name=_gpu_name(self.dev), runtime_fingerprint=runtime_fp, config=cfg)
        write_json(out / "inputs.json", inputs)
        return inputs

    def open(self, arm: str, out: Path, runtime_fp: dict) -> tuple[TraineLearner, dict]:
        inputs = read_json(out / "inputs.json")
        if checkpoint.Rotating(out / "ckpt").load() is None:
            inputs = self.fork(arm, out, runtime_fp)
        elif inputs is None:
            raise ValueError(f"{out}: checkpoint without inputs.json; refusing to resume")
        if inputs["p4_best_sha256"] != sha256(self.p4_best):
            raise ValueError("the reference network differs from the arm's saved inputs")
        if inputs["offer_sha256"] != (sha256(self.offer) if self.offer else None):
            raise ValueError("offer model differs from the arm's saved inputs")
        if inputs["gpu_name"] != _gpu_name(self.dev) and not self.allow_other_gpu:
            raise ValueError(f"vrpo_{arm} started on {inputs['gpu_name']}, now {_gpu_name(self.dev)}; "
                             "pass --allow-other-gpu to accept")
        cfg = vrpo_gpu.Config(**inputs["config"])
        learner = TraineLearner(cfg, out, self.dev, runtime_fp=runtime_fp,
                                allow_runtime_change=self.allow_runtime_change)
        if learner.iteration < self.source_iteration or learner.warm:
            raise ValueError(f"{out}: restored state is not a continuation of the fork")
        native.set_offer_model(learner._offer)
        return learner, inputs

    # ----------------------------------------------------------- horizons and attempts
    def progress(self, learner) -> float:
        """Counted hours (toy: iterations after the fork mapped onto HORIZONS)."""
        if not self.toy:
            return learner.counted_gpu_seconds / 3600.0
        done = learner.iteration - self.source_iteration
        reached = [h for h, k in zip(HORIZONS, TOY_HORIZON_ITERS) if done >= k]
        return reached[-1] if reached else 0.0

    def horizon_path(self, out: Path, h: float) -> Path:
        return out / "horizons" / f"actor_h{h:.2f}.pt"

    def capture(self, learner, out: Path, h: float) -> Path:
        path = self.horizon_path(out, h)
        if not path.is_file():
            checkpoint.atomic_save(dict(config=learner.actor.config, state=_cpu_state_dict(learner.actor),
                                        iteration=learner.iteration, horizon_hours=h,
                                        counted_gpu_seconds=learner.counted_gpu_seconds), path)
        return path

    def attempt(self, arm: str, out: Path, h: float, until) -> dict | None:
        h_index = HORIZONS.index(h)
        actor = self.horizon_path(out, h)
        res_path = out / "attempts" / f"h{h:.2f}.json"
        res = read_json(res_path)
        if res is not None:
            if res["actor_sha256"] != sha256(actor):
                raise ValueError(f"{res_path}: attempt was for another checkpoint")
            return res
        native.set_offer_model(None)
        vals = {}
        for mode in ("weighted", "zero"):
            v = duplicate_values(actor, self.p4_best, out / "attempts" / f"h{h:.2f}", mode, self.n,
                                 attempt_seed(arm, h_index, mode), self.dev, until, self.chunk)
            if v is None:
                return None
            vals[mode] = describe(v)
        verdict = attempt_verdict(vals["weighted"], vals["zero"], self.alpha)
        res = dict(arm=arm, horizon_hours=h, actor_sha256=sha256(actor), opponent=f"reference ({self.start} export)",
                   seeds={m: attempt_seed(arm, h_index, m) for m in ("weighted", "zero")}, **vals, **verdict)
        write_json(res_path, res)
        print(f"[{arm}] efficacy attempt at {h} h: weighted {vals['weighted']['mean']:+.5f} "
              f"(z {vals['weighted']['z']:.2f} vs {verdict['z_critical']:.2f}), 0-0 {vals['zero']['mean']:+.5f} "
              f"-> {'PASS' if verdict['passed'] else 'no pass'}", flush=True)
        return res

    # ----------------------------------------------------------- one arm
    def vrpo(self, arm: str, until) -> dict:
        if arm not in self.arms:
            raise ValueError(f"arm {arm!r} is not enabled in this run ({self.arms})")
        self.ensure_manifest()
        out = self.root / f"vrpo_{arm}"
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "result.json"
        existing = read_json(result_path)
        if existing and existing.get("complete"):
            for h, rec in existing["horizons"].items():
                if sha256(self.horizon_path(out, float(h))) != rec["sha256"]:
                    raise ValueError(f"vrpo_{arm}: horizon {h} checkpoint differs from its recorded hash")
            return existing
        deadline = until if isinstance(until, _Deadline) else _Deadline(until, self.stop_flag)
        runtime_fp = configure_runtime(self.dev, tf32=True)
        t_wall = time.perf_counter()
        learner, inputs = self.open(arm, out, runtime_fp)
        budget_h = HORIZONS[-1]
        status, reason, last_save = "", "", time.monotonic()
        tested: set[float] = set()          # horizons whose attempt result this invocation already holds
        try:
            while True:
                # capture and test every horizon already reached (also after a resume)
                for h in HORIZONS:
                    if h not in tested and self.progress(learner) + 1e-12 >= h:
                        self.capture(learner, out, h)
                        res = self.attempt(arm, out, h, deadline)
                        native.set_offer_model(learner._offer)
                        if res is None:
                            return self._pause(arm, out, learner, existing, t_wall, runtime_fp,
                                               f"paused during the efficacy attempt at {h} h")
                        tested.add(h)
                        if res["passed"] and self.early_stop and not status:
                            status, reason = "efficacy_pass", f"efficacy attempt passed at {h} counted h"
                if status:
                    break
                if self.progress(learner) + 1e-12 >= budget_h:
                    status, reason = "completed_budget", "counted GPU budget reached"
                    break
                if learner.stopped:
                    status, reason = "guard_stopped", learner.stopped
                    break
                if deadline <= time.monotonic():
                    learner.save()
                    return self._pause(arm, out, learner, existing, t_wall, runtime_fp,
                                       "paused by signal" if self.stop_flag else "paused at the wall-clock limit")
                row = learner.iterate()
                stop = health_update(learner.traine, row)
                if "eval" in row:
                    mean = row["eval"][learner.panel[0][0]][0]
                    learner.traine["kill_streak"] = kill_update(learner.traine["kill_streak"], mean,
                                                                learner.counted_gpu_seconds / 3600.0)
                    if learner.traine["kill_streak"] >= 2:
                        status, reason = "killed", (f"two consecutive monitor readings below {KILL_MARGIN} "
                                                    f"after {KILL_AFTER_HOURS} counted h")
                if stop and not status:
                    status, reason = "health_stopped", stop
                print(f"[{arm}] {vrpo_gpu.brief(row)} | counted {learner.counted_gpu_seconds:.0f}s", flush=True)
                if status:
                    break
                pending = [h for h in HORIZONS if not self.horizon_path(out, h).is_file()]
                if pending and self.progress(learner) + 1e-12 >= pending[0]:
                    learner.save()          # commit the state the horizon checkpoint is taken from
                    last_save = time.monotonic()
                elif time.monotonic() - last_save >= self.save_minutes * 60.0:
                    learner.save()
                    last_save = time.monotonic()
        finally:
            native.set_offer_model(None)
        learner.save()
        learner.save_ema()
        checkpoint.atomic_save(dict(config=learner.actor.config, state=_cpu_state_dict(learner.actor),
                                    iteration=learner.iteration, counted_gpu_seconds=learner.counted_gpu_seconds),
                               out / "final_actor.pt")
        horizons = {}
        for h in HORIZONS:
            path = self.horizon_path(out, h)
            if path.is_file():
                att = read_json(out / "attempts" / f"h{h:.2f}.json")
                horizons[f"{h:.2f}"] = dict(sha256=sha256(path), passed=bool(att and att["passed"]),
                                            weighted=att and att["weighted"], zero=att and att["zero"])
        res = dict(complete=True, arm=arm, status=status, reason=reason, eligible=status in
                   ("efficacy_pass", "completed_budget"), iterations=learner.iteration,
                   fork_iteration=self.source_iteration, actor_iterations=learner.actor_iters,
                   counted_gpu_seconds=learner.counted_gpu_seconds, monitor_best=learner.best,
                   gpu_name=_gpu_name(self.dev), runtime_fingerprint=runtime_fp, horizons=horizons,
                   **_accumulate_wall(existing, time.perf_counter() - t_wall))
        write_json(result_path, res)
        return res

    def _pause(self, arm, out, learner, existing, t_wall, runtime_fp, reason) -> dict:
        res = dict(complete=False, arm=arm, status="in_progress", reason=reason, iterations=learner.iteration,
                   counted_gpu_seconds=learner.counted_gpu_seconds, gpu_name=_gpu_name(self.dev),
                   runtime_fingerprint=runtime_fp, **_accumulate_wall(existing, time.perf_counter() - t_wall))
        write_json(out / "result.json", res)
        return res

    # ----------------------------------------------------------- compare and nominate
    def compare(self, until) -> dict:
        self.ensure_manifest()
        out = self.root / "compare"
        arm_results = {a: read_json(self.root / f"vrpo_{a}" / "result.json") for a in self.arms}
        missing = [a for a, r in arm_results.items() if not (r and r.get("complete"))]
        if missing:
            raise RuntimeError(f"finish {', '.join('vrpo_' + a for a in missing)} before compare")
        native.set_offer_model(None)
        per, values = [], {}
        for arm in self.arms:
            for h, rec in arm_results[arm]["horizons"].items():
                actor = self.horizon_path(self.root / f"vrpo_{arm}", float(h))
                if sha256(actor) != rec["sha256"]:
                    raise ValueError(f"{actor}: differs from the arm's recorded hash")
                vals = {}
                for k, mode in enumerate(("weighted", "zero")):
                    v = duplicate_values(actor, self.p4_best, out / f"{arm}_h{h}", mode, self.n,
                                         ATTRIBUTION_SEED + 5 * 10**5 * k, self.dev, until, self.chunk)
                    if v is None:
                        res = dict(complete=False, reason="paused during the attribution duplicates")
                        write_json(out / "result.json", res)
                        return res
                    vals[mode] = v
                values[(arm, h)] = vals
                per.append(dict(arm=arm, horizon=float(h), sha256=rec["sha256"], attempt_passed=rec["passed"],
                                arm_status=arm_results[arm]["status"],
                                attribution_weighted_mean=float(vals["weighted"].mean()),
                                attribution=dict(weighted=describe(vals["weighted"]), zero=describe(vals["zero"]))))
        contrasts = {}
        for other in (a for a in self.arms if a != "c0"):
            for h in sorted(set(arm_results["c0"]["horizons"]) & set(arm_results[other]["horizons"])):
                d = {m: describe(values[(other, h)][m] - values[("c0", h)][m]) for m in ("weighted", "zero")}
                lo, hi = d["weighted"]["ci95"]
                d["reading"] = (f"{other} better" if lo > 0 else f"{other} worse" if hi < 0 else "not distinguished")
                contrasts[f"{other}_minus_c0@{h}"] = d
        chosen = nominate(per)
        res = dict(complete=True, checkpoints=per, contrasts=contrasts, nominated=chosen,
                   rule=("Nominated for the Mac product test: among horizon checkpoints whose own fresh efficacy "
                         "attempt passed, the highest match-weighted mean against the reference on the common "
                         "attribution deals (ties: later horizon, then c0, l, lam). None passed: no candidate."))
        write_json(out / "result.json", res)
        return res


# --------------------------------------------------------------------------------- calibrate
def calibrate(runner: TraineBundle, until, iterations: int = 3) -> dict:
    """Full-size timing of a few iterations per arm in a scratch copy, plus one efficacy-sized chunk.
    Recorded only (no gate besides finite losses and fitting in memory); the scratch state is removed."""
    out = runner.root / "calibrate"
    done = read_json(out / "result.json")
    if done and done.get("complete"):
        return done
    runner.ensure_manifest()
    runtime_fp = configure_runtime(runner.dev, tf32=True)
    rows = {}
    for arm in runner.arms:
        scratch = out / f"scratch_{arm}"
        shutil.rmtree(scratch, ignore_errors=True)
        if runner.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(runner.dev)
        learner, _ = runner.open(arm, scratch, runtime_fp)
        arm_rows = []
        try:
            for _ in range(iterations):
                if until <= time.monotonic():
                    break
                row = learner.iterate()
                health_update(learner.traine, row)
                arm_rows.append({k: row.get(k) for k in ("iteration", "rows", "total_s", "rollout_s", "update_s",
                                                         "prep_s", "kl", "entropy", "critic_loss")})
        finally:
            native.set_offer_model(None)
        peak = torch.cuda.max_memory_allocated(runner.dev) / 2**30 if runner.dev.type == "cuda" else None
        rows[arm] = dict(rows=arm_rows, peak_gpu_gib=peak)
        del learner
        shutil.rmtree(scratch, ignore_errors=True)
    t0 = time.perf_counter()
    n = min(runner.chunk, runner.n)
    v = duplicate_values(runner.p4_best, runner.p4_best, out / "attempt_timing", "weighted", n, 1, runner.dev,
                         until, runner.chunk)
    attempt_s = (time.perf_counter() - t0) * (2 * runner.n / n)
    per_iter = {a: float(np.median([r["total_s"] for r in d["rows"][1:] or d["rows"]])) if d["rows"] else None
                for a, d in rows.items()}
    arm_hours = BUDGET_HOURS * 1.03 + len(HORIZONS) * attempt_s / 3600
    est_hours = len(runner.arms) * arm_hours + 0.35
    res = dict(complete=v is not None and all(d["rows"] for d in rows.values()), arms=rows,
               median_iteration_s=per_iter, self_null_values_zero=bool(v is not None and not np.any(v)),
               attempt_seconds_estimate=attempt_s, estimated_session_a100_hours=est_hours,
               estimated_units=est_hours * UNITS_PER_A100_HOUR, gpu_name=_gpu_name(runner.dev),
               runtime_fingerprint=runtime_fp)
    write_json(out / "result.json", res)
    return res


# --------------------------------------------------------------------------------- smoke
def _build_toy_source(target: Path, small: Path, dev) -> Path:
    arch_bundle._build_toy_p4_state(target, small, small, dev)
    best = target / "best_actor.pt"
    if not best.is_file():
        net = arch_bundle.arch.load(small, "cpu")
        checkpoint.atomic_save(dict(config=net.config, state=net.state_dict(), iteration=0), best)
    return target


def _same(a, b) -> bool:
    try:
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        return True
    except AssertionError:
        return False


def smoke(root: Path, small: Path, dev, until) -> dict:
    """Toy end-to-end run on `dev` in a temporary directory: fork identity, exact nulls, actor-only
    trace, resume, horizons, attempts, compare, summary and provenance refusals."""
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        drive = Path(tmp)
        src = _build_toy_source(drive / "toy_source", small, dev)
        source_state = checkpoint.Rotating(src / "ckpt").load()
        fp = configure_runtime(dev, tf32=True)

        def runner(name, **kw):
            return TraineBundle(drive, dev, toy=True, p4_best=src / "best_actor.pt", source=src,
                                source_iteration=1, root=drive / name, **kw)

        r = runner("run")
        # 1. fork identity
        lc0, _ = r.open("c0", drive / "fork_c0", fp)
        forked = checkpoint.Rotating(drive / "fork_c0" / "ckpt").load()
        keys = ("actor", "critic", "ema", "opt_a", "opt_c", "rng", "torch_rng", "gen", "actor_iters", "iteration")
        checks["fork_identity"] = all(_same(forked[k], source_state[k]) for k in keys)
        checks["fork_clock_reset"] = (lc0.counted_gpu_seconds == 0.0 and lc0.actor_start_seconds == 0.0
                                      and lc0.best["mean"] is None and lc0.cfg.eval_offset == 1)
        # 2. exact null: lam_actor = lam reproduces C0; L changes only the actor
        lnull, _ = r.open("c0", drive / "fork_null", fp)
        lnull.cfg.lam_actor = lnull.cfg.lam
        ll, _ = r.open("l", drive / "fork_l", fp)
        for lr in (lc0, lnull, ll):         # the global RNGs are shared: give each the forked state
            torch.set_rng_state(forked["torch_rng"])
            if dev.type == "cuda" and forked.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(forked["cuda_rng"])
            native.set_offer_model(lr._offer)
            lr.iterate()
        sd = lambda m: {k: v.detach().cpu() for k, v in m.state_dict().items()}  # noqa: E731
        checks["null_actor_identical"] = _same(sd(lc0.actor), sd(lnull.actor))
        checks["l_critic_identical"] = _same(sd(lc0.critic), sd(ll.critic))
        checks["l_actor_differs"] = not _same(sd(lc0.actor), sd(ll.actor))
        checks["first_lr"] = abs(lc0.opt_a.param_groups[0]["lr"] - LR_ACTOR) < 1e-12
        # 3. resume equals continuation (exact on the CPU)
        lc0.save()
        lc0.iterate()
        cont = sd(lc0.actor)
        resumed, _ = r.open("c0", drive / "fork_c0", fp)
        native.set_offer_model(resumed._offer)
        resumed.iterate()
        checks["resume_exact" if dev.type == "cpu" else "resume_ran"] = (
            _same(cont, sd(resumed.actor)) if dev.type == "cpu" else True)
        native.set_offer_model(None)
        # 4. both arms end to end, compare, summary
        res = {arm: r.vrpo(arm, until) for arm in r.arms}
        checks["arms_complete"] = all(x["complete"] and len(x["horizons"]) >= 1 for x in res.values())
        cmp_res = r.compare(until)
        checks["compare_complete"] = bool(cmp_res["complete"]) and "l_minus_c0@" in "".join(cmp_res["contrasts"]) \
            if all(len(x["horizons"]) for x in res.values()) else bool(cmp_res["complete"])
        checks["summary"] = "arms" in summary(r.root)
        # 5. refusals: changed settings, tampered chunk
        try:
            runner("run", early_stop=False).ensure_manifest()
            checks["manifest_refuses_change"] = False
        except ValueError:
            checks["manifest_refuses_change"] = True
        chunk = next((r.root / "compare").glob("c0_h*/weighted_000000.json"))
        data = read_json(chunk)
        write_json(chunk, {**data, "provenance": {**data["provenance"], "seed": -1}})
        (r.root / "compare" / "result.json").unlink()
        try:
            r.compare(until)
            checks["chunk_provenance_refused"] = False
        except ValueError:
            checks["chunk_provenance_refused"] = True
        native.set_offer_model(None)
    result = dict(complete=all(checks.values()), checks=checks, device=str(dev))
    write_json(root / "smoke" / "result.json", result)
    if not result["complete"]:
        raise RuntimeError(f"smoke failed: {[k for k, v in checks.items() if not v]}")
    return result


# --------------------------------------------------------------------------------- summary
def summary(root: Path) -> dict:
    root = Path(root)
    parts = {p: read_json(root / p / "result.json") for p in ("smoke", "calibrate", "compare")}
    arms = {}
    for d in sorted(root.glob("vrpo_*")):
        r = read_json(d / "result.json")
        if r is not None:
            arms[d.name] = {k: r.get(k) for k in ("complete", "status", "reason", "eligible", "iterations",
                                                  "counted_gpu_seconds", "cumulative_wall_seconds", "horizons")}
    wall = sum((a.get("cumulative_wall_seconds") or 0.0) for a in arms.values())
    res = dict(manifest=read_json(root / "experiment_manifest.json"), parts=parts, arms=arms,
               arm_wall_hours=wall / 3600, arm_units_estimate=wall / 3600 * UNITS_PER_A100_HOUR,
               nominated=(parts["compare"] or {}).get("nominated"),
               send_back=f"the whole {root.name} directory (horizon checkpoints, attempts, compare, SUMMARY.json)")
    write_json(root / "SUMMARY.json", res)
    return res


# --------------------------------------------------------------------------------- command line
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("part", choices=("smoke", "calibrate", "vrpo_c0", "vrpo_l", "vrpo_lam", "compare", "summary"))
    p.add_argument("--drive", required=True, type=Path, help="the tuppi_training directory")
    p.add_argument("--start", choices=sorted(SOURCES), default="a0")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--no-early-stop", action="store_true")
    p.add_argument("--offer-model", default=None)
    p.add_argument("--small", type=Path, default=bundle.SMALL)
    p.add_argument("--device", default=None)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--hours", type=float, default=None)
    p.add_argument("--save-minutes", type=float, default=SAVE_MINUTES)
    p.add_argument("--allow-runtime-change", action="store_true")
    p.add_argument("--allow-other-gpu", action="store_true")
    p.add_argument("--toy", action="store_true", help="toy sizes on toy sources under <drive>/toy_sources (dry runs)")
    a = p.parse_args(argv)
    root = a.drive / ROOT
    if a.part == "summary":
        print(json.dumps(summary(root), indent=2), flush=True)
        return
    hours = WALL_HOURS[a.part] if a.hours is None else a.hours
    if not math.isfinite(hours) or hours <= 0:
        p.error("--hours must be finite and positive")
    dev = device.pick(a.device)
    configure_runtime(dev, tf32=True)
    tn.use_cpus(a.threads)
    stop_flag = _StopFlag()

    def ask_stop(signum, frame):
        if stop_flag:
            raise KeyboardInterrupt
        stop_flag.request(signum)
        print(f"signal {signum}: pausing after the current work unit and saving", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, ask_stop)
    until = _Deadline(time.monotonic() + 3600 * hours, stop_flag)
    if a.part == "smoke":
        print(json.dumps(smoke(root, a.small, dev, until), indent=2), flush=True)
        return
    if (read_json(root / "smoke" / "result.json") or {}).get("complete") is not True:
        raise SystemExit("run the smoke part successfully first")
    if dev.type == "cuda" and not a.allow_other_gpu and "A100" not in _gpu_name(dev):
        raise SystemExit(f"full parts need an A100 (found {_gpu_name(dev)}); pass --allow-other-gpu to override")
    offer = a.offer_model
    if offer is None:
        cand = a.drive / OFFER_REL
        offer = str(cand) if cand.is_file() else ""
    kw = {}
    if a.toy:
        src = _build_toy_source(a.drive / "toy_sources" / a.start, a.small, dev)
        kw = dict(toy=True, source=src, source_iteration=1, p4_best=src / "best_actor.pt")
        offer = ""
    runner = TraineBundle(a.drive, dev, start=a.start, arms=tuple(filter(None, a.arms.split(","))),
                          early_stop=not a.no_early_stop, offer_model=offer, save_minutes=a.save_minutes,
                          stop_flag=stop_flag, allow_runtime_change=a.allow_runtime_change,
                          allow_other_gpu=a.allow_other_gpu, **kw)
    try:
        if a.part == "calibrate":
            result = calibrate(runner, until)
        elif a.part.startswith("vrpo_"):
            result = runner.vrpo(a.part.removeprefix("vrpo_"), until)
        else:
            result = runner.compare(until)
    finally:
        native.set_offer_model(None)
        summary(root)
    print(json.dumps(result, indent=2, default=str), flush=True)
    if not result.get("complete"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
