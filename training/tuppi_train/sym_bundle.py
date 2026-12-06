"""Resumable Colab bundle runner for the suit-consistency test (S1 against the arch bundle's students).

S1 is the arch bundle's A0 (768x4 MLP, same teacher data, seeds, steps and optimizer) plus a
suit-consistency loss: a symmetric KL between the student's policy on a position and on a random suit
relabelling of it, mapped back to the original action ids. The parity gate, the measurements and the
runtime fingerprints are the arch bundle's own code (`arch_bundle.ArchBundle`); this module adds the
loss, the teacher-chunk check against A0's ledger, P4's own suit consistency, the paired comparison
with the stored arch students, and the Sym24(P4) ceiling. See training/BUNDLE_SYM_20261206.md.
"""

from __future__ import annotations

import argparse
import ctypes as C
from dataclasses import asdict, dataclass
import io
import json
import math
import signal
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import arch, arch_bundle, arch_distill, bundle, device, lockstep, symmetry, tn
from .arch_bundle import (
    ARMS as ARCH_ARMS,
    DISTILL_SEED,
    MEASURE_SEED,
    PARITY_SEED,
    PARITY_THRESHOLD,
    SAVE_MINUTES,
    TOY_ARMS as ARCH_TOY_ARMS,
    _accumulate_wall,
    _check_screen_chunk,
    _Deadline,
    _git_revision,
    _gpu_name,
    _StopFlag,
    _unique_fingerprints,
    _wrap_deadline,
    configure_runtime,
    view_agreement,
)
from .bundle import read_json, sha256
from .distill_reg import kl
from .equity_refit import write_json
from tuppi_ai import native
from tuppi_ai.best import EQUITY
from tuppi_ai.equity import Equity
from tuppi_ai.value import _unpack

ROOT = "runs/bundle_sym_20261206"
ARCH_ROOT = arch_bundle.ROOT                     # runs/bundle_arch_20261201 (read only)
P4_BEST_REL = arch_bundle.P4_BEST_REL
OFFER_REL = arch_bundle.OFFER_REL
ARCH_STUDENTS = ("a0", "a1", "a2")

# Arms. S1 = A0's exact configuration plus the consistency loss. R0 (optional, off in the notebook)
# repeats A0's recipe with no extra loss on this bundle's GPU: a hardware replicate of A0.
SYM_ARMS = {"s1": dict(ARCH_ARMS["a0"]), "r0": dict(ARCH_ARMS["a0"])}
TOY_SYM_ARMS = {"s1": dict(ARCH_TOY_ARMS["a0"]), "r0": dict(ARCH_TOY_ARMS["a0"])}
# Pre-registered (6 December 2026, before any run): lambda = 1.0 for S1. See BUNDLE_SYM_20261206.md.
CONSISTENCY_WEIGHTS = {"s1": 1.0, "r0": 0.0}
REFERENCE_ARMS = {"s1": "a0", "r0": "a0"}       # whose teacher-chunk ledger each arm must reproduce
CONSISTENCY_STREAM = 4                           # SeedSequence stream for the per-step random views
PLAY_VIEWS = tuple(range(1, 24))                 # non-identity suit arrangements used on card-play rows
SHOW_VIEWS = tuple(range(1, 4))                  # non-identity exact symmetries used on showing rows

PARTS = ("smoke", "p4_consistency", "distill_s1", "distill_r0", "compare", "ceiling")
ALL_CLI_PARTS = (*PARTS, "summary")
ALLOWED_GPUS = ("L4", "A100")

# Planning ranges, L4 wall hours (A100: roughly 2-3x faster). Uncalibrated on the L4.
EXPECTED_L4_HOURS_RANGE = {
    "smoke": (0.05, 0.12),
    "p4_consistency": (0.01, 0.05),
    "distill_s1": (0.35, 0.75),
    "distill_r0": (0.30, 0.60),
    "compare": (0.03, 0.10),
    "ceiling": (0.08, 0.25),
}
WALL_HOURS = {
    "smoke": 0.5,
    "p4_consistency": 0.5,
    "distill_s1": 2.0,
    "distill_r0": 2.0,
    "compare": 0.75,
    "ceiling": 1.0,
}

PREREGISTERED_RULE = (
    "Pre-registered decision rule (6 December 2026, before any run): S1 passes if the paired S1 - A0 contrast "
    "at 0-0 has a 95% lower bound above 0. The contrast is per base deal over the arch bundle's parity deals "
    "(32,768 base deals, PARITY_SEED 2026120120 + chunk start, 8 games each, against plain P4 best), using A0's "
    "stored per-deal values from runs/bundle_arch_20261201/distill_a0/parity_gate. If S1 passes, VRPO on S1 is "
    "worth proposing. Reported alongside, not gating: S1 - A2 and S1 - A1 with 95% intervals, and whether S1 keeps "
    "at least half of A2's head start, i.e. mean(S1 - A0) >= 0.5 * mean(A2 - A0) on the same deals. S1 must also "
    "pass the arch bundle's parity gate (mean >= -0.0005 against P4); a failure there is a distillation failure "
    "and S1 does not pass. The consistency weight lambda = 1.0 is fixed; there is one S1 run."
)


# ----------------------------------------------------------------------- consistency loss
class ViewTables:
    """Feature and action permutations of all 24 suit arrangements as index tensors on a device.

    `src[v]`: relabelled features = x[:, src[v]] (symmetry.feature_perm).
    `back[v]`: logits of the relabelled position, indexed by the original action ids, are
    view_logits[:, back[v]] (symmetry.action_perm; the mapping `Symmetric.view_logits` uses).
    """

    def __init__(self, encoder: int, dev: torch.device):
        perms = symmetry.ALL_PERMS
        self.src = torch.from_numpy(np.stack([symmetry.feature_perm(p, encoder) for p in perms])).to(dev)
        self.back = torch.from_numpy(np.stack([symmetry.action_perm(p) for p in perms])).to(dev)

    def relabel(self, x: torch.Tensor, views: torch.Tensor) -> torch.Tensor:
        """Each row seen through its own suit view (`views`: one index into ALL_PERMS per row)."""
        return torch.gather(x, 1, self.src[views])

    def to_original(self, view_logits: torch.Tensor, views: torch.Tensor) -> torch.Tensor:
        """Logits of relabelled rows mapped back to the original action ids, row by row."""
        return torch.gather(view_logits, 1, self.back[views])


def sample_views(n: int, show: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """One random non-identity view per row: an exact symmetry (1..3) on showing rows, because a show
    depends on the card's colour, and any of the 23 other arrangements (1..23) on card-play rows (the
    views the distillation teacher averages over). Draws on the CPU generator; returns on show's device."""
    play = torch.randint(PLAY_VIEWS[0], PLAY_VIEWS[-1] + 1, (n,), generator=generator).to(show.device)
    exact = torch.randint(SHOW_VIEWS[0], SHOW_VIEWS[-1] + 1, (n,), generator=generator).to(show.device)
    return torch.where(show, exact, play)


def symmetric_kl(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    """Per-row 0.5 * (KL(p||q) + KL(q||p)) of two masked log-policies."""
    return 0.5 * (kl(logp, logq) + kl(logq, logp))


def consistency_rows(net, x: torch.Tensor, legal: torch.Tensor, views: torch.Tensor, tables: ViewTables,
                     *, amp=None, logits: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row consistency loss and the identity log-policy.

    The loss is the symmetric KL between the policy on each position and the policy on its suit
    relabelling `views`, mapped back to the original action ids, over the legal actions. Gradients flow
    through both branches. The distillation targets are exactly invariant under these views (the teacher
    is P4 averaged over the same 4 / 24 views), so the term shares the distillation loss's minimiser."""
    if logits is None:
        with torch.autocast(x.device.type, dtype=amp, enabled=amp is not None):
            logits = net(x)
    logp = arch_distill._log_policy(logits, legal)
    with torch.autocast(x.device.type, dtype=amp, enabled=amp is not None):
        view_logits = net(tables.relabel(x, views))
    logq = arch_distill._log_policy(tables.to_original(view_logits, views), legal)
    return symmetric_kl(logp, logq), logp


@dataclass
class SymConfig(arch_distill.Config):
    consistency_weight: float = 0.0


# ----------------------------------------------------------------------- teacher-chunk check
TEACHER_KEYS = ("decisions", "choice_rows", "trajectory_sha256", "targets_sha256")


def resolve_strict(mode: str, ours: dict, ref: dict | None) -> bool:
    """always / never, or auto: strict only on a runtime identical to the reference's, where the teacher
    chunks are expected to regenerate bit for bit (A0, A1 and A2 did on one A100)."""
    if mode not in ("auto", "always", "never"):
        raise ValueError(f"unknown strict-teacher-match mode {mode!r}")
    if mode == "always":
        return True
    if mode == "never" or ref is None:
        return False
    return ours.get("runtime_fingerprint") == ref.get("runtime_fingerprint")


def compare_teacher_entry(key: str, ours: dict, ref: dict | None, *, strict: bool) -> dict:
    """Compare one regenerated teacher chunk (ledger entry) with the reference arm's entry.

    A different chunk seed is always an error (the recipe differs). Different hashes are an error only
    when `strict`; otherwise they are recorded (another GPU model or library rounds the teacher's logits
    differently, so targets and, after near-ties, trajectories can differ while the recipe is the same)."""
    if ref is None:
        if strict:
            raise ValueError(f"{key}: no entry in the reference ledger; refusing to continue in strict mode")
        return dict(status="no_reference")
    if int(ours["seed"]) != int(ref["seed"]):
        raise ValueError(f"{key}: teacher chunk seed {ours['seed']} differs from the reference's {ref['seed']}; "
                         "the teacher recipe differs")
    same = {f"{k}_match": ours.get(k) == ref.get(k) for k in TEACHER_KEYS}
    status = "match" if all(same.values()) else "mismatch"
    if status == "mismatch" and strict:
        raise ValueError(f"{key}: regenerated teacher chunk differs from the reference ledger on an identical "
                         f"runtime ({same}); refusing to continue")
    return dict(status=status, strict=bool(strict),
                runtime_identical=ours.get("runtime_fingerprint") == ref.get("runtime_fingerprint"), **same)


def summarize_teacher_match(match: dict, reference: dict | None) -> dict:
    """Counts of matching chunks against the reference ledger (chunks and the held-out set)."""
    statuses = {k: v.get("status") for k, v in match.items()}
    mismatched = sorted(k for k, s in statuses.items() if s == "mismatch")
    matched = sorted(k for k, s in statuses.items() if s == "match")
    n_ref = len(reference or {})
    return dict(
        reference_entries=n_ref,
        checked=len(statuses),
        matched=len(matched),
        mismatched=len(mismatched),
        no_reference=sum(1 for s in statuses.values() if s == "no_reference"),
        targets_matched=sum(1 for v in match.values() if v.get("targets_sha256_match")),
        trajectories_matched=sum(1 for v in match.values() if v.get("trajectory_sha256_match")),
        first_mismatch=mismatched[0] if mismatched else None,
        all_match=bool(n_ref) and len(matched) == n_ref and not mismatched
        and not any(s == "no_reference" for s in statuses.values()),
    )


def teacher_match_from_ledgers(local: dict, reference: dict | None) -> dict:
    """Recompute the (non-strict) match of every committed local ledger entry against the reference."""
    return {k: compare_teacher_entry(k, e, (reference or {}).get(k), strict=False) for k, e in sorted(local.items())}


class _ReferencedDistiller(arch_bundle._BundledDistiller):
    """The arch bundle's distiller, plus a check of every regenerated teacher chunk against a reference
    arm's ledger (A0's chunk_fingerprints.json) and of the seed manifest against the reference's."""

    def __init__(self, cfg, out, dev=None, *, allow_runtime_change=False, reference_ledger: dict | None = None,
                 reference_manifest: dict | None = None, strict: str = "auto"):
        self.reference_ledger = reference_ledger
        self.reference_manifest = reference_manifest
        self.strict_mode = strict
        resolve_strict(strict, {}, None)   # validates the mode
        super().__init__(cfg, out, dev, allow_runtime_change=allow_runtime_change)
        if reference_manifest is not None and reference_manifest != self.manifest:
            diffs = sorted(k for k in set(reference_manifest) | set(self.manifest)
                           if reference_manifest.get(k) != self.manifest.get(k))
            raise ValueError(f"distillation seed manifest differs from the reference arm's ({', '.join(diffs)})")
        self._match_path = self.out / "teacher_match.json"
        self.teacher_match: dict = read_json(self._match_path) or {}

    def _after_collect(self, seed, size, data):
        super()._after_collect(seed, size, data)
        if self.reference_ledger is None:
            return
        key = "heldout" if seed == self.manifest["heldout_seed"] else f"chunk_{self.chunk:06d}"
        ours = self._chunk_fingerprints[key]
        ref = self.reference_ledger.get(key)
        strict = resolve_strict(self.strict_mode, ours, ref)
        self.teacher_match[key] = compare_teacher_entry(key, ours, ref, strict=strict)
        write_json(self._match_path, self.teacher_match)

    def teacher_match_summary(self) -> dict:
        return summarize_teacher_match(self.teacher_match, self.reference_ledger)


class _ConsistencyDistiller(_ReferencedDistiller):
    """Distillation loss plus `consistency_weight` x the per-row consistency loss (`consistency_rows`).

    Each optimizer step draws its rows' views from a CPU generator seeded by (seed, stream 4, step), so a
    resumed run draws the same views as an uninterrupted one."""

    HISTORY_EVERY = 200

    def __init__(self, cfg: SymConfig, out, dev=None, **kwargs):
        if not isinstance(cfg, SymConfig):
            raise TypeError("the consistency distiller needs a SymConfig")
        w = float(cfg.consistency_weight)
        if not math.isfinite(w) or w <= 0:
            raise ValueError("consistency_weight must be finite and positive")
        super().__init__(cfg, out, dev, **kwargs)
        self.weight = w
        self.tables = ViewTables(self.teacher.encoder, self.dev)
        self._view_gen: torch.Generator | None = None
        self._terms: list | None = None
        self.last_terms: dict | None = None
        self._terms_path = self.out / "consistency_terms.json"
        saved = read_json(self._terms_path) or {}
        self.last_terms = saved.get("last")
        self.term_history: list[dict] = [h for h in saved.get("history", []) if h.get("step", 0) <= self.steps]

    def _loss(self, data, rows, amp):
        feat, mask, targets = data
        f = torch.from_numpy(feat[rows]).to(self.dev)
        m = torch.from_numpy(mask[rows]).to(self.dev)
        x, legal = _unpack(f, self.dim), _unpack(m, native.NUM_ACTIONS).bool()
        views = sample_views(len(x), symmetry.is_showing(x), self._view_gen)
        cons, logp = consistency_rows(self.student, x, legal, views, self.tables, amp=amp)
        distill = kl(targets[rows].to(self.dev), logp)
        if self._terms is not None:
            self._terms[0] += distill.detach().sum()
            self._terms[1] += cons.detach().sum()
            self._terms[2] += len(x)
        return distill.sum() + self.weight * cons.sum()

    def _step(self, data, rows):
        self._view_gen = torch.Generator().manual_seed(arch_distill._seed(self.cfg.seed, CONSISTENCY_STREAM, self.steps))
        self._terms = [torch.zeros((), device=self.dev), torch.zeros((), device=self.dev), 0]
        value = super()._step(data, rows)
        d, c, n = self._terms
        self._terms = None
        done = int(self.steps) + 1           # completed steps (the base loop increments after _step)
        self.last_terms = dict(step=done, distill_kl=float(d) / n, consistency=float(c) / n, total=value)
        if done % self.HISTORY_EVERY == 1 or self.HISTORY_EVERY == 1:
            self.term_history = [h for h in self.term_history if h.get("step") != done] + [self.last_terms]
        return value

    def save(self):
        path = super().save()
        write_json(self._terms_path, dict(weight=self.weight, last=self.last_terms, history=self.term_history))
        return path


# ----------------------------------------------------------------------- measurements
def _policy_logits(net, x: torch.Tensor) -> torch.Tensor:
    return net(x).float()


@torch.no_grad()
def consistency_profile(net, feat_np: np.ndarray, mask_np: np.ndarray, dev: torch.device, *,
                        references: dict | None = None, chunk: int = 256) -> dict:
    """Suit consistency of `net` on fixed packed rows.

    - the arch bundle's greedy-action agreement (`view_agreement`: view4 on all rows, view24 on play rows);
    - cons_kl_exact: mean symmetric KL between the identity policy and each of the 3 other exact views, all rows;
    - cons_kl_play24: the same over the 23 other arrangements, card-play rows;
    - agree_with_<name>: share of rows where the greedy legal action equals that of each reference net."""
    out = dict(view_agreement(net, feat_np, mask_np, dev))
    dim = native.feature_dim(net.encoder)
    tables = ViewTables(net.encoder, dev)
    exact_sum = play_sum = 0.0
    exact_n = play_n = 0
    agree = {name: 0 for name in (references or {})}
    rows = 0
    for i in range(0, len(feat_np), chunk):
        f = torch.from_numpy(np.ascontiguousarray(feat_np[i:i + chunk])).to(dev)
        m = torch.from_numpy(np.ascontiguousarray(mask_np[i:i + chunk])).to(dev)
        x, legal = _unpack(f, dim), _unpack(m, native.NUM_ACTIONS).bool()
        n = len(x)
        rows += n
        logits = _policy_logits(net, x)
        logp = arch_distill._log_policy(logits, legal)
        for v in SHOW_VIEWS:
            views = torch.full((n,), v, dtype=torch.long, device=dev)
            logq = arch_distill._log_policy(tables.to_original(_policy_logits(net, tables.relabel(x, views)), views), legal)
            exact_sum += float(symmetric_kl(logp, logq).sum())
            exact_n += n
        play = ~symmetry.is_showing(x)
        if play.any():
            xp, lp, logpp = x[play], legal[play], logp[play]
            for v in PLAY_VIEWS:
                views = torch.full((len(xp),), v, dtype=torch.long, device=dev)
                logq = arch_distill._log_policy(tables.to_original(_policy_logits(net, tables.relabel(xp, views)), views), lp)
                play_sum += float(symmetric_kl(logpp, logq).sum())
                play_n += len(xp)
        g = lockstep.greedy(logits.masked_fill(~legal, -1e9))
        for name, ref in (references or {}).items():
            gr = lockstep.greedy(_policy_logits(ref, x).masked_fill(~legal, -1e9))
            agree[name] += int((g == gr).sum())
    out.update(
        cons_kl_exact=exact_sum / exact_n if exact_n else None,
        cons_kl_play24=play_sum / play_n if play_n else None,
        **{f"agree_with_{name}": agree[name] / rows if rows else None for name in agree},
    )
    return out


def measurement_rows(net, dev: torch.device, *, games: int, max_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """The arch bundle's measurement rows (`measure_actor`): `net`'s greedy self-play at MEASURE_SEED with the
    plain sooli heuristic, decisions with a choice, the first `max_rows`."""
    native.set_offer_model(None)
    env = native.Env(games, MEASURE_SEED, Equity.load(EQUITY).table, single_deal=True, encoder=net.encoder)
    env.set_sooli(play_heur=True)
    d = lockstep.rollouts(env, lockstep.TorchGreedy(net, dev, net.encoder), games, 3, C.c_uint64(MEASURE_SEED),
                          net.encoder)
    choice = lockstep.unpack_mask(d["mask"]).sum(axis=1) > 1
    return np.ascontiguousarray(d["feat"][choice][:max_rows]), np.ascontiguousarray(d["mask"][choice][:max_rows])


def cpu_timing(paths: dict[str, Path], *, iters: int = 64, repeats: int = 5) -> dict:
    """Interleaved CPU latency of several plain networks on the same machine: median over `repeats` of the mean
    over `iters` calls, at batch 1 and batch 64 (random 0/1 rows), PyTorch's default thread count."""
    nets = {name: arch.load(p, torch.device("cpu")).eval() for name, p in paths.items()}
    if not nets:
        return {}
    dim = native.feature_dim(next(iter(nets.values())).encoder)
    x1 = torch.randint(0, 2, (1, dim), generator=torch.Generator().manual_seed(1)).float()
    x64 = torch.randint(0, 2, (64, dim), generator=torch.Generator().manual_seed(2)).float()
    samples = {name: dict(b1=[], b64=[]) for name in nets}
    with torch.no_grad():
        for net in nets.values():
            net(x1), net(x64)
        for _ in range(repeats):
            for name, net in nets.items():
                for key, x in (("b1", x1), ("b64", x64)):
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        net(x)
                    samples[name][key].append(1000.0 * (time.perf_counter() - t0) / iters)
    out = {}
    for name, s in samples.items():
        b1, b64 = statistics.median(s["b1"]), statistics.median(s["b64"])
        out[name] = dict(cpu_ms_batch1=round(b1, 4), cpu_ms_batch64=round(b64, 4),
                         cpu_ms_per_row_batch64=round(b64 / 64.0, 5))
    out["_method"] = dict(iters=iters, repeats=repeats, torch_threads=torch.get_num_threads(),
                          statistic="median of per-repeat means, interleaved")
    return out


# ----------------------------------------------------------------------- stored per-deal values
def load_parity_values(gate_dir: Path, *, size: int, chunk: int, seed: int, parent_sha256: str,
                       actor_sha256: str | None = None, equity_sha256: str | None = None,
                       allow_runtime_change: bool = False) -> dict:
    """Per-deal values of a stored parity gate (the arch bundle's `_parity_gate` layout), verified against its
    seed manifest and the expected deal bank. Returns dict(values, manifest)."""
    manifest = read_json(gate_dir / "seed_manifest.json")
    if manifest is None:
        raise FileNotFoundError(gate_dir / "seed_manifest.json")
    expect = dict(mode="zero", size=size, chunk=chunk, seed=seed, parent_sha256=parent_sha256)
    if actor_sha256 is not None:
        expect["actor_sha256"] = actor_sha256
    if equity_sha256 is not None:
        expect["equity_sha256"] = equity_sha256
    bad = {k: (manifest.get(k), v) for k, v in expect.items() if manifest.get(k) != v}
    if bad:
        raise ValueError(f"{gate_dir}: parity manifest does not match the expected deal bank: {bad}")
    hashes = {k: manifest[k] for k in ("actor_sha256", "parent_sha256", "equity_sha256", "code_revision",
                                        "runtime_fingerprint") if k in manifest}
    values: list[float] = []
    for start in range(0, size, chunk):
        n = min(chunk, size - start)
        path = gate_dir / f"zero_{start:06d}.json"
        data = read_json(path)
        if data is None:
            raise FileNotFoundError(path)
        _check_screen_chunk(path, data, bundle.chunk_provenance(hashes, "zero", start, n, seed), "zero",
                            allow_runtime_change=allow_runtime_change)
        values.extend(data["values"])
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != size or not np.isfinite(arr).all():
        raise ValueError(f"{gate_dir}: per-deal values must be {size} finite numbers")
    return dict(values=arr, manifest=manifest)


def paired_contrast(a: np.ndarray, b: np.ndarray) -> dict:
    """Paired normal 95% interval of mean(a - b) over base deals (lockstep.interval)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or len(a) < 2:
        raise ValueError(f"paired arrays must have equal length >= 2 (got {a.shape} and {b.shape})")
    d = a - b
    mean, half = lockstep.interval(d)
    se = half / 1.96
    return dict(mean=mean, ci95=[mean - half, mean + half], half_width=half, n=int(len(d)),
                z=(mean / se) if se > 0 else None, correlation=float(np.corrcoef(a, b)[0, 1]) if a.std() and b.std() else None,
                identical_deals=int((d == 0).sum()))


def evaluate_rule(values: dict[str, np.ndarray], *, s1_parity_passed: bool) -> dict:
    """The pre-registered rule on per-deal values keyed s1, a0 and optionally a1, a2 (all on the same deals)."""
    s1_a0 = paired_contrast(values["s1"], values["a0"])
    out = dict(rule=PREREGISTERED_RULE, s1_minus_a0=s1_a0, s1_parity_passed=bool(s1_parity_passed))
    for other in ("a1", "a2"):
        if other in values:
            out[f"s1_minus_{other}"] = paired_contrast(values["s1"], values[other])
            out[f"{other}_minus_a0"] = paired_contrast(values[other], values["a0"])
    out["passed"] = bool(s1_parity_passed and s1_a0["ci95"][0] > 0.0)
    if "a2" in values:
        head = out["a2_minus_a0"]["mean"]
        out["half_a2_head_start"] = 0.5 * head
        out["keeps_half_of_a2_head_start"] = bool(s1_a0["mean"] >= 0.5 * head)
        out["share_of_a2_head_start"] = (s1_a0["mean"] / head) if head else None
    out["outcome"] = ("pass: propose VRPO on S1" if out["passed"]
                      else ("fail: distillation failure (parity gate)" if not s1_parity_passed
                            else "fail: S1 - A0 lower bound not above 0"))
    return out


# ----------------------------------------------------------------------- GPU policy
def check_gpu_policy(dev: torch.device, *, allow_other_gpu: bool = False) -> str:
    """L4 or A100 with native BF16 for full parts (ALLOW_OTHER_GPU: any native-BF16 CUDA GPU)."""
    dev = torch.device(dev)
    name = _gpu_name(dev)
    if dev.type != "cuda":
        if allow_other_gpu:
            return name
        raise RuntimeError(f"full parts need a CUDA L4 or A100 (found {name!r}); set ALLOW_OTHER_GPU to override")
    if not allow_other_gpu and not any(g in name.upper() for g in ALLOWED_GPUS):
        raise RuntimeError(f"full parts need an L4 or an A100 (found {name!r}); set ALLOW_OTHER_GPU = True to override")
    if not arch_bundle._cuda_bf16_supported(dev):
        raise RuntimeError(f"GPU {name!r} lacks native BF16 (needed for the distillation's bf16 autocast)")
    return name


# ----------------------------------------------------------------------- the bundle
class SymBundle(arch_bundle.ArchBundle):
    """The arch bundle's runner with this bundle's arms, consistency loss, references and parts."""

    def __init__(self, drive: Path, p4_best: str | Path, offer_model: str, dev: torch.device, *,
                 arch_root: Path | None, toy: bool = False, root: Path | None = None, arms: dict | None = None,
                 weights: dict | None = None, reference_arms: dict | None = None, save_minutes: float = SAVE_MINUTES,
                 stop_flag: _StopFlag | None = None, allow_runtime_change: bool = False,
                 strict_teacher_match: str = "auto"):
        super().__init__(drive, p4_best, p4_best, offer_model, dev, toy=toy,
                         root=Path(root) if root is not None else Path(drive) / ROOT, save_minutes=save_minutes,
                         stop_flag=stop_flag, allow_runtime_change=allow_runtime_change)
        self.arms = dict(arms) if arms is not None else dict(TOY_SYM_ARMS if toy else SYM_ARMS)
        self.weights = dict(CONSISTENCY_WEIGHTS if weights is None else weights)
        self.reference_arms = dict(REFERENCE_ARMS if reference_arms is None else reference_arms)
        self.arch_root = Path(arch_root) if arch_root is not None else None
        resolve_strict(strict_teacher_match, {}, None)
        self.strict_teacher_match = strict_teacher_match
        self.measure_games, self.measure_rows = (4, 64) if toy else (32, 1024)

    # ------------------------------------------------------------ manifest
    def _arch_reference(self) -> dict:
        if self.arch_root is None:
            return {}
        ref = {}
        for a in ARCH_STUDENTS:
            res = read_json(self.arch_root / f"distill_{a}/result.json")
            if res is not None:
                ref[a] = dict(student_sha256=res.get("student_sha256"),
                              teacher_dataset_sha256=res.get("teacher_dataset_sha256"),
                              teacher_targets_sha256=res.get("teacher_targets_sha256"),
                              parity_mean=(res.get("parity_gate") or {}).get("mean"))
        if not ref.get("a0", {}).get("student_sha256"):
            raise FileNotFoundError(f"{self.arch_root}: the arch bundle's completed distill_a0 is required")
        return ref

    def _experiment_manifest(self) -> dict:
        return dict(
            bundle="sym_20261206",
            p4_best_sha256=sha256(self.p4_best),
            offer_model_present=bool(self.offer_model),
            offer_sha256=sha256(self.offer_model) if self.offer_model else None,
            equity_sha256=sha256(EQUITY),
            parity_threshold=self.parity_threshold,
            toy=self.toy,
            arms={k: arch.model_config(v) for k, v in self.arms.items()},
            consistency_weights=self.weights,
            reference_arms=self.reference_arms,
            consistency_stream=CONSISTENCY_STREAM,
            play_views=list(PLAY_VIEWS),
            show_views=list(SHOW_VIEWS),
            arch_reference=self._arch_reference(),
            seeds=dict(distill=DISTILL_SEED, parity=PARITY_SEED, measure=MEASURE_SEED),
            code_revision=_git_revision(),
        )

    # ------------------------------------------------------------ distillation
    def _reference_inputs(self, arm: str) -> tuple[dict | None, dict | None]:
        ref_arm = self.reference_arms.get(arm)
        if not ref_arm:
            return None, None
        if self.arch_root is None:
            raise ValueError(f"arm {arm!r} needs the arch root for its reference ledger")
        fit = self.arch_root / f"distill_{ref_arm}/fit"
        ledger, manifest = read_json(fit / "chunk_fingerprints.json"), read_json(fit / "seed_manifest.json")
        if not ledger or manifest is None:
            raise FileNotFoundError(f"{fit}: reference chunk_fingerprints.json / seed_manifest.json missing")
        res = read_json(self.arch_root / f"distill_{ref_arm}/result.json") or {}
        if res.get("chunk_count") is not None and res["chunk_count"] != len(ledger):
            raise ValueError(f"{fit}: reference ledger has {len(ledger)} entries, its result records {res['chunk_count']}")
        return ledger, manifest

    def _make_distiller(self, arm: str, cfg: arch_distill.Config, distill_dir: Path):
        ledger, manifest = self._reference_inputs(arm)
        kwargs = dict(allow_runtime_change=self.allow_runtime_change, reference_ledger=ledger,
                      reference_manifest=manifest, strict=self.strict_teacher_match)
        w = float(self.weights.get(arm, 0.0))
        if w > 0:
            return _ConsistencyDistiller(SymConfig(**asdict(cfg), consistency_weight=w), distill_dir, self.dev, **kwargs)
        return _ReferencedDistiller(cfg, distill_dir, self.dev, **kwargs)

    def distill(self, arm: str, until, **kwargs) -> dict:
        res = super().distill(arm, until, **kwargs)
        fit = self.root / f"distill_{arm}/fit"
        ledger, _ = self._reference_inputs(arm)
        extra = dict(
            consistency_weight=float(self.weights.get(arm, 0.0)),
            reference_arm=self.reference_arms.get(arm),
            teacher_match=summarize_teacher_match(
                teacher_match_from_ledgers(read_json(fit / "chunk_fingerprints.json") or {}, ledger), ledger),
            consistency_terms=(read_json(fit / "consistency_terms.json") or {}).get("last"),
        )
        if any(res.get(k) != v for k, v in extra.items()):
            res = {**res, **extra}
            write_json(self.root / f"distill_{arm}/result.json", res)
        return res

    # ------------------------------------------------------------ generic paired 0-0 screen
    def paired_zero_screen(self, net_a, net_b, hashes: dict, out: Path, until, *, size: int, chunk: int,
                           seed: int, label: str) -> dict:
        """`_parity_gate`'s paired 0-0 screen for arbitrary networks (e.g. Sym24(P4)), with per-chunk provenance,
        runtime fingerprints, cooperative stop and resume."""
        deadline = _wrap_deadline(until, self.stop_flag)
        runtime_fp = configure_runtime(self.dev, tf32=True)
        native.set_offer_model(None)
        hashes = dict(hashes, equity_sha256=sha256(EQUITY), code_revision=_git_revision(), runtime_fingerprint=runtime_fp)
        manifest = dict(mode="zero", size=size, chunk=chunk, seed=seed, **hashes)
        manifest_path = out / "seed_manifest.json"
        previous = read_json(manifest_path)
        if previous is not None:
            arch_bundle._validate_manifest_with_runtime(previous, manifest, allow_runtime_change=self.allow_runtime_change,
                                                       context=str(manifest_path))
        else:
            write_json(manifest_path, manifest)
        if net_a.encoder != net_b.encoder:
            raise ValueError("screen network encoders differ")
        ca = lockstep.TorchGreedy(net_a, self.dev, net_a.encoder)
        cb = lockstep.TorchGreedy(net_b, self.dev, net_b.encoder)
        env = native.Env(8 * min(size, chunk), 1, self.table, single_deal=True, encoder=net_a.encoder)
        env.set_sooli(play_heur=True)
        values, counted_s, chunk_fps = [], 0.0, []
        for start in range(0, size, chunk):
            n = min(chunk, size - start)
            path = out / f"zero_{start:06d}.json"
            data = read_json(path)
            provenance = bundle.chunk_provenance(hashes, "zero", start, n, seed)
            if data is not None and "provenance" in data:
                chunk_fps.append(_check_screen_chunk(path, data, provenance, "zero",
                                                     allow_runtime_change=self.allow_runtime_change))
                counted_s += float(data.get("counted_gpu_seconds", 0.0))
            else:
                if time.monotonic() >= deadline:
                    return dict(complete=False, completed_deals=len(values), size=size, counted_gpu_seconds=counted_s,
                                runtime_fingerprint=runtime_fp, runtime_fingerprints=_unique_fingerprints(chunk_fps, runtime_fp))
                device.synchronize(self.dev)
                t0 = time.perf_counter()
                v = lockstep.duplicate_eval(env, ca, cb, n, 3, C.c_uint64(provenance["seed"]), net_a.encoder, score=(0, 0))
                device.synchronize(self.dev)
                dt = time.perf_counter() - t0
                counted_s += dt
                data = dict(values=v.tolist(), provenance=provenance, runtime_fingerprint=runtime_fp, counted_gpu_seconds=dt)
                write_json(path, data)
                chunk_fps.append(runtime_fp)
                print(f"{label} zero {start + n:,}/{size:,}", flush=True)
            values.extend(data["values"])
        mean, half = lockstep.interval(np.asarray(values, dtype=np.float64))
        return dict(complete=True, mean=mean, ci95=[mean - half, mean + half], half_width=half, n=size,
                    counted_gpu_seconds=counted_s, runtime_fingerprint=runtime_fp,
                    runtime_fingerprints=_unique_fingerprints(chunk_fps, runtime_fp))

    # ------------------------------------------------------------ helpers
    def _arch_student(self, a: str) -> Path | None:
        if self.arch_root is None:
            return None
        res = read_json(self.arch_root / f"distill_{a}/result.json")
        path = self.arch_root / f"distill_{a}/student.pt"
        if not res or not res.get("complete") or not path.is_file():
            return None
        if sha256(path) != res.get("student_sha256"):
            raise ValueError(f"{path}: differs from the arch result's student_sha256")
        return path

    def _rows(self) -> tuple[np.ndarray, np.ndarray, str]:
        path = self.root / "p4_consistency/rows.npz"
        res = read_json(self.root / "p4_consistency/result.json")
        if res is None or not res.get("complete") or not path.is_file() or sha256(path) != res.get("rows_sha256"):
            raise RuntimeError("p4_consistency must be complete (its rows.npz is the common measurement row set)")
        with np.load(path) as z:
            return z["feat"], z["mask"], res["rows_sha256"]

    def _p4_nets(self) -> dict:
        p4 = arch.load(self.p4_best, self.dev).eval()
        return dict(
            p4=p4,
            p4_sym4=symmetry.Symmetric(p4, views=symmetry.EXACT).to(self.dev).eval(),
            p4_sym24=symmetry.Symmetric(p4, views=symmetry.EXACT, play_views=range(24)).to(self.dev).eval(),
        )

    # ------------------------------------------------------------ parts
    def p4_consistency(self, until) -> dict:
        """P4's own suit consistency, Sym4/Sym24(P4)'s, and the arch students', on one common row set:
        P4's own measurement roll-outs (the rows `measure_actor(P4)` would use)."""
        self._ensure_experiment_manifest()
        out = self.root / "p4_consistency"
        result_path = out / "result.json"
        existing = read_json(result_path)
        if existing and existing.get("complete"):
            if existing.get("p4_best_sha256") != sha256(self.p4_best):
                raise ValueError("p4_consistency: cached result belongs to another P4 best")
            return existing
        if time.monotonic() >= _wrap_deadline(until, self.stop_flag):
            return dict(complete=False, status="paused")
        runtime_fp = configure_runtime(self.dev, tf32=True)
        t_wall = time.perf_counter()
        device.synchronize(self.dev)
        t0 = time.perf_counter()
        nets = self._p4_nets()
        feat, mask = measurement_rows(nets["p4"], self.dev, games=self.measure_games, max_rows=self.measure_rows)
        buf = io.BytesIO()
        np.savez(buf, feat=feat, mask=mask)
        out.mkdir(parents=True, exist_ok=True)
        tmp = out / "rows.npz.tmp"
        tmp.write_bytes(buf.getvalue())
        tmp.replace(out / "rows.npz")
        refs = dict(p4=nets["p4"], p4_sym24=nets["p4_sym24"])
        profiles = {}
        for name, net in nets.items():
            profiles[name] = consistency_profile(net, feat, mask, self.dev, references=refs)
        students = {}
        for a in ARCH_STUDENTS:
            path = self._arch_student(a)
            if path is None:
                profiles[a] = dict(status="missing")
                continue
            net = arch.load(path, self.dev).eval()
            profiles[a] = consistency_profile(net, feat, mask, self.dev, references=refs)
            students[a] = sha256(path)
        device.synchronize(self.dev)
        counted = time.perf_counter() - t0
        res = dict(
            complete=True,
            status="complete",
            gpu_name=_gpu_name(self.dev),
            runtime_fingerprint=runtime_fp,
            p4_best_sha256=sha256(self.p4_best),
            rows=int(len(feat)),
            play_rows=int(profiles["p4"].get("view24_play_rows") or 0),
            rows_source=f"P4 greedy self-play, MEASURE_SEED {MEASURE_SEED}, {self.measure_games} games, "
                        f"choice rows, first {self.measure_rows}",
            rows_sha256=sha256(out / "rows.npz"),
            student_sha256=students,
            profiles=profiles,
            note=("P4's profile is its standard measure_actor consistency (these rows are its own roll-outs). The "
                  "students' arch-run numbers used their own roll-outs; here all networks share P4's rows. Sym24(P4) "
                  "is exactly invariant by construction, so its agreement is a check (about 1.0)."),
            counted_gpu_seconds=counted,
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(result_path, res)
        return res

    def _stored_values(self) -> dict:
        p4_sha = sha256(self.p4_best)
        eq = sha256(EQUITY)
        values, manifests = {}, {}
        for a in ARCH_STUDENTS:
            res = read_json(self.arch_root / f"distill_{a}/result.json") if self.arch_root else None
            if not res or not res.get("complete"):
                continue
            got = load_parity_values(self.arch_root / f"distill_{a}/parity_gate", size=self.parity_base,
                                     chunk=self.parity_chunk, seed=PARITY_SEED, parent_sha256=p4_sha,
                                     actor_sha256=res["student_sha256"], equity_sha256=eq,
                                     allow_runtime_change=self.allow_runtime_change)
            values[a], manifests[a] = got["values"], got["manifest"]
        if "a0" not in values:
            raise FileNotFoundError("the arch bundle's A0 parity values are required for the comparison")
        return dict(values=values, manifests=manifests)

    def compare(self, until) -> dict:
        """Paired contrasts S1 - A0 / A2 / A1 on the stored parity deals, the pre-registered rule, consistency
        on the common rows, interleaved CPU timing and a replay of A0's first parity chunk on this GPU."""
        self._ensure_experiment_manifest()
        deadline = _wrap_deadline(until, self.stop_flag)
        out = self.root / "compare"
        result_path = out / "result.json"
        existing = read_json(result_path)
        s1 = read_json(self.root / "distill_s1/result.json")
        if not s1 or not s1.get("complete"):
            raise RuntimeError("compare needs a complete distill_s1 (with its parity gate)")
        if existing and existing.get("complete"):
            if existing.get("s1_sha256") != s1.get("student_sha256"):
                raise ValueError("compare: cached result belongs to another S1 student")
            return existing
        if not (self.p4_consistency(deadline) or {}).get("complete"):
            return dict(complete=False, status="paused", stage="p4_consistency")
        runtime_fp = configure_runtime(self.dev, tf32=True)
        t_wall = time.perf_counter()
        p4_sha, eq = sha256(self.p4_best), sha256(EQUITY)
        arms_done = {arm: read_json(self.root / f"distill_{arm}/result.json") for arm in self.arms}
        arms_done = {k: v for k, v in arms_done.items() if v and v.get("complete")}
        own = {arm: load_parity_values(self.root / f"distill_{arm}/parity_gate", size=self.parity_base,
                                       chunk=self.parity_chunk, seed=PARITY_SEED, parent_sha256=p4_sha,
                                       actor_sha256=res["student_sha256"], equity_sha256=eq,
                                       allow_runtime_change=self.allow_runtime_change)["values"]
               for arm, res in arms_done.items()}
        stored = self._stored_values()
        missing = [a for a in ARCH_STUDENTS if a not in stored["values"]]
        if missing and not self.toy:
            raise FileNotFoundError(f"stored parity values of the arch students {missing} are required")
        values = {**stored["values"], **own}
        recomputed = arch_bundle.check_parity_gate(float(own["s1"].mean()), self.parity_threshold)["passed"]
        if recomputed != bool(s1.get("parity_passed")):
            raise ValueError("distill_s1's saved parity verdict differs from its per-deal values")
        rule = evaluate_rule(values, s1_parity_passed=recomputed)
        extra_contrasts = {}
        if "r0" in own:
            extra_contrasts["r0_minus_a0"] = paired_contrast(own["r0"], values["a0"])
            extra_contrasts["s1_minus_r0"] = paired_contrast(own["s1"], own["r0"])
        parity = {k: dict(mean=float(v.mean()), ci95=[float(v.mean()) - lockstep.interval(v)[1],
                                                       float(v.mean()) + lockstep.interval(v)[1]], n=int(len(v)))
                  for k, v in values.items()}

        # Replay A0's first parity chunk on this GPU: how well stored A100 values carry over (validity check).
        a0_path = self._arch_student("a0")
        n0 = min(self.parity_chunk, self.parity_base)
        replay_net = arch.load(a0_path, self.dev).eval()
        p4_net = arch.load(self.p4_best, self.dev).eval()
        replay = self.paired_zero_screen(replay_net, p4_net, dict(actor_sha256=sha256(a0_path), parent_sha256=p4_sha),
                                         out / "a0_replay", deadline, size=n0, chunk=n0, seed=PARITY_SEED,
                                         label="a0_replay")
        if not replay["complete"]:
            return dict(complete=False, status="paused", stage="a0_replay")
        replayed = np.asarray(read_json(out / "a0_replay/zero_000000.json")["values"], dtype=np.float64)
        stored0 = stored["values"]["a0"][:n0]
        a0_replay = dict(deals=int(n0), identical_deals=int((replayed == stored0).sum()),
                         identical_share=float((replayed == stored0).mean()),
                         mean_difference=float((replayed - stored0).mean()),
                         max_abs_difference=float(np.abs(replayed - stored0).max()),
                         stored_gpu=(stored["manifests"]["a0"].get("runtime_fingerprint") or {}).get("gpu_name"),
                         replay_gpu=_gpu_name(self.dev), counted_gpu_seconds=replay["counted_gpu_seconds"])

        device.synchronize(self.dev)
        t0 = time.perf_counter()
        feat, mask, rows_sha = self._rows()
        refs = self._p4_nets()
        refs = dict(p4=refs["p4"], p4_sym24=refs["p4_sym24"])
        profiles = {}
        paths = {"a0": a0_path}
        for arm, res in arms_done.items():
            path = self.root / f"distill_{arm}/student.pt"
            if sha256(path) != res["student_sha256"]:
                raise ValueError(f"{path}: differs from its recorded student_sha256")
            profiles[arm] = consistency_profile(arch.load(path, self.dev).eval(), feat, mask, self.dev, references=refs)
            paths[arm] = path
        device.synchronize(self.dev)
        counted = time.perf_counter() - t0 + replay["counted_gpu_seconds"]
        timing = cpu_timing(paths, iters=4 if self.toy else 64, repeats=2 if self.toy else 5)

        arch_meas = {}
        for a in ARCH_STUDENTS:
            res = read_json(self.arch_root / f"distill_{a}/result.json") if self.arch_root else None
            if res:
                arch_meas[a] = dict(heldout_kl=(res.get("distill") or {}).get("heldout_kl"),
                                    argmax_agreement=(res.get("distill") or {}).get("argmax_agreement"),
                                    **{k: (res.get("measurements") or {}).get(k) for k in (
                                        "view4_all_agree", "view4_mean_agree_with_id", "view24_all_agree",
                                        "view24_mean_agree_with_id", "cpu_ms_per_row_batch64")},
                                    gpu_name=res.get("gpu_name"))
        own_meas = {arm: dict(heldout_kl=(res.get("distill") or {}).get("heldout_kl"),
                              argmax_agreement=(res.get("distill") or {}).get("argmax_agreement"),
                              **{k: (res.get("measurements") or {}).get(k) for k in (
                                  "view4_all_agree", "view4_mean_agree_with_id", "view24_all_agree",
                                  "view24_mean_agree_with_id", "cpu_ms_per_row_batch64")},
                              gpu_name=res.get("gpu_name"), teacher_match=res.get("teacher_match"))
                    for arm, res in arms_done.items()}
        res = dict(
            complete=True,
            status=rule["outcome"],
            gpu_name=_gpu_name(self.dev),
            runtime_fingerprint=runtime_fp,
            s1_sha256=s1["student_sha256"],
            decision=rule,
            extra_contrasts=extra_contrasts,
            parity_vs_p4=parity,
            a0_replay=a0_replay,
            measurements=dict(arch=arch_meas, this_bundle=own_meas, note=(
                "heldout_kl / argmax: the shared held-out teacher set; view*: each student's own roll-outs "
                "(measure_actor), as in the arch run")),
            common_rows=dict(rows_sha256=rows_sha, profiles=profiles,
                             note="same rows as p4_consistency/result.json profiles (P4's own roll-outs)"),
            cpu_timing=timing,
            counted_gpu_seconds=counted,
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(result_path, res)
        return res

    def ceiling(self, until) -> dict:
        """Sym24(P4) against plain P4 on the parity deals: the score a perfect imitation of the averaged teacher
        would reach in the parity gate (the averaging gain G)."""
        self._ensure_experiment_manifest()
        out = self.root / "ceiling"
        result_path = out / "result.json"
        existing = read_json(result_path)
        p4_sha = sha256(self.p4_best)
        if existing and existing.get("complete"):
            if existing.get("p4_best_sha256") != p4_sha:
                raise ValueError("ceiling: cached result belongs to another P4 best")
            return existing
        t_wall = time.perf_counter()
        nets = self._p4_nets()
        screen = self.paired_zero_screen(nets["p4_sym24"], nets["p4"],
                                         dict(actor_sha256=f"sym24:{p4_sha}", parent_sha256=p4_sha),
                                         out / "screen", until, size=self.parity_base, chunk=self.parity_chunk,
                                         seed=PARITY_SEED, label="ceiling")
        res = dict(
            complete=bool(screen["complete"]),
            status="complete" if screen["complete"] else "in_progress",
            gpu_name=_gpu_name(self.dev),
            p4_best_sha256=p4_sha,
            screen=screen,
            counted_gpu_seconds=screen["counted_gpu_seconds"],
            paused_by_signal=self.stop_flag.signum if self.stop_flag else None,
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(result_path, res)
        return res


# ----------------------------------------------------------------------- summary
def budget_accounting(root: Path) -> dict:
    rows, counted, wall = {}, 0.0, 0.0
    for part in PARTS:
        res = read_json(root / part / "result.json")
        c = float((res or {}).get("counted_gpu_seconds", 0.0) or 0.0)
        w = float((res or {}).get("cumulative_wall_seconds", (res or {}).get("wall_seconds", 0.0)) or 0.0)
        rows[part] = dict(expected_l4_hours_range=list(EXPECTED_L4_HOURS_RANGE[part]),
                          counted_gpu_seconds=round(c, 2), cumulative_wall_seconds=round(w, 2),
                          gpu_name=(res or {}).get("gpu_name"),
                          status="pending" if res is None else res.get("status", "complete" if res.get("complete") else "in_progress"))
        counted += c
        wall += w
    return dict(parts=rows, counted_gpu_seconds_total=round(counted, 2), cumulative_wall_seconds_total=round(wall, 2))


def format_budget_table(budget: dict) -> str:
    lines = [f"{'part':<15} {'est_L4_h':>10} {'counted_s':>10} {'wall_s':>9}  {'gpu':<22} status", "-" * 90]
    for part, row in budget["parts"].items():
        lo, hi = row["expected_l4_hours_range"]
        lines.append(f"{part:<15} {f'{lo:.2f}-{hi:.2f}':>10} {row['counted_gpu_seconds']:>10.1f} "
                     f"{row['cumulative_wall_seconds']:>9.1f}  {(row['gpu_name'] or '-')[:22]:<22} {row['status']}")
    lines.append("-" * 90)
    lines.append(f"{'TOTAL':<15} {'':>10} {budget['counted_gpu_seconds_total']:>10.1f} "
                 f"{budget['cumulative_wall_seconds_total']:>9.1f}")
    return "\n".join(lines)


def summary(root: Path) -> dict:
    parts = {part: read_json(root / part / "result.json") for part in PARTS}
    compare = parts.get("compare") or {}
    ceiling = parts.get("ceiling") or {}
    retained = None
    if compare.get("complete") and ceiling.get("complete"):
        g = ceiling["screen"]["mean"]
        retained = dict(
            ceiling_mean=g,
            note="parity(student) / G, where G = Sym24(P4) - P4 on the parity deals; descriptive only",
            shares={k: (v["mean"] / g if g else None) for k, v in compare.get("parity_vs_p4", {}).items()},
        )
    result = dict(
        experiment_manifest=read_json(root / "experiment_manifest.json"),
        parts=parts,
        budget=budget_accounting(root),
        decision=compare.get("decision"),
        averaging_gain_retained=retained,
        rule=PREREGISTERED_RULE,
    )
    write_json(root / "SUMMARY.json", result)
    return result


# ----------------------------------------------------------------------- smoke
def _state_equal(a: Path, b: Path) -> bool:
    sa = torch.load(a, map_location="cpu", weights_only=False)["state"]
    sb = torch.load(b, map_location="cpu", weights_only=False)["state"]
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


def smoke(root: Path, small: Path, dev: torch.device, until, *, p4_best: Path | None = None,
          stop_flag: _StopFlag | None = None) -> dict:
    """Every part at toy size on this device, with forced pauses and resumes, against a toy arch root."""
    t0 = time.perf_counter()
    dev = torch.device(dev)
    runtime_fp = configure_runtime(dev, tf32=True)
    path = root / "smoke/result.json"
    existing = read_json(path)
    write_json(path, dict(complete=False, status="in_progress", gpu_name=_gpu_name(dev), code_revision=_git_revision(),
                          counted_gpu_seconds=float((existing or {}).get("counted_gpu_seconds", 0.0) or 0.0),
                          cumulative_wall_seconds=float((existing or {}).get("cumulative_wall_seconds", 0.0) or 0.0),
                          invocations=int((existing or {}).get("invocations", 0) or 0)))
    checks: dict = {}
    try:
        deadline = _wrap_deadline(until, stop_flag)
        # 1. The loss: zero for an exactly invariant network (Sym24 of a toy net), positive for a plain one.
        torch.manual_seed(5)
        toy = arch.build(dict(ARCH_TOY_ARMS["a0"])).to(dev).eval()
        tables = ViewTables(toy.encoder, dev)
        g = torch.Generator().manual_seed(7)
        x = torch.randint(0, 2, (64, native.feature_dim(toy.encoder)), generator=g).float().to(dev)
        legal = torch.rand((64, native.NUM_ACTIONS), generator=g).lt(0.2).to(dev)
        legal[:, 0] = True
        views = sample_views(64, symmetry.is_showing(x), g)
        with torch.no_grad():
            inv, _ = consistency_rows(symmetry.Symmetric(toy, play_views=range(24)).to(dev).eval(), x, legal, views, tables)
            plain, _ = consistency_rows(toy, x, legal, views, tables)
        if dev.type == "cuda":
            # Toy distillation runs without autocast; exercise the full-size arm's bf16 path once.
            big = arch.build(dict(SYM_ARMS["s1"])).to(dev).train()
            opt = device.adamw(big.parameters(), 1e-4, 0.0, dev)
            xb = torch.randint(0, 2, (512, native.feature_dim(big.encoder)), generator=g).float().to(dev)
            lb = torch.rand((512, native.NUM_ACTIONS), generator=g).lt(0.2).to(dev)
            lb[:, 0] = True
            vb = sample_views(512, symmetry.is_showing(xb), g)
            cons, logp = consistency_rows(big, xb, lb, vb, ViewTables(big.encoder, dev), amp=torch.bfloat16)
            loss = (kl(logp.detach(), logp) + cons).mean()
            loss.backward()
            opt.step()
            checks["bf16_step_loss"] = float(loss)
            assert math.isfinite(checks["bf16_step_loss"]), checks
        checks["loss_invariant_max"] = float(inv.abs().max())
        checks["loss_plain_mean"] = float(plain.mean())
        assert checks["loss_invariant_max"] < 1e-4 and checks["loss_plain_mean"] > 1e-6, checks

        p4 = p4_best if (p4_best is not None and p4_best.is_file()) else small
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            arch_root = tmp / ARCH_ROOT
            ref = SymBundle(tmp, p4, "", dev, arch_root=None, toy=True, root=arch_root,
                            arms={a: dict(ARCH_TOY_ARMS[a]) for a in ARCH_STUDENTS}, weights={}, reference_arms={},
                            stop_flag=stop_flag)
            for a in ARCH_STUDENTS:
                assert ref.distill(a, deadline)["complete"]
            sym = SymBundle(tmp, p4, "", dev, arch_root=arch_root, toy=True, root=tmp / ROOT, stop_flag=stop_flag)
            assert not sym.p4_consistency(time.monotonic() - 1.0)["complete"]
            pc = sym.p4_consistency(deadline)
            assert pc["complete"] and sym.p4_consistency(deadline) == pc
            for arm in ("s1", "r0"):
                partial = sym.distill(arm, deadline, max_steps=2)
                assert not partial["complete"] and partial["distill"]["steps"] == 2
                paused = sym.distill(arm, deadline, parity_until=time.monotonic() - 1.0)
                assert not paused["complete"] and paused["distill"]["complete"]
                done = sym.distill(arm, deadline)
                assert done["complete"] and done["parity_passed"] and sym.distill(arm, deadline) == done
                assert done["teacher_match"]["all_match"], done["teacher_match"]
            # Uninterrupted S1 in a second root: a forced pause and resume must give the same student (CPU: exact).
            straight = SymBundle(tmp, p4, "", dev, arch_root=arch_root, toy=True, root=tmp / "straight", stop_flag=stop_flag)
            assert straight.distill("s1", deadline)["complete"]
            checks["resume_exact"] = _state_equal(tmp / ROOT / "distill_s1/student.pt", tmp / "straight/distill_s1/student.pt")
            checks["r0_reproduces_a0"] = _state_equal(tmp / ROOT / "distill_r0/student.pt", arch_root / "distill_a0/student.pt")
            checks["s1_differs_from_a0"] = not _state_equal(tmp / ROOT / "distill_s1/student.pt", arch_root / "distill_a0/student.pt")
            assert checks["s1_differs_from_a0"]
            if dev.type == "cpu":
                assert checks["resume_exact"] and checks["r0_reproduces_a0"], checks
            assert not sym.compare(time.monotonic() - 1.0)["complete"]
            cmp = sym.compare(deadline)
            assert cmp["complete"] and sym.compare(deadline) == cmp
            assert "s1_minus_a0" in cmp["decision"] and "s1_minus_a2" in cmp["decision"]
            checks["a0_replay_identical_share"] = cmp["a0_replay"]["identical_share"]
            assert not sym.ceiling(time.monotonic() - 1.0)["complete"]
            ce = sym.ceiling(deadline)
            assert ce["complete"] and sym.ceiling(deadline) == ce
            s = summary(tmp / ROOT)
            assert s["decision"]["rule"] == PREREGISTERED_RULE and s["averaging_gain_retained"] is not None
    except BaseException as exc:
        write_json(path, dict(complete=False, status="failed", error=f"{type(exc).__name__}: {exc}",
                              gpu_name=_gpu_name(dev), code_revision=_git_revision(), checks=checks,
                              **_accumulate_wall(existing, time.perf_counter() - t0)))
        raise
    elapsed = time.perf_counter() - t0
    res = dict(complete=True, status="complete", gpu_name=_gpu_name(dev), runtime_fingerprint=runtime_fp,
               device_info=device.describe(dev), code_revision=_git_revision(),
               p4_best_sha256=sha256(p4_best) if (p4_best is not None and p4_best.is_file()) else None,
               p4_best_fallback=not (p4_best is not None and p4_best.is_file()), checks=checks,
               consistency_weights=CONSISTENCY_WEIGHTS, s1_config=arch.model_config(SYM_ARMS["s1"]),
               counted_gpu_seconds=round(float((existing or {}).get("counted_gpu_seconds", 0.0) or 0.0) + elapsed, 2),
               **_accumulate_wall(existing, elapsed))
    write_json(path, res)
    return res


def validate_smoke_for_full_run(root: Path, p4_best: Path) -> None:
    s = read_json(root / "smoke/result.json")
    if not s or not s.get("complete"):
        raise RuntimeError("smoke must pass before any full part")
    if s.get("p4_best_fallback") or s.get("p4_best_sha256") != sha256(p4_best):
        raise RuntimeError("smoke did not run with the current P4 best; rerun smoke with --p4-best")
    if s.get("code_revision") != _git_revision():
        raise RuntimeError("smoke code revision differs from the current checkout; rerun smoke")
    if s.get("consistency_weights") != CONSISTENCY_WEIGHTS or s.get("s1_config") != arch.model_config(SYM_ARMS["s1"]):
        raise RuntimeError("smoke used other arm settings; rerun smoke")


# ----------------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=ALL_CLI_PARTS)
    parser.add_argument("--drive", required=True, type=Path, help="tuppi_training directory on Drive")
    parser.add_argument("--arch-root", type=Path, default=None, help="the arch bundle's run folder (read only)")
    parser.add_argument("--p4-best", type=Path, default=None, help="P4 best_actor.pt (teacher and parity opponent)")
    parser.add_argument("--offer-model", default=None, help="fast sooli offer model for teacher self-play")
    parser.add_argument("--small", type=Path, default=bundle.SMALL, help="small toy actor for smoke")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--hours", type=float, default=None, help="wall-clock budget for this invocation")
    parser.add_argument("--save-minutes", type=float, default=SAVE_MINUTES)
    parser.add_argument("--allow-other-gpu", action="store_true", help="any native-BF16 CUDA GPU, not only L4/A100")
    parser.add_argument("--allow-runtime-change", action="store_true",
                        help="allow torch/CUDA/cuDNN version changes across sessions (never the GPU model)")
    parser.add_argument("--strict-teacher-match", choices=("auto", "always", "never"), default="auto")
    args = parser.parse_args(argv)

    root = args.drive / ROOT
    if args.part == "summary":
        s = summary(root)
        print(format_budget_table(s["budget"]), flush=True)
        print(json.dumps(dict(decision=s["decision"], averaging_gain_retained=s["averaging_gain_retained"]), indent=2),
              flush=True)
        return
    hours = WALL_HOURS[args.part] if args.hours is None else args.hours
    if not math.isfinite(hours) or hours <= 0 or not math.isfinite(args.save_minutes) or args.save_minutes <= 0:
        parser.error("--hours and --save-minutes must be finite and positive")
    dev = device.pick(args.device)
    configure_runtime(dev, tf32=True)
    tn.use_cpus(args.threads)

    stop_flag = _StopFlag()
    prev = {}

    def _handle_stop(signum, frame):
        if stop_flag.requested:
            raise KeyboardInterrupt
        stop_flag.request(signum)
        print(f"signal {signum}: stopping after the current work unit and saving checkpoint", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        prev[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle_stop)
    try:
        until = _Deadline(time.monotonic() + 3600.0 * hours, stop_flag)
        p4_best = args.p4_best if args.p4_best is not None else args.drive / P4_BEST_REL
        if args.part == "smoke":
            if dev.type == "cuda":
                check_gpu_policy(dev, allow_other_gpu=args.allow_other_gpu)
            try:
                result = smoke(root, args.small, dev, until, p4_best=p4_best if p4_best.is_file() else None,
                               stop_flag=stop_flag)
            except Exception:
                if stop_flag.requested:
                    print("smoke interrupted by a stop request; it restarts from scratch when rerun", flush=True)
                    raise SystemExit(2)
                raise
            print(json.dumps(result, indent=2), flush=True)
            return
        validate_smoke_for_full_run(root, p4_best)
        check_gpu_policy(dev, allow_other_gpu=args.allow_other_gpu)
        offer = args.offer_model
        if offer is None:
            candidate = args.drive / OFFER_REL
            offer = str(candidate) if candidate.is_file() else ""
        runner = SymBundle(args.drive, p4_best, offer, dev,
                           arch_root=args.arch_root if args.arch_root is not None else args.drive / ARCH_ROOT,
                           save_minutes=args.save_minutes, stop_flag=stop_flag,
                           allow_runtime_change=args.allow_runtime_change,
                           strict_teacher_match=args.strict_teacher_match)
        try:
            if args.part.startswith("distill_"):
                result = runner.distill(args.part.removeprefix("distill_"), until)
            else:
                result = getattr(runner, args.part)(until)
        finally:
            s = summary(root)
            print(format_budget_table(s["budget"]), flush=True)
        print(json.dumps(result, indent=2), flush=True)
        if not result.get("complete"):
            raise SystemExit(2)
    finally:
        for sig, handler in prev.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
