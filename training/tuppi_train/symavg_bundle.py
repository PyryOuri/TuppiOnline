"""Resumable Colab bundle runner for suit-averaging at inference: SymK(P4) against plain P4.

SymK(P4) is P4 with its logits averaged over a set of K suit relabellings at every decision
(`symmetry.Symmetric`). The sym bundle measured K = 24 on the 32,768 paired 0-0 parity deals
(+0.00029 [+0.00018, +0.00040]); this bundle measures the curve over K, the match-weighted deals, and the
CPU cost per decision, and applies a pre-registered rule. It reuses the sym bundle's paired 0-0 screen
(`sym_bundle.SymBundle.paired_zero_screen`, the code that produced the stored ceiling) so that K = 24 can be
checked against the stored per-deal values. See training/BUNDLE_SYMAVG_20261207.md.
"""

from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import signal
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import arch, bundle, device, lockstep, symmetry, sym_bundle, tn
from .arch_bundle import (
    MEASURE_SEED,
    PARITY_SEED,
    SCREEN_SEEDS,
    _accumulate_wall,
    _check_screen_chunk,
    _Deadline,
    _git_revision,
    _gpu_name,
    _StopFlag,
    _unique_fingerprints,
    _validate_manifest_with_runtime,
    _wrap_deadline,
    configure_runtime,
)
from .bundle import read_json, sha256
from .equity_refit import write_json
from tuppi_ai import native
from tuppi_ai.best import EQUITY
from tuppi_ai.value import _unpack

ROOT = "runs/bundle_symavg_20261207"
SYM_ROOT = sym_bundle.ROOT                       # runs/bundle_sym_20261206 (read only: the stored ceiling)
P4_BEST_REL = sym_bundle.P4_BEST_REL
A = native.NUM_ACTIONS
WEIGHTED_SEED = SCREEN_SEEDS["weighted"]         # the arch bundle's weighted screen bank (2026122001)

# ----------------------------------------------------------------------- view sets
# Indices into symmetry.ALL_PERMS. ALL_PERMS[0..3] are the colour-preserving relabellings (identity, swap the
# reds, swap the blacks, both), the exact symmetries of the rules. The subgroups of the 24 suit arrangements
# that contain them are exactly: themselves (4), the stabiliser of the colour partition {reds}, {blacks}
# (8: also swap the two colours as blocks) and all 24. K = 2 is the subgroup {identity, swap both pairs}.
PAIR = (0, 3)
EXACT = symmetry.EXACT
COLOUR_BLOCKS = tuple(i for i, p in enumerate(symmetry.ALL_PERMS) if {p[0], p[1]} in ({0, 1}, {2, 3}))
ALL24 = tuple(range(24))
# show: views on showing (bidding) rows, where a card's colour matters, so only exact symmetries;
# play: views on card-play rows. K names the play set's size.
VIEW_SETS = {
    2: dict(show=PAIR, play=PAIR),
    4: dict(show=EXACT, play=EXACT),
    8: dict(show=EXACT, play=COLOUR_BLOCKS),
    24: dict(show=EXACT, play=ALL24),
}
# Pre-registered (7 December 2026, before any run): every K runs in both modes.
CURVE_KS = (2, 4, 8, 24)
WEIGHTED_KS = (2, 4, 8, 24)

PARTS = ("smoke", "curve", "weighted", "timing", "compare")
ALL_CLI_PARTS = (*PARTS, "summary")
ALLOWED_GPUS = ("L4", "A100")

# Planning ranges, L4 wall hours. Basis: the sym bundle's ceiling (Sym24 vs P4, 32,768 deals) took 226 s
# counted on an L4 (28 s per 4,096-deal chunk) and its A0 replay (plain vs plain) 7.6 s per chunk.
EXPECTED_L4_HOURS_RANGE = {
    "smoke": (0.01, 0.05),
    "curve": (0.12, 0.25),
    "weighted": (0.12, 0.25),
    "timing": (0.02, 0.08),
    "compare": (0.005, 0.03),
}
WALL_HOURS = {"smoke": 0.5, "curve": 1.0, "weighted": 1.0, "timing": 0.5, "compare": 0.5}

PREREGISTERED_RULE = (
    "Pre-registered decision rule (7 December 2026, before any run of this bundle): for each K in {2, 4, 8, 24}, "
    "SymK(P4) is worth integrating if (a) its paired 0-0 contrast against plain P4 on the 32,768 parity deals "
    "(PARITY_SEED 2026120120 + chunk start, 8 games per base deal) has a 95% lower bound above 0, AND (b) its "
    "paired match-weighted contrast against plain P4 on 32,768 weighted deals (the arch bundle's weighted screen "
    "bank, seed 2026122001 + chunk start, start scores drawn from the score-visit table with seed + chunk start + 1) "
    "has a 95% lower bound above 0. The result is the smallest K that passes, or none. Intervals are normal 95% "
    "intervals over base deals (lockstep.interval), unadjusted; a Bonferroni-adjusted bound over the four K is "
    "reported, not gating. The CPU cost per decision of each K is reported alongside, not gating. SymK averages "
    "the logits over its views: K views on card-play rows, and on showing rows the exact symmetries within the "
    "set (2 for K = 2, else 4). The K = 24 0-0 result on these deals is already known from the sym bundle's "
    "ceiling (+0.00029 [+0.00018, +0.00040]); its rerun is a reproducibility check, so for K = 24 only (b) is new "
    "evidence."
)


def view_spec(k: int) -> str:
    vs = VIEW_SETS[k]
    return f"show={','.join(map(str, vs['show']))};play={','.join(map(str, vs['play']))}"


def make_symk(net, k: int, *, group: int = 4):
    """SymK(net) as `symmetry.Symmetric`. K = 24 is exactly the sym bundle's Sym24 (EXACT on showing rows, all 24
    arrangements on card play, group 4), so its outputs are bit-identical to the stored ceiling's network."""
    vs = VIEW_SETS[k]
    play = None if vs["play"] == vs["show"] else vs["play"]
    return symmetry.Symmetric(net, views=vs["show"], play_views=play, group=group).eval()


def compose(p, q):
    """The suit relabelling `p` after `q` (new suit of each old suit)."""
    return tuple(p[q[s]] for s in range(4))


def is_subgroup(views) -> bool:
    perms = {symmetry.ALL_PERMS[v] for v in views}
    return symmetry.ALL_PERMS[0] in perms and all(compose(p, q) in perms for p in perms for q in perms)


# ----------------------------------------------------------------------- statistics
_Z95 = 1.959963984540054


def mode_summary(values: np.ndarray, *, family: int = len(CURVE_KS)) -> dict:
    """Mean and 95% interval of per-base-deal paired values, plus a Bonferroni bound over `family` tests."""
    v = np.asarray(values, dtype=np.float64)
    mean, half = lockstep.interval(v)
    zb = statistics.NormalDist().inv_cdf(1.0 - 0.05 / (2 * family))
    return dict(mean=mean, ci95=[mean - half, mean + half], half_width=half, n=int(len(v)),
                z=(mean / (half / 1.96)) if half > 0 else None,
                bonferroni_lower=mean - half * zb / 1.96, bonferroni_family=family)


def evaluate_rule(zero: dict[int, np.ndarray], weighted: dict[int, np.ndarray], *,
                  costs: dict | None = None) -> dict:
    """The pre-registered rule: K passes if both its 0-0 and its weighted 95% lower bounds are above 0."""
    per_k = {}
    passing = []
    for k in sorted(set(CURVE_KS) | set(zero) | set(weighted)):
        z = mode_summary(zero[k]) if k in zero else None
        w = mode_summary(weighted[k]) if k in weighted else None
        passed = bool(z is not None and w is not None and z["ci95"][0] > 0.0 and w["ci95"][0] > 0.0)
        per_k[str(k)] = dict(zero=z, weighted=w, passed=passed,
                             zero_lower_above_0=None if z is None else bool(z["ci95"][0] > 0.0),
                             weighted_lower_above_0=None if w is None else bool(w["ci95"][0] > 0.0),
                             cost=(costs or {}).get(str(k)))
        if passed:
            passing.append(k)
    missing = [k for k in CURVE_KS if k not in zero or k not in weighted]
    # With a K missing, the smallest passing K is undefined (the missing one might pass).
    smallest = min(passing) if passing and not missing else None
    if missing:
        outcome = ("incomplete: " + ", ".join(f"K={k}" for k in missing) + " missing; passing so far: "
                   + (", ".join(map(str, passing)) or "none"))
    elif smallest:
        outcome = f"pass: Sym{smallest}(P4) is worth integrating (smallest passing K = {smallest})"
    else:
        outcome = "fail: no K has both lower bounds above 0"
    return dict(rule=PREREGISTERED_RULE, per_k=per_k, passing_ks=passing, smallest_passing_k=smallest,
                missing=missing, outcome=outcome)


def k_contrasts(values: dict[int, np.ndarray]) -> dict:
    """Descriptive paired contrasts between the K arms on the same deals (both against the same P4 opponent)."""
    ks = sorted(values)
    out = {}
    for i, k in enumerate(ks):
        for j in ks[i + 1:]:
            out[f"sym{j}_minus_sym{k}"] = sym_bundle.paired_contrast(values[j], values[k])
    return out


def reproducibility(new: np.ndarray, stored: np.ndarray) -> dict:
    new, stored = np.asarray(new, dtype=np.float64), np.asarray(stored, dtype=np.float64)
    if new.shape != stored.shape:
        raise ValueError(f"reproducibility: shapes differ ({new.shape} vs {stored.shape})")
    d = new - stored
    return dict(deals=int(len(new)), identical_deals=int((d == 0).sum()), identical_share=float((d == 0).mean()),
                exact=bool((d == 0).all()), mean_difference=float(d.mean()), max_abs_difference=float(np.abs(d).max()),
                new_mean=float(new.mean()), stored_mean=float(stored.mean()))


def load_screen_values(screen_dir: Path, *, mode: str, size: int, chunk: int, seed: int, expect: dict,
                       allow_runtime_change: bool = False) -> np.ndarray:
    """Per-deal values of a paired screen written by this bundle, verified against its seed manifest (mode, bank,
    actor, opponent, equity, view spec) and every chunk's provenance."""
    manifest = read_json(screen_dir / "seed_manifest.json")
    if manifest is None:
        raise FileNotFoundError(screen_dir / "seed_manifest.json")
    want = dict(mode=mode, size=size, chunk=chunk, seed=seed, **expect)
    bad = {k: (manifest.get(k), v) for k, v in want.items() if manifest.get(k) != v}
    if bad:
        raise ValueError(f"{screen_dir}: screen manifest does not match the expected bank: {bad}")
    hashes = {k: v for k, v in manifest.items() if k not in ("mode", "size", "chunk", "seed")}
    values: list[float] = []
    for start in range(0, size, chunk):
        n = min(chunk, size - start)
        path = screen_dir / f"{mode}_{start:06d}.json"
        data = read_json(path)
        if data is None:
            raise FileNotFoundError(path)
        _check_screen_chunk(path, data, bundle.chunk_provenance(hashes, mode, start, n, seed), mode,
                            allow_runtime_change=allow_runtime_change)
        values.extend(data["values"])
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != size or not np.isfinite(arr).all():
        raise ValueError(f"{screen_dir}: per-deal values must be {size} finite numbers")
    return arr


# ----------------------------------------------------------------------- CPU timing
def _block_timer(fn, *, min_block_s: float, max_calls: int = 2000) -> int:
    """Calls per timed block so that a block lasts at least `min_block_s` (after a warm-up)."""
    for i in range(3):
        fn(i)
    t0 = time.perf_counter()
    fn(3)
    one = max(time.perf_counter() - t0, 1e-7)
    return int(min(max_calls, max(1, math.ceil(min_block_s / one))))


def _percentile(xs, q):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def cpu_decision_timing(net, play_rows: torch.Tensor, show_rows: torch.Tensor, ks=CURVE_KS, *, rounds: int = 25,
                        min_block_s: float = 0.02, thread_settings=(1, None), use_native: bool = True,
                        deadline=None, progress_seconds: float = 15.0) -> dict:
    """CPU ms per decision of plain P4 and SymK(P4) on real rows (P4's own roll-outs), robustly measured.

    Per configuration: a warm-up, then calls per block calibrated to >= `min_block_s`, then `rounds` rounds in which
    every configuration runs one block, interleaved in a rotating order. The statistic is the median over rounds
    of the per-call mean (p10/p90 and the minimum are kept). Configurations, per torch thread setting:
    - plain_b1 / plain_b64: one decision (1 row) / 64 decisions in one call;
    - sym{K}_b1: one decision through SymK with all K views stacked into one forward (product-like);
    - sym{K}_b64: 64 decisions, 64 x K rows in one forward;
    - raw{K}_rows: the network alone on K pre-relabelled rows (the cost floor, no gather or average);
    - sym{K}_show_b1: one showing decision (exact views only).
    With `use_native`, the native C MLP (tc_mlp_forward, the product's network code) on 1 row and on K rows."""
    net = net.eval()
    xp = play_rows.float().contiguous()
    xs = show_rows.float().contiguous()
    if len(xp) < 1:
        raise ValueError("timing needs at least one card-play row")
    n_p, n_s = len(xp), len(xs)
    b64 = torch.cat([xp] * math.ceil(64 / n_p))[:64]
    syms = {k: make_symk(net, k, group=len(VIEW_SETS[k]["play"])) for k in ks}
    raw = {k: torch.stack([xp[0][torch.from_numpy(symmetry.feature_perm(symmetry.ALL_PERMS[v], net.encoder))]
                           for v in VIEW_SETS[k]["play"]]) for k in ks}

    def configs():
        out = {"plain_b1": (lambda i: net(xp[i % n_p:i % n_p + 1])), "plain_b64": (lambda i: net(b64))}
        for k in ks:
            s = syms[k]
            out[f"sym{k}_b1"] = (lambda i, s=s: s(xp[i % n_p:i % n_p + 1]))
            out[f"sym{k}_b64"] = (lambda i, s=s: s(b64))
            out[f"raw{k}_rows"] = (lambda i, r=raw[k]: net(r))
            if n_s:
                out[f"sym{k}_show_b1"] = (lambda i, s=s: s(xs[i % n_s:i % n_s + 1]))
        return out

    groups: dict[str, dict] = {}
    saved_threads = torch.get_num_threads()
    t_start = time.perf_counter()
    try:
        with torch.inference_mode():
            for threads in thread_settings:
                tag = f"torch_threads_{threads if threads else saved_threads}"
                torch.set_num_threads(threads if threads else saved_threads)
                groups[tag] = _run_interleaved(configs(), rounds=rounds, min_block_s=min_block_s, deadline=deadline,
                                               label=tag, t_start=t_start, progress_seconds=progress_seconds)
                if groups[tag] is None:
                    return dict(complete=False)
        if use_native:
            try:
                mlp = native.Mlp(net)
            except Exception as exc:  # noqa: BLE001 - recorded, not fatal (e.g. a non-QNet architecture)
                groups["native"] = dict(status="unavailable", error=f"{type(exc).__name__}: {exc}")
            else:
                u1 = xp.to(torch.uint8).numpy()
                nat = {"native_plain_b1": (lambda i: mlp.forward(u1[i % n_p:i % n_p + 1]))}
                for k in ks:
                    rows = np.ascontiguousarray(raw[k].to(torch.uint8).numpy())
                    nat[f"native{k}_rows"] = (lambda i, r=rows: mlp.forward(r))
                groups["native"] = _run_interleaved(nat, rounds=rounds, min_block_s=min_block_s, deadline=deadline,
                                                    label="native", t_start=t_start, progress_seconds=progress_seconds)
                if groups["native"] is None:
                    return dict(complete=False)
    finally:
        torch.set_num_threads(saved_threads)
    return dict(complete=True, groups=groups, play_rows=n_p, show_rows=n_s,
                method=dict(rounds=rounds, min_block_s=min_block_s, statistic="median over rounds of the per-call "
                            "mean within a block; blocks interleaved in a rotating order after a warm-up",
                            threads_default=saved_threads),
                seconds=round(time.perf_counter() - t_start, 2))


def _run_interleaved(cfgs: dict, *, rounds: int, min_block_s: float, deadline, label: str, t_start: float,
                     progress_seconds: float) -> dict | None:
    names = list(cfgs)
    calls = {name: _block_timer(cfgs[name], min_block_s=min_block_s) for name in names}
    samples = {name: [] for name in names}
    last = time.perf_counter()
    for r in range(rounds):
        if deadline is not None and time.monotonic() >= deadline:
            return None
        order = names[r % len(names):] + names[:r % len(names)]
        for name in order:
            fn, n = cfgs[name], calls[name]
            t0 = time.perf_counter()
            for i in range(n):
                fn(i)
            samples[name].append(1000.0 * (time.perf_counter() - t0) / n)
        if time.perf_counter() - last >= progress_seconds or r == rounds - 1:
            last = time.perf_counter()
            print(f"timing {label}: round {r + 1}/{rounds} ({last - t_start:.0f} s)", flush=True)
    return {name: dict(ms_median=round(statistics.median(s), 5), ms_p10=round(_percentile(s, 10), 5),
                       ms_p90=round(_percentile(s, 90), 5), ms_min=round(min(s), 5), calls_per_block=calls[name],
                       rounds=len(s)) for name, s in samples.items()}


def product_costs(timing: dict, ks=CURVE_KS) -> dict:
    """Per K: CPU ms per card-play decision and the multiple of plain P4 (native C MLP if measured, and torch at one
    thread); a showing decision costs min(K, 4) / K of that."""
    groups = (timing or {}).get("groups") or {}
    nat = groups.get("native")
    if not (isinstance(nat, dict) and "native_plain_b1" in nat):
        nat = None
    one = groups.get("torch_threads_1")
    out = {}
    for k in ks:
        row = dict(views_card_play=len(VIEW_SETS[k]["play"]), views_showing=len(VIEW_SETS[k]["show"]))
        if nat:
            p, s = nat["native_plain_b1"]["ms_median"], nat[f"native{k}_rows"]["ms_median"]
            row.update(native_ms_plain=p, native_ms_symk=s, native_multiple=round(s / p, 2) if p else None)
        if one:
            p, s = one["plain_b1"]["ms_median"], one[f"sym{k}_b1"]["ms_median"]
            row.update(torch1_ms_plain=p, torch1_ms_symk=s, torch1_multiple=round(s / p, 2) if p else None,
                       torch1_ms_per_decision_b64_plain=round(one["plain_b64"]["ms_median"] / 64, 5),
                       torch1_ms_per_decision_b64_symk=round(one[f"sym{k}_b64"]["ms_median"] / 64, 5))
        out[str(k)] = row
    out["_note"] = ("native_*: the network forward on 1 row vs K pre-relabelled rows stacked in one call; the feature "
                    "gather (K x feature columns) and averaging (K x 156 logits) are excluded and are microseconds. "
                    "torch1_*: the full SymK module at one thread, gather and averaging included. A showing decision "
                    "uses views_showing views.")
    return out


@torch.no_grad()
def choice_changes(net, feat_np: np.ndarray, mask_np: np.ndarray, dev: torch.device, ks=CURVE_KS) -> dict:
    """Share of choice rows (P4's own roll-outs) where SymK's greedy legal action differs from plain P4's."""
    dim = native.feature_dim(net.encoder)
    x = _unpack(torch.from_numpy(np.ascontiguousarray(feat_np)).to(dev), dim)
    legal = _unpack(torch.from_numpy(np.ascontiguousarray(mask_np)).to(dev), A).bool()
    play = ~symmetry.is_showing(x)
    g0 = lockstep.greedy(net(x).float().masked_fill(~legal, -1e9))
    out = dict(rows=int(len(x)), play_rows=int(play.sum()))
    for k in ks:
        gk = lockstep.greedy(make_symk(net, k).to(dev)(x).float().masked_fill(~legal, -1e9))
        diff = gk != g0
        out[str(k)] = dict(all_rows=float(diff.float().mean()),
                           play_rows=float(diff[play].float().mean()) if play.any() else None,
                           show_rows=float(diff[~play].float().mean()) if (~play).any() else None)
    return out


# ----------------------------------------------------------------------- GPU policy
def check_gpu_policy(dev: torch.device, *, allow_other_gpu: bool = False) -> str:
    dev = torch.device(dev)
    name = _gpu_name(dev)
    if dev.type != "cuda":
        if allow_other_gpu:
            return name
        raise RuntimeError(f"full parts need a CUDA L4 or A100 (found {name!r}); set ALLOW_OTHER_GPU to override")
    if not allow_other_gpu and not any(g in name.upper() for g in ALLOWED_GPUS):
        raise RuntimeError(f"full parts need an L4 or an A100 (found {name!r}); set ALLOW_OTHER_GPU = True to override")
    return name


# ----------------------------------------------------------------------- the bundle
class SymAvgBundle(sym_bundle.SymBundle):
    """SymK(P4) against plain P4: the curve over K at 0-0, the weighted deals, timing, compare.

    Inherits the sym bundle's runner only for its paired 0-0 screen (the stored ceiling's code), its P4 loading and
    the arch bundle's manifest, runtime and cooperative-stop machinery; it trains nothing."""

    def __init__(self, drive: Path, p4_best: str | Path, dev: torch.device, *, sym_root: Path | None,
                 toy: bool = False, root: Path | None = None, stop_flag: _StopFlag | None = None,
                 allow_runtime_change: bool = False):
        super().__init__(drive, p4_best, "", dev, arch_root=None, toy=toy,
                         root=Path(root) if root is not None else Path(drive) / ROOT, arms={}, weights={},
                         reference_arms={}, stop_flag=stop_flag, allow_runtime_change=allow_runtime_change)
        self.sym_root = Path(sym_root) if sym_root is not None else None
        self.timing_rounds, self.timing_block = (3, 0.002) if toy else (25, 0.02)

    def _experiment_manifest(self) -> dict:
        return dict(
            bundle="symavg_20261207",
            p4_best_sha256=sha256(self.p4_best),
            equity_sha256=sha256(EQUITY),
            visits_sha256=sha256(bundle.VISITS),
            toy=self.toy,
            view_sets={str(k): view_spec(k) for k in VIEW_SETS},
            curve_ks=list(CURVE_KS),
            weighted_ks=list(WEIGHTED_KS),
            sizes=dict(zero=self.parity_base, zero_chunk=self.parity_chunk, weighted=self.base,
                       weighted_chunk=self.chunk),
            seeds=dict(parity=PARITY_SEED, weighted=WEIGHTED_SEED, measure=MEASURE_SEED),
            code_revision=_git_revision(),
        )

    def _hashes(self, k: int, p4_sha: str) -> dict:
        return dict(actor_sha256=f"sym{k}:{p4_sha}", parent_sha256=p4_sha, view_spec=view_spec(k))

    # ------------------------------------------------------------ paired weighted screen
    def paired_weighted_screen(self, net_a, net_b, hashes: dict, out: Path, until, *, size: int, chunk: int,
                               seed: int, label: str) -> dict:
        """The arch screen's weighted mode (`_screen_actor`) for arbitrary networks: duplicate deals whose start
        scores are drawn from the score-visit table (seed + start + 1), with per-chunk provenance, runtime
        fingerprints, cooperative stop and resume. Otherwise as `paired_zero_screen`."""
        deadline = _wrap_deadline(until, self.stop_flag)
        runtime_fp = configure_runtime(self.dev, tf32=True)
        native.set_offer_model(None)
        hashes = dict(hashes, equity_sha256=sha256(EQUITY), code_revision=_git_revision(), runtime_fingerprint=runtime_fp)
        manifest = dict(mode="weighted", size=size, chunk=chunk, seed=seed, **hashes)
        manifest_path = out / "seed_manifest.json"
        previous = read_json(manifest_path)
        if previous is not None:
            _validate_manifest_with_runtime(previous, manifest, allow_runtime_change=self.allow_runtime_change,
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
            path = out / f"weighted_{start:06d}.json"
            data = read_json(path)
            provenance = bundle.chunk_provenance(hashes, "weighted", start, n, seed)
            if data is not None and "provenance" in data:
                chunk_fps.append(_check_screen_chunk(path, data, provenance, "weighted",
                                                     allow_runtime_change=self.allow_runtime_change))
                counted_s += float(data.get("counted_gpu_seconds", 0.0))
            else:
                if time.monotonic() >= deadline:
                    return dict(complete=False, completed_deals=len(values), size=size, counted_gpu_seconds=counted_s,
                                runtime_fingerprint=runtime_fp, runtime_fingerprints=_unique_fingerprints(chunk_fps, runtime_fp))
                device.synchronize(self.dev)
                t0 = time.perf_counter()
                score = self.visits.duplicate_scores(n, provenance["score_seed"])
                v = lockstep.duplicate_eval(env, ca, cb, n, 3, C.c_uint64(provenance["seed"]), net_a.encoder, score=score)
                device.synchronize(self.dev)
                dt = time.perf_counter() - t0
                counted_s += dt
                data = dict(values=v.tolist(), provenance=provenance, runtime_fingerprint=runtime_fp, counted_gpu_seconds=dt)
                write_json(path, data)
                chunk_fps.append(runtime_fp)
                print(f"{label} weighted {start + n:,}/{size:,}", flush=True)
            values.extend(data["values"])
        mean, half = lockstep.interval(np.asarray(values, dtype=np.float64))
        return dict(complete=True, mean=mean, ci95=[mean - half, mean + half], half_width=half, n=size,
                    counted_gpu_seconds=counted_s, runtime_fingerprint=runtime_fp,
                    runtime_fingerprints=_unique_fingerprints(chunk_fps, runtime_fp))

    # ------------------------------------------------------------ screen parts
    def _screen_part(self, part: str, mode: str, ks, until) -> dict:
        self._ensure_experiment_manifest()
        out = self.root / part
        result_path = out / "result.json"
        existing = read_json(result_path)
        p4_sha = sha256(self.p4_best)
        if existing and existing.get("complete"):
            if existing.get("p4_best_sha256") != p4_sha:
                raise ValueError(f"{part}: cached result belongs to another P4 best")
            if self._chunks_present(part, mode, ks):
                return existing
            print(f"{part}: a chunk file of the cached result is missing; recomputing it", flush=True)
        t_wall = time.perf_counter()
        deadline = _wrap_deadline(until, self.stop_flag)
        p4 = arch.load(self.p4_best, self.dev).eval()
        if mode == "zero":
            size, chunk, seed, screen = self.parity_base, self.parity_chunk, PARITY_SEED, self.paired_zero_screen
        else:
            size, chunk, seed, screen = self.base, self.chunk, WEIGHTED_SEED, self.paired_weighted_screen
        per_k, complete = {}, True
        for k in ks:
            net = make_symk(p4, k).to(self.dev)
            res = screen(net, p4, self._hashes(k, p4_sha), out / f"k{k:02d}", deadline, size=size, chunk=chunk,
                         seed=seed, label=f"{part} Sym{k}")
            per_k[str(k)] = {key: v for key, v in res.items() if key != "runtime_fingerprints"}
            if not res["complete"]:
                complete = False
                break
        res = dict(
            complete=complete,
            status="complete" if complete else "in_progress",
            gpu_name=_gpu_name(self.dev),
            p4_best_sha256=p4_sha,
            mode=mode, size=size, chunk=chunk, seed=seed, ks=list(ks),
            view_sets={str(k): view_spec(k) for k in ks},
            per_k=per_k,
            counted_gpu_seconds=sum(float(v.get("counted_gpu_seconds", 0.0)) for v in per_k.values()),
            paused_by_signal=self.stop_flag.signum if self.stop_flag else None,
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(result_path, res)
        return res

    def _chunks_present(self, part: str, mode: str, ks) -> bool:
        size, chunk = (self.parity_base, self.parity_chunk) if mode == "zero" else (self.base, self.chunk)
        return all((self.root / part / f"k{k:02d}" / f"{mode}_{start:06d}.json").is_file()
                   for k in ks for start in range(0, size, chunk))

    def curve(self, until) -> dict:
        """SymK(P4) against plain P4 on the 32,768 paired 0-0 parity deals, for every K in CURVE_KS."""
        return self._screen_part("curve", "zero", CURVE_KS, until)

    def weighted(self, until) -> dict:
        """SymK(P4) against plain P4 on 32,768 match-weighted deals (the arch screen's bank), every K in WEIGHTED_KS."""
        return self._screen_part("weighted", "weighted", WEIGHTED_KS, until)

    def timing(self, until) -> dict:
        """CPU ms per decision, plain vs SymK, on real rows; and how often SymK's choice differs from P4's."""
        self._ensure_experiment_manifest()
        out = self.root / "timing"
        result_path = out / "result.json"
        existing = read_json(result_path)
        p4_sha = sha256(self.p4_best)
        if existing and existing.get("complete"):
            if existing.get("p4_best_sha256") != p4_sha:
                raise ValueError("timing: cached result belongs to another P4 best")
            return existing
        deadline = _wrap_deadline(until, self.stop_flag)
        if time.monotonic() >= deadline:
            return dict(complete=False, status="paused")
        configure_runtime(self.dev, tf32=True)
        t_wall = time.perf_counter()
        p4 = arch.load(self.p4_best, self.dev).eval()
        feat, mask = sym_bundle.measurement_rows(p4, self.dev, games=self.measure_games, max_rows=self.measure_rows)
        changes = choice_changes(p4, feat, mask, self.dev)
        print(f"timing: {changes['rows']} choice rows ({changes['play_rows']} card play); "
              + ", ".join(f"Sym{k} changes {changes[str(k)]['all_rows']:.3f}" for k in CURVE_KS), flush=True)
        x = _unpack(torch.from_numpy(feat), native.feature_dim(p4.encoder)).float()
        show = symmetry.is_showing(x)
        cpu_net = arch.load(self.p4_best, torch.device("cpu")).eval()
        t = cpu_decision_timing(cpu_net, x[~show][:256], x[show][:64], rounds=self.timing_rounds,
                                min_block_s=self.timing_block, deadline=deadline)
        if not t["complete"]:
            return dict(complete=False, status="paused")
        res = dict(
            complete=True, status="complete", gpu_name=_gpu_name(self.dev), p4_best_sha256=p4_sha,
            rows_source=f"P4 greedy self-play, MEASURE_SEED {MEASURE_SEED}, {self.measure_games} games, choice rows, "
                        f"first {self.measure_rows}",
            choice_changes=changes, cpu=t, product_costs=product_costs(t),
            counted_gpu_seconds=time.perf_counter() - t_wall,
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(result_path, res)
        return res

    # ------------------------------------------------------------ compare
    def _stored_ceiling(self) -> dict:
        """The sym bundle's stored Sym24(P4) per-deal values, verified against its manifest and chunk provenance."""
        if self.sym_root is None:
            return dict(status="missing", reason="no sym root given")
        gate = self.sym_root / "ceiling/screen"
        if not (gate / "seed_manifest.json").is_file():
            return dict(status="missing", reason=f"{gate}/seed_manifest.json not found")
        p4_sha = sha256(self.p4_best)
        got = sym_bundle.load_parity_values(gate, size=self.parity_base, chunk=self.parity_chunk, seed=PARITY_SEED,
                                            parent_sha256=p4_sha, actor_sha256=f"sym24:{p4_sha}",
                                            equity_sha256=sha256(EQUITY), allow_runtime_change=True)
        return dict(status="present", values=got["values"],
                    gpu_name=(got["manifest"].get("runtime_fingerprint") or {}).get("gpu_name"),
                    runtime_fingerprint=got["manifest"].get("runtime_fingerprint"),
                    code_revision=got["manifest"].get("code_revision"))

    def _own_values(self, part: str, mode: str, ks) -> dict[int, np.ndarray]:
        p4_sha = sha256(self.p4_best)
        if mode == "zero":
            size, chunk, seed = self.parity_base, self.parity_chunk, PARITY_SEED
        else:
            size, chunk, seed = self.base, self.chunk, WEIGHTED_SEED
        return {k: load_screen_values(self.root / part / f"k{k:02d}", mode=mode, size=size, chunk=chunk, seed=seed,
                                      expect=dict(self._hashes(k, p4_sha), equity_sha256=sha256(EQUITY)),
                                      allow_runtime_change=self.allow_runtime_change) for k in ks}

    def compare(self, until) -> dict:
        """The pre-registered rule, K-vs-K contrasts, product cost per K and the K = 24 reproducibility check.
        Recomputed on every call (it reads only stored files and takes seconds), so timing or the stored ceiling
        becoming available later is picked up."""
        self._ensure_experiment_manifest()
        out = self.root / "compare"
        result_path = out / "result.json"
        existing = read_json(result_path)
        p4_sha = sha256(self.p4_best)
        for part in ("curve", "weighted"):
            if not (read_json(self.root / part / "result.json") or {}).get("complete"):
                raise RuntimeError(f"compare needs a complete {part} part")
        t_wall = time.perf_counter()
        zero = self._own_values("curve", "zero", CURVE_KS)
        weighted = self._own_values("weighted", "weighted", WEIGHTED_KS)
        timing = read_json(self.root / "timing/result.json") or {}
        costs = timing.get("product_costs") if timing.get("complete") else None
        rule = evaluate_rule(zero, weighted, costs=costs)
        stored = self._stored_ceiling()
        if stored["status"] == "present":
            ours = (read_json(self.root / "curve/k24/seed_manifest.json") or {}).get("runtime_fingerprint") or {}
            theirs = stored["runtime_fingerprint"] or {}
            same = {k: ours.get(k) == theirs.get(k) for k in ("gpu_name", "torch_version", "cuda_version", "cudnn_version")}
            repro = dict(status="checked", stored_gpu=stored["gpu_name"], stored_code_revision=stored["code_revision"],
                         stored_runtime_fingerprint=theirs, new_runtime_fingerprint=ours, same_runtime=same,
                         note=("exact equality is expected on the same GPU model and software; on another runtime, "
                               "TF32 rounding can flip near-ties, so a small mismatch there is not an error"),
                         **reproducibility(zero[24], stored["values"]))
        else:
            repro = dict(status=stored["status"], reason=stored.get("reason"))
        res = dict(
            complete=True,
            status=rule["outcome"],
            gpu_name=_gpu_name(self.dev),
            p4_best_sha256=p4_sha,
            decision=rule,
            contrasts=dict(zero=k_contrasts(zero), weighted=k_contrasts(weighted),
                           note="descriptive: SymJ - SymK on the same deals (both against the same plain P4)"),
            ceiling_reproduction=repro,
            choice_changes=timing.get("choice_changes"),
            product_costs=costs,
            counted_gpu_seconds=0.0,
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
        rows[part] = dict(expected_l4_hours_range=list(EXPECTED_L4_HOURS_RANGE[part]), counted_gpu_seconds=round(c, 2),
                          cumulative_wall_seconds=round(w, 2), gpu_name=(res or {}).get("gpu_name"),
                          status="pending" if res is None else res.get("status", "complete" if res.get("complete") else "in_progress"))
        counted += c
        wall += w
    return dict(parts=rows, counted_gpu_seconds_total=round(counted, 2), cumulative_wall_seconds_total=round(wall, 2))


def format_table(s: dict) -> str:
    lines = [sym_bundle.format_budget_table(s["budget"])]
    decision = s.get("decision") or {}
    if decision.get("per_k"):
        lines += ["", f"{'K':>3} {'0-0 mean':>10} {'0-0 95% CI':>24} {'weighted mean':>14} {'weighted 95% CI':>24} "
                      f"{'pass':>5} {'cost x':>7}"]
        for k, row in decision["per_k"].items():
            z, w = row.get("zero") or {}, row.get("weighted") or {}
            cost = (row.get("cost") or {})
            mult = cost.get("native_multiple") or cost.get("torch1_multiple")

            def fmt(d):
                return f"[{d['ci95'][0]:+.5f}, {d['ci95'][1]:+.5f}]" if d else "-"
            lines.append(f"{k:>3} {z.get('mean', float('nan')):>+10.5f} {fmt(z):>24} {w.get('mean', float('nan')):>+14.5f} "
                         f"{fmt(w):>24} {str(row['passed']):>5} {str(mult or '-'):>7}")
        lines.append(f"outcome: {decision.get('outcome')}")
    return "\n".join(lines)


def summary(root: Path) -> dict:
    parts = {part: read_json(root / part / "result.json") for part in PARTS}
    compare = parts.get("compare") or {}
    result = dict(
        experiment_manifest=read_json(root / "experiment_manifest.json"),
        parts=parts,
        budget=budget_accounting(root),
        decision=compare.get("decision"),
        ceiling_reproduction=compare.get("ceiling_reproduction"),
        product_costs=compare.get("product_costs") or (parts.get("timing") or {}).get("product_costs"),
        rule=PREREGISTERED_RULE,
    )
    write_json(root / "SUMMARY.json", result)
    return result


# ----------------------------------------------------------------------- smoke
@torch.no_grad()
def invariance_error(net, k: int, x: torch.Tensor) -> float:
    """max |SymK(g x) mapped back - SymK(x)| over g in K's groups (play views on play rows, show views on showing
    rows): zero up to float rounding when the view sets are groups."""
    sym = make_symk(net, k).to(x.device)
    base = sym(x)
    show = symmetry.is_showing(x)
    tables = sym_bundle.ViewTables(net.encoder, x.device)
    worst = 0.0
    for part, views in ((~show, VIEW_SETS[k]["play"]), (show, VIEW_SETS[k]["show"])):
        if not part.any():
            continue
        xs = x[part]
        for v in views:
            vv = torch.full((len(xs),), v, dtype=torch.long, device=x.device)
            got = tables.to_original(sym(tables.relabel(xs, vv)), vv)
            worst = max(worst, float((got - base[part]).abs().max()))
    return worst


def smoke(root: Path, small: Path, dev: torch.device, until, *, p4_best: Path | None = None,
          stop_flag: _StopFlag | None = None) -> dict:
    """Every part at toy size on this device, with forced pauses and resumes, against a toy stored ceiling."""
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
        # 1. View sets are groups; SymK is invariant under them; K = 24 is the stored ceiling's network.
        checks["subgroups"] = {str(k): is_subgroup(v["play"]) and is_subgroup(v["show"]) for k, v in VIEW_SETS.items()}
        assert all(checks["subgroups"].values()), checks
        torch.manual_seed(5)
        toy = arch.build(dict(sym_bundle.ARCH_TOY_ARMS["a0"])).to(dev).eval()
        g = torch.Generator().manual_seed(7)
        x = torch.randint(0, 2, (64, native.feature_dim(toy.encoder)), generator=g).float()
        x[:48, symmetry._F_SHOW_POS:symmetry._F_SHOW_POS + 4] = 0.0
        x = x.to(dev)
        checks["invariance_max_error"] = {str(k): invariance_error(toy, k, x) for k in VIEW_SETS}
        tol = 1e-4 if dev.type == "cuda" else 1e-5
        assert all(e < tol for e in checks["invariance_max_error"].values()), checks
        with torch.no_grad():
            ref = symmetry.Symmetric(toy, views=symmetry.EXACT, play_views=range(24)).to(dev).eval()(x)
            checks["k24_equals_ceiling_network"] = bool(torch.equal(make_symk(toy, 24).to(dev)(x), ref))
        assert checks["k24_equals_ceiling_network"], checks

        p4 = p4_best if (p4_best is not None and p4_best.is_file()) else small
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            sym_root = tmp / SYM_ROOT
            ref_bundle = sym_bundle.SymBundle(tmp, p4, "", dev, arch_root=None, toy=True, root=sym_root, arms={},
                                              weights={}, reference_arms={}, stop_flag=stop_flag)
            assert ref_bundle.ceiling(deadline)["complete"]
            b = SymAvgBundle(tmp, p4, dev, sym_root=sym_root, toy=True, root=tmp / ROOT, stop_flag=stop_flag)
            for part in ("curve", "weighted", "timing"):
                assert not getattr(b, part)(time.monotonic() - 1.0)["complete"], part
                done = getattr(b, part)(deadline)
                assert done["complete"] and getattr(b, part)(deadline) == done, part
            # A resume after a lost chunk recomputes only that chunk, with the same values.
            lost = tmp / ROOT / "weighted/k08/weighted_000004.json"
            before = read_json(lost)["values"]
            lost.unlink()
            (tmp / ROOT / "weighted/result.json").unlink()
            assert b.weighted(deadline)["complete"]
            checks["weighted_resume_exact"] = read_json(lost)["values"] == before
            assert checks["weighted_resume_exact"], checks
            cmp = b.compare(deadline)
            checks["ceiling_reproduction_exact"] = cmp["ceiling_reproduction"].get("exact")
            assert cmp["ceiling_reproduction"]["status"] == "checked" and checks["ceiling_reproduction_exact"], cmp
            assert set(cmp["decision"]["per_k"]) == {str(k) for k in CURVE_KS}
            s = summary(tmp / ROOT)
            assert s["decision"]["rule"] == PREREGISTERED_RULE
            checks["toy_outcome"] = cmp["decision"]["outcome"]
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
               view_sets={str(k): view_spec(k) for k in VIEW_SETS},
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
    if s.get("view_sets") != {str(k): view_spec(k) for k in VIEW_SETS}:
        raise RuntimeError("smoke used other view sets; rerun smoke")


# ----------------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=ALL_CLI_PARTS)
    parser.add_argument("--drive", required=True, type=Path, help="tuppi_training directory on Drive")
    parser.add_argument("--sym-root", type=Path, default=None, help="the sym bundle's run folder (read only)")
    parser.add_argument("--p4-best", type=Path, default=None, help="P4 best_actor.pt")
    parser.add_argument("--small", type=Path, default=bundle.SMALL, help="small toy actor for smoke")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--hours", type=float, default=None, help="wall-clock budget for this invocation")
    parser.add_argument("--allow-other-gpu", action="store_true", help="any CUDA GPU, not only L4/A100")
    parser.add_argument("--allow-runtime-change", action="store_true",
                        help="allow torch/CUDA/cuDNN version changes across sessions (never the GPU model)")
    args = parser.parse_args(argv)

    root = args.drive / ROOT
    if args.part == "summary":
        s = summary(root)
        print(format_table(s), flush=True)
        print(json.dumps(dict(decision=(s["decision"] or {}).get("outcome"),
                              ceiling_reproduction=s["ceiling_reproduction"]), indent=2), flush=True)
        return
    hours = WALL_HOURS[args.part] if args.hours is None else args.hours
    if not math.isfinite(hours) or hours <= 0:
        parser.error("--hours must be finite and positive")
    dev = device.pick(args.device)
    configure_runtime(dev, tf32=True)
    tn.use_cpus(args.threads)

    stop_flag = _StopFlag()
    prev = {}

    def _handle_stop(signum, frame):
        if stop_flag.requested:
            raise KeyboardInterrupt
        stop_flag.request(signum)
        print(f"signal {signum}: stopping after the current work unit and saving", flush=True)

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
        runner = SymAvgBundle(args.drive, p4_best, dev,
                              sym_root=args.sym_root if args.sym_root is not None else args.drive / SYM_ROOT,
                              stop_flag=stop_flag, allow_runtime_change=args.allow_runtime_change)
        try:
            result = getattr(runner, args.part)(until)
        finally:
            s = summary(root)
            print(format_table(s), flush=True)
        print(json.dumps({k: v for k, v in result.items() if k not in ("cpu",)}, indent=2), flush=True)
        if not result.get("complete"):
            raise SystemExit(2)
    finally:
        for sig, handler in prev.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
