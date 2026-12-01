"""Resumable Colab bundle runner for the architecture test (A0, A1, A2)."""

from __future__ import annotations

import argparse
import ctypes as C
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import MODELS, arch, arch_distill, bundle, checkpoint, device, lockstep, symmetry, tn, vrpo_gpu
from .bundle import read_json, sha256
from .equity_refit import write_json
from tuppi_ai import model as qmodel
from tuppi_ai import native
from tuppi_ai.best import EQUITY
from tuppi_ai.equity import Equity

ROOT = "runs/bundle_arch_20261201"
P4_BEST_REL = "runs/bundle_20261129/p4/best_actor.pt"
PARENT_REL = "runs/sym_preflight_v1/best_student.pt"
OFFER_REL = "offer/offer_model.pt"

ARM_NAMES = ("a0", "a1", "a2")
ARMS = {
    "a0": {"arch": "mlp", "width": 768, "blocks": 4, "encoder": 2},
    "a1": {"arch": "mlp", "width": 1536, "blocks": 6, "encoder": 2},
    "a2": {"arch": "cardformer", "width": 256, "blocks": 4, "heads": 8, "encoder": 2},
}
TOY_ARMS = {
    "a0": {"arch": "mlp", "width": 16, "blocks": 1, "encoder": 2},
    "a1": {"arch": "mlp", "width": 24, "blocks": 2, "encoder": 2},
    "a2": {"arch": "cardformer", "width": 16, "blocks": 1, "heads": 4, "encoder": 2},
}

PARTS = (
    "smoke",
    "distill_a0", "distill_a1", "distill_a2",
    "vrpo_a0", "vrpo_a1", "vrpo_a2",
    "screen", "decide", "compress",
)
ALL_CLI_PARTS = (*PARTS, "summary")

# Expected A100 hours per part (~11.0 h total without compress, ~11.8 h with compress).
EXPECTED_A100_HOURS = {
    "smoke": 0.10,
    "distill_a0": 0.55,
    "distill_a1": 0.85,
    "distill_a2": 0.85,
    "vrpo_a0": 2.50,
    "vrpo_a1": 2.50,
    "vrpo_a2": 2.50,
    "screen": 0.65,
    "decide": 0.01,
    "compress": 0.80,
}

# Default wall-clock allowances per Colab invocation (hours).
WALL_HOURS = {
    "smoke": 0.15,
    "distill_a0": 1.20,
    "distill_a1": 1.50,
    "distill_a2": 1.50,
    "vrpo_a0": 3.00,
    "vrpo_a1": 3.00,
    "vrpo_a2": 3.20,
    "screen": 1.20,
    "decide": 0.10,
    "compress": 1.50,
}

VRPO_COUNTED_HOURS = 2.5
PARITY_THRESHOLD = -0.0005

# Fresh, mutually disjoint seed banks (disjoint from bundle.py and p4x.py).
DISTILL_SEED = 2026120110
PARITY_SEED = 2026120120
VRPO_SEED = 2026120130
VRPO_MONITOR_SEED = 2026120140
SCREEN_SEEDS = dict(zero=2026121001, weighted=2026122001, matches=2026123001)
COMPRESS_DISTILL_SEED = 2026124001
COMPRESS_SCREEN_SEEDS = dict(zero=2026125001, weighted=2026126001, matches=2026127001)
MEASURE_SEED = 2026128001

# Copied verbatim from .agent/PROPOSAL.md.
PREREGISTERED_RULES = (
    "1. **The architecture lever is open** if (A1 − A0) or (A2 − A0) has a paired weighted lower 95% bound > 0, "
    "a paired 0-0 lower bound > −0.0005, and a positive match-win contrast.\n"
    "2. **Worth taking to the product** if that winner also beats P4 best under the same three conditions.\n"
    "3. **Compression back to product size:**\n"
    "   - distil the winner into a 768×4 MLP (the same recipe as Step 1, with the winner as teacher);\n"
    "   - the compressed network must still beat P4 under the same rule;\n"
    "   - only then does it enter the Mac's causal gates (Nelli 1.6 swap stages, match pairs, harm panel), "
    "exactly as P4 did.\n"
    "4. **If neither arm beats A0, the architecture lever is closed** for this budget. Future GPU time then goes "
    "to robustness or human-facing work instead (below)."
)

PARITY_GATE_RULE = (
    "Parity gate (pre-registered): each student, against P4, on a paired 0-0 screen of 32,768 deals, "
    "must reach a mean of at least −0.0005. An arm that fails is a distillation failure, not an architecture "
    "result, and stops there."
)


def _cpu_state_dict(module: torch.nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def check_parity_gate(mean: float, threshold: float = PARITY_THRESHOLD) -> dict:
    passed = bool(math.isfinite(mean) and mean >= threshold)
    return dict(
        passed=passed,
        mean=float(mean),
        threshold=float(threshold),
        status="passed" if passed else "distillation failure",
        rule=PARITY_GATE_RULE,
    )


def passes_decision_rule(contrasts: dict) -> bool:
    """Apply the three-part pre-registered comparison rule to paired contrasts."""
    return bool(
        contrasts["weighted"]["ci95"][0] > 0.0
        and contrasts["zero"]["ci95"][0] > -0.0005
        and contrasts["matches"]["mean"] > 0.0
    )


def compute_paired_contrast(values_a: dict[str, np.ndarray], values_b: dict[str, np.ndarray]) -> dict:
    """Paired normal 95% intervals for (values_a - values_b) across zero, weighted, and matches."""
    contrasts = {}
    for mode in ("zero", "weighted", "matches"):
        a, b = np.asarray(values_a[mode], dtype=np.float64), np.asarray(values_b[mode], dtype=np.float64)
        if len(a) != len(b) or len(a) < 2:
            raise ValueError(f"{mode}: paired arrays must have equal length >= 2 (got {len(a)} and {len(b)})")
        mean, half = lockstep.interval(a - b)
        contrasts[mode] = dict(mean=mean, ci95=[mean - half, mean + half], n=int(len(a)))
    return contrasts


def load_screen_values(screen_root: Path, manifest: dict) -> dict[str, dict[str, np.ndarray]]:
    """Load and verify provenance for all per-deal arrays recorded in `manifest`."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for arm, actor_hash in manifest["actors"].items():
        hashes = dict(actor_sha256=actor_hash, parent_sha256=manifest["parent_sha256"])
        arm_values: dict[str, np.ndarray] = {}
        for mode, size in manifest["sizes"].items():
            chunks = []
            for start in range(0, size, manifest["chunk"]):
                n = min(manifest["chunk"], size - start)
                path = screen_root / arm / f"{mode}_{start:06d}.json"
                data = read_json(path)
                if data is None:
                    raise FileNotFoundError(path)
                provenance = bundle.chunk_provenance(hashes, mode, start, n, manifest["seeds"][mode])
                bundle.check_chunk(path, data, provenance, mode)
                chunks.extend(data["values"])
            arm_values[mode] = np.asarray(chunks, dtype=np.float64)
        out[arm] = arm_values
    return out


def apply_decision_rules(
    values_by_arm: dict[str, dict[str, np.ndarray]],
    distill_status: dict[str, str] | None = None,
) -> dict:
    """Evaluate the pre-registered decision rules on per-deal paired values."""
    distill_status = dict(distill_status or {})
    if "p4" not in values_by_arm:
        raise ValueError("decision requires P4 screen values")

    contrasts_vs_a0: dict[str, dict] = {}
    contrasts_vs_p4: dict[str, dict] = {}
    beats_a0: dict[str, bool] = {}
    beats_p4: dict[str, bool] = {}

    for arm in ARM_NAMES:
        if arm in values_by_arm:
            contrasts_vs_p4[arm] = compute_paired_contrast(values_by_arm[arm], values_by_arm["p4"])
            beats_p4[arm] = passes_decision_rule(contrasts_vs_p4[arm])
        else:
            beats_p4[arm] = False

    a0_available = "a0" in values_by_arm
    if a0_available:
        for arm in ("a1", "a2"):
            if arm in values_by_arm:
                contrasts_vs_a0[arm] = compute_paired_contrast(values_by_arm[arm], values_by_arm["a0"])
                beats_a0[arm] = passes_decision_rule(contrasts_vs_a0[arm])
            else:
                beats_a0[arm] = False
    else:
        beats_a0 = {"a1": False, "a2": False}

    a2_minus_a1 = (
        compute_paired_contrast(values_by_arm["a2"], values_by_arm["a1"])
        if "a1" in values_by_arm and "a2" in values_by_arm
        else None
    )

    passing_vs_a0 = [arm for arm in ("a1", "a2") if beats_a0[arm]]
    lever_open = bool(passing_vs_a0)
    winner = None
    if passing_vs_a0:
        winner = max(
            passing_vs_a0,
            key=lambda arm: (
                contrasts_vs_a0[arm]["weighted"]["mean"],
                contrasts_vs_a0[arm]["zero"]["mean"],
                contrasts_vs_a0[arm]["matches"]["mean"],
            ),
        )
    winner_beats_p4 = bool(winner is not None and beats_p4[winner])
    worth_taking_to_product = bool(lever_open and winner_beats_p4)

    if not a0_available:
        outcome = "a0_distillation_failure"
    elif not lever_open:
        outcome = "lever_closed"
    elif not worth_taking_to_product:
        outcome = "lever_open_below_p4"
    else:
        outcome = "winner_ready_for_compression"

    return dict(
        complete=True,
        outcome=outcome,
        lever_open=lever_open,
        winner=winner,
        winner_beats_p4=winner_beats_p4,
        worth_taking_to_product=worth_taking_to_product,
        run_compress=worth_taking_to_product,
        a1_beats_a0=beats_a0["a1"],
        a2_beats_a0=beats_a0["a2"],
        beats_p4=beats_p4,
        a1_minus_a0=contrasts_vs_a0.get("a1"),
        a2_minus_a0=contrasts_vs_a0.get("a2"),
        a2_minus_a1=a2_minus_a1,
        contrasts_vs_p4=contrasts_vs_p4,
        distill_status=distill_status,
        rule_text=PREREGISTERED_RULES,
    )


def verify_a0_reproduces_qnet(qnet_path: Path, dev: torch.device | None = None) -> dict:
    """Exact bitwise check that A0 mlp with P4/QNet weights reproduces QNet logits."""
    dev = dev or torch.device("cpu")
    old = qmodel.load(qnet_path, dev)
    cfg = dict(arch="mlp", width=old.config["width"], blocks=old.config["blocks"], encoder=old.config["encoder"])
    new = arch.build(cfg).to(dev).eval()
    new.load_state_dict(old.state_dict())
    loaded = arch.load(qnet_path, dev)
    x = torch.randint(0, 2, (16, native.feature_dim(old.encoder)),
                      generator=torch.Generator().manual_seed(20261201)).to(dev)
    with torch.no_grad():
        y_old, y_new, y_loaded = old(x), new(x), loaded(x)
    assert type(new) is qmodel.QNet, f"expected QNet, got {type(new)}"
    assert new.config == old.config, f"config mismatch: {new.config} != {old.config}"
    assert torch.equal(y_new, y_old), "A0 mlp logits differ from QNet"
    assert torch.equal(y_loaded, y_old), "arch.load logits differ from QNet"
    return dict(
        path=str(qnet_path),
        sha256=sha256(qnet_path),
        config=old.config,
        max_abs_diff=float((y_new - y_old).abs().max()),
        exact_match=True,
    )


@torch.no_grad()
def measure_actor(actor_path: Path, dev: torch.device, *, games: int = 32, cpu_iters: int = 8) -> dict:
    """Non-gating measurements: 4- and 24-view consistency and CPU inference cost."""
    net = arch.load(actor_path, dev).eval()
    params = int(sum(p.numel() for p in net.parameters()))
    dim = native.feature_dim(net.encoder)
    table = Equity.load(EQUITY).table
    native.set_offer_model(None)
    env = native.Env(games, MEASURE_SEED, table, single_deal=True, encoder=net.encoder)
    env.set_sooli(play_heur=True)
    d = lockstep.rollouts(env, lockstep.TorchGreedy(net, dev, net.encoder),
                          games, 3, C.c_uint64(MEASURE_SEED), net.encoder)
    legal_np = lockstep.unpack_mask(d["mask"])
    choice = legal_np.sum(axis=1) > 1
    feat_np = d["feat"][choice]
    mask_np = d["mask"][choice]

    # Cap rows so measurement stays fast even for Cardformer under 24 views.
    max_rows = 1024 if games > 8 else 64
    feat_np, mask_np = feat_np[:max_rows], mask_np[:max_rows]

    sym4 = symmetry.Symmetric(net, views=symmetry.EXACT).to(dev).eval()
    sym24 = symmetry.Symmetric(net, views=symmetry.EXACT, play_views=range(24)).to(dev).eval()

    chunk = min(256, getattr(sym4, "forward_batch_size", None) or 256)
    from tuppi_ai.value import _unpack

    exact4_all = exact4_agree = exact4_rows = 0
    play24_all = play24_agree = play24_rows = 0
    for i in range(0, len(feat_np), chunk):
        f = torch.from_numpy(np.ascontiguousarray(feat_np[i:i + chunk])).to(dev)
        m = torch.from_numpy(np.ascontiguousarray(mask_np[i:i + chunk])).to(dev)
        x = _unpack(f, dim)
        legal = _unpack(m, native.NUM_ACTIONS).bool()

        v4 = sym4.view_logits(x, symmetry.EXACT).masked_fill(~legal[None], -1e9)
        g4 = torch.stack([lockstep.greedy(v4[k]) for k in range(len(symmetry.EXACT))])  # [4, rows]
        exact4_rows += g4.shape[1]
        exact4_all += int((g4 == g4[0:1]).all(dim=0).sum())
        exact4_agree += float((g4 == g4[0:1]).float().mean(dim=0).sum())

        play_mask = ~symmetry.is_showing(x)
        if play_mask.any():
            xp, lp = x[play_mask], legal[play_mask]
            v24 = sym24.view_logits(xp, tuple(range(24))).masked_fill(~lp[None], -1e9)
            g24 = torch.stack([lockstep.greedy(v24[k]) for k in range(24)])  # [24, play_rows]
            play24_rows += g24.shape[1]
            play24_all += int((g24 == g24[0:1]).all(dim=0).sum())
            play24_agree += float((g24 == g24[0:1]).float().mean(dim=0).sum())

    # CPU inference timing (single-decision and batch-64 latency).
    cpu_net = arch.load(actor_path, torch.device("cpu")).eval()
    x1 = torch.randint(0, 2, (1, dim), generator=torch.Generator().manual_seed(1))
    x64 = torch.randint(0, 2, (64, dim), generator=torch.Generator().manual_seed(2))
    cpu_net(x1)
    cpu_net(x64)
    t0 = time.perf_counter()
    for _ in range(cpu_iters):
        cpu_net(x1)
    ms_batch1 = 1000.0 * (time.perf_counter() - t0) / cpu_iters
    t0 = time.perf_counter()
    for _ in range(cpu_iters):
        cpu_net(x64)
    ms_batch64 = 1000.0 * (time.perf_counter() - t0) / cpu_iters

    return dict(
        actor_sha256=sha256(actor_path),
        config=net.config,
        parameters=params,
        view4_rows=exact4_rows,
        view4_all_agree=exact4_all / exact4_rows if exact4_rows else None,
        view4_mean_agree_with_id=exact4_agree / exact4_rows if exact4_rows else None,
        view24_play_rows=play24_rows,
        view24_all_agree=play24_all / play24_rows if play24_rows else None,
        view24_mean_agree_with_id=play24_agree / play24_rows if play24_rows else None,
        cpu_ms_batch1=round(ms_batch1, 4),
        cpu_ms_batch64=round(ms_batch64, 4),
        cpu_ms_per_row_batch64=round(ms_batch64 / 64.0, 4),
    )


def _read_eval_rows(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    rows = []
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "eval" in row:
            rows.append(row)
    return rows


def _nearest_eval_row(rows: list[dict], target_iter: int) -> dict | None:
    if not rows:
        return None
    le = [r for r in rows if r["iteration"] <= target_iter]
    pool = le or rows
    return min(pool, key=lambda r: (abs(r["iteration"] - target_iter), -r["iteration"]))


def build_equal_iteration_report(root: Path) -> dict:
    """Summarize each arm's performance at equal iteration count relative to A0."""
    a0_fit = read_json(root / "vrpo_a0/fit.json")
    a0_iters = a0_fit["iterations"] if a0_fit else None
    a0_evals = _read_eval_rows(root / "vrpo_a0/log.jsonl")
    report: dict = dict(a0_iterations=a0_iters, arms={})
    for arm in ARM_NAMES:
        res = read_json(root / f"vrpo_{arm}/result.json")
        fit = read_json(root / f"vrpo_{arm}/fit.json")
        if not res:
            report["arms"][arm] = None
            continue
        if res.get("skipped"):
            report["arms"][arm] = dict(status=res.get("status", "skipped"), skipped=True)
            continue
        if not fit:
            report["arms"][arm] = dict(complete=False, iterations=res.get("iterations"))
            continue
        arm_iters = fit["iterations"]
        arm_evals = _read_eval_rows(root / f"vrpo_{arm}/log.jsonl")
        common_target = min(arm_iters, a0_iters) if a0_iters is not None else arm_iters
        arm_at_common = _nearest_eval_row(arm_evals, common_target)
        a0_at_common = _nearest_eval_row(a0_evals, common_target) if a0_evals else None
        eq_path = root / f"vrpo_{arm}/equal_iter_actor.pt"
        report["arms"][arm] = dict(
            iterations=arm_iters,
            actor_iterations=fit.get("actor_iterations"),
            counted_gpu_seconds=fit.get("counted_gpu_seconds"),
            best=fit.get("best"),
            reached_a0_iterations=bool(a0_iters is not None and arm_iters >= a0_iters),
            equal_iter_actor=str(eq_path) if eq_path.exists() else None,
            common_iteration_target=common_target,
            arm_monitor_at_common=(
                dict(iteration=arm_at_common["iteration"], eval=arm_at_common["eval"])
                if arm_at_common else None
            ),
            a0_monitor_at_common=(
                dict(iteration=a0_at_common["iteration"], eval=a0_at_common["eval"])
                if a0_at_common else None
            ),
        )
    return report


class ArchBundle:
    """Resumable runner for the architecture test bundle."""

    def __init__(
        self,
        drive: Path,
        p4_best: str | Path,
        parent: str | Path,
        offer_model: str,
        dev: torch.device,
        *,
        toy: bool = False,
        vrpo_hours: float = VRPO_COUNTED_HOURS,
        parity_threshold: float | None = None,
        root: Path | None = None,
    ):
        self.drive = Path(drive)
        self.root = Path(root) if root is not None else (self.drive / ROOT)
        self.p4_best = Path(p4_best)
        self.parent = Path(parent)
        self.offer_model = offer_model or ""
        self.dev = torch.device(dev)
        self.toy = toy
        self.arms = TOY_ARMS if toy else ARMS
        self.vrpo_budget_hours = float(vrpo_hours)
        self.vrpo_budget_seconds = float(vrpo_hours) * 3600.0
        self.parity_threshold = (
            float(parity_threshold)
            if parity_threshold is not None
            else (-1.0 if toy else PARITY_THRESHOLD)
        )
        self.toy_vrpo_iters = 3
        self.screen_helper = bundle.Bundle(self.drive, str(self.parent), None, self.offer_model, self.dev, toy=toy)
        self.parity_base = 8 if toy else 32768
        self.parity_chunk = 4 if toy else 4096
        self.table = Equity.load(EQUITY).table

    # ------------------------------------------------------------ parity gate
    def _parity_gate(self, student_path: Path, out: Path, until: float) -> dict:
        """Paired 0-0 screen of `student_path` directly against `p4_best` with provenance."""
        native.set_offer_model(None)
        hashes = dict(actor_sha256=sha256(student_path), parent_sha256=sha256(self.p4_best))
        manifest = dict(
            mode="zero",
            size=self.parity_base,
            chunk=self.parity_chunk,
            seed=PARITY_SEED,
            threshold=self.parity_threshold,
            **hashes,
        )
        manifest_path = out / "seed_manifest.json"
        previous = read_json(manifest_path)
        if previous is not None and previous != manifest:
            raise ValueError(f"{manifest_path}: parity gate inputs differ from saved manifest")
        if previous is None:
            write_json(manifest_path, manifest)

        student = arch.load(student_path, self.dev)
        teacher = arch.load(self.p4_best, self.dev)
        if hashes != dict(actor_sha256=sha256(student_path), parent_sha256=sha256(self.p4_best)):
            raise ValueError("parity gate actor or P4 best changed while loading")
        if student.encoder != teacher.encoder:
            raise ValueError("parity gate network encoders differ")
        ca = lockstep.TorchGreedy(student, self.dev, student.encoder)
        cb = lockstep.TorchGreedy(teacher, self.dev, teacher.encoder)
        out.mkdir(parents=True, exist_ok=True)
        env = native.Env(8 * min(self.parity_base, self.parity_chunk), 1,
                         self.table, single_deal=True, encoder=student.encoder)
        env.set_sooli(play_heur=True)

        values = []
        counted_s = 0.0
        for start in range(0, self.parity_base, self.parity_chunk):
            n = min(self.parity_chunk, self.parity_base - start)
            path = out / f"zero_{start:06d}.json"
            data = read_json(path)
            provenance = bundle.chunk_provenance(hashes, "zero", start, n, PARITY_SEED)
            if data is not None and "provenance" in data:
                bundle.check_chunk(path, data, provenance, "zero")
                counted_s += float(data.get("counted_gpu_seconds", 0.0))
            else:
                if time.monotonic() >= until:
                    return dict(complete=False, completed_deals=len(values), size=self.parity_base,
                                counted_gpu_seconds=counted_s)
                t0 = time.perf_counter()
                v = lockstep.duplicate_eval(env, ca, cb, n, 3, C.c_uint64(provenance["seed"]),
                                            student.encoder, score=(0, 0))
                device.synchronize(self.dev)
                dt = time.perf_counter() - t0
                counted_s += dt
                data = dict(values=v.tolist(), provenance=provenance, counted_gpu_seconds=dt)
                write_json(path, data)
                print(f"parity_gate {student_path.parent.name} zero {start + n:,}/{self.parity_base:,}", flush=True)
            values.extend(data["values"])

        mean, half = lockstep.interval(np.asarray(values, dtype=np.float64))
        gate = check_parity_gate(mean, self.parity_threshold)
        return dict(
            complete=True,
            **gate,
            ci95=[mean - half, mean + half],
            half_width=half,
            n=self.parity_base,
            counted_gpu_seconds=counted_s,
        )

    # ------------------------------------------------------------ distillation
    def _distill_config(self, teacher_path: Path, student_cfg: dict, seed: int) -> arch_distill.Config:
        amp = "bf16" if (not self.toy and self.dev.type == "cuda") else "off"
        if self.toy:
            return arch_distill.Config(
                teacher=str(teacher_path),
                student=dict(student_cfg),
                decisions=200,
                steps=4,
                games_per_chunk=4,
                heldout_games=2,
                batch=16,
                lr=1e-4,
                seed=seed,
                ruleset=3,
                sooli_play_heuristic=True,
                offer_model=self.offer_model,
                tf32=True,
                amp=amp,
                save_steps=2,
            )
        return arch_distill.Config(
            teacher=str(teacher_path),
            student=dict(student_cfg),
            decisions=50_000_000,
            games_per_chunk=4096,
            heldout_games=512,
            batch=2048,
            lr=1e-4,
            seed=seed,
            ruleset=3,
            sooli_play_heuristic=True,
            offer_model=self.offer_model,
            tf32=True,
            amp=amp,
            save_steps=256,
        )

    def distill(
        self,
        arm: str,
        until: float,
        *,
        max_steps: float = math.inf,
        parity_until: float | None = None,
    ) -> dict:
        if arm not in ARM_NAMES:
            raise ValueError(f"unknown arm {arm!r}")
        out = self.root / f"distill_{arm}"
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "result.json"
        existing = read_json(result_path)
        if existing and existing.get("complete"):
            return existing

        cfg = self._distill_config(self.p4_best, self.arms[arm], DISTILL_SEED)
        distill_dir = out / "fit"
        t_wall = time.perf_counter()
        try:
            fit_report = arch_distill.fit(cfg, distill_dir, self.dev, until=until, max_steps=max_steps)
        finally:
            native.set_offer_model(None)

        if not fit_report["complete"]:
            res = dict(
                complete=False,
                arm=arm,
                student_config=arch.model_config(self.arms[arm]),
                distill=fit_report,
                parity_gate=dict(complete=False),
                parity_passed=None,
                status="in_progress",
                counted_gpu_seconds=float(fit_report["counted_gpu_seconds"]),
                wall_seconds=time.perf_counter() - t_wall,
            )
            write_json(result_path, res)
            return res

        student_src = distill_dir / "student.pt"
        student_dst = out / "student.pt"
        if not student_dst.exists() or sha256(student_dst) != sha256(student_src):
            _copy_atomic(student_src, student_dst)

        gate = self._parity_gate(student_dst, out / "parity_gate", until if parity_until is None else parity_until)
        counted = float(fit_report["counted_gpu_seconds"]) + float(gate.get("counted_gpu_seconds", 0.0))
        if not gate["complete"]:
            res = dict(
                complete=False,
                arm=arm,
                student_config=arch.model_config(self.arms[arm]),
                distill=fit_report,
                parity_gate=gate,
                parity_passed=None,
                status="in_progress",
                counted_gpu_seconds=counted,
                wall_seconds=time.perf_counter() - t_wall,
            )
            write_json(result_path, res)
            return res

        measurements = measure_actor(student_dst, self.dev, games=4 if self.toy else 32, cpu_iters=2 if self.toy else 8)
        res = dict(
            complete=True,
            arm=arm,
            student_config=arch.model_config(self.arms[arm]),
            student_sha256=sha256(student_dst),
            teacher_sha256=sha256(self.p4_best),
            distill=fit_report,
            parity_gate=gate,
            parity_passed=gate["passed"],
            status=gate["status"],
            measurements=measurements,
            counted_gpu_seconds=counted,
            wall_seconds=time.perf_counter() - t_wall,
        )
        write_json(result_path, res)
        return res

    # ------------------------------------------------------------------ VRPO
    def _vrpo_config(self, arm: str, student_path: Path) -> vrpo_gpu.Config:
        cfg = vrpo_gpu.Config(
            init=str(student_path),
            actor_config=dict(self.arms[arm]),
            panel=str(self.parent),
            offer_model=self.offer_model,
            seed=VRPO_SEED,
            eval_seed=VRPO_MONITOR_SEED,
            eval_every=1 if self.toy else 10,
            eval_base=8 if self.toy else 2048,
            eval_sooli_play="heuristic",
            sooli_play="solver",
            scores=f"visits:{bundle.VISITS}",
            lr_actor=1e-5,
            lr_final=1e-6,
            lr_schedule="cosine",
            lr_decay_hours=self.vrpo_budget_hours,
            lr_clock="counted_gpu_seconds",
            actor_ramp=0,
            max_kl=0.01,
            ema_decay=0.995,
            games_per_iter=8 if self.toy else 65536,
            minibatch=64 if self.toy else 65536,
            warmup_min=1 if self.toy else 40,
            warmup_max=1 if self.toy else 120,
            save_minutes=math.inf,
            milestone_every=0,
        )
        if self.toy:
            cfg.critic_width, cfg.critic_blocks, cfg.critic_epochs, cfg.actor_epochs = 16, 1, 1, 1
        return cfg

    def _eval_actor_path(self, out: Path, iteration: int) -> Path:
        return out / "evaluations" / f"actor_{iteration:06d}.pt"

    def _open_vrpo(self, arm: str, student_path: Path, out: Path) -> vrpo_gpu.Learner:
        inputs_path = out / "inputs.json"
        hashes = dict(
            arm=arm,
            actor_config=arch.model_config(self.arms[arm]),
            student_sha256=sha256(student_path),
            parent_sha256=sha256(self.parent),
            offer_sha256=sha256(self.offer_model) if self.offer_model else None,
            vrpo_budget_seconds=self.vrpo_budget_seconds,
        )
        saved_inputs = read_json(inputs_path)
        if saved_inputs is not None and saved_inputs != hashes:
            raise ValueError(f"vrpo_{arm}: inputs differ from saved run")
        if saved_inputs is None:
            write_json(inputs_path, hashes)
        cfg = self._vrpo_config(arm, student_path)
        learner = vrpo_gpu.Learner(cfg, out, self.dev)
        # Drop any orphaned evaluation actors written after the last committed checkpoint.
        eval_dir = out / "evaluations"
        if eval_dir.is_dir():
            for path in eval_dir.glob("actor_*.pt"):
                if int(path.stem.removeprefix("actor_")) > learner.iteration:
                    path.unlink()
        return learner

    def vrpo(
        self,
        arm: str,
        until: float,
        *,
        max_iters: int | None = None,
        iteration_limit: int | None = None,
    ) -> dict:
        if arm not in ARM_NAMES:
            raise ValueError(f"unknown arm {arm!r}")
        out = self.root / f"vrpo_{arm}"
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "result.json"
        existing = read_json(result_path)
        if existing and existing.get("complete"):
            return existing

        distill_res = read_json(self.root / f"distill_{arm}/result.json")
        if not distill_res or not distill_res.get("complete"):
            raise RuntimeError(f"finish distill_{arm} before running vrpo_{arm}")
        if not distill_res.get("parity_passed"):
            res = dict(
                complete=True,
                arm=arm,
                skipped=True,
                status="distillation failure",
                reason="parity gate failed; arm stopped before VRPO",
                counted_gpu_seconds=0.0,
                wall_seconds=0.0,
            )
            write_json(result_path, res)
            return res

        student_path = self.root / f"distill_{arm}/student.pt"
        fit_path = out / "fit.json"
        fit = read_json(fit_path)
        a0_fit = read_json(self.root / "vrpo_a0/fit.json")
        a0_iterations = a0_fit["iterations"] if (a0_fit and arm != "a0") else None

        hard_iter_limit = iteration_limit if iteration_limit is not None else (self.toy_vrpo_iters if self.toy else math.inf)
        t_wall = time.perf_counter()

        if fit is None:
            learner = self._open_vrpo(arm, student_path, out)
            iters_this_call = 0
            try:
                while (
                    learner.counted_gpu_seconds < self.vrpo_budget_seconds
                    and learner.iteration < hard_iter_limit
                    and not learner.stopped
                    and time.monotonic() < until
                    and (max_iters is None or iters_this_call < max_iters)
                ):
                    row = learner.iterate()
                    if not math.isfinite(row["critic_loss"]) or (row["kl"] is not None and not math.isfinite(row["kl"])):
                        raise RuntimeError(f"nonfinite VRPO loss in vrpo_{arm}")
                    if "eval" in row:
                        checkpoint.atomic_save(
                            dict(
                                config=learner.actor.config,
                                state=_cpu_state_dict(learner.actor),
                                iteration=learner.iteration,
                                eval=row["eval"],
                                counted_gpu_seconds=learner.counted_gpu_seconds,
                            ),
                            self._eval_actor_path(out, learner.iteration),
                        )
                    if a0_iterations is not None and learner.iteration == a0_iterations:
                        checkpoint.atomic_save(
                            dict(
                                config=learner.actor.config,
                                state=_cpu_state_dict(learner.actor),
                                iteration=learner.iteration,
                                counted_gpu_seconds=learner.counted_gpu_seconds,
                            ),
                            out / "equal_iter_actor.pt",
                        )
                    learner.save()
                    iters_this_call += 1
                    print(
                        f"[{arm}] {vrpo_gpu.brief(row)} | counted_gpu={learner.counted_gpu_seconds:.1f}s/"
                        f"{self.vrpo_budget_seconds:.0f}s",
                        flush=True,
                    )
            finally:
                native.set_offer_model(None)

            budget_done = (
                learner.counted_gpu_seconds >= self.vrpo_budget_seconds
                or learner.iteration >= hard_iter_limit
                or bool(learner.stopped)
            )
            if not budget_done:
                res = dict(
                    complete=False,
                    arm=arm,
                    skipped=False,
                    status="in_progress",
                    iterations=learner.iteration,
                    actor_iterations=learner.actor_iters,
                    counted_gpu_seconds=float(learner.counted_gpu_seconds),
                    budget_seconds=self.vrpo_budget_seconds,
                    wall_seconds=time.perf_counter() - t_wall,
                )
                write_json(result_path, res)
                return res

            if learner.warm:
                raise RuntimeError(f"vrpo_{arm} reached its budget before finishing critic warm-up")
            if learner.best["iteration"] is None:
                raise RuntimeError(f"vrpo_{arm} finished without a monitor evaluation")

            learner.save_ema()
            final_payload = dict(
                config=learner.actor.config,
                state=_cpu_state_dict(learner.actor),
                iteration=learner.iteration,
                counted_gpu_seconds=learner.counted_gpu_seconds,
            )
            checkpoint.atomic_save(final_payload, out / "final_actor.pt")
            if arm == "a0":
                checkpoint.atomic_save(final_payload, out / "equal_iter_actor.pt")

            if learner.stopped:
                stop_reason = learner.stopped
            elif learner.counted_gpu_seconds >= self.vrpo_budget_seconds:
                stop_reason = "counted_gpu_seconds budget"
            else:
                stop_reason = "toy iteration limit" if self.toy else "iteration limit"

            fit = dict(
                arm=arm,
                actor_config=learner.actor.config,
                iterations=learner.iteration,
                actor_iterations=learner.actor_iters,
                seconds=float(learner.seconds),
                counted_gpu_seconds=float(learner.counted_gpu_seconds),
                budget_seconds=self.vrpo_budget_seconds,
                best=dict(learner.best),
                a0_iterations=a0_iterations if arm != "a0" else learner.iteration,
                reached_a0_iterations=bool(
                    arm == "a0" or (a0_iterations is not None and learner.iteration >= a0_iterations)
                ),
                stop=stop_reason,
            )
            write_json(fit_path, fit)
            del learner

        # Rebuild best_actor.pt atomically from the committed monitor evaluation checkpoint.
        selected = self._eval_actor_path(out, fit["best"]["iteration"])
        best_actor = out / "best_actor.pt"
        if not best_actor.exists() or sha256(best_actor) != sha256(selected):
            _copy_atomic(selected, best_actor)

        res = dict(
            complete=True,
            arm=arm,
            skipped=False,
            status="complete",
            fit=fit,
            best_actor_sha256=sha256(best_actor),
            counted_gpu_seconds=float(fit["counted_gpu_seconds"]),
            wall_seconds=time.perf_counter() - t_wall,
        )
        write_json(result_path, res)
        return res

    # ---------------------------------------------------------------- screen
    def screen(self, until: float) -> dict:
        out = self.root / "screen"
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "result.json"
        existing = read_json(result_path)
        if existing and existing.get("complete"):
            return existing

        actors: dict[str, Path] = {"p4": self.p4_best}
        skipped_arms: dict[str, str] = {}
        for arm in ARM_NAMES:
            vrpo_res = read_json(self.root / f"vrpo_{arm}/result.json")
            if not vrpo_res or not vrpo_res.get("complete"):
                raise RuntimeError(f"finish vrpo_{arm} before running screen")
            if vrpo_res.get("skipped"):
                skipped_arms[arm] = vrpo_res.get("status", "distillation failure")
                continue
            actor = self.root / f"vrpo_{arm}/best_actor.pt"
            selected = self._eval_actor_path(self.root / f"vrpo_{arm}", vrpo_res["fit"]["best"]["iteration"])
            if sha256(actor) != sha256(selected):
                raise ValueError(f"vrpo_{arm} best_actor.pt differs from its selected monitor checkpoint")
            actors[arm] = actor

        manifest = dict(
            seeds=SCREEN_SEEDS,
            sizes=dict(zero=self.screen_helper.base, weighted=self.screen_helper.base, matches=self.screen_helper.pairs),
            chunk=self.screen_helper.chunk,
            parent_sha256=sha256(self.parent),
            actors={name: sha256(path) for name, path in actors.items()},
        )
        manifest_path = out / "seed_manifest.json"
        previous = read_json(manifest_path)
        if previous is not None and previous != manifest:
            raise ValueError("screen inputs differ from saved seed_manifest.json")
        if previous is None:
            write_json(manifest_path, manifest)

        t0 = time.perf_counter()
        screens = {}
        for name, actor_path in actors.items():
            screens[name] = self.screen_helper._screen(actor_path, out / name, until, seeds=SCREEN_SEEDS)
        device.synchronize(self.dev)
        elapsed = time.perf_counter() - t0
        prior_counted = float((existing or {}).get("counted_gpu_seconds", 0.0))
        counted = prior_counted + elapsed

        complete = all(s["complete"] for s in screens.values())
        measurements = None
        if complete:
            meas_path = out / "measurements.json"
            cached = read_json(meas_path) or {}
            measurements = {}
            for name, actor_path in actors.items():
                digest = manifest["actors"][name]
                if cached.get(name, {}).get("actor_sha256") == digest:
                    measurements[name] = cached[name]
                else:
                    measurements[name] = measure_actor(
                        actor_path, self.dev, games=4 if self.toy else 32, cpu_iters=2 if self.toy else 8
                    )
            write_json(meas_path, measurements)

        res = dict(
            complete=complete,
            status="complete" if complete else "in_progress",
            arms=list(actors.keys()),
            skipped_arms=skipped_arms,
            screens=screens,
            measurements=measurements,
            counted_gpu_seconds=counted,
            wall_seconds=elapsed,
        )
        write_json(result_path, res)
        return res

    # ---------------------------------------------------------------- decide
    def decide(self) -> dict:
        screen_dir = self.root / "screen"
        screen_res = read_json(screen_dir / "result.json")
        if not screen_res or not screen_res.get("complete"):
            raise RuntimeError("finish screen before running decide")
        manifest = read_json(screen_dir / "seed_manifest.json")
        if manifest is None:
            raise FileNotFoundError(screen_dir / "seed_manifest.json")

        values_by_arm = load_screen_values(screen_dir, manifest)
        distill_status = {}
        for arm in ARM_NAMES:
            d = read_json(self.root / f"distill_{arm}/result.json")
            distill_status[arm] = d.get("status", "unknown") if d else "missing"

        decision = apply_decision_rules(values_by_arm, distill_status=distill_status)
        decision["equal_iteration"] = build_equal_iteration_report(self.root)
        decision["counted_gpu_seconds"] = 0.0
        out = self.root / "decide"
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "result.json", decision)
        return decision

    # -------------------------------------------------------------- compress
    def compress(
        self,
        until: float,
        *,
        force_winner: str | None = None,
        max_steps: float = math.inf,
        screen_until: float | None = None,
    ) -> dict:
        out = self.root / "compress"
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "result.json"
        existing = read_json(result_path)
        if existing and existing.get("complete") and force_winner is None:
            return existing

        if force_winner is not None:
            winner = force_winner
            teacher_path = self.root / f"vrpo_{winner}/best_actor.pt"
        else:
            decision = read_json(self.root / "decide/result.json")
            if not decision or not decision.get("complete"):
                raise RuntimeError("finish decide before running compress")
            if not decision.get("run_compress"):
                res = dict(
                    complete=True,
                    skipped=True,
                    status="skipped",
                    reason="no winner passed both pre-registered rules",
                    qualifies_for_mac_gates=False,
                    rule_text=PREREGISTERED_RULES,
                    counted_gpu_seconds=0.0,
                    wall_seconds=0.0,
                )
                write_json(result_path, res)
                return res
            winner = decision["winner"]
            teacher_path = self.root / f"vrpo_{winner}/best_actor.pt"

        t_wall = time.perf_counter()
        cfg = self._distill_config(teacher_path, self.arms["a0"], COMPRESS_DISTILL_SEED)
        distill_dir = out / "distill"
        try:
            fit_report = arch_distill.fit(cfg, distill_dir, self.dev, until=until, max_steps=max_steps)
        finally:
            native.set_offer_model(None)

        if not fit_report["complete"]:
            res = dict(
                complete=False,
                skipped=False,
                status="in_progress",
                winner=winner,
                distill=fit_report,
                qualifies_for_mac_gates=None,
                rule_text=PREREGISTERED_RULES,
                counted_gpu_seconds=float(fit_report["counted_gpu_seconds"]),
                wall_seconds=time.perf_counter() - t_wall,
            )
            write_json(result_path, res)
            return res

        student_src = distill_dir / "student.pt"
        compressed_actor = out / "compressed_actor.pt"
        if not compressed_actor.exists() or sha256(compressed_actor) != sha256(student_src):
            _copy_atomic(student_src, compressed_actor)

        screen_dir = out / "screen"
        actors = dict(compressed=compressed_actor, p4=self.p4_best)
        manifest = dict(
            winner=winner,
            winner_sha256=sha256(teacher_path),
            seeds=COMPRESS_SCREEN_SEEDS,
            sizes=dict(zero=self.screen_helper.base, weighted=self.screen_helper.base, matches=self.screen_helper.pairs),
            chunk=self.screen_helper.chunk,
            parent_sha256=sha256(self.parent),
            actors={name: sha256(path) for name, path in actors.items()},
        )
        manifest_path = out / "seed_manifest.json"
        previous = read_json(manifest_path)
        if previous is not None and previous != manifest:
            raise ValueError("compress screen inputs differ from saved seed_manifest.json")
        if previous is None:
            write_json(manifest_path, manifest)

        t_scr = time.perf_counter()
        eff_screen_until = until if screen_until is None else screen_until
        screens = {
            name: self.screen_helper._screen(path, screen_dir / name, eff_screen_until, seeds=COMPRESS_SCREEN_SEEDS)
            for name, path in actors.items()
        }
        device.synchronize(self.dev)
        scr_elapsed = time.perf_counter() - t_scr
        prior_scr = float((existing or {}).get("screen_counted_gpu_seconds", 0.0))
        scr_counted = prior_scr + scr_elapsed
        total_counted = float(fit_report["counted_gpu_seconds"]) + scr_counted

        complete = all(s["complete"] for s in screens.values())
        if not complete:
            res = dict(
                complete=False,
                skipped=False,
                status="in_progress",
                winner=winner,
                distill=fit_report,
                screens=screens,
                qualifies_for_mac_gates=None,
                rule_text=PREREGISTERED_RULES,
                screen_counted_gpu_seconds=scr_counted,
                counted_gpu_seconds=total_counted,
                wall_seconds=time.perf_counter() - t_wall,
            )
            write_json(result_path, res)
            return res

        values = load_screen_values(screen_dir, manifest)
        contrast = compute_paired_contrast(values["compressed"], values["p4"])
        qualifies = passes_decision_rule(contrast)
        measurements = measure_actor(
            compressed_actor, self.dev, games=4 if self.toy else 32, cpu_iters=2 if self.toy else 8
        )

        res = dict(
            complete=True,
            skipped=False,
            status="complete",
            winner=winner,
            winner_sha256=manifest["winner_sha256"],
            compressed_actor_sha256=manifest["actors"]["compressed"],
            distill=fit_report,
            screens=screens,
            compressed_minus_p4=contrast,
            qualifies_for_mac_gates=qualifies,
            measurements=measurements,
            rule_text=PREREGISTERED_RULES,
            screen_counted_gpu_seconds=scr_counted,
            counted_gpu_seconds=total_counted,
            wall_seconds=time.perf_counter() - t_wall,
        )
        write_json(result_path, res)
        return res


# ----------------------------------------------------------- budget & summary
def budget_accounting(root: Path) -> dict:
    """Expected vs counted GPU time per part and totals."""
    rows = {}
    expected_total = 0.0
    counted_total_s = 0.0
    for part in PARTS:
        res = read_json(root / part / "result.json")
        expected_h = EXPECTED_A100_HOURS[part]
        counted_s = float(res.get("counted_gpu_seconds", 0.0)) if res else 0.0
        if res is None:
            status = "pending"
        elif res.get("skipped"):
            status = res.get("status", "skipped")
        elif res.get("complete"):
            status = res.get("status", "complete")
        else:
            status = "in_progress"
        rows[part] = dict(
            expected_a100_hours=expected_h,
            counted_gpu_seconds=round(counted_s, 2),
            counted_gpu_hours=round(counted_s / 3600.0, 4),
            status=status,
        )
        if part != "compress" or (res and not res.get("skipped")):
            expected_total += expected_h
        counted_total_s += counted_s
    return dict(
        parts=rows,
        expected_a100_hours_no_compress=round(sum(v for k, v in EXPECTED_A100_HOURS.items() if k != "compress"), 2),
        expected_a100_hours_with_compress=round(sum(EXPECTED_A100_HOURS.values()), 2),
        expected_a100_hours_active=round(expected_total, 2),
        counted_gpu_seconds_total=round(counted_total_s, 2),
        counted_gpu_hours_total=round(counted_total_s / 3600.0, 4),
    )


def format_budget_table(budget: dict) -> str:
    lines = [
        f"{'part':<12} {'expected_h':>10} {'counted_s':>11} {'counted_h':>10}  status",
        "-" * 64,
    ]
    for part, row in budget["parts"].items():
        lines.append(
            f"{part:<12} {row['expected_a100_hours']:>10.2f} {row['counted_gpu_seconds']:>11.1f} "
            f"{row['counted_gpu_hours']:>10.4f}  {row['status']}"
        )
    lines.append("-" * 64)
    lines.append(
        f"{'TOTAL':<12} {budget['expected_a100_hours_active']:>10.2f} "
        f"{budget['counted_gpu_seconds_total']:>11.1f} {budget['counted_gpu_hours_total']:>10.4f}  "
        f"(full w/ compress: {budget['expected_a100_hours_with_compress']:.2f} h)"
    )
    return "\n".join(lines)


def summary(root: Path) -> dict:
    """Rebuild SUMMARY.json from the current per-part results."""
    parts = {part: read_json(root / part / "result.json") for part in PARTS}
    budget = budget_accounting(root)
    result = dict(
        parts=parts,
        budget=budget,
        equal_iteration=build_equal_iteration_report(root),
        decision=parts.get("decide"),
        compression=parts.get("compress"),
        parity_gate_rule=PARITY_GATE_RULE,
        rule_text=PREREGISTERED_RULES,
    )
    write_json(root / "SUMMARY.json", result)
    return result


# ---------------------------------------------------------------------- smoke
def smoke(root: Path, small: Path, dev: torch.device, until: float, *, p4_best: Path | None = None) -> dict:
    """Exercise every bundle part at toy size with forced resume and A0==QNet verification."""
    t0 = time.perf_counter()

    # 1. Exact check that A0 mlp with P4 (or shipped 768x4 QNet) weights reproduces QNet logits.
    qnet_ref = p4_best if (p4_best is not None and p4_best.is_file()) else (MODELS / "vrpo4_final.pt")
    a0_check = verify_a0_reproduces_qnet(qnet_ref, dev)

    # 2. Verify parity-gate boundary logic directly.
    assert check_parity_gate(-0.0005)["passed"] is True
    fail_gate = check_parity_gate(-0.000501)
    assert fail_gate["passed"] is False and fail_gate["status"] == "distillation failure"

    # 3. Run every part at toy size in an isolated temp workspace with forced resume of each.
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        toy_root = tmp / ROOT
        runner = ArchBundle(
            tmp, small, small, "", dev, toy=True, vrpo_hours=10.0, root=toy_root
        )

        # Distill all three arms with forced pause at step 2 + resume to step 4 + parity gate resume.
        for arm in ARM_NAMES:
            partial = runner.distill(arm, until, max_steps=2)
            assert not partial["complete"] and partial["distill"]["steps"] == 2
            # Finish distillation to step 4, then force pause before parity gate finishes.
            paused_gate = runner.distill(arm, until, parity_until=time.monotonic() - 1.0)
            assert not paused_gate["complete"] and paused_gate["distill"]["complete"]
            done = runner.distill(arm, until)
            assert done["complete"] and done["parity_passed"]
            assert runner.distill(arm, until) == done

        # VRPO all three arms with forced pause after iteration 2 + resume to iteration 3.
        for arm in ARM_NAMES:
            partial = runner.vrpo(arm, until, max_iters=2)
            assert not partial["complete"] and partial["iterations"] == 2
            done = runner.vrpo(arm, until)
            assert done["complete"] and done["fit"]["iterations"] == 3
            assert done["fit"]["counted_gpu_seconds"] > 0
            assert (toy_root / f"vrpo_{arm}/best_actor.pt").is_file()
            assert (toy_root / f"vrpo_{arm}/equal_iter_actor.pt").is_file()
            assert runner.vrpo(arm, until) == done

        # Screen with forced pause before finishing all actors/chunks + resume.
        paused_screen = runner.screen(time.monotonic() - 1.0)
        assert not paused_screen["complete"]
        done_screen = runner.screen(until)
        assert done_screen["complete"]
        assert set(done_screen["arms"]) == {"p4", "a0", "a1", "a2"}
        assert runner.screen(until) == done_screen

        # Decide on the toy screen.
        decision = runner.decide()
        assert decision["complete"] and decision["rule_text"] == PREREGISTERED_RULES
        assert decision["a1_minus_a0"] is not None and decision["a2_minus_a0"] is not None

        # Exercise conditional skip path of compress if no toy winner, and ALWAYS exercise forced compress + resume.
        if not decision["run_compress"]:
            skipped = runner.compress(until)
            assert skipped["complete"] and skipped["skipped"]
            (toy_root / "compress/result.json").unlink()
        partial_comp = runner.compress(until, force_winner="a2", max_steps=2)
        assert not partial_comp["complete"] and partial_comp["distill"]["steps"] == 2
        paused_comp_screen = runner.compress(until, force_winner="a2", screen_until=time.monotonic() - 1.0)
        assert not paused_comp_screen["complete"] and paused_comp_screen["distill"]["complete"]
        done_comp = runner.compress(until, force_winner="a2")
        assert done_comp["complete"] and not done_comp["skipped"]
        assert (toy_root / "compress/compressed_actor.pt").is_file()
        assert "compressed_minus_p4" in done_comp

        # Rebuild SUMMARY.json inside the toy root and verify structure.
        toy_sum = summary(toy_root)
        assert toy_sum["decision"]["rule_text"] == PREREGISTERED_RULES
        assert toy_sum["budget"]["counted_gpu_seconds_total"] > 0

    elapsed = time.perf_counter() - t0
    result = dict(
        complete=True,
        status="complete",
        a0_qnet_check=a0_check,
        arms=list(ARM_NAMES),
        resumed_all_parts=True,
        parity_gate_checked=True,
        compress_checked=True,
        counted_gpu_seconds=round(elapsed, 2),
        wall_seconds=round(elapsed, 2),
    )
    write_json(root / "smoke/result.json", result)
    return result


# ----------------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=ALL_CLI_PARTS)
    parser.add_argument("--drive", required=True, type=Path, help="tuppi_training directory on Drive")
    parser.add_argument("--p4-best", type=Path, default=None, help="P4 best_actor.pt teacher/baseline")
    parser.add_argument("--parent", type=Path, default=None, help="screen/monitor parent (default vrpo4sym_v1)")
    parser.add_argument("--offer-model", default=None, help="fast sooli offer model for training")
    parser.add_argument("--small", type=Path, default=bundle.SMALL, help="small toy actor for smoke")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--hours", type=float, default=None, help="wall-clock budget for this invocation")
    parser.add_argument("--vrpo-hours", type=float, default=VRPO_COUNTED_HOURS,
                        help="counted GPU hours per VRPO arm (default 2.5)")
    args = parser.parse_args(argv)

    root = args.drive / ROOT
    if args.part == "summary":
        result = summary(root)
        print(format_budget_table(result["budget"]), flush=True)
        print(json.dumps(result, indent=2), flush=True)
        return

    hours = WALL_HOURS[args.part] if args.hours is None else args.hours
    if not math.isfinite(hours) or hours <= 0:
        parser.error("--hours must be finite and positive")
    if not math.isfinite(args.vrpo_hours) or args.vrpo_hours <= 0:
        parser.error("--vrpo-hours must be finite and positive")

    until = time.monotonic() + 3600.0 * hours
    dev = device.pick(args.device)
    device.setup(dev)
    tn.use_cpus(args.threads)

    p4_best = args.p4_best if args.p4_best is not None else (args.drive / P4_BEST_REL)
    if args.part == "smoke":
        result = smoke(root, args.small, dev, until, p4_best=p4_best if p4_best.is_file() else None)
        s = summary(root)
        print(format_budget_table(s["budget"]), flush=True)
        print(json.dumps(result, indent=2), flush=True)
        return

    smoke_res = read_json(root / "smoke/result.json")
    if not smoke_res or not smoke_res.get("complete"):
        raise RuntimeError("smoke must pass before running any full part")

    parent = args.parent if args.parent is not None else (args.drive / PARENT_REL)
    offer_model = args.offer_model
    if offer_model is None:
        candidate = args.drive / OFFER_REL
        offer_model = str(candidate) if candidate.is_file() else ""

    runner = ArchBundle(args.drive, p4_best, parent, offer_model, dev, vrpo_hours=args.vrpo_hours)
    try:
        if args.part.startswith("distill_"):
            result = runner.distill(args.part.removeprefix("distill_"), until)
        elif args.part.startswith("vrpo_"):
            result = runner.vrpo(args.part.removeprefix("vrpo_"), until)
        elif args.part == "screen":
            result = runner.screen(until)
        elif args.part == "decide":
            result = runner.decide()
        elif args.part == "compress":
            result = runner.compress(until)
        else:
            raise ValueError(f"unhandled part {args.part!r}")
    finally:
        s = summary(root)
        print(format_budget_table(s["budget"]), flush=True)

    print(json.dumps(result, indent=2), flush=True)
    if not result.get("complete"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
