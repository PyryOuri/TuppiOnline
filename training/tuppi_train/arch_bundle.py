"""Resumable Colab bundle runner for the architecture test (A0, A1, A2)."""

from __future__ import annotations

import argparse
import ctypes as C
from dataclasses import asdict
import hashlib
import json
import math
import shutil
import signal
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import MODELS, REPO, arch, arch_distill, bundle, checkpoint, device, lockstep, matches, symmetry, tn, vrpo_gpu
from .bundle import read_json, sha256
from .equity_refit import write_json
from tuppi_ai import model as qmodel
from tuppi_ai import native
from tuppi_ai.best import EQUITY
from tuppi_ai.equity import Equity

ROOT = "runs/bundle_arch_20261201"
P4_BEST_REL = "runs/bundle_20261129/p4/best_actor.pt"
P4_STATE_REL = "runs/bundle_20261129/p4"
P4_STATE_ITERATION = 302
TOY_P4_STATE_ITERATION = 1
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

# Expected A100 wall-hour ranges per part (uncalibrated for A2 / A2-teacher compression).
EXPECTED_A100_HOURS_RANGE = {
    "smoke": (0.10, 0.15),
    "distill_a0": (0.50, 0.80),
    "distill_a1": (0.80, 1.50),
    "distill_a2": (1.00, 2.50),
    "vrpo_a0": (2.70, 3.10),
    "vrpo_a1": (2.70, 3.10),
    "vrpo_a2": (2.80, 3.30),
    "screen": (0.70, 2.00),
    "decide": (0.01, 0.10),
    "compress": (0.80, 5.00),
}

# Midpoint planning estimate per part (hours).
EXPECTED_A100_HOURS = {
    part: round(0.5 * (lo + hi), 2) for part, (lo, hi) in EXPECTED_A100_HOURS_RANGE.items()
}

# Generous per-invocation wall-clock allowances (hours) so Drive/monitor overhead never cuts a part short.
WALL_HOURS = {
    "smoke": 0.25,
    "distill_a0": 2.00,
    "distill_a1": 2.50,
    "distill_a2": 3.50,
    "vrpo_a0": 3.50,
    "vrpo_a1": 3.50,
    "vrpo_a2": 4.00,
    "screen": 2.50,
    "decide": 0.25,
    "compress": 4.00,
}

TIMING_SCOPES = {
    "smoke": "end-to-end wall time (toy smoke)",
    "distill_a0": "distill rollouts+steps + parity eval chunks (excludes Drive I/O & cache rereads)",
    "distill_a1": "distill rollouts+steps + parity eval chunks (excludes Drive I/O & cache rereads)",
    "distill_a2": "distill rollouts+steps + parity eval chunks (excludes Drive I/O & cache rereads)",
    "vrpo_a0": "rollout+update only (excludes monitor evals & Drive I/O)",
    "vrpo_a1": "rollout+update only (excludes monitor evals & Drive I/O)",
    "vrpo_a2": "rollout+update only (excludes monitor evals & Drive I/O)",
    "screen": "eval chunks + measurements compute (excludes cache rereads & Drive I/O)",
    "decide": "equal-iter checkpoint eval compute if needed",
    "compress": "distill rollouts+steps + screen chunks + measurements (excludes cache rereads)",
}

VRPO_COUNTED_HOURS = 2.5
SAVE_MINUTES = 10.0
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

# Coordinator pre-registration additions (copied verbatim from .agent/BRIEF_RUNNER_FIX.md).
PREREGISTERED_ADDITIONS = (
    "- **Finding 8:** if A0 passes parity but A1 and A2 both fail it, or if A0 itself fails parity, the outcome is\n"
    '  `"inconclusive: distillation failure"`, not `lever_closed`. `lever_closed` requires at least one challenger to have\n'
    "  completed its VRPO budget and to have failed Rule 1.\n"
    "- **Finding 9:** if both A1 and A2 pass Rule 1, the winner is the arm that passes Rule 2. If both pass Rule 2, the winner\n"
    "  is the one with the higher paired weighted mean against P4. If neither passes Rule 2, there is no compression.\n"
    "- **Finding 3 (selection):**\n"
    "  - keep P4's best-monitor rule;\n"
    "  - always run one monitor evaluation at the end of the counted budget, so the terminal actor is a candidate;\n"
    "  - record the selected checkpoint's sha256, and carry it into the screen, the decision and the compression\n"
    "    (fixes findings 4 and 10 too).\n"
    "- **Finding 1:** an arm whose loop ends before its counted budget for any reason other than the guard is incomplete, and\n"
    "  must not be screened. An arm stopped by the three-evaluation guard is screened with its best checkpoint, and the\n"
    '  result records "stopped by guard at X counted s".\n'
    "- **Finding 2:** the equal-iteration report uses exactly the same iteration number for every arm: the largest monitored\n"
    "  iteration that all completed arms reached. If an arm has no monitor row at that number, evaluate its saved checkpoint\n"
    "  at that iteration. If none exists, report it as missing rather than substituting.\n"
    "- **Finding 13:**\n"
    "  - the full runs require an A100 (stop with a clear message otherwise, unless `ALLOW_OTHER_GPU=True` is set in the\n"
    "    settings cell);\n"
    "  - record the GPU name in every part result;\n"
    "  - every arm's VRPO must run on the same GPU model (check it, and refuse to compare otherwise).\n"
    "- **Findings 14-15:** make Drive checkpoint writes time-based (every 10 minutes, plus at pause and budget end), and update\n"
    "  the docs' GPU estimate with an explicit range and the A2 uncertainty. Keep the notebook's wall allowances generous\n"
    "  enough that a part is never cut short by overhead (pause and resume are fine)."
)

# Coordinator pre-registration additions of 2 December 2026 (before any GPU run).
PREREGISTERED_ADDITIONS_20261202 = (
    "- **Finding H (exact ties):** if both A1 and A2 pass Rules 1 and 2 and have the exact same paired weighted mean\n"
    "  against P4, break ties by higher paired 0–0 mean against P4, then higher paired match-win mean against P4,\n"
    "  then A1.\n"
    "- **Finding I (shared P4 iteration-302 critic initialization):** every arm's VRPO initializes its critic (and\n"
    "  critic optimizer state) from P4's own training state at iteration 302 (`runs/bundle_20261129/p4`, verified at\n"
    "  iteration 302 with EMA present, not warm, not stopped) via `Config.critic_init`, with critic-only warm-up\n"
    "  disabled (`warmup_min = warmup_max = 0`, `actor_ramp = 0`).\n"
    "- **Finding A (guard-only closure):** `lever_closed` requires at least one challenger that completed its counted\n"
    "  VRPO budget and failed Rule 1. If Rule 1 has no passer and every screened challenger was guard-stopped (or did\n"
    "  not complete its counted budget), the outcome is `\"inconclusive: no challenger completed its budget\"`." "\n"
    "- **Mac test build instead of compression:** this bundle does not run Rule 3 (`RUN_COMPRESS = False` in the\n"
    "  notebook; the `compress` part stays in the code). If Rules 1 and 2 select a winner, its selected VRPO checkpoint\n"
    "  (the decision's `winner_sha256`) goes straight to the Mac as a test build and enters the Nelli 1.6 causal gates\n"
    "  (swap stages, match pairs, harm panel) through a Mac inference path for that architecture. Use in the product\n"
    "  would need compression or native C/WASM kernels, decided separately later."
)


class _StopFlag:
    """Cooperative pause flag set by SIGTERM/SIGINT handlers."""

    def __init__(self) -> None:
        self.requested = False
        self.signum: int | None = None

    def request(self, signum: int | None = None) -> None:
        self.requested = True
        self.signum = signum

    def __bool__(self) -> bool:
        return self.requested


class _Deadline:
    """Float-comparable monotonic deadline that also trips when `_StopFlag` is set."""

    def __init__(self, until: float, stop_flag: _StopFlag | None = None) -> None:
        self.until = float(until)
        self.stop_flag = stop_flag

    def _stopped(self) -> bool:
        return bool(self.stop_flag)

    def expired(self) -> bool:
        return self._stopped() or time.monotonic() >= self.until

    def __gt__(self, other: float) -> bool:
        return (not self._stopped()) and other < self.until

    def __ge__(self, other: float) -> bool:
        return (not self._stopped()) and other <= self.until

    def __lt__(self, other: float) -> bool:
        return self._stopped() or other > self.until

    def __le__(self, other: float) -> bool:
        return self._stopped() or other >= self.until


def _wrap_deadline(until: float | _Deadline, stop_flag: _StopFlag | None = None) -> _Deadline:
    if isinstance(until, _Deadline):
        if stop_flag is None or until.stop_flag is stop_flag:
            return until
        return _Deadline(until.until, stop_flag)
    return _Deadline(until, stop_flag)


def _git_revision() -> str:
    """Return the current git commit SHA for REPO, or 'unknown' outside a git checkout."""
    try:
        r = subprocess.run(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _gpu_name(dev: torch.device) -> str:
    dev = torch.device(dev)
    if dev.type == "cuda":
        return torch.cuda.get_device_properties(dev).name
    return str(dev)


def _cuda_bf16_supported(dev: torch.device) -> bool:
    dev = torch.device(dev)
    if dev.type != "cuda":
        return False
    with torch.cuda.device(dev):
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))


RUNTIME_VERSION_KEYS = frozenset(("torch_version", "cuda_version", "cudnn_version"))


def configure_runtime(dev: torch.device, *, tf32: bool = True) -> dict:
    """Explicitly set evaluation arithmetic and cuDNN flags at the start of every part (Finding G)."""
    dev = torch.device(dev)
    device.setup(dev, tf32=tf32)
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.allow_tf32 = bool(tf32)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(False)
    return runtime_fingerprint(dev)


def runtime_fingerprint(dev: torch.device) -> dict:
    """Capture runtime software, GPU, TF32/matmul precision, and deterministic flags (Finding G)."""
    dev = torch.device(dev)
    cudnn_ver = torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None
    cuda_matmul_tf32 = (
        bool(torch.backends.cuda.matmul.allow_tf32)
        if (hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"))
        else None
    )
    cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32) if hasattr(torch.backends, "cudnn") else None
    cudnn_benchmark = bool(torch.backends.cudnn.benchmark) if hasattr(torch.backends, "cudnn") else None
    cudnn_deterministic = bool(torch.backends.cudnn.deterministic) if hasattr(torch.backends, "cudnn") else None
    matmul_precision = (
        torch.get_float32_matmul_precision()
        if hasattr(torch, "get_float32_matmul_precision")
        else None
    )
    fp = dict(
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        cudnn_version=cudnn_ver,
        gpu_name=_gpu_name(dev),
        device_type=dev.type,
        cuda_matmul_allow_tf32=cuda_matmul_tf32,
        cudnn_allow_tf32=cudnn_tf32,
        float32_matmul_precision=matmul_precision,
        cudnn_benchmark=cudnn_benchmark,
        cudnn_deterministic=cudnn_deterministic,
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
    )
    if dev.type == "cuda":
        fp["bf16_supported"] = _cuda_bf16_supported(dev)
    return fp


def _runtime_signature(dev: torch.device) -> dict:
    return runtime_fingerprint(dev)


def _fp_key(fp: dict) -> str:
    return json.dumps(fp, sort_keys=True)


def _unique_fingerprints(*items) -> list[dict]:
    """Return deduplicated list of runtime fingerprint dicts preserving first-seen order."""
    seen: set[str] = set()
    out: list[dict] = []
    for item in items:
        if isinstance(item, dict) and item:
            candidates = [item]
        elif isinstance(item, (list, tuple)):
            candidates = [x for x in item if isinstance(x, dict) and x]
        else:
            candidates = []
        for fp in candidates:
            k = _fp_key(fp)
            if k not in seen:
                seen.add(k)
                out.append(dict(fp))
    return out


def check_runtime_fingerprint_compatible(
    expected_fp: dict | None,
    actual_fp: dict | None,
    *,
    allow_runtime_change: bool = False,
    context: str = "runtime",
) -> None:
    """Validate two runtime fingerprints under strict mode or ALLOW_RUNTIME_CHANGE override.

    When `allow_runtime_change=True`, only torch/CUDA/cuDNN version string differences are permitted;
    GPU model, device type, TF32, matmul precision, cuDNN, deterministic, and BF16 flags must always match.
    """
    if not isinstance(expected_fp, dict) or not expected_fp:
        raise ValueError(f"{context}: missing recorded runtime_fingerprint")
    if not isinstance(actual_fp, dict) or not actual_fp:
        raise ValueError(f"{context}: missing current runtime_fingerprint")
    if expected_fp == actual_fp:
        return
    diff_keys = [k for k in sorted(set(expected_fp) | set(actual_fp)) if expected_fp.get(k) != actual_fp.get(k)]
    hard_diffs = [k for k in diff_keys if k not in RUNTIME_VERSION_KEYS]
    version_diffs = [k for k in diff_keys if k in RUNTIME_VERSION_KEYS]
    if hard_diffs:
        detail = ", ".join(f"{k}: {expected_fp.get(k)!r} -> {actual_fp.get(k)!r}" for k in hard_diffs)
        raise ValueError(
            f"{context}: incompatible runtime fingerprint on hardware/arithmetic flags ({detail}); "
            "ALLOW_RUNTIME_CHANGE (--allow-runtime-change) only permits torch/CUDA/cuDNN version changes, "
            "never a different GPU model or TF32/precision/deterministic flags"
        )
    if version_diffs and not allow_runtime_change:
        detail = ", ".join(f"{k}: {expected_fp.get(k)!r} -> {actual_fp.get(k)!r}" for k in version_diffs)
        raise ValueError(
            f"{context}: runtime fingerprint differs on software version ({detail}); "
            "set ALLOW_RUNTIME_CHANGE = True in notebook Settings (or pass --allow-runtime-change) "
            "to allow torch/CUDA/cuDNN image updates across arms/sessions/resumes"
        )


def _validate_manifest_with_runtime(
    previous: dict,
    current: dict,
    *,
    allow_runtime_change: bool = False,
    context: str = "seed_manifest.json",
) -> None:
    """Compare two manifests strictly on all keys except runtime_fingerprint (checked via policy)."""
    non_rt_diffs = [
        k
        for k in sorted(set(previous) | set(current))
        if k != "runtime_fingerprint" and previous.get(k) != current.get(k)
    ]
    if non_rt_diffs:
        raise ValueError(f"{context}: inputs differ from saved manifest ({', '.join(non_rt_diffs)})")
    check_runtime_fingerprint_compatible(
        previous.get("runtime_fingerprint"),
        current.get("runtime_fingerprint"),
        allow_runtime_change=allow_runtime_change,
        context=context,
    )


def _check_screen_chunk(
    path: Path,
    data: dict,
    provenance: dict,
    mode: str,
    *,
    allow_runtime_change: bool = False,
) -> dict:
    """Verify a screen/parity chunk's provenance, sample count, and runtime fingerprint."""
    saved_prov = data.get("provenance")
    if not isinstance(saved_prov, dict):
        raise ValueError(f"{path}: screen chunk is missing provenance")
    non_rt_saved = {k: v for k, v in saved_prov.items() if k != "runtime_fingerprint"}
    non_rt_expected = {k: v for k, v in provenance.items() if k != "runtime_fingerprint"}
    if non_rt_saved != non_rt_expected:
        raise ValueError(f"{path}: screen chunk provenance differs; move the conflicting cache aside to rescreen")
    chunk_fp = data.get("runtime_fingerprint") or saved_prov.get("runtime_fingerprint")
    if not isinstance(chunk_fp, dict) or not chunk_fp:
        raise ValueError(f"{path}: screen chunk is missing runtime_fingerprint; refusing to pair")
    if (
        isinstance(data.get("runtime_fingerprint"), dict)
        and isinstance(saved_prov.get("runtime_fingerprint"), dict)
        and data["runtime_fingerprint"] != saved_prov["runtime_fingerprint"]
    ):
        raise ValueError(f"{path}: screen chunk runtime_fingerprint disagrees with its provenance")
    if "runtime_fingerprint" in provenance:
        check_runtime_fingerprint_compatible(
            provenance["runtime_fingerprint"],
            chunk_fp,
            allow_runtime_change=allow_runtime_change,
            context=str(path),
        )
    n = provenance["n"]
    if len(data["values"]) != n or (mode == "matches" and len(data["lengths"]) != 2 * n):
        raise ValueError(f"{path}: screen chunk has an unexpected sample count")
    return chunk_fp


GATING_RUNTIME_PARTS = (
    "distill_a0",
    "distill_a1",
    "distill_a2",
    "vrpo_a0",
    "vrpo_a1",
    "vrpo_a2",
    "screen",
)


def collect_runtime_fingerprints(
    root: Path,
    *,
    extra_entries: list[tuple[str, dict]] | None = None,
    include_supplemental: bool = True,
) -> dict:
    """Collect every distinct runtime fingerprint observed across bundle parts with the parts that used it.

    When `include_supplemental=False`, scans only gating inputs (`distill_*`, `vrpo_*`, `screen`)
    and `extra_entries`, skipping supplemental caches (`equal_iter_eval_*.json`) and non-gating parts.
    """
    by_key: dict[str, dict] = {}
    parts_by_key: dict[str, list[str]] = {}

    def _add(part: str, fp: dict | None) -> None:
        if not isinstance(fp, dict) or not fp:
            return
        if "fingerprint" in fp and "parts" in fp and "gpu_name" not in fp:
            return
        k = _fp_key(fp)
        if k not in by_key:
            by_key[k] = dict(fp)
            parts_by_key[k] = []
        if part not in parts_by_key[k]:
            parts_by_key[k].append(part)

    def _add_many(part: str, *items) -> None:
        for fp in _unique_fingerprints(*items):
            _add(part, fp)

    def _safe_json(p: Path):
        try:
            return read_json(p)
        except Exception:
            return None

    parts_to_scan = PARTS if include_supplemental else GATING_RUNTIME_PARTS
    for part in parts_to_scan:
        res = _safe_json(root / part / "result.json")
        if isinstance(res, dict):
            _add_many(
                part,
                res.get("runtime_fingerprint"),
                res.get("runtime"),
                None if part == "decide" else res.get("runtime_fingerprints"),
                res.get("export_runtime_fingerprint"),
            )
            pg = res.get("parity_gate")
            if isinstance(pg, dict):
                _add_many(part, pg.get("runtime_fingerprint"), pg.get("runtime_fingerprints"))
        if part.startswith("distill_"):
            ledger = _safe_json(root / part / "fit/chunk_fingerprints.json")
            if isinstance(ledger, dict):
                for entry in ledger.values():
                    if isinstance(entry, dict):
                        _add(part, entry.get("runtime_fingerprint"))
            pg_dir = root / part / "parity_gate"
            pg_manifest = _safe_json(pg_dir / "seed_manifest.json")
            if isinstance(pg_manifest, dict):
                _add(part, pg_manifest.get("runtime_fingerprint"))
            if pg_dir.is_dir():
                for chunk_file in sorted(pg_dir.glob("zero_*.json")):
                    cdata = _safe_json(chunk_file)
                    if isinstance(cdata, dict):
                        _add(part, cdata.get("runtime_fingerprint"))
        elif part.startswith("vrpo_"):
            for fname in ("inputs.json", "fit.json"):
                obj = _safe_json(root / part / fname)
                if isinstance(obj, dict):
                    _add_many(part, obj.get("runtime_fingerprint"), obj.get("runtime_fingerprints"))
        elif part == "screen":
            s_dir = root / "screen"
            s_manifest = _safe_json(s_dir / "seed_manifest.json")
            if isinstance(s_manifest, dict):
                _add(part, s_manifest.get("runtime_fingerprint"))
            if s_dir.is_dir():
                for arm_dir in sorted(p for p in s_dir.iterdir() if p.is_dir()):
                    for chunk_file in sorted(arm_dir.glob("*.json")):
                        cdata = _safe_json(chunk_file)
                        if isinstance(cdata, dict):
                            _add(part, cdata.get("runtime_fingerprint"))
        elif part == "decide":
            for arm in ARM_NAMES:
                ev_dir = root / f"vrpo_{arm}/evaluations"
                if ev_dir.is_dir():
                    for cache_file in sorted(ev_dir.glob("equal_iter_eval_*.json")):
                        cdata = _safe_json(cache_file)
                        if isinstance(cdata, dict):
                            _add(part, cdata.get("runtime_fingerprint"))
        elif part == "compress":
            c_dir = root / "compress"
            ledger = _safe_json(c_dir / "distill/chunk_fingerprints.json")
            if isinstance(ledger, dict):
                for entry in ledger.values():
                    if isinstance(entry, dict):
                        _add(part, entry.get("runtime_fingerprint"))
            c_manifest = _safe_json(c_dir / "seed_manifest.json")
            if isinstance(c_manifest, dict):
                _add(part, c_manifest.get("runtime_fingerprint"))
            cs_dir = c_dir / "screen"
            if cs_dir.is_dir():
                for arm_dir in sorted(p for p in cs_dir.iterdir() if p.is_dir()):
                    for chunk_file in sorted(arm_dir.glob("*.json")):
                        cdata = _safe_json(chunk_file)
                        if isinstance(cdata, dict):
                            _add(part, cdata.get("runtime_fingerprint"))

    for part, fp in extra_entries or []:
        _add(part, fp)

    fingerprints = [
        dict(fingerprint=by_key[k], parts=parts_by_key[k])
        for k in by_key
    ]
    changed = len(fingerprints) > 1
    warning = format_runtime_warning(fingerprints) if changed else None
    return dict(
        distinct_count=len(fingerprints),
        runtime_changed=changed,
        runtime_warning=warning,
        fingerprints=fingerprints,
    )


def format_runtime_warning(fingerprints: list[dict]) -> str | None:
    """Format a single-line warning when more than one distinct runtime fingerprint was used."""
    if len(fingerprints) <= 1:
        return None
    segments = []
    for entry in fingerprints:
        fp = entry["fingerprint"]
        parts = ",".join(entry["parts"])
        segments.append(
            f"torch={fp.get('torch_version')} cuda={fp.get('cuda_version')} "
            f"cudnn={fp.get('cudnn_version')} gpu={fp.get('gpu_name')} [{parts}]"
        )
    return (
        f"WARNING: {len(fingerprints)} distinct runtime fingerprints were used across this run "
        f"(ALLOW_RUNTIME_CHANGE): " + "; ".join(segments)
    )


def check_gpu_policy(
    dev: torch.device,
    *,
    allow_other_gpu: bool = False,
    require_bf16: bool = True,
) -> str:
    """Enforce the A100 + native BF16 policy for full runs. Returns the GPU name."""
    dev = torch.device(dev)
    gpu_name = _gpu_name(dev)
    if not allow_other_gpu:
        if dev.type != "cuda" or "A100" not in gpu_name.upper():
            raise RuntimeError(
                f"Full runs require an A100 GPU (found {gpu_name!r} on device {str(dev)!r}). "
                "Select an A100 runtime, or set ALLOW_OTHER_GPU=True in Settings / pass --allow-other-gpu to override."
            )
    if dev.type == "cuda" and require_bf16 and not _cuda_bf16_supported(dev):
        raise RuntimeError(
            f"GPU {gpu_name!r} does not support native BF16 required for full distillation "
            "(e.g. T4 is unsupported; select an A100 or other native-BF16 GPU)."
        )
    return gpu_name


def _cpu_state_dict(module: torch.nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in module.state_dict().items()}


def _copy_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def _accumulate_wall(existing: dict | None, elapsed: float) -> dict:
    prev_cum = float(
        (existing or {}).get("cumulative_wall_seconds", (existing or {}).get("wall_seconds", 0.0)) or 0.0
    )
    prev_inv = int((existing or {}).get("invocations", 0) or 0)
    return dict(
        wall_seconds=round(elapsed, 2),
        cumulative_wall_seconds=round(prev_cum + elapsed, 2),
        invocations=prev_inv + 1,
    )


def _vrpo_recipe(cfg: vrpo_gpu.Config) -> dict:
    """Canonical VRPO hyperparameters excluding literal filesystem paths and save cadence."""
    d = asdict(cfg)
    for runtime_key in ("init", "panel", "offer_model", "critic_init", "scores", "save_minutes"):
        d.pop(runtime_key, None)
    if d.get("actor_config") is not None:
        d["actor_config"] = arch.model_config(d["actor_config"])
    return d


def resolve_p4_state(p4_state: Path, *, expected_iteration: int) -> tuple[Path, dict]:
    """Resolve and validate P4's rotating training state for Config.critic_init (Finding I).

    Accepts a run directory (containing `ckpt/`), a `ckpt/` directory, or a direct state file.
    Requires `iteration == expected_iteration`, explicit `warm == False` and falsy non-null `stopped`,
    non-null EMA, and non-null critic weights, config, and optimizer state (`opt_c`).
    """
    p4_state = Path(p4_state)
    resolved_path: Path | None = None
    state: dict | None = None
    digest: str | None = None
    if p4_state.is_dir():
        ckpt_dir = p4_state / "ckpt" if (p4_state / "ckpt").is_dir() else p4_state
        best_key = None
        for name in checkpoint.SLOTS:
            candidate = ckpt_dir / name
            if not candidate.is_file():
                continue
            try:
                cand_digest = sha256(candidate)
                loaded = torch.load(candidate, map_location="cpu", weights_only=False)
            except Exception as error:
                print(f"checkpoint {candidate} unreadable ({type(error).__name__}); skipped", flush=True)
                continue
            if (
                not isinstance(loaded, dict)
                or loaded.get("format") != checkpoint.FORMAT
                or "iteration" not in loaded
                or "saved_at" not in loaded
            ):
                continue
            key = (loaded["iteration"], loaded["saved_at"])
            if best_key is None or key > best_key:
                best_key = key
                state = loaded
                resolved_path = candidate
                digest = cand_digest
        if state is None or resolved_path is None or digest is None:
            raise FileNotFoundError(f"no readable P4 training state checkpoint in {p4_state}")
        if digest != sha256(resolved_path):
            raise ValueError(f"{resolved_path}: P4 training state changed while loading")
    elif p4_state.is_file():
        resolved_path = p4_state
        digest = sha256(p4_state)
        state = torch.load(p4_state, map_location="cpu", weights_only=False)
        if digest != sha256(p4_state):
            raise ValueError(f"{resolved_path}: P4 training state changed while loading")
    else:
        raise FileNotFoundError(p4_state)

    if state.get("iteration") != expected_iteration:
        raise ValueError(
            f"{resolved_path}: expected P4 training state at iteration {expected_iteration}, "
            f"got {state.get('iteration')!r}"
        )
    if "warm" not in state or "stopped" not in state:
        raise ValueError(
            f"{resolved_path}: P4 training state is missing required 'warm' or 'stopped' fields"
        )
    if (
        state["warm"] is not False
        or state["stopped"] is None
        or bool(state["stopped"])
        or state.get("ema") is None
    ):
        raise ValueError(
            f"{resolved_path}: P4 source must have finished warm-up, retained EMA and cleared the guard"
        )
    if (
        state.get("critic") is None
        or state.get("critic_config") is None
        or state.get("opt_c") is None
    ):
        raise ValueError(f"{resolved_path}: P4 training state is missing critic weights/config/optimizer")
    return resolved_path, dict(
        path=str(resolved_path),
        sha256=digest,
        iteration=int(state["iteration"]),
        critic_config=state["critic_config"],
        saved_at=state.get("saved_at"),
    )


def _build_toy_p4_state(target_dir: Path, actor_path: Path, parent_path: Path, dev: torch.device) -> Path:
    """Create a deterministic 1-iteration toy P4 training state if not already present."""
    ckpt_dir = target_dir / "ckpt"
    if checkpoint.Rotating(ckpt_dir).load() is not None:
        return target_dir
    cfg = vrpo_gpu.Config(
        init=str(actor_path),
        panel=str(parent_path),
        games_per_iter=8,
        minibatch=64,
        critic_width=16,
        critic_blocks=1,
        critic_epochs=1,
        actor_epochs=1,
        warmup_min=0,
        warmup_max=0,
        actor_ramp=0,
        eval_every=1,
        eval_base=8,
        eval_sooli_play="heuristic",
        lr_actor=1e-5,
        lr_schedule="cosine",
        ema_decay=0.995,
        seed=VRPO_SEED,
        eval_seed=VRPO_MONITOR_SEED,
        save_minutes=math.inf,
        milestone_every=0,
    )
    try:
        learner = vrpo_gpu.Learner(cfg, target_dir, dev)
        learner.iterate()
        learner.save()
    finally:
        native.set_offer_model(None)
    return target_dir


class _BundledDistiller(arch_distill.Distiller):
    """Subclass of `arch_distill.Distiller` that persists runtime fingerprints in the rotating
    checkpoint state, enforces chunk-ledger provenance for restored cursors/buffered target rows,
    and records per-chunk teacher trajectory, exact target, and runtime fingerprints outside the
    compute timer (Findings G & J)."""

    def __init__(
        self,
        cfg: arch_distill.Config,
        out: Path,
        dev: torch.device | None = None,
        *,
        allow_runtime_change: bool = False,
    ):
        self.allow_runtime_change = bool(allow_runtime_change)
        target_dev = torch.device(dev) if dev is not None else device.pick()
        self.runtime_fp = configure_runtime(target_dev, tf32=cfg.tf32)
        self._fp_path = Path(out) / "chunk_fingerprints.json"
        self._fp_exists = self._fp_path.is_file()
        self._chunk_fingerprints: dict[str, dict] = read_json(self._fp_path) or {}
        self._restored_fps: list[dict] = []
        super().__init__(cfg, out, target_dev)
        self.runtime_fp = configure_runtime(self.dev, tf32=cfg.tf32)
        for key, entry in self._chunk_fingerprints.items():
            check_runtime_fingerprint_compatible(
                entry.get("runtime_fingerprint"),
                self.runtime_fp,
                allow_runtime_change=self.allow_runtime_change,
                context=f"{self._fp_path} ({key})",
            )

    def _checkpoint_extra(self) -> dict:
        return dict(
            runtime_fingerprint=self.runtime_fp,
            runtime_fingerprints=_unique_fingerprints(
                self._restored_fps,
                [e.get("runtime_fingerprint") for e in self._chunk_fingerprints.values()],
                self.runtime_fp,
            ),
        )

    def _on_restore(self, saved: dict) -> None:
        saved_fps = _unique_fingerprints(saved.get("runtime_fingerprint"), saved.get("runtime_fingerprints"))
        if not saved_fps:
            raise ValueError(
                f"{self.out}/ckpt: distillation checkpoint is missing runtime_fingerprint; refusing to restore"
            )
        for fp in saved_fps:
            check_runtime_fingerprint_compatible(
                fp,
                self.runtime_fp,
                allow_runtime_change=self.allow_runtime_change,
                context=f"{self.out}/ckpt",
            )
        self._restored_fps = saved_fps

        chunk, chunk_decisions, offset = saved["cursor"]
        chunk_data = saved.get("chunk_data")
        has_buffered = chunk_data is not None
        has_progress = (
            chunk > 0
            or chunk_decisions > 0
            or offset > 0
            or saved.get("iteration", 0) > 0
            or saved.get("decisions", 0) > 0
        )
        if has_buffered or has_progress:
            if not self._fp_exists or not self._chunk_fingerprints:
                raise ValueError(
                    f"{self._fp_path}: missing chunk_fingerprints.json ledger for restored distillation state "
                    f"(cursor={saved['cursor']}, buffered_rows={has_buffered}); refusing to restore"
                )
            for c in range(int(chunk)):
                key = f"chunk_{c:06d}"
                if key not in self._chunk_fingerprints:
                    raise ValueError(
                        f"{self._fp_path}: missing ledger entry {key} for restored distillation cursor {saved['cursor']}"
                    )
            if has_buffered or chunk_decisions > 0:
                active_key = f"chunk_{int(chunk):06d}"
                active_entry = self._chunk_fingerprints.get(active_key)
                if active_entry is None:
                    raise ValueError(
                        f"{self._fp_path}: missing ledger entry {active_key} for buffered distillation target rows"
                    )
                if chunk_decisions and active_entry.get("decisions") != int(chunk_decisions):
                    raise ValueError(
                        f"{self._fp_path}: ledger decisions for {active_key} ({active_entry.get('decisions')}) "
                        f"differ from restored chunk_decisions ({chunk_decisions})"
                    )
                if has_buffered and active_entry.get("choice_rows") != len(chunk_data[0]):
                    raise ValueError(
                        f"{self._fp_path}: ledger choice_rows for {active_key} ({active_entry.get('choice_rows')}) "
                        f"differ from buffered target rows ({len(chunk_data[0])})"
                    )

    def _after_collect(self, seed, size, data):
        feat, mask, targets = data
        traj_h = hashlib.sha256()
        traj_h.update(np.ascontiguousarray(feat).tobytes())
        traj_h.update(np.ascontiguousarray(mask).tobytes())
        greedy_act = targets.argmax(dim=1).to(torch.int16).numpy() if len(targets) else np.empty(0, dtype=np.int16)
        traj_h.update(np.ascontiguousarray(greedy_act).tobytes())
        targets_sha = hashlib.sha256(np.ascontiguousarray(targets.numpy()).tobytes()).hexdigest()
        key = "heldout" if seed == self.manifest["heldout_seed"] else f"chunk_{self.chunk:06d}"
        entry = dict(
            seed=int(seed),
            decisions=int(size),
            choice_rows=int(len(feat)),
            trajectory_sha256=traj_h.hexdigest(),
            targets_sha256=targets_sha,
            runtime_fingerprint=self.runtime_fp,
        )
        prior = self._chunk_fingerprints.get(key)
        if prior is not None:
            check_runtime_fingerprint_compatible(
                prior.get("runtime_fingerprint"),
                entry["runtime_fingerprint"],
                allow_runtime_change=self.allow_runtime_change,
                context=f"{self._fp_path} ({key})",
            )
            if prior["trajectory_sha256"] != entry["trajectory_sha256"]:
                raise ValueError(f"{self._fp_path}: replayed teacher trajectory for {key} differs from prior run")
            if prior["targets_sha256"] != entry["targets_sha256"]:
                raise ValueError(f"{self._fp_path}: replayed teacher exact targets for {key} differ from prior run")
        self._chunk_fingerprints[key] = entry
        self.out.mkdir(parents=True, exist_ok=True)
        write_json(self._fp_path, self._chunk_fingerprints)
        self._fp_exists = True

    def dataset_summary(self) -> dict:
        traj_h = hashlib.sha256()
        tgt_h = hashlib.sha256()
        fps = []
        for key in sorted(self._chunk_fingerprints):
            e = self._chunk_fingerprints[key]
            fp = e.get("runtime_fingerprint")
            check_runtime_fingerprint_compatible(
                fp,
                self.runtime_fp,
                allow_runtime_change=self.allow_runtime_change,
                context=f"{self._fp_path} ({key})",
            )
            fps.append(fp)
            traj_h.update(
                json.dumps([key, e["seed"], e["decisions"], e["choice_rows"], e["trajectory_sha256"]]).encode()
            )
            tgt_h.update(
                json.dumps([key, e["seed"], e["decisions"], e["choice_rows"], e["targets_sha256"]]).encode()
            )
        return dict(
            chunk_count=len(self._chunk_fingerprints),
            teacher_dataset_sha256=traj_h.hexdigest(),
            teacher_targets_sha256=tgt_h.hexdigest(),
            runtime_fingerprint=self.runtime_fp,
            runtime_fingerprints=_unique_fingerprints(self._restored_fps, fps, self.runtime_fp),
        )


class _BundledVRPOLearner(vrpo_gpu.Learner):
    """Subclass of `vrpo_gpu.Learner` that persists runtime fingerprint history inside each rotating
    checkpoint state and validates every restored entry against the current runtime."""

    def __init__(
        self,
        cfg: vrpo_gpu.Config,
        out: Path,
        dev: torch.device | None = None,
        *,
        runtime_fp: dict | None = None,
        allow_runtime_change: bool = False,
    ):
        self.allow_runtime_change = bool(allow_runtime_change)
        target_dev = torch.device(dev) if dev is not None else device.pick()
        self.runtime_fp = dict(runtime_fp) if runtime_fp is not None else configure_runtime(target_dev, tf32=True)
        self.runtime_fingerprints: list[dict] = []
        super().__init__(cfg, out, target_dev)

    def _checkpoint_extra(self) -> dict:
        self.runtime_fingerprints = _unique_fingerprints(self.runtime_fingerprints, self.runtime_fp)
        return dict(
            runtime_fingerprint=self.runtime_fp,
            runtime_fingerprints=list(self.runtime_fingerprints),
        )

    def _on_restore(self, saved: dict) -> None:
        saved_fps = _unique_fingerprints(
            saved.get("runtime_fingerprint"),
            saved.get("runtime_fingerprints"),
        )
        if not saved_fps:
            raise ValueError(
                f"{self.out}/ckpt: VRPO checkpoint is missing runtime_fingerprint; refusing to restore"
            )
        for fp in saved_fps:
            check_runtime_fingerprint_compatible(
                fp,
                self.runtime_fp,
                allow_runtime_change=self.allow_runtime_change,
                context=f"{self.out}/ckpt",
            )
        self.runtime_fingerprints = list(saved_fps)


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


def _screen_extra_hashes(manifest: dict) -> dict:
    extra = {}
    for key in ("equity_sha256", "visits_sha256", "code_revision", "runtime_fingerprint"):
        if key in manifest:
            extra[key] = manifest[key]
    return extra


def load_screen_values(
    screen_root: Path,
    manifest: dict,
    *,
    allow_runtime_change: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    """Load and verify provenance and runtime fingerprints for all per-deal arrays in `manifest`."""
    out: dict[str, dict[str, np.ndarray]] = {}
    extra = _screen_extra_hashes(manifest)
    expected_fp = manifest.get("runtime_fingerprint")
    seen_fp = None
    for arm, actor_hash in manifest["actors"].items():
        hashes = dict(actor_sha256=actor_hash, parent_sha256=manifest["parent_sha256"], **extra)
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
                chunk_fp = _check_screen_chunk(
                    path, data, provenance, mode, allow_runtime_change=allow_runtime_change
                )
                if expected_fp is not None:
                    check_runtime_fingerprint_compatible(
                        expected_fp,
                        chunk_fp,
                        allow_runtime_change=allow_runtime_change,
                        context=f"{path} vs screen manifest",
                    )
                if seen_fp is None:
                    seen_fp = chunk_fp
                else:
                    check_runtime_fingerprint_compatible(
                        seen_fp,
                        chunk_fp,
                        allow_runtime_change=allow_runtime_change,
                        context=f"{path} vs prior screen chunk",
                    )
                chunks.extend(data["values"])
            arm_values[mode] = np.asarray(chunks, dtype=np.float64)
        out[arm] = arm_values
    return out


VALID_BUDGET_STATUSES = ("completed_budget", "guard_stopped", "incomplete")


def apply_decision_rules(
    values_by_arm: dict[str, dict[str, np.ndarray]],
    distill_status: dict[str, str] | None = None,
    budget_status: dict[str, str] | None = None,
) -> dict:
    """Evaluate the pre-registered decision rules (and coordinator additions) on per-deal paired values."""
    distill_status = dict(distill_status or {})
    if "p4" not in values_by_arm:
        raise ValueError("decision requires P4 screen values")
    if budget_status is not None:
        for arm, status in budget_status.items():
            if status not in VALID_BUDGET_STATUSES:
                raise ValueError(f"invalid budget_status for {arm!r}: {status!r}")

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
    available_challengers = [arm for arm in ("a1", "a2") if arm in values_by_arm]
    if budget_status is None:
        resolved_budget_status = {arm: ("completed_budget" if arm in values_by_arm else "incomplete") for arm in ARM_NAMES}
    else:
        resolved_budget_status = {arm: budget_status.get(arm, "incomplete") for arm in ARM_NAMES}

    if a0_available:
        for arm in ("a1", "a2"):
            if arm in values_by_arm:
                contrasts_vs_a0[arm] = compute_paired_contrast(values_by_arm[arm], values_by_arm["a0"])
                beats_a0[arm] = passes_decision_rule(contrasts_vs_a0[arm])
            else:
                beats_a0[arm] = False
    else:
        beats_a0 = {"a1": False, "a2": False}

    if not a0_available:
        tested_scope = "none (a0 unavailable)"
    elif available_challengers == ["a1", "a2"]:
        tested_scope = "a1_and_a2"
    elif available_challengers == ["a1"]:
        tested_scope = "a1_only"
    elif available_challengers == ["a2"]:
        tested_scope = "a2_only"
    else:
        tested_scope = "none (both challengers unavailable)"

    a2_minus_a1 = (
        compute_paired_contrast(values_by_arm["a2"], values_by_arm["a1"])
        if "a1" in values_by_arm and "a2" in values_by_arm
        else None
    )

    passing_rule1 = [arm for arm in available_challengers if beats_a0[arm]]
    passing_rule2 = [arm for arm in passing_rule1 if beats_p4[arm]]
    completed_budget_challengers = [
        arm for arm in available_challengers if resolved_budget_status[arm] == "completed_budget"
    ]
    lever_open = bool(passing_rule1)

    if not a0_available or not available_challengers:
        # Coordinator decision (Finding 8): if A0 fails parity or both challengers fail parity,
        # the outcome is "inconclusive: distillation failure", NOT lever_closed.
        outcome = "inconclusive: distillation failure"
        winner = None
        winner_beats_p4 = False
        worth_taking_to_product = False
    elif not lever_open:
        # Finding A: lever_closed requires at least one challenger that completed its counted budget
        # and failed Rule 1. If every screened challenger was guard-stopped (or did not complete its
        # budget), the outcome is inconclusive.
        if completed_budget_challengers:
            outcome = "lever_closed"
        else:
            outcome = "inconclusive: no challenger completed its budget"
        winner = None
        winner_beats_p4 = False
        worth_taking_to_product = False
    elif passing_rule2:
        # Coordinator decision (Finding 9 + Finding H): if both pass Rule 1, the winner is the arm passing Rule 2;
        # if both pass Rule 2, pick the higher paired weighted mean against P4, then higher 0-0 mean,
        # then higher match mean, then A1 (first in passing_rule2).
        if len(passing_rule2) == 1:
            winner = passing_rule2[0]
        else:
            winner = max(
                passing_rule2,
                key=lambda arm: (
                    contrasts_vs_p4[arm]["weighted"]["mean"],
                    contrasts_vs_p4[arm]["zero"]["mean"],
                    contrasts_vs_p4[arm]["matches"]["mean"],
                ),
            )
        winner_beats_p4 = True
        worth_taking_to_product = True
        outcome = "winner_ready_for_compression"
    else:
        # At least one passed Rule 1, neither passed Rule 2 -> no compression.
        winner = passing_rule1[0] if len(passing_rule1) == 1 else None
        winner_beats_p4 = False
        worth_taking_to_product = False
        outcome = "lever_open_below_p4"

    return dict(
        complete=True,
        outcome=outcome,
        tested_challengers=available_challengers,
        tested_scope=tested_scope,
        budget_status=resolved_budget_status,
        completed_budget_challengers=completed_budget_challengers,
        lever_open=lever_open,
        rule1_passers=passing_rule1,
        rule2_passers=passing_rule2,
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
        preregistered_additions=PREREGISTERED_ADDITIONS,
        preregistered_additions_20261202=PREREGISTERED_ADDITIONS_20261202,
    )


def verify_a0_reproduces_qnet(
    qnet_path: Path,
    dev: torch.device | None = None,
    *,
    expected_config: dict | None = None,
) -> dict:
    """Exact bitwise check that A0 mlp (full declared A0 config) reproduces QNet logits."""
    dev = dev or torch.device("cpu")
    old = qmodel.load(qnet_path, dev)
    a0_spec = ARMS["a0"] if expected_config is None else expected_config
    expected = arch.model_config(a0_spec)
    if old.config != expected:
        raise ValueError(f"{qnet_path}: QNet config {old.config} != declared A0 config {expected}")
    new = arch.build(a0_spec).to(dev).eval()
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
        expected_a0_config=expected,
        max_abs_diff=float((y_new - y_old).abs().max()),
        exact_match=True,
    )


@torch.no_grad()
def view_agreement(net, feat_np: np.ndarray, mask_np: np.ndarray, dev: torch.device) -> dict:
    """Greedy-action agreement of `net` across the 4 exact suit views (all rows) and the 24 suit
    arrangements (card-play rows) on packed feature/mask rows (the measurement of `measure_actor`)."""
    dim = native.feature_dim(net.encoder)
    sym4 = symmetry.Symmetric(net, views=symmetry.EXACT).to(dev).eval()
    sym24 = symmetry.Symmetric(net, views=symmetry.EXACT, play_views=range(24)).to(dev).eval()

    chunk4 = min(256, device.forward_batch_size(sym4, dev) or 256)
    chunk24 = min(256, device.forward_batch_size(sym24, dev) or 256)
    from tuppi_ai.value import _unpack

    exact4_all = exact4_agree = exact4_rows = 0
    play24_all = play24_agree = play24_rows = 0
    for i in range(0, len(feat_np), chunk4):
        f = torch.from_numpy(np.ascontiguousarray(feat_np[i:i + chunk4])).to(dev)
        m = torch.from_numpy(np.ascontiguousarray(mask_np[i:i + chunk4])).to(dev)
        x = _unpack(f, dim)
        legal = _unpack(m, native.NUM_ACTIONS).bool()

        v4 = sym4.view_logits(x, symmetry.EXACT).masked_fill(~legal[None], -1e9)
        g4 = torch.stack([lockstep.greedy(v4[k]) for k in range(len(symmetry.EXACT))])  # [4, rows]
        exact4_rows += g4.shape[1]
        exact4_all += int((g4 == g4[0:1]).all(dim=0).sum())
        exact4_agree += float((g4 == g4[0:1]).float().mean(dim=0).sum())

    for i in range(0, len(feat_np), chunk24):
        f = torch.from_numpy(np.ascontiguousarray(feat_np[i:i + chunk24])).to(dev)
        m = torch.from_numpy(np.ascontiguousarray(mask_np[i:i + chunk24])).to(dev)
        x = _unpack(f, dim)
        legal = _unpack(m, native.NUM_ACTIONS).bool()

        play_mask = ~symmetry.is_showing(x)
        if play_mask.any():
            xp, lp = x[play_mask], legal[play_mask]
            v24 = sym24.view_logits(xp, tuple(range(24))).masked_fill(~lp[None], -1e9)
            g24 = torch.stack([lockstep.greedy(v24[k]) for k in range(24)])  # [24, play_rows]
            play24_rows += g24.shape[1]
            play24_all += int((g24 == g24[0:1]).all(dim=0).sum())
            play24_agree += float((g24 == g24[0:1]).float().mean(dim=0).sum())

    return dict(
        view4_rows=exact4_rows,
        view4_all_agree=exact4_all / exact4_rows if exact4_rows else None,
        view4_mean_agree_with_id=exact4_agree / exact4_rows if exact4_rows else None,
        view24_play_rows=play24_rows,
        view24_all_agree=play24_all / play24_rows if play24_rows else None,
        view24_mean_agree_with_id=play24_agree / play24_rows if play24_rows else None,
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

    agreement = view_agreement(net, feat_np, mask_np, dev)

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
        status="ok",
        actor_sha256=sha256(actor_path),
        config=net.config,
        parameters=params,
        **agreement,
        cpu_ms_batch1=round(ms_batch1, 4),
        cpu_ms_batch64=round(ms_batch64, 4),
        cpu_ms_per_row_batch64=round(ms_batch64 / 64.0, 4),
    )


def _safe_measure_actor(
    actor_path: Path,
    dev: torch.device,
    *,
    games: int = 32,
    cpu_iters: int = 8,
    actor_sha256: str | None = None,
) -> tuple[dict, float]:
    """Run non-gating measurements without allowing a failure to prevent committing results (Finding I)."""
    t0 = time.perf_counter()
    digest = actor_sha256 or (sha256(actor_path) if actor_path.is_file() else None)
    try:
        m = measure_actor(actor_path, dev, games=games, cpu_iters=cpu_iters)
        dt = time.perf_counter() - t0
        m["status"] = "ok"
        m["counted_gpu_seconds"] = round(dt, 4)
        return m, dt
    except Exception as exc:
        dt = time.perf_counter() - t0
        return (
            dict(
                status="failed",
                actor_sha256=digest,
                error=f"{type(exc).__name__}: {exc}",
                counted_gpu_seconds=round(dt, 4),
            ),
            dt,
        )


def _read_eval_rows(log_path: Path) -> list[dict]:
    if not log_path.exists():
        return []
    rows = []
    for lineno, line in enumerate(log_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            raise ValueError(
                f"{log_path}:{lineno}: malformed monitor log line (expected JSON object, got {type(row).__name__})"
            )
        if "eval" in row:
            rows.append(row)
    return rows


def _checkpoint_iteration(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return None
    if not isinstance(blob, dict):
        return None
    it = blob.get("iteration")
    return int(it) if it is not None else None


def _find_checkpoint_at_iter(arm_dir: Path, target_iter: int) -> tuple[Path | None, str | None]:
    """Return `(path, mismatch_reason)` for a saved checkpoint at exact `target_iter`.

    When `evaluations/actor_N.pt` carries an embedded `iteration` field, verify it equals `target_iter`;
    refuse a mismatch and return a reason so the arm is recorded as missing rather than mis-evaluated.
    """
    mismatch_reason: str | None = None
    eval_path = arm_dir / "evaluations" / f"actor_{target_iter:06d}.pt"
    if eval_path.is_file():
        embedded = _checkpoint_iteration(eval_path)
        if embedded is not None and embedded != target_iter:
            mismatch_reason = (
                f"{eval_path.name} carries embedded iteration {embedded}, expected {target_iter}"
            )
        else:
            return eval_path, None
    for name in ("equal_iter_actor.pt", "final_actor.pt"):
        candidate = arm_dir / name
        if _checkpoint_iteration(candidate) == target_iter:
            return candidate, None
    return None, mismatch_reason


def _saved_checkpoint_at_iter(arm_dir: Path, target_iter: int) -> Path | None:
    """Return a saved checkpoint for `arm_dir` at exact `target_iter`, or None."""
    path, _ = _find_checkpoint_at_iter(arm_dir, target_iter)
    return path


class _EvalPaused(Exception):
    """Internal sentinel raised when optional equal-iteration evaluation hits deadline or stop_flag."""


@torch.no_grad()
def _evaluate_monitor_checkpoint(
    actor_path: Path,
    parent_path: Path,
    dev: torch.device,
    *,
    eval_base: int,
    eval_seed: int = VRPO_MONITOR_SEED,
    eval_chunk: int = 256,
    deadline: _Deadline | None = None,
) -> tuple[dict, float]:
    """Run VRPO's exact fixed-seed monitor evaluation for a saved actor checkpoint in chunks,
    checking `deadline` between every chunk (Finding F)."""
    if deadline is not None and deadline.expired():
        raise _EvalPaused("paused before equal-iteration checkpoint evaluation")
    native.set_offer_model(None)
    actor = arch.load(actor_path, dev).eval()
    parent = arch.load(parent_path, dev).eval()
    if actor.encoder != parent.encoder:
        raise ValueError("monitor checkpoint and parent encoders differ")
    chunk_base = max(1, min(int(eval_base), int(eval_chunk)))
    table = Equity.load(EQUITY).table
    env = native.Env(8 * chunk_base, VRPO_SEED + 2, table, single_deal=True, encoder=actor.encoder)
    env.set_sooli(play_heur=True)
    ca = lockstep.TorchGreedy(actor, dev, actor.encoder)
    cb = lockstep.TorchGreedy(parent, dev, parent.encoder)
    rng_state = C.c_uint64(eval_seed)
    chunks: list[np.ndarray] = []
    dt = 0.0
    done = 0
    while done < eval_base:
        if deadline is not None and deadline.expired():
            raise _EvalPaused(
                f"paused during equal-iteration checkpoint evaluation after {done}/{eval_base} base deals"
            )
        n = min(chunk_base, eval_base - done)
        device.synchronize(dev)
        t0 = time.perf_counter()
        vals = lockstep.duplicate_eval(env, ca, cb, n, 3, rng_state, actor.encoder)
        device.synchronize(dev)
        dt += time.perf_counter() - t0
        chunks.append(vals)
        done += n
    all_vals = np.concatenate(chunks) if len(chunks) > 1 else chunks[0]
    return {parent_path.stem: lockstep.interval(all_vals)}, dt


def build_equal_iteration_report(
    root: Path,
    *,
    parent: Path | None = None,
    dev: torch.device | None = None,
    eval_base: int | None = None,
    eval_chunk: int = 256,
    until: float | _Deadline | None = None,
    stop_flag: _StopFlag | None = None,
    allow_runtime_change: bool = False,
) -> dict:
    """Summarize all completed arms at ONE exact shared iteration number (Findings 2, B, F, J).

    Picks the largest monitored iteration reached by every completed arm FIRST, then resolves each
    arm at that exact iteration (monitor row, saved checkpoint at that exact iteration, or missing).
    Never falls back to an earlier shared iteration. Optional checkpoint evaluations honour `until`
    and `stop_flag` between arms and between evaluation chunks, and any timeout or error marks only
    this supplemental report incomplete.
    """
    a0_fit = read_json(root / "vrpo_a0/fit.json")
    a0_iters = a0_fit["iterations"] if a0_fit else None

    completed_fits: dict[str, dict] = {}
    eval_by_arm: dict[str, dict[int, dict]] = {}
    raw_status: dict[str, dict | None] = {}

    for arm in ARM_NAMES:
        res = read_json(root / f"vrpo_{arm}/result.json")
        fit = read_json(root / f"vrpo_{arm}/fit.json")
        if not res:
            raw_status[arm] = None
            continue
        if res.get("skipped"):
            raw_status[arm] = dict(status=res.get("status", "skipped"), skipped=True)
            continue
        if not res.get("complete") or not fit:
            raw_status[arm] = dict(complete=False, status=res.get("status", "in_progress"), iterations=res.get("iterations"))
            continue
        completed_fits[arm] = fit
        eval_by_arm[arm] = {r["iteration"]: r["eval"] for r in _read_eval_rows(root / f"vrpo_{arm}/log.jsonl")}

    if not completed_fits:
        return dict(
            complete=True,
            needs_checkpoint_eval=False,
            a0_iterations=a0_iters,
            min_completed_iteration=None,
            common_iteration=None,
            eval_seconds=0.0,
            arms=raw_status,
        )

    # Finding B: pick the largest monitored iteration reached by every completed arm FIRST.
    # Never fall back to an earlier shared iteration.
    min_final = min(int(fit["iterations"]) for fit in completed_fits.values())
    monitored_le = sorted(
        {it for rows in eval_by_arm.values() for it in rows if it <= min_final},
        reverse=True,
    )
    common_iteration = monitored_le[0] if monitored_le else None

    deadline = _wrap_deadline(math.inf if until is None else until, stop_flag)
    current_fp = runtime_fingerprint(dev) if dev is not None else None
    eval_seconds = 0.0
    report_complete = True
    needs_checkpoint_eval = False
    arms_out: dict[str, dict | None] = {}
    for arm in ARM_NAMES:
        if arm not in completed_fits:
            arms_out[arm] = raw_status[arm]
            continue
        fit = completed_fits[arm]
        arm_dir = root / f"vrpo_{arm}"
        arm_iters = int(fit["iterations"])
        eq_path = arm_dir / "equal_iter_actor.pt"

        if common_iteration is None:
            entry = dict(status="missing", iteration=None, eval=None, source=None)
        elif common_iteration in eval_by_arm[arm]:
            entry = dict(
                status="monitored",
                iteration=common_iteration,
                eval=eval_by_arm[arm][common_iteration],
                source="monitor_log",
            )
        else:
            ckpt, mismatch_reason = _find_checkpoint_at_iter(arm_dir, common_iteration)
            if ckpt is None:
                entry = dict(status="missing", iteration=common_iteration, eval=None, source=None)
                if mismatch_reason:
                    entry["reason"] = mismatch_reason
            else:
                ckpt_hash = sha256(ckpt)
                cache_path = arm_dir / "evaluations" / f"equal_iter_eval_{common_iteration:06d}.json"
                cached = read_json(cache_path)
                expected_base = eval_base
                cache_rt_ok = True
                if (
                    cached is not None
                    and current_fp is not None
                    and cached.get("runtime_fingerprint") is not None
                ):
                    try:
                        check_runtime_fingerprint_compatible(
                            cached["runtime_fingerprint"],
                            current_fp,
                            allow_runtime_change=allow_runtime_change,
                            context=str(cache_path),
                        )
                    except ValueError:
                        cache_rt_ok = False
                cache_ok = (
                    cached is not None
                    and cached.get("iteration") == common_iteration
                    and cached.get("actor_sha256") == ckpt_hash
                    and cached.get("eval_seed") == VRPO_MONITOR_SEED
                    and (parent is None or cached.get("parent_sha256") == sha256(parent))
                    and (expected_base is None or cached.get("eval_base") == expected_base)
                    and cache_rt_ok
                )
                if cache_ok:
                    # Finding J: retain the completed evaluation's measured time on cache reuse.
                    eval_seconds += float(cached.get("counted_gpu_seconds", 0.0))
                    entry = dict(
                        status="evaluated_checkpoint",
                        iteration=common_iteration,
                        eval=cached["eval"],
                        source="saved_checkpoint",
                        checkpoint=str(ckpt),
                        checkpoint_sha256=ckpt_hash,
                        counted_gpu_seconds=float(cached.get("counted_gpu_seconds", 0.0)),
                    )
                elif parent is not None and dev is not None:
                    if deadline.expired():
                        report_complete = False
                        needs_checkpoint_eval = True
                        entry = dict(
                            status="incomplete",
                            iteration=common_iteration,
                            eval=None,
                            source="unevaluated_checkpoint",
                            checkpoint=str(ckpt),
                            checkpoint_sha256=ckpt_hash,
                            reason="paused before equal-iteration checkpoint evaluation",
                        )
                    else:
                        base = 2048 if expected_base is None else int(expected_base)
                        try:
                            ev, dt = _evaluate_monitor_checkpoint(
                                ckpt,
                                parent,
                                dev,
                                eval_base=base,
                                eval_chunk=eval_chunk,
                                deadline=deadline,
                            )
                        except _EvalPaused as exc:
                            report_complete = False
                            needs_checkpoint_eval = True
                            entry = dict(
                                status="incomplete",
                                iteration=common_iteration,
                                eval=None,
                                source="unevaluated_checkpoint",
                                checkpoint=str(ckpt),
                                checkpoint_sha256=ckpt_hash,
                                reason=str(exc),
                            )
                        except Exception as exc:
                            report_complete = False
                            needs_checkpoint_eval = True
                            entry = dict(
                                status="incomplete",
                                iteration=common_iteration,
                                eval=None,
                                source="unevaluated_checkpoint",
                                checkpoint=str(ckpt),
                                checkpoint_sha256=ckpt_hash,
                                error=f"{type(exc).__name__}: {exc}",
                            )
                        else:
                            eval_seconds += dt
                            cache_payload = dict(
                                iteration=common_iteration,
                                actor_sha256=ckpt_hash,
                                parent_sha256=sha256(parent),
                                eval_base=base,
                                eval_seed=VRPO_MONITOR_SEED,
                                runtime_fingerprint=current_fp,
                                eval=ev,
                                counted_gpu_seconds=dt,
                            )
                            write_json(cache_path, cache_payload)
                            entry = dict(
                                status="evaluated_checkpoint",
                                iteration=common_iteration,
                                eval=ev,
                                source="saved_checkpoint",
                                checkpoint=str(ckpt),
                                checkpoint_sha256=ckpt_hash,
                                counted_gpu_seconds=dt,
                            )
                else:
                    report_complete = False
                    needs_checkpoint_eval = True
                    entry = dict(
                        status="missing",
                        iteration=common_iteration,
                        eval=None,
                        source="unevaluated_checkpoint",
                        checkpoint=str(ckpt),
                        checkpoint_sha256=ckpt_hash,
                    )

        arms_out[arm] = dict(
            iterations=arm_iters,
            actor_iterations=fit.get("actor_iterations"),
            counted_gpu_seconds=fit.get("counted_gpu_seconds"),
            best=fit.get("best"),
            reached_a0_iterations=bool(a0_iters is not None and arm_iters >= a0_iters),
            equal_iter_actor=str(eq_path) if eq_path.exists() else None,
            common_iteration=common_iteration,
            status=entry["status"],
            eval_at_common=entry,
        )

    return dict(
        complete=report_complete,
        needs_checkpoint_eval=needs_checkpoint_eval,
        a0_iterations=a0_iters,
        min_completed_iteration=min_final,
        common_iteration=common_iteration,
        eval_seconds=round(eval_seconds, 4),
        arms=arms_out,
    )


def _safe_equal_iteration_report(root: Path, **kwargs) -> dict:
    """Run `build_equal_iteration_report`, recording any failure and marking only the report incomplete."""
    try:
        return build_equal_iteration_report(root, **kwargs)
    except Exception as exc:
        return dict(
            complete=False,
            status="error",
            needs_checkpoint_eval=False,
            error=f"{type(exc).__name__}: {exc}",
            eval_seconds=0.0,
        )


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
        p4_state: str | Path | None = None,
        toy: bool = False,
        vrpo_hours: float = VRPO_COUNTED_HOURS,
        parity_threshold: float | None = None,
        root: Path | None = None,
        save_minutes: float = SAVE_MINUTES,
        stop_flag: _StopFlag | None = None,
        allow_export_gpu_mismatch: bool = False,
        allow_runtime_change: bool = False,
    ):
        self.drive = Path(drive)
        self.root = Path(root) if root is not None else (self.drive / ROOT)
        self.p4_best = Path(p4_best)
        self.p4_state = Path(p4_state) if p4_state is not None else (None if toy else (self.drive / P4_STATE_REL))
        self.parent = Path(parent)
        self.offer_model = offer_model or ""
        self.dev = torch.device(dev)
        self.runtime_fp = configure_runtime(self.dev, tf32=True)
        self.toy = toy
        self.allow_export_gpu_mismatch = bool(allow_export_gpu_mismatch)
        self.allow_runtime_change = bool(allow_runtime_change)
        self.arms = TOY_ARMS if toy else ARMS
        self.vrpo_budget_hours = float(vrpo_hours)
        self.vrpo_budget_seconds = float(vrpo_hours) * 3600.0
        self.save_minutes = float(save_minutes)
        self.stop_flag = stop_flag
        self.parity_threshold = (
            float(parity_threshold)
            if parity_threshold is not None
            else (-1.0 if toy else PARITY_THRESHOLD)
        )
        self.toy_vrpo_iters = 3
        self.p4_state_iteration = TOY_P4_STATE_ITERATION if toy else P4_STATE_ITERATION
        self.base, self.pairs, self.chunk = (8, 8, 4) if toy else (32768, 10000, 4096)
        self.parity_base = 8 if toy else 32768
        self.parity_chunk = 4 if toy else 4096
        self.visits = lockstep.ScoreVisits(bundle.VISITS)
        self.table = Equity.load(EQUITY).table
        self._resolved_p4_state: tuple[Path, dict] | None = None

    def _resolve_p4_state(self) -> tuple[Path, dict]:
        """Resolve and hash the P4 training state once per invocation and reuse it (Finding I)."""
        if self._resolved_p4_state is not None:
            return self._resolved_p4_state
        if self.p4_state is None:
            # Toy mode without an explicit p4_state: lazily build a deterministic toy P4 state inside root.
            self.root.mkdir(parents=True, exist_ok=True)
            toy_state_dir = _build_toy_p4_state(self.root / "_toy_p4_state", self.p4_best, self.parent, self.dev)
            self._resolved_p4_state = resolve_p4_state(toy_state_dir, expected_iteration=self.p4_state_iteration)
        else:
            self._resolved_p4_state = resolve_p4_state(self.p4_state, expected_iteration=self.p4_state_iteration)
        return self._resolved_p4_state

    # --------------------------------------------------- frozen experiment id
    def _experiment_manifest(self) -> dict:
        _, p4_state_info = self._resolve_p4_state()
        return dict(
            p4_best_sha256=sha256(self.p4_best),
            p4_state_sha256=p4_state_info["sha256"],
            p4_state_iteration=p4_state_info["iteration"],
            p4_state_critic_config=p4_state_info["critic_config"],
            parent_sha256=sha256(self.parent),
            offer_model_present=bool(self.offer_model),
            offer_sha256=sha256(self.offer_model) if self.offer_model else None,
            equity_sha256=sha256(EQUITY),
            visits_sha256=sha256(bundle.VISITS),
            vrpo_budget_hours=self.vrpo_budget_hours,
            vrpo_budget_seconds=self.vrpo_budget_seconds,
            parity_threshold=self.parity_threshold,
            toy=self.toy,
            arms={k: arch.model_config(v) for k, v in self.arms.items()},
            seeds=dict(
                distill=DISTILL_SEED,
                parity=PARITY_SEED,
                vrpo=VRPO_SEED,
                vrpo_monitor=VRPO_MONITOR_SEED,
                screen=SCREEN_SEEDS,
                compress_distill=COMPRESS_DISTILL_SEED,
                compress_screen=COMPRESS_SCREEN_SEEDS,
            ),
            code_revision=_git_revision(),
        )

    def _ensure_experiment_manifest(self) -> dict:
        """Freeze and validate shared experiment inputs across every part and session (Finding 5 & commit pin)."""
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "experiment_manifest.json"
        rev_path = self.root / "code_revision.txt"
        current = self._experiment_manifest()
        saved = read_json(path)
        if saved is None:
            write_json(path, current)
            rev = current.get("code_revision")
            if rev and rev != "unknown":
                tmp = rev_path.with_name(rev_path.name + ".tmp")
                tmp.write_text(rev + "\n")
                tmp.replace(rev_path)
            return current
        if saved != current:
            diffs = [k for k in sorted(set(saved) | set(current)) if saved.get(k) != current.get(k)]
            raise ValueError(
                f"{path}: shared experiment inputs differ from saved experiment manifest ({', '.join(diffs)})"
            )
        rev = current.get("code_revision")
        if rev and rev != "unknown":
            if rev_path.is_file():
                pinned = rev_path.read_text().strip()
                if pinned and pinned != rev:
                    raise ValueError(f"{rev_path}: pinned code revision {pinned!r} differs from current {rev!r}")
            else:
                tmp = rev_path.with_name(rev_path.name + ".tmp")
                tmp.write_text(rev + "\n")
                tmp.replace(rev_path)
        return saved

    def _check_vrpo_gpu_consistency(
        self,
        *,
        current_arm: str | None = None,
        require_gpu: str | None = None,
        allow_current_mismatch: bool = False,
    ) -> dict[str, str]:
        """Verify all non-skipped VRPO arms used the exact same GPU model (Findings 13 & E).

        Never overwrites a previously recorded GPU name for `current_arm`. Refuses if `require_gpu`
        differs from `current_arm`'s recorded VRPO GPU unless `allow_current_mismatch=True`.
        """
        gpus: dict[str, str] = {}
        for arm in ARM_NAMES:
            inputs = read_json(self.root / f"vrpo_{arm}/inputs.json")
            res = read_json(self.root / f"vrpo_{arm}/result.json")
            fit = read_json(self.root / f"vrpo_{arm}/fit.json")
            if res and res.get("skipped"):
                continue
            recorded = [
                g for g in (
                    (inputs or {}).get("gpu_name"),
                    (fit or {}).get("gpu_name"),
                    (res or {}).get("gpu_name"),
                )
                if g is not None
            ]
            if len(set(recorded)) > 1:
                raise ValueError(f"vrpo_{arm}: conflicting GPU names recorded ({sorted(set(recorded))})")
            if recorded:
                gpus[arm] = recorded[0]
            elif res and res.get("complete"):
                raise ValueError(f"vrpo_{arm}: completed VRPO result is missing recorded gpu_name")
        if current_arm is not None and require_gpu is not None:
            if current_arm in gpus:
                if gpus[current_arm] != require_gpu and not allow_current_mismatch:
                    raise ValueError(
                        f"vrpo_{current_arm}: current GPU {require_gpu!r} differs from recorded VRPO GPU "
                        f"{gpus[current_arm]!r}; refusing to mix GPUs on the same arm "
                        "(neither ALLOW_OTHER_GPU nor ALLOW_RUNTIME_CHANGE permits mixing different GPU models)"
                    )
            else:
                check_gpus = {**gpus, current_arm: require_gpu}
                if len(set(check_gpus.values())) > 1:
                    raise ValueError(
                        f"VRPO arms ran on different GPU models ({check_gpus}); "
                        "every arm's VRPO must run on the same GPU model "
                        "(neither ALLOW_OTHER_GPU nor ALLOW_RUNTIME_CHANGE permits mixing different GPU models)"
                    )
        unique = sorted(set(gpus.values()))
        if len(unique) > 1:
            raise ValueError(
                f"VRPO arms ran on different GPU models ({gpus}); every arm's VRPO must run on the same GPU model "
                "(neither ALLOW_OTHER_GPU nor ALLOW_RUNTIME_CHANGE permits mixing different GPU models)"
            )
        return gpus

    def _check_vrpo_runtime_consistency(
        self,
        *,
        current_arm: str | None = None,
        require_runtime: dict | None = None,
        allow_current_mismatch: bool = False,
        compare_runtime: dict | None = None,
        compare_context: str = "runtime",
    ) -> dict[str, dict]:
        """Verify all non-skipped VRPO arms used compatible training runtime fingerprints (Case 2, Finding G).

        Compares `require_runtime` against every completed or started VRPO arm BEFORE a new arm starts
        training, and rechecks all arms in `screen` and `decide`. Honors `self.allow_runtime_change`
        for torch/CUDA/cuDNN version changes only (never GPU model or arithmetic flags).
        For fit-only recovery with `allow_current_mismatch=True`, keeps the saved training fingerprint
        distinct from the export fingerprint.
        """
        arm_fps: dict[str, list[dict]] = {}
        primary_fps: dict[str, dict] = {}
        for arm in ARM_NAMES:
            inputs = read_json(self.root / f"vrpo_{arm}/inputs.json")
            fit = read_json(self.root / f"vrpo_{arm}/fit.json")
            res = read_json(self.root / f"vrpo_{arm}/result.json")
            if res and res.get("skipped"):
                continue
            has_any = any(x is not None for x in (inputs, fit, res))
            recorded = _unique_fingerprints(
                (inputs or {}).get("runtime_fingerprint"),
                (fit or {}).get("runtime_fingerprint"),
                (fit or {}).get("runtime_fingerprints"),
                (res or {}).get("runtime_fingerprint"),
                (res or {}).get("runtime_fingerprints"),
            )
            if has_any and not recorded:
                raise ValueError(f"vrpo_{arm}: VRPO record is missing runtime_fingerprint")
            if recorded:
                ref = recorded[0]
                for other_fp in recorded[1:]:
                    check_runtime_fingerprint_compatible(
                        ref,
                        other_fp,
                        allow_runtime_change=self.allow_runtime_change,
                        context=f"vrpo_{arm}",
                    )
                arm_fps[arm] = recorded
                primary_fps[arm] = ref

        # Compare every recorded VRPO arm against every other recorded VRPO arm.
        arm_list = list(arm_fps.items())
        for idx, (arm_a, fps_a) in enumerate(arm_list):
            for arm_b, fps_b in arm_list[idx + 1:]:
                for fp_a in fps_a:
                    for fp_b in fps_b:
                        check_runtime_fingerprint_compatible(
                            fp_a,
                            fp_b,
                            allow_runtime_change=self.allow_runtime_change,
                            context=f"vrpo_{arm_a} vs vrpo_{arm_b}",
                        )

        if current_arm is not None and require_runtime is not None:
            if current_arm in arm_fps:
                if not allow_current_mismatch:
                    for fp in arm_fps[current_arm]:
                        check_runtime_fingerprint_compatible(
                            fp,
                            require_runtime,
                            allow_runtime_change=self.allow_runtime_change,
                            context=f"vrpo_{current_arm}",
                        )
                    for other_arm, fps in arm_fps.items():
                        if other_arm == current_arm:
                            continue
                        for fp in fps:
                            check_runtime_fingerprint_compatible(
                                fp,
                                require_runtime,
                                allow_runtime_change=self.allow_runtime_change,
                                context=f"vrpo_{current_arm} vs vrpo_{other_arm}",
                            )
            else:
                for other_arm, fps in arm_fps.items():
                    for fp in fps:
                        check_runtime_fingerprint_compatible(
                            fp,
                            require_runtime,
                            allow_runtime_change=self.allow_runtime_change,
                            context=f"vrpo_{current_arm} vs vrpo_{other_arm}",
                        )
        if compare_runtime is not None:
            for other_arm, fps in arm_fps.items():
                for fp in fps:
                    check_runtime_fingerprint_compatible(
                        fp,
                        compare_runtime,
                        allow_runtime_change=self.allow_runtime_change,
                        context=f"{compare_context} vs vrpo_{other_arm}",
                    )
        return primary_fps

    def _check_distill_runtime_against_existing(self, arm: str, runtime_fp: dict) -> None:
        """Compare a new/resumed distillation arm's runtime fingerprint with all completed or started
        distillation arms BEFORE collecting its first chunk (Case 3, Finding G)."""
        for other in self.arms:
            if other == arm:
                continue
            other_res = read_json(self.root / f"distill_{other}/result.json")
            other_ledger = read_json(self.root / f"distill_{other}/fit/chunk_fingerprints.json")
            other_fps = _unique_fingerprints(
                (other_res or {}).get("runtime_fingerprint"),
                (other_res or {}).get("runtime"),
                (other_res or {}).get("runtime_fingerprints"),
                [
                    e.get("runtime_fingerprint")
                    for e in (other_ledger.values() if isinstance(other_ledger, dict) else ())
                    if isinstance(e, dict)
                ],
            )
            for fp in other_fps:
                check_runtime_fingerprint_compatible(
                    fp,
                    runtime_fp,
                    allow_runtime_change=self.allow_runtime_change,
                    context=f"distill_{arm} vs distill_{other}",
                )

    def _check_teacher_trajectory_equivalence(self) -> dict:
        """Verify completed distillation arms saw identical teacher trajectories, exact targets,
        and compatible runtime fingerprints (Findings 7 & G)."""
        digests: dict[str, str] = {}
        target_digests: dict[str, str] = {}
        runtimes: dict[str, list[dict]] = {}
        for arm in self.arms:
            d = read_json(self.root / f"distill_{arm}/result.json")
            if d and d.get("complete") and d.get("teacher_dataset_sha256"):
                digests[arm] = d["teacher_dataset_sha256"]
                if d.get("teacher_targets_sha256"):
                    target_digests[arm] = d["teacher_targets_sha256"]
                fps = _unique_fingerprints(d.get("runtime_fingerprint"), d.get("runtime_fingerprints"))
                if fps:
                    runtimes[arm] = fps
        trajectory_match = len(set(digests.values())) <= 1
        targets_exact_match = len(set(target_digests.values())) <= 1 if target_digests else None
        all_fps = [fp for fps in runtimes.values() for fp in fps]
        runtime_exact_match = len({_fp_key(fp) for fp in all_fps}) <= 1 if all_fps else None
        if not trajectory_match:
            raise ValueError(
                f"Distillation teacher trajectories differed across arms: {digests}; "
                "all arms must distil on identical teacher trajectories"
            )
        if targets_exact_match is False:
            raise ValueError(
                f"Distillation exact teacher targets differed across arms: {target_digests}; "
                "refusing to combine arms with differing teacher targets"
            )
        rt_items = list(runtimes.items())
        for idx, (arm_a, fps_a) in enumerate(rt_items):
            for arm_b, fps_b in rt_items[idx + 1:]:
                for fp_a in fps_a:
                    for fp_b in fps_b:
                        check_runtime_fingerprint_compatible(
                            fp_a,
                            fp_b,
                            allow_runtime_change=self.allow_runtime_change,
                            context=f"distill_{arm_a} vs distill_{arm_b}",
                        )
        return dict(
            arms=digests,
            target_arms=target_digests,
            trajectory_match=trajectory_match,
            targets_exact_match=targets_exact_match,
            runtime_match=runtime_exact_match,
        )

    # ---------------------------------------------------------- shared screen
    def _screen_actor(
        self,
        actor: Path,
        out: Path,
        until: float | _Deadline,
        *,
        seeds: dict[str, int],
        extra_hashes: dict,
    ) -> dict:
        """Store per-deal screen chunks with full provenance, cooperative stop, and clean compute timing."""
        deadline = _wrap_deadline(until, self.stop_flag)
        runtime_fp = configure_runtime(self.dev, tf32=True)
        native.set_offer_model(None)
        hashes_with_rt = dict(extra_hashes)
        hashes_with_rt.setdefault("runtime_fingerprint", runtime_fp)
        base_hashes = dict(actor_sha256=sha256(actor), parent_sha256=sha256(self.parent), **hashes_with_rt)
        a, b = (symmetry.load_net(str(path), self.dev) for path in (actor, self.parent))
        if (base_hashes["actor_sha256"], base_hashes["parent_sha256"]) != (sha256(actor), sha256(self.parent)):
            raise ValueError("screen actor or parent changed while loading")
        if a.encoder != b.encoder:
            raise ValueError("screen network encoders differ")
        ca, cb = (lockstep.TorchGreedy(net, self.dev, a.encoder) for net in (a, b))
        out.mkdir(parents=True, exist_ok=True)
        result: dict = {}
        counted_s = 0.0
        chunk_fps: list[dict] = []
        for mode, size in (("zero", self.base), ("weighted", self.base), ("matches", self.pairs)):
            is_match = mode == "matches"
            env = native.Env((2 if is_match else 8) * min(size, self.chunk), 1,
                             self.table, single_deal=True, encoder=a.encoder)
            env.set_sooli(play_heur=True)
            values, lengths = [], []
            for start in range(0, size, self.chunk):
                n = min(self.chunk, size - start)
                path = out / f"{mode}_{start:06d}.json"
                data = read_json(path)
                provenance = bundle.chunk_provenance(base_hashes, mode, start, n, seeds[mode])
                if data is not None and "provenance" in data:
                    chunk_fp = _check_screen_chunk(
                        path,
                        data,
                        provenance,
                        mode,
                        allow_runtime_change=self.allow_runtime_change,
                    )
                    chunk_fps.append(chunk_fp)
                    counted_s += float(data.get("counted_gpu_seconds", 0.0))
                else:
                    if time.monotonic() >= deadline:
                        return dict(
                            complete=False,
                            counted_gpu_seconds=counted_s,
                            runtime_fingerprints=_unique_fingerprints(chunk_fps),
                            **result,
                        )
                    device.synchronize(self.dev)
                    t0 = time.perf_counter()
                    if is_match:
                        played = matches.play_matches(env, ca, cb, n, provenance["seed"], encoder=a.encoder)
                        data = dict(values=(played["a_wins"] / 2).tolist(), lengths=played["deals"].tolist())
                    else:
                        score = self.visits.duplicate_scores(n, provenance["score_seed"]) if mode == "weighted" else (0, 0)
                        v = lockstep.duplicate_eval(env, ca, cb, n, 3, C.c_uint64(provenance["seed"]),
                                                    a.encoder, score=score)
                        data = dict(values=v.tolist())
                    device.synchronize(self.dev)
                    dt = time.perf_counter() - t0
                    counted_s += dt
                    write_json(
                        path,
                        dict(
                            **data,
                            provenance=provenance,
                            runtime_fingerprint=hashes_with_rt["runtime_fingerprint"],
                            counted_gpu_seconds=dt,
                        ),
                    )
                    chunk_fps.append(hashes_with_rt["runtime_fingerprint"])
                    print(f"{actor.name} {mode} {start + n:,}/{size:,}", flush=True)
                values.extend(data["values"])
                lengths.extend(data.get("lengths", []))
            mean, ci = lockstep.interval(np.asarray(values))
            result[mode] = dict(mean=mean, ci95=ci, n=size)
            if is_match:
                result[mode]["deals_per_match"] = float(np.mean(lengths))
        return dict(
            complete=True,
            counted_gpu_seconds=counted_s,
            runtime_fingerprints=_unique_fingerprints(chunk_fps),
            **result,
        )

    # ------------------------------------------------------------ parity gate
    def _parity_gate(self, student_path: Path, out: Path, until: float | _Deadline) -> dict:
        """Paired 0-0 screen of `student_path` directly against `p4_best` with full provenance."""
        deadline = _wrap_deadline(until, self.stop_flag)
        runtime_fp = configure_runtime(self.dev, tf32=True)
        native.set_offer_model(None)
        hashes = dict(
            actor_sha256=sha256(student_path),
            parent_sha256=sha256(self.p4_best),
            equity_sha256=sha256(EQUITY),
            code_revision=_git_revision(),
            runtime_fingerprint=runtime_fp,
        )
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
        if previous is not None:
            _validate_manifest_with_runtime(
                previous,
                manifest,
                allow_runtime_change=self.allow_runtime_change,
                context=str(manifest_path),
            )
        else:
            write_json(manifest_path, manifest)

        student = arch.load(student_path, self.dev)
        teacher = arch.load(self.p4_best, self.dev)
        if (hashes["actor_sha256"], hashes["parent_sha256"]) != (sha256(student_path), sha256(self.p4_best)):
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
        chunk_fps: list[dict] = []
        for start in range(0, self.parity_base, self.parity_chunk):
            n = min(self.parity_chunk, self.parity_base - start)
            path = out / f"zero_{start:06d}.json"
            data = read_json(path)
            provenance = bundle.chunk_provenance(hashes, "zero", start, n, PARITY_SEED)
            if data is not None and "provenance" in data:
                chunk_fp = _check_screen_chunk(
                    path,
                    data,
                    provenance,
                    "zero",
                    allow_runtime_change=self.allow_runtime_change,
                )
                chunk_fps.append(chunk_fp)
                counted_s += float(data.get("counted_gpu_seconds", 0.0))
            else:
                if time.monotonic() >= deadline:
                    return dict(
                        complete=False,
                        completed_deals=len(values),
                        size=self.parity_base,
                        runtime_fingerprint=runtime_fp,
                        runtime_fingerprints=_unique_fingerprints(chunk_fps, runtime_fp),
                        counted_gpu_seconds=counted_s,
                    )
                device.synchronize(self.dev)
                t0 = time.perf_counter()
                v = lockstep.duplicate_eval(env, ca, cb, n, 3, C.c_uint64(provenance["seed"]),
                                            student.encoder, score=(0, 0))
                device.synchronize(self.dev)
                dt = time.perf_counter() - t0
                counted_s += dt
                data = dict(
                    values=v.tolist(),
                    provenance=provenance,
                    runtime_fingerprint=runtime_fp,
                    counted_gpu_seconds=dt,
                )
                write_json(path, data)
                chunk_fps.append(runtime_fp)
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
            runtime_fingerprint=runtime_fp,
            runtime_fingerprints=_unique_fingerprints(chunk_fps, runtime_fp),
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
                save_minutes=self.save_minutes,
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
            save_steps=10**9,  # time-based Drive saves every save_minutes (default 10 min) + pause + end
            save_minutes=self.save_minutes,
        )

    def _make_distiller(self, arm: str, cfg: arch_distill.Config, distill_dir: Path) -> _BundledDistiller:
        """The distiller for one arm (a hook for bundles that reuse this runner)."""
        return _BundledDistiller(cfg, distill_dir, self.dev, allow_runtime_change=self.allow_runtime_change)

    def distill(
        self,
        arm: str,
        until: float | _Deadline,
        *,
        max_steps: float = math.inf,
        parity_until: float | _Deadline | None = None,
    ) -> dict:
        if arm not in self.arms:
            raise ValueError(f"unknown arm {arm!r}")
        self._ensure_experiment_manifest()
        runtime_fp = configure_runtime(self.dev, tf32=True)
        out = self.root / f"distill_{arm}"
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "result.json"
        existing = read_json(result_path)
        if existing and existing.get("complete"):
            if existing.get("teacher_sha256") != sha256(self.p4_best):
                raise ValueError(f"distill_{arm}: cached teacher_sha256 differs from current P4 best")
            student_dst = out / "student.pt"
            if not student_dst.is_file() or sha256(student_dst) != existing.get("student_sha256"):
                raise ValueError(f"distill_{arm}: student.pt missing or differs from recorded student_sha256")
            gate_manifest = read_json(out / "parity_gate/seed_manifest.json")
            if gate_manifest is None:
                raise ValueError(f"distill_{arm}: missing parity_gate/seed_manifest.json")
            if gate_manifest.get("actor_sha256") != existing.get("student_sha256"):
                raise ValueError(f"distill_{arm}: parity gate manifest actor_sha256 differs from student_sha256")
            if gate_manifest.get("parent_sha256") != sha256(self.p4_best):
                raise ValueError(f"distill_{arm}: parity gate manifest parent_sha256 differs from P4 best")
            eq = self._check_teacher_trajectory_equivalence()
            if not eq["trajectory_match"] or eq["targets_exact_match"] is False:
                raise ValueError(f"distill_{arm}: teacher trajectory/target equivalence failed ({eq})")
            return existing

        if existing:
            prior_fps = _unique_fingerprints(
                existing.get("runtime_fingerprint"),
                existing.get("runtime"),
                existing.get("runtime_fingerprints"),
            )
            for fp in prior_fps:
                check_runtime_fingerprint_compatible(
                    fp,
                    runtime_fp,
                    allow_runtime_change=self.allow_runtime_change,
                    context=f"distill_{arm}/result.json",
                )

        # Compare a new or resumed distillation arm's fingerprint against all completed/started arms
        # BEFORE collecting its first chunk (Case 3, Finding G).
        self._check_distill_runtime_against_existing(arm, runtime_fp)

        deadline = _wrap_deadline(until, self.stop_flag)
        parity_deadline = deadline if parity_until is None else _wrap_deadline(parity_until, self.stop_flag)
        gpu_name = _gpu_name(self.dev)

        cfg = self._distill_config(self.p4_best, self.arms[arm], DISTILL_SEED)
        distill_dir = out / "fit"
        t_wall = time.perf_counter()
        distiller = self._make_distiller(arm, cfg, distill_dir)
        try:
            fit_report = distiller.run(until=deadline, max_steps=max_steps)
        finally:
            native.set_offer_model(None)
        fp_summary = distiller.dataset_summary()
        prior_all_fps = existing.get("runtime_fingerprints") if existing else None

        if not fit_report["complete"]:
            res = dict(
                complete=False,
                arm=arm,
                gpu_name=gpu_name,
                runtime=runtime_fp,
                student_config=arch.model_config(self.arms[arm]),
                teacher_sha256=sha256(self.p4_best),
                **fp_summary,
                distill=fit_report,
                parity_gate=dict(complete=False),
                parity_passed=None,
                status="in_progress",
                paused_by_signal=self.stop_flag.signum if self.stop_flag else None,
                counted_gpu_seconds=float(fit_report["counted_gpu_seconds"]),
                **_accumulate_wall(existing, time.perf_counter() - t_wall),
            )
            res["runtime_fingerprints"] = _unique_fingerprints(prior_all_fps, fp_summary.get("runtime_fingerprints"), runtime_fp)
            write_json(result_path, res)
            return res

        student_src = distill_dir / "student.pt"
        student_dst = out / "student.pt"
        if not student_dst.exists() or sha256(student_dst) != sha256(student_src):
            _copy_atomic(student_src, student_dst)

        gate = self._parity_gate(student_dst, out / "parity_gate", parity_deadline)
        counted = float(fit_report["counted_gpu_seconds"]) + float(gate.get("counted_gpu_seconds", 0.0))
        if not gate["complete"]:
            res = dict(
                complete=False,
                arm=arm,
                gpu_name=gpu_name,
                runtime=runtime_fp,
                student_config=arch.model_config(self.arms[arm]),
                teacher_sha256=sha256(self.p4_best),
                **fp_summary,
                distill=fit_report,
                parity_gate=gate,
                parity_passed=None,
                status="in_progress",
                paused_by_signal=self.stop_flag.signum if self.stop_flag else None,
                counted_gpu_seconds=counted,
                **_accumulate_wall(existing, time.perf_counter() - t_wall),
            )
            res["runtime_fingerprints"] = _unique_fingerprints(
                prior_all_fps, fp_summary.get("runtime_fingerprints"), gate.get("runtime_fingerprints"), runtime_fp
            )
            write_json(result_path, res)
            return res

        student_sha = sha256(student_dst)
        measurements, _ = _safe_measure_actor(
            student_dst, self.dev, games=4 if self.toy else 32, cpu_iters=2 if self.toy else 8, actor_sha256=student_sha
        )
        res = dict(
            complete=True,
            arm=arm,
            gpu_name=gpu_name,
            runtime=runtime_fp,
            student_config=arch.model_config(self.arms[arm]),
            student_sha256=student_sha,
            teacher_sha256=sha256(self.p4_best),
            **fp_summary,
            distill=fit_report,
            parity_gate=gate,
            parity_passed=gate["passed"],
            status=gate["status"],
            measurements=measurements,
            counted_gpu_seconds=counted,
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        res["runtime_fingerprints"] = _unique_fingerprints(
            prior_all_fps, fp_summary.get("runtime_fingerprints"), gate.get("runtime_fingerprints"), runtime_fp
        )
        write_json(result_path, res)
        eq = self._check_teacher_trajectory_equivalence()
        if not eq["trajectory_match"] or eq["targets_exact_match"] is False:
            raise ValueError(f"distill_{arm}: teacher trajectory/target equivalence failed ({eq})")
        return res

    # ------------------------------------------------------------------ VRPO
    def _vrpo_config(self, arm: str, student_path: Path) -> vrpo_gpu.Config:
        p4_state_path, _ = self._resolve_p4_state()
        cfg = vrpo_gpu.Config(
            init=str(student_path),
            critic_init=str(p4_state_path),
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
            warmup_min=0,
            warmup_max=0,
            save_minutes=math.inf,
            milestone_every=0,
        )
        if self.toy:
            cfg.critic_width, cfg.critic_blocks, cfg.critic_epochs, cfg.actor_epochs = 16, 1, 1, 1
        return cfg

    def _eval_actor_path(self, out: Path, iteration: int) -> Path:
        return out / "evaluations" / f"actor_{iteration:06d}.pt"

    def _vrpo_inputs_record(
        self,
        arm: str,
        student_path: Path,
        cfg: vrpo_gpu.Config,
        *,
        p4_state_info: dict | None = None,
    ) -> dict:
        if p4_state_info is None:
            _, p4_state_info = self._resolve_p4_state()
        return dict(
            arm=arm,
            gpu_name=_gpu_name(self.dev),
            runtime_fingerprint=runtime_fingerprint(self.dev),
            actor_config=arch.model_config(self.arms[arm]),
            student_sha256=sha256(student_path),
            p4_state_sha256=p4_state_info["sha256"],
            p4_state_iteration=p4_state_info["iteration"],
            parent_sha256=sha256(self.parent),
            offer_sha256=sha256(self.offer_model) if self.offer_model else None,
            equity_sha256=sha256(EQUITY),
            visits_sha256=sha256(bundle.VISITS),
            vrpo_budget_seconds=self.vrpo_budget_seconds,
            code_revision=_git_revision(),
            recipe=_vrpo_recipe(cfg),
        )

    def _verify_parity_authorized_student(self, arm: str, distill_res: dict, student_path: Path) -> None:
        """Ensure the live student.pt hash matches the parity-approved student and parity manifest (Findings 4 & 13)."""
        recorded_student = distill_res.get("student_sha256")
        if not recorded_student:
            raise ValueError(f"distill_{arm}/result.json is missing student_sha256")
        if not student_path.is_file():
            raise FileNotFoundError(student_path)
        live_hash = sha256(student_path)
        if live_hash != recorded_student:
            raise ValueError(
                f"vrpo_{arm}: live student.pt ({live_hash}) differs from parity-approved student_sha256 ({recorded_student})"
            )
        gate_manifest_path = self.root / f"distill_{arm}/parity_gate/seed_manifest.json"
        gate_manifest = read_json(gate_manifest_path)
        if gate_manifest is None:
            raise ValueError(
                f"vrpo_{arm}: missing {gate_manifest_path}; refusing to start VRPO without independent parity manifest"
            )
        if gate_manifest.get("actor_sha256") != live_hash:
            raise ValueError(f"vrpo_{arm}: student.pt hash differs from parity_gate/seed_manifest.json")
        if gate_manifest.get("parent_sha256") != sha256(self.p4_best):
            raise ValueError(f"vrpo_{arm}: parity gate P4 hash differs from current P4 best")
        if gate_manifest.get("equity_sha256") != sha256(EQUITY):
            raise ValueError(f"vrpo_{arm}: parity gate equity_sha256 differs from current equity table")
        if gate_manifest.get("code_revision") != _git_revision():
            raise ValueError(f"vrpo_{arm}: parity gate code_revision differs from current checkout")

    def _validate_vrpo_inputs(
        self,
        arm: str,
        saved_inputs: dict | None,
        expected_inputs: dict,
        *,
        allow_gpu_mismatch: bool = False,
    ) -> None:
        if saved_inputs is None:
            raise ValueError(f"vrpo_{arm}: missing inputs.json")
        ignored = {"gpu_name", "runtime_fingerprint"}
        diffs = [
            k
            for k in sorted(set(saved_inputs) | set(expected_inputs))
            if k not in ignored and saved_inputs.get(k) != expected_inputs.get(k)
        ]
        if diffs:
            raise ValueError(f"vrpo_{arm}: inputs differ from saved run ({', '.join(diffs)})")
        if not allow_gpu_mismatch:
            if saved_inputs.get("gpu_name") != expected_inputs.get("gpu_name"):
                raise ValueError(
                    f"vrpo_{arm}: inputs differ from saved run (gpu_name: "
                    f"{saved_inputs.get('gpu_name')!r} != {expected_inputs.get('gpu_name')!r})"
                )
            check_runtime_fingerprint_compatible(
                saved_inputs.get("runtime_fingerprint"),
                expected_inputs.get("runtime_fingerprint"),
                allow_runtime_change=self.allow_runtime_change,
                context=f"vrpo_{arm}/inputs.json",
            )

    def _open_vrpo(
        self,
        arm: str,
        student_path: Path,
        out: Path,
        *,
        p4_state: tuple[Path, dict] | None = None,
        runtime_fp: dict | None = None,
    ) -> _BundledVRPOLearner:
        p4_state_path, p4_state_info = p4_state if p4_state is not None else self._resolve_p4_state()
        cfg = self._vrpo_config(arm, student_path)
        inputs_path = out / "inputs.json"
        hashes = self._vrpo_inputs_record(arm, student_path, cfg, p4_state_info=p4_state_info)
        if runtime_fp is not None:
            hashes["runtime_fingerprint"] = dict(runtime_fp)
        saved_inputs = read_json(inputs_path)
        if saved_inputs is not None:
            self._validate_vrpo_inputs(arm, saved_inputs, hashes, allow_gpu_mismatch=False)
        else:
            write_json(inputs_path, hashes)
        try:
            learner = _BundledVRPOLearner(
                cfg,
                out,
                self.dev,
                runtime_fp=hashes["runtime_fingerprint"],
                allow_runtime_change=self.allow_runtime_change,
            )
        except Exception:
            native.set_offer_model(None)
            raise
        if learner.iteration == 0 and sha256(p4_state_path) != p4_state_info["sha256"]:
            raise ValueError(f"{p4_state_path}: P4 training state changed while initializing vrpo_{arm}")
        # Drop any orphaned evaluation actors written after the last committed checkpoint.
        eval_dir = out / "evaluations"
        if eval_dir.is_dir():
            for path in eval_dir.glob("actor_*.pt"):
                if int(path.stem.removeprefix("actor_")) > learner.iteration:
                    path.unlink()
        eq_actor = out / "equal_iter_actor.pt"
        if eq_actor.is_file() and (_checkpoint_iteration(eq_actor) or 0) > learner.iteration:
            eq_actor.unlink()
        return learner

    def _vrpo_budget_status(self, vrpo_res: dict | None, fit: dict | None) -> str:
        """Classify an arm's VRPO budget status as completed_budget, guard_stopped, or incomplete (Finding A)."""
        if not vrpo_res or not vrpo_res.get("complete") or vrpo_res.get("skipped") or fit is None:
            return "incomplete"
        counted = float(fit.get("counted_gpu_seconds", 0.0))
        budget = float(fit.get("budget_seconds", self.vrpo_budget_seconds))
        toy_proxy = self.toy and fit.get("stop") == "toy iteration limit"
        if counted >= budget or toy_proxy:
            return "completed_budget"
        if fit.get("stopped_by_guard"):
            return "guard_stopped"
        return "incomplete"

    def _verify_vrpo_complete_eligibility(self, arm: str, vrpo_res: dict, fit: dict | None) -> None:
        """Enforce Finding 1: under-budget arms (other than guard stops) must never be screened."""
        if not vrpo_res or not vrpo_res.get("complete"):
            raise RuntimeError(f"finish vrpo_{arm} before running screen")
        if fit is None:
            raise RuntimeError(f"vrpo_{arm} is missing fit.json")
        status = self._vrpo_budget_status(vrpo_res, fit)
        if status == "incomplete":
            counted = float(fit.get("counted_gpu_seconds", 0.0))
            budget = float(fit.get("budget_seconds", self.vrpo_budget_seconds))
            raise RuntimeError(
                f"vrpo_{arm} ended under budget ({counted:.1f}s < {budget:.1f}s) without the guard "
                f"(stop={fit.get('stop')!r}) and must not be screened"
            )

    def vrpo(
        self,
        arm: str,
        until: float | _Deadline,
        *,
        max_iters: int | None = None,
        iteration_limit: int | None = None,
        allow_export_gpu_mismatch: bool | None = None,
    ) -> dict:
        if arm not in ARM_NAMES:
            raise ValueError(f"unknown arm {arm!r}")
        p4_state = self._resolve_p4_state()
        _, p4_state_info = p4_state
        self._ensure_experiment_manifest()
        runtime_fp = configure_runtime(self.dev, tf32=True)
        gpu_name = _gpu_name(self.dev)
        out = self.root / f"vrpo_{arm}"
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "result.json"

        distill_res = read_json(self.root / f"distill_{arm}/result.json")
        if not distill_res or not distill_res.get("complete"):
            raise RuntimeError(f"finish distill_{arm} before running vrpo_{arm}")

        existing = read_json(result_path)
        if not distill_res.get("parity_passed"):
            if existing and existing.get("complete") and existing.get("skipped"):
                return existing
            res = dict(
                complete=True,
                arm=arm,
                gpu_name=gpu_name,
                runtime_fingerprint=runtime_fp,
                skipped=True,
                status="distillation failure",
                reason="parity gate failed; arm stopped before VRPO",
                counted_gpu_seconds=0.0,
                wall_seconds=0.0,
                cumulative_wall_seconds=0.0,
                invocations=1,
            )
            write_json(result_path, res)
            return res

        student_path = self.root / f"distill_{arm}/student.pt"
        self._verify_parity_authorized_student(arm, distill_res, student_path)

        fit_path = out / "fit.json"
        fit = read_json(fit_path)
        allow_mismatch = bool(
            self.allow_export_gpu_mismatch if allow_export_gpu_mismatch is None else allow_export_gpu_mismatch
        )
        # Findings E & G (Case 2): compare current GPU and full runtime fingerprint against every
        # completed or started VRPO arm BEFORE opening, resuming, or taking the fit-only export path.
        allow_fit_only_mismatch = bool(allow_mismatch and fit is not None)
        self._check_vrpo_gpu_consistency(
            current_arm=arm,
            require_gpu=gpu_name,
            allow_current_mismatch=allow_fit_only_mismatch,
        )
        self._check_vrpo_runtime_consistency(
            current_arm=arm,
            require_runtime=runtime_fp,
            allow_current_mismatch=allow_fit_only_mismatch,
        )

        if existing and existing.get("complete"):
            if existing.get("skipped"):
                raise ValueError(f"vrpo_{arm}: cached result is marked skipped but distill_{arm} passed parity")
            cfg = self._vrpo_config(arm, student_path)
            expected_inputs = self._vrpo_inputs_record(arm, student_path, cfg, p4_state_info=p4_state_info)
            saved_inputs = read_json(out / "inputs.json")
            self._validate_vrpo_inputs(
                arm, saved_inputs, expected_inputs, allow_gpu_mismatch=allow_fit_only_mismatch
            )
            self._verify_vrpo_complete_eligibility(arm, existing, fit)
            best_actor = out / "best_actor.pt"
            if not best_actor.is_file() or sha256(best_actor) != existing.get("best_actor_sha256"):
                raise ValueError(f"vrpo_{arm}: best_actor.pt differs from recorded best_actor_sha256")
            return existing

        deadline = _wrap_deadline(until, self.stop_flag)
        a0_fit = read_json(self.root / "vrpo_a0/fit.json")
        a0_iterations = a0_fit["iterations"] if (a0_fit and arm != "a0") else None

        hard_iter_limit = iteration_limit if iteration_limit is not None else (self.toy_vrpo_iters if self.toy else math.inf)
        t_wall = time.perf_counter()

        if fit is None:
            learner = self._open_vrpo(arm, student_path, out, p4_state=p4_state, runtime_fp=runtime_fp)
            saved_inputs = read_json(out / "inputs.json")
            train_fps = _unique_fingerprints(
                (saved_inputs or {}).get("runtime_fingerprint"),
                (existing or {}).get("runtime_fingerprint"),
                (existing or {}).get("runtime_fingerprints"),
                getattr(learner, "runtime_fingerprints", None),
                runtime_fp,
            )
            iters_this_call = 0
            last_save_at = time.monotonic()
            dirty = False
            try:
                while (
                    learner.counted_gpu_seconds < self.vrpo_budget_seconds
                    and learner.iteration < hard_iter_limit
                    and not learner.stopped
                    and time.monotonic() < deadline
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
                    dirty = True
                    # Time-based Drive checkpoint writes (every 10 minutes by default; Finding 14).
                    if time.monotonic() - last_save_at >= self.save_minutes * 60.0:
                        learner.save()
                        last_save_at = time.monotonic()
                        dirty = False
                    iters_this_call += 1
                    print(
                        f"[{arm}] {vrpo_gpu.brief(row)} | counted_gpu={learner.counted_gpu_seconds:.1f}s/"
                        f"{self.vrpo_budget_seconds:.0f}s",
                        flush=True,
                    )
            finally:
                native.set_offer_model(None)

            # Finding 1: only reaching the counted budget (or toy default proxy) or the three-eval guard completes an arm.
            guard_stopped = bool(learner.stopped)
            guard_detail = learner.stopped or None
            reached_budget = (
                learner.counted_gpu_seconds >= self.vrpo_budget_seconds
                or (self.toy and iteration_limit is None and learner.iteration >= self.toy_vrpo_iters)
            )
            budget_done = reached_budget or guard_stopped
            if not budget_done:
                if dirty:
                    learner.save()
                ended_by_iter_limit = learner.iteration >= hard_iter_limit
                res = dict(
                    complete=False,
                    arm=arm,
                    gpu_name=gpu_name,
                    runtime_fingerprint=runtime_fp,
                    runtime_fingerprints=train_fps,
                    skipped=False,
                    status="incomplete" if ended_by_iter_limit else "in_progress",
                    reason=(
                        "iteration limit reached before counted budget"
                        if ended_by_iter_limit
                        else ("paused by signal" if self.stop_flag else "paused at wall/step limit")
                    ),
                    paused_by_signal=self.stop_flag.signum if self.stop_flag else None,
                    iterations=learner.iteration,
                    actor_iterations=learner.actor_iters,
                    counted_gpu_seconds=float(learner.counted_gpu_seconds),
                    budget_seconds=self.vrpo_budget_seconds,
                    **_accumulate_wall(existing, time.perf_counter() - t_wall),
                )
                write_json(result_path, res)
                return res

            if learner.warm:
                if dirty:
                    learner.save()
                raise RuntimeError(f"vrpo_{arm} reached its budget before finishing critic warm-up")

            # Finding F: save the budget-reaching learner state BEFORE starting any extra terminal monitor,
            # so a deadline or signal cannot lose the final iteration and resume can finish the terminal monitor.
            if dirty:
                learner.save()
                dirty = False

            # Finding 3: always run one monitor evaluation at the end of the counted budget
            # so the terminal actor is a candidate under P4's best-monitor rule.
            terminal_eval_ran = False
            last_row_has_eval = (
                learner.last_row is not None
                and learner.last_row.get("iteration") == learner.iteration
                and "eval" in learner.last_row
            )
            if not last_row_has_eval:
                if time.monotonic() >= deadline:
                    res = dict(
                        complete=False,
                        arm=arm,
                        gpu_name=gpu_name,
                        runtime_fingerprint=runtime_fp,
                        runtime_fingerprints=train_fps,
                        skipped=False,
                        status="in_progress",
                        reason=(
                            "paused by signal before terminal monitor evaluation"
                            if self.stop_flag
                            else "paused at deadline before terminal monitor evaluation"
                        ),
                        pending_terminal_eval=True,
                        paused_by_signal=self.stop_flag.signum if self.stop_flag else None,
                        iterations=learner.iteration,
                        actor_iterations=learner.actor_iters,
                        counted_gpu_seconds=float(learner.counted_gpu_seconds),
                        budget_seconds=self.vrpo_budget_seconds,
                        **_accumulate_wall(existing, time.perf_counter() - t_wall),
                    )
                    write_json(result_path, res)
                    return res
                term_row = (
                    dict(learner.last_row)
                    if (learner.last_row is not None and learner.last_row.get("iteration") == learner.iteration)
                    else dict(iteration=learner.iteration)
                )
                try:
                    learner._judge(term_row)
                finally:
                    native.set_offer_model(None)
                term_row["terminal_eval"] = True
                learner.last_row = term_row
                learner._repair_log()
                terminal_eval_ran = True
                dirty = True
            term_eval_path = self._eval_actor_path(out, learner.iteration)
            if terminal_eval_ran or not term_eval_path.is_file():
                checkpoint.atomic_save(
                    dict(
                        config=learner.actor.config,
                        state=_cpu_state_dict(learner.actor),
                        iteration=learner.iteration,
                        eval=learner.last_row["eval"],
                        counted_gpu_seconds=learner.counted_gpu_seconds,
                    ),
                    term_eval_path,
                )

            if learner.best["iteration"] is None:
                raise RuntimeError(f"vrpo_{arm} finished without a monitor evaluation")

            # Always commit final checkpoint (if modified by terminal eval) and exports at budget end (Finding 14).
            if dirty:
                learner.save()
                dirty = False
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

            if guard_stopped:
                stop_reason = f"stopped by guard at {learner.counted_gpu_seconds:.1f} counted s"
            elif learner.counted_gpu_seconds >= self.vrpo_budget_seconds:
                stop_reason = "counted_gpu_seconds budget"
            else:
                stop_reason = "toy iteration limit"

            selected_path = self._eval_actor_path(out, learner.best["iteration"])
            best_actor = out / "best_actor.pt"
            _copy_atomic(selected_path, best_actor)
            selected_sha = sha256(best_actor)
            budget_delta = float(learner.counted_gpu_seconds) - self.vrpo_budget_seconds

            fit = dict(
                arm=arm,
                gpu_name=gpu_name,
                runtime_fingerprint=runtime_fp,
                runtime_fingerprints=train_fps,
                p4_state_sha256=p4_state_info["sha256"],
                p4_state_iteration=p4_state_info["iteration"],
                actor_config=learner.actor.config,
                iterations=learner.iteration,
                actor_iterations=learner.actor_iters,
                seconds=float(learner.seconds),
                counted_gpu_seconds=float(learner.counted_gpu_seconds),
                budget_seconds=self.vrpo_budget_seconds,
                budget_delta_seconds=round(budget_delta, 2),
                overshoot_seconds=round(max(0.0, budget_delta), 2),
                best=dict(learner.best),
                selected_iteration=int(learner.best["iteration"]),
                selected_checkpoint_sha256=selected_sha,
                terminal_eval_ran=terminal_eval_ran,
                a0_iterations=a0_iterations if arm != "a0" else learner.iteration,
                reached_a0_iterations=bool(
                    arm == "a0" or (a0_iterations is not None and learner.iteration >= a0_iterations)
                ),
                stopped_by_guard=guard_stopped,
                stop=stop_reason,
                guard_detail=guard_detail,
            )
            write_json(fit_path, fit)
            del learner
            recorded_gpu = gpu_name
            recorded_rt = runtime_fp
            recorded_train_fps = train_fps
        else:
            # Fit-only recovery path: validate saved inputs, compare against the saved training
            # fingerprint, and keep the export fingerprint separately (Finding E & Case 2).
            cfg = self._vrpo_config(arm, student_path)
            expected_inputs = self._vrpo_inputs_record(arm, student_path, cfg, p4_state_info=p4_state_info)
            saved_inputs = read_json(out / "inputs.json")
            self._validate_vrpo_inputs(
                arm, saved_inputs, expected_inputs, allow_gpu_mismatch=allow_fit_only_mismatch
            )
            recorded_gpu = fit.get("gpu_name") or (saved_inputs or {}).get("gpu_name")
            if not recorded_gpu:
                raise ValueError(f"vrpo_{arm}: fit.json and inputs.json are missing recorded gpu_name")
            if recorded_gpu != gpu_name and not allow_fit_only_mismatch:
                raise ValueError(
                    f"vrpo_{arm}: current GPU {gpu_name!r} differs from recorded VRPO GPU {recorded_gpu!r}"
                )
            recorded_rt = fit.get("runtime_fingerprint") or (saved_inputs or {}).get("runtime_fingerprint")
            if not isinstance(recorded_rt, dict) or not recorded_rt:
                raise ValueError(f"vrpo_{arm}: fit.json and inputs.json are missing recorded runtime_fingerprint")
            if (
                isinstance(fit.get("runtime_fingerprint"), dict)
                and isinstance((saved_inputs or {}).get("runtime_fingerprint"), dict)
            ):
                check_runtime_fingerprint_compatible(
                    saved_inputs["runtime_fingerprint"],
                    fit["runtime_fingerprint"],
                    allow_runtime_change=self.allow_runtime_change,
                    context=f"vrpo_{arm} inputs.json vs fit.json",
                )
            recorded_train_fps = _unique_fingerprints(
                (saved_inputs or {}).get("runtime_fingerprint"),
                fit.get("runtime_fingerprint"),
                fit.get("runtime_fingerprints"),
            )
            if not allow_fit_only_mismatch:
                for fp in recorded_train_fps:
                    check_runtime_fingerprint_compatible(
                        fp,
                        runtime_fp,
                        allow_runtime_change=self.allow_runtime_change,
                        context=f"vrpo_{arm} fit-only recovery",
                    )

        # Rebuild best_actor.pt atomically from the committed monitor evaluation checkpoint.
        selected = self._eval_actor_path(out, fit["best"]["iteration"])
        best_actor = out / "best_actor.pt"
        if not best_actor.exists() or sha256(best_actor) != sha256(selected):
            _copy_atomic(selected, best_actor)
        selected_sha = sha256(best_actor)
        if fit.get("selected_checkpoint_sha256") and fit["selected_checkpoint_sha256"] != selected_sha:
            raise ValueError(f"vrpo_{arm}: selected checkpoint hash changed after fit completed")

        extra_gpu_fields = {}
        if recorded_gpu != gpu_name:
            extra_gpu_fields["export_gpu_name"] = gpu_name
            extra_gpu_fields["gpu_names"] = [recorded_gpu, gpu_name]
        if recorded_rt != runtime_fp:
            extra_gpu_fields["export_runtime_fingerprint"] = runtime_fp

        res = dict(
            complete=True,
            arm=arm,
            gpu_name=recorded_gpu,
            runtime_fingerprint=recorded_rt,
            runtime_fingerprints=recorded_train_fps,
            **extra_gpu_fields,
            skipped=False,
            status=fit["stop"] if fit.get("stopped_by_guard") else "complete",
            stop=fit["stop"],
            stopped_by_guard=bool(fit.get("stopped_by_guard")),
            overshoot_seconds=fit.get("overshoot_seconds", 0.0),
            fit=fit,
            selected_checkpoint_sha256=selected_sha,
            best_actor_sha256=selected_sha,
            counted_gpu_seconds=float(fit["counted_gpu_seconds"]),
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(result_path, res)
        return res

    # ---------------------------------------------------------------- screen
    def _collect_screen_actors(
        self,
        *,
        compare_runtime: dict | None = None,
        compare_context: str = "screen",
    ) -> tuple[dict[str, Path], dict[str, str], dict[str, dict], dict[str, str], dict[str, dict]]:
        actors: dict[str, Path] = {"p4": self.p4_best}
        skipped_arms: dict[str, str] = {}
        arm_metadata: dict[str, dict] = {}
        vrpo_gpus = self._check_vrpo_gpu_consistency()
        vrpo_runtimes = self._check_vrpo_runtime_consistency(
            compare_runtime=compare_runtime,
            compare_context=compare_context,
        )
        for arm in ARM_NAMES:
            vrpo_res = read_json(self.root / f"vrpo_{arm}/result.json")
            if not vrpo_res or not vrpo_res.get("complete"):
                raise RuntimeError(f"finish vrpo_{arm} before running screen")
            if vrpo_res.get("skipped"):
                skipped_arms[arm] = vrpo_res.get("status", "distillation failure")
                continue
            fit = read_json(self.root / f"vrpo_{arm}/fit.json")
            self._verify_vrpo_complete_eligibility(arm, vrpo_res, fit)
            actor = self.root / f"vrpo_{arm}/best_actor.pt"
            selected = self._eval_actor_path(self.root / f"vrpo_{arm}", fit["best"]["iteration"])
            actor_sha = sha256(actor)
            if actor_sha != sha256(selected):
                raise ValueError(f"vrpo_{arm} best_actor.pt differs from its selected monitor checkpoint")
            recorded_sha = vrpo_res.get("selected_checkpoint_sha256") or vrpo_res.get("best_actor_sha256")
            if recorded_sha and actor_sha != recorded_sha:
                raise ValueError(f"vrpo_{arm} best_actor.pt differs from vrpo_{arm}/result.json selected_checkpoint_sha256")
            if fit.get("selected_checkpoint_sha256") and actor_sha != fit["selected_checkpoint_sha256"]:
                raise ValueError(f"vrpo_{arm} best_actor.pt differs from vrpo_{arm}/fit.json selected_checkpoint_sha256")
            actors[arm] = actor
            arm_metadata[arm] = dict(
                selected_checkpoint_sha256=actor_sha,
                selected_iteration=int(fit["best"]["iteration"]),
                stop=fit.get("stop"),
                stopped_by_guard=bool(fit.get("stopped_by_guard")),
                counted_gpu_seconds=float(fit["counted_gpu_seconds"]),
                overshoot_seconds=float(fit.get("overshoot_seconds", 0.0)),
                gpu_name=vrpo_gpus.get(arm),
                runtime_fingerprint=vrpo_runtimes.get(arm),
            )
        return actors, skipped_arms, arm_metadata, vrpo_gpus, vrpo_runtimes

    def screen(self, until: float | _Deadline) -> dict:
        self._ensure_experiment_manifest()
        eq = self._check_teacher_trajectory_equivalence()
        if not eq["trajectory_match"] or eq["targets_exact_match"] is False:
            raise ValueError(f"screen: teacher trajectory/target equivalence failed ({eq})")
        runtime_fp = configure_runtime(self.dev, tf32=True)
        gpu_name = _gpu_name(self.dev)
        out = self.root / "screen"
        result_path = out / "result.json"
        existing = read_json(result_path)

        actors, skipped_arms, arm_metadata, vrpo_gpus, vrpo_runtimes = self._collect_screen_actors(
            compare_runtime=runtime_fp,
            compare_context="screen",
        )
        out.mkdir(parents=True, exist_ok=True)
        extra_hashes = dict(
            equity_sha256=sha256(EQUITY),
            visits_sha256=sha256(bundle.VISITS),
            code_revision=_git_revision(),
            runtime_fingerprint=runtime_fp,
        )
        manifest = dict(
            seeds=SCREEN_SEEDS,
            sizes=dict(zero=self.base, weighted=self.base, matches=self.pairs),
            chunk=self.chunk,
            parent_sha256=sha256(self.parent),
            **extra_hashes,
            actors={name: sha256(path) for name, path in actors.items()},
        )
        manifest_path = out / "seed_manifest.json"
        previous = read_json(manifest_path)
        if previous is not None:
            _validate_manifest_with_runtime(
                previous,
                manifest,
                allow_runtime_change=self.allow_runtime_change,
                context="screen/seed_manifest.json",
            )
            self._check_vrpo_runtime_consistency(
                compare_runtime=previous.get("runtime_fingerprint"),
                compare_context="screen/seed_manifest.json",
            )
        else:
            write_json(manifest_path, manifest)

        if existing and existing.get("complete"):
            return existing

        deadline = _wrap_deadline(until, self.stop_flag)
        t_wall = time.perf_counter()
        screens = {}
        for name, actor_path in actors.items():
            screens[name] = self._screen_actor(
                actor_path, out / name, deadline, seeds=SCREEN_SEEDS, extra_hashes=extra_hashes
            )

        chunks_complete = all(s["complete"] for s in screens.values())
        measurements = None
        meas_counted = 0.0
        measurements_complete = False
        if chunks_complete:
            meas_path = out / "measurements.json"
            cached = read_json(meas_path) or {}
            measurements = dict(cached)
            measurements_complete = True
            for name, actor_path in actors.items():
                digest = manifest["actors"][name]
                cached_entry = measurements.get(name)
                if (
                    isinstance(cached_entry, dict)
                    and cached_entry.get("actor_sha256") == digest
                    and cached_entry.get("status", "ok") == "ok"
                ):
                    meas_counted += float(cached_entry.get("counted_gpu_seconds", 0.0))
                else:
                    if deadline.expired():
                        measurements_complete = False
                        break
                    m, dt_m = _safe_measure_actor(
                        actor_path,
                        self.dev,
                        games=4 if self.toy else 32,
                        cpu_iters=2 if self.toy else 8,
                        actor_sha256=digest,
                    )
                    measurements[name] = m
                    meas_counted += dt_m
                    # Finding I: write each actor's measurement durably as it completes.
                    write_json(meas_path, measurements)

        complete = chunks_complete and measurements_complete
        screen_fps = _unique_fingerprints(
            (previous or {}).get("runtime_fingerprint"),
            (existing or {}).get("runtime_fingerprint"),
            (existing or {}).get("runtime_fingerprints"),
            *[s.get("runtime_fingerprints") for s in screens.values()],
            runtime_fp,
        )
        counted = sum(float(s.get("counted_gpu_seconds", 0.0)) for s in screens.values()) + meas_counted
        res = dict(
            complete=complete,
            status="complete" if complete else "in_progress",
            gpu_name=gpu_name,
            runtime_fingerprint=runtime_fp,
            runtime_fingerprints=screen_fps,
            vrpo_gpu_names=vrpo_gpus,
            vrpo_runtime_fingerprints=vrpo_runtimes,
            arms=list(actors.keys()),
            selected_checkpoints=dict(manifest["actors"]),
            arm_metadata=arm_metadata,
            skipped_arms=skipped_arms,
            screens=screens,
            measurements=measurements,
            paused_by_signal=self.stop_flag.signum if (not complete and self.stop_flag) else None,
            counted_gpu_seconds=counted,
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(result_path, res)
        return res

    # ---------------------------------------------------------------- decide
    def decide(
        self,
        until: float | _Deadline | None = None,
        *,
        allow_other_gpu: bool = False,
    ) -> dict:
        self._ensure_experiment_manifest()
        eq = self._check_teacher_trajectory_equivalence()
        if not eq["trajectory_match"] or eq["targets_exact_match"] is False:
            raise ValueError(f"decide: teacher trajectory/target equivalence failed ({eq})")
        runtime_fp = configure_runtime(self.dev, tf32=True)
        t_wall = time.perf_counter()
        gpu_name = _gpu_name(self.dev)
        screen_dir = self.root / "screen"
        screen_res = read_json(screen_dir / "result.json")
        if not screen_res or not screen_res.get("complete"):
            raise RuntimeError("finish screen before running decide")
        manifest_path = screen_dir / "seed_manifest.json"
        manifest = read_json(manifest_path)
        if manifest is None:
            raise FileNotFoundError(manifest_path)

        # Finding C & Case 2: validate screen manifest arms, settings, VRPO runtimes, and actor digests
        # against the expected configuration and committed VRPO selections.
        actors, skipped_arms, arm_metadata, vrpo_gpus, vrpo_runtimes = self._collect_screen_actors()
        expected_actors = {name: sha256(path) for name, path in actors.items()}
        for arm in ARM_NAMES:
            if arm in actors:
                v_res = read_json(self.root / f"vrpo_{arm}/result.json")
                rec_sha = (v_res or {}).get("selected_checkpoint_sha256")
                if not rec_sha or rec_sha != expected_actors[arm]:
                    raise ValueError(
                        f"decide: vrpo_{arm} selected_checkpoint_sha256 ({rec_sha}) differs from screen actor"
                    )
        expected_manifest_core = dict(
            seeds=SCREEN_SEEDS,
            sizes=dict(zero=self.base, weighted=self.base, matches=self.pairs),
            chunk=self.chunk,
            parent_sha256=sha256(self.parent),
            equity_sha256=sha256(EQUITY),
            visits_sha256=sha256(bundle.VISITS),
            code_revision=_git_revision(),
            actors=expected_actors,
        )
        for key, expected_val in expected_manifest_core.items():
            if manifest.get(key) != expected_val:
                raise ValueError(f"decide: screen/seed_manifest.json {key!r} differs from expected/committed values")
        if not isinstance(manifest.get("runtime_fingerprint"), dict) or not manifest["runtime_fingerprint"]:
            raise ValueError("decide: screen/seed_manifest.json is missing runtime_fingerprint")
        self._check_vrpo_runtime_consistency(
            compare_runtime=manifest["runtime_fingerprint"],
            compare_context="decide: screen/seed_manifest.json",
        )

        values_by_arm = load_screen_values(
            screen_dir, manifest, allow_runtime_change=self.allow_runtime_change
        )
        distill_status = {}
        vrpo_stops = {}
        budget_status = {}
        for arm in ARM_NAMES:
            d = read_json(self.root / f"distill_{arm}/result.json")
            distill_status[arm] = d.get("status", "unknown") if d else "missing"
            v = read_json(self.root / f"vrpo_{arm}/result.json")
            fit = read_json(self.root / f"vrpo_{arm}/fit.json")
            budget_status[arm] = self._vrpo_budget_status(v, fit)
            if v and not v.get("skipped"):
                vrpo_stops[arm] = dict(
                    stop=v.get("stop"),
                    stopped_by_guard=bool(v.get("stopped_by_guard")),
                    budget_status=budget_status[arm],
                    counted_gpu_seconds=v.get("counted_gpu_seconds"),
                    overshoot_seconds=v.get("overshoot_seconds"),
                    selected_checkpoint_sha256=v.get("selected_checkpoint_sha256") or v.get("best_actor_sha256"),
                )

        # Finding F (Case 1): compute and write `decide/result.json` from screen results ONLY,
        # BEFORE any monitor-log read, checkpoint hashing, or cache read for the supplemental report.
        decision = apply_decision_rules(
            values_by_arm,
            distill_status=distill_status,
            budget_status=budget_status,
        )
        winner = decision["winner"]
        winner_sha = manifest["actors"][winner] if winner is not None else None
        out = self.root / "decide"
        out.mkdir(parents=True, exist_ok=True)
        existing = read_json(out / "result.json")
        # The runtime inventory is audit-only (the gating runtimes were checked above). It is listed only
        # after the formal decision is on disk, so neither an error nor an interruption while listing it
        # can leave the decision unwritten.
        rt_info = dict(fingerprints=None, runtime_changed=None, runtime_warning="runtime inventory pending")

        decision.update(
            gpu_name=gpu_name,
            runtime_fingerprint=runtime_fp,
            runtime_fingerprints=rt_info["fingerprints"],
            runtime_changed=rt_info["runtime_changed"],
            runtime_warning=rt_info["runtime_warning"],
            vrpo_gpu_names=vrpo_gpus,
            vrpo_runtime_fingerprints=vrpo_runtimes,
            vrpo_stops=vrpo_stops,
            p4_sha256=manifest["actors"]["p4"],
            parent_sha256=manifest["parent_sha256"],
            screened_actors=dict(manifest["actors"]),
            winner_sha256=winner_sha,
            selected_checkpoint_sha256=winner_sha,
            screen_manifest_sha256=sha256(manifest_path),
            equal_iteration=dict(complete=False, status="pending", needs_checkpoint_eval=False, eval_seconds=0.0),
            counted_gpu_seconds=0.0,
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(out / "result.json", decision)

        # Supplemental equal-iteration report (offline pass + optional checkpoint evaluation) and
        # supplemental runtime-provenance scan run AFTER the formal decision is durably written,
        # wrapped so any error only marks the supplemental report incomplete.
        eval_base = 8 if self.toy else 2048
        eval_chunk = 4 if self.toy else 256
        try:
            offline_eq = build_equal_iteration_report(
                self.root,
                parent=self.parent,
                eval_base=eval_base,
                eval_chunk=eval_chunk,
                allow_runtime_change=self.allow_runtime_change,
            )
            if offline_eq.get("needs_checkpoint_eval"):
                # Finding F: apply GPU policy to any decide path that launches full-size inference.
                if not self.toy:
                    check_gpu_policy(self.dev, allow_other_gpu=allow_other_gpu, require_bf16=True)
                deadline = _wrap_deadline(math.inf if until is None else until, self.stop_flag)
                eq_report = build_equal_iteration_report(
                    self.root,
                    parent=self.parent,
                    dev=self.dev,
                    eval_base=eval_base,
                    eval_chunk=eval_chunk,
                    until=deadline,
                    stop_flag=self.stop_flag,
                    allow_runtime_change=self.allow_runtime_change,
                )
            else:
                eq_report = offline_eq
        except Exception as exc:
            eq_report = dict(
                complete=False,
                status="error",
                needs_checkpoint_eval=False,
                error=f"{type(exc).__name__}: {exc}",
                eval_seconds=0.0,
            )
        # Separate handler: an inventory failure must not discard a completed equal-iteration report.
        try:
            rt_info = collect_runtime_fingerprints(
                self.root,
                extra_entries=[("decide", runtime_fp)],
                include_supplemental=True,
            )
        except Exception as exc:
            rt_info = dict(
                rt_info,
                runtime_warning=f"supplemental runtime inventory failed: {type(exc).__name__}: {exc}",
            )

        decision.update(
            runtime_fingerprints=rt_info["fingerprints"],
            runtime_changed=rt_info["runtime_changed"],
            runtime_warning=rt_info["runtime_warning"],
            equal_iteration=eq_report,
            counted_gpu_seconds=float(eq_report.get("eval_seconds", 0.0)),
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(out / "result.json", decision)
        return decision

    # -------------------------------------------------------------- compress
    def compress(
        self,
        until: float | _Deadline,
        *,
        force_winner: str | None = None,
        max_steps: float = math.inf,
        screen_until: float | _Deadline | None = None,
    ) -> dict:
        self._ensure_experiment_manifest()
        runtime_fp = configure_runtime(self.dev, tf32=True)
        gpu_name = _gpu_name(self.dev)
        out = self.root / "compress"
        out.mkdir(parents=True, exist_ok=True)
        result_path = out / "result.json"
        existing = read_json(result_path)
        live_screen_manifest_sha: str | None = None

        if force_winner is not None:
            winner = force_winner
            teacher_path = self.root / f"vrpo_{winner}/best_actor.pt"
            expected_winner_sha = sha256(teacher_path)
        else:
            decision = read_json(self.root / "decide/result.json")
            if not decision or not decision.get("complete"):
                raise RuntimeError("finish decide before running compress")
            screen_manifest_path = self.root / "screen/seed_manifest.json"
            screen_manifest = read_json(screen_manifest_path)
            if screen_manifest is None:
                raise FileNotFoundError(screen_manifest_path)
            # Finding C: recompute screen manifest sha256 and compare with decision BEFORE both
            # the skip path and the completed/new compression path.
            recorded_screen_manifest_sha = decision.get("screen_manifest_sha256")
            if not recorded_screen_manifest_sha:
                raise ValueError("compress: decide/result.json is missing screen_manifest_sha256")
            live_screen_manifest_sha = sha256(screen_manifest_path)
            if live_screen_manifest_sha != recorded_screen_manifest_sha:
                raise ValueError(
                    f"compress: screen/seed_manifest.json ({live_screen_manifest_sha}) differs from "
                    f"decision screen_manifest_sha256 ({recorded_screen_manifest_sha}); rerun decide"
                )
            if decision.get("p4_sha256") != sha256(self.p4_best):
                raise ValueError("compress: decision p4_sha256 differs from current P4 best")
            if decision.get("parent_sha256") != sha256(self.parent):
                raise ValueError("compress: decision parent_sha256 differs from current parent")
            if not decision.get("run_compress"):
                if existing and existing.get("complete") and existing.get("skipped"):
                    if (
                        existing.get("screen_manifest_sha256") is not None
                        and existing.get("screen_manifest_sha256") != live_screen_manifest_sha
                    ):
                        raise ValueError("compress: cached skip result screen_manifest_sha256 differs from current screen")
                    return existing
                res = dict(
                    complete=True,
                    skipped=True,
                    status="skipped",
                    gpu_name=gpu_name,
                    runtime_fingerprint=runtime_fp,
                    screen_manifest_sha256=live_screen_manifest_sha,
                    reason="no winner passed both pre-registered rules",
                    qualifies_for_mac_gates=False,
                    rule_text=PREREGISTERED_RULES,
                    preregistered_additions=PREREGISTERED_ADDITIONS,
                    preregistered_additions_20261202=PREREGISTERED_ADDITIONS_20261202,
                    counted_gpu_seconds=0.0,
                    wall_seconds=0.0,
                    cumulative_wall_seconds=0.0,
                    invocations=1,
                )
                write_json(result_path, res)
                return res

            winner = decision["winner"]
            expected_winner_sha = decision.get("winner_sha256") or decision.get("selected_checkpoint_sha256")
            if not expected_winner_sha:
                raise ValueError("compress: decide/result.json is missing winner_sha256")
            if screen_manifest["actors"].get(winner) != expected_winner_sha:
                raise ValueError("compress: decision winner_sha256 does not match screen/seed_manifest.json")
            teacher_path = self.root / f"vrpo_{winner}/best_actor.pt"
            live_winner_sha = sha256(teacher_path)
            if live_winner_sha != expected_winner_sha:
                raise ValueError(
                    f"compress: vrpo_{winner}/best_actor.pt ({live_winner_sha}) differs from screened winner "
                    f"({expected_winner_sha})"
                )

            if existing and existing.get("complete"):
                if existing.get("skipped"):
                    raise ValueError("compress: cached result is skipped but decide requires compression")
                if existing.get("winner") != winner or existing.get("winner_sha256") != expected_winner_sha:
                    raise ValueError("compress: cached result winner/hash differs from decision")
                if existing.get("p4_sha256") != sha256(self.p4_best):
                    raise ValueError("compress: cached result p4_sha256 differs from current P4 best")
                if existing.get("screen_manifest_sha256") != live_screen_manifest_sha:
                    raise ValueError("compress: cached result screen_manifest_sha256 differs from current screen")
                comp_actor = out / "compressed_actor.pt"
                if not comp_actor.is_file() or sha256(comp_actor) != existing.get("compressed_actor_sha256"):
                    raise ValueError("compress: compressed_actor.pt differs from recorded compressed_actor_sha256")
                # The cached result is returned only if every runtime it recorded is acceptable under the
                # current policy (strict unless ALLOW_RUNTIME_CHANGE).
                for fp in _unique_fingerprints(existing.get("runtime_fingerprint"), existing.get("runtime_fingerprints")):
                    check_runtime_fingerprint_compatible(
                        fp,
                        runtime_fp,
                        allow_runtime_change=self.allow_runtime_change,
                        context="compress/result.json (cached)",
                    )
                return existing

        # Case 3 (Finding G): compare the prior outer compress result's runtime fingerprint on resume.
        if existing and not (existing.get("complete") and existing.get("skipped")):
            prior_comp_fps = _unique_fingerprints(
                existing.get("runtime_fingerprint"),
                existing.get("runtime_fingerprints"),
            )
            for fp in prior_comp_fps:
                check_runtime_fingerprint_compatible(
                    fp,
                    runtime_fp,
                    allow_runtime_change=self.allow_runtime_change,
                    context="compress/result.json",
                )

        deadline = _wrap_deadline(until, self.stop_flag)
        scr_deadline = deadline if screen_until is None else _wrap_deadline(screen_until, self.stop_flag)
        t_wall = time.perf_counter()
        cfg = self._distill_config(teacher_path, self.arms["a0"], COMPRESS_DISTILL_SEED)
        distill_dir = out / "distill"
        distiller = _BundledDistiller(
            cfg, distill_dir, self.dev, allow_runtime_change=self.allow_runtime_change
        )
        try:
            fit_report = distiller.run(until=deadline, max_steps=max_steps)
        finally:
            native.set_offer_model(None)
        distill_fp_summary = distiller.dataset_summary()
        prior_all_fps = existing.get("runtime_fingerprints") if existing else None

        if not fit_report["complete"]:
            res = dict(
                complete=False,
                skipped=False,
                status="in_progress",
                gpu_name=gpu_name,
                runtime_fingerprint=runtime_fp,
                runtime_fingerprints=_unique_fingerprints(
                    prior_all_fps, distill_fp_summary.get("runtime_fingerprints"), runtime_fp
                ),
                screen_manifest_sha256=live_screen_manifest_sha,
                winner=winner,
                winner_sha256=expected_winner_sha,
                p4_sha256=sha256(self.p4_best),
                distill=fit_report,
                qualifies_for_mac_gates=None,
                rule_text=PREREGISTERED_RULES,
                preregistered_additions=PREREGISTERED_ADDITIONS,
                preregistered_additions_20261202=PREREGISTERED_ADDITIONS_20261202,
                paused_by_signal=self.stop_flag.signum if self.stop_flag else None,
                counted_gpu_seconds=float(fit_report["counted_gpu_seconds"]),
                **_accumulate_wall(existing, time.perf_counter() - t_wall),
            )
            write_json(result_path, res)
            return res

        student_src = distill_dir / "student.pt"
        compressed_actor = out / "compressed_actor.pt"
        if not compressed_actor.exists() or sha256(compressed_actor) != sha256(student_src):
            _copy_atomic(student_src, compressed_actor)

        screen_dir = out / "screen"
        screen_runtime_fp = configure_runtime(self.dev, tf32=True)
        distill_train_fps = _unique_fingerprints(
            distiller._restored_fps,
            [e.get("runtime_fingerprint") for e in distiller._chunk_fingerprints.values() if isinstance(e, dict)],
        )
        if not distill_train_fps:
            distill_train_fps = _unique_fingerprints(
                distill_fp_summary.get("runtime_fingerprint"),
                distill_fp_summary.get("runtime_fingerprints"),
            )
        actors = dict(compressed=compressed_actor, p4=self.p4_best)
        extra_hashes = dict(
            equity_sha256=sha256(EQUITY),
            visits_sha256=sha256(bundle.VISITS),
            code_revision=_git_revision(),
            runtime_fingerprint=screen_runtime_fp,
        )
        manifest = dict(
            winner=winner,
            winner_sha256=expected_winner_sha,
            seeds=COMPRESS_SCREEN_SEEDS,
            sizes=dict(zero=self.base, weighted=self.base, matches=self.pairs),
            chunk=self.chunk,
            parent_sha256=sha256(self.parent),
            **extra_hashes,
            actors={name: sha256(path) for name, path in actors.items()},
        )
        manifest_path = out / "seed_manifest.json"
        previous = read_json(manifest_path)
        for fp in distill_train_fps:
            check_runtime_fingerprint_compatible(
                fp,
                screen_runtime_fp,
                allow_runtime_change=self.allow_runtime_change,
                context="compress screen vs compress distill",
            )
            if previous is not None:
                check_runtime_fingerprint_compatible(
                    fp,
                    previous.get("runtime_fingerprint"),
                    allow_runtime_change=self.allow_runtime_change,
                    context="compress/seed_manifest.json vs compress distill",
                )
        if previous is not None:
            _validate_manifest_with_runtime(
                previous,
                manifest,
                allow_runtime_change=self.allow_runtime_change,
                context="compress/seed_manifest.json",
            )
        else:
            write_json(manifest_path, manifest)

        screens = {
            name: self._screen_actor(
                path, screen_dir / name, scr_deadline, seeds=COMPRESS_SCREEN_SEEDS, extra_hashes=extra_hashes
            )
            for name, path in actors.items()
        }
        scr_counted = sum(float(s.get("counted_gpu_seconds", 0.0)) for s in screens.values())
        total_counted = float(fit_report["counted_gpu_seconds"]) + scr_counted
        comp_fps = _unique_fingerprints(
            prior_all_fps,
            distill_fp_summary.get("runtime_fingerprints"),
            (previous or {}).get("runtime_fingerprint"),
            *[s.get("runtime_fingerprints") for s in screens.values()],
            screen_runtime_fp,
            runtime_fp,
        )

        chunks_complete = all(s["complete"] for s in screens.values())
        if not chunks_complete or scr_deadline.expired():
            res = dict(
                complete=False,
                skipped=False,
                status="in_progress",
                gpu_name=gpu_name,
                runtime_fingerprint=runtime_fp,
                runtime_fingerprints=comp_fps,
                screen_manifest_sha256=live_screen_manifest_sha,
                winner=winner,
                winner_sha256=expected_winner_sha,
                p4_sha256=manifest["actors"]["p4"],
                distill=fit_report,
                screens=screens,
                qualifies_for_mac_gates=None,
                rule_text=PREREGISTERED_RULES,
                preregistered_additions=PREREGISTERED_ADDITIONS,
                preregistered_additions_20261202=PREREGISTERED_ADDITIONS_20261202,
                paused_by_signal=self.stop_flag.signum if self.stop_flag else None,
                screen_counted_gpu_seconds=scr_counted,
                counted_gpu_seconds=total_counted,
                **_accumulate_wall(existing, time.perf_counter() - t_wall),
            )
            write_json(result_path, res)
            return res

        manifest_for_load = previous if previous is not None else manifest
        values = load_screen_values(
            screen_dir, manifest_for_load, allow_runtime_change=self.allow_runtime_change
        )
        contrast = compute_paired_contrast(values["compressed"], values["p4"])
        qualifies = passes_decision_rule(contrast)
        measurements, dt_m = _safe_measure_actor(
            compressed_actor,
            self.dev,
            games=4 if self.toy else 32,
            cpu_iters=2 if self.toy else 8,
            actor_sha256=manifest["actors"]["compressed"],
        )
        total_counted += dt_m

        res = dict(
            complete=True,
            skipped=False,
            status="complete",
            gpu_name=gpu_name,
            runtime_fingerprint=runtime_fp,
            runtime_fingerprints=comp_fps,
            screen_manifest_sha256=live_screen_manifest_sha,
            winner=winner,
            winner_sha256=manifest["winner_sha256"],
            selected_checkpoint_sha256=manifest["winner_sha256"],
            p4_sha256=manifest["actors"]["p4"],
            compressed_actor_sha256=manifest["actors"]["compressed"],
            distill=fit_report,
            screens=screens,
            compressed_minus_p4=contrast,
            qualifies_for_mac_gates=qualifies,
            measurements=measurements,
            rule_text=PREREGISTERED_RULES,
            preregistered_additions=PREREGISTERED_ADDITIONS,
            preregistered_additions_20261202=PREREGISTERED_ADDITIONS_20261202,
            screen_counted_gpu_seconds=scr_counted,
            counted_gpu_seconds=total_counted,
            **_accumulate_wall(existing, time.perf_counter() - t_wall),
        )
        write_json(result_path, res)
        return res


# ----------------------------------------------------------- budget & summary
def budget_accounting(root: Path) -> dict:
    """Expected A100 ranges vs counted GPU compute time and accumulated wall time per part."""
    rows = {}
    expected_lo = expected_hi = 0.0
    counted_total_s = 0.0
    wall_total_s = 0.0
    for part in PARTS:
        res = read_json(root / part / "result.json")
        lo, hi = EXPECTED_A100_HOURS_RANGE[part]
        expected_h = EXPECTED_A100_HOURS[part]
        counted_s = float(res.get("counted_gpu_seconds", 0.0)) if res else 0.0
        cum_wall_s = (
            float(res.get("cumulative_wall_seconds", res.get("wall_seconds", 0.0)) or 0.0)
            if res
            else 0.0
        )
        if res is None:
            status = "pending"
        elif res.get("skipped"):
            status = res.get("status", "skipped")
        elif res.get("complete"):
            status = res.get("status", "complete")
        else:
            status = res.get("status", "in_progress")
        rows[part] = dict(
            expected_a100_hours=expected_h,
            expected_a100_hours_range=[lo, hi],
            counted_gpu_seconds=round(counted_s, 2),
            counted_gpu_hours=round(counted_s / 3600.0, 4),
            cumulative_wall_seconds=round(cum_wall_s, 2),
            cumulative_wall_hours=round(cum_wall_s / 3600.0, 4),
            invocations=int(res.get("invocations", 1 if res else 0)) if res else 0,
            gpu_name=res.get("gpu_name") if res else None,
            timing_scope=TIMING_SCOPES[part],
            status=status,
        )
        if part != "compress" or (res and not res.get("skipped")):
            expected_lo += lo
            expected_hi += hi
        counted_total_s += counted_s
        wall_total_s += cum_wall_s

    no_comp_lo = round(sum(v[0] for k, v in EXPECTED_A100_HOURS_RANGE.items() if k != "compress"), 2)
    no_comp_hi = round(sum(v[1] for k, v in EXPECTED_A100_HOURS_RANGE.items() if k != "compress"), 2)
    with_comp_lo = round(sum(v[0] for v in EXPECTED_A100_HOURS_RANGE.values()), 2)
    with_comp_hi = round(sum(v[1] for v in EXPECTED_A100_HOURS_RANGE.values()), 2)
    return dict(
        parts=rows,
        expected_a100_hours_no_compress=round(sum(v for k, v in EXPECTED_A100_HOURS.items() if k != "compress"), 2),
        expected_a100_hours_with_compress=round(sum(EXPECTED_A100_HOURS.values()), 2),
        expected_a100_hours_range_no_compress=[no_comp_lo, no_comp_hi],
        expected_a100_hours_range_with_compress=[with_comp_lo, with_comp_hi],
        expected_a100_hours_active=round(0.5 * (expected_lo + expected_hi), 2),
        expected_a100_hours_active_range=[round(expected_lo, 2), round(expected_hi, 2)],
        counted_gpu_seconds_total=round(counted_total_s, 2),
        counted_gpu_hours_total=round(counted_total_s / 3600.0, 4),
        cumulative_wall_seconds_total=round(wall_total_s, 2),
        cumulative_wall_hours_total=round(wall_total_s / 3600.0, 4),
        note=(
            "counted_gpu_hours tracks each part's labeled compute scope; cumulative_wall_hours sums "
            "recorded invocations (excluding time lost in hard-killed sessions)."
        ),
    )


def format_budget_table(budget: dict) -> str:
    lines = [
        f"{'part':<12} {'est_A100_h':>11} {'counted_h':>10} {'wall_h':>9}  {'gpu':<18} status",
        "-" * 88,
    ]
    for part, row in budget["parts"].items():
        lo, hi = row["expected_a100_hours_range"]
        est = f"{lo:.2f}-{hi:.2f}"
        gpu = (row.get("gpu_name") or "-")[:18]
        lines.append(
            f"{part:<12} {est:>11} {row['counted_gpu_hours']:>10.4f} "
            f"{row['cumulative_wall_hours']:>9.4f}  {gpu:<18} {row['status']}"
        )
    lines.append("-" * 88)
    alo, ahi = budget["expected_a100_hours_active_range"]
    wlo, whi = budget["expected_a100_hours_range_with_compress"]
    lines.append(
        f"{'TOTAL':<12} {f'{alo:.1f}-{ahi:.1f}':>11} "
        f"{budget['counted_gpu_hours_total']:>10.4f} {budget['cumulative_wall_hours_total']:>9.4f}  "
        f"{'':<18} (w/ compress: {wlo:.1f}-{whi:.1f} h)"
    )
    lines.append(budget["note"])
    return "\n".join(lines)


def _mac_test_build(root: Path, decision: dict | None) -> dict:
    """The Mac test-build candidate (coordinator addition, 2 December 2026): the Rule 2 winner's selected VRPO
    checkpoint, sent to the Mac gates without compression."""
    if not decision or not decision.get("complete"):
        return dict(candidate=None, reason="no formal decision yet")
    arm = decision.get("winner")
    if not decision.get("winner_beats_p4") or arm is None:
        return dict(candidate=None, reason=f"no arm passed Rules 1 and 2 (outcome: {decision.get('outcome')})")
    path = root / f"vrpo_{arm}/best_actor.pt"
    live = sha256(path) if path.is_file() else None
    return dict(
        candidate=arm,
        checkpoint=f"vrpo_{arm}/best_actor.pt",
        sha256=decision.get("winner_sha256"),
        sha256_matches=live is not None and live == decision.get("winner_sha256"),
    )


def summary(root: Path) -> dict:
    """Rebuild SUMMARY.json from the current per-part results."""
    parts = {part: read_json(root / part / "result.json") for part in PARTS}
    budget = budget_accounting(root)
    rt_info = collect_runtime_fingerprints(root)
    result = dict(
        experiment_manifest=read_json(root / "experiment_manifest.json"),
        parts=parts,
        budget=budget,
        runtime_fingerprints=rt_info["fingerprints"],
        runtime_changed=rt_info["runtime_changed"],
        runtime_warning=rt_info["runtime_warning"],
        equal_iteration=_safe_equal_iteration_report(root),
        decision=parts.get("decide"),
        compression=parts.get("compress"),
        mac_test_build=_mac_test_build(root, parts.get("decide")),
        parity_gate_rule=PARITY_GATE_RULE,
        rule_text=PREREGISTERED_RULES,
        preregistered_additions=PREREGISTERED_ADDITIONS,
        preregistered_additions_20261202=PREREGISTERED_ADDITIONS_20261202,
    )
    write_json(root / "SUMMARY.json", result)
    return result


# ---------------------------------------------------------------------- smoke
def smoke(
    root: Path,
    small: Path,
    dev: torch.device,
    until: float | _Deadline,
    *,
    p4_best: Path | None = None,
    p4_state: Path | None = None,
    stop_flag: _StopFlag | None = None,
) -> dict:
    """Exercise every bundle part at toy size with forced resume and A0==QNet verification."""
    t0 = time.perf_counter()
    dev = torch.device(dev)
    runtime_fp = configure_runtime(dev, tf32=True)
    gpu_name = _gpu_name(dev)
    smoke_result_path = root / "smoke/result.json"
    # Finding J: read prior smoke record before invalidation so wall time & invocations accumulate across reruns.
    existing = read_json(smoke_result_path)
    prev_cum_wall = float(
        (existing or {}).get("cumulative_wall_seconds", (existing or {}).get("wall_seconds", 0.0)) or 0.0
    )
    prev_counted = float((existing or {}).get("counted_gpu_seconds", 0.0) or 0.0)
    prev_inv = int((existing or {}).get("invocations", 0) or 0)

    # Finding 12: immediately invalidate any stale complete marker so a failed re-smoke cannot pass.
    write_json(
        smoke_result_path,
        dict(
            complete=False,
            status="in_progress",
            gpu_name=gpu_name,
            runtime_fingerprint=runtime_fp,
            code_revision=_git_revision(),
            cumulative_wall_seconds=round(prev_cum_wall, 2),
            counted_gpu_seconds=round(prev_counted, 2),
            invocations=prev_inv,
        ),
    )

    try:
        # 1. Exact check that A0 mlp (declared full A0 shape) reproduces P4 (or fallback shipped 768x4 QNet).
        fallback = not (p4_best is not None and p4_best.is_file())
        qnet_ref = (MODELS / "vrpo4_final.pt") if fallback else p4_best
        a0_check = verify_a0_reproduces_qnet(qnet_ref, dev, expected_config=ARMS["a0"])

        # Optional P4 iteration-302 training-state verification when supplied to smoke.
        p4_state_check = None
        if p4_state is not None:
            _, p4_state_check = resolve_p4_state(p4_state, expected_iteration=P4_STATE_ITERATION)

        # 2. Verify parity-gate boundary logic directly.
        assert check_parity_gate(-0.0005)["passed"] is True
        fail_gate = check_parity_gate(-0.000501)
        assert fail_gate["passed"] is False and fail_gate["status"] == "distillation failure"

        deadline = _wrap_deadline(until, stop_flag)

        # 3. Run every part at toy size in an isolated temp workspace with forced resume of each.
        with tempfile.TemporaryDirectory() as directory:
            tmp = Path(directory)
            toy_root = tmp / ROOT
            runner = ArchBundle(
                tmp, small, small, "", dev, toy=True, vrpo_hours=10.0, root=toy_root, stop_flag=stop_flag
            )

            # Distill all three arms with forced pause at step 2 + resume to step 4 + parity gate resume.
            for arm in ARM_NAMES:
                partial = runner.distill(arm, deadline, max_steps=2)
                assert not partial["complete"] and partial["distill"]["steps"] == 2
                paused_gate = runner.distill(arm, deadline, parity_until=time.monotonic() - 1.0)
                assert not paused_gate["complete"] and paused_gate["distill"]["complete"]
                done = runner.distill(arm, deadline)
                assert done["complete"] and done["parity_passed"]
                assert runner.distill(arm, deadline) == done

            # VRPO all three arms with forced pause after iteration 2 + resume to iteration 3 (no warm-up).
            for arm in ARM_NAMES:
                partial = runner.vrpo(arm, deadline, max_iters=2)
                assert not partial["complete"] and partial["iterations"] == 2
                done = runner.vrpo(arm, deadline)
                assert done["complete"] and done["fit"]["iterations"] == 3
                assert done["fit"]["actor_iterations"] == 3
                assert done["fit"]["counted_gpu_seconds"] > 0
                assert (toy_root / f"vrpo_{arm}/best_actor.pt").is_file()
                assert (toy_root / f"vrpo_{arm}/equal_iter_actor.pt").is_file()
                assert runner.vrpo(arm, deadline) == done

            # Screen with forced pause before finishing all actors/chunks + resume.
            paused_screen = runner.screen(time.monotonic() - 1.0)
            assert not paused_screen["complete"]
            done_screen = runner.screen(deadline)
            assert done_screen["complete"]
            assert set(done_screen["arms"]) == {"p4", "a0", "a1", "a2"}
            assert runner.screen(deadline) == done_screen

            # Decide on the toy screen.
            decision = runner.decide()
            assert decision["complete"] and decision["rule_text"] == PREREGISTERED_RULES
            assert decision["preregistered_additions"] == PREREGISTERED_ADDITIONS
            assert decision["preregistered_additions_20261202"] == PREREGISTERED_ADDITIONS_20261202
            assert decision["a1_minus_a0"] is not None and decision["a2_minus_a0"] is not None

            # Exercise conditional skip path of compress if no toy winner, and ALWAYS exercise forced compress + resume.
            if not decision["run_compress"]:
                skipped = runner.compress(deadline)
                assert skipped["complete"] and skipped["skipped"]
                (toy_root / "compress/result.json").unlink()
            partial_comp = runner.compress(deadline, force_winner="a2", max_steps=2)
            assert not partial_comp["complete"] and partial_comp["distill"]["steps"] == 2
            paused_comp_screen = runner.compress(deadline, force_winner="a2", screen_until=time.monotonic() - 1.0)
            assert not paused_comp_screen["complete"] and paused_comp_screen["distill"]["complete"]
            done_comp = runner.compress(deadline, force_winner="a2")
            assert done_comp["complete"] and not done_comp["skipped"]
            assert (toy_root / "compress/compressed_actor.pt").is_file()
            assert "compressed_minus_p4" in done_comp

            # Rebuild SUMMARY.json inside the toy root and verify structure.
            toy_sum = summary(toy_root)
            assert toy_sum["decision"]["rule_text"] == PREREGISTERED_RULES
            assert toy_sum["preregistered_additions_20261202"] == PREREGISTERED_ADDITIONS_20261202
            assert toy_sum["budget"]["counted_gpu_seconds_total"] > 0
    except BaseException as exc:
        elapsed = time.perf_counter() - t0
        wall_fields = _accumulate_wall(existing, elapsed)
        write_json(
            smoke_result_path,
            dict(
                complete=False,
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                gpu_name=gpu_name,
                runtime_fingerprint=runtime_fp,
                code_revision=_git_revision(),
                counted_gpu_seconds=round(prev_counted + elapsed, 2),
                **wall_fields,
            ),
        )
        raise

    elapsed = time.perf_counter() - t0
    wall_fields = _accumulate_wall(existing, elapsed)
    result = dict(
        complete=True,
        status="complete",
        gpu_name=gpu_name,
        runtime_fingerprint=runtime_fp,
        device_info=device.describe(dev),
        p4_best_sha256=a0_check["sha256"],
        p4_best_fallback=fallback,
        p4_state_check=p4_state_check,
        a0_config=arch.model_config(ARMS["a0"]),
        code_revision=_git_revision(),
        a0_qnet_check=a0_check,
        arms=list(ARM_NAMES),
        resumed_all_parts=True,
        parity_gate_checked=True,
        compress_checked=True,
        counted_gpu_seconds=round(prev_counted + elapsed, 2),
        **wall_fields,
    )
    write_json(smoke_result_path, result)
    return result


def _validate_smoke_for_full_run(root: Path, p4_best: Path) -> None:
    """Bind successful smoke to the actual P4 hash, full A0 config, and code checkout (Finding 12)."""
    smoke_res = read_json(root / "smoke/result.json")
    if not smoke_res or not smoke_res.get("complete"):
        raise RuntimeError("smoke must pass before running any full part")
    if smoke_res.get("p4_best_fallback"):
        raise RuntimeError(
            "smoke used the fallback shipped QNet instead of the actual P4 best checkpoint; "
            "rerun smoke with --p4-best pointing to P4 best before starting full parts"
        )
    if not p4_best.is_file():
        raise FileNotFoundError(p4_best)
    if smoke_res.get("p4_best_sha256") != sha256(p4_best):
        raise RuntimeError(
            "smoke P4 hash does not match the current P4 best checkpoint; rerun smoke before starting full parts"
        )
    if smoke_res.get("a0_config") != arch.model_config(ARMS["a0"]):
        raise RuntimeError("smoke A0 config does not match the declared full A0 configuration; rerun smoke")
    if smoke_res.get("code_revision") != _git_revision():
        raise RuntimeError("smoke code revision does not match the current checkout; rerun smoke")


# ----------------------------------------------------------------------- CLI
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=ALL_CLI_PARTS)
    parser.add_argument("--drive", required=True, type=Path, help="tuppi_training directory on Drive")
    parser.add_argument("--p4-best", type=Path, default=None, help="P4 best_actor.pt teacher/baseline")
    parser.add_argument(
        "--p4-state",
        type=Path,
        default=None,
        help="P4 training state directory or ckpt file at iteration 302 for shared critic_init",
    )
    parser.add_argument("--parent", type=Path, default=None, help="screen/monitor parent (default vrpo4sym_v1)")
    parser.add_argument("--offer-model", default=None, help="fast sooli offer model for training")
    parser.add_argument("--small", type=Path, default=bundle.SMALL, help="small toy actor for smoke")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--hours", type=float, default=None, help="wall-clock budget for this invocation")
    parser.add_argument("--vrpo-hours", type=float, default=VRPO_COUNTED_HOURS,
                        help="counted GPU hours per VRPO arm (default 2.5)")
    parser.add_argument("--save-minutes", type=float, default=SAVE_MINUTES,
                        help="minutes between Drive checkpoints (default 10.0)")
    parser.add_argument("--allow-other-gpu", action="store_true",
                        help="allow full runs on a non-A100 GPU (still requires native BF16 on CUDA)")
    parser.add_argument(
        "--allow-export-gpu-mismatch",
        action="store_true",
        help="allow fit-only VRPO export recovery on a different GPU while preserving the recorded VRPO GPU name",
    )
    parser.add_argument(
        "--allow-runtime-change",
        action="store_true",
        help="allow torch/CUDA/cuDNN version changes across arms/sessions/resumes (never GPU model or arithmetic flags)",
    )
    args = parser.parse_args(argv)

    root = args.drive / ROOT
    if args.part == "summary":
        result = summary(root)
        print(format_budget_table(result["budget"]), flush=True)
        if result.get("runtime_warning"):
            print(result["runtime_warning"], flush=True)
        print(json.dumps(result, indent=2), flush=True)
        return

    hours = WALL_HOURS[args.part] if args.hours is None else args.hours
    if not math.isfinite(hours) or hours <= 0:
        parser.error("--hours must be finite and positive")
    if not math.isfinite(args.vrpo_hours) or args.vrpo_hours <= 0:
        parser.error("--vrpo-hours must be finite and positive")
    if not math.isfinite(args.save_minutes) or args.save_minutes <= 0:
        parser.error("--save-minutes must be finite and positive")

    dev = device.pick(args.device)
    configure_runtime(dev, tf32=True)
    tn.use_cpus(args.threads)

    # Finding 11: cooperative pause on first SIGTERM/SIGINT; immediate abort on second.
    stop_flag = _StopFlag()
    prev_handlers = {}

    def _handle_stop(signum, frame):
        if stop_flag.requested:
            raise KeyboardInterrupt
        stop_flag.request(signum)
        print(f"signal {signum}: stopping after the current work unit and saving checkpoint", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        prev_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle_stop)

    try:
        until = _Deadline(time.monotonic() + 3600.0 * hours, stop_flag)
        p4_best = args.p4_best if args.p4_best is not None else (args.drive / P4_BEST_REL)
        p4_state = args.p4_state if args.p4_state is not None else (args.drive / P4_STATE_REL)

        if args.part == "smoke":
            # On CUDA, check GPU policy & native BF16 right away so a T4 fails during smoke rather than distill.
            if dev.type == "cuda":
                check_gpu_policy(dev, allow_other_gpu=args.allow_other_gpu, require_bf16=True)
            result = smoke(
                root,
                args.small,
                dev,
                until,
                p4_best=p4_best if p4_best.is_file() else None,
                p4_state=args.p4_state if args.p4_state is not None else None,
                stop_flag=stop_flag,
            )
            s = summary(root)
            print(format_budget_table(s["budget"]), flush=True)
            if s.get("runtime_warning"):
                print(s["runtime_warning"], flush=True)
            print(json.dumps(result, indent=2), flush=True)
            return

        _validate_smoke_for_full_run(root, p4_best)

        # Finding 13 & F: full GPU runs require an A100 unless --allow-other-gpu is explicitly passed.
        # `decide` enforces the GPU policy internally whenever full-size equal-iteration inference is needed.
        if args.part != "decide":
            check_gpu_policy(dev, allow_other_gpu=args.allow_other_gpu, require_bf16=True)

        parent = args.parent if args.parent is not None else (args.drive / PARENT_REL)
        offer_model = args.offer_model
        if offer_model is None:
            candidate = args.drive / OFFER_REL
            offer_model = str(candidate) if candidate.is_file() else ""

        runner = ArchBundle(
            args.drive,
            p4_best,
            parent,
            offer_model,
            dev,
            p4_state=p4_state,
            vrpo_hours=args.vrpo_hours,
            save_minutes=args.save_minutes,
            stop_flag=stop_flag,
            allow_export_gpu_mismatch=args.allow_export_gpu_mismatch,
            allow_runtime_change=args.allow_runtime_change,
        )
        try:
            if args.part.startswith("distill_"):
                result = runner.distill(args.part.removeprefix("distill_"), until)
            elif args.part.startswith("vrpo_"):
                result = runner.vrpo(args.part.removeprefix("vrpo_"), until)
            elif args.part == "screen":
                result = runner.screen(until)
            elif args.part == "decide":
                result = runner.decide(until=until, allow_other_gpu=args.allow_other_gpu)
            elif args.part == "compress":
                result = runner.compress(until)
            else:
                raise ValueError(f"unhandled part {args.part!r}")
        finally:
            s = summary(root)
            print(format_budget_table(s["budget"]), flush=True)
            if s.get("runtime_warning"):
                print(s["runtime_warning"], flush=True)

        print(json.dumps(result, indent=2), flush=True)
        if not result.get("complete"):
            raise SystemExit(2)
    finally:
        for sig, handler in prev_handlers.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    main()
