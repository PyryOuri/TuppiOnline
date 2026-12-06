"""Distil a suit-averaged teacher into a fresh experiment actor on native self-play."""

from __future__ import annotations

import ctypes as C
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import time
import warnings

import numpy as np
import torch

from . import arch, checkpoint, device, lockstep, offer, symmetry
from .bundle import read_json, sha256
from .distill_reg import kl
from .equity_refit import write_json
from tuppi_ai import native
from tuppi_ai.best import EQUITY
from tuppi_ai.equity import Equity
from tuppi_ai.value import _unpack


@dataclass
class Config:
    teacher: str                         # plain actor checkpoint, e.g. P4 best_actor.pt
    student: dict = field(default_factory=lambda: {"arch": "mlp"})
    decisions: int = 50_000_000           # raw teacher decisions, including forced actions
    steps: int | None = None              # optional optimizer-step limit
    games_per_chunk: int = 4096
    heldout_games: int = 512
    batch: int = 2048
    lr: float = 1e-4
    seed: int = 20261201
    ruleset: int = 3
    sooli_play_heuristic: bool = True
    offer_model: str = ""
    tf32: bool = True
    amp: str = "auto"                      # native CUDA BF16, otherwise float32; student forwards only
    save_steps: int = 1024
    save_minutes: float = 2.0


def _log_policy(logits, legal):
    # A finite common sentinel gives illegal actions zero mass without indeterminate KL terms.
    return logits.float().masked_fill(~legal, -1e9).log_softmax(dim=1)


class _TeacherChooser(lockstep.TorchGreedy):
    """Use each averaged forward pass both for self-play and for its KL target."""

    def __init__(self, net, dev):
        super().__init__(net, dev, net.encoder)
        self.targets = []

    @torch.no_grad()
    def __call__(self, feat, mask, idx, team):
        legal = lockstep.unpack_mask(mask)
        actions = legal.argmax(axis=1).astype(np.uint8)
        choice = legal.sum(axis=1) > 1
        if choice.any():
            logits = self._logits(feat[choice], mask[choice])
            actions[choice] = lockstep.greedy(logits).to(torch.uint8).cpu().numpy()
            self.targets.append(logits.log_softmax(dim=1).cpu())
        return actions, None


def _seed(seed: int, stream: int, chunk: int) -> int:
    return int(np.random.SeedSequence([seed, stream, chunk]).generate_state(1, dtype=np.uint64)[0])


def _precision(name: str, dev: torch.device) -> str:
    if name in ("auto", "bf16") and dev.type == "cuda":
        with torch.cuda.device(dev):
            supported = torch.cuda.is_bf16_supported(including_emulation=False)
        if supported:
            return "bf16"
        if name == "bf16":
            raise ValueError(f"{dev} has no native bfloat16 support; use amp='auto' or amp='off'")
    return "off" if name == "auto" else name


def _training_config(config: dict) -> dict:
    runtime = {"teacher", "offer_model", "save_steps", "save_minutes"}
    return {**{k: v for k, v in config.items() if k not in runtime},
            "student": arch.model_config(config["student"])}


class Distiller:
    def __init__(self, cfg: Config, out: Path, dev: torch.device | None = None):
        if (min(cfg.decisions, cfg.games_per_chunk, cfg.heldout_games, cfg.batch, cfg.save_steps) < 1
                or (cfg.steps is not None and cfg.steps < 1) or not math.isfinite(cfg.lr) or cfg.lr <= 0
                or not math.isfinite(cfg.save_minutes) or cfg.save_minutes <= 0
                or cfg.seed < 0 or cfg.amp not in (*device.AMP, "auto")):
            raise ValueError("invalid distillation size, seed, learning rate or precision")
        self.cfg, self.out = cfg, Path(out)
        self.dev = torch.device(dev) if dev is not None else device.pick()
        device.setup(self.dev, cfg.tf32)
        precision = _precision(cfg.amp, self.dev)
        self.amp = device.AMP[precision]
        torch.manual_seed(cfg.seed)
        self.student = arch.build(cfg.student).to(self.dev)
        teacher_path = Path(cfg.teacher)
        teacher_hash = sha256(teacher_path)
        teacher = arch.load(teacher_path, self.dev).requires_grad_(False)
        if teacher_hash != sha256(teacher_path):
            raise ValueError("teacher checkpoint changed while loading")
        if self.student.encoder != teacher.encoder:
            raise ValueError("student and teacher encoders differ")
        self.teacher = symmetry.Symmetric(teacher, play_views=range(24)).to(self.dev).eval()
        self.dim = native.feature_dim(teacher.encoder)
        self.batch = min(cfg.batch, device.forward_batch_size(self.student, self.dev, training=True) or cfg.batch)
        self.opt = device.adamw(self.student.parameters(), cfg.lr, 0.0, self.dev)
        self.scaler = torch.amp.GradScaler(self.dev.type, enabled=precision == "fp16")
        self.offer = offer.load_native(cfg.offer_model) if cfg.offer_model else None
        self.table = Equity.load(EQUITY).table
        self.manifest = dict(
            version=2, teacher_sha256=teacher_hash, equity_sha256=sha256(EQUITY),
            offer_sha256=sha256(cfg.offer_model) if cfg.offer_model else None,
            encoder=teacher.encoder, ruleset=cfg.ruleset, sooli_play_heuristic=cfg.sooli_play_heuristic,
            tf32=cfg.tf32, views=list(symmetry.EXACT), play_views=list(range(24)),
            seed=cfg.seed, seed_rule="SeedSequence([seed, stream, chunk]).generate_state(1, uint64)[0]",
            train_stream=0, shuffle_stream=1, heldout_stream=2, heldout_chunk=0,
            heldout_seed=_seed(cfg.seed, 2, 0), decisions=cfg.decisions,
            games_per_chunk=cfg.games_per_chunk, heldout_games=cfg.heldout_games, truncate_stream=3,
        )
        self.store = checkpoint.Rotating(self.out / "ckpt")
        self.steps = self.decisions = self.training_rows = 0
        self.chunk = self.chunk_decisions = self.offset = 0
        self.counted_gpu_seconds = 0.0
        self.loss = None
        self.data = None
        manifest_path = self.out / "seed_manifest.json"
        prior = read_json(manifest_path)
        saved = self.store.load()
        if prior is None and saved is not None:
            prior = saved["inputs"]["manifest"]
        if prior is not None and prior.get("version") == 1:
            # Keep the original truncation and optimizer recipe for in-flight runs.
            self.manifest["version"] = 1
            del self.manifest["truncate_stream"]
        if prior is not None and prior != self.manifest:
            raise ValueError("distillation inputs differ from the seed manifest")
        self.inputs = dict(config=_training_config({**asdict(cfg), "amp": precision}), manifest=self.manifest)
        if saved is not None:
            self._restore(saved)
        if not manifest_path.exists():
            write_json(manifest_path, self.manifest)

    def _checkpoint_extra(self) -> dict:
        """Optional subclass metadata persisted inside the rotating checkpoint state."""
        return {}

    def _on_restore(self, saved: dict) -> None:
        """Optional subclass validation/restore hook invoked before loading rotating state."""
        pass

    def _restore(self, saved):
        inputs = saved["inputs"]
        if dict(config=_training_config(inputs["config"]), manifest=inputs["manifest"]) != self.inputs:
            raise ValueError("distillation inputs differ from the checkpoint")
        self._on_restore(saved)
        self.student.load_state_dict(saved["student"])
        self.opt.load_state_dict(saved["opt"])
        self.scaler.load_state_dict(saved["scaler"])
        self.steps = saved["iteration"]
        self.decisions, self.training_rows = saved["decisions"], saved["training_rows"]
        self.chunk, self.chunk_decisions, self.offset = saved["cursor"]
        self.counted_gpu_seconds, self.loss = saved["counted_gpu_seconds"], saved["loss"]
        if saved.get("chunk_data") is not None:
            feat, mask, targets = saved["chunk_data"]
            self.data = feat.numpy(), mask.numpy(), targets

    def save(self) -> Path:
        chunk_data = None
        if self.data is not None and not self._complete():
            feat, mask, targets = self.data
            chunk_data = torch.from_numpy(feat), torch.from_numpy(mask), targets
        weights = {k: v.detach().cpu() for k, v in self.student.state_dict().items()}
        payload = dict(
            inputs=self.inputs,
            iteration=self.steps,
            student=weights,
            opt=self.opt.state_dict(),
            scaler=self.scaler.state_dict(),
            loss=self.loss,
            decisions=self.decisions,
            training_rows=self.training_rows,
            cursor=(self.chunk, self.chunk_decisions, self.offset),
            chunk_data=chunk_data,
            counted_gpu_seconds=self.counted_gpu_seconds,
        )
        payload.update(self._checkpoint_extra())
        return self.store.save(payload)

    def _collect(self, games, seed, limit=None):
        cfg = self.cfg
        env = native.Env(games, seed, self.table, single_deal=True, encoder=self.teacher.encoder)
        env.set_sooli(play_heur=cfg.sooli_play_heuristic)
        choose = _TeacherChooser(self.teacher, self.dev)
        d = lockstep.rollouts(env, choose, games, cfg.ruleset, C.c_uint64(seed), self.teacher.encoder)
        feat, mask = d["feat"], d["mask"]
        targets = torch.cat(choose.targets) if choose.targets else torch.empty((0, native.NUM_ACTIONS))
        if self.manifest["version"] == 1:
            feat, mask = feat[:limit], mask[:limit]
            choice = lockstep.unpack_mask(mask).sum(axis=1) > 1
            return len(feat), (feat[choice], mask[choice], targets[:int(choice.sum())])

        choice = lockstep.unpack_mask(mask).sum(axis=1) > 1
        if limit is not None and limit < len(feat):
            stream = self.manifest["truncate_stream"]
            selected = np.sort(np.random.default_rng(_seed(seed, stream, 0)).choice(len(feat), limit, replace=False))
            choice_rows = selected[choice[selected]]
            target_rows = np.searchsorted(np.flatnonzero(choice), choice_rows)
            return limit, (feat[choice_rows], mask[choice_rows], targets[target_rows])
        return len(feat), (feat[choice], mask[choice], targets)

    def _policies(self, data, rows, amp=None):
        feat, mask, targets = data
        feat = torch.from_numpy(feat[rows]).to(self.dev)
        mask = torch.from_numpy(mask[rows]).to(self.dev)
        x, legal = _unpack(feat, self.dim), _unpack(mask, native.NUM_ACTIONS).bool()
        with torch.autocast(self.dev.type, dtype=amp, enabled=amp is not None):
            logits = self.student(x)
        return targets[rows].to(self.dev), _log_policy(logits, legal)

    def _loss(self, data, rows, amp):
        """Summed per-row training loss of one sub-batch (subclasses may add terms)."""
        return kl(*self._policies(data, rows, amp)).sum()

    def _step(self, data, rows):
        if self.manifest["version"] >= 2:
            cfg = self.cfg
            if cfg.steps is not None:
                progress = self.steps / max(1, cfg.steps - 1)
            else:
                fraction = self.offset / len(data[0])
                progress = (self.decisions - self.chunk_decisions * (1 - fraction)) / cfg.decisions
            final = min(cfg.lr, 1e-5)
            self.opt.param_groups[0]["lr"] = final + 0.5 * (cfg.lr - final) * (1 + math.cos(math.pi * progress))
        self.opt.zero_grad(set_to_none=True)
        mean = torch.zeros((), device=self.dev)
        for i in range(0, len(rows), self.batch):
            sub = rows[i:i + self.batch]
            loss = self._loss(data, sub, self.amp) / len(rows)
            self.scaler.scale(loss).backward()
            mean += loss.detach()
        value = float(mean)
        if not math.isfinite(value):
            raise RuntimeError("nonfinite distillation loss")
        if self.manifest["version"] >= 2:
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.student.parameters(), 1.0)
        self.scaler.step(self.opt)
        self.scaler.update()
        return value

    def _after_collect(self, seed, size, data):
        """Hook called outside the compute timer after collecting a chunk or held-out batch."""
        pass

    @torch.no_grad()
    def _heldout(self):
        self.student.eval()
        heldout_seed = self.manifest["heldout_seed"]
        decisions, data = self._collect(self.cfg.heldout_games, heldout_seed)
        self._after_collect(heldout_seed, decisions, data)
        n = len(data[0])
        if not n:
            raise RuntimeError("held-out teacher self-play yielded no decisions with a choice")
        total, agree = 0.0, 0
        for i in range(0, n, self.batch):
            target, pred = self._policies(data, slice(i, i + self.batch))
            total += float(kl(target, pred).sum())
            agree += int((target.argmax(1) == pred.argmax(1)).sum())
        return dict(heldout_decisions=decisions, heldout_rows=n, heldout_kl=total / n, argmax_agreement=agree / n)

    def _complete(self):
        return ((self.decisions >= self.cfg.decisions and not self.chunk_decisions)
                or (self.cfg.steps is not None and self.steps >= self.cfg.steps))

    def run(self, *, until=math.inf, max_steps=math.inf, max_counted_gpu_seconds=math.inf) -> dict:
        """Run to the configured target or pause at an absolute per-call limit."""
        previous_offer = native._offer_model  # native keeps the active model alive here
        native.set_offer_model(self.offer)
        try:
            return self._run(until, max_steps, max_counted_gpu_seconds)
        finally:
            native.set_offer_model(previous_offer)

    def _run(self, until, max_steps, max_counted_gpu_seconds):
        self.student.train()
        saved_steps, saved_at = self.steps, time.monotonic()
        order = None
        while (not self._complete() and self.steps < max_steps and time.monotonic() < until
               and self.counted_gpu_seconds < max_counted_gpu_seconds):
            if self.data is None:
                started = time.perf_counter()
                limit = self.cfg.decisions - self.decisions + self.chunk_decisions
                chunk_seed = _seed(self.cfg.seed, 0, self.chunk)
                size, self.data = self._collect(self.cfg.games_per_chunk, chunk_seed, limit)
                order = np.random.default_rng(_seed(self.cfg.seed, 1, self.chunk)).permutation(len(self.data[0]))
                device.synchronize(self.dev)
                self.counted_gpu_seconds += time.perf_counter() - started
                self._after_collect(chunk_seed, size, self.data)
                if self.chunk_decisions and (size != self.chunk_decisions or self.offset > len(order)):
                    warnings.warn(f"legacy distillation chunk {self.chunk} changed on replay "
                                  f"({self.chunk_decisions} to {size} decisions, {len(order)} choice rows)",
                                  RuntimeWarning, stacklevel=2)
                self.decisions += size - self.chunk_decisions
                self.chunk_decisions = size
                # Only older checkpoints can lack the chunk data for a nonzero offset.
                self.offset = min(self.offset, len(order))
                if self.offset < len(order):
                    continue   # check the deadline and compute budget after collection
            if order is None:
                order = np.random.default_rng(_seed(self.cfg.seed, 1, self.chunk)).permutation(len(self.data[0]))
            if self.offset < len(order):
                started = time.perf_counter()
                rows = order[self.offset:self.offset + self.cfg.batch]
                self.loss = self._step(self.data, rows)
                device.synchronize(self.dev)
                self.counted_gpu_seconds += time.perf_counter() - started
                self.offset += len(rows)
                self.training_rows += len(rows)
                self.steps += 1
            if self.offset == len(order):
                self.chunk += 1
                self.chunk_decisions = self.offset = 0
                self.data = order = None
                if (self.steps - saved_steps >= self.cfg.save_steps
                        or time.monotonic() - saved_at >= self.cfg.save_minutes * 60):
                    self.save()
                    saved_steps, saved_at = self.steps, time.monotonic()

        complete = self._complete()
        result = dict(complete=complete, steps=self.steps, decisions=self.decisions, training_rows=self.training_rows,
                      loss=self.loss, seconds=self.counted_gpu_seconds, counted_gpu_seconds=self.counted_gpu_seconds)
        result_path = self.out / "result.json"
        student_path = self.out / "student.pt"
        previous = read_json(result_path) if complete else None
        if previous and student_path.exists() and all(previous.get(k) == v for k, v in result.items()):
            return previous
        self.save()
        if complete:
            result.update(self._heldout())
            weights = {k: v.detach().cpu() for k, v in self.student.state_dict().items()}
            checkpoint.atomic_save(dict(config=self.student.config, state=weights, **result), student_path)
        write_json(result_path, result)
        return result


def fit(cfg: Config, out: Path, dev: torch.device | None = None, **limits) -> dict:
    """Resume or start an experiment arm. See `Distiller.run` for the pause limits."""
    return Distiller(cfg, out, dev).run(**limits)
