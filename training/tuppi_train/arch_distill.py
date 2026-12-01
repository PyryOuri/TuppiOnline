"""Distil a suit-averaged teacher into a fresh experiment actor on native self-play."""

from __future__ import annotations

import ctypes as C
from dataclasses import asdict, dataclass, field
import math
from pathlib import Path
import time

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
    amp: str = "bf16"                      # student forwards only
    save_steps: int = 1024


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


class Distiller:
    def __init__(self, cfg: Config, out: Path, dev: torch.device | None = None):
        if (min(cfg.decisions, cfg.games_per_chunk, cfg.heldout_games, cfg.batch, cfg.save_steps) < 1
                or (cfg.steps is not None and cfg.steps < 1) or not math.isfinite(cfg.lr) or cfg.lr <= 0
                or cfg.seed < 0 or cfg.amp not in device.AMP):
            raise ValueError("invalid distillation size, seed, learning rate or precision")
        self.cfg, self.out = cfg, Path(out)
        self.dev = torch.device(dev) if dev is not None else device.pick()
        device.setup(self.dev, cfg.tf32)
        self.amp = device.AMP[cfg.amp]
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
        self.batch = min(cfg.batch, getattr(self.student, "forward_batch_size", cfg.batch))
        self.opt = device.adamw(self.student.parameters(), cfg.lr, 0.0, self.dev)
        self.scaler = torch.amp.GradScaler(self.dev.type, enabled=cfg.amp == "fp16")
        self.offer = offer.load_native(cfg.offer_model) if cfg.offer_model else None
        self.table = Equity.load(EQUITY).table
        self.manifest = dict(
            version=1, teacher_sha256=teacher_hash, equity_sha256=sha256(EQUITY),
            offer_sha256=sha256(cfg.offer_model) if cfg.offer_model else None,
            encoder=teacher.encoder, ruleset=cfg.ruleset, sooli_play_heuristic=cfg.sooli_play_heuristic,
            tf32=cfg.tf32, views=list(symmetry.EXACT), play_views=list(range(24)),
            seed=cfg.seed, seed_rule="SeedSequence([seed, stream, chunk]).generate_state(1, uint64)[0]",
            train_stream=0, shuffle_stream=1, heldout_stream=2, heldout_chunk=0,
            heldout_seed=_seed(cfg.seed, 2, 0), decisions=cfg.decisions,
            games_per_chunk=cfg.games_per_chunk, heldout_games=cfg.heldout_games,
        )
        self.store = checkpoint.Rotating(self.out / "ckpt")
        self.inputs = dict(config={**asdict(cfg), "teacher": str(teacher_path), "offer_model": str(cfg.offer_model)},
                           manifest=self.manifest)
        self.steps = self.decisions = self.training_rows = 0
        self.chunk = self.chunk_decisions = self.offset = 0
        self.counted_gpu_seconds = 0.0
        self.loss = None
        manifest_path = self.out / "seed_manifest.json"
        prior = read_json(manifest_path)
        if prior is not None and prior != self.manifest:
            raise ValueError("distillation inputs differ from the seed manifest")
        saved = self.store.load()
        if saved is not None:
            self._restore(saved)
        if prior is None:
            write_json(manifest_path, self.manifest)

    def _restore(self, saved):
        if saved.get("inputs") != self.inputs:
            raise ValueError("distillation inputs differ from the checkpoint")
        self.student.load_state_dict(saved["student"])
        self.opt.load_state_dict(saved["opt"])
        self.scaler.load_state_dict(saved["scaler"])
        self.steps = saved["iteration"]
        self.decisions, self.training_rows = saved["decisions"], saved["training_rows"]
        self.chunk, self.chunk_decisions, self.offset = saved["cursor"]
        self.counted_gpu_seconds, self.loss = saved["counted_gpu_seconds"], saved["loss"]

    def save(self) -> Path:
        return self.store.save(dict(inputs=self.inputs, iteration=self.steps, student=self.student.state_dict(),
                                    opt=self.opt.state_dict(), scaler=self.scaler.state_dict(), loss=self.loss,
                                    decisions=self.decisions, training_rows=self.training_rows,
                                    cursor=(self.chunk, self.chunk_decisions, self.offset),
                                    counted_gpu_seconds=self.counted_gpu_seconds))

    def _collect(self, games, seed, limit=None):
        cfg = self.cfg
        env = native.Env(games, seed, self.table, single_deal=True, encoder=self.teacher.encoder)
        env.set_sooli(play_heur=cfg.sooli_play_heuristic)
        choose = _TeacherChooser(self.teacher, self.dev)
        d = lockstep.rollouts(env, choose, games, cfg.ruleset, C.c_uint64(seed), self.teacher.encoder)
        feat, mask = d["feat"][:limit], d["mask"][:limit]
        choice = lockstep.unpack_mask(mask).sum(axis=1) > 1
        n = int(choice.sum())
        targets = torch.cat(choose.targets)[:n] if choose.targets else torch.empty((0, native.NUM_ACTIONS))
        return len(feat), (feat[choice], mask[choice], targets)

    def _policies(self, data, rows, amp=None):
        feat, mask, targets = data
        feat = torch.from_numpy(feat[rows]).to(self.dev)
        mask = torch.from_numpy(mask[rows]).to(self.dev)
        x, legal = _unpack(feat, self.dim), _unpack(mask, native.NUM_ACTIONS).bool()
        with torch.autocast(self.dev.type, dtype=amp, enabled=amp is not None):
            logits = self.student(x)
        return targets[rows].to(self.dev), _log_policy(logits, legal)

    def _step(self, data, rows):
        self.opt.zero_grad(set_to_none=True)
        mean = torch.zeros((), device=self.dev)
        for i in range(0, len(rows), self.batch):
            sub = rows[i:i + self.batch]
            loss = kl(*self._policies(data, sub, self.amp)).sum() / len(rows)
            self.scaler.scale(loss).backward()
            mean += loss.detach()
        value = float(mean)
        if not math.isfinite(value):
            raise RuntimeError("nonfinite distillation loss")
        self.scaler.step(self.opt)
        self.scaler.update()
        return value

    @torch.no_grad()
    def _heldout(self):
        self.student.eval()
        decisions, data = self._collect(self.cfg.heldout_games, self.manifest["heldout_seed"])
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
        native.set_offer_model(self.offer)
        self.student.train()
        data, order = None, None
        while (not self._complete() and self.steps < max_steps and time.monotonic() < until
               and self.counted_gpu_seconds < max_counted_gpu_seconds):
            if data is None:
                started = time.perf_counter()
                limit = self.chunk_decisions or self.cfg.decisions - self.decisions
                size, data = self._collect(self.cfg.games_per_chunk, _seed(self.cfg.seed, 0, self.chunk), limit)
                order = np.random.default_rng(_seed(self.cfg.seed, 1, self.chunk)).permutation(len(data[0]))
                device.synchronize(self.dev)
                self.counted_gpu_seconds += time.perf_counter() - started
                if self.chunk_decisions and size != self.chunk_decisions:
                    raise RuntimeError("replayed distillation chunk has a different decision count")
                if self.offset > len(order):
                    raise RuntimeError("replayed distillation chunk has too few choice rows")
                if not self.chunk_decisions:
                    self.decisions += size
                    self.chunk_decisions = size
                if self.offset < len(order):
                    continue   # check the deadline and compute budget after collection
            trained = self.offset < len(order)
            if trained:
                started = time.perf_counter()
                rows = order[self.offset:self.offset + self.cfg.batch]
                self.loss = self._step(data, rows)
                device.synchronize(self.dev)
                self.counted_gpu_seconds += time.perf_counter() - started
                self.offset += len(rows)
                self.training_rows += len(rows)
                self.steps += 1
            if self.offset == len(order):
                self.chunk += 1
                self.chunk_decisions = self.offset = 0
                data = None
            if trained and self.steps % self.cfg.save_steps == 0:
                self.save()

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
