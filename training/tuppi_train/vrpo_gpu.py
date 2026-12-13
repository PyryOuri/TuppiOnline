"""VRPO self-play (ai/tuppi_ai/vrpo.py) for CUDA machines, resumable.

The estimator and the update are those of `tuppi_ai.vrpo` (Fan and Farina's
VRPO: PPO with a privileged Q critic and Q-boosted advantages); its `Critic` and
`trace` are imported, not copied (`pack_hidden` is the bit-identical
faster version in hidden_bits.py), and tests/test_learner.py
checks that one update here equals one update there. What differs:

- device: CUDA, MPS or CPU; self-play by `lockstep.rollouts` with the actor on
  the device (or `--collector native`: the C rollouts on OpenMP threads);
- it starts from a shipped actor with a new critic, so the actor stays frozen
  until the critic has stopped improving against Monte-Carlo returns of fresh
  rollouts, and then moves in with a reduced learning rate;
- evaluation is rarer, on fixed deals, against a panel of shipped networks, in
  paired duplicate (lockstep.duplicate_eval); a guard stops a run that has
  fallen significantly below its starting network;
- everything needed to continue is saved atomically every few minutes;
- optional mixed precision (`--amp bf16` or `fp16`) and `torch.compile`: off by default,
  because the default path is the one proven equal to `vrpo.py`. `bench --sweep` measures
  what each buys on the machine at hand and how far it moves the advantages.

    python -m tuppi_train.vrpo_gpu --name run1 --hours 1.5
    python -m tuppi_train.vrpo_gpu --name run1 --hours 1.5          # continues run1
"""

from __future__ import annotations

import argparse
import ctypes as C
import copy
import math
import json
import signal
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import MODELS, REPO, arch, checkpoint, device, lockstep, tn  # noqa: F401  (tn loads the training library)
from tuppi_ai import model as qmodel
from tuppi_ai import native
from tuppi_ai.value import _unpack
from tuppi_ai.vrpo import HIDDEN_BITS, SCALE, Critic, trace

from .hidden_bits import pack_hidden  # bit-identical to tuppi_ai.vrpo.pack_hidden, ~11x faster

PANEL = "vrpo4_final.pt,vrpo3_final.pt,vrpo1_actor_0504.pt"


@dataclass
class Config:
    init: str = str(MODELS / "vrpo4_final.pt")
    panel: str = PANEL               # evaluation opponents (files in ai/models or paths); the first is the parent
    offer_model: str = ""            # fast sooli-offer model (offer.py); "" = the exact heuristic
    # Where the critic starts: "" = a new critic; a run directory (or one of its ckpt/state_*.pt
    # files) = that run's critic and its optimizer state; a critic file {"config", "state"} as
    # tuppi_ai/vrpo.py writes them. The actor always starts from `init`.
    critic_init: str = ""
    ruleset: int = 3
    games_per_iter: int = 16384
    temperature: float = 1.0
    lam: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.001
    actor_epochs: int = 4
    critic_epochs: int = 4
    minibatch: int = 16384
    lr_actor: float = 3e-5
    lr_schedule: str = "constant"
    lr_final: float = 1e-6
    lr_decay_iters: int = 150
    lr_decay_hours: float = 0.0      # optional cumulative runtime horizon, including warm-up
    ema_decay: float = 0.0
    lr_critic: float = 3e-4
    critic_width: int = 512
    critic_blocks: int = 4
    max_kl: float = 0.02             # stop the actor epochs early above this mean KL
    # Critic warm-up: the actor is frozen for at least warmup_min iterations and until the critic's
    # mean error against Monte-Carlo returns over the last warmup_patience batches is less than
    # warmup_tol (relative) below its mean over the warmup_patience batches before; at the latest
    # after warmup_max. 0 = no warm-up (for a critic that was trained already: critic_init).
    warmup_min: int = 20
    warmup_max: int = 120
    warmup_patience: int = 5
    warmup_tol: float = 0.01
    actor_ramp: int = 30             # iterations over which the actor's rate rises from a third to lr_actor
    collector: str = "lockstep"      # or "native"
    sooli_play: str = "solver"
    eval_sooli_play: str = "solver"
    scores: str = ""                 # default native mix, or visits:<json> for lockstep
    eval_every: int = 25
    eval_base: int = 2048
    eval_seed: int = 20261125
    stop_patience: int = 3           # evaluations significantly below the parent before the run stops; 0 = never
    save_minutes: float = 5.0
    milestone_every: int = 100
    keep_milestones: int = 40
    seed: int = 1
    compile: bool = False
    tf32: bool = True                # CUDA only (device.setup)
    # Mixed precision for the network forward passes of the sampler and the learner: "off",
    # "bf16" or "fp16" (fp16 with gradient scaling). Sums, softmax and losses stay in float32.
    amp: str = "off"
    # Behaviour log-probabilities recomputed by the learner (in its own arithmetic) instead of
    # taken from the sampler, so that PPO's ratio starts at exactly 1. Always on with amp.
    recompute_logp: bool = False
    # Optional arch.build config. Omit to use the config in `init`, or set init="" for fresh weights.
    actor_config: dict | None = None
    lr_clock: str = "seconds"       # or "counted_gpu_seconds" for compute-matched decay
    # Actor-only trace (training (e), arm L): the actor's advantage uses lam_actor on rows of trick
    # >= lam_actor_from_trick (bids and showing rows count as trick 0), the critic keeps `lam`.
    # lam_actor < 0 (default) = the actor uses `lam` everywhere: the original update, bit for bit.
    lam_actor: float = -1.0
    lam_actor_from_trick: int = 0
    # Monitor cadence offset: evaluate when (iteration - eval_offset) % eval_every == 0, so that a
    # continuation forked at iteration k monitors on its own clock. 0 = the original cadence.
    eval_offset: int = 0


# encoder columns (symmetry.py layout, ai/native/tuppi_core.c): own hand 0..51; the four showing-phase
# position columns 1215..1218, one of them set exactly while bids are shown
_HAND_COLUMNS = 52
_SHOW_POS = 1215


def row_trick(feat: torch.Tensor, dim: int, chunk: int = 65536) -> torch.Tensor:
    """Trick number of each decision row from its packed features: 0 for bid/showing rows, else
    14 - cards in the actor's hand (13 cards before trick 1). Long tensor on feat's device."""
    out = torch.empty(feat.shape[0], dtype=torch.long, device=feat.device)
    for i in range(0, feat.shape[0], chunk):
        x = _unpack(feat[i:i + chunk], dim)
        show = x[:, _SHOW_POS:_SHOW_POS + 4].sum(1) > 0
        trick = 14 - x[:, :_HAND_COLUMNS].sum(1).round().long()
        out[i:i + chunk] = torch.where(show, torch.zeros_like(trick), trick)
    return out


def resolve_model(name: str) -> Path:
    path = Path(name)
    return path if path.exists() else MODELS / name


class Learner:
    def __init__(self, cfg: Config, out: Path, dev: torch.device | None = None, resume: bool = True):
        self.cfg, self.out = cfg, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.dev = dev or device.pick()
        device.setup(self.dev, cfg.tf32)
        torch.manual_seed(cfg.seed)
        model_config = arch.model_config(cfg.actor_config) if cfg.actor_config is not None else None
        if cfg.init:
            self.actor = arch.load(cfg.init, self.dev).train()
            if model_config is not None and model_config != self.actor.config:
                raise ValueError("init actor does not match actor_config")
        else:
            self.actor = arch.build(model_config or {}).to(self.dev)
        self.actor_batch = device.forward_batch_size(self.actor, self.dev, training=True)
        self.actor_inference_batch = device.forward_batch_size(self.actor, self.dev)
        if cfg.collector == "native" and not isinstance(self.actor, qmodel.QNet):
            raise ValueError("the native MLP collector requires QNet; use collector='lockstep'")
        if cfg.sooli_play not in ("solver", "heuristic") or cfg.eval_sooli_play not in ("solver", "heuristic"):
            raise ValueError("sooli play must be solver or heuristic")
        if cfg.lr_schedule not in ("constant", "cosine") or cfg.lr_decay_iters < 1:
            raise ValueError("use a constant or cosine schedule with positive decay iterations")
        if cfg.lr_clock not in ("seconds", "counted_gpu_seconds"):
            raise ValueError("lr_clock must be seconds or counted_gpu_seconds")
        if not 0 <= cfg.ema_decay < 1:
            raise ValueError("ema_decay must be in [0, 1)")
        self.ema = copy.deepcopy(self.actor).eval().requires_grad_(False) if cfg.ema_decay else None
        self.visits = None
        if cfg.scores:
            if cfg.collector != "lockstep" or not cfg.scores.startswith("visits:"):
                raise ValueError("scores requires the lockstep collector and visits:<json>")
            self.visits = lockstep.ScoreVisits(cfg.scores.removeprefix("visits:"))
        self.encoder, self.dim = self.actor.encoder, native.feature_dim(self.actor.encoder)
        self.critic = Critic(self.dim + HIDDEN_BITS, cfg.critic_width, cfg.critic_blocks).to(self.dev)
        critic_opt = self._load_critic(cfg.critic_init) if cfg.critic_init else None
        self.opt_a = device.adamw(self.actor.parameters(), cfg.lr_actor, 0.0, self.dev)
        self.opt_c = device.adamw(self.critic.parameters(), cfg.lr_critic, 1e-5, self.dev)
        if critic_opt is not None:
            self.opt_c.load_state_dict(critic_opt)
            for group in self.opt_c.param_groups:   # this run's settings, the other run's moments
                group["lr"], group["weight_decay"] = cfg.lr_critic, 1e-5
        self.a_fwd = torch.compile(self.actor) if cfg.compile else self.actor
        self.c_fwd = torch.compile(self.critic) if cfg.compile else self.critic
        if cfg.amp not in device.AMP:
            raise ValueError(f"amp must be one of {sorted(device.AMP)}")
        self.amp = device.AMP[cfg.amp]
        self.scale_a = torch.amp.GradScaler(self.dev.type, enabled=cfg.amp == "fp16")
        self.scale_c = torch.amp.GradScaler(self.dev.type, enabled=cfg.amp == "fp16")
        self._offer = None
        if cfg.offer_model:
            from tuppi_ai.offer_screen import load as load_offer
            om, _ = load_offer(cfg.offer_model)
            self._offer = native.Mlp(om, in_dim=om.config["in_dim"], out_dim=1)
            native.set_offer_model(self._offer)
        else:
            native.set_offer_model(None)
        from tuppi_ai.best import EQUITY
        from tuppi_ai.equity import Equity
        table = Equity.load(EQUITY).table
        self.env = native.Env(cfg.games_per_iter, cfg.seed, table, single_deal=True, encoder=self.encoder)
        self.env_eval = native.Env(8 * cfg.eval_base, cfg.seed + 2, table, single_deal=True, encoder=self.encoder)
        self.env.set_sooli(play_heur=cfg.sooli_play == "heuristic")
        self.env_eval.set_sooli(play_heur=cfg.eval_sooli_play == "heuristic")
        if cfg.collector == "native":
            self.env.set_incremental(True, self.actor.config["width"])
            native.set_rollout_chunk(128)
        self.panel = []
        for name in filter(None, cfg.panel.split(",")):
            net = arch.load(resolve_model(name.strip()), self.dev)
            if net.encoder != self.encoder:
                raise ValueError(f"{name}: encoder {net.encoder} != {self.encoder}")
            self.panel.append((Path(name.strip()).stem, net))
        self.rng = C.c_uint64(cfg.seed * 0x9E3779B97F4A7C15 % 2**64 + 11)
        self.gen = device.generator(self.dev, cfg.seed + 101)
        self.iteration = 0
        self.warm = cfg.warmup_max > 0      # the actor is still frozen
        self.actor_start_seconds = None
        self.actor_iters = 0                # iterations in which the actor was updated
        self.mc_hist: list[float] = []      # critic error against Monte-Carlo returns, per iteration
        self.below = 0                      # consecutive evaluations significantly below the parent
        self.best = {"mean": None, "iteration": None}
        self.stopped = ""
        self.seconds = 0.0                  # training time over all sessions
        self.counted_gpu_seconds = 0.0      # rollout + update time across sessions
        self.last_row = None
        self.store = checkpoint.Rotating(self.out / "ckpt")
        self._last_save = time.time()
        if resume:
            self._restore()

    def _load_critic(self, source: str):
        """Loads the critic from `source` (see Config.critic_init); returns the optimizer state
        that came with it, or None."""
        path = Path(source)
        if path.is_dir():
            state = checkpoint.Rotating(path / "ckpt" if (path / "ckpt").is_dir() else path).load()
            if state is None:
                raise FileNotFoundError(f"no readable checkpoint in {path}")
        else:
            state = torch.load(path, map_location="cpu", weights_only=False)
        if "critic" in state:   # a training state of this module
            config, weights, opt = state["critic_config"], state["critic"], state["opt_c"]
            self.critic_source = {"from": str(path), "iteration": state["iteration"]}
        else:                   # a critic file of tuppi_ai/vrpo.py
            config, weights, opt = state["config"], state["state"], None
            self.critic_source = {"from": str(path)}
        if config != self.critic.config:
            raise ValueError(f"critic shape {config} != {self.critic.config}")
        self.critic.load_state_dict(weights)
        return opt

    # ------------------------------------------------------------- self-play
    def _actor_cpu(self) -> nn.Module:
        net = arch.build(self.actor.config)
        net.load_state_dict({k: v.detach().cpu() for k, v in self.actor.state_dict().items()})
        return net.eval()

    def collect(self, timing: dict | None = None) -> dict:
        """One batch of on-policy deals: the dict of `native.ppo_rollouts`."""
        cfg = self.cfg
        if cfg.collector == "native":
            return native.ppo_rollouts(self.env, native.Mlp(self._actor_cpu()), cfg.games_per_iter, cfg.ruleset,
                                       self.rng, cfg.temperature)
        sampler = lockstep.TorchSampler(self.actor, self.dev, cfg.temperature, self.gen, self.encoder,
                                        amp=self.amp)
        starts = (self.visits.rollout_starts(cfg.games_per_iter, cfg.seed * 1_000_003 + self.iteration)
                  if self.visits is not None else None)
        return lockstep.rollouts(self.env, sampler, cfg.games_per_iter, cfg.ruleset, self.rng, self.encoder,
                                 timing=timing, starts=starts)

    def _run(self, module, x):
        """A network forward in the run's precision; float32 out. With amp off this is module(x)."""
        if self.amp is None:
            return module(x)
        with torch.autocast(self.dev.type, dtype=self.amp):
            return module(x).float()

    def _logits(self, x, mask):
        return self._run(self.a_fwd, x).masked_fill(~mask, -1e9) / self.cfg.temperature

    def _apply(self, loss, opt, scaler, net) -> None:
        """zero_grad, backward, clip to norm 1, step (through the gradient scaler under fp16)."""
        opt.zero_grad(set_to_none=True)
        if scaler.is_enabled():
            scaler.scale(loss).backward()
        else:
            loss.backward()
        self._step_grad(opt, scaler, net)

    def _step_grad(self, opt, scaler, net) -> None:
        if scaler.is_enabled():
            scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if scaler.is_enabled():
            scaler.step(opt)
            scaler.update()
        else:
            opt.step()

    def _actor_loss(self, x, mask, action, logp_b, advantage):
        logp_all = torch.log_softmax(self._logits(x, mask), 1)
        logp = logp_all.gather(1, action[:, None])[:, 0]
        ratio = torch.exp(logp - logp_b)
        pg = -torch.min(ratio * advantage, ratio.clamp(1 - self.cfg.clip, 1 + self.cfg.clip) * advantage).mean()
        ent = -(logp_all.exp() * logp_all.masked_fill(~mask, 0.0)).sum(1).mean()
        return (pg - self.cfg.ent_coef * ent, (logp_b - logp).mean().detach(),
                ((ratio - 1).abs() > self.cfg.clip).float().mean().detach())

    # ---------------------------------------------------------------- update
    def actor_lr(self) -> float:
        cfg = self.cfg
        lr = cfg.lr_actor
        if cfg.lr_schedule == "cosine":
            elapsed = getattr(self, cfg.lr_clock)
            if self.actor_start_seconds is None:
                self.actor_start_seconds = elapsed
            if cfg.lr_decay_hours:
                horizon = max(1.0, 3600 * cfg.lr_decay_hours - self.actor_start_seconds)
                progress = (elapsed - self.actor_start_seconds) / horizon
            else:
                progress = self.actor_iters / max(1, cfg.lr_decay_iters - 1)
            lr = cfg.lr_final + 0.5 * (lr - cfg.lr_final) * (1 + math.cos(math.pi * min(1.0, progress)))
        ramp = 1.0 if cfg.actor_ramp <= 0 else (1.0 + 2.0 * min(1.0, self.actor_iters / cfg.actor_ramp)) / 3.0
        return lr * ramp

    def update(self, d: dict) -> dict:
        """The update of `tuppi_ai.vrpo.VRPO.iterate` on one batch of rollouts."""
        cfg, dev = self.cfg, self.dev
        t_prep = time.perf_counter()
        n = len(d["action"])
        if n >= cfg.games_per_iter * 64:
            raise RuntimeError("trajectory buffer full; deals would be truncated")
        feat = torch.from_numpy(d["feat"]).to(dev)
        hid = torch.from_numpy(pack_hidden(d["hidden"])).to(dev)
        maskp = torch.from_numpy(d["mask"]).to(dev)
        action = torch.from_numpy(d["action"].astype(np.int64)).to(dev)
        logp_b = torch.from_numpy(d["logp"]).to(dev)
        team = torch.from_numpy(d["team"].astype(np.int64)).to(dev)
        deal = torch.from_numpy(d["deal"].astype(np.int64)).to(dev)
        reward = torch.from_numpy(d["reward"]).to(dev) * SCALE
        T = int(d["step"].max()) + 1
        index = torch.full((cfg.games_per_iter, T), -1, dtype=torch.long, device=dev)
        index[deal, torch.from_numpy(d["step"].astype(np.int64)).to(dev)] = torch.arange(n, device=dev)
        # host-side preparation (pack_hidden, dtype casts, host-to-device copies): timing only
        prep_s = round(time.perf_counter() - t_prep, 3)

        def batch(idx):
            x = _unpack(feat[idx], self.dim)
            xc = torch.cat([x, _unpack(hid[idx], HIDDEN_BITS)], 1)
            m = _unpack(maskp[idx], native.NUM_ACTIONS).bool()
            return x, xc, m

        actor_batch = self.actor_batch
        # advantages and critic targets from the current critic and actor (fixed for this batch)
        with torch.no_grad():
            qa, v = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
            ent_sum = 0.0 if actor_batch is None else torch.zeros((), device=dev)
            recompute = cfg.recompute_logp or self.amp is not None
            logp_l = torch.zeros(n, device=dev) if recompute else None
            choice = torch.zeros(n, dtype=torch.bool, device=dev)
            for i in range(0, n, 65536):
                end = min(i + 65536, n)
                sl = torch.arange(i, end, device=dev) if actor_batch is None else slice(i, end)
                x, xc, m = batch(sl)
                q = self._run(self.critic, xc)
                qa[sl] = q.gather(1, action[sl, None])[:, 0]
                if actor_batch is None:
                    a_logits = self._run(self.actor, x).masked_fill(~m, -1e9) / cfg.temperature
                    pi = torch.softmax(a_logits, 1)
                    if recompute:
                        logp_l[sl] = torch.log_softmax(a_logits, 1).gather(1, action[sl, None])[:, 0]
                    v[sl] = (pi * q.masked_fill(~m, 0.0)).sum(1)
                    ent_sum += float(-(pi * torch.log(pi.clamp(min=1e-12))).sum())
                else:
                    choice[sl] = m.sum(1) > 1
                    chunk = self.actor_inference_batch or actor_batch
                    for j in range(0, end - i, chunk):
                        sub = slice(j, min(j + chunk, end - i))
                        dest = slice(i + sub.start, i + sub.stop)
                        legal = m[sub]
                        logits = self._run(self.actor, x[sub]).masked_fill(~legal, -1e9) / cfg.temperature
                        if recompute:
                            logp = logits.log_softmax(1)
                            logp_l[dest] = logp.gather(1, action[dest, None])[:, 0]
                            pi = logp.exp()
                        else:
                            pi = logits.softmax(1)
                        v[dest] = (pi * q[sub].masked_fill(~legal, 0.0)).sum(1)
                        ent_sum -= (pi * pi.clamp(min=1e-12).log()).sum()
            G, delta = trace(qa, v, team, reward, index, cfg.lam)
            q_target = qa + G
            if cfg.lam_actor < 0:
                adv = qa - v + G
            else:
                # The same trajectories and pre-update values, another lambda for the actor only.
                G_a, _ = trace(qa, v, team, reward, index, cfg.lam_actor)
                if cfg.lam_actor_from_trick > 0:
                    use = row_trick(feat, self.dim) >= cfg.lam_actor_from_trick
                    G_a = torch.where(use, G_a, G)
                adv = qa - v + G_a
            ev = float(1.0 - (q_target - qa).var() / q_target.var().clamp(min=1e-12))
            if actor_batch is None:
                for i in range(0, n, 65536):
                    sl = torch.arange(i, min(i + 65536, n), device=dev)
                    choice[sl] = _unpack(maskp[sl], native.NUM_ACTIONS).sum(1) > 1
            # The critic against the deal's actual outcome from the actor's side: rollouts the
            # critic has not been trained on, and a target that does not involve the critic.
            mc = torch.where(team == 0, reward[deal], -reward[deal])
            mc_mse = float(((qa - mc) ** 2).mean()) / SCALE ** 2
            mc_ev = float(1.0 - ((qa - mc) ** 2).mean() / mc.var().clamp(min=1e-12))
            logp_shift = None
            if recompute:  # how far the sampler's own figures were from the learner's
                logp_shift = float((logp_l - logp_b).abs().mean())
                logp_b = logp_l
        self.last = {"adv": adv, "q_target": q_target, "logp_b": logp_b}  # for bench and check
        train_actor = self._warmup_step(mc_mse)
        # critic
        closs = []
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(n, device=dev)
            for i in range(0, n, cfg.minibatch):
                idx = perm[i:i + cfg.minibatch]
                if actor_batch is None:
                    _, xc, _ = batch(idx)
                else:
                    xc = torch.cat([_unpack(feat[idx], self.dim), _unpack(hid[idx], HIDDEN_BITS)], 1)
                pred = self._run(self.c_fwd, xc).gather(1, action[idx, None])[:, 0]
                loss = 0.5 * ((pred - q_target[idx]) ** 2).mean()
                self._apply(loss, self.opt_c, self.scale_c, self.critic)
                closs.append(float(loss.detach()) if actor_batch is None else loss.detach())
        if actor_batch is not None and closs:
            closs = torch.stack(closs[-10:]).tolist()
        # actor (after the critic warm-up)
        stats = {"kl": None, "clip_frac": None, "epochs": 0, "lr_actor": None}
        if train_actor:
            lr = self.actor_lr()
            for group in self.opt_a.param_groups:
                group["lr"] = lr
            a_norm = (adv - adv[choice].mean()) / (adv[choice].std() + 1e-8)
            for epoch in range(cfg.actor_epochs):
                perm = torch.randperm(n, device=dev)
                kls, clips = [], []
                for i in range(0, n, cfg.minibatch):
                    idx = perm[i:i + cfg.minibatch]
                    if actor_batch is None:
                        x, _, m = batch(idx)
                        loss, kl, clip = self._actor_loss(x, m, action[idx], logp_b[idx], a_norm[idx])
                        self._apply(loss, self.opt_a, self.scale_a, self.actor)
                    else:
                        # Keep the same PPO minibatch and optimizer cadence with bounded activations.
                        self.opt_a.zero_grad(set_to_none=True)
                        kl, clip = torch.zeros(2, device=dev)
                        for sub in idx.split(actor_batch):
                            x = _unpack(feat[sub], self.dim)
                            m = _unpack(maskp[sub], native.NUM_ACTIONS).bool()
                            loss, sub_kl, sub_clip = self._actor_loss(x, m, action[sub], logp_b[sub], a_norm[sub])
                            weight = len(sub) / len(idx)
                            self.scale_a.scale(loss * weight).backward()
                            kl += sub_kl * weight
                            clip += sub_clip * weight
                        self._step_grad(self.opt_a, self.scale_a, self.actor)
                    kls.append(float(kl) if actor_batch is None else kl)
                    clips.append(float(clip) if actor_batch is None else clip)
                if actor_batch is not None:
                    kls, clips = torch.stack((torch.stack(kls), torch.stack(clips))).tolist()
                stats = {"kl": float(np.mean(kls)), "clip_frac": float(np.mean(clips)), "epochs": epoch + 1,
                         "lr_actor": lr}
                if stats["kl"] > cfg.max_kl:
                    break
            if self.ema is not None:
                with torch.no_grad():
                    for averaged, live in zip(self.ema.parameters(), self.actor.parameters()):
                        averaged.lerp_(live, 1 - cfg.ema_decay)
            self.actor_iters += 1
        self.iteration += 1
        return {"iteration": self.iteration, "rows": n, "deals": cfg.games_per_iter,
                "critic_loss": float(np.mean(closs[-10:])) / SCALE ** 2,
                "mean_abs_delta": float(delta.abs().mean()) / SCALE, "adv_std": float(adv.std()) / SCALE,
                "critic_ev": ev, "critic_mc_mse": mc_mse, "critic_mc_ev": mc_ev,
                "choice_share": float(choice.float().mean()), "entropy": float(ent_sum) / n, "warmup": self.warm,
                "logp_shift": logp_shift, "prep_s": prep_s, **stats}

    def _warmup_step(self, mc_mse: float) -> bool:
        """Records the critic's error on this batch; True if the actor trains in this iteration."""
        cfg = self.cfg
        self.mc_hist.append(mc_mse)
        if self.warm:
            k, p = len(self.mc_hist) - 1, cfg.warmup_patience  # k = iterations the critic has trained
            if k >= cfg.warmup_max:
                self.warm = False
            elif k >= max(cfg.warmup_min, 2 * p - 1):
                # window means, not single batches: each batch's error is noisy, and the minimum
                # of many noisy values is biased low, which ended the warm-up too early
                before = float(np.mean(self.mc_hist[-2 * p:-p]))
                recent = float(np.mean(self.mc_hist[-p:]))
                if recent > (1.0 - cfg.warmup_tol) * before:
                    self.warm = False
        return not self.warm

    # ------------------------------------------------------------ evaluation
    def evaluate(self, base: int | None = None, seed: int | None = None, sampled: float = 0.0) -> dict:
        """Paired duplicate of the actor against every panel network: name -> [mean, 95% half-width]
        of the actor pair's match-equity change per deal. The same seed gives the same deals."""
        cfg = self.cfg
        base = base or cfg.eval_base
        env = self.env_eval if 8 * base <= self.env_eval.n else self._env(8 * base)

        def chooser(net):
            if sampled > 0:
                return lockstep.TorchSampler(net, self.dev, sampled, device.generator(self.dev, 7), self.encoder)
            return lockstep.TorchGreedy(net, self.dev, self.encoder)

        out = {}
        live_sooli = cfg.eval_sooli_play == "heuristic"
        if live_sooli:
            native.set_offer_model(None)
        try:
            for name, net in self.panel:
                vals = lockstep.duplicate_eval(env, chooser(self.actor), chooser(net), base, cfg.ruleset,
                                               C.c_uint64(seed if seed is not None else cfg.eval_seed), self.encoder)
                out[name] = lockstep.interval(vals)
        finally:
            if live_sooli:
                native.set_offer_model(self._offer)
        return out

    def _env(self, n: int) -> "native.Env":
        from tuppi_ai.best import EQUITY
        from tuppi_ai.equity import Equity
        env = native.Env(n, self.cfg.seed + 3, Equity.load(EQUITY).table, single_deal=True, encoder=self.encoder)
        env.set_sooli(play_heur=self.cfg.eval_sooli_play == "heuristic")
        return env

    def _judge(self, row: dict) -> None:
        """Evaluation, the best-so-far actor and the stop rule (all against the parent, panel[0])."""
        cfg = self.cfg
        result = self.evaluate()
        row["eval"] = result
        if self.ema is not None:
            self.save_ema()
        if not self.panel:
            return
        mean, half = result[self.panel[0][0]]
        if self.best["mean"] is None or mean > self.best["mean"]:
            self.best = {"mean": mean, "iteration": self.iteration}
            actor = self._actor_cpu()
            checkpoint.atomic_save(dict(config=actor.config, state=actor.state_dict(), iteration=self.iteration,
                                        eval=result), self.out / "best_actor.pt")
        self.below = self.below + 1 if mean + half < 0 else 0
        if cfg.stop_patience and self.below >= cfg.stop_patience:
            self.stopped = (f"guard: {self.below} evaluations significantly below {self.panel[0][0]} "
                            f"(last {mean:+.5f} +/- {half:.5f}); best_actor.pt is iteration {self.best['iteration']}")
            row["stopped"] = self.stopped

    # ------------------------------------------------------------ iteration
    def iterate(self) -> dict:
        cfg = self.cfg
        measure_compute = cfg.lr_clock == "counted_gpu_seconds" or self.actor_batch is not None
        if measure_compute:
            device.synchronize(self.dev)
        t0 = time.perf_counter()
        timing: dict = {}
        d = self.collect(timing)
        t_roll = time.perf_counter() - t0
        row = self.update(d)
        device.synchronize(self.dev)
        self.counted_gpu_seconds += time.perf_counter() - t0
        if measure_compute:
            row["counted_gpu_seconds"] = self.counted_gpu_seconds
        row["rollout_s"] = round(t_roll, 2)
        if timing:
            row["rollout_split"] = {k: round(float(timing[k]), 2) for k in ("choose", "sooli", "encode")}
        row["update_s"] = round(time.perf_counter() - t0 - t_roll, 2)
        if not self.warm and (self.actor_iters == 1 or (self.iteration - cfg.eval_offset) % cfg.eval_every == 0):
            self._judge(row)
        if cfg.milestone_every and self.iteration % cfg.milestone_every == 0 and not self.warm:
            self._milestone()
        row["total_s"] = round(time.perf_counter() - t0, 2)
        self.seconds += time.perf_counter() - t0
        row["hours"] = round(self.seconds / 3600, 3)
        self.last_row = row
        self.out.mkdir(parents=True, exist_ok=True)
        with open(self.out / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        if time.time() - self._last_save >= cfg.save_minutes * 60:
            self.save()
        return row

    def save_ema(self) -> None:
        checkpoint.atomic_save({"config": self.actor.config,
                                "state": {k: v.detach().cpu() for k, v in self.ema.state_dict().items()},
                                "iteration": self.iteration}, self.out / "ema_actor.pt")

    def _milestone(self) -> None:
        folder = self.out / "actors"
        folder.mkdir(parents=True, exist_ok=True)
        qmodel.save(self._actor_cpu(), folder / f"actor_{self.iteration:06d}.pt", iteration=self.iteration)
        files = sorted(folder.glob("actor_*.pt"))
        for old in files[:max(0, len(files) - self.cfg.keep_milestones)]:
            old.unlink()

    # ---------------------------------------------------------------- resume
    def _checkpoint_extra(self) -> dict:
        """Optional subclass metadata persisted inside the rotating checkpoint state."""
        return {}

    def _on_restore(self, saved: dict) -> None:
        """Optional subclass validation/restore hook invoked before loading rotating state."""
        pass

    def state(self) -> dict:
        cpu = lambda sd: {k: v.detach().cpu() for k, v in sd.items()}  # noqa: E731
        payload = {
            "config": asdict(self.cfg), "iteration": self.iteration,
            "actor_config": self.actor.config, "actor": cpu(self.actor.state_dict()),
            "ema": cpu(self.ema.state_dict()) if self.ema is not None else None,
            "actor_start_seconds": self.actor_start_seconds,
            "critic_config": self.critic.config, "critic": cpu(self.critic.state_dict()),
            "opt_a": self.opt_a.state_dict(), "opt_c": self.opt_c.state_dict(),
            "scale_a": self.scale_a.state_dict(), "scale_c": self.scale_c.state_dict(),
            "rng": int(self.rng.value), "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if self.dev.type == "cuda" else None,
            "gen": self.gen.get_state() if self.gen is not None else None,
            "gen_device": self.gen.device.type if self.gen is not None else None,
            "warm": self.warm, "actor_iters": self.actor_iters, "mc_hist": list(self.mc_hist),
            "below": self.below, "best": dict(self.best), "stopped": self.stopped, "seconds": self.seconds,
            "counted_gpu_seconds": self.counted_gpu_seconds,
            "last_row": self.last_row,
        }
        payload.update(self._checkpoint_extra())
        return payload

    def save(self) -> Path:
        path = self.store.save(self.state())
        self._last_save = time.time()
        return path

    def _restore(self) -> bool:
        s = self.store.load()
        if s is None:
            self._repair_log()
            return False
        if s["actor_config"] != self.actor.config or s["critic_config"] != self.critic.config:
            raise ValueError("the checkpoint's network shapes differ from this configuration")
        self._on_restore(s)
        self.actor.load_state_dict(s["actor"])
        if self.ema is not None:
            self.ema.load_state_dict(s.get("ema") or s["actor"])
        self.actor_start_seconds = s.get("actor_start_seconds")
        self.critic.load_state_dict(s["critic"])
        self.opt_a.load_state_dict(s["opt_a"])
        self.opt_c.load_state_dict(s["opt_c"])
        if s.get("scale_a") and self.scale_a.is_enabled():  # absent when the run was not fp16 before
            self.scale_a.load_state_dict(s["scale_a"])
            self.scale_c.load_state_dict(s["scale_c"])
        self.rng = C.c_uint64(s["rng"])
        torch.set_rng_state(s["torch_rng"])
        cuda_rng = s.get("cuda_rng")
        if self.dev.type == "cuda" and cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
        # A CPU smoke can open a Colab checkpoint. Each backend uses a different sampler RNG state.
        gen_device = s.get("gen_device", "cuda" if cuda_rng is not None else "cpu")
        if self.gen is not None and s.get("gen") is not None and gen_device == self.gen.device.type:
            self.gen.set_state(s["gen"])
        self.iteration, self.warm, self.actor_iters = s["iteration"], s["warm"], s["actor_iters"]
        self.mc_hist, self.below, self.best = list(s["mc_hist"]), s["below"], dict(s["best"])
        self.stopped, self.seconds = s["stopped"], s["seconds"]
        self.counted_gpu_seconds = s.get("counted_gpu_seconds", self.seconds)
        self.last_row = s.get("last_row")
        self._repair_log()
        return True

    def _repair_log(self) -> None:
        """Retain the latest row per committed iteration and restore the checkpoint's own row."""
        log = self.out / "log.jsonl"
        if not log.exists() and self.last_row is None:
            return
        rows = {}
        if log.exists():
            for line in log.read_text().splitlines():
                try:
                    iteration = json.loads(line)["iteration"]
                except json.JSONDecodeError:
                    continue  # a write may have been interrupted
                if iteration <= self.iteration:
                    rows[iteration] = line
        if self.last_row is not None:
            rows[self.last_row["iteration"]] = json.dumps(self.last_row)
        tmp = log.with_suffix(".jsonl.tmp")
        tmp.write_text("".join(rows[i] + "\n" for i in sorted(rows)))
        tmp.replace(log)


def brief(row: dict) -> str:
    """One short line per iteration for a notebook; log.jsonl has the full row."""
    parts = [f"{row['iteration']:6d}", f"{row['total_s']:6.1f}s (play {row['rollout_s']:.1f}, learn {row['update_s']:.1f})",
             f"critic fit {row['critic_mc_ev']:.3f}"]
    parts.append("actor frozen" if row["epochs"] == 0 else f"kl {row['kl']:.4f} x{row['epochs']}")
    parts.append(f"entropy {row['entropy']:.4f}")
    if "eval" in row:
        parts.append("EVAL " + ", ".join(f"{k} {v[0]:+.5f}+/-{v[1]:.5f}" for k, v in row["eval"].items()))
    if "stopped" in row:
        parts.append("STOPPED " + row["stopped"])
    return " | ".join(parts)


def main(argv=None, config_cls=None, learner_cls=None, description: str | None = None, line=None) -> None:
    """The command line of a run. Another learner (exploit.py) passes its own Config and Learner
    classes and, optionally, `line(row) -> str` for the per-iteration output."""
    Config_, Learner_ = config_cls or Config, learner_cls or Learner
    line = line or brief
    p = argparse.ArgumentParser(description=description or __doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--print", dest="show", choices=("brief", "json"), default="brief")
    p.add_argument("--print-every", type=int, default=1, help="brief lines: every Nth iteration (evaluations always)")
    p.add_argument("--out", type=Path, default=None, help="run directory (default training/runs/<name>)")
    p.add_argument("--hours", type=float, default=1.0)
    p.add_argument("--iterations", type=int, default=10**9)
    p.add_argument("--device", default=None)
    for f in fields(Config_):
        kind = json.loads if f.name == "actor_config" else type(f.default)
        p.add_argument("--" + f.name.replace("_", "-"), default=None,
                       type=(lambda s: s.lower() in ("1", "true")) if kind is bool else kind)
    a = p.parse_args(argv)
    out = a.out or REPO / "training" / "runs" / a.name
    given = {f.name: getattr(a, f.name) for f in fields(Config_) if getattr(a, f.name) is not None}
    saved = checkpoint.Rotating(out / "ckpt").load()
    base = saved["config"] if saved else {}
    cfg = Config_(**{**{k: v for k, v in base.items() if k in {f.name for f in fields(Config_)}}, **given})
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(asdict(cfg), indent=1))
    dev = device.pick(a.device)
    print(json.dumps({"run": a.name, "out": str(out), "resumed_from": saved["iteration"] if saved else None,
                      "threads": tn.threads(), **device.describe(dev)}), flush=True)
    learner = Learner_(cfg, out, dev)
    if getattr(learner, "critic_source", None) and not saved:
        print(json.dumps({"critic_from": learner.critic_source}), flush=True)
    # SIGTERM or Ctrl-C: finish the current iteration, save, exit (the notebook sends SIGTERM when
    # its cell is interrupted). A second signal stops at once.
    stop = {"asked": False}

    def ask_stop(signum, frame):
        if stop["asked"]:
            raise KeyboardInterrupt
        stop["asked"] = True
        print(f"signal {signum}: stopping after this iteration and saving", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, ask_stop)
    t_end = time.time() + 3600 * a.hours
    while (time.time() < t_end and learner.iteration < a.iterations and not learner.stopped
           and not stop["asked"]):
        row = learner.iterate()
        if a.show == "json":
            print(json.dumps(row), flush=True)
        elif "eval" in row or "stopped" in row or row["iteration"] % a.print_every == 0:
            print(line(row), flush=True)
    learner.save()
    reason = learner.stopped or ("stopped by a signal" if stop["asked"] else "time or iteration limit")
    print(json.dumps({"finished": reason, "iteration": learner.iteration,
                      "hours": round(learner.seconds / 3600, 3), "best": learner.best}), flush=True)


if __name__ == "__main__":
    main()
