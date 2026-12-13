"""Mac-side diagnostic for training (e) arm L before any Colab run (no training, no weights written).

From a forked arm directory (traine_bundle.TraineBundle.open), one batch of on-policy deals is collected
with the start network; C0's and L's advantages are computed from the same rollouts and the same
pre-update networks. Reports bit-identity of the critic targets, advantage spread and correlation per
phase, and the cosine between the policy gradients of two disjoint halves of the deals (by deal parity)
under each advantage. See audit_deliverables/tuppi_training_e_design_20261210/diag/CRITERION.md.

    python -m tuppi_train.traine_diag --arm-dir <run>/vrpo_l --games 4096 --out diag.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import device, tn, vrpo_gpu
from .arch_bundle import configure_runtime
from .traine_bundle import TraineLearner
from tuppi_ai import native
from tuppi_ai.value import _unpack
from tuppi_ai.vrpo import HIDDEN_BITS, SCALE, trace

PHASES = (("bids", 0, 0), ("t1-4", 1, 4), ("t5-8", 5, 8), ("t9-13", 9, 13))


def _grad(learner, x, m, action, logp_b, adv, rows) -> torch.Tensor:
    learner.actor.zero_grad(set_to_none=True)
    loss_sum = 0.0
    for i in range(0, len(rows), 8192):
        r = rows[i:i + 8192]
        logp_all = torch.log_softmax(learner._logits(x[r], m[r]), 1)
        logp = logp_all.gather(1, action[r, None])[:, 0]
        ratio = torch.exp(logp - logp_b[r])
        loss = -(ratio * adv[r]).sum() / len(rows)
        loss.backward()
        loss_sum += float(loss)
    return torch.cat([p.grad.flatten() for p in learner.actor.parameters()]).clone()


def run(arm_dir: Path, games: int, dev: torch.device) -> dict:
    inputs = json.loads((arm_dir / "inputs.json").read_text())
    cfg = vrpo_gpu.Config(**inputs["config"])
    cfg.games_per_iter, cfg.eval_base = games, 8
    fp = configure_runtime(dev, tf32=True)
    learner = TraineLearner(cfg, arm_dir, dev, runtime_fp=fp, allow_runtime_change=True)
    native.set_offer_model(learner._offer)
    t0 = time.perf_counter()
    d = learner.collect()
    t_roll = time.perf_counter() - t0
    n = len(d["action"])
    feat = torch.from_numpy(d["feat"]).to(dev)
    from .hidden_bits import pack_hidden
    hid = torch.from_numpy(pack_hidden(d["hidden"])).to(dev)
    maskp = torch.from_numpy(d["mask"]).to(dev)
    action = torch.from_numpy(d["action"].astype(np.int64)).to(dev)
    logp_b = torch.from_numpy(d["logp"]).to(dev)
    team = torch.from_numpy(d["team"].astype(np.int64)).to(dev)
    deal = torch.from_numpy(d["deal"].astype(np.int64)).to(dev)
    reward = torch.from_numpy(d["reward"]).to(dev) * SCALE
    T = int(d["step"].max()) + 1
    index = torch.full((games, T), -1, dtype=torch.long, device=dev)
    index[deal, torch.from_numpy(d["step"].astype(np.int64)).to(dev)] = torch.arange(n, device=dev)
    x = _unpack(feat, learner.dim)
    m = _unpack(maskp, native.NUM_ACTIONS).bool()
    with torch.no_grad():
        qa, v = torch.zeros(n), torch.zeros(n)
        for i in range(0, n, 16384):
            sl = slice(i, i + 16384)
            q = learner.critic(torch.cat([x[sl], _unpack(hid[sl], HIDDEN_BITS)], 1))
            qa[sl] = q.gather(1, action[sl, None])[:, 0]
            pi = torch.softmax(learner._logits(x[sl], m[sl]), 1)
            v[sl] = (pi * q.masked_fill(~m[sl], 0.0)).sum(1)
        G, _ = trace(qa, v, team, reward, index, cfg.lam)
        Ga, _ = trace(qa, v, team, reward, index, cfg.lam_actor if cfg.lam_actor >= 0 else cfg.lam)
        trick = vrpo_gpu.row_trick(feat, learner.dim)
        late = trick >= cfg.lam_actor_from_trick if cfg.lam_actor_from_trick > 0 else torch.ones_like(trick, dtype=torch.bool)
        adv_c0 = qa - v + G
        adv_l = qa - v + torch.where(late, Ga, G)
        choice = m.sum(1) > 1
    finite = bool(torch.isfinite(adv_c0).all() and torch.isfinite(adv_l).all())
    phases = {}
    for name, lo, hi in PHASES:
        sel = choice & (trick >= lo) & (trick <= hi)
        a, b = adv_c0[sel] / SCALE, adv_l[sel] / SCALE
        phases[name] = dict(choice_rows=int(sel.sum()), share=float(sel.float().sum() / choice.float().sum()),
                            std_c0=float(a.std()), std_l=float(b.std()),
                            corr=float(torch.corrcoef(torch.stack([a, b]))[0, 1]) if len(a) > 2 else None)
    out = {}
    for label, adv in (("c0", adv_c0), ("l", adv_l)):
        a_norm = (adv - adv[choice].mean()) / (adv[choice].std() + 1e-8)
        halves = [torch.nonzero(choice & (deal % 2 == k)).flatten() for k in (0, 1)]
        g0, g1 = (_grad(learner, x, m, action, logp_b, a_norm, h) for h in halves)
        late_halves = [h[late[h]] for h in halves]
        l0, l1 = (_grad(learner, x, m, action, logp_b, a_norm, h) for h in late_halves)
        out[label] = dict(half_cosine=float(torch.nn.functional.cosine_similarity(g0, g1, 0)),
                          half_cosine_late_rows=float(torch.nn.functional.cosine_similarity(l0, l1, 0)),
                          grad_norm=float((g0.norm() + g1.norm()) / 2))
    native.set_offer_model(None)
    return dict(arm_dir=str(arm_dir), source=inputs["source"]["sha256"], games=games, rows=n,
                choice_rows=int(choice.sum()), rollout_s=round(t_roll, 1),
                finite=finite, critic_identity="update-level check: tests/test_traine_bundle.py and smoke (l_critic_identical)",
                lam=cfg.lam, lam_actor=cfg.lam_actor, from_trick=cfg.lam_actor_from_trick,
                phases=phases, gradients=out,
                reading=("healthy" if out["l"]["half_cosine"] >= out["c0"]["half_cosine"] - 0.02 else "noisier"))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--arm-dir", type=Path, required=True)
    p.add_argument("--games", type=int, default=2048)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    tn.use_cpus(a.threads)
    torch.set_num_threads(a.threads)
    res = run(a.arm_dir, a.games, device.pick(a.device))
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
