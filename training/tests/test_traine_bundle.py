"""Training (e) first-session bundle: actor-only trace, fork, rules and a toy end-to-end run (CPU)."""

from __future__ import annotations

import ctypes as C
import math
import time

import numpy as np
import pytest
import torch

from tuppi_train import bundle, checkpoint, lockstep, traine_bundle as tb, vrpo_gpu
from tuppi_train.arch_bundle import configure_runtime
from tuppi_ai import native


def _toy_cfg(**kw):
    cfg = dict(init=str(bundle.SMALL), panel=str(bundle.SMALL), games_per_iter=8, minibatch=64, critic_width=16,
               critic_blocks=1, critic_epochs=1, actor_epochs=1, warmup_min=0, warmup_max=0, actor_ramp=0,
               eval_every=1000, eval_base=8, save_minutes=1e9, milestone_every=0, seed=7)
    cfg.update(kw)
    return vrpo_gpu.Config(**cfg)


def _state(learner):
    return {k: v.detach().clone() for k, v in learner.actor.state_dict().items()}, \
        {k: v.detach().clone() for k, v in learner.critic.state_dict().items()}


def _one_update(tmp_path, name, **kw):
    torch.manual_seed(0)
    learner = vrpo_gpu.Learner(_toy_cfg(**kw), tmp_path / name, torch.device("cpu"), resume=False)
    learner.iterate()
    return learner


def test_row_trick_counts_four_rows_per_trick(table):
    net = tb.arch_bundle.arch.load(bundle.SMALL, "cpu")
    env = native.Env(64, 1, table, single_deal=True, encoder=net.encoder)
    env.set_sooli(play_heur=False)
    sampler = lockstep.TorchSampler(net, torch.device("cpu"), 1.0, torch.Generator().manual_seed(1), net.encoder)
    d = lockstep.rollouts(env, sampler, 64, 3, C.c_uint64(5), net.encoder)
    trick = vrpo_gpu.row_trick(torch.from_numpy(d["feat"]), native.feature_dim(net.encoder)).numpy()
    played = 0
    for g in range(64):
        rows = np.where(d["deal"] == g)[0]
        t = trick[rows[np.argsort(d["step"][rows])]]
        assert np.all(np.diff(t) >= 0)
        counts = np.bincount(t, minlength=14)
        assert 1 <= counts[0] <= 4
        if counts[1:].sum():
            played += 1
            assert np.all(counts[1:] == 4)
    assert played >= 60


def test_lam_actor_default_and_equal_lambda_are_the_original_update(tmp_path):
    base = _state(_one_update(tmp_path, "base"))
    same = _state(_one_update(tmp_path, "same", lam_actor=0.95))
    for a, b in zip(base, same):
        for k in a:
            assert torch.equal(a[k], b[k]), k


def test_l_changes_only_the_actor(tmp_path):
    base_actor, base_critic = _state(_one_update(tmp_path, "base"))
    l_actor, l_critic = _state(_one_update(tmp_path, "l", lam_actor=0.8, lam_actor_from_trick=5))
    for k in base_critic:
        assert torch.equal(base_critic[k], l_critic[k]), k
    assert any(not torch.equal(base_actor[k], l_actor[k]) for k in base_actor)


def test_lam_actor_from_late_trick_only_uses_late_rows(tmp_path):
    # with the threshold beyond the last trick no row uses lam_actor: identical to the original update
    base = _state(_one_update(tmp_path, "base"))
    none = _state(_one_update(tmp_path, "none", lam_actor=0.5, lam_actor_from_trick=14))
    for a, b in zip(base, none):
        for k in a:
            assert torch.equal(a[k], b[k]), k


def test_eval_offset_moves_the_monitor_cadence(tmp_path):
    learner = vrpo_gpu.Learner(_toy_cfg(eval_every=3, eval_offset=1), tmp_path / "off", torch.device("cpu"),
                               resume=False)
    evals = [("eval" in learner.iterate()) for _ in range(4)]
    assert evals == [True, False, False, True]   # first actor update, then iteration 4 = 1 + 3


def test_rules():
    assert tb.alpha_per_attempt(("c0", "l")) == pytest.approx(0.025 / 6)
    assert tb.z_critical(0.025) == pytest.approx(1.95996, abs=1e-4)
    w = dict(z=3.0, nonzero=60, ci95=[0.0, 0.1])
    assert tb.attempt_verdict(w, dict(ci95=[-0.0004, 0.0]), 0.025 / 6)["passed"]
    assert not tb.attempt_verdict(w, dict(ci95=[-0.0006, 0.0]), 0.025 / 6)["passed"]
    assert not tb.attempt_verdict({**w, "z": 2.6}, dict(ci95=[0.0, 0.0]), 0.025 / 6)["passed"]
    assert not tb.attempt_verdict({**w, "nonzero": 10}, dict(ci95=[0.0, 0.0]), 0.025 / 6)["passed"]
    # kill: only after 1 counted hour, two consecutive readings below -0.0010
    s = tb.kill_update(0, -0.002, 0.5)
    assert s == 0
    s = tb.kill_update(tb.kill_update(0, -0.002, 1.1), -0.0011, 1.2)
    assert s == 2
    assert tb.kill_update(1, -0.0009, 1.3) == 0
    # health
    h = {}
    row = dict(iteration=1, critic_loss=1.0, entropy=1.0, adv_std=1.0, kl=0.03)
    for _ in range(9):
        assert tb.health_update(h, row) == ""
    assert "KL" in tb.health_update(h, row)
    assert "entropy" in tb.health_update({"entropy0": 1.0}, dict(row, kl=0.0, entropy=0.69))
    with pytest.raises(RuntimeError):
        tb.health_update({}, dict(row, critic_loss=math.nan))
    # nomination
    c = [dict(arm="c0", horizon=1.0, attempt_passed=True, attribution_weighted_mean=0.0004),
         dict(arm="l", horizon=1.0, attempt_passed=True, attribution_weighted_mean=0.0004),
         dict(arm="l", horizon=2.5, attempt_passed=False, attribution_weighted_mean=0.0009)]
    assert tb.nominate(c)["arm"] == "c0"
    assert tb.nominate([dict(c[2])]) is None
    assert tb.attempt_seed("l", 2, "zero") == tb.ATTEMPT_SEED_BASE + 10**7 + 2 * 10**6 + 5 * 10**5


def test_toy_bundle_end_to_end(tmp_path):
    dev = torch.device("cpu")
    result = tb.smoke(tmp_path / "root", bundle.SMALL, dev, time.monotonic() + 1800)
    assert result["complete"], result["checks"]


def test_toy_arm_pauses_and_resumes(tmp_path):
    dev = torch.device("cpu")
    src = tb._build_toy_source(tmp_path / "src", bundle.SMALL, dev)
    r = tb.TraineBundle(tmp_path, dev, toy=True, p4_best=src / "best_actor.pt", source=src, source_iteration=1,
                        early_stop=False)
    paused = r.vrpo("c0", time.monotonic() - 1)          # deadline already passed: fork, save, pause
    assert not paused["complete"] and paused["iterations"] == 1
    done = r.vrpo("c0", time.monotonic() + 1800)
    assert done["complete"] and done["status"] == "completed_budget"
    assert set(done["horizons"]) == {"1.00", "1.75", "2.50"}
    assert r.vrpo("c0", time.monotonic() + 1800) == done   # complete arms are returned as recorded
    ckpt = checkpoint.Rotating(tmp_path / tb.ROOT / "vrpo_c0" / "ckpt").load()
    assert ckpt["iteration"] == 5 and ckpt["counted_gpu_seconds"] > 0


def test_toy_early_stop_on_a_passing_attempt(tmp_path, monkeypatch):
    dev = torch.device("cpu")
    src = tb._build_toy_source(tmp_path / "src", bundle.SMALL, dev)
    monkeypatch.setattr(tb, "attempt_verdict", lambda w, z, alpha: dict(passed=True, checks={}, alpha=alpha,
                                                                         z_critical=0.0))
    r = tb.TraineBundle(tmp_path, dev, toy=True, p4_best=src / "best_actor.pt", source=src, source_iteration=1)
    res = r.vrpo("c0", time.monotonic() + 1800)
    assert res["status"] == "efficacy_pass" and set(res["horizons"]) == {"1.00"}
    assert res["iterations"] == 1 + tb.TOY_HORIZON_ITERS[0]
    r.vrpo("l", time.monotonic() + 1800)
    cmp_res = r.compare(time.monotonic() + 1800)
    assert cmp_res["nominated"]["horizon"] == 1.0
    assert "l_minus_c0@1.00" in cmp_res["contrasts"]
