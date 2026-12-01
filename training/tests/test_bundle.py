"""CPU checks for the overnight Colab experiments."""

from __future__ import annotations

import ctypes as C
import json

import numpy as np
import pytest
import torch

from tuppi_train import bake, bundle, checkpoint, distill_reg, equity_refit, lockstep, p4x, vrpo_gpu
from tuppi_ai import model, native
from tuppi_ai.equity import Equity


@pytest.fixture
def actor(tmp_path):
    torch.manual_seed(17)
    path = tmp_path / "actor.pt"
    model.save(model.QNet(16, 1, 2), path)
    return str(path)


def test_shrink_and_distill_resume(actor, tmp_path, monkeypatch):
    logits = torch.zeros((2, 4))
    legal = torch.tensor([[True, True, True, False], [True, True, False, False]])
    prior, improved = distill_reg.targets(
        logits, legal, torch.tensor([[0, 1], [1, 255]]), torch.tensor([2, 1]),
        torch.tensor([[0., 0.008], [0., float("nan")]]),
        torch.tensor([[0., 0.004], [0., float("nan")]]), 0.004)
    torch.testing.assert_close(improved[0, :2].exp(), torch.softmax(torch.tensor([0., 1.]), 0) * (2 / 3))
    torch.testing.assert_close(improved[0, 2:], prior[0, 2:])
    torch.testing.assert_close(improved[1], prior[1])
    torch.testing.assert_close(improved.exp().sum(1), torch.ones(2))

    dev = torch.device("cpu")
    labels = tmp_path / "labels"
    bundle.smoke_labels(labels, actor, dev)
    opts = dict(batch=32, passes=1)
    out = tmp_path / "resume"
    times = iter([0., 0., 0., 2.])
    with monkeypatch.context() as m:
        m.setattr(distill_reg, "time", type("Clock", (), {"monotonic": staticmethod(lambda: next(times))}))
        partial = distill_reg.fit(labels, actor, out, 0.003, dev, until=1, **opts)
    assert not partial["complete"] and partial["steps"] == 1
    resumed = distill_reg.fit(labels, actor, out, 0.003, dev, **opts)
    full = distill_reg.fit(labels, actor, tmp_path / "full", 0.003, dev, **opts)
    assert resumed["heldout_rows"] == 1
    assert resumed["heldout_kl"] == full["heldout_kl"] and np.isfinite(resumed["loss"])
    before, after, want = [model.load(path) for path in (actor, out / "student_tau0.003.pt",
                                                        tmp_path / "full/student_tau0.003.pt")]
    assert any(not torch.equal(a, b) for a, b in zip(before.parameters(), after.parameters()))
    for w, a in zip(want.parameters(), after.parameters()):
        torch.testing.assert_close(w, a, atol=0, rtol=0)


@pytest.mark.parametrize("encoder", [1, 2])
def test_h5_teacher_from_engine_observation(encoder):
    own = [1, 3, 4, 7, 14, 15]
    d = native.TcDeal()
    d.phase = native.PH_PLAY
    d.ruleset, d.trick_size = 3, 4
    d.soolaaja = d.given = d.returned = -1
    d.hand[0] = sum(1 << c for c in own)
    d.n_played = 4
    d.play_card[:4], d.play_seat[:4] = [2, 16, 27, 40], [1, 2, 3, 0]
    d.n_shows, d.show_card[0], d.show_seat[0] = 1, 4, 0
    outputs = []
    for hidden_hand in (1 << 5, 1 << 9):
        d.hand[1] = hidden_hand
        obs = native.observe(d, 0)
        x = torch.from_numpy(native.encode(obs, encoder=encoder))[None, :]
        legal = torch.zeros((1, native.NUM_ACTIONS), dtype=torch.bool)
        legal[0, native.legal_obs(obs)] = True
        logp = torch.full(legal.shape, -1e9)
        logp[0, own] = torch.tensor([0.1, 0.2, 0.1, 0.1, 0.2, 0.3]).log()
        policy = bake.rank_canonical(x, legal, logp).exp()
        torch.testing.assert_close(policy[0, own], torch.tensor([0.3, 0., 0.1, 0.1, 0.5, 0.]))
        outputs.append(x)
    torch.testing.assert_close(*outputs)
    d.n_played = 1  # the rank between 1 and 3 is still in the current trick
    obs = native.observe(d, 0)
    x = torch.from_numpy(native.encode(obs, encoder=encoder))[None, :]
    legal.zero_()
    legal[0, native.legal_obs(obs)] = True
    logp = torch.log_softmax(torch.zeros_like(logp).masked_fill(~legal, -1e9), 1)
    torch.testing.assert_close(bake.rank_canonical(x, legal, logp), logp)


def test_equity_recovers_incumbent():
    incumbent = Equity.load(equity_refit.EQUITY)
    counts = np.zeros((2, 256), np.int64)
    for i, n, law in ((0, 10085, incumbent.model.points_given_other),
                      (1, 9915, incumbent.model.points_given_dealer)):
        for points, probability in law.items():
            counts[i, points] = round(n * probability)
    fitted = equity_refit.fit_model(counts, incumbent.model)
    assert fitted == incumbent.model
    table, report = equity_refit.solve(fitted)
    np.testing.assert_allclose(table, incumbent.table, atol=1e-11, rtol=0)
    np.testing.assert_allclose(table, json.loads(equity_refit.EQUITY.read_text())["table"], atol=1e-10, rtol=0)
    conditional, metrics = equity_refit.solve(fitted, [[fitted, fitted]] * 4)
    np.testing.assert_array_equal(conditional, table)
    assert metrics == report and 30 < report["deals_per_match"] < 40 and 0.3 < report["zero_share"] < 0.4


def test_vrpo_switch_only_changes_sooli_tricks(actor, tmp_path, monkeypatch):
    # Seed 243 with seat 2 dealing and high-id legal choices gets an accepted sooli.
    net_rows, endings = [], []
    monkeypatch.setattr(vrpo_gpu.lockstep, "TorchSampler", lambda *a, **kw: choose)

    def choose(feat, mask, idx, team):
        legal = lockstep.unpack_mask(mask)
        return (legal * (1 + np.arange(legal.shape[1]))).argmax(1).astype(np.uint8), None

    starts = (np.zeros((1, 2), np.uint8), np.array([2], np.uint8), np.array([243], np.uint64))
    for play in ("solver", "heuristic"):
        cfg = vrpo_gpu.Config(init=actor, panel="", games_per_iter=1, eval_base=2, sooli_play=play,
                              critic_width=16, critic_blocks=1, scores=f"visits:{bundle.VISITS}")
        learner = vrpo_gpu.Learner(cfg, tmp_path / play, torch.device("cpu"))
        monkeypatch.setattr(learner.visits, "rollout_starts", lambda *_: starts)
        net_rows.append(learner.collect())
        state, index = np.zeros(1, np.dtype(native.TcDeal)), np.zeros(1, np.int32)
        lockstep.lib.tc_ls_copy_states(learner.env._h, index.ctypes.data, 1, state.ctypes.data)
        endings.append(state)
    for key in net_rows[0]:
        if key != "reward":
            np.testing.assert_array_equal(net_rows[0][key], net_rows[1][key])
    for field in ("show_card", "decision_accept", "soolaaja", "given", "returned"):
        np.testing.assert_array_equal(endings[0][field], endings[1][field])
    assert endings[0]["soolaaja"][0] >= 0
    assert endings[0]["winner_team"][0] != endings[1]["winner_team"][0]
    assert net_rows[0]["reward"][0] != net_rows[1]["reward"][0]


def test_bundle_smoke_cpu(actor, tmp_path):
    args = ["--drive", str(tmp_path), "--small", actor, "--device", "cpu", "--threads", "1"]
    bundle.main(["smoke", *args])
    root = tmp_path / "runs/bundle_20261129"
    state_path = root / "smoke/p5/ckpt"
    state = checkpoint.Rotating(state_path).load()
    assert state["actor_iters"] == 2 and state["ema"] is not None
    assert state["config"]["sooli_play"] == "heuristic"
    bundle.main(["smoke", *args])
    assert checkpoint.Rotating(state_path).load()["saved_at"] == state["saved_at"]
    bundle.main(["summary", "--drive", str(tmp_path)])
    summary = json.loads((root / "SUMMARY.json").read_text())
    assert summary["parts"]["smoke"]["complete"]
    contrast = json.loads((root / "smoke/SUMMARY.json").read_text())["p5_minus_p4"]
    assert contrast["ema_actor"]["matches"]["n"] == 8


def test_p4x_smoke_cpu(actor, tmp_path):
    p4x.main(["smoke", "--drive", str(tmp_path), "--small", actor, "--device", "cpu", "--threads", "1"])
    root = tmp_path / p4x.ROOT
    result = p4x.read_json(root / "smoke/result.json")
    assert result == dict(complete=True, fork=True, constant_lr=True, resumed=True, chunk_provenance=True)
    (root / "SUMMARY.json").write_text("{}")
    p4x.main(["summary", "--drive", str(tmp_path)])
    assert p4x.read_json(root / "SUMMARY.json")["parts"]["smoke"] == result


def test_p4x_paired_bounds(tmp_path):
    sizes = dict(zero=4, weighted=4, matches=4)
    arms = dict(p4x="extension", p4="original")
    equity_refit.write_json(tmp_path / "seed_manifest.json", dict(
        seeds=p4x.SEEDS, sizes=sizes, chunk=4, parent_sha256="parent", actors=arms))

    def write_chunk(arm, mode, values):
        hashes = dict(actor_sha256=arms[arm], parent_sha256="parent")
        provenance = bundle.chunk_provenance(hashes, mode, 0, 4, p4x.SEEDS[mode])
        equity_refit.write_json(tmp_path / "screen" / arm / f"{mode}_000000.json",
                               dict(values=values, provenance=provenance, lengths=[10] * 8))

    reference = np.array([-.1, .1, -.1, .1])
    for mode in ("zero", "weighted"):
        write_chunk("p4", mode, reference.tolist())
        write_chunk("p4x", mode, (reference + 0.001).tolist())
    write_chunk("p4", "matches", [0, .5, .5, 1])
    write_chunk("p4x", "matches", [.5, .5, .5, 1])
    result = p4x.paired_contrasts(tmp_path)
    assert result["replace_p4"]
    assert result["p4x_minus_p4"]["weighted"]["ci95"] == pytest.approx([0.001, 0.001])
    assert result["p4x_minus_p4"]["matches"]["mean"] == 0.125
    write_chunk("p4x", "weighted", reference.tolist())
    assert not p4x.paired_contrasts(tmp_path)["replace_p4"]
