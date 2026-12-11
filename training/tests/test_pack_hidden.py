"""pack_hidden (training/tuppi_train/hidden_bits.py) is bit-identical to the hosted
tuppi_ai.vrpo.pack_hidden (np.packbits path),
on random and real rollout inputs, after the copy to CPU or MPS and after the learner's unpack,
and one learner update with it equals one update with the original."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch
from conftest import RULESET, rng

import tuppi_train
from tuppi_train import vrpo_gpu
from tuppi_ai import native, vrpo
from tuppi_train import hidden_bits
from tuppi_ai.value import _unpack
from tuppi_ai.vrpo import HIDDEN_BITS
from tuppi_train.hidden_bits import pack_hidden, pack_hidden_reference

V1 = str(tuppi_train.MODELS / "vrpo1_actor_0504.pt")
DEVICES = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])


def deals(n: int, seed: int) -> np.ndarray:
    """Three disjoint 13-card hands per row, as the rollouts give them."""
    order = np.argsort(np.random.default_rng(seed).random((n, 52)), axis=1).astype(np.uint64)
    return np.stack([np.bitwise_or.reduce(np.uint64(1) << order[:, 13 * s:13 * s + 13], axis=1)
                     for s in range(3)], axis=1)


def inputs():
    g = np.random.default_rng(7)
    full = g.integers(0, 2**63, size=(5000, 3), dtype=np.uint64) | (
        g.integers(0, 2, size=(5000, 3), dtype=np.uint64) << np.uint64(63))   # bits 52-63 set too
    edges = np.array([[0, 0, 0], [2**52 - 1] * 3, [2**64 - 1] * 3, [1, 2**51, 2**12],
                      [2**51, 1, 2**51], [2**40 - 1, 2**24 - 1, 2**52 - 2**40]], dtype=np.uint64)
    return {"random_64bit": full, "edges": edges, "deals": deals(20000, 3), "empty": np.zeros((0, 3), np.uint64),
            "one_row": deals(1, 5), "strided": deals(4000, 9)[::2]}


@pytest.mark.parametrize("name", list(inputs()))
def test_bytes_identical(name):
    h = inputs()[name]
    a, b = pack_hidden_reference(h), pack_hidden(h)
    assert a.dtype == b.dtype == np.uint8 and a.shape == b.shape == (len(h), 20)
    assert b.flags.c_contiguous and b.flags.writeable
    assert np.array_equal(a, b)


@pytest.mark.parametrize("dev", DEVICES)
def test_tensors_identical_on_device(dev):
    for h in (inputs()["random_64bit"], deals(30000, 11)):
        ta = torch.from_numpy(pack_hidden_reference(h)).to(dev)
        tb = torch.from_numpy(pack_hidden(h)).to(dev)
        assert ta.dtype == tb.dtype and torch.equal(ta, tb)
        ua, ub = _unpack(ta, HIDDEN_BITS), _unpack(tb, HIDDEN_BITS)
        assert torch.equal(ua, ub)
        # and the unpacked bits are the cards: bit 52 * seat + card
        cards = ((h[:, :, None] >> np.arange(52, dtype=np.uint64)) & np.uint64(1)).reshape(len(h), 156)
        assert torch.equal(ub.cpu(), torch.from_numpy(cards.astype(np.float32)))


def test_real_rollout_and_update_identical(make_env, net1, tmp_path, monkeypatch):
    """Real rollout rows; one full learner update with the original pack equals one with the new."""
    torch.set_num_threads(1)
    games = 128
    d = native.ppo_rollouts(make_env(games), native.Mlp(net1), games, RULESET, rng(77))
    assert np.array_equal(pack_hidden_reference(d["hidden"]), pack_hidden(d["hidden"]))
    cfg = vrpo_gpu.Config(init=V1, panel="", games_per_iter=games, minibatch=2048, critic_width=64,
                          critic_blocks=1, warmup_max=0, actor_ramp=0, eval_every=10**9, eval_base=8,
                          milestone_every=0, seed=1)
    results = []
    for fn in (pack_hidden_reference, pack_hidden):
        monkeypatch.setattr(vrpo_gpu, "pack_hidden", fn)
        torch.manual_seed(4321)
        learner = vrpo_gpu.Learner(cfg, tmp_path / fn.__name__, torch.device("cpu"), resume=False)
        row = learner.update({k: v.copy() for k, v in d.items()})
        results.append((row, copy.deepcopy(learner.actor.state_dict()), copy.deepcopy(learner.critic.state_dict())))
    (r0, a0, c0), (r1, a1, c1) = results
    assert r1["epochs"] > 0
    for key in ("rows", "critic_loss", "mean_abs_delta", "adv_std", "critic_ev", "critic_mc_mse", "entropy",
                "kl", "clip_frac", "epochs"):
        assert r0[key] == r1[key], key
    for s0, s1 in ((a0, a1), (c0, c1)):
        assert s0.keys() == s1.keys() and all(torch.equal(s0[k], s1[k]) for k in s0)


def test_learner_uses_it_and_the_reference_is_the_hosted_original():
    assert vrpo_gpu.pack_hidden is pack_hidden
    assert pack_hidden_reference is vrpo.pack_hidden and hidden_bits.pack_hidden_reference is vrpo.pack_hidden
