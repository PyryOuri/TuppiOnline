"""CPU coverage of the architecture experiment through the native lockstep engine."""

from dataclasses import replace
import json
import math

import numpy as np
import pytest
import torch

from tuppi_ai import model as qmodel, native
from tuppi_ai.value import VNet
from tuppi_train import MODELS, arch, arch_distill, checkpoint, symmetry, vrpo_gpu

CPU = torch.device("cpu")
ARMS = (
    {"arch": "mlp", "width": 12, "blocks": 2},
    {"arch": "mlp", "width": 24, "blocks": 3},
    {"arch": "cardformer", "width": 16, "blocks": 1, "heads": 4},
)


@pytest.mark.parametrize("config", ARMS, ids=("a0", "a1", "a2"))
def test_actor_roundtrip(config, tmp_path):
    net = arch.build(config)
    x = torch.randint(0, 2, (7, native.feature_dim(2)))
    logits = net(x)
    assert net.encoder == 2 and logits.shape == (len(x), 156)
    loss = torch.nn.functional.cross_entropy(logits, torch.arange(len(x)))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters())
    path = tmp_path / "actor.pt"
    qmodel.save(net, path)
    loaded = arch.load(path, CPU)
    assert loaded.config == net.config
    assert torch.equal(loaded(x), logits)
    assert torch.equal(symmetry.load_net(str(path), CPU)(x), logits)


def test_a0_reproduces_legacy_qnet_bitwise():
    path = MODELS / "vrpo4_final.pt"
    old = qmodel.load(path)
    new = arch.build(dict(arch="mlp", width=768, blocks=4, encoder=2))
    new.load_state_dict(old.state_dict())
    x = torch.randint(0, 2, (13, native.feature_dim(2)), generator=torch.Generator().manual_seed(7))
    assert type(new) is qmodel.QNet and new.config == old.config
    assert torch.equal(new(x), old(x))
    assert torch.equal(arch.load(path)(x), old(x))


def test_cardformer_layout_partitions_encoder_and_derives_card_local_signals():
    cards, context = arch.token_columns()
    assert cards.shape == (52, 35) and context.shape == (131,)
    assert np.array_equal(np.sort(np.r_[cards.ravel(), context]), np.arange(1951))
    for suits in symmetry.ALL_PERMS:
        feature_image = symmetry.feature_image(suits)
        assert np.array_equal(feature_image[cards], cards[symmetry.card_perm(suits)])
        assert np.array_equal(np.sort(feature_image[context]), context)

    def token_input(module, args):
        card_input.append(args[0].detach())

    card_input = []
    net = arch.build(ARMS[2])
    net.card_in.register_forward_pre_hook(token_input)
    x = torch.zeros(1, 1951)
    card, seat = 28, 1
    x[0, symmetry._F_SHOW + 56 * seat + card] = 1
    x[0, symmetry._F_SHOWN_HELD + seat] = 1
    x[0, symmetry._F_VOID + 2] = 1
    net(x)
    derived = card_input[0][0, :, 35:]
    assert derived[:, 0].nonzero().flatten().tolist() == list(range(26, 39))
    assert derived[:, 4].nonzero().flatten().tolist() == [card]
    assert derived.sum() == 14


def test_learner_cardformer_lockstep_resume_and_exports(tmp_path, monkeypatch):
    monkeypatch.setattr(arch.Cardformer, "forward_batch_size", 16)
    panel = tmp_path / "panel.pt"
    qmodel.save(arch.build(ARMS[0]), panel)
    cfg = vrpo_gpu.Config(init="", actor_config=ARMS[2], panel=str(panel), games_per_iter=8, minibatch=96,
                          critic_width=12, critic_blocks=1, critic_epochs=1, actor_epochs=1,
                          warmup_max=0, eval_base=2, milestone_every=1, eval_sooli_play="heuristic",
                          sooli_play="heuristic", ema_decay=0.9, recompute_logp=True)
    run = vrpo_gpu.Learner(cfg, tmp_path, CPU)
    critic_batches = []
    hook = run.critic.register_forward_pre_hook(lambda module, args: critic_batches.append(len(args[0])))
    rolled = run.iterate()
    hook.remove()
    assert critic_batches[0] == rolled["rows"] > run.actor_batch
    assert max(critic_batches[1:]) == cfg.minibatch
    assert rolled["epochs"] == 1 and math.isfinite(rolled["kl"]) and math.isfinite(rolled["critic_loss"])
    assert rolled["counted_gpu_seconds"] == run.counted_gpu_seconds
    assert 0 < run.counted_gpu_seconds <= run.seconds
    run.save()
    last = run.iterate()
    expected = run.state()

    for path in ("actors/actor_000001.pt", "ema_actor.pt", "best_actor.pt"):
        assert arch.load(tmp_path / path).config == run.actor.config
    resumed = vrpo_gpu.Learner(cfg, tmp_path, CPU)
    assert resumed.iteration == 1 and resumed.counted_gpu_seconds == run.store.load()["counted_gpu_seconds"]
    got = resumed.iterate()
    for metric in ("kl", "clip_frac", "critic_loss", "logp_shift"):
        assert last[metric] == got[metric]
    actual = resumed.state()
    for part in ("actor", "critic", "ema"):
        assert all(torch.equal(value, actual[part][k]) for k, value in expected[part].items())


def test_learner_restores_a_legacy_checkpoint(tmp_path):
    cfg = vrpo_gpu.Config(init=str(MODELS / "vrpo4_final.pt"), panel="", games_per_iter=1,
                          eval_base=1, critic_width=8, critic_blocks=1)
    run = vrpo_gpu.Learner(cfg, tmp_path, CPU)
    state = run.state()
    state["config"].pop("actor_config")
    state["config"].pop("lr_clock")
    state.pop("counted_gpu_seconds")
    state.pop("gen_device")
    cuda_rng = torch.zeros(16, dtype=torch.uint8)
    state.update(iteration=302, seconds=100.0, cuda_rng=[cuda_rng], gen=cuda_rng)
    run.store.save(state)
    resumed = vrpo_gpu.Learner(vrpo_gpu.Config(**state["config"]), tmp_path, CPU)
    assert resumed.iteration == 302 and resumed.seconds == resumed.counted_gpu_seconds == 100.0
    assert all(torch.equal(v, resumed.actor.state_dict()[k]) for k, v in state["actor"].items())


@pytest.mark.parametrize("student", ARMS, ids=("a0", "a1", "a2"))
def test_distiller_fresh_split_and_resume(student, tmp_path, monkeypatch):
    monkeypatch.setattr(arch.Cardformer, "forward_batch_size", 4)
    teacher_path = tmp_path / "teacher.pt"
    teacher = arch.build(ARMS[0])
    with torch.no_grad():
        teacher.out.bias.fill_(0.25)
    qmodel.save(teacher, teacher_path)
    config = arch_distill.Config(str(teacher_path), student=student, decisions=1000, steps=4,
                                  games_per_chunk=8, heldout_games=3, batch=8, amp="off", save_steps=2)
    out = tmp_path / "resumed"
    distiller = arch_distill.Distiller(config, out, CPU)
    assert distiller.teacher.play_views == tuple(range(24)) and distiller.teacher.views == symmetry.EXACT
    if student == ARMS[0]:
        assert not torch.equal(distiller.student.out.bias, teacher.out.bias)
    paused = distiller.run(max_steps=2)
    saved = checkpoint.Rotating(out / "ckpt").load()
    assert not paused["complete"] and saved["iteration"] == paused["steps"] == 2
    assert paused["counted_gpu_seconds"] == saved["counted_gpu_seconds"] > 0
    same = arch_distill.fit(config, out, CPU, max_counted_gpu_seconds=paused["counted_gpu_seconds"])
    assert same == paused

    alternate_path = tmp_path / "teacher_alias.pt"
    alternate_path.symlink_to(teacher_path)
    resumed_config = replace(config, teacher=str(alternate_path), student=arch.model_config(student), save_steps=1)
    resumed_run = arch_distill.Distiller(resumed_config, out, CPU)
    assert saved["chunk_data"] is not None
    collect = resumed_run._collect

    def heldout_only(games, seed, limit=None):
        assert seed == resumed_run.manifest["heldout_seed"]
        return collect(games, seed, limit)

    monkeypatch.setattr(resumed_run, "_collect", heldout_only)
    resumed = resumed_run.run()
    full_out = tmp_path / "uninterrupted"
    full = arch_distill.fit(config, full_out, CPU)
    assert resumed["complete"] and resumed["steps"] == 4
    assert resumed["counted_gpu_seconds"] > paused["counted_gpu_seconds"]
    assert all(math.isfinite(resumed[k]) and resumed[k] == full[k] for k in ("loss", "heldout_kl", "argmax_agreement"))
    result = arch.load(out / "student.pt")
    assert result.config == arch.model_config(student)
    expected = arch.load(full_out / "student.pt").state_dict()
    assert all(torch.equal(v, expected[k]) for k, v in result.state_dict().items())
    manifest = json.loads((out / "seed_manifest.json").read_text())
    assert manifest["heldout_seed"] != arch_distill._seed(config.seed, manifest["train_stream"], 0)
    assert manifest == json.loads((full_out / "seed_manifest.json").read_text())


def test_distiller_compresses_cardformer_and_meets_decision_target(tmp_path):
    teacher_path = tmp_path / "teacher.pt"
    qmodel.save(arch.build(ARMS[2]), teacher_path)
    cfg = arch_distill.Config(str(teacher_path), student=ARMS[0], decisions=53, games_per_chunk=2,
                              heldout_games=2, batch=8, amp="off")
    report = arch_distill.fit(cfg, tmp_path / "compressed", CPU)
    assert report["complete"] and report["decisions"] == 53
    assert 0 < report["training_rows"] <= report["decisions"]
    assert math.isfinite(report["heldout_kl"]) and 0 <= report["argmax_agreement"] <= 1


def test_distiller_samples_final_chunk_with_aligned_targets(tmp_path, monkeypatch):
    teacher_path = tmp_path / "teacher.pt"
    qmodel.save(arch.build(ARMS[0]), teacher_path)
    cfg = arch_distill.Config(str(teacher_path), student=ARMS[0])
    run = arch_distill.Distiller(cfg, tmp_path / "distill", CPU)
    feat = np.arange(20, dtype=np.uint8).reshape(-1, 1)
    legal = np.zeros((len(feat), native.NUM_ACTIONS), dtype=bool)
    legal[:, 0] = True
    legal[::2, 1] = True
    mask = np.packbits(legal, axis=1)

    def rollouts(env, choose, *args):
        choose.targets.append(torch.arange(0, len(feat), 2)[:, None].expand(-1, native.NUM_ACTIONS))
        return dict(feat=feat, mask=mask)

    monkeypatch.setattr(arch_distill.lockstep, "rollouts", rollouts)
    size, (features, masks, targets) = run._collect(1, seed=3, limit=8)
    assert size == 8 and features.max() >= size
    assert np.array_equal(masks, mask[features[:, 0]])
    assert np.array_equal(targets[:, 0].numpy(), features[:, 0])


def test_distiller_restores_offer_model_on_success_and_error(tmp_path, monkeypatch):
    teacher_path = tmp_path / "teacher.pt"
    qmodel.save(arch.build(ARMS[0]), teacher_path)
    run = arch_distill.Distiller(arch_distill.Config(str(teacher_path)), tmp_path / "distill", CPU)
    assert run.amp is None
    dim = native.feature_dim(1)
    active = native.Mlp(VNet(8, 1, in_dim=dim), in_dim=dim, out_dim=1)
    previous = native._offer_model
    native.set_offer_model(active)
    try:
        run.run(max_steps=0)
        assert native._offer_model is active

        def fail(*args):
            assert native._offer_model is None
            raise RuntimeError("interrupted collection")

        monkeypatch.setattr(run, "_collect", fail)
        with pytest.raises(RuntimeError, match="interrupted collection"):
            run.run()
        assert native._offer_model is active
    finally:
        native.set_offer_model(previous)
