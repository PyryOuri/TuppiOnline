"""CPU tests for the suit-consistency bundle (sym_bundle): loss, teacher check, comparison maths, resume."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tuppi_train import arch, arch_bundle, symmetry, sym_bundle as sb
from tuppi_train.bundle import read_json
from tuppi_train.distill_reg import kl
from tuppi_train.equity_refit import write_json
from tuppi_ai import model as qmodel
from tuppi_ai import native

CPU = torch.device("cpu")
DIM = native.feature_dim(2)
A = native.NUM_ACTIONS


@pytest.fixture
def small_actor(tmp_path) -> Path:
    torch.manual_seed(19)
    path = tmp_path / "small.pt"
    qmodel.save(qmodel.QNet(16, 1, 2), path)
    return path


def _toy_net(seed=3):
    torch.manual_seed(seed)
    return arch.build(dict(arch_bundle.TOY_ARMS["a0"])).eval()


def _rows(n=48, seed=11, show_share=0.5):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 2, (n, DIM), generator=g).float()
    show = torch.rand(n, generator=g) < show_share
    x[~show, symmetry._F_SHOW_POS:symmetry._F_SHOW_POS + 4] = 0.0
    x[show, symmetry._F_SHOW_POS] = 1.0
    legal = torch.rand((n, A), generator=g) < 0.25
    legal[:, 0] = True
    return x, legal, g


# ------------------------------------------------------------------ the loss
def test_view_tables_agree_with_symmetric_view_logits():
    net = _toy_net()
    x, _, g = _rows()
    tables = sb.ViewTables(2, CPU)
    sym = symmetry.Symmetric(net, views=tuple(range(24)))
    with torch.no_grad():
        ref = sym.view_logits(x, tuple(range(24)))                 # [24, rows, A]
        views = torch.randint(0, 24, (len(x),), generator=g)
        got = tables.to_original(net(tables.relabel(x, views)), views)
    assert torch.allclose(got, ref[views, torch.arange(len(x))], atol=1e-6)


def test_tables_compose_like_suit_relabellings():
    """Equivariance of the permutation tables: relabelling by a then b equals relabelling by b after a."""
    x, _, _ = _rows(8)
    tables = sb.ViewTables(2, CPU)
    perms = symmetry.ALL_PERMS
    for a in (1, 5, 13):
        for b in (2, 7, 22):
            c = perms.index(tuple(perms[b][perms[a][s]] for s in range(4)))
            va, vb, vc = (torch.full((len(x),), v, dtype=torch.long) for v in (a, b, c))
            assert torch.equal(tables.relabel(tables.relabel(x, va), vb), tables.relabel(x, vc))
            # actions: the composed back-mapping equals back(a) after back(b)
            ids = torch.arange(A).repeat(len(x), 1)
            assert torch.equal(tables.to_original(tables.to_original(ids, vb), va), tables.to_original(ids, vc))


def test_sample_views_ranges_and_determinism():
    show = torch.tensor([True, False] * 500)
    v1 = sb.sample_views(len(show), show, torch.Generator().manual_seed(4))
    v2 = sb.sample_views(len(show), show, torch.Generator().manual_seed(4))
    assert torch.equal(v1, v2)
    assert set(v1[show].tolist()) == {1, 2, 3}
    assert set(v1[~show].tolist()) == set(range(1, 24))


def test_consistency_loss_vanishes_for_an_invariant_network_and_not_otherwise():
    net = _toy_net()
    x, legal, g = _rows()
    tables = sb.ViewTables(2, CPU)
    show = symmetry.is_showing(x)
    views = sb.sample_views(len(x), show, g)
    inv_net = symmetry.Symmetric(net, play_views=range(24))
    with torch.no_grad():
        inv, _ = sb.consistency_rows(inv_net, x, legal, views, tables)
        plain, _ = sb.consistency_rows(net, x, legal, views, tables)
        # sensitivity: a non-exact view on showing rows breaks the averaged net's (exact-only) invariance there
        bad = torch.where(show, torch.full_like(views, 7), views)
        broken, _ = sb.consistency_rows(inv_net, x, legal, bad, tables)
    assert float(inv.abs().max()) < 1e-5
    assert float(plain.min()) > 0.0
    assert float(broken[show].max()) > 1e-4


def test_consistency_loss_equals_an_independent_view_of_computation():
    net = _toy_net(8)
    x, legal, _ = _rows(32, seed=21)
    tables = sb.ViewTables(2, CPU)
    for v in (2, 9, 17):
        views = torch.full((len(x),), v, dtype=torch.long)
        with torch.no_grad():
            got, logp = sb.consistency_rows(net, x, legal, views, tables)
            xv, legal_v, _ = symmetry.view_of(x, legal, legal.float(), v)
            logq_v = net(xv).float().masked_fill(~legal_v, -1e9).log_softmax(1)   # relabelled action ids
            logq = logq_v[:, torch.from_numpy(symmetry.action_perm(symmetry.ALL_PERMS[v]))]
            p = net(x).float().masked_fill(~legal, -1e9).log_softmax(1)
            expect = 0.5 * (kl(p, logq) + kl(logq, p))
        assert torch.allclose(logp, p, atol=1e-6)
        assert torch.allclose(got, expect, atol=1e-6)


def test_consistency_loss_symmetric_with_gradients_through_both_branches():
    x, legal, g = _rows(16)
    p = torch.randn(16, A).masked_fill(~legal, -1e9).log_softmax(1)
    q = torch.randn(16, A).masked_fill(~legal, -1e9).log_softmax(1)
    assert torch.allclose(sb.symmetric_kl(p, q), sb.symmetric_kl(q, p))
    assert torch.all(sb.symmetric_kl(p, p).abs() < 1e-6)
    net = _toy_net()
    views = sb.sample_views(len(x), symmetry.is_showing(x), g)
    loss, _ = sb.consistency_rows(net, x, legal, views, sb.ViewTables(2, CPU))
    loss.sum().backward()
    grads = [p.grad for p in net.parameters()]
    assert all(gr is not None and torch.isfinite(gr).all() for gr in grads)
    assert sum(float(gr.abs().sum()) for gr in grads) > 0


# ------------------------------------------------------------------ teacher-chunk check
def _entry(seed=5, rt="A", **over):
    e = dict(seed=seed, decisions=100, choice_rows=80, trajectory_sha256="t", targets_sha256="g",
             runtime_fingerprint={"gpu_name": rt})
    e.update(over)
    return e


def test_teacher_chunk_compare_logic():
    ours, ref = _entry(), _entry()
    assert sb.compare_teacher_entry("chunk_000000", ours, ref, strict=True)["status"] == "match"
    assert sb.compare_teacher_entry("chunk_000000", ours, None, strict=False)["status"] == "no_reference"
    with pytest.raises(ValueError, match="no entry"):
        sb.compare_teacher_entry("chunk_000000", ours, None, strict=True)
    other = _entry(targets_sha256="h")
    res = sb.compare_teacher_entry("chunk_000001", other, ref, strict=False)
    assert res["status"] == "mismatch" and res["trajectory_sha256_match"] and not res["targets_sha256_match"]
    with pytest.raises(ValueError, match="identical"):
        sb.compare_teacher_entry("chunk_000001", other, ref, strict=True)
    with pytest.raises(ValueError, match="seed"):
        sb.compare_teacher_entry("chunk_000002", _entry(seed=6), ref, strict=False)
    # auto: strict only on an identical runtime fingerprint
    assert sb.resolve_strict("auto", _entry(rt="A"), _entry(rt="A")) is True
    assert sb.resolve_strict("auto", _entry(rt="L4"), _entry(rt="A")) is False
    assert sb.resolve_strict("always", _entry(rt="L4"), _entry(rt="A")) is True
    assert sb.resolve_strict("never", _entry(), _entry()) is False
    with pytest.raises(ValueError):
        sb.resolve_strict("sometimes", _entry(), _entry())
    match = {"chunk_000000": dict(status="match", targets_sha256_match=True, trajectory_sha256_match=True),
             "heldout": dict(status="mismatch", targets_sha256_match=False, trajectory_sha256_match=True)}
    s = sb.summarize_teacher_match(match, {"chunk_000000": {}, "heldout": {}})
    assert (s["matched"], s["mismatched"], s["first_mismatch"], s["all_match"]) == (1, 1, "heldout", False)
    assert sb.summarize_teacher_match({"chunk_000000": match["chunk_000000"]}, {"chunk_000000": {}})["all_match"]
    assert not sb.summarize_teacher_match({}, {"chunk_000000": {}})["all_match"]
    extra = {**{"chunk_000000": match["chunk_000000"]}, "chunk_000001": dict(status="no_reference")}
    assert not sb.summarize_teacher_match(extra, {"chunk_000000": {}})["all_match"]
    local = {"chunk_000000": _entry(), "chunk_000001": _entry(seed=6, targets_sha256="h")}
    rebuilt = sb.teacher_match_from_ledgers(local, {"chunk_000000": _entry(), "chunk_000001": _entry(seed=6)})
    assert [v["status"] for v in rebuilt.values()] == ["match", "mismatch"]


def _toy_reference(tmp_path, small_actor):
    """A toy arch root (A0 only) produced by the arch bundle's own distillation path."""
    arch_root = tmp_path / "arch"
    ref = sb.SymBundle(tmp_path, small_actor, "", CPU, arch_root=None, toy=True, root=arch_root,
                       arms={"a0": dict(arch_bundle.TOY_ARMS["a0"])}, weights={}, reference_arms={})
    assert ref.distill("a0", time.monotonic() + 300)["complete"]
    return arch_root


def test_regenerated_teacher_chunks_are_checked_against_the_reference(small_actor, tmp_path):
    arch_root = _toy_reference(tmp_path, small_actor)
    until = time.monotonic() + 300
    ok = sb.SymBundle(tmp_path, small_actor, "", CPU, arch_root=arch_root, toy=True, root=tmp_path / "ok")
    res = ok.distill("s1", until)
    assert res["complete"] and res["teacher_match"]["all_match"] and res["consistency_weight"] == 1.0
    assert res["teacher_match"]["checked"] == len(read_json(arch_root / "distill_a0/fit/chunk_fingerprints.json"))
    assert read_json(tmp_path / "ok/distill_s1/fit/consistency_terms.json")["last"]["consistency"] > 0

    ledger_path = arch_root / "distill_a0/fit/chunk_fingerprints.json"
    ledger = read_json(ledger_path)
    ledger["chunk_000000"]["targets_sha256"] = "0" * 64
    write_json(ledger_path, ledger)
    for mode in ("auto", "always"):   # same machine = identical runtime, so auto is strict here
        bad = sb.SymBundle(tmp_path, small_actor, "", CPU, arch_root=arch_root, toy=True,
                           root=tmp_path / f"bad_{mode}", strict_teacher_match=mode)
        with pytest.raises(ValueError, match="differs from the reference ledger"):
            bad.distill("s1", until)
    lax = sb.SymBundle(tmp_path, small_actor, "", CPU, arch_root=arch_root, toy=True, root=tmp_path / "lax",
                       strict_teacher_match="never")
    res = lax.distill("s1", until)
    assert res["complete"] and res["teacher_match"]["mismatched"] == 1
    assert res["teacher_match"]["first_mismatch"] == "chunk_000000" and not res["teacher_match"]["all_match"]

    manifest_path = arch_root / "distill_a0/fit/seed_manifest.json"
    manifest = read_json(manifest_path)
    manifest["games_per_chunk"] += 1
    write_json(manifest_path, manifest)
    other = sb.SymBundle(tmp_path, small_actor, "", CPU, arch_root=arch_root, toy=True, root=tmp_path / "other",
                         strict_teacher_match="never")
    with pytest.raises(ValueError, match="seed manifest differs"):
        other.distill("s1", until)


# ------------------------------------------------------------------ resume
def test_s1_resume_after_cooperative_pause_is_exact(small_actor, tmp_path, monkeypatch):
    arch_root = _toy_reference(tmp_path, small_actor)
    until = time.monotonic() + 300
    straight = sb.SymBundle(tmp_path, small_actor, "", CPU, arch_root=arch_root, toy=True, root=tmp_path / "straight")
    assert straight.distill("s1", until)["complete"]

    flag = arch_bundle._StopFlag()
    original = sb._ConsistencyDistiller._step

    def step_then_stop(self, data, rows):
        value = original(self, data, rows)
        if self.steps == 0:            # the first step (steps increments after _step returns)
            flag.request(15)
        return value

    monkeypatch.setattr(sb._ConsistencyDistiller, "_step", step_then_stop)
    paused_runner = sb.SymBundle(tmp_path, small_actor, "", CPU, arch_root=arch_root, toy=True,
                                 root=tmp_path / "paused", stop_flag=flag)
    paused = paused_runner.distill("s1", arch_bundle._Deadline(until, flag))
    assert not paused["complete"] and paused["distill"]["steps"] == 1 and paused["paused_by_signal"] == 15
    monkeypatch.setattr(sb._ConsistencyDistiller, "_step", original)
    resumed = sb.SymBundle(tmp_path, small_actor, "", CPU, arch_root=arch_root, toy=True,
                           root=tmp_path / "paused").distill("s1", until)
    assert resumed["complete"]
    terms = read_json(tmp_path / "paused/distill_s1/fit/consistency_terms.json")
    assert terms["last"] is not None and terms["last"]["step"] == resumed["distill"]["steps"]
    # student.pt also stores timing fields, so compare the weights
    assert sb._state_equal(tmp_path / "paused/distill_s1/student.pt", tmp_path / "straight/distill_s1/student.pt")


# ------------------------------------------------------------------ comparison maths
def test_paired_contrast_and_rule():
    rng = np.random.default_rng(3)
    a0 = rng.normal(-0.0003, 0.01, 4000)
    a2 = a0 + 0.0005 + rng.normal(0, 0.002, 4000)
    a1 = a0 + 0.0002 + rng.normal(0, 0.002, 4000)
    c = sb.paired_contrast(a2, a0)
    d = a2 - a0
    half = 1.96 * d.std(ddof=1) / np.sqrt(len(d))
    assert c["mean"] == pytest.approx(d.mean()) and c["half_width"] == pytest.approx(half)
    assert c["ci95"] == pytest.approx([d.mean() - half, d.mean() + half]) and c["z"] == pytest.approx(d.mean() / (half / 1.96))

    strong = sb.evaluate_rule(dict(s1=a0 + 0.0004 + rng.normal(0, 0.002, 4000), a0=a0, a1=a1, a2=a2),
                              s1_parity_passed=True)
    assert strong["passed"] and strong["outcome"].startswith("pass")
    assert strong["keeps_half_of_a2_head_start"]
    assert strong["half_a2_head_start"] == pytest.approx(0.5 * strong["a2_minus_a0"]["mean"])
    assert {"s1_minus_a1", "s1_minus_a2", "a1_minus_a0"} <= set(strong)

    same = sb.evaluate_rule(dict(s1=a0 + rng.normal(0, 0.002, 4000), a0=a0, a2=a2), s1_parity_passed=True)
    assert not same["passed"] and not same["keeps_half_of_a2_head_start"]
    gate = sb.evaluate_rule(dict(s1=a0 + 0.0004, a0=a0), s1_parity_passed=False)
    assert not gate["passed"] and "parity gate" in gate["outcome"]

    # the rule is a strict lower bound > 0
    s1 = a0.copy()
    s1[: len(s1) // 2] += 1e-3
    s1[len(s1) // 2:] -= 1e-3
    assert not sb.evaluate_rule(dict(s1=s1, a0=a0), s1_parity_passed=True)["passed"]
    with pytest.raises(ValueError):
        sb.paired_contrast(a0, a0[:-1])


def test_stored_parity_values_are_verified(small_actor, tmp_path):
    arch_root = _toy_reference(tmp_path, small_actor)
    gate = arch_root / "distill_a0/parity_gate"
    res = read_json(arch_root / "distill_a0/result.json")
    from tuppi_train.bundle import sha256
    kw = dict(size=8, chunk=4, seed=arch_bundle.PARITY_SEED, parent_sha256=sha256(small_actor),
              actor_sha256=res["student_sha256"])
    got = sb.load_parity_values(gate, **kw)
    assert len(got["values"]) == 8
    with pytest.raises(ValueError, match="deal bank"):
        sb.load_parity_values(gate, **{**kw, "seed": arch_bundle.PARITY_SEED + 1})
    with pytest.raises(ValueError, match="deal bank"):
        sb.load_parity_values(gate, **{**kw, "actor_sha256": "0" * 64})
    copy = tmp_path / "gate_copy"
    shutil.copytree(gate, copy)
    chunk = read_json(copy / "zero_000004.json")
    chunk["provenance"]["seed"] += 1
    write_json(copy / "zero_000004.json", chunk)
    with pytest.raises(ValueError, match="provenance"):
        sb.load_parity_values(copy, **kw)
    copy2 = tmp_path / "gate_copy2"
    shutil.copytree(gate, copy2)
    chunk = read_json(copy2 / "zero_000000.json")
    chunk["values"][0] = None
    (copy2 / "zero_000000.json").write_text(json.dumps(chunk))
    with pytest.raises((ValueError, TypeError)):
        sb.load_parity_values(copy2, **kw)


# ------------------------------------------------------------------ smoke, policy, CLI, notebook
def test_smoke_runs_every_part_with_forced_pauses(small_actor, tmp_path):
    root = tmp_path / sb.ROOT
    res = sb.smoke(root, small_actor, CPU, time.monotonic() + 900, p4_best=small_actor)
    assert res["complete"] and res["checks"]["resume_exact"] and res["checks"]["r0_reproduces_a0"]
    assert res["checks"]["a0_replay_identical_share"] == 1.0
    sb.validate_smoke_for_full_run(root, small_actor)
    other = tmp_path / "other.pt"
    torch.manual_seed(2)
    qmodel.save(qmodel.QNet(16, 1, 2), other)
    with pytest.raises(RuntimeError, match="P4 best"):
        sb.validate_smoke_for_full_run(root, other)


def test_gpu_policy_and_summary_cli(tmp_path):
    with pytest.raises(RuntimeError, match="L4 or A100"):
        sb.check_gpu_policy(CPU)
    assert sb.check_gpu_policy(CPU, allow_other_gpu=True) == "cpu"
    sb.main(["summary", "--drive", str(tmp_path)])
    s = read_json(tmp_path / sb.ROOT / "SUMMARY.json")
    assert s["rule"] == sb.PREREGISTERED_RULE and s["decision"] is None
    assert set(s["budget"]["parts"]) == set(sb.PARTS)


def test_preregistration_constants():
    assert sb.CONSISTENCY_WEIGHTS == {"s1": 1.0, "r0": 0.0}
    assert arch.model_config(sb.SYM_ARMS["s1"]) == arch.model_config(arch_bundle.ARMS["a0"])
    doc = (Path(__file__).resolve().parents[1] / "BUNDLE_SYM_20261206.md").read_text()
    assert "λ = 1.0" in doc and "pre-registered" in doc.lower()
    assert " ".join(sb.PREREGISTERED_RULE.split()[:12]) in " ".join(doc.split())


def test_notebook_json_valid_and_compiles():
    nb_path = Path(__file__).resolve().parents[1] / "colab/tuppi_bundle_sym_20261206.ipynb"
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    sources = "\n".join("".join(c["source"]) for c in nb["cells"])
    for text in ('BRANCH = "bundle/colab-sym-20261206"', "PINNED_COMMIT", "ALLOW_OTHER_GPU = False",
                 "tuppi_train.sym_bundle", "shell=False", "smoke_rc != 0", '"L4"', "--arch-root",
                 "bundle_sym_20261206", "SAVE_MINUTES = 10.0"):
        assert text in sources, text
    assert "shell=True" not in sources
    for part in sb.ALL_CLI_PARTS:
        assert f'"{part}"' in sources, part
    titles = ["".join(c["source"]).splitlines()[0] for c in cells]
    assert titles[:6] == ["#@title Settings", "#@title Machine", "#@title Google Drive", "#@title Code",
                          "#@title Build and check", "#@title Smoke (required before full parts)"]
    for i, cell in enumerate(cells):
        compile("".join(cell["source"]), f"cell_{i}", "exec")
