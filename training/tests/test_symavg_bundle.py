"""CPU tests for the suit-averaging bundle (symavg_bundle): view groups, exact invariance, rule maths, resume."""

from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tuppi_train import arch, arch_bundle, lockstep, symmetry, sym_bundle, symavg_bundle as sa
from tuppi_train.bundle import read_json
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


def _rows(n=48, seed=11, show_share=0.25):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, 2, (n, DIM), generator=g).float()
    show = torch.rand(n, generator=g) < show_share
    x[~show, symmetry._F_SHOW_POS:symmetry._F_SHOW_POS + 4] = 0.0
    x[show, symmetry._F_SHOW_POS] = 1.0
    return x


# ------------------------------------------------------------------ view sets
def test_view_sets_are_the_structured_subgroups():
    perms = symmetry.ALL_PERMS
    assert {k: len(v["play"]) for k, v in sa.VIEW_SETS.items()} == {2: 2, 4: 4, 8: 8, 24: 24}
    for k, v in sa.VIEW_SETS.items():
        assert sa.is_subgroup(v["play"]) and sa.is_subgroup(v["show"]), k
        assert set(v["show"]) <= set(symmetry.EXACT), k          # showing rows: exact symmetries only
        assert set(v["show"]) <= set(v["play"]), k
    # 2 = {id, swap both colour pairs}; 4 = the colour-preserving relabellings; 8 = the colour-partition stabiliser
    assert [perms[i] for i in sa.PAIR] == [(0, 1, 2, 3), (1, 0, 3, 2)]
    stabiliser = {p for p in itertools.permutations(range(4))
                  if {frozenset((p[0], p[1])), frozenset((p[2], p[3]))} == {frozenset((0, 1)), frozenset((2, 3))}}
    assert {perms[i] for i in sa.COLOUR_BLOCKS} == stabiliser and len(stabiliser) == 8
    assert sa.VIEW_SETS[24]["play"] == tuple(range(24))
    assert not sa.is_subgroup((0, 4, 5))
    # every subgroup of S4 containing the exact symmetries is one of 4, 8, 24
    exact = {perms[i] for i in symmetry.EXACT}
    found = set()
    for extra in itertools.combinations(range(4, 24), 1):
        gen = exact | {perms[extra[0]]}
        closure = set(gen)
        while True:
            new = {sa.compose(p, q) for p in closure for q in closure} | closure
            if new == closure:
                break
            closure = new
        found.add(len(closure))
    assert found <= {8, 24}


def test_symk_is_exactly_invariant_under_its_group_and_plain_is_not():
    net = _toy_net()
    x = _rows()
    for k in sa.VIEW_SETS:
        assert sa.invariance_error(net, k, x) < 1e-5, k
    # the plain network is far from invariant (so the check is not vacuous)
    tables = sym_bundle.ViewTables(2, CPU)
    with torch.no_grad():
        v = torch.full((len(x),), 3, dtype=torch.long)
        assert float((tables.to_original(net(tables.relabel(x, v)), v) - net(x)).abs().max()) > 1e-3
    # Sym4 is invariant under its own views but not under a colour-block swap on card-play rows
    play = x[~symmetry.is_showing(x)]
    swap = sa.COLOUR_BLOCKS[-1]
    assert swap not in symmetry.EXACT
    with torch.no_grad():
        s4 = sa.make_symk(net, 4)
        vv = torch.full((len(play),), swap, dtype=torch.long)
        assert float((tables.to_original(s4(tables.relabel(play, vv)), vv) - s4(play)).abs().max()) > 1e-4
        s8 = sa.make_symk(net, 8)
        assert float((tables.to_original(s8(tables.relabel(play, vv)), vv) - s8(play)).abs().max()) < 1e-5


def test_symk_equals_an_independent_average_over_its_views():
    net = _toy_net(4)
    x = _rows(32, seed=5)
    show = symmetry.is_showing(x).numpy()
    with torch.no_grad():
        for k, vs in sa.VIEW_SETS.items():
            got = sa.make_symk(net, k)(x).numpy()
            want = np.zeros_like(got)
            for rows, views in ((~show, vs["play"]), (show, vs["show"])):
                acc = np.zeros((rows.sum(), A))
                for v in views:
                    src = symmetry.feature_perm(symmetry.ALL_PERMS[v], 2)
                    ap = symmetry.action_perm(symmetry.ALL_PERMS[v])
                    acc += net(x[torch.from_numpy(rows)][:, src]).numpy()[:, ap]
                want[rows] = acc / len(views)
            assert np.allclose(got, want, atol=1e-5), k


def test_k24_is_bitwise_the_stored_ceilings_network():
    net = _toy_net(6)
    x = _rows(40, seed=9)
    with torch.no_grad():
        ref = symmetry.Symmetric(net, views=symmetry.EXACT, play_views=range(24)).eval()
        s = sa.make_symk(net, 24)
        assert torch.equal(s(x), ref(x))
        assert s.config == ref.config
    assert sa.view_spec(24).startswith("show=0,1,2,3;play=0,1,2")


# ------------------------------------------------------------------ statistics and rule
def _values(mean, n=4096, seed=0, sd=0.01):
    v = np.random.default_rng(seed).normal(0.0, sd, n)
    return v - v.mean() + mean


def test_mode_summary_matches_lockstep_interval():
    v = _values(0.0005, seed=1)
    s = sa.mode_summary(v)
    mean, half = lockstep.interval(v)
    assert s["mean"] == mean and s["ci95"] == [mean - half, mean + half]
    assert s["bonferroni_lower"] < s["ci95"][0] and s["bonferroni_family"] == 4
    assert abs((s["ci95"][0] - s["bonferroni_lower"]) / half - (2.4977 / 1.96 - 1)) < 1e-3


def test_rule_needs_both_lower_bounds_above_zero_and_reports_the_smallest_k():
    half = 1.96 * 0.01 / np.sqrt(4096)                    # about 0.000306
    zero = {2: _values(0.0001, seed=1), 4: _values(0.0008, seed=2), 8: _values(0.0009, seed=3), 24: _values(0.001, seed=4)}
    weighted = {2: _values(0.0010, seed=5), 4: _values(0.0009, seed=6), 8: _values(0.0002, seed=7), 24: _values(0.001, seed=8)}
    r = sa.evaluate_rule(zero, weighted, costs={"4": dict(native_multiple=2.3)})
    assert r["per_k"]["2"]["passed"] is False and r["per_k"]["2"]["zero_lower_above_0"] is False
    assert r["per_k"]["4"]["passed"] is True and r["per_k"]["4"]["cost"] == dict(native_multiple=2.3)
    assert r["per_k"]["8"]["passed"] is False and r["per_k"]["8"]["weighted_lower_above_0"] is False
    assert r["passing_ks"] == [4, 24] and r["smallest_passing_k"] == 4 and "smallest passing K = 4" in r["outcome"]
    assert 0.0008 - half > 0
    # boundary: a lower bound of exactly 0 does not pass
    exact = _values(0.0, seed=9)
    s = sa.mode_summary(exact)
    edge = exact + (s["ci95"][1] - s["mean"]) - 1e-12     # lower bound just below 0
    r = sa.evaluate_rule({k: edge for k in sa.CURVE_KS}, {k: _values(0.01, seed=k) for k in sa.CURVE_KS})
    assert all(-1e-11 < row["zero"]["ci95"][0] <= 0.0 for row in r["per_k"].values())
    assert r["passing_ks"] == [] and not any(row["passed"] for row in r["per_k"].values())
    # nothing passes; a missing mode makes the outcome incomplete and that K cannot pass
    r = sa.evaluate_rule({k: _values(0.0, seed=k) for k in sa.CURVE_KS}, {k: _values(0.0, seed=10 + k) for k in sa.CURVE_KS})
    assert r["smallest_passing_k"] is None and r["outcome"].startswith("fail")
    r = sa.evaluate_rule({k: _values(0.002, seed=k) for k in sa.CURVE_KS}, {24: _values(0.002, seed=3)})
    assert r["passing_ks"] == [24] and r["missing"] == [2, 4, 8] and r["outcome"].startswith("incomplete")
    assert r["smallest_passing_k"] is None and "passing so far: 24" in r["outcome"]


def test_k_contrasts_and_reproducibility_maths():
    a, b = _values(0.001, seed=1), _values(0.0005, seed=2)
    c = sa.k_contrasts({4: b, 24: a})
    assert set(c) == {"sym24_minus_sym4"}
    assert abs(c["sym24_minus_sym4"]["mean"] - 0.0005) < 1e-12
    r = sa.reproducibility(a, a.copy())
    assert r["exact"] and r["identical_share"] == 1.0 and r["max_abs_difference"] == 0.0
    b2 = a.copy()
    b2[:3] += 0.5
    r = sa.reproducibility(a, b2)
    assert not r["exact"] and r["identical_deals"] == len(a) - 3 and r["max_abs_difference"] == 0.5
    with pytest.raises(ValueError):
        sa.reproducibility(a, a[:-1])


# ------------------------------------------------------------------ screens, resume and verification
def _bundle(tmp, p4, *, root=None, stop_flag=None, sym_root=None):
    return sa.SymAvgBundle(tmp, p4, CPU, sym_root=sym_root, toy=True, root=root or tmp / sa.ROOT, stop_flag=stop_flag)


def test_weighted_screen_pairs_identical_networks_to_zero_and_uses_the_arch_bank(small_actor, tmp_path):
    b = _bundle(tmp_path, small_actor)
    p4 = arch.load(small_actor, CPU).eval()
    res = b.paired_weighted_screen(p4, p4, dict(actor_sha256="same", parent_sha256="same"), tmp_path / "w",
                                   time.monotonic() + 600, size=8, chunk=4, seed=sa.WEIGHTED_SEED, label="t")
    assert res["complete"] and res["mean"] == 0.0
    chunk = read_json(tmp_path / "w/weighted_000004.json")
    assert chunk["provenance"]["seed"] == arch_bundle.SCREEN_SEEDS["weighted"] + 4
    assert chunk["provenance"]["score_seed"] == arch_bundle.SCREEN_SEEDS["weighted"] + 5


def test_weighted_resume_after_cooperative_pause_is_exact(small_actor, tmp_path, monkeypatch):
    straight = _bundle(tmp_path, small_actor, root=tmp_path / "straight")
    assert straight.weighted(time.monotonic() + 600)["complete"]

    flag = arch_bundle._StopFlag()
    real = lockstep.duplicate_eval
    calls = {"n": 0}

    def stopping(*args, **kwargs):
        calls["n"] += 1
        out = real(*args, **kwargs)
        if calls["n"] == 3:          # mid-way through the second K
            flag.request(15)
        return out

    monkeypatch.setattr(lockstep, "duplicate_eval", stopping)
    paused = _bundle(tmp_path, small_actor, stop_flag=flag).weighted(time.monotonic() + 600)
    assert not paused["complete"] and paused["status"] == "in_progress" and paused["paused_by_signal"] == 15
    monkeypatch.setattr(lockstep, "duplicate_eval", real)
    done = _bundle(tmp_path, small_actor).weighted(time.monotonic() + 600)
    assert done["complete"]
    for k in sa.WEIGHTED_KS:
        a = read_json(tmp_path / sa.ROOT / f"weighted/k{k:02d}/weighted_000000.json")["values"]
        b = read_json(tmp_path / f"straight/weighted/k{k:02d}/weighted_000000.json")["values"]
        assert a == b, k
    assert done["per_k"]["24"]["mean"] == read_json(tmp_path / "straight/weighted/result.json")["per_k"]["24"]["mean"]
    assert done["invocations"] == 2


def test_cached_screen_with_a_lost_chunk_recomputes_it(small_actor, tmp_path):
    b = _bundle(tmp_path, small_actor)
    first = b.curve(time.monotonic() + 600)
    lost = tmp_path / sa.ROOT / "curve/k02/zero_000000.json"
    before = read_json(lost)["values"]
    lost.unlink()
    again = b.curve(time.monotonic() + 600)
    assert again["complete"] and read_json(lost)["values"] == before
    assert again["per_k"]["2"]["mean"] == first["per_k"]["2"]["mean"]


def test_screen_values_are_verified(small_actor, tmp_path):
    b = _bundle(tmp_path, small_actor)
    assert b.curve(time.monotonic() + 600)["complete"]
    vals = b._own_values("curve", "zero", sa.CURVE_KS)
    assert set(vals) == set(sa.CURVE_KS) and all(len(v) == 8 for v in vals.values())
    gate = tmp_path / sa.ROOT / "curve/k04"
    manifest = read_json(gate / "seed_manifest.json")
    write_json(gate / "seed_manifest.json", dict(manifest, view_spec=sa.view_spec(8)))
    with pytest.raises(ValueError, match="manifest"):
        b._own_values("curve", "zero", sa.CURVE_KS)
    write_json(gate / "seed_manifest.json", manifest)
    data = read_json(gate / "zero_000004.json")
    write_json(gate / "zero_000004.json", dict(data, provenance=dict(data["provenance"], seed=1)))
    with pytest.raises(ValueError, match="provenance"):
        b._own_values("curve", "zero", sa.CURVE_KS)


def test_compare_checks_k24_against_the_stored_ceiling(small_actor, tmp_path):
    sym_root = tmp_path / sa.SYM_ROOT
    ref = sym_bundle.SymBundle(tmp_path, small_actor, "", CPU, arch_root=None, toy=True, root=sym_root, arms={},
                               weights={}, reference_arms={})
    assert ref.ceiling(time.monotonic() + 600)["complete"]
    b = _bundle(tmp_path, small_actor, sym_root=sym_root)
    with pytest.raises(RuntimeError, match="curve"):
        b.compare(time.monotonic() + 600)
    for part in ("curve", "weighted"):
        assert getattr(b, part)(time.monotonic() + 600)["complete"]
    cmp = b.compare(time.monotonic() + 600)
    assert cmp["ceiling_reproduction"]["status"] == "checked" and cmp["ceiling_reproduction"]["exact"]
    assert all(cmp["ceiling_reproduction"]["same_runtime"].values())
    assert cmp["decision"]["rule"] == sa.PREREGISTERED_RULE and cmp["product_costs"] is None
    assert b.timing(time.monotonic() + 600)["complete"]
    later = b.compare(time.monotonic() + 600)          # not cached: timing done later is picked up
    assert later["product_costs"]["24"]["views_card_play"] == 24 and later["invocations"] == 2
    assert set(cmp["contrasts"]["zero"]) == {f"sym{j}_minus_sym{k}" for k, j in itertools.combinations(sa.CURVE_KS, 2)}
    # without a stored ceiling the check is recorded as missing, not fatal
    other = _bundle(tmp_path, small_actor, root=tmp_path / "other", sym_root=tmp_path / "nowhere")
    for part in ("curve", "weighted"):
        other_res = getattr(other, part)(time.monotonic() + 600)
        assert other_res["complete"]
    assert other.compare(time.monotonic() + 600)["ceiling_reproduction"]["status"] == "missing"


def test_timing_and_choice_changes(small_actor, tmp_path):
    net = _toy_net()
    x = _rows(24, seed=3)
    show = symmetry.is_showing(x)
    t = sa.cpu_decision_timing(net, x[~show], x[show], rounds=2, min_block_s=0.001, thread_settings=(1,))
    assert t["complete"]
    g = t["groups"]["torch_threads_1"]
    for k in sa.CURVE_KS:
        for name in (f"sym{k}_b1", f"sym{k}_b64", f"raw{k}_rows"):
            assert g[name]["ms_median"] > 0 and g[name]["rounds"] == 2
    assert "status" in t["groups"]["native"] or "native_plain_b1" in t["groups"]["native"]
    costs = sa.product_costs(t)
    assert set(costs) == {str(k) for k in sa.CURVE_KS} | {"_note"} and costs["8"]["views_card_play"] == 8
    assert costs["8"]["views_showing"] == 4 and costs["2"]["views_showing"] == 2
    # QNet: the native C MLP is measured too
    q = arch.load(small_actor, CPU).eval()
    t = sa.cpu_decision_timing(q, x[~show], x[show], rounds=2, min_block_s=0.001, thread_settings=(1,))
    assert "native_plain_b1" in t["groups"]["native"] and "native24_rows" in t["groups"]["native"]
    assert sa.product_costs(t)["24"]["native_multiple"] > 0
    # a paused timing returns incomplete
    assert not sa.cpu_decision_timing(q, x[~show], x[show], rounds=2, min_block_s=0.001, thread_settings=(1,),
                                      deadline=time.monotonic() - 1.0)["complete"]
    # an exactly invariant network: averaging changes no choice
    inv = symmetry.Symmetric(net, views=symmetry.EXACT, play_views=range(24)).eval()
    packed_f = np.packbits(x.numpy().astype(np.uint8), axis=1)
    legal = np.zeros((len(x), A), np.uint8)
    legal[:, :10] = 1
    packed_m = np.packbits(legal, axis=1)
    ch = sa.choice_changes(inv, packed_f, packed_m, CPU)
    assert all(ch[str(k)]["all_rows"] == 0.0 for k in sa.CURVE_KS)


def test_smoke_runs_every_part_with_forced_pauses(small_actor, tmp_path):
    root = tmp_path / sa.ROOT
    res = sa.smoke(root, small_actor, CPU, time.monotonic() + 900, p4_best=small_actor)
    assert res["complete"] and res["checks"]["ceiling_reproduction_exact"] and res["checks"]["weighted_resume_exact"]
    assert res["checks"]["k24_equals_ceiling_network"]
    sa.validate_smoke_for_full_run(root, small_actor)
    other = tmp_path / "other.pt"
    torch.manual_seed(2)
    qmodel.save(qmodel.QNet(16, 1, 2), other)
    with pytest.raises(RuntimeError, match="P4 best"):
        sa.validate_smoke_for_full_run(root, other)


def test_gpu_policy_and_summary_cli(tmp_path):
    assert sa.check_gpu_policy(CPU, allow_other_gpu=True) == "cpu"
    with pytest.raises(RuntimeError):
        sa.check_gpu_policy(CPU)
    sa.main(["summary", "--drive", str(tmp_path)])
    s = read_json(tmp_path / sa.ROOT / "SUMMARY.json")
    assert s["rule"] == sa.PREREGISTERED_RULE and s["decision"] is None


def test_preregistration_constants():
    assert sa.CURVE_KS == sa.WEIGHTED_KS == (2, 4, 8, 24)
    assert sa.WEIGHTED_SEED == 2026122001 and arch_bundle.PARITY_SEED == 2026120120
    for text in ("{2, 4, 8, 24}", "2026120120", "2026122001", "lower bound above 0, AND", "smallest K", "Bonferroni",
                 "+0.00029 [+0.00018, +0.00040]"):
        assert text in sa.PREREGISTERED_RULE, text
    assert sa.ROOT == "runs/bundle_symavg_20261207" and sa.SYM_ROOT == "runs/bundle_sym_20261206"


def test_notebook_json_valid_and_compiles():
    nb_path = Path(__file__).resolve().parents[1] / "colab/tuppi_bundle_symavg_20261207.ipynb"
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    sources = "\n".join("".join(c["source"]) for c in nb["cells"])
    for text in ('BRANCH = "bundle/colab-symavg-20261207"', "PINNED_COMMIT", "ALLOW_OTHER_GPU = False",
                 "tuppi_train.symavg_bundle", "shell=False", "smoke_rc != 0", '"L4"', "--sym-root",
                 "bundle_symavg_20261207", "HEARTBEAT_SECONDS", "paused cleanly; its checkpoint"):
        assert text in sources, text
    assert "shell=True" not in sources
    for part in sa.ALL_CLI_PARTS:
        assert f'"{part}"' in sources, part
    titles = ["".join(c["source"]).splitlines()[0] for c in cells]
    assert titles[:6] == ["#@title Settings", "#@title Machine", "#@title Google Drive", "#@title Code",
                          "#@title Build and check", "#@title Smoke (required before full parts)"]
    for i, cell in enumerate(cells):
        compile("".join(cell["source"]), f"cell_{i}", "exec")
