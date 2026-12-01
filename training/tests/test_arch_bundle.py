"""CPU tests for the architecture bundle runner, decision rules, resume, and equal-compute stopping."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from tuppi_train import MODELS, arch, arch_bundle, bundle, checkpoint, equity_refit
from tuppi_ai import model as qmodel

CPU = torch.device("cpu")


@pytest.fixture
def small_actor(tmp_path) -> Path:
    torch.manual_seed(19)
    path = tmp_path / "small.pt"
    qmodel.save(qmodel.QNet(16, 1, 2), path)
    return path


def _synthetic_arm(zero_base, weighted_base, matches_base, *, dz=0.0, dw=0.0, dm=0.0):
    return dict(
        zero=np.asarray(zero_base, dtype=np.float64) + dz,
        weighted=np.asarray(weighted_base, dtype=np.float64) + dw,
        matches=np.asarray(matches_base, dtype=np.float64) + dm,
    )


# ------------------------------------------------------- decision-rule tests
def test_decision_rules_pass_and_fail_every_condition():
    ref = np.array([-0.10, 0.10, -0.10, 0.10, -0.05, 0.05, -0.05, 0.05])
    m_ref = np.array([0.0, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 1.0])

    # Baseline: A0 == P4, A1 beats A0 and P4 on all three conditions, A2 does not.
    p4 = _synthetic_arm(ref, ref, m_ref)
    a0 = _synthetic_arm(ref, ref, m_ref)
    a1 = _synthetic_arm(ref, ref, m_ref, dz=0.001, dw=0.002, dm=0.05)
    a2 = _synthetic_arm(ref, ref, m_ref, dz=-0.002, dw=-0.001, dm=-0.05)

    res = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1, a2=a2))
    assert res["rule_text"] == arch_bundle.PREREGISTERED_RULES
    assert res["lever_open"] is True
    assert res["a1_beats_a0"] is True and res["a2_beats_a0"] is False
    assert res["winner"] == "a1"
    assert res["winner_beats_p4"] is True
    assert res["worth_taking_to_product"] is True
    assert res["run_compress"] is True
    assert res["outcome"] == "winner_ready_for_compression"

    # Rule 1 fail: weighted lower 95% bound <= 0 (zero weighted contrast).
    a1_bad_w = _synthetic_arm(ref, ref, m_ref, dz=0.001, dw=0.0, dm=0.05)
    r_w = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1_bad_w, a2=a2))
    assert r_w["lever_open"] is False and r_w["winner"] is None and r_w["outcome"] == "lever_closed"

    # Rule 1 fail: 0-0 lower 95% bound <= -0.0005.
    a1_bad_z = _synthetic_arm(ref, ref, m_ref, dz=-0.0005, dw=0.002, dm=0.05)
    r_z = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1_bad_z, a2=a2))
    assert r_z["lever_open"] is False and r_z["outcome"] == "lever_closed"

    # Rule 1 pass boundary: 0-0 constant delta of -0.0004 > -0.0005 passes!
    a1_edge_z = _synthetic_arm(ref, ref, m_ref, dz=-0.0004, dw=0.002, dm=0.05)
    r_edge = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1_edge_z, a2=a2))
    assert r_edge["lever_open"] is True and r_edge["winner"] == "a1"

    # Rule 1 fail: match-win contrast <= 0.
    a1_bad_m = _synthetic_arm(ref, ref, m_ref, dz=0.001, dw=0.002, dm=0.0)
    r_m = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1_bad_m, a2=a2))
    assert r_m["lever_open"] is False and r_m["outcome"] == "lever_closed"

    # Rule 1 pass, Rule 2 fail: A2 beats A0 (because A0 lost to P4), but A2 does NOT beat P4.
    a0_weak = _synthetic_arm(ref, ref, m_ref, dz=-0.005, dw=-0.005, dm=-0.10)
    a2_mid = _synthetic_arm(ref, ref, m_ref, dz=-0.001, dw=-0.001, dm=-0.02)
    r_p4_fail = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0_weak, a1=a0_weak, a2=a2_mid))
    assert r_p4_fail["lever_open"] is True
    assert r_p4_fail["winner"] == "a2"
    assert r_p4_fail["winner_beats_p4"] is False
    assert r_p4_fail["worth_taking_to_product"] is False
    assert r_p4_fail["run_compress"] is False
    assert r_p4_fail["outcome"] == "lever_open_below_p4"

    # Both A1 and A2 beat A0 and P4 -> selects arm with higher paired weighted mean over A0.
    a2_strong = _synthetic_arm(ref, ref, m_ref, dz=0.002, dw=0.005, dm=0.08)
    r_both = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1, a2=a2_strong))
    assert r_both["a1_beats_a0"] is True and r_both["a2_beats_a0"] is True
    assert r_both["winner"] == "a2" and r_both["run_compress"] is True
    assert r_both["a2_minus_a1"]["weighted"]["mean"] == pytest.approx(0.003)

    # A0 failed distillation (absent from values_by_arm).
    r_no_a0 = arch_bundle.apply_decision_rules(
        dict(p4=p4, a1=a1, a2=a2),
        distill_status=dict(a0="distillation failure", a1="passed", a2="passed"),
    )
    assert r_no_a0["lever_open"] is False
    assert r_no_a0["outcome"] == "a0_distillation_failure"
    assert r_no_a0["run_compress"] is False


def test_parity_gate_boundary_and_failure_stops_arm(small_actor, tmp_path):
    assert arch_bundle.check_parity_gate(-0.0005)["passed"] is True
    assert arch_bundle.check_parity_gate(-0.0005)["status"] == "passed"
    failed = arch_bundle.check_parity_gate(-0.0005001)
    assert failed["passed"] is False and failed["status"] == "distillation failure"

    # Run distill_a1 with an impossibly high parity threshold so it fails parity gate cleanly.
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, parity_threshold=1.0, root=root
    )
    until = time.monotonic() + 300.0
    d_res = runner.distill("a1", until)
    assert d_res["complete"] is True
    assert d_res["parity_passed"] is False
    assert d_res["status"] == "distillation failure"

    # VRPO for the failed arm must stop immediately and record distillation failure without training.
    v_res = runner.vrpo("a1", until)
    assert v_res["complete"] is True
    assert v_res["skipped"] is True
    assert v_res["status"] == "distillation failure"
    assert not (root / "vrpo_a1/ckpt").exists()


# -------------------------------------------------------------- CPU smoke CLI
def test_arch_bundle_smoke_cli_and_guard(small_actor, tmp_path):
    # Full parts must refuse to run before smoke passes.
    with pytest.raises(RuntimeError, match="smoke must pass"):
        arch_bundle.main([
            "distill_a0", "--drive", str(tmp_path), "--p4-best", str(small_actor),
            "--parent", str(small_actor), "--device", "cpu", "--threads", "1",
        ])

    # Run smoke via CLI (includes A0 == QNet bitwise check on vrpo4_final.pt and forced resumes).
    arch_bundle.main([
        "smoke", "--drive", str(tmp_path), "--small", str(small_actor),
        "--device", "cpu", "--threads", "1",
    ])
    root = tmp_path / arch_bundle.ROOT
    smoke_res = arch_bundle.read_json(root / "smoke/result.json")
    assert smoke_res["complete"] is True
    assert smoke_res["a0_qnet_check"]["exact_match"] is True
    assert smoke_res["a0_qnet_check"]["max_abs_diff"] == 0.0
    assert smoke_res["resumed_all_parts"] is True

    # Rebuild SUMMARY.json via CLI and verify budget accounting & verbatim rules.
    (root / "SUMMARY.json").write_text("{}")
    arch_bundle.main(["summary", "--drive", str(tmp_path)])
    summ = arch_bundle.read_json(root / "SUMMARY.json")
    assert summ["parts"]["smoke"] == smoke_res
    assert summ["rule_text"] == arch_bundle.PREREGISTERED_RULES
    assert summ["budget"]["parts"]["smoke"]["status"] == "complete"
    assert 10.0 <= summ["budget"]["expected_a100_hours_no_compress"] <= 12.0


# ---------------------------------------------- resume & provenance tests
def test_resume_screen_provenance_and_compress_skip(small_actor, tmp_path):
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root
    )
    until = time.monotonic() + 300.0

    # Distill & VRPO A0 and A2 with forced pauses; mark A1 as distillation failure to test mixed arms.
    for arm in ("a0", "a2"):
        p1 = runner.distill(arm, until, max_steps=2)
        assert not p1["complete"] and p1["distill"]["steps"] == 2
        p2 = runner.distill(arm, until, parity_until=time.monotonic() - 1.0)
        assert not p2["complete"] and p2["distill"]["complete"]
        done_d = runner.distill(arm, until)
        assert done_d["complete"] and done_d["parity_passed"]

        p_v = runner.vrpo(arm, until, max_iters=2)
        assert not p_v["complete"] and p_v["iterations"] == 2
        # Plant an orphaned evaluation actor after committed iteration 2; resume must remove it.
        orphan = root / f"vrpo_{arm}/evaluations/actor_000099.pt"
        orphan.write_bytes(b"orphan")
        done_v = runner.vrpo(arm, until)
        assert not orphan.exists()
        assert done_v["complete"] and done_v["fit"]["iterations"] == 3

    # Mark A1 as distillation failure and confirm vrpo_a1 skips.
    equity_refit.write_json(
        root / "distill_a1/result.json",
        dict(complete=True, arm="a1", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a1", until)["skipped"] is True

    # Screen with forced pause and resume.
    assert not runner.screen(time.monotonic() - 1.0)["complete"]
    scr = runner.screen(until)
    assert scr["complete"] and set(scr["arms"]) == {"p4", "a0", "a2"}
    assert scr["skipped_arms"] == {"a1": "distillation failure"}
    assert "a2" in scr["measurements"] and scr["measurements"]["a2"]["cpu_ms_batch1"] > 0

    # Tamper with a screen chunk provenance and confirm decide rejects it.
    chunk_path = root / "screen/a2/zero_000000.json"
    orig_chunk = arch_bundle.read_json(chunk_path)
    equity_refit.write_json(
        chunk_path,
        {**orig_chunk, "provenance": {**orig_chunk["provenance"], "seed": -1}},
    )
    with pytest.raises(ValueError, match="screen chunk provenance differs"):
        runner.decide()
    equity_refit.write_json(chunk_path, orig_chunk)

    dec = runner.decide()
    assert dec["complete"] and dec["a1_minus_a0"] is None and dec["a2_minus_a0"] is not None
    assert dec["equal_iteration"]["a0_iterations"] == 3
    assert dec["equal_iteration"]["arms"]["a2"]["reached_a0_iterations"] is True

    # If decide did not select a winner, verify compress skips cleanly.
    if not dec["run_compress"]:
        comp = runner.compress(until)
        assert comp["complete"] and comp["skipped"] and comp["qualifies_for_mac_gates"] is False


# ------------------------------------------------- equal-compute stopping test
def test_vrpo_equal_compute_stopping_by_counted_gpu_seconds(small_actor, tmp_path, monkeypatch):
    root = tmp_path / arch_bundle.ROOT
    # 0.001 hours = 3.6 counted GPU seconds; each mocked iteration charges 1.5 counted seconds.
    budget_hours = 3.6 / 3600.0
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=budget_hours, root=root
    )
    until = time.monotonic() + 300.0
    d_res = runner.distill("a0", until)
    assert d_res["complete"] and d_res["parity_passed"]

    real_iterate = arch_bundle.vrpo_gpu.Learner.iterate

    def counted_iterate(self):
        before = self.counted_gpu_seconds
        row = real_iterate(self)
        # Charge an exact 1.5 counted seconds per iteration so stopping is deterministic:
        # iter 1 -> 1.5s (< 3.6), iter 2 -> 3.0s (< 3.6), iter 3 -> 4.5s (>= 3.6 -> STOP).
        self.counted_gpu_seconds = before + 1.5
        return row

    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "iterate", counted_iterate)

    # First call: pause after 1 iteration (counted = 1.5s < 3.6s), no iteration_limit!
    part1 = runner.vrpo("a0", until, max_iters=1, iteration_limit=100)
    assert not part1["complete"]
    assert part1["iterations"] == 1
    assert part1["counted_gpu_seconds"] == pytest.approx(1.5)

    # Verify checkpoint persisted counted_gpu_seconds cleanly.
    saved = checkpoint.Rotating(root / "vrpo_a0/ckpt").load()
    assert saved["counted_gpu_seconds"] == pytest.approx(1.5)

    # Resume with high iteration_limit=100: must stop strictly because counted_gpu_seconds >= 3.6s at iter 3.
    part2 = runner.vrpo("a0", until, iteration_limit=100)
    assert part2["complete"] is True
    assert part2["fit"]["iterations"] == 3
    assert part2["fit"]["counted_gpu_seconds"] == pytest.approx(4.5)
    assert part2["fit"]["stop"] == "counted_gpu_seconds budget"
    assert (root / "vrpo_a0/best_actor.pt").is_file()
    assert (root / "vrpo_a0/equal_iter_actor.pt").is_file()

    # Check A2 records equal_iter_actor.pt when reaching A0's iteration count (3),
    # and reports equal_iter_reached=False if stopped earlier by counted_gpu_seconds.
    d_a2 = runner.distill("a2", until)
    assert d_a2["complete"] and d_a2["parity_passed"]
    # Give A2 a tighter cost (2.0s/iter -> stops at iter 2 with 4.0s >= 3.6s < A0's 3 iters).
    def slower_iterate(self):
        before = self.counted_gpu_seconds
        row = real_iterate(self)
        self.counted_gpu_seconds = before + 2.0
        return row

    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "iterate", slower_iterate)
    a2_done = runner.vrpo("a2", until, iteration_limit=100)
    assert a2_done["complete"] is True
    assert a2_done["fit"]["iterations"] == 2
    assert a2_done["fit"]["counted_gpu_seconds"] == pytest.approx(4.0)
    assert a2_done["fit"]["stop"] == "counted_gpu_seconds budget"
    assert a2_done["fit"]["a0_iterations"] == 3
    assert a2_done["fit"]["reached_a0_iterations"] is False

    eq = arch_bundle.build_equal_iteration_report(root)
    assert eq["a0_iterations"] == 3
    assert eq["arms"]["a2"]["common_iteration_target"] == 2
    assert eq["arms"]["a2"]["arm_monitor_at_common"]["iteration"] == 2
    assert eq["arms"]["a2"]["a0_monitor_at_common"]["iteration"] == 2


def test_notebook_json_valid():
    nb_path = Path(__file__).resolve().parents[1] / "colab/tuppi_bundle_arch_20261201.ipynb"
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    sources = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    assert 'BRANCH = "bundle/colab-arch-20261201"' in sources
    for part in ("smoke", "distill_a0", "distill_a1", "distill_a2",
                 "vrpo_a0", "vrpo_a1", "vrpo_a2", "screen", "decide", "compress", "summary"):
        assert f'"{part}"' in sources
