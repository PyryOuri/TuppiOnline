"""CPU tests for the architecture bundle runner, decision rules, provenance, resume, and SIGTERM."""

from __future__ import annotations

import json
import math
import os
import signal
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


@pytest.fixture
def alt_small_actor(tmp_path) -> Path:
    torch.manual_seed(23)
    path = tmp_path / "small_alt.pt"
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
    assert res["preregistered_additions"] == arch_bundle.PREREGISTERED_ADDITIONS
    assert res["lever_open"] is True
    assert res["a1_beats_a0"] is True and res["a2_beats_a0"] is False
    assert res["winner"] == "a1"
    assert res["winner_beats_p4"] is True
    assert res["worth_taking_to_product"] is True
    assert res["run_compress"] is True
    assert res["outcome"] == "winner_ready_for_compression"
    assert res["tested_scope"] == "a1_and_a2"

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


def test_decision_rules_finding8_inconclusive_and_scope():
    ref = np.array([-0.10, 0.10, -0.10, 0.10, -0.05, 0.05, -0.05, 0.05])
    m_ref = np.array([0.0, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 1.0])
    p4 = _synthetic_arm(ref, ref, m_ref)
    a0 = _synthetic_arm(ref, ref, m_ref)
    a1 = _synthetic_arm(ref, ref, m_ref, dz=0.001, dw=0.002, dm=0.05)
    a2 = _synthetic_arm(ref, ref, m_ref, dz=-0.002, dw=-0.001, dm=-0.05)

    # Finding 8a: A0 passes parity, BOTH A1 and A2 fail parity -> inconclusive, NOT lever_closed.
    r_both_fail = arch_bundle.apply_decision_rules(
        dict(p4=p4, a0=a0),
        distill_status=dict(a0="passed", a1="distillation failure", a2="distillation failure"),
    )
    assert r_both_fail["outcome"] == "inconclusive: distillation failure"
    assert r_both_fail["lever_open"] is False
    assert r_both_fail["winner"] is None
    assert r_both_fail["run_compress"] is False
    assert r_both_fail["tested_challengers"] == []

    # Finding 8b: A0 itself fails parity -> inconclusive, NOT lever_closed.
    r_no_a0 = arch_bundle.apply_decision_rules(
        dict(p4=p4, a1=a1, a2=a2),
        distill_status=dict(a0="distillation failure", a1="passed", a2="passed"),
    )
    assert r_no_a0["outcome"] == "inconclusive: distillation failure"
    assert r_no_a0["lever_open"] is False
    assert r_no_a0["run_compress"] is False

    # Single challenger tested and failed Rule 1 -> lever_closed with explicit tested_scope.
    r_one_closed = arch_bundle.apply_decision_rules(
        dict(p4=p4, a0=a0, a2=a2),
        distill_status=dict(a0="passed", a1="distillation failure", a2="passed"),
    )
    assert r_one_closed["outcome"] == "lever_closed"
    assert r_one_closed["tested_challengers"] == ["a2"]
    assert r_one_closed["tested_scope"] == "a2_only"


def test_decision_rules_finding9_both_pass_tiebreak():
    ref = np.array([-0.10, 0.10, -0.10, 0.10, -0.05, 0.05, -0.05, 0.05])
    m_ref = np.array([0.0, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 1.0])
    p4 = _synthetic_arm(ref, ref, m_ref)
    a0 = _synthetic_arm(ref, ref, m_ref, dz=-0.003, dw=-0.003, dm=-0.05)

    # Case 1: Both A1 and A2 pass Rule 1; A2 has HIGHER weighted mean vs A0 (and P4),
    # BUT A2 fails Rule 2 on matches against P4 while A1 passes Rule 2 -> winner MUST be A1!
    a1_passes_r2 = _synthetic_arm(ref, ref, m_ref, dz=0.001, dw=0.002, dm=0.05)
    a2_higher_w_fails_r2 = _synthetic_arm(ref, ref, m_ref, dz=0.002, dw=0.006, dm=-0.01)
    r1 = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1_passes_r2, a2=a2_higher_w_fails_r2))
    assert r1["a1_beats_a0"] is True and r1["a2_beats_a0"] is True
    assert r1["beats_p4"]["a1"] is True and r1["beats_p4"]["a2"] is False
    assert r1["winner"] == "a1"
    assert r1["winner_beats_p4"] is True
    assert r1["run_compress"] is True
    assert r1["outcome"] == "winner_ready_for_compression"

    # Case 2: Both A1 and A2 pass Rule 1 AND Rule 2 -> winner has higher paired weighted mean vs P4.
    a2_passes_r2_higher = _synthetic_arm(ref, ref, m_ref, dz=0.001, dw=0.005, dm=0.04)
    r2 = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1_passes_r2, a2=a2_passes_r2_higher))
    assert r2["rule1_passers"] == ["a1", "a2"]
    assert r2["rule2_passers"] == ["a1", "a2"]
    assert r2["winner"] == "a2"
    assert r2["run_compress"] is True
    assert r2["outcome"] == "winner_ready_for_compression"

    # Case 3: Both A1 and A2 pass Rule 1, NEITHER passes Rule 2 -> no compression.
    a1_below_p4 = _synthetic_arm(ref, ref, m_ref, dz=-0.001, dw=-0.001, dm=-0.01)
    a2_below_p4 = _synthetic_arm(ref, ref, m_ref, dz=-0.001, dw=-0.0005, dm=-0.01)
    r3 = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1_below_p4, a2=a2_below_p4))
    assert r3["lever_open"] is True
    assert r3["rule1_passers"] == ["a1", "a2"]
    assert r3["rule2_passers"] == []
    assert r3["winner"] is None
    assert r3["run_compress"] is False
    assert r3["worth_taking_to_product"] is False
    assert r3["outcome"] == "lever_open_below_p4"


# ----------------------------------------------------------- parity & hash checks
def test_parity_gate_boundary_and_failure_stops_arm(small_actor, tmp_path):
    assert arch_bundle.check_parity_gate(-0.0005)["passed"] is True
    assert arch_bundle.check_parity_gate(-0.0005)["status"] == "passed"
    failed = arch_bundle.check_parity_gate(-0.0005001)
    assert failed["passed"] is False and failed["status"] == "distillation failure"

    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, parity_threshold=1.0, root=root
    )
    until = time.monotonic() + 300.0
    d_res = runner.distill("a1", until)
    assert d_res["complete"] is True
    assert d_res["parity_passed"] is False
    assert d_res["status"] == "distillation failure"
    assert d_res["gpu_name"] == "cpu"

    v_res = runner.vrpo("a1", until)
    assert v_res["complete"] is True
    assert v_res["skipped"] is True
    assert v_res["status"] == "distillation failure"
    assert not (root / "vrpo_a1/ckpt").exists()


def test_parity_gate_hash_tamper_blocks_vrpo(small_actor, alt_small_actor, tmp_path):
    """Finding 4: swapping student.pt after parity gate must fail before VRPO starts."""
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    d_res = runner.distill("a0", until)
    assert d_res["complete"] and d_res["parity_passed"]

    # Overwrite student.pt with different same-shape weights.
    student_path = root / "distill_a0/student.pt"
    student_path.write_bytes(alt_small_actor.read_bytes())
    with pytest.raises(ValueError, match="parity-approved student_sha256"):
        runner.vrpo("a0", until)


def test_frozen_experiment_manifest_and_trajectory_fingerprints(small_actor, alt_small_actor, tmp_path, monkeypatch):
    """Findings 5, 6, 7: frozen experiment manifest blocks input drift even on reuse; teacher trajectories match."""
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    d0 = runner.distill("a0", until)
    d1 = runner.distill("a1", until)
    assert d0["complete"] and d1["complete"]
    # Finding 7: both arms saw identical teacher trajectories.
    assert (root / "distill_a0/fit/chunk_fingerprints.json").is_file()
    assert d0["teacher_dataset_sha256"] == d1["teacher_dataset_sha256"]

    # Finding 5: reusing completed distill_a0 with different P4 best must fail.
    runner_diff_p4 = arch_bundle.ArchBundle(
        tmp_path, alt_small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root
    )
    with pytest.raises(ValueError, match="experiment manifest"):
        runner_diff_p4.distill("a0", until)

    # Finding 5: changing VRPO budget must fail even when reusing completed distill_a0.
    runner_diff_budget = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=5.0, root=root
    )
    with pytest.raises(ValueError, match="experiment manifest"):
        runner_diff_budget.distill("a0", until)

    # Finding 6: changing code revision must fail.
    monkeypatch.setattr(arch_bundle, "_git_revision", lambda: "deadbeef0000")
    with pytest.raises(ValueError, match="experiment manifest"):
        runner.distill("a0", until)
    monkeypatch.undo()

    # Finding 7: tampering with teacher_dataset_sha256 on one arm is caught.
    d1_path = root / "distill_a1/result.json"
    orig_d1 = arch_bundle.read_json(d1_path)
    equity_refit.write_json(d1_path, {**orig_d1, "teacher_dataset_sha256": "0" * 64})
    with pytest.raises(ValueError, match="teacher trajectories differed"):
        runner.distill("a0", until)
    equity_refit.write_json(d1_path, orig_d1)


# -------------------------------------------- guard, under-budget & terminal eval
def test_guard_under_budget_and_terminal_monitor_eval(small_actor, tmp_path, monkeypatch):
    """Findings 1 & 3: under-budget non-guard arm is incomplete & unscreenable; guard arm is screened;
    terminal monitor evaluation always runs at budget end."""
    root = tmp_path / arch_bundle.ROOT
    budget_s = 3.6
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=budget_s / 3600.0, root=root
    )
    until = time.monotonic() + 300.0
    for arm in arch_bundle.ARM_NAMES:
        assert runner.distill(arm, until)["complete"]

    # Force eval_every=10 so iter 3 does NOT naturally evaluate during iterate(); terminal eval must run!
    real_vrpo_cfg = arch_bundle.ArchBundle._vrpo_config

    def cfg_eval10(self, arm, student_path):
        cfg = real_vrpo_cfg(self, arm, student_path)
        cfg.eval_every = 10
        return cfg

    monkeypatch.setattr(arch_bundle.ArchBundle, "_vrpo_config", cfg_eval10)
    real_iterate = arch_bundle.vrpo_gpu.Learner.iterate

    def counted_1p5(self):
        before = self.counted_gpu_seconds
        row = real_iterate(self)
        self.counted_gpu_seconds = before + 1.5
        return row

    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "iterate", counted_1p5)

    # 1. Under-budget stop via iteration_limit=1 (1.5s < 3.6s) -> MUST be incomplete!
    under = runner.vrpo("a0", until, iteration_limit=1)
    assert under["complete"] is False
    assert under["status"] == "incomplete"
    with pytest.raises(RuntimeError, match="finish vrpo_a0"):
        runner.screen(until)

    # Finish A0 to budget at iter 3 (4.5s >= 3.6s). Iter 3 was not a multiple of 10 -> terminal eval must run!
    a0_done = runner.vrpo("a0", until, iteration_limit=100)
    assert a0_done["complete"] is True
    assert a0_done["fit"]["iterations"] == 3
    assert a0_done["fit"]["terminal_eval_ran"] is True
    assert a0_done["fit"]["overshoot_seconds"] == pytest.approx(0.9)
    assert a0_done["selected_checkpoint_sha256"] == arch_bundle.sha256(root / "vrpo_a0/best_actor.pt")
    assert (root / "vrpo_a0/evaluations/actor_000003.pt").is_file()
    a0_eval_rows = arch_bundle._read_eval_rows(root / "vrpo_a0/log.jsonl")
    assert any(r["iteration"] == 3 and r.get("terminal_eval") is True for r in a0_eval_rows)

    # 2. Guard stop under budget for A1 (stopped at iter 2, counted 3.0s < 3.6s):
    # MUST be marked complete with "stopped by guard at 3.0 counted s" and admitted to screen!
    def guard_at_iter2(self):
        before = self.counted_gpu_seconds
        row = real_iterate(self)
        self.counted_gpu_seconds = before + 1.5
        if self.iteration == 2:
            self.stopped = "guard: 3 evaluations significantly below small"
            row["stopped"] = self.stopped
        return row

    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "iterate", guard_at_iter2)
    a1_guard = runner.vrpo("a1", until, iteration_limit=100)
    assert a1_guard["complete"] is True
    assert a1_guard["stopped_by_guard"] is True
    assert a1_guard["stop"] == "stopped by guard at 3.0 counted s"
    assert a1_guard["status"] == "stopped by guard at 3.0 counted s"
    assert a1_guard["fit"]["stopped_by_guard"] is True
    assert a1_guard["fit"]["stop"] == "stopped by guard at 3.0 counted s"

    # 3. Finish A2 normally, then test that a corrupted under-budget non-guard result is refused by screen().
    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "iterate", counted_1p5)
    a2_done = runner.vrpo("a2", until, iteration_limit=100)
    assert a2_done["complete"] is True

    fit_a2_path = root / "vrpo_a2/fit.json"
    orig_fit_a2 = arch_bundle.read_json(fit_a2_path)
    equity_refit.write_json(fit_a2_path, {**orig_fit_a2, "counted_gpu_seconds": 1.0, "stopped_by_guard": False})
    with pytest.raises(RuntimeError, match="ended under budget"):
        runner.screen(until)
    equity_refit.write_json(fit_a2_path, orig_fit_a2)

    # With valid A0 (budget), A1 (guard), A2 (budget), screen succeeds and records guard stop in metadata!
    scr = runner.screen(until)
    assert scr["complete"] is True
    assert set(scr["arms"]) == {"p4", "a0", "a1", "a2"}
    assert scr["arm_metadata"]["a1"]["stopped_by_guard"] is True
    assert scr["arm_metadata"]["a1"]["stop"] == "stopped by guard at 3.0 counted s"


# --------------------------------------------------- equal-iteration exactness
def test_equal_iteration_exactness(small_actor, tmp_path):
    """Finding 2: equal-iteration report uses ONE exact shared iteration, evaluates a saved
    checkpoint when no monitor row exists, and reports missing rather than substituting."""
    root = tmp_path / "eq_root"

    def _write_arm(arm: str, final_iter: int, monitored: dict[int, float], saved_ckpts: dict[int, Path] | None = None):
        arm_dir = root / f"vrpo_{arm}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for it, mean in sorted(monitored.items()):
            lines.append(json.dumps(dict(iteration=it, eval={small_actor.stem: [mean, 0.01]})))
        (arm_dir / "log.jsonl").write_text("\n".join(lines) + "\n")
        equity_refit.write_json(
            arm_dir / "fit.json",
            dict(arm=arm, iterations=final_iter, actor_iterations=final_iter - 1, counted_gpu_seconds=10.0,
                 best=dict(iteration=max(monitored), mean=monitored[max(monitored)])),
        )
        equity_refit.write_json(
            arm_dir / "result.json",
            dict(complete=True, arm=arm, skipped=False, status="complete", counted_gpu_seconds=10.0),
        )
        for it, src in (saved_ckpts or {}).items():
            blob = torch.load(src, map_location="cpu", weights_only=False)
            blob["iteration"] = it
            target = arm_dir / "equal_iter_actor.pt" if it != final_iter else arm_dir / "final_actor.pt"
            checkpoint.atomic_save(blob, target)

    # Case A: A0 monitored at 50, 60; A2 left warmup at 57 and finished at 59 (monitored at 57, 59).
    # No single iteration has both arms -> common_iteration=59, A2 monitored at 59, A0 MISSING (NOT 50!).
    _write_arm("a0", 60, {50: 0.01, 60: 0.02})
    _write_arm("a2", 59, {57: 0.03, 59: 0.04})
    rep_a = arch_bundle.build_equal_iteration_report(root, parent=small_actor, dev=CPU, eval_base=4)
    assert rep_a["common_iteration"] == 59
    assert rep_a["arms"]["a2"]["status"] == "monitored"
    assert rep_a["arms"]["a2"]["eval_at_common"]["iteration"] == 59
    assert rep_a["arms"]["a0"]["status"] == "missing"
    assert rep_a["arms"]["a0"]["eval_at_common"]["iteration"] == 59
    assert rep_a["arms"]["a0"]["eval_at_common"]["eval"] is None

    # Case B: A0 finishes at 55 (monitored at 50, 55); A2 finishes at 60 (monitored at 50, 60)
    # AND A2 saved equal_iter_actor.pt at exact iteration 55!
    # Common iteration must be 55; A2's saved checkpoint at 55 is evaluated and cached!
    root_b = tmp_path / "eq_root_b"
    root = root_b
    _write_arm("a0", 55, {50: 0.01, 55: 0.02})
    _write_arm("a2", 60, {50: 0.03, 60: 0.05}, saved_ckpts={55: small_actor})
    rep_b = arch_bundle.build_equal_iteration_report(root_b, parent=small_actor, dev=CPU, eval_base=4)
    assert rep_b["common_iteration"] == 55
    assert rep_b["arms"]["a0"]["status"] == "monitored"
    assert rep_b["arms"]["a0"]["eval_at_common"]["iteration"] == 55
    assert rep_b["arms"]["a2"]["status"] == "evaluated_checkpoint"
    assert rep_b["arms"]["a2"]["eval_at_common"]["iteration"] == 55
    assert small_actor.stem in rep_b["arms"]["a2"]["eval_at_common"]["eval"]

    # Offline call (like summary(root)) reads the cached evaluation at 55 without needing dev/parent!
    rep_b_offline = arch_bundle.build_equal_iteration_report(root_b)
    assert rep_b_offline["common_iteration"] == 55
    assert rep_b_offline["arms"]["a2"]["status"] == "evaluated_checkpoint"
    assert rep_b_offline["arms"]["a2"]["eval_at_common"]["eval"] == rep_b["arms"]["a2"]["eval_at_common"]["eval"]


# ----------------------------------------- winner sha256 bound to compression
def test_winner_sha256_bound_through_compress(small_actor, alt_small_actor, tmp_path):
    """Finding 10: replacing vrpo_{winner}/best_actor.pt after decide must block compression."""
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    for arm in ("a0", "a2"):
        assert runner.distill(arm, until)["complete"]
        assert runner.vrpo(arm, until)["complete"]
    equity_refit.write_json(
        root / "distill_a1/result.json",
        dict(complete=True, arm="a1", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a1", until)["skipped"] is True
    scr = runner.screen(until)
    assert scr["complete"]
    dec = runner.decide()
    assert dec["complete"]

    # Force a winning decision pointing at a2's screened hash so compress runs through the real decision path.
    a2_sha = scr["selected_checkpoints"]["a2"]
    dec_winning = {
        **dec,
        "outcome": "winner_ready_for_compression",
        "lever_open": True,
        "winner": "a2",
        "winner_beats_p4": True,
        "worth_taking_to_product": True,
        "run_compress": True,
        "winner_sha256": a2_sha,
        "selected_checkpoint_sha256": a2_sha,
    }
    equity_refit.write_json(root / "decide/result.json", dec_winning)

    # Swap vrpo_a2/best_actor.pt -> compress MUST refuse!
    best_a2 = root / "vrpo_a2/best_actor.pt"
    orig_bytes = best_a2.read_bytes()
    best_a2.write_bytes(alt_small_actor.read_bytes())
    with pytest.raises(ValueError, match="differs from screened winner"):
        runner.compress(until)

    # Restore original winner checkpoint -> compress succeeds and carries the exact sha256!
    best_a2.write_bytes(orig_bytes)
    comp = runner.compress(until)
    assert comp["complete"] and not comp["skipped"]
    assert comp["winner"] == "a2"
    assert comp["winner_sha256"] == a2_sha
    assert comp["selected_checkpoint_sha256"] == a2_sha


# ------------------------------------------------------------ SIGTERM handling
def test_sigterm_cooperative_pause_in_runner(small_actor, tmp_path, monkeypatch):
    """Finding 11: SIGTERM triggers a cooperative pause after the current work unit, saves
    durable checkpoints, updates SUMMARY.json, and exits with code 2."""
    # 1. Unit test _Deadline comparisons with _StopFlag.
    flag = arch_bundle._StopFlag()
    dl = arch_bundle._Deadline(time.monotonic() + 3600.0, flag)
    assert time.monotonic() < dl
    assert not (time.monotonic() >= dl)
    flag.request(signal.SIGTERM)
    assert not (time.monotonic() < dl)
    assert time.monotonic() >= dl

    # 2. End-to-end SIGTERM through main() during distill_a0.
    p4_768 = MODELS / "vrpo4_final.pt"
    root = tmp_path / arch_bundle.ROOT
    # Plant a valid smoke bound to small_actor so we can run a toy-sized main() with SIGTERM.
    monkeypatch.setattr(arch_bundle, "ARMS", arch_bundle.TOY_ARMS)
    smoke_res = arch_bundle.smoke(root, small_actor, CPU, time.monotonic() + 300.0, p4_best=small_actor)
    assert smoke_res["complete"] and not smoke_res["p4_best_fallback"]

    # Make full distill use toy sizes in this test, and send SIGTERM to ourselves on the first step!
    real_distill_cfg = arch_bundle.ArchBundle._distill_config

    def fast_cfg(self, teacher_path, student_cfg, seed):
        cfg = real_distill_cfg(self, teacher_path, student_cfg, seed)
        cfg.decisions, cfg.steps, cfg.games_per_chunk, cfg.heldout_games, cfg.batch = 200, 6, 4, 2, 16
        cfg.save_steps, cfg.save_minutes = 100, 60.0
        return cfg

    monkeypatch.setattr(arch_bundle.ArchBundle, "_distill_config", fast_cfg)
    real_step = arch_bundle._BundledDistiller._step
    sent = {"done": False}

    def step_then_sigterm(self, data, rows):
        val = real_step(self, data, rows)
        if not sent["done"]:
            sent["done"] = True
            os.kill(os.getpid(), signal.SIGTERM)
        return val

    monkeypatch.setattr(arch_bundle._BundledDistiller, "_step", step_then_sigterm)

    with pytest.raises(SystemExit) as exc_info:
        arch_bundle.main([
            "distill_a0", "--drive", str(tmp_path), "--p4-best", str(small_actor),
            "--parent", str(small_actor), "--device", "cpu", "--threads", "1",
            "--allow-other-gpu",
        ])
    assert exc_info.value.code == 2

    res = arch_bundle.read_json(root / "distill_a0/result.json")
    assert res["complete"] is False
    assert res["paused_by_signal"] == signal.SIGTERM
    assert res["distill"]["steps"] == 1
    assert checkpoint.Rotating(root / "distill_a0/fit/ckpt").load()["iteration"] == 1
    assert (root / "SUMMARY.json").is_file()
    assert p4_768.is_file()


# ---------------------------------------- smoke binding, stale marker & GPU
def test_smoke_binding_stale_invalidation_and_gpu_policy(small_actor, alt_small_actor, tmp_path, monkeypatch):
    """Findings 12 & 13: smoke rejects wrong A0 shape, invalidates stale markers, binds full parts
    to exact P4/A0/checkout; GPU policy enforces A100 + BF16 + same GPU across VRPO arms."""
    # Finding 12: verify_a0_reproduces_qnet must reject a non-768x4 QNet against declared ARMS["a0"].
    with pytest.raises(ValueError, match="declared A0 config"):
        arch_bundle.verify_a0_reproduces_qnet(small_actor, CPU)

    # Finding 12: stale complete smoke marker is invalidated immediately if a re-smoke fails.
    root = tmp_path / arch_bundle.ROOT
    equity_refit.write_json(root / "smoke/result.json", dict(complete=True, status="complete"))
    with pytest.raises(ValueError, match="declared A0 config"):
        arch_bundle.smoke(root, small_actor, CPU, time.monotonic() + 60.0, p4_best=small_actor)
    stale = arch_bundle.read_json(root / "smoke/result.json")
    assert stale["complete"] is False

    # Run real fallback smoke (no --p4-best) -> succeeds for smoke, but MUST NOT authorize full parts!
    arch_bundle.main([
        "smoke", "--drive", str(tmp_path), "--small", str(small_actor),
        "--device", "cpu", "--threads", "1",
    ])
    smoke_res = arch_bundle.read_json(root / "smoke/result.json")
    assert smoke_res["complete"] is True
    assert smoke_res["p4_best_fallback"] is True
    assert smoke_res["gpu_name"] == "cpu"
    assert smoke_res["a0_qnet_check"]["exact_match"] is True
    assert smoke_res["a0_qnet_check"]["max_abs_diff"] == 0.0

    with pytest.raises(RuntimeError, match="fallback shipped QNet"):
        arch_bundle.main([
            "distill_a0", "--drive", str(tmp_path), "--p4-best", str(MODELS / "vrpo4_final.pt"),
            "--parent", str(small_actor), "--device", "cpu", "--threads", "1", "--allow-other-gpu",
        ])

    # Mark smoke as non-fallback for vrpo4_final.pt, then check wrong P4 hash and wrong checkout fail.
    equity_refit.write_json(root / "smoke/result.json", {**smoke_res, "p4_best_fallback": False})
    with pytest.raises(RuntimeError, match="smoke P4 hash"):
        arch_bundle._validate_smoke_for_full_run(root, small_actor)
    with pytest.raises(RuntimeError, match="code revision"):
        monkeypatch.setattr(arch_bundle, "_git_revision", lambda: "otherrev")
        arch_bundle._validate_smoke_for_full_run(root, MODELS / "vrpo4_final.pt")
    monkeypatch.undo()

    # Finding 13: A100 policy & BF16 check.
    with pytest.raises(RuntimeError, match="require an A100 GPU"):
        arch_bundle.check_gpu_policy(CPU, allow_other_gpu=False)
    assert arch_bundle.check_gpu_policy(CPU, allow_other_gpu=True) == "cpu"

    monkeypatch.setattr(arch_bundle, "_gpu_name", lambda dev: "Tesla T4")
    monkeypatch.setattr(arch_bundle, "_cuda_bf16_supported", lambda dev: False)
    with pytest.raises(RuntimeError, match="require an A100 GPU"):
        arch_bundle.check_gpu_policy(torch.device("cuda:0"), allow_other_gpu=False)
    with pytest.raises(RuntimeError, match="native BF16"):
        arch_bundle.check_gpu_policy(torch.device("cuda:0"), allow_other_gpu=True)

    monkeypatch.setattr(arch_bundle, "_gpu_name", lambda dev: "NVIDIA A100-SXM4-40GB")
    monkeypatch.setattr(arch_bundle, "_cuda_bf16_supported", lambda dev: True)
    assert arch_bundle.check_gpu_policy(torch.device("cuda:0"), allow_other_gpu=False) == "NVIDIA A100-SXM4-40GB"
    monkeypatch.undo()

    # Finding 13: same-GPU check refuses comparing VRPO arms run on different GPU models.
    gpu_root = tmp_path / "gpu_mismatch"
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, root=gpu_root)
    equity_refit.write_json(gpu_root / "vrpo_a0/inputs.json", dict(gpu_name="NVIDIA A100-SXM4-40GB"))
    equity_refit.write_json(gpu_root / "vrpo_a1/inputs.json", dict(gpu_name="NVIDIA L4"))
    with pytest.raises(ValueError, match="different GPU models"):
        runner._check_vrpo_gpu_consistency()

    # Rebuild SUMMARY.json via CLI and verify budget accounting & verbatim rules/additions.
    (root / "SUMMARY.json").write_text("{}")
    arch_bundle.main(["summary", "--drive", str(tmp_path)])
    summ = arch_bundle.read_json(root / "SUMMARY.json")
    assert summ["rule_text"] == arch_bundle.PREREGISTERED_RULES
    assert summ["preregistered_additions"] == arch_bundle.PREREGISTERED_ADDITIONS
    assert summ["budget"]["parts"]["smoke"]["status"] == "complete"
    assert summ["budget"]["parts"]["smoke"]["gpu_name"] == "cpu"
    lo, hi = summ["budget"]["expected_a100_hours_range_no_compress"]
    assert 10.0 <= lo < hi <= 20.0


# ---------------------------------------------- resume, timing & save cadence
def test_time_based_vrpo_saves_and_resume_provenance(small_actor, tmp_path, monkeypatch):
    """Findings 6, 14, 16: VRPO saves are time-based (10 min + pause + budget end), screen chunks
    record visits/equity/code_revision provenance, and budget accumulates wall time."""
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root, save_minutes=10.0
    )
    until = time.monotonic() + 300.0
    for arm in ("a0", "a2"):
        assert runner.distill(arm, until)["complete"]

    save_calls = []
    real_save = arch_bundle.vrpo_gpu.Learner.save

    def spy_save(self):
        save_calls.append(self.iteration)
        return real_save(self)

    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "save", spy_save)

    # Pause after 2 iterations with 10-min save cadence: should NOT save after iter 1, ONLY once on pause at iter 2!
    p_v = runner.vrpo("a0", until, max_iters=2)
    assert not p_v["complete"] and p_v["iterations"] == 2
    assert save_calls == [2]

    # Plant an orphaned evaluation actor and orphaned equal_iter_actor after committed iter 2.
    orphan = root / "vrpo_a0/evaluations/actor_000099.pt"
    orphan.write_bytes(b"orphan")
    # Resume to completion at iter 3 -> saves once at budget end (iter 3).
    done_v = runner.vrpo("a0", until)
    assert not orphan.exists()
    assert done_v["complete"] and done_v["fit"]["iterations"] == 3
    assert save_calls == [2, 3]
    assert done_v["invocations"] == 2
    assert done_v["cumulative_wall_seconds"] >= done_v["wall_seconds"]

    # Finish A2, mark A1 as distillation failure.
    assert runner.vrpo("a2", until)["complete"]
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
    assert scr["invocations"] == 2

    # Verify screen chunk provenance includes visits_sha256, equity_sha256, code_revision (Finding 6).
    chunk_path = root / "screen/a2/zero_000000.json"
    orig_chunk = arch_bundle.read_json(chunk_path)
    assert "visits_sha256" in orig_chunk["provenance"]
    assert "equity_sha256" in orig_chunk["provenance"]
    assert "code_revision" in orig_chunk["provenance"]

    # Tamper with visits_sha256 in a screen chunk and confirm decide rejects it.
    equity_refit.write_json(
        chunk_path,
        {**orig_chunk, "provenance": {**orig_chunk["provenance"], "visits_sha256": "0" * 64}},
    )
    with pytest.raises(ValueError, match="screen chunk provenance differs"):
        runner.decide()
    equity_refit.write_json(chunk_path, orig_chunk)

    dec = runner.decide()
    assert dec["complete"] and dec["a1_minus_a0"] is None and dec["a2_minus_a0"] is not None
    assert dec["equal_iteration"]["common_iteration"] == 3
    assert dec["equal_iteration"]["arms"]["a2"]["reached_a0_iterations"] is True

    summ = arch_bundle.summary(root)
    table = arch_bundle.format_budget_table(summ["budget"])
    assert "est_A100_h" in table and "wall_h" in table


def test_notebook_json_valid_and_compiles():
    nb_path = Path(__file__).resolve().parents[1] / "colab/tuppi_bundle_arch_20261201.ipynb"
    nb = json.loads(nb_path.read_text())
    assert nb["nbformat"] == 4
    sources = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    assert 'BRANCH = "bundle/colab-arch-20261201"' in sources
    assert "ALLOW_OTHER_GPU = False" in sources
    assert "SAVE_MINUTES = 10.0" in sources
    assert "select.select" in sources
    assert "smoke_rc != 0" in sources
    for part in ("smoke", "distill_a0", "distill_a1", "distill_a2",
                 "vrpo_a0", "vrpo_a1", "vrpo_a2", "screen", "decide", "compress", "summary"):
        assert f'"{part}"' in sources
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell_{i}", "exec")
