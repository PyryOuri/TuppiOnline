"""CPU tests for the architecture bundle runner, decision rules, provenance, resume, and SIGTERM."""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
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

    # Plant a valid P4 training state at iteration 302 for the full-mode CLI invocation.
    p4_state_dir = tmp_path / "p4_state"
    arch_bundle._build_toy_p4_state(p4_state_dir, small_actor, small_actor, CPU)
    p4_store = checkpoint.Rotating(p4_state_dir / "ckpt")
    p4_blob = p4_store.load()
    p4_blob["iteration"] = arch_bundle.P4_STATE_ITERATION
    p4_store.save(p4_blob)

    with pytest.raises(SystemExit) as exc_info:
        arch_bundle.main([
            "distill_a0", "--drive", str(tmp_path), "--p4-best", str(small_actor),
            "--p4-state", str(p4_state_dir),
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
    assert "shell=False" in sources
    assert "shell=True" not in sources
    assert "P4_STATE" in sources
    assert "--p4-state" in sources
    assert "read_pinned_commit" in sources
    assert "smoke_rc != 0" in sources
    for part in ("smoke", "distill_a0", "distill_a1", "distill_a2",
                 "vrpo_a0", "vrpo_a1", "vrpo_a2", "screen", "decide", "compress", "summary"):
        assert f'"{part}"' in sources
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"cell_{i}", "exec")


# ------------------------------------ Task F: final review findings A-J & #4
def test_decision_rules_finding_a_guard_stop_does_not_close_lever():
    """Finding A: guard-stopped challenger failing Rule 1 must not return lever_closed."""
    ref = np.array([-0.10, 0.10, -0.10, 0.10, -0.05, 0.05, -0.05, 0.05])
    m_ref = np.array([0.0, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 1.0])
    p4 = _synthetic_arm(ref, ref, m_ref)
    a0 = _synthetic_arm(ref, ref, m_ref)
    a1_loses = _synthetic_arm(ref, ref, m_ref, dz=-0.002, dw=-0.002, dm=-0.05)
    a2_loses = _synthetic_arm(ref, ref, m_ref, dz=-0.002, dw=-0.002, dm=-0.05)

    # Review's exact example: A1 guard-stopped at 1,000 s, A2 fails parity, A1 loses to A0 -> NOT lever_closed.
    res = arch_bundle.apply_decision_rules(
        dict(p4=p4, a0=a0, a1=a1_loses),
        distill_status=dict(a0="passed", a1="passed", a2="distillation failure"),
        budget_status=dict(a0="completed_budget", a1="guard_stopped", a2="incomplete"),
    )
    assert res["outcome"] == "inconclusive: no challenger completed its budget"
    assert res["lever_open"] is False
    assert res["winner"] is None
    assert res["completed_budget_challengers"] == []

    # Both challengers guard-stopped and lose -> still inconclusive, NOT lever_closed.
    res_both_guard = arch_bundle.apply_decision_rules(
        dict(p4=p4, a0=a0, a1=a1_loses, a2=a2_loses),
        distill_status=dict(a0="passed", a1="passed", a2="passed"),
        budget_status=dict(a0="completed_budget", a1="guard_stopped", a2="guard_stopped"),
    )
    assert res_both_guard["outcome"] == "inconclusive: no challenger completed its budget"

    # One challenger guard-stopped, the other completed budget and failed Rule 1 -> lever_closed.
    res_one_full = arch_bundle.apply_decision_rules(
        dict(p4=p4, a0=a0, a1=a1_loses, a2=a2_loses),
        distill_status=dict(a0="passed", a1="passed", a2="passed"),
        budget_status=dict(a0="completed_budget", a1="guard_stopped", a2="completed_budget"),
    )
    assert res_one_full["outcome"] == "lever_closed"
    assert res_one_full["completed_budget_challengers"] == ["a2"]

    # Preserve both parity-failure outcomes.
    res_no_challengers = arch_bundle.apply_decision_rules(
        dict(p4=p4, a0=a0),
        distill_status=dict(a0="passed", a1="distillation failure", a2="distillation failure"),
        budget_status=dict(a0="completed_budget", a1="incomplete", a2="incomplete"),
    )
    assert res_no_challengers["outcome"] == "inconclusive: distillation failure"
    res_no_a0 = arch_bundle.apply_decision_rules(
        dict(p4=p4, a1=a1_loses),
        distill_status=dict(a0="distillation failure", a1="passed", a2="distillation failure"),
        budget_status=dict(a0="incomplete", a1="guard_stopped", a2="incomplete"),
    )
    assert res_no_a0["outcome"] == "inconclusive: distillation failure"


def test_equal_iteration_finding_b_never_falls_back_to_earlier_shared_row(small_actor, tmp_path):
    """Finding B: A0 monitors 60/70 and trains to 100, A1 monitors 60 and terminal monitor 65 ->
    must pick 65 (A0 missing unless checkpoint at 65 exists), never fall back to 60."""
    root = tmp_path / "eq_b"

    def _write_arm(arm: str, final_iter: int, monitored: dict[int, float]):
        arm_dir = root / f"vrpo_{arm}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(dict(iteration=it, eval={small_actor.stem: [m, 0.01]})) for it, m in sorted(monitored.items())]
        (arm_dir / "log.jsonl").write_text("\n".join(lines) + "\n")
        equity_refit.write_json(
            arm_dir / "fit.json",
            dict(arm=arm, iterations=final_iter, actor_iterations=final_iter, counted_gpu_seconds=10.0,
                 best=dict(iteration=max(monitored), mean=monitored[max(monitored)])),
        )
        equity_refit.write_json(
            arm_dir / "result.json",
            dict(complete=True, arm=arm, skipped=False, status="complete", counted_gpu_seconds=10.0),
        )

    _write_arm("a0", 100, {60: 0.01, 70: 0.02})
    _write_arm("a1", 65, {60: 0.015, 65: 0.025})

    rep = arch_bundle.build_equal_iteration_report(root, parent=small_actor, dev=CPU, eval_base=4)
    assert rep["common_iteration"] == 65
    assert rep["arms"]["a1"]["status"] == "monitored"
    assert rep["arms"]["a1"]["eval_at_common"]["iteration"] == 65
    assert rep["arms"]["a0"]["status"] == "missing"
    assert rep["arms"]["a0"]["eval_at_common"]["iteration"] == 65
    assert rep["arms"]["a0"]["eval_at_common"]["eval"] is None

    # Now provide a saved checkpoint for A0 at exact iteration 65 -> evaluated at 65, and cached time retained!
    blob = torch.load(small_actor, map_location="cpu", weights_only=False)
    blob["iteration"] = 65
    checkpoint.atomic_save(blob, root / "vrpo_a0/evaluations/actor_000065.pt")
    rep2 = arch_bundle.build_equal_iteration_report(root, parent=small_actor, dev=CPU, eval_base=4)
    assert rep2["common_iteration"] == 65
    assert rep2["arms"]["a0"]["status"] == "evaluated_checkpoint"
    assert rep2["eval_seconds"] > 0.0
    # Reusing cache retains the measured evaluation time (Finding J)!
    rep3 = arch_bundle.build_equal_iteration_report(root, parent=small_actor, dev=CPU, eval_base=4)
    assert rep3["eval_seconds"] == rep2["eval_seconds"] and rep3["eval_seconds"] > 0.0


def test_stale_screen_manifest_refused_by_decide_and_compress(small_actor, tmp_path):
    """Finding C: changing A0 digest in screen/seed_manifest.json makes decide and compress refuse
    (including cached completed compression and skip paths)."""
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

    # Force a winning decision pointing at a2 and run a completed compression.
    a2_sha = scr["selected_checkpoints"]["a2"]
    dec_win = {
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
    equity_refit.write_json(root / "decide/result.json", dec_win)
    comp = runner.compress(until)
    assert comp["complete"] and not comp["skipped"]

    # Reviewer's probe: alter A0's digest in screen/seed_manifest.json while preserving A2, P4, parent!
    manifest_path = root / "screen/seed_manifest.json"
    orig_manifest = arch_bundle.read_json(manifest_path)
    tampered = {**orig_manifest, "actors": {**orig_manifest["actors"], "a0": "0" * 64}}
    equity_refit.write_json(manifest_path, tampered)

    # Cached completed compression MUST refuse!
    with pytest.raises(ValueError, match="screen_manifest_sha256"):
        runner.compress(until)

    # Skip path MUST also refuse when screen manifest changed!
    equity_refit.write_json(root / "decide/result.json", {**dec_win, "run_compress": False})
    with pytest.raises(ValueError, match="screen_manifest_sha256"):
        runner.compress(until)

    # decide() MUST refuse when screen manifest actor digest disagrees with committed VRPO selection!
    with pytest.raises(ValueError, match="actors"):
        runner.decide()

    equity_refit.write_json(manifest_path, orig_manifest)


def test_notebook_runner_interrupt_exit2_and_commit_pin(tmp_path):
    """Findings D, exit code 2 under Run all, and Session 2 detached commit pin."""
    nb_path = Path(__file__).resolve().parents[1] / "colab/tuppi_bundle_arch_20261201.ipynb"
    nb = json.loads(nb_path.read_text())

    def _cell_source(title_prefix: str) -> str:
        for cell in nb["cells"]:
            src = "".join(cell["source"])
            if cell["cell_type"] == "code" and src.startswith(title_prefix):
                return src
        raise AssertionError(f"cell {title_prefix!r} not found")

    # 1. Finding D: extract run_cmd from Machine cell and verify shell=False + waits for child checkpoint on interrupt.
    machine_src = _cell_source("#@title Machine")
    # Execute only the imports and run_cmd definition from the Machine cell.
    machine_prefix = machine_src.split("\ntry:\n    if run_cmd", 1)[0]
    ns: dict = {}
    exec(compile(machine_prefix, "machine_cell", "exec"), ns)
    run_cmd = ns["run_cmd"]

    with pytest.raises(TypeError, match="shell=False"):
        run_cmd("echo hi")

    marker = tmp_path / "ckpt_saved.txt"
    worker = tmp_path / "worker.py"
    worker.write_text(
        "import signal, sys, time\n"
        "from pathlib import Path\n"
        "stop = [False]\n"
        "def h(s, f):\n"
        "    stop[0] = True\n"
        "    print('caught', s, flush=True)\n"
        "signal.signal(signal.SIGTERM, h)\n"
        "print('ready', flush=True)\n"
        "while not stop[0]:\n"
        "    time.sleep(0.05)\n"
        "time.sleep(0.6)\n"
        f"Path({str(marker)!r}).write_text('saved')\n"
        "sys.exit(2)\n"
    )
    # Trigger SIGINT in the parent thread shortly after worker starts so run_cmd catches KeyboardInterrupt.
    main_pid = os.getpid()

    def _send_sigint():
        time.sleep(0.3)
        os.kill(main_pid, signal.SIGINT)

    t = threading.Thread(target=_send_sigint, daemon=True)
    t.start()
    with pytest.raises(KeyboardInterrupt):
        run_cmd([sys.executable, str(worker)], check=False, shutdown_timeout=10)
    t.join(timeout=5)
    # The runner MUST NOT have returned before the child wrote its checkpoint marker!
    assert marker.is_file() and marker.read_text() == "saved"

    # 2. Exit code 2 under Run all: extract run_part from Smoke cell and verify exit 2 raises RuntimeError.
    smoke_src = _cell_source("#@title Smoke")
    smoke_prefix = smoke_src.split("\nsmoke_rc = run_part", 1)[0]
    p4_best = tmp_path / "p4_best.pt"
    p4_best.write_bytes(b"p4")
    p4_state = tmp_path / "p4_state"
    p4_state.mkdir()
    parent = tmp_path / "parent.pt"
    parent.write_bytes(b"par")
    offer = tmp_path / "no_offer.pt"

    smoke_ns = {
        "sys": sys,
        "WORK": tmp_path,
        "OUT": tmp_path / "out",
        "P4_BEST": p4_best,
        "P4_STATE": p4_state,
        "PARENT": parent,
        "OFFER": offer,
        "HOURS": {"smoke": 0.25, "vrpo_a0": 3.5},
        "VRPO_HOURS": 2.5,
        "SAVE_MINUTES": 10.0,
        "ALLOW_OTHER_GPU": False,
        "ALLOW_RUNTIME_CHANGE": False,
        "run_cmd": lambda args, check=False: 2,
    }
    exec(compile(smoke_prefix, "smoke_cell", "exec"), smoke_ns)
    smoke_ns["SMOKE_OK"] = True
    with pytest.raises(RuntimeError, match="paused cleanly.*Drive.*next session"):
        smoke_ns["run_part"]("vrpo_a0")

    seen_args = []
    smoke_ns["run_cmd"] = lambda args, check=False: (seen_args.append(list(args)) or 0)
    assert smoke_ns["run_part"]("vrpo_a0") == 0
    assert "--allow-runtime-change" not in seen_args[-1]
    smoke_ns["ALLOW_RUNTIME_CHANGE"] = True
    assert smoke_ns["run_part"]("vrpo_a0") == 0
    assert "--allow-runtime-change" in seen_args[-1]

    # 3. Session 2 detached commit pinning: create a local git repo with two commits c1 -> c2 on branch.
    remote_repo = tmp_path / "remote_repo"
    remote_repo.mkdir()
    subprocess.run(["git", "init", "-b", "bundle/colab-arch-20261201", str(remote_repo)], check=True)
    subprocess.run(["git", "-C", str(remote_repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(remote_repo), "config", "user.name", "Test"], check=True)
    (remote_repo / "a.txt").write_text("v1\n")
    subprocess.run(["git", "-C", str(remote_repo), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(remote_repo), "commit", "-m", "commit one"], check=True)
    c1 = subprocess.check_output(["git", "-C", str(remote_repo), "rev-parse", "HEAD"], text=True).strip()
    (remote_repo / "a.txt").write_text("v2\n")
    subprocess.run(["git", "-C", str(remote_repo), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(remote_repo), "commit", "-m", "commit two"], check=True)
    c2 = subprocess.check_output(["git", "-C", str(remote_repo), "rev-parse", "HEAD"], text=True).strip()
    assert c1 != c2

    run_root = tmp_path / "drive_run_root"
    run_root.mkdir()
    (run_root / "code_revision.txt").write_text(c1 + "\n")

    code_src = _cell_source("#@title Code")
    # Point SRC to tmp_path/checkout and url to local remote_repo, and avoid chdir'ing pytest's process cwd.
    checkout_dir = tmp_path / "checkout"
    patched = (
        code_src
        .replace('SRC = Path("/content/TuppiOnline-arch-20261201")', f'SRC = Path({str(checkout_dir)!r})')
        .replace('url = f"https://x-access-token:{token}@github.com/{REPO}.git" if token else f"https://github.com/{REPO}.git"',
                 f'url = {str(remote_repo)!r}')
        .replace("os.chdir(SRC)", "pass")
    )
    code_ns = {
        "os": os,
        "subprocess": subprocess,
        "Path": Path,
        "REPO": "PyryOuri/TuppiOnline",
        "BRANCH": "bundle/colab-arch-20261201",
        "OUT": run_root,
    }
    exec(compile(patched, "code_cell", "exec"), code_ns)
    checked_out = subprocess.check_output(["git", "-C", str(checkout_dir), "rev-parse", "HEAD"], text=True).strip()
    assert checked_out == c1
    # Verify detached HEAD (symbolic-ref fails when detached).
    sym = subprocess.run(["git", "-C", str(checkout_dir), "symbolic-ref", "-q", "HEAD"], capture_output=True)
    assert sym.returncode != 0


def test_fit_only_recovery_gpu_name_protection(small_actor, tmp_path, monkeypatch):
    """Finding E: fit-only recovery refuses GPU mismatch by default and preserves the recorded GPU
    name (recording both names) when explicitly overridden."""
    root = tmp_path / arch_bundle.ROOT
    gpu = {"name": "NVIDIA A100-SXM4-40GB"}
    monkeypatch.setattr(arch_bundle, "_gpu_name", lambda dev: gpu["name"])

    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    assert runner.distill("a0", until)["complete"]
    assert runner.distill("a1", until)["complete"]
    a0_res = runner.vrpo("a0", until)
    assert a0_res["complete"] and a0_res["gpu_name"] == "NVIDIA A100-SXM4-40GB"

    # Simulate crash after fit.json was written and before result.json was written.
    (root / "vrpo_a0/result.json").unlink()

    # Switch to a different GPU model -> default fit-only recovery MUST refuse!
    gpu["name"] = "NVIDIA A100-PCIE-40GB"
    with pytest.raises(ValueError, match="differs from recorded VRPO GPU"):
        runner.vrpo("a0", until)

    # With explicit override on fit-only export: succeeds, preserves recorded GPU name, and records both names!
    recovered = runner.vrpo("a0", until, allow_export_gpu_mismatch=True)
    assert recovered["complete"] is True
    assert recovered["gpu_name"] == "NVIDIA A100-SXM4-40GB"
    assert recovered["export_gpu_name"] == "NVIDIA A100-PCIE-40GB"
    assert recovered["gpu_names"] == ["NVIDIA A100-SXM4-40GB", "NVIDIA A100-PCIE-40GB"]

    # Switching back to model A: vrpo_a1 and GPU consistency check succeed cleanly (no contradiction!).
    gpu["name"] = "NVIDIA A100-SXM4-40GB"
    assert runner.vrpo("a1", until)["complete"]
    gpus = runner._check_vrpo_gpu_consistency()
    assert gpus == {"a0": "NVIDIA A100-SXM4-40GB", "a1": "NVIDIA A100-SXM4-40GB"}

    # Resuming training (fit.json absent) on a different GPU refuses even with allow_export_gpu_mismatch=True!
    (root / "vrpo_a1/fit.json").unlink()
    (root / "vrpo_a1/result.json").unlink()
    gpu["name"] = "NVIDIA A100-PCIE-40GB"
    with pytest.raises(ValueError, match="differs from recorded VRPO GPU"):
        runner.vrpo("a1", until, allow_export_gpu_mismatch=True)


def test_vrpo_terminal_eval_deadline_and_decide_formal_first(small_actor, tmp_path, monkeypatch):
    """Finding F: budget-reaching VRPO state is saved before extra terminal monitor and resumes cleanly;
    decide writes formal decision first, honours deadline/error isolation, and enforces GPU policy."""
    root = tmp_path / arch_bundle.ROOT
    budget_s = 3.6
    stop_flag = arch_bundle._StopFlag()
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=budget_s / 3600.0, root=root, stop_flag=stop_flag
    )
    until = time.monotonic() + 300.0
    for arm in ("a0", "a1"):
        assert runner.distill(arm, until)["complete"]
    equity_refit.write_json(
        root / "distill_a2/result.json",
        dict(complete=True, arm="a2", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a2", until)["skipped"] is True

    real_vrpo_cfg = arch_bundle.ArchBundle._vrpo_config

    def cfg_eval10(self, arm, student_path):
        cfg = real_vrpo_cfg(self, arm, student_path)
        cfg.eval_every = 10
        return cfg

    monkeypatch.setattr(arch_bundle.ArchBundle, "_vrpo_config", cfg_eval10)
    real_iterate = arch_bundle.vrpo_gpu.Learner.iterate
    iter_calls = []

    def counted_and_stop_on_3(self):
        before = self.counted_gpu_seconds
        row = real_iterate(self)
        self.counted_gpu_seconds = before + 1.5
        iter_calls.append(self.iteration)
        if self.iteration == 3:
            stop_flag.request(signal.SIGTERM)
        return row

    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "iterate", counted_and_stop_on_3)
    paused = runner.vrpo("a0", until, iteration_limit=100)
    assert paused["complete"] is False
    assert paused.get("pending_terminal_eval") is True
    assert paused["iterations"] == 3
    # Budget-reaching state MUST already be durably saved at iteration 3!
    saved_state = checkpoint.Rotating(root / "vrpo_a0/ckpt").load()
    assert saved_state["iteration"] == 3

    # Resume with fresh stop_flag -> 0 extra training iterations, finishes terminal monitor!
    iter_calls.clear()
    runner2 = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=budget_s / 3600.0, root=root
    )
    a0_done = runner2.vrpo("a0", until, iteration_limit=100)
    assert iter_calls == []
    assert a0_done["complete"] is True
    assert a0_done["fit"]["iterations"] == 3
    assert a0_done["fit"]["terminal_eval_ran"] is True

    # Finish A1 to iteration 2 (guard stop) with saved checkpoint for A0 at iteration 2 so decide has an unevaluated checkpoint!
    def guard_at_2(self):
        before = self.counted_gpu_seconds
        row = real_iterate(self)
        self.counted_gpu_seconds = before + 1.5
        if self.iteration == 2:
            self.stopped = "guard: 3 evaluations significantly below small"
            row["stopped"] = self.stopped
        return row

    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "iterate", guard_at_2)
    assert runner2.vrpo("a1", until, iteration_limit=100)["complete"]
    assert runner2.screen(until)["complete"]

    # Plant an unevaluated checkpoint for A0 at iteration 2 (A1's terminal monitored iteration).
    blob = torch.load(small_actor, map_location="cpu", weights_only=False)
    blob["iteration"] = 2
    checkpoint.atomic_save(blob, root / "vrpo_a0/evaluations/actor_000002.pt")

    # 1. Expired deadline in decide: formal decision is STILL written and complete; supplemental report incomplete.
    dec_timeout = runner2.decide(until=time.monotonic() - 1.0)
    assert dec_timeout["complete"] is True
    assert dec_timeout["equal_iteration"]["complete"] is False
    assert arch_bundle.read_json(root / "decide/result.json")["complete"] is True

    # 2. Failure in equal-iteration eval: formal decision still written and complete; error recorded in supplemental.
    monkeypatch.setattr(arch_bundle, "_evaluate_monitor_checkpoint", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("eval boom")))
    dec_err = runner2.decide(until=until)
    assert dec_err["complete"] is True
    assert dec_err["equal_iteration"]["complete"] is False
    assert "eval boom" in dec_err["equal_iteration"]["arms"]["a0"]["eval_at_common"]["error"]

    # 3. GPU policy enforced on non-toy decide path that would launch full-size inference:
    # formal decision stays complete on disk, supplemental report records the policy error and never launches eval.
    exp_manifest_path = root / "experiment_manifest.json"
    orig_exp = arch_bundle.read_json(exp_manifest_path)
    equity_refit.write_json(exp_manifest_path, {**orig_exp, "toy": False})
    runner2.toy = False
    eval_called = []
    monkeypatch.setattr(arch_bundle, "_evaluate_monitor_checkpoint", lambda *a, **k: eval_called.append(True))
    dec_gpu = runner2.decide(until=until, allow_other_gpu=False)
    assert dec_gpu["complete"] is True
    assert dec_gpu["equal_iteration"]["complete"] is False
    assert "require an A100 GPU" in dec_gpu["equal_iteration"]["error"]
    assert eval_called == []
    equity_refit.write_json(exp_manifest_path, orig_exp)


def test_mixed_runtime_fingerprints_and_exact_target_refusal(small_actor, tmp_path):
    """Finding G: runtime fingerprints recorded in distill/parity/VRPO/screen, mixed fingerprints refused,
    exact-target mismatch refused, and evaluation arithmetic explicitly configured."""
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cudnn.deterministic is True

    # Pause distill_a0 at step 2, tamper runtime_fingerprint in chunk_fingerprints.json -> resume refuses!
    p0 = runner.distill("a0", until, max_steps=2)
    assert not p0["complete"]
    fp_path = root / "distill_a0/fit/chunk_fingerprints.json"
    orig_fp = arch_bundle.read_json(fp_path)
    first_key = next(iter(orig_fp))
    assert "runtime_fingerprint" in orig_fp[first_key]
    tampered_fp = {
        **orig_fp,
        first_key: {
            **orig_fp[first_key],
            "runtime_fingerprint": {**orig_fp[first_key]["runtime_fingerprint"], "torch_version": "0.0.0-fake"},
        },
    }
    equity_refit.write_json(fp_path, tampered_fp)
    with pytest.raises(ValueError, match="runtime fingerprint"):
        runner.distill("a0", until)
    equity_refit.write_json(fp_path, orig_fp)

    d0 = runner.distill("a0", until)
    d1 = runner.distill("a1", until)
    assert d0["complete"] and d1["complete"]
    assert "runtime_fingerprint" in d0 and "runtime_fingerprint" in d0["parity_gate"]

    # Exact-target mismatch across arms (same trajectory hash, different target hash) -> refused!
    d1_path = root / "distill_a1/result.json"
    orig_d1 = arch_bundle.read_json(d1_path)
    equity_refit.write_json(d1_path, {**orig_d1, "teacher_targets_sha256": "f" * 64})
    with pytest.raises(ValueError, match="exact teacher targets differed"):
        runner.distill("a0", until)
    equity_refit.write_json(d1_path, orig_d1)

    # Complete VRPO and screen; verify runtime_fingerprint recorded and mixed screen chunks refused.
    v0 = runner.vrpo("a0", until)
    v1 = runner.vrpo("a1", until)
    assert "runtime_fingerprint" in v0 and "runtime_fingerprint" in v1
    equity_refit.write_json(
        root / "distill_a2/result.json",
        dict(complete=True, arm="a2", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a2", until)["skipped"] is True
    assert runner.screen(until)["complete"]

    chunk_path = root / "screen/a1/zero_000000.json"
    orig_chunk = arch_bundle.read_json(chunk_path)
    assert "runtime_fingerprint" in orig_chunk and "runtime_fingerprint" in orig_chunk["provenance"]
    bad_rt = {**orig_chunk["runtime_fingerprint"], "torch_version": "0.0.0-other"}
    equity_refit.write_json(
        chunk_path,
        {
            **orig_chunk,
            "runtime_fingerprint": bad_rt,
            "provenance": {**orig_chunk["provenance"], "runtime_fingerprint": bad_rt},
        },
    )
    with pytest.raises(ValueError, match="provenance differs|runtime_fingerprint"):
        runner.decide()
    equity_refit.write_json(chunk_path, orig_chunk)


def test_p4_state_critic_init_and_screen_measurement_isolation(small_actor, tmp_path, monkeypatch):
    """Finding I: P4 state validation, critic_init with warmup=0, durable/isolated screen measurements,
    and corrected screen game count in docs."""
    state_dir = tmp_path / "p4_state"
    arch_bundle._build_toy_p4_state(state_dir, small_actor, small_actor, CPU)
    resolved, info = arch_bundle.resolve_p4_state(state_dir, expected_iteration=1)
    assert resolved.is_file() and info["iteration"] == 1 and len(info["sha256"]) == 64

    # Reject wrong iteration, warm=True, stopped, or missing EMA.
    with pytest.raises(ValueError, match="expected P4 training state at iteration 302"):
        arch_bundle.resolve_p4_state(state_dir, expected_iteration=302)
    store = checkpoint.Rotating(state_dir / "ckpt")
    base_state = store.load()
    for bad_field, bad_val in (("warm", True), ("stopped", "guard"), ("ema", None)):
        bad_dir = tmp_path / f"bad_{bad_field}"
        checkpoint.Rotating(bad_dir / "ckpt").save({**base_state, bad_field: bad_val})
        with pytest.raises(ValueError, match="finished warm-up, retained EMA"):
            arch_bundle.resolve_p4_state(bad_dir, expected_iteration=1)

    # Full toy flow using explicit p4_state: digest in manifest, warmup=0 -> actor_iterations == iterations.
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, p4_state=state_dir, toy=True, vrpo_hours=10.0, root=root
    )
    until = time.monotonic() + 300.0
    assert runner.distill("a0", until)["complete"]
    assert runner.distill("a2", until)["complete"]
    manifest = arch_bundle.read_json(root / "experiment_manifest.json")
    assert manifest["p4_state_sha256"] == info["sha256"]
    assert manifest["p4_state_iteration"] == 1
    assert (root / "code_revision.txt").is_file()

    v0 = runner.vrpo("a0", until)
    v2 = runner.vrpo("a2", until)
    assert v0["fit"]["actor_iterations"] == v0["fit"]["iterations"] == 3
    assert v2["fit"]["actor_iterations"] == v2["fit"]["iterations"] == 3
    equity_refit.write_json(
        root / "distill_a1/result.json",
        dict(complete=True, arm="a1", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a1", until)["skipped"] is True

    # Inject a failure in measure_actor for a2 only: screen MUST still commit result.json and write
    # measurements.json durably after each actor!
    real_measure = arch_bundle.measure_actor
    written_counts = []

    def failing_measure(actor_path, dev, **kwargs):
        if "vrpo_a2" in str(actor_path):
            raise RuntimeError("simulated measurement failure")
        res = real_measure(actor_path, dev, **kwargs)
        return res

    real_write = arch_bundle.write_json

    def spy_write(path, payload):
        real_write(path, payload)
        if Path(path).name == "measurements.json":
            written_counts.append(len(payload))

    monkeypatch.setattr(arch_bundle, "measure_actor", failing_measure)
    monkeypatch.setattr(arch_bundle, "write_json", spy_write)
    scr = runner.screen(until)
    assert scr["complete"] is True
    assert scr["measurements"]["p4"]["status"] == "ok"
    assert scr["measurements"]["a0"]["status"] == "ok"
    assert scr["measurements"]["a2"]["status"] == "failed"
    assert "simulated measurement failure" in scr["measurements"]["a2"]["error"]
    # Written durably after each actor (1, 2, 3).
    assert written_counts == [1, 2, 3]

    # Docs check: 4.2 M fixed to 1.04 M per actor / 4.18 M total.
    doc = (Path(__file__).resolve().parents[1] / "BUNDLE_ARCH_20261201.md").read_text()
    assert "4.2 M" not in doc
    assert "1.04 M" in doc and "4.18 M" in doc


def test_exact_ties_and_dec2_additions_verbatim():
    """Finding H: tie-break order (0-0 mean, match mean, A1) and verbatim rule/addition constants in docs."""
    ref = np.array([-0.10, 0.10, -0.10, 0.10, -0.05, 0.05, -0.05, 0.05])
    m_ref = np.array([0.0, 0.5, 0.5, 1.0, 0.0, 0.5, 0.5, 1.0])
    p4 = _synthetic_arm(ref, ref, m_ref)
    a0 = _synthetic_arm(ref, ref, m_ref, dz=-0.003, dw=-0.003, dm=-0.05)

    # Exact weighted tie -> higher 0-0 mean wins (A2).
    a1 = _synthetic_arm(ref, ref, m_ref, dz=0.001, dw=0.003, dm=0.05)
    a2_z = _synthetic_arm(ref, ref, m_ref, dz=0.002, dw=0.003, dm=0.04)
    assert arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1, a2=a2_z))["winner"] == "a2"

    # Exact weighted + 0-0 tie -> higher match mean wins (A2).
    a2_m = _synthetic_arm(ref, ref, m_ref, dz=0.001, dw=0.003, dm=0.08)
    assert arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1, a2=a2_m))["winner"] == "a2"

    # Complete tie across all three -> A1 wins.
    a2_eq = _synthetic_arm(ref, ref, m_ref, dz=0.001, dw=0.003, dm=0.05)
    res_tie = arch_bundle.apply_decision_rules(dict(p4=p4, a0=a0, a1=a1, a2=a2_eq))
    assert res_tie["winner"] == "a1"
    assert res_tie["preregistered_additions_20261202"] == arch_bundle.PREREGISTERED_ADDITIONS_20261202

    # All three constants appear verbatim in BUNDLE_ARCH_20261201.md.
    doc = (Path(__file__).resolve().parents[1] / "BUNDLE_ARCH_20261201.md").read_text()
    assert arch_bundle.PREREGISTERED_RULES in doc
    assert arch_bundle.PREREGISTERED_ADDITIONS in doc
    assert arch_bundle.PREREGISTERED_ADDITIONS_20261202 in doc


def test_timing_accounting_smoke_decide_cache_and_untimed_fingerprints(small_actor, tmp_path, monkeypatch):
    """Finding J: accumulate smoke & decide wall/invocations, retain cached eval time, and
    exclude chunk_fingerprints.json write time from distillation compute timer."""
    # 1. Smoke rerun accumulates wall time and invocations.
    root = tmp_path / "smoke_acc"
    monkeypatch.setattr(arch_bundle, "ARMS", arch_bundle.TOY_ARMS)
    s1 = arch_bundle.smoke(root, small_actor, CPU, time.monotonic() + 300.0, p4_best=small_actor)
    s2 = arch_bundle.smoke(root, small_actor, CPU, time.monotonic() + 300.0, p4_best=small_actor)
    assert s1["invocations"] == 1 and s2["invocations"] == 2
    assert s2["cumulative_wall_seconds"] >= s1["wall_seconds"]

    # 2. Fingerprint write time is excluded from distillation counted_gpu_seconds.
    dist_root = tmp_path / "dist_timer"
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=dist_root
    )
    real_write = arch_bundle.write_json

    def slow_fp_write(path, payload):
        if Path(path).name == "chunk_fingerprints.json":
            time.sleep(0.25)
        real_write(path, payload)

    monkeypatch.setattr(arch_bundle, "write_json", slow_fp_write)
    d0 = runner.distill("a0", time.monotonic() + 300.0)
    # Toy distill has 2 collect calls (1 train chunk + 1 heldout) -> >= 0.5s of slow write_json,
    # which MUST NOT inflate distill["counted_gpu_seconds"]!
    assert d0["distill"]["counted_gpu_seconds"] < 0.25
    monkeypatch.setattr(arch_bundle, "write_json", real_write)

    # 3. Decide rerun accumulates invocations & retains cached equal-iteration eval time.
    assert runner.distill("a1", time.monotonic() + 300.0)["complete"]
    equity_refit.write_json(
        dist_root / "distill_a2/result.json",
        dict(complete=True, arm="a2", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a0", time.monotonic() + 300.0)["complete"]
    assert runner.vrpo("a1", time.monotonic() + 300.0)["complete"]
    assert runner.vrpo("a2", time.monotonic() + 300.0)["skipped"] is True
    assert runner.screen(time.monotonic() + 300.0)["complete"]
    dec1 = runner.decide()
    dec2 = runner.decide()
    assert dec1["invocations"] == 1 and dec2["invocations"] == 2
    assert dec2["cumulative_wall_seconds"] >= dec1["wall_seconds"]


def test_missing_parity_manifest_refuses_vrpo(small_actor, tmp_path):
    """Item 13 (Finding 4): missing parity_gate/seed_manifest.json must refuse VRPO and cached distill reuse."""
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    d0 = runner.distill("a0", until)
    assert d0["complete"] and d0["parity_passed"]

    manifest_path = root / "distill_a0/parity_gate/seed_manifest.json"
    assert manifest_path.is_file()
    manifest_path.unlink()

    with pytest.raises(ValueError, match="missing .*seed_manifest.json"):
        runner.vrpo("a0", until)
    with pytest.raises(ValueError, match="missing parity_gate/seed_manifest.json"):
        runner.distill("a0", until)


# ------------------------------------ Task H: second fix round (items 1-7)
def test_decide_formal_first_malformed_log_and_chunked_deadline(small_actor, tmp_path, monkeypatch):
    """Item 1 (case 1, F): formal decide/result.json is written BEFORE any monitor-log read,
    checkpoint hash, or cache read; malformed monitor log (JSON null line) leaves a complete
    formal decision; chunked equal-iteration evaluation preserves exact RNG values and checks
    stop_flag/deadline between chunks and between arms."""
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    for arm in ("a0", "a1"):
        assert runner.distill(arm, until)["complete"]
        assert runner.vrpo(arm, until)["complete"]
    equity_refit.write_json(
        root / "distill_a2/result.json",
        dict(complete=True, arm="a2", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a2", until)["skipped"] is True
    assert runner.screen(until)["complete"]

    # 1. Verify decide/result.json is ALREADY on disk with complete=True before build_equal_iteration_report runs.
    saw_decision_on_disk = []
    real_build_eq = arch_bundle.build_equal_iteration_report

    def spy_build_eq(*args, **kwargs):
        cur = arch_bundle.read_json(root / "decide/result.json")
        saw_decision_on_disk.append(bool(cur and cur.get("complete") and cur.get("outcome")))
        return real_build_eq(*args, **kwargs)

    monkeypatch.setattr(arch_bundle, "build_equal_iteration_report", spy_build_eq)
    dec_ok = runner.decide(until=until)
    assert dec_ok["complete"] is True
    assert saw_decision_on_disk == [True]
    monkeypatch.setattr(arch_bundle, "build_equal_iteration_report", real_build_eq)

    # 2. Malformed monitor log (standalone JSON `null` line) still leaves a formal decision and valid summary!
    log_path = root / "vrpo_a0/log.jsonl"
    orig_log = log_path.read_text()
    log_path.write_text(orig_log + "null\n")
    (root / "decide/result.json").unlink()

    dec_null = runner.decide(until=until)
    assert dec_null["complete"] is True
    assert dec_null["outcome"] == dec_ok["outcome"]
    assert dec_null["equal_iteration"]["complete"] is False
    assert "malformed monitor log line" in dec_null["equal_iteration"]["error"]
    persisted = arch_bundle.read_json(root / "decide/result.json")
    assert persisted["complete"] is True and persisted["outcome"] == dec_ok["outcome"]

    s = arch_bundle.summary(root)
    assert s["decision"]["complete"] is True
    assert s["equal_iteration"]["complete"] is False
    log_path.write_text(orig_log)

    # 3. Chunked _evaluate_monitor_checkpoint matches single-call duplicate_eval exactly,
    #    and honours stop_flag between chunks!
    ckpt_a0 = root / "vrpo_a0/best_actor.pt"
    ev_single, _ = arch_bundle._evaluate_monitor_checkpoint(ckpt_a0, small_actor, CPU, eval_base=8, eval_chunk=8)
    ev_chunked, _ = arch_bundle._evaluate_monitor_checkpoint(ckpt_a0, small_actor, CPU, eval_base=8, eval_chunk=4)
    assert ev_chunked == ev_single

    # Remove iteration 3 monitor row from A0 so decide must run optional checkpoint eval on A0 at iter 3.
    rows = [json.loads(line) for line in orig_log.splitlines() if line.strip()]
    trimmed = [r for r in rows if r.get("iteration") != 3]
    log_path.write_text("\n".join(json.dumps(r) for r in trimmed) + "\n")
    # Ensure actor_000003.pt exists with iteration=3 and no prior cache.
    cache_file = root / "vrpo_a0/evaluations/equal_iter_eval_000003.json"
    if cache_file.exists():
        cache_file.unlink()

    stop_flag = arch_bundle._StopFlag()
    chunk_calls = []
    real_dup = arch_bundle.lockstep.duplicate_eval

    def dup_stop_after_first(*args, **kwargs):
        chunk_calls.append(len(chunk_calls) + 1)
        out = real_dup(*args, **kwargs)
        stop_flag.request(signal.SIGTERM)
        return out

    monkeypatch.setattr(arch_bundle.lockstep, "duplicate_eval", dup_stop_after_first)
    runner_stop = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root, stop_flag=stop_flag
    )
    dec_mid = runner_stop.decide(until=until)
    assert dec_mid["complete"] is True
    assert dec_mid["equal_iteration"]["complete"] is False
    assert chunk_calls == [1]  # stopped between chunk 1 and chunk 2!
    assert "paused during equal-iteration" in dec_mid["equal_iteration"]["arms"]["a0"]["eval_at_common"]["reason"]
    assert not cache_file.exists()


def test_vrpo_cross_arm_runtime_and_fit_only_recovery_fingerprints(small_actor, tmp_path, monkeypatch):
    """Item 2 (case 2, G): VRPO rejects a new arm under a different runtime fingerprint before starting
    training, rechecks all VRPO arms in screen and decide, and keeps training vs export fingerprints
    separate on fit-only recovery."""
    root = tmp_path / arch_bundle.ROOT
    ver = {"torch": torch.__version__}
    real_fp = arch_bundle.runtime_fingerprint

    def fake_fp(dev):
        return {**real_fp(dev), "torch_version": ver["torch"]}

    monkeypatch.setattr(arch_bundle, "runtime_fingerprint", fake_fp)
    until = time.monotonic() + 300.0

    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    for arm in ("a0", "a1"):
        assert runner.distill(arm, until)["complete"]
    equity_refit.write_json(
        root / "distill_a2/result.json",
        dict(complete=True, arm="a2", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a2", until)["skipped"] is True
    v0 = runner.vrpo("a0", until)
    assert v0["complete"]

    # 1. Switch simulated Torch version (same GPU) -> starting VRPO on A1 MUST refuse BEFORE creating inputs.json!
    ver["torch"] = "9.9.9-changed"
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        runner.vrpo("a1", until)
    assert not (root / "vrpo_a1/inputs.json").exists()

    # 2. Complete A1 on the original version, then tamper A1's VRPO records to a different Torch version
    #    (same GPU name) -> screen() AND decide() MUST both refuse!
    ver["torch"] = torch.__version__
    v1 = runner.vrpo("a1", until)
    assert v1["complete"]
    assert runner.screen(until)["complete"]

    bad_fp = {**v1["runtime_fingerprint"], "torch_version": "9.9.9-tampered"}
    saved_v1_files = {}
    for fname in ("inputs.json", "fit.json", "result.json"):
        p = root / f"vrpo_a1/{fname}"
        saved_v1_files[p] = arch_bundle.read_json(p)
        obj = {**saved_v1_files[p], "runtime_fingerprint": bad_fp}
        if "runtime_fingerprints" in obj:
            obj["runtime_fingerprints"] = [bad_fp]
        equity_refit.write_json(p, obj)

    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        runner.screen(until)
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        runner.decide()

    for p, orig in saved_v1_files.items():
        equity_refit.write_json(p, orig)

    # 3. Fit-only recovery: remove vrpo_a0/result.json, change torch version -> strict refuses;
    #    with allow_runtime_change=True succeeds, preserves training fingerprint, and records export fingerprint separately!
    (root / "vrpo_a0/result.json").unlink()
    ver["torch"] = "9.9.9-export"
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        runner.vrpo("a0", until)

    runner_allow = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root, allow_runtime_change=True
    )
    recovered = runner_allow.vrpo("a0", until)
    assert recovered["complete"] is True
    assert recovered["runtime_fingerprint"]["torch_version"] == torch.__version__
    assert recovered["export_runtime_fingerprint"]["torch_version"] == "9.9.9-export"


def test_distillation_restore_missing_ledger_compress_and_prechunk_check(small_actor, tmp_path, monkeypatch):
    """Item 3 (case 3, G): rotating checkpoint stores runtime_fingerprint and refuses restore under a
    different fingerprint even without ledger; missing ledger with buffered rows is refused; compress
    checks prior outer result fingerprint on resume; new distill arm checks completed arms BEFORE first chunk."""
    root = tmp_path / arch_bundle.ROOT
    ver = {"torch": torch.__version__}
    real_fp = arch_bundle.runtime_fingerprint

    def fake_fp(dev):
        return {**real_fp(dev), "torch_version": ver["torch"]}

    monkeypatch.setattr(arch_bundle, "runtime_fingerprint", fake_fp)
    until = time.monotonic() + 300.0
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)

    # 1. Pause distill_a0 at step 2 -> buffered rows in rotating checkpoint + runtime_fingerprint persisted inside ckpt.
    p0 = runner.distill("a0", until, max_steps=2)
    assert not p0["complete"]
    saved_ckpt = checkpoint.Rotating(root / "distill_a0/fit/ckpt").load()
    assert saved_ckpt["chunk_data"] is not None
    assert saved_ckpt["runtime_fingerprint"]["torch_version"] == torch.__version__

    # Remove chunk_fingerprints.json while buffered target rows remain:
    ledger_path = root / "distill_a0/fit/chunk_fingerprints.json"
    orig_ledger = ledger_path.read_text()
    ledger_path.unlink()

    # 1a. Missing ledger with buffered target rows MUST refuse even under the SAME fingerprint!
    with pytest.raises(ValueError, match="missing chunk_fingerprints.json ledger"):
        runner.distill("a0", until)

    # 1b. Missing ledger + DIFFERENT fingerprint MUST refuse via rotating checkpoint's saved fingerprint!
    ver["torch"] = "9.9.9-other"
    # Also remove distill_a0/result.json so the rotating checkpoint check itself is directly exercised.
    res_a0_path = root / "distill_a0/result.json"
    orig_res_a0 = res_a0_path.read_text()
    res_a0_path.unlink()
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        runner.distill("a0", until)

    # Restore ledger & result, finish distill_a0 on original version.
    ver["torch"] = torch.__version__
    ledger_path.write_text(orig_ledger)
    res_a0_path.write_text(orig_res_a0)
    assert runner.distill("a0", until)["complete"]

    # 2. New distillation arm (a1) under different version MUST refuse BEFORE collecting its first chunk!
    ver["torch"] = "9.9.9-newarm"
    collect_calls = []
    real_collect = arch_bundle._BundledDistiller._collect

    def spy_collect(self, *args, **kwargs):
        collect_calls.append(True)
        return real_collect(self, *args, **kwargs)

    monkeypatch.setattr(arch_bundle._BundledDistiller, "_collect", spy_collect)
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        runner.distill("a1", until)
    assert collect_calls == []
    monkeypatch.setattr(arch_bundle._BundledDistiller, "_collect", real_collect)

    # 3. Compression resume: pause at step 2, delete ledger + change torch version -> refused;
    #    also tamper ONLY outer compress/result.json runtime_fingerprint -> refused!
    ver["torch"] = torch.__version__
    assert runner.vrpo("a0", until)["complete"]
    pcomp = runner.compress(until, force_winner="a0", max_steps=2)
    assert not pcomp["complete"]

    comp_ledger = root / "compress/distill/chunk_fingerprints.json"
    orig_comp_ledger = comp_ledger.read_text()
    comp_ledger.unlink()
    ver["torch"] = "9.9.9-comp"
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        runner.compress(until, force_winner="a0")

    # Restore ledger and version, tamper ONLY outer compress/result.json fingerprint -> refused!
    ver["torch"] = torch.__version__
    comp_ledger.write_text(orig_comp_ledger)
    comp_res_path = root / "compress/result.json"
    orig_comp_res = arch_bundle.read_json(comp_res_path)
    tampered_outer = {
        **orig_comp_res,
        "runtime_fingerprint": {**orig_comp_res["runtime_fingerprint"], "torch_version": "8.8.8-outer"},
        "runtime_fingerprints": [{**orig_comp_res["runtime_fingerprint"], "torch_version": "8.8.8-outer"}],
    }
    equity_refit.write_json(comp_res_path, tampered_outer)
    with pytest.raises(ValueError, match="compress/result.json.*ALLOW_RUNTIME_CHANGE"):
        runner.compress(until, force_winner="a0")


def test_allow_runtime_change_override_and_strict_hardware_flags(small_actor, tmp_path, monkeypatch, capsys):
    """Item 4: ALLOW_RUNTIME_CHANGE / --allow-runtime-change allows torch/CUDA/cuDNN version changes
    across arms, sessions, and resumes, never allows different GPU model or TF32/precision/deterministic
    flags, lists every distinct fingerprint with parts in decide and summary, and prints a warning line."""
    root = tmp_path / arch_bundle.ROOT
    sim = {"torch": "2.5.0", "cuda": "12.4", "cudnn": 90100, "gpu": "NVIDIA A100-SXM4-40GB", "tf32": True}
    real_fp = arch_bundle.runtime_fingerprint

    def fake_fp(dev):
        return {
            **real_fp(dev),
            "torch_version": sim["torch"],
            "cuda_version": sim["cuda"],
            "cudnn_version": sim["cudnn"],
            "gpu_name": sim["gpu"],
            "cuda_matmul_allow_tf32": sim["tf32"],
        }

    monkeypatch.setattr(arch_bundle, "runtime_fingerprint", fake_fp)
    monkeypatch.setattr(arch_bundle, "_gpu_name", lambda dev: sim["gpu"])
    until = time.monotonic() + 300.0

    # Strict refusal for version change names ALLOW_RUNTIME_CHANGE.
    arch_bundle.configure_runtime(CPU, tf32=True)
    fp_a = fake_fp(CPU)
    sim["torch"] = "2.6.0"
    fp_b = fake_fp(CPU)
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        arch_bundle.check_runtime_fingerprint_compatible(fp_a, fp_b, allow_runtime_change=False)
    # Allowed when allow_runtime_change=True.
    arch_bundle.check_runtime_fingerprint_compatible(fp_a, fp_b, allow_runtime_change=True)

    # Hardware/arithmetic flag changes are NEVER allowed even with allow_runtime_change=True!
    fp_other_gpu = {**fp_a, "gpu_name": "NVIDIA H100"}
    with pytest.raises(ValueError, match="hardware/arithmetic flags"):
        arch_bundle.check_runtime_fingerprint_compatible(fp_a, fp_other_gpu, allow_runtime_change=True)
    for flag, val in (
        ("cuda_matmul_allow_tf32", False),
        ("float32_matmul_precision", "highest"),
        ("cudnn_deterministic", False),
        ("deterministic_algorithms", True),
    ):
        with pytest.raises(ValueError, match="hardware/arithmetic flags"):
            arch_bundle.check_runtime_fingerprint_compatible(fp_a, {**fp_a, flag: val}, allow_runtime_change=True)

    # End-to-end run across simulated Colab image update (torch 2.5.0 -> 2.6.0) with allow_runtime_change=True.
    sim["torch"] = "2.5.0"
    r1 = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root, allow_runtime_change=True
    )
    assert r1.distill("a0", until, max_steps=2)["complete"] is False

    # Simulated image update between pause and resume of distill_a0, and across arms/VRPO/screen!
    sim["torch"] = "2.6.0"
    sim["cudnn"] = 90500
    r2 = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root, allow_runtime_change=True
    )
    assert r2.distill("a0", until)["complete"] is True
    assert r2.distill("a1", until)["complete"] is True
    equity_refit.write_json(
        root / "distill_a2/result.json",
        dict(complete=True, arm="a2", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert r2.vrpo("a2", until)["skipped"] is True

    sim["torch"] = "2.5.0"
    sim["cudnn"] = 90100
    assert r1.vrpo("a0", until)["complete"] is True

    sim["torch"] = "2.6.0"
    sim["cudnn"] = 90500
    assert r2.vrpo("a1", until)["complete"] is True
    assert r2.screen(until)["complete"] is True
    dec = r2.decide(until=until)
    assert dec["complete"] is True
    assert dec["runtime_changed"] is True
    assert len(dec["runtime_fingerprints"]) == 2
    assert dec["runtime_warning"] and "WARNING:" in dec["runtime_warning"]
    parts_by_ver = {e["fingerprint"]["torch_version"]: set(e["parts"]) for e in dec["runtime_fingerprints"]}
    assert "vrpo_a0" in parts_by_ver["2.5.0"]
    assert "distill_a0" in parts_by_ver["2.5.0"] and "distill_a0" in parts_by_ver["2.6.0"]
    assert {"distill_a1", "vrpo_a1", "screen", "decide"} <= parts_by_ver["2.6.0"]

    # CLI summary outputs the distinct fingerprints and prints the warning line.
    arch_bundle.main(["summary", "--drive", str(tmp_path)])
    captured = capsys.readouterr().out
    assert "WARNING: 2 distinct runtime fingerprints" in captured
    s = arch_bundle.read_json(root / "SUMMARY.json")
    assert s["runtime_changed"] is True
    assert len(s["runtime_fingerprints"]) == 2


def test_notebook_shallow_checkout_and_build_process_group(tmp_path):
    """Items 5 & 6: shallow checkout unshallows on direct SHA fetch failure and verifies HEAD;
    build subprocess helper signals the entire process group and waits for descendants before returning."""
    nb_path = Path(__file__).resolve().parents[1] / "colab/tuppi_bundle_arch_20261201.ipynb"
    nb = json.loads(nb_path.read_text())

    def _cell_source(title_prefix: str) -> str:
        for cell in nb["cells"]:
            src = "".join(cell["source"])
            if cell["cell_type"] == "code" and src.startswith(title_prefix):
                return src
        raise AssertionError(f"cell {title_prefix!r} not found")

    # Verify notebook settings & build cell wiring.
    settings_src = _cell_source("#@title Settings")
    assert "ALLOW_RUNTIME_CHANGE = False" in settings_src
    build_src = _cell_source("#@title Build and check")
    assert "signal_group=True" in build_src
    smoke_src = _cell_source("#@title Smoke")
    assert "--allow-runtime-change" in smoke_src

    # 1. Item 5: local remote with 2 commits, existing shallow checkout at c2, pin to c1,
    #    direct SHA fetch forced to fail -> fallback unshallows and checks out exact c1!
    remote_repo = tmp_path / "remote_shallow"
    remote_repo.mkdir()
    subprocess.run(["git", "init", "-b", "bundle/colab-arch-20261201", str(remote_repo)], check=True)
    subprocess.run(["git", "-C", str(remote_repo), "config", "user.email", "t@example.com"], check=True)
    subprocess.run(["git", "-C", str(remote_repo), "config", "user.name", "Test"], check=True)
    (remote_repo / "a.txt").write_text("v1\n")
    subprocess.run(["git", "-C", str(remote_repo), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(remote_repo), "commit", "-m", "commit one"], check=True)
    c1 = subprocess.check_output(["git", "-C", str(remote_repo), "rev-parse", "HEAD"], text=True).strip()
    (remote_repo / "a.txt").write_text("v2\n")
    subprocess.run(["git", "-C", str(remote_repo), "add", "a.txt"], check=True)
    subprocess.run(["git", "-C", str(remote_repo), "commit", "-m", "commit two"], check=True)
    c2 = subprocess.check_output(["git", "-C", str(remote_repo), "rev-parse", "HEAD"], text=True).strip()

    checkout_dir = tmp_path / "shallow_checkout"
    subprocess.run(
        ["git", "clone", "--depth", "1", "--no-local", "--branch", "bundle/colab-arch-20261201",
         str(remote_repo), str(checkout_dir)],
        check=True,
    )
    assert subprocess.check_output(
        ["git", "-C", str(checkout_dir), "rev-parse", "--is-shallow-repository"], text=True
    ).strip() == "true"
    assert subprocess.run(
        ["git", "-C", str(checkout_dir), "cat-file", "-e", f"{c1}^{{commit}}"], capture_output=True
    ).returncode != 0

    run_root = tmp_path / "drive_pin"
    run_root.mkdir()
    (run_root / "code_revision.txt").write_text(c1 + "\n")

    code_src = _cell_source("#@title Code")
    # Force direct SHA fetch (`fetch --depth 1 <url> <c1>`) to fail so fallback unshallow path runs!
    real_run = subprocess.run

    class _FailDirectShaSubprocess:
        def run(self, cmd, *args, **kwargs):
            if "fetch" in cmd and "--depth" in cmd and c1 in cmd:
                return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="simulated direct SHA fetch denied")
            return real_run(cmd, *args, **kwargs)

    patched = (
        code_src
        .replace('SRC = Path("/content/TuppiOnline-arch-20261201")', f'SRC = Path({str(checkout_dir)!r})')
        .replace('url = f"https://x-access-token:{token}@github.com/{REPO}.git" if token else f"https://github.com/{REPO}.git"',
                 f'url = {str(remote_repo)!r}')
        .replace("os.chdir(SRC)", "pass")
    )
    code_ns = {
        "os": os,
        "subprocess": _FailDirectShaSubprocess(),
        "Path": Path,
        "REPO": "PyryOuri/TuppiOnline",
        "BRANCH": "bundle/colab-arch-20261201",
        "OUT": run_root,
    }
    exec(compile(patched, "code_cell", "exec"), code_ns)
    assert subprocess.check_output(["git", "-C", str(checkout_dir), "rev-parse", "HEAD"], text=True).strip() == c1

    # Already-present commit path: switch checkout to c2, run again without any fetch needed -> checks out c1.
    subprocess.run(["git", "-C", str(checkout_dir), "checkout", "--detach", "--force", c2], check=True)

    class _NoFetchSubprocess:
        def run(self, cmd, *args, **kwargs):
            if "fetch" in cmd:
                raise AssertionError(f"unexpected fetch when commit is already present: {cmd}")
            return real_run(cmd, *args, **kwargs)

    code_ns["subprocess"] = _NoFetchSubprocess()
    exec(compile(patched, "code_cell_local", "exec"), code_ns)
    assert subprocess.check_output(["git", "-C", str(checkout_dir), "rev-parse", "HEAD"], text=True).strip() == c1

    # 2. Item 6: build subprocess helper with signal_group=True signals whole process group and waits
    #    for descendants to exit BEFORE returning (so compiler stand-in never writes completion marker!).
    machine_src = _cell_source("#@title Machine")
    machine_prefix = machine_src.split("\ntry:\n    if run_cmd", 1)[0]
    ns: dict = {}
    exec(compile(machine_prefix, "machine_cell", "exec"), ns)
    run_cmd = ns["run_cmd"]

    pid_file = tmp_path / "compiler_pid.txt"
    done_marker = tmp_path / "compiler_done.txt"
    compiler_py = tmp_path / "compiler_standin.py"
    compiler_py.write_text(
        "import os, signal, time\n"
        "from pathlib import Path\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "time.sleep(1.5)\n"
        f"Path({str(done_marker)!r}).write_text('should_not_exist')\n"
    )
    build_sh = tmp_path / "build_standin.sh"
    build_sh.write_text(
        f"#!/bin/sh\n{sys.executable} {compiler_py} &\nwait\n"
    )

    main_pid = os.getpid()

    def _interrupt_after_ready():
        deadline = time.monotonic() + 5.0
        while not pid_file.is_file() and time.monotonic() < deadline:
            time.sleep(0.02)
        time.sleep(0.1)
        os.kill(main_pid, signal.SIGINT)

    t = threading.Thread(target=_interrupt_after_ready, daemon=True)
    t.start()
    with pytest.raises(KeyboardInterrupt):
        run_cmd(["sh", str(build_sh)], check=False, shutdown_timeout=5, signal_group=True)
    t.join(timeout=5)

    assert pid_file.is_file()
    child_pid = int(pid_file.read_text().strip())
    # Descendant MUST already be dead when run_cmd returns!
    with pytest.raises(ProcessLookupError):
        os.kill(child_pid, 0)
    time.sleep(0.3)
    assert not done_marker.exists()


def test_task_h_smaller_items(small_actor, tmp_path, monkeypatch):
    """Item 7:
    - configure_runtime sets torch.use_deterministic_algorithms(False) explicitly;
    - resolve_p4_state requires warm/stopped keys present and opt_c non-null; ArchBundle resolves once;
    - equal-iteration report refuses mismatched embedded iteration in evaluations/actor_N.pt;
    - screen diagnostics pause cleanly on deadline/stop_flag between actors and resume from committed measurements;
    - failed smoke attempts preserve previous totals and add the failed attempt's wall time."""
    # 7a. configure_runtime normalizes ambient deterministic_algorithms=True -> False.
    prev_det = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        assert torch.are_deterministic_algorithms_enabled() is True
        fp = arch_bundle.configure_runtime(CPU, tf32=True)
        assert torch.are_deterministic_algorithms_enabled() is False
        assert fp["deterministic_algorithms"] is False
    finally:
        torch.use_deterministic_algorithms(prev_det)

    # 7b. P4 state validator requires warm & stopped keys present (and false) and opt_c non-null,
    #     and ArchBundle resolves/hashes P4 state only ONCE per invocation.
    state_dir = tmp_path / "p4_state_7b"
    arch_bundle._build_toy_p4_state(state_dir, small_actor, small_actor, CPU)
    base_state = checkpoint.Rotating(state_dir / "ckpt").load()

    for missing_key in ("warm", "stopped"):
        bad = {k: v for k, v in base_state.items() if k != missing_key}
        bad_dir = tmp_path / f"missing_{missing_key}"
        checkpoint.Rotating(bad_dir / "ckpt").save(bad)
        with pytest.raises(ValueError, match="missing required 'warm' or 'stopped'"):
            arch_bundle.resolve_p4_state(bad_dir, expected_iteration=1)

    for null_key in ("warm", "stopped"):
        bad_dir = tmp_path / f"null_{null_key}"
        checkpoint.Rotating(bad_dir / "ckpt").save({**base_state, null_key: None})
        with pytest.raises(ValueError, match="finished warm-up, retained EMA"):
            arch_bundle.resolve_p4_state(bad_dir, expected_iteration=1)

    null_opt_dir = tmp_path / "null_opt_c"
    checkpoint.Rotating(null_opt_dir / "ckpt").save({**base_state, "opt_c": None})
    with pytest.raises(ValueError, match="missing critic weights/config/optimizer"):
        arch_bundle.resolve_p4_state(null_opt_dir, expected_iteration=1)

    resolve_calls = []
    real_resolve = arch_bundle.resolve_p4_state

    def spy_resolve(*args, **kwargs):
        resolve_calls.append(1)
        return real_resolve(*args, **kwargs)

    monkeypatch.setattr(arch_bundle, "resolve_p4_state", spy_resolve)
    root = tmp_path / "run_7"
    runner = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, p4_state=state_dir, toy=True, vrpo_hours=10.0, root=root
    )
    until = time.monotonic() + 300.0
    assert runner.distill("a0", until)["complete"]
    assert runner.vrpo("a0", until)["complete"]
    assert len(resolve_calls) == 1
    monkeypatch.setattr(arch_bundle, "resolve_p4_state", real_resolve)

    # 7c. Equal-iteration report refuses mismatched embedded iteration in evaluations/actor_N.pt.
    eq_root = tmp_path / "eq_mismatch"
    for arm, final_it, monitored in (("a0", 100, {60: 0.01, 70: 0.02}), ("a1", 65, {60: 0.015, 65: 0.025})):
        arm_dir = eq_root / f"vrpo_{arm}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(dict(iteration=it, eval={small_actor.stem: [m, 0.01]})) for it, m in sorted(monitored.items())]
        (arm_dir / "log.jsonl").write_text("\n".join(lines) + "\n")
        equity_refit.write_json(
            arm_dir / "fit.json",
            dict(arm=arm, iterations=final_it, actor_iterations=final_it, counted_gpu_seconds=10.0,
                 best=dict(iteration=max(monitored), mean=monitored[max(monitored)])),
        )
        equity_refit.write_json(
            arm_dir / "result.json",
            dict(complete=True, arm=arm, skipped=False, status="complete", counted_gpu_seconds=10.0),
        )
    blob = torch.load(small_actor, map_location="cpu", weights_only=False)
    blob["iteration"] = 99  # mismatched against filename actor_000065.pt!
    checkpoint.atomic_save(blob, eq_root / "vrpo_a0/evaluations/actor_000065.pt")
    rep = arch_bundle.build_equal_iteration_report(eq_root, parent=small_actor, dev=CPU, eval_base=4)
    assert rep["common_iteration"] == 65
    assert rep["arms"]["a0"]["status"] == "missing"
    assert "99" in rep["arms"]["a0"]["eval_at_common"]["reason"]
    assert "65" in rep["arms"]["a0"]["eval_at_common"]["reason"]

    # 7d. Screen diagnostics pause cleanly between actors and resume from committed measurements.
    for arm in ("a1", "a2"):
        equity_refit.write_json(
            root / f"distill_{arm}/result.json",
            dict(complete=True, arm=arm, parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
        )
        assert runner.vrpo(arm, until)["skipped"] is True

    stop_flag = arch_bundle._StopFlag()
    measured_names = []
    real_measure = arch_bundle.measure_actor

    def measure_stop_after_first(actor_path, dev, **kwargs):
        measured_names.append(actor_path.name)
        res = real_measure(actor_path, dev, **kwargs)
        stop_flag.request(signal.SIGTERM)
        return res

    monkeypatch.setattr(arch_bundle, "measure_actor", measure_stop_after_first)
    r_pause = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, p4_state=state_dir, toy=True, vrpo_hours=10.0, root=root,
        stop_flag=stop_flag,
    )
    scr_paused = r_pause.screen(until)
    assert scr_paused["complete"] is False
    assert measured_names == [small_actor.name]  # p4 measured & committed, then paused before a0!
    committed_meas = arch_bundle.read_json(root / "screen/measurements.json")
    assert set(committed_meas.keys()) == {"p4"}

    # Resume without stop_flag: p4 is reused from measurements.json and only a0 is measured!
    measured_names.clear()
    monkeypatch.setattr(arch_bundle, "measure_actor", lambda p, dev, **kw: (measured_names.append(p.name) or real_measure(p, dev, **kw)))
    r_resume = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, p4_state=state_dir, toy=True, vrpo_hours=10.0, root=root
    )
    scr_done = r_resume.screen(until)
    assert scr_done["complete"] is True
    assert measured_names == ["best_actor.pt"]  # only a0 measured on resume!
    monkeypatch.setattr(arch_bundle, "measure_actor", real_measure)

    # 7e. Failed smoke attempts preserve previous totals and add the failed attempt's wall time.
    smoke_root = tmp_path / "smoke_fail_acc"
    monkeypatch.setattr(arch_bundle, "ARMS", arch_bundle.TOY_ARMS)
    s1 = arch_bundle.smoke(smoke_root, small_actor, CPU, until, p4_best=small_actor)
    assert s1["complete"] is True and s1["invocations"] == 1
    prev_wall = s1["cumulative_wall_seconds"]

    def failing_verify(*args, **kwargs):
        time.sleep(0.06)
        raise RuntimeError("simulated smoke failure")

    monkeypatch.setattr(arch_bundle, "verify_a0_reproduces_qnet", failing_verify)
    with pytest.raises(RuntimeError, match="simulated smoke failure"):
        arch_bundle.smoke(smoke_root, small_actor, CPU, until, p4_best=small_actor)
    failed_rec = arch_bundle.read_json(smoke_root / "smoke/result.json")
    assert failed_rec["complete"] is False
    assert failed_rec["status"] == "failed"
    assert failed_rec["invocations"] == 2
    assert failed_rec["wall_seconds"] >= 0.05
    assert failed_rec["cumulative_wall_seconds"] > prev_wall


def test_decide_writes_formal_decision_before_supplemental_scan_io_error(small_actor, tmp_path, monkeypatch):
    """Task J item 1: decide() writes decide/result.json BEFORE scanning supplemental caches
    (`equal_iter_eval_*.json`), and an injected I/O error in that enumeration still leaves
    the formal decision committed and complete."""
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    for arm in ("a0", "a1"):
        assert runner.distill(arm, until)["complete"]
        assert runner.vrpo(arm, until)["complete"]
    equity_refit.write_json(
        root / "distill_a2/result.json",
        dict(complete=True, arm="a2", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a2", until)["skipped"] is True
    assert runner.screen(until)["complete"]

    dec_baseline = runner.decide(until=until)
    assert dec_baseline["complete"] is True
    (root / "decide/result.json").unlink()

    seen_formal_before_scan = []
    real_glob = Path.glob

    def failing_supplemental_glob(self, pattern, *args, **kwargs):
        if pattern == "equal_iter_eval_*.json":
            cur = arch_bundle.read_json(root / "decide/result.json")
            seen_formal_before_scan.append(bool(cur and cur.get("complete") and cur.get("outcome")))
            raise OSError("injected I/O error enumerating equal_iter_eval cache")
        return real_glob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", failing_supplemental_glob)
    dec_err = runner.decide(until=until)
    monkeypatch.setattr(Path, "glob", real_glob)

    assert seen_formal_before_scan and all(seen_formal_before_scan)
    assert dec_err["complete"] is True
    assert dec_err["outcome"] == dec_baseline["outcome"]
    # The error is recorded either in the supplemental report or in the audit-only runtime inventory.
    eq = dec_err["equal_iteration"]
    assert ("injected I/O error" in (dec_err.get("runtime_warning") or "")) or (
        eq["status"] == "error" and "injected I/O error" in eq["error"]
    )
    persisted = arch_bundle.read_json(root / "decide/result.json")
    assert persisted["complete"] is True
    assert persisted["outcome"] == dec_baseline["outcome"]


def test_screen_decide_and_compress_enforce_runtime_vs_training(small_actor, tmp_path, monkeypatch):
    """Task J item 2: screen compares its runtime against recorded VRPO training fingerprints
    before accepting/writing any chunk; decide re-checks screen baseline vs VRPO; compress
    applies the same check to compression screen vs compression distillation."""
    root = tmp_path / arch_bundle.ROOT
    sim = {"torch": "2.5.0", "gpu": "NVIDIA A100-SXM4-40GB", "tf32": True}
    real_fp = arch_bundle.runtime_fingerprint

    def fake_fp(dev):
        return {
            **real_fp(dev),
            "torch_version": sim["torch"],
            "gpu_name": sim["gpu"],
            "cuda_matmul_allow_tf32": sim["tf32"],
        }

    monkeypatch.setattr(arch_bundle, "runtime_fingerprint", fake_fp)
    monkeypatch.setattr(arch_bundle, "_gpu_name", lambda dev: sim["gpu"])
    until = time.monotonic() + 300.0

    r_strict = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root, allow_runtime_change=False
    )
    r_override = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root, allow_runtime_change=True
    )

    assert r_strict.distill("a0", until)["complete"]
    assert r_strict.vrpo("a0", until)["complete"]
    for arm in ("a1", "a2"):
        equity_refit.write_json(
            root / f"distill_{arm}/result.json",
            dict(complete=True, arm=arm, parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
        )
        assert r_strict.vrpo(arm, until)["skipped"] is True

    # 1. Simulated torch change in strict mode -> screen refuses BEFORE writing manifest or any chunk.
    sim["torch"] = "2.6.0"
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        r_strict.screen(until)
    assert not (root / "screen/seed_manifest.json").exists()

    # 2. GPU-model change with override ON -> screen refuses BEFORE writing manifest or any chunk.
    sim["torch"] = "2.5.0"
    sim["gpu"] = "NVIDIA H100"
    with pytest.raises(ValueError, match="hardware/arithmetic flags"):
        r_override.screen(until)
    assert not (root / "screen/seed_manifest.json").exists()

    # 3. TF32 change with override ON -> screen refuses BEFORE writing manifest or any chunk.
    sim["gpu"] = "NVIDIA A100-SXM4-40GB"
    sim["tf32"] = False
    with pytest.raises(ValueError, match="hardware/arithmetic flags"):
        r_override.screen(until)
    assert not (root / "screen/seed_manifest.json").exists()

    # 4. Version-only change with override ON -> screen succeeds, then strict decide() refuses screen baseline vs VRPO,
    #    override decide() accepts it, and tampered TF32/GPU on screen manifest is refused even with override!
    sim["tf32"] = True
    sim["torch"] = "2.6.0"
    assert r_override.screen(until)["complete"] is True
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        r_strict.decide(until=until)
    dec_ok = r_override.decide(until=until)
    assert dec_ok["complete"] is True

    manifest_path = root / "screen/seed_manifest.json"
    orig_manifest = arch_bundle.read_json(manifest_path)
    equity_refit.write_json(
        manifest_path,
        {**orig_manifest, "runtime_fingerprint": {**orig_manifest["runtime_fingerprint"], "cuda_matmul_allow_tf32": False}},
    )
    with pytest.raises(ValueError, match="hardware/arithmetic flags"):
        r_override.decide(until=until)
    equity_refit.write_json(manifest_path, orig_manifest)

    # 5. Compression screen vs compression distillation: finish compression distill on 2.5.0 (screen deadline expired),
    #    then verify compression screen refuses torch change in strict mode and GPU/TF32 change under override!
    sim["torch"] = "2.5.0"
    sim["gpu"] = "NVIDIA A100-SXM4-40GB"
    sim["tf32"] = True
    paused_comp = r_strict.compress(until, force_winner="a0", screen_until=time.monotonic() - 1.0)
    assert paused_comp["complete"] is False
    assert paused_comp["distill"]["complete"] is True
    # Remove compress/seed_manifest.json and outer compress/result.json so compression screen check vs distill is tested directly.
    (root / "compress/seed_manifest.json").unlink(missing_ok=True)
    (root / "compress/result.json").unlink(missing_ok=True)

    # 5a. Torch version change in strict mode -> refused before writing compress/seed_manifest.json.
    sim["torch"] = "2.6.0"
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        r_strict.compress(until, force_winner="a0")
    assert not (root / "compress/seed_manifest.json").exists()

    # 5b. GPU change with override ON -> refused before writing compress/seed_manifest.json.
    sim["torch"] = "2.5.0"
    sim["gpu"] = "NVIDIA H100"
    with pytest.raises(ValueError, match="hardware/arithmetic flags"):
        r_override.compress(until, force_winner="a0")
    assert not (root / "compress/seed_manifest.json").exists()

    # 5c. TF32 change with override ON -> refused before writing compress/seed_manifest.json.
    sim["gpu"] = "NVIDIA A100-SXM4-40GB"
    sim["tf32"] = False
    with pytest.raises(ValueError, match="hardware/arithmetic flags"):
        r_override.compress(until, force_winner="a0")
    assert not (root / "compress/seed_manifest.json").exists()

    # 5d. In-call runtime switch between completed compress distill (2.5.0) and compress screen (TF32=False) with override ON -> refused!
    sim["tf32"] = True
    real_dataset_summary = arch_bundle._BundledDistiller.dataset_summary

    def switch_tf32_after_distill(self, *args, **kwargs):
        out = real_dataset_summary(self, *args, **kwargs)
        sim["tf32"] = False
        return out

    monkeypatch.setattr(arch_bundle._BundledDistiller, "dataset_summary", switch_tf32_after_distill)
    with pytest.raises(ValueError, match="compress screen vs compress distill.*hardware/arithmetic flags"):
        r_override.compress(until, force_winner="a0")
    assert not (root / "compress/seed_manifest.json").exists()


def test_vrpo_checkpoint_runtime_history_survives_hard_kill_after_periodic_save(small_actor, tmp_path, monkeypatch):
    """Task J item 3 (re-review scenario): pause VRPO on runtime A, save iteration 2 on runtime B
    under ALLOW_RUNTIME_CHANGE, interrupt immediately after the periodic save (outer result still on A),
    then strict resume on A MUST refuse; override resume on A MUST accept and list both A and B in
    result.json, decide/result.json, and SUMMARY.json."""
    root = tmp_path / arch_bundle.ROOT
    sim = {"torch": "2.5.0"}
    real_fp = arch_bundle.runtime_fingerprint

    def fake_fp(dev):
        return {**real_fp(dev), "torch_version": sim["torch"]}

    monkeypatch.setattr(arch_bundle, "runtime_fingerprint", fake_fp)
    until = time.monotonic() + 300.0

    r_strict = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root, allow_runtime_change=False
    )
    assert r_strict.distill("a0", until)["complete"]
    for arm in ("a1", "a2"):
        equity_refit.write_json(
            root / f"distill_{arm}/result.json",
            dict(complete=True, arm=arm, parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
        )
        assert r_strict.vrpo(arm, until)["skipped"] is True

    # 1. Pause A0 at iteration 1 on runtime A.
    p1 = r_strict.vrpo("a0", until, max_iters=1)
    assert p1["complete"] is False and p1["iterations"] == 1
    ckpt_after_1 = checkpoint.Rotating(root / "vrpo_a0/ckpt").load()
    assert ckpt_after_1["iteration"] == 1
    assert [fp["torch_version"] for fp in ckpt_after_1["runtime_fingerprints"]] == ["2.5.0"]

    # 2. Switch to runtime B under override, force periodic save at iteration 2, and hard-kill right after save!
    sim["torch"] = "2.6.0"
    r_override_periodic = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, save_minutes=0.0,
        root=root, allow_runtime_change=True,
    )
    real_save = arch_bundle.vrpo_gpu.Learner.save

    def save_then_kill(self):
        path = real_save(self)
        raise RuntimeError("simulated hard kill right after periodic save")

    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "save", save_then_kill)
    with pytest.raises(RuntimeError, match="simulated hard kill"):
        r_override_periodic.vrpo("a0", until)
    monkeypatch.setattr(arch_bundle.vrpo_gpu.Learner, "save", real_save)

    # Verify the exact re-review state: checkpoint is at iter 2 with [A, B], outer result still says iter 1 with [A]!
    ckpt_after_2 = checkpoint.Rotating(root / "vrpo_a0/ckpt").load()
    assert ckpt_after_2["iteration"] == 2
    assert [fp["torch_version"] for fp in ckpt_after_2["runtime_fingerprints"]] == ["2.5.0", "2.6.0"]
    outer_res = arch_bundle.read_json(root / "vrpo_a0/result.json")
    assert outer_res["iterations"] == 1
    assert [fp["torch_version"] for fp in outer_res["runtime_fingerprints"]] == ["2.5.0"]

    # 3. Switch back to runtime A and resume STRICTLY -> MUST be refused!
    sim["torch"] = "2.5.0"
    with pytest.raises(ValueError, match="ALLOW_RUNTIME_CHANGE"):
        r_strict.vrpo("a0", until)

    # 4. Resume on runtime A WITH override -> accepted, completes, and lists BOTH A and B everywhere!
    r_override = arch_bundle.ArchBundle(
        tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root, allow_runtime_change=True
    )
    v0_done = r_override.vrpo("a0", until)
    assert v0_done["complete"] is True
    assert {fp["torch_version"] for fp in v0_done["runtime_fingerprints"]} == {"2.5.0", "2.6.0"}
    assert {fp["torch_version"] for fp in v0_done["fit"]["runtime_fingerprints"]} == {"2.5.0", "2.6.0"}

    assert r_override.screen(until)["complete"] is True
    dec = r_override.decide(until=until)
    assert dec["complete"] is True
    assert dec["runtime_changed"] is True
    dec_by_ver = {e["fingerprint"]["torch_version"]: set(e["parts"]) for e in dec["runtime_fingerprints"]}
    assert "vrpo_a0" in dec_by_ver["2.5.0"] and "vrpo_a0" in dec_by_ver["2.6.0"]

    summ = arch_bundle.summary(root)
    assert summ["runtime_changed"] is True
    summ_by_ver = {e["fingerprint"]["torch_version"]: set(e["parts"]) for e in summ["runtime_fingerprints"]}
    assert "vrpo_a0" in summ_by_ver["2.5.0"] and "vrpo_a0" in summ_by_ver["2.6.0"]


def test_p4_state_resolver_slot_fallback_on_unreadable_sibling(small_actor, tmp_path, monkeypatch):
    """Task J item 4: resolve_p4_state skips an unreadable sibling slot (including ValueError
    during deserialization), selects the newest readable slot, validates it, and checks its digest."""
    state_dir = tmp_path / "p4_fallback"
    arch_bundle._build_toy_p4_state(state_dir, small_actor, small_actor, CPU)
    ckpt_dir = state_dir / "ckpt"
    valid_slot = ckpt_dir / "state_a.pt"
    corrupt_slot = ckpt_dir / "state_b.pt"
    assert valid_slot.is_file()

    # 1. Sibling slot raises ValueError during torch.load -> resolver skips sibling and picks valid_slot!
    corrupt_slot.write_bytes(b"not a valid checkpoint payload")
    real_load = torch.load

    def load_value_error_on_b(path, *args, **kwargs):
        if Path(path) == corrupt_slot:
            raise ValueError("simulated deserialization ValueError on sibling slot")
        return real_load(path, *args, **kwargs)

    monkeypatch.setattr(arch_bundle.torch, "load", load_value_error_on_b)
    resolved_path, info = arch_bundle.resolve_p4_state(state_dir, expected_iteration=1)
    monkeypatch.setattr(arch_bundle.torch, "load", real_load)

    assert resolved_path == valid_slot
    assert info["sha256"] == arch_bundle.sha256(valid_slot)
    assert info["iteration"] == 1

    # 2. Also works when state_a.pt is corrupt and state_b.pt is the valid slot!
    valid_bytes = valid_slot.read_bytes()
    corrupt_slot.write_bytes(valid_bytes)
    valid_slot.write_bytes(b"truncated")
    resolved_path_2, info_2 = arch_bundle.resolve_p4_state(state_dir, expected_iteration=1)
    assert resolved_path_2 == corrupt_slot
    assert info_2["sha256"] == arch_bundle.sha256(corrupt_slot)


def test_vrpo_gpu_refusal_names_allow_other_gpu_and_runbook_mentions_override(small_actor, tmp_path, monkeypatch):
    """Task J item 5 (minor): VRPO GPU-name refusal message names ALLOW_OTHER_GPU, and
    training/BUNDLE_ARCH_20261201.md decision step mentions the ALLOW_RUNTIME_CHANGE version-only exception."""
    root = tmp_path / arch_bundle.ROOT
    gpu = {"name": "NVIDIA A100-SXM4-40GB"}
    monkeypatch.setattr(arch_bundle, "_gpu_name", lambda dev: gpu["name"])

    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    assert runner.distill("a0", until)["complete"]
    assert runner.distill("a1", until)["complete"]
    assert runner.vrpo("a0", until)["complete"]

    gpu["name"] = "NVIDIA H100"
    with pytest.raises(ValueError, match="ALLOW_OTHER_GPU"):
        runner.vrpo("a1", until)

    runbook = (Path(__file__).resolve().parents[1] / "BUNDLE_ARCH_20261201.md").read_text()
    decide_line = [line for line in runbook.splitlines() if line.startswith("5. **Pre-registered decision")][0]
    assert "ALLOW_RUNTIME_CHANGE" in decide_line
    assert "version" in decide_line


def test_decide_formal_write_survives_gating_inventory_io_errors(small_actor, tmp_path, monkeypatch):
    """Coordinator fix after the narrow review: an I/O error while listing parity chunks or a skipped
    arm's screen directory (audit-only inventory) must not prevent the formal decision, and an
    inventory failure must not discard a completed equal-iteration report."""
    root = tmp_path / arch_bundle.ROOT
    runner = arch_bundle.ArchBundle(tmp_path, small_actor, small_actor, "", CPU, toy=True, vrpo_hours=10.0, root=root)
    until = time.monotonic() + 300.0
    for arm in ("a0", "a1"):
        assert runner.distill(arm, until)["complete"]
        assert runner.vrpo(arm, until)["complete"]
    equity_refit.write_json(
        root / "distill_a2/result.json",
        dict(complete=True, arm="a2", parity_passed=False, status="distillation failure", counted_gpu_seconds=0.1),
    )
    assert runner.vrpo("a2", until)["skipped"] is True
    assert runner.screen(until)["complete"]
    baseline = runner.decide(until=until)
    assert baseline["complete"] is True

    real_glob = Path.glob
    for pattern_to_fail in ("zero_*.json", "*.json"):
        (root / "decide/result.json").unlink()

        def failing_glob(self, pattern, *args, _bad=pattern_to_fail, **kwargs):
            if pattern == _bad and ("parity_gate" in str(self) or str(self).endswith("/a2")):
                raise OSError(f"injected I/O error listing {self}")
            return real_glob(self, pattern, *args, **kwargs)

        monkeypatch.setattr(Path, "glob", failing_glob)
        try:
            dec = runner.decide(until=until)
        finally:
            monkeypatch.setattr(Path, "glob", real_glob)
        persisted = arch_bundle.read_json(root / "decide/result.json")
        assert persisted is not None and persisted["complete"] is True
        assert persisted["outcome"] == baseline["outcome"]
        assert dec["outcome"] == baseline["outcome"]
        if "injected" in (dec.get("runtime_warning") or ""):
            # the inventory failed; the equal-iteration report is still its own result
            assert dec["equal_iteration"].get("status") != "error" or "injected" not in dec["equal_iteration"].get("error", "")


def test_mac_test_build_candidate(tmp_path):
    """Coordinator addition (2 Dec 2026): the summary names the Rule 1+2 winner as the Mac test build."""
    root = tmp_path
    assert arch_bundle._mac_test_build(root, None)["candidate"] is None
    below = dict(complete=True, outcome="lever_open_below_p4", winner="a1", winner_beats_p4=False)
    assert arch_bundle._mac_test_build(root, below)["candidate"] is None
    ckpt = root / "vrpo_a2/best_actor.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.write_bytes(b"a2 weights")
    won = dict(complete=True, outcome="winner_ready_for_compression", winner="a2", winner_beats_p4=True,
               winner_sha256=arch_bundle.sha256(ckpt))
    got = arch_bundle._mac_test_build(root, won)
    assert got == dict(candidate="a2", checkpoint="vrpo_a2/best_actor.pt", sha256=won["winner_sha256"], sha256_matches=True)
    ckpt.write_bytes(b"changed")
    assert arch_bundle._mac_test_build(root, won)["sha256_matches"] is False
    assert "Mac test build instead of compression" in arch_bundle.PREREGISTERED_ADDITIONS_20261202
