"""Fork P4, train the bounded P4X extension, and run its paired Colab screen."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from . import bundle, checkpoint, device, lockstep, tn, vrpo_gpu
from .bundle import read_json, sha256
from .equity_refit import write_json

ROOT = "runs/bundle_20261201"
SOURCE = "runs/bundle_20261129/p4"
SEEDS = dict(zero=2026120101, weighted=2026220101, matches=2026320101)
RULE = "Replace P4 only if P4X minus P4 has a weighted lower 95% bound > 0, " \
       "a 0-0 lower 95% bound > -0.0005, and a match-win point contrast > 0."


class Extension:
    def __init__(self, drive, parent, offer, dev, *, toy=False):
        self.root = drive / ROOT
        self.out = self.root / "p4x"
        self.source = drive / SOURCE
        self.screen = bundle.Bundle(drive, parent, None, offer, dev, toy=toy)
        self.source_iteration = 1 if toy else 302
        self.additional_seconds = 3600
        self.iteration_limit = 4 if toy else math.inf

    def open_learner(self):
        inputs_path = self.out / "inputs.json"
        saved_inputs = read_json(inputs_path)
        parent, offer = self.screen.parent, self.screen.offer
        hashes = dict(parent_sha256=sha256(parent), offer_sha256=sha256(offer) if offer else None)
        if saved_inputs and any(saved_inputs[key] != value for key, value in hashes.items()):
            raise ValueError("P4X training input hashes differ from its saved run")
        store = checkpoint.Rotating(self.out / "ckpt")
        state = store.load()
        if state is None:
            state = checkpoint.Rotating(self.source / "ckpt").load()
            if state is None or state["iteration"] != self.source_iteration:
                raise ValueError(f"{self.source}: expected full P4 state at iteration {self.source_iteration}")
            if state["warm"] or state["stopped"] or state["ema"] is None:
                raise ValueError("P4 source must have finished warm-up, retained EMA and cleared the guard")
            if bool(state["config"]["offer_model"]) != bool(offer):
                raise ValueError("supply the same offer model used by P4")
            inputs = dict(**hashes, source=str(self.source), source_iteration=state["iteration"],
                          source_saved_at=state["saved_at"], source_seconds=state["seconds"],
                          additional_seconds=self.additional_seconds)
            if saved_inputs is not None and inputs != saved_inputs:
                raise ValueError("P4X fork source differs from its saved inputs")
            write_json(inputs_path, inputs)
            state["config"].update(init=parent, panel=parent, offer_model=offer,
                                   scores=f"visits:{bundle.VISITS}",
                                   lr_schedule="constant", lr_actor=1e-6, actor_ramp=0,
                                   save_minutes=math.inf)
            state["best"] = dict(mean=None, iteration=None)
            state["last_row"] = None
            store.save(state)
        else:
            if saved_inputs is None:
                raise ValueError("P4X checkpoint is missing inputs.json")
            inputs = saved_inputs
        cfg = vrpo_gpu.Config(**state["config"])
        cfg.init = cfg.panel = parent
        cfg.offer_model = offer
        cfg.scores = f"visits:{bundle.VISITS}"
        del state
        learner = vrpo_gpu.Learner(cfg, self.out, self.screen.dev)
        for path in (self.out / "evaluations").glob("actor_*.pt"):
            if int(path.stem.removeprefix("actor_")) > learner.iteration:
                path.unlink()
        return learner, inputs

    def eval_actor(self, iteration):
        return self.out / "evaluations" / f"actor_{iteration:06d}.pt"

    def step(self, learner):
        row = learner.iterate()
        if not math.isfinite(row["critic_loss"]) or not math.isfinite(row["kl"]):
            raise RuntimeError("nonfinite P4X loss")
        if "eval" in row:
            checkpoint.atomic_save(dict(config=learner.actor.config, state=learner.actor.state_dict(),
                                        iteration=learner.iteration, eval=row["eval"]),
                                   self.eval_actor(learner.iteration))
        learner.save()
        print(vrpo_gpu.brief(row), flush=True)
        return row

    def train(self, until):
        result_path = self.out / "result.json"
        result = read_json(result_path)
        fit_path = self.out / "fit.json"
        fit = read_json(fit_path)
        if fit is not None and result and result["complete"]:
            return result
        if fit is None:
            learner, inputs = self.open_learner()
            start = inputs["source_seconds"]
            target = start + inputs["additional_seconds"]
            while (learner.seconds < target and learner.iteration < self.iteration_limit
                   and not learner.stopped and time.monotonic() < until):
                self.step(learner)
            if learner.seconds < target and learner.iteration < self.iteration_limit and not learner.stopped:
                result = dict(complete=False, training_complete=False, iterations=learner.iteration,
                              extension_seconds=learner.seconds - start, rule=RULE)
                write_json(result_path, result)
                return result
            selected = learner.best["iteration"]
            if selected is None:
                raise RuntimeError("P4X finished without a monitor evaluation")
            learner.save_ema()
            fit = dict(iterations=learner.iteration, source_iteration=inputs["source_iteration"],
                       actor_iterations=learner.actor_iters, seconds=learner.seconds,
                       extension_seconds=learner.seconds - start, best=learner.best,
                       stop=learner.stopped or ("toy iteration limit" if self.screen.toy else "time budget"))
            write_json(fit_path, fit)
        # Rebuild the final export from a committed evaluation after a crash.
        actor = self.out / "best_actor.pt"
        if not actor.exists() or sha256(actor) != sha256(self.eval_actor(fit["best"]["iteration"])):
            tmp = actor.with_suffix(".pt.tmp")
            shutil.copyfile(self.eval_actor(fit["best"]["iteration"]), tmp)
            tmp.replace(actor)
        result = result if result and result.get("training_complete") else dict(
            complete=False, training_complete=True, fit=fit, rule=RULE)
        write_json(result_path, result)
        return result

    def run_screen(self, until):
        result_path = self.out / "result.json"
        result = read_json(result_path)
        if not result or not result.get("training_complete"):
            raise RuntimeError("finish P4X training before screening")
        actors = dict(p4x=self.out / "best_actor.pt", p4=self.source / "best_actor.pt")
        actor_hashes = {arm: sha256(path) for arm, path in actors.items()}
        selected = self.eval_actor(result["fit"]["best"]["iteration"])
        if actor_hashes["p4x"] != sha256(selected):
            raise ValueError("P4X best_actor.pt differs from the selected monitor checkpoint")
        manifest = dict(seeds=SEEDS, sizes=dict(zero=self.screen.base, weighted=self.screen.base,
                                              matches=self.screen.pairs), chunk=self.screen.chunk,
                        parent_sha256=sha256(self.screen.parent), actors=actor_hashes)
        if manifest["parent_sha256"] != read_json(self.out / "inputs.json")["parent_sha256"]:
            raise ValueError("screen parent differs from the training parent")
        manifest_path = self.out / "seed_manifest.json"
        previous = read_json(manifest_path)
        if previous is not None and previous != manifest:
            raise ValueError("P4X screen inputs differ from its saved seed manifest")
        if previous is None:
            write_json(manifest_path, manifest)
        screens = {arm: self.screen._screen(actor, self.out / "screen" / arm, until, seeds=SEEDS)
                   for arm, actor in actors.items()}
        result.update(complete=all(screen["complete"] for screen in screens.values()), screens=screens)
        if result["complete"]:
            result.update(paired_contrasts(self.out))
        write_json(result_path, result)
        return result


def paired_contrasts(out):
    manifest = read_json(out / "seed_manifest.json")
    contrasts = {}
    for mode, size in manifest["sizes"].items():
        values = {}
        for arm, actor_hash in manifest["actors"].items():
            hashes = dict(actor_sha256=actor_hash, parent_sha256=manifest["parent_sha256"])
            chunks = []
            for start in range(0, size, manifest["chunk"]):
                n = min(manifest["chunk"], size - start)
                path = out / "screen" / arm / f"{mode}_{start:06d}.json"
                data = read_json(path)
                if data is None:
                    raise FileNotFoundError(path)
                provenance = bundle.chunk_provenance(hashes, mode, start, n, manifest["seeds"][mode])
                bundle.check_chunk(path, data, provenance, mode)
                chunks.extend(data["values"])
            values[arm] = np.asarray(chunks)
        mean, half_width = lockstep.interval(values["p4x"] - values["p4"])
        contrasts[mode] = dict(mean=mean, ci95=[mean - half_width, mean + half_width], n=size)
    replace = (contrasts["weighted"]["ci95"][0] > 0 and contrasts["zero"]["ci95"][0] > -0.0005
               and contrasts["matches"]["mean"] > 0)
    return dict(p4x_minus_p4=contrasts, replace_p4=replace)


def summary(root):
    part = read_json(root / "p4x/result.json")
    result = dict(parts=dict(smoke=read_json(root / "smoke/result.json"), p4x=part), rule=RULE)
    if part and part["complete"]:
        result.update(paired_contrasts(root / "p4x"))
    write_json(root / "SUMMARY.json", result)
    return result


def smoke(root, small, dev, until):
    with tempfile.TemporaryDirectory() as directory:
        ext = Extension(Path(directory), str(small), "", dev, toy=True)
        cfg = vrpo_gpu.Config(init=str(small), panel=str(small), games_per_iter=8, minibatch=64,
                              critic_width=16, critic_blocks=1, critic_epochs=1, actor_epochs=1,
                              warmup_max=0, eval_every=1, eval_base=8, eval_sooli_play="heuristic",
                              lr_actor=1e-5, lr_schedule="cosine", ema_decay=0.995,
                              save_minutes=math.inf, milestone_every=0)
        source = vrpo_gpu.Learner(cfg, ext.source, dev)
        source.iterate()
        old_path = source.save()
        old_digest = sha256(old_path)
        learner, inputs = ext.open_learner()
        assert learner.iteration == source.iteration == 1 and learner.seconds == inputs["source_seconds"]
        initial = checkpoint.Rotating(ext.out / "ckpt").load()
        original = checkpoint.Rotating(ext.source / "ckpt").load()
        # P4X keeps P4's own training and monitoring sooli settings.
        for key in ("sooli_play", "eval_sooli_play"):
            assert initial["config"][key] == original["config"][key]
        for key in ("actor", "critic", "ema", "opt_a", "opt_c", "rng", "torch_rng", "cuda_rng", "gen",
                    "scale_a", "scale_c", "actor_iters", "mc_hist", "below"):
            torch.testing.assert_close(initial[key], original[key], atol=0, rtol=0)
        row = ext.step(learner)
        assert row["lr_actor"] == 1e-6
        log = ext.out / "log.jsonl"
        with log.open("a") as file:
            file.write(json.dumps({**row, "lr_actor": 1.0}) + "\n")
        learner.iterate()  # write a row for a lost iteration without saving its state
        log.write_text(log.read_text() + '{"iteration":')
        resumed, _ = ext.open_learner()
        assert resumed.iteration == 2 and resumed.actor_lr() == 1e-6
        assert [json.loads(line) for line in log.read_text().splitlines()] == [json.loads(json.dumps(row))]
        log.unlink()
        ext.open_learner()
        assert json.loads(log.read_text())["iteration"] == 2  # recover the committed row
        fit = ext.train(until)
        assert fit["training_complete"]
        result = ext.run_screen(until)
        assert result["complete"] and sha256(old_path) == old_digest
        assert [json.loads(line)["iteration"] for line in log.read_text().splitlines()] == [2, 3, 4]
        chunk = ext.out / "screen/p4x/zero_000000.json"
        data = read_json(chunk)
        for key in ("actor_sha256", "parent_sha256", "seed"):
            write_json(chunk, {**data, "provenance": {**data["provenance"], key: "wrong"}})
            try:
                ext.run_screen(until)
            except ValueError as error:
                assert "screen chunk provenance differs" in str(error)
            else:
                raise AssertionError(f"screen reused a chunk with mismatched {key}")
        write_json(chunk, data)
        assert ext.run_screen(until) == result
        assert summary(ext.root)["p4x_minus_p4"] == result["p4x_minus_p4"]
    result = dict(complete=True, fork=True, constant_lr=True, resumed=True, chunk_provenance=True)
    write_json(root / "smoke/result.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("smoke", "train", "screen", "summary"))
    parser.add_argument("--drive", required=True, type=Path)
    parser.add_argument("--parent")
    parser.add_argument("--offer-model")
    parser.add_argument("--small", type=Path, default=bundle.SMALL)
    parser.add_argument("--device")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--hours", type=float, help="wall-clock budget for this invocation")
    args = parser.parse_args(argv)
    root = args.drive / ROOT
    if args.part == "summary":
        result = summary(root)
    else:
        hours = args.hours if args.hours is not None else dict(smoke=0.1, train=1.3, screen=0.5)[args.part]
        if not math.isfinite(hours) or hours <= 0:
            parser.error("--hours must be finite and positive")
        until = time.monotonic() + 3600 * hours
        dev = device.pick(args.device)
        device.setup(dev)
        tn.use_cpus(args.threads)
        if args.part == "smoke":
            result = smoke(root, args.small, dev, until)
        else:
            parent = args.parent or str(args.drive / "runs/sym_preflight_v1/best_student.pt")
            offer = args.offer_model
            if offer is None:
                offer = args.drive / "offer/offer_model.pt"
                offer = str(offer) if offer.is_file() else ""
            ext = Extension(args.drive, parent, offer, dev)
            result = ext.train(until) if args.part == "train" else ext.run_screen(until)
        summary(root)
    print(json.dumps(result, indent=2), flush=True)
    if args.part != "summary" and not result.get("training_complete" if args.part == "train" else "complete"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
