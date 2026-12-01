"""Run or resume one part of the 29 November Colab bundle."""

from __future__ import annotations

import argparse
import ctypes as C
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from . import REPO, bake, checkpoint, device, distill_reg, equity_refit, lockstep, matches, symmetry, tn, vrpo_gpu
from tuppi_ai import native
from tuppi_ai.best import EQUITY
from tuppi_ai.equity import Equity

PARTS = ("p1", "p2", "p3", "p4", "p5")
HOURS = dict(smoke=0.1, p1=1.5, p2=1.5, p3=0.5, p4=3.0, p5=3.0)
SEED, MONITOR_SEED, DUP_SEED, MATCH_SEED = 20261129, 2026112901, 2026112902, 2026112903
SMALL = REPO / "training/models/vrpo4sym_small_v1.pt"
VISITS = REPO / "training/reference/score_visits_v1.json"


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else None


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def chunk_provenance(hashes, mode, start, n, seed):
    return dict(**hashes, seed=seed + start, n=n,
                score_seed=seed + start + 1 if mode == "weighted" else None)


def check_chunk(path, data, provenance, mode):
    n = provenance["n"]
    if data.get("provenance") != provenance:
        raise ValueError(f"{path}: screen chunk provenance differs; move the conflicting cache aside to rescreen")
    if len(data["values"]) != n or (mode == "matches" and len(data["lengths"]) != 2 * n):
        raise ValueError(f"{path}: screen chunk has an unexpected sample count")


def save_net(net, path, iteration):
    checkpoint.atomic_save(dict(config=net.config, state=net.state_dict(), iteration=iteration), path)


class Bundle:
    def __init__(self, drive, parent, labels, offer, dev, *, toy=False):
        self.root = drive / "runs/bundle_20261129"
        self.parent, self.labels, self.offer, self.dev = parent, labels, offer, dev
        self.toy = toy
        if toy:
            self.root /= "smoke"
        self.base, self.pairs, self.chunk = (8, 8, 4) if toy else (32768, 10000, 4096)
        self.visits = lockstep.ScoreVisits(VISITS)
        self.table = Equity.load(EQUITY).table

    def _screen(self, actor, out, until, *, seeds=None):
        """Store each screen chunk so an interrupted screen can finish on resume."""
        native.set_offer_model(None)
        hashes = dict(actor_sha256=sha256(actor), parent_sha256=sha256(self.parent))
        a, b = (symmetry.load_net(str(path), self.dev) for path in (actor, self.parent))
        if hashes != dict(actor_sha256=sha256(actor), parent_sha256=sha256(self.parent)):
            raise ValueError("screen actor or parent changed while loading")
        if a.encoder != b.encoder:
            raise ValueError("screen network encoders differ")
        ca, cb = (lockstep.TorchGreedy(net, self.dev, a.encoder) for net in (a, b))
        out.mkdir(parents=True, exist_ok=True)
        seeds = seeds or dict(zero=DUP_SEED, weighted=DUP_SEED, matches=MATCH_SEED)
        result = {}
        for mode, size in (("zero", self.base), ("weighted", self.base), ("matches", self.pairs)):
            is_match = mode == "matches"
            env = native.Env((2 if is_match else 8) * min(size, self.chunk), 1,
                             self.table, single_deal=True, encoder=a.encoder)
            env.set_sooli(play_heur=True)
            values, lengths = [], []
            for start in range(0, size, self.chunk):
                n = min(self.chunk, size - start)
                path = out / f"{mode}_{start:06d}.json"
                data = read_json(path)
                provenance = chunk_provenance(hashes, mode, start, n, seeds[mode])
                if data is not None and "provenance" in data:
                    check_chunk(path, data, provenance, mode)
                else:  # regenerate legacy chunks when resuming an incomplete screen
                    if time.monotonic() >= until:
                        return dict(complete=False, **result)
                    if is_match:
                        played = matches.play_matches(env, ca, cb, n, provenance["seed"], encoder=a.encoder)
                        data = dict(values=(played["a_wins"] / 2).tolist(), lengths=played["deals"].tolist())
                    else:
                        score = self.visits.duplicate_scores(n, provenance["score_seed"]) if mode == "weighted" else (0, 0)
                        v = lockstep.duplicate_eval(env, ca, cb, n, 3, C.c_uint64(provenance["seed"]),
                                                   a.encoder, score=score)
                        data = dict(values=v.tolist())
                    equity_refit.write_json(path, dict(**data, provenance=provenance))
                    print(f"{actor.name} {mode} {start + n:,}/{size:,}", flush=True)
                values.extend(data["values"])
                lengths.extend(data.get("lengths", []))
            mean, ci = lockstep.interval(np.asarray(values))
            result[mode] = dict(mean=mean, ci95=ci, n=size)
            if is_match:
                result[mode]["deals_per_match"] = float(np.mean(lengths))
        return dict(complete=True, **result)

    def p1(self, out, until):
        result = {}
        for tau in (0.003, 0.01):
            name = f"student_tau{tau:g}"
            ckpt = out / name
            fit = read_json(ckpt / "fit.json")
            if fit is None:
                fit = distill_reg.fit(self.labels, self.parent, ckpt, tau, self.dev, seed=SEED,
                                      batch=32 if self.toy else 16384, until=until)
                if fit["complete"]:
                    (ckpt / f"{name}.pt").replace(out / f"{name}.pt")
                    equity_refit.write_json(ckpt / "fit.json", fit)
            result[name] = dict(fit=fit)
        for name, arm in result.items():
            arm["screen"] = (self._screen(out / f"{name}.pt", out / name / "screen", until)
                             if arm["fit"]["complete"] else {"complete": False})
        return dict(complete=all(v["screen"]["complete"] for v in result.values()), students=result)

    def p2(self, out, until):
        fit_path = out / "fit.json"
        fit = read_json(fit_path)
        if fit is None:
            cfg = bake.Config(teacher=self.parent, init=self.parent, panel="", rank_canonical=True,
                              sooli_play_heuristic=True, offer_model=self.offer,
                              student_share=0.75, seed=SEED, eval_every=0, save_minutes=math.inf,
                              games_per_iter=8 if self.toy else 16384, eval_base=8 if self.toy else 2048,
                              minibatch=64 if self.toy else 16384)
            baker = bake.Baker(cfg, out, self.dev)
            target = 2 if self.toy else 200
            while baker.iteration < target and time.monotonic() < until:
                row = baker.iterate()
                if not math.isfinite(row["kl"]):
                    raise RuntimeError("nonfinite bake loss")
                baker.save()
                if self.toy and baker.iteration == 1:
                    baker = bake.Baker(cfg, out, self.dev)
                    assert baker.iteration == row["iteration"]
                print(bake.brief(row), flush=True)
            if baker.iteration < target:
                return dict(complete=False, iterations=baker.iteration)
            save_net(baker.student_cpu(), out / "student.pt", baker.iteration)
            fit = dict(iterations=baker.iteration, target=target, seconds=baker.seconds)
            equity_refit.write_json(fit_path, fit)
            del baker
        screen = self._screen(out / "student.pt", out / "screen", until)
        return dict(complete=screen["complete"], fit=fit, screen=screen)

    def continuation(self, part, out, until, hours):
        fit_path = out / "fit.json"
        fit = read_json(fit_path)
        if fit is None:
            train_hours = 0.001 if self.toy else hours * 0.85
            cfg = vrpo_gpu.Config(init=self.parent, panel=self.parent, offer_model=self.offer,
                                  seed=SEED, eval_seed=MONITOR_SEED, eval_every=1 if self.toy else 10,
                                  eval_sooli_play="heuristic", sooli_play="solver" if part == "p4" else "heuristic",
                                  scores=f"visits:{VISITS}", lr_actor=1e-5, lr_final=1e-6, lr_schedule="cosine",
                                  lr_decay_hours=train_hours, actor_ramp=0, max_kl=0.01, ema_decay=0.995,
                                  games_per_iter=8 if self.toy else 65536, minibatch=64 if self.toy else 65536,
                                  warmup_min=1 if self.toy else 40, warmup_max=1 if self.toy else 120,
                                  eval_base=8 if self.toy else 2048, save_minutes=math.inf, milestone_every=0)
            if self.toy:
                cfg.critic_width, cfg.critic_blocks, cfg.critic_epochs, cfg.actor_epochs = 16, 1, 1, 1
                train_hours = math.inf
            learner = vrpo_gpu.Learner(cfg, out, self.dev)
            target = 3 if self.toy else math.inf
            while (learner.iteration < target and learner.seconds < train_hours * 3600 and
                   time.monotonic() < until and not learner.stopped):
                row = learner.iterate()
                if not math.isfinite(row["critic_loss"]) or (row["kl"] is not None and not math.isfinite(row["kl"])):
                    raise RuntimeError("nonfinite VRPO loss")
                learner.save()
                if self.toy and learner.iteration == 2:
                    learner = vrpo_gpu.Learner(cfg, out, self.dev)
                    assert learner.iteration == row["iteration"] and learner.actor_iters == 1
                print(vrpo_gpu.brief(row), flush=True)
            if learner.iteration < target and learner.seconds < train_hours * 3600 and not learner.stopped:
                return dict(complete=False, iterations=learner.iteration)
            if learner.warm:
                raise RuntimeError(f"{part} reached its budget before the actor trained")
            learner.save_ema()
            fit = dict(iterations=learner.iteration, actor_iterations=learner.actor_iters, seconds=learner.seconds,
                       best=learner.best, stop=learner.stopped or ("toy iteration limit" if self.toy else "time budget"))
            equity_refit.write_json(fit_path, fit)
            del learner
        screens = {name: self._screen(out / f"{name}.pt", out / name, until)
                   for name in ("best_actor", "ema_actor")}
        return dict(complete=all(x["complete"] for x in screens.values()), fit=fit, screens=screens)

    def run(self, part, until, hours):
        out = self.root / part
        out.mkdir(parents=True, exist_ok=True)
        inputs = dict(parent=self.parent, toy=self.toy)
        if part == "p1":
            inputs["labels"] = str(self.labels)
        if part in ("p2", "p4", "p5"):
            inputs["offer_model"] = self.offer
        config_path = out / "inputs.json"
        previous = read_json(config_path)
        if previous is None:
            equity_refit.write_json(config_path, inputs)
        elif previous != inputs:
            raise ValueError(f"{part} inputs differ from its saved run")
        result_path = out / "result.json"
        result = read_json(result_path)
        if result and result["complete"]:
            return result
        if part == "p1":
            result = self.p1(out, until)
        elif part == "p2":
            result = self.p2(out, until)
        elif part == "p3":
            result = equity_refit.run(self.parent, out, self.dev, n_matches=32 if self.toy else 50000,
                                      chunk=16 if self.toy else 8192, until=until)
        else:
            result = self.continuation(part, out, until, hours)
        equity_refit.write_json(result_path, result)
        return result


def summary(root):
    parts = {part: read_json(root / part / "result.json") for part in ("smoke", *PARTS)}
    contrast = {}
    if all(parts[p] and parts[p]["complete"] for p in ("p4", "p5")):
        for actor in ("best_actor", "ema_actor"):
            contrast[actor] = {}
            for mode in ("zero", "weighted", "matches"):
                def values(part):
                    files = sorted((root / part / actor).glob(f"{mode}_*.json"))
                    return np.concatenate([read_json(path)["values"] for path in files])

                delta = values("p5") - values("p4")
                mean, ci = lockstep.interval(delta)
                contrast[actor][mode] = dict(mean=mean, ci95=ci, n=len(delta))
    result = dict(parts=parts, p5_minus_p4=contrast)
    equity_refit.write_json(root / "SUMMARY.json", result)
    return result


def smoke_labels(path, net_name, dev):
    """Create toy teach shards from actual packed engine observations."""
    file = path / "shard_00000.npz"
    if file.exists():
        return
    net = symmetry.load_net(net_name, dev)
    env = native.Env(8, 1, Equity.load(EQUITY).table, single_deal=True, encoder=net.encoder)
    env.set_sooli(play_heur=True)
    d = lockstep.rollouts(env, lockstep.TorchGreedy(net, dev, net.encoder), 8, 3, C.c_uint64(SEED), net.encoder)
    legal = lockstep.unpack_mask(d["mask"])
    rows = np.flatnonzero((legal[:, :52].sum(1) > 1))[:64]
    cand = np.stack([np.flatnonzero(legal[i])[:2] for i in rows]).astype(np.uint8)
    n = len(cand)
    path.mkdir(parents=True, exist_ok=True)
    tmp = path / "shard.tmp.npz"
    np.savez(tmp, feat=d["feat"][rows], mask=d["mask"][rows], cand=cand, k=np.full(n, 2),
             m=np.tile([0., 0.004], (n, 1)).astype(np.float32), se=np.full((n, 2), 0.004, np.float32),
             effective=np.full(n, 64), phase=np.ones(n, np.int8))
    tmp.replace(file)


def smoke(bundle, until):
    bundle.root.mkdir(parents=True, exist_ok=True)
    native.set_offer_model(None)
    smoke_labels(bundle.labels, bundle.parent, bundle.dev)
    for part in PARTS:
        result = bundle.run(part, until, HOURS["smoke"])
        if not result["complete"]:
            raise RuntimeError(f"smoke {part} exceeded its budget")
        if bundle.run(part, until, HOURS["smoke"]) != result:
            raise RuntimeError(f"smoke {part} did not resume with the same result")
    table = equity_refit.load_table(bundle.root / "p3/equity_score_dependent.json")
    assert table.shape == (25, 2) and np.isfinite(table).all()
    for part in ("p2", "p4", "p5"):
        assert checkpoint.Rotating(bundle.root / part / "ckpt").load()["iteration"] >= 2
    result = dict(complete=True, parts=list(PARTS), resumed=True)
    equity_refit.write_json(bundle.root / "result.json", result)
    summary(bundle.root)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("smoke", *PARTS, "summary"))
    parser.add_argument("--drive", type=Path, required=True, help="tuppi_training directory on Drive")
    parser.add_argument("--parent")
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--small", type=Path, default=SMALL)
    parser.add_argument("--offer-model", default="")
    parser.add_argument("--device")
    parser.add_argument("--hours", type=float, help="wall-clock budget for this invocation")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args(argv)
    root = args.drive / "runs/bundle_20261129"
    if args.part == "summary":
        result = summary(root)
    else:
        hours = HOURS[args.part] if args.hours is None else args.hours
        if hours <= 0:
            parser.error("--hours must be positive")
        until = time.monotonic() + hours * 3600
        dev = device.pick(args.device)
        device.setup(dev)
        tn.use_cpus(args.threads)
        if args.part == "smoke":
            bundle = Bundle(args.drive, str(args.small), root / "smoke/labels", "", dev, toy=True)
            result = smoke(bundle, until)
        else:
            parent = args.parent or str(args.drive / "runs/sym_preflight_v1/best_student.pt")
            labels = args.labels or args.drive / "runs/teach_v1/teach/labels"
            bundle = Bundle(args.drive, parent, labels, args.offer_model, dev)
            try:
                result = bundle.run(args.part, until, hours)
            except Exception as error:
                path = root / args.part / "result.json"
                previous = read_json(path)
                if not previous or not previous["complete"]:
                    equity_refit.write_json(path, dict(complete=False, error=str(error)))
                raise
            finally:
                summary(root)
    print(json.dumps(result, indent=2), flush=True)
    if args.part != "summary" and not result["complete"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
