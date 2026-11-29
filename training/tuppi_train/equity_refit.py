"""Fit rising-score equity from complete greedy self-play matches."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from . import device, lockstep, matches, symmetry
from tuppi_ai import native
from tuppi_ai.best import EQUITY
from tuppi_ai.equity import LEVELS, DealModel, Equity, _outcomes, native_table

BINS = ("0-0", "4-20", "24-36", "40+")
SEED = 202611303


def score_bin(level):
    return np.digitize(level, [1, 6, 10])


def add_outcomes(counts, score, dealers, winners, points):
    level = score.max(1) // 4
    dealer = dealers % 2
    leading_deals = (level > 0) & (dealer == score.argmax(1))
    np.add.at(counts, (score_bin(level), leading_deals.astype(int), (dealer == winners).astype(int), points), 1)


def fit_model(counts, fallback):
    """Fit a conditional points distribution for each side of the dealer."""
    other, dealer = counts
    n_other, n_dealer = int(other.sum()), int(dealer.sum())
    if n_other + n_dealer == 0:
        return fallback

    def law(row, total, default):
        return {int(p): float(row[p] / total) for p in np.flatnonzero(row)} if total else default

    return DealModel(n_dealer / (n_other + n_dealer),
                     law(dealer, n_dealer, fallback.points_given_dealer),
                     law(other, n_other, fallback.points_given_other))


def solve(model, conditional=None):
    """Solve for win probability and expected remaining deals, 0-0 visits and dealer wins."""
    states = [(0, 0, d) for d in (False, True)] + [
        (level, sign, d) for level in range(1, LEVELS) for sign in (-1, 1) for d in (False, True)]
    index = {key: i for i, key in enumerate(states)}
    matrix = np.eye(len(states))
    rhs = np.zeros((len(states), 4))
    for i, (level, sign, we_deal) in enumerate(states):
        leading_deals = sign != 0 and we_deal == (sign == 1)
        current = model if conditional is None else conditional[int(score_bin(level))][int(leading_deals)]
        rhs[i, 1:] = (1, level == 0, current.dealer_win)
        for we_won, points, p in _outcomes(current, we_deal):
            if not p:
                continue
            if level and we_won != (sign == 1):
                dest = (0, 0, not we_deal)
            else:
                dest = (level + points // 4, 1 if we_won else -1, not we_deal)
            if dest[0] >= LEVELS:
                rhs[i, 0] += p * we_won
            else:
                matrix[i, index[dest]] -= p
    win, length, zeros, dealer_wins = np.linalg.solve(matrix, rhs).T
    table = native_table(dict(zip(states, win)))
    if not np.isfinite(table).all() or table.min() < -1e-12 or table.max() > 1 + 1e-12:
        raise ValueError("fitted model does not give valid match equity")
    table = table.clip(0.0, 1.0)
    return table, dict(deals_per_match=float(length[:2].mean()),
                       zero_share=float(zeros[:2].sum() / length[:2].sum()),
                       dealer_win=float(dealer_wins[:2].sum() / length[:2].sum()))


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_table(path):
    """Load the persisted table for native.Env, including the score-dependent fit."""
    return np.asarray(json.loads(Path(path).read_text())["table"], dtype=np.float64).reshape(25, 2)


def run(parent, out, dev, *, n_matches=50000, chunk=8192, seed=SEED, until=math.inf):
    incumbent = Equity.load(EQUITY)
    progress = out / "self_play.json"
    config = dict(parent=parent, matches=n_matches, chunk=chunk, seed=seed)
    state = json.loads(progress.read_text()) if progress.exists() else None
    counts = np.array(state["counts"], np.int64) if state else np.zeros((4, 2, 2, 256), np.int64)
    done = state["done"] if state else 0
    if state and state["config"] != config:
        raise ValueError("self-play inputs differ from the checkpoint")

    native.set_offer_model(None)
    net = symmetry.load_net(parent, dev)
    env = native.Env(min(chunk, n_matches), 1, incumbent.table, single_deal=True, encoder=net.encoder)
    env.set_sooli(play_heur=True)
    choose = lockstep.TorchGreedy(net, dev, net.encoder)
    for start in range(done, n_matches, chunk):
        if time.monotonic() >= until:
            return dict(complete=False, matches=done)
        size = min(chunk, n_matches - start)
        matches.play_matches(env, choose, choose, size, seed + start, encoder=net.encoder, mirrored=False,
                             record=lambda score, dealer, winners, points: add_outcomes(
                                 counts, score, dealer, winners, points))
        done += size
        write_json(progress, dict(config=config, done=done, counts=counts.tolist()))
        print(f"equity self-play {done:,}/{n_matches:,} complete matches", flush=True)
    stationary = fit_model(counts.sum(axis=(0, 1)), incumbent.model)
    conditional = [[fit_model(row, stationary) for row in group] for group in counts]
    conditional[0][1] = conditional[0][0]
    base_table, base_metrics = solve(stationary)
    score_table, score_metrics = solve(stationary, conditional)
    write_json(out / "equity_refit.json", dict(model=stationary.to_json(), table=base_table.tolist()))
    write_json(out / "equity_score_dependent.json",
               dict(model=stationary.to_json(), table=score_table.tolist(),
                    score_models={name: {"trailing_or_level_deals": models[0].to_json(),
                                         "leading_deals": models[1].to_json()}
                                  for name, models in zip(BINS, conditional)}))
    report = dict(complete=True, matches=done,
                  observed=dict(deals_per_match=int(counts.sum()) / done,
                                zero_share=float(counts[0].sum() / counts.sum()),
                                dealer_win=float(counts[:, :, 1].sum() / counts.sum())),
                  mac_reference=dict(deals_per_match=26.2, zero_share=0.35),
                  stationary=base_metrics, score_dependent=score_metrics)
    report["prediction_minus_observed"] = {
        name: {metric: report[name][metric] - observed for metric, observed in report["observed"].items()}
        for name in ("stationary", "score_dependent")
    }
    write_json(out / "fit_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--matches", type=int, default=50000)
    parser.add_argument("--device")
    args = parser.parse_args()
    dev = device.pick(args.device)
    device.setup(dev)
    print(json.dumps(run(args.parent, args.out, dev, n_matches=args.matches)))


if __name__ == "__main__":
    main()
