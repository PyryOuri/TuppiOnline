"""Regression distillation from packed teach labels."""

from __future__ import annotations

import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from . import checkpoint, device, symmetry
from tuppi_ai import native
from tuppi_ai.value import _unpack

FIELDS = ("feat", "mask", "cand", "k", "m", "se", "effective", "phase")


def targets(logits, legal, cand, k, m, se, tau):
    """Return original and improved log-policies, preserving noncandidate mass."""
    original = torch.log_softmax(logits.float().masked_fill(~legal, -1e9), 1)
    valid = torch.arange(cand.shape[1], device=cand.device) < k[:, None]
    # Pad with a dedicated scatter column so invalid slots never overwrite a real action.
    ids = torch.where(valid, cand.long(), logits.shape[1])
    prior = original.gather(1, ids.clamp(max=logits.shape[1] - 1)).masked_fill(~valid, -1e9)
    gain = m / (1 + (se / 0.004).square())
    tilted = (prior + gain / tau).masked_fill(~valid, -1e9)
    posterior = torch.log_softmax(tilted, 1) + prior.logsumexp(1, keepdim=True)
    improved = torch.nn.functional.pad(original, (0, 1)).scatter_(1, ids, posterior)
    return original, improved[:, :-1]


def kl(target, logp):
    return (target.exp() * (target - logp)).sum(1)


def fit(labels: Path, parent: str, out: Path, tau: float, dev, *, seed=20261129,
        batch=16384, lr=1e-5, passes=3, until=math.inf) -> dict:
    """Train and checkpoint each minibatch. The split, row order and anchors replay by seed."""
    if tau <= 0 or passes < 1 or batch < 1:
        raise ValueError("tau, passes and batch must be positive")
    files = sorted(Path(labels).glob("shard_*.npz"))
    if not files:
        raise FileNotFoundError(f"no teach shards at {labels}")
    parts = []
    for file in files:
        with np.load(file) as data:
            parts.append({key: data[key] for key in FIELDS})
    data = [torch.from_numpy(np.concatenate([part[key] for part in parts])).to(dev)
            for key in FIELDS[:6]]
    del parts
    n = len(data[0])
    if n < 2:
        raise ValueError("distillation requires at least two rows")
    n_val = max(1, round(n * 0.02))
    split = np.random.default_rng(seed).permutation(n)
    val, train = split[:n_val], split[n_val:]
    original = symmetry.load_net(parent, dev)
    student = copy.deepcopy(original).train()
    opt = torch.optim.Adam(student.parameters(), lr=lr, fused=dev.type == "cuda")
    dim = native.feature_dim(original.encoder)
    store = checkpoint.Rotating(out / "ckpt")
    config = dict(parent=parent, tau=tau, seed=seed, batch=batch, lr=lr, passes=passes,
                  shards=[(p.name, p.stat().st_size) for p in files])
    saved = store.load()
    step, seconds, last_loss = 0, 0., None
    if saved:
        if saved["config"] != config:
            raise ValueError("distillation inputs differ from the checkpoint")
        student.load_state_dict(saved["student"])
        opt.load_state_dict(saved["opt"])
        step, seconds, last_loss = saved["iteration"], saved["seconds"], saved["loss"]

    def batch_policies(rows):
        feat, mask, cand, k, m, se = [v[rows] for v in data]
        x, legal = _unpack(feat, dim), _unpack(mask, native.NUM_ACTIONS).bool()
        with torch.no_grad():
            prior, improved = targets(original(x), legal, cand, k, m, se, tau)
        logp = torch.log_softmax(student(x).float().masked_fill(~legal, -1e9), 1)
        return prior, improved, logp

    batches = math.ceil(len(train) / batch)
    for epoch in range(step // batches, passes):
        order = np.random.default_rng(seed + epoch + 1).permutation(train)
        for i in range(step % batches, batches):
            if time.monotonic() >= until:
                return dict(complete=False, steps=step, loss=last_loss, seconds=seconds)
            started = time.monotonic()
            rows = torch.from_numpy(order[i * batch:(i + 1) * batch]).to(dev)
            prior, improved, logp = batch_policies(rows)
            anchors = np.random.default_rng(seed + passes + step + 1).permutation(len(rows))[:len(rows) // 2]
            loss = kl(improved, logp).mean()
            if len(anchors):
                loss = loss + kl(prior, logp)[torch.from_numpy(anchors).to(dev)].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            last_loss = float(loss.detach())
            if not math.isfinite(last_loss):
                raise RuntimeError("nonfinite distillation loss")
            seconds += time.monotonic() - started
            store.save(dict(iteration=step, student=student.state_dict(), opt=opt.state_dict(),
                            config=config, seconds=seconds, loss=last_loss))
    student.eval()
    total_kl, agreement = 0., 0
    with torch.no_grad():
        for i in range(0, n_val, batch):
            rows = torch.from_numpy(val[i:i + batch]).to(dev)
            _, improved, logp = batch_policies(rows)
            total_kl += float(kl(improved, logp).sum())
            agreement += int((improved.argmax(1) == logp.argmax(1)).sum())
    result = dict(complete=True, steps=step, loss=last_loss, seconds=seconds, heldout_rows=n_val,
                  heldout_kl=total_kl / n_val, argmax_agreement=agreement / n_val)
    checkpoint.atomic_save(dict(config=student.config, state=student.cpu().state_dict(), **result),
                           out / f"student_tau{tau:g}.pt")
    return result


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--parent", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tau", type=float, required=True)
    parser.add_argument("--device")
    args = parser.parse_args()
    dev = device.pick(args.device)
    device.setup(dev)
    print(json.dumps(fit(args.labels, args.parent, args.out, args.tau, dev)))


if __name__ == "__main__":
    main()
