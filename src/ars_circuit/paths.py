"""Direct connection tests and independently accumulated path sums for the shallow car."""

import numpy as np

from .model import UNIT
from .stats import estimate


def peers(actor):
    """Match magnitudes within the same input or output family, without using any effect."""
    rng = np.random.default_rng([20261229, 1601])
    incoming = actor.params[0][0].numpy().astype(float)
    head = actor.params[1][0].numpy().astype(float).ravel()
    result = {}
    for name, w in zip(("single", "position", "velocity"), (head, *incoming.T), strict=True):
        nearest = np.argsort(abs(abs(w) - abs(w[UNIT])), kind="stable")
        result[name] = rng.choice(nearest[nearest != UNIT][:8], 4, replace=False).tolist()
    return result


def same(actor, h, original):
    """Bitwise sham comparison on a single row, including signed zeros."""
    a, b = actor.resume(0, h)
    if a.tobytes() != original.raw.tobytes() or b.tobytes() != original.action.tobytes():
        raise ValueError("Restored receiver did not recover its command")


def edges(actor, x, y):
    """Change one sender or a pair. Only activation vectors are mutated in these tests."""
    a, b = actor.trace(x), actor.trace(y)
    h = a.hidden[0]
    n = len(h)
    w, bias = [v.numpy().astype(float) for v in actor.params[0]]
    out, c = [v.numpy().astype(float).ravel() for v in actor.params[1]]
    s, t = a.scaled.astype(float), b.scaled.astype(float)
    raw, action = float(a.raw[0]), float(a.action[0])
    direction = np.sign(float(b.action[0]) - action)
    same(actor, h, a)
    same(actor, b.hidden[0], b)
    residual = max(abs(h @ out + c[0] - raw), abs(np.tanh(raw) - action))
    index = np.arange(n)

    def changes(matrix, expected):
        """Check direct continuation against an independent double sum at each edited row."""
        nonlocal residual
        r, u = actor.resume(0, matrix)
        r, u = r[:, 0].astype(float), u[:, 0].astype(float)
        residual = max(
            residual,
            float(np.max(abs(r - raw - expected))),
            float(np.max(abs(u - np.tanh(raw + expected)))),
        )
        return r - raw, u - action

    paths = {}
    rows = np.tile(h, (n, 1))
    # Replace just one term of the receiver's preactivation. The two inputs are normalized separately.
    for i, name in enumerate(("position", "velocity")):
        mixed = np.array(x, copy=True, dtype=float)
        mixed[i] = y[i]
        transfer = actor.trace(mixed).hidden[0]
        expected = np.maximum(0.0, w @ s + bias + w[:, i] * (t[i] - s[i]))
        residual = max(residual, float(np.max(abs(transfer - expected))))
        rows[index, index] = transfer
        paths["raw_" + name], bounded = changes(rows, (expected - h) * out)
        paths[name] = direction * bounded
        paths["bounded_" + name] = bounded
        # Restore every changed receiver before sending it to the motor.
        rows[index, index] = h
        for restored in rows:
            same(actor, restored, a)

    rows[index, index] = b.hidden[0]
    expected = np.maximum(0.0, w @ t + bias)
    delta = (b.hidden[0].astype(float) - h) * out
    residual = max(
        residual, float(np.max(abs(expected - b.hidden[0]))), abs(delta.sum() + raw - float(b.raw[0]))
    )
    r1, u1 = changes(rows, delta)
    paths.update(
        raw_single=r1,
        bounded_single=u1,
        single=direction * u1,
        interaction=u1 - paths["bounded_position"] - paths["bounded_velocity"],
        raw_interaction=r1 - paths["raw_position"] - paths["raw_velocity"],
        total=abs(delta).sum(),
        net=abs(delta.sum()),
    )
    left, right = np.triu_indices(n, 1)
    pair = np.tile(h, (len(left), 1))
    k = np.arange(len(left))
    pair[k, left], pair[k, right] = b.hidden[0][left], b.hidden[0][right]
    r2, u2 = changes(pair, delta[left] + delta[right])
    paths["raw_pair"] = r2 - r1[left] - r1[right]
    paths["pair"] = u2 - u1[left] - u1[right]
    residual = max(residual, float(np.max(abs(paths["raw_pair"]))))
    if not np.isfinite(residual) or residual > 1e-5:
        raise ValueError(f"Single-layer decomposition disagrees by {residual}")
    return dict(**paths, residual=residual)


def aggregate(values, split, controls):
    """Report signed and absolute interactions. Separate the motor bound from hidden gating."""
    out = {"matches": len(values), "peers": controls}
    if not values:
        return out

    def rows(name):
        return np.array([a[name] for a in values], float)

    out["residual"] = float(rows("residual").max())
    for name in ("total", "net"):
        out[name] = estimate(rows(name).mean(axis=1), split)
    for name, ids in controls.items():
        changes = rows(name).mean(axis=1)
        matched = changes[:, ids].mean(axis=1)
        primary = changes[:, UNIT]
        out[name] = {
            "units": [estimate(a, split) for a in changes.T],
            "matched": estimate(matched, split),
            "excess": estimate(primary - matched, split),
        }
    for name in ("pair", "raw_pair", "interaction", "raw_interaction"):
        x = rows(name)
        out[name] = {
            "mean": x.mean(axis=(0, 1)),
            "absolute": abs(x).mean(axis=(0, 1)),
            "maximum": float(abs(x).max()),
        }
    return out
