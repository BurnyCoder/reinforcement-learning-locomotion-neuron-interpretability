"""Reduce paired trials without treating opposing directions or random edits as extra starts."""

from functools import lru_cache

import numpy as np

from locomotion.runtime import read, save_npz

from .actor import stream
from .matching import projection, radial


@lru_cache(maxsize=3)
def _draws(n):
    """Use one common bootstrap resampling scheme for descriptive whole-start intervals."""
    return np.random.default_rng([20261229, 703]).multinomial(n, [1 / n] * n, size=10000) / n


def contrast(values):
    """Do not present interval evidence for fewer than 32 covered starts."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid contrast")
    ci = (
        np.quantile(_draws(len(values)) @ values, [0.025, 0.975]).tolist()
        if len(values) >= 32
        else None
    )
    return {"mean": float(values.mean()), "ci": ci, "nonzero": int(np.count_nonzero(values))}


def movement(key, record, dt):
    """Register physical endpoints before assessing changes. Earlier terminal states persist."""
    path = record["trajectory"]
    first, last = path[:, :, 0], path[:, :, -1]
    obs = record["early"][:, :, -1]
    seconds = dt * np.minimum(path.shape[2] - 1, record["steps"])
    features = {"speed5": (last[..., 0] - first[..., 0]) / seconds}
    if key.startswith("car-"):
        features.update(
            position=last[..., 0], velocity=last[..., 1], height=0.45 * np.sin(3 * last[..., 0]) + 0.55
        )
    if key == "pointmass":
        distance, speed = radial(last)
        # At radius zero there is no preferred direction for a radial projection.
        features.update(distance=distance, radial_speed=np.where(distance == 0, 0, speed))
    if key == "swimmer":
        features.update(
            joint_difference=obs[..., 1] - obs[..., 2], relative_rate=obs[..., 6] - obs[..., 7]
        )
    if key == "hopper":
        features.update(height=obs[..., 0], vertical_speed=obs[..., 6], tilt=obs[..., 1])
    if key == "walker":
        features.update(
            contact_1=obs[..., 8],
            contact_2=obs[..., 13],
            leg_1_x=last[..., 4] - last[..., 0],
            leg_2_x=last[..., 6] - last[..., 0],
        )
    return features


def reduce_draws(ids, values, count):
    """Average directions, then repeated interventions, preserving all zero effects."""
    mass = np.bincount(ids, minlength=count)
    if len(mass) != count or np.any(mass == 0) or values.shape != (2, len(ids)):
        raise ValueError("Missing or repeated arm dimensions")
    return np.bincount(ids, weights=values.mean(0), minlength=count) / mass


def measurements(key, r, dt, widths):
    """Check all causal controls, then compute an equal-weight per-unit record for each start."""
    layers = r["layer"]
    units = r["unit"]
    offsets = np.cumsum([0, *widths[:-1]])
    ids = offsets[layers] + units
    n = sum(widths)
    base = r["arm"] == "original"
    whole = r["arm"] == "whole"
    sham = r["arm"] == "sham"
    if base.sum() != 1 or whole.sum() != len(widths) or sham.sum() != len(widths):
        raise ValueError("Unexpected baseline or check multiplicity")
    for d in (0, 1):
        a, b = r["action"][d, base][0], r["action"][1 - d, base][0]
        np.testing.assert_array_equal(r["action"][d, sham], np.repeat(a[None], len(widths), 0))
        np.testing.assert_array_equal(r["action"][d, whole], np.repeat(b[None], len(widths), 0))
        np.testing.assert_allclose(projection(a, b, r["action"][d]), r["projection"][d], atol=1e-12)
    masks = {name: r["arm"] == name for name in ("swap", "random")}
    np.testing.assert_array_equal(ids[masks["swap"]], np.arange(n))
    random = masks["random"]
    swap = masks["swap"]
    np.testing.assert_allclose(
        r["requested"][:, random], r["requested"][:, swap][:, ids[random]], atol=1e-12
    )
    np.testing.assert_allclose(r["requested"], r["realized"], atol=2e-6, rtol=2e-6)
    out = {
        "identical": bool(np.array_equal(r["action"][0, base], r["action"][1, base])),
        "dose": r["requested"][0, swap],
    }
    fields = {"projection": r["projection"], "outside": r["outside"]}
    for name in ("raw", "action"):
        x = r[name].astype(float)
        fields[name + "_mae"] = abs(x - x[:, base]).mean(-1)
    for name, x in movement(key, r, dt).items():
        fields[name] = x - x[:, base]
    for label, mask in masks.items():
        for name, x in fields.items():
            out[label + "_" + name] = reduce_draws(ids[mask], x[:, mask], n)
    return out


def _truth(root, key, obs, values, widths):
    """Predict donor-minus-recipient sign with the locked native tree and shuffled assignments."""
    from publication.heldout import tree_response
    from publication.steering_audit import expected_sign

    n = len(obs)
    offset = 0
    actual, shuffled = [], []
    for layer, width in enumerate(widths):
        model = read(root / f"rules/layer-{layer}.json")
        x = obs.reshape(n * 2, -1)
        scores = np.column_stack(
            [tree_response(t, x) if t else np.zeros(len(x)) for t in model["rules"]]
        )
        predictions = (scores * model["std"] + model["mean"]).reshape(n, 2, width)
        gen = np.random.default_rng(stream(key, "discovery", layer, 410))
        perms = np.stack([gen.permutation(width) for _ in range(100)])
        for j in range(width):
            y = values[:, :, offset + j]
            actual.append(expected_sign(y, predictions[:, :, j]))
            delta = np.sign(y[:, 1] - y[:, 0])
            others = np.sign(predictions[:, 1] - predictions[:, 0])[:, perms[:, j]]
            shuffled.append((1 + delta[:, None] * others).mean(1) / 2)
        offset += width
    return np.stack(actual).T, np.stack(shuffled).T


def _long(r, c):
    """Take a mean over both directions before any uncertainty calculation."""
    a = r["arm"]
    local = r["layer"] == c["layer"]
    own = local & (r["unit"] == c["unit"])
    masks = {
        "original": a == "original",
        "peers": local & np.isin(r["unit"], c["peers"]) & (a == "swap"),
    }
    for label in ("swap", "random", "mean", "zero", "held_mean", "held_zero"):
        masks[label] = own & (a == label)
    fields = (
        "steps",
        "hit",
        "fell",
        "speed",
        "in_target",
        "closest",
        "crossed",
        "outside",
        "projection",
    )
    outputs = {}
    for name, mask in masks.items():
        if mask.sum() != (8 if name in ("peers", "random") else 1) or not r["long"][mask].all():
            raise ValueError(f"Incomplete long-arm outcomes for {name}")
        outputs[name] = {k: float(r[k][:, mask].mean()) for k in fields if k in r}
        for metric in ("raw", "action"):
            commands = r[metric].astype(float)
            outputs[name][metric + "_mae"] = float(
                abs(commands[:, mask] - commands[:, masks["original"]]).mean()
            )
    return outputs


def _paired_summary(rows):
    """Paired differences against the original and the donor swap, for every late metric."""
    out = {}
    for name, fields in rows[0].items():
        out[name] = {}
        for field in fields:
            z = np.array([r[name][field] for r in rows])
            out[name][field] = {"mean": float(z.mean())}
            for ref in ("original", "swap"):
                if ref != name:
                    out[name][field]["minus_" + ref] = contrast(
                        z - np.array([r[ref][field] for r in rows])
                    )
    return out


def summarize(root, key, stage, eligible, widths, stats, selected):
    """Discovery sets winners and peers. Test reuses the saved indices with no reselection."""
    from .matching import candidates, ranked_peers

    records = []
    extended = [[] for _ in selected]
    obs, hidden = [], []
    out = root / "edits" / stage
    for i in eligible:
        with np.load(out / f"start_{i:03d}.npz") as f:
            r = dict(f)
        records.append(measurements(key, r, float(r["dt"]), widths))
        obs.append(r["obs"])
        hidden.append(r["hidden"])
        for c, storage in zip(selected, extended, strict=True):
            storage.append(_long(r, c))
    values = {name: np.stack([r[name] for r in records]) for name in records[0]}
    n = sum(widths)
    identity = values.pop("identical")
    doses = values.pop("dose")
    effect = values["swap_projection"]
    if stage == "discovery":
        peers = []
        offset = 0
        for width, layer in zip(widths, stats, strict=True):
            peers.extend(
                [
                    [offset + j for j in p]
                    for p in ranked_peers(
                        layer["positive"], np.median(doses[:, offset : offset + width], axis=0)
                    )
                ]
            )
            offset += width
        selected = candidates(effect.mean(0), widths)
        for c in selected:
            offset = sum(widths[: c["layer"]])
            c["peers"] = [v - offset for v in peers[offset + c["unit"]]]
    else:
        peers = read(root / "edits/discovery/summary.json")["peers"]
    values["over_random"] = effect - values["random_projection"]
    values["over_peers"] = effect - effect[:, np.asarray(peers)].mean(2)
    truth, random = _truth(root, key, np.stack(obs), np.stack(hidden), widths)
    values.update(sign=truth, shuffled=random, sign_gain=truth - random)
    save_npz(
        out / "per_start.npz", index=np.asarray(eligible), identical=identity, dose=doses, **values
    )
    report = {
        "identical_fraction": float(identity.mean()),
        "peers": peers,
        "candidates": selected,
        "units": [{name: float(val[:, i].mean()) for name, val in values.items()} for i in range(n)],
    }
    if stage == "test":
        for c, late in zip(selected, extended, strict=True):
            idx = sum(widths[: c["layer"]]) + c["unit"]
            c["effects"] = {k: contrast(v[:, idx]) for k, v in values.items()}
            c["outcomes"] = _paired_summary(late)
    return report
