"""Independently recover speed, reward, simultaneous bounds and the missed motor signal.

Read the raw body records. Do not call the writer's score or verification routines.
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.freeze import fingerprint
from locomotion.runtime import log, read, save_json
from publication.blind import summary_hash

ROOT = Path("results/hopper-hold")


def quant(values, q):
    """Check the linearly interpolated empirical quantile by explicit order statistics."""
    v = sorted(values)
    i = q * (len(v) - 1)
    k = math.floor(i)
    return v[k] + (v[k + 1] - v[k]) * (i - k)


def main():
    report = read(ROOT / "summary.json")
    plan = read(ROOT / "freeze.json")
    n = len(plan["seeds"])
    if n != 64 or len(report["files"]) != n:
        raise ValueError("Incomplete planned sample")
    speeds = []
    new_falls = []
    decisions = 0
    peak = 0
    for i, seed in enumerate(plan["seeds"]):
        f = ROOT / f"trips/{i:03}.npz"
        assert fingerprint(f) == report["files"][f.name]
        with np.load(f) as row:
            names = row["names"].tolist()
            assert len(set(names)) == len(names) == 38 and row["seed"] == seed[0]
            x, a, k = row["x"], row["action"], row["length"]
            decisions += int(k.sum())
            for key in ["reward", "action", "x", "fell", "length"]:
                np.testing.assert_array_equal(
                    row[key][names.index("sham")], row[key][names.index("original")]
                )
            for j, label in enumerate(["grid", "burst"]):
                # Include only the shared prefix. Padded zero commands cannot establish an effect.
                b = names.index(label)
                v = min(int(k[0]), int(k[b]))
                delta = abs(a[0, :v].astype(np.float64) - a[b, :v])
                when = np.where(delta > 1e-6)[0]
                assert (int(when[0]) if len(when) else -1) == report["burst"]["first"][i][j]
            duration = 1000 * row["dt"]
            np.testing.assert_equal(duration, report["seconds"])
            distance = np.array([x[j, t] - x[j, 0] for j, t in enumerate(k)])
            # Independent recovery from cumulative reward and command cost.
            rebuilt = (row["reward"].sum(1) - k + 0.001 * np.square(a.astype(float)).sum((1, 2))) * row[
                "dt"
            ]
            error = float(np.max(abs(distance - rebuilt)))
            peak = max(peak, error)
            if error > 1e-5:
                raise ValueError("Forward component cannot be reproduced")
            v = distance / duration
            vals = {label: float(v[j]) for j, label in enumerate(names)}
            for target in range(2):
                for kind in ("peer", "dense"):
                    vals[f"{kind}-{target}"] = (
                        math.fsum(vals[f"{kind}-{target}-{m}"] for m in range(8)) / 8
                    )
            speeds.append(vals)
            new_falls.append(
                [bool(row["fell"][names.index(f"target-{j}")] and not row["fell"][0]) for j in (0, 1)]
            )
    assert report["decisions"] == decisions
    rng = np.random.default_rng([20261229, 962])
    index = rng.integers(0, n, (10000, n))
    for k, target in enumerate(report["tests"]):
        assert target["new_falls"] == sum(pair[k] for pair in new_falls)
        passes = []
        for c, label in zip(target["contrasts"], ["original", f"peer-{k}", f"dense-{k}"], strict=True):
            effects = np.array([r[f"target-{k}"] - r[label] for r in speeds])
            sample = effects[index].sum(1) / n
            values = [
                effects.mean(),
                quant(sample, 0.025),
                quant(sample, 0.975),
                quant(sample, 0.05 / 6),
            ]
            np.testing.assert_allclose(values, [c["mean"], *c["ci"], c["lower"]], atol=1e-12, rtol=0)
            passes.append(values[-1] > (0.03 if label == "original" else 0))
        assert target["pass"] == bool(all(passes) and not target["new_falls"])
    receipt = {
        "source": summary_hash(ROOT / "summary.json"),
        "verified": True,
        "decisions": decisions,
        "max_distance_error": peak,
        "branches": len(names) * n,
    }
    save_json(ROOT / "audit.json", receipt)
    log(str(receipt))


if __name__ == "__main__":
    main()
