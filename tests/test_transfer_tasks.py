"""Check actual dynamics without a learned policy. Every reference gets an isolated process."""

import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4, 5])
def test_environment_replay_in_isolation(index):
    from transfer.legacy import BASE

    if not (BASE / "hopper-210.xml").exists():
        pytest.skip("Optional transfer environment was not installed")
    run = subprocess.run(
        [sys.executable, "-I", str(Path(__file__)), str(index)],
        check=False,
        text=True,
        capture_output=True,
        timeout=140,
    )
    assert run.returncode == 0, run.stderr + run.stdout
    assert "replay passed" in run.stdout


def exercise(index):
    """Output at every step must match, even for an edit restored twice in a row."""
    import numpy as np

    from transfer.actor import KEYS
    from transfer.tasks import make

    key = KEYS[index]
    env = make(key)
    assert (env.width, env.motors, env.cap) == [
        (2, 1, 999),
        (2, 1, 999),
        (4, 2, 1000),
        (9, 2, 1000),
        (11, 3, 1000),
        (24, 4, 1600),
    ][index]
    tape = np.random.default_rng(72).uniform(-1, 1, (14, env.motors)).astype(np.float32)
    first = env.reset(4567)
    assert first.shape == (env.width,)
    if key == "swimmer":
        assert first[-1] == 1 and first.dtype == np.float32
    if key == "hopper":
        assert first.dtype == np.float64
    before = env.state()
    steps = [env.step(a) for a in tape]
    if key.startswith("car-"):
        from publication.transfer_audit import audit_car

        # A synthetic prefix exercises both the double-valued reset and stored float32 steps.
        audit_car(
            {
                "state": np.stack([before, *[s.state for s in steps]]),
                "obs": np.stack([first, *[s.obs for s in steps[:-1]]]),
                "action": tape,
                "arrived": np.array([False, *[s.arrived for s in steps]]),
                "reward": np.array([s.reward for s in steps]),
                "final_obs": steps[-1].obs,
            }
        )
    if key == "swimmer":
        assert steps[0].obs[-1] == np.float32(0.999)
    for start in (0, 5, 5):
        reset = env.reset(4567)
        np.testing.assert_array_equal(reset, first)
        np.testing.assert_array_equal(env.state(), before)
        for a in tape[:start]:
            env.step(a)
        saved = env.snapshot()
        for _ in range(2):
            env.restore(saved)
            for a, ref in zip(tape[start:], steps[start:], strict=True):
                result = env.step(a)
                for x, y in zip(result, ref, strict=True):
                    np.testing.assert_array_equal(x, y)
    env.close()
    print("replay passed", key)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    exercise(int(sys.argv[1]))
