"""Reproduce the CPU pilot checks. See reports/reviews/independent-replay-protocol.md."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path("src").resolve()))
from locomotion.runtime import log, read, save_json


def worker(key, output):
    """Keep package imports and model execution inside the isolated CPU worker."""
    import torch

    from supplement.replay import ant, transfer

    torch.set_num_threads(1)
    evidence = ant() if key == "ant" else transfer(key)
    versions = {
        name: str(sys.modules[name].__version__)
        for name in ("torch", "stable_baselines3", "mujoco", "gymnasium", "gym", "numpy")
        if name in sys.modules
    }
    save_json(output, {**evidence, "versions": versions, "device": "cpu"})


def main():
    """Never pass output paths in the original experiment tree to a data collector."""
    from supplement.replay import LIMIT
    from transfer.actor import KEYS

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="-1",
        HIP_VISIBLE_DEVICES="-1",
        MUJOCO_GL="disable",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    results = {"tolerance": LIMIT}
    with tempfile.TemporaryDirectory() as work:
        for key in ("ant", *KEYS):
            log(f"Replaying {key} pilot on CPU")
            output = Path(work) / f"{key}.json"
            subprocess.run([sys.executable, __file__, key, output], env=env, check=True)
            results[key] = read(output)
            log(f"{key} maximum errors {results[key]['max_abs']}")
    save_json("results/independent/controller_replays.json", results)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
