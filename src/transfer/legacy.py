"""Use the published version label from the checked source inventory.

Legacy packages stay in artifacts/transfer. Never change the Ant interpreter's
lock file or switch SB3 versions inside a Python process with a loaded policy.
"""

import sys
from pathlib import Path

from locomotion.runtime import read

BASE = Path("artifacts/transfer")


def asset(name, original=False, root=BASE):
    """The original compiler resolves Hopper's legacy global frame and foot syntax."""
    if name not in ("hopper", "swimmer"):
        raise ValueError(f"No Gym v3 XML for {name}")
    if name == "hopper" and not original:
        return root / "hopper-210.xml"
    return root / "gym-0.21.0/gym/envs/mujoco/assets" / f"{name}.xml"


def reference_version(index):
    """Select by source identity. Archive order is fixed by the transfer protocol."""
    sources = read("results/sources/transfer.json")
    if not 0 <= index < len(sources):
        raise ValueError("No matching transfer controller")
    version = sources[index]["sb3"]
    if version not in {"1.5.1a6", "1.5.1a8", "1.7.0"}:
        raise ValueError(f"Unknown reference release {version}")
    return version


def paths(index, root=BASE):
    """Release-specific policy code, Gym source and the shared optional dependencies."""
    # Hopper uses global coordinates. https://github.com/Farama-Foundation/Gymnasium/issues/597
    physics = [root / "mujoco-2.3.3"] if index in (3, 4) else []
    return [root / reference_version(index), root / "gym-0.21.0", *physics, root / "common"]


def activate(index):
    """Fail closed on mismatched versions rather than importing a different installed SB3."""
    version = reference_version(index)
    folders = paths(index)
    if any(not f.is_dir() for f in folders):
        raise FileNotFoundError("Run scripts/transfer_setup.py first")
    if "stable_baselines3" in sys.modules and sys.modules["stable_baselines3"].__version__ != version:
        raise ValueError("Start a separate process for another SB3 version")
    for folder in reversed(folders):
        entry = str(folder.resolve())
        if entry not in sys.path:
            sys.path.insert(0, entry)
    import gym
    import stable_baselines3 as sb3

    for module, folder, expected in ((sb3, folders[0], version), (gym, folders[1], "0.21.0")):
        if module.__version__ != expected or not Path(module.__file__).resolve().is_relative_to(
            folder.resolve()
        ):
            raise ValueError(f"Unexpected reference installation, expected {expected}")
    return gym, sb3
