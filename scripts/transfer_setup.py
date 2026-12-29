"""Install reference packages outside the study environment. No trained policy is evaluated.

Gym 0.21 predates current build requirements. Import its verified source directory.
SB3 1.5.1a6 is pinned to the revision that introduced that version string.
"""

import hashlib
import io
import subprocess
import sys
import tarfile
from pathlib import Path
from zipfile import ZipFile

import httpx
import truststore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transfer.legacy import BASE

GYM = "https://files.pythonhosted.org/packages/4b/48/920cea66177b865663fde5a9390a59de0ef3b642ad98106ac1d8717d7005/gym-0.21.0.tar.gz"
REV = "0fadc94df3d658dbfac1b727d5b7febf336e4a36"
SB3 = f"https://codeload.github.com/DLR-RM/stable-baselines3/zip/{REV}"


def package(url, filename, digest):
    """Verify source before putting any files on the optional import path."""
    file = BASE / "download" / filename
    file.parent.mkdir(parents=True, exist_ok=True)
    raw = (
        file.read_bytes()
        if file.exists()
        else httpx.get(url, timeout=60, follow_redirects=True).raise_for_status().content
    )
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected source archive for {filename}")
    if not file.exists():
        file.write_bytes(raw)
    return io.BytesIO(raw)


def setup():
    """Keep the original project environment and isolate the old XML reader."""
    truststore.inject_into_ssl()
    gym = package(
        GYM, "gym-0.21.0.tar.gz", "0fd1ce165c754b4017e37a617b097c032b8c3feb8a0394ccc8777c7c50dddff3"
    )
    old = package(
        SB3, "1.5.1a6.zip", "b9d306f61c710109ddfa94c7131b9dadac035efaf08760bdad1fa2760129acb9"
    )
    with tarfile.open(fileobj=gym, mode="r:gz") as archive:
        archive.extractall(
            BASE,
            members=[m for m in archive if m.isfile() and m.name.startswith("gym-0.21.0/gym/")],
            filter="data",
        )
    with ZipFile(old) as z:
        origin = f"stable-baselines3-{REV}/"
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith(origin + "stable_baselines3/"):
                continue
            path = Path(info.filename.removeprefix(origin))
            if ".." in path.parts or path.is_absolute():
                raise ValueError("Unexpected upstream member")
            out = BASE / "1.5.1a6" / path
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(z.read(info))
    for folder, args in (
        ("common", ["-r", "configs/transfer-requirements.txt"]),
        ("1.5.1a8", ["stable-baselines3==1.5.1a8", "sb3-contrib==1.5.1a8"]),
        ("1.7.0", ["stable-baselines3==1.7.0"]),
        ("mujoco-2.3.3", ["mujoco==2.3.3"]),
    ):
        subprocess.run(
            [
                "uv",
                "--system-certs",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--no-deps",
                "--target",
                str(BASE / folder),
                *args,
            ],
            check=True,
        )
    for i in range(4):
        subprocess.run([sys.executable, "-I", __file__, "--imports", str(i)], check=True)


def imports(i):
    """Check library imports and compile the unmodified XML. No policy or simulation steps."""
    from locomotion.runtime import save_json
    from transfer.legacy import activate

    gym, sb3 = activate(i)
    report = {"gym": gym.__version__, "sb3": sb3.__version__, "policy_evaluated": False}
    if i == 0:
        import Box2D
        import sb3_contrib

        report.update(contrib=sb3_contrib.__version__, box2d=Box2D.__version__)
    if i == 2:
        from dm_control import suite

        if ("point_mass", "easy") not in suite.ALL_TASKS:
            raise RuntimeError("The Control Suite does not include point_mass/easy")
        report["task"] = "point_mass/easy"
    if i == 3:
        import mujoco

        if mujoco.__version__ != "2.3.3":
            raise RuntimeError("Unexpected XML compiler")
        report["mujoco"] = mujoco.__version__
        for name in ("hopper", "swimmer"):
            xml = Path(gym.__file__).parent / "envs/mujoco/assets" / f"{name}.xml"
            model = mujoco.MjModel.from_xml_path(str(xml))
            report[name] = {
                "sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
                "nq": model.nq,
                "nv": model.nv,
                "nu": model.nu,
            }
    print(report)
    save_json(Path("results/sources/imports") / f"check-{i}.json", report)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--imports":
        imports(int(sys.argv[2]))
    else:
        setup()
