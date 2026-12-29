"""Install reference packages outside the study environment. No trained policy is evaluated.

Gym 0.21 predates current build requirements. Import its verified source directory.
SB3 1.5.1a6 is pinned to the revision that introduced that version string.
"""

import hashlib
import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path
from zipfile import ZipFile

import httpx
import truststore

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transfer.legacy import BASE, asset

GYM = "https://files.pythonhosted.org/packages/4b/48/920cea66177b865663fde5a9390a59de0ef3b642ad98106ac1d8717d7005/gym-0.21.0.tar.gz"
REV = "0fadc94df3d658dbfac1b727d5b7febf336e4a36"
SB3 = f"https://codeload.github.com/DLR-RM/stable-baselines3/zip/{REV}"
RELEASE = "https://github.com/google-deepmind/mujoco/releases/download/2.1.0"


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


def convert_hopper():
    """Re-export Gym's global XML using the signed-off 2.1.0 release checksums.

    https://github.com/google-deepmind/mujoco/releases/tag/2.1.0
    The source reads 0.13/2. Preserve the historical parser's actual behavior.
    """
    binary = BASE.resolve() / "mujoco210/bin"
    env = os.environ.copy()
    if sys.platform == "win32":
        name = "mujoco210-windows-x86_64.zip"
        digest = "c8f62eae60d28fa944e389e858b4e2b5afcec9bfac3bd8ddfbfc769d48c76f9c"
        with ZipFile(package(f"{RELEASE}/{name}", name, digest)) as bundle:
            for entry in ("compile.exe", "mujoco210.dll", "mujoco210nogl.dll", "glfw3.dll"):
                bundle.extract(f"mujoco210/bin/{entry}", BASE)
        compiler = binary / "compile.exe"
    elif sys.platform == "linux":
        name = "mujoco210-linux-x86_64.tar.gz"
        digest = "a436ca2f4144c38b837205635bbd60ffe1162d5b44c87df22232795978d7d012"
        with tarfile.open(fileobj=package(f"{RELEASE}/{name}", name, digest), mode="r:gz") as bundle:
            bundle.extractall(
                BASE, members=[m for m in bundle if m.name.startswith("mujoco210/bin/")], filter="data"
            )
        compiler = binary / "compile"
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(binary), env.get("LD_LIBRARY_PATH", "")])
    else:
        raise RuntimeError("The archived compiler setup supports Windows or Linux x86-64")
    # The original utility prompts on overwrite. Always produce a fresh file.
    with tempfile.TemporaryDirectory(dir=BASE.resolve()) as temp:
        output = Path(temp) / "hopper.xml"
        subprocess.run(
            [str(compiler), str(asset("hopper", original=True).resolve()), str(output)],
            cwd=binary,
            env=env,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        asset("hopper").write_bytes(output.read_bytes())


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
    convert_hopper()
    for i in range(4):
        subprocess.run([sys.executable, "-I", __file__, "--imports", str(i)], check=True)


def imports(i):
    """Check imports and static XML. No policy or simulation steps."""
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
            xml = asset(name)
            model = mujoco.MjModel.from_xml_path(str(xml))
            report[name] = {
                "source_sha256": hashlib.sha256(asset(name, original=True).read_bytes()).hexdigest(),
                "loaded_sha256": hashlib.sha256(xml.read_bytes()).hexdigest(),
                "reexport": "2.1.0" if name == "hopper" else None,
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
