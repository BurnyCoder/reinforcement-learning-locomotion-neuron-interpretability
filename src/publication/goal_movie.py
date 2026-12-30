"""Make a silent, chaptered comparison from both warm-ups and both hold levels.

Chrome renders the same archived 3D views as the website. Each pose has a
fixed duration independent of capture speed. No simulator or policy is run.
"""

import hashlib
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from locomotion.freeze import fingerprint
from locomotion.runtime import log, read, save_json
from sustained.design import HOLD

from .highlights import chapters, concatenate, frames

MOVIE = "ant-goal-switch.mp4"
FPS = 20


def sequence():
    """One second paused at each end. Repeat each 50 ms interval twice."""
    return [0] * FPS + [i for i in range(HOLD) for _ in range(2)] + [HOLD] * FPS


def plan(results):
    """Lock the film to the prespecified median case, with no selection by photogenic poses."""
    root = results / "foot-goal"
    data = read(root / "summary.json")
    index = read(results.parent / "docs/poses/switch.json")
    i = data["example"]
    path = root / f"bodies/{i:03}.npz"
    item = index["rows"][i]
    pose = results.parent / "docs/poses" / item["file"]
    if i != index["example"] or index["dt"] != 1 / FPS or index["limit"] != HOLD:
        raise ValueError("Body clock disagrees with the matched study")
    if (
        fingerprint(path) != data["hashes"][path.name]
        or fingerprint(pose) != item["digest"]
        or read(pose)["source"] != fingerprint(path)
    ):
        raise ValueError("Recording or projection changed")
    with np.load(path, allow_pickle=False) as f:
        y = f["motion"][..., 1]
        if not (f["steps"] == HOLD).all():
            raise ValueError("Revisit visual timing for a truncated branch")
    parts = []
    for d, level in enumerate(("Twice maximum", "Observed maximum"), 1):
        for h, label in enumerate(("East", "South")):
            parts.append(
                {
                    "title": f"{label} warm-up - {level}",
                    "warm": h,
                    "dose": d,
                    "body": i,
                    "means": y[h][:, [0, d + 1]].tolist(),
                    "file": f"part-{d}-{h}.mp4",
                    "fps": FPS,
                    "frames": len(sequence()),
                }
            )
    return parts


def chapter(page, part, n, output):
    """Render each recorded pose once. Verify the displayed means and the simulation clock."""
    # https://playwright.dev/python/docs/screenshots
    # The export stylesheet hides the controls. Use the same change handlers
    # as playback. https://playwright.dev/python/docs/api/class-locator#locator-select-option
    page.locator("#history").select_option(str(part["warm"]), force=True)
    page.locator("#dose").select_option(str(part["dose"]), force=True)
    key = "/".join(str(part[k]) for k in ("body", "warm", "dose"))
    page.wait_for_function("key=>document.querySelector('#player').dataset.ready===key", arg=key)
    for display, (base, edit) in zip(
        page.locator(".height p").all_text_contents(), part["means"], strict=True
    ):
        if display != f"Mean {base:.3f} original · {edit:.3f} held":
            raise ValueError("Mean heights disagree with archive")
    page.evaluate(
        """p=>{
        const set=(id,x)=>document.querySelector(id).textContent=x;
        set('#unit','GOALREACHANT    /    L1 U165    /    BODY '+String(p.body).padStart(3,'0'));
        set('h1','Same pose, two targets');
        set('#verdict','0'+p.number+'  /  04     ·     '+p.title.replace(' - ','     ·     '));
        set('#guide','Follow the gold ring. Compare orange with teal in each row. The charts show foot height above the floor.');
        set('#message','Half speed    /    Height now beside each robot    /    Mean change over the whole hold on the right');
    }""",
        {**part, "number": n},
    )
    # One ffmpeg process per chapter. The shared concatenation routine verifies
    # every decoded frame after muxing, using https://ffmpeg.org/ffmpeg-formats.html .
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-xerror",
        "-f",
        "image2pipe",
        "-framerate",
        str(FPS),
        "-vcodec",
        "png",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "3",
        "-crf",
        "15",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(output),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for i, count in Counter(sequence()).items():
            page.evaluate("i=>seek(i)", i)
            shown = page.locator("#time").inner_text()
            if shown != f"{i / FPS:.2f} / {HOLD / FPS:.2f} s":
                raise ValueError("Clock mismatch")
            if i == 0:
                if len(set(page.locator(".robot strong").all_text_contents())) != 1:
                    raise ValueError("Nonidentical initial heights")
                if page.evaluate(
                    "document.body.scrollHeight>innerHeight || document.body.scrollWidth>innerWidth"
                ):
                    raise ValueError("Film composition clipped")
            png = page.screenshot(type="png")
            if i == HOLD // 2:
                (Path("artifacts") / f"goal-movie-{n}.png").write_bytes(png)
            process.stdin.write(png * count)
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Movie encoding failed")
    part["sha256"] = fingerprint(output)


def checked(results):
    """Prevent a stale MP4 or a changed example from appearing in the gallery."""
    data = read(results / "foot-goal/film.json")
    parts = plan(results)
    if data["source"] != fingerprint(results / "foot-goal/summary.json") or (
        data["sha256"] != fingerprint(results.parent / "docs" / MOVIE)
        or data["movie"] != MOVIE
        or data["fps"] != FPS
        or data["frames"] != sum(p["frames"] for p in parts)
        or data["chapters"] != chapters(parts)
    ):
        raise ValueError("Rebuild matched goal movie")
    for expected, recorded in zip(parts, data["parts"], strict=True):
        if any(recorded[k] != v for k, v in expected.items()):
            raise ValueError("Changed goal switch chapter")
    return data


def render(browser, host):
    """Capture in a fixed world frame so all four starting poses coincide."""
    results = Path("results")
    parts = plan(results)
    page = browser.new_page(viewport={"width": 1600, "height": 960}, device_scale_factor=1)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(host + "/goal-switch.html")
    page.wait_for_selector("#matches canvas")
    page.add_style_tag(path="scripts/goal_movie.css")
    Path("artifacts").mkdir(exist_ok=True)
    with TemporaryDirectory(dir="artifacts") as name:
        tmp = Path(name)
        for n, part in enumerate(parts, 1):
            log(f"Rendering {part['title']} for body {part['body']}")
            chapter(page, part, n, tmp / part["file"])
        if errors:
            raise RuntimeError(errors)
        concatenate(tmp, parts, MOVIE)
        path = Path("docs") / MOVIE
        (tmp / MOVIE).replace(path)
    page.close()
    digests = frames(path)
    source = results / "foot-goal/summary.json"
    stem = source.parent
    info = {
        "movie": MOVIE,
        "sha256": fingerprint(path),
        "source": fingerprint(source),
        "pose": read("docs/poses/switch.json")["rows"][parts[0]["body"]]["digest"],
        "fps": FPS,
        "frames": len(digests),
        "chapters": chapters(parts),
        "parts": parts,
        "decoded_sha256": hashlib.sha256("".join(digests).encode()).hexdigest(),
    }
    save_json(stem / "film.json", info)
    log(f"Verified {len(digests)} frames and all chapter boundaries")
