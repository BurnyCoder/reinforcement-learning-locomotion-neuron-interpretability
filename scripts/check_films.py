"""Check each hosted MP4 in Chrome, including frame seeking, phone layout and the unit links."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def check_signals(page, prefix, clip):
    """Seek each recorded hold and check the values actually printed by Chrome."""
    data = clip["signals"]
    panel = page.locator(f"#{prefix}-signals")
    assert panel.get_attribute("data-clip") == clip["name"]
    names = panel.locator("tbody th").all_text_contents()
    assert names == [m.replace("_", " ") for m in data["motors"]]
    assert panel.locator("tr.initial-change th").inner_text() == names[data["largest"]]
    buttons = panel.locator("button")
    n = len(data["before"])
    for button, frame in [(1, 0), (2, 1), (0, 0), (None, n // 2), (None, n - 1)]:
        if button is None:
            page.locator(f"#{prefix}-video").evaluate(
                "(v,time)=>{v.pause();v.currentTime=time}",
                (frame + data["start"]) * clip["frames"] / clip["poses"] / clip["fps"],
            )
        else:
            buttons.nth(button).click()
        page.wait_for_function(
            """([id,frame])=>!document.getElementById(id+'-video').seeking &&
            document.getElementById(id+'-signals').dataset.decision===String(frame)""",
            arg=[prefix, frame],
        )
        displayed = panel.locator("tbody td").all_text_contents()
        expected = [arm[frame][m] for m in range(len(names)) for arm in data["commands"]]
        assert all(abs(float(a) - b) <= 0.000501 for a, b in zip(displayed, expected, strict=True))
        assert f"{data['before'][frame]:.3f}" in panel.locator("div p").first.inner_text()
        assert f"{data['level']:.3f}" in panel.locator("div p").first.inner_text()
        assert buttons.first.is_disabled() == (frame == 0)
        assert buttons.last.is_disabled() == (frame == n - 1)
    if clip["name"] == "ant-foot":
        buttons.nth(1).click()
        for width in (320, 390, 768, 1280):
            page.set_viewport_size({"width": width, "height": 920})
            assert panel.evaluate(
                "p=>[p,...p.querySelectorAll('td')].every(e=>e.scrollWidth<=e.clientWidth+1)"
            )
            panel.screenshot(path=f"artifacts/commands-{width}.png")
        page.set_viewport_size({"width": 1360, "height": 920})


def check_clocks(page, prefix, clip, timing):
    """Seek each arm independently, including panels that stop without arrival."""
    dt = clip.get("seconds_per_pose") or clip["bare_seconds_per_pose"]
    buttons = page.locator(f"#{prefix}-clocks button")
    assert buttons.count() == len(clip["decisions"]) == len(clip["arrived"])
    assert int(page.locator(f"#{prefix}-id").input_value()) == clip["start"]
    check_signals(page, prefix, clip)
    # Each example must load its own distributions, even when two films end together.
    panel = page.locator(f"#{prefix}-timing")
    assert panel.locator("svg path[data-arm]").count() == len(timing)
    assert panel.get_attribute("data-clip") == clip["name"]
    for i, step in enumerate(clip["decisions"]):
        button = buttons.nth(i)
        outcome = "Arrived" if clip["arrived"][i] else "Window ended"
        assert button.locator("span").inner_text() == outcome
        assert button.locator("b").inner_text() == f"{step * dt:.2f} s"
        button.click()
        # Half-speed MP4s last twice as long as their simulation clocks.
        page.wait_for_function(
            """([id, t]) => {
                const v = document.getElementById(id);
                return v.paused && !v.seeking && v.readyState >= 2 && Math.abs(v.currentTime - t) < .01;
            }""",
            arg=[prefix + "-video", 2 * step * dt],
        )
        page.wait_for_function(
            "([id,step])=>Number(document.getElementById(id).dataset.step)===step",
            arg=[prefix + "-timing", step],
        )
        for arm, curve in timing.items():
            assert (
                int(page.locator(f"#{prefix}-signals").get_attribute("data-decision"))
                == len(clip["signals"]["before"]) - 1
            )
            cells = panel.locator(f'tr[data-arm="{arm}"] td')
            # Use underlying integer counts to avoid browser-specific percentage rounding.
            assert int(cells.nth(0).get_attribute("data-count")) == curve["counts"][step]
            assert int(cells.nth(1).get_attribute("data-count")) == curve["counts"][-1]
            assert cells.nth(2).inner_text() == f"{curve['half'] * dt:.2f} s"


def main(url):
    Path("artifacts").mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1360, "height": 920})
        page.set_default_timeout(90000)
        page.set_default_navigation_timeout(90000)
        page.route("**/*.gif", lambda r: r.abort())
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        # Compare rendered values with the local release. Large JSON responses
        # can be evicted from Chrome's inspector cache before a read.
        ledger = json.loads(Path("docs/data.json").read_bytes())["ledger"]
        page.goto(url, wait_until="domcontentloaded")
        h = ledger["holds"]
        buttons = page.locator("#film-options button")
        buttons.first.wait_for(timeout=90000)
        assert buttons.count() == len(h["movies"])
        for j, (clip, out) in enumerate(zip(h["movies"], h["replicate"]["outcomes"], strict=True)):
            buttons.nth(j).click()
            c = out["candidate"]
            player = page.locator("#film-video")
            page.wait_for_function(
                "name=>{const el=document.querySelector('#film-video');return el.readyState>=1 && el.currentSrc.endsWith(name)}",
                arg=clip["name"] + ".mp4",
                timeout=20000,
            )
            assert abs(player.evaluate("v=>v.duration") - clip["seconds"]) < 0.002
            assert player.evaluate("v=>v.videoWidth") == clip["size"][0]
            assert player.evaluate("v=>v.paused")
            check_clocks(page, "film", clip, h["timing"][clip["name"]])
            assert page.locator("#film-replay").get_attribute("href") == (
                f"replay.html?clip={clip['name']}&set=replicate&start={clip['start']}"
            )
            assert page.locator("#film-dots circle[data-reset]").count() == sum(
                h[p]["n"] for p in ("replicate", "bearings")
            )
            page.locator("#film-release").click()
            page.wait_for_function(
                "t=>{const v=document.querySelector('#film-video');return v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-t)<.01}",
                arg=clip["still"] * 2 / clip["fps"],
            )
            player.evaluate("v=>v.play()")
            page.wait_for_function(
                "t=>document.querySelector('#film-video').currentTime>t",
                arg=clip["still"] * 2 / clip["fps"] + 0.05,
            )
            player.evaluate("v=>v.pause()")
            page.locator("#film-release").click()
            assert clip["path"] in page.locator("#film-raw").get_attribute("href")
            assert clip["name"] + ".mp4" in page.locator("#film-mp4").get_attribute("href")
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#films").screenshot(path=f"artifacts/film-{j}-{width}.png")
            page.locator("#film-neuron").click()
            assert page.locator("#record-id").inner_text() == f"L{c['layer']} · U{c['unit']}"
            print(clip["name"], "loaded, seeked, played, selected unit", clip["index"])
        if (p := ledger.get("posture")) and p.get("movies"):
            if reel := p.get("highlights"):
                anchor = page.locator("#post-highlights")
                assert anchor.is_visible() and anchor.get_attribute("href") == reel["file"]
                tab = browser.new_page()
                tab.goto(anchor.evaluate("a=>a.href"), wait_until="commit")
                tab.wait_for_function("() => document.querySelector('video')?.readyState >= 1")
                movie = tab.locator("video")
                assert abs(movie.evaluate("v=>v.duration") - reel["seconds"]) < 0.01
                for ch in reel["chapters"]:
                    movie.evaluate("(v,t)=>{ v.pause(); v.currentTime=t }", ch["start"] / 1000)
                    tab.wait_for_function(
                        "() => {let v=document.querySelector('video');return !v.seeking && v.readyState>=2}"
                    )
                tab.close()
                print("Verified combined movie and all chapters", reel["seconds"])
            buttons = page.locator("#post-options button")
            assert buttons.count() == len(p["movies"]) == 7
            player = page.locator("#post-video")
            for j, (clip, row) in enumerate(zip(p["movies"], p["replicate"]["outcomes"], strict=True)):
                buttons.nth(j).click()
                page.wait_for_function(
                    "name=>{const el=document.querySelector('#post-video');return el.readyState>=1 && el.currentSrc.endsWith(name)}",
                    arg=clip["name"] + ".mp4",
                    timeout=25000,
                )
                assert abs(player.evaluate("v=>v.duration") - clip["seconds"]) < 0.002
                assert player.evaluate("v=>v.videoWidth") == clip["size"][0]
                assert clip["path"] in page.locator("#post-path").get_attribute("href")
                check_clocks(page, "post", clip, p["timing"][clip["name"]])
                assert clip["name"] + ".mp4" in page.locator("#post-mp4").get_attribute("href")
                assert ("artificial" in page.locator("#post-brief").inner_text()) == row["candidate"][
                    "above"
                ]
                for k, frame in (("start", 4), ("release", clip["still"])):
                    page.locator("#post-" + k).click()
                    page.wait_for_function(
                        "t=>{const v=document.querySelector('#post-video');return v.readyState>=2 && !v.seeking && Math.abs(v.currentTime-t)<.01}",
                        arg=frame * 2 / clip["fps"],
                    )
                player.evaluate("v=>v.play()")
                page.wait_for_function(
                    "t=>document.querySelector('#post-video').currentTime>t",
                    arg=clip["still"] * 2 / clip["fps"] + 0.05,
                )
                player.evaluate("v=>v.pause()")
                for k in ("3", "2", "1", "0"):
                    page.select_option("#post-control", k)
                    phase = "bearings" if k == "3" else "replicate"
                    n = p[phase]["n"]
                    assert page.locator("#post-plot circle[data-reset]").count() == n
                    page.select_option("#post-id", str(n - 1))
                    assert page.locator("#post-replay").get_attribute("href") == (
                        f"replay.html?clip={clip['name']}&set={phase}&start={n - 1}"
                    )
                    assert f"{phase}/{n - 1:03d}.npz" in page.locator("#post-record").get_attribute(
                        "href"
                    )
                    assert f"Start {n - 1} " in page.locator("#post-point").inner_text()
                page.select_option("#post-id", str(clip["start"]))
                for width in (1360, 390):
                    page.set_viewport_size({"width": width, "height": 920})
                    assert page.evaluate("document.documentElement.scrollWidth") == width
                    if j in (0, 1, 5):
                        page.locator("#posture").screenshot(path=f"artifacts/posture-{j}-{width}.png")
                page.locator("#post-unit").click()
                c = row["candidate"]
                assert page.locator("#record-id").inner_text() == f"L{c['layer']} · U{c['unit']}"
                print(
                    clip["name"],
                    "verified playback, timing, controls, start selector, unit and mobile width",
                )
        if (mass := ledger.get("point_hold")) and mass.get("clip"):
            player = page.locator("#point-video")
            page.wait_for_function("()=>document.querySelector('#point-video')?.readyState>=1")
            assert player.evaluate("v=>v.videoWidth") == mass["clip"]["size"][0]
            player.evaluate("v=>v.play()")
            page.wait_for_function("()=>document.querySelector('#point-video').currentTime>.08")
            page.locator("#point-release").click()
            page.wait_for_function(
                "t=>Math.abs(document.querySelector('#point-video').currentTime-t)<.01",
                arg=mass["clip"]["release"],
            )
            for j, c in enumerate(mass["choices"]):
                page.locator("#point-arm").select_option(str(j))
                for k in range(3):
                    page.locator("#point-control").select_option(str(k))
                    t = mass["result"]["tests"][j * 3 + k]
                    assert f"{t['mean']:.4f}" in page.locator("#point-mean").inner_text()
                page.locator("#point-id").select_option("0")
                assert page.locator("#point-plot circle").count() == mass["result"]["n"]
                assert (
                    f"{mass['result']['projection'][0][j]:.4f}"
                    in page.locator("#point-observed").inner_text()
                )
                page.locator("#point-unit").click()
                assert page.locator("#transfer-key").input_value() == "pointmass"
                assert int(page.locator("#transfer-unit").input_value()) == c["index"]
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#point-movie").screenshot(path=f"artifacts/point-{width}.png")
            print("PointMass verified both units, paired starts, controls, release, play, mobile")
        if clip := ledger.get("car_hold", {}).get("clip"):
            car = ledger["car_hold"]["controls"]
            player = page.locator("#car-video")
            page.wait_for_function("()=>document.querySelector('#car-video')?.readyState>=1")
            assert abs(player.evaluate("v=>v.duration") - clip["seconds"]) < 0.002
            assert player.evaluate("v=>v.videoWidth") == clip["size"][0]
            player.evaluate("v=>v.play()")
            page.wait_for_function("()=>document.querySelector('#car-video').currentTime>.08")
            player.evaluate("v=>v.pause()")
            for value in ("peer", "random", "original"):
                page.locator("#car-comparator").select_option(value)
                assert page.locator("#car-plot circle").count() == car["matched"]
                assert f"{car['delay'][value]['mean']:.2f}" in page.locator("#car-mean").inner_text()
            page.locator("#car-flag").click()
            page.wait_for_function(
                "t=>Math.abs(document.querySelector('#car-video').currentTime-t)<.01",
                arg=clip["still"] * 2 / clip["fps"],
            )
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#car-movie").screenshot(path=f"artifacts/car-{width}.png")
            page.locator("#car-neuron").click()
            assert page.locator("#transfer-key").input_value() == "car-ars"
            assert int(page.locator("#transfer-unit").input_value()) == car["candidate"]["unit"]
            print(clip["name"], "loaded, played, selected controls and unit, seeked")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18436/")
