"""Check the real 3D replay viewer in Chrome with replication and broader goal bearings."""

import sys
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import sync_playwright


def ready(page, name, split, start):
    """Wait for the requested file to replace the previous scene and expose its timeline."""
    page.wait_for_function(
        """id => document.querySelector('#scenes').dataset.ready === id""",
        arg=f"{name}/{split}/{start}",
        timeout=40000,
    )
    count = 3 if split == "replicate" else 2
    assert page.locator("#scenes canvas").count() == count
    assert page.locator("#cases circle").count() == (128 if count == 3 else 64)
    assert page.locator("#source").get_attribute("href").endswith(f"/{split}/{start:03d}.npz")
    for canvas in page.locator("#scenes canvas").all():
        colors = canvas.evaluate("""c => {
           const b=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
           return new Set(new Uint32Array(b.buffer)).size;
        }""")
        assert colors > 60, "Flat or empty canvas"


def check_chart(page, url, index):
    """Inspect every link on the standalone plot, then follow both filmed points."""
    data = {}
    for clip in index["clips"]:
        if clip["name"] in ("ant-hip", "ant-left"):
            data[clip["name"]] = [
                i
                for i, arms in enumerate(clip["snapshots"]["replicate"])
                if all(None not in pair for pair in (arms[0], arms[-1]))
            ]
    for name in data:
        page.goto(url.rstrip("/") + "/film-release.svg", wait_until="domcontentloaded")
        links = page.locator("svg a")
        hrefs = links.evaluate_all("nodes=>nodes.map(e=>e.getAttribute('href'))")
        keys = [parse_qs(urlparse(href).query) for href in hrefs]
        assert sorted((q["clip"][0], int(q["start"][0])) for q in keys) == sorted(
            (key, i) for key, starts in data.items() for i in starts
        )
        anchor = page.locator(f'svg a[href*="clip={name}"]').last
        path = urlparse(anchor.get_attribute("href"))
        start = next(c["start"] for c in index["clips"] if c["name"] == name)
        assert int(parse_qs(path.query)["start"][0]) == start
        # A local rehearsal keeps all navigation on the loopback dashboard.
        if urlparse(url).hostname in ("127.0.0.1", "localhost"):
            anchor.evaluate("(e,href)=>e.setAttribute('href',href)", "replay.html?" + path.query)
        anchor.locator("circle").click()
        ready(page, name, "replicate", start)
        page.locator("#after").click()
        assert page.locator("#snapshots").get_attribute("data-now") == "after"
    print("Verified", len(keys), "release chart links and both filmed replays.")


def check(url):
    Path("artifacts").mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1380, "height": 920})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        with page.expect_response(lambda r: "/poses/index.json" in r.url) as result:
            page.goto(
                url.rstrip("/") + "/replay.html?clip=ant-foot&set=bearings&start=55",
                wait_until="domcontentloaded",
            )
        index = result.value.json()
        ready(page, "ant-foot", "bearings", 55)
        assert page.locator("#delta").get_attribute("data-sign") == "negative"
        assert "lower" in page.locator("#meaning").inner_text()
        page.screenshot(path="artifacts/replay-wide.png", full_page=True)
        page.locator('#cases circle[data-start="1"]').click()
        ready(page, "ant-foot", "bearings", 1)
        assert "higher" in page.locator("#meaning").inner_text()
        for clip in index["clips"]:
            name = clip["name"]
            page.select_option("#clip", name)
            ready(page, name, "replicate", clip["start"])
            assert page.locator("#unit").inner_text().startswith(clip["neuron"])
            page.locator("#play").click()
            page.wait_for_function("()=>Number(document.querySelector('#step').value)>3")
            page.locator("#release").click()
            assert int(page.locator("#step").input_value()) == index["release"]
            snapshot = clip["snapshots"]["replicate"][clip["start"]]
            for col, key in enumerate(("release", "after")):
                page.locator("#" + key).click()
                step = index[key]
                assert int(page.locator("#step").input_value()) == step
                assert page.locator("#snapshots").get_attribute("data-now") == key
                assert page.locator("#time").inner_text().startswith(f"{step * index['dt']:.2f} s")
                cells = page.locator(f"#snapshots td.{key}")
                assert cells.count() == len(snapshot)
                for j, pair in enumerate(snapshot):
                    shown = cells.nth(j).inner_text()
                    if name == "ant-inversion":
                        assert shown == ("Yes" if pair[col] else "No")
                    else:
                        digits = 1 if shown.endswith("°") else 3
                        assert abs(float(shown.rstrip("°")) - pair[col]) <= 0.51 * 10**-digits
            page.locator("#end").click()
            assert page.locator("#step").input_value() == page.locator("#step").get_attribute("max")
            assert "Moving" not in page.locator("#scenes").inner_text()
            page.select_option("#split", "bearings")
            ready(page, name, "bearings", 0)
            page.locator("#next").click()
            ready(page, name, "bearings", 1)
            page.locator("#as-filmed").click()
            ready(page, name, "replicate", clip["start"])
            print(name, "both sets and film checked", flush=True)
        page.select_option("#clip", "ant-crouch")
        ready(page, "ant-crouch", "replicate", index["clips"][0]["start"])
        early = next(
            i
            for i, arms in enumerate(index["clips"][0]["snapshots"]["replicate"])
            if arms[0][1] is None
        )
        page.select_option("#start", str(early))
        ready(page, "ant-crouch", "replicate", early)
        page.locator("#after").click()
        assert page.locator("#snapshots td.after").first.inner_text() == "Ended"
        assert "Arrived" in page.locator("#scenes h2").first.inner_text()
        page.locator("#as-filmed").click()
        ready(page, "ant-crouch", "replicate", index["clips"][0]["start"])
        page.locator("#release").click()
        for camera in ("top", "side", "angle"):
            page.select_option("#camera", camera)
            page.locator("#scenes").screenshot(path=f"artifacts/replay-{camera}.png")
        for w in (1380, 1101, 960, 768, 390, 320):
            page.set_viewport_size({"width": w, "height": 920})
            assert page.evaluate("document.documentElement.scrollWidth") == w
            page.screenshot(path=f"artifacts/replay-{w}.png", full_page=True)
        page.set_viewport_size({"width": 1120, "height": 730})
        check_chart(page, url, index)
        assert not errors, errors
        print("Verified cameras, both release snapshots, early arrival, six layouts and deep links.")
        browser.close()


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18436")
