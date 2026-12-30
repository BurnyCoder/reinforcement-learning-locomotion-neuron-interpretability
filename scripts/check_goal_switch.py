"""Use headless Chrome to compare all four recorded panels and their deep links."""

import json
import sys
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from playwright.sync_api import sync_playwright


def ready(page, i, h, d):
    """The page publishes a key only after loading a full body file."""
    page.wait_for_function(
        "key=>document.querySelector('#player').dataset.ready===key", arg=f"{i}/{h}/{d}"
    )
    assert page.locator("#raw").get_attribute("href").endswith(f"/{i:03}.npz")
    assert page.locator("#matches canvas").count() == 6
    assert page.locator(".robot canvas").evaluate_all("""nodes=>nodes.every(c=>{
       const pixels=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
       return new Set(new Uint32Array(pixels.buffer)).size>100;
    })""")


def check_movie(page):
    """Seek each chapter of the real H.264 file and check the recorded duration."""
    data = json.loads(Path("results/foot-goal/film.json").read_bytes())
    assert page.locator("#comparison-movie").get_attribute("href") == data["movie"]
    page.evaluate("""() => {
        const v=document.createElement("video");
        v.muted=true;
        v.id="verify-movie";
        v.src=document.querySelector("#comparison-movie").href;
        document.body.append(v);
    }""")
    page.wait_for_function("document.querySelector('video').readyState>=2", timeout=60000)
    player = page.locator("#verify-movie")
    assert abs(player.evaluate("v=>v.duration") - data["frames"] / data["fps"]) < 0.002
    for ch in data["chapters"]:
        t = (ch["start"] + ch["end"]) / 2000
        player.evaluate("(v,t)=>{v.currentTime=t;}", t)
        page.wait_for_function(
            """t=>{
            const v=document.querySelector('video');
            return !v.seeking && v.readyState>=2 && Math.abs(v.currentTime-t)<.03;
        }""",
            arg=t,
        )
    player.evaluate("v=>v.play()")
    page.wait_for_function("t=>document.querySelector('video').currentTime>t", arg=t + 0.15)
    player.evaluate("v=>{v.pause();v.remove();}")
    print("Played the silent comparison and sought every chapter")


def check(url):
    Path("artifacts").mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1300, "height": 1090})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        with page.expect_response(lambda r: "/poses/switch.json" in r.url) as received:
            page.goto(url.rstrip("/") + "/goal-switch.html")
        data = received.value.json()
        i = data["example"]
        ready(page, i, 0, 1)
        assert page.locator("#start option").count() == len(data["rows"])
        # Before stepping the two targets must have exactly the same initial world pose.
        assert len(set(page.locator(".robot strong").all_text_contents())) == 1
        page.locator("#play").click()
        page.wait_for_function("()=>Number(document.querySelector('#track').value)>2")
        page.locator("#play").click()
        page.locator("#track").fill(str(data["limit"] // 2))
        page.screenshot(path="artifacts/goal-switch.png", full_page=True)
        page.locator("#player").screenshot(path="artifacts/goal-switch-screen.png")
        check_movie(page)
        for h in range(2):
            for d in (1, 2):
                page.locator("#history").select_option(str(h))
                page.locator("#dose").select_option(str(d))
                ready(page, i, h, d)
                page.locator("#track").fill(str(data["limit"]))
                page.locator("#rewind").click()
                assert len(set(page.locator(".robot strong").all_text_contents())) == 1
        page.locator("#start").select_option("0")
        page.locator("#camera").select_option("angle")
        ready(page, 0, 1, 2)
        page.reload()
        ready(page, 0, 1, 2)
        assert page.locator("#camera").input_value() == "angle"
        page.locator("#typical").click()
        ready(page, i, 1, 1)
        for width in (1024, 768, 730, 390, 320):
            page.set_viewport_size({"width": width, "height": 880})
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"), width
            if width == 390:
                page.screenshot(path="artifacts/goal-switch-mobile.png", full_page=True)
        assert not errors, errors
        print(
            "Verified",
            len(data["rows"]),
            "body options, example",
            i,
            "both targets, both histories and doses, seeking, deep links and six widths.",
        )
        browser.close()


if __name__ == "__main__":
    if len(sys.argv) > 1:
        check(sys.argv[1])
    else:
        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory="docs")
        ) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                check(f"http://127.0.0.1:{server.server_port}")
            finally:
                server.shutdown()
