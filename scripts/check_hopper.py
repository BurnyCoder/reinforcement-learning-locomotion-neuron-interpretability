"""Check the real video, controls and each reading against the saved trip data."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main(url):
    data = json.loads(Path("results/hopper-hold/summary.json").read_bytes())
    movie = json.loads(Path("results/hopper-hold/movie.json").read_bytes())
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1200, "height": 920})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url.rstrip("/") + "/#hopper-film", wait_until="domcontentloaded")
        page.locator("#hopper-film").wait_for(state="visible", timeout=90000)
        player = page.locator("#hopper-video")
        page.wait_for_function(
            "()=>document.getElementById('hopper-video').readyState>=1", timeout=90000
        )
        assert abs(player.evaluate("v=>v.duration") - movie["seconds"]) < 0.02
        player.evaluate("v=>v.play()")
        page.wait_for_function("()=>document.getElementById('hopper-video').currentTime>.08")
        player.evaluate("v=>v.pause()")
        assert int(page.locator("#hopper-start").input_value()) == movie["start"]
        assert page.locator("#hopper-unit").input_value() == "1"
        for k in (0, 1):
            page.locator("#hopper-unit").select_option(str(k))
            labels = ["original", f"peer-{k}", f"dense-{k}", f"target-{k}"]
            for i in range(data["n"]):
                page.locator("#hopper-start").select_option(str(i))
                expected = [data["per_start"][name][i] for name in labels]
                screen = page.locator("#hopper-table strong").all_text_contents()
                for val, x in zip(expected, screen, strict=True):
                    assert abs(val - float(x.replace("−", "-"))) < 0.00051
        for width in [320, 375, 576, 768, 1280]:
            page.set_viewport_size({"width": width, "height": 890})
            assert page.locator("#hopper-film").evaluate("el=>el.scrollWidth<=el.clientWidth+1")
        assert not errors, errors
        print(
            "Checked playback and every start for both candidates on the deployed table, plus five widths."
        )
        browser.close()


if __name__ == "__main__":
    main(sys.argv[1])
