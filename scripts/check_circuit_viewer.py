"""Check the real controls, timing and browser link state against the independent replay index."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def verify(url):
    """Run on either localhost or GitHub Pages with the same locally verified reference files."""
    data = json.loads(Path("docs/ars-replay.json").read_bytes())
    movie = json.loads(Path("results/ars-circuit/movie.json").read_bytes())
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1300, "height": 1200})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.set_default_timeout(60000)
        page.goto(url.rstrip("/") + "/ars-replay.html")
        page.locator("#player[aria-busy=false]").wait_for()
        assert page.locator("#pick option").count() == data["visits"]
        assert int(page.locator("#pick").input_value()) == data["selected"]
        for cmd, panel in zip(movie["commands"], page.locator(".tile").all(), strict=True):
            assert f"{cmd:+.3f}" in panel.inner_text()
        # Compare every filmed jump with the indexed pose. Moving away clears the selection.
        for car, track in enumerate(data["cases"][data["selected"]]["tracks"]):
            for step in track["turns"]:
                page.select_option("#turn", f"{car}/{step}")
                assert int(page.locator("#track").input_value()) == step
                assert page.locator("#turn").input_value() == f"{car}/{step}"
        page.locator("#rewind").click()
        assert page.locator("#turn").input_value() == ""
        # The link between the two visits must be reversible.
        page.locator("#other").click()
        assert int(page.locator("#pick").input_value()) == data["selected"] ^ 1
        page.locator("#other").click()
        page.locator("#jumps button").nth(1).click()
        assert int(page.locator("#track").input_value()) == movie["steps"][1]
        assert page.locator(".tile").nth(1).inner_text().find("Arrived") >= 0
        assert page.locator(".tile").nth(3).inner_text().find("Running") >= 0
        for w in [1300, 1024, 768, 600, 390, 320]:
            page.set_viewport_size({"width": w, "height": 1140})
            page.wait_for_function(
                "() => document.documentElement.scrollWidth <= innerWidth+1", timeout=3500
            )
            if w in (1300, 390):
                page.screenshot(path=f"artifacts/car-view-{w}.png")
        page.locator("#miss").click()
        page.locator("#jumps button").last.click()
        assert "Time limit" in page.locator(".tile").last.inner_text()
        url_timeout = page.url
        page.locator("#reverse").click()
        assert data["cases"][int(page.locator("#pick").input_value())]["difference"] < 0
        page.locator("#rewind").click()
        page.locator("#play").click()
        page.wait_for_function("()=>Number(document.querySelector('#track').value)>0")
        page.locator("#play").click()
        page.locator("#typical").click()
        assert int(page.locator("#track").input_value()) == 0
        page.locator("#dots").click(position={"x": 69, "y": 100})
        assert data["cases"][int(page.locator("#pick").input_value())]["difference"] < 0
        page.goto(url_timeout)
        page.reload()
        page.locator("#player[aria-busy=false]").wait_for()
        pick = int(page.locator("#pick").input_value())
        assert not data["cases"][pick]["tracks"][3]["hit"]
        # The displayed action is always the next one, never an action after arrival.
        assert page.evaluate("""() => meta.cases.every((a,k)=>{
          selected=k;
          return a.tracks.every((tr,i)=>{
            const reversals=[];
            let last=0;
            for(let t=0;t<tr.n;t++){
              const dir=Math.sign(frame(i,t+1).x-frame(i,t).x);
              if(dir && last && dir!==last)reversals.push(t);
              if(dir)last=dir;
            }
            return reversals.join()===tr.turns.join() && frame(i,tr.n).u===null &&
            (frame(i,tr.n).stop==="Arrived")===tr.hit &&
            frame(i,0).x===frame(0,0).x && frame(i,0).v===frame(0,0).v;
          });
        })""")
        assert not errors, errors
        print("Verified", data["visits"], "four-car comparisons, six widths and linked controls")
        browser.close()


if __name__ == "__main__":
    verify(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18436")
