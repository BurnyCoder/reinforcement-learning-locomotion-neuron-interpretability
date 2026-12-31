"""Exercise the published goal diagnostic against its own source data in Chrome.

Run with uv run --isolated --no-project --with playwright python scripts/check_explorer.py [URL].
The remote site is static. The live feed is available only on the local dashboard.
"""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    """Check all six time points and both screen sizes without evaluating a policy."""
    url = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:18436/"
    Path("artifacts").mkdir(exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page()
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        # Compare what the visitor sees to the published source file, as in check_films.
        # Chrome can evict a large response from the inspector before we can read it.
        data = json.loads(Path("docs/data.json").read_bytes())
        page.goto(url, wait_until="domcontentloaded")
        page.locator("#response").wait_for(timeout=5500)
        if panel := data.get("language", {}).get("panel"):
            for basis, offset in (("native", 0), ("rotated", len(data["inventory"]))):
                page.select_option("#reader-basis", basis)
                for i in (0, len(data["inventory"]) - 1):
                    page.select_option("#reader-unit", str(i))
                    target = i + offset
                    for j, letter in enumerate(panel["answers"][target]):
                        page.locator("#reader-questions button").nth(j).click()
                        assert page.locator("#reader-choice").text_content() == letter
                        assert page.locator("#reader-truth").text_content() == panel["key"][target][j]
                        assert page.locator("#reader-absent").text_content() == panel["absent"][j]
                        assert panel["obs"][j][0][0] in page.locator("#reader-fields").text_content()
                        assert f"/{target:04d}/" in page.locator("#reader-raw").get_attribute("href")
            page.select_option("#reader-basis", "native")
            page.select_option("#reader-unit", "0")
            page.locator("#reader-questions button").first.click()
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#reader").screenshot(path=f"artifacts/reader-{width}.png")
        else:
            assert not page.locator("#reader").is_visible()
        if any(v.get("primary") for v in data.get("transfer", [])):
            active = [v for v in data["transfer"] if v.get("primary")]
            for kind in ("depth2", "symbolic", "linear", "depth4", "depth3"):
                page.select_option("#policy-family", kind)
                key = "primary" if kind == "depth3" else "secondary"
                for v in active:
                    metric = v[key] if key == "primary" else v[key][kind]
                    text = page.locator("#policy-" + v["key"]).inner_text()
                    assert all(
                        f"{x:+.5f}" in text or abs(x) < 0.000005
                        for x in (metric["delta"], *metric["ci"])
                    )
                assert page.locator("#policy-plot svg").count() == len(active) + 1
                assert page.locator("#policy-ant").is_visible()
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#policies").screenshot(path=f"artifacts/policies-{width}.png")
        if data.get("transfer"):
            for index, row in enumerate(data["ledger"]["transfer"]):
                page.select_option("#transfer-key", row["key"])
                assert row["name"] in page.locator("#transfer-title").inner_text()
                assert row["phase"] in page.locator("#transfer-phase").inner_text()
                detail = data["transfer"][index]
                if "example" in detail:
                    for unit in (0, row["n"] - 1):
                        page.select_option("#transfer-unit", str(unit))
                        if detail["units"]:
                            assert (
                                page.locator("#transfer-rule").text_content()
                                == detail["units"][unit]["rule"]
                            )
                        assert page.locator("#transfer-plot svg").count() == 1
                        page.locator("#transfer-step").fill(str(len(detail["example"]["frame"]) - 1))
                        # The UI groups thousands in en-US, including Walker's final frame.
                        expected_frame = detail["example"]["frame"][-1]
                        assert page.locator("#transfer-decision").inner_text() == f"{expected_frame:,}"
                        if detail.get("motion"):
                            current = detail["example"]["frame"][-1]
                            assert page.locator("#transfer-motion svg").count() == 1
                            for arm, trip in detail["motion"].items():
                                mark = page.locator(f'#transfer-motion [data-arm="{arm}"]')
                                if current > trip["frame"][-1]:
                                    assert not mark.count()
                                    continue
                                assert int(mark.get_attribute("data-frame")) == current
                                point = trip["xy"][trip["frame"].index(current)]
                                assert float(mark.get_attribute("data-x")) == point[0]
                            assert "Commands" in page.locator("#transfer-raw").text_content()
                            page.locator("#transfer-play").click()
                            page.wait_for_function(
                                "()=>Number(document.querySelector('#transfer-step').value) < "
                                "Number(document.querySelector('#transfer-step').max)"
                            )
                            page.locator("#transfer-play").click()
                            assert "Play" in page.locator("#transfer-play").inner_text()
            page.select_option("#transfer-key", data["ledger"]["transfer"][0]["key"])
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#transfer").screenshot(path=f"artifacts/transfer-{width}.png")
        if "rules" in data:
            rules = data["rules"]
            assert page.locator("#fit-summary").is_visible()
            select = page.locator("#rotation")
            for number in range(rules["rotations"]):
                select.fill(str(number))
                for layer, scores in enumerate(rules["layer_scores"]):
                    actual = page.locator(f"#mix-{layer}").inner_text()
                    assert float(actual) == round(scores[1 + number], 5)
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#fit-summary").screenshot(path=f"artifacts/rules-{width}.png")
        else:
            assert page.locator("#fit-summary").count() == 1
            assert not page.locator("#fit-summary").is_visible()
        if "secondary" in data:
            results = data["secondary"]["audit"]["layer_intervals"]
            for index in ("0", "1", "2", "3", "overall"):
                page.select_option("#sensitivity-layer", index)
                for key, row in results.items():
                    score = row["overall"] if index == "overall" else row["layers"][int(index)]
                    actual = page.locator(f"#alternative-{key}").inner_text()
                    assert all(f"{v:+.5f}" in actual or abs(v) < 0.000005 for v in score)
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#sensitivity").screenshot(path=f"artifacts/sensitivity-{width}.png")
        if data.get("test", {}).get("audit"):
            for phase in ("test", "pilot", "test"):
                page.select_option("#arrival-split", phase)
                assert str(data[phase]["starts"]) in page.locator("#pilot-count").inner_text()
                assert page.locator("#arrival-detail").is_visible() == (phase == "test")
            for step in (0, 1, 50, 1000):
                page.locator("#arrival-step").fill(str(step))
                assert page.locator("#arrival-tally svg").count() == 4
                assert page.locator("#arrival-tally .cursor").count() == 4
                for key, times in data["test"]["audit"]["steps"].items():
                    hits = sum(t <= step for t in times)
                    assert (
                        page.locator("#arrival-" + key).inner_text()
                        == f"{hits} / {data['test']['starts']}"
                    )
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#pilot").screenshot(path=f"artifacts/arrivals-{width}.png")
        if data.get("steering", {}).get("paired_paths"):
            result = data["steering"]
            for i, candidate in enumerate(result["candidates"]):
                page.select_option("#swap-unit", str(i))
                assert ("criteria met" if candidate["supported"] else "criteria unmet") in page.locator(
                    "#swap-outcome"
                ).inner_text()
                for d in (0, 1):
                    page.select_option("#swap-side", str(d))
                    example = result["paired_paths"][d]["candidates"][i]
                    for arm in ("swap", "zero", "mean", "held_zero", "held_mean"):
                        page.select_option("#swap-arm", arm)
                        page.select_option("#swap-draw", "7")
                        example_time = example[arm]["steps"]
                        assert str(example_time) in page.locator("#swap-trip").inner_text()
                        for t in (0, 5, 25):
                            page.locator("#swap-frame").fill(str(t))
                            assert page.locator("#swap-now").inner_text() == str(t)
                            assert page.locator("#swap-map svg").count() == 1
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#causal").screenshot(path=f"artifacts/causal-{width}.png")
        slider = page.locator("#response-decision")
        assert page.evaluate(
            "new Set([...document.querySelectorAll('[id]')].map(e=>e.id)).size === document.querySelectorAll('[id]').length"
        )
        for phase, results in data["response_curves"].items():
            page.select_option("#response-split", phase)
            for i in range(6):
                slider.fill(str(i))
                assert page.locator("#decision-number").inner_text() == str(i)
                for key in ("pulse", "held", "held_minus_pulse"):
                    text = page.locator("#effect-" + key).inner_text()
                    for value in ("mean", "low", "high"):
                        assert f"{results[key][value][i]:.6f}" in text, (phase, i, key, text)
            for width in (1360, 390):
                page.set_viewport_size({"width": width, "height": 920})
                assert page.evaluate("document.documentElement.scrollWidth") == width
                page.locator("#response").screenshot(path=f"artifacts/response-{phase}-{width}.png")
            print(phase, results["starts"], page.locator("#coverage").inner_text())
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    main()
