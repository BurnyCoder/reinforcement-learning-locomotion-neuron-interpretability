"""Check the Qwen evidence on a real browser against the original request bodies.

Run from the root with a local dashboard URL or the published Pages root.
https://playwright.dev/python/docs/api/class-locator
"""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def verify(page, key, i, tree):
    """Match the prompt verbatim, allowing for the omitted response label in the table."""
    page.wait_for_function(
        "id=>document.getElementById('evidence-table')?.dataset.ready===id",
        arg=f"{key}.{i}",
        timeout=20000,
    )
    root = Path("results") if key == "ant-sb3" else Path("results/transfer")
    msg = json.loads((root / key / f"language/write/{i:04d}.json").read_bytes())
    lines = msg["request"]["messages"][0]["content"].splitlines()[1:-1]
    obs = [dict(word.split("=") for word in line.split()) for line in lines]
    field = page.locator("#evidence-input")
    for x in [field.input_value(), "0", str(len(obs[0]) - 2)]:
        field.select_option(x)
        name = list(obs[0])[int(x)]
        for label, col in [(name, 2), ("response", 3)]:
            printed = page.locator(f"#evidence-table tbody td:nth-child({col})").all_text_contents()
            assert printed == [o[label] for o in obs], (key, i, name, printed)
    assert page.locator("#evidence-table tbody td:nth-child(4)").count() == (12 if tree else 0)
    assert (
        page.locator("#evidence-prediction").inner_text()
        == json.loads(msg["text"])["prediction"].strip()
    )
    assert page.locator("#field-source").get_attribute("href").endswith(f"/{i:04d}.json")


def check(url):
    """Deep links, responsive sizes, policy changes, a tied target and a rotated target."""
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True, args=["--disable-gpu"])
        page = browser.new_page(viewport={"width": 1200, "height": 1024})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        cases = [("ant-sb3", 421, True), ("pointmass", 3, False), ("car-ars", 8, True)]
        if Path("docs/qwen-hopper.json").exists():
            cases.insert(1, ("hopper", 428, False))
        if Path("docs/qwen-walker.json").exists():
            cases.insert(1, ("walker", 7, True))
        for key, i, tree in cases:
            page.goto(
                f"{url.rstrip('/')}/?example={key}.{i}#rule-fields", wait_until="domcontentloaded"
            )
            verify(page, key, i, tree)
            if not tree:
                assert "constant" in page.locator("#evidence-status").inner_text().lower()
                assert "full recordings" in page.locator("#evidence-status").inner_text()
            if key == "hopper":
                assert "6 to 12" in page.locator("#evidence-status").inner_text()
                assert page.locator("#evidence-timing").is_visible()
            for width in [320, 375, 540, 768, 1200]:
                page.set_viewport_size({"width": width, "height": 920})
                assert page.locator("#field-evidence").evaluate(
                    "el=>el.scrollWidth<=el.clientWidth+1"
                ), width
            if key == "ant-sb3":
                Path("artifacts").mkdir(exist_ok=True)
                page.locator("#field-evidence").screenshot(path="artifacts/field-evidence.png")
        page.locator("#field-basis").select_option("rotated")
        verify(page, "car-ars", 24, False)
        page.locator("#field-policy").select_option("swimmer")
        page.locator("#field-basis").select_option("native")
        verify(page, "swimmer", 0, True)
        assert not errors, errors
        print(
            f"Verified {len(cases) + 2} prompts, numeric precision, field changes, native and rotated targets, ties and five widths."
        )
        browser.close()


if __name__ == "__main__":
    check(sys.argv[1])
