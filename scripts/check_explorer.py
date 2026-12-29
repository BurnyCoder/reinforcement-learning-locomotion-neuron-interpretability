"""Exercise the published goal diagnostic against its own source data in Chrome.

Run with uv run --isolated --no-project --with playwright python scripts/check_explorer.py [URL].
The remote site is static. The live feed is available only on the local dashboard.
"""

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
        with page.expect_response(lambda r: r.url.endswith("/data.json")) as expected:
            page.goto(url, wait_until="domcontentloaded")
        data = expected.value.json()
        page.locator("#response").wait_for(timeout=5500)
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
