"""Use software-rendered Chrome to verify the released precision caveat and tied replays."""

import json
import sys
from pathlib import Path
from urllib.parse import urljoin

from playwright.sync_api import sync_playwright


def check(url):
    """Verify displayed alternatives against the independent order statistics."""
    data = json.loads(Path("results/cpu-release/holds.json").read_bytes())
    target = json.loads(Path("results/cpu-release/readers.json").read_bytes())["pointmass"]["reader"]
    output = Path("artifacts/cpu-release")
    output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            channel="chrome", args=["--disable-gpu", "--disable-accelerated-video-decode"]
        )
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_navigation_timeout(180000)
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.goto(url, wait_until="domcontentloaded")
        page.wait_for_selector("#transfer-key")
        page.select_option("#transfer-key", "pointmass")
        notice = page.locator("#transfer-reader")
        text = notice.inner_text()
        assert f"{target['identical_numeric_pairs']} of {target['pairs']}" in text, text
        assert f"{target['identical_text_untied']:,}" in text and "calibration failed" in text
        for width in (1280, 390):
            page.set_viewport_size({"width": width, "height": 900})
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            notice.scroll_into_view_if_needed()
            page.screenshot(path=output / f"reader-{width}.png")
        page.select_option("#transfer-key", "walker")
        assert "printed field values" not in notice.inner_text()
        other = browser.new_page()
        other.set_default_navigation_timeout(180000)
        for key, prefix in (("ant-hold", "film"), ("ant-posture", "post")):
            for i, (name, row) in enumerate(data[key]["replicate"].items()):
                example = row["illustration"]
                page.locator(f"#{prefix}-options button").nth(i).click(timeout=90000)
                links = page.locator("#film-example a" if prefix == "film" else "#post-brief a")
                if example["protocol"] == example["published"]:
                    assert not links.count()
                    continue
                assert links.count() == 1
                other.goto(urljoin(url, links.get_attribute("href")), wait_until="domcontentloaded")
                expected = f"ant-{name}/replicate/{example['protocol']}"
                other.wait_for_function(
                    "key=>document.querySelector('#scenes').dataset.ready===key",
                    arg=expected,
                    timeout=90000,
                )
                print("Verified", expected, flush=True)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    check(sys.argv[1].rstrip("/") + "/")
