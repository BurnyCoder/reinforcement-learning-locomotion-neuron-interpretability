"""Verify archival retention and publication links in a full Git checkout.

Run after 'run.py report'. This checks the working tree against the pre-audit
commit, including the numeric values in the viewer. No policy is loaded.
"""

import json
import re
import subprocess
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

BASE = "76431cd118294ffd0476317aa68fb13922060a46"
LINK = re.compile(r'(?:\]\(|(?:href|src)="|#link\(")([^)\s"<>]+)')


def original(path):
    return subprocess.check_output(["git", "show", f"{BASE}:{path}"]).decode("utf-8")


def retained(before, now):
    """Allow annotations but keep every existing record and the original array order."""
    if isinstance(before, dict):
        assert before.keys() <= now.keys()
        for key, value in before.items():
            retained(value, now[key])
    elif isinstance(before, list):
        for a, b in zip(before, now, strict=True):
            retained(a, b)
    else:
        assert before == now


@cache
def anchors(page):
    """Index explicit anchors and the simple heading slugs used by these publications."""
    text = page.read_text(encoding="utf-8")
    headings = re.findall(r"^#{1,6} (.*)", text, re.MULTILINE)
    return {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings} | set(
        re.findall(r'id="([^"]+)"', text)
    )


def local_links(files):
    """Skip old reviews, external destinations and the model card's Hub-only templates."""
    count = 0
    for path in files:
        if path.suffix not in {".md", ".html", ".typ"} or path.parent == Path("src/hub"):
            continue
        if path.parent == Path("reports/reviews") and not (
            path.stem.startswith("cpu-") or path.stem.endswith("-evidence")
        ):
            continue
        for url in LINK.findall(path.read_text(encoding="utf-8")):
            parts = urlsplit(url)
            if parts.scheme or url.startswith("$"):
                continue
            target = path.parent / unquote(parts.path) if parts.path else path
            assert target.exists(), (path, url)
            if parts.fragment and target.suffix in {".md", ".html"}:
                assert unquote(parts.fragment) in anchors(target), (path, url)
            count += 1
    return count


def main():
    """Compare release contents rather than assuming a clean build kept all evidence."""
    paths = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")[:-1]
    changed = subprocess.check_output(["git", "diff", "--name-only", BASE, "--", "results"])
    assert all(p.startswith("results/cpu-release/") for p in changed.decode().splitlines())
    assert not subprocess.check_output(["git", "diff", "--name-only", "--diff-filter=D", BASE])
    old = json.loads(original("docs/data.json"))
    old.pop("updated")
    retained(old, json.loads(Path("docs/data.json").read_bytes()))
    for path in ("README.md", "reports/findings.typ", "reports/summary.md"):
        before, now = original(path), Path(path).read_text(encoding="utf-8")
        for token in ("#figure(", "#table(", "![", "| ---"):
            assert now.count(token) >= before.count(token), (path, token)
    print(
        "Retained published values and assets. Local references checked:", local_links(map(Path, paths))
    )


if __name__ == "__main__":
    main()
