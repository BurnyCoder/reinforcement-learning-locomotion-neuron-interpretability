"""Fetch complete phase trajectories, or publish them to the two project archives."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locomotion.runtime import COUNT, log, read, save_json
from publication.traces import DATA, KEYS, PHASES, REPO, TAG, pack, restore

CACHE = Path("artifacts/archives")


def _gh(*args):
    """Use the authenticated CLI without reading account tokens in the study process."""
    return json.loads(subprocess.check_output(["gh", *args], text=True, encoding="utf-8"))


def _remote_sha(client, url):
    """Prefer a reported SHA-256. Stream the public download if the server omits it."""
    head = client.head(url, follow_redirects=False)
    if head.status_code == 404:
        return None
    if head.status_code >= 400:
        head.raise_for_status()
    for name in ("x-linked-etag", "etag"):
        etag = head.headers.get(name, "").strip('"')
        if len(etag) == 64:
            return etag
    digest = hashlib.sha256()
    with client.stream("GET", url, follow_redirects=True) as response:
        response.raise_for_status()
        for block in response.iter_bytes():
            digest.update(block)
    return digest.hexdigest()


def github(archive, receipt, client):
    """Create one named GitHub release containing the signed-off phase bundles."""
    # https://cli.github.com/manual/gh_release_create and /gh_release_upload
    tags = _gh("release", "list", "--repo", REPO, "--json", "tagName", "--limit", "100")
    if not any(r["tagName"] == TAG for r in tags):
        subprocess.run(
            [
                "gh",
                "release",
                "create",
                TAG,
                "--repo",
                REPO,
                "--latest=false",
                "--target",
                "main",
                "--title",
                "Transfer study simulator trajectories",
                "--notes",
                "Raw actor trials. The corresponding phase summary and archive receipt in results/transfer identify each file by SHA-256. Use scripts/traces.py to verify and restore the data.",
            ],
            check=True,
        )

    def asset():
        data = _gh("api", f"repos/{REPO}/releases/tags/{TAG}")
        return next((a for a in data["assets"] if a["name"] == archive.name), None)

    if asset() is None:
        subprocess.run(["gh", "release", "upload", TAG, str(archive), "--repo", REPO], check=True)
    row = asset()
    if not row or row["size"] != receipt["bytes"] or row["browser_download_url"] != receipt["github"]:
        raise ValueError("Missing or incorrect GitHub asset")
    digest = (row.get("digest") or "").removeprefix("sha256:") or _remote_sha(client, receipt["github"])
    if digest != receipt["sha256"]:
        raise ValueError("GitHub checksum mismatch")
    log(f"Verified GitHub {archive.name} {digest}")


def hub(archive, receipt, client):
    """Use the existing project dataset. Explicit filenames prevent unrelated uploads."""
    # https://huggingface.co/docs/huggingface_hub/guides/upload
    url = receipt["hub"]
    sha = _remote_sha(client, url)
    if sha is None:
        subprocess.run(
            [
                "hf",
                "upload",
                DATA,
                str(archive),
                f"archives/{archive.name}",
                "--type",
                "dataset",
                "--commit-message",
                f"Publish archived simulator trials {archive.name}",
            ],
            check=True,
        )
        sha = _remote_sha(client, url + "?download=true")
    if sha != receipt["sha256"]:
        raise ValueError("Hub checksum mismatch")
    log(f"Verified Hub {archive.name} {sha}")


def fetch(folder, client):
    """Use the published addressing and verify before unpacking."""
    data = read(folder / "archive.json")
    records = read(folder / "summary.json")["files"]
    name = f"{folder.parent.name}-{folder.name}-{data['sha256'][:16]}.zip"
    url = f"https://huggingface.co/datasets/{DATA}/resolve/main/archives/{name}"
    if name != data["name"] or url != data["hub"]:
        raise ValueError("Unexpected archive address")
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = CACHE / name
    if not archive.exists():
        tmp = archive.with_suffix(".tmp")
        with client.stream("GET", url, follow_redirects=True) as response, tmp.open("wb") as stream:
            response.raise_for_status()
            for chunk in response.iter_bytes():
                stream.write(chunk)
        tmp.replace(archive)
    restore(archive, folder, data, records)
    log(f"Verified and restored {len(records)} trials in {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("pack", "publish", "fetch"))
    parser.add_argument("key", choices=KEYS)
    parser.add_argument("phase", choices=PHASES, nargs="+")
    args = parser.parse_args()
    with httpx.Client(timeout=120) as client:
        for phase in args.phase:
            folder = Path("results/transfer") / args.key / phase
            if args.action == "fetch":
                fetch(folder, client)
                continue
            archive, receipt = pack(folder, CACHE)
            if receipt["trials"] != COUNT[phase]:
                raise ValueError("Wrong number of trials")
            log(str(receipt))
            if args.action == "publish":
                github(archive, receipt, client)
                hub(archive, receipt, client)
                save_json(folder / "archive.json", receipt)


if __name__ == "__main__":
    main()
