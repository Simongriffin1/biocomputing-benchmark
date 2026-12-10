"""Download the DishBrain data from OSF into data/raw.

Usage:
    python -m dishbench.download            # core files (~540 MB)
    python -m dishbench.download --feedback # also the feedback-condition files (~660 MB more)

The data are licensed CC BY-NC-ND 4.0 by Cortical Labs (see data/raw/license.txt),
so this repository never stores or redistributes them: everyone downloads from OSF.
Each file is checked against the size and SHA-256 that OSF reports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

from .config import CORE_FILES, FEEDBACK_FILES, OSF_API, RAW

USER_AGENT = "dishbench-pipeline/0.1"


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)


def list_osf_files(url: str = OSF_API) -> dict[str, dict]:
    """Return {filename: {download, size, sha256}} for every file in the OSF node."""
    out: dict[str, dict] = {}
    while url:
        page = _get_json(url)
        for item in page["data"]:
            attrs = item["attributes"]
            if attrs["kind"] == "folder":
                out.update(list_osf_files(item["relationships"]["files"]["links"]["related"]["href"]))
            else:
                out[attrs["name"]] = {
                    "download": item["links"]["download"],
                    "size": attrs.get("size"),
                    "sha256": (attrs.get("extra") or {}).get("hashes", {}).get("sha256"),
                }
        url = page["links"].get("next")
    return out


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, meta: dict, dest_dir: Path) -> Path:
    dest = dest_dir / name
    if dest.exists() and dest.stat().st_size == meta["size"] and (
        not meta["sha256"] or _sha256(dest) == meta["sha256"]
    ):
        print(f"  ok (cached) {name}")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(meta["download"], headers={"User-Agent": USER_AGENT})
    print(f"  downloading {name} ({meta['size'] / 1e6:.1f} MB)")
    with urllib.request.urlopen(req, timeout=600) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 20):
            fh.write(chunk)
    if tmp.stat().st_size != meta["size"]:
        raise RuntimeError(f"{name}: size {tmp.stat().st_size} != expected {meta['size']}")
    if meta["sha256"] and _sha256(tmp) != meta["sha256"]:
        raise RuntimeError(f"{name}: SHA-256 mismatch")
    tmp.replace(dest)
    return dest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feedback", action="store_true", help="also download feedback-condition files")
    ap.add_argument("--dest", type=Path, default=RAW)
    args = ap.parse_args(argv)

    wanted = dict(CORE_FILES)
    if args.feedback:
        wanted.update(FEEDBACK_FILES)

    args.dest.mkdir(parents=True, exist_ok=True)
    print(f"Listing OSF node {OSF_API}")
    listing = list_osf_files()
    missing = [n for n in wanted if n not in listing]
    if missing:
        print(f"Files no longer on OSF: {missing}", file=sys.stderr)
        return 1
    for name, expected_size in wanted.items():
        meta = listing[name]
        if meta["size"] != expected_size:
            print(f"  warning: {name} is {meta['size']} bytes on OSF, pipeline expected {expected_size}")
        fetch(name, meta, args.dest)
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
