"""Download raw files reproducibly: pinned URL -> data/raw/<source>/<name>, sha256 in a manifest.

Rules (honest-numbers.md, decision D4):
- Raw files are immutable once downloaded; a re-run with the same pinned URL is a cache hit.
- Every file gets a sha256 recorded in data/snapshots/<snapshot>/MANIFEST.json (the only data
  artefact committed to git), so anyone can verify they hold the same bytes we used.
- We send a generic User-Agent; no personal details go to third-party servers.
  (SEC EDGAR is the exception: it *requires* a contact User-Agent, taken from the
  SEC_USER_AGENT env var the user sets themselves; see edgar code, not this module.)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RAW = DATA / "raw"
SNAPSHOTS = DATA / "snapshots"
GENERIC_UA = "quantlab-research/0.1 (+https://github.com/Thaibaogoanh/quantlab)"


@dataclass(frozen=True)
class RawFile:
    source: str
    name: str
    url: str

    @property
    def path(self) -> Path:
        return RAW / self.source / self.name


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(rf: RawFile, *, timeout: float = 120.0, force: bool = False) -> Path:
    """Download to a temp name then rename atomically, so a crash never leaves a half file."""
    if rf.path.exists() and not force:
        return rf.path
    rf.path.parent.mkdir(parents=True, exist_ok=True)
    tmp = rf.path.with_suffix(rf.path.suffix + ".part")
    with requests.get(
        rf.url, headers={"User-Agent": GENERIC_UA}, timeout=timeout, stream=True
    ) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    os.replace(tmp, rf.path)
    return rf.path


def write_manifest(snapshot: str, files: list[RawFile], extra: dict | None = None) -> Path:
    """Record url + sha256 + size of every raw file of a snapshot. Merges with an existing one."""
    out = SNAPSHOTS / snapshot / "MANIFEST.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    old = json.loads(out.read_text("utf-8")) if out.exists() else {"files": {}}
    manifest = json.loads(json.dumps(old))
    manifest["snapshot"] = snapshot
    for rf in files:
        manifest["files"][f"{rf.source}/{rf.name}"] = {
            "url": rf.url,
            "sha256": sha256_file(rf.path),
            "bytes": rf.path.stat().st_size,
        }
    if extra:
        manifest.setdefault("meta", {}).update(extra)
    # idempotent: rewrite (and bump the timestamp) only when content changed, so re-running a
    # stage on the same bytes leaves the git tree clean and provenance stays reproducible
    strip = lambda m: {k: v for k, v in m.items() if k != "updated_utc"}  # noqa: E731
    if strip(manifest) != strip(old):
        manifest["updated_utc"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8", newline="\n")
    return out


def verify_manifest(snapshot: str) -> list[str]:
    """Return the list of files whose bytes differ from the manifest (empty list = all good)."""
    manifest = json.loads((SNAPSHOTS / snapshot / "MANIFEST.json").read_text("utf-8"))
    bad = []
    for key, meta in manifest["files"].items():
        p = RAW / key
        if not p.exists() or sha256_file(p) != meta["sha256"]:
            bad.append(key)
    return bad
