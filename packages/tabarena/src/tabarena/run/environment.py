"""The identity of the environment a run executes in: its installed packages and the code of its checkouts.

A work batch carries both hashes, and a worker that computes other values refuses to run its items.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import site
import subprocess
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlparse


def _installed() -> list[importlib.metadata.Distribution]:
    """The distributions in the interpreter's site folders.

    ``sys.path`` is not read, because imports change it: Ray, for one, adds a folder with the packages it ships, and a
    process that imported Ray would then see another environment than one that did not.
    """
    folders = list(site.getsitepackages())
    if site.ENABLE_USER_SITE:
        folders.append(site.getusersitepackages())
    return [dist for dist in importlib.metadata.distributions(path=folders) if dist.name]


@cache
def lock_hash() -> str:
    """A hash of every installed distribution with its version."""
    pins = sorted({f"{dist.name.lower()}=={dist.version}" for dist in _installed()})
    return hashlib.sha256("\n".join(pins).encode()).hexdigest()[:16]


def _git(folder: Path, *args: str) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, timeout=30, check=True)  # noqa: S603, S607
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout


def _difference(folder: Path) -> bytes:
    """What a checkout holds beyond its commit: the diff of its tracked files and the content of its new files."""
    root = (_git(folder, "rev-parse", "--show-toplevel") or "").strip()
    parts = [(_git(folder, "diff", "HEAD") or "").encode()]
    for name in sorted((_git(folder, "ls-files", "--others", "--exclude-standard", "--full-name") or "").splitlines()):
        try:
            parts.append(name.encode() + b"\0" + (Path(root) / name).read_bytes())
        except OSError:
            continue
    return b"\0".join(parts).strip(b"\0")


@cache
def code_shas() -> dict[str, str]:
    """The git commit of each distribution that is installed from a checkout.

    A checkout that differs from its commit, in tracked or in new files, gets the commit, a ``+`` and a hash of the difference,
    so two workers with other uncommitted changes do not compare equal.
    """
    shas: dict[str, str] = {}
    for dist in _installed():
        try:
            origin = json.loads(dist.read_text("direct_url.json") or "{}")
        except ValueError:
            continue
        if not origin.get("dir_info", {}).get("editable"):
            continue
        folder = Path(unquote(urlparse(origin.get("url", "")).path))
        head = _git(folder, "rev-parse", "HEAD")
        if head is None:
            continue
        sha = head.strip()
        difference = _difference(folder)
        if difference:
            sha += "+" + hashlib.sha256(difference).hexdigest()[:8]
        shas[dist.name.lower()] = sha
    return dict(sorted(shas.items()))


def code_sha() -> str:
    """One hash over :func:`code_shas`; empty when no distribution is installed from a checkout."""
    shas = code_shas()
    if not shas:
        return ""
    return hashlib.sha256(json.dumps(shas, sort_keys=True).encode()).hexdigest()[:16]
