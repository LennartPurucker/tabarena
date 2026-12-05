from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from typing import TYPE_CHECKING

import pytest

from tabarena.run import record_failure
from tabarena.store import ResultStore, UploadRef, layout, pack, write_references

from .helpers import ARENA, RELEASE, register_toys, release, run

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class Hosted:
    """A small run, packed and laid out as a results bucket in a folder."""

    tmp: Path
    root: Path
    packed: Path
    ref: UploadRef
    manifest: dict

    @property
    def items(self) -> Path:
        return self.tmp / "items"

    def store(self) -> ResultStore:
        return ResultStore(self.root, ARENA)


def host(tmp: Path, method: str, *, name: str = "run") -> Hosted:
    """Pack the items of ``method`` and lay them out as the live upload of a folder bucket."""
    root, packed = tmp / "bucket", tmp / f"packed-{name}"
    manifest = pack(tmp / "items" / method, packed)
    ref = UploadRef.new(ARENA, method)
    shutil.copytree(packed, root / ref.prefix)
    pointer = root / layout.current_key(ARENA, method)
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(json.dumps({"upload": ref.upload, "verified": False}))
    return Hosted(tmp, root, packed, ref, manifest)


@pytest.fixture
def toys(tmp_path, monkeypatch):
    register_toys()
    release(tmp_path, monkeypatch)
    return tmp_path


@pytest.fixture
def hosted(toys) -> Hosted:
    """ToySystem on two datasets: two configs on two folds, a config that failed twice, one that failed once."""
    for fold in (0, 1):
        for config in (0, 1):
            run(toys, "ToySystem", "toy_binary", config=config, fold=fold)
    run(toys, "ToySystem", "toy_reg", config=0)
    run(toys, "ToySystem", "toy_binary", config=2)  # raises: a failed record
    run(toys, "ToySystem", "toy_binary", config=2, attempt=1)
    killed, _ = run(toys, "ToySystem", "toy_reg", config=3, attempt=1)
    first = type(killed)(**{**killed.__dict__, "attempt": 0})
    record_failure(
        first, "preempted", -15, "the node went away", store=toys / "items"
    )  # no fit key, as a launcher writes it
    (toys / "items" / "ToySystem" / first.key / "log.txt").write_text("the node went away\n")
    write_references(RELEASE, toys / "bucket", datasets=["toy_binary", "toy_reg"])
    return host(toys, "ToySystem")
