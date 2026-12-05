"""A study: packed apart from the board, uploaded beside it, read by a store of its own."""

from __future__ import annotations

import shutil

import pytest

from tabarena.store import PackError, ResultStore, UploadRef, VerificationError, layout, pack, upload, write_references
from tabarena.store.cli import main
from tabarena.store.folder import folder_bucket

from .helpers import ARENA, RELEASE, run


@pytest.fixture
def mixed(toys):
    """ToySystem on one split: the item of the board, and the same config under two more seeds in a study."""
    run(toys, "ToySystem", "toy_binary")
    for replicate in (1, 2):
        run(toys, "ToySystem", "toy_binary", seed_replicate=replicate, study_name="seeds")
    write_references(RELEASE, toys / "bucket", datasets=["toy_binary"])
    return toys


def test_a_folder_with_the_board_and_a_study_is_packed_one_at_a_time(mixed):
    items = mixed / "items" / "ToySystem"
    with pytest.raises(PackError, match="records of the board, the study seeds"):
        pack(items, mixed / "both")
    board = pack(items, mixed / "packed-board", study="")
    study = pack(items, mixed / "packed-study", study="seeds")
    assert (board["study"], board["records"]) == ("", 1)
    assert (study["study"], study["records"]) == ("seeds", 2)


def test_a_study_is_uploaded_beside_the_board_and_never_as_its_live_upload(mixed):
    items = mixed / "items" / "ToySystem"
    pack(items, mixed / "packed-board", study="")
    pack(items, mixed / "packed-study", study="seeds")
    bucket = folder_bucket(mixed / "bucket")
    first = upload(mixed / "packed-board", arena=ARENA, method="ToySystem", bucket=bucket)
    second = upload(mixed / "packed-study", arena=ARENA, method="ToySystem", bucket=bucket)

    assert second.arena == layout.study_arena(ARENA, "seeds") == f"{ARENA}.study/seeds"
    assert second.prefix.startswith(f"artifacts/{ARENA}.study/seeds/ToySystem/")
    store = ResultStore(mixed / "bucket", ARENA)
    assert store.live("ToySystem") == first
    assert set(store.records("ToySystem").seed_replicate) == {0}

    seeds = store.of_study("seeds")
    assert seeds.live("ToySystem") == second
    assert set(seeds.records("ToySystem").seed_replicate) == {1, 2}
    record = seeds.record(method="ToySystem", config=0, dataset="toy_binary", repeat=0, fold=0, seed_replicate=2)
    assert record.item.study == "seeds"
    seeds.verify(record)
    assert seeds.of_study("").live("ToySystem") == first
    with pytest.raises(FileNotFoundError):
        store.of_study("other").live("ToySystem")
    with pytest.raises(ValueError, match="is the key of a study"):
        ResultStore(mixed / "bucket", second.arena)


def test_a_study_laid_where_the_board_results_are_is_refused_by_the_reader(mixed):
    pack(mixed / "items" / "ToySystem", mixed / "packed-study", study="seeds")
    wrong = UploadRef.new(ARENA, "ToySystem")
    shutil.copytree(mixed / "packed-study", mixed / "bucket" / wrong.prefix)
    store = ResultStore(mixed / "bucket", ARENA)
    with pytest.raises(VerificationError, match="results of the study seeds and is kept with those of the board"):
        store.records("ToySystem", upload=wrong.upload)


def test_the_commands_name_the_study_of_an_upload(mixed, capsys):
    items, packed, root = str(mixed / "items" / "ToySystem"), str(mixed / "packed-study"), str(mixed / "bucket")
    assert main(["pack", "--items", items, "--out", packed, "--study", "seeds"]) == 0
    assert "ToySystem in the study seeds: 2 records" in capsys.readouterr().out
    send = ["upload", "--run", packed, "--arena", ARENA, "--method", "ToySystem", "--root", root]
    assert main(send) == 0
    assert f"{root}/artifacts/{ARENA}.study/seeds/ToySystem/<new upload id>" in capsys.readouterr().out
    assert main([*send, "--no-dry-run"]) == 0
    assert "is the live upload of the study seeds of ToySystem" in capsys.readouterr().out
    verify = ["verify", "--arena", ARENA, "--method", "ToySystem", "--root", root, "--study", "seeds"]
    assert main(verify) == 0
    assert "2 of 2 records of ToySystem hold against the reference" in capsys.readouterr().out
    assert main(["pack", "--items", items, "--out", str(mixed / "packed-board"), "--study", ""]) == 0
    assert "ToySystem: 1 records" in capsys.readouterr().out
