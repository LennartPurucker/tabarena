"""The settings history of a method: one frozen entry per version, and a check that the last one is current."""

from __future__ import annotations

import dataclasses
import json
from typing import ClassVar

import pytest

from tabarena.method import MethodEntry, register_method
from tabarena.method.history import (
    OPERATIONAL,
    current_version,
    freeze,
    frozen,
    history_file,
    main,
    read_history,
    registry_methods,
    stale,
)
from tabarena.pipeline import Holdout, Pipeline, StratifiedSubsample
from tabarena.run import read_record, run_item
from tests.tabarena.run.helpers import ToySystem, register_toy, toy_env, toy_item, toy_task


def _register(**changes) -> None:
    """Register ``VersionedToy``: the toy system with other settings."""

    class VersionedToy(ToySystem):
        settings: ClassVar = dataclasses.replace(ToySystem.settings, name="VersionedToy", **changes)

    register_method(MethodEntry(name="VersionedToy", cls=VersionedToy, configs=({"folds": 3},)), replace=True)


def test_a_change_to_the_settings_of_a_method_is_a_version_that_has_to_be_frozen(tmp_path):
    _register()
    assert stale("VersionedToy", tmp_path).startswith("VersionedToy has no settings history")
    first = freeze("VersionedToy", today="2026-12-08", folder=tmp_path)
    assert (first.version, first.frozen_on, first.note) == ("1", "2026-12-08", "")
    assert first.frozen["default_config"] == {"folds": 3} and first.frozen["kind"] == "system"
    assert stale("VersionedToy", tmp_path) is None
    assert freeze("VersionedToy", folder=tmp_path) is None  # nothing changed: no new version

    sampled = ToySystem.settings.pipeline.replace(sampler=StratifiedSubsample(max_rows=5_000), validation=Holdout(0.2))
    _register(pipeline=sampled, fit_metric="rmse")
    why = stale("VersionedToy", tmp_path)
    assert "pipeline.sampler.id, pipeline.sampler.params.max_rows" in why and "settings.fit_metric" in why
    assert "changed since version 1" in why and "freeze VersionedToy" in why
    second = freeze("VersionedToy", note="subsamples to 5,000 rows", folder=tmp_path)
    assert (second.version, second.note) == ("2", "subsamples to 5,000 rows")
    assert stale("VersionedToy", tmp_path) is None and current_version("VersionedToy", tmp_path) == "2"

    # the history keeps what the first version was, and its pipeline can be built again
    old, new = read_history("VersionedToy", tmp_path)
    assert old == first and new == second
    assert Pipeline.from_refs(old.pipeline) == ToySystem.settings.pipeline
    assert Pipeline.from_refs(new.pipeline) == sampled
    _register()
    with pytest.raises(ValueError, match="has a version '2' already"):
        freeze("VersionedToy", version="2", folder=tmp_path)


def test_settings_that_only_say_how_a_run_is_carried_out_are_no_new_version(tmp_path):
    _register()
    freeze("VersionedToy", folder=tmp_path)
    _register(warmup_modules=("numpy",), cheap_hyperparameters={"folds": 2}, fork_certified=True, concurrency=4)
    assert stale("VersionedToy", tmp_path) is None
    assert not set(OPERATIONAL) & set(frozen("VersionedToy")["settings"])


def test_an_entry_that_was_edited_and_a_class_that_states_another_version_are_found(tmp_path):
    _register()
    freeze("VersionedToy", folder=tmp_path)
    _register(version="7")
    assert "the class states version '7', its history ends with '1'" in stale("VersionedToy", tmp_path)
    _register()
    file = history_file("VersionedToy", tmp_path)
    content = json.loads(file.read_text())
    content["versions"][0]["frozen"]["settings"]["fit_metric"] = "another"
    file.write_text(json.dumps(content))
    assert "were edited after they were frozen" in stale("VersionedToy", tmp_path)


def test_a_record_states_the_version_the_history_of_its_method_ends_with(tmp_path, monkeypatch):
    register_toy()
    task = toy_task(tmp_path)
    monkeypatch.setattr("tabarena.method.history.FOLDER", tmp_path / "frozen")
    without = run_item(toy_item(task), env=toy_env(tmp_path))
    assert without.item.method_version == ""  # a method nobody froze
    freeze("ToySystem", version="3")
    record = run_item(toy_item(task, fold=1), env=toy_env(tmp_path))
    assert record.status == "ok" and record.item.method_version == "3"
    failed = run_item(toy_item(task, config=2), env=toy_env(tmp_path))
    assert failed.status == "failed" and failed.item.method_version == "3"
    assert read_record(toy_env(tmp_path).item_dir("ToySystem", toy_item(task, fold=1).key)).item.method_version == "3"


@pytest.mark.parametrize("name", registry_methods())
def test_the_history_of_every_registry_method_covers_its_settings(name):
    assert stale(name) is None, stale(name)


def test_the_command_checks_and_freezes(tmp_path, monkeypatch, capsys):
    _register()
    monkeypatch.setattr("tabarena.method.history.FOLDER", tmp_path)
    assert main(["check", "VersionedToy"]) == 1 and "no settings history" in capsys.readouterr().out
    assert main(["freeze", "VersionedToy", "--note", "first"]) == 0
    assert "VersionedToy: version 1 frozen" in capsys.readouterr().out
    assert main(["check", "VersionedToy"]) == 0 and "1 methods cover their settings" in capsys.readouterr().out
    assert read_history("VersionedToy", tmp_path)[0].note == "first"
