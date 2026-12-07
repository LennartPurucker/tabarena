"""The contamination tier: the tasks of a release as the probe takes them, and its verdicts as one gate."""

from __future__ import annotations

import numpy as np
import pytest
from data_foundry.release import get_release
from data_foundry.task import Task

from tabarena.certify import CHECKS, Probe, Session, certify, run_check
from tabarena.certify.contamination import plain_tasks, probe_data, probe_release
from tabarena.tools import audit_contamination as audit
from tabarena.tools.audit_system import CheckResult
from tests.tabarena.store.helpers import RELEASE, release

GATE = next(check for check in CHECKS if check.name == "contamination")
PLAIN = ["toy_binary", "toy_multi", "toy_reg"]


@pytest.fixture
def released(tmp_path, monkeypatch):
    """A release of three plain toy tasks and two with a datetime feature."""
    release(tmp_path, monkeypatch, temporal=True)
    return RELEASE


def test_the_probe_runs_on_the_tasks_with_numeric_and_categorical_features_only(released):
    specs = list(get_release(released).tasks())

    assert [spec.name for spec in plain_tasks(specs)] == PLAIN, "a task with a datetime feature is left out"
    assert [spec.name for spec in plain_tasks(specs, ["toy_reg", "toy_binary"])] == ["toy_reg", "toy_binary"]
    with pytest.raises(KeyError, match="toy_time"):
        plain_tasks(specs, ["toy_time"])


def test_a_split_reaches_the_probe_with_the_labels_of_its_test_rows(released):
    task = Task.load("toy_binary", release=released)
    split = task.split(0, 0)

    data = probe_data(task)

    assert (data.name, data.problem_type, data.target_name) == ("toy_binary", "binary", task.info.target)
    assert list(data.X_train.columns) == task.info.features == list(data.X_test.columns)
    assert len(data.X_train) == len(split.train().X) and len(data.X_test) == len(split.positions("test"))
    labels = task.frame(split.positions("test"))[task.info.target]
    assert np.array_equal(data.y_test.to_numpy(), labels.to_numpy())
    assert data.y_test.index.equals(data.X_test.index)

    capped = probe_data(task, max_train_rows=50, max_test_rows=20, seed=3)
    assert (len(capped.X_train), len(capped.y_train), len(capped.X_test), len(capped.y_test)) == (50, 50, 20, 20)
    assert capped.y_test.index.equals(capped.X_test.index)


def _verdicts(**by_dataset: str):
    """An audit that fits nothing and gives each dataset the named verdict."""
    seen = {}

    def run(model, *, datasets, log, **options):
        seen.update(model=model, datasets=[data.name for data in datasets], options=options)
        return [CheckResult(audit.VERDICT_CHECK, data.name, by_dataset[data.name], "order") for data in datasets]

    return run, seen


def test_the_verdicts_of_the_probe_are_one_gate(released, monkeypatch):
    run, seen = _verdicts(toy_binary=audit.PASS, toy_multi=audit.WARN, toy_reg=audit.PASS)
    monkeypatch.setattr(audit, "audit_contamination", run)
    status, detail, note = probe_release("LightGBM", released, n_random_orders=2, max_train_rows=40)
    assert (status, detail["failed"], detail["warned"]) == ("pass", [], ["toy_multi"])
    assert "3 tasks" in note and "toy_multi" in note
    assert detail["left_out"] == ["toy_time", "toy_time_gap"] and detail["release"] == released
    assert (seen["model"], seen["datasets"]) == ("LightGBM", PLAIN)
    assert seen["options"]["n_random_orders"] == 2 and "max_train_rows" not in seen["options"]
    assert seen["options"]["num_gpus"] in (0, 1)

    run, _ = _verdicts(toy_binary=audit.FAIL, toy_reg=audit.PASS)
    monkeypatch.setattr(audit, "audit_contamination", run)
    status, detail, note = probe_release("LightGBM", released, datasets=["toy_binary", "toy_reg"])
    assert (status, detail["failed"]) == ("fail", ["toy_binary"]) and "toy_binary" in note

    run, _ = _verdicts(toy_binary=audit.SKIP, toy_multi=audit.SKIP, toy_reg=audit.SKIP)
    monkeypatch.setattr(audit, "audit_contamination", run)
    status, _, note = probe_release("LightGBM", released)
    assert status == "error" and "no verdict" in note, "a probe that decided nothing passes no gate"


def test_the_gate_is_skipped_without_a_release_and_for_a_method_outside_the_registry(tmp_path, released):
    without = run_check(GATE, Session(Probe("CertifyToy", tmp_path / "a")))
    assert (without.status, without.tier, without.kind) == ("skip", "contamination", "gate")
    assert "release" in without.note

    system = run_check(GATE, Session(Probe("CertifyToy", tmp_path / "b"), release=released))
    assert system.status == "skip" and "registry" in system.note


def test_the_tier_writes_its_gate_into_the_certificate(tmp_path, released):
    certificate = certify(
        "CertifyToy", tier="contamination", work=tmp_path / "work", out=tmp_path / "out", release=released
    )

    assert certificate.tiers() == ["contamination"]
    assert certificate.gates("contamination") == {"contamination": "skip"}
    assert certificate.probe["release"] == released
    assert not certificate.passed("fast")
    with pytest.raises(ValueError, match="contamination"):
        certify("CertifyToy", tier="everything", write=False)


@pytest.mark.models
def test_the_probe_fits_a_model_of_the_registry_on_the_tasks_of_a_release(released):
    pytest.importorskip("lightgbm")

    status, detail, note = probe_release("LightGBM", released, log=lambda line: None, n_random_orders=2, confirm=False)

    assert set(detail["verdicts"]) == set(PLAIN), "every plain task was fitted under its column orders"
    assert status == "error" and "calibrates" in note, "three tasks are too few for the probe to calibrate"
