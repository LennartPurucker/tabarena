from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from data_foundry.metrics import METRICS
from data_foundry.schema import MetricSpec
from data_foundry.task import Predictions

import tabarena.run.item as item_module
from tabarena.method import MethodEntry, explain_item, register_method, settings_of
from tabarena.pipeline import (
    SYSTEM_PIPELINE,
    FeatureCache,
    FeatureStep,
    FeatureSteps,
    Holdout,
    StratifiedSubsample,
    build_split_entries,
    element,
    pooled_oof,
    ref_of,
)
from tabarena.run import (
    Budget,
    RunEnv,
    RunRecord,
    Seeds,
    WorkBatch,
    ag_pooled,
    build_features,
    item_status,
    labels_hash,
    prepare,
    read_arrays,
    read_heartbeat,
    read_record,
    record_failure,
    recorder as recorder_module,
    rows_hash,
    run_item,
)

from .helpers import TOY_WEIGHTS, WILD, ToySystem, WeightsToy, register_toy, toy_env, toy_frame, toy_item, toy_task


@pytest.fixture(autouse=True)
def _toy():
    register_toy()
    ToySystem.calls.clear()
    ToySystem.warmed_for.clear()


@pytest.mark.parametrize("problem", ["binary", "multiclass", "regression"])
def test_an_item_runs_and_its_record_states_what_happened(tmp_path, problem):
    task = toy_task(tmp_path, problem=problem, n=900)
    item, env = toy_item(task, fold=1), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok" and record.failure is None
    folder = env.item_dir(item.method, item.key)
    assert read_record(folder) == record
    assert RunRecord.model_validate_json((folder / "record.json").read_text()) == record

    split = task.split(0, 1)
    train = split.train()
    assert record.item.model_dump() == {
        "method": "ToySystem", "method_version": "", "config": 0, "dataset": "toy", "fit_key": task.fit_key,
        "repeat": 0, "fold": 1, "seed_replicate": 0, "attempt": 0, "study": "",
    }  # fmt: skip
    assert record.seeds == Seeds.derive(task.seed, 0, 1, 0)
    assert record.pipeline == ToySystem.settings.pipeline.refs()
    data = record.data
    assert (data.n_fit_rows, data.n_test_rows, data.n_features_in) == (600, 300, 3)
    assert data.fit_rows_hash == rows_hash(train.X.index) == data.val_rows_hash
    assert data.train_labels_hash == labels_hash(train.y)
    assert data.test_labels_hash == labels_hash(split.test_scorer().rows["y"])
    assert (data.val_kind, data.oof_coverage, data.rows_dropped, data.uuid) == ("kfold", 1.0, 0, task.spec.uuid)
    assert record.method.n_children == 4 and record.method.child_seeds[0] == record.seeds.model
    assert record.method_reported == {"api_version": "toy-1"}
    assert record.versions.tabarena and record.versions.data_foundry

    arrays = read_arrays(folder)
    assert arrays.pred_test.index.equals(pd.Index(split.positions("test")))
    assert arrays.pred_final is None  # the stored parameters give it back from the raw output
    assert len(arrays.children) == 4
    np.testing.assert_array_equal(
        np.mean([c.values for c in arrays.children], axis=0).astype(np.float32), arrays.pred_test.values
    )
    assert arrays.validation.kind == "kfold" and arrays.fit_rows.equals(train.X.index)
    assert record.predictions.derived == {"pooled": "ag_pooled"}
    assert set(record.predictions.files) == {"test.parquet", "fit.parquet", "children.parquet"}

    scores = split.score(arrays.pred_test)
    assert record.scores.test_error_raw == pytest.approx(scores.test_error)
    assert record.scores.score_fp == task.spec.fingerprints.score
    pooled = pooled_oof(arrays.validation)
    assert record.scores.val_error == pytest.approx(train.scorer.on(np.asarray(pooled.index))(pooled))
    timing = record.timing
    assert timing.fit_s >= timing.parts["model"] > 0 and timing.predict_s > 0
    assert {"warmup", "sampler", "read", "features", "post", "prepare_predict", "save"} <= set(timing.parts)
    assert record.resources.cpus >= 1 and record.resources.peak_memory_gb > 0
    assert record.resources.memory_estimate_gb is None and record.resources.gpu_memory_estimate_gb is None
    assert item_status(item, env.out) == "done"
    assert not list((tmp_path / "scratch").iterdir())


def test_the_record_holds_the_memory_a_method_estimated_for_its_fit(tmp_path):
    register_method(MethodEntry(name="ToyEstimating", cls=ToySystem, configs=({"estimate_gb": 1.5},)), replace=True)
    record = run_item(toy_item(toy_task(tmp_path), method="ToyEstimating"), env=toy_env(tmp_path))
    assert record.status == "ok"
    assert record.resources.memory_estimate_gb == 1.5
    assert record.resources.gpu_memory_estimate_gb is None


def test_a_record_states_the_study_of_its_item(tmp_path):
    task, env = toy_task(tmp_path), toy_env(tmp_path)
    item = toy_item(task, seed_replicate=1, study_name="seeds")
    assert run_item(item, env=env).item.study == "seeds"
    lost = dataclasses.replace(item, attempt=1)
    record_failure(lost, "preempted", -15, "the node went away", store=env.out)
    assert read_record(env.item_dir(lost.method, lost.key)).item.study == "seeds"
    with pytest.raises(ValueError, match="cannot name a study"):
        toy_item(task, study_name="../other")


class SpySplit:
    """A split that logs every call."""

    def __init__(self, split, calls):
        self._split, self._calls = split, calls

    def __getattr__(self, name):
        value = getattr(self._split, name)
        if not callable(value):
            return value

        def logged(*args, **kwargs):
            self._calls.append(name)
            return value(*args, **kwargs)

        return logged


def test_access_order(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    calls: list[str] = ToySystem.calls
    real = item_module.open_split

    def spied(item, env=None):
        opened, split = real(item, env)
        return opened, SpySplit(split, calls)

    monkeypatch.setattr(item_module, "open_split", spied)
    assert run_item(toy_item(task), env=toy_env(tmp_path)).status == "ok"
    assert calls == ["warmup", "train_index", "train", "fit", "test", "score"]
    assert ToySystem.warmed_for == [task.info.problem_type]  # the warm-up is told which kind of task follows


def test_a_method_that_raises_leaves_a_failure_record(tmp_path):
    task = toy_task(tmp_path)
    item, env = toy_item(task, config=2), toy_env(tmp_path)
    record = run_item(item, env=env)
    failure = record.failure
    assert record.status == "failed" and record.scores is None
    assert (failure.exit_cause, failure.stage) == ("exception", "model")
    assert failure.exception["type"] == "builtins.RuntimeError" and "told to fail" in failure.exception["message"]
    assert failure.exception["raised_by"] == "method" and failure.exception["frame"] == "helpers.py:fit"
    assert failure.data_shape == {"rows": 160, "features": 3, "classes": 2, "cells": 480}
    assert failure.budget_use["budget"]["fit_s"] == 60.0 and len(failure.signature) == 12
    assert read_record(env.item_dir(item.method, item.key)) == record
    assert item_status(item, env.out) == "failed"
    again = run_item(dataclasses.replace(item, attempt=1), env=env)
    assert again.failure.signature == failure.signature
    with pytest.raises(RuntimeError, match="told to fail"):
        run_item(dataclasses.replace(item, attempt=2), env=env, on_error="raise")
    assert item_status(dataclasses.replace(item, attempt=2), env.out) == "failed"


def test_a_fit_past_its_deadline_is_a_time_out(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    monkeypatch.setattr("tabarena.run.budget.GRACE_S", 0.0)
    monkeypatch.setattr(recorder_module, "deadline", lambda limit: None if limit is None else 1.1 * limit)
    env = toy_env(tmp_path)
    slow = toy_item(task, config=3, budget=Budget(fit_s=0.05, predict_s=60.0))
    record = run_item(slow, env=env)
    assert record.status == "failed"
    assert (record.failure.exit_cause, record.failure.stage) == ("hard_kill_timeout", "fit")
    assert record.failure.budget_use["charged"]["fit"] > 0.05
    in_time = run_item(toy_item(task, config=3, fold=1, budget=Budget(fit_s=30.0, predict_s=60.0)), env=env)
    assert in_time.status == "ok"
    predict = run_item(toy_item(task, fold=2, budget=Budget(fit_s=30.0, predict_s=1e-6)), env=env)
    assert (predict.failure.exit_cause, predict.failure.stage) == ("predict_timeout", "predict")


@element("test_slow_double", version=1)
@dataclass(frozen=True)
class _SlowDouble(FeatureStep):
    """Doubles column ``a``. Its fit sleeps, so its cache entry stores seconds that reading it does not take."""

    scope: ClassVar = "split"
    cached: ClassVar = True

    def consumes(self, info):
        return ["a"]

    def fit(self, X, info, y=None):
        time.sleep(0.4)

    def transform(self, X, state=None):
        return X * 2


class _CachedToy(ToySystem):
    settings: ClassVar = dataclasses.replace(
        ToySystem.settings,
        name="CachedToy",
        pipeline=dataclasses.replace(SYSTEM_PIPELINE, features=FeatureSteps((("slow", _SlowDouble()),))),
    )


def _cached_toy(tmp_path, folds=(0,)):
    """A task, and a feature cache folder that holds the slow step of ``CachedToy`` for some of its splits."""
    register_method(MethodEntry(name="CachedToy", cls=_CachedToy, configs=({},)), replace=True)
    task, hub = toy_task(tmp_path, n=600), tmp_path / "hub"
    for fold in folds:
        split = task.split(0, fold)
        cache = FeatureCache(None, hub).bound(
            dataset=task.name, data_fp=task.spec.fingerprints.data, fit_key=task.fit_key, repeat=0, fold=fold
        )
        assert len(build_split_entries(_CachedToy.settings.pipeline.features, cache, split.train(), split.test())) == 1
    return task, hub


def _slow_lookup(monkeypatch, seconds: float) -> None:
    lookup = FeatureCache.lookup

    def slow(self, *args, **kwargs):
        time.sleep(seconds)
        return lookup(self, *args, **kwargs)

    monkeypatch.setattr(FeatureCache, "lookup", slow)


def test_a_cache_hit_counts_its_stored_seconds_and_not_the_seconds_of_its_read(tmp_path, monkeypatch):
    task, hub = _cached_toy(tmp_path)
    item = toy_item(task, method="CachedToy")
    computed_env = RunEnv(out=tmp_path / "computed", scratch=tmp_path / "scratch")
    computed = run_item(item, env=computed_env)
    assert computed.status == "ok", computed.failure
    assert computed.timing.feature_cache == {"slow": "off"} and computed.timing.cached_fit_s == 0.0
    assert computed.timing.fit_s == pytest.approx(computed.timing.parts["fit"]) and computed.timing.fit_s >= 0.4

    _slow_lookup(monkeypatch, 0.3)
    env = RunEnv(out=tmp_path / "cached", scratch=tmp_path / "scratch", feature_cache=str(hub))
    beats, fit = [], ToySystem.fit

    def spy(self, train, *, ctx):
        beats.append(read_heartbeat(env.item_dir(item.method, item.key)))
        return fit(self, train, ctx=ctx)

    monkeypatch.setattr(_CachedToy, "fit", spy)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure
    timing = record.timing
    assert timing.feature_cache == {"slow": "hit"}
    assert timing.parts["feature_cache_read"] >= 0.3 and timing.parts["feature_cache_read_test"] > 0
    assert timing.fit_s == pytest.approx(timing.parts["fit"] - timing.parts["feature_cache_read"])
    assert timing.predict_s == pytest.approx(timing.parts["predict"] - timing.parts["feature_cache_read_test"])
    assert timing.cached_fit_s >= 0.4 and timing.cached_predict_s > 0
    # the heartbeat, which the launcher's deadline reads, counts the open fit phase as the clock does
    (open_fit,) = [phase for phase in beats[0]["open"] if phase["phase"] == "fit"]
    assert open_fit["elapsed_s"] >= 0.4
    assert open_fit["elapsed_s"] == pytest.approx(beats[0]["charged"]["fit"], abs=0.05)
    folders = [e.item_dir(item.method, item.key) for e in (computed_env, env)]
    np.testing.assert_array_equal(*(read_arrays(folder).pred_test.values for folder in folders))


def test_the_deadline_of_a_clock_counts_a_cache_hit_as_the_clock_does(tmp_path, monkeypatch):
    task, hub = _cached_toy(tmp_path, folds=(0, 1))
    monkeypatch.setattr("tabarena.run.budget.GRACE_S", 0.0)
    monkeypatch.setattr(recorder_module, "deadline", lambda limit: None if limit is None else 1.1 * limit)
    env = RunEnv(out=tmp_path / "cached", scratch=tmp_path / "scratch", feature_cache=str(hub))
    # the stored 0.4 seconds of the step are past the deadline, though reading them takes milliseconds
    short = run_item(toy_item(task, method="CachedToy", budget=Budget(fit_s=0.3, predict_s=60.0)), env=env)
    assert (short.failure.exit_cause, short.failure.stage) == ("hard_kill_timeout", "fit")
    assert short.failure.budget_use["charged"]["fit"] >= 0.4
    # a cap on the feature steps counts the stored seconds too
    capped_env = RunEnv(out=tmp_path / "capped", scratch=tmp_path / "scratch", feature_cache=str(hub))
    cap = Budget(fit_s=60.0, predict_s=60.0, part_caps={"features": 0.3})
    capped = run_item(toy_item(task, method="CachedToy", budget=cap), env=capped_env)
    assert (capped.failure.exit_cause, capped.failure.stage) == ("hard_kill_timeout", "features")
    # a read that takes long is on no clock: the fit phase is past its deadline on the wall and in time on the clock
    _slow_lookup(monkeypatch, 1.5)
    budget = Budget(fit_s=1.2, predict_s=60.0)
    slow_read = run_item(toy_item(task, method="CachedToy", fold=1, budget=budget), env=env)
    assert slow_read.status == "ok", slow_read.failure
    timing = slow_read.timing
    assert timing.parts["fit"] > 1.1 * budget.fit_s > timing.fit_s + timing.cached_fit_s


def test_prepare_copies_the_feature_cache_entries_of_a_batch_into_the_mirror(tmp_path):
    task, hub = _cached_toy(tmp_path, folds=(0, 1))
    batch = WorkBatch(items=(toy_item(task, method="CachedToy"),), release="none", lock_hash="", code_sha="")
    mirror, out = tmp_path / "mirror", tmp_path / "out"
    assert prepare(batch, mirror, env=RunEnv(out=out)) == []  # no cache behind the mirror
    assert prepare(batch, mirror, env=RunEnv(out=out, feature_cache=str(hub), feature_cache_mode="off")) == []
    fetched = prepare(batch, mirror, env=RunEnv(out=out, feature_cache=str(hub)))
    assert sorted(path.rsplit("/", 1)[1].split("-")[0] for path in fetched) == ["r0_f0", "step.json"]  # not fold 1
    assert all((mirror / "features" / path).is_file() for path in fetched)
    assert prepare(batch, mirror, env=RunEnv(out=out, feature_cache=str(hub))) == []  # nothing is fetched twice
    # an item that reads the mirror and nothing behind it finds the entry
    alone = RunEnv(out=tmp_path / "results", mirror=mirror, scratch=tmp_path / "scratch")
    record = run_item(batch.items[0], env=alone)
    assert record.status == "ok", record.failure
    assert record.timing.feature_cache == {"slow": "hit"}


def test_the_entries_built_for_a_batch_are_the_ones_its_items_and_a_later_run_read(tmp_path):
    register_method(MethodEntry(name="CachedToy", cls=_CachedToy, configs=({}, {})), replace=True)
    task = toy_task(tmp_path, n=600)
    sampled = {"sampler": dataclasses.asdict(ref_of(StratifiedSubsample(max_rows=200)))}
    items = [toy_item(task, method="CachedToy", config=config, study=sampled) for config in (0, 1)]
    plain = toy_item(task, method="CachedToy", fold=1)
    batch = WorkBatch(items=(*items, plain), release="none", lock_hash="", code_sha="")
    mirror, out = tmp_path / "mirror", tmp_path / "out"
    prepare(batch, mirror, env=RunEnv(out=out))
    said = []
    written = build_features(batch, mirror, say=said.append)
    # one entry for the sample both configs fit on, one for the rows of the item of another split, without the study
    assert len(written) == 2 and len(said) == 2 and "split steps" in said[0]
    assert build_features(batch, mirror) == []  # an entry that exists is left as it is
    for item in batch.items:
        record = run_item(item, env=RunEnv(out=out, mirror=mirror, scratch=tmp_path / "scratch"))
        assert record.status == "ok", record.failure
        assert record.timing.feature_cache == {"slow": "hit"} and record.timing.cached_fit_s >= 0.4
    assert {record.data.n_fit_rows for record in map(read_record, _item_dirs(out))} == {200, 400}

    # published, the entries reach the mirror of a later run of the same study
    shared = tmp_path / "shared"
    shared.mkdir()
    cache = FeatureCache(str(shared), mirror / "features")
    assert sorted(cache.publish()) == sorted([*written, written[0].split("/")[0] + "/step.json"])
    assert cache.publish() == []
    later = tmp_path / "later"
    fetched = prepare(
        WorkBatch(items=(items[1],), release="none", lock_hash="", code_sha=""),
        later,
        env=RunEnv(out=out, feature_cache=str(shared)),
    )
    assert len(fetched) == 2  # the entry of the sample and the step's description
    record = run_item(items[1], env=RunEnv(out=tmp_path / "out2", mirror=later, scratch=tmp_path / "scratch"))
    assert record.timing.feature_cache == {"slow": "hit"}
    with pytest.raises(ValueError, match="No cache is behind"):
        FeatureCache(None, mirror / "features").publish()


def _item_dirs(out: Path) -> list[Path]:
    return sorted(path.parent for path in out.rglob("record.json"))


def test_a_cache_on_the_hub_can_be_a_branch_of_a_repository(tmp_path, monkeypatch):
    huggingface_hub = pytest.importorskip("huggingface_hub")
    not_found = pytest.importorskip("huggingface_hub.errors").RevisionNotFoundError
    missing = not_found.__new__(not_found)  # as the Hub answers for a branch nobody created; built without a response
    calls, local = [], tmp_path / "local"
    entry = "slow@1-abc/toy/k1/r0_f0-ff.parquet"
    (local / entry).parent.mkdir(parents=True)
    (local / entry).write_bytes(b"entry")
    (local / ".cache").mkdir()  # what a download leaves next to the entries is no entry
    (local / ".cache" / "note").write_text("x")

    class Api:
        def create_branch(self, repo, **options):
            calls.append(("branch", repo, options["branch"], options["exist_ok"]))

        def list_repo_files(self, repo, **options):
            return ["README.md"]

        def upload_folder(self, **options):
            calls.append(("upload", options["repo_id"], options["revision"], options["allow_patterns"]))

    def download(repo, path=None, **options):
        calls.append(("download", repo, options["revision"]))
        raise missing

    monkeypatch.setattr(huggingface_hub, "HfApi", Api)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    cache = FeatureCache("org/name@feature-cache", local)
    assert cache.publish() == [entry]
    assert calls == [("branch", "org/name", "feature-cache", True), ("upload", "org/name", "feature-cache", [entry])]
    assert cache._fetch("slow@1-abc/toy/k1/r0_f1-00.parquet") is None  # a branch that does not exist holds nothing
    assert cache.prefetch(["slow@1-*/step.json"]) == []
    assert calls[2:] == [("download", "org/name", "feature-cache")] * 2


def test_a_validation_report_that_fails_its_check_is_invalid(tmp_path):
    frame = pd.DataFrame({"a": np.arange(240.0), "g": np.repeat(np.arange(60), 4), "y": np.tile([0, 1, 1, 0], 60)})
    task = toy_task(tmp_path, frame=frame, group="g")
    ok = run_item(toy_item(task), env=toy_env(tmp_path))
    assert ok.status == "ok", ok.failure
    record = run_item(toy_item(task, config=4), env=toy_env(tmp_path))
    assert (record.failure.exit_cause, record.failure.stage) == ("invalid", "post")
    assert "validation report" in record.failure.exception["message"]


def _shipped_as_log(name: str) -> MetricSpec:
    """The spec of a regression metric on a target that ships as its logarithm."""
    registered = METRICS[name]
    return MetricSpec(
        name=name,
        kind=registered.kind,
        prediction="value",
        greater_is_better=registered.greater_is_better,
        origin="context",
        params={},
        inputs={},
        reason="A toy price.",
        target_transform="log",
    )


def _log_task(tmp_path, metric):
    """A toy regression task with ``metric``, and a toy system whose config 0 predicts three rows far outside."""
    register_method(MethodEntry(name="ToySystem", cls=ToySystem, configs=({"wild": 3}, {})), replace=True)
    frame = toy_frame(300, problem="regression")
    return toy_task(tmp_path, frame=frame, problem="regression", metric=metric)


def test_a_prediction_far_outside_a_transformed_target_is_held_to_its_range_and_scored(tmp_path):
    task = _log_task(tmp_path, _shipped_as_log("rmse"))
    item, env = toy_item(task), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure  # the exponential of 1e6 has no value: unheld, the record is invalid

    targets = task.split(0, 0).train().y.to_numpy()
    low, high = targets.min(), targets.max()
    held = record.predictions.post_report["bounds"]
    arrays = read_arrays(env.item_dir(item.method, item.key))
    assert held == {
        "low": pytest.approx(2 * low - high),
        "high": pytest.approx(2 * high - low),
        "validation": 3 * len(arrays.validation.oof),  # three rows of every repeat
        "test": 3,
    }
    stored = [arrays.pred_test, *arrays.children, *arrays.validation.oof]
    assert all(np.max(pred.values) <= np.float32(held["high"]) for pred in stored)
    assert (arrays.pred_test.values == np.float32(held["high"])).sum() == 3
    assert np.isfinite(record.scores.test_error_raw) and np.isfinite(record.scores.val_error)

    usual = run_item(
        toy_item(task, config=1), env=env
    )  # a method within the range is left alone, and its record says so
    assert (usual.predictions.post_report["bounds"]["validation"], usual.predictions.post_report["bounds"]["test"]) == (
        0,
        0,
    )


@pytest.mark.parametrize("metric", ["rmse", _shipped_as_log("normalized_gini")])
def test_a_task_scored_as_it_ships_or_by_the_order_alone_has_no_range(tmp_path, metric):
    task = _log_task(tmp_path, metric)
    item, env = toy_item(task), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure
    assert "bounds" not in record.predictions.post_report
    assert read_arrays(env.item_dir(item.method, item.key)).pred_test.values.max() == np.float32(WILD)


def test_the_context_states_what_is_left_of_the_fit_budget(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    seen = {}
    fit = ToySystem.fit

    def spy(self, train, *, ctx):
        seen.update(
            budget_s=ctx.budget_s,
            cpus=ctx.cpus,
            metric=ctx.metric.name,
            scratch=ctx.scratch_dir.is_dir(),
            seeds=ctx.seeds,
        )
        ctx.progress(children_done=1)
        return fit(self, train, ctx=ctx)

    monkeypatch.setattr(ToySystem, "fit", spy)
    record = run_item(toy_item(task, budget=Budget(fit_s=50.0, predict_s=None)), env=toy_env(tmp_path))
    assert record.status == "ok"
    assert 49.0 < seen["budget_s"] <= 50.0 and seen["cpus"] >= 1 and seen["metric"] == "roc_auc" and seen["scratch"]
    assert seen["seeds"] == record.seeds


def test_an_item_is_explained_in_words_before_it_runs(tmp_path):
    task = toy_task(tmp_path, n=600)
    text = explain_item(toy_item(task, fold=1, budget=Budget(fit_s=3600.0, predict_s=1800.0, setup_s=900.0)))
    lines = text.splitlines()
    assert lines[0] == "ToySystem c0 on toy r0 f1 (system)"
    assert "  budget: fit 3,600 s, predict 1,800 s, setup 900 s" in lines
    assert any(line.startswith("  validation: default_validation@1 {'folds': 8,") for line in lines)
    # 400 train rows, of which seven of eight folds are one fit
    assert lines[-1] == "  largest single fit: 350 rows x 3 features; limits broken: none"
    unlimited = explain_item(toy_item(task, budget=Budget(fit_s=60.0, predict_s=None)))
    assert "  budget: fit 60 s, predict no limit, setup 900 s" in unlimited.splitlines()


def test_a_study_replaces_elements_and_the_record_names_them(tmp_path):
    task = toy_task(tmp_path, n=600)
    study = {"sampler": dataclasses.asdict(ref_of(StratifiedSubsample(max_rows=100)))}
    item, env = toy_item(task, study=study), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure
    assert record.pipeline["sampler"].id == "stratified_subsample" and record.pipeline["sampler"].params == {
        "max_rows": 100
    }
    assert record.data.n_fit_rows == 100
    assert record.timing.fit_s == pytest.approx(record.timing.parts["fit"] + record.timing.parts["sampler"])
    default = run_item(toy_item(task, fold=1), env=env)
    assert default.timing.fit_s == pytest.approx(default.timing.parts["fit"])  # the default sampler is on no clock
    assert settings_of(ToySystem, {}, {"validation": Holdout(0.2)}).pipeline.validation == Holdout(0.2)
    with pytest.raises(ValueError, match="none"):
        settings_of(ToySystem, {}, {"sampling": None})


def test_the_launcher_writes_the_failure_of_an_item_it_killed(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    item, env = toy_item(task), toy_env(tmp_path)
    assert item_status(item, env.out) == "missing"
    folder = env.item_dir(item.method, item.key)
    beat = {"time": 0.0, "open": [{"phase": "fit", "elapsed_s": 4000.0, "limit_s": 3600.0}, {"phase": "model", "elapsed_s": 3990.0, "limit_s": None}],
            "parts": {"warmup": 1.0}, "charged": {"fit": 4000.0, "predict": 0.0}, "peak_memory_gb": 3.5, "progress": {"children_done": 2}}  # fmt: skip
    recorder_module.write_json(folder / "heartbeat.json", beat)
    assert read_heartbeat(folder)["progress"] == {"children_done": 2}
    assert item_status(item, env.out) == "stale"
    monkeypatch.setattr(item_module.time, "time", lambda: 100.0)
    assert item_status(item, env.out) == "running"
    failure = record_failure(item, "hard_kill_timeout", -9, "log\nKilled", store=env.out)
    assert (failure.exit_cause, failure.stage, failure.progress) == ("hard_kill_timeout", "model", {"children_done": 2})
    assert item_status(item, env.out) == "failed"
    assert read_record(folder).failure == failure


def test_the_failure_of_an_item_killed_in_its_fit_names_the_dataset_build_of_its_heartbeat(tmp_path, monkeypatch):
    task = toy_task(tmp_path)
    item, env = toy_item(task, certificate="c0ffee"), toy_env(tmp_path)
    folder = env.item_dir(item.method, item.key)
    monkeypatch.setenv(recorder_module.ENV_LOCK_HASH, "lock-1")
    beats, fit = [], ToySystem.fit

    def spy(self, train, *, ctx):
        beats.append(read_heartbeat(folder))
        return fit(self, train, ctx=ctx)

    monkeypatch.setattr(ToySystem, "fit", spy)
    assert run_item(item, env=env).status == "ok"
    recorder_module.write_json(folder / "heartbeat.json", beats[0])  # what a kill inside the fit leaves behind
    record_failure(item, "hard_kill_timeout", -9, "Killed", store=env.out)
    record = read_record(folder)
    assert record.status == "failed" and record.item.fit_key == task.fit_key
    assert (record.versions.lock_hash, record.versions.certificate) == ("lock-1", "c0ffee")

    early = toy_item(task, fold=1)  # ended before its first heartbeat: nothing names its build
    record_failure(early, "preempted", -15, "the node went away", store=env.out)
    assert read_record(env.item_dir(early.method, early.key)).item.fit_key == ""


def test_the_pooled_array_is_stored_only_when_the_layers_do_not_give_it_back(tmp_path):
    from tabarena.method import Validation
    from tabarena.run.arrays import write_fit

    rng = np.random.default_rng(0)
    axis = pd.Index(np.arange(10, 40))
    fold_of = np.stack([np.arange(30) % 3, 3 + (np.arange(30) % 2)])
    fold_of[1, :4] = -1
    layers = rng.random((2, 30, 3)).astype(np.float32)
    oof = tuple(Predictions(layers[r][fold_of[r] >= 0], kind="proba", index=axis[fold_of[r] >= 0]) for r in range(2))
    pooled = ag_pooled(layers, fold_of)
    assert pooled.dtype == np.float32 and not np.isnan(pooled).any()
    np.testing.assert_array_equal(pooled[:4], layers[0][:4])
    same = Validation(oof=oof, fold_of=fold_of, kind="kfold", pooled=Predictions(pooled, kind="proba", index=axis))
    _, derived = write_fit(tmp_path / "same", axis, same)
    assert derived == {"pooled": "ag_pooled"}
    back = read_arrays_fit(tmp_path / "same")
    assert back.pooled is None
    np.testing.assert_array_equal(pooled_oof(back).values, pooled)
    np.testing.assert_array_equal(back.fold_of, fold_of)
    np.testing.assert_array_equal(back.oof[1].values, oof[1].values)

    other = (layers.mean(axis=0)).astype(np.float32)  # a mean in float32, over every row: other bits
    differs = Validation(
        oof=oof,
        fold_of=fold_of,
        kind="kfold",
        pooled=Predictions(other, kind="proba", index=axis),
        dropped=np.array([], dtype=int),
    )
    _, derived = write_fit(tmp_path / "differs", axis, differs)
    assert derived == {}
    np.testing.assert_array_equal(read_arrays_fit(tmp_path / "differs").pooled.values, other)


def read_arrays_fit(folder):
    from tabarena.run.arrays import write_test

    write_test(folder, Predictions(np.zeros(2, dtype=np.float32), kind="value", index=pd.Index([0, 1])), None)
    return read_arrays(folder).validation


def test_record_json_is_plain_and_complete(tmp_path):
    task = toy_task(tmp_path, problem="binary", metric="f1")
    item, env = toy_item(task), toy_env(tmp_path)
    record = run_item(item, env=env)
    assert record.status == "ok", record.failure
    raw = json.loads((env.item_dir(item.method, item.key) / "record.json").read_text())
    assert raw["schema_version"] == 2 and raw["scores"]["metric"] == "f1"
    assert raw["pipeline"]["features"] == {"id": "feature_steps", "version": 1, "params": {"steps": []}}
    assert raw["pipeline"]["calibration"]["id"] == "none"
    assert record.scores.val_error is not None and 0.0 <= record.scores.val_error <= 1.0
    arrays = read_arrays(env.item_dir(item.method, item.key))
    assert arrays.pred_test.kind == "proba"  # the raw output; the labels the metric takes follow from it


def _fake_hub(monkeypatch, content: bytes = b"weights"):
    """Stand in for the Hub: a fetch writes one checkpoint into the cache it is given."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    calls = []

    def download(repo_id, *, repo_type, revision, allow_patterns, cache_dir):
        calls.append(revision)
        snapshot = Path(cache_dir) / f"{repo_type}s--{repo_id.replace('/', '--')}" / "snapshots" / revision
        snapshot.mkdir(parents=True, exist_ok=True)
        (snapshot / "net.ckpt").write_bytes(content)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    return calls


def test_prepare_fetches_declared_weights_and_an_item_reads_them_with_the_hub_offline(tmp_path, monkeypatch):
    calls = _fake_hub(monkeypatch)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "cache_of_the_machine"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    WeightsToy.read.clear()
    task = toy_task(tmp_path)
    item = toy_item(task, method="WeightsToy")
    batch = WorkBatch(items=(item,), release="none", lock_hash="", code_sha="")
    mirror = tmp_path / "mirror"

    without = run_item(item, env=RunEnv(out=tmp_path / "early", mirror=mirror))  # a mirror nobody prepared
    assert without.status == "failed" and "prepare" in without.failure.exception["message"]

    prepare(batch, mirror, env=RunEnv(out=tmp_path / "out"))
    assert calls == [TOY_WEIGHTS.commit]
    assert TOY_WEIGHTS.fetched(mirror / "hub") is not None
    assert WeightsToy.read == [("1", TOY_WEIGHTS.commit, b"weights")]  # its warm-up ran against the fetch
    WeightsToy.read.clear()

    record = run_item(item, env=RunEnv(out=tmp_path / "out", mirror=mirror))
    assert record.status == "ok", record.failure
    assert WeightsToy.read == [("1", TOY_WEIGHTS.commit, b"weights")]
    assert record.method.settings["weights"] == [
        {
            "repo": "toy/net",
            "commit": TOY_WEIGHTS.commit,
            "files": [],
            "refs": ["main"],
            "repo_type": "model",
            "folder_env": "",
        }
    ]
    assert os.environ["HF_HUB_CACHE"] == str(tmp_path / "cache_of_the_machine") and "HF_HUB_OFFLINE" not in os.environ
