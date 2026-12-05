"""Two models and one system through ``run_item`` on every task of the tiny dev release, and their records
through the result store and the simulation.

The tests read the dev release of Data Foundry, which is built from a private Hub repo on first use, so they are
marked ``network`` and skipped where the release cannot be opened. They take about three minutes.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("autogluon.tabular")
pytest.importorskip("lightgbm")
pytest.importorskip("data_foundry.release")

from autogluon.tabular.models import LGBModel, RFModel
from data_foundry.collections import get_dev_collection
from data_foundry.release import get_release
from data_foundry.task import Predictions, Task, TaskRef
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from tabarena.contexts.tabarena_v0pt2.tuning import Tuner, split_position
from tabarena.method import MethodEntry, MethodSettings, SystemMethod, register_method
from tabarena.pipeline import SYSTEM_PIPELINE
from tabarena.run import Budget, RunEnv, WorkBatch, WorkItem, prepare, read_arrays, run_item
from tabarena.simulation.task_scored import TaskScoredEnsembleScorer
from tabarena.store import RecordSource, repository_of, sides_of, write_references
from tests.tabarena.store.conftest import host

pytestmark = pytest.mark.network

RELEASE = "TabArena-v0.2-dev-tiny-hub@2026.12.0-rc3"
COLLECTION = "TabArena-v0.2-dev-tiny"
METHODS = ("tiny_LightGBM", "tiny_RandomForest", "tiny_HistGB")
NEEDS_REBUILD = {"predict_students_dropout_and_academic_success": {"time_unit": "years"}}
"""Task metadata that the container of the release lacks: its gap is in years on a numeric year column without a
calendar, so an inner split cannot repeat the gap. The dataset's definition states it now; the entry goes when the
container is rebuilt."""


class _Encoder:
    """Columns as numbers, the way a system that does its own preprocessing would: categories and strings by code."""

    def __init__(self, X: pd.DataFrame):
        self.categories = {
            name: pd.Index(X[name].dropna().astype(str).unique())
            for name in X.columns
            if not (pd.api.types.is_numeric_dtype(X[name]) or pd.api.types.is_datetime64_any_dtype(X[name]))
        }

    def __call__(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for name in X.columns:
            column = X[name]
            if name in self.categories:
                codes = self.categories[name].get_indexer(column.astype(str))
                out[name] = np.where((codes < 0) | column.isna().to_numpy(), np.nan, codes)
            elif pd.api.types.is_datetime64_any_dtype(column):
                out[name] = column.astype("int64").where(column.notna()).to_numpy(dtype=float)
            else:
                out[name] = column.to_numpy(dtype=float, na_value=np.nan)
        return pd.DataFrame(out, index=X.index)


class _HistFitted:
    validation = None

    def __init__(self, model, encoder, info):
        self.model, self.encoder, self.info = model, encoder, info

    def prepare_predict(self) -> None:
        pass

    def predict(self, test) -> Predictions:
        X = self.encoder(test.X)
        if self.info.problem_type == "regression":
            return Predictions(self.model.predict(X).astype(np.float32), kind="value", index=test.X.index)
        proba = pd.DataFrame(self.model.predict_proba(X), columns=self.model.classes_)
        values = proba.reindex(columns=list(self.info.classes), fill_value=0.0).to_numpy(dtype=np.float32)
        return Predictions(values, kind="proba", index=test.X.index)

    def metadata(self) -> dict:
        return {}


class HistGB(SystemMethod):
    """A system: scikit-learn's histogram boosting on the columns of the container, with its own early stopping."""

    settings: ClassVar = MethodSettings(name="tiny_HistGB", pipeline=SYSTEM_PIPELINE, seed_param=None)

    def fit(self, train, *, ctx):
        regression = train.info.problem_type == "regression"
        model_cls = HistGradientBoostingRegressor if regression else HistGradientBoostingClassifier
        model = model_cls(random_state=ctx.seeds.model, max_iter=100, early_stopping=True)
        encoder = _Encoder(train.X)
        weight = None if train.sample_weight is None else train.sample_weight.to_numpy()
        model.fit(encoder(train.X), train.y, sample_weight=weight)
        return _HistFitted(model, encoder, train.info)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    try:
        release = get_release(RELEASE)
        specs = release.tasks()
    except Exception as error:
        pytest.skip(f"The dev release {RELEASE} cannot be opened: {type(error).__name__}: {error}")
    root = tmp_path_factory.mktemp("tiny")
    register_method(MethodEntry("tiny_LightGBM", LGBModel, ({"num_boost_round": 200},)), replace=True)
    register_method(MethodEntry("tiny_RandomForest", RFModel, ({"n_estimators": 50},)), replace=True)
    register_method(MethodEntry("tiny_HistGB", HistGB, ({},)), replace=True)
    refs = {}
    for spec in specs:
        if spec.name in NEEDS_REBUILD:
            container = get_dev_collection(COLLECTION, hub_only=True).get_dataset(spec.name)
            for name, value in NEEDS_REBUILD[spec.name].items():
                setattr(container.task_metadata, name, value)
            refs[spec.name] = Task.from_container(container, path=root / "local" / spec.name, seed=spec.seed).ref
        else:
            refs[spec.name] = TaskRef(name=spec.name, release=RELEASE)
    budget = Budget(fit_s=900.0, predict_s=900.0, setup_s=900.0)
    items = [
        WorkItem(method, 0, refs[spec.name], spec.split_facts[0].repeat, spec.split_facts[0].fold, budget)
        for spec in specs
        for method in METHODS
    ]
    prepare(WorkBatch(items=tuple(items), release=RELEASE, lock_hash="test", code_sha="test"), root / "mirror")
    env = RunEnv(out=root / "items", mirror=root / "mirror", scratch=root / "scratch")
    return specs, items, env


@pytest.fixture(scope="module")
def ran(tiny):
    """The record of every item of the tiny set, each run once."""
    _, items, env = tiny
    return [(item, run_item(item, env=env)) for item in items]


def test_two_models_and_a_system_run_on_every_task_of_the_tiny_set(tiny, ran):
    specs, _, env = tiny
    assert len(specs) == 9
    failed = []
    for item, record in ran:
        if record.status != "ok":
            failure = record.failure
            failed.append(f"{item.method} on {item.task.name}: {failure.stage}: {failure.exception['message'][:200]}")
            continue
        spec = next(spec for spec in specs if spec.name == item.task.name)
        facts = spec.split_facts[0]
        arrays = read_arrays(env.item_dir(item.method, item.key))
        assert len(arrays.pred_test.index) == facts.n_test
        assert np.isfinite(record.scores.test_error)
        assert record.data.test_labels_hash
        if item.method == "tiny_HistGB":
            assert arrays.validation is None
            assert record.scores.val_error is None
            assert record.pipeline == SYSTEM_PIPELINE.refs()
        else:
            assert record.method.n_children == len(arrays.children) >= 5
            assert np.isfinite(record.scores.val_error)
            assert record.method.fit_metric_used == "task"
            assert len(arrays.validation.oof) == record.method.repeats_done
    assert not failed, "\n".join(failed)


def test_the_simulation_of_one_config_has_the_errors_of_its_record_on_every_released_task(tiny, ran):
    """The stored arrays, the reference files and the task scorer give the numbers of the run again: for groups,
    weights, scoring units and forward windows as the tiny set has them.
    """
    specs, _, env = tiny
    root = env.out.parent
    by_name = {spec.name: spec for spec in specs if spec.name not in NEEDS_REBUILD}
    write_references(RELEASE, root / "bucket", datasets=list(by_name))
    records = {(item.method, item.task.name): record for item, record in ran}
    simulated = 0
    for method in METHODS:
        store = host(root, method, name=method).store()
        for name, spec in by_name.items():
            record, facts = records[method, name], spec.split_facts[0]
            position = split_position(spec, facts.repeat, facts.fold)
            source = RecordSource(store, method, dataset=name)
            (default,) = Tuner(source, by_name, planned=1).entries(k=1).to_dict("records")
            assert (default["status"], default["fold"]) == ("ok", position), (method, name)
            assert default["metric_error"] == record.scores.test_error, (method, name)
            if record.scores.val_error is None:
                continue
            assert default["metric_error_val"] == record.scores.val_error, (method, name)
            scorer = TaskScoredEnsembleScorer(repository_of([source]), sides_of([source]))
            alone = scorer.evaluate_task(name, position, [f"{method}_c0"])
            assert alone["metric_error"] == pytest.approx(record.scores.test_error, rel=1e-6), (method, name)
            assert alone["metric_error_raw"] == pytest.approx(record.scores.test_error_raw, rel=1e-6), (method, name)
            assert alone["metric_error_val"] == pytest.approx(record.scores.val_error, rel=1e-6), (method, name)
            simulated += 1
    assert simulated == 2 * len(by_name) == 16, "the two models report validation on every released task"
