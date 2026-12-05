"""Evaluation: the state of a method against its plan, what stands in for a cell without a result, the views."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import yaml
from data_foundry.task import TaskRef

from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2 import EvaluationSettings, Subset
from tabarena.contexts.tabarena_v0pt2.evaluation import impute, signed_off
from tabarena.run import Budget, WorkItem, record_failure
from tabarena.store import ResultStore, write_references
from tests.tabarena.store.conftest import host
from tests.tabarena.store.helpers import ARENA, RELEASE, register_toys, release, run

DATASETS = ("toy_binary", "toy_reg")
TWO_SPLITS = Subset("two", tasks=lambda spec: spec.name in DATASETS, splits=lambda spec: [(0, 0), (0, 1)])
REFERENCE = "ToySystem (default)"


def _lost(tmp, method: str, dataset: str, *, config: int, fold: int) -> str:
    """Write the failure of an item its machine ran out of memory on, and return the failure's signature."""
    item = WorkItem(
        method=method,
        config=config,
        task=TaskRef(name=dataset, release=RELEASE),
        repeat=0,
        fold=fold,
        budget=Budget(fit_s=60.0, predict_s=60.0, setup_s=60.0),
    )
    return record_failure(item, "oom_host", -9, "Killed", store=tmp / "items").signature


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """Two configs of two methods on two splits of two tasks. ToyTuned ran out of memory on one split of
    ``toy_reg`` with both configs; ToySystem finished everything.
    """
    tmp = tmp_path_factory.mktemp("evaluation")
    with pytest.MonkeyPatch.context() as monkeypatch:
        register_toys()
        release(tmp, monkeypatch)
        signatures = set()
        for dataset in DATASETS:
            for fold in (0, 1):
                for config in (0, 1):
                    run(tmp, "ToySystem", dataset, config=config, fold=fold)
                    if (dataset, fold) == ("toy_reg", 1):
                        signatures.add(_lost(tmp, "ToyTuned", dataset, config=config, fold=fold))
                    else:
                        run(tmp, "ToyTuned", dataset, config=config, fold=fold)
        write_references(RELEASE, tmp / "bucket", datasets=list(DATASETS))
        host(tmp, "ToySystem", name="system")
        (signature,) = signatures
        yield tmp, signature


def _context() -> TabArenaV0pt2Context:
    return TabArenaV0pt2Context(RELEASE, n_configs=2)


def _worklist(tmp, signature: str, name: str, **decided) -> str:
    entry = {"signature": signature, "count": 2, "exit_cause": "oom_host", "status": "open", **decided}
    path = tmp / f"{name}.yaml"
    path.write_text(yaml.safe_dump([entry], sort_keys=False))
    return str(path)


def _store(tmp, name: str, **options) -> ResultStore:
    """The bucket with the upload of ToyTuned packed under ``name``, as its live upload."""
    host(tmp, "ToyTuned", name=name, **options)
    return ResultStore(tmp / "bucket", ARENA)


def test_a_method_with_an_open_failure_or_a_planned_item_without_a_record_is_incomplete(ran):
    tmp, signature = ran
    context = _context()
    assert len(context.planned("ToyTuned", TWO_SPLITS)) == 2 * 2 * 2
    assert context.cells(TWO_SPLITS).to_dict("list") == {
        "dataset": ["toy_binary", "toy_binary", "toy_reg", "toy_reg"],
        "repeat": [0, 0, 0, 0],
        "outer_fold": [0, 1, 0, 1],
        "fold": [0, 1, 0, 1],
    }

    untriaged = context.state(_store(tmp, "untriaged"), "ToyTuned", subset=TWO_SPLITS)
    assert (untriaged.state, untriaged.missing, untriaged.open) == ("incomplete", 0, 2)
    assert untriaged.why == "2 failures have no signed-off triage entry"

    decided = {"class": "too_much_memory", "status": "fixed_in_version_2", "decided_by": "maintainer"}
    fixed = _worklist(tmp, signature, "fixed", **decided)
    not_rerun = context.state(_store(tmp, "fixed", triage=fixed), "ToyTuned", subset=TWO_SPLITS)
    assert (not_rerun.state, not_rerun.open) == ("incomplete", 2), "a fix that was not run again closes nothing"

    store = _store(tmp, "untriaged-again")
    system = context.state(store, "ToySystem", subset=TWO_SPLITS)
    assert (system.state, system.planned, system.why) == ("complete", 8, "every planned item finished")
    three = TabArenaV0pt2Context(RELEASE, n_configs=3).state(store, "ToySystem", subset=TWO_SPLITS)
    assert (three.state, three.missing, three.why) == ("incomplete", 4, "4 planned items have no record")
    assert context.state(store, "ToyCalibrated", subset=TWO_SPLITS).missing == 8, "a method without an upload"

    evaluation = context.evaluate(store, ["ToySystem", "ToyTuned"], subset=TWO_SPLITS)
    assert set(evaluation.results.base_method) == {"ToySystem"}, "an incomplete method is in no view"
    assert evaluation.states["ToyTuned"].state == "incomplete"
    assert evaluation.entries.headline.all() and not evaluation.results.imputed.any()

    assert not signed_off({"status": "unfixable", "class": "infra"}), "a sign-off has a name"
    assert not signed_off({"status": "unfixable", "decided_by": "maintainer"})
    assert signed_off({"status": "unfixable", "class": "infra", "decided_by": "maintainer"})


def test_a_signed_off_failure_is_imputed_and_decides_the_views(ran):
    tmp, signature = ran
    context = _context()
    decided = {"class": "intrinsic_over_hardware", "status": "unfixable", "decided_by": "maintainer"}
    store = _store(tmp, "unfixable", triage=_worklist(tmp, signature, "unfixable", **decided))
    assert store.triage("ToyTuned")[0]["class"] == "intrinsic_over_hardware" and store.triage("ToySystem") == []

    state = context.state(store, "ToyTuned", subset=TWO_SPLITS)
    assert (state.state, state.open, state.why) == (
        "complete_with_exclusions",
        0,
        "2 failures are signed off as unfixable",
    )
    assert state.excluded[["dataset", "fold", "class"]].drop_duplicates().to_numpy().tolist() == [
        ["toy_reg", 1, "intrinsic_over_hardware"]
    ]

    one_split = EvaluationSettings(reference=(REFERENCE,), max_imputed_share=0.3, max_failed_share_of_dataset=0.5)
    evaluation = context.evaluate(store, ["ToySystem", "ToyTuned"], subset=TWO_SPLITS, settings=one_split)
    results = evaluation.results.set_index(["method", "dataset", "fold"])
    cell = results.loc[("ToyTuned (default)", "toy_reg", 1)]
    reference, own = (
        results.loc[(name, "toy_reg", fold)] for name, fold in ((REFERENCE, 1), ("ToyTuned (default)", 0))
    )
    assert (cell.imputed, cell.impute_method) == (True, REFERENCE)
    assert cell.metric_error == max(reference.metric_error, own.metric_error), "never better than the split that ran"
    assert cell.time_infer_s == reference.time_infer_s
    assert not own.imputed and int(results.imputed.sum()) == 5, "one cell of each of the five ToyTuned entries"
    entries = evaluation.entries.set_index("method")
    assert entries.loc["ToyTuned (tuned@2)", ["state", "imputed", "imputed_share", "headline"]].tolist() == [
        "complete_with_exclusions",
        1,
        0.25,
        True,
    ]
    assert entries.loc[REFERENCE, ["state", "imputed", "headline"]].tolist() == ["complete", 0, True]
    assert len(evaluation.view("headline")) == 10 * 4, "five entries per method on four cells"

    working = context.evaluate(
        store, ["ToySystem", "ToyTuned"], subset=TWO_SPLITS, settings=EvaluationSettings(reference=(REFERENCE,))
    )
    tuned = working.results[working.results.method == "ToyTuned (default)"].set_index(["dataset", "fold"])
    assert tuned.imputed.to_dict() == {
        ("toy_binary", 0): False,
        ("toy_binary", 1): False,
        ("toy_reg", 0): True,
        ("toy_reg", 1): True,
    }, "half of the splits of a dataset failed, so the whole dataset is imputed"
    assert tuned.loc[("toy_reg", 0)].metric_error >= own.metric_error
    shares = working.entries.set_index("method")
    assert shares.loc["ToyTuned (default)", ["imputed_share", "headline"]].tolist() == [0.5, False]
    assert set(working.view("headline").base_method) == {"ToySystem"}, "half of the cells are above the allowed share"
    common = working.view("common_support")
    assert set(common.dataset) == {"toy_binary"} and set(common.base_method) == {"ToySystem", "ToyTuned"}
    assert not common.imputed.any()
    assert set(working.view("common_support", methods=["ToySystem"]).dataset) == set(DATASETS)

    board = working.leaderboard("common_support", include_elo=False)
    assert sorted(board.index) == sorted(common.method.unique()) and {"rank", "improvability"} <= set(board.columns)
    with pytest.raises(ValueError, match="the views are"):
        working.view("everything")


def test_the_eligible_view_holds_the_tasks_inside_the_declared_limits_of_a_method(ran):
    tmp, signature = ran
    context = _context()
    decided = {"class": "unsupported_input", "status": "unfixable", "decided_by": "maintainer"}
    store = _store(tmp, "unsupported", triage=_worklist(tmp, signature, "unsupported", **decided))

    evaluation = context.evaluate(
        store, ["ToySystem", "ToyTuned"], subset=TWO_SPLITS, settings=EvaluationSettings(reference=(REFERENCE,))
    )
    assert evaluation.unsupported.to_dict("records") == [{"base_method": "ToyTuned", "dataset": "toy_reg"}]
    eligible = evaluation.view("eligible", eligible_for=["ToyTuned"])
    assert set(eligible.dataset) == {"toy_binary"} and set(eligible.base_method) == {"ToySystem", "ToyTuned"}
    assert set(evaluation.view("eligible", eligible_for=["ToySystem"]).base_method) == {"ToySystem"}
    with pytest.raises(ValueError, match="name them in eligible_for"):
        evaluation.view("eligible")


def test_a_cell_no_reference_has_keeps_its_entry_out_of_the_views_that_hold_it():
    cells = pd.DataFrame({"dataset": ["d", "d", "d", "e"], "fold": [0, 1, 2, 0]})

    def entry(method: str, errors: list[float | None]) -> pd.DataFrame:
        frame = cells.assign(method=method, base_method=method, metric_error=errors, time_train_s=1.0, time_infer_s=0.1)
        return frame.assign(status=np.where(frame.metric_error.isna(), "failed", "ok"))

    entries = pd.concat([entry("A", [0.2, 0.4, None, None]), entry("R", [0.5, 0.1, 0.3, None])], ignore_index=True)
    filled = impute(entries, cells, EvaluationSettings(reference=("R", "missing"))).set_index(
        ["method", "dataset", "fold"]
    )

    assert filled.loc[("A", "d", 2)].metric_error == pytest.approx(0.3), "the reference is worse than the own mean"
    assert filled.loc[("A", "d", 2), "impute_method"] == "R" and not filled.loc[("A", "d", 0), "imputed"]
    assert np.isnan(filled.loc[("A", "e", 0)].metric_error) and filled.loc[("A", "e", 0), "imputed"]
    assert np.isnan(filled.loc[("R", "e", 0)].metric_error), "a reference is not imputed with itself"
    lenient = impute(entries.replace({"metric_error": {0.5: 0.05}}), cells, EvaluationSettings(reference=("R",)))
    lenient = lenient.set_index(["method", "dataset", "fold"])
    assert lenient.loc[("A", "d", 2)].metric_error == pytest.approx(0.3), "0.3 of the reference against a mean of 0.3"
