"""From the entries of methods to a leaderboard: which methods are in, what stands in for a cell without a
result, and the views of the board.

A method is ``complete`` when every planned item finished, ``complete_with_exclusions`` when every failure it has
left was signed off as unfixable in its triage worklist, and ``incomplete`` otherwise. An incomplete method is on
no board and in nobody's Elo. A cell of an entry without a result, in a method that is not incomplete, takes the
value of a reference entry. Imputation happens here and nowhere earlier, so the reference and the thresholds are
settings of an evaluation and change without a rerun.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from data_foundry.task import TaskSpec

    from tabarena.store import ResultStore

CELL = ["dataset", "fold"]
UNSUPPORTED = "unsupported_input"
"""The triage class of a cell outside a method's declared limits."""
VIEWS = ("headline", "common_support", "eligible")


@dataclass(frozen=True)
class EvaluationSettings:
    """The settings of an evaluation. Every number is a working value."""

    reference: tuple[str, ...] = ("RandomForest (default)",)
    """The entries whose value stands in for a cell without a result: the first one that has the cell."""
    max_imputed_share: float = 0.05
    """An entry with a larger share of imputed cells is not in the headline."""
    max_failed_share_of_dataset: float = 1 / 3
    """An entry that failed on a larger share of a dataset's splits has the whole dataset imputed."""


def signed_off(entry: dict[str, Any]) -> bool:
    """Whether a triage entry closes its failures as unfixable: that status, a class, and a name."""
    return str(entry.get("status") or "") == "unfixable" and bool(entry.get("class")) and bool(entry.get("decided_by"))


@dataclass(frozen=True)
class MethodState:
    """Where a method stands against its plan.

    Attributes:
        method: The method.
        state: ``complete``, ``complete_with_exclusions`` or ``incomplete``.
        planned: The planned items: one per config and outer split.
        missing: Planned items without a record.
        open: Failed items whose signature has no signed-off entry: untriaged, or fixed and not run again.
        excluded: The failed items that are signed off: ``dataset``, ``repeat``, ``fold``, ``config``,
            ``signature`` and the triage ``class``.
        stale: Planned items whose record does not count for the release: it is of another dataset build, or
            it was scored under another scorer and not rescored. They are among ``missing``.
    """

    method: str
    state: Literal["complete", "complete_with_exclusions", "incomplete"]
    planned: int
    missing: int
    open: int
    excluded: pd.DataFrame = field(repr=False)
    stale: int = 0

    @property
    def why(self) -> str:
        """The reason of the state, as one clause."""
        if self.state == "incomplete":
            parts = [f"{self.missing:,} planned items have no record"] if self.missing else []
            if self.stale and parts:
                parts[0] += f" for the release ({self.stale:,} have one of another dataset build or scorer)"
            parts += [f"{self.open:,} failures have no signed-off triage entry"] if self.open else []
            return " and ".join(parts)
        if self.state == "complete_with_exclusions":
            return f"{len(self.excluded):,} failures are signed off as unfixable"
        return "every planned item finished"


def method_state(
    store: ResultStore,
    method: str,
    planned: pd.DataFrame,
    *,
    upload: str | None = None,
    specs: Mapping[str, TaskSpec] | None = None,
) -> MethodState:
    """The state of a method: its governing records against the planned items and its triage worklist.

    Args:
        store: The result store of the arena.
        method: The method.
        planned: The planned items: ``dataset``, ``repeat``, ``fold`` and ``config``.
        upload: An upload id; the live upload when ``None``.
        specs: The task spec of every dataset of the release the state is for, by name. With them a record of
            another dataset build, or one scored under another scorer and not rescored, is no record of its
            planned item (:func:`tabarena.store.for_release`).
    """
    key = ["dataset", "repeat", "fold", "config"]
    stale = 0
    try:
        records = store.records(method, upload=upload, governs=True, seed_replicate=0)
        decided = {entry["signature"]: entry for entry in store.triage(method, upload=upload) if signed_off(entry)}
    except FileNotFoundError:  # the arena has no upload of the method
        records, decided = pd.DataFrame(columns=[*key, "status", "signature"]), {}
    if specs is not None and len(records):
        from tabarena.store import for_release

        current = for_release(store, method, records, specs)
        records = current.kept
        left = pd.MultiIndex.from_frame(current.stale[key])
        stale = int(pd.MultiIndex.from_frame(planned[key]).isin(left).sum())
    held = planned[key].merge(records[[*key, "status", "signature"]], on=key, how="left")
    failed = held[held.status == "failed"]
    closed = failed.signature.isin(decided)
    excluded = failed[closed].assign(**{"class": [decided[s]["class"] for s in failed[closed].signature]})
    missing, still_open = int(held.status.isna().sum()), int((~closed).sum())
    if missing or still_open:
        state = "incomplete"
    else:
        state = "complete_with_exclusions" if len(excluded) else "complete"
    columns = [*key, "signature", "class"]
    excluded = excluded[columns].reset_index(drop=True)
    return MethodState(method, state, len(planned), missing, still_open, excluded, stale=stale)


def impute(entries: pd.DataFrame, cells: pd.DataFrame, settings: EvaluationSettings) -> pd.DataFrame:
    """Every entry on every cell: its own result, or a reference value where it has none.

    The values come from :func:`bencheval.imputation.impute` under the policy of the settings. A cell without a
    result takes the error and the predict time of the first reference entry that has one there. It never scores
    better than the splits of its dataset that ran: it takes the worse of the reference value and the entry's own
    mean on that dataset. An entry that failed on more than the allowed share of a dataset's splits has every
    split of the dataset imputed.

    The train time of a cell is the entry's own wherever it has one, because a failed run is charged the seconds
    it used. Only a cell without a train time takes the reference's.

    Args:
        entries: Entries as :meth:`TabArenaV0pt2Context.entries` gives them, of methods that are not incomplete.
        cells: The cells of the evaluation: ``dataset`` and ``fold`` (the split's position).
        settings: The settings of the evaluation.

    Returns:
        One row per entry and cell with ``method``, ``base_method``, ``dataset``, ``fold``, ``metric_error``,
        ``time_train_s``, ``time_infer_s``, ``imputed`` and ``impute_method`` (the reference that stood in; empty
        for an own result). ``metric_error`` is missing where no reference has the cell either.
    """
    from bencheval.imputation import (
        ImputationPolicy,
        impute as fill,
    )
    from bencheval.schema import ResultsSchema

    columns = ["method", "base_method", *CELL, "metric_error", "time_train_s", "time_infer_s", "imputed"]
    if entries.empty:
        return pd.DataFrame(columns=[*columns, "impute_method"])
    schema = ResultsSchema(method="method", task="dataset", seed="fold")
    known = set(entries.loc[entries.status == "ok", "method"])
    policy = ImputationPolicy(
        reference=tuple(name for name in settings.reference if name in known),
        never_better_than_own=True,
        whole_task_above=settings.max_failed_share_of_dataset,
    )
    narrow = entries[[*columns[:-1], "status"]]
    filled = fill(narrow, policy, schema, splits=cells[CELL].drop_duplicates(), keep=["base_method"])
    own_train = narrow.set_index(schema.key).time_train_s
    charged = own_train.reindex(pd.MultiIndex.from_frame(filled[schema.key])).to_numpy()
    filled["time_train_s"] = np.where(np.isnan(charged), filled.time_train_s, charged)
    return filled[[*columns, "impute_method"]]


@dataclass
class Evaluation:
    """The entries of some methods, imputed, with what decides the views.

    Attributes:
        results: One row per entry and cell (:func:`impute`), of the methods that are not incomplete.
        entries: One row per entry: ``method``, ``base_method``, ``state``, ``cells``, ``imputed`` (cells),
            ``imputed_share``, ``unimputable`` (cells no reference has) and ``headline``.
        states: The state of every method, incomplete ones included.
        settings: The settings of the evaluation.
    """

    results: pd.DataFrame
    entries: pd.DataFrame
    states: dict[str, MethodState]
    settings: EvaluationSettings = field(default_factory=EvaluationSettings)
    unsupported: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=["base_method", "dataset"]))
    """The datasets on which a method has a cell outside its declared limits."""

    def view(
        self, name: str = "headline", *, methods: Sequence[str] | None = None, eligible_for: Sequence[str] = ()
    ) -> pd.DataFrame:
        """The rows of one view of the board: one per entry and cell, as :func:`impute` gives them.

        ``headline`` holds the entries of complete methods and of those with few enough imputed cells, on every
        cell. ``common_support`` holds every evaluated entry on the datasets where none of them has an imputed
        cell. ``eligible`` holds the headline entries and those of ``eligible_for`` on the datasets inside the
        declared limits of ``eligible_for``. An entry with a cell that no reference could fill is in no view
        that holds the cell.

        Args:
            name: ``headline``, ``common_support`` or ``eligible``.
            methods: The methods in view; every evaluated method when ``None``.
            eligible_for: The methods whose limits decide the datasets of the ``eligible`` view.

        Raises:
            ValueError: An unknown view, or an ``eligible`` view without a method.
        """
        results, entries = self.results, self.entries
        if methods is not None:
            results, entries = results[results.base_method.isin(methods)], entries[entries.base_method.isin(methods)]
        if name == "headline":
            rows = results[results.method.isin(entries[entries.headline].method)]
        elif name == "common_support":
            rows = results[~results.dataset.isin(set(results[results.imputed].dataset))]
        elif name == "eligible":
            if not eligible_for:
                raise ValueError("the eligible view is of some methods: name them in eligible_for.")
            limited = self.unsupported[self.unsupported.base_method.isin(eligible_for)]
            shown = entries[entries.headline | entries.base_method.isin(eligible_for)].method
            rows = results[~results.dataset.isin(set(limited.dataset)) & results.method.isin(shown)]
        else:
            raise ValueError(f"the views are {VIEWS}, not {name!r}.")
        unscored = set(rows[rows.metric_error.isna()].method)
        return rows[~rows.method.isin(unscored)].reset_index(drop=True)

    def leaderboard(self, view: str = "headline", **options: Any) -> pd.DataFrame:
        """The leaderboard of one view, computed by bencheval.

        Args:
            view: The view.
            **options: ``methods`` and ``eligible_for`` of :meth:`view`; every other one goes to bencheval's
                ``leaderboard``.
        """
        from bencheval.evaluator import BenchmarkEvaluator

        chosen = {name: options.pop(name) for name in ("methods", "eligible_for") if name in options}
        rows = self.view(view, **chosen)
        evaluator = BenchmarkEvaluator(method_col="method", task_col="dataset", seed_column="fold")
        return evaluator.leaderboard(rows[["method", *CELL, "metric_error", "time_train_s", "time_infer_s"]], **options)


def evaluate(
    entries: pd.DataFrame,
    states: dict[str, MethodState],
    cells: pd.DataFrame,
    settings: EvaluationSettings | None = None,
) -> Evaluation:
    """Impute the entries of the methods that are not incomplete and decide which are in the headline.

    Args:
        entries: The entries of every method (:meth:`TabArenaV0pt2Context.entries`).
        states: The state of every method by name (:func:`method_state`).
        cells: The cells of the evaluation: ``dataset``, ``repeat``, ``outer_fold`` and ``fold`` (the position).
        settings: The settings; the working values when ``None``.
    """
    settings = settings or EvaluationSettings()
    done = [name for name, state in states.items() if state.state != "incomplete"]
    results = impute(entries[entries.base_method.isin(done)], cells, settings)
    rows = []
    for (method, base), held in results.groupby(["method", "base_method"], sort=False):
        share = float(held.imputed.mean())
        unimputable = int(held.metric_error.isna().sum())
        rows.append(
            {
                "method": method,
                "base_method": base,
                "state": "complete_with_exclusions" if held.imputed.any() else "complete",
                "cells": len(held),
                "imputed": int(held.imputed.sum()),
                "imputed_share": share,
                "unimputable": unimputable,
                "headline": share <= settings.max_imputed_share and unimputable == 0,
            }
        )
    columns = ["method", "base_method", "state", "cells", "imputed", "imputed_share", "unimputable", "headline"]
    position = cells.set_index(["dataset", "repeat", "outer_fold"]).fold
    limited = []
    for name in done:
        excluded = states[name].excluded
        outside = excluded[excluded["class"] == UNSUPPORTED]
        known = [
            key for key in zip(outside.dataset, outside.repeat, outside.fold, strict=True) if key in position.index
        ]
        limited += [{"base_method": name, "dataset": dataset} for dataset in sorted({key[0] for key in known})]
    return Evaluation(
        results=results,
        entries=pd.DataFrame(rows, columns=columns),
        states=dict(states),
        settings=settings,
        unsupported=pd.DataFrame(limited, columns=["base_method", "dataset"]),
    )
