"""Score stored predictions again, without a refit.

A release can change what only the scorer reads: a scoring column, a weight, the metric's parameters. The fit key
of the task is then unchanged, and so is every stored prediction. Calibration and the decision rule are fitted
again, because a threshold can depend on a scoring column, and the test prediction is scored with the new scorer.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Protocol

import pandas as pd

from tabarena.pipeline import Pipeline, pooled_oof, validation_error
from tabarena.pipeline.post import as_scored
from tabarena.run import arrays as run_arrays

if TYPE_CHECKING:
    from pathlib import Path

    from data_foundry.task import Predictions, Scores, TaskInfo, TrainData

    from tabarena.run.arrays import CoreArrays
    from tabarena.run.record import RunRecord

SCORE_COLUMNS = ("metric", "score_fp", "test_error", "test_error_raw", "val_error", "n_test_units", "test_labels_hash")
KEY_COLUMNS = (
    "method",
    "method_version",
    "config",
    "dataset",
    "fit_key",
    "repeat",
    "fold",
    "seed_replicate",
    "attempt",
)


class NeedsRefitError(ValueError):
    """The fit of a record read the task scorer, so its predictions depend on what the scorer reads."""


class ScoredSplit(Protocol):
    """What scores test predictions: a :class:`~data_foundry.task.Split` or a :class:`~data_foundry.task.SplitReference`."""

    def score(self, final: Predictions, *, raw: Predictions | None = None) -> Scores: ...


def final_prediction(record: RunRecord, held: CoreArrays, info: TaskInfo) -> Predictions:
    """The scored prediction of a record: the stored one, else the stored parameters applied to the raw output."""
    if held.pred_final is not None:
        return held.pred_final
    post = Pipeline.from_refs(record.pipeline).stored_post(record.predictions.post_params, info)
    return post.transform(held.pred_test)


def rescore(record: RunRecord, held: CoreArrays, split: ScoredSplit, train: TrainData) -> Scores:
    """The scores of a stored run under the scorer of ``split`` and ``train``.

    Args:
        record: The record of the run.
        held: Its arrays.
        split: The outer split, with the scorer to use: of the new release, or its reference file.
        train: The rows of the record's fit side with the same scorer bound to them; the features are not read.

    Returns:
        The test error of the final and of the raw prediction, and the validation error.

    Raises:
        NeedsRefitError: The fit used the task scorer for early stopping or model selection.
    """
    if record.method.fit_metric_used == "task":
        item = record.item
        raise NeedsRefitError(
            f"{item.method} c{item.config} on {item.dataset} stopped or selected with the task scorer; "
            "a change to what the scorer reads needs a refit."
        )
    pipe = Pipeline.from_refs(record.pipeline)
    post = pipe.fit_post(held.validation, train, seed=record.seeds.data)
    scores = split.score(post.transform(held.pred_test), raw=as_scored(held.pred_test, train.info))
    if held.validation is None:
        return scores
    return dataclasses.replace(scores, val_error=validation_error(post, pooled_oof(held.validation), train))


def write_rescored(path: Path, scored: list[tuple[RunRecord, Scores]]) -> str:
    """Write the scores of a rescore as one file: the key of each record and its new scores, nothing else.

    Returns:
        The sha256 of the file.
    """
    rows: list[dict[str, Any]] = []
    for record, scores in scored:
        key = record.item.model_dump()
        rows.append({**{c: key[c] for c in KEY_COLUMNS}, **{c: getattr(scores, c) for c in SCORE_COLUMNS}})
    frame = pd.DataFrame(rows, columns=[*KEY_COLUMNS, *SCORE_COLUMNS])
    return run_arrays.write_frame(path, frame)
