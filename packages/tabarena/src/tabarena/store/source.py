"""One reader for old and new results: what fills the evaluation repository.

A :class:`PredictionSource` gives the results of some methods in the three shapes
:meth:`EvaluationRepository.from_raw <tabarena.repository.EvaluationRepository.from_raw>` takes: one result row
per config and split, the validation and test predictions with their labels per split, and the hyperparameters of
each config. :class:`RecordSource` reads them from the records of a :class:`~tabarena.store.ResultStore`; the
backend for TabArena-v0.1 and BeyondArena artifacts has the same three methods.

The repository keeps predictions and labels and drops the rows they belong to. A :class:`RecordSource` hands
those out next to it (:meth:`RecordSource.sides`), so a simulation can score with the task's own scorer.
"""

from __future__ import annotations

import copy
import dataclasses
from collections import defaultdict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd

from tabarena.pipeline.pipeline import NONE_REF
from tabarena.pipeline.post import pooled_oof

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from data_foundry.task import Predictions, SplitReference

    from tabarena.pipeline.element import ElementRef
    from tabarena.repository import EvaluationRepository
    from tabarena.run.record import RunRecord
    from tabarena.store.result_store import ResultStore

DEADLINE_CAUSES = ("hard_kill_timeout", "predict_timeout", "graceful_time_limit")
"""The exit causes of a run that ended at a time limit."""

RESULT_COLUMNS = (
    "dataset",
    "fold",
    "framework",
    "metric_error",
    "metric_error_val",
    "metric",
    "problem_type",
    "time_train_s",
    "time_infer_s",
)
"""The columns of a result row that every source fills."""


class PredictionSource(Protocol):
    """The results of some methods, as the evaluation repository takes them."""

    def results(self) -> pd.DataFrame:
        """One row per config and split with at least :data:`RESULT_COLUMNS`."""
        ...

    def artifacts(self) -> Iterator[dict[str, dict[int, dict[str, Any]]]]:
        """Per config and split: ``{dataset: {split index: simulation artifact}}`` with the validation and test
        predictions of the config and the labels of both row sets.
        """
        ...

    def hyperparameters(self) -> dict[str, dict[str, Any]]:
        """Per config name: its model type and hyperparameters."""
        ...


def config_name(method: str, config: int, seed_replicate: int = 0) -> str:
    """The name of a config in results: the method and the position in its config list."""
    tail = "" if seed_replicate == 0 else f"_s{seed_replicate}"
    return f"{method}_c{config}{tail}"


def split_index(reference: SplitReference) -> int:
    """The position of a split among the outer splits of its task, ordered by repeat and fold."""
    splits = sorted((facts.repeat, facts.fold) for facts in reference.spec.split_facts)
    return splits.index((reference.repeat, reference.fold))


def _plain(pred: Predictions, problem_type: str) -> np.ndarray:
    """A prediction as the repository stores it: one column for a binary task, the positive class."""
    values = np.asarray(pred.values)
    return values[:, 1] if problem_type == "binary" and values.ndim == 2 else values


def _labels(reference: SplitReference, rows: pd.Index) -> np.ndarray:
    """The labels of rows as the repository stores them: the class position for a classification."""
    info = reference.spec.info
    labels = reference.rows.loc[rows, info.target]
    if info.classes is None:
        return labels.to_numpy()
    return pd.Index(list(info.classes)).get_indexer(labels.to_numpy()).astype(np.int64)


@dataclass
class SplitSide:
    """What the repository drops of one split: the rows its arrays belong to, and what scores them.

    Attributes:
        reference: The labels, role columns and scoring columns of the split.
        val_rows: The row positions of the validation predictions, in the order of the stored arrays.
        test_rows: The row positions of the test predictions, in the order of the stored arrays.
        seed: The data seed of the split, the same for every config on it.
        post: Per config name, the calibrator and the decision rule of its pipeline as its record states them.
        parts: Per config name and row of ``val_rows``, the model that validated the row in the first repeat.
            Configs with the same inner folds share one array.
    """

    reference: SplitReference
    val_rows: np.ndarray
    test_rows: np.ndarray
    seed: int = 0
    post: dict[str, dict[str, ElementRef]] = field(default_factory=dict)
    parts: dict[str, np.ndarray] = field(default_factory=dict)


def charged_seconds(record: RunRecord) -> float:
    """The seconds a run used on the method's two clocks, fit and predict, with the stored seconds of cache hits.

    A run that ended at a time limit is charged the whole budget of the clock it was on. A failure that states
    no clocks (a launcher wrote it for an item it lost) is charged nothing.
    """
    failure, timing = record.failure, record.timing
    charged = {"fit": 0.0, "predict": 0.0}
    if timing is not None:
        charged = {"fit": timing.fit_s + timing.cached_fit_s, "predict": timing.predict_s + timing.cached_predict_s}
    if failure is not None:
        use = failure.budget_use or {}
        charged.update({clock: float(seconds) for clock, seconds in (use.get("charged") or {}).items()})
        if failure.exit_cause in DEADLINE_CAUSES:
            clock = "predict" if failure.exit_cause == "predict_timeout" or failure.stage == "predict" else "fit"
            limit = (use.get("budget") or {}).get(f"{clock}_s")
            if limit is not None:
                charged[clock] = max(float(limit), charged[clock])
    return float(charged["fit"] + charged["predict"])


class RecordSource:
    """The governing, successful records of one method in a result store.

    One split of a task has one set of validated rows in the repository. A method whose configs validated other
    rows on a split has one array group per set there, and :meth:`in_group` gives the source of one group.

    A config whose prediction is a label, or that reports no validation, has a result row and no arrays: the
    simulation cannot tune or ensemble with it, and it enters as a baseline.
    """

    def __init__(self, store: ResultStore, method: str, *, upload: str | None = None, **where: Any):
        """The records of ``method`` in ``store``.

        Args:
            store: The result store of an arena.
            method: The method.
            upload: An upload id; the live upload when ``None``.
            **where: Column values of the records to keep, such as ``dataset="credit_g"``.
        """
        self.store, self.method, self.upload = store, method, upload
        self._where = dict(where)
        self.rows = store.records(method, upload=upload, **{**where, "governs": True, "status": "ok"})
        self._references: dict[tuple, SplitReference] = {}
        self._records: list[RunRecord] | None = None
        self._sides: dict[tuple[str, int], SplitSide] | None = None

    def groups(self) -> pd.Series:
        """Per record, the array group it is in on its split: 0 for the rows the lowest config validated, then 1
        for the next other set of rows, and so on. A record without validation is in group 0.
        """
        rows = self.rows
        group = pd.Series(0, index=rows.index, dtype=np.int64)
        for _, split in rows.groupby(["dataset", "repeat", "fold"], sort=False):
            hashes = split.sort_values(["config", "seed_replicate"]).val_rows_hash.dropna().drop_duplicates()
            order = {value: position for position, value in enumerate(hashes)}
            group.loc[split.index] = split.val_rows_hash.map(order).fillna(0).astype(np.int64)
        return group

    def n_groups(self) -> int:
        """The array groups of the source: 1 unless configs validated other rows on some split."""
        return int(self.groups().max()) + 1 if len(self.rows) else 1

    def in_group(self, group: int) -> RecordSource:
        """The records of one array group, as a source of its own."""
        kept = copy.copy(self)
        kept.rows = self.rows[self.groups() == group].reset_index(drop=True)
        kept._records, kept._sides, kept._references = None, None, self._references
        return kept

    def records(self) -> list[RunRecord]:
        """The records, read once."""
        if self._records is None:
            keys = zip(
                self.rows.dataset,
                self.rows.repeat,
                self.rows.fold,
                self.rows.config,
                self.rows.seed_replicate,
                strict=True,
            )
            self._records = [
                self.store.record(
                    method=self.method,
                    dataset=dataset,
                    repeat=int(repeat),
                    fold=int(fold),
                    config=int(config),
                    seed_replicate=int(replicate),
                    upload=self.upload,
                )
                for dataset, repeat, fold, config, replicate in keys
            ]
        return self._records

    def reference(self, record: RunRecord) -> SplitReference:
        """The reference of a record's split, read once per split."""
        item = record.item
        key = (item.dataset, item.fit_key, item.repeat, item.fold)
        if key not in self._references:
            self._references[key] = self.store.reference(record)
        return self._references[key]

    def split_of(self, record: RunRecord) -> int:
        """The split index of a record in results: the position of its split among the task's outer splits.

        A converted record of an old arena keeps the split index of its old result.
        """
        stated = record.method_reported.get("legacy_split_idx")
        return split_index(self.reference(record)) if stated is None else int(stated)

    def attempts(self) -> pd.DataFrame:
        """One row per governing record of the method, failed ones included: what a tuning run was charged.

        Returns:
            ``dataset``, ``repeat``, ``outer_fold``, ``config``, ``seed_replicate``, ``framework``, ``status``,
            ``exit_cause``, ``val_error``, ``test_error``, ``val_rows_hash``, ``charged_s``
            (:func:`charged_seconds`) and ``predict_s`` (the predict clock of a run that finished).
        """
        frame = self.store.records(self.method, upload=self.upload, **{**self._where, "governs": True})
        rows = []
        for row in frame.itertuples(index=False):
            record = self.store.record(
                method=self.method,
                dataset=row.dataset,
                repeat=int(row.repeat),
                fold=int(row.fold),
                config=int(row.config),
                seed_replicate=int(row.seed_replicate),
                upload=self.upload,
            )
            timing = record.timing
            rows.append(
                {
                    "dataset": row.dataset,
                    "repeat": int(row.repeat),
                    "outer_fold": int(row.fold),
                    "config": int(row.config),
                    "seed_replicate": int(row.seed_replicate),
                    "framework": config_name(self.method, int(row.config), int(row.seed_replicate)),
                    "status": record.status,
                    "exit_cause": None if record.failure is None else record.failure.exit_cause,
                    "val_error": None if record.scores is None else record.scores.val_error,
                    "test_error": None if record.scores is None else record.scores.test_error,
                    "val_rows_hash": None if record.data is None else record.data.val_rows_hash,
                    "charged_s": charged_seconds(record),
                    "predict_s": None if timing is None else timing.predict_s + timing.cached_predict_s,
                }
            )
        columns = [
            "dataset",
            "repeat",
            "outer_fold",
            "config",
            "seed_replicate",
            "framework",
            "status",
            "exit_cause",
            "val_error",
            "test_error",
            "val_rows_hash",
            "charged_s",
            "predict_s",
        ]
        frame = pd.DataFrame(rows, columns=columns)
        return frame.astype({"val_error": "float64", "test_error": "float64", "predict_s": "float64"})

    def results(self) -> pd.DataFrame:
        """One row per record: :data:`RESULT_COLUMNS`, and the record's own key and facts under their names.

        The seconds include the stored seconds of feature-cache hits.
        """
        rows = []
        for record in self.records():
            item, scores, timing = record.item, record.scores, record.timing
            rows.append(
                {
                    "dataset": item.dataset,
                    "fold": self.split_of(record),
                    "framework": config_name(item.method, item.config, item.seed_replicate),
                    "metric_error": scores.test_error,
                    "metric_error_val": scores.val_error,
                    "metric": scores.metric,
                    "problem_type": record.data.problem_type,
                    "time_train_s": timing.fit_s + timing.cached_fit_s,
                    "time_infer_s": timing.predict_s + timing.cached_predict_s,
                    "method": item.method,
                    "config": item.config,
                    "repeat": item.repeat,
                    "outer_fold": item.fold,
                    "seed_replicate": item.seed_replicate,
                    "fit_key": item.fit_key,
                    "metric_error_raw": scores.test_error_raw,
                    "time_train_no_val_s": timing.fit_no_val_s,
                    "val_rows_hash": record.data.val_rows_hash,
                    "has_arrays": self._simulated(record),
                }
            )
        return pd.DataFrame(rows)

    @staticmethod
    def _simulated(record: RunRecord) -> bool:
        return record.data.val_rows_hash is not None

    def artifacts(self) -> Iterator[dict[str, dict[int, dict[str, Any]]]]:
        """The simulation artifact of every record with validation predictions that are no labels.

        Raises:
            ValueError: Two configs of one split validated other rows; the repository holds one validation row set
                per split, and :meth:`in_group` gives the source of each.
        """
        validated: dict[tuple, str] = {}
        sides: dict[tuple[str, int], SplitSide] = {}
        folds: dict[tuple, np.ndarray] = {}
        for record in self.records():
            if not self._simulated(record):
                continue
            item, reference = record.item, self.reference(record)
            held = self.store.arrays(record)
            pooled = pooled_oof(held.validation)
            if pooled.kind == "label" or held.pred_test.kind == "label":
                continue
            split = (item.dataset, item.repeat, item.fold)
            if validated.setdefault(split, record.data.val_rows_hash) != record.data.val_rows_hash:
                raise ValueError(
                    f"the configs of {self.method} on {item.dataset} r{item.repeat}_f{item.fold} validated other "
                    "rows; read each array group as a source of its own (in_group)."
                )
            info, name = reference.spec.info, config_name(item.method, item.config, item.seed_replicate)
            side = sides.setdefault(
                (item.dataset, self.split_of(record)),
                SplitSide(
                    reference,
                    val_rows=pooled.index.to_numpy(),
                    test_rows=held.pred_test.index.to_numpy(),
                    seed=record.seeds.data,
                ),
            )
            side.post[name] = {slot: record.pipeline.get(slot, NONE_REF) for slot in ("calibration", "decision")}
            if held.fit_rows is not None:
                shared = (*split, record.data.fold_of_hash)
                if shared not in folds or record.data.fold_of_hash is None:
                    at = held.fit_rows.get_indexer(pooled.index)
                    folds[shared] = np.asarray(held.validation.fold_of)[0][at].astype(np.int32)
                side.parts[name] = folds[shared]
            classes = None if info.classes is None else list(info.classes)
            artifact = {
                "pred_proba_dict_val": {name: _plain(pooled, info.problem_type)},
                "pred_proba_dict_test": {name: _plain(held.pred_test, info.problem_type)},
                "y_val": _labels(reference, pooled.index),
                "y_val_idx": pooled.index.to_numpy(),
                "y_test": _labels(reference, held.pred_test.index),
                "y_test_idx": held.pred_test.index.to_numpy(),
                "eval_metric": record.scores.metric,
                "problem_type": info.problem_type,
                "problem_type_transform": info.problem_type,
                "ordered_class_labels": classes,
                "ordered_class_labels_transformed": None if classes is None else list(range(len(classes))),
                "num_classes": None if classes is None else len(classes),
                "label": info.target,
            }
            yield {item.dataset: {self.split_of(record): artifact}}
        self._sides = sides

    def sides(self) -> dict[tuple[str, int], SplitSide]:
        """Per dataset and split index with arrays: the rows of the stored predictions and what scores them."""
        if self._sides is None:
            for _ in self.artifacts():
                pass
        return self._sides

    def hyperparameters(self) -> dict[str, dict[str, Any]]:
        """Per config name: the model type, AutoGluon's key and the config's hyperparameters."""
        out = {}
        for record in self.records():
            name = config_name(record.item.method, record.item.config, record.item.seed_replicate)
            method = record.method
            out.setdefault(
                name,
                {
                    "model_cls": None,
                    "model_type": method.model_type,
                    "ag_key": method.ag_key,
                    "name_prefix": record.item.method,
                    "hyperparameters": method.hyperparameters,
                },
            )
        return out


def sides_of(sources: Iterable[RecordSource]) -> dict[tuple[str, int], SplitSide]:
    """The split sides of some record sources as one table, for a repository that holds them all.

    Raises:
        ValueError: Two sources hold other rows for one split; they are of other array groups.
    """
    merged: dict[tuple[str, int], SplitSide] = {}
    for source in sources:
        for key, side in source.sides().items():
            if key not in merged:
                merged[key] = dataclasses.replace(side, post=dict(side.post), parts=dict(side.parts))
                continue
            held = merged[key]
            if not (np.array_equal(held.val_rows, side.val_rows) and np.array_equal(held.test_rows, side.test_rows)):
                raise ValueError(
                    f"two sources hold other rows for split {key[1]} of {key[0]}; they cannot share a repository."
                )
            held.post.update(side.post)
            held.parts.update(side.parts)
    return merged


def repository_of(
    sources: Iterable[PredictionSource], *, task_metadata: pd.DataFrame | None = None
) -> EvaluationRepository:
    """The evaluation repository of the results of some sources.

    A config with arrays becomes a config of the repository; a result row without arrays becomes a baseline.

    Raises:
        ValueError: Two sources give the same config on the same split, or validated other rows on a split.
    """
    from tabarena.repository import EvaluationRepository

    frames, artifacts, hyperparameters = [], [], {}
    held: dict[tuple, set[str]] = defaultdict(set)
    validated: dict[tuple, Any] = {}
    for source in sources:
        frames.append(source.results())
        hyperparameters.update(source.hyperparameters())
        for artifact in source.artifacts():
            for dataset, by_split in artifact.items():
                for split, content in by_split.items():
                    held[(dataset, split)].update(content["pred_proba_dict_test"])
                    rows = content.get("y_val_idx")
                    if rows is not None and not np.array_equal(validated.setdefault((dataset, split), rows), rows):
                        raise ValueError(
                            f"the configs of split {split} of {dataset} validated other rows; a repository holds "
                            "one array group."
                        )
            artifacts.append(artifact)
    results = pd.concat(frames, ignore_index=True)
    twice = results.duplicated(["dataset", "fold", "framework"])
    if twice.any():
        raise ValueError(f"two sources give {results[twice].framework.iloc[0]} on the same split.")
    in_arrays = [
        name in held[(dataset, fold)]
        for dataset, fold, name in zip(results.dataset, results.fold, results.framework, strict=True)
    ]
    configs, baselines = results[in_arrays], results[[not flag for flag in in_arrays]]
    return EvaluationRepository.from_raw(
        df_configs=configs.reset_index(drop=True) if len(configs) else None,
        df_baselines=baselines.reset_index(drop=True) if len(baselines) else None,
        results_lst_simulation_artifacts=artifacts or None,
        task_metadata=task_metadata,
        configs_hyperparameters={name: hp for name, hp in hyperparameters.items() if name in set(configs.framework)}
        or None,
    )
