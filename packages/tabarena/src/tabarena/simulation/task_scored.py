"""Simulated ensembles under the task's own scorer.

:class:`~tabarena.simulation.ensemble_selection_config_scorer.EnsembleScorer` scores with an AutoGluon metric it
looks up by name, on labels alone. The score of a TabArena-v0.2 task is a property of the task: the metric spec
with the scoring columns, weights and units of the rows. :class:`TaskScoredEnsembleScorer` selects an ensemble
with that scorer on the validated rows, fits calibration and the decision rule again on the ensemble's validation
prediction, and scores the test prediction as a run does.

The repository holds predictions and labels without their rows, so the scorer takes the rows of every split next
to it (``sides``, from :func:`tabarena.store.sides_of`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from autogluon.core.metrics import _PredictScorer, _ProbaScorer
from data_foundry.task import Predictions

from tabarena.method import Validation
from tabarena.pipeline.element import from_ref
from tabarena.pipeline.pipeline import NONE_REF
from tabarena.pipeline.post import as_scored, fit_post, validation_error
from tabarena.run.sampled_test import positions_in
from tabarena.simulation.ensemble_selection_config_scorer import EnsembleScorer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from data_foundry.task import Scorer, TaskInfo

    from tabarena.repository import EvaluationRepository
    from tabarena.store.source import SplitSide


def task_predictions(values: Any, info: TaskInfo, rows: np.ndarray, *, labels: bool = False) -> Predictions:
    """A prediction in the repository's layout as the task's scorer takes it.

    Args:
        values: Values of a regression, class probabilities (one column of the positive class for a binary
            task), or class positions when ``labels`` is set.
        info: The task's info.
        rows: The row positions of the values.
        labels: The values are class positions, as AutoGluon turns probabilities into labels.
    """
    values, index = np.asarray(values), pd.Index(rows)
    if info.problem_type == "regression":
        return Predictions(values, kind="value", index=index)
    if labels:
        return Predictions(np.asarray(info.classes)[values.astype(np.int64)], kind="label", index=index)
    if values.ndim == 1:
        values = np.column_stack([1.0 - values, values])
    return Predictions(values, kind="proba", index=index)


def _unused(*_args: Any, **_kwargs: Any) -> float:
    raise NotImplementedError("the task metric overrides __call__.")


class _TaskMetric:
    """The scorer of a task on fixed rows, as the AutoGluon metric an ensembler calls.

    An ensembler passes labels and predictions without rows. The metric scores every call on the rows it is
    bound to and holds only the number of labels against them, so it is for callers that keep the row order of
    the repository's arrays.
    """

    def __init__(self, scorer: Scorer, info: TaskInfo, rows: np.ndarray):
        super().__init__(name=f"task_{info.metric.name}", score_func=_unused, optimum=0, sign=-1)
        self.scorer, self.info, self.rows = scorer, info, np.asarray(rows)
        self.calls = 0

    def __call__(self, y_true: Any, y_pred: Any, sample_weight: Any = None, **kwargs: Any) -> float:
        """The task score of ``y_pred`` on the bound rows, higher is better: the negated error."""
        if len(y_true) != len(self.rows):
            raise ValueError(f"{self.name}: called with {len(y_true):,} labels while bound to {len(self.rows):,} rows.")
        self.calls += 1
        labels = self.info.problem_type != "regression" and self.info.metric.prediction == "label"
        return -float(self.scorer(task_predictions(y_pred, self.info, self.rows, labels=labels)))


class _TaskProbaMetric(_TaskMetric, _ProbaScorer):
    pass


class _TaskPredictMetric(_TaskMetric, _PredictScorer):
    pass


def task_metric(scorer: Scorer, info: TaskInfo, rows: np.ndarray) -> _TaskMetric:
    """The scorer of a task, bound to ``rows``, as an AutoGluon metric.

    It asks for probabilities when the task's metric takes them, and otherwise for labels or values.
    """
    proba = info.problem_type != "regression" and info.metric.prediction == "proba"
    return (_TaskProbaMetric if proba else _TaskPredictMetric)(scorer, info, rows)


class TaskScoredEnsembleScorer(EnsembleScorer):
    """An ensemble scorer whose every number comes from the task's scorer.

    The ensemble is selected on the validated rows of the split with the task's scorer. Calibration and the
    decision rule are then fitted on the ensemble's validation prediction, with the elements and the inner folds
    of the member that has the largest weight, and each is kept only when it helps, as in a run. The test error
    is the split's own score of the post-processed test prediction. An ensemble of one config therefore has the
    errors of that config's record.

    Args:
        repo: The repository with the raw predictions.
        sides: Per dataset and split index, the rows of the stored arrays and the split's reference.
        task_metrics_metadata: Not read; accepted because the repository passes it.
        **kwargs: Arguments of :class:`EnsembleScorer`. ``optimize_on`` has to stay ``"val"``.
    """

    def __init__(
        self,
        repo: EvaluationRepository,
        sides: Mapping[tuple[str, int], SplitSide],
        task_metrics_metadata: Any = None,
        **kwargs: Any,
    ):
        super().__init__(repo=repo, task_metrics_metadata=task_metrics_metadata, **kwargs)
        if self.optimize_on != "val":
            raise ValueError("an ensemble under the task scorer is selected on validated rows only.")
        self.sides = sides

    def evaluate_task(self, dataset: str, fold: int, models: list[str]) -> dict[str, object]:
        """Select, post-process and score the ensemble of ``models`` on one split.

        Returns:
            ``metric_error`` and ``metric_error_val`` as the task scores them, ``metric_error_raw`` (the test
            error before calibration and the decision rule), ``post_report`` (what was tried and kept),
            ``post_of`` (the member whose elements were used), and the weights as :class:`EnsembleScorer` gives
            them.

        Raises:
            KeyError: ``sides`` has no entry of the split.
        """
        if (dataset, fold) not in self.sides:
            raise KeyError(f"no rows are known for split {fold} of {dataset}: the scorer was given no side of it.")
        side = self.sides[dataset, fold]
        info = side.reference.spec.info
        models_og = models
        models = self.apply_patience(dataset=dataset, models=models)
        kept = self.filter_models(dataset=dataset, fold=fold, models=models)
        models, kept_idx = self._get_models_filtered_idx(models=models, models_filtered=kept)
        pred_val, pred_test = self.get_preds_from_models(dataset=dataset, fold=fold, models=models)

        train = side.reference.train_rows(side.val_rows)
        metric = task_metric(train.scorer, info, side.val_rows)
        ensembler = self.get_ensembler_cls_for_task(dataset=dataset, fold=fold, models=models)(
            problem_type=info.problem_type,
            metric=metric,
            **self.get_ensembler_kwargs_for_task(dataset=dataset, fold=fold, models=models),
        )
        ensembler.fit(predictions=pred_val, labels=self.repo.labels_val(dataset=dataset, fold=fold))
        # stored predictions are float32, and so is what a run post-processes and scores
        oof = task_predictions(ensembler.predict_proba(pred_val).astype(np.float32), info, side.val_rows)
        raw = task_predictions(ensembler.predict_proba(pred_test).astype(np.float32), info, side.test_rows)

        weights = ensembler.model_weights()
        heaviest = models[int(np.argmax(weights))] if weights is not None else models[0]
        refs = side.post[heaviest]
        calibration, decision = (None if refs[slot] == NONE_REF else from_ref(refs[slot]) for slot in refs)
        # the kept-or-not check holds rows out as the inner folds of the heaviest member did
        parts = side.parts.get(heaviest)
        at = pd.Index(side.val_rows).get_indexer(train.y.index)
        fold_of = np.zeros(len(train), dtype=np.int64) if parts is None else parts[at]
        report = Validation(oof=(oof,), fold_of=fold_of[None, :], kind="own")
        post = fit_post(calibration, decision, report, train, seed=side.seed)
        rows = positions_in(side.reference.positions("test"), side.test_rows)  # a study predicts a sample
        scores = side.reference.score(post.transform(raw), raw=as_scored(raw, info), rows=rows)

        results: dict[str, object] = {
            "metric_error": scores.test_error,
            "metric_error_raw": scores.test_error_raw,
            "metric_error_val": validation_error(post, oof, train),
            "post_report": post.report,
            "post_of": heaviest,
            "ensemble_models_used": ensembler.models_used(),
        }
        if weights is not None:
            results["ensemble_weights"] = weights
        return self._remap_ensemble_results_to_models(results, models_og=models_og, models_filtered_idx=kept_idx)
