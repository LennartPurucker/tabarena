"""Systems: methods that do their own model selection, tuning and ensembling inside one budget."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from tabarena.method.settings import MethodSettings
from tabarena.pipeline import SYSTEM_PIPELINE

if TYPE_CHECKING:
    from data_foundry.task import TrainData

    from tabarena.method.context import FitContext
    from tabarena.method.report import Fitted


class SystemMethod(ABC):
    """Base class of a system. A model keeps subclassing AutoGluon's ``AbstractModel``.

    A system receives the sampled train rows as the container has them (no feature step runs unless its
    settings name one), builds whatever validation it wants, and returns a fitted object that predicts the
    test rows. What it reports about its validation is checked like a model's.
    """

    settings: ClassVar[MethodSettings] = MethodSettings(pipeline=SYSTEM_PIPELINE, seed_param=None)
    """The class's settings. The fields that describe an AutoGluon model have no reader for a system."""

    def __init__(self, hyperparameters: dict[str, Any] | None = None, *, settings: MethodSettings | None = None):
        self.hyperparameters = dict(hyperparameters or {})
        if settings is not None:
            self.settings = settings  # the resolved settings of this config

    def warmup(self, problem_type: str | None = None) -> None:
        """Imports, downloads and compilation that fit and predict need; sees no data. Not timed.

        ``problem_type`` is the task's when a task is known.
        """
        return

    @abstractmethod
    def fit(self, train: TrainData, *, ctx: FitContext) -> Fitted:
        """Fit on the sampled train rows within ``ctx.budget_s`` and report the validation that was done."""
