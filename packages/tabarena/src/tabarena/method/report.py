"""What a fitted method reports back to the run."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    import numpy as np
    from data_foundry.task import Predictions, TestData


@dataclass(frozen=True)
class Validation:
    """What a method reports about the validation it did."""

    oof: tuple[Predictions, ...]
    """Raw output, one layer per repeat; a layer's index names the rows that repeat validated."""
    fold_of: np.ndarray
    """``(repeats, train rows)``: the model that validated each row, numbered over all repeats; -1 where none did."""
    kind: Literal["kfold", "blocked", "forward", "holdout", "model_oof", "own"]
    fit_mask: np.ndarray | None = None
    """``(models, train rows)``: given when a model's fit side is not the rows it did not validate."""
    dropped: np.ndarray | None = None
    """Rows left out of every fit (a rare class under the default rule); ``fold_of`` is -1 for them."""
    pooled: Predictions | None = None
    """The method's own per-row mean of the layers, when it has one."""


class Fitted(Protocol):
    """A fitted method."""

    validation: Validation | None
    """``None``: the method did no validation, or reports none."""

    def prepare_predict(self) -> None:
        """Load for inference; not timed."""
        ...

    def predict(self, test: TestData) -> Predictions: ...

    def metadata(self) -> dict:
        """What the method reports about itself: API version, server timings."""
        ...
