"""The pipeline of a run: one element per stage, each with a default that a method or a study can replace."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tabarena.pipeline.element import ElementRef, from_ref, ref_of
from tabarena.pipeline.features import DatetimeParts, FeatureSteps, GroupContext, TfidfText, Types
from tabarena.pipeline.final import Auto, FinalModel
from tabarena.pipeline.post import (
    Calibrator,
    DecisionRule,
    FittedPost,
    Temperature,
    Threshold,
    fit_post,
    stored_post,
)
from tabarena.pipeline.sampler import ContainerSample, RowSampler
from tabarena.pipeline.special import SmilesDescriptors, SpectrumBasic
from tabarena.pipeline.validation import DefaultValidation, ValidationSplitter
from tabarena.pipeline.weighting import PassOrResample, Weighting

if TYPE_CHECKING:
    from data_foundry.task import TaskInfo, TrainData

    from tabarena.method import Validation

DEFAULT_FEATURES = FeatureSteps(
    (
        ("types", Types()),
        ("text", TfidfText()),
        ("datetime", DatetimeParts()),
        ("smiles", SmilesDescriptors()),
        ("spectrum", SpectrumBasic()),
        ("group_context", GroupContext()),
    )
)
"""The feature steps of a model: the rows reach its fit with these applied."""
NO_FEATURES = FeatureSteps(())
"""No feature step: the method receives the columns of the container."""
NONE_REF = ElementRef("none", 1, {})
"""How a record stores a stage that is switched off."""


@dataclass(frozen=True)
class Pipeline:
    """The seven replaceable elements of a run."""

    # The defaults are frozen dataclasses, so one shared instance per default is safe.
    sampler: RowSampler = ContainerSample()  # noqa: RUF009
    validation: ValidationSplitter = DefaultValidation()  # noqa: RUF009
    final: FinalModel = Auto()  # noqa: RUF009
    features: FeatureSteps = DEFAULT_FEATURES
    weighting: Weighting = PassOrResample()  # noqa: RUF009
    calibration: Calibrator | None = Temperature()  # noqa: RUF009
    decision: DecisionRule | None = Threshold()  # noqa: RUF009

    def replace(self, **elements: Any) -> Pipeline:
        """The same pipeline with other elements under the given names."""
        return dataclasses.replace(self, **elements)

    def with_params(self, params: dict[str, Any]) -> Pipeline:
        """The same pipeline with parameters set by dotted keys.

        ``validation.folds`` sets a parameter of an element, ``features.text.n_components`` one of a feature
        step. A key that names an element alone takes the element, its reference, or ``None``.
        """
        out = self
        for key, value in params.items():
            name, _, rest = key.partition(".")
            current = getattr(out, name)
            if not rest:
                new = from_ref(value) if isinstance(value, (ElementRef, dict)) else value
            elif name == "features":
                step, _, param = rest.partition(".")
                new = current.swap(step, dataclasses.replace(current[step], **{param: value}))
            else:
                new = dataclasses.replace(current, **{rest: value})
            out = out.replace(**{name: new})
        return out

    def refs(self) -> dict[str, ElementRef]:
        """Every element as a record stores it."""
        elements = {f.name: getattr(self, f.name) for f in dataclasses.fields(self)}
        return {name: NONE_REF if e is None else ref_of(e) for name, e in elements.items()}

    @classmethod
    def from_refs(cls, refs: dict[str, ElementRef | dict]) -> Pipeline:
        """Rebuild a recorded pipeline."""
        refs = {name: ElementRef(**ref) if isinstance(ref, dict) else ref for name, ref in refs.items()}
        return cls(**{name: None if ref == NONE_REF else from_ref(ref) for name, ref in refs.items()})

    def fit_post(self, validation: Validation | None, train: TrainData, *, seed: int = 0) -> FittedPost:
        """Fit calibration and the decision rule on the validated rows; each is kept only when it helps."""
        return fit_post(self.calibration, self.decision, validation, train, seed=seed)

    def stored_post(self, params: dict[str, Any], info: TaskInfo) -> FittedPost:
        """Calibration and the decision rule of a finished run, from the fitted states its record stores."""
        return stored_post(self.calibration, self.decision, params, info)


DEFAULT_PIPELINE = Pipeline()
"""The pipeline of a model that states nothing else."""
SYSTEM_PIPELINE = Pipeline(features=NO_FEATURES, calibration=None, decision=None)
"""The pipeline of a system: it does its own feature work and its own post-processing."""
