"""The replaceable elements of a TabArena run, their defaults and their checks."""

from __future__ import annotations

from tabarena.pipeline.element import ElementRef, element, from_ref, ref_of
from tabarena.pipeline.sampler import ContainerSample, RowSampler, StratifiedSubsample, stratified_positions
from tabarena.pipeline.validation import (
    DefaultValidation,
    Fold,
    Holdout,
    InnerSplits,
    KFold,
    ModelOOF,
    NoValidation,
    ValidationSplitter,
    blocked_folds,
    check_inner_splits,
    default_splits,
    forward_windows,
    group_kfold,
    rare_class_rows,
    stratified_kfold,
    tiny_rule,
)

__all__ = [
    "ContainerSample",
    "DefaultValidation",
    "ElementRef",
    "Fold",
    "Holdout",
    "InnerSplits",
    "KFold",
    "ModelOOF",
    "NoValidation",
    "RowSampler",
    "StratifiedSubsample",
    "ValidationSplitter",
    "blocked_folds",
    "check_inner_splits",
    "default_splits",
    "element",
    "forward_windows",
    "from_ref",
    "group_kfold",
    "rare_class_rows",
    "ref_of",
    "stratified_kfold",
    "stratified_positions",
    "tiny_rule",
]
