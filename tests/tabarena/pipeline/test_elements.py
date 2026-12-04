from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tabarena.pipeline import (
    ContainerSample,
    DefaultValidation,
    Holdout,
    StratifiedSubsample,
    element,
    from_ref,
    ref_of,
    stratified_positions,
)

from .toy import toy_train


def test_a_reference_rebuilds_its_element():
    splitter = DefaultValidation(folds=5, temporal="forward", rare="fit_only")
    ref = ref_of(splitter)
    assert (ref.id, ref.version) == ("default_validation", 1)
    assert ref.params["folds"] == 5 and ref.params["stop_fraction"] is None
    assert from_ref(ref) == splitter
    assert from_ref({"id": "holdout", "version": 1, "params": {"fraction": 0.25}}) == Holdout(0.25)
    with pytest.raises(ValueError, match="No element"):
        from_ref({"id": "holdout", "version": 99, "params": {}})


def test_an_element_is_a_frozen_dataclass_with_a_unique_id():
    with pytest.raises(TypeError):

        @element("not_frozen", version=1)
        @dataclass
        class NotFrozen:
            x: int = 0

    with pytest.raises(ValueError, match="already"):

        @element("holdout", version=1)
        @dataclass(frozen=True)
        class Other:
            fraction: float = 0.1


def test_elements_nest_in_references():
    @element("test_outer", version=3)
    @dataclass(frozen=True)
    class Outer:
        inner: Holdout
        sizes: tuple = (1, 2)

    ref = ref_of(Outer(Holdout(0.5)))
    assert ref.params == {"inner": {"id": "holdout", "version": 1, "params": {"fraction": 0.5}}, "sizes": [1, 2]}
    assert from_ref(ref) == Outer(Holdout(0.5))


def test_stratified_positions():
    y = pd.Series(["a"] * 700 + ["b"] * 250 + ["c"] * 50)
    picked = stratified_positions(y, n=100, keep_whole=None, seed=1)
    assert len(picked) == 100 and len(set(picked)) == 100 and (np.diff(picked) > 0).all()
    assert y.iloc[picked].value_counts().to_dict() == {"a": 70, "b": 25, "c": 5}
    assert np.array_equal(picked, stratified_positions(y, n=100, keep_whole=None, seed=1))
    assert not np.array_equal(picked, stratified_positions(y, n=100, keep_whole=None, seed=2))
    renamed = y.map({"a": "z", "b": "y", "c": "x"})
    assert np.array_equal(picked, stratified_positions(renamed, n=100, keep_whole=None, seed=1))
    assert np.array_equal(stratified_positions(y, n=5000, keep_whole=None, seed=1), np.arange(1000))
    unit = pd.Series(np.arange(1000) // 30)
    whole = stratified_positions(y, n=100, keep_whole=unit, seed=1)
    assert (
        0 < len(whole) <= 100
        and (
            unit.iloc[whole].map(unit.value_counts()) == unit.iloc[whole].value_counts()[unit.iloc[whole]].to_numpy()
        ).all()
    )
    assert len(stratified_positions(y, n=10, keep_whole=unit, seed=1)) == 10  # no unit fits: the row count caps


def test_samplers():
    train = toy_train(1000, problem="multiclass")
    rows = SimpleNamespace(
        y=train.y, sampling_unit=None, info=train.info, default_rows=np.arange(0, 1000, 2), __len__=None
    )

    class Index(SimpleNamespace):
        def __len__(self) -> int:
            return len(self.y)

    rows = Index(**{k: v for k, v in vars(rows).items() if k != "__len__"})
    budget = SimpleNamespace(train=300, test=None)
    assert np.array_equal(ContainerSample()(rows, budget=budget, seed=1, ctx=None), np.arange(0, 1000, 2))
    assert len(StratifiedSubsample(max_rows=400)(rows, budget=budget, seed=1, ctx=None)) == 300
    assert len(StratifiedSubsample(max_rows=200)(rows, budget=None, seed=1, ctx=None)) == 200
    assert len(StratifiedSubsample(max_rows=5000)(rows, budget=None, seed=1, ctx=None)) == 1000
    assert not ContainerSample.seeded and StratifiedSubsample.seeded
