"""Toy train sides for the pipeline tests, with the fields of Data Foundry's ``TrainData``."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd


def toy_train(
    n: int = 240,
    *,
    problem: str = "binary",
    classes: int = 3,
    rare: tuple[int, ...] = (),
    groups: int | None = None,
    group_labels: str | None = None,
    units: int | None = None,
    time: str | None = None,
    gap: float | None = None,
    gap_unit: str | None = None,
    entities: int | None = None,
    outer: dict | None = None,
    seed: int = 0,
) -> SimpleNamespace:
    """A train side of ``n`` rows.

    Args:
        n: Number of rows.
        problem: ``binary``, ``multiclass`` or ``regression``.
        classes: Number of classes of a multiclass task.
        rare: For each entry, one more class with that many rows.
        groups: Number of groups; rows are spread over them at random.
        group_labels: ``per_sample`` or ``per_group``; with ``per_group`` every group has one label.
        units: Number of prediction units.
        time: ``datetime`` (one row per hour, three rows share each time) or ``numeric``.
        gap: The gap of the outer split.
        gap_unit: The unit of ``gap``.
        entities: Number of entities whose test rows the outer split keeps out of train.
        outer: Fields of the outer split that differ from 3 repeats of 3 folds.
        seed: Seed of the draw.
    """
    rng = np.random.default_rng(seed)
    index = pd.RangeIndex(n)
    group = None if groups is None else pd.Series(rng.integers(0, groups, n), index=index, name="group")
    if problem == "regression":
        y = pd.Series(rng.normal(size=n), index=index, name="target")
    else:
        k = 2 if problem == "binary" else classes
        if group_labels == "per_group":
            y = pd.Series(rng.integers(0, k, groups)[group.to_numpy()], index=index, name="target")
        else:
            y = pd.Series(rng.integers(0, k, n), index=index, name="target")
        y = y.map(lambda c: f"c{c}")
        at = 0
        for label, rows in enumerate(rare):
            y.iloc[at : at + rows] = f"rare{label}"
            if group is not None:
                group.iloc[at : at + rows] = groups + label  # a rare class lives in one group of its own
            at += rows
    times = None
    if time == "datetime":
        times = pd.Series(pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.permutation(n) // 3, unit="h"), index=index)
    elif time == "numeric":
        times = pd.Series((rng.permutation(n) // 3).astype(float), index=index)
    roles = SimpleNamespace(
        group=("group",) if groups is not None else (),
        group_labels=group_labels or ("per_sample" if groups is not None else None),
        time="time" if time else None,
        time_of="features" if time else None,
        gap=gap,
        gap_unit=gap_unit,
        unit="unit" if units is not None else None,
        entity="entity" if entities is not None else None,
        sample_weight=None,
        validation_weight=None,
    )
    kind = "temporal" if time else "grouped" if groups is not None else "iid"
    outer_split = {
        "kind": kind,
        "n_repeats": 3,
        "n_folds": 3,
        "test_fraction": 0.2,
        "stratified": problem != "regression",
    }
    info = SimpleNamespace(
        problem_type=problem,
        classes=None if problem == "regression" else tuple(sorted(y.unique())),
        target="target",
        column_roles=roles,
        outer=SimpleNamespace(**{**outer_split, **(outer or {})}),
    )
    return SimpleNamespace(
        X=pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)}, index=index),
        y=y,
        groups=group,
        time=times,
        units=None if units is None else pd.Series(rng.integers(0, units, n), index=index, name="unit"),
        entities=None if entities is None else pd.Series(rng.integers(0, entities, n), index=index, name="entity"),
        sample_weight=None,
        validation_weight=None,
        info=info,
    )
