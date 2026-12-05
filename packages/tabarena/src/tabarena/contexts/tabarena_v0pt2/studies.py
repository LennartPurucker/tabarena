"""Studies: the results of a plan that departs from the arena, read next to those of the board.

A study is a plan with other settings of a method, another budget policy or other seeds. Its results are stored
under its name (:func:`tabarena.store.layout.study_arena`) and are in no leaderboard. The functions here put the
entries of a study next to the board entries of the same methods.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

from tabarena.contexts.tabarena_v0pt2.tuning import COLUMNS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tabarena.contexts.tabarena_v0pt2.context import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2.subsets import Subset
    from tabarena.store import ResultStore

STUDY_COLUMNS = (*COLUMNS, "study", "seed_replicate")
"""The columns of :func:`study_entries`: the entry columns, the study (empty on the board), the seed replicate."""
ENTRY = ["method", "base_method", "dataset"]
SPLIT = ["repeat", "outer_fold"]


def study_entries(
    context: TabArenaV0pt2Context,
    store: ResultStore,
    name: str,
    methods: Sequence[str],
    *,
    subset: str | Subset = "full",
    seed_replicates: Sequence[int] = (0,),
    workers: int = 1,
) -> pd.DataFrame:
    """The entries of some methods under a study, and their board entries (:meth:`TabArenaV0pt2Context.study`)."""
    sides = ((store.of_study(""), "", (0,)), (store.of_study(name), name, tuple(seed_replicates)))
    frames = []
    for method in methods:
        for side, study, replicates in sides:
            for replicate in replicates:
                try:
                    found = context.entries(side, method, subset=subset, workers=workers, seed_replicate=replicate)
                except FileNotFoundError:  # this side has no upload of the method
                    break
                frames.append(found.assign(study=study, seed_replicate=replicate))
    frames = [frame for frame in frames if len(frame)]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=list(STUDY_COLUMNS))


def _errors(entries: pd.DataFrame, by: str | pd.Series) -> pd.DataFrame:
    """The error of every finished entry on every split, one column per value of ``by``."""
    done = entries[entries.status == "ok"]
    done = done.assign(metric_error=done.metric_error.astype(float))
    by = by if isinstance(by, str) else by.loc[done.index]
    return done.pivot_table(index=[*ENTRY, *SPLIT], columns=by, values="metric_error", aggfunc="mean")


def against_board(entries: pd.DataFrame) -> pd.DataFrame:
    """Per entry and dataset: the error on the board and under the study, on the splits both have.

    Args:
        entries: :func:`study_entries` of one study.

    Returns:
        ``method`` (the entry), ``base_method``, ``dataset``, ``n_splits``, ``error_board``, ``error_study`` and
        ``difference``. The errors are means over the splits with a finished entry on both sides, and the
        study's also over its seed replicates. ``difference`` is the study's error minus the board's: below
        zero, the study has the lower error. An entry without such a split has no row.
    """
    columns = [*ENTRY, "n_splits", "error_board", "error_study", "difference"]
    per_split = _errors(entries, entries.study.eq("").map({True: "board", False: "study"}).rename("side"))
    if not {"board", "study"} <= set(per_split.columns):
        return pd.DataFrame(columns=columns)
    both = per_split.dropna(subset=["board", "study"])
    out = both.groupby(level=ENTRY).agg(
        n_splits=("board", "size"), error_board=("board", "mean"), error_study=("study", "mean")
    )
    out["difference"] = out.error_study - out.error_board
    return out.reset_index()[columns]


def seed_spread(entries: pd.DataFrame) -> pd.DataFrame:
    """Per entry and dataset: how far the error moves with the seed.

    The rows of the board are seed replicate 0 and count as one replicate next to those of the study, so the
    table is for a study that changes the seeds and nothing else.

    Args:
        entries: :func:`study_entries` of a seed study.

    Returns:
        ``method`` (the entry), ``base_method``, ``dataset``, ``n_replicates``, ``error_mean`` and ``error_std``.
        The error of a replicate is its mean over the splits on which every replicate has a finished entry; the
        table gives the mean and the sample standard deviation of that error over the replicates. Rows that
        hold one replicate give an empty table.
    """
    columns = [*ENTRY, "n_replicates", "error_mean", "error_std"]
    per_split = _errors(entries, "seed_replicate")
    if per_split.shape[1] < 2:
        return pd.DataFrame(columns=columns)
    of_replicate = per_split.dropna().groupby(level=ENTRY).mean()
    out = pd.DataFrame(
        {
            "n_replicates": per_split.shape[1],
            "error_mean": of_replicate.mean(axis=1),
            "error_std": of_replicate.std(axis=1, ddof=1),
        }
    )
    return out.reset_index()[columns]
