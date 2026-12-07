"""The board of TabArena-v0.2 as the leaderboard Space reads a leaderboard: ``website_leaderboard.csv``.

A website row is a row of the board with the descriptor facts of its method next to the numbers. The numbers come
from an :class:`~tabarena.contexts.tabarena_v0pt2.evaluation.Evaluation`. The facts come from the registries
(``models/<key>/info.py``, ``systems/<key>/info.py``): the name a reader sees, who develops the method, its
license, its hardware and its entrant tags. Whether the results are verified is a fact of the upload, so it is
given by the caller (:meth:`tabarena.store.ResultStore.verified`).

The columns and their rounding are those of the tables of TabArena-v0.1 and BeyondArena
(:func:`tabarena.website.website_format.format_columns`), so the Space reads a table of v0.2 with the code it has.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from tabarena.contexts.tabarena_v0pt2.evaluation import PER_1K

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from tabarena.contexts.tabarena_v0pt2.evaluation import Evaluation

LEADERBOARD_FILE = "website_leaderboard.csv"
FACTS = (
    "display_name",
    "family",
    "Hardware",
    "MethodClass",
    "Tags",
    "Commercial",
    "License",
    "FitsAtPredict",
    "Organization",
    "Leakage",
    "LeakageDatasets",
)
"""The columns of :func:`method_facts`."""
WEBSITE_TIMES = {"time_train_s": "median_time_train_s_per_1K", "time_infer_s": "median_time_infer_s_per_1K"}
"""Per time column of a result, the column of a website table that holds its median seconds per 1,000 rows."""


def _metadata(name: str) -> Any | None:
    """The registry metadata of the model or the system ``name``; ``None`` when no registry holds it."""
    from tabarena.models.utils import get_model_info_from_name

    try:
        return get_model_info_from_name(name).method_metadata
    except (KeyError, ValueError):
        pass
    from tabarena.systems._registry import get_system_registry

    for info in get_system_registry().values():
        if info.config_generator.name == name:
            return info.method_metadata
    return None


def method_facts(methods: Iterable[str]) -> pd.DataFrame:
    """What the registries state about some methods, by method name: the descriptor columns of a website row.

    ``display_name`` is the name a reader sees and ``family`` the name the method's type is read from (the
    config type of a model). A method that no registry holds has its own name, the hardware ``Missing`` and no
    other fact, so a table of a method under development can still be written.
    """
    rows = {}
    for name in dict.fromkeys(methods):
        metadata = _metadata(name)
        if metadata is None:
            rows[name] = [name, name, "Missing", "model", "", True, "", False, "", "", ""]
            continue
        rows[name] = [
            metadata.display_name or name,
            metadata.config_type or name,
            str(metadata.compute).upper(),
            metadata.method_class,
            ";".join(metadata.tags),
            bool(metadata.commercial_use),
            metadata.license or "",
            bool(metadata.fits_at_predict),
            metadata.organization or "",
            metadata.leakage_evidence or "",
            ";".join(metadata.leakage_datasets or ()),
        ]
    return pd.DataFrame.from_dict(rows, orient="index", columns=list(FACTS))


def website_leaderboard(
    evaluation: Evaluation,
    view: str = "headline",
    *,
    verified: Mapping[str, bool] | None = None,
    facts: pd.DataFrame | None = None,
    include_type: bool = True,
    **options: Any,
) -> pd.DataFrame:
    """The leaderboard of one view as a table of the website.

    The name of a row is the name of its entry with the display name of its method, such as
    ``RealMLP (tuned@25 + ensemble)``. A row is a system when the board says so, which holds for a config-system
    too. The row of a partial method has the numbers of the board it was computed on
    (:meth:`Evaluation.leaderboard`).

    Args:
        evaluation: The evaluation.
        view: The view.
        verified: Per method, whether a maintainer has verified its upload; a method it does not name shows
            ``Unknown``.
        facts: The descriptor facts by method (:func:`method_facts`); read from the registries when ``None``.
        include_type: Whether the table has the descriptor columns the Space filters and labels by.
        **options: Passed to :meth:`Evaluation.leaderboard`. The reciprocal rank is always computed, because
            the table shows the harmonic rank.

    Returns:
        The table, by Elo. ``attrs["n_datasets"]`` is the number of datasets of the view.

    Raises:
        ValueError: The board has no Elo, which a website table needs.
    """
    from tabarena.website.website_format import Constants, format_columns, get_model_family, model_type_emoji

    if not options.get("include_elo", True):
        raise ValueError("a website table has the Elo of its entries: do not pass include_elo=False.")
    board = evaluation.leaderboard(view, **{**options, "include_mrr": True})
    entries = evaluation.entries.set_index("method")
    base = entries.base_method.reindex(board.index)
    facts = method_facts(base.unique()) if facts is None else facts
    held = facts.reindex(base.to_numpy())
    rows = board.rename_axis("method").reset_index()
    for seconds, (per_1k, _) in PER_1K.items():
        median = f"median_{per_1k}"  # bencheval's median over the datasets, next to its mean
        rows[WEBSITE_TIMES[seconds]] = rows[median] if median in rows else float("nan")
    system = (rows.kind == "system").to_numpy()
    families = [
        Constants.system if is_system else get_model_family(family)
        for is_system, family in zip(system, held.family, strict=True)
    ]
    state = {True: "✔️", False: "➖"}
    described = {
        "method": [
            entry.replace(name, shown, 1) if entry.startswith(name) else entry
            for entry, name, shown in zip(rows.method, base, held.display_name, strict=True)
        ],
        "Type": [model_type_emoji[family] for family in families],
        "TypeName": families,
        "Verified": [state.get((verified or {}).get(name), "Unknown") for name in base],
        "MethodClass": ["system" if is_system else "model" for is_system in system],
    }
    kept = [name for name in FACTS if name not in ("display_name", "family", "MethodClass")]
    rows = rows.assign(**described, **{name: held[name].to_numpy() for name in kept})
    table = format_columns(rows, include_type=include_type, include_imputed_in_name=True)
    table.attrs["n_datasets"] = int(board.n_datasets[~board.partial].max()) if (~board.partial).any() else 0
    return table


def write_website_leaderboard(table: pd.DataFrame, folder: str | Path) -> Path:
    """Write a website table into ``folder`` under the name the Space reads; returns the file."""
    from pathlib import Path

    path = Path(folder) / LEADERBOARD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path
