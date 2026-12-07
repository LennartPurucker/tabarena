"""The pages the leaderboard Space embeds for a board of TabArena-v0.2.

The Space shows a leaderboard as self-contained HTML pages: the table, an overview chart of it, the Pareto front
of error against time, and the matrix of win rates. They are the pages of TabArena-v0.1 and BeyondArena
(:mod:`tabarena.plot.interactive`), built here from a board of v0.2. The pages know three variants of a method, so
they are built for a table of one tuning view (:func:`tabarena.contexts.tabarena_v0pt2.website.website_rows`).

The tuning-trajectory page and the per-dataset browser are not built: they read the trajectory of a method over
its configs, which the legacy arenas compute from their own repository.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from tabarena.contexts.tabarena_v0pt2.evaluation import Evaluation

ARENA = "TabArena-v0.2"
TABLE_PAGE = "leaderboard_table.html"
OVERVIEW_PAGE = "leaderboard_overview_explorer.html"
PARETO_PAGE = "pareto_front_explorer.html"
WINRATE_PAGE = "winrate_explorer.html"
PAGES = (TABLE_PAGE, OVERVIEW_PAGE, PARETO_PAGE, WINRATE_PAGE)
"""The file names of the pages, as the Space asks for them."""
VARIANT_LABELS = {"default": "Default", "tuned": "Tuned", "tuned_ensemble": "Tuned + Ens."}
"""Per variant of an entry, how the charts label it."""
API_TAG = "closed-source-api"


def pareto_points(rows: pd.DataFrame) -> pd.DataFrame:
    """The points of the Pareto page: one per row of a board, with its Elo, its improvability and its times.

    The time axes are those the board has: the seconds to fit and to predict, per 1,000 rows and per task, as
    the median and the mean over the datasets. A board of v0.2 has no total of the two.

    Args:
        rows: The rows of a board (:func:`~tabarena.contexts.tabarena_v0pt2.website.website_rows`).
    """
    from tabarena.plot.interactive.pareto_explorer import X_AXIS_KEYS

    points = pd.DataFrame(
        {
            "method": rows.model,
            "variant": rows.variant.map(VARIANT_LABELS),
            "family": rows.TypeName,
            "api": [API_TAG in str(tags).split(";") for tags in rows.Tags],
            "imp": rows.improvability * 100,
            "elo": rows.elo,
            "imputed": rows.imputed.fillna(0.0) > 0,
            "imputed_pct": rows.imputed.fillna(0.0) * 100,
        }
    )
    for key in X_AXIS_KEYS:
        _, kind, *rest = key.split("_")
        column = ("" if "mean" in rest else "median_") + f"time_{kind}_s" + ("" if "task" in rest else "_per_1k")
        if column in rows:
            points[key] = rows[column].to_numpy()
    return points


def winrate_matrix(evaluation: Evaluation, rows: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """The share of cells on which a row of a board beats another, by the names of the rows.

    Args:
        evaluation: The evaluation.
        rows: The rows of a board (:func:`~tabarena.contexts.tabarena_v0pt2.website.website_rows`).
        results: The rows of the view the board was computed of (:meth:`Evaluation.view`). An entry of the
            board that is not in the view, such as the entry of a partial method, is in no comparison.
    """
    from bencheval.evaluator import BenchmarkEvaluator
    from tabarena.contexts.tabarena_v0pt2.evaluation import CELL

    names = dict(zip(rows.entry, rows.method, strict=True))
    held = results[results.method.isin(names)]
    held = held.assign(method=held.method.map(names))[["method", *CELL, "metric_error"]]
    evaluator = BenchmarkEvaluator(method_col="method", task_col="dataset", seed_column="fold")
    return evaluator.compute_winrate_matrix(results_per_task=held)


def website_pages(
    evaluation: Evaluation,
    rows: pd.DataFrame,
    table: pd.DataFrame,
    results: pd.DataFrame,
    *,
    label: str | None = None,
    arena: str = ARENA,
) -> dict[str, bytes]:
    """The pages of one leaderboard, by file name.

    Args:
        evaluation: The evaluation.
        rows: The rows of the board of one tuning view
            (:func:`~tabarena.contexts.tabarena_v0pt2.website.website_rows`).
        table: The website table of the same board.
        results: The rows of the view the board was computed of.
        label: What the leaderboard is of, such as ``temporal · small``; it ends the title of a page.
        arena: The name that starts the title of a page.

    Returns:
        The pages that could be built: the Pareto page needs a row with a time, and the win rates two rows.
        A method with a leakage warning is marked on every page.
    """
    from tabarena.plot.interactive._explorer_shared import inject_leakage
    from tabarena.plot.interactive.leaderboard_explorer import build_leaderboard_explorer_html
    from tabarena.plot.interactive.leaderboard_table import build_leaderboard_table_html
    from tabarena.plot.interactive.pareto_explorer import build_pareto_explorer_html
    from tabarena.plot.interactive.winrate_explorer import build_winrate_explorer_html
    from tabarena.website.process_artifacts_to_website import leakage_map

    def title(page: str) -> str:
        return f"{arena} {page}" + (f" — {label}" if label else "")

    points = pareto_points(rows)
    axes = [key for key in points.columns if key.startswith("x_") and (points[key] > 0).any()]
    matrix = winrate_matrix(evaluation, rows, results)
    systems = frozenset(rows.model[rows.MethodClass == "system"])
    with tempfile.TemporaryDirectory(prefix="tabarena_v0pt2_pages_") as tmp:
        folder = Path(tmp)
        build_leaderboard_table_html(table, save_path=folder / TABLE_PAGE, page_title=title("leaderboard table"))
        build_leaderboard_explorer_html(
            table, save_path=folder / OVERVIEW_PAGE, page_title=title("leaderboard explorer")
        )
        if axes:
            build_pareto_explorer_html(
                points, x_keys=axes, save_path=folder / PARETO_PAGE, title=label, page_title=title("Pareto explorer")
            )
        build_winrate_explorer_html(
            matrix,
            save_path=folder / WINRATE_PAGE,
            title=label,
            page_title=title("win-rate matrix"),
            system_names=systems,
        )
        flagged = leakage_map(table)
        pages = {}
        for name in PAGES:
            if (folder / name).is_file():
                page = (folder / name).read_text(encoding="utf-8")
                pages[name] = inject_leakage(page, flagged).encode("utf-8")
    return pages
