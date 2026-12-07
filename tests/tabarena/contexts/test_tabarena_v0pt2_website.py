"""The website tables of a v0.2 board: the columns the leaderboard Space reads and the folders it filters by."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2 import EvaluationSettings, Subset
from tabarena.contexts.tabarena_v0pt2.website import (
    GRID_AXES,
    LEADERBOARD_FILE,
    N_DATASETS_FILE,
    cell_path,
    grid_cells,
    method_facts,
    pool_entries,
    view_entries,
    website_leaderboard,
    website_rows,
    write_website_grid,
    write_website_leaderboard,
)
from tabarena.contexts.tabarena_v0pt2.website_pages import (
    PAGES,
    TABLE_PAGE,
    WINRATE_PAGE,
    pareto_points,
    website_pages,
    winrate_matrix,
)
from tabarena.store import ResultStore, layout, write_references
from tabarena.website.page_pack import PAGES_FILE, read_page_pack
from tabarena.website.website_format import Constants, format_leaderboard
from tests.tabarena.store.conftest import host
from tests.tabarena.store.helpers import ARENA, RELEASE, register_toys, release, run

DATASETS = ("toy_binary", "toy_reg")
TWO_SPLITS = Subset("two", tasks=lambda spec: spec.name in DATASETS, splits=lambda spec: [(0, 0), (0, 1)])
REFERENCE = "ToySystem (default)"


@pytest.fixture(scope="module")
def evaluation(tmp_path_factory):
    """Two configs of two methods on two splits of two tasks, evaluated."""
    tmp = tmp_path_factory.mktemp("website")
    with pytest.MonkeyPatch.context() as monkeypatch:
        register_toys()
        release(tmp, monkeypatch)
        for method in ("ToySystem", "ToyTuned"):
            for dataset in DATASETS:
                for fold in (0, 1):
                    for config in (0, 1):
                        run(tmp, method, dataset, config=config, fold=fold)
            host(tmp, method, name=method)
        write_references(RELEASE, tmp / "bucket", datasets=list(DATASETS))
        store = ResultStore(tmp / "bucket", ARENA)
        context = TabArenaV0pt2Context(RELEASE, n_configs=2)
        settings = EvaluationSettings(reference=(REFERENCE,))
        evaluated = context.evaluate(store, ["ToySystem", "ToyTuned"], subset=TWO_SPLITS, settings=settings)
        # Both toys are systems to a run; the board of this test holds one of them as a model.
        kind = evaluated.entries.base_method.map({"ToySystem": "system", "ToyTuned": "model"})
        yield store, dataclasses.replace(evaluated, entries=evaluated.entries.assign(kind=kind))


def test_the_facts_of_a_method_come_from_its_registry_entry():
    facts = method_facts(["LightGBM", "AutoGluon", "NoSuchMethod", "LightGBM"])

    assert list(facts.index) == ["LightGBM", "AutoGluon", "NoSuchMethod"]
    lightgbm, autogluon, unknown = (facts.loc[name] for name in facts.index)
    assert (lightgbm.display_name, lightgbm.family, lightgbm.Hardware) == ("LightGBM", "GBM", "CPU")
    assert (lightgbm.MethodClass, lightgbm.Organization, lightgbm.License) == ("model", "Microsoft", "MIT")
    assert (autogluon.MethodClass, autogluon.Hardware, autogluon.Organization) == ("system", "GPU", "Amazon")
    assert autogluon.display_name.startswith("AutoGluon")
    assert (unknown.display_name, unknown.Hardware, unknown.Tags) == ("NoSuchMethod", "Missing", "")


def test_a_board_is_written_in_the_columns_the_space_reads(evaluation, tmp_path):
    store, evaluated = evaluation
    board = evaluated.leaderboard()
    assert board.imputed.eq(0).all(), "nothing failed, so no cell of a row is imputed"
    verified = {name: store.verified(name) for name in ("ToySystem", "ToyTuned")}
    assert verified == {"ToySystem": False, "ToyTuned": False}

    table = website_leaderboard(evaluated, verified={"ToySystem": True, "ToyTuned": False})

    legacy = pd.DataFrame(
        {
            "method": ["a"],
            "elo": [1000.0],
            "elo+": [1.0],
            "elo-": [1.0],
            "normalized-error": [0.0],
            "mrr": [1.0],
            "rank": [1.0],
            "improvability": [0.0],
            "median_time_train_s_per_1K": [1.0],
            "median_time_infer_s_per_1K": [1.0],
        }
    )
    assert list(table.columns) == list(format_leaderboard(legacy, include_type=True).columns)
    assert table.attrs["n_datasets"] == 2
    assert set(table.Model) == set(board.index), "a toy is in no registry and keeps its name"
    assert table["Elo [⬆️]"].is_monotonic_decreasing
    rows = table.set_index("Model")
    assert rows.loc[REFERENCE, "Elo [⬆️]"] == 1000
    assert rows.loc[REFERENCE, ["MethodClass", "TypeName", "Verified"]].tolist() == ["system", Constants.system, "✔️"]
    tuned = rows[rows.index.str.startswith("ToyTuned")]
    assert "ToyTuned (default)" in tuned.index and len(tuned) == (board.kind == "model").sum()
    assert set(tuned.MethodClass) == {"model"} and set(tuned.Verified) == {"➖"}
    assert set(tuned.TypeName) == {Constants.other}, "the type of a model is read from its name"
    assert set(tuned.Hardware) == {"Missing"}
    per_1k = board["median_time_train_s_per_1k"].round(2)
    assert rows["Median Train Time (s/1K) [⬇️]"].to_dict() == pytest.approx(per_1k.to_dict())
    assert rows["Score [⬆️]"].to_dict() == pytest.approx((1 - board["normalized-error"]).round(3).to_dict())
    assert set(website_leaderboard(evaluated).Verified) == {"Unknown"}

    pointer = Path(store.root) / layout.current_key(ARENA, "ToySystem")
    pointer.write_text(json.dumps(json.loads(pointer.read_text()) | {"verified": True}))
    context = TabArenaV0pt2Context(RELEASE, n_configs=2)
    every_entry = context.website_leaderboard(store, evaluated, tuning=None)
    assert every_entry.set_index("Model").Verified.to_dict() == rows.Verified.to_dict()

    assert view_entries(evaluated, "2") == [name for name in evaluated.entries.method if "@T" not in name]
    one_view = context.website_leaderboard(store, evaluated)
    assert sorted(one_view.Model) == sorted(
        f"{method} ({variant})"
        for method in ("ToySystem", "ToyTuned")
        for variant in ("default", "tuned", "tuned + ensembled")
    ), "the tuning view of the arena's config count, named as the Space names the variants"
    in_time = website_leaderboard(evaluated, tuning="T").set_index("Model")
    board_of_time = evaluated.leaderboard(entries=view_entries(evaluated, "T"))
    assert in_time.loc["ToyTuned (tuned)", "Elo [⬆️]"] == round(board_of_time.loc["ToyTuned (tuned@T)", "elo"])

    facts = method_facts(["ToySystem", "ToyTuned"])
    facts.loc["ToyTuned", ["display_name", "Organization"]] = ["Toy Tuned", "Toys"]
    named = website_leaderboard(evaluated, facts=facts, kinds=["model"])
    assert set(named.Model) == {name.replace("ToyTuned", "Toy Tuned") for name in tuned.index}
    assert set(named.Organization) == {"Toys"}
    with pytest.raises(ValueError, match="Elo"):
        website_leaderboard(evaluated, include_elo=False)

    path = write_website_leaderboard(table, tmp_path / "cell")
    assert path == tmp_path / "cell" / LEADERBOARD_FILE
    assert list(pd.read_csv(path).columns) == list(table.columns)


def test_the_cells_of_the_grid_are_read_from_the_catalog():
    catalog = pd.DataFrame(
        {
            "name": ["wide_text", "small_time", "big_groups", "tiny_iid"],
            "split_kind": ["iid", "temporal", "grouped", "iid"],
            "n_train_max": [20_000, 5_000, 400_000, 1_000],
            "n_features": [101, 12, 100, 3],
            "feature_kinds": ["numeric: 100, text: 1", "datetime: 1, numeric: 11", "numeric: 100", "categorical: 3"],
            "problem_type": ["binary", "regression", "multiclass", "binary"],
        }
    )

    cells = grid_cells(catalog)

    everything = ("all", "all", "all", "all")
    assert next(iter(cells)) == everything and cells[everything] == sorted(catalog.name)
    assert all(len(cell) == len(GRID_AXES) for cell in cells)
    assert cells["random", "all", "all", "all"] == ["tiny_iid", "wide_text"]
    assert cells["all", "tiny", "all", "all"] == ["tiny_iid"], "1,000 rows are tiny, 1,001 are small"
    assert cells["all", "large", "low-dim", "multiclass"] == ["big_groups"], "100 features are low-dimensional"
    assert cells["all", "all", "high-dim", "all"] == cells["all", "all", "text", "all"] == ["wide_text"]
    assert cells["all", "all", "all", "classification"] == ["big_groups", "tiny_iid", "wide_text"]
    assert cells["temporal", "small", "low-dim", "regression"] == ["small_time"]
    assert ("temporal", "all", "all", "binary") not in cells, "a cell without a dataset is left out"
    assert cell_path(("temporal", "small", "low-dim", "regression")) == Path(
        "split_temporal/size_small/features_low-dim/tasks_regression"
    )


def test_an_entry_competes_in_the_pools_its_kind_and_the_tags_of_its_method_allow(evaluation):
    _, evaluated = evaluation
    entries = evaluated.entries
    models = set(entries[entries.kind == "model"].method)

    pools = pool_entries(evaluated)

    assert set(pools["models"]) == models and set(pools["models_noleak"]) == models
    assert set(pools["open"]) == set(entries.method), "the pool with the systems that have no LLM"
    assert set(pools["llm"]) == models and set(pools["api"]) == models

    facts = method_facts(["ToySystem", "ToyTuned"])
    facts.loc["ToyTuned", ["Tags", "Leakage"]] = ["closed-source-api", "its prior was trained on one dataset"]
    behind_an_api = pool_entries(evaluated, facts)
    assert behind_an_api["models"] == [] and set(behind_an_api["api"]) == models
    assert set(behind_an_api["open_api"]) == set(entries.method)
    assert set(behind_an_api["open_api_noleak"]) == set(entries.method) - models


def test_the_grid_is_one_table_per_pool_and_cell_with_the_datasets_of_each(evaluation, tmp_path):
    store, evaluated = evaluation
    context = TabArenaV0pt2Context(RELEASE, n_configs=2)
    catalog = context.catalog()
    assert {"toy_binary", "toy_multi", "toy_reg"} <= set(catalog.name), "toy_multi is in the release and not evaluated"

    counts = context.write_website_grid(store, evaluated, tmp_path / "site")

    everything = cell_path(("all", "all", "all", "all"))
    regression = cell_path(("all", "all", "all", "regression"))
    assert counts[Path("entrants_open") / everything] == 2 and counts[Path("entrants_open") / regression] == 1
    assert not any("tasks_multiclass" in str(path) for path in counts), "no evaluated dataset is multiclass"
    assert json.loads((tmp_path / "site" / N_DATASETS_FILE).read_text()) == {
        path.as_posix(): n for path, n in counts.items()
    }
    for path in counts:
        assert (tmp_path / "site" / path / LEADERBOARD_FILE).is_file()

    whole = pd.read_csv(tmp_path / "site" / "entrants_open" / everything / LEADERBOARD_FILE)
    table = context.website_leaderboard(store, evaluated)
    assert whole.Model.tolist() == table.Model.tolist()
    assert whole["Elo [⬆️]"].tolist() == table["Elo [⬆️]"].tolist()
    one = pd.read_csv(tmp_path / "site" / "entrants_open" / regression / LEADERBOARD_FILE)
    on_regression = website_leaderboard(evaluated.on(["toy_reg"]), tuning="2")
    assert one.set_index("Model")["Elo [⬆️]"].to_dict() == on_regression.set_index("Model")["Elo [⬆️]"].to_dict()
    models = pd.read_csv(tmp_path / "site" / "entrants_models" / everything / LEADERBOARD_FILE)
    assert set(models.MethodClass) == {"model"}
    assert sorted(models.Model) == ["ToyTuned (default)", "ToyTuned (tuned + ensembled)", "ToyTuned (tuned)"]

    version, pages = read_page_pack(tmp_path / "site" / PAGES_FILE)
    assert version and set(pages) == {f"{path.as_posix()}/{name}" for path in counts for name in PAGES}
    of_table = pages[f"entrants_open/{everything.as_posix()}/{TABLE_PAGE}"].decode()
    assert "TabArena-v0.2 leaderboard table" in of_table and "ToyTuned" in of_table
    assert "regression" in pages[f"entrants_open/{regression.as_posix()}/{WINRATE_PAGE}"].decode()

    few = write_website_grid(evaluated, catalog, tmp_path / "few", min_datasets=2, kinds=["system"])
    assert few and set(few.values()) == {2}
    assert {path.parts[-1] for path in few} == {"tasks_all"}, "a filter by task keeps one of the two datasets"
    assert not any(path.parts[0] == "entrants_models" for path in few), "a pool without two entries has no table"
    assert not (tmp_path / "few" / PAGES_FILE).exists(), "the pages are of one tuning view"
    with pytest.raises(ValueError, match="tuning view"):
        write_website_grid(evaluated, catalog, tmp_path / "few", pages=True)


def test_the_pages_of_a_board_have_its_points_and_its_win_rates(evaluation):
    _, evaluated = evaluation
    shown = view_entries(evaluated, "2")
    board = evaluated.leaderboard(entries=shown, include_mrr=True)
    rows = website_rows(evaluated, board, tuning="2")
    assert rows.set_index("entry").method.to_dict() == {
        f"{method} ({entry})": f"{method} ({name})"
        for method in ("ToySystem", "ToyTuned")
        for entry, name in (("default", "default"), ("tuned@2", "tuned"), ("tuned@2 + ensemble", "tuned + ensemble"))
    }

    points = pareto_points(rows).set_index(["method", "variant"])
    assert sorted(points.index) == sorted(
        (method, variant) for method in ("ToySystem", "ToyTuned") for variant in ("Default", "Tuned", "Tuned + Ens.")
    )
    by_entry = board.loc["ToyTuned (tuned@2)"]
    point = points.loc[("ToyTuned", "Tuned")]
    assert (point.elo, point.imp) == (by_entry.elo, pytest.approx(by_entry.improvability * 100))
    assert (point.x_train, point.x_infer_task_mean) == (by_entry.median_time_train_s_per_1k, by_entry.time_infer_s)
    assert not point.api and not point.imputed
    assert not any(name.startswith("x_total") for name in points.columns), "a board of v0.2 has no total time"

    results = evaluated.view("headline", entries=shown)
    matrix = winrate_matrix(evaluated, rows, results)
    assert sorted(matrix.index) == sorted(rows.method) and sorted(matrix.columns) == sorted(rows.method)
    off_diagonal = matrix.loc["ToySystem (default)", "ToyTuned (default)"]
    assert off_diagonal + matrix.loc["ToyTuned (default)", "ToySystem (default)"] == pytest.approx(1.0)

    table = website_leaderboard(evaluated, tuning="2")
    pages = website_pages(evaluated, rows, table, results, label="toys")
    assert set(pages) == set(PAGES)
    assert all(page.startswith(b"<!") and b"toys" in page for page in pages.values())
