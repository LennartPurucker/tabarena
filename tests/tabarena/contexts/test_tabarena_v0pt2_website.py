"""The website table of a v0.2 board: the columns the leaderboard Space reads, from an evaluation."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pandas as pd
import pytest

from tabarena.contexts import TabArenaV0pt2Context
from tabarena.contexts.tabarena_v0pt2 import EvaluationSettings, Subset
from tabarena.contexts.tabarena_v0pt2.website import (
    LEADERBOARD_FILE,
    method_facts,
    website_leaderboard,
    write_website_leaderboard,
)
from tabarena.store import ResultStore, layout, write_references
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
    of_store = TabArenaV0pt2Context(RELEASE, n_configs=2).website_leaderboard(store, evaluated)
    assert of_store.set_index("Model").Verified.to_dict() == rows.Verified.to_dict()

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
