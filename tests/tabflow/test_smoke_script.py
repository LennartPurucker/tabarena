"""The smoke script's check that every planned item finished, over a run and its reruns."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from tabarena.run import RunEnv, WorkBatch, record_failure, run_item
from tests.tabarena.run.helpers import register_toy, toy_item, toy_task

SCRIPT = Path(__file__).parents[2] / "scripts" / "run_v0pt2_smoke.py"


def _script():
    spec = importlib.util.spec_from_file_location("run_v0pt2_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _batch(*items) -> WorkBatch:
    return WorkBatch(items=items, release="none", lock_hash="", code_sha="")


def test_a_run_is_finished_when_the_latest_planned_attempt_of_every_item_is(tmp_path):
    smoke = _script()
    register_toy()
    task = toy_task(tmp_path)
    done, crashed = (toy_item(task, fold=fold, study_name=smoke.STUDY) for fold in (0, 1))
    run, rerun = tmp_path / "run", tmp_path / "rerun"
    _batch(done, crashed).save(run / "batch.json")
    assert smoke._unfinished([run], "ToySystem") == [  # nothing ran yet: no record anywhere is no error
        "ToySystem toy r0_f0 c0: no record",
        "ToySystem toy r0_f1 c0: no record",
    ]

    env = RunEnv(out=run / "items", scratch=tmp_path / "scratch")
    assert run_item(done, env=env).status == "ok"
    record_failure(crashed, "exception", 1, "a bug in the wrapper", store=run / "items")
    assert smoke._unfinished([run], "ToySystem") == ["ToySystem toy r0_f1 c0 a0: exception in setup"]

    # the rerun after the fix is planned and has not run: the failed attempt of the run is not the last word,
    again = crashed.retry()
    _batch(again).save(rerun / "batch.json")
    assert smoke._unfinished([run, rerun], "ToySystem") == [
        "ToySystem toy r0_f1 c0: attempt a1 is planned and has no record"
    ]
    # and an older ok attempt would not be one either
    _batch(done.retry(), again).save(rerun / "batch.json")
    assert len(smoke._unfinished([run, rerun], "ToySystem")) == 2
    _batch(again).save(rerun / "batch.json")
    assert run_item(again, env=RunEnv(out=rerun / "items", scratch=tmp_path / "scratch")).status == "ok"
    assert smoke._unfinished([run, rerun], "ToySystem") == []
