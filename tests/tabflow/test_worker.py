"""The queue and the worker: claims, stale items, retries, and what ends a worker."""

from __future__ import annotations

import dataclasses
import threading

import pytest
from data_foundry.task import TaskRef
from tabflow.progress import progress
from tabflow.worker import fork_certified, machine_profile, preload, worker_id

from tabarena.run import code_sha, lock_hash, record_failure
from tabarena.run.recorder import STALE_S
from tabflow import (
    EnvironmentMismatchError,
    Queue,
    check_environment,
    launcher as launcher_module,
    work,
)
from tests.tabflow.conftest import FAST


def _work(flow, queue, **options):
    defaults = {"local": flow.tmp / "local", "verify_environment": False, "benchmark_s": 0.02, "handle_signals": False}
    return work(queue, None, **{**defaults, **FAST, **options})


def _failed(flow, item, cause: str) -> None:
    """Commit a failure record of an attempt, as a launcher that killed it would."""
    folder = flow.tmp / f"failed-{item.config}-{item.attempt}"
    record_failure(item, cause, -9, "", store=folder)
    flow.store.commit(item, folder / item.method / item.key)


def test_two_workers_share_a_queue_without_running_an_item_twice(flow):
    items = [flow.item(fold=fold) for fold in range(3)]
    batch = flow.batch(*items)
    one = Queue(flow.store, batch, owner="one")
    two = Queue(flow.store, batch, owner="two", rank=1)

    taken = [next(iter(one)), next(iter(two)), next(iter(one))]

    assert sorted(item.key for item in taken) == sorted(item.key for item in items)
    assert list(two) == []
    assert one.methods == ["ForkToy"]
    owners = {flow.store.read_json(flow.store.key(item, "heartbeat.json"))["owner"] for item in items}
    assert owners == {"one", "two"}


def test_a_queue_can_be_narrowed_to_methods_and_to_machines(flow):
    cheap, long = flow.item(), dataclasses.replace(flow.item(method="FlowToy"), preemptible=False)
    batch = flow.batch(cheap, long)

    assert [item.method for item in Queue(flow.store, batch, owner="w", methods=["FlowToy"])] == ["FlowToy"]
    assert Queue(flow.store, batch, owner="w", preemptible=False).items == [long]
    assert Queue(flow.store, batch, owner="w", preemptible=True).items == [cheap]


def test_a_stale_item_gets_its_failure_record_and_runs_again_as_the_next_attempt(flow):
    item, running = flow.item(), flow.item(fold=1)
    batch = flow.batch(item, running)
    flow.store.claim(item, "gone")
    flow.storage.time += STALE_S + 1
    flow.store.claim(running, "elsewhere")

    assert _work(flow, Queue(flow.store, batch, owner="here")) == 0

    first = flow.store.record(item)
    assert (first.status, first.failure.exit_cause) == ("failed", "infra")
    assert "heartbeat stopped" in first.failure.exception["message"]
    second = flow.store.record(item.retry())
    assert (second.status, second.item.attempt) == ("ok", 1)
    assert flow.store.status(running) == "running", "an item with a live heartbeat is left alone"
    counts = progress(flow.store, batch).counts["ForkToy"]
    assert (counts["done"], counts["running"]) == (1, 1)


def test_only_failures_the_method_had_no_part_in_run_again_and_not_forever(flow):
    preempted, raised, lost = flow.item(), flow.item(5), flow.item(fold=1)
    batch = flow.batch(preempted, raised, lost)
    _failed(flow, preempted, "preempted")
    for attempt in (lost, lost.retry(), lost.retry().retry()):
        _failed(flow, attempt, "infra")

    assert _work(flow, Queue(flow.store, batch, owner="here")) == 0

    assert flow.store.record(preempted.retry()).status == "ok"
    assert flow.store.record(raised).failure.exit_cause == "exception"
    assert flow.store.status(raised.retry()) == "missing"
    assert flow.store.status(lost.retry().retry().retry()) == "missing", "three attempts and no fourth"
    result = progress(flow.store, batch)
    assert dict(result.counts["ForkToy"]) == {"done": 1, "failed": 2}
    assert dict(result.causes["ForkToy"]) == {"exception": 1, "infra": 1}
    assert result.left == 0.0


def test_an_item_whose_task_cannot_be_staged_is_an_infra_failure_and_is_retried(flow):
    item = dataclasses.replace(flow.item(), task=TaskRef(name="toy", release="no-such-release@1"))
    batch = flow.batch(item)
    queue = Queue(flow.store, batch, owner="here", max_attempts=2)

    assert work(queue, flow.tmp / "mirror", stage_to=flow.tmp / "staged", **_options(flow)) == 0

    records = [flow.store.record(attempt) for attempt in (item, item.retry())]
    assert [record.failure.exit_cause for record in records] == ["infra", "infra"]
    assert records[0].failure.stage == "setup"
    assert flow.store.status(item.retry().retry()) == "missing"
    assert b"Traceback" in flow.storage.read(flow.store.key(item, "log.txt"))


def _options(flow) -> dict:
    return {
        "local": flow.tmp / "local",
        "verify_environment": False,
        "benchmark_s": 0.02,
        "handle_signals": False,
        **FAST,
    }


def test_a_worker_drains_its_queue_and_writes_its_machine_once(flow):
    items = [flow.item(fold=fold) for fold in range(3)] + [flow.item(5)]
    batch = flow.batch(*items)

    assert _work(flow, Queue(flow.store, batch, owner="one")) == 0
    assert _work(flow, Queue(flow.store, batch, owner="two")) == 0

    result = progress(flow.store, batch)
    assert dict(result.counts["ForkToy"]) == {"done": 3, "failed": 1}
    assert "0.0% of 4 items left" in str(result)
    machines = [key for key in flow.storage.files if key.startswith("machines/")]
    assert len(machines) == 1
    profile = flow.store.read_json(machines[0])
    assert profile["python_loops_per_s"] > 0 and profile["matrix_products_per_s"] > 0
    record = flow.store.record(items[0])
    assert (record.resources.machine, record.versions.lock_hash) == (profile["id"], "test")


def test_a_worker_refuses_a_batch_planned_for_another_environment(flow):
    batch = flow.batch(flow.item())
    with pytest.raises(EnvironmentMismatchError, match="planned for"):
        _work(flow, Queue(flow.store, batch, owner="here"), verify_environment=True)
    assert flow.store.status(flow.item()) == "missing"

    check_environment(dataclasses.replace(batch, lock_hash=lock_hash(), code_sha=code_sha()))
    with pytest.raises(EnvironmentMismatchError):
        check_environment(dataclasses.replace(batch, lock_hash=lock_hash(), code_sha="other"))


def test_a_worker_ends_when_it_is_told_to_and_when_its_gpu_is_not_free(flow, monkeypatch):
    slow, rest = flow.item(1, fit_s=600.0), flow.item(fold=1)
    batch = flow.batch(slow, rest)
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()

    assert _work(flow, Queue(flow.store, batch, owner="here"), stop=stop) == 143
    assert flow.store.record(slow).failure.exit_cause == "preempted"
    assert flow.store.status(rest) == "missing"

    monkeypatch.setattr(launcher_module, "GPU_FREE_S", 0.2)
    first, second = flow.item(fold=2), flow.item(0, fold=1, fit_s=2.0)
    assert _work(flow, Queue(flow.store, flow.batch(first, second), owner="next"), gpu=lambda: [7]) == 2
    assert (flow.store.status(first), flow.store.status(second)) == ("done", "missing")


def test_what_a_worker_knows_about_itself_and_its_methods(flow, monkeypatch):
    preload(["FlowToy", "ForkToy"])
    assert (fork_certified("ForkToy"), fork_certified("FlowToy")) == (True, False)

    profile = machine_profile(0.02)
    assert profile["id"].startswith(profile["hostname"])
    assert profile["cpus"] >= 1

    monkeypatch.delenv("SKYPILOT_TASK_ID", raising=False)
    monkeypatch.delenv("SLURM_ARRAY_JOB_ID", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "48")
    assert worker_id() == "slurm-48"
    monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "41")  # an array task has a job id of its own; the array's id names it
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "7")
    assert worker_id() == "slurm-41_7"
    monkeypatch.setenv("SKYPILOT_TASK_ID", "sky-managed-1_job_2-0")
    assert worker_id() == "sky-managed-1_job_2-0"
