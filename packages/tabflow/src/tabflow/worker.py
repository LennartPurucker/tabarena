"""The worker of one machine: it takes the next item from the queue and launches it, until none is left.

A worker runs on the machine of its items and ends with its job. It imports the methods of its queue once;
every computation happens in the item's process.
"""

from __future__ import annotations

import hashlib
import importlib
import os
import platform
import signal
import socket
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil

from tabarena.run import Machine, code_sha, code_shas, lock_hash
from tabflow.launcher import NodeNotCleanError, fork_in_own_session, gpu_processes, launch, start_in_own_session
from tabflow.store import MACHINES, ItemState, RunStore

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from tabarena.run import WorkBatch, WorkItem

RETRIED = ("infra", "preempted")
"""The exit causes whose items run again without anyone looking: the method had no part in them."""
MAX_ATTEMPTS = 3
"""The attempts of an item, the first one included."""
EXIT_DRAINED, EXIT_NOT_CLEAN, EXIT_STOPPED = 0, 2, 143
STALE_MESSAGE = "The heartbeat stopped and the item left no record: its launcher or its machine is gone."


class EnvironmentMismatchError(RuntimeError):
    """This environment is not the one the batch was planned for."""


def check_environment(batch: WorkBatch) -> None:
    """Refuse to work on a batch that was planned for other packages or other code.

    Raises:
        EnvironmentMismatchError: The lock hash or the code sha of this environment differs from the batch's.
    """
    here = {"lock_hash": lock_hash(), "code_sha": code_sha()}
    planned = {"lock_hash": batch.lock_hash, "code_sha": batch.code_sha}
    if here != planned:
        raise EnvironmentMismatchError(
            f"The batch was planned for {planned} and this environment is {here} (code: {code_shas()}). "
            "Install the planned environment, or plan again."
        )


def worker_id() -> str:
    """The id a worker writes into its heartbeats: the job's id where a scheduler gives one."""
    env = os.environ
    if env.get("SKYPILOT_TASK_ID"):
        return env["SKYPILOT_TASK_ID"]
    if env.get("SLURM_ARRAY_JOB_ID"):
        return f"slurm-{env['SLURM_ARRAY_JOB_ID']}_{env.get('SLURM_ARRAY_TASK_ID', '0')}"
    if env.get("SLURM_JOB_ID"):
        return f"slurm-{env['SLURM_JOB_ID']}"
    return f"{socket.gethostname()}-{os.getpid()}"


def machine_profile(seconds: float = 10.0) -> dict[str, Any]:
    """The machine as a record points to it: its CPU, its size, and a micro-benchmark of ``seconds`` seconds.

    The benchmark counts how often one interpreter loop and one matrix product finish in half of the time
    each, on one core. Its numbers compare machines of one run; they are no measure of a method's speed.
    """
    import numpy as np

    model = platform.processor()
    try:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        model = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), model)
    except OSError:
        pass
    machine = Machine.detect()

    def rate(step) -> float:
        done, start = 0, time.perf_counter()
        while time.perf_counter() - start < seconds / 2:
            step()
            done += 1
        return done / max(time.perf_counter() - start, 1e-9)

    matrix = np.random.default_rng(0).normal(size=(256, 256))
    profile = {
        "hostname": socket.gethostname(),
        "cpu_model": model,
        "cpus_logical": psutil.cpu_count(),
        "cpus_physical": psutil.cpu_count(logical=False),
        "cpus": machine.cpus,
        "memory_gb": machine.memory_gb,
        "gpus": machine.gpus,
        "gpu_memory_gb": machine.gpu_memory_gb,
        "python_loops_per_s": rate(lambda: sum(i * i for i in range(20_000))),
        "matrix_products_per_s": rate(lambda: matrix @ matrix),
    }
    text = f"{profile['hostname']}|{model}|{profile['cpus_logical']}|{profile['gpus']}"
    profile["id"] = f"{profile['hostname']}-{hashlib.sha256(text.encode()).hexdigest()[:8]}"
    return profile


def preload(methods: Sequence[str]) -> None:
    """Import what the methods import, so a forked item starts with it. Nothing is computed and no GPU is asked for."""
    import tabarena.run  # noqa: F401 - the run path itself
    from tabarena.method import method_entry, settings_of

    for name in methods:
        entry = method_entry(name)
        if entry.kind == "model":
            importlib.import_module("tabarena.method.autogluon")
        for module in settings_of(entry.cls, entry.config(0)).warmup_modules:
            importlib.import_module(module)


def fork_certified(method: str) -> bool:
    """Whether the method's items may run in a fork of the worker."""
    from tabarena.method import method_entry, settings_of

    entry = method_entry(method)
    return bool(settings_of(entry.cls, entry.config(0)).fork_certified)


class Queue:
    """The items of a batch that nobody has run yet, claimed one at a time.

    A claim is the creation of the item's heartbeat in the store. An attempt whose heartbeat stopped gets its
    failure record here, and an attempt that failed for a cause in :data:`RETRIED` runs again as the next one.
    """

    def __init__(
        self,
        store: RunStore,
        batch: WorkBatch | None = None,
        *,
        owner: str | None = None,
        rank: int = 0,
        methods: Sequence[str] | None = None,
        preemptible: bool | None = None,
        max_attempts: int = MAX_ATTEMPTS,
    ):
        self.store, self.batch = store, batch or store.batch()
        self.owner, self.rank, self.max_attempts = owner or worker_id(), rank, max_attempts
        self.items = [
            item
            for item in self.batch.items
            if (methods is None or item.method in methods) and (preemptible is None or item.preemptible == preemptible)
        ]

    @property
    def methods(self) -> list[str]:
        """The methods of the queue's items."""
        return sorted({item.method for item in self.items})

    def groups(self) -> list[list[WorkItem]]:
        """The items by method and dataset, starting at a group that depends on the worker's rank."""
        groups: dict[tuple[str, str], list[WorkItem]] = {}
        for item in self.items:
            groups.setdefault((item.method, item.task.name), []).append(item)
        ordered = list(groups.values())
        start = self.rank % max(len(ordered), 1)
        return ordered[start:] + ordered[:start]

    def next_attempt(self, state: ItemState) -> WorkItem | None:
        """The attempt to run for a planned item in ``state``, or ``None`` when it has none to run."""
        item = state.item
        if state.status == "missing":
            return item
        cause = state.cause
        if state.status == "stale":
            self.store.fail_stale(item, STALE_MESSAGE)
            record = self.store.record(item)
            if record is None or record.failure is None:
                return None
            cause = record.failure.exit_cause
        elif state.status != "failed":
            return None
        if cause in RETRIED and item.attempt + 1 < self.max_attempts:
            return item.retry()
        return None

    def claim_in(self, group: Sequence[WorkItem]) -> WorkItem | None:
        """Claim one attempt of a group, from a fresh look at the store."""
        for state in self.store.scan(group):
            item = self.next_attempt(state)
            if item is not None and self.store.claim(item, self.owner):
                return item
        return None

    def __iter__(self) -> Iterator[WorkItem]:
        """Claimed attempts, until a pass over every group finds nothing to claim."""
        claimed = True
        while claimed:
            claimed = False
            for group in self.groups():
                while (item := self.claim_in(group)) is not None:
                    claimed = True
                    yield item


def work(
    queue: Queue,
    mirror: str | Path | None,
    store: RunStore | None = None,
    *,
    local: Path | None = None,
    verify_environment: bool = True,
    benchmark_s: float = 10.0,
    handle_signals: bool = True,
    **launching: Any,
) -> int:
    """Run the items of a queue on this machine, one process per item.

    Args:
        queue: The queue to take items from.
        mirror: The run mirror that ``prepare`` filled; ``None`` when every task is read by its path.
        store: The run store; the queue's when ``None``.
        local: The worker's folder on local disk.
        verify_environment: Compare this environment with the batch before the first item. Off only in
            development: records of an environment that was not planned cannot be told apart later.
        benchmark_s: Seconds of the machine's micro-benchmark.
        handle_signals: End the running item as preempted when the worker gets SIGTERM or SIGINT.
        **launching: Options of :func:`tabflow.launcher.launch`. A ``stop`` event ends the worker when it is
            set, as a signal does.

    Returns:
        0 when the queue is drained, 143 when the worker was told to end, 2 when the GPU was not free after
        an item.
    """
    store = store or queue.store
    if verify_environment:
        check_environment(queue.batch)
    profile = machine_profile(benchmark_s)
    store.write_json(f"{MACHINES}/{profile['id']}.json", profile, once=True)
    stop = launching.pop("stop", None) or threading.Event()
    if handle_signals:
        for number in (signal.SIGTERM, signal.SIGINT):
            signal.signal(number, lambda *_: stop.set())
    preload(queue.methods)
    options = {
        "local": local,
        "owner": queue.owner,
        "stop": stop,
        "lock_hash": queue.batch.lock_hash,
        "machine": profile["id"],
        "gpu": gpu_processes if profile["gpus"] else None,
        **launching,
    }
    for item in queue:
        start = fork_in_own_session if fork_certified(item.method) else start_in_own_session
        try:
            launch(item, mirror, store, start=start, **options)
        except NodeNotCleanError as error:
            print(f"tabflow: {error} The worker ends here.", flush=True)
            return EXIT_NOT_CLEAN
        if stop.is_set():
            return EXIT_STOPPED
    return EXIT_DRAINED
