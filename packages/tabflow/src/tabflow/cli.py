"""The command line of tabflow: plan a run, fill its mirror, start workers, and read its progress and failures.

```text
tabflow plan     --store RUN --release NAME@VERSION --method LightGBM --budget-a 0.5 --budget-b 0.6
tabflow prepare  --store RUN --mirror MIRROR
tabflow launch   --store RUN --mirror MIRROR --backend slurm --workers 50
tabflow status   --store RUN
tabflow triage   --store RUN --worklists triage/
```
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tabflow.store import RunStore


def _plan(args: argparse.Namespace) -> int:
    from tabarena.run import BudgetPolicy, plan

    policy = BudgetPolicy(a=args.budget_a, b=args.budget_b, fit_min_s=args.fit_min_s, fit_max_s=args.fit_max_s)
    splits = None if args.splits == "all" else (lambda spec: [(f.repeat, f.fold) for f in spec.split_facts[:1]])
    batch = plan(
        args.release,
        args.method,
        policy=policy,
        configs=args.configs,
        datasets=args.dataset or None,
        splits=splits,
        on_demand_above_s=args.on_demand_above_s,
    )
    RunStore.open(args.store).save_batch(batch)
    print(f"{len(batch.items):,} items planned into {args.store} (lock {batch.lock_hash}, code {batch.code_sha}).")
    return 0


def _prepare(args: argparse.Namespace) -> int:
    from tabarena.run import prepare

    prepare(RunStore.open(args.store).batch(), args.mirror)
    return 0


def _explain(args: argparse.Namespace) -> int:
    print(RunStore.open(args.store).batch().explain())
    return 0


def _launch(args: argparse.Namespace) -> int:
    from tabflow.backends import Launch, submit

    launch = Launch(
        store=args.store,
        mirror=args.mirror,
        backend=args.backend,
        workers=args.workers,
        cpus=args.cpus,
        memory_gb=args.memory_gb,
        gpus=args.gpus,
        hours=args.hours,
        preemptible=not args.on_demand,
        methods=tuple(args.method or ()),
        stage_to=args.stage_to,
        instance_type=args.instance_type,
        setup=Path(args.setup_file).read_text() if args.setup_file else "",
        options=tuple(args.sbatch or ()),
    )
    folder = args.folder or f"tabflow_launches/{launch.name}"
    for command in submit(launch, RunStore.open(args.store), folder, dry_run=args.dry_run):
        print(("would run: " if args.dry_run else "ran: ") + " ".join(command))
    return 0


def _work(args: argparse.Namespace) -> int:
    from tabflow.worker import Queue, work

    store = RunStore.open(args.store)
    preemptible = None if args.preemptible is None else bool(args.preemptible)
    queue = Queue(
        store, rank=args.rank, methods=args.method or None, preemptible=preemptible, max_attempts=args.max_attempts
    )
    return work(
        queue,
        args.mirror,
        local=None if args.local is None else Path(args.local),
        stage_to=args.stage_to,
        verify_environment=not args.no_verify_environment,
    )


def _status(args: argparse.Namespace) -> int:
    from tabflow.progress import progress

    print(progress(RunStore.open(args.store)))
    return 0


def _triage(args: argparse.Namespace) -> int:
    from tabflow.triage import rerun_batch, triage, untriaged

    store = RunStore.open(args.store)
    for (method, version), entries in triage(store, args.worklists).items():
        waiting = sum(entry["count"] for entry in entries if entry["status"] == "open")
        print(f"{method} {version}: {len(entries)} signatures, {waiting:,} items in open entries")
    left = untriaged(store, args.worklists)
    print(f"{len(left):,} failures without a closed entry in {args.worklists}")
    if args.rerun_store:
        batch = rerun_batch(store, args.worklists)
        RunStore.open(args.rerun_store).save_batch(batch)
        print(f"{len(batch.items):,} items to rerun planned into {args.rerun_store}")
    return 1 if left else 0


def parser() -> argparse.ArgumentParser:
    """The argument parser of ``tabflow``."""
    top = argparse.ArgumentParser(
        prog="tabflow", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = top.add_subparsers(dest="command", required=True)

    def command(name: str, run, text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=text, description=text)
        sub.add_argument("--store", required=True, help="the run store: a folder, gs://... or s3://...")
        sub.set_defaults(run=run)
        return sub

    sub = command("plan", _plan, "Write the work items of methods on a release into a new run store.")
    sub.add_argument("--release", required=True, help="the Data Foundry release, as name@version")
    sub.add_argument("--method", action="append", required=True, help="a registry name; repeat for more")
    sub.add_argument("--configs", type=int, help="configs per method, counted from the default; all when absent")
    sub.add_argument("--dataset", action="append", help="a task of the release; every task when absent")
    sub.add_argument(
        "--splits", choices=("all", "first"), default="all", help="every outer split, or the first of each task"
    )
    sub.add_argument("--budget-a", type=float, required=True, help="fit budget = clamp(a * cells ** b, min, max)")
    sub.add_argument("--budget-b", type=float, required=True)
    sub.add_argument("--fit-min-s", type=float, default=3_600.0)
    sub.add_argument("--fit-max-s", type=float, default=36_000.0)
    sub.add_argument(
        "--on-demand-above-s", type=float, help="items with a longer fit budget avoid preemptible machines"
    )

    sub = command("prepare", _prepare, "Fill the run mirror: the tasks of the batch and what the methods fetch.")
    sub.add_argument("--mirror", required=True)

    command("explain", _explain, "Print the resolved pipeline, the largest fit and the limits of every item.")

    sub = command("launch", _launch, "Start workers on a backend.")
    sub.add_argument("--mirror")
    sub.add_argument("--backend", choices=("local", "slurm", "skypilot"), default="local")
    sub.add_argument("--workers", type=int, default=1)
    sub.add_argument("--cpus", type=int, default=16, help="virtual CPUs per worker")
    sub.add_argument("--memory-gb", type=int, default=64)
    sub.add_argument("--gpus", type=int, default=0)
    sub.add_argument("--hours", type=float, default=24.0, help="the backend's limit on a worker's job")
    sub.add_argument(
        "--on-demand", action="store_true", help="machines that are not preempted, for the items planned so"
    )
    sub.add_argument("--method", action="append")
    sub.add_argument("--stage-to", help="a folder on each worker's local disk for the task of an item")
    sub.add_argument("--instance-type", help="SkyPilot: the machine type")
    sub.add_argument("--setup-file", help="shell lines that make or activate the environment on a worker")
    sub.add_argument("--sbatch", action="append", help="SLURM: one more #SBATCH line, such as --partition=cpu")
    sub.add_argument("--folder", help="where the launch's files and logs go")
    sub.add_argument("--dry-run", action="store_true", help="write the files and print the commands")

    sub = command("work", _work, "Run items of the queue on this machine until none is left: what a backend starts.")
    sub.add_argument("--mirror")
    sub.add_argument("--rank", type=int, default=0, help="the worker's number in its launch")
    sub.add_argument("--method", action="append")
    sub.add_argument("--preemptible", type=int, choices=(0, 1), help="only items planned for such machines")
    sub.add_argument("--max-attempts", type=int, default=3)
    sub.add_argument("--local", help="the worker's folder on local disk")
    sub.add_argument("--stage-to")
    sub.add_argument(
        "--no-verify-environment", action="store_true", help="development only: skip the lock and code check"
    )

    command("status", _status, "Count the planned items by status.")

    sub = command("triage", _triage, "Group the failures by signature into worklists; exit 1 while one is open.")
    sub.add_argument("--worklists", required=True, help="the folder of the worklists")
    sub.add_argument("--rerun-store", help="plan the reruns the worklists decide into this new run store")
    return top


def main(argv: list[str] | None = None) -> int:
    """Run one ``tabflow`` command."""
    args = parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
