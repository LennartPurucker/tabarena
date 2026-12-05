"""The command line on a run store in a folder: work, status and triage as a maintainer runs them."""

from __future__ import annotations

import subprocess
import sys

import pytest
from tabflow.cli import main, parser

from tabflow import RunStore


def test_work_status_and_triage_on_a_folder(flow, capsys):
    store = flow.tmp / "run"
    batch = flow.batch(flow.item(method="FlowToy"), flow.item(5, method="FlowToy"))
    RunStore.open(store).save_batch(batch)
    work = [sys.executable, "-P", "-m", "tabflow", "work", "--store", str(store), "--no-verify-environment"]

    done = subprocess.run([*work, "--local", str(flow.tmp / "local")], capture_output=True, text=True, check=False)  # noqa: S603
    assert done.returncode == 0, done.stderr[-2000:]

    assert main(["status", "--store", str(store)]) == 0
    out = capsys.readouterr().out
    assert "FlowToy" in out and "0.0% of 2 items left" in out and "failed: exception 1" in out
    assert main(["triage", "--store", str(store), "--worklists", str(flow.tmp / "triage")]) == 1
    out = capsys.readouterr().out
    assert "FlowToy 0: 1 signatures, 1 items in open entries" in out
    assert "1 failures without a closed entry" in out
    assert (store / "items" / "FlowToy" / batch.items[0].key / "record.json").is_file()
    assert len(list((store / "machines").iterdir())) == 1


def test_a_worker_checks_its_environment_unless_told_not_to(flow):
    store = flow.tmp / "run"
    RunStore.open(store).save_batch(flow.batch(flow.item(method="FlowToy")))

    refused = subprocess.run(  # noqa: S603
        [sys.executable, "-P", "-m", "tabflow", "work", "--store", str(store)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert refused.returncode != 0
    assert "EnvironmentMismatchError" in refused.stderr
    assert not (store / "items").exists()


def test_every_command_names_its_store():
    for command in ("plan", "prepare", "explain", "launch", "work", "status", "triage"):
        with pytest.raises(SystemExit):
            parser().parse_args([command])
    args = parser().parse_args(["launch", "--store", "s", "--backend", "slurm", "--workers", "4", "--dry-run"])
    assert (args.backend, args.workers, args.dry_run) == ("slurm", 4, True)
