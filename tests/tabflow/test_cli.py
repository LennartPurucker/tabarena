"""The command line on a run store in a folder: work, status and triage as a maintainer runs them."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import pytest
import yaml
from tabflow.cli import main, parser

from tabarena.certify import CheckResult, new_certificate, write_certificate
from tabarena.certify.certificate import ENV_CERTIFICATES
from tabarena.run import run_item
from tabflow import RunStore
from tests.tabarena.run.helpers import toy_env
from tests.tabarena.store.helpers import RELEASE, register_toys, release


def _certify(method: str) -> str:
    """Write a certificate of ``method`` with one passing gate into the environment's folder; its key."""
    gate = CheckResult(name="ignores_test_labels", kind="gate", tier="fast", status="pass")
    certificate = new_certificate(method, (0,), modules={}, packages={}, results=[gate])
    write_certificate(certificate)
    return certificate.key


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


def test_a_plan_of_an_arena_needs_a_certificate_or_a_reason(tmp_path, monkeypatch, capsys):
    register_toys()
    release(tmp_path, monkeypatch)
    monkeypatch.setenv(ENV_CERTIFICATES, str(tmp_path / "certificates"))
    plan = ["plan", "--release", RELEASE, "--method", "ToySystem", "--configs", "1"]
    arena = [*plan, "--arena", "tabarena-v0.2", "--subset", "pilot"]

    assert main([*plan, "--store", str(tmp_path / "generic")]) == 2
    assert "needs --budget-a and --budget-b" in capsys.readouterr().err
    assert main([*arena, "--store", str(tmp_path / "refused")]) == 2
    assert "ToySystem: it has no certificate" in capsys.readouterr().err
    assert not (tmp_path / "refused").exists()

    assert main([*arena, "--store", str(tmp_path / "study"), "--uncertified", "a smoke run"]) == 0
    assert "ToySystem is planned without a certificate: a smoke run (it has no certificate)" in capsys.readouterr().out
    study = RunStore.open(tmp_path / "study").batch()
    assert (len(study.items), {item.certificate for item in study.items}) == (3, {""})
    assert study.uncertified == {"ToySystem": "a smoke run (it has no certificate)"}

    seeds = [*arena, "--uncertified", "a smoke run", "--seed-replicate", "1"]
    assert main([*seeds, "--store", str(tmp_path / "unnamed")]) == 2
    assert "is a study: give it a study_name" in capsys.readouterr().err
    assert main([*seeds, "--study", "seeds", "--store", str(tmp_path / "seeds")]) == 0
    capsys.readouterr()
    planned = RunStore.open(tmp_path / "seeds").batch().items
    assert {(item.seed_replicate, item.study_name) for item in planned} == {(1, "seeds")}

    key = _certify("ToySystem")
    assert main([*arena, "--store", str(tmp_path / "run")]) == 0
    planned = RunStore.open(tmp_path / "run").batch()
    assert ({item.certificate for item in planned.items}, planned.uncertified) == ({key}, {})


def test_a_rerun_of_certified_items_needs_a_certificate_of_the_fixed_version(flow, monkeypatch, capsys):
    monkeypatch.setenv(ENV_CERTIFICATES, str(flow.tmp / "certificates"))
    folder, worklists = flow.tmp / "run", flow.tmp / "triage"
    raised = dataclasses.replace(flow.item(5), certificate="0123456789abcdef")
    store = RunStore.open(folder)
    store.save_batch(flow.batch(raised))
    run_item(raised, env=toy_env(flow.tmp / "out"))
    store.commit(raised, flow.tmp / "out" / "results" / raised.method / raised.key)
    triage = ["triage", "--store", str(folder), "--worklists", str(worklists)]
    assert main(triage) == 1
    path = worklists / "ForkToy" / "0.yaml"
    (entry,) = yaml.safe_load(path.read_text())
    entry.update({"class": "wrapper_bug", "rerun": "affected", "decided_by": "maintainer"})
    entry["status"] = "fixed_in_version_1"
    path.write_text(yaml.safe_dump([entry], sort_keys=False))
    capsys.readouterr()

    assert main([*triage, "--rerun-store", str(flow.tmp / "refused")]) == 2
    assert "ForkToy cannot rerun: it has no certificate." in capsys.readouterr().err
    assert not (flow.tmp / "refused").exists()

    assert main([*triage, "--rerun-store", str(flow.tmp / "study"), "--uncertified", "the fix is on a branch"]) == 0
    study = RunStore.open(flow.tmp / "study").batch()
    assert ([item.certificate for item in study.items], [item.key for item in study.items]) == ([""], [raised.key])
    assert study.uncertified == {"ForkToy": "the fix is on a branch (it has no certificate)"}

    key = _certify("ForkToy")
    assert main([*triage, "--rerun-store", str(flow.tmp / "rerun")]) == 0
    rerun = RunStore.open(flow.tmp / "rerun").batch()
    assert ([item.certificate for item in rerun.items], rerun.uncertified) == ([key], {})
