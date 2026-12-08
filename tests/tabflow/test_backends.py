"""The backends: one worker command, as a SLURM array, as SkyPilot jobs, or as local processes."""

from __future__ import annotations

import subprocess

import yaml
from tabflow.backends import commands, render_skypilot, render_slurm

from tabflow import (
    Launch,
    submit,
)


def _launch(**changes) -> Launch:
    values = {
        "store": "gs://bucket/run 1",
        "mirror": "/mnt/mirror",
        "name": "tabflow-test",
        "python": "/venv/bin/python",
    }
    return Launch(**{**values, **changes})


def test_every_backend_starts_the_same_worker_command():
    launch = _launch(methods=("LightGBM", "RealMLP"), stage_to="/local/tasks", preemptible=False)

    command = launch.worker_command("$RANK")

    assert command == (
        "/venv/bin/python -P -m tabflow work --store 'gs://bucket/run 1' --preemptible 0 --machine default "
        "--mirror /mnt/mirror "
        "--stage-to /local/tasks --method LightGBM --method RealMLP --rank $RANK"
    )
    assert "--mirror" not in _launch(mirror=None).worker_command()


def test_a_slurm_launch_is_an_array_that_passes_the_end_signal_to_the_worker(tmp_path):
    launch = _launch(
        backend="slurm", workers=50, cpus=16, memory_gb=64, gpus=1, hours=36.5, options=("--partition=gpu",)
    )

    script = render_slurm(launch, tmp_path / "logs")

    for line in (
        "#SBATCH --array=0-49",
        "#SBATCH --cpus-per-task=16",
        "#SBATCH --mem=64G",
        "#SBATCH --time=36:30:00",
        "#SBATCH --gres=gpu:1",
        "#SBATCH --partition=gpu",
        "#SBATCH --signal=B:TERM@120",
        f"#SBATCH --output={tmp_path / 'logs'}/%A_%a.out",
    ):
        assert line in script.splitlines()
    assert "--rank $SLURM_ARRAY_TASK_ID &" in script
    assert 'trap "kill -TERM $worker" TERM' in script
    assert subprocess.run(["bash", "-n"], input=script, text=True, check=False).returncode == 0  # noqa: S607
    assert "--gres" not in render_slurm(_launch(backend="slurm"), tmp_path)


def test_the_slurm_script_waits_for_a_worker_that_was_told_to_end(tmp_path):
    worker = tmp_path / "worker.sh"
    worker.write_text('trap "sleep 0.3; echo recorded > $1; exit 143" TERM\nsleep 30 &\nwait $!\n')
    launch = _launch(backend="slurm", python="bash")
    script = render_slurm(launch, tmp_path).replace(
        launch.worker_command("$SLURM_ARRAY_TASK_ID"), f"bash {worker} {tmp_path}/out"
    )
    path = tmp_path / "job.sh"
    path.write_text(script)

    job = subprocess.Popen(["bash", str(path)])  # noqa: S603, S607
    subprocess.run(["sleep", "0.5"], check=True)  # noqa: S607
    job.terminate()

    assert job.wait(timeout=20) == 143
    assert (tmp_path / "out").read_text().strip() == "recorded"


def test_a_skypilot_launch_is_one_task_file_for_every_job():
    spot = yaml.safe_load(render_skypilot(_launch(backend="skypilot", gpus=1, setup="uv pip install tabarena")))
    on_demand = yaml.safe_load(
        render_skypilot(_launch(backend="skypilot", preemptible=False, instance_type="n2-standard-16"))
    )

    assert spot["resources"] == {"use_spot": True, "accelerators": {"L4": 1}, "cpus": "16+", "memory": "64+"}
    assert spot["setup"] == "uv pip install tabarena"
    assert spot["run"].strip().endswith("--rank ${SKYPILOT_JOB_RANK:-0}")
    assert on_demand["resources"] == {"use_spot": False, "instance_type": "n2-standard-16"}
    assert not spot["run"].startswith("cd ")
    shipped = _launch(backend="skypilot", workdir="$HOME/tabflow_run", python="venv/bin/python", mirror="mirror")
    assert yaml.safe_load(render_skypilot(shipped))["run"].startswith(
        'cd "$HOME/tabflow_run"\nvenv/bin/python -P -m tabflow work --store '
    )


def test_commands_and_what_a_launch_leaves_in_the_store(flow, tmp_path):
    slurm, sky = _launch(backend="slurm", workers=3), _launch(backend="skypilot", workers=3)

    assert commands(slurm, tmp_path) == [["sbatch", str(tmp_path / "tabflow-test.sbatch")]]
    assert commands(sky, tmp_path)[0][:8] == ["sky", "jobs", "launch", "-y", "-d", "-n", "tabflow-test", "--num-jobs"]
    assert (tmp_path / "tabflow-test.yaml").is_file()
    assert [c[:2] for c in commands(_launch(workers=2), tmp_path)] == [["bash", "-c"]] * 2

    assert submit(slurm, flow.store, tmp_path, dry_run=True) == commands(slurm, tmp_path)
    assert not [key for key in flow.storage.files if key.startswith("launches/")]

    ran = []
    submit(slurm, flow.store, tmp_path, run=ran.append)
    record = flow.store.read_json("launches/tabflow-test.json")
    assert ran == [["sbatch", str(tmp_path / "tabflow-test.sbatch")]]
    assert (record["backend"], record["workers"], record["commands"]) == ("slurm", 3, ran)
    assert record["lock_hash"] and "tabarena" in record["code_shas"]
