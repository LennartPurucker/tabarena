"""The smoke run of TabArena-v0.2: a small roster through every stage, from a plan to a leaderboard.

The arena names a study ``smoke`` (:data:`tabarena.contexts.tabarena_v0pt2.STUDY_PLANS`): the first split of every
task of a release, three inner folds, 15 minutes for a fit and for a prediction, 30 minutes for the fit of a system.
This script plans a roster under it and turns the finished run stores into a leaderboard. The stages between the
two are those of a real run, and the plan prints their commands.

    # 1. Plan: one run store per machine kind below --store, and the commands of the next steps.
    python -P scripts/run_v0pt2_smoke.py plan --release TabArena-v0.2-dev-hub@2026.12.0-rc5 \
        --store gs://<bucket>/<prefix>/smoke

    # 2. Certify, prepare and launch with tabflow, as the plan prints them, and copy the run stores back.

    # 3. Triage: one worklist per method with a failure. A method is on the board once every entry of its
    #    worklist is closed (a class, a status and who decided it).
    tabflow triage --store smoke/cpu --worklists smoke/triage
    tabflow triage --store smoke/gpu --worklists smoke/triage

    # 4. Evaluate: pack and upload the run stores into a folder that stands for the results bucket, then
    #    write the leaderboard, a figure of it and the website output.
    python -P scripts/run_v0pt2_smoke.py evaluate --release TabArena-v0.2-dev-hub@2026.12.0-rc5 \
        --run smoke/cpu --run smoke/gpu --triage smoke/triage --out smoke/evaluation

The default roster holds one method of every kind the run path treats differently: three CPU models with a second
config, so tuning and the ensemble have something to choose from, a system, a network on a GPU and two foundation
models. ``--method NAME`` or ``--method NAME=CONFIGS`` names another roster. The results are those of a study, so
they are in no leaderboard of the arena, and the numbers are never published: a fit that stops after 15 minutes
says that the run path works, and little about the method.

The board of a smoke run is wider than a board of the arena in two ways, and prints both. Every method's default
is a reference for imputation, in the order of the roster, and a dataset on which none of them has a result is
left out. An entry stays on the board whatever share of its cells is imputed (``--max-imputed-share``), as the
short limits fail more fits than a real run would accept; the column ``imputed`` states the share, and the figure
draws an entry above the arena's limit hollow.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

STUDY = "smoke"
ARENA = "tabarena-v0.2"
DEFAULT_ROSTER = {
    "LightGBM": 2,
    "RandomForest": 2,
    "Linear": 2,
    "AutoGluon": 1,
    "RealMLP": 1,
    "Kumo-Tabular": 1,
    "Causilo-1.5": 1,
}
"""Method to config count."""


def _roster(named: list[str] | None) -> dict[str, int]:
    if not named:
        return dict(DEFAULT_ROSTER)
    roster = {}
    for text in named:
        name, _, count = text.partition("=")
        roster[name] = int(count) if count else 1
    return roster


def _machine_kind(method: str) -> str:
    """``gpu`` for a method whose settings ask for a GPU, else ``cpu``."""
    from tabarena.method import method_entry
    from tabarena.method.registry import settings_of

    entry = method_entry(method)
    default = entry.configs(0) if callable(entry.configs) else entry.configs[0]
    return "gpu" if settings_of(entry.cls, default).gpus else "cpu"


def _plan(args: argparse.Namespace) -> int:
    from tabflow.estimate import estimate
    from tabflow.store import RunStore

    from tabarena.contexts import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2 import CertificateError

    roster = _roster(args.method)
    context = TabArenaV0pt2Context(args.release)
    by_kind: dict[str, list[str]] = {}
    for method in roster:
        by_kind.setdefault(_machine_kind(method), []).append(method)
    root = args.store.rstrip("/")
    for kind, methods in sorted(by_kind.items()):
        try:
            batch = context.plan_study(
                STUDY, methods, configs=roster, datasets=args.dataset or None, uncertified=args.uncertified
            )
        except CertificateError as error:
            print(error, file=sys.stderr)
            print(
                "\nCertify the roster first (the fast tier, on the machine kind of each method), or pass "
                "--uncertified with a reason:",
                file=sys.stderr,
            )
            for other, names in sorted(by_kind.items()):
                gpus = " --gpus 1" if other == "gpu" else ""
                flags = " ".join(f"--method {name}" for name in names)
                print(
                    f"  tabflow certify --store {root}/{other} {flags} --backend skypilot --ship{gpus}\n"
                    f"  tabflow certify --store {root}/{other} {flags} --collect",
                    file=sys.stderr,
                )
            return 2
        store = f"{root}/{kind}"
        RunStore.open(store).save_batch(batch)
        found = estimate(batch)
        hours = sum(found.hours(preemptible=preemptible) for preemptible in (True, False))
        counts = ", ".join(f"{name} x{roster[name]}" for name in methods)
        print(
            f"{kind}: {len(batch.items):,} items planned into {store} ({counts}); at most {hours:,.1f} machine hours."
        )
        gpus = " --gpus 1" if kind == "gpu" else ""
        print(f"  tabflow prepare --store {store} --mirror <mirror>")
        for name in methods:
            print(
                f"  tabflow launch --store {store} --mirror <mirror> --backend skypilot --ship{gpus} "
                f"--method {name} --workers <n> --hours 4"
            )
    print(f"Then copy every run store into a folder and run: {Path(__file__).name} evaluate --run <folder> ...")
    return 0


def _counts(run: Path) -> dict[str, int]:
    """The configs per method that a run store planned."""
    from tabarena.run import WorkBatch

    counts: dict[str, int] = {}
    for item in WorkBatch.load(run / "batch.json").items:
        counts[item.method] = max(counts.get(item.method, 0), item.config + 1)
    return counts


def _figure(board, path: Path, title: str, *, limit: float) -> None:
    """The Elo of every entry of a leaderboard with its interval, best on top.

    An entry with a larger share of imputed cells than ``limit`` is drawn hollow.
    """
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = board.sort_values("elo")
    figure, axis = plt.subplots(figsize=(8, 0.32 * len(rows) + 1.4))
    spread = [rows["elo-"].to_numpy(), rows["elo+"].to_numpy()] if {"elo-", "elo+"} <= set(rows.columns) else None
    axis.errorbar(rows["elo"], range(len(rows)), xerr=spread, fmt="none", ecolor="#1f4e79", capsize=3)
    over = (rows["imputed"] > limit).to_numpy()
    at = np.arange(len(rows))
    axis.scatter(rows["elo"][~over], at[~over], color="#1f4e79", zorder=3, label=f"at most {limit:.0%} imputed")
    if over.any():
        axis.scatter(rows["elo"][over], at[over], facecolors="white", edgecolors="#1f4e79", zorder=3,
                     label=f"more than {limit:.0%} imputed")  # fmt: skip
        axis.legend(loc="lower right", fontsize=8, frameon=False)
    axis.set_yticks(at, [str(name) for name in rows.index])
    axis.set_xlabel("Elo")
    axis.set_title(title, fontsize=10)
    axis.grid(axis="x", alpha=0.3)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)


def _worklist(folder: str | None, method: str) -> Path | None:
    """The triage worklist of a method below the folder of ``tabflow triage``; ``None`` for a method without one."""
    found = sorted((Path(folder) / method).glob("*.yaml")) if folder else []
    if len(found) > 1:
        raise SystemExit(f"{method} has {len(found)} worklists below {folder}; a smoke run holds one version of it.")
    return found[0] if found else None


def _evaluate(args: argparse.Namespace) -> int:
    import pandas as pd

    from tabarena.contexts import TabArenaV0pt2Context
    from tabarena.contexts.tabarena_v0pt2 import EvaluationSettings
    from tabarena.store import ResultStore
    from tabarena.store.cli import main as store_cli

    out = Path(args.out)
    bucket, packs = out / "bucket", out / "packs"
    shutil.rmtree(out, ignore_errors=True)
    packs.mkdir(parents=True)
    counts: dict[str, int] = {}
    for run in map(Path, args.run):
        for method, count in _counts(run).items():
            counts[method] = count
            pack = packs / method
            packed = ["pack", "--items", str(run / "items"), "--out", str(pack), "--method", method, "--study", STUDY]
            worklist = _worklist(args.triage, method)
            if worklist is not None:
                packed += ["--triage", str(worklist)]
            uploaded = ["upload", "--run", str(pack), "--arena", ARENA, "--method", method, "--root", str(bucket)]
            if store_cli(packed) or store_cli([*uploaded, "--no-dry-run"]):
                return 1
    if store_cli(["references", "--release", args.release, "--out", str(bucket)]):
        return 1

    context = TabArenaV0pt2Context(args.release).of_study(STUDY, n_configs=counts)
    store = ResultStore(bucket, ARENA).of_study(STUDY)
    first = [args.reference] if args.reference else []
    reference = tuple(f"{name} (default)" for name in dict.fromkeys([*first, *counts]))
    settings = EvaluationSettings(reference=reference, max_imputed_share=args.max_imputed_share)
    evaluation = context.evaluate(store, list(counts), subset="pilot", settings=settings, workers=args.workers)
    for method, state in evaluation.states.items():
        print(f"{method}: {state.state}. {state.why}")
    if all(state.state == "incomplete" for state in evaluation.states.values()):
        print(
            "No method is on the board. Run the missing items, close the entries of the triage worklists and "
            "pass their folder as --triage.",
            file=sys.stderr,
        )
        return 1
    results = evaluation.results
    unfilled = sorted(set(results[results.metric_error.isna()].dataset))
    if unfilled:
        print(f"Left out, as no reference has a result there: {', '.join(unfilled)}.")
        evaluation = evaluation.on(set(results.dataset) - set(unfilled))
    board = evaluation.leaderboard()
    board.to_csv(out / "leaderboard.csv")
    pd.set_option("display.width", 200, "display.max_columns", 20)
    columns = ("elo", "elo+", "elo-", "improvability", "imputed", "n_datasets", "time_total_s")
    print(board[[name for name in columns if name in board]].to_string())
    limit = EvaluationSettings().max_imputed_share
    over = sorted(board.index[board.imputed > limit])
    if over:
        print(f"A board of the arena holds no entry with more than {limit:.0%} imputed cells: {', '.join(over)}.")
    _figure(board, out / "leaderboard.png", f"TabArena-v0.2 smoke run\n{args.release}", limit=limit)
    if not args.no_website:
        tables = context.write_website_grid(store, evaluation, out / "site", count_categories=True)
        print(f"{len(tables):,} website tables written below {out / 'site'}.")
    print(f"The leaderboard is {out / 'leaderboard.csv'}, its figure {out / 'leaderboard.png'}.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Plan the roster under the smoke study, one run store per machine kind.")
    plan.add_argument("--release", required=True, help="the Data Foundry release, as name@version")
    plan.add_argument("--store", required=True, help="the folder, gs://... or s3://... that holds the run stores")
    plan.add_argument("--method", action="append", help="NAME or NAME=CONFIGS; repeat. The default roster when absent")
    plan.add_argument("--dataset", action="append", help="a task of the release; every task when absent")
    plan.add_argument("--uncertified", help="the reason to plan methods without a certificate that holds")
    plan.set_defaults(run_command=_plan)
    evaluate = commands.add_parser("evaluate", help="Turn finished run stores into a leaderboard.")
    evaluate.add_argument("--release", required=True)
    evaluate.add_argument("--run", action="append", required=True, help="a local copy of a run store; repeat")
    evaluate.add_argument("--triage", help="the folder of the triage worklists, as tabflow triage wrote them")
    evaluate.add_argument("--out", required=True, help="a folder for the bucket stand-in and the outputs; replaced")
    evaluate.add_argument("--reference", help="the method whose default anchors the Elo; the first one when absent")
    evaluate.add_argument(
        "--max-imputed-share",
        type=float,
        default=1.0,
        help="the largest share of imputed cells of an entry on the board",
    )
    evaluate.add_argument("--workers", type=int, default=1)
    evaluate.add_argument("--no-website", action="store_true", help="leave out the website output")
    evaluate.set_defaults(run_command=_evaluate)
    args = parser.parse_args(argv)
    return args.run_command(args)


if __name__ == "__main__":
    sys.exit(main())
