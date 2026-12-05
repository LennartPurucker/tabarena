"""From a release, methods and a budget policy to the work items of a run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from data_foundry.task import TaskRef

from tabarena.run.environment import code_sha, lock_hash
from tabarena.run.work import WorkBatch, WorkItem

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from data_foundry.task import TaskSpec

    from tabarena.run.budget import BudgetPolicy


def _n_configs(method: str, configs: int | Mapping[str, int] | None) -> int:
    from tabarena.method import method_entry

    entry = method_entry(method)
    asked = configs.get(method) if isinstance(configs, dict) else configs
    if asked is not None:
        return int(asked)
    if callable(entry.configs):
        raise ValueError(f"{method} generates its configs, so the plan needs their number: configs={{{method!r}: n}}.")
    return len(entry.configs)


def plan(
    release: str,
    methods: Sequence[str],
    *,
    policy: BudgetPolicy,
    configs: int | Mapping[str, int] | None = None,
    datasets: Sequence[str] | None = None,
    splits: Callable[[TaskSpec], Sequence[tuple[int, int]]] | None = None,
    seed_replicates: Sequence[int] = (0,),
    study: dict | None = None,
    on_demand_above_s: float | None = None,
    store: str | Path | None = None,
    certificates: Mapping[str, str] | None = None,
    uncertified: Mapping[str, str] | None = None,
) -> WorkBatch:
    """The work items of ``methods`` on the tasks of ``release``, for this environment.

    Args:
        release: The Data Foundry release, as ``name@version``.
        methods: Registry names.
        policy: How budgets follow from a task.
        configs: Configs per method, counted from the default: one number for all, or one per method. ``None``
            takes every config of a method's list.
        datasets: The tasks to plan; every task of the release when ``None``.
        splits: The outer splits of a task to plan, as ``(repeat, fold)`` pairs; every split when ``None``.
        seed_replicates: 0 is the board; other values are seed studies.
        study: Changes to the methods' settings, the same for every item.
        on_demand_above_s: Items with a longer fit budget are planned on machines that are not preempted.
        store: Where the release is read from; Data Foundry's default when ``None``.
        certificates: Per method, the key of the certificate it is planned under; every item of the method and
            its record state the key. An arena's plan fills it (``TabArenaV0pt2Context.plan``).
        uncertified: Per method planned without a certificate that holds, the reason; kept in the batch.

    Returns:
        The batch, with the lock hash and the code sha of this environment.

    Raises:
        KeyError: A dataset is not in the release.
    """
    from data_foundry.release import get_release

    from tabarena.method import method_entry

    specs = {spec.name: spec for spec in get_release(release, store=store).tasks()}
    unknown = sorted(set(datasets or ()) - set(specs))
    if unknown:
        raise KeyError(f"{release} has no task {unknown}.")
    items = []
    for method in methods:
        system = method_entry(method).kind == "system"
        for name in datasets or sorted(specs):
            spec = specs[name]
            budget = policy.budget(spec, system=system)
            preemptible = on_demand_above_s is None or budget.fit_s <= on_demand_above_s
            pairs = [(f.repeat, f.fold) for f in spec.split_facts] if splits is None else list(splits(spec))
            task = TaskRef(name=name, release=release)
            key = (certificates or {}).get(method, "")
            items += [
                WorkItem(method, config, task, repeat, fold, budget, replicate, preemptible, study, certificate=key)
                for repeat, fold in pairs
                for config in range(_n_configs(method, configs))
                for replicate in seed_replicates
            ]
    return WorkBatch(
        items=tuple(items),
        release=release,
        lock_hash=lock_hash(),
        code_sha=code_sha(),
        uncertified=dict(uncertified or {}),
    )
