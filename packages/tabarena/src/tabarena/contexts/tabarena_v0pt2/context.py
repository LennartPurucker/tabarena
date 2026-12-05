"""The TabArena-v0.2 context: the tasks of a release, the arena's settings, and the plan of a run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tabarena.contexts.tabarena_v0pt2.budget import N_CONFIGS, POLICY
from tabarena.contexts.tabarena_v0pt2.subsets import SUBSETS, Subset

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from data_foundry.task import TaskSpec

    from tabarena.certify import Certificate
    from tabarena.run import BudgetPolicy, WorkBatch


class CertificateError(RuntimeError):
    """A method is planned without a certificate that holds for the installed code."""


class TabArenaV0pt2Context:
    """TabArena-v0.2 on one Data Foundry release.

    Args:
        release: The release, as ``name@version``.
        store: Where the release is read from; Data Foundry's default when ``None``.
        policy: How budgets follow from a task.
        n_configs: The configs of a method that every split runs, counted from the default.
        subsets: The subsets of the arena by name.
        certificates: The folder certificates are read from; certify's default when ``None``.
        certify_tiers: The tiers whose gates a method has to have passed to be planned.
    """

    name = "TabArena-v0.2"

    def __init__(
        self,
        release: str,
        *,
        store: str | Path | None = None,
        policy: BudgetPolicy = POLICY,
        n_configs: int = N_CONFIGS,
        subsets: Mapping[str, Subset] = SUBSETS,
        certificates: str | Path | None = None,
        certify_tiers: Sequence[str] = ("fast",),
    ):
        self.release, self.store = release, store
        self.policy, self.n_configs = policy, n_configs
        self.subsets = dict(subsets)
        self.certificates, self.certify_tiers = certificates, tuple(certify_tiers)
        self._specs: dict[str, TaskSpec] | None = None

    def specs(self) -> dict[str, TaskSpec]:
        """The task spec of every dataset of the release, by name; read once, and no data file is fetched."""
        if self._specs is None:
            from data_foundry.release import get_release

            self._specs = {spec.name: spec for spec in get_release(self.release, store=self.store).tasks()}
        return self._specs

    def subset(self, subset: str | Subset = "full") -> Subset:
        """A subset by name.

        Raises:
            KeyError: The arena has no such subset.
        """
        if isinstance(subset, Subset):
            return subset
        if subset not in self.subsets:
            raise KeyError(f"{self.name} has no subset {subset!r}; it has {sorted(self.subsets)}.")
        return self.subsets[subset]

    def tasks(self, subset: str | Subset = "full", datasets: Sequence[str] | None = None) -> list[TaskSpec]:
        """The task specs of a subset, by name; ``datasets`` keeps only the named ones.

        Raises:
            KeyError: A named dataset is not in the subset.
        """
        chosen = self.subset(subset)
        specs = {name: spec for name, spec in sorted(self.specs().items()) if chosen.tasks(spec)}
        if datasets is None:
            return list(specs.values())
        unknown = sorted(set(datasets) - set(specs))
        if unknown:
            raise KeyError(f"the subset {chosen.name!r} of {self.release} has no task {unknown}.")
        return [specs[name] for name in datasets]

    def configs_of(self, method: str) -> int:
        """The configs of ``method`` that a split runs: the arena's count, or the whole list of a shorter one."""
        from tabarena.method import method_entry

        entry = method_entry(method)
        return self.n_configs if callable(entry.configs) else min(self.n_configs, len(entry.configs))

    def certificate(self, method: str) -> Certificate | None:
        """The certificate a plan schedules ``method`` under: the newest one that holds for the installed code
        and has passed the gates of the arena's tiers.
        """
        from tabarena.certify import valid_certificate

        return valid_certificate(method, self.certificates, tiers=self.certify_tiers)

    def plan(
        self,
        methods: Sequence[str],
        *,
        subset: str | Subset = "full",
        datasets: Sequence[str] | None = None,
        budget: BudgetPolicy | None = None,
        configs: int | Mapping[str, int] | None = None,
        seed_replicates: Sequence[int] = (0,),
        study: dict | None = None,
        on_demand_above_s: float | None = None,
        uncertified: str | None = None,
    ) -> WorkBatch:
        """The work items of ``methods`` on a subset of the release.

        Args:
            methods: Registry names.
            subset: A subset of the arena, by name or as an object.
            datasets: The tasks of the subset to plan; all of them when ``None``.
            budget: Another budget policy than the arena's. Such a plan is a study.
            configs: Configs per method, counted from the default: one number for all, or one per method. The
                arena's count when ``None``.
            seed_replicates: 0 is the board; other values are seed studies.
            study: Changes to the methods' settings, the same for every item.
            on_demand_above_s: Items with a longer fit budget are planned on machines that are not preempted.
            uncertified: The reason to plan methods that have no certificate that holds. The batch records the
                reason per method, and the records of such a method state no certificate.

        Raises:
            CertificateError: A method has no certificate that holds, and no reason was given.
        """
        from tabarena.certify import why_no_certificate
        from tabarena.run import plan

        chosen = self.subset(subset)
        names = [spec.name for spec in self.tasks(chosen, datasets)]
        keys, without = {}, {}
        for method in methods:
            certificate = self.certificate(method)
            if certificate is not None:
                keys[method] = certificate.key
            else:
                without[method] = why_no_certificate(method, self.certificates, tiers=self.certify_tiers)
        if without and uncertified is None:
            lines = "\n".join(f"  {method}: {why}." for method, why in without.items())
            raise CertificateError(
                f"{len(without)} of {len(methods)} methods cannot be planned:\n{lines}\n"
                "Run `python -P -m tabarena.certify <method>`, or pass uncertified=<reason> to plan them anyway."
            )
        counts = configs
        if counts is None:
            counts = {method: self.configs_of(method) for method in methods}
        return plan(
            self.release,
            list(methods),
            policy=budget or self.policy,
            configs=counts,
            datasets=names,
            splits=chosen.pairs,
            seed_replicates=seed_replicates,
            study=study,
            on_demand_above_s=on_demand_above_s,
            store=self.store,
            certificates=keys,
            uncertified={method: f"{uncertified} ({why})" for method, why in without.items()},
        )
