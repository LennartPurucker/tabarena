"""Methods of TabArena's registries (``models/<key>/info.py``, ``systems/<key>/info.py``) as entries a run can build."""

from __future__ import annotations

from tabarena.method.registry import MethodEntry


def entry_from_model_registry(name: str) -> MethodEntry | None:
    """The model ``name`` of the model registry with its ordered config list, or ``None`` when it has none."""
    from tabarena.models.utils import get_configs_generator_from_name

    try:
        generator = get_configs_generator_from_name(name)
    except (KeyError, ValueError):
        return None
    return MethodEntry(name=name, cls=generator.model_cls, configs=_Configs(generator))


def entry_from_registries(name: str) -> MethodEntry | None:
    """The model or the system ``name`` of TabArena's registries, or ``None`` when neither registry holds it."""
    entry = entry_from_model_registry(name)
    if entry is None:
        from tabarena.systems._method import entry_from_system_registry

        entry = entry_from_system_registry(name)
    return entry


class _Configs:
    """The ordered config list of a search space: the manual configs, then random ones, drawn on request."""

    def __init__(self, generator) -> None:
        self.generator = generator
        self._drawn: list[dict] = []

    def __call__(self, position: int) -> dict:
        manual = len(self.generator.manual_configs)
        if position >= len(self._drawn):
            configs = self.generator.generate_all_configs_lst(num_random_configs=max(0, position + 1 - manual))
            self._drawn = [dict(c) for c in configs]
        if position >= len(self._drawn):
            raise IndexError(f"{self.generator.name} has {len(self._drawn)} configs; there is no config {position}.")
        config = dict(self._drawn[position])
        for key in ("ag_args", "ag_args_ensemble", "ag_args_fit"):  # naming and bagging belong to the run
            config.pop(key, None)
        return config
