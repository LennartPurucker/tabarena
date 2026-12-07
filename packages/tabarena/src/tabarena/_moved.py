"""The import paths that the packages of :mod:`tabarena.legacy` had before they moved there.

``import tabarena.benchmark.task`` gives the module ``tabarena.legacy.benchmark.task`` itself, not a second copy of
it. A class therefore has one identity under both names, and a stored pickle that names a class by its old module
loads. The first import of an old name warns once per package.

The old names exist from the moment ``tabarena`` itself is imported. A thread that imports an old name while
another thread is still inside the first ``import tabarena`` can miss them.
"""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.util
import sys
import warnings
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence
    from importlib.machinery import ModuleSpec
    from types import CodeType, ModuleType

MOVED = {
    "tabarena.benchmark": "tabarena.legacy.benchmark",
    "tabarena.end_to_end": "tabarena.legacy.end_to_end",
    "tabarena.nips2025_utils": "tabarena.legacy.nips2025_utils",
}
"""Per old name of a package, the name it has now."""


def moved_to(name: str) -> str | None:
    """The name a module has now, for the old name of a moved package or of a module inside one; else ``None``."""
    for old, new in MOVED.items():
        if name == old or name.startswith(old + "."):
            return new + name[len(old) :]
    return None


def _is_package(name: str) -> bool | None:
    """Whether a module of an imported top-level package is a package, read from its files; ``None`` without one."""
    top, _, inside = name.partition(".")
    for root in getattr(sys.modules.get(top), "__path__", ()):
        at = Path(root, *inside.split("."))
        if at.is_dir():
            return True
        if at.with_suffix(".py").is_file():
            return False
    return None


class MovedFinder(importlib.abc.MetaPathFinder, importlib.abc.InspectLoader):
    """Finds a module under the old name of a moved package and hands out the module under its name of today."""

    def __init__(self) -> None:
        self._specs: dict[str, ModuleSpec | None] = {}

    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        """The spec of an old name whose module exists under its name of today; ``None`` for every other name.

        Whether the module exists is read from the files. The import system calls a finder inside its global
        lock, where an import that waits for the import of another thread would never return.
        """
        now = moved_to(fullname)
        is_package = None if now is None else _is_package(now)
        return None if is_package is None else importlib.util.spec_from_loader(fullname, self, is_package=is_package)

    def create_module(self, spec: ModuleSpec) -> ModuleType:
        """The module under its name of today, imported when it is not yet."""
        now = moved_to(spec.name)
        if spec.name in MOVED:
            warnings.warn(f"{spec.name} is {now} now; the old name stays importable.", DeprecationWarning, stacklevel=2)
        module = importlib.import_module(now)
        self._specs[spec.name] = module.__spec__  # the import system is about to write the spec of the old name
        return module

    def exec_module(self, module: ModuleType) -> None:
        """Nothing runs again: the module is loaded. It gets the spec of its own name back."""
        old = module.__spec__.name
        if old in self._specs:
            module.__spec__ = self._specs.pop(old)

    def get_code(self, fullname: str) -> CodeType | None:
        """The code of the module under its name of today, which ``python -m`` runs for an old name."""
        real = importlib.util.find_spec(moved_to(fullname))
        return real.loader.get_code(real.name)

    def get_source(self, fullname: str) -> str | None:
        """The source of the module under its name of today."""
        real = importlib.util.find_spec(moved_to(fullname))
        return real.loader.get_source(real.name)


def install() -> None:
    """Put the finder before the path finder, once: a module must not load a second time under its old name."""
    if not any(isinstance(finder, MovedFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, MovedFinder())
