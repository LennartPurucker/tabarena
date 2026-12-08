"""The settings of a method, frozen per version.

A model or system class states the settings of its method as they are now, and a record stores the settings its
run resolved. The code alone therefore loses what a method was before a change. A history file per method keeps
it: one entry per version with the settings, the pipeline elements and the default config the version was frozen
with. The last entry is the current version, which every record of the method states. Settings that differ from
the last entry are a new version that nobody froze yet (:func:`stale`), and the test of the histories fails on
them as a lock file fails on a changed dependency.

```text
python -P -m tabarena.method.history check
python -P -m tabarena.method.history freeze LightGBM --note "text step: 64 components"
```
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FOLDER = Path(__file__).parent / "frozen"
"""The histories of the methods of TabArena's registries: ``<method>.json``."""
OPERATIONAL = ("version", "warmup_modules", "cheap_hyperparameters", "fork_certified", "concurrency")
"""Settings that say how a run is carried out and not what the method computes: a version does not freeze them."""


@dataclass(frozen=True)
class Version:
    """One version of a method: what it was frozen with."""

    version: str
    frozen_on: str
    note: str
    """What changed against the version before."""
    fingerprint: str
    """A hash of ``frozen``: an entry that was edited after it was written no longer matches it."""
    frozen: dict

    @property
    def pipeline(self) -> dict[str, dict]:
        """The pipeline elements of the version, each as its reference: what a study takes as its override."""
        return dict(self.frozen["pipeline"])


def _plain(value: Any) -> Any:
    """``value`` as JSON data that reads the same in every process."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _plain(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))}
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [_plain(item) for item in value]
        return sorted(items, key=json.dumps) if isinstance(value, (set, frozenset)) else items
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, type) or callable(value):
        return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', type(value).__qualname__)}"
    return f"{type(value).__module__}.{type(value).__qualname__}"


def frozen(name: str) -> dict:
    """What a version of the method ``name`` freezes, as it is now: settings, pipeline and default config."""
    from tabarena.method.registry import method_entry
    from tabarena.method.settings import settings_of

    entry = method_entry(name)
    default = entry.config(0)
    settings = settings_of(entry.cls, default)
    left_out = (*OPERATIONAL, "pipeline")
    stated = {f.name: getattr(settings, f.name) for f in dataclasses.fields(settings) if f.name not in left_out}
    return {
        "kind": entry.board_kind,
        "settings": _plain(stated),
        "pipeline": _plain(settings.pipeline.refs()),
        "default_config": _plain(default),
    }


def fingerprint(what: dict) -> str:
    """The hash an entry stores of what it froze."""
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]


def history_file(name: str, folder: str | Path | None = None) -> Path:
    """The history file of the method ``name``, in ``folder`` or in :data:`FOLDER`."""
    return Path(FOLDER if folder is None else folder) / f"{re.sub(r'[^A-Za-z0-9._+-]', '_', name)}.json"


def read_history(name: str, folder: str | Path | None = None) -> list[Version]:
    """The versions of the method ``name``, oldest first; none for a method without a history."""
    file = history_file(name, folder)
    if not file.exists():
        return []
    return [Version(**entry) for entry in json.loads(file.read_text())["versions"]]


def current_version(name: str, folder: str | Path | None = None) -> str:
    """The version of the method ``name`` its history ends with; empty for a method without a history."""
    versions = read_history(name, folder)
    return versions[-1].version if versions else ""


def _changes(old: Any, new: Any, path: str = "") -> list[str]:
    """The dotted paths at which two frozen dicts differ."""
    if isinstance(old, dict) and isinstance(new, dict):
        keys = sorted(set(old) | set(new))
        return [p for key in keys for p in _changes(old.get(key), new.get(key), f"{path}.{key}" if path else key)]
    return [] if old == new else [path]


def stale(name: str, folder: str | Path | None = None) -> str | None:
    """Why the history of the method ``name`` does not cover its settings as they are; ``None`` when it does."""
    from tabarena.method.registry import method_entry
    from tabarena.method.settings import settings_of

    versions = read_history(name, folder)
    if not versions:
        return f"{name} has no settings history: python -P -m tabarena.method.history freeze {name}"
    edited = [v.version for v in versions if fingerprint(v.frozen) != v.fingerprint]
    if edited:
        return f"{name}: the entries of the versions {edited} were edited after they were frozen."
    entry = method_entry(name)
    stated = settings_of(entry.cls, entry.config(0)).version
    last, now = versions[-1], frozen(name)
    if stated and stated != last.version:
        return f"{name}: the class states version {stated!r}, its history ends with {last.version!r}."
    if now != last.frozen:
        changed = ", ".join(_changes(last.frozen, now))
        return (
            f"{name}: {changed} changed since version {last.version}. A change to what a method computes is a "
            f'new version: python -P -m tabarena.method.history freeze {name} --note "what changed"'
        )
    return None


def freeze(
    name: str,
    *,
    version: str | None = None,
    note: str = "",
    today: str | None = None,
    folder: str | Path | None = None,
) -> Version | None:
    """Append the settings of the method ``name`` as they are to its history, as a new version.

    Args:
        name: The registry name.
        version: The name of the new version; the count of the versions so far plus one when ``None``.
        note: What changed against the version before.
        today: The date of the entry; today's when ``None``.
        folder: The folder of the histories.

    Returns:
        The new entry, or ``None`` when the last entry holds these settings already.

    Raises:
        ValueError: The history has a version of that name.
    """
    versions, now = read_history(name, folder), frozen(name)
    if versions and versions[-1].frozen == now:
        return None
    version = str(len(versions) + 1) if version is None else version
    if version in {v.version for v in versions}:
        raise ValueError(f"The history of {name} has a version {version!r} already.")
    new = Version(version, today or time.strftime("%Y-%m-%d"), note, fingerprint(now), now)
    file = history_file(name, folder)
    file.parent.mkdir(parents=True, exist_ok=True)
    content = {"method": name, "versions": [dataclasses.asdict(v) for v in (*versions, new)]}
    file.write_text(json.dumps(content, indent=1, sort_keys=True) + "\n")
    return new


def registry_methods() -> list[str]:
    """The methods of TabArena's model and system registries that a run can build, by name."""
    from tabarena.method.legacy_registry import entry_from_registries
    from tabarena.models import get_model_registry
    from tabarena.systems import get_system_registry

    names = [*get_model_registry(), *get_system_registry()]
    return sorted(name for name in dict.fromkeys(names) if entry_from_registries(name) is not None)


def main(argv: list[str] | None = None) -> int:
    """``check`` the histories against the settings as they are, or ``freeze`` new versions."""
    top = argparse.ArgumentParser(prog="python -P -m tabarena.method.history", description=__doc__)
    top.formatter_class = argparse.RawDescriptionHelpFormatter
    top.add_argument("command", choices=("check", "freeze"))
    top.add_argument("methods", nargs="*", help="registry names; every method of the registries when absent")
    top.add_argument("--version", help="freeze: the name of the new version of one method")
    top.add_argument("--note", default="", help="freeze: what changed against the version before")
    args = top.parse_args(argv)
    names = args.methods or registry_methods()
    if args.command == "check":
        found = [why for why in map(stale, names) if why is not None]
        print("\n".join(found) if found else f"The histories of {len(names):,} methods cover their settings.")
        return 1 if found else 0
    if args.version and len(names) != 1:
        top.error("--version names the new version of one method")
    for name in names:
        new = freeze(name, version=args.version, note=args.note)
        if new is not None:
            print(f"{name}: version {new.version} frozen ({new.fingerprint}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
