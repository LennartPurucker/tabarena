"""Arena evaluation contexts.

A *context* bundles everything an evaluation needs to know about a benchmark family — its method
collection, its task metadata, and its subset predicates. Concrete contexts subclass
:class:`AbstractArenaContext`: :class:`TabArenaContext` is the TabArena-v0.1 context and
:class:`BeyondArenaContext` the data-foundry (BeyondArena) one. New benchmark families add a
context module here. :class:`TabArenaV0pt2Context` is TabArena-v0.2 on a Data Foundry release; it is a class of
its own and shares no code with the other two.

Re-exports are resolved lazily (PEP 562) so importing ``tabarena.contexts`` does not eagerly pull
in the heavy context modules — preserving the lazy-import cycle avoidance the runners rely on.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

# The validation protocol module is stdlib-only, so re-exporting it here is equally cheap.
from tabarena.benchmark.validation_protocol import (
    BEYONDARENA_VALIDATION_PROTOCOL,
    TABARENA_V0PT1_VALIDATION_PROTOCOL,
    ValidationProtocol,
    ValidationProtocolError,
)

# CacheConfig lives in the lightweight top-level `tabarena.caching` module (only `os` + deferred
# imports), so re-exporting it here is cheap and does not pull in the heavy context modules.
from tabarena.caching import CacheConfig

if TYPE_CHECKING:
    from .abstract_arena_context import AbstractArenaContext
    from .beyondarena.context import BeyondArenaContext
    from .tabarena.context import TabArenaContext
    from .tabarena_v0pt2.context import TabArenaV0pt2Context

__all__ = [
    "BEYONDARENA_VALIDATION_PROTOCOL",
    "TABARENA_V0PT1_VALIDATION_PROTOCOL",
    "AbstractArenaContext",
    "BeyondArenaContext",
    "CacheConfig",
    "TabArenaContext",
    "TabArenaV0pt2Context",
    "ValidationProtocol",
    "ValidationProtocolError",
]

_EXPORTS = {
    "AbstractArenaContext": "abstract_arena_context",
    "TabArenaContext": "tabarena.context",
    "BeyondArenaContext": "beyondarena.context",
    "TabArenaV0pt2Context": "tabarena_v0pt2.context",
}


def __getattr__(name: str):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(f"{__name__}.{module}"), name)
