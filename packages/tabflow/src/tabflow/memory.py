"""The memory an item's machine has left, and whether the kernel killed a process for memory."""

from __future__ import annotations

from pathlib import Path

import psutil

CGROUP_ROOT = Path("/sys/fs/cgroup")


def _own_cgroup() -> Path | None:
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("0::"):
            return CGROUP_ROOT / line[3:].lstrip("/")
    return None


def _number(path: Path, name: str | None = None) -> int | None:
    """A number in a cgroup file: its whole content, or the value after ``name`` in a file of ``name value`` lines."""
    try:
        text = path.read_text()
    except OSError:
        return None
    if name is None:
        return int(text) if text.strip().isdigit() else None
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        if key == name and value.strip().isdigit():
            return int(value)
    return None


def memory_use() -> tuple[float, float]:
    """Bytes in use and the limit they count against.

    Inside a cgroup with a memory limit (a SLURM job, a container) these are the cgroup's: its usage without the
    file cache the kernel can drop, against its limit. Otherwise they are the machine's.
    """
    machine = psutil.virtual_memory()
    folder = _own_cgroup()
    while folder is not None and CGROUP_ROOT in (folder, *folder.parents):
        limit, current = _number(folder / "memory.max"), _number(folder / "memory.current")
        if limit is not None and current is not None and limit < machine.total:
            return float(current - (_number(folder / "memory.stat", "inactive_file") or 0)), float(limit)
        if folder == CGROUP_ROOT:
            break
        folder = folder.parent
    return float(machine.total - machine.available), float(machine.total)


def oom_kills() -> int | None:
    """How many processes the kernel has killed for memory on this machine since it started; ``None`` when unknown."""
    return _number(Path("/proc/vmstat"), "oom_kill")
