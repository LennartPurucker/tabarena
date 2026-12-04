"""The arrays of one run on disk, and the hashes a record states about its rows.

Every array is a column block on a row axis: ``test.parquet`` on the test rows, ``fit.parquet`` on the sampled
train rows, ``children.parquet`` on the test rows again. Rows are in ascending row position (the ``row``
column), class columns in the order of the task's classes. Floats are stored as produced, with byte-stream
split and zstd.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from data_foundry.task import Predictions, labels_hash

from tabarena.method.report import Validation

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "CoreArrays",
    "ag_pooled",
    "array_hash",
    "labels_hash",
    "on_axis",
    "read_arrays",
    "rows_hash",
    "sha256_file",
    "write_children",
    "write_fit",
    "write_test",
]
"""``labels_hash`` is Data Foundry's: the train labels of a record and the test labels it scores share one digest."""

TEST_FILE, FIT_FILE, CHILDREN_FILE = "test.parquet", "fit.parquet", "children.parquet"
REDUCTION = "ag_pooled"
"""The per-row mean of the layers: summed in repeat order in float64, divided by the layers that hold the row."""
KIND_KEY = b"tabarena_kind"


def rows_hash(positions: Sequence[int] | np.ndarray | pd.Index) -> str:
    """A hash of row positions: 16 hex characters of sha256 over their int64 values in ascending order."""
    return hashlib.sha256(np.sort(np.asarray(positions, dtype="<i8")).tobytes()).hexdigest()[:16]


def array_hash(values: np.ndarray) -> str:
    """A hash of an array's shape, dtype and bytes, 16 hex characters."""
    values = np.ascontiguousarray(values)
    head = f"{values.shape}{values.dtype.str}".encode()
    return hashlib.sha256(head + values.tobytes()).hexdigest()[:16]


def sha256_file(path: Path) -> str:
    """The sha256 of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ag_pooled(layers: np.ndarray, fold_of: np.ndarray) -> np.ndarray:
    """The reduction ``ag_pooled`` on the train row axis.

    Args:
        layers: ``(repeats, rows[, classes])``: each repeat's validation prediction per row.
        fold_of: ``(repeats, rows)``: the model that validated each row, -1 where none did.

    Returns:
        ``(rows[, classes])`` in float32; NaN for a row that no model validated.
    """
    validated = np.asarray(fold_of) >= 0
    total = np.zeros(layers.shape[1:], dtype=np.float64)
    for r in range(len(layers)):
        total[validated[r]] += layers[r][validated[r]]
    count = validated.sum(axis=0)
    divisor = np.maximum(count, 1)
    pooled = (total / (divisor[:, None] if total.ndim == 2 else divisor)).astype(np.float32)
    pooled[count == 0] = np.nan
    return pooled


def on_axis(pred: Predictions, axis: pd.Index) -> np.ndarray:
    """The values of ``pred`` on a row axis that holds its rows; NaN (or ``None``) where it has none."""
    values = np.asarray(pred.values)
    at = axis.get_indexer(pred.index)
    if (at < 0).any():
        raise ValueError("A prediction names a row that is not on the row axis.")
    if pred.kind == "label":
        out = np.full(len(axis), None, dtype=object)
    else:
        out = np.full((len(axis), *values.shape[1:]), np.nan, dtype=values.dtype if values.dtype.kind == "f" else float)
    out[at] = values
    return out


def _columns(prefix: str, values: np.ndarray) -> dict[str, np.ndarray]:
    if values.ndim == 1:
        return {prefix: values}
    return {f"{prefix}.{c}": values[:, c] for c in range(values.shape[1])}


def _block(frame: pd.DataFrame, prefix: str) -> np.ndarray | None:
    if prefix in frame.columns:
        return frame[prefix].to_numpy()
    columns = [c for c in frame.columns if c.startswith(f"{prefix}.") and c[len(prefix) + 1 :].isdigit()]
    if not columns:
        return None
    return frame[sorted(columns, key=lambda c: int(c.rsplit(".", 1)[1]))].to_numpy()


def _write(path: Path, columns: dict[str, np.ndarray], kinds: dict[str, str]) -> str:
    table = pa.table({name: pa.array(values) for name, values in columns.items()})
    table = table.replace_schema_metadata({KIND_KEY: repr(sorted(kinds.items())).encode()})
    split = [name for name, values in columns.items() if np.asarray(values).dtype.kind == "f"]
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd", use_byte_stream_split=split or False, use_dictionary=False)
    return sha256_file(path)


def _read(path: Path) -> pd.DataFrame:
    """A file of this module as a frame; through pyarrow, as pandas' own reader can abort at interpreter exit."""
    return pq.ParquetFile(path).read().to_pandas()


def _kinds(path: Path) -> dict[str, str]:
    import ast

    meta = pq.read_schema(path).metadata or {}
    return dict(ast.literal_eval(meta.get(KIND_KEY, b"[]").decode()))


def write_test(folder: Path, raw: Predictions, final: Predictions | None) -> dict[str, str]:
    """Write the test side: the model's raw output, and the final prediction when it is given.

    Returns:
        The file name and its sha256.
    """
    order = np.argsort(np.asarray(raw.index), kind="stable")
    columns: dict[str, np.ndarray] = {"row": np.asarray(raw.index, dtype=np.int64)[order]}
    columns.update(_columns("pred_test", np.asarray(raw.values)[order]))
    kinds = {"pred_test": raw.kind}
    if final is not None:
        at = pd.Index(final.index).get_indexer(columns["row"])
        columns.update(_columns("pred_final", np.asarray(final.values)[at]))
        kinds["pred_final"] = final.kind
    return {TEST_FILE: _write(folder / TEST_FILE, columns, kinds)}


def write_children(folder: Path, children: Sequence[Predictions]) -> dict[str, str]:
    """Write each child's prediction of the test rows; nothing for fewer than two children."""
    if len(children) < 2:
        return {}
    rows = np.sort(np.asarray(children[0].index, dtype=np.int64))
    columns: dict[str, np.ndarray] = {"row": rows}
    for k, child in enumerate(children):
        at = pd.Index(child.index).get_indexer(rows)
        columns.update(_columns(f"child{k}", np.asarray(child.values)[at]))
    return {CHILDREN_FILE: _write(folder / CHILDREN_FILE, columns, {"children": children[0].kind})}


def write_fit(folder: Path, axis: pd.Index, validation: Validation | None) -> tuple[dict[str, str], dict[str, str]]:
    """Write the train side of a run: the validation layers, who validated each row, and what the layout needs.

    The pooled array is left out when the layers give it back bit for bit by :func:`ag_pooled`; the second
    returned dict then names the reduction.

    Args:
        folder: The item's folder.
        axis: The sampled train rows, ascending: the row axis.
        validation: What the method reported, or ``None``.

    Returns:
        The file name with its sha256, and the arrays that are derived instead of stored.
    """
    if validation is None:
        return {}, {}
    fold_of = np.asarray(validation.fold_of)
    columns: dict[str, np.ndarray] = {"row": np.asarray(axis, dtype=np.int64)}
    kind = validation.oof[0].kind
    layers = []
    for r, layer in enumerate(validation.oof):
        values = on_axis(layer, axis)
        layers.append(values)
        columns.update(_columns(f"oof{r}", values))
        columns[f"fold{r}"] = fold_of[r].astype(np.int32)
    if validation.dropped is not None and len(validation.dropped):
        dropped = np.zeros(len(axis), dtype=bool)
        dropped[np.asarray(validation.dropped)] = True
        columns["dropped"] = dropped
    if validation.fit_mask is not None:
        for k, mask in enumerate(np.asarray(validation.fit_mask, dtype=bool)):
            columns[f"fit{k}"] = mask
    derived = {}
    own = None if validation.pooled is None else on_axis(validation.pooled, axis)
    if kind == "label":  # labels have no mean: a pooled array is stored as the method reports it
        if own is not None:
            columns.update(_columns("pooled", own))
    elif own is None or _same_bits(own, ag_pooled(np.stack(layers), fold_of)):
        derived["pooled"] = REDUCTION
    else:
        columns.update(_columns("pooled", own))
    return {FIT_FILE: _write(folder / FIT_FILE, columns, {"oof": kind, "val_kind": validation.kind})}, derived


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


@dataclass(frozen=True)
class CoreArrays:
    """The arrays of one run."""

    pred_test: Predictions
    """The model's raw output on the test rows."""
    validation: Validation | None
    """The validation predictions, who validated each row, and the fit sides where the layout needs them."""
    pred_final: Predictions | None = None
    """The scored prediction, when it was stored next to the raw one."""
    children: tuple[Predictions, ...] = ()
    """Each child's prediction of the test rows, for a bag with several children."""
    fit_rows: pd.Index | None = None
    """The sampled train rows: the row axis of the validation arrays."""


def read_arrays(folder: Path) -> CoreArrays:
    """The arrays of the run in ``folder``."""
    folder = Path(folder)
    test = _read(folder / TEST_FILE)
    kinds = _kinds(folder / TEST_FILE)
    rows = pd.Index(test["row"].to_numpy())
    raw = Predictions(_block(test, "pred_test"), kind=kinds["pred_test"], index=rows)
    final = _block(test, "pred_final")
    children: tuple[Predictions, ...] = ()
    if (folder / CHILDREN_FILE).is_file():
        frame = _read(folder / CHILDREN_FILE)
        kind = _kinds(folder / CHILDREN_FILE)["children"]
        blocks, k = [], 0
        while (block := _block(frame, f"child{k}")) is not None:
            blocks.append(Predictions(block, kind=kind, index=pd.Index(frame["row"].to_numpy())))
            k += 1
        children = tuple(blocks)
    validation, axis = None, None
    if (folder / FIT_FILE).is_file():
        fit = _read(folder / FIT_FILE)
        kinds_fit = _kinds(folder / FIT_FILE)
        axis = pd.Index(fit["row"].to_numpy())
        layers, folds, r = [], [], 0
        while f"fold{r}" in fit.columns:
            fold = fit[f"fold{r}"].to_numpy()
            held = fold >= 0
            layers.append(Predictions(_block(fit, f"oof{r}")[held], kind=kinds_fit["oof"], index=axis[held]))
            folds.append(fold)
            r += 1
        masks = [
            fit[c].to_numpy()
            for c in sorted((c for c in fit.columns if c[:3] == "fit" and c[3:].isdigit()), key=lambda c: int(c[3:]))
        ]
        pooled = _block(fit, "pooled")
        if pooled is not None:
            held = (np.stack(folds) >= 0).any(axis=0)
            pooled = Predictions(pooled[held], kind=kinds_fit["oof"], index=axis[held])
        validation = Validation(
            oof=tuple(layers),
            fold_of=np.stack(folds),
            kind=kinds_fit["val_kind"],
            fit_mask=np.stack(masks) if masks else None,
            dropped=np.flatnonzero(fit["dropped"].to_numpy()) if "dropped" in fit.columns else None,
            pooled=pooled,
        )
    return CoreArrays(
        pred_test=raw,
        validation=validation,
        pred_final=None if final is None else Predictions(final, kind=kinds["pred_final"], index=rows),
        children=children,
        fit_rows=axis,
    )
