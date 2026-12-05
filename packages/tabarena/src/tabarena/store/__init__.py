"""Hosted results: the layout of an upload, the reader, rescoring, and the write-once upload.

A run leaves item folders in a run store. :func:`pack` merges them into the files of one upload, :func:`upload`
puts them under a new prefix of the results bucket, and a :class:`ResultStore` reads records, arrays and the
rows they belong to from the bucket or a mirror of it. :class:`RecordSource` hands the same results to the
evaluation repository. ``python -m tabarena.store`` runs pack, upload and verify from a shell.
:func:`folder_bucket` makes a folder stand for the bucket, so a run goes through the same upload and is
read by the same store before anything is written to R2.
"""

from __future__ import annotations

from tabarena.store.folder import FolderClient, folder_bucket
from tabarena.store.layout import UploadRef
from tabarena.store.pack import PackError, pack, read_manifest, write_references
from tabarena.store.r2 import (
    Bucket,
    KeyExistsError,
    RemoteMismatchError,
    lock_rules,
    put_if_absent,
    upload,
    upload_references,
    verify_remote,
    write_pointer,
)
from tabarena.store.rescore import NeedsRefitError, final_prediction, rescore, write_rescored
from tabarena.store.result_store import ResultStore, VerificationError, mismatches
from tabarena.store.source import PredictionSource, RecordSource, SplitSide, charged_seconds, repository_of, sides_of

__all__ = [
    "Bucket",
    "FolderClient",
    "KeyExistsError",
    "NeedsRefitError",
    "PackError",
    "PredictionSource",
    "RecordSource",
    "RemoteMismatchError",
    "ResultStore",
    "SplitSide",
    "UploadRef",
    "VerificationError",
    "charged_seconds",
    "final_prediction",
    "folder_bucket",
    "lock_rules",
    "mismatches",
    "pack",
    "put_if_absent",
    "read_manifest",
    "repository_of",
    "rescore",
    "sides_of",
    "upload",
    "upload_references",
    "verify_remote",
    "write_pointer",
    "write_references",
    "write_rescored",
]
