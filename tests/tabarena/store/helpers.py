"""A bucket in memory with the rules the upload relies on, and a small run in a local release."""

from __future__ import annotations

import hashlib
import io
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from botocore.exceptions import ClientError
from data_foundry.release import RELEASE_STORE_ENV, build_release
from data_foundry.task import TaskRef, source_from_frame

from tabarena.method import MethodEntry, MethodSettings, register_method
from tabarena.pipeline import SYSTEM_PIPELINE, Temperature
from tabarena.run import Budget, RunEnv, WorkItem, run_item
from tests.tabarena.run.helpers import ToySystem, register_toy, toy_frame

if TYPE_CHECKING:
    from pathlib import Path

RELEASE = "Toy-v1@2026.12.1"
ARENA = "ToyArena"


def _error(code: str, status: int, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}, operation)


class FakeS3:
    """The calls of an S3 client that the store uses, on dicts.

    It keeps two rules of R2 as its documentation states them: a write with ``If-None-Match: *`` of a key that
    exists is answered with 412, and under a locked prefix an overwrite or a delete is answered with 409
    ``ObjectLockedByBucketPolicy`` while a new key can be created.
    """

    def __init__(self, locked: tuple[str, ...] = ()):
        self.objects: dict[tuple[str, str], bytes] = {}
        self.etags: dict[tuple[str, str], str] = {}
        self.parts: dict[str, dict[int, bytes]] = {}
        self.locked = tuple(locked)
        self.calls: list[tuple[str, str]] = []
        self.fail_put_of: str | None = None

    def _store(self, operation: str, bucket: str, key: str, body: bytes, etag: str, condition: str | None) -> None:
        self.calls.append((operation, key))
        if self.fail_put_of is not None and self.fail_put_of in key:
            raise _error("InternalError", 500, operation)
        if (bucket, key) in self.objects:
            if self.locked and key.startswith(self.locked):
                raise _error("ObjectLockedByBucketPolicy", 409, operation)
            if condition == "*":
                raise _error("PreconditionFailed", 412, operation)
        self.objects[(bucket, key)] = body
        self.etags[(bucket, key)] = etag

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, IfNoneMatch: str | None = None) -> dict:
        etag = hashlib.md5(Body).hexdigest()  # noqa: S324
        self._store("PutObject", Bucket, Key, bytes(Body), etag, IfNoneMatch)
        return {"ETag": f'"{etag}"'}

    def head_object(self, *, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise _error("404", 404, "HeadObject")
        return {"ContentLength": len(self.objects[(Bucket, Key)]), "ETag": f'"{self.etags[(Bucket, Key)]}"'}

    def get_object(self, *, Bucket: str, Key: str) -> dict:
        if (Bucket, Key) not in self.objects:
            raise _error("NoSuchKey", 404, "GetObject")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def delete_object(self, *, Bucket: str, Key: str) -> dict:
        if self.locked and Key.startswith(self.locked):
            raise _error("ObjectLockedByBucketPolicy", 409, "DeleteObject")
        self.objects.pop((Bucket, Key), None)
        return {}

    def create_multipart_upload(self, *, Bucket: str, Key: str) -> dict:
        upload = f"upload-{len(self.parts)}"
        self.parts[upload] = {}
        return {"UploadId": upload}

    def upload_part(self, *, Bucket: str, Key: str, UploadId: str, PartNumber: int, Body: bytes) -> dict:
        self.parts[UploadId][PartNumber] = bytes(Body)
        return {"ETag": f'"{hashlib.md5(Body).hexdigest()}"'}  # noqa: S324

    def complete_multipart_upload(
        self, *, Bucket: str, Key: str, UploadId: str, MultipartUpload: dict, IfNoneMatch: str | None = None
    ) -> dict:
        parts = [self.parts[UploadId][part["PartNumber"]] for part in MultipartUpload["Parts"]]
        digests = b"".join(hashlib.md5(part).digest() for part in parts)  # noqa: S324
        etag = f"{hashlib.md5(digests).hexdigest()}-{len(parts)}"  # noqa: S324
        self._store("CompleteMultipartUpload", Bucket, Key, b"".join(parts), etag, IfNoneMatch)
        del self.parts[UploadId]
        return {"ETag": f'"{etag}"'}

    def abort_multipart_upload(self, *, Bucket: str, Key: str, UploadId: str) -> dict:
        self.parts.pop(UploadId, None)
        return {}

    def keys(self, bucket: str, prefix: str = "") -> list[str]:
        return sorted(key for held, key in self.objects if held == bucket and key.startswith(prefix))


class ToyCalibrated(ToySystem):
    """The toy system with a temperature that is tried on a few hundred validated rows."""

    settings: ClassVar[MethodSettings] = MethodSettings(
        name="ToyCalibrated", pipeline=SYSTEM_PIPELINE.replace(calibration=Temperature(min_rows=50)), seed_param=None
    )


def register_toys() -> None:
    register_toy()
    register_method(MethodEntry(name="ToyCalibrated", cls=ToyCalibrated, configs=({}, {"folds": 3})), replace=True)


def _source(name: str, problem: str, metric: str, n: int):
    rows = np.arange(n)
    splits = [(rows[rows % 3 != k], rows[rows % 3 == k]) for k in range(3)]
    frame = toy_frame(n, problem=problem)
    return source_from_frame(frame, name=name, target="y", metric=metric, splits=splits, problem_type=problem)


def release(tmp: Path, monkeypatch) -> Path:
    """A local release of three toy tasks, set as the store that task references are read from."""
    folder = tmp / "released"
    sources = [
        _source("toy_binary", "binary", "roc_auc", 240),
        _source("toy_multi", "multiclass", "log_loss", 600),
        _source("toy_reg", "regression", "rmse", 180),
    ]
    build_release(RELEASE, sources, folder)
    monkeypatch.setenv(RELEASE_STORE_ENV, str(folder))
    return folder


def run(tmp: Path, method: str, dataset: str, *, config: int = 0, fold: int = 0, attempt: int = 0):
    """Run one item into ``<tmp>/items``, the layout of a run store's item folders."""
    item = WorkItem(
        method=method,
        config=config,
        task=TaskRef(name=dataset, release=RELEASE),
        repeat=0,
        fold=fold,
        budget=Budget(fit_s=60.0, predict_s=60.0, setup_s=60.0),
        attempt=attempt,
    )
    record = run_item(item, env=RunEnv(out=tmp / "items", scratch=tmp / "scratch"))
    return item, record
