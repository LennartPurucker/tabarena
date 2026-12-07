"""The Hub weights the registry's models declare (``tabarena.method.weights``).

Every model that fetches weights either declares the repository and commit a TabArena-v0.2 run reads, or is listed
below with what its declaration waits for. The ``network`` test holds each declaration against the Hub: the commit
exists and has every declared file.
"""

from __future__ import annotations

import fnmatch

import pytest

from tabarena.method.settings import class_settings
from tabarena.method.weights import HubWeights, one_commit_per_ref

from .smoke_configs import registry_or_fail

_REGISTRY = registry_or_fail()

OWN_FOLDER = "its library keeps checkpoints in a folder of its own, outside the Hub cache"
NOT_READ = "its library's download code is not read yet"
NOT_DECLARED = {
    "RealTabPFN-v2.5": OWN_FOLDER,
    "TabPFN-v2.6": OWN_FOLDER,
    "TabPFN-3": OWN_FOLDER,
    "TabPFN-3.5": OWN_FOLDER,
    "TabPFN-3.5-Fast": OWN_FOLDER,
    "iLTM": OWN_FOLDER,
    "Nori": NOT_READ,
    "Nori-30M": NOT_READ,
    "TabSTAR-v1.1": NOT_READ,
    "EXAONE-Tabular": NOT_READ,
}
"""The models that fetch weights and declare no commit yet, with what the declaration waits for."""


def _declared() -> dict[str, tuple[HubWeights, ...]]:
    return {name: class_settings(info.model_cls).weights for name, info in _REGISTRY.items()}


def test_a_model_that_fetches_weights_declares_their_commit_or_is_listed():
    declared = _declared()
    fetching = {name for name, info in _REGISTRY.items() if info.prefetch_weights is not None}

    assert {name for name in fetching if not declared[name]} == set(NOT_DECLARED)
    # A model that reads no weights declares none.
    assert {name for name, weights in declared.items() if weights} <= fetching


def test_the_declarations_of_the_whole_registry_fit_into_one_run_mirror():
    every = [w for weights in _declared().values() for w in weights]

    assert one_commit_per_ref(every)  # raises when two models point one branch name at two commits


def test_two_versions_of_a_model_read_two_commits_of_one_repository():
    declared = _declared()
    (old,), (new,) = declared["TabDPT-Turbo"], declared["TabDPT-1.3"]

    assert old.repo == new.repo
    assert old.commit != new.commit
    assert old.refs == new.refs == ()


@pytest.mark.network
def test_every_declared_commit_exists_on_the_hub_and_holds_its_files():
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    problems = []
    for w in one_commit_per_ref(w for weights in _declared().values() for w in weights):
        try:
            info = api.model_info(w.repo, revision=w.commit, token=False)
            files = [
                entry.path
                for entry in api.list_repo_tree(w.repo, revision=w.commit, recursive=True, token=False)
                if hasattr(entry, "size")
            ]
        except Exception as error:
            problems.append(f"{w.repo}@{w.commit}: {type(error).__name__}")
            continue
        if info.sha != w.commit:
            # The Hub serves the id of a tag too, but a cache files a download under the commit.
            problems.append(f"{w.repo}@{w.commit} is no commit; the Hub resolves it to {info.sha}")
        problems += [
            f"{w.repo}@{w.commit} has no file {pattern}" for pattern in w.files if not fnmatch.filter(files, pattern)
        ]

    assert not problems, "\n".join(problems)
