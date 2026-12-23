"""Shared fixtures for the test harness.

The tests in this folder fall into two groups:
  - repository tests (secrets, config.yml, versioned file types): always run, they only need the git checkout;
  - data tests (frozen inputs, final dataset, DOI export): need the local data/ and generated_data/
    folders, which are not versioned (see README, Data). They are skipped when the files are absent.

Run from the repository root:  python -m pytest tests/pytest -v
"""
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope='session')
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope='session')
def generated_data(repo_root) -> Path:
    return repo_root / 'generated_data'


@pytest.fixture(scope='session')
def frozen_dir(repo_root) -> Path:
    return repo_root / 'data' / 'frozen'


def require(path: Path) -> Path:
    """Skip the calling test when a local (non-versioned) file is missing."""
    if not path.exists():
        pytest.skip(f'local data not available: {path}')
    return path
