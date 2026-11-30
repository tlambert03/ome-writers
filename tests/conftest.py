"""Fixtures over the installed backends.

The `reason` of an expected failure (`xfail`) starts with what kind it is:

- "bug: ..." ome-writers is wrong (strict: the fix must remove the marker)
- "limitation: ..." not supported yet, and refused with a clear error (strict)
- "upstream: ..." a reader is wrong (not strict: its next release may fix it)
"""

from types import ModuleType

import pytest

from ome_writers import _stream

# show the compared values when an assert in a shared helper fails
pytest.register_assert_rewrite("tests._tiff", "tests._utils")

ZARR_BACKENDS = []
TIFF_BACKENDS = []
INTERNAL_BACKENDS = ["scratch"]
for name, meta in _stream.AVAILABLE_BACKENDS.items():
    if meta.format.endswith("zarr"):
        ZARR_BACKENDS.append(name)
    elif meta.format.endswith("tiff"):
        TIFF_BACKENDS.append(name)
AVAILABLE_BACKENDS = ZARR_BACKENDS + TIFF_BACKENDS + INTERNAL_BACKENDS
# the OME-TIFF tests import tifffile and ome-types
collect_ignore_glob = [] if TIFF_BACKENDS else ["test_tiff*.py"]


@pytest.fixture(params=AVAILABLE_BACKENDS)
def any_backend(request: pytest.FixtureRequest) -> str:
    """Fixture to parametrize tests over available backends."""
    return request.param


# the first Zarr and the first TIFF backend (or else just the first backend)
FIRST_BACKENDS = [b[0] for b in (ZARR_BACKENDS, TIFF_BACKENDS) if b]


@pytest.fixture(params=FIRST_BACKENDS or AVAILABLE_BACKENDS[:1])
def first_backend(request: pytest.FixtureRequest) -> str:
    """Fixture to parametrize tests over the first available backend of each format."""
    return request.param


@pytest.fixture()
def bf() -> ModuleType:
    """Bio-Formats readers (`tests._bf_reader`); skips the test if unavailable."""
    return pytest.importorskip("tests._bf_reader")


@pytest.fixture(params=ZARR_BACKENDS)
def zarr_backend(request: pytest.FixtureRequest) -> str:
    """Fixture to parametrize tests over available Zarr backends."""
    return request.param


@pytest.fixture(params=TIFF_BACKENDS)
def tiff_backend(request: pytest.FixtureRequest) -> str:
    """Fixture to parametrize tests over available TIFF backends."""
    return request.param
