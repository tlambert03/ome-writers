"""Full integration testing, from schema declaration to on-disk file verification."""

from __future__ import annotations

import contextlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from unittest.mock import Mock

import numpy as np
import pytest
import yaozarrs
from yaozarrs import v05

from ome_writers import (
    AcquisitionSettings,
    Dimension,
    Plate,
    Position,
    _memory,
    create_stream,
)
from tests._utils import (
    EXT,
    assert_frames_equal,
    expected_positions,
    frame_numbers,
    new_settings,
    read_array_data,
    write_frames,
)

if TYPE_CHECKING:
    from types import ModuleType

    from ome_writers._schema import BackendName

# NOTES:
# - All root_paths will be replaced with temporary directories during testing.
D = Dimension  # alias, for brevity
# Cases that every backend must store the same way. What only OME-TIFF has
# (multi-file modes, early stops, compression) is in `test_tiff_pixels.py`.
CASES = [
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="y", count=64, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=64, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="c", count=2, type="channel"),
            D(name="y", count=64, chunk_size=64, unit="micrometer", scale=0.1),
            D(name="x", count=64, chunk_size=64, unit="micrometer", scale=0.1),
        ],
        dtype="uint8",
    ),
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=2, type="time"),
            D(name="c", count=3, type="channel"),
            D(name="z", count=4, type="space", scale=5),
            D(name="y", count=128, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=192, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # transpose z and c ...
    # because we always write out valid OME-Zarr by default (i.e. TCZYX as of v0.5)
    # this exercises non-standard dimension orders
    # validation is ensured by yaozarrs.validate_zarr_store()
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=2, type="time"),
            D(name="z", count=4, type="space", scale=5),
            D(name="c", count=3, type="channel"),
            D(name="y", count=128, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=192, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # Multi-position case
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="p", type="position", coords=["Pos0", "Pos1"]),
            D(name="z", count=3, type="space"),
            D(name="y", count=128, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=192, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # position interleaved with other dimensions
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=3, type="time"),
            D(name="p", type="position", coords=["Pos0", "Pos1"]),
            D(name="y", count=128, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=192, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # Plate case
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=3, chunk_size=1, type="time"),
            D(
                name="p",
                type="position",
                coords=[
                    Position(name="fov0", plate_row="A", plate_column="1"),
                    Position(name="fov0", plate_row="C", plate_column="4"),
                    Position(name="fov1", plate_row="C", plate_column="4"),
                ],
            ),
            D(name="c", count=2, chunk_size=1, type="channel"),
            D(name="z", count=4, chunk_size=1, type="space"),
            D(name="y", count=128, chunk_size=64, type="space"),
            D(name="x", count=192, chunk_size=64, type="space"),
        ],
        dtype="uint16",
        plate=Plate(
            name="Example Plate",
            row_names=["A", "B", "C", "D"],
            column_names=["1", "2", "3", "4", "5", "6", "7", "8"],
        ),
    ),
    # Unbounded first dimension (mimics runtime-determined acquisition length)
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=None, chunk_size=1, type="time"),  # unbounded
            D(name="c", count=2, type="channel"),
            D(name="z", count=3, type="space"),
            D(name="y", count=128, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=192, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # Single unbounded dim
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=None),
            D(name="y", count=128, chunk_size=128, unit="um"),
            D(name="x", count=128, chunk_size=128, unit="um"),
        ],
        dtype="uint16",
    ),
    # Unbounded with chunk buffering (tests resize with buffering enabled)
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=None, chunk_size=1, type="time"),  # unbounded
            D(name="z", count=8, chunk_size=4, type="space"),  # chunked
            D(name="y", count=64, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=64, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # Chunk buffering: 3D with chunk_size=4
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="z", count=16, chunk_size=4, unit="micrometer", scale=0.5),
            D(name="y", count=64, chunk_size=64, unit="micrometer", scale=0.1),
            D(name="x", count=64, chunk_size=64, unit="micrometer", scale=0.1),
        ],
        dtype="uint16",
    ),
    # Chunk buffering with transposition (storage_order != acquisition)
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=2, type="time"),
            D(name="z", count=8, chunk_size=4, type="space"),
            D(name="c", count=4, chunk_size=2, type="channel"),
            D(name="y", count=64, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=64, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # Chunk buffering with partial chunks at finalize
    # (z=17 with non-divisible chunk_size=4)
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="z", count=17, chunk_size=4, type="space"),
            D(name="y", count=64, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=64, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # Chunk buffering with multiple positions
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="p", type="position", coords=["Pos0", "Pos1"]),
            D(name="z", count=8, chunk_size=4, type="space"),
            D(name="y", count=64, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=64, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # Grid positions (tests duplicate names with grid coordinates)
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=2, type="time"),
            D(
                name="p",
                type="position",
                coords=[
                    Position(name="Pos0", grid_row=0, grid_column=0),
                    Position(name="Pos0", grid_row=0, grid_column=1),
                    Position(name="Pos1", grid_row=0, grid_column=0),
                    Position(name="Pos1", grid_row=0, grid_column=1),
                ],
            ),
            D(name="c", count=2, type="channel"),
            D(name="y", count=64, chunk_size=64, type="space", scale=0.1),
            D(name="x", count=64, chunk_size=64, type="space", scale=0.1),
        ],
        dtype="uint16",
    ),
    # Sharding test: shard_size_chunks parameter
    AcquisitionSettings(
        root_path="tmp",
        dimensions=[
            D(name="t", count=4, chunk_size=1, shard_size_chunks=2, type="time"),
            D(name="y", count=512, chunk_size=128, shard_size_chunks=4, type="space"),
            D(name="x", count=512, chunk_size=128, shard_size_chunks=4, type="space"),
        ],
        dtype="uint16",
    ),
]


def _name_case(case: AcquisitionSettings) -> str:
    dims = case.dimensions
    dim_names = "_".join(f"{d.name}{d.count}" for d in dims)
    plate_str = "plate-" if case.plate is not None else ""
    return f"{plate_str}{dim_names}-{case.dtype}"


UNBOUNDED_FRAME_COUNT = 2  # outer indices to write for unbounded dimensions


def _write_case(
    case: AcquisitionSettings, backend: str, tmp_path: Path, *, storage_order: bool
) -> tuple[AcquisitionSettings, list[np.ndarray]]:
    """Write every frame of `case`; return its settings and the expected positions."""
    # Use model_copy to avoid cached_property contamination across tests
    settings = case.model_copy(deep=True)
    settings.root_path = str(tmp_path / f"output{EXT[backend]}")
    settings.format = backend  # type: ignore
    inner = math.prod(d.count or 1 for d in settings.dimensions[1:-2])
    n_frames = settings.num_frames or UNBOUNDED_FRAME_COUNT * inner
    write_frames(settings, n_frames)
    return settings, expected_positions(settings, n_frames, storage_order=storage_order)


@pytest.mark.parametrize("case", CASES, ids=_name_case)
def test_cases(
    case: AcquisitionSettings,
    any_backend: BackendName | Literal["auto"],
    tmp_path: Path,
) -> None:
    """Every backend stores each appended frame where it belongs."""
    is_tiff = EXT[any_backend].endswith("tiff")
    settings, expected = _write_case(
        case, any_backend, tmp_path, storage_order=not is_tiff
    )
    if is_tiff:
        pytest.importorskip("tests._tiff").assert_valid_ome_tiff(settings, expected)
    elif settings.format.name == "ome-zarr":
        _assert_valid_ome_zarr(settings, expected)
    else:
        _assert_valid_scratch(settings, expected)


@pytest.mark.parametrize("case", CASES, ids=_name_case)
def test_cases_bioformats(
    case: AcquisitionSettings, tiff_backend: str, bf: ModuleType, tmp_path: Path
) -> None:
    """Bio-Formats reads each appended frame where it belongs."""
    settings, expected = _write_case(case, tiff_backend, tmp_path, storage_order=False)
    pytest.importorskip("tests._tiff").assert_bioformats_reads(bf, settings, expected)


@pytest.mark.parametrize("fmt", ["tiff", "zarr"])
def test_auto_backend(tmp_path: Path, fmt: str) -> None:
    # just exercise the "auto" backend selection path
    suffix = f".{fmt}"
    settings = AcquisitionSettings(
        root_path=str(tmp_path / f"output.ome{suffix}"),
        dimensions=[
            D(name="c", count=2, type="channel"),
            D(name="y", count=64, chunk_size=64, unit="um", scale=0.1),
            D(name="x", count=64, chunk_size=64, unit="um", scale=0.1),
        ],
        dtype="uint8",
        format="auto",
    )
    frame_shape = tuple(d.count for d in settings.dimensions[-2:])
    try:
        stream = create_stream(settings)
    except Exception as e:
        if "No available backends" in str(e) or "Could not find compatible" in str(e):
            pytest.xfail(f"No available backend for format '{fmt}': {e}")
            return
        raise

    with stream:
        for _ in range(settings.num_frames or 1):
            stream.append(np.empty(frame_shape, dtype=settings.dtype))

    dest = Path(settings.output_path)
    assert dest.exists()
    assert dest.suffix == suffix
    assert dest.is_dir() == (fmt == "zarr")


def _tree(root: Path) -> dict[str, tuple[int, bytes | None]]:
    """Return the modification time and contents of all that is at or under `root`."""
    return {
        str(p.relative_to(root)): (
            p.stat().st_mtime_ns,
            None if p.is_dir() else p.read_bytes(),
        )
        for p in [root, *sorted(root.rglob("*"))]
    }


def test_overwrite_safety(tmp_path: Path, any_backend: str) -> None:
    """Existing data can't be overwritten, unless `overwrite=True`."""
    root_path = tmp_path / f"output{EXT[any_backend]}"
    settings = new_settings(root_path, any_backend, z=2)
    write_frames(settings)
    if root_path.is_dir():
        (root_path / "old_file").touch()

    with pytest.raises(FileExistsError):
        create_stream(settings)

    settings = settings.model_copy(update={"overwrite": True})
    with create_stream(settings) as stream:
        for _ in range(2):
            stream.append(np.ones((6, 8), dtype=settings.dtype))
    assert np.all(read_array_data(root_path) == 1)
    assert not (root_path / "old_file").exists(), "overwrite=True left an old file"


def test_refused_overwrite_leaves_data(
    tmp_path: Path, any_backend: str, request: pytest.FixtureRequest
) -> None:
    """A refused overwrite doesn't change any file that is there."""
    if any_backend == "scratch":
        reason = "bug: it empties manifest.json and frame_metadata.jsonl"
        marker = pytest.mark.xfail(raises=AssertionError, reason=reason, strict=True)
        request.applymarker(marker)
    root_path = tmp_path / f"output{EXT[any_backend]}"
    settings = new_settings(root_path, any_backend, z=2)
    write_frames(settings)
    before = _tree(root_path)

    with pytest.raises(FileExistsError):
        create_stream(settings)
    after = _tree(root_path)
    assert sorted(after) == sorted(before), "files were added or removed"
    assert [name for name in before if after[name] != before[name]] == [], "changed"


@pytest.mark.parametrize("avail_mem", [2_000_000_000, 100_000_000_000])
def test_chunk_memory_warning(
    avail_mem: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test that large chunk buffering triggers memory warning with low memory."""
    # Mock available memory to be low (2 GB)
    # Config uses 64 chunks x 33.6MB = 2.15GB
    # With 80% threshold: 2GB * 0.8 = 1.6GB < 2.15GB → should warn
    mock_get_memory = Mock(return_value=avail_mem)
    monkeypatch.setattr(_memory, "_get_available_memory", mock_get_memory)
    monkeypatch.setattr(_memory.sys, "platform", "win32")  # Pretend we're on Windows

    ctx = (
        pytest.warns(UserWarning, match="Chunk buffering may use")
        if avail_mem < 5_000_000_000
        else contextlib.nullcontext()
    )
    with ctx:
        AcquisitionSettings(
            root_path=str(tmp_path / "output.ome.zarr"),
            dimensions=[
                D(name="z", count=8, chunk_size=4, type="space"),
                D(name="c", count=64, chunk_size=1, type="channel"),
                D(name="y", count=2048, chunk_size=64, type="space"),
                D(name="x", count=2048, chunk_size=64, type="space"),
            ],
            dtype="uint16",
            format={"name": "ome-zarr", "backend": "zarr-python"},
        )


# ---------------------- Helpers for validation ----------------------


@dataclass
class ArrayData:
    """Extracted array metadata and data for validation."""

    shape: tuple[int, ...]
    dtype: np.dtype
    chunks: tuple[int, ...]
    data: np.ndarray
    dimension_names: list[str] | None = None
    shards: tuple[int, ...] | None = None


def _extract_zarr(group: yaozarrs.ZarrGroup, array_path: Path) -> ArrayData:
    """Extract array metadata directly from the zarr.json and array zarr/tensorstore."""
    # https://zarr-specs.readthedocs.io/en/latest/v3/core/index.html
    meta = json.loads((array_path / "zarr.json").read_text())

    outer_chunk_shape = tuple(meta["chunk_grid"]["configuration"]["chunk_shape"])
    for codec in meta["codecs"]:
        if codec["name"] == "sharding_indexed":
            # With sharding: outer chunk_shape is shard size, inner is chunk size
            chunks = tuple(codec["configuration"]["chunk_shape"])
            shards = outer_chunk_shape
            break
    else:
        # Without sharding: outer chunk_shape is chunk size, no shards
        chunks = outer_chunk_shape
        shards = None

    try:
        array_data = np.asarray(group["0"].to_tensorstore())
    except ImportError:
        array_data = np.asarray(group["0"].to_zarr_python())

    return ArrayData(
        shape=tuple(meta["shape"]),
        dtype=np.dtype(meta["data_type"]),
        chunks=chunks,
        shards=shards,
        data=array_data,
        dimension_names=meta.get("dimension_names", []),
    )


def _assert_array_valid(
    extracted: ArrayData, storage_dims: list[D], expected: np.ndarray
) -> None:
    """Validate extracted array data against expected dimensions."""
    expected_chunks = tuple(d.chunk_size or 1 for d in storage_dims)
    expected_names = [d.name for d in storage_dims]

    # Expected shards: chunk_size * shard_size_chunks (if sharding is used)
    expected_shards = None
    if any(d.shard_size_chunks is not None for d in storage_dims):
        expected_shards = tuple(
            (d.chunk_size or 1) * (d.shard_size_chunks or 1) for d in storage_dims
        )

    assert extracted.shape == expected.shape
    assert extracted.dtype == expected.dtype
    assert extracted.chunks == expected_chunks
    assert extracted.dimension_names == expected_names
    # Only check shards if both expected and actually extracted
    if expected_shards is not None and extracted.shards is not None:
        assert extracted.shards == expected_shards, (
            f"Expected shards {expected_shards}, got {extracted.shards}"
        )
    assert_frames_equal(extracted.data, expected)


def _assert_valid_ome_zarr(
    case: AcquisitionSettings, expected: list[np.ndarray]
) -> None:
    root = Path(case.output_path)
    group = yaozarrs.validate_zarr_store(root)
    ome_meta = group.ome_metadata()

    if case.plate is not None:
        assert isinstance(ome_meta, v05.Plate)
        paths = [root / p.plate_row / p.plate_column / p.name for p in case.positions]  # ty: ignore
    elif len(case.positions) == 1:
        assert isinstance(ome_meta, v05.Image)
        paths = [root]
    else:
        assert isinstance(ome_meta, v05.Bf2Raw)
        ome_group = yaozarrs.validate_ome_uri(root / "OME")
        assert isinstance(ome_group.attributes.ome, v05.Series)
        # Construct series names (handles grid coordinates)
        series_names = []
        for pos in case.positions:
            if pos.grid_row is not None and pos.grid_column is not None:
                series_names.append(f"{pos.name}_{pos.grid_row}_{pos.grid_column}")
            else:
                series_names.append(pos.name)
        paths = [root / name for name in series_names]

    dims = case.array_storage_dimensions
    for i, path in enumerate(paths):
        group = yaozarrs.open_group(path)
        assert isinstance(group.ome_metadata(), v05.Image)
        data = _extract_zarr(group, path / "0")
        _assert_array_valid(data, dims, expected[i])


def _assert_valid_scratch(
    case: AcquisitionSettings, expected: list[np.ndarray]
) -> None:
    root = Path(case.output_path)
    manifest = json.loads((root / "manifest.json").read_text())

    # Manifest should round-trip the key settings
    assert manifest["dtype"] == case.dtype
    assert len(manifest["position_shapes"]) == len(case.positions)

    for i, array in enumerate(expected):
        data = read_array_data(root, position_index=i)
        assert_frames_equal(data, array, f"position {i}")


def test_skip_frames(tmp_path: Path, any_backend: str) -> None:
    """Skipped frames read back as zeros, and later frames keep their place."""
    root_path = tmp_path / f"skip_test{EXT[any_backend]}"
    settings = new_settings(root_path, any_backend, t=10, c=2)
    skip = {2, 3, 5}  # all of t=1 (in one call), then (t=2, c=1)
    write_frames(settings, skip=skip)

    (expected,) = expected_positions(settings, skip=skip)
    assert frame_numbers(expected)[:3] == [[0, 1], [None, None], [4, None]]
    assert_frames_equal(read_array_data(root_path), expected)


def test_append_too_many_frames(tmp_path: Path, any_backend: str) -> None:
    """Test that appending more frames than declared raises an error."""
    settings = new_settings(tmp_path / "too_many_frames", any_backend, t=3)
    frame = np.zeros((6, 8), dtype="uint16")
    with create_stream(settings) as stream:
        for _ in range(3):
            stream.append(frame)
        with pytest.raises(IndexError, match="Cannot append frame: would exceed total"):
            stream.append(frame)
