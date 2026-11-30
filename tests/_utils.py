"""Shared test utilities."""

from __future__ import annotations

import json
import math
import threading
import time
from contextlib import suppress
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ome_writers import AcquisitionSettings, Dimension, _stream, create_stream

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    from ome_writers._stream import OMEStream

# file extension of each backend's format, e.g. {"tifffile": ".ome.tiff"}
EXT = {b.name: f".{b.format.replace('-', '.')}" for b in _stream.BACKENDS}
AB = ["A", "B"]  # two positions
_DIM_TYPES = {"t": "time", "c": "channel", "z": "space", "p": "position"}
_NO_WRITER_THREADS = {"ScratchBackend", "ZarrBackend", "ZarrsBackend"}


def new_settings(
    root: Path | str,
    backend: str = "auto",
    *,
    yx: tuple[int, int] = (6, 8),
    pixel_size: float | None = None,
    dtype: str = "uint16",
    mode: str | None = None,
    **kwargs: Any,
) -> AcquisitionSettings:
    """Settings whose index dimensions are the single-letter keywords, in order.

    `t=2` is a count (`None`: unbounded), `p=["A", "B"]` are coords, and a dict
    holds any other `Dimension` fields. `pixel_size` is the Y and X scale, in
    micrometers. `mode` is the OME-TIFF `multi_file_metadata`, and `format` a dict
    of other OME-TIFF format options. Other keywords are passed to
    `AcquisitionSettings`.
    """
    dims = []
    for name in [k for k in kwargs if len(k) == 1]:
        value = kwargs.pop(name)
        if not isinstance(value, dict):
            value = {"coords" if isinstance(value, list) else "count": value}
        dims.append(Dimension(name=name, type=_DIM_TYPES.get(name), **value))
    scale = {"scale": pixel_size, "unit": "micrometer"} if pixel_size else {}
    # (y and x have no type: "space" is inferred from their names)
    dims += [Dimension(name=n, count=c, **scale) for n, c in zip("yx", yx, strict=True)]
    tiff_options = dict(kwargs.pop("format", {}))
    if mode is not None:
        tiff_options["multi_file_metadata"] = mode
    fmt: Any = backend
    if tiff_options:
        fmt = {"name": "ome-tiff", "backend": backend, **tiff_options}
    return AcquisitionSettings(
        root_path=root, dimensions=dims, dtype=dtype, format=fmt, **kwargs
    )


def numbered_frame(i: int, shape: tuple[int, ...], dtype: str) -> np.ndarray:
    """Frame number `i`: never all zeros, and recognized by `frame_number`."""
    values = np.arange(math.prod(shape)) + 7 * (i + 1)
    if (dt := np.dtype(dtype)).kind in "iu":
        values %= np.iinfo(dt).max + 1
    return values.astype(dt).reshape(shape)


def frame_number(frame: np.ndarray) -> int | str | None:
    """Return the `i` of a `numbered_frame`: None for zeros, "?" for anything else."""
    if not frame.any():
        return None
    if frame.dtype.kind in "iu":
        modulus = np.iinfo(frame.dtype).max + 1
        i = (int(frame.flat[0]) * pow(7, -1, modulus) - 1) % modulus
    else:
        i = round(float(frame.flat[0]) / 7) - 1
    same = np.array_equal(frame, numbered_frame(i, frame.shape, frame.dtype.name))
    return i if same else "?"


def _frame_numbers(array: np.ndarray) -> np.ndarray:
    frames = array.reshape(-1, *array.shape[-2:])
    numbers = np.empty(len(frames), dtype=object)
    numbers[:] = [frame_number(frame) for frame in frames]
    return numbers.reshape(array.shape[:-2])


def frame_numbers(array: np.ndarray) -> Any:
    """Return the `frame_number` of every frame in `array`, as nested lists."""
    return _frame_numbers(array).tolist()


def assert_frames_equal(
    actual: np.ndarray, expected: np.ndarray, where: str = ""
) -> None:
    """Assert that arrays are equal; if frames are misplaced, show which is where."""
    assert actual.shape == expected.shape, where
    assert actual.dtype == expected.dtype, where
    numbers = _frame_numbers(actual)
    if "?" not in numbers.ravel().tolist():  # every frame is a numbered one, or zeros
        assert numbers.tolist() == frame_numbers(expected), where
    np.testing.assert_array_equal(actual, expected, err_msg=where)


def _n_frames(settings: AcquisitionSettings, frames: int | None) -> int:
    """Return `frames`, or the number of frames that `settings` declares."""
    if frames is not None:
        return frames
    if settings.num_frames is None:
        raise ValueError("unbounded settings: say how many `frames` to write")
    return settings.num_frames


def write_frames(
    settings: AcquisitionSettings,
    frames: int | None = None,
    *,
    skip: Collection[int] = (),
    frame_metadata: Callable[[int], dict | None] = lambda i: None,
) -> OMEStream:
    """Write frames number 0, 1, ... (all of them if `frames` is None), then close.

    The frames whose number is in `skip` are skipped with `stream.skip()`.
    """
    n = _n_frames(settings, frames)
    shape = tuple(d.count or 0 for d in settings.dimensions[-2:])
    with create_stream(settings) as stream:
        for i in range(n):
            if i in skip:
                if i - 1 not in skip:  # skip each run of frames with one call
                    stream.skip(frames=next(j for j in count(i) if j not in skip) - i)
            else:
                frame = numbered_frame(i, shape, settings.dtype)
                stream.append(frame, frame_metadata=frame_metadata(i))
    return stream


def expected_positions(
    settings: AcquisitionSettings,
    frames: int | None = None,
    skip: Collection[int] = (),
    *,
    storage_order: bool = False,
) -> list[np.ndarray]:
    """Return what each position should hold after `write_frames`.

    Arrays are in acquisition order (or storage order), and end at the last
    outer index (e.g. timepoint) that the position reached: the rest of that
    index is zeros, as are skipped frames. See `test_expected_positions.py` for
    examples. This walks the index space itself, so it doesn't depend on how
    ome-writers routes frames.
    """
    *index, y, x = settings.dimensions
    is_pos = [d.type == "position" for d in index]
    sizes = [d.count or 0 for d in index]
    n = _n_frames(settings, frames)
    if index and index[0].count is None:  # unbounded: the outer indices begun
        sizes[0] = math.ceil(n / math.prod(sizes[1:]))
    shape = [size for size, pos in zip(sizes, is_pos, strict=True) if not pos]
    frame_shape = (y.count or 0, x.count or 0)
    out = [
        np.zeros((*shape, *frame_shape), settings.dtype)
        for _ in range(len(settings.positions))
    ]
    reached = [0] * len(out)
    for i, idx in zip(range(n), np.ndindex(*sizes), strict=False):
        p = idx[is_pos.index(True)] if any(is_pos) else 0
        key = tuple(v for v, pos in zip(idx, is_pos, strict=True) if not pos)
        if i not in skip:
            out[p][key] = numbered_frame(i, frame_shape, settings.dtype)
        if key:
            reached[p] = max(reached[p], key[0] + 1)
    out = [a[:r] if shape else a for a, r in zip(out, reached, strict=True)]
    if storage_order:
        names = [d.name for d, pos in zip(index, is_pos, strict=True) if not pos]
        order = [names.index(d.name) for d in settings.array_storage_dimensions[:-2]]
        out = [a.transpose(*order, -2, -1) for a in out]
    return out


def read_array_data(root: Path | str, position_index: int = 0) -> np.ndarray:
    """Read array data from a Zarr, TIFF, or scratch output root.

    Handles format-specific position/resolution path logic internally.

    Parameters
    ----------
    root : Path | str
        Root output path (e.g. the OME-Zarr store, TIFF file, or scratch dir).
    position_index : int
        Position index to read (default 0).
    """

    root = Path(root)

    # TIFF format
    if str(root).endswith((".tif", ".tiff")):
        import tifffile

        return np.asarray(tifffile.imread(root))

    # Scratch format - has manifest.json with position shapes
    manifest = root / "manifest.json"
    if manifest.exists():
        meta = json.loads(manifest.read_text())
        shape = tuple(meta["position_shapes"][position_index])
        dtype = np.dtype(meta["dtype"])
        arr = np.memmap(
            root / f"pos_{position_index}.dat", dtype=dtype, mode="r", shape=shape
        )
        return np.array(arr)

    # Zarr format - resolve to resolution level 0 array
    array_path = root / "0"
    try:
        import tensorstore as ts

        ts_array = ts.open(
            {
                "driver": "zarr3",
                "kvstore": {"driver": "file", "path": str(array_path)},
            },
            open=True,
        ).result()
        return np.asarray(ts_array.read().result())
    except ImportError:
        import zarr

        return np.asarray(zarr.open_array(array_path))


def wait_for_frames(
    backend: Any,
    position_idx: int = 0,
    expected_count: int | None = None,
    timeout: float = 5.0,
) -> None:
    """Wait for backend to finish writing frames."""
    with suppress(ImportError):
        from ome_writers._backends._tensorstore import TensorstoreBackend

        if isinstance(backend, TensorstoreBackend):
            # Resolve all pending async write futures
            for future in backend._futures:
                future.result()
            return

    with suppress(ImportError):
        from ome_writers._backends._tifffile import TiffBackend

        if isinstance(backend, TiffBackend):
            start = time.time()
            while time.time() - start < timeout:
                thread = backend._position_managers[position_idx].thread
                if thread is None:
                    break
                with thread.state_lock:
                    written = thread.frames_written
                if expected_count is None or written >= expected_count:
                    if written > 0:
                        break
                time.sleep(0.01)  # Small sleep to avoid busy-waiting
            else:
                raise TimeoutError(
                    f"position {position_idx} wrote {written} frames in {timeout} s, "
                    f"expected {expected_count}"
                )
            return

    # (a backend with writer threads must be waited for: don't return silently)
    if (name := type(backend).__name__) not in _NO_WRITER_THREADS:
        raise NotImplementedError(f"don't know how to wait for a {name}")


def wait_until_written(stream: OMEStream, n_frames: int, position: int = 0) -> None:
    """Wait until `n_frames` appended to `position` can be read back.

    (Tests synchronize with the backend's writers here, and nowhere else.)
    """
    wait_for_frames(stream._backend, position, n_frames)


def wait_for_pending_callbacks(stream: OMEStream, timeout: float = 5.0) -> None:
    """Wait for all pending async callbacks to complete (for testing).

    Every worker must reach the barrier, which it can only do after finishing what it's
    running and everything queued ahead of the barrier.
    """
    if executor := stream._callback_executor:
        n_workers = executor._max_workers
        barrier = threading.Barrier(n_workers, timeout=timeout)
        for future in [executor.submit(barrier.wait) for _ in range(n_workers)]:
            future.result(timeout=timeout)
