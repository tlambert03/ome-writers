"""Views of OME-TIFF streams, while they are written and after they are closed.

Public API only, but for one thing: to read frames back while a stream is open,
`_append` waits for the backend's writer threads (`wait_until_written`, which
must learn how to wait for any new backend). Otherwise, any OME-TIFF backend must
pass these unchanged (the expected failures marked "limitation" should then pass,
and lose their marker).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from ome_writers import create_stream
from tests._tiff import MODES
from tests._utils import (
    AB,
    assert_frames_equal,
    expected_positions,
    new_settings,
    numbered_frame,
    wait_for_pending_callbacks,
    wait_until_written,
    write_frames,
)

if TYPE_CHECKING:
    from pathlib import Path

    from ome_writers import OMEStream


def _append(stream: OMEStream, frames: range) -> None:
    """Append the frames numbered `frames`, and wait until they are written."""
    for i in frames:
        stream.append(numbered_frame(i, (6, 8), "uint16"))
    if frames:
        wait_until_written(stream, frames.stop)


def test_live_view(tmp_path: Path, tiff_backend: str) -> None:
    """A view opened before any frame shows the frames as they are written."""
    settings = new_settings(tmp_path / "live.ome.tiff", tiff_backend, t=5, c=2)
    with create_stream(settings) as stream:
        view = stream.view()
        _append(stream, range(10))
        wait_for_pending_callbacks(stream)  # (they update the view's shape)

        assert view.shape == (5, 2, 6, 8)
        assert_frames_equal(view[:], expected_positions(settings)[0])


# Views can't decode compressed pages yet: they need a complete, closed file.
# What should work is an expected failure of `test_view_shows_written_frames`;
# until it does, `test_compressed_view_is_refused` checks for a clear error.
COMPRESSED_UNSUPPORTED = {
    "lzw-open": ("lzw", 3, False),
    "lzw-closed-after-1-of-3": ("lzw", 1, True),
    "lzw-closed-empty": ("lzw", 0, True),
}
LIMITATION = pytest.mark.xfail(
    raises=NotImplementedError,
    strict=True,
    reason="limitation: views of compressed files need every frame, and a closed file",
)


def _view_of_3_timepoints(
    tmp_path: Path, backend: str, compression: str | None, frames: int, closed: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Write `frames` of 3 timepoints; return the whole view, and what it should be."""
    if compression == "lzw":
        pytest.importorskip("imagecodecs")
    settings = new_settings(
        tmp_path / "view.ome.tiff", backend, t=3, compression=compression
    )
    expected = np.zeros((3, 6, 8), "uint16")  # frames not written yet read as zeros
    expected[:frames] = expected_positions(settings, frames)[0]
    with create_stream(settings) as stream:
        _append(stream, range(frames))
        if not closed:
            return stream.view(dynamic_shape=False)[:], expected
    return stream.view(dynamic_shape=False)[:], expected


@pytest.mark.parametrize(
    ("compression", "frames", "closed"),
    [
        pytest.param(None, 2, False, id="open"),
        pytest.param(None, 3, True, id="closed"),
        pytest.param(None, 1, True, id="closed-after-1-of-3"),
        pytest.param(None, 0, True, id="closed-empty"),
        pytest.param("lzw", 3, True, id="lzw-closed"),
        *(
            pytest.param(*case, id=name, marks=LIMITATION)
            for name, case in COMPRESSED_UNSUPPORTED.items()
        ),
    ],
)
def test_view_shows_written_frames(
    tmp_path: Path,
    tiff_backend: str,
    compression: str | None,
    frames: int,
    closed: bool,
) -> None:
    """A view has the declared shape: the frames written, then zeros."""
    view, expected = _view_of_3_timepoints(
        tmp_path, tiff_backend, compression, frames, closed
    )
    assert_frames_equal(view, expected)


@pytest.mark.parametrize(
    ("compression", "frames", "closed"),
    list(COMPRESSED_UNSUPPORTED.values()),
    ids=list(COMPRESSED_UNSUPPORTED),
)
def test_compressed_view_is_refused(
    tmp_path: Path,
    tiff_backend: str,
    compression: str | None,
    frames: int,
    closed: bool,
) -> None:
    """Until they are supported, such views raise a clear error (not wrong pixels)."""
    with pytest.raises(NotImplementedError, match="not supported with compression"):
        _view_of_3_timepoints(tmp_path, tiff_backend, compression, frames, closed)


@pytest.mark.parametrize("compression", [None, "lzw"])
def test_default_view_of_closed_stream(
    tmp_path: Path, tiff_backend: str, compression: str | None
) -> None:
    """The default (dynamic) view of a complete, closed stream shows every frame."""
    if compression == "lzw":
        pytest.importorskip("imagecodecs")
    settings = new_settings(
        tmp_path / "view.ome.tiff", tiff_backend, t=3, compression=compression
    )
    view = write_frames(settings).view()
    assert view.shape == (3, 6, 8)
    assert_frames_equal(view[:], expected_positions(settings)[0])


@pytest.mark.parametrize("mode", MODES)
def test_multiposition_view(tmp_path: Path, tiff_backend: str, mode: str) -> None:
    """A view spans the files of every position, in any multi-file mode."""
    settings = new_settings(
        tmp_path / "view.ome.tiff", tiff_backend, mode=mode, t=2, p=AB, c=2
    )
    view = write_frames(settings).view(dynamic_shape=False)
    # (the view is in acquisition order: positions are its second axis)
    assert_frames_equal(view[:], np.stack(expected_positions(settings), axis=1))


@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="bug: views index pages in storage order",
)
def test_view_with_permuted_storage_order(tmp_path: Path, tiff_backend: str) -> None:
    """A view returns each frame where it was acquired, whatever the storage order."""
    root = tmp_path / "view.ome.tiff"
    settings = new_settings(root, tiff_backend, t=2, z=3, storage_order=list("ztyx"))
    view = write_frames(settings).view(dynamic_shape=False)
    assert view.dims == ("t", "z", "y", "x")
    assert_frames_equal(view[:], expected_positions(settings)[0])


def test_unbounded_view_grows(tmp_path: Path, tiff_backend: str) -> None:
    """A view of an unbounded stream extends to the timepoints written so far."""
    settings = new_settings(tmp_path / "view.ome.tiff", tiff_backend, t=None, c=2)
    with create_stream(settings) as stream:
        view = stream.view(dynamic_shape=False)  # (kept: it must grow by itself)
        assert view.shape == (0, 2, 6, 8)

        _append(stream, range(4))  # 2 complete timepoints
        assert view.shape == stream.view(dynamic_shape=False).shape == (2, 2, 6, 8)
        assert_frames_equal(view[:], expected_positions(settings, 4)[0])

        _append(stream, range(4, 6))
        assert view.shape == stream.view(dynamic_shape=False).shape == (3, 2, 6, 8)


@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])
def test_view_indexing_errors(tmp_path: Path, tiff_backend: str, closed: bool) -> None:
    """Out-of-range and malformed indices raise IndexError."""
    settings = new_settings(tmp_path / "view.ome.tiff", tiff_backend, p=AB, t=3)
    with create_stream(settings) as stream:
        for i in range(6):
            stream.append(numbered_frame(i, (6, 8), "uint16"))
        if closed:
            stream.close()
        view = stream.view(dynamic_shape=False)
        for index in [(0, -10), (0, 10), (0, 0, 0, 0, 0, 0)]:
            with pytest.raises(IndexError):
                view[index]
        for index in [(2, 0), (-3, 0)]:
            with pytest.raises(IndexError, match="Position index"):
                view[index]
