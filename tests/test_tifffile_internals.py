"""Tests of the tifffile backend's own parts (not of what it writes).

These don't hold for another OME-TIFF writer: a rewrite replaces them.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import tifffile

from ome_writers import create_stream
from ome_writers._backends import _tifffile
from ome_writers._backends._ome_xml import prepare_metadata, tiff_xmls
from ome_writers._backends._tiff_array import FinalizedTiffArray, LiveTiffArray
from tests._tiff import MODES
from tests._utils import new_settings, write_frames


@pytest.mark.parametrize("positions", [["Pos0"], ["Pos0", "Pos1", "Pos2"]])
@pytest.mark.parametrize("mode", MODES)
def test_tiff_xmls(tmp_path: Path, mode: str, positions: list[str]) -> None:
    """Serializing once and swapping the root UUID matches serializing each model."""
    settings = new_settings(tmp_path / "test.ome.tiff", mode=mode, p=positions, t=2)
    mirrors = prepare_metadata(settings)
    assert tiff_xmls(mirrors) == {
        path: mirror.model.to_xml()
        for path, mirror in mirrors.items()
        if mirror.is_tiff
    }


@pytest.mark.parametrize(
    ("frame_metadata", "rewritten"),
    [(None, []), ({"exposure_time": 10.0}, ["test_p000", "test_p001"])],
)
def test_finalize_rewrites_only_changed_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    frame_metadata: dict | None,
    rewritten: list[str],
) -> None:
    """Closing a complete acquisition doesn't rewrite OME-XML that is still right."""
    calls: list[str] = []
    tiffcomment = tifffile.tiffcomment

    def counting_tiffcomment(path: str, *args: Any, **kwargs: Any) -> Any:
        calls.append(Path(path).name.split(".")[0])
        return tiffcomment(path, *args, **kwargs)

    monkeypatch.setattr(tifffile, "tiffcomment", counting_tiffcomment)
    settings = new_settings(
        tmp_path / "test.ome.tiff", mode="redundant", t=2, p=["Pos0", "Pos1"]
    )
    write_frames(settings, frame_metadata=lambda i: frame_metadata)

    assert sorted(calls) == rewritten


class _FakeWriter:
    """A writer thread on a fake clock, writing a frame at each of `frame_times`."""

    def __init__(
        self, clock: SimpleNamespace, frame_times: list[float], end: float | None
    ) -> None:
        self._clock = clock
        self._frame_times = frame_times
        self._end = end  # None: never finishes

    @property
    def frames_written(self) -> int:
        return sum(t <= self._clock.now for t in self._frame_times)

    def is_alive(self) -> bool:
        return self._end is None or self._clock.now < self._end

    def join(self, timeout: float) -> None:
        stop = self._clock.now + timeout
        self._clock.now = stop if self._end is None else min(stop, self._end)


@pytest.mark.parametrize(
    ("writers", "stalled", "returns_at"),
    [
        # still writing frames: waited on far beyond the stall timeout
        ({"a": ([0.5, 1, 1.5, 2, 2.5, 3], 3.2)}, [], 3.2),
        # wrote nothing for 1 s: given up on (noticed when the next wait ends)
        ({"a": ([0.5], None)}, ["a"], 2),
        # waited on while another writer is still writing, then given up on together
        ({"a": ([], None), "b": ([0.5, 1, 1.5, 2], 2.2)}, ["a"], 3),
        ({"a": ([], None), "b": ([], None)}, ["a", "b"], 1),
        # finished writers are not returned
        ({"a": ([0.5], 0.7), "b": ([0.2, 0.4], 0.6)}, [], 0.7),
    ],
    ids=["slow", "stalled", "other-writing", "all-stalled", "finished"],
)
def test_join_writers(
    monkeypatch: pytest.MonkeyPatch,
    writers: dict[str, tuple[list[float], float | None]],
    stalled: list[str],
    returns_at: float,
) -> None:
    """`_join_writers` gives up once no writer wrote a frame for the stall timeout."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(_tifffile, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(_tifffile, "WRITER_STALL_TIMEOUT", 1.0)
    threads = {k: _FakeWriter(clock, *args) for k, args in writers.items()}

    assert _tifffile._join_writers(threads) == stalled  # type: ignore[arg-type]
    assert clock.now == pytest.approx(returns_at)


def test_compute_index_strides() -> None:
    """Test stride computation for row-major ordering."""
    assert LiveTiffArray._compute_index_strides((10, 5, 2)) == (10, 2, 1)
    assert LiveTiffArray._compute_index_strides((3, 4)) == (4, 1)
    assert LiveTiffArray._compute_index_strides((100,)) == (1,)
    assert LiveTiffArray._compute_index_strides(()) == ()


@pytest.mark.parametrize(
    ("frames", "closed", "array_type"),
    [
        (0, False, LiveTiffArray),  # being written: read at computed offsets
        (2, True, LiveTiffArray),  # closed before every frame was written
        (3, True, FinalizedTiffArray),  # complete: read through tifffile
    ],
)
def test_view_array_type(
    tmp_path: Path, frames: int, closed: bool, array_type: type
) -> None:
    """Views read complete, closed files with tifffile, and others by offset."""
    settings = new_settings(tmp_path / "test.ome.tiff", "tifffile", t=3)
    with create_stream(settings) as stream:
        for _ in range(frames):
            stream.append(np.ones((6, 8), dtype="uint16"))
        if not closed:
            assert type(stream.view()._arrays[0]) is array_type
    if closed:
        assert type(stream.view()._arrays[0]) is array_type
