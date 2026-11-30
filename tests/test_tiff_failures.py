"""What `append`, `skip` and `close` raise, and what is left on disk, when a TIFF
write fails or stalls.

Failures can't be caused through the public API, so these tests inject them into
tifffile and the backend's writer threads: a different TIFF writer needs its own
injection, but should pass the same assertions.
"""

from __future__ import annotations

import errno
import re
import threading
from itertools import count
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import tifffile
from ome_types import from_tiff

from ome_writers import create_stream
from ome_writers._backends import _tifffile
from ome_writers._backends._ome_xml import OmeXMLMirror
from tests._tiff import MODES, read_ome, tiff_files
from tests._utils import new_settings

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from ome_writers import AcquisitionSettings, OMEStream

FRAME = np.zeros((6, 8), dtype="uint16")


def _no_space() -> OSError:
    """Return a new "disk full" error (a shared one would outlive its test)."""
    return OSError(errno.ENOSPC, "No space left on device")


def _settings(
    tmp_path: Path, *, t: int, c: int = 1, positions: int = 1, mode: str = "redundant"
) -> AcquisitionSettings:
    """`t` timepoints of `c` channels: files are `test.ome.tiff`, or `test_p00N...`."""
    index: dict = {"t": t}
    if positions > 1:
        index["p"] = [f"Pos{i}" for i in range(positions)]
    if c > 1:
        index["c"] = c
    return new_settings(tmp_path / "test.ome.tiff", mode=mode, **index)


def _plane_counts(path: Path) -> list[int | None]:
    return [i.pixels.tiff_data_blocks[0].plane_count for i in from_tiff(path).images]


def _failing_stream(
    monkeypatch: pytest.MonkeyPatch,
    settings: AcquisitionSettings,
    *,
    file: str,
    written: int,
    appended: int,
    noticed_at_close: bool = True,
) -> OMEStream:
    """Append `appended` frames; writes to `file` fail once it has `written` frames.

    If `noticed_at_close`, the failing write waits until every frame is appended,
    so that only `close()` can raise. Otherwise the stream is returned once the
    backend knows of the failure, so that the next `append()` raises.
    """
    assert appended > written, "the failing write needs a frame"
    write, n_writes = tifffile.TiffWriter.write, count()
    all_appended, failed = threading.Event(), threading.Event()
    writer_failed = _tifffile.TiffBackend._writer_failed

    def failing_write(self: tifffile.TiffWriter, *args: Any, **kwargs: Any) -> Any:
        if self.filehandle.name.endswith(file) and next(n_writes) >= written:
            if noticed_at_close:
                all_appended.wait()
            raise _no_space()
        return write(self, *args, **kwargs)

    def recording(self: _tifffile.TiffBackend, thread: _tifffile.WriterThread) -> None:
        writer_failed(self, thread)
        failed.set()

    monkeypatch.setattr(tifffile.TiffWriter, "write", failing_write)
    monkeypatch.setattr(_tifffile.TiffBackend, "_writer_failed", recording)
    stream = create_stream(settings)
    for _ in range(appended):
        stream.append(FRAME)
    all_appended.set()
    if not noticed_at_close:
        assert failed.wait(10), "the writer thread didn't report the failed write"
    return stream


class _StalledWriter:
    """Pos1's writer, blocked before it writes its second frame."""

    def __init__(self) -> None:
        self.stalled, self._resume = threading.Event(), threading.Event()

    def block(self) -> None:
        self.stalled.set()
        self._resume.wait()

    def resume(self) -> None:
        """Let the writer go on, and wait for every writer thread to finish."""
        self._resume.set()
        for thread in threading.enumerate():
            if thread.name.startswith("TiffWriterThread"):
                thread.join()


@pytest.fixture
def stalled_pos1(monkeypatch: pytest.MonkeyPatch) -> Iterator[_StalledWriter]:
    """Make Pos1's writer stall before its second frame, until `.resume()`.

    Instead of a stall timeout, Pos1 counts as stalled exactly while it is blocked
    (so each position needs at least 2 frames).
    """
    pos1 = _StalledWriter()
    write, pos1_writes = tifffile.TiffWriter.write, count()

    def stalling_write(self: tifffile.TiffWriter, *args: Any, **kwargs: Any) -> Any:
        if self.filehandle.name.endswith("_p001.ome.tiff") and next(pos1_writes):
            pos1.block()
        return write(self, *args, **kwargs)

    def join_writers(threads: dict[str, _tifffile.WriterThread]) -> list[str]:
        assert pos1.stalled.wait(10), "Pos1 never got a second frame to stall on"
        stalled = [path for path in threads if path.endswith("_p001.ome.tiff")]
        for path, thread in threads.items():
            if path not in stalled:
                thread.join()
        return stalled

    monkeypatch.setattr(tifffile.TiffWriter, "write", stalling_write)
    monkeypatch.setattr(_tifffile, "_join_writers", join_writers)
    yield pos1
    pos1.resume()


def _failing_flush(monkeypatch: pytest.MonkeyPatch, suffix: str) -> None:
    """Make the OME-XML writes to `suffix` files fail."""
    mirror_flush = OmeXMLMirror.flush

    def failing_flush(self: OmeXMLMirror, **kwargs: Any) -> None:
        if self.path.endswith(suffix):
            raise _no_space()
        mirror_flush(self, **kwargs)

    monkeypatch.setattr(OmeXMLMirror, "flush", failing_flush)


# ---------------------------------------------------------------------------
# stalled writers
# ---------------------------------------------------------------------------


def test_close_abandons_stalled_writer(
    tmp_path: Path, stalled_pos1: _StalledWriter
) -> None:
    """A writer that stops writing frames makes close() raise, instead of hang."""
    settings = _settings(tmp_path, t=2, positions=2)
    stream = create_stream(settings)
    for _ in range(4):
        stream.append(FRAME)
    with pytest.raises(TimeoutError, match=r"test_p001\.ome\.tiff"):
        stream.close()
    stalled_pos1.resume()

    # metadata of the finished writer is still written, with the frames known to be
    # written by the stalled one, whose open file is left with its initial metadata
    pos0, pos1 = tiff_files(settings)
    assert (_plane_counts(pos0), _plane_counts(pos1)) == ([2, 1], [2, 2])
    with tifffile.TiffFile(pos1) as tf:
        assert len(tf.pages) == 2


@pytest.mark.usefixtures("stalled_pos1")
def test_stalled_writer_and_metadata_flush_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed metadata write doesn't hide a stalled writer."""
    _failing_flush(monkeypatch, "_p000.ome.tiff")
    stream = create_stream(_settings(tmp_path, t=2, positions=2))
    for _ in range(4):
        stream.append(FRAME)
    with pytest.raises(TimeoutError, match=r"_p001\.ome\.tiff") as e:
        stream.close()
    assert re.search(r"OME-XML not written to .*_p000", str(e.value))
    assert isinstance(e.value.__cause__, OSError)


# ---------------------------------------------------------------------------
# failed writes
# ---------------------------------------------------------------------------


def test_writer_error_raised_from_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After a TIFF write fails, append() and skip() raise, and close() not again."""
    settings = _settings(tmp_path, t=10)
    stream = _failing_stream(
        monkeypatch,
        settings,
        file="test.ome.tiff",
        written=2,
        appended=3,
        noticed_at_close=False,
    )
    with pytest.raises(RuntimeError, match=r"test\.ome\.tiff .*after 2 frames") as e:
        stream.append(FRAME)
    assert isinstance(e.value.__cause__, OSError)
    assert e.value.__cause__.errno == errno.ENOSPC
    with pytest.raises(RuntimeError, match="after 2 frames"):
        stream.skip()
    stream.close()

    # frames sent after the failure are discarded, not left in the queue
    # (the one check here of the backend's own state)
    (manager,) = stream._backend._position_managers.values()
    assert not manager.thread.is_alive() and manager.queue.empty()


def test_writer_error_raised_once_from_with_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer error raised by append() is not raised again on leaving `with`."""
    settings = _settings(tmp_path, t=10)
    stream = _failing_stream(
        monkeypatch,
        settings,
        file="test.ome.tiff",
        written=2,
        appended=3,
        noticed_at_close=False,
    )
    with pytest.raises(RuntimeError, match="after 2 frames") as e, stream:
        stream.append(FRAME)
    assert e.value.__context__ is None


def test_writer_error_raised_from_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write that fails after the last append() makes close() raise."""
    settings = _settings(tmp_path, t=10)
    stream = _failing_stream(
        monkeypatch, settings, file="test.ome.tiff", written=2, appended=4
    )
    with pytest.raises(RuntimeError, match="after 2 frames"):
        stream.close()

    # the frames written before the failure are recorded in the metadata
    pixels = from_tiff(settings.output_path).images[0].pixels
    assert (pixels.size_t, pixels.tiff_data_blocks[0].plane_count) == (2, 2)


@pytest.mark.parametrize("mode", MODES)
def test_writer_error_multiposition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """A failed position records its complete timepoints, the others all frames."""
    settings = _settings(tmp_path, t=3, c=2, positions=2, mode=mode)
    stream = _failing_stream(
        monkeypatch, settings, file="_p001.ome.tiff", written=3, appended=12
    )
    with pytest.raises(RuntimeError, match=r"_p001\.ome\.tiff") as e:
        stream.close()
    assert "_p000" not in str(e.value)

    # Pos1 stopped mid-timepoint (3 frames, C=2): only its whole timepoint is kept
    # (Bio-Formats misreads every plane of a single file that ends mid-timepoint)
    px = [img.pixels for img in read_ome(settings).images]
    assert [(p.size_t, p.tiff_data_blocks[0].plane_count) for p in px] == [
        (3, 6),
        (1, 2),
    ]


def test_writer_error_from_tifffile_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write that fails while tifffile closes the file makes close() raise."""
    # (in contiguous mode, tifffile writes all IFDs but the first on close)
    fh_write, writer_close = tifffile.FileHandle.write, tifffile.TiffWriter.close
    closing = threading.Event()

    def failing_write(self: tifffile.FileHandle, *args: Any, **kwargs: Any) -> Any:
        if closing.is_set():  # the disk filled up after the last frame's data
            raise _no_space()
        return fh_write(self, *args, **kwargs)

    def close(self: tifffile.TiffWriter) -> None:
        closing.set()
        writer_close(self)

    monkeypatch.setattr(tifffile.FileHandle, "write", failing_write)
    monkeypatch.setattr(tifffile.TiffWriter, "close", close)
    stream = create_stream(_settings(tmp_path, t=10))
    for _ in range(10):
        stream.append(FRAME)
    with pytest.raises(RuntimeError, match="after 10 frames: OSError"):
        stream.close()


def test_writer_error_closing_empty_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that got no frames but failed to close its file: close() raises."""
    writer_close = tifffile.TiffWriter.close

    def failing_close(self: tifffile.TiffWriter) -> None:
        writer_close(self)
        if self.filehandle.name.endswith("_p001.ome.tiff"):
            raise _no_space()

    monkeypatch.setattr(tifffile.TiffWriter, "close", failing_close)
    stream = create_stream(_settings(tmp_path, t=1, positions=2))
    stream.append(FRAME)  # (Pos1 gets no frame)
    with pytest.raises(RuntimeError, match=r"_p001\.ome\.tiff failed after 0 frames"):
        stream.close()


@pytest.mark.parametrize("all_files", [False, True])
def test_writer_error_metadata_flush_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, all_files: bool
) -> None:
    """If metadata can't be written (e.g. disk full), the writer error is raised."""
    _failing_flush(monkeypatch, ".ome.tiff" if all_files else "_p000.ome.tiff")
    settings = _settings(tmp_path, t=2, positions=2)
    stream = _failing_stream(
        monkeypatch, settings, file="_p000.ome.tiff", written=1, appended=4
    )
    with (
        pytest.warns(UserWarning, match=r"OME-XML not written to .*_p000"),
        pytest.raises(RuntimeError, match=r"_p000\.ome\.tiff failed") as e,
    ):
        stream.close()

    if all_files:  # the other file's failed metadata write is in the error message
        assert "OME-XML not written to" in str(e.value)
        assert "_p001.ome.tiff" in str(e.value)
    else:  # ... or else its metadata is written
        assert _plane_counts(tiff_files(settings)[1]) == [1, 2]
