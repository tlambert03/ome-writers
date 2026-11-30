"""What ends up in OME-TIFF files, as tifffile and Bio-Formats read it back.

Public API only: any OME-TIFF backend must pass these unchanged.

Each scenario writes numbered frames (`write_frames`). Every position is then
compared, frame by frame, with `expected_positions`, and its OME-XML with that
array's shape. `test_expected_positions.py` shows what is expected when a stream
skips frames or stops early. To add a case, add a line to a table below.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pytest
import tifffile

from ome_writers import Plate, Position
from tests._tiff import (
    MODES,
    assert_bioformats_reads,
    assert_valid_ome_tiff,
    tiff_files,
)
from tests._utils import (
    AB,
    assert_frames_equal,
    expected_positions,
    new_settings,
    write_frames,
)

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path
    from types import ModuleType

    from ome_writers import AcquisitionSettings

WELLS = [
    Position(name="fov0", plate_row="A", plate_column="1"),
    Position(name="fov0", plate_row="B", plate_column="2"),
    Position(name="fov1", plate_row="B", plate_column="2"),
]
PLATE = Plate(name="plate", row_names=["A", "B"], column_names=["1", "2"])
SIZES = {"t": 2, "c": 3, "z": 4}


class Scenario(NamedTuple):
    name: str
    settings: dict[str, Any]  # keywords of `new_settings`
    frames: int | None = None  # frames written before closing (None: all of them)
    skip: Collection[int] = ()  # numbers of the frames that are skipped


# In the settings, single-letter keys are the index dimensions, in acquisition
# order (`t=None` is unbounded). Frames are 6 x 8 pixels, and uint16 by default.
TCZ_ORDERS = ["tcz", "tzc", "ctz", "czt", "ztc", "zct"]
ONE_FILE = [
    Scenario("2d", {}),
    Scenario("c", {"c": 2}),
    *(Scenario(order, {k: SIZES[k] for k in order}) for order in TCZ_ORDERS),
    Scenario("uint8", {"t": 2, "c": 2, "dtype": "uint8"}),
    Scenario("lzw", {"t": 2, "c": 3, "compression": "lzw"}),
    Scenario("compression-none", {"t": 2, "compression": "none"}),
    Scenario("storage-order", {"t": 2, "z": 3, "storage_order": list("ztyx")}),
    Scenario("unbounded", {"t": None, "c": 2, "z": 3}, frames=12),
    Scenario("unbounded-only-dim", {"t": None}, frames=5),
    Scenario("skip", {"t": 3, "c": 2}, skip={0, 3}),
    # stopped early, in the middle of a timepoint: it is padded with zero frames
    Scenario("stop-early", {"t": 3, "c": 2, "z": 2}, frames=5),
    Scenario("stop-early-z", {"t": None, "z": 3}, frames=4),
    Scenario("stop-early-unbounded", {"t": None, "c": 2}, frames=3),
    Scenario("stop-early-unbounded-cz", {"t": None, "c": 2, "z": 3}, frames=8),
    Scenario("stop-early-lzw", {"t": 3, "c": 2, "compression": "lzw"}, frames=3),
    Scenario(
        "stop-early-storage-order",
        {"t": 2, "z": 3, "storage_order": list("ztyx")},
        frames=2,
    ),
]
# One file per position: each scenario runs in every `multi_file_metadata` mode.
# Every position must get a frame here: `test_tiff_ome_xml.py` has
# `test_position_without_frames`.
MULTI_FILE = [
    Scenario("positions-outer", {"p": AB, "z": 3}),
    Scenario("positions-inner", {"t": 3, "p": AB, "c": 2}),
    Scenario("plate", {"t": 2, "p": WELLS, "c": 2, "plate": PLATE}),
    Scenario("one-position", {"t": 2, "format": {"prefer_single_file": "never"}}),
    Scenario("lzw", {"p": AB, "t": 2, "compression": "lzw"}),
    Scenario("skip", {"t": 2, "p": AB, "c": 2}, skip={1, 6}),  # one per position
    Scenario("unbounded", {"t": None, "p": AB, "c": 2}, frames=12),
    Scenario("stop-early", {"t": 3, "p": AB, "c": 2}, frames=7),
    Scenario("stop-early-unbounded", {"t": None, "p": AB, "c": 2}, frames=7),
]
SCENARIOS = [pytest.param(s, id=s.name) for s in ONE_FILE] + [
    pytest.param(s._replace(settings={**s.settings, "mode": m}), id=f"{s.name}-{m}")
    for s in MULTI_FILE
    for m in MODES
]

Written = tuple["AcquisitionSettings", list[np.ndarray]]


@pytest.fixture(params=SCENARIOS)
def written(
    request: pytest.FixtureRequest, tmp_path: Path, tiff_backend: str
) -> Written:
    """Write a scenario; return its settings and what each position should hold."""
    s: Scenario = request.param
    if s.settings.get("compression") == "lzw":
        pytest.importorskip("imagecodecs")
    settings = new_settings(tmp_path / "out.ome.tiff", tiff_backend, **s.settings)
    expected = expected_positions(settings, s.frames, s.skip)
    assert all(e.size for e in expected), (
        "every position needs a frame (see MULTI_FILE)"
    )
    write_frames(settings, s.frames, skip=s.skip)
    return settings, expected


def test_files_and_ome_xml(written: Written) -> None:
    """Pages and tifffile series hold the frames, and the OME-XML describes them."""
    assert_valid_ome_tiff(*written)


def test_bioformats_reads(bf: ModuleType, written: Written) -> None:
    """Bio-Formats reads every position, from any file of the dataset."""
    assert_bioformats_reads(bf, *written)


# (not strict: a tifffile release that fixes this shouldn't fail our tests)
@pytest.mark.xfail(
    raises=AssertionError,
    reason="upstream: tifffile reads contiguous data of a series in another file "
    "from the file that is open",
)
def test_tifffile_reads_other_positions(tmp_path: Path, tiff_backend: str) -> None:
    """tifffile reads every position from any file that has the full metadata."""
    settings = new_settings(
        tmp_path / "out.ome.tiff", tiff_backend, mode="redundant", p=AB, t=2
    )
    write_frames(settings)
    with tifffile.TiffFile(tiff_files(settings)[0]) as tf:
        other = tf.series[1].asarray()
    assert_frames_equal(other, expected_positions(settings)[1])


@pytest.mark.xfail(
    raises=AssertionError,
    strict=True,
    reason="bug: the pixel size never reaches the TIFF writer",
)
def test_resolution_tags(tmp_path: Path, tiff_backend: str) -> None:
    """The TIFF resolution tags give the pixel size (here 4 pixels per micrometer)."""
    settings = new_settings(tmp_path / "out.ome.tiff", tiff_backend, pixel_size=0.25)
    write_frames(settings)
    with tifffile.TiffFile(settings.output_path) as tf:
        page = tf.pages.first
        assert page.resolutionunit == tifffile.RESUNIT.MICROMETER
        assert page.resolution == (4.0, 4.0)
