"""Helpers for reading back and checking the OME-TIFF files of a closed stream."""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import ome_types
import tifffile

from tests._utils import assert_frames_equal

if TYPE_CHECKING:
    from types import ModuleType

    from ome_writers import AcquisitionSettings

MODES = ["redundant", "master-tiff", "companion-file"]  # multi_file_metadata


def tiff_files(settings: AcquisitionSettings) -> list[Path]:
    """Return the TIFF file of each position, in position order."""
    root = Path(settings.output_path)
    return sorted(root.glob("*.ome.tif*")) if root.is_dir() else [root]


def read_ome(settings: AcquisitionSettings) -> ome_types.OME:
    """Return the full OME metadata, from wherever the multi-file mode keeps it."""
    first = tiff_files(settings)[0]
    if companion := list(first.parent.glob("*.companion.ome")):
        return ome_types.from_xml(companion[0].read_text(encoding="utf-8"))
    return ome_types.from_tiff(first)


def assert_files_agree(settings: AcquisitionSettings) -> None:
    """Check that every TIFF file has the full metadata, or points to its file."""
    full = read_ome(settings)
    uuid_of_file = {
        td.uuid.file_name: td.uuid.value
        for image in full.images
        for td in image.pixels.tiff_data_blocks
        if td.uuid
    }
    for path in tiff_files(settings):
        doc, name = ome_types.from_tiff(path), path.name
        if doc.binary_only is not None:  # a stub
            assert doc.binary_only.uuid == full.uuid, f"metadata file of {name}"
            continue
        # the same metadata in each file, under the UUID that TiffData gives the file
        if name in uuid_of_file:  # (one of several files)
            assert doc.uuid == uuid_of_file[name], f"UUID of {name}"
        same = doc.model_dump(exclude={"uuid"}) == full.model_dump(exclude={"uuid"})
        assert same, f"metadata of {name} differs from {tiff_files(settings)[0].name}"


def tczyx(array: np.ndarray, axes: str) -> np.ndarray:
    """Return `array` (with `axes` like "tzyx") as a 5D TCZYX array."""
    axes = axes.lower()
    array = array.reshape([1] * (5 - array.ndim) + list(array.shape))
    axes = "".join(a for a in "tcz" if a not in axes) + axes
    return array.transpose([axes.index(a) for a in "tczyx"])


def index_axes(settings: AcquisitionSettings) -> str:
    """Return the non-position index dimension names, in acquisition order."""
    return "".join(d.name for d in settings.dimensions[:-2] if d.type != "position")


def assert_valid_ome_tiff(
    settings: AcquisitionSettings, expected: list[np.ndarray]
) -> None:
    """Check each position's file and OME-XML against its `expected` array.

    `expected` is in acquisition order (see `tests._utils.expected_positions`).
    This is what every OME-TIFF backend must write: one IFD per plane, in
    acquisition order, described by one TiffData block per image. Pixels are read
    page by page, and through tifffile's OME series where the file holds the full
    metadata (tifffile doesn't follow BinaryOnly stubs).
    """
    files, images = tiff_files(settings), read_ome(settings).images
    assert len(files) == len(images) == len(expected)
    assert_files_agree(settings)
    axes = index_axes(settings)
    compression = (settings.compression or "none").upper()
    for p, (path, image, array) in enumerate(zip(files, images, expected, strict=True)):
        *shape, ny, nx = array.shape
        px, name = image.pixels, path.name

        # the OME-XML declares what was written, in acquisition order
        order = px.dimension_order.value
        assert order.startswith("XY" + axes[::-1].upper()), f"DimensionOrder of {name}"
        declared = {"t": px.size_t, "c": px.size_c, "z": px.size_z}
        what = f"Size{axes.upper()} declared for {name}"
        assert [declared.pop(a) for a in axes] == shape, what
        assert set(declared.values()) <= {1}, f"other sizes declared for {name}"
        assert (px.size_y, px.size_x, px.type.numpy_dtype) == (ny, nx, array.dtype)
        (tiff_data,) = px.tiff_data_blocks
        assert tiff_data.plane_count == math.prod(shape), f"PlaneCount of {name}"
        if path != Path(settings.output_path):  # (one file per position)
            assert tiff_data.uuid.file_name == name

        with tifffile.TiffFile(path) as tf:
            assert tf.is_ome, name
            # ... and the file has one IFD per plane, in that order
            assert len(tf.pages) == math.prod(shape), f"pages in {name}"
            assert {page.compression.name for page in tf.pages} <= {compression}, name
            assert {page.photometric.name for page in tf.pages} <= {"MINISBLACK"}, name
            pages = np.array([page.asarray() for page in tf.pages])
            assert_frames_equal(pages.reshape(array.shape), array, f"pages of {name}")
            if ome_types.from_xml(tf.ome_metadata).binary_only is None:
                series = tf.series[p]
                assert_frames_equal(
                    tczyx(series.asarray(), series.axes),
                    tczyx(array, axes + "yx"),
                    f"tifffile series {p} of {name}, as TCZYX",
                )


def assert_bioformats_reads(
    bf: ModuleType, settings: AcquisitionSettings, expected: list[np.ndarray]
) -> None:
    """Check that Bio-Formats reads every position from every file of the dataset."""
    axes = index_axes(settings) + "yx"
    for path in sorted(tiff_files(settings)[0].parent.glob("*.ome*")):
        reader, series = bf.read_series_with_bioformats(str(path))
        assert reader == "OMETiffReader", path.name
        assert len(series) == len(expected), path.name
        for p, (got, array) in enumerate(zip(series, expected, strict=True)):
            where = f"Bio-Formats series {p}, read from {path.name}, as TCZYX"
            assert_frames_equal(got, tczyx(array, axes), where)
