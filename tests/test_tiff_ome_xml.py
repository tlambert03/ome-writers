"""The OME-XML that describes an acquisition, and which file holds it.

Public API only: any OME-TIFF backend must pass these unchanged. (Sizes, dimension
order and plane counts are checked for every scenario in `test_tiff_pixels.py`.)
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import ome_types
import pytest
from ome_types import from_tiff

from ome_writers import Channel, Plate, Position, create_stream
from tests._tiff import MODES, read_ome, tiff_files
from tests._utils import AB, new_settings, write_frames

if TYPE_CHECKING:
    from pathlib import Path

Z = {"count": 3, "scale": 2.0, "unit": "micrometer"}


@pytest.mark.parametrize("mode", [None, *MODES], ids=["single-file", *MODES])
def test_physical_sizes_names_and_date(
    tmp_path: Path, tiff_backend: str, mode: str | None
) -> None:
    """Scales become physical sizes, and images are named by position."""
    root = tmp_path / "test.ome.tiff"
    if mode is None:  # one position, in a single file
        settings = new_settings(root, tiff_backend, c=2, z=Z, pixel_size=0.5)
    else:
        settings = new_settings(
            root, tiff_backend, mode=mode, p=AB, c=2, z=Z, pixel_size=0.5
        )
    write_frames(settings)

    images = read_ome(settings).images
    # (a position that wasn't given a name is named by its index)
    assert [image.name for image in images] == (AB if mode else ["0"])
    assert [image.id for image in images] == [f"Image:{i}" for i in range(len(images))]
    for image in images:
        assert image.acquisition_date is not None
        px = image.pixels
        sizes = (px.physical_size_x, px.physical_size_y, px.physical_size_z)
        assert sizes == (0.5, 0.5, 2.0)
        units = (px.physical_size_x_unit, px.physical_size_y_unit)
        assert {u.value for u in (*units, px.physical_size_z_unit)} == {"µm"}


def test_channel_metadata(tmp_path: Path, tiff_backend: str) -> None:
    """Test that channel names are correctly written and read in TIFF files."""
    channels = ["DAPI", Channel(name="FITC", color="green")]
    settings = new_settings(tmp_path / "channels.ome.tiff", tiff_backend, c=channels)
    write_frames(settings)

    pixels = from_tiff(settings.output_path).images[0].pixels
    assert [ch.name for ch in pixels.channels] == ["DAPI", "FITC"]
    # white is the default OMX-XML color, and all channels have a default color object.
    assert [ch.color.as_named() for ch in pixels.channels] == ["white", "green"]


@pytest.mark.parametrize("mode", MODES)
def test_stage_label_from_position_coords(
    tmp_path: Path, tiff_backend: str, mode: str
) -> None:
    """Each per-position `Image` carries a `StageLabel` built from `Position`.

    This is the OME-TIFF counterpart to the zarr per-position coordinate
    transform wired in pymmcore-plus/ome-writers#132. `StageLabel` is an
    `ome.Image` child and is the only place in the OME-XML schema for a
    single per-image stage XYZ.
    """
    positions = [
        Position(name="A", x_coord=100.0, y_coord=200.0, z_coord=5.0),
        Position(name="B", x_coord=500.0, y_coord=800.0, z_coord=10.0),
        Position(name="C"),  # no coords: no StageLabel
    ]
    root = tmp_path / "test.ome.tiff"
    settings = new_settings(
        root, tiff_backend, mode=mode, p=positions, z=Z, pixel_size=0.5
    )
    write_frames(settings)

    a, b, c = (image.stage_label for image in read_ome(settings).images)
    assert (a.name, a.x, a.y, a.z) == ("A", 100.0, 200.0, 5.0)
    assert {a.x_unit.value, a.y_unit.value, a.z_unit.value} == {"µm"}
    assert (b.name, b.x, b.y, b.z) == ("B", 500.0, 800.0, 10.0)
    assert c is None


@pytest.mark.parametrize("mode", MODES)
def test_plate(tmp_path: Path, tiff_backend: str, mode: str) -> None:
    """Wells, and the fields of each, link to the images of their positions."""
    wells = [
        Position(name="fov1", plate_row="A", plate_column="1"),
        Position(name="fov2", plate_row="A", plate_column="1"),
        Position(name="fov1", plate_row="B", plate_column="2"),
    ]
    plate = Plate(name="Test Plate", row_names=["A", "B"], column_names=["1", "2"])
    settings = new_settings(
        tmp_path / "plate.ome.tiff", tiff_backend, mode=mode, p=wells, plate=plate
    )
    write_frames(settings)

    ome = read_ome(settings)
    assert len(ome.images) == 3
    (plate_obj,) = ome.plates
    assert (plate_obj.id, plate_obj.name) == ("Plate:0", "Test Plate")
    assert (plate_obj.rows, plate_obj.columns) == (2, 2)
    assert plate_obj.row_naming_convention == ome_types.model.NamingConvention.LETTER
    assert plate_obj.column_naming_convention == ome_types.model.NamingConvention.NUMBER
    # each well's fields, as (WellSample index, image): the indices count across wells
    fields = {
        (well.row, well.column): [
            (sample.index, sample.image_ref.id) for sample in well.well_samples
        ]
        for well in plate_obj.wells
    }
    assert fields == {
        (0, 0): [(0, "Image:0"), (1, "Image:1")],
        (1, 1): [(2, "Image:2")],
    }


@pytest.mark.parametrize("mode", MODES)
def test_file_structure_by_mode(tmp_path: Path, tiff_backend: str, mode: str) -> None:
    """Each mode puts the full metadata, and BinaryOnly stubs, in the right files."""
    settings = new_settings(tmp_path / "test.ome.tiff", tiff_backend, mode=mode, p=AB)
    write_frames(settings)

    tiffs = tiff_files(settings)
    assert [f.name for f in tiffs] == ["test_p000.ome.tiff", "test_p001.ome.tiff"]
    others = sorted(f.name for f in tiffs[0].parent.iterdir() if f not in tiffs)
    assert others == (["test.companion.ome"] if mode == "companion-file" else [])

    docs = [from_tiff(f) for f in tiffs]
    n_full = {"redundant": 2, "master-tiff": 1, "companion-file": 0}[mode]
    full, stubs = docs[:n_full], docs[n_full:]
    master = read_ome(settings)
    master_name = others[0] if others else tiffs[0].name

    # full metadata: every image, with TiffData that names the file of its planes
    for doc in (master, *full):
        assert doc.binary_only is None
        file_names = [
            [td.uuid.file_name for td in image.pixels.tiff_data_blocks]
            for image in doc.images
        ]
        assert file_names == [[f.name] for f in tiffs]
    # ... each under its own UUID, which the TiffData of that file's image repeats
    assert len({doc.uuid for doc in full}) == len(full)
    for i, doc in enumerate(full):
        assert doc.images[i].pixels.tiff_data_blocks[0].uuid.value == doc.uuid
    # the other files only point to the file that holds the metadata
    for doc in stubs:
        assert not doc.images
        assert doc.binary_only.uuid == master.uuid
        assert doc.binary_only.metadata_file == master_name


def test_single_file_multi_position_not_supported(tmp_path: Path) -> None:
    """Test that single-file mode with multiple positions raises NotImplementedError."""
    settings = new_settings(
        tmp_path / "test.ome.tiff", p=AB, format={"prefer_single_file": "always"}
    )
    with pytest.raises(
        NotImplementedError, match="Single-file structure with multiple"
    ):
        create_stream(settings)


@pytest.mark.parametrize("mode", MODES)
def test_position_without_frames(tmp_path: Path, tiff_backend: str, mode: str) -> None:
    """A position that never got a frame is recorded with no planes."""
    settings = new_settings(
        tmp_path / "test.ome.tiff", tiff_backend, mode=mode, t=None, p=AB, c=2
    )
    write_frames(settings, 1)  # stopped before Pos1 got any frame

    pixels = [image.pixels for image in read_ome(settings).images]
    assert [px.size_t for px in pixels] == [1, 1]
    assert [px.tiff_data_blocks[0].plane_count for px in pixels] == [2, 0]


def test_stream_without_frames(tmp_path: Path, tiff_backend: str) -> None:
    """Make sure we can create and finalize a stream without appending any frames."""
    settings = new_settings(tmp_path / "empty_stream", tiff_backend, t=5, c=2)
    with create_stream(settings):
        pass
    # TODO: establish "expected" behavior for empty streams...
    # should there be no effect on disk? (cleanup all prepared files?)
