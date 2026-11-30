"""Metadata set through the stream: `update_metadata`, frames, and global.

Public API only: any OME-TIFF backend must pass these unchanged.
"""

from __future__ import annotations

import json
import threading
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from ome_types import from_tiff

from ome_writers import Plate, Position, create_stream
from tests._tiff import MODES, assert_files_agree, read_ome, tiff_files
from tests._utils import AB, new_settings, write_frames

if TYPE_CHECKING:
    from pathlib import Path

    import ome_types

    from ome_writers import AcquisitionSettings, OMEStream

WELLS = [
    Position(name="A1", plate_row="A", plate_column="1"),
    Position(name="A2", plate_row="A", plate_column="2"),
]
PLATE = Plate(name="Test Plate", row_names=["A"], column_names=["1", "2"])
ZEROS = np.zeros((6, 8), dtype="uint16")

# ---------------------------------------------------------------------------
# update_metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "index",
    [{"c": 1}, {"p": AB, "c": 1}, {"p": WELLS, "plate": PLATE, "c": 1}],
    ids=["single-file", "positions", "plate"],
)
def test_update_metadata(tmp_path: Path, tiff_backend: str, index: dict) -> None:
    """Models from `get_metadata()` are written to every file after close."""
    settings = new_settings(tmp_path / "test.ome.tiff", tiff_backend, **index)
    stream = write_frames(settings)
    files = tiff_files(settings)
    for p, path in enumerate(files):  # by default, images are named by position
        assert from_tiff(path).images[p].name == settings.positions[p].name

    metadata = stream.get_metadata()
    names = [f"Updated {p}" for p in range(len(files))]
    for ome in metadata.values():  # (each position's model has every image)
        for image, name in zip(ome.images, names, strict=True):
            image.name = name
            image.pixels.channels[0].name = f"Channel of {name}"
    stream.update_metadata(metadata)

    assert_files_agree(settings)  # (each file is rewritten, and keeps its own UUID)
    for path in files:
        images = from_tiff(path).images
        assert [image.name for image in images] == names
        channels = [image.pixels.channels[0].name for image in images]
        assert channels == [f"Channel of {name}" for name in names]


def test_update_metadata_error_conditions(tmp_path: Path, tiff_backend: str) -> None:
    """Test error conditions in update_metadata method."""
    settings = new_settings(tmp_path / "error.ome.tiff", tiff_backend)
    stream = write_frames(settings)

    # Invalid metadata type (not a dict) should raise TypeError
    with pytest.raises(TypeError, match=r"Expected dict\[int, ome_types.model.OME\]"):
        stream.update_metadata("not a dict")

    # Invalid value type should raise TypeError
    with pytest.raises(TypeError, match=r"Expected ome_types.model.OME for position"):
        stream.update_metadata({0: "not an ome object"})

    # Valid update should work
    metadata = stream.get_metadata()
    metadata[0].images[0].name = "Fixed"
    stream.update_metadata(metadata)
    assert from_tiff(settings.output_path).images[0].name == "Fixed"


# ---------------------------------------------------------------------------
# frame_metadata
# ---------------------------------------------------------------------------


def test_frame_metadata_single_position(tmp_path: Path, tiff_backend: str) -> None:
    """Test frame_metadata appears in OME-XML for single position."""
    settings = new_settings(tmp_path / "single.ome.tiff", tiff_backend, t=3)
    write_frames(
        settings,
        frame_metadata=lambda t: {
            "delta_t": t * 1.5,
            "exposure_time": 0.01,
            "position_x": 100.0,
            "position_y": 200.0,
            "position_z": 50.0,
            "temperature": 37.0 + t * 0.1,
        },
    )

    ome_obj = from_tiff(settings.output_path)
    planes = ome_obj.images[0].pixels.planes
    assert len(planes) == 3

    # Verify recognized keys mapped to Plane attributes
    assert planes[0].delta_t == 0.0
    assert planes[0].delta_t_unit.value == "s"
    assert planes[0].exposure_time == 0.01
    assert planes[0].exposure_time_unit.value == "s"
    assert planes[0].position_x == 100.0
    assert planes[0].position_y == 200.0
    assert planes[0].position_z == 50.0
    assert planes[1].delta_t == 1.5
    assert planes[2].delta_t == 3.0

    # Check StructuredAnnotations exist with MapAnnotations
    assert ome_obj.structured_annotations is not None
    map_annots = ome_obj.structured_annotations.map_annotations
    assert len(map_annots) == 3

    # Verify first frame's MapAnnotation contains all metadata
    extras = {m.k: m.value for m in map_annots[0].value.ms}
    assert extras["temperature"] == "37.0"

    # Verify AnnotationRefs link Planes to MapAnnotations
    assert len(planes[0].annotation_refs) == 1
    assert planes[0].annotation_refs[0].id == map_annots[0].id


def test_frame_metadata_plane_keys_only(tmp_path: Path, tiff_backend: str) -> None:
    """Don't write empty map annotations if frame_metadata only contains plane keys."""
    settings = new_settings(tmp_path / "plane_only.ome.tiff", tiff_backend, t=2)
    write_frames(
        settings, frame_metadata=lambda t: {"delta_t": t * 1.0, "exposure_time": 0.05}
    )

    ome_obj = from_tiff(settings.output_path)
    planes = ome_obj.images[0].pixels.planes
    assert len(planes) == 2
    assert planes[0].delta_t == 0.0
    assert planes[1].delta_t == 1.0
    assert planes[0].exposure_time == 0.05

    # No extra keys beyond plane keys, so no annotations should exist
    sa = ome_obj.structured_annotations
    assert sa is None or len(sa.map_annotations) == 0
    for plane in planes:
        assert len(plane.annotation_refs) == 0


def test_frame_metadata_plane_indices(tmp_path: Path, tiff_backend: str) -> None:
    """Each Plane is indexed by where its frame was acquired."""
    settings = new_settings(tmp_path / "test.ome.tiff", tiff_backend, t=2, z=2, c=2)
    write_frames(settings, frame_metadata=lambda i: {"delta_t": float(i)})

    planes = from_tiff(settings.output_path).images[0].pixels.planes
    assert [(p.the_t, p.the_z, p.the_c) for p in planes] == list(np.ndindex(2, 2, 2))
    assert [p.delta_t for p in planes] == list(range(8))


def test_frame_metadata_early_stop_with_permuted_storage_order(tmp_path: Path) -> None:
    """Planes follow the acquisition order, whatever the storage order."""
    settings = new_settings(
        tmp_path / "test.ome.tiff", t=2, z=3, storage_order=["z", "t", "y", "x"]
    )
    # stop after (t0, z0), (t0, z1)
    write_frames(settings, 2, frame_metadata=lambda i: {"delta_t": float(i)})

    pixels = from_tiff(settings.output_path).images[0].pixels
    assert (pixels.size_t, pixels.size_z) == (1, 3)
    assert pixels.tiff_data_blocks[0].plane_count == 3  # (t0, z2) zero-padded
    assert [(p.the_t, p.the_z) for p in pixels.planes] == [(0, 0), (0, 1)]


@pytest.mark.parametrize("mode", MODES)
def test_frame_metadata_multiposition(
    tmp_path: Path, tiff_backend: str, mode: str
) -> None:
    """The full OME metadata gets the frame_metadata of every position."""
    settings = new_settings(
        tmp_path / "multipos.ome.tiff", tiff_backend, mode=mode, p=AB, t=2
    )
    write_frames(
        settings,
        frame_metadata=lambda i: {
            "delta_t": i % 2 * 1.0,
            "position_name": AB[i // 2],
            "frame": i % 2,
        },
    )

    ome = read_ome(settings)
    assert ome.structured_annotations is not None
    annotations = {a.id: a for a in ome.structured_annotations.map_annotations}
    assert len(annotations) == 4
    for image, p_name in zip(ome.images, AB, strict=True):
        planes = image.pixels.planes
        assert [plane.delta_t for plane in planes] == [0.0, 1.0]
        # each Plane links to the MapAnnotation of its own frame
        for t, plane in enumerate(planes):
            (ref,) = plane.annotation_refs
            extras = {m.k: m.value for m in annotations[ref.id].value.ms}
            assert extras == {"position_name": p_name, "frame": str(t)}


# ---------------------------------------------------------------------------
# set_global_metadata
# ---------------------------------------------------------------------------


def _global(ome_obj: ome_types.OME, namespace: str) -> list[dict]:
    """Return the decoded values of the global metadata set for `namespace`."""
    sa = ome_obj.structured_annotations
    return [
        {entry.k: json.loads(entry.value) for entry in a.value.ms}
        for a in (sa.map_annotations if sa else [])
        if a.namespace == namespace
    ]


def _open_stream(
    tmp_path: Path, backend: str, **settings: Any
) -> tuple[OMEStream, AcquisitionSettings]:
    """Open a stream of `settings` (see `new_settings`); return both."""
    acq_settings = new_settings(tmp_path / "out.ome.tiff", backend, **settings)
    return create_stream(acq_settings), acq_settings


def _append_and_close(stream: OMEStream, n_frames: int) -> None:
    for _ in range(n_frames):
        stream.append(ZEROS)
    stream.close()


BEFORE_OR_AFTER_CLOSE = pytest.mark.parametrize(
    "after_close", [False, True], ids=["set-before-append", "set-after-close"]
)


@BEFORE_OR_AFTER_CLOSE
def test_global_metadata_single_file(
    tmp_path: Path, tiff_backend: str, after_close: bool
) -> None:
    """Namespaces are replaced, kept in order, and not referenced by any plane."""
    stream, settings = _open_stream(tmp_path, tiff_backend, t=2)
    if after_close:
        _append_and_close(stream, 2)
    stream.set_global_metadata("ns_a", {"v": 1})
    stream.set_global_metadata("ns_b", {"v": 2})
    stream.set_global_metadata("ns_c", {"nested": {"positions": 1}, "note": "c"})
    stream.set_global_metadata("ns_a", {"v": 99})  # replace, should stay at [0]
    stream.set_global_metadata("ns_b", {"v": 99})  # replace, should stay at [1]
    if not after_close:
        _append_and_close(stream, 2)

    ome_obj = read_ome(settings)
    annotations = ome_obj.structured_annotations.map_annotations
    assert [a.namespace for a in annotations] == ["ns_a", "ns_b", "ns_c"]
    assert _global(ome_obj, "ns_a") == _global(ome_obj, "ns_b") == [{"v": 99}]
    assert _global(ome_obj, "ns_c") == [{"nested": {"positions": 1}, "note": "c"}]

    ann_ids = {a.id for a in annotations}
    for plane in ome_obj.images[0].pixels.planes:
        assert all(ref.id not in ann_ids for ref in plane.annotation_refs)


@BEFORE_OR_AFTER_CLOSE
@pytest.mark.parametrize("mode", MODES)
def test_global_metadata_multi_file_modes(
    tmp_path: Path, tiff_backend: str, mode: str, after_close: bool
) -> None:
    """Each multi-file mode routes the annotation to the correct file(s)."""
    stream, settings = _open_stream(tmp_path, tiff_backend, mode=mode, p=AB, t=2)
    if after_close:
        _append_and_close(stream, 4)
    stream.set_global_metadata("ns", {"mda": mode})
    if not after_close:
        _append_and_close(stream, 4)

    # the TIFF files that hold the full metadata have the annotation, stubs don't
    n_in_tiff = {"redundant": [1, 1], "master-tiff": [1, 0], "companion-file": [0, 0]}
    in_tiffs = [_global(from_tiff(path), "ns") for path in tiff_files(settings)]
    assert in_tiffs == [[{"mda": mode}] * n for n in n_in_tiff[mode]]
    # (in `companion-file` mode, this reads the companion file)
    assert _global(read_ome(settings), "ns") == [{"mda": mode}]
    assert_files_agree(settings)


def test_global_metadata_concurrent_with_close(
    tmp_path: Path, tiff_backend: str
) -> None:
    """Concurrent summary updates around close should not crash.

    `set_global_metadata` may be called at any time (pre- or post-close);
    this test stresses the transition through finalize while another thread
    is updating the namespace.
    """
    stream, settings = _open_stream(tmp_path, tiff_backend, t=16)
    errors: list[BaseException] = []
    stop = threading.Event()
    stream.set_global_metadata("ns", {"i": 0})

    def _loop() -> None:
        i = 1
        while not stop.is_set():
            try:
                stream.set_global_metadata("ns", {"i": i})
            except BaseException as e:
                errors.append(e)
                break
            i += 1

    worker = threading.Thread(target=_loop)
    worker.start()
    try:
        _append_and_close(stream, 8)  # (stopped early: close also rewrites sizes)
    finally:
        stop.set()
        worker.join()

    assert not errors
    assert len(_global(read_ome(settings), "ns")) == 1


def test_global_metadata_post_close_empty_position(tmp_path: Path) -> None:
    """A post-close write skips (and warns about) a file that never got a frame."""
    settings = new_settings(tmp_path / "out", t=None, p=["A", "B"], mode="redundant")
    stream = write_frames(settings, 1)  # B never gets a frame

    with pytest.warns(UserWarning, match=r"OME-XML not written to .*out_p001"):
        stream.set_global_metadata("ns", {"v": 1})
    assert _global(from_tiff(tiff_files(settings)[0]), "ns") == [{"v": 1}]


def test_global_metadata_pre_and_post_close(tmp_path: Path, tiff_backend: str) -> None:
    """Setting the same namespace pre-close and then overwriting post-close
    produces the post-close value (replace semantics survive finalize)."""
    stream, settings = _open_stream(tmp_path, tiff_backend, t=2)
    stream.set_global_metadata("ns", {"phase": "pre"})
    _append_and_close(stream, 2)
    stream.set_global_metadata("ns", {"phase": "post"})

    assert _global(read_ome(settings), "ns") == [{"phase": "post"}]
