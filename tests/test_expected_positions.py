"""What `expected_positions` (the oracle of the pixel tests) expects, spelled out.

Frames are numbered in the order they are written. Each row lists, for every
position, the number of the frame expected at each index (None: a frame of
zeros), in acquisition order.
"""

from __future__ import annotations

from typing import Any

import pytest

from tests._utils import AB, expected_positions, frame_numbers, new_settings


@pytest.mark.parametrize(
    ("dims", "frames", "skip", "expected"),
    [
        # every frame, where it was acquired
        ({"t": 2, "c": 2}, None, (), [[[0, 1], [2, 3]]]),
        ({"c": 2, "t": 2}, None, (), [[[0, 1], [2, 3]]]),
        # positions take turns at each timepoint
        ({"t": 2, "p": AB, "c": 2}, None, (), [[[0, 1], [4, 5]], [[2, 3], [6, 7]]]),
        # skipped frames are zeros
        ({"t": 2, "c": 2}, None, {1, 2}, [[[0, None], [None, 3]]]),
        # unbounded: as many timepoints as were written
        ({"t": None, "c": 2}, 6, (), [[[0, 1], [2, 3], [4, 5]]]),
        # stopped mid-timepoint: that timepoint is completed with zeros
        ({"t": 3, "c": 2}, 3, (), [[[0, 1], [2, None]]]),
        ({"t": None, "c": 2, "z": 3}, 2, (), [[[[0, 1, None], [None] * 3]]]),
        # ... for each position by itself (B didn't begin its second timepoint)
        ({"t": 3, "p": AB, "c": 2}, 5, (), [[[0, 1], [4, None]], [[2, 3]]]),
        ({"t": None, "p": AB, "c": 2}, 7, (), [[[0, 1], [4, 5]], [[2, 3], [6, None]]]),
        # a position that never got a frame holds nothing
        ({"t": None, "p": AB, "c": 2}, 1, (), [[[0, None]], []]),
    ],
)
def test_expected_positions(
    dims: dict[str, Any], frames: int | None, skip: Any, expected: list
) -> None:
    settings = new_settings("unused.ome.tiff", **dims)
    positions = expected_positions(settings, frames, skip)
    assert [frame_numbers(array) for array in positions] == expected


def test_expected_positions_storage_order() -> None:
    """`storage_order=True` transposes to the order arrays are stored in."""
    settings = new_settings("unused.ome.zarr", "scratch", t=2, z=2, c=2)
    settings = settings.model_copy(update={"storage_order": ["c", "t", "z", "y", "x"]})
    (acquired,) = expected_positions(settings)
    (stored,) = expected_positions(settings, storage_order=True)
    assert frame_numbers(acquired) == [[[0, 1], [2, 3]], [[4, 5], [6, 7]]]  # t, z, c
    assert frame_numbers(stored) == [[[0, 2], [4, 6]], [[1, 3], [5, 7]]]  # c, t, z
