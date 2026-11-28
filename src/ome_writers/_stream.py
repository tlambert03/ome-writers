from __future__ import annotations

import importlib
import importlib.util
import math
import sys
import warnings
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, Literal, NoReturn, TypeAlias

import numpy as np

from ome_writers._coord_tracker import CoordUpdate
from ome_writers._router import FrameRouter

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

    from ome_writers._backends._backend import ArrayBackend
    from ome_writers._coord_tracker import CoordTracker
    from ome_writers._schema import AcquisitionSettings, FileFormat
    from ome_writers._stream_view import StreamView

    EventName: TypeAlias = Literal["coords_expanded", "coords_changed"]

__all__ = ["CoordUpdate", "OMEStream", "create_stream"]

COORDS_EXPANDED: Final = "coords_expanded"  # Emitted when high water marks reached
COORDS_CHANGED: Final = "coords_changed"  # Emitted on every frame write


class OMEStream:
    """Object returned by `create_stream()` for writing OME-TIFF or OME-ZARR data.

    !!! important

        This class should be instantiated via the
        [`create_stream()`][ome_writers.create_stream] factory
        function, not directly.  It is made public here only for type checking
        and usage API documentation.

    Outside of `AcquisitionSettings`, this is the main public interface.

    This class manages the iteration through frames in acquisition order and
    delegates writing to the backend in storage order.

    Usage
    -----
    ```python
    with create_stream(settings) as stream:
        for frame in frames:
            stream.append(frame)
    ```

    !!! warning

        If not used as a context manager, you must call
        [`close()`][ome_writers.OMEStream.close] to ensure all data is flushed
        and resources are released.  A warning will be emitted if the object is
        garbage collected without being closed.

    """

    __slots__ = (
        "__weakref__",
        "_backend",
        "_callback_executor",
        "_coord_tracker",
        "_current_frame",
        "_event_handlers",
        "_expected_frames",
        "_finalizer",
        "_frame_nbytes",
        "_frame_offset",
        "_frames_written",
        "_iterator",
        "_metadata_frame",
        "_router",
        "_settings",
        "_state",
    )

    def __init__(
        self, backend: ArrayBackend, router: FrameRouter, settings: AcquisitionSettings
    ) -> None:
        self._backend = backend
        self._router = router
        self._iterator = iter(router)
        self._expected_frames = settings.num_frames
        self._settings = settings

        # Track frame count for mid-acquisition tracker initialization
        self._frames_written = 0

        # For backends that accept appends of any size: bytes per frame (else 0),
        # bytes written so far into the current (unfinished) frame, the
        # (pos_idx, idx) of that frame, and the frame number that last got metadata.
        self._frame_nbytes = 0
        if backend.accepts_partial_frames:
            frame_size = math.prod(d.count or 1 for d in settings.dimensions[-2:])
            self._frame_nbytes = frame_size * np.dtype(settings.dtype).itemsize
        self._frame_offset = 0
        self._current_frame: tuple[int, tuple[int, ...]] = (0, ())
        self._metadata_frame = 0

        # Lazy coordinate tracking - only created when first event handler registered
        self._coord_tracker: CoordTracker | None = None
        self._event_handlers: dict[EventName, list[Callable[[CoordUpdate], None]]] = {}
        self._callback_executor: ThreadPoolExecutor | None = None

        # Mutable state container shared with finalizer
        self._state = {"has_appended": False}

        # Register cleanup that runs on garbage collection if not explicitly closed
        self._finalizer = weakref.finalize(
            self, _finalize_backend, backend, self._state
        )

    def append(self, frame: np.ndarray, *, frame_metadata: dict | None = None) -> None:
        """Write the next frame in acquisition order.

        Parameters
        ----------
        frame : np.ndarray
            2D array containing the frame data (Y, X).
        frame_metadata : dict, optional
            Optional per-frame metadata.  All data *must* be JSON-serializable (or will
            fail to be stored and a warning will be issued). The following special keys
            are recognized and will be mapped to format-specific locations:

            - `delta_t` : float
                Time delta in seconds since the start of the acquisition.
            - `exposure_time` : float
                Exposure time in seconds for this frame.
            - `position_x`, `position_y`, `position_z` : float
                Stage position in microns for this frame.

            All other keys will be stored as unstructured metadata. For OME-Tiff, you
            can find this data in the structured annotations of the OME-XML.  For
            OME-Zarr, this data will be stored in the `"attributes.ome_writers"` key in
            the zarr.json document in the multiscales group of each position.

        Raises
        ------
        IndexError
            If attempting to append more frames than expected based on dimensions
            (for finite dimensions only). Unlimited dimensions never raise this error.
        RuntimeError
            (TIFF only) If a background writer failed to write an earlier frame (e.g.
            the disk is full), with the original error as its `__cause__`. The error
            surfaces on a *later* append (or on `close()`), not necessarily the next.

        Notes
        -----
        Backends that accept partial frames (acquire-zarr) take buffers of any size:
        they continue the flat stream of data in acquisition order, and may span
        frames and positions. `frame_metadata` then belongs to the frame that the
        buffer starts in; it is discarded with a warning if that frame already has
        metadata.
        """
        if self._frame_nbytes and (
            self._frame_offset or frame.nbytes != self._frame_nbytes
        ):
            self._append_partial(frame, frame_metadata)
            return
        try:
            pos_idx, idx = next(self._iterator)
        except StopIteration:
            self._handle_stop_iteration("append frame")
        self._backend.write(pos_idx, idx, frame, frame_metadata=frame_metadata)
        self._state["has_appended"] = True

        # Update frame count and emit events
        self._frames_written += 1
        if self._coord_tracker is not None:
            if update := self._coord_tracker.update():
                self._emit_coord_events(update)

    def skip(self, *, frames: int = 1) -> None:
        """Skip N frames in acquisition order without writing data.

        This method advances the stream's position by the specified number of frames
        without writing any actual data. The behavior depends on the backend:

        - **Zarr backends**: Skipped regions use the array's fill_value (default 0).
          For unlimited dimensions, the array is resized to accommodate the skip.
        - **TIFF backend**: Writes zero-filled placeholder frames to maintain the
          sequential IFD structure required by the format.

        If called partway through a frame (see `append`), the rest of that frame is
        zero-filled, and counts as the first of the skipped `frames`.

        Parameters
        ----------
        frames : int, optional
            (Keyword only). Number of frames to skip, by default 1. Must be positive.

        Raises
        ------
        ValueError
            If frames <= 0
        IndexError
            If skipping would exceed the total number of frames expected based on
            dimensions (for finite dimensions only). Unlimited dimensions never raise
            this error.
        RuntimeError
            (TIFF only) If a background writer failed to write an earlier frame, as in
            `append()`.

        Examples
        --------
        >>> with create_stream(settings) as stream:
        ...     stream.append(frame1)  # Write frame at index 0
        ...     stream.skip(frames=1)  # Skip frame at index 1
        ...     # try something that may fail
        ...     try:
        ...         frame_generator = setup_next_10_frames()
        ...     except SomeError:
        ...         stream.skip(frames=10)  # Skip next 10 frames
        ...     else:
        ...         for frameN in frame_generator:
        ...             stream.append(frameN)
        ...     stream.append(frame_last)  # Continue writing at next index
        """
        if frames <= 0:
            raise ValueError(f"frames must be positive, got {frames}")

        if self._frame_offset:  # mid-frame: zero-fill the rest, as the first skip
            pos_idx, idx = self._current_frame
            fill = np.zeros(self._frame_nbytes - self._frame_offset, dtype=np.uint8)
            self._backend.write(pos_idx, idx, fill)
            self._frame_offset = 0
            frames -= 1
            if not frames:
                return

        # Collect all indices to skip and pass batch to backend
        try:
            indices = [next(self._iterator) for _ in range(frames)]
        except StopIteration:
            self._handle_stop_iteration("skip frames", frames)
        self._backend.advance(indices)

        # Update frame count and emit events if high water mark crossed
        self._frames_written += frames
        if self._coord_tracker is not None:
            if update := self._coord_tracker.skip(frames):
                self._emit_coord_events(update)

    def get_metadata(self) -> Any:
        """Retrieve metadata from the backend.  Meaning is format-dependent."""
        return self._backend.get_metadata()

    def update_metadata(self, metadata: Any) -> None:
        """Update metadata in the backend.  Meaning is format-dependent."""
        self._backend.update_metadata(metadata)

    def set_global_metadata(self, namespace: str, metadata: Mapping[str, Any]) -> None:
        """Attach global, acquisition-level metadata to the stream under a namespace.

        Unlike per-frame metadata (see `append`) and per-position metadata
        (see `update_metadata`), the payload passed here is per-stream:
        a single "summary" blob (acquisition settings, MDA sequence, hardware
        state, etc.) that applies to the acquisition as a whole rather than to
        any particular frame or position.

        Calling this method again with the same `namespace` replaces the
        previously set value. Calling with a different `namespace` adds a
        sibling entry; namespaces never merge with each other.

        Where the payload lands on disk is format-defined: the stream will
        place it wherever is natural for the target format, which may be a
        single location or every per-position file depending on how the
        format distributes its OME metadata.

        May be called any time after `create_stream()`, including after
        `close()`. For OME-TIFF the pre-close update is deferred to the
        finalize flush (since `tiffcomment` cannot safely run while the
        writer thread is active); post-close it is flushed immediately.
        For OME-Zarr the write is always immediate.

        Parameters
        ----------
        namespace : str
            Namespace identifier. For OME-Zarr this becomes a top-level key
            under the parent root group's `attributes`. For OME-TIFF this
            becomes the `Namespace` attribute of a `MapAnnotation` under
            `OME.structured_annotations` (not referenced by any plane) —
            written once to the canonical file for single-file, master-tiff
            and companion-file modes, or fanned out to every per-position
            file for redundant mode. The names `"ome"` and `"ome_writers"`
            are reserved and will raise `ValueError`.
        metadata : Mapping[str, Any]
            JSON-serializable mapping.
            For OME-TIFF, each top-level key becomes a `Map` entry whose
            value is the JSON-encoded value (to avoid the complexity of nested
            structures in OME-XML).

        Raises
        ------
        ValueError
            If `namespace` is empty or reserved.
        NotImplementedError
            If the backend does not support global metadata at all.
        """
        if not isinstance(namespace, str) or not namespace:
            raise ValueError("namespace must be a non-empty string")
        if namespace in ("ome", "ome_writers"):
            raise ValueError(f"namespace {namespace!r} is reserved by ome-writers")
        self._backend.set_global_metadata(namespace, metadata)

    def __enter__(self) -> OMEStream:
        """Enter context manager."""
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        """Exit context manager, finalizing the backend."""
        self.close()

    def close(self) -> None:
        """Finalize the backend, flush any pending writes, and release resources.

        Raises
        ------
        RuntimeError
            (TIFF only) If a background writer failed, and that error was not already
            raised by `append()` or `skip()`.
        """
        try:
            # Detach returns the callback args if finalizer was still alive, else None
            if self._finalizer.detach():
                self._backend.finalize()
        finally:
            # Shutdown callback executor if it exists
            if self._callback_executor is not None:
                self._callback_executor.shutdown(wait=False)
                self._callback_executor = None

    @property
    def closed(self) -> bool:
        """Return True if the stream has been closed."""
        return not self._finalizer.alive

    def view(self, *, dynamic_shape: bool = True, strict: bool = False) -> StreamView:
        """Return an ArrayLike view of the stream data as it is being written.

        The returned `StreamView` object provides array-like, read-only access to the
        data. The axes in the view are *in acquisition order*, that is: the shape and
        dimension order of the `StreamView` will always match the
        `AcquisitionSettings.dimensions` that were passed to `create_stream()`,
        regardless of the storage order.

        Parameters
        ----------
        dynamic_shape : bool
            If True (default), shape/len/coords dynamically reflect only the
            coordinate extent seen so far (the "high water marks"). Indexing
            beyond the live shape still returns zeros unless `strict` is also
            True. If False, the shape reflects the full expected acquisition.
        strict : bool
            Only meaningful when `dynamic_shape=True`. If True, integer indices outside
            the current live bounds raise IndexError. Slices are always clipped
            (no error). Ignored when `dynamic_shape=False`.

        Returns
        -------
        StreamView
            A live view of the stream data that can be indexed like a numpy array.

        Raises
        ------
        ValueError
            If the backend does not support providing a view, for whatever reason.
            (This would be a bug in the backend implementation, open an issue.)
        """
        from ome_writers._stream_view import StreamView

        return StreamView.from_stream(self, dynamic_shape=dynamic_shape, strict=strict)

    def on(
        self,
        event: Literal["coords_expanded", "coords_changed"],
        callback: Callable[[CoordUpdate], None],
    ) -> None:
        """Register a callback for various update events.

        !!! important
            Because our main priority is acquisition performance, event callbacks
            are invoked asynchronously in a background thread pool to avoid blocking the
            main acquisition thread.  This means that:

            - Callbacks are not run in the thread that called `append()` or `skip()`
            - Multiple callbacks may run concurrently
            - Callbacks should be thread-safe
            - **If your callback updates a UI, use your framework's thread-safe
              mechanisms to communicate updates from the callback thread back to the
              main thread.**

        Parameters
        ----------
        event : Literal["coords_expanded", "coords_changed"]
            Name of the event to listen for. Supported events names:

            - `"coords_changed"`: Called on *every* frame
            - `"coords_expanded"`: Called only when a new "high water mark" is reached
              (i.e. when the stream writes a frame that exceeds the maximum index seen
              so far in any dimension).
        callback : Callable[[CoordUpdate], None]
            Function to call when the event occurs. Should accept a single positional
            argument of type `CoordUpdate`.

        Examples
        --------
        >>> def on_new_frame(update: CoordUpdate) -> None:
        ...     print(f"Frame {update.frame_number}: {update.max_coords}")
        >>> stream.on("coords_expanded", on_new_frame)
        """
        if event not in ("coords_expanded", "coords_changed"):  # pragma: no cover
            raise ValueError(f"Unknown event: {event!r}")

        if self._coord_tracker is None:
            # Lazy init - only create when first handler registered
            from ome_writers._coord_tracker import create_coord_tracker

            self._coord_tracker = create_coord_tracker(
                self._settings, self._frames_written
            )

        if self._callback_executor is None:
            self._callback_executor = ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="ome-stream-events",
            )

        self._event_handlers.setdefault(event, []).append(callback)

        # Coords-changed need more "activate" tracking. update tracker accordingly
        if event == COORDS_CHANGED:
            self._coord_tracker.set_needs_current_indices(True)

    # ----------------------- Internal Methods -----------------------

    def _append_partial(self, buffer: np.ndarray, frame_metadata: dict | None) -> None:
        """Append a buffer of any size, splitting it at frame boundaries."""
        # flat byte view of the buffer (copies only if it isn't C-contiguous)
        data = np.ascontiguousarray(buffer).reshape(-1).view(np.uint8)
        frame_nbytes = self._frame_nbytes
        # bounded: refuse the whole buffer up front if it would overflow, so
        # nothing is written and the stream stays usable
        if self._expected_frames is not None:
            # bytes in the frames not yet started...
            bytes_left = (self._expected_frames - self._frames_written) * frame_nbytes
            # ...plus whatever is left of the frame in progress
            if self._frame_offset:
                bytes_left += frame_nbytes - self._frame_offset
            if data.size > bytes_left:
                self._handle_stop_iteration("append frame")

        # walk through the buffer one frame-sized piece at a time
        start = 0  # position in `data` of the next byte to write
        while start < data.size:
            # at a frame boundary: take the next (pos_idx, idx) from the router
            if not self._frame_offset:
                self._current_frame = next(self._iterator)
                self._frames_written += 1  # numbers the frame now in progress
                if self._coord_tracker is not None:
                    if update := self._coord_tracker.update():
                        self._emit_coord_events(update)
            # metadata goes with the first piece only (the frame the buffer
            # starts in); `_metadata_frame` remembers which frame last got some
            if frame_metadata is not None:
                if self._metadata_frame == self._frames_written:
                    warnings.warn(
                        "frame_metadata was already given for this frame; "
                        "discarding the new frame_metadata.",
                        stacklevel=3,
                    )
                    frame_metadata = None
                self._metadata_frame = self._frames_written

            # piece = the rest of the current frame, or the rest of the buffer
            stop = min(start + frame_nbytes - self._frame_offset, data.size)
            pos_idx, idx = self._current_frame
            chunk = data[start:stop]
            self._backend.write(pos_idx, idx, chunk, frame_metadata=frame_metadata)
            frame_metadata = None  # later pieces belong to later frames
            # advance within the frame; wraps to 0 when the frame is complete
            self._frame_offset = (self._frame_offset + chunk.size) % frame_nbytes
            start = stop
        self._state["has_appended"] = True

    def _handle_stop_iteration(self, operation: str, frame_count: int = 1) -> NoReturn:
        """Convert StopIteration to ValueError with helpful message."""
        if self._expected_frames is not None:
            suffix = f" (tried to skip {frame_count})" if frame_count > 1 else ""
            msg = (
                f"Cannot {operation}: would exceed total of {self._expected_frames} "
                f"frames{suffix}. Check your AcquisitionSettings.dimensions. "
                "If you need to write an unbounded number of frames, set the "
                "count of your first dimension to None."
            )
        else:  # pragma: no cover
            msg = f"Cannot {operation}: iteration finished unexpectedly. This is a bug "
            "- please report it at https://github.com/pymmcore-plus/ome-writers/issues"
        raise IndexError(msg)

    def _emit_coord_events(self, update: CoordUpdate) -> None:
        """Emit coordinate events to registered handlers asynchronously."""
        if self._callback_executor is None:
            return  # No handlers registered yet

        # Emit coords_changed on every update
        if COORDS_CHANGED in self._event_handlers:
            for handler in self._event_handlers[COORDS_CHANGED]:
                self._callback_executor.submit(handler, update)

        # Emit coords_expanded only on high water marks
        if update.is_high_water_mark:
            if COORDS_EXPANDED in self._event_handlers:
                for handler in self._event_handlers[COORDS_EXPANDED]:
                    self._callback_executor.submit(handler, update)


def get_format_for_backend(backend: str) -> FileFormat:
    """Get the appropriate file suffix for a given backend."""
    if not (meta := AVAILABLE_BACKENDS.get(backend)):  # pragma: no cover
        raise ValueError(f"Unknown backend: {backend}")
    return meta.format


@dataclass
class BackendMetadata:
    """Metadata for a backend implementation."""

    name: str
    module_path: str
    class_name: str
    format: FileFormat
    is_available: Callable[[], bool]
    min_python_version: tuple[int, int] = (3, 0)

    def create(self) -> ArrayBackend:
        """Import backend module and instantiate backend class."""
        module = importlib.import_module(self.module_path)
        backend_class = getattr(module, self.class_name)
        return backend_class()


def _is_zarr_available() -> bool:
    return importlib.util.find_spec("zarr") is not None


def _is_zarrs_available() -> bool:
    return _is_zarr_available() and importlib.util.find_spec("zarrs") is not None


def _is_tifffile_available() -> bool:
    return importlib.util.find_spec("tifffile") is not None


def _is_acquire_zarr_available() -> bool:
    return importlib.util.find_spec("acquire_zarr") is not None


def _is_tensorstore_available() -> bool:
    return importlib.util.find_spec("tensorstore") is not None


# ORDER MATTERS FOR 'auto' SELECTION
# Backends are tried in in this order, in a format-specific manner
BACKENDS: list[BackendMetadata] = [
    BackendMetadata(
        name="tensorstore",
        module_path="ome_writers._backends._tensorstore",
        class_name="TensorstoreBackend",
        format="ome-zarr",
        is_available=_is_tensorstore_available,
    ),
    BackendMetadata(
        name="acquire-zarr",
        module_path="ome_writers._backends._acquire_zarr",
        class_name="AcquireZarrBackend",
        format="ome-zarr",
        is_available=_is_acquire_zarr_available,
    ),
    BackendMetadata(
        name="zarrs-python",
        module_path="ome_writers._backends._zarr_python",
        class_name="ZarrsBackend",
        format="ome-zarr",
        is_available=_is_zarrs_available,
        min_python_version=(3, 11),
    ),
    BackendMetadata(
        name="zarr-python",
        module_path="ome_writers._backends._zarr_python",
        class_name="ZarrBackend",
        format="ome-zarr",
        is_available=_is_zarr_available,
        min_python_version=(3, 11),
    ),
    BackendMetadata(
        name="tifffile",
        module_path="ome_writers._backends._tifffile",
        class_name="TiffBackend",
        format="ome-tiff",
        is_available=_is_tifffile_available,
    ),
    BackendMetadata(
        name="scratch",
        module_path="ome_writers._backends._scratch",
        class_name="ScratchBackend",
        format="scratch",
        is_available=lambda: True,
    ),
]
VALID_BACKEND_NAMES: list[str] = [b.name for b in BACKENDS] + ["auto"]
AVAILABLE_BACKENDS: dict[str, BackendMetadata] = {
    b.name: b
    for b in BACKENDS
    if b.is_available() and sys.version_info >= b.min_python_version
}


def create_stream(settings: AcquisitionSettings) -> OMEStream:
    """Create a stream for writing OME-TIFF or OME-ZARR data.

    !!! warning

        If not used as a context manager, you must call
        [`stream.close()`][ome_writers.OMEStream.close] to ensure all data is flushed
        and resources are released.  A warning will be emitted if the object is
        garbage collected without being closed.

    Parameters
    ----------
    settings : AcquisitionSettings
        Acquisition settings containing array configuration, path, backend, etc.

    Returns
    -------
    OMEStream
        A configured stream ready for writing frames via
        [`append()`][ome_writers.OMEStream.append].

    Raises
    ------
    ValueError
        If settings are invalid (missing dimensions or dtype) or backend is
        incompatible.
    NotImplementedError
        If requesting unsupported features (e.g., plate mode).

    Examples
    --------
    >>> settings = AcquisitionSettings(
    ...     root_path="output.zarr",
    ...     dimensions=dims_from_standard_axes({"t": 10, "c": 2, "y": 512, "x": 512}),
    ...     dtype="uint16",
    ...     overwrite=True,
    ... )
    >>> with create_stream(settings) as stream:
    ...     for i in range(20):  # 10 timepoints x 2 channels
    ...         stream.append(np.zeros((512, 512), dtype=np.uint16))
    """
    settings.validate_stream_ready()  # raises ValueError if settings are incomplete

    # rather than making AcquisitionSettings a frozen model,
    # copy the settings once here.  The point is that no modifications made
    # to the settings after this call will be reflected in the stream.
    settings = settings.model_copy(deep=True)

    if settings.format.name != "scratch" and not settings.root_path:
        raise ValueError(f"root_path is required for {settings.format.name} format.")

    backend: ArrayBackend = _create_backend(settings)
    router = FrameRouter(settings)
    try:
        backend.prepare(settings, router)
    except FileExistsError:
        backend.finalize()
        raise
    return OMEStream(backend, router, settings)


def _create_backend(settings: AcquisitionSettings) -> ArrayBackend:
    """Create and prepare the appropriate backend based on settings.

    Parameters
    ----------
    settings : AcquisitionSettings
        The acquisition settings specifying the desired backend.

    Returns
    -------
    ArrayBackend
        An initialized backend ready for writing.

    Raises
    ------
    ValueError
        If the specified backend is unknown, unavailable, or format-mismatched.
    NotImplementedError
        If the backend doesn't support the given settings.
    """
    # Validate backend name
    requested_backend = settings.format.backend.lower()
    if requested_backend not in VALID_BACKEND_NAMES:  # pragma: no cover
        raise ValueError(
            f"Unknown backend requested: '{requested_backend}'. "
            f"Must be one of {VALID_BACKEND_NAMES}."
        )
    if requested_backend != "auto" and requested_backend not in AVAILABLE_BACKENDS:
        raise ValueError(  # pragma: no cover
            f"Requested backend '{requested_backend}' is not available. "
            f"Install with: pip install ome-writers[{requested_backend}]"
        )

    # Determine candidates to try
    target_format = settings.format.name
    if requested_backend == "auto":
        candidates = [
            name
            for name, meta in AVAILABLE_BACKENDS.items()
            if meta.format == target_format
        ]
    else:
        # Single explicit backend - validate format compatibility
        meta = AVAILABLE_BACKENDS[requested_backend]
        if meta.format != target_format:  # pragma: no cover
            raise ValueError(
                f"Backend '{requested_backend}' produces {meta.format} format, "
                f"but settings require '{target_format}' format "
                f"(inferred from root_path '{settings.root_path}'). "
                f"Either change the backend or use an appropriate file extension."
            )
        candidates = [requested_backend]

    if not candidates:  # pragma: no cover
        raise ValueError(
            f"No available backends found for format '{target_format}'. "
            "Install at least one backend: "
            "pip install ome-writers[<backend>], where <backend> is one of "
            f"{VALID_BACKEND_NAMES}"
        )

    # Try each candidate in order
    attempted = []
    incompatible: list[str] = []
    for backend_name in candidates:
        meta = AVAILABLE_BACKENDS[backend_name]
        attempted.append(backend_name)

        # Try to import and instantiate
        try:
            backend_instance = meta.create()
        except ImportError as e:
            if requested_backend != "auto":
                raise ValueError(
                    f"Backend '{meta.name}' requested but '{meta.name}' "
                    f"package is not installed. "
                    f"Install with: pip install ome-writers[{meta.name}]"
                ) from e
            continue  # pragma: no cover

        # Check compatibility with settings
        if incompatibility_reason := backend_instance.is_incompatible(settings):
            if requested_backend != "auto":
                raise NotImplementedError(
                    f"Backend '{type(backend_instance).__name__}' does not support "
                    f"settings: {incompatibility_reason}"
                )
            incompatible.append(f"{meta.name}: {incompatibility_reason}")
            continue

        # Success - use this backend
        return backend_instance

    if incompatible:
        raise NotImplementedError(
            f"No available {target_format} backend supports these settings: "
            + "; ".join(incompatible)
        )

    # If no backend found
    raise ValueError(  # pragma: no cover
        f"Could not find compatible backend for requested backend "
        f"{requested_backend!r} and target format {target_format!r}. "
        f"Attempted: {attempted}. "
        "Install at least one backend: "
        "pip install ome-writers[<backend>], where <backend> is one of "
        f"{VALID_BACKEND_NAMES}"
    )


def _finalize_backend(backend: ArrayBackend, state: dict) -> None:
    """Cleanup function called on garbage collection if not explicitly closed."""
    if state["has_appended"]:
        warnings.warn(
            "OMEStream was not closed before garbage collection. Please "
            "use `with create_stream(...):` in a context manager or call "
            "`stream.close()` before deletion.",
            stacklevel=2,
        )
    backend.finalize()
