"""In-memory screenshot capture using MSS with DPI awareness and optional resizing."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as w
import io
import logging
import sys
import time
from collections.abc import Callable
from typing import Any

# Import mss before PIL/other GUI modules so Windows DPI awareness stays consistent.
import mss
import mss.exception
import mss.tools
from PIL import Image

from liveagent.actions.schema import ScreenDimensions
from liveagent.actions.win32_input import ensure_dpi_aware
from liveagent.interfaces.backend import ScreenFrame

logger = logging.getLogger(__name__)

_MONITOR_DEFAULTTONEAREST = 2
_MDT_EFFECTIVE_DPI = 0


class CaptureError(RuntimeError):
    """Raised when capturing a monitor or desktop fails."""


def get_monitor_dpi_scale(
    offset_x: int,
    offset_y: int,
    width: int,
    height: int,
) -> float:
    """Query the Windows effective DPI scale factor for a monitor region."""
    if sys.platform != "win32":
        return 1.0
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        user32.MonitorFromPoint.argtypes = [w.POINT, w.DWORD]
        user32.MonitorFromPoint.restype = w.HMONITOR
        shcore.GetDpiForMonitor.argtypes = [
            w.HMONITOR,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint),
        ]
        shcore.GetDpiForMonitor.restype = ctypes.c_long

        center = w.POINT(offset_x + max(1, width) // 2, offset_y + max(1, height) // 2)
        hmonitor = user32.MonitorFromPoint(center, _MONITOR_DEFAULTTONEAREST)
        if not hmonitor:
            return 1.0
        dpi_x = ctypes.c_uint(96)
        dpi_y = ctypes.c_uint(96)
        hr = shcore.GetDpiForMonitor(
            hmonitor,
            _MDT_EFFECTIVE_DPI,
            ctypes.byref(dpi_x),
            ctypes.byref(dpi_y),
        )
        if hr == 0 and dpi_x.value > 0:
            return round(dpi_x.value / 96.0, 4)
    except (AttributeError, OSError):
        logger.debug("Falling back to 1.0 DPI scale query")
    return 1.0


def bgra_to_rgb(bgra: bytes | bytearray | memoryview) -> bytes:
    """Convert raw 32-bit BGRA pixel bytes into packed 24-bit RGB bytes in memory."""
    view = memoryview(bgra)
    if len(view) % 4 != 0:
        raise CaptureError(f"BGRA buffer length {len(view)} is not a multiple of 4")
    pixel_count = len(view) // 4
    rgb = bytearray(pixel_count * 3)
    rgb[0::3] = view[2::4]
    rgb[1::3] = view[1::4]
    rgb[2::3] = view[0::4]
    return bytes(rgb)


def _extract_rgb_bytes(shot: Any) -> bytes:
    rgb_data = getattr(shot, "rgb", None)
    if rgb_data is not None:
        return bytes(rgb_data)
    bgra_data = getattr(shot, "bgra", None)
    if bgra_data is not None:
        return bgra_to_rgb(bgra_data)
    raise CaptureError("Screenshot object provided neither rgb nor bgra pixel buffers")


def encode_png_in_memory(
    rgb: bytes,
    width: int,
    height: int,
    max_dimension: int | None = None,
) -> tuple[bytes, int, int]:
    """Encode packed RGB bytes to PNG in memory, downscaling only when oversized."""
    if width <= 0 or height <= 0:
        raise CaptureError(f"Invalid image dimensions: {width}x{height}")
    expected_len = width * height * 3
    if len(rgb) != expected_len:
        raise CaptureError(
            f"RGB byte length {len(rgb)} does not match {width}x{height} ({expected_len})"
        )

    if max_dimension is None or max(width, height) <= max_dimension:
        png_bytes = mss.tools.to_png(rgb, (width, height))
        if png_bytes is None:  # pragma: no cover - defensive guard for mss API
            raise CaptureError("mss.tools.to_png returned None")
        return png_bytes, width, height

    if max_dimension < 64:
        raise CaptureError("max_dimension must be >= 64")

    scale = max_dimension / max(width, height)
    target_w = max(1, round(width * scale))
    target_h = max(1, round(height * scale))

    img: Image.Image | None = None
    resized: Image.Image | None = None
    buf = io.BytesIO()
    try:
        img = Image.frombytes("RGB", (width, height), rgb)
        resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        resized.save(buf, format="PNG", optimize=False)
        return buf.getvalue(), target_w, target_h
    finally:
        if resized is not None:
            resized.close()
        if img is not None:
            img.close()
        buf.close()


def _encode_resized_bgra_in_memory(
    bgra: bytes | bytearray | memoryview,
    width: int,
    height: int,
    max_dimension: int,
) -> tuple[bytes, int, int]:
    """Convert and downscale raw 32-bit BGRA directly in memory without extra RGB copy."""
    if max_dimension < 64:
        raise CaptureError("max_dimension must be >= 64")
    scale = max_dimension / max(width, height)
    target_w = max(1, round(width * scale))
    target_h = max(1, round(height * scale))

    img: Image.Image | None = None
    resized: Image.Image | None = None
    buf = io.BytesIO()
    try:
        img = Image.frombuffer("RGB", (width, height), bgra, "raw", "BGRX", 0, 1)
        resized = img.resize((target_w, target_h), Image.Resampling.LANCZOS)
        resized.save(buf, format="PNG", optimize=False)
        return buf.getvalue(), target_w, target_h
    finally:
        if resized is not None:
            resized.close()
        if img is not None:
            img.close()
        buf.close()


class MssScreenCapturer:
    """Captures monitors or the full virtual desktop into memory without writing files."""

    def __init__(
        self,
        *,
        default_max_dimension: int | None = 1280,
        mss_factory: Callable[[], Any] | None = None,
        dpi_fn: Callable[[int, int, int, int], float] | None = None,
    ) -> None:
        ensure_dpi_aware()
        self._default_max_dimension = default_max_dimension
        self._factory = mss_factory or mss.MSS
        self._dpi_fn = dpi_fn or get_monitor_dpi_scale

    def list_monitors(self) -> list[tuple[int, ScreenDimensions]]:
        """Enumerate available MSS capture targets (0 = virtual desktop, 1..N = monitors)."""
        try:
            with self._factory() as sct:
                results: list[tuple[int, ScreenDimensions]] = []
                for idx, mon in enumerate(sct.monitors):
                    w_px = int(mon["width"])
                    h_px = int(mon["height"])
                    left = int(mon["left"])
                    top = int(mon["top"])
                    scale = self._dpi_fn(left, top, w_px, h_px)
                    results.append(
                        (
                            idx,
                            ScreenDimensions(
                                width=w_px,
                                height=h_px,
                                offset_x=left,
                                offset_y=top,
                                dpi_scale=scale,
                            ),
                        )
                    )
                return results
        except (mss.exception.ScreenShotError, OSError) as exc:
            raise CaptureError(f"Failed to enumerate monitors: {exc}") from exc

    def capture(self, monitor_id: int = 1, max_dimension: int | None = None) -> ScreenFrame:
        """Capture monitor_id (0=all monitors, 1=primary) strictly in memory."""
        if monitor_id < 0:
            raise CaptureError(f"monitor_id must be >= 0, got {monitor_id}")

        effective_max = self._default_max_dimension if max_dimension is None else max_dimension
        start = time.perf_counter()

        try:
            with self._factory() as sct:
                monitors = sct.monitors
                if monitor_id >= len(monitors):
                    raise CaptureError(
                        f"monitor_id={monitor_id} out of range; "
                        f"available indices: 0..{len(monitors) - 1}"
                    )
                mon = monitors[monitor_id]
                width = int(mon["width"])
                height = int(mon["height"])
                offset_x = int(mon["left"])
                offset_y = int(mon["top"])

                shot = sct.grab(mon)
                try:
                    needs_resize = effective_max is not None and max(width, height) > effective_max
                    raw_bgra = getattr(shot, "bgra", None)
                    if needs_resize and raw_bgra is not None and getattr(shot, "rgb", None) is None:
                        png_bytes, out_w, out_h = _encode_resized_bgra_in_memory(
                            raw_bgra,
                            width,
                            height,
                            effective_max,
                        )
                    elif needs_resize and raw_bgra is not None and len(raw_bgra) == width * height * 4:
                        png_bytes, out_w, out_h = _encode_resized_bgra_in_memory(
                            raw_bgra,
                            width,
                            height,
                            effective_max,
                        )
                    else:
                        rgb_bytes = _extract_rgb_bytes(shot)
                        png_bytes, out_w, out_h = encode_png_in_memory(
                            rgb_bytes,
                            width,
                            height,
                            max_dimension=effective_max,
                        )
                        del rgb_bytes
                finally:
                    shot = None
        except CaptureError:
            raise
        except (mss.exception.ScreenShotError, OSError) as exc:
            raise CaptureError(f"Screen capture failed for monitor {monitor_id}: {exc}") from exc

        dpi_scale = self._dpi_fn(offset_x, offset_y, width, height)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

        logger.debug(
            "Captured monitor=%d (%dx%d -> %dx%d PNG, %d bytes) in %.2f ms",
            monitor_id,
            width,
            height,
            out_w,
            out_h,
            len(png_bytes),
            latency_ms,
        )

        return ScreenFrame(
            monitor_id=monitor_id,
            dimensions=ScreenDimensions(
                width=width,
                height=height,
                offset_x=offset_x,
                offset_y=offset_y,
                dpi_scale=dpi_scale,
            ),
            png_bytes=png_bytes,
            image_width=out_w,
            image_height=out_h,
            capture_latency_ms=latency_ms,
        )
