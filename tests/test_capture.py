"""Focused tests for in-memory MSS screenshot capture and BGRA/RGB conversion."""

from __future__ import annotations

import builtins
import io
import logging
from pathlib import Path
from typing import Any

import mss.exception
import pytest
from PIL import Image

from liveagent.vision import (
    CaptureError,
    MssScreenCapturer,
    bgra_to_rgb,
    encode_png_in_memory,
)


class _FakeShot:
    def __init__(self, width: int, height: int, bgra: bytes) -> None:
        self.size = (width, height)
        self.bgra = bgra


class _FakeMss:
    def __init__(self, monitors: list[dict[str, int]], bgra: bytes) -> None:
        self.monitors = monitors
        self._bgra = bgra
        self.grabbed_monitor: dict[str, int] | None = None
        self.closed = False

    def __enter__(self) -> _FakeMss:
        return self

    def __exit__(self, *args: object) -> None:
        self.closed = True

    def grab(self, monitor: dict[str, int]) -> _FakeShot:
        self.grabbed_monitor = monitor
        return _FakeShot(monitor["width"], monitor["height"], self._bgra)


def test_bgra_to_rgb_preserves_exact_channel_order() -> None:
    # 2 pixels in BGRA: (B=10, G=20, R=30, A=255), (B=1, G=2, R=3, A=128)
    bgra = bytes([10, 20, 30, 255, 1, 2, 3, 128])
    rgb = bgra_to_rgb(bgra)
    assert rgb == bytes([30, 20, 10, 3, 2, 1])

    with pytest.raises(CaptureError):
        bgra_to_rgb(b"\x01\x02\x03")


def test_capture_does_not_write_to_disk_and_resizes_when_oversized(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Fail immediately if any code attempts to open a file for writing.
    real_open = builtins.open

    def guarded_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if any(flag in mode for flag in ("w", "a", "x", "+")):
            raise AssertionError(f"Disk write attempted during screenshot capture: {file}")
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)

    # 2000x1000 monitor -> should scale down to 1280x640
    w, h = 2000, 1000
    pixel = bytes([40, 80, 120, 255])  # B=40, G=80, R=120
    bgra = pixel * (w * h)
    monitors = [
        {"left": -1920, "top": 0, "width": 3920, "height": 1000},
        {"left": 0, "top": 0, "width": w, "height": h},
    ]
    fake_sct = _FakeMss(monitors, bgra)
    capturer = MssScreenCapturer(
        default_max_dimension=1280,
        mss_factory=lambda: fake_sct,
        dpi_fn=lambda *_: 1.25,
    )

    with caplog.at_level(logging.DEBUG, logger="liveagent"):
        frame = capturer.capture(monitor_id=1)

    assert fake_sct.closed is True
    assert list(tmp_path.iterdir()) == []
    assert frame.monitor_id == 1
    assert frame.dimensions.width == 2000
    assert frame.dimensions.height == 1000
    assert frame.dimensions.dpi_scale == 1.25
    assert frame.image_width == 1280
    assert frame.image_height == 640
    assert frame.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    with Image.open(io.BytesIO(frame.png_bytes)) as img:
        assert img.size == (1280, 640)
        assert img.getpixel((0, 0)) == (120, 80, 40)

    # Verify logs contain metadata only, never base64 or raw image bytes
    assert "iVBOR" not in caplog.text


def test_encode_without_resize_when_within_limit() -> None:
    rgb = bytes([255, 0, 0]) * (100 * 50)
    png_bytes, out_w, out_h = encode_png_in_memory(rgb, 100, 50, max_dimension=1280)
    assert (out_w, out_h) == (100, 50)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")


def test_capture_rejects_invalid_monitor_index() -> None:
    fake_sct = _FakeMss([{"left": 0, "top": 0, "width": 100, "height": 100}], b"\x00" * 40000)
    capturer = MssScreenCapturer(mss_factory=lambda: fake_sct, dpi_fn=lambda *_: 1.0)

    with pytest.raises(CaptureError, match="out of range"):
        capturer.capture(monitor_id=2)


def test_capture_wraps_mss_screenshot_error_into_capture_error() -> None:
    class _FailingMss:
        monitors = [{"left": 0, "top": 0, "width": 100, "height": 100}]

        def __enter__(self) -> _FailingMss:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def grab(self, monitor: dict[str, int]) -> Any:
            raise mss.exception.ScreenShotError("Desktop locked")

    capturer = MssScreenCapturer(mss_factory=lambda: _FailingMss(), dpi_fn=lambda *_: 1.0)
    with pytest.raises(CaptureError, match="Desktop locked"):
        capturer.capture(monitor_id=0)


def test_live_windows_mss_capture_in_memory() -> None:
    capturer = MssScreenCapturer(default_max_dimension=1280)
    monitors = capturer.list_monitors()
    assert len(monitors) >= 2  # Index 0 (all) + at least 1 physical monitor

    frame = capturer.capture(monitor_id=1)
    assert frame.png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert frame.image_width <= 1280
    assert frame.image_height <= 1280
    assert frame.dimensions.width >= 1
    assert frame.dimensions.height >= 1
