"""Camera discovery — enumerate V4L2 capture devices and their capabilities."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CameraFormat:
    pixfmt: str
    width: int
    height: int
    fps: list[float] = field(default_factory=list)


@dataclass
class Camera:
    path: str
    name: str
    driver: str
    is_capture: bool
    is_loopback: bool
    formats: list[CameraFormat] = field(default_factory=list)


def list_cameras() -> list[Camera]:
    """Discover all /dev/video* devices and their capabilities."""
    cameras = []
    video_devs = sorted(Path("/dev").glob("video*"), key=lambda p: p.name)

    for dev in video_devs:
        cam = _probe_device(str(dev))
        if cam is not None:
            cameras.append(cam)

    return cameras


def _probe_device(path: str) -> Camera | None:
    """Probe a single V4L2 device."""
    try:
        result = subprocess.run(
            ["v4l2-ctl", "-d", path, "--all"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None

    output = result.stdout
    name = _extract(output, "Card type")
    driver = _extract(output, "Driver name")
    is_loopback = driver == "v4l2 loopback"

    # Check Device Caps (not just overall Capabilities) for actual Video Capture
    # Devices like /dev/video1 may have "Video Capture" in Capabilities
    # but only "Metadata Capture" in their Device Caps section
    in_device_caps = False
    is_capture = False
    for line in output.splitlines():
        stripped = line.strip()
        if stripped.startswith("Device Caps"):
            in_device_caps = True
        elif in_device_caps and stripped == "Video Capture":
            is_capture = True
            break
        elif in_device_caps and stripped and not stripped.startswith(("Streaming", "Extended")):
            # Still in device caps section but hit a non-cap line
            if ":" in stripped:
                in_device_caps = False

    # Fallback for loopback devices that may not show Device Caps
    if not is_capture and is_loopback:
        is_capture = "Video Capture" in output

    if not is_capture:
        return None

    cam = Camera(
        path=path,
        name=name or "Unknown",
        driver=driver or "unknown",
        is_capture=is_capture,
        is_loopback=is_loopback,
    )

    # Get supported formats
    cam.formats = _list_formats(path)
    return cam


def _list_formats(path: str) -> list[CameraFormat]:
    """List supported formats for a device."""
    try:
        result = subprocess.run(
            ["v4l2-ctl", "-d", path, "--list-formats-ext"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode != 0:
            return []
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []

    formats = []
    current_pixfmt = None

    for line in result.stdout.splitlines():
        line = line.strip()
        # e.g. "[0]: 'MJPG' (Motion-JPEG, compressed)"
        if line.startswith("[") and "'" in line:
            start = line.index("'") + 1
            end = line.index("'", start)
            current_pixfmt = line[start:end]
        # e.g. "Size: Discrete 1920x1080"
        elif line.startswith("Size: Discrete") and current_pixfmt:
            res = line.split()[-1]
            try:
                w, h = res.split("x")
                fmt = CameraFormat(pixfmt=current_pixfmt, width=int(w), height=int(h))
                formats.append(fmt)
            except ValueError:
                pass
        # e.g. "Interval: Discrete 0.033s (30.000 fps)"
        elif line.startswith("Interval:") and formats:
            if "fps" in line:
                try:
                    fps_str = line.split("(")[1].split(" ")[0]
                    formats[-1].fps.append(float(fps_str))
                except (IndexError, ValueError):
                    pass

    return formats


def _extract(text: str, field: str) -> str | None:
    """Extract a field value from v4l2-ctl --all output."""
    for line in text.splitlines():
        if field in line and ":" in line:
            return line.split(":", 1)[1].strip()
    return None


def format_cameras(cameras: list[Camera]) -> str:
    """Format camera list for display."""
    if not cameras:
        return "No video capture devices found."

    lines = []
    real = [c for c in cameras if not c.is_loopback]
    virtual = [c for c in cameras if c.is_loopback]

    if real:
        lines.append("📷 Capture Devices:")
        for cam in real:
            lines.append(f"  {cam.path}  {cam.name}  ({cam.driver})")
            for fmt in cam.formats:
                fps_str = "/".join(f"{f:.0f}" for f in fmt.fps) if fmt.fps else "?"
                lines.append(f"    {fmt.pixfmt}  {fmt.width}x{fmt.height} @ {fps_str} fps")
        lines.append("")

    if virtual:
        lines.append("🖥️  Virtual Cameras (v4l2loopback):")
        for cam in virtual:
            label = cam.name if cam.name != "Unknown" else "Loopback"
            lines.append(f"  {cam.path}  {label}")
        lines.append("")

    if not virtual:
        lines.append("⚠️  No v4l2loopback virtual cameras found.")
        lines.append("   Run: vidya loopback up")
        lines.append("")

    return "\n".join(lines)
