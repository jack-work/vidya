"""Core pipeline: webcam capture → RVM inference → virtual camera output."""

from __future__ import annotations

import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import os

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np
import torch

DATA_DIR = Path.home() / ".local" / "share" / "vidya"
MODEL_DIR = DATA_DIR / "models"


class ThreadedCapture:
    """Continuously grabs frames from a webcam in a background thread.

    The main loop always gets the latest frame without blocking on I/O.
    """

    def __init__(self, cap: cv2.VideoCapture):
        self.cap = cap
        self._frame: np.ndarray | None = None
        self._ret = False
        self._lock = threading.Lock()
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ret, frame = self.cap.read()
            with self._lock:
                self._ret = ret
                self._frame = frame

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._lock:
            if self._frame is None:
                return False, None
            return self._ret, self._frame.copy()

    def stop(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)


def parse_color(color: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' or 'R,G,B' to (R, G, B)."""
    color = color.strip()
    if color.startswith("#") and len(color) == 7:
        r = int(color[1:3], 16)
        g = int(color[3:5], 16)
        b = int(color[5:7], 16)
        return r, g, b
    parts = color.split(",")
    if len(parts) == 3:
        return int(parts[0]), int(parts[1]), int(parts[2])
    raise ValueError(f"Invalid color '{color}'. Use '#RRGGBB' or 'R,G,B'.")


def load_model(name: str, device: torch.device) -> Any:
    """Load RVM model via TorchHub."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Set torch hub cache to our data dir
    torch.hub.set_dir(str(DATA_DIR))

    model = torch.hub.load("PeterL1n/RobustVideoMatting", name, trust_repo=True)
    model = model.to(device).eval()
    return model


def make_background_tensor(
    width: int, height: int, cfg: dict[str, Any], device: torch.device, dtype: torch.dtype,
) -> torch.Tensor:
    """Build the background tensor (3, H, W) on device."""
    mode = cfg.get("mode", "color")
    if mode == "image":
        img_path = cfg.get("image", "")
        if img_path and Path(img_path).exists():
            bg = cv2.imread(img_path)
            bg = cv2.resize(bg, (width, height))
            bg = cv2.cvtColor(bg, cv2.COLOR_BGR2RGB)
        else:
            raise FileNotFoundError(f"Background image not found: {img_path}")
    else:
        r, g, b = parse_color(cfg.get("color", "#00B140"))
        bg = np.zeros((height, width, 3), dtype=np.uint8)
        bg[:, :] = (r, g, b)

    return (
        torch.from_numpy(bg).permute(2, 0, 1).unsqueeze(0).to(dtype).div(255).to(device)
    )


def run(cfg: dict[str, dict[str, Any]], preview: bool = False) -> None:
    """Run the capture → inference → output loop."""
    cam_cfg = cfg["camera"]
    model_cfg = cfg["model"]
    bg_cfg = cfg["background"]

    source = cam_cfg["source"]
    output = cam_cfg["output"]
    width, height = (int(x) for x in cam_cfg["resolution"].split("x"))
    fps = int(cam_cfg["fps"])

    # Device setup
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("⚠️  No CUDA GPU found — running on CPU (will be slow)")

    use_fp16 = model_cfg["fp16"] and device.type == "cuda"
    dtype = torch.float16 if use_fp16 else torch.float32

    # Load model
    model_name = model_cfg["name"]
    print(f"Loading model: {model_name} ({'fp16' if use_fp16 else 'fp32'})")
    model = load_model(model_name, device)
    if use_fp16:
        model = model.half()

    # Open webcam
    print(f"Opening webcam: {source}")
    cap = cv2.VideoCapture(source, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    if not cap.isOpened():
        print(f"ERROR: Could not open {source}")
        _print_device_help(source)
        sys.exit(1)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Webcam opened: {actual_w}x{actual_h} @ {actual_fps:.0f} fps")

    # If webcam gave us a different resolution, use that
    if actual_w != width or actual_h != height:
        print(f"⚠️  Requested {width}x{height} but got {actual_w}x{actual_h} — will resize")

    # Build background
    bg_mode = bg_cfg.get("mode", "color")
    bg_tensor = None
    if bg_mode != "blur":
        bg_tensor = make_background_tensor(width, height, bg_cfg, device, dtype)

    blur_k = int(bg_cfg.get("blur_strength", 51))
    if blur_k % 2 == 0:
        blur_k += 1  # kernel must be odd

    # Open virtual camera
    import pyvirtualcam

    print(f"Opening virtual camera: {output}")
    try:
        vcam = pyvirtualcam.Camera(
            width=width, height=height, fps=fps,
            device=output, fmt=pyvirtualcam.PixelFormat.RGB,
        )
    except Exception as e:
        print(f"ERROR: Could not open virtual camera {output}: {e}")
        print("Make sure v4l2loopback is loaded:")
        print("  vidya loopback up")
        cap.release()
        sys.exit(1)

    print(f"Virtual camera opened: {vcam.device}")
    print()
    print(f"{'=' * 50}")
    print(f"  vidya running")
    print(f"  {source} → RVM ({model_name}) → {vcam.device}")
    print(f"  {width}x{height} @ {fps} fps | bg: {bg_mode}")
    print(f"{'=' * 50}")
    print(f"  Press Ctrl+C to stop")
    print()

    # Start threaded capture
    threaded = ThreadedCapture(cap)
    time.sleep(0.2)  # let capture thread warm up

    # Inference loop
    rec = [None] * 4
    downsample_ratio = float(model_cfg["downsample_ratio"])
    frame_count = 0
    fps_count = 0
    fps_start = time.time()
    running = True

    def _on_signal(sig: int, frame: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    try:
        with torch.no_grad():
            while running:
                ret, frame = threaded.read()
                if not ret or frame is None:
                    time.sleep(0.005)
                    continue

                # Resize if needed
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                # BGR → RGB, HWC → BCHW, normalize to 0–1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                src = (
                    torch.from_numpy(rgb)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(dtype)
                    .div(255)
                    .to(device)
                )

                # RVM inference
                fgr, pha, *rec = model(src, *rec, downsample_ratio)

                # Composite
                if bg_mode == "blur":
                    # Blur compositing on CPU (needs original frame)
                    alpha_np = pha[0, 0].cpu().numpy()
                    blurred = cv2.GaussianBlur(frame, (blur_k, blur_k), 0)
                    blurred_rgb = cv2.cvtColor(blurred, cv2.COLOR_BGR2RGB)
                    a3 = np.stack([alpha_np] * 3, axis=-1)
                    out = (rgb.astype(np.float32) * a3 + blurred_rgb.astype(np.float32) * (1 - a3))
                    out = out.astype(np.uint8)
                else:
                    # GPU compositing
                    src_f = src.float() if use_fp16 else src
                    pha_f = pha.float() if use_fp16 else pha
                    bg_f = bg_tensor.float() if use_fp16 else bg_tensor
                    composite = src_f * pha_f + bg_f * (1 - pha_f)
                    out = (composite[0].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

                # Send to virtual camera (RGB)
                vcam.send(out)

                # Preview
                if preview:
                    alpha_vis = (pha[0, 0].cpu().numpy() * 255).astype(np.uint8)
                    alpha_bgr = cv2.cvtColor(alpha_vis, cv2.COLOR_GRAY2BGR)
                    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
                    combined = np.hstack([frame, out_bgr, alpha_bgr])
                    scale = min(1.0, 1920 / combined.shape[1])
                    if scale < 1.0:
                        combined = cv2.resize(combined, None, fx=scale, fy=scale)
                    cv2.imshow("vidya: original | output | alpha", combined)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                # FPS reporting
                frame_count += 1
                fps_count += 1
                now = time.time()
                if now - fps_start >= 2.0:
                    current_fps = fps_count / (now - fps_start)
                    print(f"\r  {current_fps:.1f} fps", end="", flush=True)
                    fps_count = 0
                    fps_start = now

    finally:
        elapsed = time.time() - fps_start + (fps_start - fps_start)  # avoid div/0
        total_elapsed = frame_count / max(frame_count, 1)  # placeholder
        print(f"\n\nProcessed {frame_count} frames")
        threaded.stop()
        cap.release()
        vcam.close()
        if preview:
            cv2.destroyAllWindows()


def _print_device_help(source: str) -> None:
    """Print help when a webcam can't be opened."""
    import subprocess
    from pathlib import Path

    if not Path(source).exists():
        print(f"Device {source} does not exist.")
        print("Run 'vidya cameras' to see available devices.")
        return

    try:
        result = subprocess.run(
            ["fuser", "-v", source], capture_output=True, text=True, timeout=5,
        )
        if result.stderr.strip():
            print(f"Device is in use by:\n{result.stderr.strip()}")
            print("Release the webcam in the other application first.")
            return
    except Exception:
        pass

    print("Check that you have permission to access the device:")
    print(f"  ls -la {source}")
    print("  vidya cameras")
