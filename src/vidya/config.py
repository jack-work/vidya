"""Config management for vidya. Reads/writes ~/.config/vidya/config.toml."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import tomli_w

CONFIG_DIR = Path.home() / ".config" / "vidya"
CONFIG_PATH = CONFIG_DIR / "config.toml"

DEFAULTS: dict[str, dict[str, Any]] = {
    "camera": {
        "source": "/dev/video0",
        "output": "/dev/video10",
        "resolution": "1920x1080",
        "fps": 30,
    },
    "model": {
        "name": "mobilenetv3",
        "downsample_ratio": 0.25,
        "fp16": True,
    },
    "background": {
        "mode": "color",
        "color": "#00B140",
        "image": "",
        "blur_strength": 51,
    },
}

# Valid keys and their types for validation
VALID_KEYS: dict[str, type] = {
    "camera.source": str,
    "camera.output": str,
    "camera.resolution": str,
    "camera.fps": int,
    "model.name": str,
    "model.downsample_ratio": float,
    "model.fp16": bool,
    "background.mode": str,
    "background.color": str,
    "background.image": str,
    "background.blur_strength": int,
}


def _deep_copy(d: dict) -> dict:
    return {k: (v.copy() if isinstance(v, dict) else v) for k, v in d.items()}


def load() -> dict[str, dict[str, Any]]:
    """Load config from disk, falling back to defaults for missing keys."""
    cfg = _deep_copy(DEFAULTS)
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "rb") as f:
            on_disk = tomllib.load(f)
        for section, values in on_disk.items():
            if section in cfg and isinstance(values, dict):
                cfg[section].update(values)
    return cfg


def save(cfg: dict[str, dict[str, Any]]) -> None:
    """Write config to disk."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "wb") as f:
        tomli_w.dump(cfg, f)


def reset() -> dict[str, dict[str, Any]]:
    """Reset config to defaults and save."""
    cfg = _deep_copy(DEFAULTS)
    save(cfg)
    return cfg


def set_value(key: str, value: str) -> dict[str, dict[str, Any]]:
    """Set a dotted key (e.g. 'camera.source') to a value. Returns updated config."""
    if key not in VALID_KEYS:
        valid = ", ".join(sorted(VALID_KEYS))
        raise ValueError(f"Unknown key '{key}'. Valid keys: {valid}")

    cfg = load()
    section, field = key.split(".", 1)

    # Coerce value to the expected type
    expected_type = VALID_KEYS[key]
    if expected_type is bool:
        if value.lower() in ("true", "1", "yes"):
            coerced = True
        elif value.lower() in ("false", "0", "no"):
            coerced = False
        else:
            raise ValueError(f"'{key}' must be true/false, got '{value}'")
    elif expected_type is int:
        coerced = int(value)
    elif expected_type is float:
        coerced = float(value)
    else:
        coerced = value

    cfg[section][field] = coerced
    save(cfg)
    return cfg


def format_config(cfg: dict[str, dict[str, Any]]) -> str:
    """Format config for display."""
    lines = []
    for section, values in cfg.items():
        lines.append(f"[{section}]")
        for k, v in values.items():
            lines.append(f"  {k} = {v!r}")
        lines.append("")
    return "\n".join(lines)
