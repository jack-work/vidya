"""vidya CLI — real-time background removal for webcam livestreaming."""

from __future__ import annotations

import click

from vidya import cameras as cam_mod
from vidya import config as cfg_mod


@click.group()
def main() -> None:
    """Real-time background removal for webcam livestreaming."""


# ── cameras ──────────────────────────────────────────────────────────────────


@main.command()
def cameras() -> None:
    """Discover available cameras and virtual devices."""
    cams = cam_mod.list_cameras()
    click.echo(cam_mod.format_cameras(cams))


# ── config ───────────────────────────────────────────────────────────────────


@main.group()
def config() -> None:
    """View and edit configuration."""


@config.command("show")
def config_show() -> None:
    """Print current configuration."""
    cfg = cfg_mod.load()
    click.echo(cfg_mod.format_config(cfg))
    click.echo(f"Config file: {cfg_mod.CONFIG_PATH}")


@config.command("set")
@click.argument("key")
@click.argument("value")
def config_set(key: str, value: str) -> None:
    """Set a config value (e.g. vidya config set camera.source /dev/video0)."""
    try:
        cfg = cfg_mod.set_value(key, value)
    except ValueError as e:
        raise click.ClickException(str(e))
    click.echo(f"Set {key} = {value!r}")
    click.echo()
    click.echo(cfg_mod.format_config(cfg))


@config.command("reset")
def config_reset() -> None:
    """Reset configuration to defaults."""
    cfg = cfg_mod.reset()
    click.echo("Config reset to defaults.")
    click.echo()
    click.echo(cfg_mod.format_config(cfg))


@config.command("path")
def config_path() -> None:
    """Print the config file path."""
    click.echo(cfg_mod.CONFIG_PATH)


# ── loopback ─────────────────────────────────────────────────────────────────


@main.group()
def loopback() -> None:
    """Manage the v4l2loopback virtual camera device."""


def _loopback_device_nr(cfg: dict) -> str:
    """Extract device number from output path like /dev/video10 → '10'."""
    output = cfg["camera"]["output"]
    return output.replace("/dev/video", "")


@loopback.command("up")
def loopback_up() -> None:
    """Load v4l2loopback and create the virtual camera device."""
    import subprocess
    import sys

    cfg = cfg_mod.load()
    nr = _loopback_device_nr(cfg)
    output = cfg["camera"]["output"]

    # Check if already loaded
    result = subprocess.run(["lsmod"], capture_output=True, text=True, timeout=5)
    if "v4l2loopback" in result.stdout:
        from pathlib import Path

        if Path(output).exists():
            click.echo(f"✓ v4l2loopback already loaded, {output} exists")
            return
        click.echo("v4l2loopback loaded but device missing — reloading...")
        subprocess.run(["sudo", "modprobe", "-r", "v4l2loopback"], timeout=10)

    click.echo(f"Loading v4l2loopback (device {output})...")
    ret = subprocess.run(
        [
            "sudo", "modprobe", "v4l2loopback",
            f"devices=1",
            f"video_nr={nr}",
            f"card_label=VidyaCam",
            "exclusive_caps=1",
        ],
        timeout=30,
    )
    if ret.returncode != 0:
        click.echo("Failed to load v4l2loopback.")
        sys.exit(1)

    click.echo(f"✓ Virtual camera ready at {output}")


@loopback.command("down")
def loopback_down() -> None:
    """Unload v4l2loopback and remove the virtual camera device."""
    import subprocess
    import sys

    result = subprocess.run(["lsmod"], capture_output=True, text=True, timeout=5)
    if "v4l2loopback" not in result.stdout:
        click.echo("v4l2loopback is not loaded.")
        return

    click.echo("Unloading v4l2loopback...")
    ret = subprocess.run(["sudo", "modprobe", "-r", "v4l2loopback"], timeout=10)
    if ret.returncode != 0:
        click.echo("Failed to unload. Is a process still using the virtual camera?")
        sys.exit(1)

    click.echo("✓ v4l2loopback unloaded")


@loopback.command("status")
def loopback_status() -> None:
    """Check whether the virtual camera device exists."""
    import subprocess
    from pathlib import Path

    cfg = cfg_mod.load()
    output = cfg["camera"]["output"]

    result = subprocess.run(["lsmod"], capture_output=True, text=True, timeout=5)
    loaded = "v4l2loopback" in result.stdout
    exists = Path(output).exists()

    if loaded and exists:
        click.echo(f"✓ v4l2loopback loaded, {output} exists")
    elif loaded and not exists:
        click.echo(f"⚠ v4l2loopback loaded but {output} does not exist")
        click.echo(f"  Try: vidya loopback down && vidya loopback up")
    else:
        click.echo(f"✗ v4l2loopback not loaded")
        click.echo(f"  Run: vidya loopback up")


# ── setup ────────────────────────────────────────────────────────────────────


@main.command()
def setup() -> None:
    """Download the RVM model and verify system dependencies."""
    import subprocess
    import sys

    from vidya.pipeline import DATA_DIR, MODEL_DIR

    cfg = cfg_mod.load()
    model_name = cfg["model"]["name"]

    # Check v4l2loopback
    click.echo("Checking v4l2loopback...")
    try:
        result = subprocess.run(
            ["lsmod"], capture_output=True, text=True, timeout=5,
        )
        if "v4l2loopback" in result.stdout:
            click.echo("  ✓ v4l2loopback module loaded")
        else:
            click.echo("  ✗ v4l2loopback not loaded")
            click.echo("    Run: vidya loopback up")
    except Exception:
        click.echo("  ? Could not check kernel modules")

    # Check v4l2-ctl
    click.echo("Checking v4l2-ctl...")
    try:
        subprocess.run(["v4l2-ctl", "--version"], capture_output=True, timeout=5)
        click.echo("  ✓ v4l2-ctl available")
    except FileNotFoundError:
        click.echo("  ✗ v4l2-ctl not found")
        click.echo("    Install: sudo apt install v4l-utils")

    # Check CUDA
    click.echo("Checking CUDA...")
    try:
        import torch

        if torch.cuda.is_available():
            click.echo(f"  ✓ CUDA available: {torch.cuda.get_device_name(0)}")
        else:
            click.echo("  ⚠ No CUDA GPU — will run on CPU (slow)")
    except ImportError:
        click.echo("  ✗ PyTorch not installed")
        sys.exit(1)

    # Download model
    click.echo(f"Downloading model: {model_name}...")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from vidya.pipeline import load_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        load_model(model_name, device)
        click.echo(f"  ✓ Model ready: {model_name}")
    except Exception as e:
        click.echo(f"  ✗ Failed to download model: {e}")
        sys.exit(1)

    click.echo()
    click.echo("Setup complete. Run 'vidya run' to start.")


# ── run ──────────────────────────────────────────────────────────────────────


@main.command()
@click.option("--preview", is_flag=True, help="Show a preview window")
@click.option("--source", default=None, help="Override camera.source")
@click.option("--output", default=None, help="Override camera.output")
@click.option("--resolution", default=None, help="Override camera.resolution")
@click.option("--bg-mode", default=None, type=click.Choice(["color", "image", "blur"]), help="Override background.mode")
@click.option("--bg-color", default=None, help="Override background.color")
@click.option("--bg-image", default=None, help="Override background.image")
def run(
    preview: bool,
    source: str | None,
    output: str | None,
    resolution: str | None,
    bg_mode: str | None,
    bg_color: str | None,
    bg_image: str | None,
) -> None:
    """Start the background removal pipeline."""
    cfg = cfg_mod.load()

    # Apply CLI overrides
    if source is not None:
        cfg["camera"]["source"] = source
    if output is not None:
        cfg["camera"]["output"] = output
    if resolution is not None:
        cfg["camera"]["resolution"] = resolution
    if bg_mode is not None:
        cfg["background"]["mode"] = bg_mode
    if bg_color is not None:
        cfg["background"]["color"] = bg_color
    if bg_image is not None:
        cfg["background"]["mode"] = "image"
        cfg["background"]["image"] = bg_image

    from vidya.pipeline import run as run_pipeline

    run_pipeline(cfg, preview=preview)
