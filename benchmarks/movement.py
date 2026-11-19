"""Measure native Qt frame pacing while the fly controller moves the camera."""

from __future__ import annotations

import argparse
from time import perf_counter
from types import SimpleNamespace
from typing import cast

import numpy as np
import wgpu
from swiftsimio import SWIFTDataset

from benchmarks.performance import dataset
from swiftvis import visualize
from swiftvis.gpu import SPH_COMPUTE_FEATURE
from swiftvis.viewer import validate_sph_near_radius


def main() -> None:
    """Benchmark sustained keyboard movement using the native Qt event loop."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=1_000_000)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--mode", choices=("sph", "points"), default="sph")
    parser.add_argument("--auto-range", action="store_true")
    parser.add_argument("--render-scale", type=float, default=0.5)
    parser.add_argument("--key", choices=("w", "a", "s", "d"), default="d")
    parser.add_argument("--movement-speed", type=float, default=3.0, metavar="KPC/S")
    parser.add_argument(
        "--sph-near-radius",
        type=float,
        metavar="KPC",
        help="fixed SPH radius (adaptive by default, zero uses all points)",
    )
    parser.add_argument("--experimental-sph-compute", action="store_true")
    args = parser.parse_args()
    if args.particles <= 0 or not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("particle count and duration must be positive")
    if not 0.1 <= args.render_scale <= 1:
        parser.error("render scale must be between 0.1 and 1")
    if not np.isfinite(args.movement_speed) or args.movement_speed <= 0:
        parser.error("movement speed must be finite and positive")
    try:
        validate_sph_near_radius(args.sph_near_radius)
    except ValueError as error:
        parser.error(str(error))
    if args.mode == "points" and (
        args.sph_near_radius is not None or args.experimental_sph_compute
    ):
        parser.error("the SPH radius and compute options require --mode sph")

    from PySide6.QtCore import QTimer

    source = dataset(args.particles, 42)
    adapters = wgpu.gpu.enumerate_adapters_sync()
    if not adapters:
        parser.exit(1, "Movement benchmark requires a WebGPU adapter.\n")
    if args.mode == "sph":
        blend_adapters = [
            adapter for adapter in adapters if "float32-blendable" in adapter.features
        ]
        if not blend_adapters:
            parser.exit(1, "SPH requires a WebGPU adapter with float32-blendable.\n")
        preferred = {"float32-blendable"}
        adapter = None
        if args.experimental_sph_compute:
            preferred.add(SPH_COMPUTE_FEATURE)
            adapter = next(
                (device for device in blend_adapters if preferred <= device.features),
                blend_adapters[0],
            )
        wgpu.preconfigure_default_device(
            "swiftvis-movement", adapter=adapter, preferred_features=preferred
        )
    else:
        source = cast(
            SWIFTDataset,
            SimpleNamespace(
                gas=SimpleNamespace(coordinates=getattr(source, "gas").coordinates)
            ),
        )
    view = visualize(
        source,
        start_loop=False,
        render_scale=args.render_scale,
        movement_speed=args.movement_speed,
        sph_near_radius=args.sph_near_radius,
        experimental_sph_compute=args.experimental_sph_compute,
    )
    window = view.window
    assert window is not None
    window.resize(1024, 768)
    view.set_colors(color_limits=(1.0, 100.0))
    position = view.camera.local.position.copy()
    frames: list[float] = []
    moving = False

    def before_draw(event: dict) -> None:
        """
        Record scheduled draw times during the movement interval.

        Parameters
        ----------
        event : dict
            Canvas event emitted immediately before drawing.
        """
        if moving:
            frames.append(perf_counter())

    def start() -> None:
        """Begin holding the movement key after warming up the first frames."""
        nonlocal moving
        if args.auto_range:
            view.set_colors(color_limits=None)
        moving = True
        view.canvas.submit_event(
            dict(event_type="key_down", key=args.key, modifiers=())
        )
        QTimer.singleShot(round(args.seconds * 1000), stop)

    def stop() -> None:
        """End the measurement and leave the Qt event loop."""
        nonlocal moving
        moving = False
        view.canvas.submit_event(dict(event_type="key_up", key=args.key, modifiers=()))
        window.application.quit()

    try:
        view.canvas.add_event_handler(before_draw, "before_draw")
        QTimer.singleShot(800, start)
        window.application.exec()
        if len(frames) < 2 or np.array_equal(position, view.camera.local.position):
            raise RuntimeError("Did not record enough moving-camera frames")
        intervals = 1e3 * np.diff(frames)
        median, p95 = np.percentile(intervals, (50, 95))
        device_name = view.renderer.device.adapter.info["device"]
        limits = "auto" if args.auto_range else "fixed"
        backend = "points"
        if view.splats is not None:
            backend = "hybrid SPH" if view.splats.use_compute else "raster SPH"
            radius = args.sph_near_radius
            backend += f", fixed {radius:g} kpc" if radius is not None else ", adaptive"
        print(
            f"{device_name}, {args.particles:,} particles, {backend}, {limits} limits, "
            f"{args.render_scale:.0%} render scale, "
            f"holding {args.key.upper()} at {args.movement_speed:g} kpc/s"
        )
        print(
            f"{len(frames)} frames, {1e3 / intervals.mean():.1f} FPS, "
            f"frame interval p50 {median:.2f} ms, p95 {p95:.2f} ms, "
            f"max {np.max(intervals):.2f} ms"
        )
        print(
            f"Intervals over 33.3 ms {np.mean(intervals > 1e3 / 30):.1%}, "
            f"over 250 ms {np.mean(intervals > 250):.1%}"
        )
    finally:
        view.close()


if __name__ == "__main__":
    main()
