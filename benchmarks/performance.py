"""Measure particle preparation, cube scatter and offscreen WebGPU rendering."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from importlib.util import find_spec
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from typing import cast

import numpy as np
import wgpu
from rendercanvas.offscreen import RenderCanvas
from swiftsimio import SWIFTDataset, cosmo_array

from stuccoer import visualize
from stuccoer.data import render_arrays
from stuccoer.gpu import SPH_COMPUTE_FEATURE
from stuccoer.spatial import spatial_order
from stuccoer.viewer import ParticleView


def measure(name: str, action: Callable[[], object], repeats: int) -> None:
    """
    Warm up and print the median elapsed time for one action.

    Parameters
    ----------
    name : str
        Benchmark label.
    action : Callable
        Operation to time, including synchronization if needed.
    repeats : int
        Number of measured samples.
    """
    action()
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        action()
        samples.append(perf_counter() - start)
    print(f"{name:<38} {1e3 * median(samples):8.2f} ms", flush=True)


def dataset(count: int, seed: int) -> SWIFTDataset:
    """
    Build a reproducible synthetic halo centred near the origin.

    Parameters
    ----------
    count : int
        Number of particles.
    seed : int
        Random generator seed.

    Returns
    -------
    SWIFTDataset
        Synthetic source exposing the SWIFT particle group interface.
    """
    rng = np.random.default_rng(seed)
    return cast(
        SWIFTDataset,
        SimpleNamespace(
            gas=SimpleNamespace(
                coordinates=cosmo_array(
                    0.05 * rng.standard_normal((count, 3)),
                    "Mpc",
                    comoving=True,
                    scale_factor=0.8,
                    scale_exponent=1,
                ),
                smoothing_lengths=cosmo_array(
                    rng.uniform(0.02, 0.6, count),
                    "kpc",
                    comoving=True,
                    scale_factor=0.8,
                    scale_exponent=1,
                ),
                masses=rng.uniform(0.2, 7, count),
                temperatures=rng.lognormal(2, 1, count),
            )
        ),
    )


def benchmark_view(
    source: SWIFTDataset, repeats: int, *, fallback_render_mode: bool = False
) -> None:
    """
    Time startup, controls and complete moving-camera frames on a WebGPU adapter.

    Parameters
    ----------
    source : SWIFTDataset
        Synthetic particle source.
    repeats : int
        Number of measured samples per operation.
    fallback_render_mode : bool
        Force the raster-only SPH renderer.
    """
    adapters = wgpu.gpu.enumerate_adapters_sync()
    if not adapters:
        print("GPU benchmarks skipped (no WebGPU adapter).")
        return
    blend_adapters = [a for a in adapters if "float32-blendable" in a.features]
    sph = bool(blend_adapters)
    if sph:
        preferred = {"float32-blendable"}
        if not fallback_render_mode:
            preferred.add(SPH_COMPUTE_FEATURE)
        adapter = next(
            (a for a in blend_adapters if preferred <= a.features), blend_adapters[0]
        )
        wgpu.preconfigure_default_device(
            "stuccoer-performance", adapter=adapter, preferred_features=preferred
        )
    else:
        print("SPH benchmarks skipped (adapter lacks float32-blendable).")
        source = cast(
            SWIFTDataset,
            SimpleNamespace(
                gas=SimpleNamespace(coordinates=getattr(source, "gas").coordinates)
            ),
        )
    kwargs = dict(
        start_loop=False,
        grid=False,
        render_scale=1.0,
        fallback_render_mode=fallback_render_mode,
    )

    def open_view() -> tuple[ParticleView, RenderCanvas]:
        """
        Open a 1024 by 768 offscreen viewer without drawing a frame.

        Returns
        -------
        tuple
            Viewer and its canvas.
        """
        canvas = RenderCanvas(size=(1024, 768))
        return visualize(source, canvas=canvas, **kwargs), canvas

    def create_view() -> None:
        """Create and close an offscreen viewer."""
        view, _ = open_view()
        view.close()

    measure("Viewer creation (warm device)", create_view, repeats)
    view, canvas = open_view()
    mode = "points"
    if view.splats is not None:
        mode = "hybrid SPH" if view.splats.use_compute else "raster SPH"
    print(f"GPU: {view.renderer.device.adapter.info['device']} ({mode})", flush=True)
    try:
        canvas.draw()

        def move_and_draw() -> None:
            """Move the camera, draw, and complete the offscreen image readback."""
            view.camera.local.x += 0.02
            canvas.draw()

        if sph:
            for label, bounds in (("fixed", (1.0, 100.0)), ("auto", None)):
                view.set_colors(color_limits=bounds)
                measure(f"SPH frame, {label} limits", move_and_draw, repeats)

            position = view.camera.local.position.copy()
            view.camera.local.position = (
                position + view.selection["extent"] * view.camera.world.matrix[:3, 2]
            )
            view.set_colors(color_limits=(1.0, 100.0))
            measure("Distant SPH frame, fixed limits", move_and_draw, repeats)
            view.camera.local.position = position
            view.set_colors(color_limits=None)

            def recolor() -> None:
                """Alternate the current scalar field's colormap."""
                view.set_colors(cmap="magma" if view.cmap == "viridis" else "viridis")

            def change_field() -> None:
                """Switch between two cached scalar fields."""
                view.set_colors(
                    color_by="masses"
                    if view.color_by == "temperatures"
                    else "temperatures"
                )

            measure("Change SPH palette", recolor, repeats)
            change_field()
            measure("Switch cached SPH quantity", change_field, repeats)
            view.set_dot_mode(True)
        for label, bounds in (("fixed", (0.1, 100.0)), ("auto", None)):
            view.set_colors(color_limits=bounds)
            measure(f"Point frame, {label} limits", move_and_draw, repeats)
        measure("Point frame, stationary camera", canvas.draw, repeats)
    finally:
        view.close()


def main() -> None:
    """Run the synthetic benchmarks using command-line sample sizes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--particles", type=int, default=1_000_000)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--fallback-render-mode", action="store_true")
    args = parser.parse_args()
    if min(args.particles, args.repeats) < 1:
        parser.error("particle count and repeats must be positive")
    source = dataset(args.particles, 42)
    print(f"{args.particles:,} particles, {args.repeats} measured iterations")
    measure(
        "Physical geometry preparation",
        lambda: render_arrays(source, "gas", 3.794734),
        args.repeats,
    )
    positions, _ = render_arrays(source, "gas", 3.794734)
    measure("Morton particle ordering", lambda: spatial_order(positions), args.repeats)
    if find_spec("PySide6") is None:
        print("Cube scatter benchmarks skipped (PySide6 is unavailable).")
    else:
        from stuccoer.scatter import scatter_data

        gas = getattr(source, "gas")
        for half_width in (5.0, 500.0):
            bounds = np.full(3, -half_width), np.full(3, half_width)
            measure(
                f"Cube scatter (half-width {half_width:g} kpc)",
                lambda: scatter_data(
                    positions, bounds, gas.masses, gas.temperatures, True, True
                ),
                args.repeats,
            )
    if not args.cpu_only:
        benchmark_view(
            source, args.repeats, fallback_render_mode=args.fallback_render_mode
        )


if __name__ == "__main__":
    main()
