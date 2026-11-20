"""Check grid compositing and the native grid selector."""

from collections.abc import Callable

import numpy as np

from swiftvis import visualize
from swiftvis.viewer import GridBlendMode, ParticleView
from tests.render_data import draw_frame, point_data, read_counts


def test_grid_compositing(offscreen_view: Callable[..., ParticleView]) -> None:
    """
    Brighten underlying particle colours with additive grid lines.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    view = offscreen_view(
        point_data(), particle_type="stars", color_limits=(1, 100), cmap="viridis"
    )
    # Inspect composited pixels before post-processing can redistribute them.
    view.renderer.ppaa = "none"
    view.camera.local.position = (0, 3, 2)
    view.camera.world.forward = -view.camera.world.position
    assert view.grid_blend_mode is GridBlendMode.OFF
    off = draw_frame(view)[..., :3].copy()
    particle_pixels = read_counts(view.point_densities["stars"]) > 0

    view.set_grid_blend_mode("additive")
    additive = draw_frame(view)[..., :3].copy()
    assert np.any(additive[~particle_pixels] > off[~particle_pixels])
    assert np.any(additive[particle_pixels] > off[particle_pixels])
    assert np.all(additive[particle_pixels] >= off[particle_pixels])

    view.set_grid_blend_mode("normal")
    normal = draw_frame(view)[..., :3]
    assert np.any(normal[particle_pixels] < off[particle_pixels])

    view.set_grid_blend_mode("off")
    np.testing.assert_array_equal(draw_frame(view)[..., :3], off)


def test_native_grid_selector(gpu_device, headless_qt) -> None:
    """
    Apply native selections and synchronize programmatic grid updates.

    Parameters
    ----------
    gpu_device : wgpu.GPUDevice
        Device configured for native rendering.
    headless_qt : None
        Fixture selecting Qt's offscreen platform.
    """
    view = visualize(point_data(), particle_type="stars", start_loop=False)
    window = view.window
    assert window is not None
    view.canvas.set_update_mode("manual")
    try:
        selector = window.grid_blend_mode
        assert selector.currentText() == "Additive"
        assert view.grid_blend_mode is GridBlendMode.ADDITIVE
        selector.setCurrentIndex(selector.findText("Normal"))
        assert view.grid_blend_mode is GridBlendMode.NORMAL
        view.set_grid_blend_mode("off")
        assert selector.currentText() == "Off"
        assert not view.grid.visible
    finally:
        view.close()
        window.application.processEvents()
