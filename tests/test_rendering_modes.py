"""Exercise SPH and point rendering for gas with and without smoothing lengths."""

import subprocess
import sys
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import wgpu
from rendercanvas.offscreen import RenderCanvas
from swiftsimio import SWIFTDataset, cosmo_array

from stuccoer import visualize
from stuccoer.data import render_arrays
from stuccoer.point_density import NUMBER_DENSITY, PointDensity
from tests.render_data import wait_for_window


def gas_data(smoothing_lengths: list[float] | None) -> SWIFTDataset:
    """
    Build a gas selection in physical kpc.

    Parameters
    ----------
    smoothing_lengths : list of float or None
        Physical smoothing lengths, or None to omit the field.

    Returns
    -------
    SWIFTDataset
        A synthetic gas group with coordinates and optional SPH inputs.
    """
    gas = SimpleNamespace(
        coordinates=cosmo_array(
            [[-0.5, 0, 0], [0.5, 0, 0]],
            "kpc",
            comoving=False,
            scale_factor=1,
            scale_exponent=0,
        )
    )
    if smoothing_lengths is not None:
        setattr(
            gas,
            "smoothing_lengths",
            cosmo_array(
                smoothing_lengths,
                "kpc",
                comoving=False,
                scale_factor=1,
                scale_exponent=0,
            ),
        )
        setattr(
            gas,
            "masses",
            cosmo_array(
                [1, 2], "Msun", comoving=False, scale_factor=1, scale_exponent=0
            ),
        )
    return cast(SWIFTDataset, SimpleNamespace(gas=gas))


@pytest.mark.parametrize("max_smoothing_length", [None, 1.0])
@pytest.mark.parametrize(
    "lengths", [[0.5, 0.0], [0.5, float("nan")], [0.5, float("inf")], [0.5]]
)
def test_invalid_smoothing_lengths_raise(
    lengths: list[float], max_smoothing_length: float | None
) -> None:
    """
    Reject malformed smoothing lengths before initializing a renderer.

    Parameters
    ----------
    lengths : list of float
        Present smoothing lengths with invalid values or shape.
    max_smoothing_length : float or None
        Optional physical cap on the smoothing lengths.
    """
    with pytest.raises(ValueError, match="Gas smoothing lengths"):
        render_arrays(
            gas_data(lengths),
            "gas",
            3.794734,
            max_smoothing_length=max_smoothing_length,
        )


def test_gas_without_smoothing_lengths_needs_no_optional_gpu_feature() -> None:
    """Render coordinates-only gas on a fresh device using point counts."""
    if not wgpu.gpu.enumerate_adapters_sync():
        pytest.skip("No WebGPU adapter")
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import numpy as np
from types import SimpleNamespace
from rendercanvas.offscreen import RenderCanvas
from swiftsimio import cosmo_array
from stuccoer import visualize

gas = SimpleNamespace(coordinates=cosmo_array(
    [[-0.5, 0, 0], [0.5, 0, 0]], "kpc",
    comoving=False, scale_factor=1, scale_exponent=0,
))
canvas = RenderCanvas(size=(64, 64))
view = visualize(SimpleNamespace(gas=gas), canvas=canvas, start_loop=False, grid=False)
try:
    density = view.point_densities["gas"]
    assert "float32-blendable" not in density.device.features
    assert view.splats is None and view.active_projection is density
    assert np.asarray(canvas.draw())[..., :3].max() > 0
    assert density.particle_count == 2
    assert density.histogram_counts[512] == density.histogram_counts.sum() == 2
    view.set_colors(color_limits=(0.1, 10))
    view.set_point_size("gas", 5)
    canvas.draw()
    view.set_colors(color_limits=None)
    canvas.draw()
    np.testing.assert_allclose(view.value_range, 1.0 / (np.pi * 2.5**2), rtol=1e-6)
    assert density.histogram_counts[512] == density.histogram_counts.sum() > 2
finally:
    view.close()
""",
        ],
        check=True,
    )


@pytest.mark.usefixtures("sph_device")
@pytest.mark.parametrize("start_in_cell", [False, True])
def test_mixed_scopes_restore_renderer_and_palette(start_in_cell: bool) -> None:
    """
    Switch between SPH gas and coordinates-only gas in either direction.

    Parameters
    ----------
    start_in_cell : bool
        Whether to start with the scope that has no smoothing lengths.
    """
    halo = gas_data([0.1, 0.2])
    cell = gas_data(None)
    gas = getattr(halo, "gas")
    before = gas.smoothing_lengths.copy()
    canvas = RenderCanvas(size=(64, 64))
    view = visualize(
        cell if start_in_cell else halo,
        particle_selections={"halo": halo, "cell": cell},
        max_smoothing_length=0.15,
        canvas=canvas,
        start_loop=False,
        grid=False,
    )
    try:
        view.set_all_cells(False)
        sizes = view.selections[False]["sizes"]
        assert sizes is not None
        np.testing.assert_allclose(sizes, np.array([0.1, 0.15]) * view.size_scale)
        assert view.active_projection is view.splats
        assert view.color_by == "masses"
        view.set_colors(color_limits=None)
        canvas.draw()
        value_range = view.value_range
        view.set_colors(cmap="viridis")
        canvas.draw()
        assert view.value_range == value_range
        view.set_all_cells(True)
        assert view.color_by == NUMBER_DENSITY
        assert isinstance(view.active_projection, PointDensity)
        view.set_colors(cmap="magma", color_limits=(0.1, 10))
        assert np.asarray(canvas.draw())[..., :3].max() > 0
        view.set_all_cells(False)
        assert view.cmap == "viridis"
        assert view.active_projection is view.splats
        view.set_all_cells(True)
        assert view.cmap == "magma"
        assert view.value_range == (0.1, 10)
        np.testing.assert_array_equal(gas.smoothing_lengths, before)
        assert not hasattr(getattr(cell, "gas"), "smoothing_lengths")
    finally:
        view.close()


@pytest.mark.usefixtures("gpu_device", "headless_qt")
def test_native_point_statistics_update_without_blocking_readback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Publish initial and updated point statistics through the Qt event loop.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to reject blocking GPU reads.
    """
    view = visualize(gas_data(None), start_loop=False, grid=False)
    window = view.window
    assert window is not None
    view.canvas.set_update_mode("ondemand")
    density = view.point_densities["gas"]

    def reject_readback(*_, **__) -> None:
        """Fail if a native draw attempts to read GPU statistics synchronously."""
        raise AssertionError("Native drawing used a synchronous GPU readback")

    try:
        monkeypatch.setattr(density.device.queue, "read_buffer", reject_readback)
        wait_for_window(view, lambda: NUMBER_DENSITY in view.color_limits)
        assert density.histogram_counts[512] == 2

        view.set_colors(color_limits=(0.1, 10))
        view.set_point_size("gas", 5)
        wait_for_window(view, lambda: density.histogram_counts[512] > 2)
        assert view.value_range == (0.1, 10)

        view.set_colors(color_limits=None)
        wait_for_window(
            view, lambda: np.allclose(view.value_range, 1 / (np.pi * 2.5**2))
        )
        assert NUMBER_DENSITY not in view.color_limits
    finally:
        view.close()
