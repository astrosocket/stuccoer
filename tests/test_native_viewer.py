"""Native viewer controls and asynchronous selection updates."""

import numpy as np
import pytest

from swiftvis import visualize
from swiftvis.point_density import DENSITY_UNITS, NUMBER_DENSITY
from tests.render_data import sph_data, wait_for_window

pytestmark = pytest.mark.usefixtures("sph_device", "headless_qt")


def test_native_gas_controls_switch_renderers_and_restore_mapping() -> None:
    """Switch through the Qt dot toggle and restore the previous SPH controls."""
    view = visualize(sph_data(), start_loop=False, grid=False, cmap="viridis")
    window = view.window
    assert window is not None
    view.canvas.set_update_mode("ondemand")
    try:
        window.gas_dots.setChecked(True)
        density = view.point_densities["gas"]
        wait_for_window(
            view,
            lambda: density.histogram_counts is not None
            and bool(density.histogram_counts.sum()),
        )
        assert window.quantity.currentData() == NUMBER_DENSITY
        assert not window.quantity.isEnabled()
        assert window.logarithmic.isChecked() and not window.logarithmic.isEnabled()
        assert window.range_label.text() == DENSITY_UNITS
        assert window.histogram.isVisible()

        window.colormap.setCurrentText("magma")
        assert view.cmap == "magma"
        window.gas_dots.setChecked(False)
        assert window.quantity.currentData() == "temperatures"
        assert window.quantity.isEnabled() and window.logarithmic.isEnabled()
        assert window.colormap.currentText() == "viridis"
        window.gas_dots.setChecked(True)
        assert window.colormap.currentText() == "magma"
    finally:
        view.close()
        window.application.processEvents()


def test_native_scope_error_keeps_selection_and_allows_retry() -> None:
    """Keep the rendered halo after a failed scope change and accept a corrected cell."""
    halo, cell = sph_data(), sph_data(lengths=[1, -1])
    view = visualize(
        halo,
        start_loop=False,
        grid=False,
        particle_selections={"halo": halo, "cell": cell},
    )
    window = view.window
    assert window is not None
    view.canvas.set_update_mode("ondemand")
    try:
        geometry = view.points.geometry
        window.scope_pill.buttons[True].click()
        wait_for_window(view, lambda: not window.read_pending)
        assert view.galaxy is halo and view.points.geometry is geometry
        assert window.scope_pill.buttons[False].isChecked()
        assert window.scope_pill.isEnabled()
        assert "smoothing lengths" in window.status.text()

        getattr(cell, "gas").smoothing_lengths[1] = 1
        window.scope_pill.buttons[True].click()
        wait_for_window(view, lambda: not window.read_pending)
        assert view.galaxy is cell and view.points.geometry is not geometry
        assert window.scope_pill.buttons[True].isChecked()
    finally:
        view.close()
        window.application.processEvents()


def test_native_cube_scatter_keeps_particle_units() -> None:
    """Use physical particle units and refresh cube scatter on selection edits."""
    data = sph_data(positions=[[0, 0, 0], [2, 0, 0]])
    view = visualize(data, projection="sum", start_loop=False, grid=False)
    window = view.window
    scatter = view.scatter_widget
    assert window is not None and scatter is not None
    view.canvas.set_update_mode("ondemand")
    try:
        axes = scatter.axes
        axes["x"].setCurrentIndex(axes["x"].findData("masses"))
        axes["y"].setCurrentIndex(axes["y"].findData("temperatures"))
        view.cube_tool.add_cube(np.zeros(3), 1)
        wait_for_window(
            view, lambda: scatter.data is not None and scatter.data["count"] == 1
        )
        assert scatter.units == ("Msun", "K")
        assert view.load_quantity("masses")[1] == "(Msun) / kpc**2"
        view.cube_tool.set_cube(np.zeros(3), 5)
        wait_for_window(
            view, lambda: scatter.data is not None and scatter.data["count"] == 2
        )
        view.cube_tool.clear()
        assert scatter.data is None and not scatter.isVisible()
    finally:
        view.close()
        window.application.processEvents()
