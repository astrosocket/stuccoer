"""Native viewer controls and asynchronous selection updates."""

from functools import partial
from unittest.mock import Mock

import numpy as np
import pytest

from swiftvis import visualize
from swiftvis.point_density import DENSITY_UNITS, NUMBER_DENSITY
from swiftvis.sph_quality import AdaptiveSphRadius, SphRampSettings
from tests.render_data import point_data, sph_data, wait_for_window

pytestmark = pytest.mark.usefixtures("sph_device", "headless_qt")


@pytest.mark.parametrize("debug", [False, True])
def test_native_debug_overlay(monkeypatch: pytest.MonkeyPatch, debug: bool) -> None:
    """
    Toggle diagnostics with F3 and report culling and camera position.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture supplying a deterministic frame clock.
    debug : bool
        Whether to start with diagnostics visible.
    """
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    now = 0.0
    monkeypatch.setattr("swiftvis.viewer.perf_counter", lambda: now)
    view = visualize(
        sph_data(positions=[[-1, 0, 0], [2, 0, 0]]),
        start_loop=False,
        grid=False,
        render_scale=0.2,
        sph_near_radius=10,
        debug=debug,
    )
    window = view.window
    assert window is not None
    view.canvas.set_update_mode("manual")
    try:
        window.activateWindow()
        window.application.processEvents()
        panel, label = window.debug_panel, window.debug_readout
        assert panel.isVisible() == debug
        if not debug:
            QTest.keyClick(window.canvas, Qt.Key.Key_F3)
            assert panel.isVisible()
        view.canvas.force_draw()
        assert "10 kpc" in label.text()
        assert "2 / 2" in label.text()
        x, y, z = view.camera.world.position
        assert f"X {x:.6g} kpc" in label.text()
        assert f"Y {y:.6g} kpc" in label.text()
        assert f"Z {z:.6g} kpc" in label.text()

        view.set_layer("stars", True, positions=np.zeros((1, 3), dtype=np.float32))
        now += 0.25
        view.canvas.force_draw()
        assert "4.0 FPS  (250.0 ms)" in label.text()
        assert "3 / 3" in label.text()

        view.camera.local.position = (1000.25, -125.5, 2.125)
        view.set_sph_near_radius(0)
        now += 0.25
        view.canvas.force_draw()
        assert " 0 kpc" in label.text()
        assert "0 / 3" in label.text()
        assert "X 1000.25 kpc" in label.text()
        assert "Y -125.5 kpc" in label.text()
        assert "Z 2.125 kpc" in label.text()

        view.set_gas_visible(False)
        window.resize(window.width() + 100, window.height())
        window.application.processEvents()
        now += 0.25
        view.canvas.force_draw()
        assert "SPH cull radius      —" in label.text()
        assert "0 / 1" in label.text()
        width, height = view.renderer.physical_size
        assert f"{int(width)} × {int(height)} px" in label.text()
        assert panel.y() == window.canvas.width() - panel.geometry().right() - 1 == 16

        resolution = window.resolution
        assert resolution.currentText() == "20%"
        QTest.keyClick(resolution, Qt.Key.Key_Home)
        assert resolution.currentText() == "25%"
        assert view.renderer.pixel_scale == 0.25

        QTest.keyClick(window.canvas, Qt.Key.Key_F3)
        assert panel.isHidden()
    finally:
        view.close()
        window.application.processEvents()


@pytest.mark.parametrize("particle_type", ["gas", "stars"])
def test_native_auto_range_updates_only_after_the_camera_stops(
    particle_type: str,
) -> None:
    """
    Keep displayed and GPU limits during motion, then refresh Auto at rest.

    Parameters
    ----------
    particle_type : str
        Primary particle group using SPH or point-density rendering.
    """
    data = (
        sph_data(positions=[[-1, 0, 0], [2, 0, 0]])
        if particle_type == "gas"
        else point_data()
    )
    view = visualize(
        data,
        particle_type=particle_type,
        start_loop=False,
        grid=False,
        render_scale=0.2,
        sph_near_radius=0,
    )
    window, projection = view.window, view.active_projection
    assert window is not None and projection is not None
    view.canvas.set_update_mode("manual")
    try:
        view.set_colors(color_limits=None)
        view.canvas.force_draw()
        wait_for_window(
            view,
            lambda: bool(projection.histogram_counts.sum())
            and view.value_range == projection.auto_range,
        )
        baseline = view.value_range
        queue, distribution = projection.device.queue, projection.distribution
        gpu_bounds = bytes(queue.read_buffer(distribution, size=8))
        camera_x = view.camera.local.x
        view.camera.local.x += 1000
        view.canvas.force_draw()
        assert projection.freeze_automatic_range
        assert view.value_range == baseline
        assert bytes(queue.read_buffer(distribution, size=8)) == gpu_bounds

        view.canvas.force_draw()
        wait_for_window(
            view, lambda: view.value_range == projection.auto_range != baseline
        )
        assert not projection.freeze_automatic_range
        assert view.color_by not in view.color_limits
        assert bytes(queue.read_buffer(distribution, size=8)) != gpu_bounds

        view.set_colors(color_limits=(2, 200))
        view.camera.local.x = camera_x
        view.canvas.force_draw()
        assert view.value_range == (2, 200)
        view.canvas.force_draw()
        wait_for_window(view, lambda: bool(projection.histogram_counts.sum()))
        assert view.value_range == (2, 200)

        view.set_colors(color_limits=None)
        view.camera.local.x += 0.1
        view.canvas.force_draw()
        assert projection.freeze_automatic_range
        assert view.value_range == (2, 200)
        view.canvas.force_draw()
        wait_for_window(
            view, lambda: view.value_range == projection.auto_range != (2, 200)
        )
    finally:
        view.close()
        window.application.processEvents()


@pytest.mark.parametrize("input_source", ["canvas", "overlay"])
def test_native_sph_updates_idle_limits_and_keeps_radius_on_input(
    monkeypatch: pytest.MonkeyPatch, input_source: str
) -> None:
    """
    Refresh Auto through refinement and distinguish passive hover from input.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture supplying a deterministic frame clock.
    input_source : str
        Native widget or canvas accepting the input event.
    """
    from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtTest import QTest

    now = 0.0

    def frame_start() -> float:
        """Simulate 80 ms frame intervals so the idle budget relaxes first."""
        nonlocal now
        now += 0.08
        return now

    monkeypatch.setattr("swiftvis.viewer.perf_counter", frame_start)
    data = sph_data(positions=[[-1, 0, 0], [2, 0, 0]])
    view = visualize(
        data,
        start_loop=False,
        grid=False,
        render_scale=0.2,
        projection="sum",
        logarithmic=False,
        sph_ramp=SphRampSettings(ramp_up=0.25),
    )
    window = view.window
    splats = view.splats
    assert window is not None and splats is not None
    view.set_colors(color_limits=None)
    view.canvas.set_update_mode("ondemand")
    delivered = Mock()
    if input_source == "canvas":
        view.canvas.add_event_handler(delivered, "pointer_move")

    def move_pointer(*, dragging: bool) -> None:
        """
        Deliver one passive or held-button move through the selected input path.

        Parameters
        ----------
        dragging : bool
            Whether the mouse move carries a held left button.
        """
        if input_source == "overlay":
            buttons = Qt.MouseButton.LeftButton if dragging else Qt.MouseButton.NoButton
            point = QPointF(4, 4)
            event = QMouseEvent(
                QEvent.Type.MouseMove,
                point,
                point,
                Qt.MouseButton.NoButton,
                buttons,
                Qt.KeyboardModifier.NoModifier,
            )
            QCoreApplication.sendEvent(window.mapping_panel, event)
        else:
            previous_events = delivered.call_count
            view.canvas.submit_event(
                dict(
                    event_type="pointer_move",
                    x=4,
                    y=4,
                    button=0,
                    buttons=(1,) if dragging else (),
                    modifiers=(),
                    ntouches=0,
                    touches={},
                )
            )
            wait_for_window(view, lambda: delivered.call_count > previous_events)

    try:
        wait_for_window(
            view,
            lambda: splats.cutoff[3] > 0
            and splats.histogram_counts is not None
            and bool(splats.histogram_counts.sum())
            and view.value_range == splats.auto_range,
        )
        baseline = view.value_range
        position = view.camera.world.position.copy()
        rotation = view.camera.world.rotation.copy()
        control = splats.adaptive_radius
        assert control is not None

        wait_for_window(
            view,
            lambda: splats.cutoff[3] < 0
            and view.value_range == splats.auto_range != baseline,
        )
        assert not splats.freeze_automatic_range

        idle_since = control.camera_changed_at
        move_pointer(dragging=False)
        assert control.camera_changed_at == idle_since
        assert control.fraction == 1
        assert splats.cutoff[3] < 0
        np.testing.assert_array_equal(view.camera.world.position, position)
        np.testing.assert_array_equal(view.camera.world.rotation, rotation)

        move_pointer(dragging=True)
        wait_for_window(view, lambda: control.camera_changed_at > idle_since)
        assert control.fraction == 1
        assert splats.cutoff[3] < 0

        first_reset = control.camera_changed_at
        if input_source == "overlay":
            QTest.mouseClick(window.mapping_panel, Qt.MouseButton.LeftButton)
            assert control.fraction == 1
        else:
            view.canvas.submit_event(dict(event_type="key_up", key="w", modifiers=()))
        wait_for_window(view, lambda: control.camera_changed_at > first_reset)
        assert control.fraction == 1
        assert splats.cutoff[3] < 0
        assert view.value_range == splats.auto_range != baseline
        assert not splats.freeze_automatic_range
        assert view.color_by not in view.color_limits
        np.testing.assert_array_equal(view.camera.world.position, position)
        np.testing.assert_array_equal(view.camera.world.rotation, rotation)
    finally:
        view.close()
        window.application.processEvents()


def test_native_sph_refines_when_idle_and_restores_exact_cutoff_on_motion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Widen at rest and restore the same kpc cutoff after a camera translation.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture supplying a deterministic frame clock.
    """
    now = 0.0

    def frame_start() -> float:
        """Simulate a projection that takes 80 milliseconds to present."""
        nonlocal now
        now += 0.08
        return now

    monkeypatch.setattr("swiftvis.viewer.perf_counter", frame_start)
    data = sph_data(positions=[[-1, 0, 0], [2, 0, 0]])
    view = visualize(data, start_loop=False, grid=False, render_scale=0.2)
    window = view.window
    splats = view.splats
    assert window is not None and splats is not None
    view.canvas.set_update_mode("ondemand")
    try:
        wait_for_window(view, lambda: view.color_by in view.color_limits)
        cutoff = splats.cutoff[3]
        assert cutoff > 0
        baseline_radius = splats.near_radius
        assert baseline_radius is not None
        control = splats.adaptive_radius
        assert control is not None
        assert control.fraction == control.ramp.fraction
        baseline_fraction = control.ramp.fraction

        wait_for_window(view, lambda: splats.cutoff[3] > cutoff)
        assert now - control.camera_changed_at > 2

        refined = control.fraction
        idle_since = control.camera_changed_at
        view.accept_input()
        wait_for_window(view, lambda: control.camera_changed_at > idle_since)
        assert control.fraction == refined
        wait_for_window(view, lambda: control.fraction > refined)

        camera_key = control.camera_key
        # Move farther than the saved radius so recomputing it from the new
        # camera's nearest and farthest distances cannot match the baseline.
        view.camera.local.x += baseline_radius + 100
        view.canvas.request_draw()
        wait_for_window(view, lambda: control.camera_key != camera_key)
        assert control.fraction == control.ramp.fraction == baseline_fraction
        assert splats.near_radius == baseline_radius
        assert splats.cutoff[3] == cutoff
        np.testing.assert_array_equal(
            splats.cutoff[:3], view.camera.world.position.astype(np.float32)
        )
    finally:
        view.close()
        window.application.processEvents()


def test_native_sph_restores_pre_idle_radius_then_backs_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Resume timing-driven backoff at the restored cutoff after full refinement.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture supplying a deterministic frame clock.
    """
    now = 0.0
    advance = False

    def frame_start() -> float:
        """Advance the clock while the stationary draws are under test."""
        nonlocal now
        if advance:
            now += 0.02
        return now

    monkeypatch.setattr("swiftvis.viewer.perf_counter", frame_start)
    monkeypatch.setattr(
        "swiftvis.gpu.AdaptiveSphRadius",
        partial(AdaptiveSphRadius, legacy_idle_refinement=True),
    )
    data = sph_data(positions=[[-1, 0, 0], [2, 0, 0]])
    view = visualize(data, start_loop=False, grid=False)
    window = view.window
    splats = view.splats
    assert window is not None and splats is not None
    view.canvas.set_update_mode("ondemand")
    try:
        wait_for_window(view, lambda: splats.cutoff[3] > 0)
        assert view.color_by not in view.color_limits
        baseline_radius = splats.near_radius
        control = splats.adaptive_radius
        assert baseline_radius is not None and control is not None
        baseline_fraction = control.fraction

        advance = True
        view.canvas.request_draw()
        wait_for_window(view, lambda: view.color_by in view.color_limits)
        assert splats.cutoff[3] < 0
        advance = False
        view.canvas.set_update_mode("manual")

        view.camera.local.x += 1
        now += 0.02
        view.canvas.force_draw()
        assert splats.near_radius == baseline_radius
        assert control.fraction == control.ramp.fraction == baseline_fraction

        for _ in range(3):
            view.camera.local.x += 0.1
            now += 0.05
            view.canvas.force_draw()
        assert control.fraction == baseline_fraction / 2
        assert splats.near_radius == baseline_radius / 2

        view.set_sph_near_radius(0)
        view.canvas.force_draw()
        assert splats.cutoff[3] == 0
    finally:
        view.close()
        window.application.processEvents()


def test_native_idle_sph_holds_its_radius_after_a_slow_refinement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Stop increasing the GPU cutoff after a slow stationary projection.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture supplying a deterministic frame clock.
    """
    clock = Mock(return_value=0.0)
    monkeypatch.setattr("swiftvis.viewer.perf_counter", clock)
    monkeypatch.setattr(
        "swiftvis.gpu.AdaptiveSphRadius",
        partial(AdaptiveSphRadius, legacy_idle_refinement=True),
    )
    data = sph_data(positions=[[-1, 0, 0], [2, 0, 0]])
    view = visualize(data, start_loop=False, grid=False, render_scale=0.2)
    window = view.window
    splats = view.splats
    assert window is not None and splats is not None
    view.canvas.set_update_mode("ondemand")
    try:
        view.canvas.force_draw()
        initial_cutoff = splats.cutoff[3]
        assert initial_cutoff > 0

        clock.return_value = 0.20
        view.canvas.force_draw()
        refined_cutoff = splats.cutoff[3]
        assert refined_cutoff > initial_cutoff

        clock.return_value = 0.46
        view.canvas.force_draw()
        assert splats.adaptive_radius is not None
        assert splats.adaptive_radius.idle.stopped
        assert splats.cutoff[3] == refined_cutoff

        frames = clock.call_count
        clock.return_value = 0.48
        view.canvas.request_draw()
        wait_for_window(view, lambda: clock.call_count > frames)
        assert splats.cutoff[3] == refined_cutoff
    finally:
        view.close()
        window.application.processEvents()


def test_native_gas_controls_switch_renderers_and_restore_mapping() -> None:
    """Switch through the Qt dot toggle and restore the previous SPH controls."""
    view = visualize(sph_data(), start_loop=False, grid=False, cmap="viridis")
    window = view.window
    assert window is not None
    view.canvas.set_update_mode("ondemand")
    try:
        assert window.scope_pill.isHidden()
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
        assert window.scope_pill.isVisible()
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
