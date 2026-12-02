"""Camera navigation through keyboard and wheel events."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pygfx as gfx
import pytest

from stuccoer import controls
from stuccoer.viewer import ParticleView
from tests.render_data import point_data


@pytest.mark.parametrize("key", ["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown"])
def test_arrow_look_accelerates_and_stops(
    monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    """
    Reach 180 degrees per second in 150 ms and stop after key release.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to control the camera controller's clock.
    key : str
        Arrow key applied to the camera.
    """
    clock = Mock(return_value=0.0)
    monkeypatch.setattr(controls, "perf_counter", clock)
    camera = gfx.PerspectiveCamera(70)
    camera.set_view_size(800, 600)
    controller = controls.GalaxyFlyController(camera)
    viewport = cast(
        gfx.Viewport,
        SimpleNamespace(
            rect=(0, 0, 800, 600), renderer=SimpleNamespace(request_draw=Mock())
        ),
    )
    controller.handle_event(
        gfx.KeyboardEvent("key_down", key=key, modifiers=()), viewport
    )
    position = camera.world.position.copy()
    previous = camera.world.rotation.copy()
    steps = []
    for frame in range(1, 13):
        clock.return_value = frame / 60
        controller.tick()
        current = camera.world.rotation.copy()
        steps.append(2 * np.arccos(np.clip(abs(np.dot(current, previous)), 0, 1)))
        previous = current
    assert steps[0] > np.deg2rad(0.25)
    assert steps[8:] == pytest.approx([np.pi / 60] * 4, abs=1e-6)
    np.testing.assert_array_equal(camera.world.position, position)

    controller.handle_event(
        gfx.KeyboardEvent("key_up", key=key, modifiers=()), viewport
    )
    clock.return_value += 0.081
    controller.tick()
    stopped = camera.world.rotation.copy()
    clock.return_value += 0.1
    controller.tick()
    np.testing.assert_array_equal(camera.world.rotation, stopped)


def test_movement_speed_tracks_scope_and_preserves_wheel_adjustment(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Retain the wheel adjustment across scopes and permit a fixed movement speed.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    halo, cell = point_data("gas"), point_data("gas")
    getattr(cell, "gas").coordinates *= 100
    view = offscreen_view(halo, particle_selections={"halo": halo, "cell": cell})
    initial = view.controller.speed
    camera = view.camera.world.matrix.copy()
    event = gfx.WheelEvent("wheel", x=64, y=48, dx=0, dy=-100, modifiers=())
    view.renderer.dispatch_event(event)
    view.controller.damping = 0
    view.controller.tick()
    adjusted = view.controller.speed
    assert adjusted > initial
    view.set_all_cells(True)
    assert view.controller.speed == pytest.approx(100 * adjusted)
    np.testing.assert_array_equal(view.camera.world.matrix, camera)
    view.set_all_cells(False)
    assert view.controller.speed == pytest.approx(adjusted)
    view.set_movement_speed(42)
    view.set_all_cells(True)
    assert view.controller.speed == 42
    with pytest.raises(ValueError, match="movement_speed"):
        view.set_movement_speed(float("nan"))
    assert view.controller.speed == 42
    view.set_movement_speed(None)
    assert view.controller.speed == pytest.approx(100 * initial)
