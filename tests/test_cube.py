"""Regression tests for rendered cube placement and editing."""

from collections.abc import Callable

import numpy as np
import pygfx as gfx
import pytest

from swiftvis.viewer import ParticleView
from tests.render_data import draw_frame, point_data


def pointer(
    view: ParticleView,
    kind: str,
    xy: tuple[float, float] | np.ndarray,
    *,
    pointer_id: int = 77,
    modifiers: tuple[str, ...] = (),
) -> None:
    """
    Dispatch a canvas pointer event to the viewer.

    Parameters
    ----------
    view : ParticleView
        Viewer receiving canvas events.
    kind : str
        Pointer event type.
    xy : tuple or np.ndarray
        Screen coordinates in logical pixels.
    pointer_id : int
        Pointer identity used to track an interaction.
    modifiers : tuple of str
        Keyboard modifiers held during the interaction.
    """
    view.renderer.dispatch_event(
        gfx.PointerEvent(
            kind,
            x=float(xy[0]),
            y=float(xy[1]),
            button=1,
            pointer_id=pointer_id,
            modifiers=modifiers,
        )
    )


def test_drag_places_visible_world_cube_without_turning_camera(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Draw a world-space cube when dragging and ignore unrelated pointers.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    view = offscreen_view(point_data("gas"))
    tool = view.cube_tool
    before = draw_frame(view).copy()
    rotation = view.camera.world.rotation.copy()
    pointer(view, "pointer_down", (64, 48))
    expected = view.camera.world.position - view.camera.world.matrix[:3, 2] * tool.depth
    assert tool.centre is not None
    np.testing.assert_allclose(tool.centre, expected, atol=1e-5)
    pointer(view, "pointer_move", (100, 75), pointer_id=99)
    assert tool.side_length == tool.default_size
    pointer(view, "pointer_move", (100, 75))
    pointer(view, "pointer_up", (100, 75))
    assert tool.drag is None
    side = tool.side_length
    assert side is not None and side > tool.default_size
    assert np.any(draw_frame(view) != before)
    np.testing.assert_array_equal(rotation, view.camera.world.rotation)
    assert tool.bounds is not None
    lower, upper = tool.bounds
    np.testing.assert_allclose(upper - lower, side)


@pytest.mark.parametrize("orthographic", [False, True])
def test_corner_resize_preserves_world_centre(
    offscreen_view: Callable[..., ParticleView], orthographic: bool
) -> None:
    """
    Resize around the cube centre after rotating either camera type.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    orthographic : bool
        Whether to switch to orthographic projection.
    """
    view = offscreen_view(point_data("gas"))
    if orthographic:
        view.camera.fov = 0
    view.controller.rotate((0.2, -0.1), (0, 0, 128, 96))
    tool = view.cube_tool
    centre = np.zeros(3)
    tool.add_cube(centre, 1)
    screen, valid = tool.project(centre + tool.corners)
    centre_screen, _ = tool.project(centre[None, :])
    index = int(np.argmax(np.linalg.norm(screen - centre_screen, axis=1)))
    assert valid[index]
    start = screen[index]
    finish = start + (start - centre_screen[0]) * 0.5
    pointer(view, "pointer_down", start)
    pointer(view, "pointer_move", finish)
    pointer(view, "pointer_up", finish)
    assert tool.side_length is not None and tool.side_length > 1
    np.testing.assert_array_equal(tool.centre, centre)


def test_cancelling_and_deleting_a_cube_preserves_previous_selection(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Restore the previous selection and its colour after cancelling or deleting a box.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    view = offscreen_view(point_data("gas"))
    tool = view.cube_tool
    first = tool.add_cube(np.zeros(3), 0.25)
    color = first.color
    pointer(view, "pointer_down", (95, 70))
    pointer(view, "pointer_move", (110, 85))
    assert len(tool.boxes) == 2
    view.renderer.dispatch_event(
        gfx.KeyboardEvent("key_down", key="Escape", modifiers=())
    )
    assert tool.boxes == [first] and tool.active_box is first
    second = tool.add_cube(np.array([0.5, 0, 0]), 0.25)
    assert second.color != color
    view.renderer.dispatch_event(
        gfx.KeyboardEvent("key_down", key="Delete", modifiers=())
    )
    assert tool.boxes == [first]
    assert tool.active_box is first and first.color == color
