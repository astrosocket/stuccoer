"""Shared camera controls with a responsive arrow-key look action."""

from __future__ import annotations

from math import pi
from time import perf_counter
from typing import Any

import pygfx as gfx


class GalaxyFlyController(gfx.FlyController):
    """
    FlyController with 180-degree/second arrow-key yaw and pitch.

    Parameters
    ----------
    camera : gfx.Camera
        Camera controlled by the viewer.
    **kwargs : object
        Additional keyword arguments forwarded to FlyController.
    """

    look_directions = {
        "arrowleft": (-pi, 0.0),
        "arrowright": (pi, 0.0),
        "arrowup": (0.0, -pi),
        "arrowdown": (0.0, pi),
    }

    def __init__(self, camera: gfx.Camera, **kwargs: Any) -> None:
        """
        Initialize the flight controls and keyboard look state.

        Parameters
        ----------
        camera : gfx.Camera
            Camera controlled by the viewer.
        **kwargs : object
            Additional keyword arguments forwarded to FlyController.
        """
        self.look_speed: dict[str, float] = {}
        self.look_pressed: set[str] = set()
        self.look_time = 0.0
        self.look_rect = (0.0, 0.0, 0.0, 0.0)
        super().__init__(camera, **kwargs)
        self.controls.update(
            {
                key: ("rotate", "repeat", delta)
                for key, delta in self.look_directions.items()
            }
        )

    def handle_event(self, event: gfx.Event, viewport: gfx.Viewport) -> None:
        """
        Handle arrow-key look and delegate other controls to pygfx.

        Parameters
        ----------
        event : gfx.Event
            Event supplied by the renderer or window system.
        viewport : gfx.Viewport
            Viewport receiving the event.
        """
        if not self.enabled or not self.cameras:
            self.look_pressed.clear()
            self.look_speed.clear()
            return
        if isinstance(event, gfx.KeyboardEvent):
            key = event.key.lower()
            direction = self.look_directions.get(key)
            if event.type == "key_up" and key in self.look_speed:
                self.look_pressed.discard(key)
                return
            if (
                event.type == "key_down"
                and not event.modifiers
                and direction is not None
                and self.controls.get(key) == ("rotate", "repeat", direction)
            ):
                if not self.look_speed:
                    self.look_time = perf_counter()
                self.look_rect = viewport.rect
                self.look_pressed.add(key)
                self.look_speed.setdefault(key, 0.0)
                if self.auto_update:
                    viewport.renderer.request_draw()
                return
        if event.type == "before_render" and self.auto_update and self.look_speed:
            self.tick()
            viewport.renderer.request_draw()
        else:
            super().handle_event(event, viewport)

    def tick(self) -> dict | None:
        """
        Advance both flight controls and the keyboard look ramp.

        Returns
        -------
        dict or None
            Updated camera state, if an action ran during this tick.
        """
        state = super().tick()
        if not self.look_speed or not self.enabled or not self.cameras:
            return state
        now = perf_counter()
        elapsed = now - self.look_time
        self.look_time = now
        yaw = pitch = 0.0
        for key, speed in tuple(self.look_speed.items()):
            if key in self.look_pressed:
                speed = min(1.0, speed + elapsed / 0.15)
            else:
                speed = max(0.0, speed - elapsed / 0.08)
            if speed:
                self.look_speed[key] = speed
                dx, dy = self.look_directions[key]
                yaw += elapsed * speed * dx
                pitch += elapsed * speed * dy
            elif key not in self.look_pressed:
                del self.look_speed[key]
        return self.rotate((yaw, pitch), self.look_rect) if yaw or pitch else state
