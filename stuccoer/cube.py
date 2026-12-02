"""Mouse placement, selection, translation and sizing of multiple boxes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stuccoer.viewer import ParticleView

from itertools import product
from types import SimpleNamespace

import numpy as np
import pygfx as gfx

# Paul Tol, vibrant qualitative scheme, in the published default order.
# https://sronpersonalpages.nl/~pault/#sec:qualitative
VIBRANT = ("#EE7733", "#0077BB", "#33BBEE", "#EE3377", "#CC3311", "#009988", "#BBBBBB")


class CubeTool:
    """
    Multiple editable cubes, in the same physical kpc frame as the gas.

    Parameters
    ----------
    view : ParticleView
        Viewer whose scene, selection and controls are used.
    centre : np.ndarray
        Cube centre as three physical coordinates in kpc.
    radius : float
        Initial placement radius in physical kpc.
    """

    def __init__(self, view: ParticleView, centre: np.ndarray, radius: float) -> None:
        """
        Initialize the cube editor and register its input handlers.

        Parameters
        ----------
        view : ParticleView
            Viewer that owns the scene and camera.
        centre : np.ndarray
            Initial placement centre in physical kpc.
        radius : float
            Reference radius for cube size and depth in physical kpc.
        """
        self.view = view
        self.placement_centre = np.asarray(centre, dtype=float)
        self.default_size = max(float(radius) * 0.1, 0.001)
        self.minimum_size = self.default_size * 1e-4
        # Start in front of the halo centre, rather than at its often distant
        # bounding-box midpoint. This distance can be set before placement.
        self.placement_depth = max(float(radius), 0.01)
        self.boxes = []
        self._history = []
        self._next_id = 1
        self.drag = None
        self.corners = np.array(list(product((-0.5, 0.5), repeat=3)), dtype=np.float32)
        self._active = self.make_box()
        view.controller.controls.pop("mouse1", None)
        view.renderer.add_event_handler(
            self.handle_event, "pointer_down", "pointer_move", "pointer_up", "key_down"
        )

    def make_box(self) -> SimpleNamespace:
        """
        Create an unplaced cube and attach its geometry to the scene.

        Returns
        -------
        SimpleNamespace
            Unplaced box record holding its scene group, handles, colour and identity.
        """
        used = {box.color for box in self.boxes}
        color = next(
            (c for c in VIBRANT if c not in used),
            VIBRANT[(self._next_id - 1) % len(VIBRANT)],
        )
        cube = gfx.Group(visible=False)
        edges = [
            (a, b)
            for a in range(8)
            for b in range(a + 1, 8)
            if np.count_nonzero(self.corners[a] != self.corners[b]) == 1
        ]
        outline = gfx.Line(
            gfx.Geometry(
                positions=np.ascontiguousarray(
                    self.corners[np.array(edges)].reshape(-1, 3)
                )
            ),
            gfx.LineSegmentMaterial(
                color=color,
                thickness=1.7,
                depth_test=False,
                depth_write=False,
                alpha_mode="blend",
            ),
            render_order=20,
        )
        handles = gfx.Points(
            gfx.Geometry(positions=self.corners.copy()),
            gfx.PointsMaterial(
                color=color,
                size=8,
                size_space="screen",
                depth_test=False,
                depth_write=False,
                alpha_mode="blend",
            ),
            render_order=21,
        )
        cube.add(outline, handles)
        self.view.scene.add(cube)
        return SimpleNamespace(
            centre=None,
            side_length=None,
            cube=cube,
            outline=outline,
            handles=handles,
            color=color,
            id=self._next_id,
        )

    @property
    def centre(self) -> np.ndarray | None:
        """
        Return the active cube centre in physical kpc, if placed.

        Returns
        -------
        np.ndarray | None
            The active cube centre in physical kpc, if placed.
        """
        return self._active.centre

    @property
    def side_length(self) -> float | None:
        """
        Return the active cube side length in physical kpc, if placed.

        Returns
        -------
        float | None
            The active cube side length in physical kpc, if placed.
        """
        return self._active.side_length

    @property
    def cube(self) -> gfx.Group:
        """
        Return the active cube scene group.

        Returns
        -------
        gfx.Group
            The active cube scene group.
        """
        return self._active.cube

    @property
    def outline(self) -> gfx.Line:
        """
        Return the active cube outline.

        Returns
        -------
        gfx.Line
            The active cube outline.
        """
        return self._active.outline

    @property
    def handles(self) -> gfx.Points:
        """
        Return the active cube corner handles.

        Returns
        -------
        gfx.Points
            The active cube corner handles.
        """
        return self._active.handles

    @property
    def active_box(self) -> SimpleNamespace | None:
        """
        Return the active box record, if placed.

        Returns
        -------
        SimpleNamespace | None
            The active box record, if placed.
        """
        return self._active if self.centre is not None else None

    def touch(self) -> None:
        """Mark the active cube as most recently used and update its handles."""
        self._history = [box for box in self._history if box is not self._active]
        self._history.append(self._active)
        for box in self.boxes:
            box.outline.material.thickness = 2.7 if box is self._active else 1.7
            box.handles.material.size = 8 if box is self._active else 5
        self.view.canvas.request_draw()

    def add_cube(self, centre: np.ndarray, side_length: float) -> SimpleNamespace:
        """
        Add and activate a box; set_cube continues to edit the active box.

        Parameters
        ----------
        centre : np.ndarray
            Cube centre as three physical coordinates in kpc.
        side_length : float
            Positive cube side length in physical kpc.

        Returns
        -------
        SimpleNamespace
            Add and activate a box; set_cube continues to edit the active box.
        """
        self.validate_cube(centre, side_length)
        if self.centre is not None:
            self._active = self.make_box()
        self.set_cube(centre, side_length)
        return self._active

    def validate_cube(self, centre: np.ndarray, side_length: float) -> None:
        """
        Validate finite physical coordinates and a positive cube size.

        Parameters
        ----------
        centre : np.ndarray
            Cube centre as three physical coordinates in kpc.
        side_length : float
            Positive cube side length in physical kpc.
        """
        centre = np.asarray(centre, dtype=float)
        if centre.shape != (3,) or not np.isfinite(centre).all():
            raise ValueError("Cube centre must contain three finite coordinates")
        if not np.isfinite(side_length) or side_length <= 0:
            raise ValueError("Cube side length must be finite and positive")

    def set_cube(self, centre: np.ndarray, side_length: float) -> None:
        """
        Place or resize the active cube in physical kpc.

        Parameters
        ----------
        centre : np.ndarray
            Cube centre as three physical coordinates in kpc.
        side_length : float
            Positive cube side length in physical kpc.
        """
        self.validate_cube(centre, side_length)
        if self.centre is None:
            self.boxes.append(self._active)
            self._next_id += 1
        self._active.centre = np.asarray(centre, dtype=float).copy()
        self._active.side_length = float(side_length)
        self.touch()
        self.cube.local.position = self.centre
        self.cube.local.scale = (self.side_length,) * 3
        self.cube.visible = True
        self.view.canvas.request_draw()
        self.notify()

    def notify(self) -> None:
        """Refresh cube controls and request updated scatter samples."""
        window = self.view.window
        if window is not None and window.view is not None:
            window.refresh_cube()
        scatter = getattr(self.view, "scatter_widget", None)
        if scatter is not None:
            scatter.request_update()

    @property
    def depth(self) -> float:
        """
        Return the camera-forward depth of the cube centre or next placement.

        Returns
        -------
        float
            Centre depth from the camera in physical kpc.
        """
        if self.centre is None:
            return self.placement_depth
        camera = self.view_camera()
        return float(
            np.dot(self.centre - camera.world.position, -camera.world.matrix[:3, 2])
        )

    def set_depth(self, depth: float) -> None:
        """
        Set the cube centre's depth while preserving its screen position.

        Parameters
        ----------
        depth : float
            Positive camera-forward depth of the centre in physical kpc.
            Sets the next placement depth when no cube is active.
        """
        if not np.isfinite(depth) or depth <= 0:
            raise ValueError("Cube depth must be finite and positive")
        depth = float(depth)
        centre, side_length = self.centre, self.side_length
        if centre is None or side_length is None:
            self.placement_depth = depth
            self.notify()
            return
        camera = self.view_camera()
        current = self.depth
        if camera.fov > 0 and current > 0:
            position = camera.world.position
            direction = (centre - position) / current
            centre = position + direction * depth
        else:
            normal = -camera.world.matrix[:3, 2]
            centre = centre + normal * (depth - current)
        self.set_cube(centre, side_length)
        self.placement_depth = depth

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Return the active cube lower and upper corners, if placed.

        Returns
        -------
        tuple[np.ndarray, np.ndarray] | None
            The active cube lower and upper corners, if placed.
        """
        centre, side_length = self.centre, self.side_length
        if centre is None or side_length is None:
            return None
        half = side_length / 2
        return centre - half, centre + half

    def clear(self) -> None:
        """Delete the most recently interacted-with box, then select the previous one."""
        self.end_drag()
        removed = self._active
        self.boxes = [box for box in self.boxes if box is not removed]
        self._history = [box for box in self._history if box is not removed]
        self.view.scene.remove(removed.cube)
        removed.cube.visible = False
        self._active = self._history[-1] if self._history else self.make_box()
        if self.boxes:
            self.touch()
        self.view.canvas.request_draw()
        self.notify()

    def pick_box(self, xy: tuple[float, float] | np.ndarray) -> SimpleNamespace | None:
        """
        Pick the nearest box under the cursor, including corner handles.

        Parameters
        ----------
        xy : tuple[float, float] or np.ndarray
            Pointer coordinates in logical screen pixels.

        Returns
        -------
        SimpleNamespace | None
            Nearest intersected box record, or None when the ray misses all boxes.
        """
        original = self._active
        hits = []
        for box in self.boxes:
            self._active = box
            corners = box.centre + self.corners * box.side_length
            projected, valid = self.project(corners)
            corner_hit = np.any(valid & (np.sum((projected - xy) ** 2, axis=1) <= 49))
            distance = self.body_distance(xy)
            if distance is not None:
                hits.append((distance, box))
            elif corner_hit:
                ray = self.ray(xy)
                if ray is not None:
                    origin, direction = ray
                    distance = np.dot(box.centre - origin, direction) / np.dot(
                        direction, direction
                    )
                    if distance >= 0:
                        hits.append((distance, box))
        self._active = original
        return min(hits, key=lambda hit: hit[0])[1] if hits else None

    def view_camera(self) -> gfx.PerspectiveCamera:
        """
        Update and return the viewer camera matrices.

        Returns
        -------
        gfx.PerspectiveCamera
            Viewer camera after updating its view size.
        """
        camera = self.view.camera
        camera.set_view_size(*self.view.renderer.logical_size)
        return camera

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Project world positions to logical screen pixels and a validity mask.

        Parameters
        ----------
        points : np.ndarray
            Point geometry or coordinates used by the renderer.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Screen coordinates and a mask selecting points in front of the camera.
        """
        camera = self.view_camera()
        # pygfx's cached descriptor is annotated only for transform classes.
        matrix = camera.camera_matrix  # ty: ignore[invalid-attribute-access]
        clip = np.column_stack((points, np.ones(len(points)))) @ matrix.T
        valid = (clip[:, 3] > 0) & (clip[:, 2] >= 0) & (clip[:, 2] <= clip[:, 3])
        ndc = clip[:, :2] / np.where(clip[:, 3:] == 0, np.nan, clip[:, 3:])
        w, h = self.view.renderer.logical_size
        return (ndc * [1, -1] + 1) * [w / 2, h / 2], valid

    def ray(
        self, xy: tuple[float, float] | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Construct the camera ray through a logical screen position.

        Parameters
        ----------
        xy : tuple[float, float] or np.ndarray
            Pointer coordinates in logical screen pixels.

        Returns
        -------
        tuple[np.ndarray, np.ndarray] | None
            Near-plane origin and normalized direction, or None for an invalid ray.
        """
        camera = self.view_camera()
        w, h = self.view.renderer.logical_size
        if w <= 0 or h <= 0:
            return None
        x, y = xy[0] * 2 / w - 1, 1 - xy[1] * 2 / h
        matrix = camera.camera_matrix  # ty: ignore[invalid-attribute-access]
        inverse = np.linalg.inv(matrix)
        near, far = inverse @ [x, y, 0, 1], inverse @ [x, y, 1, 1]
        near, far = near[:3] / near[3], far[:3] / far[3]
        direction = far - near
        return near, direction

    def intersection(
        self,
        xy: tuple[float, float] | np.ndarray,
        plane_point: np.ndarray,
        normal: np.ndarray,
    ) -> np.ndarray | None:
        """
        Intersect a screen ray with a world plane in front of the camera.

        Parameters
        ----------
        xy : tuple[float, float] or np.ndarray
            Pointer coordinates in logical screen pixels.
        plane_point : np.ndarray
            Point on the intersection plane in physical kpc.
        normal : np.ndarray
            Normal vector of the intersection plane.

        Returns
        -------
        np.ndarray | None
            World-space intersection in physical kpc, or None for a missed plane.
        """
        ray = self.ray(xy)
        if ray is None:
            return None
        near, direction = ray
        denominator = np.dot(direction, normal)
        if abs(denominator) < np.linalg.norm(direction) * 1e-10:
            return None
        distance = np.dot(plane_point - near, normal) / denominator
        point = near + distance * direction
        # A cube centre can be in front of the camera and inside the near clip.
        camera = self.view.camera
        if np.dot(point - camera.world.position, -camera.world.matrix[:3, 2]) <= 0:
            return None
        return point

    def body_distance(self, xy: tuple[float, float] | np.ndarray) -> float | None:
        """
        Ray entry parameter, so overlapping boxes select the nearest surface.

        Parameters
        ----------
        xy : tuple[float, float] or np.ndarray
            Pointer coordinates in logical screen pixels.

        Returns
        -------
        float | None
            Nonnegative ray entry distance, or None when the ray misses the cube.
        """
        bounds = self.bounds
        if bounds is None:
            return None
        ray = self.ray(xy)
        if ray is None:
            return None
        origin, direction = ray
        lower, upper = bounds
        entry, exit = 0.0, np.inf
        for i in range(3):
            if abs(direction[i]) < np.linalg.norm(direction) * 1e-12:
                if not lower[i] <= origin[i] <= upper[i]:
                    return None
            else:
                a, b = sorted(
                    (
                        (lower[i] - origin[i]) / direction[i],
                        (upper[i] - origin[i]) / direction[i],
                    )
                )
                entry, exit = max(entry, a), min(exit, b)
        return entry if entry <= exit else None

    def end_drag(self) -> None:
        """End cube manipulation and restore camera controls."""
        was_dragging = self.drag is not None
        if self.drag is not None:
            self.view.renderer.release_pointer_capture(self.drag["pointer_id"])
        self.drag = None
        scatter = getattr(self.view, "scatter_widget", None)
        if was_dragging and scatter is not None:
            scatter.request_update()

    def start_drag(self, event: gfx.PointerEvent) -> None:
        """
        Begin placing or manipulating a cube from a pointer event.

        Parameters
        ----------
        event : gfx.PointerEvent
            Event supplied by the rendering or window system.
        """
        w, h = self.view.renderer.logical_size
        if event.button != 1 or not (0 <= event.x < w and 0 <= event.y < h):
            return
        if self.drag is not None:
            return
        previous_active = self._active
        previous_depth = self.placement_depth
        xy = np.array([event.x, event.y], dtype=float)
        picked = self.pick_box(xy)
        if picked is not None:
            self._active = picked
            self.touch()
        previous = None
        camera = self.view_camera()
        normal = -camera.world.matrix[:3, 2]
        plane_point = None
        mode = "place"
        resize = None
        if picked is not None:
            previous = picked.centre.copy(), picked.side_length
            corners = picked.centre + self.corners * picked.side_length
            projected, valid = self.project(corners)
            distances = np.sum((projected - xy) ** 2, axis=1)
            distances[~valid] = np.inf
            nearest = np.argmin(distances)
            centre_screen, _ = self.project(picked.centre[None, :])
            centre_distance = np.sum((centre_screen[0] - xy) ** 2)
            on_corner = (
                distances[nearest] <= 7**2 and distances[nearest] < centre_distance
            )
            if on_corner:
                plane_point = corners[nearest]
                mode = "resize"
                radial = projected[nearest] - centre_screen[0]
                clip_w = camera.camera_matrix[3]  # ty: ignore[invalid-attribute-access]
                resize = (
                    radial / np.dot(radial, radial),
                    clip_w[:3] @ picked.centre + clip_w[3],
                    clip_w[:3] @ plane_point + clip_w[3],
                )
            elif self.body_distance(xy) is not None:
                plane_point = self.centre
                mode = "move"
            if plane_point is not None and "alt" in [
                str(m).lower() for m in event.modifiers
            ]:
                plane_point = self.centre
                mode = "depth"
        if plane_point is None:
            depth = self.depth
            if depth <= 0:
                depth = self.placement_depth
            self.placement_depth = depth
            plane_point = camera.world.position + normal * depth
            centre = self.intersection(xy, plane_point, normal)
            if centre is None:
                return
            self.add_cube(centre, self.default_size)
            plane_point = centre
        anchor = self.intersection(xy, plane_point, normal)
        if anchor is None:
            return
        adjacent = self.intersection(xy + [0, -1], plane_point, normal)
        units_per_pixel = (
            np.linalg.norm(adjacent - anchor)
            if adjacent is not None
            else self.default_size / 20
        )
        centre = self.centre
        assert centre is not None
        self.drag = dict(
            plane=plane_point.copy(),
            normal=normal.copy(),
            start=xy,
            previous=previous,
            previous_active=previous_active,
            pointer_id=event.pointer_id,
            mode=mode,
            resize=resize,
            anchor=anchor,
            centre=centre.copy(),
            size=self.side_length,
            depth=self.depth,
            units_per_pixel=units_per_pixel,
            moved=False,
            placement_depth=previous_depth,
        )
        self.view.renderer.set_pointer_capture(event.pointer_id, self.view.renderer)
        self.notify()
        scatter = getattr(self.view, "scatter_widget", None)
        if scatter is not None:
            scatter.request_update()

    def update_drag(self, event: gfx.PointerEvent) -> None:
        """
        Update cube position or size during pointer manipulation.

        Parameters
        ----------
        event : gfx.PointerEvent
            Event supplied by the rendering or window system.
        """
        drag = self.drag
        if drag is None or event.pointer_id != drag["pointer_id"]:
            return
        xy = np.array([event.x, event.y], dtype=float)
        displacement = xy - drag["start"]
        mode = drag["mode"]
        if not drag["moved"]:
            distance = np.linalg.norm(displacement)
            if distance == 0 or (mode != "resize" and distance < 3):
                return  # A plain click still leaves a visible default-sized cube.
        drag["moved"] = True
        if mode == "resize":
            axis, centre_w, corner_w = drag["resize"]
            # Use pointer displacement so a grab off the marker centre does not jump.
            fraction = max(1 + np.dot(displacement, axis), 0)
            # Undo the perspective divide along the line from centre to corner.
            denominator = corner_w + fraction * (centre_w - corner_w)
            if denominator * centre_w > 0:
                size = drag["size"] * fraction * centre_w / denominator
                self.set_cube(drag["centre"], max(size, self.minimum_size))
            return
        if mode == "depth":
            depth = (
                drag["depth"] + (drag["start"][1] - xy[1]) * drag["units_per_pixel"] * 3
            )
            # Compute every event from the original position, avoiding drift.
            self.set_cube(drag["centre"], drag["size"])
            self.set_depth(max(depth, self.minimum_size))
            return
        point = self.intersection(xy, drag["plane"], drag["normal"])
        if point is not None:
            if mode == "move":
                self.set_cube(drag["centre"] + point - drag["anchor"], drag["size"])
            else:
                side = max(
                    2 * np.max(np.abs(point - drag["centre"])), self.minimum_size
                )
                self.set_cube(drag["centre"], side)

    def handle_event(self, event: gfx.Event) -> None:
        """
        Dispatch pointer and keyboard events to the cube editor.

        Parameters
        ----------
        event : gfx.Event
            Event supplied by the rendering or window system.
        """
        if isinstance(event, gfx.PointerEvent):
            if event.type == "pointer_down":
                self.start_drag(event)
            elif event.type == "pointer_move":
                self.update_drag(event)
            elif (
                event.type == "pointer_up"
                and event.button == 1
                and self.drag is not None
                and event.pointer_id == self.drag["pointer_id"]
            ):
                self.update_drag(event)
                self.end_drag()
        elif isinstance(event, gfx.KeyboardEvent) and event.type == "key_down":
            if event.key.lower() in ("delete", "backspace"):
                self.clear()
            elif event.key.lower() == "escape" and self.drag is not None:
                previous = self.drag["previous"]
                previous_active = self.drag["previous_active"]
                self.placement_depth = self.drag["placement_depth"]
                self.end_drag()
                if previous is None:
                    self.clear()
                    if any(box is previous_active for box in self.boxes):
                        self._active = previous_active
                        self.touch()
                        self.notify()
                else:
                    self.set_cube(*previous)
