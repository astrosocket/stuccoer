"""Live particle-property scatter plot for the editable 3D cubes."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from stuccoer.viewer import ParticleView

import numpy as np
import pygfx as gfx
from PySide6 import QtCore, QtGui, QtWidgets

from .properties import load_property, particle_properties
from .ui_actions import ReadResult, ReadTask


def cube_indices(
    positions: np.ndarray, bounds: tuple[np.ndarray, np.ndarray]
) -> np.ndarray:
    """
    Find particles inside the inclusive physical cube bounds.

    Parameters
    ----------
    positions : np.ndarray
        Particle positions with shape (N, 3), in physical kpc.
    bounds : tuple[np.ndarray, np.ndarray]
        Lower and upper cube corners in physical kpc.

    Returns
    -------
    np.ndarray
        Indices of particles within the inclusive bounds.
    """
    lower, upper = bounds
    if (
        positions.dtype == np.float32
        and getattr(lower, "dtype", None) == getattr(upper, "dtype", None) == np.float64
    ):
        # Keep comparisons in FP32 without admitting coordinates outside the
        # original bounds. Round each inclusive limit toward the box interior.
        with np.errstate(over="ignore", under="ignore"):
            lo, hi = lower.astype(np.float32), upper.astype(np.float32)
            np.nextafter(lo, np.float32(np.inf), out=lo, where=lo < lower)
            np.nextafter(hi, np.float32(-np.inf), out=hi, where=hi > upper)
        lower, upper = lo, hi
    axis = positions[:, 0]
    inside = (axis >= lower[0]) & (axis <= upper[0])
    if np.count_nonzero(inside) < len(positions) // 4:
        # Small cubes can reject most rows before looking at the other axes.
        candidates = np.flatnonzero(inside)
        y, z = positions[candidates, 1], positions[candidates, 2]
        return candidates[
            (y >= lower[1]) & (y <= upper[1]) & (z >= lower[2]) & (z <= upper[2])
        ]
    for i in (1, 2):
        axis = positions[:, i]
        inside &= axis >= lower[i]
        inside &= axis <= upper[i]
    return np.flatnonzero(inside)


def scatter_data(
    positions: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    x_values: np.ndarray,
    y_values: np.ndarray,
    x_log: bool,
    y_log: bool,
    max_points: int = 50000,
    indices: np.ndarray | None = None,
) -> dict:
    """
    Exact membership/counts and deterministic, bounded display sampling.

    Parameters
    ----------
    positions : np.ndarray
        Particle positions with shape (N, 3), in physical kpc.
    bounds : tuple[np.ndarray, np.ndarray]
        Lower and upper cube corners in physical kpc.
    x_values : np.ndarray
        Physical values for the horizontal axis, one per particle.
    y_values : np.ndarray
        Physical values for the vertical axis, one per particle.
    x_log : bool
        Whether to plot the base-10 logarithm of the horizontal values.
    y_log : bool
        Whether to plot the base-10 logarithm of the vertical values.
    max_points : int
        Maximum number of valid particles sampled for display.
    indices : np.ndarray | None
        Precomputed cube membership indices, or None to compute them.

    Returns
    -------
    dict
        Sampled coordinates, full limits, membership and valid/excluded counts.
    """
    if indices is None:
        indices = cube_indices(positions, bounds)
    x = np.asarray(x_values[indices], dtype=float)
    y = np.asarray(y_values[indices], dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if x_log:
        valid &= x > 0
    if y_log:
        valid &= y > 0
    n_valid = int(np.count_nonzero(valid))
    if n_valid:
        all_valid = n_valid == len(indices)
        extrema_mask = True if all_valid else valid
        x_limits = (
            x.min(where=extrema_mask, initial=np.inf),
            x.max(where=extrema_mask, initial=-np.inf),
        )
        y_limits = (
            y.min(where=extrema_mask, initial=np.inf),
            y.max(where=extrema_mask, initial=-np.inf),
        )
        if n_valid > max_points:
            chosen = np.random.default_rng(0).choice(n_valid, max_points, replace=False)
            if not all_valid:
                chosen = np.flatnonzero(valid)[chosen]
            x, y = x[chosen], y[chosen]
        elif not all_valid:
            x, y = x[valid], y[valid]
        # Log is monotone: full bounds only need the two endpoints.
        if x_log:
            np.log10(x, out=x)
            x_limits = np.log10(x_limits)
        if y_log:
            np.log10(y, out=y)
            y_limits = np.log10(y_limits)
        limits = (tuple(map(float, x_limits)), tuple(map(float, y_limits)))
    else:
        x, y = x[:0].copy(), y[:0].copy()
        limits = ((0.0, 1.0), (0.0, 1.0))
    return dict(
        x=x,
        y=y,
        limits=limits,
        count=len(indices),
        valid=n_valid,
        excluded=len(indices) - n_valid,
        x_log=x_log,
        y_log=y_log,
    )


def combine_box_data(series: list[dict], logs: tuple[bool, bool]) -> dict:
    """
    Combine per-box samples while retaining each box's color and full extents.

    Parameters
    ----------
    series : list[dict]
        Per-box scatter samples, counts, limits and colours.
    logs : tuple[bool, bool]
        Logarithmic axis flags, in horizontal and vertical order.

    Returns
    -------
    dict
        Combined samples and counts, retaining the individual series.
    """
    valid_series = [data for data in series if data["valid"]]
    limits = (
        tuple(
            (
                min(data["limits"][axis][0] for data in valid_series),
                max(data["limits"][axis][1] for data in valid_series),
            )
            for axis in range(2)
        )
        if valid_series
        else ((0.0, 1.0), (0.0, 1.0))
    )
    return dict(
        x=np.concatenate([data["x"] for data in series]),
        y=np.concatenate([data["y"] for data in series]),
        limits=limits,
        count=sum(data["count"] for data in series),
        valid=sum(data["valid"] for data in series),
        excluded=sum(data["excluded"] for data in series),
        x_log=logs[0],
        y_log=logs[1],
        series=series,
    )


class _ScatterCanvas(QtWidgets.QWidget):
    """
    Paint cached scatter samples inside the scatter overlay.

    Parameters
    ----------
    parent : CubeScatter
        Parent widget owning the control.
    """

    def __init__(self, parent: CubeScatter) -> None:
        """
        Create the drawing surface for the scatter plot.

        Parameters
        ----------
        parent : CubeScatter
            Overlay holding the data to draw.
        """
        super().__init__(parent)
        self.overlay = parent
        self.setMinimumHeight(165)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_OpaquePaintEvent)
        self._render_key = None
        self._pixmap = None
        self._render_data = None

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        # A live canvas behind a child widget can repaint it every frame,
        # even without update(). Rasterize only changed content/geometry.
        """
        Paint the cached control artwork.

        Parameters
        ----------
        event : QtGui.QPaintEvent
            Event supplied by the rendering or window system.
        """
        overlay = self.overlay
        ratio = self.devicePixelRatioF()
        key = (
            id(overlay.data),
            overlay.units,
            overlay.message,
            self.width(),
            self.height(),
            ratio,
        )
        if self._pixmap is None or key != self._render_key:
            pixmap = QtGui.QPixmap(
                max(1, round(self.width() * ratio)),
                max(1, round(self.height() * ratio)),
            )
            pixmap.setDevicePixelRatio(ratio)
            pixmap.fill(QtGui.QColor("#0c1119"))
            raster = QtGui.QPainter(pixmap)
            self.draw_plot(raster)
            raster.end()
            self._pixmap = pixmap
            self._render_key = key
            self._render_data = overlay.data  # Keep object identity stable.
        painter = QtGui.QPainter(self)
        painter.drawPixmap(0, 0, self._pixmap)

    def draw_plot(self, painter: QtGui.QPainter) -> None:
        """
        Paint the current plot samples and axes.

        Parameters
        ----------
        painter : QtGui.QPainter
            Painter used to draw the control.
        """
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        font = painter.font()
        font.setPointSizeF(8)
        painter.setFont(font)
        plot = QtCore.QRectF(57, 8, max(30, self.width() - 72), self.height() - 48)
        painter.setPen(QtGui.QPen(QtGui.QColor("#607184"), 1))
        painter.drawLine(plot.bottomLeft(), plot.bottomRight())
        painter.drawLine(plot.bottomLeft(), plot.topLeft())
        data = self.overlay.data
        if data is None or not len(data["x"]):
            painter.setPen(QtGui.QColor("#acb8c6"))
            message = self.overlay.message or "No particles with valid axis values"
            painter.drawText(
                plot,
                QtCore.Qt.AlignmentFlag.AlignCenter | QtCore.Qt.TextFlag.TextWordWrap,
                message,
            )
            return
        (xmin, xmax), (ymin, ymax) = data["limits"]
        # Constant-valued axes get a small visible extent around the value.
        dx = max((xmax - xmin) * 0.04, abs(xmin) * 1e-6, 1e-6)
        dy = max((ymax - ymin) * 0.04, abs(ymin) * 1e-6, 1e-6)
        xmin, xmax, ymin, ymax = xmin - dx, xmax + dx, ymin - dy, ymax + dy
        painter.save()
        painter.setClipRect(plot)
        for series in data.get("series", [dict(data, color="#EE7733")]):
            x = plot.left() + (series["x"] - xmin) / (xmax - xmin) * plot.width()
            y = plot.bottom() - (series["y"] - ymin) / (ymax - ymin) * plot.height()
            color = QtGui.QColor(series["color"])
            color.setAlpha(145)
            painter.setPen(QtGui.QPen(color, 2.2))
            # QPolygonF avoids one Python paint call for every particle.
            painter.drawPoints(
                QtGui.QPolygonF(
                    [QtCore.QPointF(float(a), float(b)) for a, b in zip(x, y)]
                )
            )
        painter.restore()
        painter.setPen(QtGui.QColor("#acb8c6"))

        def tick(value: float, logarithmic: bool) -> str:
            """
            Advance the look action without additional positional damping.

            Parameters
            ----------
            value : float
                Value supplied by the control or worker.
            logarithmic : bool
                Whether to use logarithmic colour normalization.

            Returns
            -------
            str
                Advance the look action without additional positional damping.
            """
            if logarithmic:
                return f"10^{value:.2g}"
            return f"{value:.3g}"

        painter.drawText(
            QtCore.QRectF(plot.left(), plot.bottom() + 3, plot.width() / 2, 15),
            QtCore.Qt.AlignmentFlag.AlignLeft,
            tick(xmin, data["x_log"]),
        )
        painter.drawText(
            QtCore.QRectF(plot.center().x(), plot.bottom() + 3, plot.width() / 2, 15),
            QtCore.Qt.AlignmentFlag.AlignRight,
            tick(xmax, data["x_log"]),
        )
        painter.drawText(
            QtCore.QRectF(0, plot.top() - 2, 51, 16),
            QtCore.Qt.AlignmentFlag.AlignRight,
            tick(ymax, data["y_log"]),
        )
        painter.drawText(
            QtCore.QRectF(0, plot.bottom() - 14, 51, 16),
            QtCore.Qt.AlignmentFlag.AlignRight,
            tick(ymin, data["y_log"]),
        )
        x_unit, y_unit = self.overlay.units
        painter.drawText(
            QtCore.QRectF(plot.left(), self.height() - 20, plot.width(), 18),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            f"X · {x_unit}",
        )
        painter.save()
        painter.translate(12, plot.center().y())
        painter.rotate(-90)
        painter.drawText(
            QtCore.QRectF(-plot.height() / 2, -9, plot.height(), 18),
            QtCore.Qt.AlignmentFlag.AlignCenter,
            f"Y · {y_unit}",
        )
        painter.restore()


class CubeScatter(QtWidgets.QFrame):
    """
    A lazily loaded plot that updates cube membership only after a drop.

    Parameters
    ----------
    view : ParticleView
        Viewer whose scene, selection and controls are used.
    """

    def __init__(self, view: ParticleView) -> None:
        """
        Create the plot controls, canvas and update timer.

        Parameters
        ----------
        view : ParticleView
            Viewer supplying particles and cube selections.
        """
        canvas = view.canvas
        if not isinstance(canvas, QtWidgets.QWidget):
            raise TypeError("The scatter overlay requires a Qt render canvas")
        super().__init__(canvas)
        self.view = view
        properties = view.selections[view.all_cells]["properties"]
        self.properties = (
            particle_properties(getattr(view.galaxy, view.particle_type))
            if properties is None
            else properties
        )
        self.data = None
        self.units: tuple[str, str] = ("", "")
        self.message = ""
        self._cache = {}
        self._galaxies = {}  # Keep identities stable while their cached arrays exist.
        self._membership_positions: np.ndarray | None = None
        self._membership_revision: int | None = None
        self._membership: dict[tuple, np.ndarray] = {}
        self._task = None
        self._revision = 0
        self._dirty = False
        self._closing = False
        self._display_key = None
        self._display_status = ""
        self.setObjectName("cube_scatter")
        self.setStyleSheet(
            "QFrame#cube_scatter {background: #0c1119; border: 1px solid #465264; border-radius: 8px;}"
            "QLabel, QWidget {background: transparent;}"
            "QComboBox {padding: 3px; background: #263340;}"
            "QCheckBox {padding: 0px; spacing: 3px;}"
        )
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 6)
        layout.setSpacing(4)
        self.title = QtWidgets.QLabel("Particles in cube")
        layout.addWidget(self.title)
        self.axes = {}
        self.logs = {}
        names = list(self.properties)
        for axis, default in (("x", "densities"), ("y", "temperatures")):
            row = QtWidgets.QHBoxLayout()
            row.setSpacing(5)
            row.addWidget(QtWidgets.QLabel(axis.upper()))
            combo = QtWidgets.QComboBox()
            combo.setObjectName(f"cube_scatter_{axis}")
            for name in names:
                combo.addItem(name.replace("_", " "), name)
            combo.setCurrentIndex(max(0, combo.findData(default)))
            combo.setMinimumWidth(130)
            row.addWidget(combo, 1)
            logarithmic = QtWidgets.QCheckBox("Log")
            logarithmic.setObjectName(f"cube_scatter_{axis}_log")
            logarithmic.setChecked(
                combo.currentData() in ("densities", "temperatures", "masses")
            )
            row.addWidget(logarithmic)
            layout.addLayout(row)
            self.axes[axis], self.logs[axis] = combo, logarithmic
            combo.currentIndexChanged.connect(lambda _, a=axis: self.axis_changed(a))
            logarithmic.toggled.connect(self.request_update)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setStyleSheet("color: #acb8c6; font-size: 10px;")
        layout.addWidget(self.status)
        self.plot = _ScatterCanvas(self)
        layout.addWidget(self.plot, 1)
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.launch)
        canvas.installEventFilter(self)
        self.place()
        self.hide()

    def place(self) -> None:
        # Leave space for the bottom-right histogram in the usual window size.
        """Place the scatter overlay relative to the viewer window."""
        parent = self.parentWidget()
        assert parent is not None
        width = min(360, max(260, parent.width() - 300))
        self.resize(width, 285)
        self.move(16, max(8, parent.height() - self.height() - 16))
        self.raise_()

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """
        Update overlay state in response to observed Qt events.

        Parameters
        ----------
        watched : QtCore.QObject
            Qt object whose event is being observed.
        event : QtCore.QEvent
            Event supplied by the rendering or window system.

        Returns
        -------
        bool
            Update overlay state in response to observed qt events.
        """
        if event.type() in (QtCore.QEvent.Type.Resize, QtCore.QEvent.Type.Show):
            self.place()
        return False

    def axis_changed(self, axis: str) -> None:
        """
        Update the scale default after selecting an axis field.

        Parameters
        ----------
        axis : str
            Axis identifier, x or y.
        """
        self.logs[axis].blockSignals(True)
        self.logs[axis].setChecked(
            self.axes[axis].currentData() in ("densities", "temperatures", "masses")
        )
        self.logs[axis].blockSignals(False)
        self.request_update()

    def request_update(self, *_: object) -> None:
        """
        Schedule a scatter refresh after pending control changes.

        Parameters
        ----------
        *_ : object
            Ignored positional signal arguments.
        """
        if self._closing:
            return
        self._revision += 1
        self._dirty = True
        if self.view.cube_tool.bounds is None:
            self.timer.stop()
            self.hide()
            self.data = None
            self._membership = {}
            self._membership_positions = None
            self._membership_revision = None
            return
        tool = self.view.cube_tool
        self.title.setText(
            " · ".join(
                f'<span style="color:{box.color}">Box {box.id}{" *" if box is tool.active_box else ""}</span>'
                for box in tool.boxes
            )
        )
        self.title.setWordWrap(True)
        self.show()
        self.raise_()
        if self.view.cube_tool.drag is not None:
            self.timer.stop()
            self.status.setText("Release cube to update selection")
            return
        self.status.setText("Updating selection…")
        if not self.timer.isActive():
            self.timer.start(80)

    def launch(self) -> None:
        """Start a background read for the current cube and axis selections."""
        if (
            self._closing
            or self._task is not None
            or self.view.cube_tool.bounds is None
            or self.view.cube_tool.drag is not None
        ):
            return
        view = self.view
        galaxy = view.galaxy
        self._galaxies[id(galaxy)] = galaxy
        revision = self._revision
        buffer = cast(gfx.Geometry, view.points.geometry).positions
        positions, positions_revision = buffer.data, buffer.rev
        boxes = [
            (
                box.id,
                box.color,
                (
                    box.centre.copy() - box.side_length / 2,
                    box.centre.copy() + box.side_length / 2,
                ),
            )
            for box in view.cube_tool.boxes
        ]
        names = tuple(self.axes[a].currentData() for a in ("x", "y"))
        logs = self.logs["x"].isChecked(), self.logs["y"].isChecked()
        self._dirty = False
        box_keys = tuple(
            (identity, color, tuple(tuple(v) for v in bounds))
            for identity, color, bounds in boxes
        )
        display_key = (
            id(galaxy),
            id(positions),
            positions_revision,
            box_keys,
            names,
            logs,
        )
        if self.data is not None and display_key == self._display_key:
            self.status.setText(self._display_status)
            return
        previous = (
            self._membership
            if self._membership_positions is positions
            and self._membership_revision == positions_revision
            else {}
        )

        def read() -> tuple[dict, tuple[str, str], dict[tuple, np.ndarray]]:
            """
            Read scatter values and unit labels for the selected boxes.

            Returns
            -------
            tuple
                Scatter values, unit labels and membership for the selected boxes.
            """
            membership = {}
            selections = []
            for key, (identity, color, bounds) in zip(box_keys, boxes):
                indices = previous.get(key)
                if indices is None:
                    indices = cube_indices(positions, bounds)
                membership[key] = indices
                selections.append((identity, color, bounds, indices))
            arrays, units = [np.empty(0), np.empty(0)], ["", ""]
            if any(len(indices) for _, _, _, indices in selections):
                for axis, name in enumerate(names):
                    if name is None:
                        raise ValueError("No numeric particle properties are available")
                    cache_key = (id(galaxy), name)
                    if cache_key not in self._cache:
                        self._cache[cache_key] = load_property(
                            galaxy,
                            view.particle_type,
                            self.properties[name],
                            len(positions),
                        )
                    values, unit = self._cache[cache_key]
                    arrays[axis], units[axis] = values, unit
            series = [
                dict(
                    scatter_data(
                        positions, bounds, arrays[0], arrays[1], *logs, indices=indices
                    ),
                    color=color,
                    box_id=identity,
                )
                for identity, color, bounds, indices in selections
            ]
            return combine_box_data(series, logs), (units[0], units[1]), membership

        def apply(
            result: tuple[dict, tuple[str, str], dict[tuple, np.ndarray]],
        ) -> None:
            """
            Apply a completed worker result to the scene.

            Parameters
            ----------
            result : tuple[dict, tuple[str, str]]
                Values returned by the background worker.
            """
            self.data, self.units, self._membership = result
            self._membership_positions = positions
            self._membership_revision = positions_revision
            data = self.data
            self.message = (
                "No particles in cube"
                if data["count"] == 0
                else "No valid values for these axes"
                if data["valid"] == 0
                else ""
            )
            text = f"{data['count']:,} {view.particle_type.replace('_', ' ')} particles · {data['valid']:,} valid"
            if len(boxes) > 1:
                text += " · overlaps counted per box"
            if data["excluded"]:
                text += f" · {data['excluded']:,} excluded"
            if len(data["x"]) < data["valid"]:
                text += f" · {len(data['x']):,} drawn"
            self.status.setText(text)
            self._display_key = display_key
            self._display_status = text
            self.plot.update()

        self._request_identity = (revision, galaxy)
        self._task = ReadTask(read, apply)
        self._task.signals.finished.connect(self.finish_read)
        QtCore.QThreadPool.globalInstance().start(self._task)

    def finish_read(self, payload: ReadResult) -> None:
        """
        Apply a completed worker result and refresh the interface.

        Parameters
        ----------
        payload : tuple
            Apply callback, result and error message emitted by the worker.
        """
        apply, result, error = payload
        revision, galaxy = self._request_identity
        self._task = None
        if self._closing:
            if self.view.window is not None:
                self.view.window.close()
            return
        if (
            revision == self._revision
            and galaxy is self.view.galaxy
            and self.view.cube_tool.bounds is not None
        ):
            if error is None and apply is not None:
                apply(result)
            elif error is not None:
                self.data = None
                self.message = "Choose another property"
                self.status.setText(error)
                self.plot.update()
        self.prune_snapshots()
        if self._dirty and self.view.cube_tool.bounds is not None:
            self.timer.start(0)

    def discard_previous_snapshots(self) -> None:
        # A worker may still be reading the previous snapshot. Release its
        # references only after it finishes, before launching the next read.
        """Release cached fields belonging to previous snapshots."""
        self._discard_snapshots = True
        if self._task is None:
            self.prune_snapshots()

    def prune_snapshots(self) -> None:
        """Release cached arrays no longer needed by the active snapshot."""
        if not getattr(self, "_discard_snapshots", False):
            return
        identity = id(self.view.galaxy)
        self._cache = {
            key: value for key, value in self._cache.items() if key[0] == identity
        }
        self._galaxies = {
            key: value for key, value in self._galaxies.items() if key == identity
        }
        self._discard_snapshots = False

    def shutdown(self) -> bool:
        """
        Stop scheduling scatter work and report whether the worker is idle.

        Returns
        -------
        bool
            Stop scheduling scatter work and report whether the worker is idle.
        """
        self._closing = True
        self.timer.stop()
        return self._task is None
