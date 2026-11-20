"""Native overlay controls for the swiftvis rendering canvas."""

from __future__ import annotations

from collections.abc import Callable
from logging import getLogger
from math import sqrt
from typing import TYPE_CHECKING, Literal, TypeVar

if TYPE_CHECKING:
    from swiftvis.viewer import ParticleView

    from .scatter import CubeScatter

import numpy as np
import pygfx as gfx
from matplotlib import colormaps
from PySide6 import QtCore, QtGui, QtWidgets
from rendercanvas.qt import QRenderWidget

from .mapping import DEFAULT_POINT_COLORMAPS, NUMBER_DENSITY
from .ui_actions import ReadResult, ReadTask
from .viewer import GridBlendMode, sph_fields

ReadValue = TypeVar("ReadValue")
DEBUG_LABEL_WIDTH = 21
VIEWER_INPUT_EVENTS = frozenset(
    {
        QtCore.QEvent.Type.KeyPress,
        QtCore.QEvent.Type.KeyRelease,
        QtCore.QEvent.Type.Shortcut,
        QtCore.QEvent.Type.InputMethod,
        QtCore.QEvent.Type.MouseButtonPress,
        QtCore.QEvent.Type.MouseButtonRelease,
        QtCore.QEvent.Type.MouseButtonDblClick,
        QtCore.QEvent.Type.MouseMove,
        QtCore.QEvent.Type.Wheel,
        QtCore.QEvent.Type.TouchBegin,
        QtCore.QEvent.Type.TouchUpdate,
        QtCore.QEvent.Type.TouchEnd,
        QtCore.QEvent.Type.TabletPress,
        QtCore.QEvent.Type.TabletMove,
        QtCore.QEvent.Type.TabletRelease,
        QtCore.QEvent.Type.NativeGesture,
    }
)


def paint_control(
    widget: QtWidgets.QWidget, state: tuple, draw: Callable[[QtGui.QPainter], None]
) -> None:
    """
    Reuse unchanged native overlay artwork for canvas repaint requests.

    Parameters
    ----------
    widget : QtWidgets.QWidget
        Widget whose cached artwork is drawn.
    state : tuple
        Control state used to identify reusable artwork.
    draw : Callable[[QtGui.QPainter], None]
        Callback painting the control into its cached pixmap.
    """
    ratio = widget.devicePixelRatioF()
    key = (state, widget.width(), widget.height(), ratio, widget.font().toString())
    pixmap: QtGui.QPixmap | None = getattr(widget, "_control_pixmap", None)
    if pixmap is None or key != getattr(widget, "_control_key", None):
        pixmap = QtGui.QPixmap(
            round(widget.width() * ratio), round(widget.height() * ratio)
        )
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        raster = QtGui.QPainter(pixmap)
        draw(raster)
        raster.end()
        setattr(widget, "_control_pixmap", pixmap)
        setattr(widget, "_control_key", key)
    painter = QtGui.QPainter(widget)
    painter.drawPixmap(0, 0, pixmap)


class _Panel(QtWidgets.QFrame):
    """Keep interactions with panel backgrounds away from the 3D canvas."""

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        """
        Consume a mouse press on the overlay panel.

        Parameters
        ----------
        event : QtGui.QMouseEvent
            Event supplied by the rendering or window system.
        """
        event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        """
        Consume pointer motion on the overlay panel.

        Parameters
        ----------
        event : QtGui.QMouseEvent
            Event supplied by the rendering or window system.
        """
        event.accept()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        """
        Consume a mouse release on the overlay panel.

        Parameters
        ----------
        event : QtGui.QMouseEvent
            Event supplied by the rendering or window system.
        """
        event.accept()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        """
        Consume a wheel event on the overlay panel.

        Parameters
        ----------
        event : QtGui.QWheelEvent
            Event supplied by the rendering or window system.
        """
        event.accept()


class ScopePill(_Panel):
    """
    Exclusive particle-scope buttons, using the viewer's overlay palette.

    Parameters
    ----------
    parent : QtWidgets.QWidget
        Parent widget owning the control.
    """

    selected = QtCore.Signal(bool)

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        """
        Create the scope selector controls.

        Parameters
        ----------
        parent : QtWidgets.QWidget
            Canvas containing the scope selector.
        """
        super().__init__(parent)
        self.setObjectName("particle_scope")
        self.setFixedSize(164, 36)
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for all_cells, title, tooltip in (
            (False, "Halo", "Only particles bound to the selected halo"),
            (
                True,
                "Cell",
                "All particles in the loaded region, including neighbouring and unbound particles",
            ),
        ):
            button = QtWidgets.QToolButton(self)
            button.setText(title)
            button.setObjectName("scope_all" if all_cells else "scope_halo")
            button.setToolTip(tooltip)
            button.setAccessibleName(tooltip)
            button.setCheckable(True)
            button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
            button.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Expanding,
                QtWidgets.QSizePolicy.Policy.Expanding,
            )
            self.group.addButton(button, int(all_cells))
            self.buttons[all_cells] = button
            layout.addWidget(button)
        self.buttons[False].setChecked(True)
        self.group.idClicked.connect(lambda index: self.selected.emit(bool(index)))
        self.setStyleSheet("""
            QFrame#particle_scope { background: rgba(12, 17, 25, 230);
                border: 1px solid #394555; border-radius: 18px; }
            QFrame#particle_scope QToolButton { background: transparent; border: none;
                border-radius: 13px; padding: 0; color: #9ca9b7; }
            QFrame#particle_scope QToolButton:hover { background: #202b39; color: #e7edf3; }
            QFrame#particle_scope QToolButton:checked { background: #263a43; color: #b7e6eb; }
            QFrame#particle_scope QToolButton:focus { border: 1px solid #8bcad5; }
            QFrame#particle_scope QToolButton:disabled { color: #536171; }
        """)

    def set_scope(self, all_cells: bool, available: bool) -> None:
        """
        Update the selected particle scope and its availability.

        Parameters
        ----------
        all_cells : bool
            True for the cell selection; False for bound halo particles.
        available : bool
            Whether both particle scopes are available.
        """
        if not self.buttons[bool(all_cells)].isChecked():
            self.buttons[bool(all_cells)].setChecked(True)
        if self.isEnabled() != available:
            self.setEnabled(available)
        tooltip = (
            ""
            if available
            else "Changing particle scope requires a halo catalogue with a bound-particle selection"
        )
        if self.toolTip() != tooltip:
            self.setToolTip(tooltip)


class HaloToggle(QtWidgets.QCheckBox):
    """
    A native checkbox painted as the button at the end of the halo bar.

    Parameters
    ----------
    text : str
        Text displayed by the control.
    """

    def __init__(self, text: str = "Haloes") -> None:
        """
        Create the styled toggle.

        Parameters
        ----------
        text : str
            Label displayed beside the toggle.
        """
        super().__init__(text)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(88, 40)

    def hitButton(self, pos: QtCore.QPoint) -> bool:
        """
        Return whether the pointer lies inside the toggle button.

        Parameters
        ----------
        pos : QtCore.QPoint
            Pointer position in widget coordinates.

        Returns
        -------
        bool
            Whether the pointer lies inside the toggle button.
        """
        return self.rect().contains(pos)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """
        Paint the cached control artwork.

        Parameters
        ----------
        event : QtGui.QPaintEvent
            Event supplied by the rendering or window system.
        """
        paint_control(
            self,
            (
                self.text(),
                self.isChecked(),
                self.isEnabled(),
                self.underMouse(),
                self.hasFocus(),
            ),
            self.draw_button,
        )

    def draw_button(self, painter: QtGui.QPainter) -> None:
        """
        Paint the halo visibility toggle artwork.

        Parameters
        ----------
        painter : QtGui.QPainter
            Painter used to draw the control.
        """
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(0.45)
        font = painter.font()
        font.setWeight(QtGui.QFont.Weight.DemiBold)
        font.setPixelSize(12)
        painter.setFont(font)
        rect = QtCore.QRectF(6, 6, self.width() - 12, self.height() - 12)
        painter.setPen(QtGui.QPen(QtGui.QColor("#465361"), 1))
        painter.setBrush(QtGui.QColor("#263340" if self.underMouse() else "#202b39"))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(QtGui.QColor("#e7edf3" if self.isChecked() else "#9ca9b7"))
        painter.drawText(rect, QtCore.Qt.AlignmentFlag.AlignCenter, self.text())
        if self.hasFocus():
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor("#a6dce5"), 1))
            painter.drawRoundedRect(rect.adjusted(2, 2, -2, -2), 3, 3)


class _HaloSlider(QtWidgets.QSlider):
    """Paint a thin track without the platform's filled slider background."""

    def handle_rect(self) -> QtCore.QRect:
        """
        Return the native slider handle rectangle.

        Returns
        -------
        QtCore.QRect
            The native slider handle rectangle.
        """
        option = QtWidgets.QStyleOptionSlider()
        self.initStyleOption(option)
        return self.style().subControlRect(
            QtWidgets.QStyle.ComplexControl.CC_Slider,
            option,
            QtWidgets.QStyle.SubControl.SC_SliderHandle,
            self,
        )

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """
        Paint the cached control artwork.

        Parameters
        ----------
        event : QtGui.QPaintEvent
            Event supplied by the rendering or window system.
        """
        paint_control(
            self,
            (
                self.value(),
                self.minimum(),
                self.maximum(),
                self.isEnabled(),
                self.hasFocus(),
                self.layoutDirection(),
            ),
            self.draw_slider,
        )

    def draw_slider(self, painter: QtGui.QPainter) -> None:
        """
        Paint the slider track and handle.

        Parameters
        ----------
        painter : QtGui.QPainter
            Painter used to draw the control.
        """
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(0.35)
        centre = self.handle_rect().center()
        y = float(centre.y())
        painter.setPen(
            QtGui.QPen(
                QtGui.QColor("#465361"),
                3,
                QtCore.Qt.PenStyle.SolidLine,
                QtCore.Qt.PenCapStyle.RoundCap,
            )
        )
        painter.drawLine(QtCore.QPointF(6, y), QtCore.QPointF(self.width() - 6, y))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QColor("#8bcad5"))
        painter.drawEllipse(QtCore.QPointF(centre), 5, 5)
        if self.hasFocus():
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            painter.setPen(QtGui.QPen(QtGui.QColor("#b7e6eb"), 1))
            painter.drawEllipse(QtCore.QPointF(centre), 8, 8)


class HaloMassControl(QtWidgets.QWidget):
    """A mass slider with a hover-only readout following its handle."""

    def __init__(self) -> None:
        """Build the slider and its readout."""
        super().__init__()
        self.setFixedHeight(80)
        self.slider = _HaloSlider(QtCore.Qt.Orientation.Horizontal, self)
        self.slider.setFixedHeight(28)
        self.slider.setMouseTracking(True)
        self.slider.setAccessibleName("Minimum halo mass M200c")
        self.slider.setStyleSheet(
            "QSlider::handle:horizontal { width: 12px; margin: -5px 0; }"
        )
        self.label = QtWidgets.QLabel(self)
        self.label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.label.setStyleSheet(
            "QLabel { background: #0c1119; color: #e7edf3; "
            "border: 1px solid #465361; border-radius: 4px; padding: 3px 7px; }"
        )
        self.label.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.label.hide()
        self._readout_key = None
        self.slider.installEventFilter(self)
        # The size/mass setters position the bubble after changing its text.
        # Doing that here too would lay out the old text on every value change.
        self.slider.sliderPressed.connect(self.position_readout)
        self.slider.sliderReleased.connect(self.position_readout)
        self.set_mass(0.0)

    def set_mass(self, mass: float | None) -> None:
        """
        Update the halo mass readout in solar masses.

        Parameters
        ----------
        mass : float | None
            Halo mass in solar masses, or None when unavailable.
        """
        if mass is None or mass == 0:
            text = "All masses"
        else:
            exponent = int(np.floor(np.log10(mass)))
            text = f"{mass / 10.0**exponent:.3g}×10<sup>{exponent}</sup> M☉"
        self.set_readout(
            text,
            f"Minimum M200c: {mass:.3g} solar masses"
            if mass
            else "All masses, including unavailable masses",
        )

    def set_readout(self, text: str, description: str) -> None:
        """
        Set the readout text and accessible description.

        Parameters
        ----------
        text : str
            Text displayed by the control.
        description : str
            Accessible description for the readout.
        """
        if (
            self.label.text() == text
            and self.slider.accessibleDescription() == description
        ):
            return
        self.label.setText(text)
        self.label.adjustSize()
        self.slider.setAccessibleDescription(description)
        self._readout_key = None
        self.position_readout()

    def position_readout(self, *_: object) -> None:
        """
        Position the readout relative to the slider handle.

        Parameters
        ----------
        *_ : object
            Ignored positional signal arguments.
        """
        hovered = self.slider.isVisible() and self.slider.rect().contains(
            self.slider.mapFromGlobal(QtGui.QCursor.pos())
        )
        visible = self.slider.isEnabled() and (hovered or self.slider.isSliderDown())
        if not visible:
            if not self.label.isHidden():
                self.label.hide()
                if self.label.parentWidget() is self:
                    self.update()
            self._readout_key = None
            return
        parent = self.label.parentWidget()
        assert parent is not None
        local = parent is self
        origin = self.slider.mapTo(parent, QtCore.QPoint())
        key = (
            origin.x(),
            origin.y(),
            self.slider.width(),
            self.slider.height(),
            self.width(),
            self.slider.value(),
            self.label.width(),
            self.label.height(),
        )
        if key == self._readout_key and not self.label.isHidden():
            return
        x = self.slider.x() + self.slider.handle_rect().center().x()
        left = max(
            0, min(self.width() - self.label.width(), x - self.label.width() // 2)
        )
        position = (
            QtCore.QPoint(left, 46)
            if local
            else self.mapTo(parent, QtCore.QPoint(left, -self.label.height() - 3))
        )
        self._readout_key = key
        if self.label.pos() != position:
            self.label.move(position)
        if self.label.isHidden():
            self.label.show()
            if not local:
                self.label.raise_()
        if local:
            self.update()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """
        Update the control layout after resizing.

        Parameters
        ----------
        event : QtGui.QResizeEvent
            Event supplied by the rendering or window system.
        """
        self.slider.setGeometry(8, 7, max(0, self.width() - 16), 28)
        self.position_readout()
        super().resizeEvent(event)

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
        if event.type() in (
            QtCore.QEvent.Type.Enter,
            QtCore.QEvent.Type.Leave,
            QtCore.QEvent.Type.MouseMove,
            QtCore.QEvent.Type.EnabledChange,
        ):
            self.position_readout()
        return False

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """
        Paint the cached control artwork.

        Parameters
        ----------
        event : QtGui.QPaintEvent
            Event supplied by the rendering or window system.
        """
        if not self.label.isHidden():
            painter = QtGui.QPainter(self)
            painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
            painter.setPen(QtCore.Qt.PenStyle.NoPen)
            painter.setBrush(QtGui.QColor("#0c1119"))
            x = self.slider.x() + self.slider.handle_rect().center().x()
            painter.setPen(QtGui.QPen(QtGui.QColor("#465361"), 1))
            painter.drawPolygon(
                QtGui.QPolygonF(
                    [
                        QtCore.QPointF(x, 40),
                        QtCore.QPointF(x - 5, 46),
                        QtCore.QPointF(x + 5, 46),
                    ]
                )
            )


class HaloBar(_Panel):
    """
    Expand the grey load button into a single connected button/slider bar.

    Parameters
    ----------
    parent : QtWidgets.QWidget
        Parent widget owning the control.
    reposition : Callable[[], None]
        Callback that repositions the overlay after a size change.
    """

    def __init__(
        self, parent: QtWidgets.QWidget, reposition: Callable[[], None]
    ) -> None:
        """
        Build the hover-revealed control bar.

        Parameters
        ----------
        parent : QtWidgets.QWidget
            Widget containing the control bar.
        reposition : Callable[[], None]
            Callback to reposition the overlay after resizing.
        """
        super().__init__(parent)
        self.setObjectName("halo_overlay")
        self.setStyleSheet(
            "QFrame#halo_overlay { background: transparent; border: none; }"
        )
        self.setFixedSize(92, 80)
        self.toggle: QtWidgets.QCheckBox | None = None
        self.control: HaloMassControl | None = None
        self.reveal = 0.0
        self._expanded = False
        self._available = False
        self._hovered = False
        self.center_width = 0
        self._fit_key = None
        self.reposition = reposition
        self.animation = QtCore.QVariantAnimation(self)
        self.animation.setDuration(240)
        self.animation.setEasingCurve(QtCore.QEasingCurve.Type.InOutCubic)
        self.animation.valueChanged.connect(self.animate)

    def attach(self, toggle: QtWidgets.QCheckBox, control: HaloMassControl) -> None:
        """
        Attach viewer state and connect its controls.

        Parameters
        ----------
        toggle : QtWidgets.QCheckBox
            Visibility toggle to place in the control bar.
        control : HaloMassControl
            Widget whose state or layout is updated.
        """
        self.toggle, self.control = toggle, control
        toggle.setParent(self)
        control.setParent(self)
        self.opacity = QtWidgets.QGraphicsOpacityEffect(control)
        control.setGraphicsEffect(self.opacity)
        self.opacity.setEnabled(False)
        control.slider.sliderPressed.connect(self.update_reveal)
        control.slider.sliderReleased.connect(self.update_reveal)
        toggle.show()
        self._fit_key = None
        self.animate(0.0)

    def set_expanded(self, expanded: bool) -> None:
        """
        Set whether the control bar is expanded.

        Parameters
        ----------
        expanded : bool
            Whether to show the expanded control.
        """
        self._available = expanded
        self.update_reveal()

    def update_reveal(self) -> None:
        """Update the expanded state from hover and popup state."""
        dragging = self.control is not None and self.control.slider.isSliderDown()
        colormap = getattr(self.control, "colormap", None)
        popup_open = colormap is not None and colormap.popup_open
        expanded = self._available and (self._hovered or dragging or popup_open)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self.animation.stop()
        self.animation.setStartValue(self.reveal)
        self.animation.setEndValue(1.0 if expanded else 0.0)
        self.animation.start()

    def enterEvent(self, event: QtGui.QEnterEvent) -> None:
        """
        Reveal the control when the pointer enters.

        Parameters
        ----------
        event : QtGui.QEnterEvent
            Event supplied by the rendering or window system.
        """
        self._hovered = True
        self.update_reveal()
        super().enterEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        # Resizing and reanchoring happen in the same animation frame. Wait
        # until both finish before treating a temporary leave as a real exit.
        """
        Update the control when the pointer leaves.

        Parameters
        ----------
        event : QtCore.QEvent
            Event supplied by the rendering or window system.
        """
        QtCore.QTimer.singleShot(0, self.check_hover)
        super().leaveEvent(event)

    def check_hover(self) -> None:
        """Recheck pointer hover after a control transition."""
        self._hovered = self.rect().contains(self.mapFromGlobal(QtGui.QCursor.pos()))
        self.update_reveal()

    def animate(self, value: float) -> None:
        """
        Apply the current reveal animation fraction.

        Parameters
        ----------
        value : float
            Reveal animation fraction between zero and one.
        """
        self.reveal = float(value)
        self.fit_width()
        self.update()
        self.reposition()

    def fit_width(self) -> None:
        """Resize the control bar to fit its contents."""
        parent = self.parentWidget()
        assert parent is not None
        key = (parent.width(), self.center_width, self.reveal)
        if key == self._fit_key:
            return
        self._fit_key = key
        # Leave a gap beside the centered scope pill on smaller windows.
        full_width = min(360, max(92, (parent.width() - self.center_width) // 2 - 32))
        self.setFixedWidth(92 + round((full_width - 92) * self.reveal))
        if self.toggle is not None and self.control is not None:
            # Keep the button stationary at the right edge as the slider opens
            # to its left, so expansion cannot move it out from under the mouse.
            self.toggle.move(self.width() - 90, 2)
            self.control.setGeometry(0, 0, max(0, self.width() - 92), 80)
            self.control.setVisible(self.reveal > 0.15)
            self.update_opacity()
            self.control.position_readout()

    def update_opacity(self) -> None:
        # Avoid an offscreen compositing pass once the reveal has settled.
        """Fade controls according to their reveal state."""
        animating = 0 < self.reveal < 1
        if self.opacity.isEnabled() != animating:
            self.opacity.setEnabled(animating)
        if animating and self.opacity.opacity() != self.reveal:
            self.opacity.setOpacity(self.reveal)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """
        Paint the background as the controls come into view.

        Parameters
        ----------
        event : QtGui.QPaintEvent
            Event supplied by the rendering or window system.
        """
        if self.control is None or self.control.isHidden():
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setBrush(QtGui.QColor(12, 17, 25, round(230 * self.reveal)))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        height = min(43, self.height() - 1)
        painter.drawRoundedRect(QtCore.QRectF(0.5, 0.5, self.width() - 1, height), 8, 8)


class _PointColormapCombo(QtWidgets.QComboBox):
    """
    Keep the hover row open while its popup owns pointer/keyboard input.

    Parameters
    ----------
    parent : QtWidgets.QWidget
        Parent widget owning the control.
    """

    popup_changed = QtCore.Signal(bool)

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        """
        Create a colormap menu owned by the control bar.

        Parameters
        ----------
        parent : QtWidgets.QWidget
            Widget containing the menu.
        """
        super().__init__(parent)
        self.popup_open = False

    def set_popup_open(self, opened: bool) -> None:
        """
        Track popup visibility while retaining the control reveal.

        Parameters
        ----------
        opened : bool
            Whether the colormap popup is visible.
        """
        if opened != self.popup_open:
            self.popup_open = opened
            self.popup_changed.emit(opened)

    def showPopup(self) -> None:
        """Show the colormap popup and retain the expanded control."""
        self.set_popup_open(True)
        super().showPopup()
        # Selection, Escape and an outside click can close the Qt popup
        # directly; track its lifetime as well as explicit hidePopup calls.
        self.view().window().installEventFilter(self)

    def hidePopup(self) -> None:
        """Hide the colormap popup and release the expanded control."""
        super().hidePopup()
        self.set_popup_open(False)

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
        if event.type() in (QtCore.QEvent.Type.Hide, QtCore.QEvent.Type.Close):
            self.set_popup_open(False)
        return super().eventFilter(watched, event)


class PointSizeControl(HaloMassControl):
    """
    Use the same slider and hover bubble for point diameter.

    Parameters
    ----------
    name : str
        Particle field, layer or attribute name.
    """

    def __init__(self, name: str) -> None:
        """
        Build the point-diameter slider and readout.

        Parameters
        ----------
        name : str
            Particle layer controlled by the slider.
        """
        super().__init__()
        self.slider.setObjectName(f"{name}_point_size")
        self.slider.setAccessibleName(f"{name.replace('_', ' ')} point diameter")
        self.slider.setRange(1, 200)
        self.slider.setValue(1)
        self.slider.valueChanged.connect(lambda value: self.set_size(value / 10))
        self.set_size(0.1)
        self.colormap = _PointColormapCombo(self)
        self.colormap.setObjectName(f"{name}point_colormap")
        self.colormap.setAccessibleName(f"{name.replace('_', ' ')} point colormap")
        self.colormap.setToolTip("Colour map for logarithmic projected number density")
        self.colormap.addItems(sorted(colormaps))
        self.colormap.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.layout_slider()

    def set_size(self, size: float) -> None:
        """
        Update the point diameter readout in logical pixels.

        Parameters
        ----------
        size : float
            Size used by this control or renderer.
        """
        self.set_readout(f"{size:g} px", f"Point diameter: {size:g} screen pixels")

    def add_dot_mode_button(self, callback: Callable[[bool], None]) -> None:
        """
        Add the gas point-mode toggle and connect its callback.

        Parameters
        ----------
        callback : Callable[[bool], None]
            Callback receiving the gas point-mode toggle state.
        """
        self.mode_button = QtWidgets.QToolButton(self)
        self.mode_button.setObjectName("fixed_gas_dots")
        self.mode_button.setText("Dots")
        self.mode_button.setCheckable(True)
        self.mode_button.setAccessibleName("Render gas as fixed-size dots")
        self.mode_button.setToolTip(
            "Switch between SPH projection and fixed-size gas dots"
        )
        self.mode_button.setStyleSheet(
            "QToolButton:checked { background: #263a43; color: #b7e6eb; border-color: #638994; }"
        )
        self.mode_button.toggled.connect(callback)
        self.slider.setToolTip(
            "Dot diameter in screen pixels; applied when Dots is selected"
        )
        self.layout_slider()

    def layout_slider(self) -> None:
        """Lay out the slider and point-mode button."""
        dots_width = 56 if hasattr(self, "mode_button") else 0
        map_width = 128 if hasattr(self, "colormap") else 0
        gap = 8 if map_width else 0
        slider_width = max(0, self.width() - 16 - dots_width - map_width - gap)
        y = (self.height() - 28) // 2
        self.slider.setGeometry(8, y, slider_width, 28)
        if map_width:
            self.colormap.setGeometry(8 + slider_width + gap, y + 1, map_width, 26)
        if dots_width:
            self.mode_button.setGeometry(max(0, self.width() - 56), y + 1, 48, 26)
        self.position_readout()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """
        Update the control layout after resizing.

        Parameters
        ----------
        event : QtGui.QResizeEvent
            Event supplied by the rendering or window system.
        """
        self.layout_slider()
        QtWidgets.QWidget.resizeEvent(self, event)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        # The size bubble lives above this row, directly on the canvas.
        """
        Paint the cached control artwork.

        Parameters
        ----------
        event : QtGui.QPaintEvent
            Event supplied by the rendering or window system.
        """
        pass


class PointLayerBar(HaloBar):
    """
    Reveal a slider to the right of each stationary, left-aligned button.

    Parameters
    ----------
    parent : QtWidgets.QWidget
        Parent widget owning the control.
    reposition : Callable[[], None]
        Callback that repositions the overlay after a size change.
    name : str
        Particle field, layer or attribute name.
    """

    def __init__(
        self, parent: QtWidgets.QWidget, reposition: Callable[[], None], name: str
    ) -> None:
        """
        Build a point-layer bar with its colormap control.

        Parameters
        ----------
        parent : QtWidgets.QWidget
            Widget containing the control bar.
        reposition : Callable[[], None]
            Callback to reposition the overlay after resizing.
        name : str
            Particle layer controlled by the bar.
        """
        super().__init__(parent, reposition)
        self.setObjectName(f"{name}_layer_overlay")
        self.setStyleSheet(
            f"QFrame#{self.objectName()} {{ background: transparent; border: none; }}"
        )
        self.setFixedSize(92, 36)

    def attach(self, toggle: QtWidgets.QCheckBox, control: HaloMassControl) -> None:
        """
        Attach viewer state and connect its controls.

        Parameters
        ----------
        toggle : QtWidgets.QCheckBox
            Visibility toggle to place in the control bar.
        control : HaloMassControl
            Widget whose state or layout is updated.
        """
        font = QtGui.QFont(toggle.font())
        font.setWeight(QtGui.QFont.Weight.DemiBold)
        font.setPixelSize(12)
        # The painted button is inset by 6 px on each side; leave 12 px
        # between its border and the text, regardless of the label's length.
        toggle.setFixedWidth(
            QtGui.QFontMetrics(font).horizontalAdvance(toggle.text()) + 36
        )
        parent = self.parentWidget()
        assert parent is not None
        control.label.setParent(parent.parentWidget())
        control.label.hide()
        control.setFixedHeight(self.height())
        super().attach(toggle, control)
        if isinstance(control, PointSizeControl):
            control.colormap.popup_changed.connect(lambda _open: self.update_reveal())

    def layout_control(self) -> None:
        """Lay out the point layer controls inside the bar."""
        if self.toggle is not None and self.control is not None:
            self.toggle.move(2, (self.height() - self.toggle.height()) // 2)
            start = self.toggle.width() + 4
            self.control.setGeometry(
                start, 0, max(0, self.width() - start), self.height()
            )
            self.control.setVisible(self.reveal > 0.15)
            self.update_opacity()
            self.control.position_readout()

    def animate(self, value: float) -> None:
        """
        Apply the current reveal animation fraction.

        Parameters
        ----------
        value : float
            Reveal animation fraction between zero and one.
        """
        self.reveal = float(value)
        base = self.toggle.width() + 4 if self.toggle is not None else 92
        self.setFixedWidth(base + round(330 * self.reveal))
        self.layout_control()
        self.update()
        self.reposition()
        if self.control is not None:
            self.control.position_readout()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """
        Update the control layout after resizing.

        Parameters
        ----------
        event : QtGui.QResizeEvent
            Event supplied by the rendering or window system.
        """
        self.layout_control()
        super().resizeEvent(event)


class MappingHistogram(QtWidgets.QWidget):
    """
    The histogram and LUT share a physical value axis, including clipped tails.

    Parameters
    ----------
    view : ParticleView
        Viewer whose scene, selection and controls are used.
    parent : QtWidgets.QWidget
        Parent widget owning the control.
    """

    def __init__(self, view: ParticleView, parent: QtWidgets.QWidget) -> None:
        """
        Create a histogram for the active colour mapping.

        Parameters
        ----------
        view : ParticleView
            Viewer supplying histogram and colour state.
        parent : QtWidgets.QWidget
            Widget containing the histogram.
        """
        super().__init__(parent)
        self.view = view
        self.setObjectName("projected_value_histogram")
        self.setFixedHeight(102)
        self.setMinimumWidth(240)
        self.setToolTip(
            "Covered projected pixels. Gold markers show the colour limits; "
            "the strip uses the same value axis as the histogram."
        )
        self._render_key = None
        self._pixmap = None
        self._counts = None
        self._distribution_revision = 0

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        """
        Paint the cached control artwork.

        Parameters
        ----------
        event : QtGui.QPaintEvent
            Event supplied by the rendering or window system.
        """
        view = self.view
        splats = view.active_projection
        counts = None if splats is None else splats.histogram_counts
        if counts is not self._counts:
            if (
                counts is None
                or self._counts is None
                or not np.array_equal(counts, self._counts)
            ):
                self._distribution_revision += 1
            self._counts = counts
        ratio = self.devicePixelRatioF()
        key = (
            self._distribution_revision,
            None if splats is None else splats.histogram_extent,
            view.color_by,
            view.cmap,
            view.logarithmic,
            view.value_range,
            view.dot_mode,
            self.width(),
            self.height(),
            ratio,
            self.font().toString(),
        )
        if self._pixmap is None or key != self._render_key:
            pixmap = QtGui.QPixmap(
                round(self.width() * ratio), round(self.height() * ratio)
            )
            pixmap.setDevicePixelRatio(ratio)
            pixmap.fill(QtCore.Qt.GlobalColor.transparent)
            raster = QtGui.QPainter(pixmap)
            self.draw_plot(raster)
            raster.end()
            self._pixmap = pixmap
            self._render_key = key
            # Keep the array alive so a later distribution cannot reuse its ID.
            self._counts = counts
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
        view = self.view
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        font = painter.font()
        font.setPointSizeF(9)
        painter.setFont(font)
        painter.setPen(QtGui.QColor("#9ca9b7"))
        if view.active_projection is None:
            painter.drawText(
                self.rect(),
                QtCore.Qt.AlignmentFlag.AlignCenter,
                "Waiting for projected pixels",
            )
            return
        counts = view.active_projection.histogram_counts.reshape(64, 16).sum(axis=1)
        total = int(counts.sum())
        plot = QtCore.QRectF(0, 4, self.width(), 76)
        lo, hi = view.active_projection.histogram_extent
        extent = np.array([lo, hi], dtype=float)
        limits = np.array(view.value_range, dtype=float)
        if view.logarithmic:
            extent = np.log(np.maximum(extent, np.finfo(float).tiny))
            limits = np.log(np.maximum(limits, np.finfo(float).tiny))
        values = np.linspace(extent[0], extent[1], 256)
        if limits[1] > limits[0]:
            normalized = np.clip((values - limits[0]) / (limits[1] - limits[0]), 0, 1)
        else:
            normalized = np.full(256, 0.5)
        colors = colormaps[view.cmap](normalized, bytes=True)
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        maximum = int(np.max(counts))
        if maximum:
            for i, count in enumerate(counts):
                height = plot.height() * float(count) / maximum
                painter.setBrush(QtGui.QColor(*map(int, colors[min(255, i * 4 + 2)])))
                painter.drawRect(
                    QtCore.QRectF(
                        plot.left() + i * plot.width() / 64,
                        plot.bottom() - height,
                        max(0.5, plot.width() / 64 - 0.5),
                        height,
                    )
                )
        else:
            painter.setPen(QtGui.QColor("#9ca9b7"))
            painter.drawText(
                plot, QtCore.Qt.AlignmentFlag.AlignCenter, "No valid projected pixels"
            )
        # Draw the strip at the exact same x positions as the histogram bins.
        gradient = QtGui.QLinearGradient(0, 0, self.width(), 0)
        for i, color in enumerate(colors):
            gradient.setColorAt(i / 255, QtGui.QColor(*map(int, color)))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.setBrush(QtGui.QBrush(gradient))
        painter.drawRect(QtCore.QRectF(0, 86, self.width(), 10))
        if total and extent[1] > extent[0]:
            painter.setPen(QtGui.QPen(QtGui.QColor("#ffd28a"), 1.3))
            for value in limits:
                if extent[0] <= value <= extent[1]:
                    x = (value - extent[0]) / (extent[1] - extent[0]) * plot.width()
                    painter.drawLine(
                        QtCore.QPointF(x, plot.top()), QtCore.QPointF(x, 96)
                    )


class OverlayWindow(QtWidgets.QWidget):
    """
    The ui_v2 canvas-first window, constructed without a sidebar.

    Parameters
    ----------
    application : QtWidgets.QApplication
        Qt application owning the event loop.
    """

    stars: QtWidgets.QCheckBox
    dark_matter: QtWidgets.QCheckBox
    black_holes: QtWidgets.QCheckBox

    def __init__(
        self,
        application: QtWidgets.QApplication,
        present_method: Literal["bitmap", "screen"] = "bitmap",
    ) -> None:
        """
        Build the native window and its controls.

        Parameters
        ----------
        application : QtWidgets.QApplication
            Qt application that owns the event loop.
        present_method : {"bitmap", "screen"}
            How rendercanvas presents the completed frame.
        """
        super().__init__()
        self.application = application
        self.view: ParticleView | None = None
        self._task = None
        self._closing = False
        self.scatter_widget: CubeScatter | None = None
        self.setWindowTitle("swiftvis · Particle viewer")
        self.resize(1250, 850)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.canvas = QRenderWidget(
            self, update_mode="continuous", max_fps=60, present_method=present_method
        )
        layout.addWidget(self.canvas)
        self.subtitle = QtWidgets.QLabel()
        self.quantity = QtWidgets.QComboBox()
        self.quantity.setObjectName("gas_quantity")
        self._quantity_fields: tuple[str, ...] = ()
        self.colormap = QtWidgets.QComboBox()
        self.colormap.setObjectName("gas_colormap")
        self.colormap.addItems(sorted(colormaps))
        self.logarithmic = QtWidgets.QCheckBox()
        self.logarithmic.setObjectName("logarithmic")
        self.auto_range = QtWidgets.QCheckBox()
        self.auto_range.setObjectName("automatic_colour_range")
        self.auto_range.setToolTip(
            "Use the 0.1 and 99.9 percentiles of covered projected pixels"
        )
        self.minimum = QtWidgets.QLineEdit()
        self.maximum = QtWidgets.QLineEdit()
        self.minimum.setPlaceholderText("Minimum")
        self.maximum.setPlaceholderText("Maximum")
        self.range_label = QtWidgets.QLabel()
        self.range_label.setWordWrap(True)
        self.gas_dots = QtWidgets.QCheckBox(self)
        self.gas_dots.setObjectName("gas_dot_mode")
        self.gas_dots.hide()
        self.point_size_controls = {}
        for name in ("gas", "stars", "dark_matter", "black_holes"):
            self.add_point_size_control(name, None)
            if name != "gas":
                control = QtWidgets.QCheckBox()
                control.setObjectName(f"show_{name}")
                setattr(self, name, control)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        self.progress.hide()
        self.cube_depth = QtWidgets.QDoubleSpinBox()
        self.cube_depth.setObjectName("cube_depth")
        self.cube_depth.setDecimals(6)
        self.cube_depth.setRange(0.000001, 1e12)
        self.cube_depth.setSuffix(" kpc")
        self.cube_depth.setKeyboardTracking(False)
        self.cube_depth.setToolTip(
            "Distance along the camera’s view to the cube centre"
        )
        self.cube_position = QtWidgets.QLabel("Click to place a cube")
        self.cube_position.setWordWrap(True)
        # rendercanvas enables text composition by default. On macOS this can
        # open the press-and-hold accent picker for camera movement keys.
        self.canvas.setAttribute(QtCore.Qt.WidgetAttribute.WA_InputMethodEnabled, False)
        self.setMinimumSize(900, 680)
        self._overlays: list[QtWidgets.QWidget] = []
        self._loading_message = None
        self._error_message = None
        self._mapping_key = self._layers_key = self._feedback_key = self._cube_key = (
            None
        )
        self._panel_size_keys = {}
        self.scope_pill = ScopePill(self.canvas)
        self.scope_pill.hide()
        self._overlays.append(self.scope_pill)
        self.scope_pill.selected.connect(self.select_scope)
        self.details_button = QtWidgets.QToolButton(self.canvas)
        self.details_button.setText("?")
        self.details_button.setToolTip("Cube controls and navigation help")
        self.details_button.setAccessibleName("Cube controls and navigation help")
        self.details_button.setCheckable(True)
        self.details_button.setFixedSize(28, 28)
        self._overlays.append(self.details_button)
        self.debug_panel, diagnostics = self.create_panel("debug_overlay")
        debug_font = QtGui.QFontDatabase.systemFont(
            QtGui.QFontDatabase.SystemFont.FixedFont
        )
        debug_font.setPixelSize(12)
        if not QtGui.QFontInfo(debug_font).fixedPitch():
            debug_font.setFamilies(
                ["Menlo", "Consolas", "DejaVu Sans Mono", "Courier New"]
            )
        self.debug_grid_status = QtWidgets.QLabel()
        diagnostics.addWidget(self.debug_grid_status)
        self.debug_readout = QtWidgets.QLabel()
        self.debug_readout.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        diagnostics.addWidget(self.debug_readout)
        self.resolution = QtWidgets.QComboBox()
        self.resolution.setObjectName("render_resolution")
        for percent in (25, 50, 75, 100):
            self.resolution.addItem(f"{percent}%", percent / 100)
        self.resolution.setCurrentIndex(self.resolution.findData(0.5))
        self.resolution.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToContents
        )
        self.resolution.setAccessibleName("Render ratio")
        render_ratio = QtWidgets.QHBoxLayout()
        render_ratio.setSpacing(0)
        render_ratio_label = QtWidgets.QLabel("Render ratio")
        render_ratio_label.setFixedWidth(
            QtGui.QFontMetrics(debug_font).horizontalAdvance(" " * DEBUG_LABEL_WIDTH)
        )
        render_ratio_label.setBuddy(self.resolution)
        render_ratio.addWidget(render_ratio_label)
        render_ratio.addWidget(self.resolution)
        render_ratio.addStretch()
        diagnostics.addLayout(render_ratio)
        self.debug_panel.hide()
        self.debug_sample_start: float | None = None
        self.debug_frame_count = 0
        grid_shortcut = QtGui.QShortcut(QtGui.QKeySequence("F2"), self)
        grid_shortcut.setAutoRepeat(False)
        grid_shortcut.activated.connect(self.toggle_grid)
        debug_shortcut = QtGui.QShortcut(QtGui.QKeySequence("F3"), self)
        debug_shortcut.setAutoRepeat(False)
        debug_shortcut.activated.connect(
            lambda: self.show_debug_overlay(self.debug_panel.isHidden())
        )

        self.details, detail = self.create_panel("selection_overlay")
        self.details.setMinimumWidth(290)
        detail.addWidget(self.subtitle)
        depth_label = QtWidgets.QLabel("Cube centre depth from camera")
        depth_label.setBuddy(self.cube_depth)
        detail.addWidget(depth_label)
        for widget in (self.cube_depth, self.cube_position):
            detail.addWidget(widget)
        help_label = QtWidgets.QLabel(
            "Click empty space to place a cube. Drag to size it as you place it.\n"
            "Click a cube to select it. Drag its body to move it.\n"
            "Drag a corner toward or away from the centre to resize.\n"
            "Alt-drag up or down to change the centre depth.\n"
            "Delete removes the selected cube. Esc cancels a drag.\n\n"
            "WASD moves the camera. Arrow keys look around.\n"
            "Space rises, Shift descends, and Q/E rolls.\n"
            "Scroll to adjust movement speed.\n\n"
            "F2 toggles the grid. F3 opens rendering diagnostics."
        )
        detail.addWidget(help_label)
        self.details.hide()
        self.details_button.toggled.connect(self.show_details)

        self.mapping_panel, mapping = self.create_panel("colour_mapping_overlay")
        self.mapping_panel.setFixedWidth(320)
        self.mapping_layout = mapping
        self.quantity.setAccessibleName("Colour quantity")
        self.colormap.setAccessibleName("Colormap")
        selectors = QtWidgets.QHBoxLayout()
        self.quantity.setMinimumWidth(0)
        self.colormap.setMinimumWidth(0)
        self.quantity.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self.colormap.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
        )
        selectors.addWidget(self.quantity, 1)
        selectors.addWidget(self.colormap, 1)
        mapping.addLayout(selectors)
        self.logarithmic.setText("Log scale")
        self.auto_range.setText("Auto range")
        toggles = QtWidgets.QHBoxLayout()
        toggles.addWidget(self.logarithmic)
        toggles.addWidget(self.auto_range)
        mapping.addLayout(toggles)
        limits = QtWidgets.QHBoxLayout()
        limits.addWidget(self.minimum)
        limits.addWidget(self.maximum)
        self.minimum.setAccessibleName("Minimum colour limit")
        self.maximum.setAccessibleName("Maximum colour limit")
        mapping.addLayout(limits)
        self.range_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        mapping.addWidget(self.range_label)
        # The new plot paints the gradient on its own shared value axis.

        self.points_panel, points = self.create_panel("point_layers_overlay")
        self.points_panel.setProperty("overlay", False)
        self.points_panel.setStyleSheet(
            "QFrame#point_layers_overlay { background: transparent; border: none; }"
        )
        points.setContentsMargins(0, 0, 0, 0)
        points.setSpacing(0)
        points.setDirection(QtWidgets.QBoxLayout.Direction.TopToBottom)
        self.point_bars = {}
        for name, attribute, title in (
            ("gas", "gas_dots", "Gas"),
            ("stars", "stars", "Stars"),
            ("dark_matter", "dark_matter", "Dark matter"),
            ("black_holes", "black_holes", "Black holes"),
        ):
            previous = getattr(self, attribute)
            button = HaloToggle(title)
            button.setObjectName(
                "gas_layer" if name == "gas" else previous.objectName()
            )
            button.setToolTip(previous.toolTip())
            if name == "gas":
                self.gas_layer_button = button
                button.toggled.connect(self.toggle_gas)
                self.point_size_controls[name][0].add_dot_mode_button(
                    previous.setChecked
                )
            else:
                previous.deleteLater()
                setattr(self, attribute, button)
            bar = PointLayerBar(self.points_panel, self.place_overlays, name)
            bar.attach(button, self.point_size_controls[name][0])
            points.addWidget(bar, 0, QtCore.Qt.AlignmentFlag.AlignLeft)
            self.point_bars[name] = bar

        self.feedback, feedback = self.create_panel("status_overlay")
        self.feedback.setFixedWidth(360)
        feedback.addWidget(self.status)
        feedback.addWidget(self.progress)
        self.status.setMaximumWidth(420)
        self.feedback.hide()
        self.application.installEventFilter(self)
        self.setStyleSheet("""
            QWidget { color: #e7edf3; font-size: 12px; }
            QFrame[overlay="true"] { background: rgba(12, 17, 25, 230);
                border: 1px solid #394555; border-radius: 8px; }
            QLabel, QCheckBox { background: transparent; border: none; }
            QComboBox, QLineEdit, QDoubleSpinBox, QToolButton {
                padding: 4px; background: #202b39; border: 1px solid #465361;
                border-radius: 4px; }
            QComboBox QAbstractItemView { background: #202b39;
                selection-background-color: #37677a; }
            QCheckBox { spacing: 5px; padding: 2px 0; }
            QCheckBox::indicator { width: 12px; height: 12px; background: #202b39;
                border: 1px solid #687889; border-radius: 3px; }
            QCheckBox::indicator:checked { background: #8bcad5; border-color: #8bcad5; }
            QCheckBox::indicator:disabled { border-color: #394555; background: #182029; }
            QCheckBox::indicator:checked:disabled { background: #638994; border-color: #638994; }
            QSlider { background: transparent; border: none; min-height: 18px; }
            QSlider::groove:horizontal { height: 3px; background: #465361; border: none; }
            QSlider::handle:horizontal { width: 10px; margin: -4px 0;
                border-radius: 5px; background: #8bcad5; }
            QSlider:disabled::handle:horizontal { background: #536171; }
            QProgressBar { border: none; background: #202b39; }
            QProgressBar::chunk { background: #70c7cf; }
            QWidget:disabled { color: #718093; }
        """)
        for widget in (
            self.debug_grid_status,
            self.debug_readout,
            render_ratio_label,
            self.resolution,
            self.resolution.view(),
        ):
            widget.setFont(debug_font)

    def create_panel(self, name: str) -> tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]:
        """
        Create a named overlay panel and its vertical layout.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.

        Returns
        -------
        tuple[QtWidgets.QFrame, QtWidgets.QVBoxLayout]
            Named panel and its vertical layout.
        """
        panel = _Panel(self.canvas)
        panel.setObjectName(name)
        panel.setProperty("overlay", True)
        layout = QtWidgets.QVBoxLayout(panel)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)
        self._overlays.append(panel)
        return panel, layout

    def add_point_size_control(
        self, name: str, layout: QtWidgets.QLayout | None
    ) -> None:
        """
        Add a visibility toggle and size control for a point layer.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.
        layout : QtWidgets.QLayout or None
            Layout receiving the controls, if provided.
        """
        control = PointSizeControl(name)
        if layout is not None:
            layout.addWidget(control)
        control.hide()
        control.slider.valueChanged.connect(
            lambda value: self.resize_points(name, value)
        )
        self.point_size_controls[name] = (control, control.slider, control.label)
        control.colormap.currentTextChanged.connect(
            lambda cmap: self.change_point_colormap(name, cmap)
        )

    def change_point_colormap(self, name: str, cmap: str | None) -> None:
        """
        Apply the colormap selected for a point layer.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.
        cmap : str | None
            Matplotlib colormap name; None retains the current map.
        """
        if self.view is not None and name in self.view.point_densities:
            self.view.set_point_density(name, cmap=cmap)

    def point_colormap(self, name: str) -> str:
        """
        Return the effective colormap for a point layer.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.

        Returns
        -------
        str
            Effective Matplotlib colormap name for the requested point layer.
        """
        view = self.view
        assert view is not None
        density = view.point_densities.get(name)
        if density is not None:
            return density.view.cmap
        if name == "gas":
            return view.point_mapping.cmap or view.cmap
        return DEFAULT_POINT_COLORMAPS.get(name, view.cmap)

    def resize_points(self, name: str, value: float) -> None:
        """
        Apply a point-size control value to its layer.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.
        value : float
            Value supplied by the control or worker.
        """
        view = self.view
        assert view is not None
        view.set_point_size(name, value / 10)

    def attach_overlays(self, view: ParticleView) -> None:
        # The scatter plot normally occupies the point sliders' new location.
        """
        Attach viewer state to the overlay widgets.

        Parameters
        ----------
        view : ParticleView
            Viewer whose scene, selection and controls are used.
        """
        if self.scatter_widget is not None:
            parent = self.scatter_widget.parentWidget()
            if parent is not None:
                parent.removeEventFilter(self.scatter_widget)
        self.histogram = MappingHistogram(view, self.mapping_panel)
        self.mapping_layout.insertWidget(1, self.histogram)
        view.histogram_widget = self.histogram
        self.refresh()
        for panel in self._overlays:
            panel.raise_()

    def attach(self, view: ParticleView) -> None:
        """
        Attach viewer state and connect its controls.

        Parameters
        ----------
        view : ParticleView
            Viewer whose scene, selection and controls are used.
        """
        self.view = view
        self.scope_pill.setVisible(view.can_show_all_cells)
        self.refresh()
        self.show_grid_status(view.grid_blend_mode)
        self.quantity.currentIndexChanged.connect(self.change_color)
        self.resolution.currentIndexChanged.connect(self.change_resolution)
        self.gas_dots.toggled.connect(self.change_dot_mode)
        self.colormap.currentTextChanged.connect(self.change_color)
        self.logarithmic.toggled.connect(self.change_color)
        self.auto_range.toggled.connect(self.change_limits)
        self.minimum.editingFinished.connect(self.change_limits)
        self.maximum.editingFinished.connect(self.change_limits)
        self.stars.toggled.connect(lambda checked: self.toggle_layer("stars", checked))
        self.dark_matter.toggled.connect(
            lambda checked: self.toggle_layer("dark_matter", checked)
        )
        self.black_holes.toggled.connect(
            lambda checked: self.toggle_layer("black_holes", checked)
        )
        self.cube_depth.valueChanged.connect(self.change_cube_depth)
        view.renderer.add_event_handler(
            lambda event: self.refresh_cube(), "before_render"
        )
        if view.particle_type != "gas":
            self.stars.setEnabled(False)
            self.dark_matter.setEnabled(False)
            self.black_holes.setEnabled(False)
        from .scatter import CubeScatter

        self.scatter_widget = CubeScatter(view)
        view.scatter_widget = self.scatter_widget
        if view.cube_tool.bounds is not None:
            self.scatter_widget.request_update()

    def change_cube_depth(self, value: float) -> None:
        """
        Apply the cube depth control value.

        Parameters
        ----------
        value : float
            Value supplied by the control or worker.
        """
        view = self.view
        assert view is not None
        view.cube_tool.set_depth(value)
        self.refresh_cube()

    def change_color(self, *_: object) -> None:
        """
        Apply the selected scalar field, colormap and scale.

        Parameters
        ----------
        *_ : object
            Ignored positional signal arguments.
        """
        view = self.view
        assert view is not None
        name = self.quantity.currentData()
        cmap = self.colormap.currentText()
        logarithmic = None if name != view.color_by else self.logarithmic.isChecked()

        def apply(_: object) -> None:
            """
            Apply a completed worker result to the scene.

            Parameters
            ----------
            _ : object
                Ignored positional signal arguments.
            """
            view.set_colors(color_by=name, cmap=cmap, logarithmic=logarithmic)

        if name == NUMBER_DENSITY or name in view.quantities:
            self.finish_read((apply, None, None))
        else:
            self.start_read(
                lambda: view.load_quantity(name),
                apply,
                f"Loading {name.replace('_', ' ')}…",
            )

    def toggle_layer(self, name: str, enabled: bool) -> None:
        """
        Load or hide the selected optional point layer.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.
        enabled : bool
            Whether to enable the requested mode or layer.
        """
        view = self.view
        assert view is not None
        if enabled and name not in view.layers:
            self.start_read(
                lambda: view.load_layer(name),
                lambda positions: view.set_layer(name, True, positions=positions),
                f"Loading {name.replace('_', ' ')}…",
            )
        else:
            view.set_layer(name, enabled)
            self.refresh()

    def change_limits(self, *_: object) -> None:
        """
        Apply manual or automatic colour limits.

        Parameters
        ----------
        *_ : object
            Ignored positional signal arguments.
        """
        view = self.view
        assert view is not None
        try:
            limits = (
                None
                if self.auto_range.isChecked()
                else (float(self.minimum.text()), float(self.maximum.text()))
            )
        except ValueError:
            self.finish_read(
                (None, None, "Enter numeric minimum and maximum colour limits")
            )
            return
        self.finish_read((lambda _: view.set_colors(color_limits=limits), None, None))

    def change_resolution(self, *_: object) -> None:
        """
        Apply the selected projection resolution.

        Parameters
        ----------
        *_ : object
            Ignored positional signal arguments.
        """
        view = self.view
        assert view is not None
        view.set_render_scale(self.resolution.currentData())

    def change_dot_mode(self, enabled: bool) -> None:
        """
        Switch gas rendering from the point-mode toggle.

        Parameters
        ----------
        enabled : bool
            Whether to enable the requested mode or layer.
        """
        view = self.view
        assert view is not None
        if not enabled and view.supports_sph and view.dot_mode:
            try:
                fields = sph_fields(view.selection, view.projection, view.gas_color_by)
            except ValueError as exc:
                self.finish_read((None, None, str(exc)))
                return
            missing = [field for field in fields if field not in view.quantities]
            if missing:

                def read() -> None:
                    """Load the gas fields needed when leaving point mode."""
                    for field in missing:
                        view.load_quantity(field)

                self.start_read(
                    read,
                    lambda _: view.set_dot_mode(False),
                    "Loading gas projection fields…",
                )
                return
        self.finish_read((lambda _: view.set_dot_mode(enabled), None, None))

    def closeEvent(self, event: QtGui.QCloseEvent) -> None:
        # Keep Qt alive until a remote read returns; never destroy a running worker.
        """
        Stop background work before closing the viewer.

        Parameters
        ----------
        event : QtGui.QCloseEvent
            Event supplied by the rendering or window system.
        """
        scatter_done = self.scatter_widget is None or self.scatter_widget.shutdown()
        if self._task is not None or not scatter_done:
            self._closing = True
            self.status.setText("Closing when the current download finishes…")
            event.ignore()
        else:
            self.application.removeEventFilter(self)
            self.canvas.close()
            event.accept()

    def select_scope(self, all_cells: bool) -> None:
        """
        Select bound halo particles or all spatial cell particles.

        Parameters
        ----------
        all_cells : bool
            True for the cell selection; False for bound halo particles.
        """
        view = self.view
        assert view is not None
        if self._task is None and all_cells != view.all_cells:
            self.start_read(
                lambda: view.prepare_selection(all_cells),
                lambda prepared: view.set_all_cells(all_cells, prepared=prepared),
                "Loading all particles in selected cells…"
                if all_cells
                else "Restoring halo particles…",
            )

    def toggle_gas(self, visible: bool) -> None:
        """
        Update gas visibility from its toggle.

        Parameters
        ----------
        visible : bool
            Whether to show the requested scene elements.
        """
        view = self.view
        assert view is not None
        view.set_gas_visible(visible)

    def show_details(self, visible: bool) -> None:
        """
        Set visibility of the detailed viewer controls.

        Parameters
        ----------
        visible : bool
            Whether to show the requested scene elements.
        """
        self.details.setVisible(visible)
        if visible:
            self.refresh_cube()
            self.details.raise_()
        self.place_overlays()

    def toggle_grid(self) -> None:
        """Switch between additive blending and a hidden spatial grid."""
        view = self.view
        assert view is not None
        view.set_grid_blend_mode(
            GridBlendMode.ADDITIVE
            if view.grid_blend_mode is GridBlendMode.OFF
            else GridBlendMode.OFF
        )

    def show_grid_status(self, mode: GridBlendMode) -> None:
        """
        Display the current grid blending mode in the debug panel.

        Parameters
        ----------
        mode : GridBlendMode
            Current compositing mode of the spatial grid.
        """
        status = f"{'Grid (F2)':<{DEBUG_LABEL_WIDTH}}{mode.value.title()}"
        if (
            self.set_text(self.debug_grid_status, status)
            and not self.debug_panel.isHidden()
        ):
            self.place_overlays()

    def show_debug_overlay(self, visible: bool) -> None:
        """
        Toggle the diagnostics and reset the frame rate sample.

        Parameters
        ----------
        visible : bool
            Whether to show rendering diagnostics.
        """
        self.debug_sample_start = None
        self.debug_frame_count = 0
        self.debug_readout.clear()
        self.debug_panel.setVisible(visible)
        if visible:
            self.debug_panel.raise_()
            self.place_overlays()
            self.canvas.request_draw()

    def update_debug_overlay(self, frame_start: float) -> None:
        """
        Update projection, camera and frame timing diagnostics four times per second.

        Parameters
        ----------
        frame_start : float
            Monotonic draw start time in seconds, including previous presentation
            and scheduling time in the interval between draws.
        """
        if self.debug_sample_start is None:
            timing = "—"
        else:
            self.debug_frame_count += 1
            elapsed = frame_start - self.debug_sample_start
            if elapsed < 0.25:
                return
            fps = self.debug_frame_count / elapsed
            timing = f"{fps:.1f} FPS  ({1000 / fps:.1f} ms)"
        self.debug_sample_start = frame_start
        self.debug_frame_count = 0

        view = self.view
        assert view is not None
        radius = "—"
        splats = view.splats
        if splats is not None and splats.image.visible:
            cutoff_squared = float(splats.cutoff[3])
            radius = (
                "Projected size"
                if cutoff_squared < 0
                else f"{sqrt(cutoff_squared):.4g} kpc"
            )
        submitted = total = 0
        for projection in (*view.point_densities.values(), splats):
            if projection is not None and projection.image.visible:
                bounds = projection.block_bounds
                submitted += sum(
                    count for _, count in bounds.ranges(projection.visible_blocks)
                )
                total += bounds.count
        width, height = view.renderer.physical_size
        x, y, z = view.camera.world.position
        fields = (
            ("Frame rate", timing),
            ("SPH cull radius", radius),
            ("Particles submitted", f"{submitted:,} / {total:,}"),
            ("Render resolution", f"{int(width)} × {int(height)} px"),
            ("Camera position", f"X {x:.6g} kpc"),
            ("", f"Y {y:.6g} kpc"),
            ("", f"Z {z:.6g} kpc"),
        )
        readout = "\n".join(
            f"{label:<{DEBUG_LABEL_WIDTH}}{value}" for label, value in fields
        )
        if self.set_text(self.debug_readout, readout):
            self.place_overlays()

    @staticmethod
    def set_text(control: QtWidgets.QLabel | QtWidgets.QLineEdit, text: str) -> bool:
        """
        Set control text only when it changes and report whether it changed.

        Parameters
        ----------
        control : QtWidgets.QWidget
            Widget whose state or layout is updated.
        text : str
            Text displayed by the control.

        Returns
        -------
        bool
            True if the control text changed; False if it was already up to date.
        """
        if control.text() != text:
            control.setText(text)
            return True
        return False

    @staticmethod
    def set_checked(control: QtWidgets.QAbstractButton, checked: bool) -> None:
        """
        Update a checkable control while blocking its signals.

        Parameters
        ----------
        control : QtWidgets.QWidget
            Widget whose state or layout is updated.
        checked : bool
            Requested checked state.
        """
        if control.isChecked() != checked:
            previous = control.blockSignals(True)
            control.setChecked(checked)
            control.blockSignals(previous)

    def refresh_cube(self) -> None:
        # The inherited before-render hook still calls this, but closed or
        # unchanged cube controls do no Qt work.
        """Refresh cube geometry readouts and scatter controls."""
        if self.view is None or not self.details.isVisible():
            return
        tool = self.view.cube_tool
        box = tool.active_box
        centre = None if box is None else tuple(box.centre)
        depth = round(max(tool.depth, 0.000001), 6)
        key = (
            centre,
            tool.side_length,
            depth,
            tool.default_size,
            self.cube_depth.hasFocus(),
            None if box is None else box.id,
            len(tool.boxes),
        )
        if key == self._cube_key:
            return
        self._cube_key = key
        previous = self.cube_depth.blockSignals(True)
        if not self.cube_depth.hasFocus() and self.cube_depth.value() != depth:
            self.cube_depth.setValue(depth)
        step = max(tool.default_size, 0.000001)
        if self.cube_depth.singleStep() != step:
            self.cube_depth.setSingleStep(step)
        self.cube_depth.blockSignals(previous)
        if box is None or centre is None:
            text = "Click the view to place a cube with its centre at this depth."
        else:
            x, y, z = centre
            text = (
                f"Cube {box.id} · {len(tool.boxes)} total\n"
                f"Centre (kpc)  {x:.4g}, {y:.4g}, {z:.4g}\n"
                f"Side length  {box.side_length:.4g} kpc"
            )
        if self.set_text(self.cube_position, text):
            self.place_overlays()

    def refresh(self) -> None:
        """Synchronize the overlay controls with the current viewer state."""
        view = self.view
        if view is None:
            return
        self.refresh_cube()
        self.scope_pill.set_scope(
            view.all_cells, view.can_show_all_cells and self._task is None
        )
        previous = self.quantity.blockSignals(True)
        if self._quantity_fields != view.quantity_fields:
            self._quantity_fields = view.quantity_fields
            self.quantity.clear()
            for name in view.quantity_fields:
                if name != "number_density":
                    self.quantity.addItem(name.replace("_", " ").title(), name)
        density_index = self.quantity.findData("number_density")
        if view.density_mode and density_index < 0:
            self.quantity.addItem("Number density", "number_density")
        elif not view.density_mode and density_index >= 0:
            self.quantity.removeItem(density_index)
        self.quantity.setEnabled(not view.density_mode)
        self.logarithmic.setEnabled(not view.density_mode)
        self.quantity.blockSignals(previous)
        _, unit = view.load_quantity(view.color_by)
        automatic = view.color_by not in view.color_limits
        mapping_key = (
            view.quantity_fields,
            view.color_by,
            view.cmap,
            view.logarithmic,
            view.value_range,
            automatic,
            unit,
            view.dot_mode,
            view.renderer.pixel_scale,
        )
        mapping_changed = mapping_key != self._mapping_key
        if mapping_changed:
            self._mapping_key = mapping_key
            previous = self.resolution.blockSignals(True)
            scale = view.renderer.pixel_scale
            index = self.resolution.findData(scale)
            if index < 0:
                self.resolution.addItem(f"{scale * 100:g}%", scale)
                index = self.resolution.count() - 1
            self.resolution.setCurrentIndex(index)
            self.resolution.blockSignals(previous)
            for control, value in (
                (self.quantity, self.quantity.findData(view.color_by)),
                (self.colormap, self.colormap.findText(view.cmap)),
            ):
                previous = control.blockSignals(True)
                control.setCurrentIndex(value)
                control.blockSignals(previous)
            self.set_checked(self.logarithmic, view.logarithmic)
            self.set_checked(self.auto_range, automatic)
            lo, hi = view.value_range
            if lo == hi:
                if view.logarithmic:
                    lo, hi = lo / 2, hi * 2
                else:
                    margin = max(abs(lo) * 0.1, 1e-6)
                    lo, hi = lo - margin, hi + margin
            self.set_text(self.minimum, f"{lo:.10g}")
            self.set_text(self.maximum, f"{hi:.10g}")
            self.minimum.setEnabled(not automatic)
            self.maximum.setEnabled(not automatic)
            self.set_text(self.range_label, unit)

        layers_key = (
            view.particle_type,
            view.supports_sph,
            view.density_mode,
            view.gas_visible,
            tuple(
                (
                    name,
                    view.point_sizes.get(name, view.point_size),
                    (layer := view.layers.get(name)) is not None and layer.visible,
                    view.layer_counts.get(name),
                    self.point_colormap(name),
                )
                for name in self.point_size_controls
            ),
        )
        if layers_key != self._layers_key:
            self._layers_key = layers_key
            gas_points = view.particle_type == "gas" and view.density_mode
            self.set_checked(self.gas_dots, gas_points)
            self.gas_dots.setEnabled(view.supports_sph)
            group = view.particle_type.replace("_", " ").title()
            if view.density_mode:
                self.setWindowTitle("swiftvis · Particle viewer")
                subtitle = f"{group} · Number density"
            else:
                self.setWindowTitle("swiftvis · GPU SPH projection")
                subtitle = f"{group} · GPU SPH · {view.projection}"
            if view.r200_radius is not None:
                subtitle += f"\nR200crit · {view.r200_radius:.4g} kpc"
            self.subtitle.setText(subtitle)
            for name, (row, slider, label) in self.point_size_controls.items():
                primary = name == view.particle_type and view.particle_type != "gas"
                gas = name == "gas" and view.particle_type == "gas" and view.gas_visible
                enabled = (
                    gas
                    or primary
                    or ((layer := view.layers.get(name)) is not None and layer.visible)
                )
                size = view.point_sizes.get(name, view.point_size)
                previous = slider.blockSignals(True)
                slider.setMaximum(max(200, round(size * 10)))
                slider.setValue(round(size * 10))
                slider.blockSignals(previous)
                row.set_size(size)
                cmap = self.point_colormap(name)
                if row.colormap.currentText() != cmap:
                    blocked = row.colormap.blockSignals(True)
                    row.colormap.setCurrentText(cmap)
                    row.colormap.blockSignals(blocked)
                row.colormap.setEnabled(enabled and (name != "gas" or gas_points))
                row.setEnabled(enabled)
                bar = self.point_bars[name]
                toggle = bar.toggle
                assert toggle is not None
                self.set_checked(toggle, enabled)
                count = view.layer_counts.get(name)
                toggle.setEnabled(
                    view.particle_type == "gas" and (name == "gas" or count != 0)
                )
                title = name.replace("_", " ")
                tooltip = (
                    "Show or hide gas; use Dots to switch to fixed-size points"
                    if name == "gas"
                    else f"Toggle {title} points"
                    + (f" · {count:,} particles" if count is not None else "")
                )
                if toggle.toolTip() != tooltip:
                    toggle.setToolTip(tooltip)
                if name == "gas":
                    self.set_checked(row.mode_button, gas_points)
                    row.mode_button.setEnabled(view.supports_sph)
                    row.mode_button.setToolTip(
                        "Switch between SPH and fixed-size points"
                        if view.supports_sph
                        else "Gas without smoothing lengths is displayed as points"
                    )
                bar.set_expanded(enabled)

        feedback_key = (
            self._task is not None,
            self._loading_message,
            self._error_message,
        )
        feedback_changed = feedback_key != self._feedback_key
        if feedback_changed:
            self._feedback_key = feedback_key
            message = (
                self._loading_message if self._task is not None else self._error_message
            )
            if message:
                self.set_text(self.status, message)
            style = "color: #ffb49e;" if self._error_message else "color: #9ca9b7;"
            if self.status.styleSheet() != style:
                self.status.setStyleSheet(style)
            self.feedback.setVisible(
                self._task is not None or self._error_message is not None
            )
        histogram = getattr(self, "histogram", None)
        if histogram is not None:
            histogram.setVisible(view.active_projection is not None)
            if mapping_changed:
                histogram.update()
        if mapping_changed or feedback_changed:
            self.place_overlays()

    def place_overlays(self) -> None:
        """Position overlay controls around the rendering canvas."""
        if not hasattr(self, "feedback"):
            return
        margin = 16
        w, h = self.canvas.width(), self.canvas.height()
        self.feedback.setFixedWidth(
            min(360, max(160, w - 2 * (self.mapping_panel.width() + 32)))
        )
        self.points_panel.setFixedWidth(
            max(bar.width() for bar in self.point_bars.values())
        )
        for panel in self._overlays:
            if panel.layout() is None:
                continue
            hint = panel.sizeHint()
            key = (panel.width(), hint.width(), hint.height(), panel.isHidden())
            if self._panel_size_keys.get(panel) != key:
                panel.adjustSize()
                self._panel_size_keys[panel] = (
                    panel.width(),
                    hint.width(),
                    hint.height(),
                    panel.isHidden(),
                )
        self.details_button.move(margin, margin)
        self.debug_panel.move(w - self.debug_panel.width() - margin, margin)
        self.scope_pill.move((w - self.scope_pill.width()) // 2, margin)
        self.details.move(margin, self.details_button.geometry().bottom() + 8)
        self.mapping_panel.move(
            w - self.mapping_panel.width() - margin,
            h - self.mapping_panel.height() - margin,
        )
        self.points_panel.move(margin, h - self.points_panel.height() - margin)
        self.feedback.move(
            (w - self.feedback.width()) // 2, h - self.feedback.height() - margin
        )
        if self.scatter_widget is not None:
            self.scatter_widget.resize(self.mapping_panel.width(), 285)
            self.scatter_widget.move(
                self.mapping_panel.x(),
                self.mapping_panel.y() - self.scatter_widget.height() - 12,
            )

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
        event_type = event.type()
        if watched is self.canvas and event_type in (
            QtCore.QEvent.Type.Resize,
            QtCore.QEvent.Type.Show,
        ):
            self.place_overlays()
        if event_type in (
            QtCore.QEvent.Type.MouseMove,
            QtCore.QEvent.Type.TabletMove,
        ) and (
            not isinstance(event, (QtGui.QMouseEvent, QtGui.QTabletEvent))
            or not event.buttons()
        ):
            return super().eventFilter(watched, event)
        if (
            event_type in VIEWER_INPUT_EVENTS
            and self.view is not None
            and watched is not self.canvas
            and isinstance(watched, QtWidgets.QWidget)
            and watched.isEnabled()
            and (watched is self or self.isAncestorOf(watched))
        ):
            self.view.accept_input()
        return super().eventFilter(watched, event)

    @property
    def read_pending(self) -> bool:
        """
        Report whether a particle read is in progress.

        Returns
        -------
        bool
            True while the window owns an active read task.
        """
        return self._task is not None

    def start_read(
        self,
        read: Callable[[], ReadValue],
        apply: Callable[[ReadValue], None],
        message: str,
    ) -> None:
        """
        Start a particle read in the worker and show its progress message.

        Parameters
        ----------
        read : Callable[[], object]
            Worker callback that reads particle data without changing the scene.
        apply : Callable[[object], None]
            GUI-thread callback receiving the completed worker result.
        message : str
            Progress message displayed while the worker runs.
        """
        self._loading_message = message
        self._error_message = None
        for panel in self._overlays:
            panel.setEnabled(False)
        self.feedback.setEnabled(True)
        self.status.setStyleSheet("color: #9ca9b7;")
        self.status.setText(message)
        self.progress.show()
        self._task = ReadTask(read, apply)
        self._task.signals.finished.connect(self.finish_read)
        QtCore.QThreadPool.globalInstance().start(self._task)
        self._feedback_key = None
        self.feedback.show()
        self.place_overlays()

    def finish_read(self, payload: ReadResult) -> None:
        """
        Apply a completed worker result and refresh the interface.

        Parameters
        ----------
        payload : tuple
            Apply callback, result and error message emitted by the worker.
        """
        apply, result, error = payload
        self._loading_message = None
        self._error_message = error
        for panel in self._overlays:
            panel.setEnabled(True)
        if error is None and apply is not None:
            try:
                apply(result)
            except Exception as exc:
                error = str(exc)
                self._error_message = error
        self._task = None
        self.progress.hide()
        self.refresh()
        if error is not None:
            self.status.setStyleSheet("color: #ffb49e;")
            self.status.setText(error)
        if self._closing:
            self.close()
        self.place_overlays()


def create_window_renderer(
    present_method: Literal["bitmap", "screen"], render_scale: float
) -> tuple[OverlayWindow, gfx.WgpuRenderer]:
    """
    Create the native viewer and configure its WebGPU presentation target.

    Parameters
    ----------
    present_method : {"bitmap", "screen"}
        Preferred presentation method for the window.
    render_scale : float
        Relative resolution of the renderer's internal targets.

    Returns
    -------
    tuple[OverlayWindow, gfx.WgpuRenderer]
        Window and renderer bound to its canvas.
    """
    application = QtWidgets.QApplication.instance()
    if application is None:
        application = QtWidgets.QApplication([])
    if not isinstance(application, QtWidgets.QApplication):
        raise RuntimeError("The native viewer requires a QApplication")
    if present_method == "screen":
        if application.platformName() in {"cocoa", "windows", "xcb"}:
            window = OverlayWindow(application, "screen")
            try:
                renderer = gfx.WgpuRenderer(window.canvas, pixel_scale=render_scale)
            except (RuntimeError, ValueError) as exc:
                window.close()
                window.deleteLater()
                getLogger(__name__).warning(
                    "Direct Qt presentation unavailable: %s", exc
                )
            else:
                return window, renderer
        else:
            getLogger(__name__).warning(
                "Direct Qt presentation unavailable on %s", application.platformName()
            )
    window = OverlayWindow(application)
    return window, gfx.WgpuRenderer(window.canvas, pixel_scale=render_scale)
