"""Native overlay layout checks that run without a WebGPU adapter."""

import pytest


@pytest.mark.usefixtures("headless_qt")
def test_overlay_controls_fit_after_fullscreen_transitions() -> None:
    """Keep a custom render scale and the navigation help fully visible."""
    from PySide6 import QtGui, QtWidgets

    from swiftvis.ui import DEBUG_LABEL_WIDTH, OverlayWindow

    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert isinstance(application, QtWidgets.QApplication)
    window = OverlayWindow(application)
    try:
        window.show()
        assert window.details_button.parentWidget() is window.canvas
        assert window.details.isHidden()
        window.details_button.setChecked(True)
        resolution = window.resolution
        assert resolution.parentWidget() is window.debug_panel
        assert resolution.currentText() == "50%"
        assert not resolution.isVisible()
        window.show_debug_overlay(True)
        ratio_label = next(
            label
            for label in window.debug_panel.findChildren(QtWidgets.QLabel)
            if label.buddy() is resolution
        )
        resolution.addItem("33.3333%", 0.333333)
        resolution.setCurrentIndex(resolution.count() - 1)
        for transition in (window.showFullScreen, window.showNormal):
            transition()
            application.processEvents()
            centre = resolution.mapTo(window.canvas, resolution.rect().center())
            assert window.canvas.childAt(centre) is resolution
            font = QtGui.QFontInfo(window.debug_readout.font())
            assert font.fixedPitch()
            value_offset = window.debug_readout.fontMetrics().horizontalAdvance(
                " " * DEBUG_LABEL_WIDTH
            )
            assert resolution.x() == window.debug_readout.x() + value_offset
            for widget in (
                window.debug_grid_status,
                ratio_label,
                resolution,
                resolution.view(),
            ):
                control_font = QtGui.QFontInfo(widget.font())
                assert control_font.family() == font.family()
                assert control_font.pixelSize() == font.pixelSize()
            option = QtWidgets.QStyleOptionComboBox()
            resolution.initStyleOption(option)
            text = resolution.style().subControlRect(
                QtWidgets.QStyle.ComplexControl.CC_ComboBox,
                option,
                QtWidgets.QStyle.SubControl.SC_ComboBoxEditField,
                resolution,
            )
            assert text.width() >= resolution.fontMetrics().horizontalAdvance(
                resolution.currentText()
            )
            assert window.details.width() >= window.details.minimumSizeHint().width()
            assert window.canvas.rect().contains(window.details_button.geometry())
            assert window.canvas.rect().contains(window.details.geometry())
            assert window.canvas.rect().contains(window.debug_panel.geometry())
        window.details_button.setChecked(False)
        assert window.details.isHidden()
    finally:
        window.close()
        application.processEvents()


@pytest.mark.usefixtures("headless_qt")
def test_compact_point_layer_controls() -> None:
    """Pack the buttons closely and keep the expanded controls within each row."""
    from PySide6 import QtCore, QtGui, QtWidgets

    from swiftvis.ui import OverlayWindow, PointSizeControl

    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert isinstance(application, QtWidgets.QApplication)
    window = OverlayWindow(application)
    try:
        window.show()
        application.processEvents()
        bars = tuple(window.point_bars.values())
        assert [bar.y() for bar in bars] == [0, 36, 72, 108]
        for name, bar in window.point_bars.items():
            for reveal in (0.0, 1.0, 0.0):
                bar.animate(reveal)
                image = QtGui.QImage(bar.size(), QtGui.QImage.Format.Format_ARGB32)
                image.fill(QtCore.Qt.GlobalColor.transparent)
                bar.render(
                    image,
                    QtCore.QPoint(),
                    QtGui.QRegion(),
                    QtWidgets.QWidget.RenderFlag.DrawChildren,
                )
                assert bool(image.pixelColor(3, 22).alpha()) == bool(reveal)
                assert image.pixelColor(16, 22).alpha() > 0
                if reveal:
                    control = bar.control
                    assert isinstance(control, PointSizeControl)
                    widgets: list[QtWidgets.QWidget] = [
                        control.slider,
                        control.colormap,
                    ]
                    if name == "gas":
                        widgets.append(control.mode_button)
                    for widget in widgets:
                        bounds = widget.rect().translated(
                            widget.mapTo(bar, QtCore.QPoint())
                        )
                        assert bar.rect().contains(bounds)
                        assert bar.childAt(bounds.center()) is widget
    finally:
        window.close()
        application.processEvents()
