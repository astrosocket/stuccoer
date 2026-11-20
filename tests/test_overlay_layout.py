"""Native overlay layout checks that run without a WebGPU adapter."""

import pytest


@pytest.mark.usefixtures("headless_qt")
def test_overlay_controls_fit_after_fullscreen_transitions() -> None:
    """Keep a custom render scale and the navigation help fully visible."""
    from PySide6 import QtWidgets

    from swiftvis.ui import OverlayWindow

    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert isinstance(application, QtWidgets.QApplication)
    window = OverlayWindow(application)
    window.show()
    window.details_button.setChecked(True)
    resolution = window.resolution
    resolution.addItem("33.3333%", 0.333333)
    resolution.setCurrentIndex(resolution.count() - 1)
    try:
        for transition in (window.showFullScreen, window.showNormal):
            transition()
            application.processEvents()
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
            assert window.canvas.rect().contains(window.top_left.geometry())
            assert window.canvas.rect().contains(window.details.geometry())
    finally:
        window.close()
        application.processEvents()
