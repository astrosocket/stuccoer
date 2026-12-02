"""Background particle reads shared by the viewer controls and scatter plot."""

from __future__ import annotations

from collections.abc import Callable
from threading import RLock
from typing import Any, Generic, TypeVar

from PySide6 import QtCore

_PARTICLE_READ_LOCK = RLock()
ReadValue = TypeVar("ReadValue")
ReadResult = tuple[Callable[[Any], None] | None, Any, str | None]


class _Signals(QtCore.QObject):
    """Carry completed particle reads back to the GUI thread."""

    finished = QtCore.Signal(object)


class ReadTask(QtCore.QRunnable, Generic[ReadValue]):
    """
    Read remote fields off the GUI thread; scene changes stay on the GUI thread.

    Parameters
    ----------
    read : Callable[[], object]
        Worker callback that reads particle data without changing the scene.
    apply : Callable[[object], None]
        GUI-thread callback receiving the completed worker result.
    """

    def __init__(
        self, read: Callable[[], ReadValue], apply: Callable[[ReadValue], None]
    ) -> None:
        """
        Store the callbacks for the worker and GUI threads.

        Parameters
        ----------
        read : Callable[[], object]
            Callback to read particle data in the worker.
        apply : Callable[[object], None]
            Callback to apply the result on the GUI thread.
        """
        super().__init__()
        self.signals = _Signals()
        self.read = read
        self.apply = apply

    def run(self) -> None:
        """Read particle data in the worker and emit the result or error."""
        try:
            with _PARTICLE_READ_LOCK:
                result, error = self.read(), None
        except Exception as exc:
            result, error = None, str(exc)
        self.signals.finished.emit((self.apply, result, error))
