"""Interactive visualization of caller-owned SWIFT particle data.

Importing stuccoer does not initialize a GPU, import Qt, or open data files.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from stuccoer.viewer import ParticleView

__version__ = "0.1.0"
__all__ = ["visualize"]


def __getattr__(name: str) -> Callable[..., ParticleView]:
    """
    Load the public visualization function on first access.

    Parameters
    ----------
    name : str
        Public module attribute name.

    Returns
    -------
    Callable[..., ParticleView]
        The visualize entry point, imported without initializing a viewer.

    Raises
    ------
    AttributeError
        If the requested attribute is not part of the public API.
    """
    if name == "visualize":
        from .viewer import visualize

        return visualize
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
