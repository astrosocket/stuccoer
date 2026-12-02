"""Colour mapping settings shared by particle projection layers."""

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from matplotlib import colormaps

ColorBounds = tuple[float, float]
NUMBER_DENSITY = "number_density"
DENSITY_UNITS = "particles / screen pixel²"
DEFAULT_POINT_COLORMAPS = {
    "stars": "bone",
    "dark_matter": "inferno",
    "black_holes": "Greys_r",
}


class ColorLimits(Enum):
    """Represent an omitted colour-limit setting."""

    UNCHANGED = 0


@dataclass
class ColorMapping:
    """Own the palette, current range and per-field limits for one layer."""

    color_by: str | None = None
    logarithmic: bool | None = None
    cmap: str | None = None
    value_range: ColorBounds = (1.0, 1.0)
    hidden_values: int = 0
    color_limits: dict[str, ColorBounds] = field(default_factory=dict)
    initial_ranges: set[str] = field(default_factory=set)

    def freeze_initial_range(self, name: str) -> bool:
        """
        Keep the first valid projected range for a quantity.

        Parameters
        ----------
        name : str
            Active field whose projected bounds were measured.

        Returns
        -------
        bool
            Whether initial bounds were saved.
        """
        if name in self.initial_ranges or name in self.color_limits:
            return False
        lo, hi = self.value_range
        if not np.isfinite([lo, hi]).all():
            return False
        if lo == hi:
            if self.logarithmic:
                lo, hi = lo / 2, hi * 2
            else:
                margin = max(abs(lo) * 0.1, 1e-6)
                lo, hi = lo - margin, hi + margin
        self.value_range = (float(lo), float(hi))
        self.color_limits[name] = self.value_range
        self.initial_ranges.add(name)
        return True

    def set_density(
        self, cmap: str | None, limits: ColorBounds | None | ColorLimits
    ) -> None:
        """
        Apply validated log number-density settings.

        Parameters
        ----------
        cmap : str or None
            Palette to apply, or None to retain the current setting.
        limits : tuple, None or ColorLimits
            New bounds, automatic bounds, or the unchanged sentinel.
        """
        if cmap is not None:
            colormaps[cmap]
        if isinstance(limits, ColorLimits):
            if cmap is not None:
                self.cmap = cmap
            return
        if limits is not None:
            lo, hi = map(float, limits)
            if not np.isfinite([lo, hi]).all() or not 0 < lo < hi:
                raise ValueError("Density limits must be positive and increasing")
            self.value_range = self.color_limits[NUMBER_DENSITY] = (lo, hi)
        else:
            self.color_limits.pop(NUMBER_DENSITY, None)
        if cmap is not None:
            self.cmap = cmap
        self.initial_ranges.add(NUMBER_DENSITY)
