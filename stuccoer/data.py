"""Physical array preparation and colour mapping for either input type."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from swiftgalaxy import SWIFTGalaxy
    from swiftsimio import SWIFTDataset
    from swiftsimio.objects import cosmo_array

import numpy as np
from matplotlib import colormaps

from .properties import ParticleProperty, load_property


class ParticleCoordinates(Protocol):
    """Particle groups with cosmological coordinates in the snapshot frame."""

    coordinates: cosmo_array


def physical_kpc(values: cosmo_array) -> np.ndarray:
    """
    Convert a SWIFT array to viewer-owned physical kpc.

    Parameters
    ----------
    values : cosmo_array
        Coordinates or smoothing lengths supplied by the source.

    Returns
    -------
    np.ndarray
        Contiguous float32 values, independent of the source.
    """
    physical = values.to_physical()
    # Convert the owned copy in place, preserving the order of cosmological
    # and unit scaling for narrow floating-point inputs.
    physical.convert_to_units("kpc")
    return np.asarray(physical, dtype=np.float32, order="C")


def physical_positions(particles: ParticleCoordinates) -> np.ndarray:
    """
    Copy physical particle coordinates into a contiguous float32 array.

    Parameters
    ----------
    particles : ParticleCoordinates
        Particle group exposing cosmological coordinates.

    Returns
    -------
    np.ndarray
        Contiguous float32 coordinates with shape (N, 3), in physical kpc.
    """
    positions = physical_kpc(particles.coordinates)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("Particle positions must have shape (N, 3)")
    if not np.isfinite(positions).all():
        raise ValueError("Particle positions must be finite")
    return positions


def render_arrays(
    galaxy: SWIFTDataset | SWIFTGalaxy,
    particle_type: str,
    size_scale: float,
    *,
    max_smoothing_length: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Read physical coordinates and the gas kernel diameters for one selection.

    Parameters
    ----------
    galaxy : SWIFTDataset | SWIFTGalaxy
        Caller-owned particle dataset or galaxy in the displayed coordinate frame.
    particle_type : str
        Primary particle group to display.
    size_scale : float
        Positive smoothing-length multiplier for SPH geometry.
    max_smoothing_length : float or None
        Maximum physical gas smoothing length in kpc before SPH scaling.

    Returns
    -------
    tuple[np.ndarray, np.ndarray | None]
        Positions in physical kpc and SPH diameters from gas smoothing lengths
        or, if absent, gas kernel lengths.
    """
    particles = getattr(galaxy, particle_type)
    positions = physical_positions(particles)
    if not len(positions):
        raise ValueError(f"{particle_type} must contain at least one particle")
    if particle_type != "gas":
        return positions, None
    smoothing_lengths = getattr(particles, "smoothing_lengths", None)
    if smoothing_lengths is None:
        smoothing_lengths = getattr(particles, "kernel_lengths", None)
    if smoothing_lengths is None:
        return positions, None
    with np.errstate(over="ignore", under="ignore"):
        sizes = physical_kpc(smoothing_lengths)
        if max_smoothing_length is not None:
            # Leave nonfinite source values for the validation below.
            np.minimum(sizes, max_smoothing_length, out=sizes, where=np.isfinite(sizes))
        np.multiply(sizes, size_scale, out=sizes)
    if sizes.shape != (len(positions),) or not np.all(np.isfinite(sizes) & (sizes > 0)):
        raise ValueError(
            "Gas smoothing lengths must give finite, positive SPH diameters and match positions"
        )
    return positions, sizes


def load_quantity(
    galaxy: SWIFTDataset | SWIFTGalaxy,
    particle_type: str,
    spec: ParticleProperty,
    count: int,
) -> tuple[np.ndarray, str]:
    """
    Load a named physical scalar field and its units.

    Parameters
    ----------
    galaxy : SWIFTDataset | SWIFTGalaxy
        Caller-owned particle dataset or galaxy in the displayed coordinate frame.
    particle_type : str
        Particle group to display: gas, stars or dark matter.
    spec : ParticleProperty
        Discovered field or component to read.
    count : int
        Number of selected particles expected in the field.

    Returns
    -------
    tuple[np.ndarray, str]
        Float64 scalar values and their physical unit label.
    """
    values, units = load_property(galaxy, particle_type, spec, count)
    return np.asarray(values, dtype=np.float64), units


@dataclass(frozen=True)
class ScalarStats:
    """
    Summarize the finite values of a cached scalar quantity.

    Attributes
    ----------
    minimum, maximum : float
        Extremes of the finite values, or inf and -inf for an empty range.
    hidden : int
        Number of nonfinite values.
    """

    minimum: float
    maximum: float
    hidden: int


def scalar_stats(values: np.ndarray) -> ScalarStats:
    """
    Summarize a field for validating colour maps and particle weights.

    Parameters
    ----------
    values : np.ndarray
        Physical scalar values, one per selected particle.

    Returns
    -------
    ScalarStats
        Finite extrema and number of nonfinite values.
    """
    valid = np.isfinite(values)
    hidden = len(values) - int(np.count_nonzero(valid))
    extrema_mask = valid if hidden else True
    return ScalarStats(
        float(np.min(values, where=extrema_mask, initial=np.inf)),
        float(np.max(values, where=extrema_mask, initial=-np.inf)),
        hidden,
    )


def projected_gas_range(
    stats: ScalarStats, cmap: str, logarithmic: bool, limits: tuple[float, float] | None
) -> tuple[tuple[float, float], int]:
    """
    Validate settings; only scalar bounds are prepared on the CPU.

    Parameters
    ----------
    stats : ScalarStats
        Cached extrema and nonfinite count of the selected scalar field.
    cmap : str
        Matplotlib colormap name.
    logarithmic : bool
        Whether to use logarithmic colour normalization.
    limits : tuple[float, float] | None
        Lower and upper bounds; None selects automatic limits.

    Returns
    -------
    tuple[tuple[float, float], int]
        Initial or explicit bounds and the count of nonfinite particle values.
    """
    colormaps[cmap]  # Validate without assigning colours to particles.
    if stats.minimum > stats.maximum:
        raise ValueError("This quantity has no finite values; try another quantity")
    if limits is None:
        if logarithmic and stats.maximum <= 0:
            raise ValueError(
                "This quantity has no positive, finite values; try another quantity or scale"
            )
        # Placeholder until the first projection. Actual percentiles are
        # calculated from covered, resolved GPU pixels, never particle values.
        lo, hi = (1.0, 1.0) if logarithmic else (0.0, 1.0)
    else:
        lo, hi = map(float, limits)
        if not np.isfinite([lo, hi]).all() or lo >= hi:
            raise ValueError("Colour limits must be finite, with minimum below maximum")
        if logarithmic and lo <= 0:
            raise ValueError("Logarithmic colour limits must be positive")
    return (lo, hi), stats.hidden
