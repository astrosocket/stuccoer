"""Synthetic particle fields and rendering helpers for tests."""

from collections.abc import Callable
from time import monotonic, sleep
from types import SimpleNamespace
from typing import cast

import numpy as np
import wgpu
from numpy.typing import ArrayLike
from rendercanvas.offscreen import RenderCanvas
from swiftsimio import SWIFTDataset, cosmo_array

from swiftvis.point_density import PointDensity
from swiftvis.viewer import ParticleView


def physical_array(values: ArrayLike, unit: str) -> cosmo_array:
    """
    Build a physical particle field.

    Parameters
    ----------
    values : array_like
        Field contents.
    unit : str
        Physical units of the field.

    Returns
    -------
    cosmo_array
        Values in the supplied physical units.
    """
    return cosmo_array(
        np.asarray(values), unit, comoving=False, scale_factor=1, scale_exponent=0
    )


def sph_data(
    temperatures: tuple[float, ...] = (10.0, 100.0),
    masses: tuple[float, ...] = (1.0, 3.0),
    *,
    positions: ArrayLike | None = None,
    lengths: ArrayLike | None = None,
) -> SWIFTDataset:
    """
    Build gas with the scalar and geometry fields required for SPH.

    Parameters
    ----------
    temperatures : tuple of float
        Particle temperatures in K.
    masses : tuple of float
        Particle masses in solar masses.
    positions : array_like or None
        Coordinates in physical kpc. Defaults to coincident particles.
    lengths : array_like or None
        Smoothing lengths in physical kpc. Defaults to unit lengths.

    Returns
    -------
    SWIFTDataset
        Synthetic source exposing the fields used by the viewer.
    """
    count = len(temperatures)
    gas = SimpleNamespace(
        coordinates=physical_array(
            np.zeros((count, 3)) if positions is None else positions, "kpc"
        ),
        smoothing_lengths=physical_array(
            np.ones(count) if lengths is None else lengths, "kpc"
        ),
        temperatures=physical_array(temperatures, "K"),
        masses=physical_array(masses, "Msun"),
    )
    return cast(SWIFTDataset, SimpleNamespace(gas=gas))


def point_data(
    group: str = "stars", counts: tuple[int, int, int] = (1, 10, 100)
) -> SWIFTDataset:
    """
    Build a coordinates-only group with up to three separated clusters.

    Parameters
    ----------
    group : str
        Particle type exposed by the source.
    counts : tuple of int
        Number of coincident particles at each of the three positions.

    Returns
    -------
    SWIFTDataset
        Synthetic source exposing only coordinates for the requested group.
    """
    positions = np.repeat([[-1.0, 0, 0], [0.0, 0, 0], [1.0, 0, 0]], counts, axis=0)
    particles = SimpleNamespace(coordinates=physical_array(positions, "kpc"))
    return cast(SWIFTDataset, SimpleNamespace(**{group: particles}))


def read_counts(density: PointDensity) -> np.ndarray:
    """
    Read a completed point-count projection for numerical assertions.

    Parameters
    ----------
    density : PointDensity
        Renderer whose integer count buffer contains the projected counts.

    Returns
    -------
    np.ndarray
        Raw integer counts indexed by render pixel in row-major order.
    """
    assert density.size is not None
    width, height = density.size
    raw = density.device.queue.read_buffer(density.counts)
    return np.frombuffer(raw, np.uint32).reshape(height, width)


def read_sph_plane(view: ParticleView, texture: wgpu.GPUTexture) -> np.ndarray:
    """
    Read one FP32 plane of a completed SPH projection.

    Parameters
    ----------
    view : ParticleView
        Viewer that owns the projection.
    texture : wgpu.GPUTexture
        Numerator or denominator accumulation texture.

    Returns
    -------
    np.ndarray
        Scalar values indexed by render pixel in row-major order.
    """
    raw = view.renderer.device.queue.read_texture(
        {"texture": texture},
        {"bytes_per_row": texture.width * 4, "rows_per_image": texture.height},
        (texture.width, texture.height, 1),
    )
    return np.frombuffer(raw, np.float32).reshape(texture.height, texture.width)


def draw_frame(view: ParticleView) -> np.ndarray:
    """
    Draw a frame through the rendercanvas offscreen backend.

    Parameters
    ----------
    view : ParticleView
        Viewer initialized with an offscreen canvas.

    Returns
    -------
    np.ndarray
        RGBA pixels returned by the canvas.
    """
    canvas = view.canvas
    assert isinstance(canvas, RenderCanvas)
    return np.asarray(canvas.draw())


def wait_for_window(view: ParticleView, ready: Callable[[], bool]) -> None:
    """
    Process Qt events until a viewer update has reached the expected state.

    Parameters
    ----------
    view : ParticleView
        Viewer whose window is receiving asynchronous updates.
    ready : callable
        Predicate that becomes true after the expected update.
    """
    window = view.window
    assert window is not None
    deadline = monotonic() + 5
    while not ready() and monotonic() < deadline:
        window.application.processEvents()
        sleep(0.005)
    assert ready()
