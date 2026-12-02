"""Integer point deposition, layer isolation and gas mode transitions."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock

import numpy as np
import pygfx as gfx
import pytest
from matplotlib import colormaps
from swiftsimio import SWIFTDataset

from stuccoer.point_density import DENSITY_UNITS, NUMBER_DENSITY
from stuccoer.spatial import PARTICLE_BLOCK_SIZE
from stuccoer.viewer import ParticleView
from tests.render_data import (
    draw_frame,
    physical_array,
    point_data,
    read_counts,
    sph_data,
)


def test_integer_counts_resolve_through_log_colormap(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Verify integer accumulation and log colour mapping at coincident positions.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    view = offscreen_view(
        point_data(), particle_type="stars", cmap="viridis", color_limits=(1, 100)
    )
    frame = draw_frame(view)
    density = view.point_densities["stars"]
    counts = read_counts(density)
    assert counts.sum() == 111
    assert sorted(counts[counts > 0]) == [1, 10, 100]
    for count in (1, 10, 100):
        y, x = np.argwhere(counts == count)[0]
        expected = colormaps["viridis"](np.log10(count) / 2)[:3]
        np.testing.assert_allclose(frame[y, x, :3] / 255, expected, atol=0.02)
    assert view.color_by == NUMBER_DENSITY and view.logarithmic
    assert density.accumulation is None
    assert density.counts.size == counts.size * 4
    assert density.output is not None and density.output.format == "rgba8unorm"


@pytest.mark.parametrize(("near_clip", "visible_count"), [(None, 10), (0.02, 0)])
def test_near_clip_keeps_close_points_in_view(
    offscreen_view: Callable[..., ParticleView],
    near_clip: float | None,
    visible_count: int,
) -> None:
    """
    Keep nearby points visible by default and respect an explicit near clip.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    near_clip : float | None
        Near clipping distance in physical kpc, or None for automatic clipping.
    visible_count : int
        Expected number of points inside the view.
    """
    view = offscreen_view(point_data(), particle_type="stars", near_clip=near_clip)
    framing_distance = np.linalg.norm(view.camera.world.position)
    expected_near = framing_distance * 0.001 if near_clip is None else near_clip
    assert view.camera.near == pytest.approx(expected_near)
    assert view.camera.far == pytest.approx(framing_distance * 10_000)
    view.camera.local.position = (0, 0, 0.01)
    draw_frame(view)
    assert read_counts(view.point_densities["stars"]).sum() == visible_count


def test_point_deposition_tracks_resolution_and_geometry(
    offscreen_view: Callable[..., ParticleView], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reuse counts during recolouring and preserve projected number during resampling.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to count point deposition passes.
    """
    view = offscreen_view(
        point_data(), particle_type="stars", color_limits=(0.01, 1000)
    )
    density = view.point_densities["stars"]
    draw_frame(view)
    counts = read_counts(density)
    deposit = Mock(wraps=density.encode_deposition)
    monkeypatch.setattr(density, "encode_deposition", deposit)
    view.set_colors(cmap="magma", color_limits=(0.1, 200))
    draw_frame(view)
    deposit.assert_not_called()
    np.testing.assert_array_equal(read_counts(density), counts)

    view.set_render_scale(0.5)
    draw_frame(view)
    assert density.size == (64, 48)
    assert read_counts(density).sum() == 111
    assert density.weight_scale == pytest.approx(0.25)

    positions = cast(gfx.Geometry, view.points.geometry).positions
    positions.data[:, 0] = 0
    positions.update_full()
    draw_frame(view)
    counts = read_counts(density)
    assert counts.sum() == counts.max() == 111

    view.set_point_size("stars", 8)
    draw_frame(view)
    counts = read_counts(density)
    assert counts.sum() > 111
    assert density.weight_scale == pytest.approx(1 / (np.pi * 4**2))
    assert counts.sum() * density.weight_scale * 4 == pytest.approx(111, rel=0.15)
    assert deposit.call_count == 3


@pytest.mark.parametrize(
    ("name", "cmap"),
    [("stars", "bone"), ("dark_matter", "inferno")],
)
def test_primary_point_colormap_defaults(
    offscreen_view: Callable[..., ParticleView], name: str, cmap: str
) -> None:
    """
    Use the particle group's default palette in standalone point views.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    name : str
        Primary particle group to display.
    cmap : str
        Expected default Matplotlib colormap.
    """
    view = offscreen_view(point_data(name), particle_type=name)
    assert view.cmap == cmap
    assert view.point_densities[name].view.cmap == cmap


@pytest.mark.parametrize(
    ("name", "default_cmap"), [("dark_matter", "inferno"), ("black_holes", "Greys_r")]
)
def test_optional_layers_are_lazy_cached_and_independent(
    offscreen_view: Callable[..., ParticleView], name: str, default_cmap: str
) -> None:
    """
    Read optional coordinates on demand and preserve independent count images.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    name : str
        Optional particle group to display.
    default_cmap : str
        Expected default Matplotlib colormap for the optional layer.
    """
    data = point_data()
    positions = physical_array(np.zeros((7, 3)), "kpc")
    reader = Mock(return_value=positions)

    class OptionalPoints:
        """Expose a counted coordinate read and a coordinates-only interface."""

        @property
        def coordinates(self) -> np.ndarray:
            """
            Return optional particle coordinates on demand.

            Returns
            -------
            np.ndarray
                Physical coordinates in the test dataset.
            """
            return reader()

    setattr(data, name, OptionalPoints())
    view = offscreen_view(data, particle_type="stars", color_limits=(1, 100))
    draw_frame(view)
    primary = view.point_densities["stars"]
    initial = read_counts(primary)
    reader.assert_not_called()
    view.set_layer(name, True)
    assert view.point_densities[name].view.cmap == default_cmap
    view.set_point_size(name, 0.1)
    view.set_point_density(name, cmap="plasma", color_limits=(1, 10))
    draw_frame(view)
    layer = view.point_densities[name]
    assert read_counts(layer).sum() == 7
    assert layer.view.cmap == "plasma"
    assert layer.view.value_range == (1, 10)
    np.testing.assert_array_equal(initial, read_counts(primary))

    view.set_layer(name, False)
    assert not layer.view.points.visible
    view.set_layer(name, True)
    assert view.point_densities[name] is layer
    reader.assert_called_once_with()


def test_point_counts_are_order_independent_and_clip_to_view(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Reverse input order and move the camera past the projected field.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    data = point_data()
    stars = getattr(data, "stars")
    other = cast(
        SWIFTDataset,
        SimpleNamespace(stars=SimpleNamespace(coordinates=stars.coordinates[::-1])),
    )
    views = [
        offscreen_view(source, particle_type="stars", color_limits=(1, 100))
        for source in (data, other)
    ]
    for view in views:
        draw_frame(view)
    density = views[0].point_densities["stars"]
    np.testing.assert_array_equal(
        read_counts(density), read_counts(views[1].point_densities["stars"])
    )

    views[0].camera.local.x += 1000
    frame = draw_frame(views[0])
    assert not read_counts(density).any()
    assert not frame[..., :3].any()


def test_point_blocks_preserve_dots_overlapping_the_viewport(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Keep a dot with an offscreen centre and skip an entirely invisible block.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    positions = np.repeat(
        [[64.75, 0.0, 0.0], [-500.0, 0.0, 0.0]], [1, PARTICLE_BLOCK_SIZE], axis=0
    )
    source = cast(
        SWIFTDataset,
        SimpleNamespace(
            stars=SimpleNamespace(coordinates=physical_array(positions, "kpc"))
        ),
    )
    view = offscreen_view(
        source, particle_type="stars", point_size=4, color_limits=(1, 100)
    )
    view.camera.fov = 0
    view.camera.width = view.camera.height = 96
    view.camera.local.position = (0, 0, 10)
    draw_frame(view)
    density = view.point_densities["stars"]
    np.testing.assert_array_equal(density.visible_blocks, [False, True])
    counts = read_counts(density)
    np.testing.assert_array_equal(
        np.argwhere(counts), [[46, 127], [47, 127], [48, 127], [49, 127]]
    )
    assert counts.sum() == 4
    np.testing.assert_array_equal(
        np.asarray(getattr(source, "stars").coordinates), positions
    )

    view.camera.local.x = 1000
    draw_frame(view)
    assert not density.visible_blocks.any()
    assert not read_counts(density).any()


@pytest.mark.usefixtures("sph_device")
def test_gas_dots_preserve_sph_mapping_and_layer_visibility(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Switch gas renderers while preserving each palette, limits and optional layer.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    data = sph_data()
    setattr(
        data, "stars", SimpleNamespace(coordinates=physical_array([[0, 0, 0]], "kpc"))
    )
    view = offscreen_view(data, cmap="viridis", color_limits=(1, 100))
    view.set_layer("stars", True)
    assert view.point_densities["stars"].view.cmap == "bone"
    camera_position = view.camera.world.position.copy()
    view.set_dot_mode(True)
    view.set_colors(cmap="plasma", color_limits=(0.1, 10))
    draw_frame(view)
    assert view.color_by == NUMBER_DENSITY
    assert view.logarithmic
    assert view.load_quantity(NUMBER_DENSITY) == (None, DENSITY_UNITS)
    assert read_counts(view.point_densities["gas"]).sum() == 2

    with pytest.raises(ValueError, match="Density limits"):
        view.set_colors(cmap="magma", color_limits=(-1, 10))
    with pytest.raises(ValueError, match="Unknown scalar quantity"):
        view.set_colors(color_by="missing_field")
    assert view.cmap == "plasma"
    assert view.value_range == (0.1, 10)

    view.set_gas_visible(False)
    view.set_dot_mode(False)
    assert view.active_projection is view.splats
    assert not view.gas_visible
    assert view.color_by == "temperatures"
    assert view.cmap == "viridis"
    assert view.value_range == (1, 100)
    stars = view.layers["stars"]
    assert stars is not None and stars.visible

    view.set_point_density("gas", color_limits=(0.2, 20))
    view.set_dot_mode(True)
    view.set_gas_visible(True)
    assert view.cmap == "plasma"
    assert view.value_range == (0.2, 20)
    np.testing.assert_array_equal(view.camera.world.position, camera_position)
