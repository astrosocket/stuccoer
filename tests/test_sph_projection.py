"""Numerical and invalidation checks for the offscreen SPH pipeline."""

from collections.abc import Callable
from unittest.mock import Mock

import numpy as np
import pytest
from matplotlib import colormaps

from swiftvis.viewer import ParticleView
from tests.render_data import draw_frame, read_sph_plane, sph_data

pytestmark = pytest.mark.usefixtures("sph_device")


def test_weighted_mean_resolves_before_colour_mapping(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Resolve coincident particles into an FP32 weighted mean before applying the LUT.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    view = offscreen_view(
        sph_data(), cmap="viridis", logarithmic=False, color_limits=(1, 100)
    )
    frame = draw_frame(view)
    splats = view.splats
    assert splats is not None
    assert splats.accumulation is not None and splats.denominator is not None
    assert splats.accumulation is not splats.denominator
    assert splats.accumulation.format == splats.denominator.format == "r32float"
    assert splats.output is not None and splats.output.format == "rgba8unorm"
    numerator = read_sph_plane(view, splats.accumulation)
    denominator = read_sph_plane(view, splats.denominator)
    y, x = 48, 64
    assert denominator[y, x] > 0
    assert numerator[y, x] / denominator[y, x] * splats.value_scale == pytest.approx(
        77.5, rel=0.003
    )
    np.testing.assert_allclose(
        frame[y, x, :3] / 255, colormaps["viridis"]((77.5 - 1) / 99)[:3], atol=0.02
    )
    view.set_colors(cmap="magma", logarithmic=True)
    changed = draw_frame(view)
    np.testing.assert_array_equal(read_sph_plane(view, splats.accumulation), numerator)
    np.testing.assert_allclose(
        changed[y, x, :3] / 255,
        colormaps["magma"](np.log(77.5) / np.log(100))[:3],
        atol=0.02,
    )


@pytest.mark.parametrize("projection", ["mean", "sum"])
def test_signed_zero_keeps_coverage(
    offscreen_view: Callable[..., ParticleView], projection: str
) -> None:
    """
    Include exactly cancelling contributions in the image and histogram.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    projection : str
        SPH projection mode under test.
    """
    view = offscreen_view(
        sph_data((-1.0, 1.0), (1.0, 1.0)),
        projection=projection,
        color_by="temperatures",
        logarithmic=False,
    )
    frame = draw_frame(view)
    splats = view.splats
    assert splats is not None
    assert splats.accumulation is not None and splats.denominator is not None
    numerator = read_sph_plane(view, splats.accumulation)
    denominator = read_sph_plane(view, splats.denominator)
    assert numerator[48, 64] == pytest.approx(0, abs=1e-7)
    assert denominator[48, 64] > 0
    assert splats.histogram_counts is not None
    assert np.count_nonzero(denominator) == splats.histogram_counts.sum()
    assert frame[48, 64, :3].any()
    assert not frame[0, 0, :3].any()


@pytest.mark.parametrize("camera_width, tolerance", [(8.0, 0.01), (1000.0, 0.1)])
def test_sum_conserves_mass_after_particle_reordering(
    offscreen_view: Callable[..., ParticleView], camera_width: float, tolerance: float
) -> None:
    """
    Integrate surface density for resolved and subpixel kernels in either order.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    camera_width : float
        Orthographic span in physical kpc.
    tolerance : float
        Relative tolerance for pixel-centre quadrature.
    """
    projections = []
    for masses in [(1.0, 3.0), (3.0, 1.0)]:
        view = offscreen_view(
            sph_data(masses=masses),
            projection="sum",
            color_by="masses",
            logarithmic=False,
        )
        view.camera.fov = 0
        view.camera.width = view.camera.height = camera_width
        draw_frame(view)
        splats = view.splats
        assert splats is not None and splats.accumulation is not None
        width, height = splats.accumulation.size[:2]
        matrix = getattr(view.camera, "projection_matrix")
        pixel_area = 4 / abs(matrix[0, 0] * matrix[1, 1]) / (width * height)
        surface_density = (
            read_sph_plane(view, splats.accumulation).astype(float)
            * splats.value_scale
            * splats.weight_scale
        )
        assert surface_density.sum() * pixel_area == pytest.approx(4, rel=tolerance)
        assert view.load_quantity("masses")[1] == "(Msun) / kpc**2"
        projections.append(surface_density)
    np.testing.assert_allclose(*projections, rtol=1e-6)


@pytest.mark.parametrize("projection", ["mean", "sum"])
@pytest.mark.parametrize("logarithmic", [False, True])
def test_automatic_limits_follow_projected_pixels(
    offscreen_view: Callable[..., ParticleView], projection: str, logarithmic: bool
) -> None:
    """
    Compare GPU histogram counts, extrema and percentiles with the scalar planes.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    projection : str
        SPH projection mode under test.
    logarithmic : bool
        Whether the GPU builds its histogram in log space.
    """
    view = offscreen_view(
        sph_data(positions=[[-0.5, 0, 0], [0.5, 0, 0]]),
        projection=projection,
        logarithmic=logarithmic,
    )
    view.set_colors(color_limits=None)
    draw_frame(view)
    splats = view.splats
    assert splats is not None
    assert splats.accumulation is not None and splats.denominator is not None
    numerator = read_sph_plane(view, splats.accumulation)
    denominator = read_sph_plane(view, splats.denominator)
    covered = denominator > 0
    values = numerator[covered].astype(float) * splats.value_scale
    if projection == "mean":
        values /= denominator[covered]
    else:
        values *= splats.weight_scale
    if logarithmic:
        values = values[values > 0]
    assert splats.histogram_counts is not None
    assert splats.histogram_counts.sum() == len(values)
    np.testing.assert_allclose(
        splats.histogram_extent, [values.min(), values.max()], rtol=1e-5
    )
    expected = np.percentile(values, [1, 99])
    if logarithmic:
        np.testing.assert_allclose(
            np.log(view.value_range),
            np.log(expected),
            atol=np.ptp(np.log(values)) / 256,
        )
    else:
        np.testing.assert_allclose(
            view.value_range, expected, atol=np.ptp(values) / 256
        )


def test_faint_gas_survives_fp32_accumulation(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Preserve temperatures across widely different masses and smoothing lengths.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    view = offscreen_view(
        sph_data(
            (1e8, 100.0),
            (1e8, 1.0),
            positions=[[-3, 0, 0], [3, 0, 0]],
            lengths=[0.01, 1.0],
        ),
        color_limits=(1, 1e8),
    )
    view.camera.fov = 0
    draw_frame(view)
    splats = view.splats
    assert splats is not None
    assert splats.accumulation is not None and splats.denominator is not None
    numerator = read_sph_plane(view, splats.accumulation)
    denominator = read_sph_plane(view, splats.denominator)
    covered = denominator > 0
    projected = numerator[covered] / denominator[covered] * splats.value_scale
    assert projected.min() == pytest.approx(100, rel=1e-4)
    assert projected.max() == pytest.approx(1e8, rel=1e-4)


def test_sph_work_tracks_changed_inputs(
    offscreen_view: Callable[..., ParticleView], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reuse deposition across remapping and redo it for spatial or scalar changes.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to track calls to the deposition and resolve passes.
    """
    view = offscreen_view(sph_data((10.0, np.nan)), color_limits=(1, 100))
    first = draw_frame(view).copy()
    splats = view.splats
    assert splats is not None
    assert splats.accumulation is not None and splats.denominator is not None
    numerator = read_sph_plane(view, splats.accumulation)
    denominator = read_sph_plane(view, splats.denominator)
    assert view.hidden_values == 1
    assert numerator[48, 64] / denominator[
        48, 64
    ] * splats.value_scale == pytest.approx(10)

    deposit = Mock(wraps=splats.encode_deposition)
    resolve = Mock(wraps=splats.draw_pass)
    monkeypatch.setattr(splats, "encode_deposition", deposit)
    monkeypatch.setattr(splats, "draw_pass", resolve)
    position_buffer = splats.position_buffer
    np.testing.assert_array_equal(draw_frame(view), first)
    deposit.assert_not_called()
    resolve.assert_not_called()

    view.set_colors(cmap="magma", color_limits=(1, 200), logarithmic=False)
    assert np.any(draw_frame(view) != first)
    deposit.assert_not_called()
    resolve.assert_called_once()

    view.camera.local.x += 0.5
    draw_frame(view)
    deposit.assert_called_once()
    view.set_render_scale(0.5)
    draw_frame(view)
    assert splats.size == (64, 48)
    view.canvas.set_logical_size(160, 120)
    draw_frame(view)
    assert splats.size == (80, 60)
    assert splats.accumulation.size == splats.denominator.size == (80, 60, 1)
    view.set_colors(color_by="masses")
    draw_frame(view)
    assert deposit.call_count == 4
    assert splats.position_buffer is position_buffer
    assert view.hidden_values == 0


def test_empty_frame_does_not_freeze_initial_limits(
    offscreen_view: Callable[..., ParticleView],
) -> None:
    """
    Freeze a quantity's initial limits when the first covered pixels arrive.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    view = offscreen_view(sph_data())
    splats = view.splats
    assert splats is not None
    start = view.camera.local.position.copy()
    view.camera.local.x += 1000
    frame = draw_frame(view)
    assert splats.histogram_counts is not None and not splats.histogram_counts.any()
    assert not frame[..., :3].any()
    assert view.color_by not in view.color_limits

    view.camera.local.position = start
    draw_frame(view)
    assert splats.histogram_counts.any()
    fixed = view.color_limits[view.color_by]
    view.camera.local.x += 0.5
    draw_frame(view)
    assert view.value_range == fixed
    view.set_colors(color_limits=None)
    draw_frame(view)
    assert view.color_by not in view.color_limits
    assert view.value_range == splats.auto_range


@pytest.mark.parametrize("logarithmic, expected", [(None, False), (True, True)])
def test_signed_field_defaults_to_linear_and_invalid_edit_is_atomic(
    offscreen_view: Callable[..., ParticleView],
    logarithmic: bool | None,
    expected: bool,
) -> None:
    """
    Keep negative quantities in the default map and preserve it on invalid edits.

    Parameters
    ----------
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    logarithmic : bool or None
        Explicit log mapping or automatic selection.
    expected : bool
        Expected active mapping after viewer creation.
    """
    view = offscreen_view(
        sph_data((-100, 100), lengths=[1, 2], positions=[[-2, 0, 0], [2, 0, 0]]),
        logarithmic=logarithmic,
        cmap="viridis",
    )
    assert view.logarithmic is expected
    draw_frame(view)
    initial = view.value_range
    if not expected:
        assert initial[0] < 0 < initial[1]
    with pytest.raises(ValueError, match="minimum below maximum"):
        view.set_colors(cmap="magma", color_limits=(200, 100))
    assert view.cmap == "viridis" and view.value_range == initial
