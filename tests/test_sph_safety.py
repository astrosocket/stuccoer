"""Exercise SPH feature selection and command encoding without a GPU device."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import Mock, call, patch

import numpy as np
import pygfx as gfx
import pytest

from swiftvis.data import render_arrays
from swiftvis.gpu import (
    SPH_COMPUTE_FEATURE,
    GPUProjection,
    GPUSplats,
    HybridSplatPipelines,
)
from swiftvis.spatial import ParticleBlocks
from swiftvis.sph_quality import AdaptiveSphRadius, FrameTimeRamp, SphRampSettings
from swiftvis.viewer import ParticleView
from tests.render_data import sph_data


def test_frame_time_ramp_uses_configured_target_and_growth_step() -> None:
    """Grow by the configured amount with frame-time headroom and cap at full quality."""
    settings = SphRampSettings(target_fps=20, ramp_up=0.125)
    ramp = FrameTimeRamp(fraction=0.8, settings=settings)
    ramp.observe(0.04)
    assert ramp.fraction == pytest.approx(0.925)
    ramp.observe(0.04)
    assert ramp.fraction == 1


def test_frame_time_ramp_needs_headroom_in_latest_frame_and_rolling_mean() -> None:
    """Hold quality if either the last frame or recent average lacks headroom."""
    ramp = FrameTimeRamp(settings=SphRampSettings(target_fps=30))
    ramp.observe(0.01)
    fraction = ramp.fraction
    ramp.observe(0.032)
    assert ramp.fraction == fraction

    ramp.observe(0.10)
    assert ramp.fraction == fraction
    ramp.observe(0.02)
    assert ramp.fraction == fraction


@pytest.mark.parametrize("fraction", [0.18, 0.73])
def test_frame_time_ramp_preserves_quality_through_healthy_jitter(
    fraction: float,
) -> None:
    """
    Keep the learned radius over extended motion with isolated slower frames.

    Parameters
    ----------
    fraction : float
        Previously learned moving radius fraction.
    """
    ramp = FrameTimeRamp(fraction=fraction)
    for _ in range(100):
        for interval in (0.016, 0.017, 0.019):
            ramp.observe(interval)
        assert ramp.fraction == fraction


def test_frame_time_ramp_restores_quality_when_a_cut_does_not_help() -> None:
    """Revert an ineffective cut and hold through similar frame costs."""
    ramp = FrameTimeRamp(fraction=0.4)
    for _ in range(2):
        ramp.observe(0.02)
        assert ramp.fraction == 0.4
    ramp.observe(0.02)
    assert ramp.fraction == pytest.approx(0.4 * np.exp(-0.06))

    for _ in range(3):
        ramp.observe(0.02)
    assert ramp.fraction == 0.4
    for _ in range(90):
        ramp.observe(0.0208)
        assert ramp.fraction == 0.4

    for _ in range(3):
        ramp.observe(0.022)
    assert 0 < ramp.fraction < 0.4


def test_frame_time_ramp_keeps_distinct_radii_for_different_rendering_costs() -> None:
    """Keep useful reductions where smaller radii measurably improve frame time."""
    fractions = []
    for kernel_cost in (0.02, 0.04):
        ramp = FrameTimeRamp(fraction=0.8)
        for _ in range(120):
            ramp.observe(0.012 + kernel_cost * ramp.fraction)
        fractions.append(ramp.fraction)
    cheaper, costlier = fractions
    assert 0 < costlier < cheaper < 0.8


def test_frame_time_ramp_resets_timing_without_changing_quality() -> None:
    """Discard previous trials so a new motion episode can assess its own cost."""
    ramp = FrameTimeRamp(fraction=0.4)
    for _ in range(12):
        ramp.observe(0.02)
    assert ramp.fraction == 0.4

    ramp.reset_timing()
    assert not ramp.frame_times
    assert ramp.fraction == 0.4
    for _ in range(3):
        ramp.observe(0.02)
    assert ramp.fraction < 0.4


def test_adaptive_sph_radius_discards_unfinished_reductions_on_stop() -> None:
    """Keep short motion bursts from accumulating cuts that never paid off."""
    radius = AdaptiveSphRadius()
    radius.update(0.0, b"start")
    original = radius.fraction
    keys = (b"first", b"second", b"third", b"last")
    for frame, key in enumerate(keys, start=1):
        radius.update(0.025 * frame, key)
    assert 0 < radius.fraction < original

    radius.idle.frame_start = 0.100
    assert radius.update(0.125, b"last")
    assert radius.fraction == radius.ramp.fraction == original
    assert radius.idle.frame_start is None
    assert not radius.ramp.frame_times


def test_frame_time_ramp_preserves_a_stall_sample_until_its_window_expires() -> None:
    """Drop to all-point rendering immediately and recover once timing clears."""
    settings = SphRampSettings(target_fps=30, ramp_down=0.1)
    ramp = FrameTimeRamp(fraction=0.5, settings=settings)
    ramp.observe(0.25)
    assert ramp.fraction == 0.5
    ramp.observe(0.26)
    assert ramp.fraction == 0
    assert list(ramp.frame_times) == [0.25, 0.26]

    for _ in range(29):
        ramp.observe(0.029)
        assert ramp.fraction == 0
    assert ramp.frame_times[0] == 0.26

    ramp.observe(0.029)
    assert len(ramp.frame_times) == 30
    assert ramp.fraction == settings.ramp_up
    ramp.observe(0.029)
    assert ramp.fraction == 2 * settings.ramp_up


def test_frame_time_ramp_recovers_without_meeting_the_moving_target() -> None:
    """Resume a positive radius after a stall even below the moving FPS target."""
    settings = SphRampSettings()
    ramp = FrameTimeRamp(settings=settings)
    ramp.observe(0.26)
    assert ramp.fraction == 0
    for _ in range(29):
        ramp.observe(0.02)
        assert ramp.fraction == 0

    ramp.observe(0.02)
    assert ramp.fraction == settings.ramp_up


def test_sph_idle_target_decreases_exponentially_over_three_seconds() -> None:
    """Start at the configured moving rate and settle to at most that rate."""
    settings = SphRampSettings()
    assert settings.target_fps == 60
    assert settings.idle_target_fps(-1) == settings.idle_target_fps(0) == 60
    assert settings.idle_target_fps(1) == pytest.approx(60 * (1 / 6) ** (1 / 3))
    assert settings.idle_target_fps(2) == pytest.approx(60 * (1 / 6) ** (2 / 3))
    assert settings.idle_target_fps(3) == settings.idle_target_fps(10) == 10

    custom = SphRampSettings(target_fps=30)
    assert custom.idle_target_fps(0) == 30
    assert custom.idle_target_fps(1.5) == pytest.approx(np.sqrt(30 * 10))
    assert custom.idle_target_fps(3) == 10
    slow = SphRampSettings(target_fps=5)
    assert slow.idle_target_fps(0) == slow.idle_target_fps(3) == 5


@pytest.mark.parametrize(
    "options",
    [
        {"target_fps": 0.0},
        {"target_fps": float("inf")},
        {"ramp_up": 0.0},
        {"ramp_up": 1.01},
        {"ramp_down": -1.0},
        {"ramp_down": float("nan")},
    ],
)
def test_sph_ramp_settings_reject_invalid_values(options: dict[str, float]) -> None:
    """Require finite positive rates and an increase within the radius span."""
    with pytest.raises(ValueError):
        SphRampSettings(**options)


def test_adaptive_sph_radius_restores_the_pre_idle_fraction_on_motion() -> None:
    """Restore the pre-refinement fraction and adapt from fresh motion timings."""
    radius = AdaptiveSphRadius(
        ramp=FrameTimeRamp(settings=SphRampSettings(target_fps=30, ramp_down=5.0)),
        legacy_idle_refinement=True,
    )
    assert radius.update(0.0, b"start")
    assert radius.update(0.02, b"moving")
    assert radius.update(0.04, b"stopped")
    moving = radius.ramp.fraction

    assert radius.update(0.10, b"stopped")
    assert radius.fraction == moving
    assert radius.update(0.21, b"stopped")
    assert moving < radius.fraction < 1
    previous = radius.fraction
    radius.idle.frame_start = 0.21

    for step in range(32):
        now = 0.23 + step * 0.02
        request_draw = radius.update(now, b"stopped")
        assert previous < radius.fraction <= 1
        previous = radius.fraction
        if not request_draw:
            break
        radius.idle.frame_start = now
    assert radius.fraction == 1
    assert not radius.update(3.0, b"stopped")
    assert radius.ramp.fraction == moving

    assert radius.update(5.0, b"moving again")
    assert radius.fraction == radius.ramp.fraction == moving
    assert not radius.ramp.frame_times

    assert radius.update(5.05, b"first moving sample")
    assert radius.update(5.10, b"second moving sample")
    assert radius.fraction == moving
    assert radius.update(5.15, b"third moving sample")
    assert radius.fraction == radius.ramp.fraction == pytest.approx(moving * 0.5)
    assert list(radius.ramp.frame_times) == pytest.approx([0.05] * 3)


def test_idle_refinement_stops_after_a_slow_projection_until_motion() -> None:
    """Hold the last idle radius once projection takes 250 ms, then reset on motion."""
    radius = AdaptiveSphRadius(legacy_idle_refinement=True)
    assert radius.update(0.0, b"still")
    moving = radius.ramp.fraction
    assert radius.update(0.25, b"still")
    refined = radius.fraction
    assert refined > moving
    radius.idle.frame_start = 0.25

    assert not radius.update(0.50, b"still")
    assert radius.idle.stopped
    assert radius.fraction == refined
    assert not radius.update(0.52, b"still")
    assert radius.fraction == refined

    assert radius.update(0.53, b"moved")
    assert not radius.idle.stopped
    assert radius.fraction == radius.ramp.fraction == moving
    assert radius.update(0.71, b"moved")
    assert radius.fraction > moving


def test_idle_refinement_reduces_step_when_projection_cost_grows() -> None:
    """Use smaller radius changes when measured cost grows faster with quality."""
    steps = []
    for next_start in (0.24, 0.30):
        radius = AdaptiveSphRadius(legacy_idle_refinement=True)
        assert radius.update(0.0, b"still")
        assert radius.update(0.20, b"still")
        radius.idle.frame_start = 0.20
        assert radius.update(0.22, b"still")
        radius.idle.frame_start = 0.22
        previous = radius.fraction
        assert radius.update(next_start, b"still")
        steps.append(radius.fraction - previous)

    fast, slow = steps
    assert 0 < slow < fast <= 1 / 32


def test_adaptive_sph_radius_refines_as_the_idle_budget_relaxes() -> None:
    """Reuse a measured projection time until the idle budget permits growth."""
    radius = AdaptiveSphRadius()
    assert radius.update(0.0, b"start")
    assert radius.update(0.01, b"moving")
    assert radius.update(0.02, b"stopped")
    moving = radius.fraction
    assert list(radius.ramp.frame_times) == pytest.approx([0.01])
    radius.idle.frame_start = 0.02

    for now in (0.10, 0.50, 2.75):
        assert radius.update(now, b"stopped")
        assert radius.fraction == moving
        assert radius.idle.last_sample == pytest.approx((moving, 0.08))
    assert not radius.ramp.frame_times

    assert radius.update(2.90, b"stopped")
    refined = radius.fraction
    assert refined == pytest.approx(moving + radius.ramp.settings.ramp_up)
    assert radius.ramp.fraction == moving

    assert radius.update(3.20, b"resumed")
    assert radius.fraction == radius.ramp.fraction == moving
    assert not radius.ramp.frame_times
    assert radius.update(3.21, b"next moving sample")
    assert radius.fraction == radius.ramp.fraction > moving
    assert list(radius.ramp.frame_times) == pytest.approx([0.01])


def test_adaptive_sph_radius_preserves_refinement_on_same_pose_input() -> None:
    """Keep displayed detail and discard stale idle measurements on input."""
    radius = AdaptiveSphRadius()
    assert radius.update(0.0, b"still")
    moving = radius.ramp.fraction
    radius.idle.frame_start = 0.0
    assert radius.update(0.08, b"still")
    assert radius.update(3.0, b"still")
    refined = radius.fraction
    assert refined > moving
    assert radius.idle.last_sample is not None
    radius.idle.frame_start = 3.0

    radius.accept_input()
    assert radius.camera_key == b"still"
    assert radius.fraction == refined

    assert radius.update(3.02, b"still")
    assert radius.fraction == refined
    assert radius.camera_changed_at == 3.02
    assert radius.idle.last_sample is None
    assert radius.idle.frame_start is None
    assert not radius.ramp.frame_times

    assert radius.update(4.0, b"resumed")
    assert radius.fraction == radius.ramp.fraction == moving
    assert not radius.ramp.frame_times
    assert radius.update(4.01, b"next moving sample")
    assert radius.fraction > moving
    assert list(radius.ramp.frame_times) == pytest.approx([0.01])


@pytest.mark.parametrize("fraction", [0.0, 0.25])
def test_adaptive_sph_radius_restores_exact_pre_idle_kpc_after_translation(
    fraction: float,
) -> None:
    """
    Keep the pre-refinement distance across same-pose input and camera translation.

    Parameters
    ----------
    fraction : float
        Moving fraction before the camera settles, including the all-points case.
    """
    radius = AdaptiveSphRadius(ramp=FrameTimeRamp(fraction=fraction))
    lower, upper = -np.ones(3), np.ones(3)
    position = np.zeros(3)
    shifted = np.array([20.0, 0, 0])
    assert radius.update(0.0, b"still")
    baseline = radius.radius(position, lower, upper)
    assert baseline is not None
    radius.idle.frame_start = 0.0
    assert radius.update(0.08, b"still", displayed_radius=baseline)
    assert radius.update(3.0, b"still", displayed_radius=baseline)
    refined = radius.radius(position, lower, upper)
    assert refined is not None and refined > baseline

    radius.accept_input()
    assert radius.update(3.01, b"still", displayed_radius=refined)
    assert radius.radius(position, lower, upper) == refined
    radius.idle.frame_start = 3.01
    assert radius.update(3.09, b"still", displayed_radius=refined)
    assert radius.update(6.02, b"still", displayed_radius=refined)
    latest = radius.radius(position, lower, upper)
    assert latest is not None and latest > refined

    assert radius.update(6.50, b"translated", displayed_radius=latest)
    assert radius.fraction == radius.ramp.fraction == fraction
    assert radius.radius(shifted, lower, upper) == baseline
    assert not radius.ramp.frame_times

    if fraction > 0:
        assert radius.update(6.51, b"continues", displayed_radius=baseline)
        assert radius.fraction > fraction
        assert radius.radius(shifted, lower, upper) == pytest.approx(
            baseline * (radius.fraction / fraction)
        )


def test_adaptive_sph_radius_preserves_moving_timings_across_repeated_input() -> None:
    """Keep consecutive moving samples when repeat input arrives between draws."""
    radius = AdaptiveSphRadius()
    assert radius.update(0.0, b"start")
    assert radius.update(0.01, b"moving")
    for frame in range(2, 5):
        radius.accept_input()
        before = radius.fraction
        assert radius.update(frame * 0.01, bytes([frame]))
        assert radius.fraction > before
    assert list(radius.ramp.frame_times) == pytest.approx([0.01] * 3)


def test_adaptive_sph_radius_stops_if_idle_projection_exceeds_final_budget() -> None:
    """Leave the radius fixed when the projection cannot fit even the idle floor."""
    radius = AdaptiveSphRadius()
    assert radius.update(0.0, b"still")
    initial = radius.fraction
    radius.idle.frame_start = 0.0
    assert not radius.update(0.10, b"still")
    assert radius.idle.stopped
    assert not radius.update(3.0, b"still")
    assert radius.fraction == initial


def test_adaptive_sph_radius_drops_to_zero_after_a_moving_frame_stall() -> None:
    """Apply emergency fallback to moving render time while ignoring idle gaps."""
    radius = AdaptiveSphRadius()
    assert radius.update(0.0, b"start")
    assert radius.update(0.02, b"moving")
    moving = radius.fraction
    radius.idle.frame_start = 0.02

    assert not radius.update(0.60, b"moving")
    assert radius.fraction == moving
    assert radius.update(1.20, b"resumed")
    assert radius.fraction == radius.ramp.fraction == moving

    assert radius.update(1.48, b"after a slow frame")
    assert radius.fraction == radius.ramp.fraction == 0
    assert radius.radius(np.zeros(3), -np.ones(3), np.ones(3)) == 0


def test_adaptive_sph_radius_uses_camera_distance_to_selection_bounds() -> None:
    """Scale the physical radius to the active selection from inside or outside it."""
    radius = AdaptiveSphRadius()
    lower = np.array([-1.0, -2.0, -3.0])
    upper = -lower
    outside = np.array([4.0, 0.0, 0.0])
    assert radius.radius(outside, lower, upper) == pytest.approx(
        3 + radius.fraction * (np.sqrt(38) - 3)
    )
    assert radius.radius(np.zeros(3), lower, upper) == pytest.approx(
        radius.fraction * np.sqrt(14)
    )

    radius.fraction = 0
    assert radius.radius(outside, lower, upper) == 0
    radius.fraction = 1
    assert radius.radius(outside, lower, upper) is None


def test_sph_radius_holds_through_viewport_transitions() -> None:
    """Retain a refined physical cutoff while the output dimensions change."""
    splats = Mock()
    view = splats.view
    view.sph_near_radius = None
    view.points.visible = True
    view.camera = gfx.PerspectiveCamera(70)
    view.renderer.logical_size = (800, 600)
    view.renderer.physical_size = (400, 300)
    view.selection = {"lower": -np.ones(3), "upper": np.ones(3)}
    view.sph_ramp = SphRampSettings()
    splats.adaptive_radius = None
    splats.radius_viewport = None
    splats.near_radius = None
    splats.dirty = True

    GPUSplats.tune_near_radius(splats, 0)
    baseline = splats.near_radius
    GPUSplats.tune_near_radius(splats, 0.01)
    refined = splats.near_radius
    assert refined is not None and refined > baseline
    control = splats.adaptive_radius

    for width, height in ((1280, 720), (0, 0), (800, 600)):
        view.renderer.logical_size = (width, height)
        view.renderer.physical_size = (width // 2, height // 2)
        splats.dirty = False
        GPUSplats.tune_near_radius(splats, 0.02)
        assert splats.adaptive_radius is control
        assert splats.near_radius == refined
        assert control.idle.frame_start is None

    splats.dirty = False
    GPUSplats.tune_near_radius(splats, 0.03)
    assert splats.dirty
    assert splats.near_radius == refined
    GPUSplats.tune_near_radius(splats, 0.04)
    assert splats.near_radius > refined

    view.camera.local.x += 10
    GPUSplats.tune_near_radius(splats, 0.05)
    assert splats.near_radius == baseline


@pytest.mark.parametrize("radius, visible", [(0.0, True), (11.0, True), (None, False)])
def test_sph_renderer_suspends_refinement_for_fixed_radius_or_hidden_gas(
    radius: float | None, visible: bool
) -> None:
    """Skip adaptive draws when the radius is fixed or SPH gas is hidden."""
    splats = Mock()
    splats.view.sph_near_radius = radius
    splats.view.points.visible = visible
    splats.adaptive_radius = AdaptiveSphRadius()
    GPUSplats.tune_near_radius(splats, 0.0)
    assert splats.adaptive_radius is None
    splats.view.canvas.request_draw.assert_not_called()


@pytest.mark.parametrize(
    "has_atomics, fallback_render_mode, use_compute",
    [(True, False, True), (False, False, False), (True, True, False)],
)
def test_sph_render_mode(
    has_atomics: bool, fallback_render_mode: bool, use_compute: bool
) -> None:
    """
    Prefer compute SPH and select raster when required or requested.

    Parameters
    ----------
    has_atomics : bool
        Whether the shared device has FP32 atomics enabled.
    fallback_render_mode : bool
        Whether the viewer explicitly forces raster SPH.
    use_compute : bool
        Whether compute SPH should be active.
    """
    features = {"float32-blendable"}
    if has_atomics:
        features.add(SPH_COMPUTE_FEATURE)
    device = SimpleNamespace(features=features)
    view = cast(
        ParticleView,
        SimpleNamespace(
            renderer=SimpleNamespace(device=device),
            fallback_render_mode=fallback_render_mode,
        ),
    )
    with patch.object(GPUProjection, "__init__", return_value=None):
        assert GPUSplats(view).use_compute is use_compute


def test_compute_sph_uses_host_bounded_draw() -> None:
    """Encode a bounded quad draw independent of compute output."""
    splats = Mock()
    splats.visible_blocks = np.array([True])
    splats.kernel_ranges.return_value = [(3, 17), (40, 10)]
    splats.draw_kernels.side_effect = lambda render, pipeline: GPUSplats.draw_kernels(
        splats, render, pipeline
    )
    encoder = Mock()
    render = splats.begin_draw_pass.return_value
    pipelines = HybridSplatPipelines(compute=Mock(), transfer=Mock(), kernels=Mock())

    GPUSplats.encode_compute_deposition(splats, encoder, pipelines)

    encoder.clear_buffer.assert_called_once_with(splats.compute_sums)
    splats.dispatch_visible_particles.assert_called_once_with(
        encoder.begin_compute_pass.return_value
    )
    assert render.method_calls == [
        call.set_pipeline(pipelines.transfer),
        call.set_bind_group(0, splats.transfer_bind),
        call.draw(3),
        call.set_pipeline(pipelines.kernels),
        call.set_bind_group(0, splats.splat_bind),
        call.draw(4, 17, first_instance=3),
        call.draw(4, 10, first_instance=40),
        call.end(),
    ]


def test_compute_sph_clears_accumulation_with_no_visible_particles() -> None:
    """Clear the accumulation targets when no visible blocks need deposition."""
    splats = Mock()
    splats.visible_blocks = np.array([False])
    encoder = Mock()
    render = splats.begin_draw_pass.return_value
    pipelines = HybridSplatPipelines(compute=Mock(), transfer=Mock(), kernels=Mock())

    GPUSplats.encode_compute_deposition(splats, encoder, pipelines)

    encoder.clear_buffer.assert_not_called()
    splats.dispatch_visible_particles.assert_not_called()
    splats.begin_draw_pass.assert_called_once_with(encoder, splats.deposition_targets)
    assert render.method_calls == [call.end()]


@pytest.mark.parametrize(
    "visible, table, groups",
    [
        ([True, False, True, True], [64, 129, 0, 128, 192], 3),
        ([True, True, True, True], [0, 0], 4),
    ],
)
def test_dispatch_visible_particles_packs_blocks_for_compute(
    visible: list[bool], table: list[int], groups: int
) -> None:
    """
    Upload one indexed dispatch table, including the exact partial-block count.

    Parameters
    ----------
    visible : list of bool
        Visibility mask for the four particle blocks.
    table : list of int
        Expected header and block starts uploaded to the shader.
    groups : int
        Expected number of 64-thread workgroups.
    """
    projection = Mock()
    projection.block_bounds = ParticleBlocks.from_positions(
        np.zeros((193, 3), dtype=np.float32), block_size=64
    )
    projection.visible_blocks = np.array(visible)
    projection.device.limits = {"max-compute-workgroups-per-dimension": 1}
    compute = Mock()

    GPUProjection.dispatch_visible_particles(projection, compute)

    projection.device.queue.write_buffer.assert_called_once()
    buffer, offset, values = projection.device.queue.write_buffer.call_args.args
    assert buffer is projection.compute_block_buffer
    assert offset == 0
    np.testing.assert_array_equal(values, np.array(table, dtype=np.uint32))
    compute.dispatch_workgroups.assert_called_once_with(1, groups)


def test_kernel_ranges_intersect_visible_blocks_with_near_sphere() -> None:
    """Cull offscreen and distant blocks independently and coalesce adjacent ranges."""
    positions = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [2, 2, 0],
            [2, 2, 1],
            [2.4, 2.4, 0],
            [2.5, 2.5, 0],
            [1, 1, 0],
        ],
        dtype=np.float32,
    )
    splats = Mock()
    splats.particle_count = len(positions)
    splats.cutoff = np.array([0, 0, 0, 9], dtype=np.float32)
    splats.block_bounds = ParticleBlocks.from_positions(
        positions, np.ones(len(positions), dtype=np.float32), block_size=2
    )
    splats.depth_row = np.array([0, 0, 0, 1], dtype=np.float32)
    splats.kernel_projection = np.array([1, 1, 128, 96], dtype=np.float32)
    splats.visible_blocks = np.ones(4, dtype=bool)
    splats.view.selection = {
        "lower": positions.min(axis=0),
        "upper": positions.max(axis=0),
    }
    assert GPUSplats.kernel_ranges(splats) == [(0, 4), (6, 1)]

    splats.visible_blocks[0] = False
    assert GPUSplats.kernel_ranges(splats) == [(2, 2), (6, 1)]

    splats.cutoff[0] = 100
    assert GPUSplats.kernel_ranges(splats) == []
    splats.cutoff[3] = -1
    assert GPUSplats.kernel_ranges(splats) == [(2, 5)]
    splats.cutoff[3] = 0
    assert GPUSplats.kernel_ranges(splats) == []


def test_render_arrays_accepts_gusteau_kernel_lengths() -> None:
    """Prefer smoothing lengths and fall back to native GUSTEAU kernel lengths."""
    source = sph_data(lengths=[1, 2])
    gas = getattr(source, "gas")
    gas.kernel_lengths = 3 * gas.smoothing_lengths
    _, diameters = render_arrays(source, "gas", 2)
    np.testing.assert_array_equal(diameters, [2, 4])
    del gas.smoothing_lengths
    _, diameters = render_arrays(source, "gas", 2)
    np.testing.assert_array_equal(diameters, [6, 12])
