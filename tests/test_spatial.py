"""Test particle block ordering and conservative viewport coverage."""

import numpy as np

from stuccoer.spatial import PARTICLE_BLOCK_SIZE, ParticleBlocks, spatial_order


def test_spatial_order_groups_separated_particles_stably() -> None:
    """Group interleaved clusters without changing the original positions."""
    count = 2 * PARTICLE_BLOCK_SIZE
    positions = np.zeros((count, 3), dtype=np.float32)
    positions[::2, 0] = 100

    order = spatial_order(positions)

    np.testing.assert_array_equal(order[:PARTICLE_BLOCK_SIZE], np.arange(1, count, 2))
    np.testing.assert_array_equal(order[PARTICLE_BLOCK_SIZE:], np.arange(0, count, 2))
    np.testing.assert_array_equal(positions[::2, 0], 100)
    np.testing.assert_array_equal(positions[1::2], 0)


def test_orthographic_culling_keeps_overlapping_kernel_footprints() -> None:
    """Retain offscreen centers whose pixel or physical support reaches the view."""
    positions = np.array(
        [
            [0, 0, 0.5],
            [-1.02, 0, 0.5],
            [0, 1.2, 0.5],
            [0, 1.2, 0.5],
            [0, 0, -0.01],
            [0, 0, 1.01],
        ],
        dtype=np.float32,
    )
    radii = np.array([0, 0, 0.25, 0, 1, 1], dtype=np.float32)
    blocks = ParticleBlocks.from_positions(positions, radii, block_size=1)

    mask = blocks.visible(
        np.eye(4), (128, 96), pixel_radius=2, projection_scale=np.ones(2)
    )

    np.testing.assert_array_equal(mask, [True, True, True, False, False, False])


def test_perspective_culling_uses_padded_sides_and_center_depth() -> None:
    """Handle perspective foreshortening, and reject centers beyond the near and far planes."""
    matrix = np.array(
        [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -10 / 9, -10 / 9], [0, 0, -1, 0]]
    )
    positions = np.array([[2.02, 0, -2], [2.2, 0, -2], [0, 0, -0.5], [0, 0, -11]])
    blocks = ParticleBlocks.from_positions(positions, block_size=1)

    np.testing.assert_array_equal(
        blocks.visible(matrix, (128, 96), pixel_radius=2), [True, False, False, False]
    )


def test_visible_ranges_coalesce_and_keep_partial_block_count() -> None:
    """Combine adjacent visible blocks and keep the final range inside its buffer."""
    blocks = ParticleBlocks.from_positions(np.zeros((9, 3)), block_size=2)

    assert blocks.ranges(np.array([True, True, False, True, True])) == [(0, 4), (6, 3)]
    assert blocks.ranges(np.zeros(5, dtype=bool)) == []


def test_raster_diameter_culling_keeps_threshold_and_near_crossings() -> None:
    """Skip only blocks with no kernel reaching the threshold on either axis."""
    positions = np.array(
        [[0, 0, 20], [0, 0, 30], [0, 0, 10], [0, 0, 11], [0, 0, -1], [0, 0, 1]],
        dtype=np.float32,
    )
    blocks = ParticleBlocks.from_positions(
        positions, np.ones(len(positions), dtype=np.float32), block_size=2
    )
    depth_row = np.array([0, 0, 1, 0], dtype=np.float32)
    projection = np.array([1, 1, 20, 40], dtype=np.float32)

    np.testing.assert_array_equal(
        blocks.reaches_pixel_diameter(depth_row, projection, 4.0),
        [False, True, True],
    )
