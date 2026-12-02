"""Selection membership, logarithmic filtering and bounded scatter sampling."""

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("headless_qt")


def test_scatter_uses_all_axes_and_filters_invalid_values() -> None:
    """Include all cube faces and filter nonfinite and nonpositive axis values."""
    from swiftvis.scatter import cube_indices, scatter_data

    positions = np.array(
        [[0, 0, 0], [1, -1, 1], [0, 1, 0], [0, 0, 2], [0, 2, 0], [2, 0, 0]]
    )
    bounds = (np.full(3, -1), np.full(3, 1))
    np.testing.assert_array_equal(cube_indices(positions, bounds), [0, 1, 2])
    x = np.array([-1, 2, 5, 3, 4, 6])
    y = np.array([10, 100, np.nan, 30, 40, 50])
    linear = scatter_data(positions, bounds, x, y, False, False)
    assert (linear["count"], linear["valid"], linear["excluded"]) == (3, 2, 1)
    np.testing.assert_array_equal(linear["x"], [-1, 2])
    logged = scatter_data(positions, bounds, x, y, True, True)
    assert (logged["count"], logged["valid"], logged["excluded"]) == (3, 1, 2)
    np.testing.assert_allclose(logged["x"], [np.log10(2)])
    np.testing.assert_array_equal(logged["y"], [2])


def test_scatter_sampling_preserves_counts_and_full_limits() -> None:
    """Limit display points while keeping the exact counts and data extent."""
    from swiftvis.scatter import scatter_data

    count = 60_000
    positions = np.zeros((count, 3))
    bounds = (np.full(3, -1), np.full(3, 1))
    values = np.arange(count)
    result = scatter_data(positions, bounds, values, values, False, False)
    assert result["count"] == result["valid"] == count
    assert len(result["x"]) == 50_000
    assert result["limits"] == ((0.0, count - 1), (0.0, count - 1))
    np.testing.assert_array_equal(result["x"], result["y"])


def test_cube_membership_preserves_bounds_between_float32_coordinates() -> None:
    """Do not include a coordinate rounded onto a higher-precision cube face."""
    from swiftvis.scatter import cube_indices

    lower = np.array([1 + 1e-8, -1, -1])
    upper = np.array([2 - 1e-8, 1, 1])
    positions = np.array([[1, 0, 0], [1.5, 0, 0], [2, 0, 0]], dtype=np.float32)

    np.testing.assert_array_equal(cube_indices(positions, (lower, upper)), [1])
