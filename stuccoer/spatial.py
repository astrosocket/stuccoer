"""Spatially group renderer particles and conservatively cull their blocks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PARTICLE_BLOCK_SIZE = 8192


def spatial_order(positions: np.ndarray) -> np.ndarray:
    """
    Group nearby particles by sorting their Morton codes.

    Parameters
    ----------
    positions : np.ndarray
        Finite particle coordinates with shape (N, 3).

    Returns
    -------
    np.ndarray
        Particle indices in spatial order, stable within each Morton cell.
    """
    if len(positions) <= PARTICLE_BLOCK_SIZE:
        return np.arange(len(positions))

    keys = np.zeros(len(positions), dtype=np.uint32)
    for axis, column in enumerate(positions.T):
        low, high = float(column.min()), float(column.max())
        if low == high:
            continue
        scaled = column.astype(np.float64)
        scaled -= low
        scaled *= 1023 / (high - low)
        coordinate = scaled.astype(np.uint32)
        # Spread ten coordinate bits into every third bit of the Morton code.
        coordinate = (coordinate | (coordinate << 16)) & 0x030000FF
        coordinate = (coordinate | (coordinate << 8)) & 0x0300F00F
        coordinate = (coordinate | (coordinate << 4)) & 0x030C30C3
        coordinate = (coordinate | (coordinate << 2)) & 0x09249249
        keys |= coordinate << axis
    # Sort by bytes, most significant last. NumPy can use stable radix
    # sorting for each byte, and ties retain the original particle order.
    digits = keys.astype("<u4", copy=False).view(np.uint8).reshape(-1, 4)
    return np.lexsort(digits.T)


@dataclass
class ParticleBlocks:
    """
    Store bounds on contiguous runs of a position buffer.

    Attributes
    ----------
    count : int
        Number of particles in the buffer.
    block_size : int
        Maximum number of particles per block.
    lower, upper : np.ndarray
        Minimum and maximum center coordinates for each block.
    support : np.ndarray
        Maximum physical kernel radius for each block.
    """

    count: int
    block_size: int
    lower: np.ndarray
    upper: np.ndarray
    support: np.ndarray

    @classmethod
    def from_positions(
        cls,
        positions: np.ndarray,
        support_radii: np.ndarray | None = None,
        *,
        block_size: int = PARTICLE_BLOCK_SIZE,
    ) -> ParticleBlocks:
        """
        Reduce particle centers and optional kernel radii by block.

        Parameters
        ----------
        positions : np.ndarray
            Particle coordinates in render buffer order with shape (N, 3).
        support_radii : np.ndarray or None, optional
            Physical kernel radii in the same order as positions.
        block_size : int, optional
            Maximum number of particles per block.

        Returns
        -------
        ParticleBlocks
            Block bounds for the supplied arrays.
        """
        starts = np.arange(0, len(positions), block_size)
        return cls(
            len(positions),
            block_size,
            np.minimum.reduceat(positions, starts, axis=0),
            np.maximum.reduceat(positions, starts, axis=0),
            np.zeros(len(starts), dtype=np.float32)
            if support_radii is None
            else np.maximum.reduceat(support_radii, starts),
        )

    def visible(
        self,
        matrix: np.ndarray,
        size: tuple[int, int],
        *,
        pixel_radius: float,
        projection_scale: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        Identify blocks that may contribute pixels to the viewport.

        Parameters
        ----------
        matrix : np.ndarray
            World-to-clip transform with WebGPU depth conventions.
        size : tuple of int
            Viewport width and height in render pixels.
        pixel_radius : float
            Screen radius of the point footprint or minimum SPH footprint.
        projection_scale : np.ndarray or None, optional
            Horizontal and vertical projection diagonal entries for SPH radii.

        Returns
        -------
        np.ndarray
            Boolean visibility mask in render buffer order.
        """
        if self.count == 0 or min(size) <= 0:
            return np.zeros(len(self.support), dtype=bool)

        transform = matrix.astype(np.float32).astype(np.float64)
        # Clip is inside when |x| <= w, |y| <= w, and 0 <= z <= w.
        margin = 1 + 2 * pixel_radius / np.asarray(size)
        sides = margin[:, None] * transform[3]
        planes = np.vstack(
            (
                sides + transform[:2],
                sides - transform[:2],
                transform[2],
                transform[3] - transform[2],
                transform[3],
            )
        )
        normal = planes[:, :3]
        furthest = (
            self.upper @ np.maximum(normal, 0).T
            + self.lower @ np.minimum(normal, 0).T
            + planes[:, 3]
        )

        # Estimate FP32 roundoff from the original dot products. The combined
        # plane coefficients may cancel even if those products are large.
        absolute = np.abs(transform)
        extent = np.maximum(np.abs(self.lower), np.abs(self.upper))
        clip_scale = extent @ absolute[:, :3].T + absolute[:, 3]
        side_scale = clip_scale[:, :2] + clip_scale[:, 3, None] * margin
        if projection_scale is not None:
            support = self.support[:, None] * np.abs(
                projection_scale.astype(np.float32)
            )
            # Adding both physical and pixel padding covers the shader's max.
            # Depth tests use particle centers in all deposition paths.
            furthest[:, :2] += support
            furthest[:, 2:4] += support
            side_scale += support
        scale = np.column_stack(
            (
                side_scale,
                side_scale,
                clip_scale[:, 2],
                clip_scale[:, 2] + clip_scale[:, 3],
                clip_scale[:, 3],
            )
        )
        tolerance = 16 * np.finfo(np.float32).eps * scale
        return ~np.any(furthest < -tolerance, axis=1)

    def ranges(self, mask: np.ndarray) -> list[tuple[int, int]]:
        """
        Merge touching visible blocks into particle buffer ranges.

        Parameters
        ----------
        mask : np.ndarray
            Boolean visibility mask with one entry per block.

        Returns
        -------
        list of tuple of int
            First particle index and particle count for each visible run.
        """
        edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
        starts = edges[::2] * self.block_size
        stops = np.minimum(edges[1::2] * self.block_size, self.count)
        return [(int(start), int(stop - start)) for start, stop in zip(starts, stops)]

    def reaches_pixel_diameter(
        self, depth_row: np.ndarray, projection: np.ndarray, diameter: float
    ) -> np.ndarray:
        """
        Find blocks that can contain kernels above the raster size threshold.

        Parameters
        ----------
        depth_row : np.ndarray
            FP32 coefficients for clip W, including the constant term.
        projection : np.ndarray
            FP32 horizontal and vertical projection scales and viewport sizes.
        diameter : float
            Minimum projected kernel diameter, in pixels.

        Returns
        -------
        np.ndarray
            Conservative mask of blocks that may contribute rasterized kernels.
        """
        normal = depth_row[:3].astype(np.float64)
        offset = float(depth_row[3])
        depth = (
            self.lower @ np.maximum(normal, 0)
            + self.upper @ np.minimum(normal, 0)
            + offset
        )
        extent = np.maximum(np.abs(self.lower), np.abs(self.upper))
        magnitude = extent @ np.abs(normal) + abs(offset)
        epsilon = 16 * np.finfo(np.float32).eps
        threshold = (depth - epsilon * magnitude) * (diameter * (1 - epsilon))
        # Match the shader's FP32 multiplication order, including overflow.
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            radius = self.support[:, None] * np.abs(projection[:2])
            projected = radius * projection[2:]
        return (threshold <= np.finfo(np.float32).tiny) | ~np.all(
            projected < threshold[:, None], axis=1
        )
