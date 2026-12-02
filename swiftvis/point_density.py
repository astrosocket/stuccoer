"""GPU point counts followed by logarithmic density mapping, without RGB deposition."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from swiftvis.viewer import ParticleView

    from .ui import MappingHistogram, OverlayWindow

import numpy as np
import pygfx as gfx
import wgpu
from pygfx.renderers.wgpu import Binding

from .gpu import PARAMS_WGSL, VISIBLE_PARTICLES_WGSL, GPUProjection
from .mapping import DENSITY_UNITS as DENSITY_UNITS
from .mapping import NUMBER_DENSITY as NUMBER_DENSITY
from .mapping import DEFAULT_POINT_COLORMAPS, ColorMapping
from .spatial import PARTICLE_BLOCK_SIZE, ParticleBlocks, spatial_order

_COUNT_WGSL = (
    PARAMS_WGSL
    + VISIBLE_PARTICLES_WGSL
    + """
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read_write> counts: array<atomic<u32>>;
@compute @workgroup_size(64)
fn count_points(@builtin(global_invocation_id) id: vec3<u32>,
                @builtin(num_workgroups) groups: vec3<u32>) {
    let index = particle_index(id.x + id.y * groups.x * 64u);
    if (index >= arrayLength(&positions) / 3u) { return; }
    let point = vec3<f32>(positions[index*3u], positions[index*3u+1u], positions[index*3u+2u]);
    let clip = p.camera * vec4<f32>(point, 1.0);
    if (clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w) { return; }
    let size = vec2<i32>(p.projection.zw);
    let centre = (clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5) * p.projection.zw;
    // Subpixel points deposit one full count into the nearest pixel. No
    // broadening to an SPH kernel, and no disappearing 0.1-pixel markers.
    if (p.resolve.w <= 1.0) {
        let pixel = vec2<i32>(floor(centre));
        if (all(pixel >= vec2<i32>(0)) && all(pixel < size)) {
            atomicAdd(&counts[u32(pixel.y * size.x + pixel.x)], 1u);
        }
        return;
    }
    let radius = p.resolve.w * 0.5;
    let lo = max(vec2<i32>(floor(centre - radius)), vec2<i32>(0));
    let hi = min(vec2<i32>(floor(centre + radius)), size - 1);
    for (var y = lo.y; y <= hi.y; y++) {
        for (var x = lo.x; x <= hi.x; x++) {
            let delta = (vec2<f32>(f32(x), f32(y)) + 0.5) - centre;
            if (dot(delta, delta) <= radius * radius) {
                atomicAdd(&counts[u32(y * size.x + x)], 1u);
            }
        }
    }
}
"""
)

_COUNT_INPUT_WGSL = """
@group(0) @binding(1) var<storage, read> projected_counts: array<u32>;
fn image_size() -> vec2<u32> { return vec2<u32>(p.projection.zw); }
fn load_sums(pixel: vec2<u32>) -> vec2<f32> {
    let count = f32(projected_counts[pixel.y * u32(p.projection.z) + pixel.x]);
    return vec2<f32>(count, select(0.0, 1.0, count > 0.0));
}
"""


class DensityState:
    """Point geometry and colour mapping for one count image."""

    def __init__(self, owner: ParticleView, name: str, points: gfx.Points) -> None:
        """
        Bind the point layer to its viewer and mapping.

        Parameters
        ----------
        owner : ParticleView
            Viewer sharing its camera and device with the point layer.
        name : str
            Particle group drawn by this layer.
        points : gfx.Points
            Point geometry and screen diameter.
        """
        self.owner, self.name, self.points = owner, name, points
        self.camera, self.renderer = owner.camera, owner.renderer
        self.mapping = (
            owner.point_mapping
            if name == owner.particle_type
            else ColorMapping(NUMBER_DENSITY, True, DEFAULT_POINT_COLORMAPS.get(name))
        )
        self.alpha = (
            owner.alpha
            if name == owner.particle_type and not owner.supports_sph
            else 0.9
        )
        self.projection = "sum"

    @property
    def active(self) -> bool:
        """Return whether this layer supplies the active colour panel."""
        return self.name == self.owner.particle_type and self.owner.density_mode

    @property
    def window(self) -> OverlayWindow | None:
        """Return the native window for the active layer."""
        return self.owner.window if self.active else None

    @property
    def histogram_widget(self) -> MappingHistogram | None:
        """Return the histogram widget for the active layer."""
        return self.owner.histogram_widget if self.active else None

    @property
    def cmap(self) -> str:
        """Return the layer's palette or the viewer's current palette."""
        return self.mapping.cmap or self.owner.cmap

    @property
    def value_range(self) -> tuple[float, float]:
        """Return the layer's current colour bounds."""
        return self.mapping.value_range


class PointDensity(GPUProjection[DensityState]):
    """
    Independent count/resolve passes for one point layer on the shared device.

    Parameters
    ----------
    owner : ParticleView
        Viewer owning this point layer.
    name : str
        Particle field, layer or attribute name.
    points : gfx.Points
        Point geometry or coordinates used by the renderer.

    Notes
    -----
    Atomic integer counts avoid float blending and require no optional GPU
    features. Resolve and histogram passes read the integer count buffer directly; no
    intermediate floating-point count texture is allocated.
    Larger dots use a circular top-hat footprint; count/area gives projected
    number density in logical screen pixels, independent of render resolution
    in the resolved limit. Subpixel dots count in one raster pixel.
    """

    input_wgsl = _COUNT_INPUT_WGSL

    def __init__(self, owner: ParticleView, name: str, points: gfx.Points) -> None:
        """
        Initialize the compute pipelines and point buffers.

        Parameters
        ----------
        owner : ParticleView
            Viewer that owns the layer.
        name : str
            Particle layer name.
        points : gfx.Points
            Point geometry and screen diameter for deposition.
        """
        super().__init__(DensityState(owner, name, points))
        self._position_buffer = cast(gfx.Geometry, points.geometry).positions
        self._position_revision = self._position_buffer.rev
        self._diameter_key = None
        self.update_lut()

    def create_deposition_pipeline(self) -> wgpu.GPUComputePipeline:
        """Compile the point accumulation pipeline."""
        return self.device.create_compute_pipeline(
            layout="auto",
            compute=dict(
                module=self.device.create_shader_module(code=_COUNT_WGSL),
                entry_point="count_points",
            ),
        )

    def upload_particles(self) -> None:
        """Upload the selected particles to the deposition buffers."""
        resource = cast(gfx.Geometry, self.view.points.geometry).positions
        positions = resource.data
        self.particle_count = len(positions)
        reordered = self.particle_count > PARTICLE_BLOCK_SIZE
        if reordered:
            positions = np.take(positions, spatial_order(positions), axis=0)
        self.block_bounds = ParticleBlocks.from_positions(
            positions, block_size=PARTICLE_BLOCK_SIZE
        )
        self.create_compute_block_buffer()

        if not self.particle_count:
            self.buffer = self.device.create_buffer(
                size=12, usage=wgpu.BufferUsage.STORAGE
            )
        elif reordered or not resource.usage & wgpu.BufferUsage.STORAGE:
            self.buffer = self.device.create_buffer_with_data(
                data=positions, usage=wgpu.BufferUsage.STORAGE
            )
        else:
            # The background render synchronizes pygfx uploads before counting.
            binding = Binding("positions", "buffer/read_only_storage", resource)
            entry, _ = binding.get_bind_group_descriptors(0)
            self.buffer = entry["resource"]["buffer"]
        self.dirty = True
        if self.size is not None:
            self.bind_count()

    def bind_count(self) -> None:
        """Bind the current particle and count buffers for deposition."""
        self.count_bind = self.bind(
            cast(wgpu.GPUComputePipeline, self.pipelines.deposition),
            {
                0: dict(buffer=self.uniform),
                1: dict(buffer=self.buffer),
                2: dict(buffer=self.counts),
                4: dict(buffer=self.compute_block_buffer),
            },
        )

    def create_accumulation(self, size: tuple[int, int]) -> None:
        """
        Allocate accumulation storage for the projection dimensions.

        Parameters
        ----------
        size : tuple[int, int]
            Projection width and height in render pixels.
        """
        self.counts = self.device.create_buffer(
            size=size[0] * size[1] * 4,
            usage=wgpu.BufferUsage.STORAGE
            | wgpu.BufferUsage.COPY_DST
            | wgpu.BufferUsage.COPY_SRC,
        )
        self.bind_count()
        return None  # Resolve and histogram shaders read integer counts directly.

    def input_layout(self) -> dict:
        """
        Return the resolve shader input binding layout.

        Returns
        -------
        dict
            The resolve shader input binding layout.
        """
        return {1: dict(buffer=dict(type="read-only-storage"))}

    def input_resources(self) -> dict:
        """
        Return the current accumulation resources for resolve bindings.

        Returns
        -------
        dict
            The current accumulation resources for resolve bindings.
        """
        return {1: dict(buffer=self.counts)}

    def read_cpu_statistics(self) -> bool:
        # Optional layers map directly from GPU statistics. Only the active
        # mapping panel needs a small CPU histogram, avoiding per-layer stalls.
        """
        Return whether projected statistics should be read by the CPU.

        Returns
        -------
        bool
            Whether the active mapping needs CPU histogram statistics.
        """
        return self.view.active

    def extra_params(self, params: np.ndarray, size: tuple[int, int]) -> None:
        """
        Write renderer-specific values into the uniform parameters.

        Parameters
        ----------
        params : np.ndarray
            Uniform array updated in place.
        size : tuple[int, int]
            Projection width and height in render pixels.
        """
        factor = size[1] / max(self.view.renderer.logical_size[1], 1)
        diameter = cast(gfx.PointsMaterial, self.view.points.material).size
        params[27] = diameter * factor
        # Counts are uniform over the screen-space circular footprint. Use one
        # raster pixel's logical area for subpixel markers.
        self.weight_scale = 1 / max(np.pi * (diameter / 2) ** 2, 1 / factor**2)
        params[24] = self.weight_scale

    def encode_deposition(self, encoder: wgpu.GPUCommandEncoder) -> None:
        """
        Encode particle accumulation into the command buffer.

        Parameters
        ----------
        encoder : wgpu.GPUCommandEncoder
            Command encoder receiving the render commands.
        """
        encoder.clear_buffer(self.counts)
        if self.visible_blocks.any():
            compute = encoder.begin_compute_pass()
            compute.set_pipeline(
                cast(wgpu.GPUComputePipeline, self.pipelines.deposition)
            )
            compute.set_bind_group(0, self.count_bind)
            self.dispatch_visible_particles(compute)
            compute.end()

    def prepare_particles(self) -> None:
        """Bind changed geometry and invalidate counts for a new point footprint."""
        points = self.view.points
        if not points.visible:
            return
        positions = cast(gfx.Geometry, points.geometry).positions
        if (
            positions is not self._position_buffer
            or positions.rev != self._position_revision
        ):
            self._position_buffer = positions
            self._position_revision = positions.rev
            self.upload_particles()

        size_key = (
            cast(gfx.PointsMaterial, points.material).size,
            tuple(self.view.renderer.physical_size),
            tuple(self.view.renderer.logical_size),
        )
        if size_key != self._diameter_key:
            self._diameter_key = size_key
            self.dirty = True
