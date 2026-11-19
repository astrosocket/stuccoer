"""GPU scalar projection with caller-owned device configuration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Generic, TypeVar, cast
from weakref import WeakValueDictionary

if TYPE_CHECKING:
    from swiftvis.viewer import ParticleView
    from .point_density import DensityState
    from .ui import OverlayWindow

import numpy as np
import pygfx as gfx
import wgpu
from matplotlib import colormaps
from pygfx.renderers.wgpu import Binding, GfxTextureView

ProjectionView = TypeVar("ProjectionView", bound="ParticleView | DensityState")
_EMPTY_EXTREMA = np.array([0xFFFFFFFF, 0, 0, 0], dtype=np.uint32)
_BOUNDS_BYTES = 32
_HISTOGRAM_BINS = 1024

PARAMS_WGSL = """
struct Params {
    camera: mat4x4<f32>,
    projection: vec4<f32>, // projection diagonal, target width/height
    mapping: vec4<f32>,    // scaled limits, logarithmic, image opacity
    resolve: vec4<f32>,    // sum multiplier, sum mode, automatic bounds, point diameter
};
@group(0) @binding(0) var<uniform> p: Params;
"""

_SPLAT_WGSL = (
    PARAMS_WGSL
    + """
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> coefficients: array<vec2<f32>>;
struct Vertex {
    @builtin(position) position: vec4<f32>,
    @location(0) coord: vec2<f32>,
    @location(1) @interpolate(flat) coefficients: vec2<f32>,
};
@vertex
fn vs_main(@builtin(vertex_index) vertex: u32,
           @builtin(instance_index) index: u32) -> Vertex {
    let position_h = positions[index];
    let clip = p.camera * vec4<f32>(position_h.xyz, 1.0);
    var out: Vertex;
    // Clip whole splats whose centres are behind the eye or outside near/far.
    if (clip.w <= 0.0 || clip.z < 0.0 || clip.z > clip.w) {
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.coord = vec2<f32>(2.0);
        out.coefficients = vec2<f32>(0.0);
        return out;
    }
    let corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0,-1.0), vec2<f32>(1.0,-1.0), vec2<f32>(-1.0,1.0),
        vec2<f32>(1.0,1.0));
    let radius = position_h.w * abs(p.projection.xy) / clip.w;
    // Broaden unresolved kernels to a 2-pixel support radius. Rescale their
    // amplitude to preserve the analytic integral, avoiding vanishing splats.
    let effective = max(radius, 4.0 / p.projection.zw);
    let correction = (radius.x * radius.y) / (effective.x * effective.y);
    out.position = vec4<f32>(clip.xy + corners[vertex] * effective * clip.w,
                             clip.z, clip.w);
    out.coord = corners[vertex];
    out.coefficients = coefficients[index] * correction;
    return out;
}
struct Deposition {
    @location(0) numerator: f32,
    @location(1) denominator: f32,
};
@fragment
fn fs_main(in: Vertex) -> Deposition {
    let r = length(in.coord);
    if (r >= 1.0) { discard; }
    // Normalized 2D Wendland C2: 7/(pi H^2) (1-r/H)^4 (1+4r/H).
    // Physical 1/H^2 and global precision scaling are in coefficients.
    let t = 1.0-r;
    let kernel = 2.228169203 * t*t*t*t * (1.0+4.0*r);
    return Deposition(in.coefficients.x * kernel, in.coefficients.y * kernel);
}
"""
)

_TEXTURE_INPUT_WGSL = """
@group(0) @binding(1) var deposited: texture_2d<f32>;
@group(0) @binding(5) var denominator: texture_2d<f32>;
fn image_size() -> vec2<u32> { return textureDimensions(deposited); }
fn load_sums(pixel: vec2<u32>) -> vec2<f32> {
    return vec2<f32>(textureLoad(deposited, vec2<i32>(pixel), 0).r,
                     textureLoad(denominator, vec2<i32>(pixel), 0).r);
}
"""

_SCALAR_WGSL = """
fn resolve_value(sums: vec2<f32>) -> f32 {
    if (p.resolve.y > 0.5) { return sums.x * p.resolve.x; }
    return sums.x / sums.y;
}
"""

_LUT_WGSL = (
    PARAMS_WGSL
    + _TEXTURE_INPUT_WGSL
    + _SCALAR_WGSL
    + """
@group(0) @binding(2) var lut: texture_2d<f32>;
@group(0) @binding(3) var lut_sampler: sampler;
@group(0) @binding(4) var<storage, read> auto_bounds: array<f32>;
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let v = array<vec2<f32>,3>(vec2<f32>(-1.0,-1.0),
                              vec2<f32>(3.0,-1.0), vec2<f32>(-1.0,3.0));
    return vec4<f32>(v[index],0.0,1.0);
}
@fragment
fn fs_main(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let sums = load_sums(vec2<u32>(pixel.xy));
    if (sums.y <= 0.0) { return vec4<f32>(0.0); }
    var value = resolve_value(sums);
    var lo = p.mapping.x;
    var hi = p.mapping.y;
    if (p.resolve.z > 0.5) {
        if (auto_bounds[2] == 0.0) { return vec4<f32>(0.0); }
        lo = auto_bounds[0];
        hi = auto_bounds[1];
    }
    // Treat roundoff in an otherwise constant resolved image as constant.
    let has_span = p.resolve.z < 0.5 || (hi-lo) > 1e-5 * max(abs(lo), abs(hi));
    if (p.mapping.z > 0.5) {
        value = log(max(value, lo));
        lo = log(lo);
        hi = log(hi);
    }
    var t = 0.5;
    if (hi > lo && has_span) { t = clamp((value-lo)/(hi-lo), 0.0, 1.0); }
    let count = f32(textureDimensions(lut).x);
    let color = textureSampleLevel(lut, lut_sampler,
                                   vec2<f32>((t*(count-1.0)+0.5)/count, 0.5), 0.0);
    return vec4<f32>(color.rgb, color.a * p.mapping.w);
}
"""
)


_RANGE_WGSL = (
    PARAMS_WGSL
    + _TEXTURE_INPUT_WGSL
    + _SCALAR_WGSL
    + """
@group(0) @binding(2) var<storage, read_write> stats: array<atomic<u32>>;
struct Distribution {
    bounds: array<f32, 8>,
    histogram: array<atomic<u32>, 1024>,
};
@group(0) @binding(3) var<storage, read_write> distribution: Distribution;

// Sortable float keys allow atomic extrema for both signs.
fn key(v: f32) -> u32 {
    let b = bitcast<u32>(v);
    if ((b & 0x80000000u) != 0u) { return ~b; }
    return b ^ 0x80000000u;
}
fn unkey(k: u32) -> f32 {
    if ((k & 0x80000000u) != 0u) { return bitcast<f32>(k ^ 0x80000000u); }
    return bitcast<f32>(~k);
}
fn constant(lo: f32, hi: f32) -> bool {
    if (p.mapping.z > 0.5) { return hi-lo <= 1e-5; }
    return hi-lo <= 1e-5 * max(abs(lo), abs(hi));
}
fn scalar(pixel: vec2<u32>) -> vec2<f32> {
    if (any(pixel >= image_size())) { return vec2<f32>(0.0); }
    let sums = load_sums(pixel);
    if (sums.y <= 0.0) { return vec2<f32>(0.0); }
    var v = resolve_value(sums);
    // Comparison also excludes infinities and NaNs.
    if (!(abs(v) <= 3.402823e38)) { return vec2<f32>(0.0); }
    if (p.mapping.z > 0.5) {
        if (v <= 0.0) { return vec2<f32>(0.0); }
        v = log(v);
    }
    return vec2<f32>(v, 1.0);
}
var<workgroup> lows: array<f32, 256>;
var<workgroup> highs: array<f32, 256>;
var<workgroup> counts: array<u32, 256>;
@compute @workgroup_size(16, 16)
fn extrema(@builtin(global_invocation_id) pixel: vec3<u32>,
           @builtin(local_invocation_index) i: u32) {
    let sample = scalar(pixel.xy);
    lows[i] = select(3.402823e38, sample.x, sample.y > 0.0);
    highs[i] = select(-3.402823e38, sample.x, sample.y > 0.0);
    counts[i] = u32(sample.y);
    workgroupBarrier();
    for (var step = 128u; step > 0u; step /= 2u) {
        if (i < step) {
            lows[i] = min(lows[i], lows[i+step]);
            highs[i] = max(highs[i], highs[i+step]);
            counts[i] += counts[i+step];
        }
        workgroupBarrier();
    }
    if (i == 0u && counts[0] > 0u) {
        atomicMin(&stats[0], key(lows[0]));
        atomicMax(&stats[1], key(highs[0]));
        atomicAdd(&stats[2], counts[0]);
    }
}
@compute @workgroup_size(16, 16)
fn bin_pixels(@builtin(global_invocation_id) pixel: vec3<u32>) {
    let sample = scalar(pixel.xy);
    if (sample.y == 0.0) { return; }
    let lo = unkey(atomicLoad(&stats[0]));
    let hi = unkey(atomicLoad(&stats[1]));
    if (constant(lo, hi)) { return; }
    let t = (sample.x-lo)/(hi-lo);
    let bin = min(1023u, u32(clamp(t, 0.0, 1.0)*1024.0));
    atomicAdd(&distribution.histogram[bin], 1u);
}
@compute @workgroup_size(1)
fn percentiles() {
    let n = atomicLoad(&stats[2]);
    distribution.bounds[2] = f32(n);
    if (n == 0u) {
        distribution.bounds[0] = 1.0;
        distribution.bounds[1] = 1.0;
        distribution.bounds[4] = 1.0;
        distribution.bounds[5] = 1.0;
        return;
    }
    let lo = unkey(atomicLoad(&stats[0]));
    let hi = unkey(atomicLoad(&stats[1]));
    if (constant(lo, hi)) {
        // Constant images have every sample in the centre bin. Publish the
        // count once instead of contending for one atomic from every pixel.
        atomicStore(&distribution.histogram[512], n);
        var value = (lo+hi)*0.5;
        if (p.mapping.z > 0.5) { value = exp(value); }
        distribution.bounds[0] = value;
        distribution.bounds[1] = value;
        distribution.bounds[4] = value;
        distribution.bounds[5] = value;
        return;
    }
    var extent = vec2<f32>(lo, hi);
    if (p.mapping.z > 0.5) { extent = exp(extent); }
    distribution.bounds[4] = extent.x;
    distribution.bounds[5] = extent.y;
    let rank = vec2<f32>(0.01, 0.99) * f32(n-1u);
    // Match linear interpolation between adjacent order statistics. Locating
    // just the fractional rank in a bin fails when adjacent samples have gaps.
    let ranks = vec4<f32>(floor(rank.x), ceil(rank.x), floor(rank.y), ceil(rank.y));
    var samples = vec4<f32>(lo, lo, hi, hi);
    var cumulative = 0u;
    var found = vec4<bool>(false);
    for (var bin = 0u; bin < 1024u; bin++) {
        let count = atomicLoad(&distribution.histogram[bin]);
        let next = cumulative + count;
        for (var j = 0u; j < 4u; j++) {
            if (!found[j] && count > 0u && f32(next) > ranks[j]) {
                samples[j] = lo + (hi-lo)*(f32(bin)+0.5)/1024.0;
                found[j] = true;
            }
        }
        cumulative = next;
        if (all(found)) { break; }
    }
    var result = vec2<f32>(mix(samples.x, samples.y, fract(rank.x)),
                           mix(samples.z, samples.w, fract(rank.y)));
    if (p.mapping.z > 0.5) { result = exp(result); }
    distribution.bounds[0] = result.x;
    distribution.bounds[1] = result.y;
}
"""
)


def require_sph_blending(device: wgpu.GPUDevice) -> None:
    """
    Check that the shared device supports FP32 SPH accumulation.

    Parameters
    ----------
    device : wgpu.GPUDevice
        Device shared with the scene renderer.

    Raises
    ------
    RuntimeError
        If the device was created without the float32-blendable feature.
    """
    if "float32-blendable" not in device.features:
        raise RuntimeError(
            "SPH requires float32-blendable. Enable it on the application's "
            "wgpu device before creating any renderer."
        )


@dataclass(frozen=True)
class ProjectionPipelines:
    """Pipeline objects reusable by projections of one kind on one device."""

    deposition: wgpu.GPURenderPipeline | wgpu.GPUComputePipeline
    mapping: wgpu.GPURenderPipeline
    range_layout: wgpu.GPUBindGroupLayout
    ranges: tuple[wgpu.GPUComputePipeline, ...]


_PIPELINES: WeakValueDictionary[tuple[wgpu.GPUDevice, type], ProjectionPipelines] = (
    WeakValueDictionary()
)


class GPUProjection(ABC, Generic[ProjectionView]):
    """
    Schedule deposition, statistics, and RGBA8 resolve for one layer.

    Parameters
    ----------
    view : ParticleView or DensityState
        Viewer whose scene, selection and controls are used.
    """

    input_wgsl: ClassVar[str]

    def __init__(self, view: ProjectionView) -> None:
        """
        Create the GPU pipelines, shared resources and projection scene.

        Parameters
        ----------
        view : ParticleView or DensityState
            Viewer settings and geometry used by the projection.
        """
        self.view = view
        self.device = view.renderer.device
        self.uniform = self.device.create_buffer(
            size=112, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
        )
        key = (self.device, type(self))
        pipelines = _PIPELINES.get(key)
        if pipelines is None:
            pipelines = self.create_pipelines()
            _PIPELINES[key] = pipelines
        self.pipelines = pipelines
        usage = wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
        self.stats = self.device.create_buffer(size=16, usage=usage)
        self.distribution = self.device.create_buffer(
            size=_BOUNDS_BYTES + _HISTOGRAM_BINS * 4,
            usage=usage | wgpu.BufferUsage.COPY_SRC,
        )
        self.statistics_buffer: wgpu.GPUBuffer | None = None
        self.statistics_pending = False
        self.statistics_dirty = False
        self.histogram_counts = np.zeros(_HISTOGRAM_BINS, dtype=np.uint32)
        self.histogram_extent = (0.0, 1.0)
        self._histogram_key = None
        self.auto_range = (0.0, 1.0)
        self._range_scale: bool | None = None
        self._mapping_key = None
        self._lut_key = None
        self.sampler = self.device.create_sampler(
            mag_filter="linear", min_filter="linear"
        )
        self.lut = self.device.create_texture(
            size=(256, 1, 1),
            dimension="2d",
            format="rgba8unorm",
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
        )
        self.image = gfx.Image(
            gfx.Geometry(grid=gfx.Texture(np.zeros((1, 1, 4), np.uint8), dim=2)),
            gfx.ImageBasicMaterial(
                clim=(0, 255),
                depth_test=False,
                depth_write=False,
                alpha_mode="blend",
            ),
        )
        self.size: tuple[int, int] | None = None
        self.accumulation: wgpu.GPUTexture | None = None
        self.value_scale = self.weight_scale = 1.0
        self._camera_key = None
        self.dirty = True
        self.upload_particles()

    def create_pipelines(self) -> ProjectionPipelines:
        """
        Build the immutable pipelines shared by layers on this device.

        Returns
        -------
        ProjectionPipelines
            Deposition, statistics and colour resolve pipelines.
        """
        mapping = self.pipeline(
            _LUT_WGSL.replace(_TEXTURE_INPUT_WGSL, self.input_wgsl), "rgba8unorm", None
        )
        module = self.device.create_shader_module(
            code=_RANGE_WGSL.replace(_TEXTURE_INPUT_WGSL, self.input_wgsl)
        )
        # Explicit shared layout: shader entry points use different subsets.
        range_layout = self.device.create_bind_group_layout(
            entries=[
                dict(
                    binding=0,
                    visibility=wgpu.ShaderStage.COMPUTE,
                    buffer=dict(type="uniform"),
                ),
                *[
                    dict(binding=index, visibility=wgpu.ShaderStage.COMPUTE, **layout)
                    for index, layout in self.input_layout().items()
                ],
                *[
                    dict(
                        binding=i,
                        visibility=wgpu.ShaderStage.COMPUTE,
                        buffer=dict(type="storage"),
                    )
                    for i in (2, 3)
                ],
            ]
        )
        layout = self.device.create_pipeline_layout(bind_group_layouts=[range_layout])
        ranges = tuple(
            self.device.create_compute_pipeline(
                layout=layout, compute=dict(module=module, entry_point=name)
            )
            for name in ("extrema", "bin_pixels", "percentiles")
        )
        return ProjectionPipelines(
            self.create_deposition_pipeline(), mapping, range_layout, ranges
        )

    @abstractmethod
    def create_deposition_pipeline(
        self,
    ) -> wgpu.GPURenderPipeline | wgpu.GPUComputePipeline:
        """Compile the pipeline used for particle deposition."""

    def pipeline(
        self,
        code: str,
        format: str | list[str],
        blend: dict | None,
        *,
        topology: wgpu.enums.PrimitiveTopologyEnum = "triangle-list",
    ) -> wgpu.GPURenderPipeline:
        """
        Create a render pipeline from shader code and blend settings.

        Parameters
        ----------
        code : str
            WGSL source defining the rendering entry points.
        format : str or list of str
            Render target texture format or one format per target.
        blend : dict | None
            Colour blend settings, or None to disable blending.
        topology : str, optional
            Primitive topology.

        Returns
        -------
        wgpu.GPURenderPipeline
            Compiled render pipeline for the specified shader and target format.
        """
        module = self.device.create_shader_module(code=code)
        return self.device.create_render_pipeline(
            layout="auto",
            vertex=dict(module=module, entry_point="vs_main"),
            primitive=dict(topology=topology),
            fragment=dict(
                module=module,
                entry_point="fs_main",
                targets=[
                    dict(format=target_format, blend=blend)
                    for target_format in (
                        format if isinstance(format, list) else [format]
                    )
                ],
            ),
        )

    def bind(
        self,
        pipeline: wgpu.GPURenderPipeline | wgpu.GPUComputePipeline,
        resources: dict | list,
    ) -> wgpu.GPUBindGroup:
        """
        Bind resources using the pipeline layout.

        Parameters
        ----------
        pipeline : wgpu.GPURenderPipeline
            Render pipeline used by the pass.
        resources : dict or list
            Resource bindings keyed by binding index.

        Returns
        -------
        wgpu.GPUBindGroup
            Bind group containing the supplied shader resources.
        """
        return self.device.create_bind_group(
            layout=pipeline.get_bind_group_layout(0),
            entries=[
                dict(binding=i, resource=resource)
                for i, resource in (
                    resources.items()
                    if isinstance(resources, dict)
                    else enumerate(resources)
                )
            ],
        )

    @abstractmethod
    def upload_particles(self) -> None:
        """Bind the particle inputs for deposition."""

    def update_lut(self) -> None:
        """Upload the current colormap lookup table."""
        if self._lut_key == self.view.cmap:
            return
        data = np.ascontiguousarray(
            colormaps[self.view.cmap](np.linspace(0, 1, 256), bytes=True)
        )
        self.device.queue.write_texture(
            dict(texture=self.lut), data, dict(bytes_per_row=1024), (256, 1, 1)
        )
        self._lut_key = self.view.cmap

    @abstractmethod
    def input_layout(self) -> dict:
        """Return the bind group layout for accumulated pixels."""

    @abstractmethod
    def input_resources(self) -> dict:
        """Return bindings to the current accumulation resources."""

    @abstractmethod
    def create_accumulation(self, size: tuple[int, int]) -> wgpu.GPUTexture | None:
        """Allocate accumulation resources for the projection size."""

    def resize_projection(self, size: tuple[int, int]) -> None:
        """
        Resize accumulation and output resources for the render target.

        Parameters
        ----------
        size : tuple[int, int]
            Projection width and height in render pixels.
        """
        self.size = size
        self.accumulation = self.create_accumulation(size)
        self.output = gfx.Texture(
            dim=2,
            size=(*size, 1),
            format="rgba8unorm",
            colorspace="srgb",
            usage=wgpu.TextureUsage.RENDER_ATTACHMENT
            | wgpu.TextureUsage.TEXTURE_BINDING,
        )
        output_binding = Binding(
            "projection", "texture/auto", GfxTextureView(self.output)
        )
        entry, _ = output_binding.get_bind_group_descriptors(0)
        self.output_view: wgpu.GPUTextureView = entry["resource"]
        self.image.geometry = gfx.Geometry(grid=self.output)
        # Image texel centres start at (0,0); flip Y to match framebuffer rows.
        self.image.local.scale = (2 / size[0], -2 / size[1], 1)
        self.image.local.position = (-1 + 1 / size[0], 1 - 1 / size[1], 0)
        accumulation_inputs = self.input_resources()
        self.map_bind = self.bind(
            self.pipelines.mapping,
            {
                0: dict(buffer=self.uniform),
                2: self.lut.create_view(),
                3: self.sampler,
                4: dict(buffer=self.distribution, size=_BOUNDS_BYTES),
                **accumulation_inputs,
            },
        )
        resources = {
            0: dict(buffer=self.uniform),
            2: dict(buffer=self.stats),
            3: dict(buffer=self.distribution),
            **accumulation_inputs,
        }
        self.range_bind = self.device.create_bind_group(
            layout=self.pipelines.range_layout,
            entries=[
                dict(binding=index, resource=resource)
                for index, resource in resources.items()
            ],
        )
        self.dirty = True

    def read_cpu_statistics(self) -> bool:
        """
        Return whether projected statistics should be read by the CPU.

        Returns
        -------
        bool
            Whether the active mapping needs CPU histogram statistics.
        """
        return True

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
        pass

    @abstractmethod
    def encode_deposition(self, encoder: wgpu.GPUCommandEncoder) -> None:
        """Encode the particle deposition pass."""

    def render(self) -> None:
        """Update the visible layer's projection image when its inputs change."""
        view = self.view
        self.image.visible = view.points.visible
        if not view.points.visible:
            return
        width, height = view.renderer.physical_size
        size = int(width), int(height)
        if min(size) < 1:
            return
        if size != self.size:
            self.resize_projection(size)
        self.update_lut()
        # The frame callback advances the controller before preparing the gas
        # and halo overlays, so every layer uses the same camera state.
        camera = view.camera
        camera.set_view_size(*view.renderer.logical_size)
        # pygfx's cached descriptor is annotated only for transform classes.
        matrix = camera.camera_matrix  # ty: ignore[invalid-attribute-access]
        camera_key = matrix.tobytes()
        deposit = self.dirty or camera_key != self._camera_key
        mapping = view.mapping
        name = mapping.color_by
        assert name is not None
        logarithmic = bool(mapping.logarithmic)
        automatic = name not in mapping.color_limits
        histogram_widget = view.histogram_widget
        need_statistics = automatic or histogram_widget is not None
        read_statistics = need_statistics and self.read_cpu_statistics()
        if deposit:
            self._range_scale = None
        update_range = need_statistics and logarithmic != self._range_scale
        window = view.window
        if update_range:
            self.statistics_dirty = True
        copy_statistics = (
            window is not None
            and read_statistics
            and self.statistics_dirty
            and not self.statistics_pending
        )
        # Reuse the resolved texture for overlay-only or unchanged redraws.
        # Automatic mapping reads GPU bounds, so CPU limits are not an input.
        mapping_key = (
            self._lut_key,
            logarithmic,
            view.alpha,
            view.projection,
            automatic,
            None if automatic else mapping.value_range,
        )
        update_mapping = (
            deposit or (automatic and update_range) or mapping_key != self._mapping_key
        )
        if update_mapping or update_range or copy_statistics:
            encoder = self.device.create_command_encoder()
        if update_mapping or update_range:
            projection = (
                camera.projection_matrix  # ty: ignore[invalid-attribute-access]
            )
            params = np.zeros(28, np.float32)
            params[:16] = matrix.T.ravel()
            params[16:20] = (projection[0, 0], projection[1, 1], *size)
            lo, hi = mapping.value_range
            params[20:24] = (
                lo / self.value_scale,
                hi / self.value_scale,
                float(logarithmic),
                view.alpha,
            )
            params[24:27] = (
                self.weight_scale,
                float(view.projection == "sum"),
                float(automatic),
            )
            self.extra_params(params, size)
            self.device.queue.write_buffer(self.uniform, 0, params)
            if update_range:
                self.device.queue.write_buffer(self.stats, 0, _EMPTY_EXTREMA)
                encoder.clear_buffer(self.distribution, _BOUNDS_BYTES)
            if deposit:
                self.encode_deposition(encoder)
            if update_range:
                for i, pipeline in enumerate(self.pipelines.ranges):
                    compute = encoder.begin_compute_pass()
                    compute.set_pipeline(pipeline)
                    compute.set_bind_group(0, self.range_bind)
                    compute.dispatch_workgroups(
                        (size[0] + 15) // 16 if i < 2 else 1,
                        (size[1] + 15) // 16 if i < 2 else 1,
                    )
                    compute.end()
                self._range_scale = logarithmic
            if update_mapping:
                self.draw_pass(
                    encoder,
                    self.output_view,
                    self.pipelines.mapping,
                    self.map_bind,
                    3,
                    1,
                )
                self._mapping_key = mapping_key
        if copy_statistics:
            if self.statistics_buffer is None:
                self.statistics_buffer = self.device.create_buffer(
                    size=self.distribution.size,
                    usage=wgpu.BufferUsage.COPY_DST | wgpu.BufferUsage.MAP_READ,
                )
            encoder.copy_buffer_to_buffer(
                self.distribution, 0, self.statistics_buffer, 0, self.distribution.size
            )
        if update_mapping or update_range or copy_statistics:
            self.device.queue.submit([encoder.finish()])
        self.dirty = False
        self._camera_key = camera_key
        if copy_statistics:
            assert window is not None and self.statistics_buffer is not None
            self.map_statistics(window, self.statistics_buffer)
        elif read_statistics and self.statistics_dirty and window is None:
            # Explicit offscreen draws expose their statistics immediately.
            self.apply_statistics(
                self.device.queue.read_buffer(self.distribution), automatic
            )
            self.statistics_dirty = False
        elif (
            automatic
            and read_statistics
            and not self.statistics_pending
            and not self.statistics_dirty
            and mapping.value_range != self.auto_range
        ):
            # Mapping edits can change the controls while the GPU bounds stay valid.
            mapping.value_range = self.auto_range
            if window is not None and not window.read_pending:
                window.refresh()
        histogram_key = (name, logarithmic, mapping.value_range)
        if histogram_widget is not None and (
            histogram_key != self._histogram_key or (update_range and window is None)
        ):
            histogram_widget.update()
        self._histogram_key = histogram_key

    def map_statistics(self, window: OverlayWindow, buffer: wgpu.GPUBuffer) -> None:
        """
        Publish native histogram data when its GPU copy is ready.

        Parameters
        ----------
        window : OverlayWindow
            Native window whose active projection requested the statistics.
        buffer : wgpu.GPUBuffer
            Staging buffer containing the bounds and histogram.
        """
        from rendercanvas.pyside6 import loop

        view = self.view
        geometry = view.points.geometry
        mapping = view.mapping
        field = mapping.color_by, mapping.logarithmic, view.projection
        self.statistics_dirty = False
        self.statistics_pending = True

        async def receive() -> None:
            """Read the staged data and publish it to the still-active controls."""
            try:
                # As in rendercanvas, the submitted copy needs no extra flush.
                await buffer.map_async("READ_NOSYNC")
                try:
                    data = buffer.read_mapped()
                finally:
                    buffer.unmap()
            except BaseException:
                self.statistics_buffer = None
                self.statistics_dirty = True
                buffer.destroy()
                raise
            finally:
                self.statistics_pending = False
            if window.canvas.get_closed():
                return
            if (
                window.view is not None
                and window.view.active_projection is self
                and view.points.visible
                and view.points.geometry is geometry
                and not self.dirty
                and view.mapping is mapping
                and field == (mapping.color_by, mapping.logarithmic, view.projection)
            ):
                automatic = mapping.color_by not in mapping.color_limits
                previous = mapping.value_range
                locked = self.apply_statistics(data, automatic)
                if (
                    locked or previous != mapping.value_range
                ) and not window.read_pending:
                    window.refresh()
                if view.histogram_widget is not None:
                    view.histogram_widget.update()
                if locked:
                    window.canvas.request_draw()
            else:
                self.statistics_dirty = True
            if self.statistics_dirty:
                window.canvas.request_draw()

        # Starting the map inline can make the following submits wait for GPU
        # projection work. Let rendercanvas finish submitting the frame first.
        loop.add_task(receive, name="projected statistics readback")

    def apply_statistics(self, data: memoryview, automatic: bool) -> bool:
        """
        Decode projected bounds and counts, and update the automatic range.

        Parameters
        ----------
        data : memoryview
            Packed projected bounds followed by histogram bins.
        automatic : bool
            Whether the current colour mapping uses automatic bounds.

        Returns
        -------
        bool
            Whether the first valid range was locked.
        """
        mapping = self.view.mapping
        name = mapping.color_by
        assert name is not None
        bounds = np.frombuffer(data, np.float32, count=_BOUNDS_BYTES // 4)
        self.histogram_counts = np.frombuffer(data, np.uint32, offset=_BOUNDS_BYTES)
        self.histogram_extent = tuple(
            map(float, bounds[4:6].astype(float) * self.value_scale)
        )
        if bounds[2] > 0:
            low, high = bounds[:2].astype(float) * self.value_scale
            self.auto_range = float(low), float(high)
        else:
            self.auto_range = (1.0, 1.0) if mapping.logarithmic else (0.0, 0.0)
        if automatic:
            mapping.value_range = self.auto_range
            return bool(bounds[2] > 0 and mapping.freeze_initial_range(name))
        return False

    @staticmethod
    def draw_pass(
        encoder: wgpu.GPUCommandEncoder,
        target: wgpu.GPUTextureView | list[wgpu.GPUTextureView],
        pipeline: wgpu.GPURenderPipeline,
        binding: wgpu.GPUBindGroup,
        vertices: int,
        instances: int,
    ) -> None:
        """
        Encode a render pass with the given pipeline and draw counts.

        Parameters
        ----------
        encoder : wgpu.GPUCommandEncoder
            Command encoder receiving the render commands.
        target : GPUTextureView or list of GPUTextureView
            Texture view receiving the render pass.
        pipeline : wgpu.GPURenderPipeline
            Render pipeline used by the pass.
        binding : wgpu.GPUBindGroup
            Bind group supplying shader resources.
        vertices : int
            Number of vertices to draw.
        instances : int
            Number of particle instances to draw.
        """
        render = encoder.begin_render_pass(
            color_attachments=[
                dict(
                    view=attachment,
                    resolve_target=None,
                    clear_value=(0, 0, 0, 0),
                    load_op="clear",
                    store_op="store",
                )
                for attachment in (
                    target if isinstance(target, (list, tuple)) else [target]
                )
            ]
        )
        render.set_pipeline(pipeline)
        render.set_bind_group(0, binding)
        render.draw(vertices, instances)
        render.end()


class GPUSplats(GPUProjection["ParticleView"]):
    """Project gas kernels into two full-precision accumulation textures."""

    input_wgsl = _TEXTURE_INPUT_WGSL

    def __init__(self, view: ParticleView) -> None:
        """
        Initialize the SPH renderer with validated physical particle fields.

        Parameters
        ----------
        view : ParticleView
            Viewer supplying the gas geometry and scalar field.
        """
        require_sph_blending(view.renderer.device)
        self.position_key: tuple | None = None
        self.particle_key: tuple | None = None
        super().__init__(view)

    def create_deposition_pipeline(self) -> wgpu.GPURenderPipeline:
        """Compile the SPH splat pipeline."""
        blend = dict(operation="add", src_factor="one", dst_factor="one")
        return self.pipeline(
            _SPLAT_WGSL,
            ["r32float", "r32float"],
            dict(color=blend, alpha=blend),
            topology="triangle-strip",
        )

    def upload_particles(self) -> None:
        """Upload the selected particles to the deposition buffers."""
        view = self.view
        geometry = cast(gfx.Geometry, view.points.geometry)
        values, _ = view.quantities[view.color_by]
        if values is None:
            raise ValueError("SPH projection requires a scalar particle quantity")
        masses = None
        if view.projection == "mean":
            masses = view.quantities["masses"][0]
            assert masses is not None
        position_key = (
            geometry.positions,
            geometry.positions.rev,
            geometry.sizes,
            geometry.sizes.rev,
        )
        key = (position_key, id(values), id(masses), view.projection)
        if key == self.particle_key:
            return
        stats = view.selection["scalar_stats"][view.color_by]
        self.particle_count = len(values)
        self.value_scale = max(abs(stats.minimum), abs(stats.maximum), 1e-30)
        # Common scaling retains physical relative weights and cancels in a
        # weighted mean. Accumulate in FP32 so faint coefficients survive.
        sizes = geometry.sizes.data
        if position_key != self.position_key:
            positions = np.empty((len(values), 4), dtype=np.float32)
            positions[:, :3] = geometry.positions.data
            np.multiply(sizes, 0.5, out=positions[:, 3])
            self.position_buffer = self.device.create_buffer_with_data(
                data=positions, usage=wgpu.BufferUsage.STORAGE
            )
            self.position_key = position_key
        weights = sizes.astype(np.float64)
        weights *= 0.5
        np.square(weights, out=weights)
        valid = np.isfinite(values) if stats.hidden else True
        np.divide(
            1.0 if masses is None else masses,
            weights,
            out=weights,
            where=valid,
        )
        if stats.hidden:
            np.copyto(weights, 0.0, where=np.logical_not(valid))
        self.weight_scale = float(weights.max())
        coefficients = np.empty((len(values), 2), dtype=np.float32)
        np.divide(weights, self.weight_scale, out=coefficients[:, 1])
        # Multiply by the rounded FP32 denominator, matching accumulation.
        np.divide(values, self.value_scale, out=weights, where=valid)
        np.multiply(weights, coefficients[:, 1], out=coefficients[:, 0])
        coefficients_buffer = self.device.create_buffer_with_data(
            data=coefficients, usage=wgpu.BufferUsage.STORAGE
        )
        self.splat_bind = self.bind(
            cast(wgpu.GPURenderPipeline, self.pipelines.deposition),
            [
                dict(buffer=self.uniform),
                dict(buffer=self.position_buffer),
                dict(buffer=coefficients_buffer),
            ],
        )
        self.particle_key = key
        self.dirty = True

    def input_layout(self) -> dict:
        """
        Return the resolve shader input binding layout.

        Returns
        -------
        dict
            The resolve shader input binding layout.
        """
        texture = dict(
            texture=dict(sample_type="unfilterable-float", view_dimension="2d")
        )
        return {1: texture, 5: texture}

    def input_resources(self) -> dict:
        """
        Return the current accumulation resources for resolve bindings.

        Returns
        -------
        dict
            The current accumulation resources for resolve bindings.
        """
        assert self.accumulation is not None
        return dict(zip((1, 5), self.deposition_targets))

    def create_accumulation(self, size: tuple[int, int]) -> wgpu.GPUTexture:
        """
        Allocate accumulation storage for the projection dimensions.

        Parameters
        ----------
        size : tuple[int, int]
            Projection width and height in render pixels.

        Returns
        -------
        wgpu.GPUTexture
            Numerator texture for the accumulation pass.
        """
        usage = (
            wgpu.TextureUsage.RENDER_ATTACHMENT
            | wgpu.TextureUsage.TEXTURE_BINDING
            | wgpu.TextureUsage.COPY_SRC
        )
        numerator = self.device.create_texture(
            size=(*size, 1), format="r32float", usage=usage
        )
        self.denominator = self.device.create_texture(
            size=(*size, 1), format="r32float", usage=usage
        )
        self.deposition_targets = [
            numerator.create_view(),
            self.denominator.create_view(),
        ]
        return numerator

    def encode_deposition(self, encoder: wgpu.GPUCommandEncoder) -> None:
        """
        Encode particle accumulation into the command buffer.

        Parameters
        ----------
        encoder : wgpu.GPUCommandEncoder
            Command encoder receiving the render commands.
        """
        assert self.accumulation is not None
        self.draw_pass(
            encoder,
            self.deposition_targets,
            cast(wgpu.GPURenderPipeline, self.pipelines.deposition),
            self.splat_bind,
            4,
            self.particle_count,
        )
