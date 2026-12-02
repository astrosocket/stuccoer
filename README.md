# stuccoer

Interactive particle visualization alongside `swiftsimio`, with optional
SWIFTGalaxy inputs.

Install from this repository with Python 3.11.1 or later.

```sh
python -m pip install '.[qt]'
# For the public FLAMINGO CLI:
python -m pip install '.[flamingo]'
```

To install from this checkout with the `swiftsimio` Git branch `gusteau`, use
`python -m pip install --upgrade --group gusteau '.[qt]'` with pip 25.1 or later.
With uv, use `uv sync --extra qt`.

```python
import swiftsimio
import wgpu
from stuccoer import visualize

wgpu.preconfigure_default_device(
    "my-application",
    preferred_features={"float32-blendable", "shader-float32-atomic"},
)
data = swiftsimio.load("snapshot.hdf5")
view = visualize(data)
```

For large snapshots, construct a `swiftsimio.mask` and pass it to `load` first.
The viewer displays the supplied selection, without imposing a halo selection
or recentering. The same interface accepts an existing `swiftgalaxy.SWIFTGalaxy`:

```python
view = visualize(galaxy, color_by="temperatures", cmap="viridis")
```

Gas with smoothing lengths uses GPU Wendland C2 SPH. Gas without smoothing
lengths, stars, dark matter and black holes use projected point counts. For SPH
mean projections, the viewer selects the first available field from temperature,
density and mass. Source coordinates and units are preserved.

```python
view.set_colors(color_by="masses", logarithmic=True, color_limits=(1e3, 1e7))
view.set_layer("stars", True)
view.set_layer("black_holes", True)
view.set_dot_mode(True)
view.set_point_size("gas", 3)
view.set_render_scale(1)
view.cube_tool.add_cube([0, 0, 0], 100)  # physical kpc, in input's coordinate frame
```

The native panel offers colour/property controls, optional stars/DM/black-hole
layers and cube scatter plots. WASD moves, arrow keys look, Q/E rolls,
Space/Shift moves vertically, and the wheel changes movement speed.
Automatic movement speed scales with the physical size of the active Halo/Cell
selection, retaining your wheel adjustment when switching. For a fixed speed in
physical kpc/s, use `visualize(data, movement_speed=1000)` or
`stuccoer --halo-index 100000 --movement-speed 1000`.
`view.set_movement_speed(None)` restores automatic speed. Click/drag
to place or edit cubes; Alt-drag changes depth, Delete removes the active cube.
The sole native interface is the prototype's `ui_v2`: a full-width canvas, floating
controls, hover-revealed point sliders, and an integrated histogram/colour panel.

For applications with an existing Qt event loop, use `start_loop=False`.
For offscreen rendering, no Qt dependency is needed:

```python
from rendercanvas.offscreen import RenderCanvas
canvas = RenderCanvas(size=(512, 512))
view = visualize(data, canvas=canvas, start_loop=False)
rgba = canvas.draw()
view.close()
```

## Point-layer density rendering

Stars, dark matter, black holes, standalone point views and gas **Dots** use
independent GPU count images. Particles deposit scalar counts at their projected
screen positions, keeping the point-diameter sliders. A second pass applies the
colour map to the logarithm of projected number density. RGB particle colours,
masses and smoothing lengths do not contribute to point deposition.

Units are **particles per logical screen pixel²**, not physical volume density.
This is a projected screen-space density: perspective, camera position and dot
size affect it. Larger dots use circular top-hat footprints, normalized by their
analytic screen area; this is a discrete raster approximation. Dots below one
render pixel deposit into one pixel, keeping them visible and preserving their
particle counts. Empty pixels are transparent. Counts accumulate as atomic
32-bit integers and are read directly by the histogram and log-mapping shaders; the point
renderer does not require the optional `float32-blendable` GPU feature.

Gas Dots and standalone point views show **Number density** and its histogram in
the existing v2 mapping panel. Log scaling is fixed for counts; the colormap,
automatic/manual range and point-size controls remain available. Switching gas
back to SPH restores its selected scalar quantity and limits. Optional layers
use their own count images and automatic log ranges. Hover an enabled point-layer
button to reveal its size slider and a **colormap dropdown immediately to the
right**. Each layer's choice is retained across toggles and Halo/Cell switches;
the menu keeps the slider row open while you choose. The gas dropdown is enabled
in Dots mode, and its palette is remembered separately from the SPH palette.
Stars default to `bone`, dark matter to `inferno`, and black holes to `Greys_r`.
You can change each layer's colormap through its dropdown or programmatically:

```python
view.set_layer("stars", True)
view.set_point_density("stars", cmap="magma", color_limits=(0.1, 100))
view.set_point_density("stars", color_limits=None)  # automatic log range
```

Point buffers and deposition textures are cached. Camera, selection, resolution
or point-size changes redeposit counts; colormap/range edits only rerun the resolve
pass. Per-layer settings persist across Halo/Cell switches. Only the active
mapping panel returns small histogram/statistics buffers to the CPU; optional
layers resolve their ranges on the GPU without per-frame CPU readback. No full
count or colour image is downloaded during rendering.

## GPU SPH projection

SPH requires `float32-blendable` on pygfx's shared device. Embedding applications
enable it before creating a renderer, as shown above. SPH uses compute when the
device has `shader-float32-atomic` enabled and falls back to raster otherwise.
The CLI requests both features automatically. To force raster SPH, pass
`--fallback-render-mode` on the CLI or `fallback_render_mode=True` to
`visualize()`. Point rendering works without either feature.

Mean projection resolves `sum(m*q*W)/sum(m*W)`; `projection="sum"` resolves
`sum(q*W)` in physical field units/kpc². Auto limits use covered projected pixels,
and the native UI includes a projected-value histogram in the colour panel.
As in `ui_v2`, the first valid projected range stays fixed until Auto range is enabled. This is the prototype's
2D interactive approximation, not a ray-integrated scientific projection.
GPU implementation and controller internals are pinned to pygfx 0.17.0.

## GPU image memory

SPH deposition writes **two R32F targets in one render pass**: a weighted
numerator and denominator, both with additive FP32 blending. The denominator
also preserves coverage when signed contributions cancel to zero, including sum
projections. Resolve/histogram passes read the two scalar planes; only the final
colour image is RGBA8. No FP16 fallback or particle-data changes are involved.

| Projection | Accumulation | Colour output | Per render pixel |
| --- | --- | --- | --- |
| SPH | 2 × R32F = 8 bytes | RGBA8 = 4 bytes | **12 bytes**, previously 20 |
| Point number density | uint32 count buffer = 4 bytes | RGBA8 = 4 bytes | **8 bytes**, previously 24 |

These are the custom per-pixel projection allocations at the selected internal
render resolution, excluding pygfx's own compositing targets, per-particle data
and small uniform/LUT/statistics buffers. Point layers no longer allocate an
intermediate floating-point image or perform a count-to-texture conversion pass.
SPH kernel evaluation, mass weighting, normalizations and log/linear mapping
retain FP32 precision and the same numerical behavior.

## Standalone CLI

```sh
stuccoer --snapshot-file snapshot.hdf5
stuccoer --halo-index 100000
stuccoer --halo-index 100000 --all-cells
stuccoer --halo-index 100000 --snapshot 77 --simulation L1_m9 --model Jet
python -m stuccoer --halo-index 100000 --color-by masses --projection sum
stuccoer --snapshot-file snapshot.hdf5 --particle-type stars
```

`--halo-index` is a zero-based SOAP row. The default is L1_m9, snapshot 77.
The standalone CLI owns network handles, SOAP bound membership, recentring,
R200 preparation and optional GPU setup. Local loading is a basic
`swiftsimio.load` followed by `visualize`; FLAMINGO bound loading uses
SWIFTGalaxy to match the prototype's membership and periodic coordinate frame.
Both bound and `--all-cells` loading use SWIFTGalaxy, with a shared lazy backing
cache in the native snapshot frame, matching the prototype's loading path.
`--all-cells` uses `SOAP(extra_mask=None)`; the default is `"bound_only"`.
SWIFTGalaxy applies recentring and periodic transforms consistently in both modes.
When present, gas smoothing lengths are read lazily from `PartType0/SmoothingLengths`
and converted to physical kpc for the SPH kernels. The CLI supplies both views to
`visualize`, enabling the top-centre **Halo / Cell**
switch. `--all-cells` selects Cell initially; both directions remain available.
The camera, colour settings, cube selections and enabled point layers are preserved.
For embedding, pass `particle_selections={"halo": bound_galaxy, "cell": cell_galaxy}`
alongside either galaxy as the first argument; both must share a coordinate frame.
The library switches only among supplied objects and never reopens a snapshot.
The CLI uses 0.1-pixel points by default.
No remote data is accessed when viewing a local snapshot.

## Module boundaries and validation

`properties.py` discovers fields and reads physical values for both input types;
`data.py` prepares arrays/colours; `viewer.py` owns scene and interactive state;
`gpu.py` owns the shared histogram/colour passes and SPH deposition;
`point_density.py` implements integer point-count deposition. `controls.py`
implements camera controls; `cube.py` and `scatter.py` implement selection tools.
Gas mode changes and point-layer construction live directly in `viewer.py`.
`ui.py` contains the native window, its actions and integrated histogram;
`ui_actions.py` contains the background-read worker shared with the scatter plot.
Qt modules are imported only for a native window. `stuccoer/cli/` contains the
standalone application, including remote data loading and GPU configuration.

```sh
python -m pip install '.[dev,test]'
ruff check .
ruff format --check .
ty check
python -m pytest -q
```
