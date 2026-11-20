"""Viewer state and scene assembly for caller-owned SWIFT data."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from time import perf_counter
from typing import TYPE_CHECKING, Literal, TypedDict, cast

import numpy as np
import pygfx as gfx
import wgpu
from pygfx.renderers.wgpu import get_shared
from rendercanvas.base import BaseRenderCanvas

from .controls import GalaxyFlyController
from .data import (
    ScalarStats,
    projected_gas_range,
    physical_positions,
    load_quantity,
    render_arrays,
    scalar_stats,
)
from .gpu import GPUSplats, require_sph_blending
from .mapping import (
    DEFAULT_POINT_COLORMAPS,
    DENSITY_UNITS,
    NUMBER_DENSITY,
    ColorBounds,
    ColorLimits,
    ColorMapping,
)
from .point_density import PointDensity
from .properties import ParticleProperty, particle_properties, prefer_linear
from .sph_quality import DEFAULT_SPH_RAMP, SphRampSettings

if TYPE_CHECKING:
    from swiftgalaxy import SWIFTGalaxy
    from swiftsimio import SWIFTDataset

    from .cube import CubeTool
    from .scatter import CubeScatter
    from .ui import MappingHistogram, OverlayWindow

Quantity = tuple[np.ndarray | None, str]
SphMapping = tuple[str, bool, ColorBounds, int]
SPH_SIZE_SCALE = 3.794734
POINT_LAYERS = ("gas", "dark_matter", "stars", "black_holes")


class GridBlendMode(StrEnum):
    """Compositing options for the spatial reference grid."""

    ADDITIVE = "additive"
    NORMAL = "normal"
    OFF = "off"


class Selection(TypedDict):
    """Viewer-owned arrays and field caches for one particle scope."""

    galaxy: SWIFTDataset | SWIFTGalaxy
    positions: np.ndarray
    sizes: np.ndarray | None
    fields: tuple[str, ...]
    properties: dict[str, ParticleProperty] | None
    quantities: dict[str, Quantity]
    scalar_stats: dict[str, ScalarStats]
    layer_positions: dict[str, np.ndarray]
    lower: np.ndarray
    upper: np.ndarray
    extent: float
    max_size: float


PreparedSelection = tuple[bool, Selection, SphMapping | None, tuple[str, ...]]


def read_selection(
    galaxy: SWIFTDataset | SWIFTGalaxy,
    particle_type: str,
    size_scale: float,
    *,
    max_smoothing_length: float | None = None,
) -> Selection:
    """
    Read the geometry and discover scalar fields for a particle scope.

    Parameters
    ----------
    galaxy : SWIFTDataset or SWIFTGalaxy
        Source in the displayed coordinate frame.
    particle_type : str
        Primary particle group name.
    size_scale : float
        SPH kernel diameter per smoothing length.
    max_smoothing_length : float or None
        Maximum physical gas smoothing length in kpc, or None for no cap.

    Returns
    -------
    Selection
        Viewer-owned geometry and empty lazy field caches.
    """
    positions, sizes = render_arrays(
        galaxy, particle_type, size_scale, max_smoothing_length=max_smoothing_length
    )
    properties = (
        particle_properties(getattr(galaxy, particle_type))
        if sizes is not None
        else None
    )
    # Reducing the three strided columns individually avoids NumPy's
    # row-by-row reduction along a short, interleaved axis.
    lower = np.array([column.min() for column in positions.T])
    upper = np.array([column.max() for column in positions.T])
    return Selection(
        galaxy=galaxy,
        positions=positions,
        sizes=sizes,
        fields=tuple(properties) if properties is not None else (NUMBER_DENSITY,),
        properties=properties,
        quantities={},
        scalar_stats={},
        layer_positions={},
        lower=lower,
        upper=upper,
        extent=float(np.max(upper - lower)),
        max_size=float(sizes.max()) if sizes is not None else 0.0,
    )


def particle_geometry(
    positions: np.ndarray, sizes: np.ndarray | None = None
) -> gfx.Geometry:
    """
    Build geometry for the selected positions and optional SPH sizes.

    Parameters
    ----------
    positions : np.ndarray
        Viewer-owned physical xyz positions.
    sizes : np.ndarray or None
        Optional physical SPH diameters.

    Returns
    -------
    gfx.Geometry
        Geometry backed by a buffer that can be shared with point deposition.
    """
    buffer = gfx.Buffer(positions, usage=wgpu.BufferUsage.STORAGE)
    if sizes is None:
        return gfx.Geometry(positions=buffer)
    return gfx.Geometry(positions=buffer, sizes=sizes)


def load_selection_scalar(
    selection: Selection, particle_type: str, name: str
) -> ScalarStats:
    """
    Load a scalar and cache metadata shared by SPH validation and upload.

    Parameters
    ----------
    selection : Selection
        Source scope holding the physical arrays.
    particle_type : str
        Particle group to read.
    name : str
        Name of the scalar to load.

    Returns
    -------
    ScalarStats
        Finite extrema and nonfinite count.
    """
    quantities, stats = selection["quantities"], selection["scalar_stats"]
    if name not in stats:
        if name not in quantities:
            properties = selection["properties"]
            if properties is None or name not in properties:
                raise ValueError(f"Unknown particle quantity: {name}")
            quantities[name] = load_quantity(
                selection["galaxy"],
                particle_type,
                properties[name],
                len(selection["positions"]),
            )
        values, _ = quantities[name]
        if values is None:
            raise ValueError(f"{name} is not a scalar particle quantity")
        stats[name] = scalar_stats(values)
    return stats[name]


def sph_fields(
    selection: Selection, projection: str, color_by: str | None
) -> tuple[str, ...]:
    """
    Identify the selected scalar and any additional mass dependency.

    Parameters
    ----------
    selection : Selection
        Particle selection supplying the available fields.
    projection : str
        Mean or sum projection.
    color_by : str or None
        Requested scalar, or None to choose a default.

    Returns
    -------
    tuple of str
        Selected scalar first, followed by any additional dependencies.
    """
    if color_by is None:
        defaults = (
            ("masses",)
            if projection == "sum"
            else ("temperatures", "densities", "masses")
        )
        color_by = next(
            (name for name in defaults if name in selection["fields"]), None
        )
        if color_by is None:
            raise ValueError(
                "No scalar particle quantities are available for colouring"
            )
    if projection == "mean" and color_by != "masses":
        return color_by, "masses"
    return (color_by,)


def prepare_sph_mapping(
    selection: Selection,
    projection: str,
    settings: ColorMapping,
) -> SphMapping:
    """
    Validate the chosen SPH field and cache the arrays needed for deposition.

    Parameters
    ----------
    selection : Selection
        Target gas scope and its viewer-owned field cache.
    projection : str
        Requested mean or sum projection.
    settings : ColorMapping
        Scalar field, scale, explicit bounds and colormap.

    Returns
    -------
    SphMapping
        Selected field and scale, initial bounds and number of hidden values.
    """
    name = sph_fields(selection, projection, settings.color_by)[0]
    stats = load_selection_scalar(selection, "gas", name)
    logarithmic, cmap = settings.logarithmic, settings.cmap
    assert cmap is not None
    if logarithmic is None:
        logarithmic = not (prefer_linear(name) or stats.minimum < 0)
    bounds, hidden = projected_gas_range(
        stats,
        cmap,
        logarithmic,
        settings.color_limits.get(name),
    )
    if projection == "mean":
        masses = load_selection_scalar(selection, "gas", "masses")
        if masses.hidden or masses.minimum <= 0:
            raise ValueError("SPH projection requires finite, positive gas masses")
    return name, logarithmic, bounds, hidden


def optional_positions(galaxy: SWIFTDataset | SWIFTGalaxy, name: str) -> np.ndarray:
    """
    Read optional layer positions, returning an empty array if absent.

    Parameters
    ----------
    galaxy : SWIFTDataset | SWIFTGalaxy
        Caller-owned particle dataset or galaxy in the displayed coordinate frame.
    name : str
        Particle field, layer or attribute name.

    Returns
    -------
    np.ndarray
        Read optional layer positions, returning an empty array if absent.
    """
    particles = getattr(galaxy, name, None)
    return (
        np.empty((0, 3), dtype=np.float32)
        if particles is None
        else physical_positions(particles)
    )


def movement_scale(selection: Selection) -> float:
    """
    Physical length used to keep traversal time comparable across scopes.

    Parameters
    ----------
    selection : Selection
        Scope with a cached physical extent and maximum kernel diameter.

    Returns
    -------
    float
        Physical length used to keep traversal time comparable across scopes.
    """
    return max(selection["extent"], selection["max_size"], 0.001)


def validate_sph_near_radius(radius: float | None) -> None:
    """
    Check the optional physical radius for the near SPH kernel path.

    Parameters
    ----------
    radius : float or None
        Fixed radius in physical kpc, or None for default SPH rendering.

    Raises
    ------
    ValueError
        If the radius is negative or nonfinite.
    """
    if radius is not None and (not np.isfinite(radius) or radius < 0):
        raise ValueError("sph_near_radius must be nonnegative and finite, or None")


@dataclass
class ParticleView:
    """
    Live renderer and state; methods also work with an offscreen canvas.

    Attributes
    ----------
    galaxy : SWIFTDataset or SWIFTGalaxy
        Caller-owned source for the active selection and lazy field reads.
    canvas : object
        Rendering canvas supplied by the caller or created by the Qt window.
    renderer : pygfx.WgpuRenderer
        Renderer sharing the caller-configured process-wide GPU device.
    camera : pygfx.PerspectiveCamera
        Camera in the same physical kpc frame as the particle geometry.
    points : pygfx.Points
        Primary particle geometry and material.
    particle_type : str
        Primary particle group name.
    quantity_fields : tuple of str
        Scalar and component fields available for colouring.
    quantities : dict
        Cached field labels mapped to physical arrays and display unit labels.
    color_limits : dict
        Explicit colour bounds keyed by field label; absent keys use automatic bounds.
    value_range : tuple of float
        Current lower and upper bounds for the displayed mapping.
    layers : dict
        Optional point geometry keyed by particle group name.
    point_densities : dict
        Independent projected count renderers keyed by particle group name.
    grid : pygfx.Grid
        Spatial reference grid.
    grid_blend_mode : GridBlendMode
        Compositing mode for the reference grid.
    selection_sources : dict
        Caller-supplied sources keyed by False for halo and True for cell scope.
    selections : dict
        Cached render arrays and fields for each loaded scope.
    max_smoothing_length : float or None
        Maximum physical gas smoothing length in kpc for every scope.
    sph_near_radius : float or None
        Fixed SPH near radius in physical kpc, or None for automatic tuning in
        the native window and projected-size selection on supplied canvases.
    sph_ramp : SphRampSettings
        Frame target and rates for adaptive SPH during camera motion.
    fallback_render_mode : bool
        Whether to force raster SPH even when the device supports compute SPH.
    movement_speed : float or None
        Fixed physical kpc/s, or None to scale speed with the selection size.
    window : OverlayWindow or None
        Native window, or None when rendering on a supplied canvas.
    cube_tool : CubeTool
        Editor for physical cube selections used by the scatter overlay.

    Notes
    -----
    Create views through visualize so scene objects and caches are initialized
    consistently. Use the setter methods to keep geometry, mappings and controls
    synchronized rather than assigning state attributes directly.
    """

    canvas: BaseRenderCanvas
    renderer: gfx.WgpuRenderer
    scene: gfx.Scene
    projection_scene: gfx.Scene
    camera: gfx.PerspectiveCamera
    controller: gfx.FlyController
    points: gfx.Points
    particle_type: str
    sph_mapping: ColorMapping
    point_mapping: ColorMapping
    point_size: float
    alpha: float
    grid: gfx.Grid = field(kw_only=True)
    window: OverlayWindow | None = None
    grid_blend_mode: GridBlendMode = field(default=GridBlendMode.OFF, init=False)
    layers: dict[str, gfx.Points | None] = field(default_factory=dict)
    point_densities: dict[str, PointDensity] = field(default_factory=dict)
    layer_counts: dict[str, int] = field(default_factory=dict)
    point_sizes: dict[str, float] = field(default_factory=lambda: {"black_holes": 5.0})
    r200_circle: gfx.Line | None = None
    r200_radius: float | None = None
    size_scale: float = SPH_SIZE_SCALE
    max_smoothing_length: float | None = field(default=None, kw_only=True)
    sph_near_radius: float | None = field(default=None, kw_only=True)
    sph_ramp: SphRampSettings = field(default=DEFAULT_SPH_RAMP, kw_only=True)
    fallback_render_mode: bool = field(default=False, kw_only=True)
    selection_sources: dict[bool, SWIFTDataset | SWIFTGalaxy] = field(
        default_factory=dict
    )
    selections: dict[bool, Selection] = field(default_factory=dict)
    all_cells: bool = False
    movement_speed: float | None = None
    _initial_movement_scale: float = 1.0
    _initial_movement_speed: float = 1.0
    projection: str = "mean"
    splats: GPUSplats | None = None
    histogram_widget: MappingHistogram | None = None
    cube_tool: CubeTool = field(init=False)
    scatter_widget: CubeScatter | None = None
    gas_visible: bool = True
    dot_mode: bool = False
    gas_dots: gfx.Points | None = None

    @property
    def selection(self) -> Selection:
        """Return the active particle scope and its physical field cache."""
        return self.selections[self.all_cells]

    @property
    def galaxy(self) -> SWIFTDataset | SWIFTGalaxy:
        """Return the caller-owned source for the active scope."""
        return self.selection["galaxy"]

    @property
    def quantities(self) -> dict[str, Quantity]:
        """Return the cached physical scalars and their original unit labels."""
        return self.selection["quantities"]

    @property
    def quantity_fields(self) -> tuple[str, ...]:
        """Return the scalar fields available in the active scope."""
        return self.selection["fields"]

    @property
    def mapping(self) -> ColorMapping:
        """Return the settings for the active rendering mode."""
        return self.point_mapping if self.density_mode else self.sph_mapping

    @property
    def color_by(self) -> str:
        """Return the field displayed in the active mapping."""
        name = self.mapping.color_by
        assert name is not None
        return name

    @property
    def cmap(self) -> str:
        """Return the palette displayed in the active mapping."""
        cmap = self.mapping.cmap
        assert cmap is not None
        return cmap

    @property
    def logarithmic(self) -> bool:
        """Return whether the active mapping uses a logarithmic scale."""
        return bool(self.mapping.logarithmic)

    @property
    def color_limits(self) -> dict[str, ColorBounds]:
        """Return the fixed limits of the active mapping."""
        return self.mapping.color_limits

    @property
    def value_range(self) -> ColorBounds:
        """Return the displayed limits of the active mapping."""
        return self.mapping.value_range

    @property
    def hidden_values(self) -> int:
        """Return the active field's nonfinite particle count."""
        return self.mapping.hidden_values

    def set_gas_visible(self, visible: bool) -> None:
        """
        Hide/show gas without changing its rendering mode or other layers.

        Parameters
        ----------
        visible : bool
            Whether to show the requested scene elements.
        """
        if self.particle_type != "gas":
            raise ValueError("Gas visibility only applies to gas views")
        self.gas_visible = bool(visible)
        self.update_gas_visibility()
        if self.window is not None:
            self.window.refresh()
        self.canvas.request_draw()

    def ensure_gas_dots(self) -> None:
        """Create or update gas point geometry and its count renderer."""
        positions = cast(gfx.Geometry, self.points.geometry).positions
        if self.gas_dots is None:
            # Keep a small geometry/material handle for the existing layer API;
            # GPU counts, rather than this Points object, are drawn.
            self.gas_dots = gfx.Points(
                gfx.Geometry(positions=positions),
                gfx.PointsMaterial(
                    size=self.point_sizes.get("gas", self.point_size),
                    size_space="screen",
                    alpha_mode="blend",
                ),
            )
        elif cast(gfx.Geometry, self.gas_dots.geometry).positions is not positions:
            self.gas_dots.geometry = gfx.Geometry(positions=positions)
        self.gas_dots.visible = self.gas_visible and self.density_mode
        if self.point_mapping.cmap is None:
            self.point_mapping.cmap = self.sph_mapping.cmap
        density = self.ensure_point_density("gas", self.gas_dots)
        density.view.alpha = 0.9 if self.supports_sph else self.alpha

    def set_dot_mode(self, enabled: bool) -> None:
        """
        Choose whether to show gas as points when SPH geometry is available.

        Parameters
        ----------
        enabled : bool
            True for projected number density or False to use SPH when available.
        """
        if self.particle_type != "gas":
            raise ValueError("Gas dot mode only applies to gas views")
        enabled = bool(enabled)
        if enabled == self.dot_mode:
            return
        if self.supports_sph and not enabled:
            require_sph_blending(self.renderer.device)
            self.apply_sph_mapping(
                prepare_sph_mapping(self.selection, self.projection, self.sph_mapping)
            )
        self.dot_mode = enabled
        self.update_gas_visibility()
        if self.density_mode:
            self.ensure_gas_dots()
        else:
            self.update_sph()
        if self.window is not None:
            self.window.refresh()
        self.canvas.request_draw()

    def update_gas_visibility(self) -> None:
        """Show the gas geometry for the active mode when gas is visible."""
        self.points.visible = self.gas_visible and not self.density_mode
        if self.gas_dots is not None:
            self.gas_dots.visible = self.gas_visible and self.density_mode

    def apply_sph_mapping(self, mapping: SphMapping) -> None:
        """
        Apply a prepared SPH mapping to its owning settings.

        Parameters
        ----------
        mapping : SphMapping
            Field, logarithmic scale, bounds and hidden count for the selected gas.
        """
        state = self.sph_mapping
        state.color_by, state.logarithmic, state.value_range, state.hidden_values = (
            mapping
        )

    def update_sph(self) -> None:
        """Upload the active SPH selection and its colormap."""
        if self.splats is None:
            self.splats = GPUSplats(self)
            self.projection_scene.add(self.splats.image)
        else:
            self.splats.upload_particles()
        self.splats.update_lut()

    @property
    def supports_sph(self) -> bool:
        """
        Report whether the current scope has gas smoothing lengths.

        Returns
        -------
        bool
            True when the selected gas has validated SPH diameters.
        """
        return self.selection["sizes"] is not None

    @property
    def density_mode(self) -> bool:
        """
        Return whether projected point counts supply the active colour map.

        Returns
        -------
        bool
            Whether projected point counts supply the active colour map.
        """
        return self.dot_mode or not self.supports_sph

    @property
    def gas_color_by(self) -> str | None:
        """
        Return the selected SPH scalar field.

        Returns
        -------
        str or None
            Active field, or the saved field while gas points are displayed.
        """
        return self.sph_mapping.color_by

    @property
    def active_projection(self) -> PointDensity | GPUSplats | None:
        """
        Return the renderer for the active scalar or density projection.

        Returns
        -------
        PointDensity | GPUSplats | None
            Active count or SPH renderer, if initialized.
        """
        if self.density_mode:
            return self.point_densities.get(self.particle_type)
        return self.splats

    def set_grid_blend_mode(self, mode: str) -> None:
        """
        Set how the spatial reference grid combines with the view.

        Parameters
        ----------
        mode : {"additive", "normal", "off"}
            Additive brightens existing colours, normal uses alpha blending,
            and off hides the grid.
        """
        blend_mode = GridBlendMode(mode)
        if blend_mode is self.grid_blend_mode:
            return
        self.grid_blend_mode = blend_mode
        self.grid.visible = blend_mode is not GridBlendMode.OFF
        if self.grid.visible:
            material = cast(gfx.GridMaterial, self.grid.material)
            alpha_mode = "add" if blend_mode is GridBlendMode.ADDITIVE else "blend"
            material.alpha_mode = alpha_mode  # ty: ignore[invalid-assignment]
        if self.window is not None:
            selector = self.window.grid_blend_mode
            selector.setCurrentIndex(selector.findData(blend_mode.value))
        self.canvas.request_draw()

    def ensure_point_density(self, name: str, points: gfx.Points) -> PointDensity:
        """
        Create or update the count renderer for a point layer.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.
        points : gfx.Points
            Point geometry or coordinates used by the renderer.

        Returns
        -------
        PointDensity
            Count renderer bound to the current point geometry.
        """
        if name not in self.point_densities:
            density = self.point_densities[name] = PointDensity(self, name, points)
            density.image.render_order = 1 + POINT_LAYERS.index(name)
            self.projection_scene.add(density.image)
        return self.point_densities[name]

    def set_point_density(
        self,
        name: str,
        *,
        cmap: str | None = None,
        color_limits: ColorBounds | None | ColorLimits = ColorLimits.UNCHANGED,
    ) -> None:
        """
        Configure one enabled layer's log number-density map independently.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.
        cmap : str | None
            Matplotlib colormap name; None retains the current map.
        color_limits : tuple[float, float] or None, optional
            Lower and upper bounds; None selects automatic limits. Omit to retain the existing limits.
        """
        if name not in self.point_densities:
            raise ValueError(
                "Enable the point layer before configuring its density map"
            )
        self.point_densities[name].view.mapping.set_density(cmap, color_limits)
        if self.window is not None:
            self.window.refresh()
        self.canvas.request_draw()

    def close(self) -> None:
        """Close this view without closing caller-owned dataset handles."""
        if self.window is not None:
            self.window.close()
        else:
            self.canvas.close()

    @property
    def can_show_all_cells(self) -> bool:
        """
        Return whether both halo and cell selections are available.

        Returns
        -------
        bool
            Whether both halo and cell selections are available.
        """
        sources = self.selection_sources
        return (
            False in sources and True in sources and sources[False] is not sources[True]
        )

    def load_quantity(self, name: str) -> tuple[np.ndarray | None, str]:
        """
        Load/cache one scalar field; the UI serializes reads in one worker.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.

        Returns
        -------
        tuple[np.ndarray | None, str]
            Scalar values and display units; count density has no particle values.
        """
        if name == NUMBER_DENSITY:
            return None, DENSITY_UNITS
        load_selection_scalar(self.selection, self.particle_type, name)
        values, units = self.quantities[name]
        if not self.density_mode and self.projection == "sum":
            units = f"({units}) / kpc**2"
        return values, units

    def set_colors(
        self,
        *,
        color_by: str | None = None,
        cmap: str | None = None,
        logarithmic: bool | None = None,
        color_limits: ColorBounds | None | ColorLimits = ColorLimits.UNCHANGED,
    ) -> None:
        """
        Update the active scalar or count-image colour map, preserving the camera.

        Parameters
        ----------
        color_by : str | None
            Scalar field to colour by; None retains the current field.
        cmap : str | None
            Matplotlib colormap name; None retains the current map.
        logarithmic : bool | None
            Whether to use logarithmic colour normalization.
        color_limits : tuple[float, float] or None, optional
            Lower and upper bounds; None selects automatic limits. Omit to retain the existing limits.
        """
        if self.density_mode:
            sph_field = self.supports_sph and color_by not in (None, NUMBER_DENSITY)
            if sph_field and color_by not in self.quantity_fields:
                raise ValueError(f"Unknown scalar quantity: {color_by}")
            self.point_mapping.set_density(cmap, color_limits)
            if sph_field:
                self.sph_mapping.color_by = color_by
            self.canvas.request_draw()
            return
        name = self.color_by if color_by is None else color_by
        cmap = self.cmap if cmap is None else cmap
        automatic_scale = logarithmic is None
        if logarithmic is None:
            logarithmic = self.logarithmic
        limits = (
            self.color_limits.get(name)
            if isinstance(color_limits, ColorLimits)
            else color_limits
        )
        stats = load_selection_scalar(self.selection, self.particle_type, name)
        if (
            automatic_scale
            and name != self.color_by
            and (prefer_linear(name) or stats.minimum < 0)
        ):
            logarithmic = False
        value_range, hidden = projected_gas_range(stats, cmap, logarithmic, limits)
        quantity_changed = name != self.color_by
        if (
            self.window is not None
            and limits is None
            and not quantity_changed
            and logarithmic == self.logarithmic
        ):
            # Keep the displayed limits until a stationary draw can run Auto.
            value_range = self.value_range
        self.sph_mapping.cmap = cmap
        self.apply_sph_mapping((name, logarithmic, value_range, hidden))
        if limits is None:
            self.color_limits.pop(name, None)
        else:
            self.color_limits[name] = value_range
        if not isinstance(color_limits, ColorLimits):
            # An explicit manual or automatic range overrides the initial default.
            self.sph_mapping.initial_ranges.add(name)
        if self.splats is not None:
            if quantity_changed:
                self.splats.upload_particles()
            self.splats.update_lut()
        self.canvas.request_draw()

    def load_layer(self, name: str) -> np.ndarray:
        """
        Read only the positions needed for an optional point layer.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.

        Returns
        -------
        np.ndarray
            Cached float32 positions in physical kpc, with shape (N, 3).
        """
        if name not in ("stars", "dark_matter", "black_holes"):
            raise ValueError("Optional layers are stars, dark_matter and black_holes")
        cache = self.selection["layer_positions"]
        if name not in cache:
            cache[name] = optional_positions(self.galaxy, name)
        return cache[name]

    def prepare_selection(self, all_cells: bool) -> PreparedSelection:
        """
        Read a scope in the background; do not change the displayed scene.

        Parameters
        ----------
        all_cells : bool
            True for the cell selection; False for bound halo particles.

        Returns
        -------
        tuple
            Scope flag, cached arrays, optional SPH mapping and enabled layers.
        """
        if not self.can_show_all_cells:
            raise ValueError(
                "Halo/Cell switching requires caller-supplied particle_selections"
            )
        all_cells = bool(all_cells)
        if all_cells not in self.selections:
            self.selections[all_cells] = read_selection(
                self.selection_sources[all_cells],
                self.particle_type,
                self.size_scale,
                max_smoothing_length=self.max_smoothing_length,
            )
        selection = self.selections[all_cells]
        mapping = None
        if selection["sizes"] is not None and not self.dot_mode:
            mapping = prepare_sph_mapping(selection, self.projection, self.sph_mapping)
        enabled = tuple(
            sorted(
                name
                for name, layer in self.layers.items()
                if layer is not None and layer.visible
            )
        )
        for name in enabled:
            if name not in selection["layer_positions"]:
                selection["layer_positions"][name] = optional_positions(
                    selection["galaxy"], name
                )
        return all_cells, selection, mapping, enabled

    def set_all_cells(
        self, enabled: bool, *, prepared: PreparedSelection | None = None
    ) -> None:
        """
        Switch gas and enabled point layers, preserving camera and appearance controls.

        Parameters
        ----------
        enabled : bool
            Whether to enable the requested mode or layer.
        prepared : tuple | None
            Result of prepare_selection, or None to prepare synchronously.
        """
        if prepared is None:
            prepared = self.prepare_selection(enabled)
        all_cells, selection, mapping, enabled_layers = prepared
        if mapping is not None:
            require_sph_blending(self.renderer.device)
        old_selection = self.selection
        for name in tuple(self.layers):
            if name not in enabled_layers:
                layer = self.layers.pop(name)
                if layer is not None:
                    layer.visible = False
                self.layer_counts.pop(name, None)
        self.all_cells = all_cells
        if selection is not old_selection:
            self.points.geometry = particle_geometry(
                selection["positions"], selection["sizes"]
            )
        if self.movement_speed is None:
            old_scale = movement_scale(old_selection)
            new_scale = movement_scale(selection)
            self.controller.speed *= new_scale / old_scale
        if mapping is None:
            if self.particle_type == "gas":
                self.ensure_gas_dots()
        else:
            self.apply_sph_mapping(mapping)
            self.update_sph()
        if self.particle_type == "gas":
            self.update_gas_visibility()
        for name in enabled_layers:
            self.bind_layer(name, selection["layer_positions"][name])
        if self.scatter_widget is not None:
            self.scatter_widget.request_update()
        if self.window is not None:
            self.window.refresh()
        self.canvas.request_draw()

    def set_layer(
        self, name: str, enabled: bool, *, positions: np.ndarray | None = None
    ) -> None:
        """
        Toggle a cached layer, reading it once on its first activation.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.
        enabled : bool
            Whether to enable the requested mode or layer.
        positions : np.ndarray
            Particle positions with shape (N, 3), in physical kpc.
        """
        if name not in ("stars", "dark_matter", "black_holes"):
            raise ValueError("Optional layers are stars, dark_matter and black_holes")
        if name == self.particle_type:
            raise ValueError("The primary particle group is already displayed")
        if name not in self.layers and enabled:
            if positions is None:
                positions = self.load_layer(name)
            self.bind_layer(name, positions)
        layer = self.layers.get(name)
        if layer is not None:
            layer.visible = bool(enabled)
        self.canvas.request_draw()

    def bind_layer(self, name: str, positions: np.ndarray) -> None:
        """
        Bind an optional layer to the requested scope's positions.

        Parameters
        ----------
        name : str
            Optional particle group.
        positions : np.ndarray
            Physical positions for the new scope, possibly empty.
        """
        self.layer_counts[name] = len(positions)
        density = self.point_densities.get(name)
        if not len(positions):
            self.layers[name] = None
            if density is not None:
                density.view.points.visible = False
            return
        if density is None:
            points = gfx.Points(
                particle_geometry(positions),
                gfx.PointsMaterial(
                    size=self.point_sizes.get(name, self.point_size),
                    size_space="screen",
                    alpha_mode="blend",
                ),
            )
            self.ensure_point_density(name, points)
        else:
            points = density.view.points
            if cast(gfx.Geometry, points.geometry).positions.data is not positions:
                points.geometry = particle_geometry(positions)
            cast(gfx.PointsMaterial, points.material).size = self.point_sizes.get(
                name, self.point_size
            )
        points.visible = True
        self.layers[name] = points

    def set_point_size(self, name: str, size: float) -> None:
        """
        Set a layer's point diameter in screen pixels, retaining it across toggles.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.
        size : float
            Size used by this control or renderer.
        """
        if name not in ("gas", "stars", "dark_matter", "black_holes"):
            raise ValueError(
                "Point-size controls apply to gas, stars, dark_matter and black_holes"
            )
        if not np.isfinite(size) or size <= 0:
            raise ValueError("Point size must be positive and finite")
        self.point_sizes[name] = float(size)
        if name == self.particle_type and name != "gas":
            cast(gfx.PointsMaterial, self.points.material).size = float(size)
        layer = self.gas_dots if name == "gas" else self.layers.get(name)
        if layer is not None:
            cast(gfx.PointsMaterial, layer.material).size = float(size)
        self.canvas.request_draw()

    def set_movement_speed(self, speed: float | None) -> None:
        """
        Set kpc/s, or None to restore automatic speed for the current scope.

        Parameters
        ----------
        speed : float | None
            Fixed movement speed in physical kpc/s, or None for automatic scaling.
        """
        if speed is not None and (not np.isfinite(speed) or speed <= 0):
            raise ValueError("movement_speed must be positive and finite, or None")
        self.movement_speed = None if speed is None else float(speed)
        if speed is None:
            selection = self.selections[self.all_cells]
            scale = movement_scale(selection)
            self.controller.speed = (
                self._initial_movement_speed * scale / self._initial_movement_scale
            )
        else:
            self.controller.speed = float(speed)

    def accept_input(self) -> None:
        """Restart idle SPH timing for a viewer input event."""
        if self.splats is not None:
            self.splats.accept_input()

    def set_sph_near_radius(self, radius: float | None) -> None:
        """
        Set the radius of the near SPH region and redraw the projection.

        Parameters
        ----------
        radius : float or None
            Fixed radius around the camera in physical kpc. Zero uses far
            sampling throughout. None restores automatic tuning in the native
            window or projected-size selection on a supplied canvas.
        """
        validate_sph_near_radius(radius)
        if radius == self.sph_near_radius:
            return
        self.sph_near_radius = radius
        if self.splats is not None:
            self.splats.dirty = True
        self.canvas.request_draw()

    def set_render_scale(self, scale: float) -> None:
        """
        Set internal width/height relative to the canvas's physical resolution.

        Parameters
        ----------
        scale : float
            Render resolution relative to the canvas, between 0.1 and 1.
        """
        if not np.isfinite(scale) or not 0.1 <= scale <= 1:
            raise ValueError("render_scale must be between 0.1 and 1")
        self.renderer.pixel_scale = float(scale)
        self.canvas.request_draw()


def visualize(
    galaxy: SWIFTDataset | SWIFTGalaxy,
    *,
    particle_type: str = "gas",
    color_by: str | None = None,
    cmap: str | None = None,
    logarithmic: bool | None = None,
    color_limits: tuple[float, float] | None = None,
    alpha: float | None = None,
    size_scale: float | None = None,
    max_smoothing_length: float | None = None,
    sph_near_radius: float | None = None,
    sph_ramp: SphRampSettings = DEFAULT_SPH_RAMP,
    fallback_render_mode: bool = False,
    projection: str = "mean",
    point_size: float = 0.1,
    render_scale: float = 0.5,
    fov: float = 70.0,
    near_clip: float | None = None,
    movement_speed: float | None = None,
    grid: bool = True,
    grid_blend_mode: str = GridBlendMode.ADDITIVE,
    boundary: tuple | None = None,
    particle_selections: Mapping[str, SWIFTDataset | SWIFTGalaxy] | None = None,
    canvas: BaseRenderCanvas | None = None,
    present_method: Literal["bitmap", "screen"] = "bitmap",
    debug: bool = False,
    start_loop: bool = True,
) -> ParticleView:
    """
    Visualize a SWIFTDataset or SWIFTGalaxy without changing its selection.

    Parameters
    ----------
    galaxy : SWIFTDataset | SWIFTGalaxy
        Caller-owned particle dataset or galaxy in the displayed coordinate frame.
    particle_type : str
        Particle group to display: gas, stars or dark matter.
    color_by : str | None
        Scalar field to colour by, or None to select an available default.
    cmap : str | None
        Matplotlib colormap for the primary particle group, or None for its default.
    logarithmic : bool | None
        Whether to use logarithmic colours; None chooses from the field values.
    color_limits : tuple[float, float] | None
        Lower and upper bounds; None selects automatic limits.
    alpha : float | None
        Opacity, or None for the rendering mode default.
    size_scale : float | None
        Smoothing-length multiplier, or None to use the Wendland C2 default.
    max_smoothing_length : float | None
        Maximum physical gas smoothing length in kpc before kernel scaling.
        None uses the original smoothing lengths.
    sph_near_radius : float | None
        Fixed SPH near radius around the camera in physical kpc. Zero uses far
        sampling throughout. None tunes the radius automatically in the native
        window and selects by projected kernel size on supplied canvases.
    sph_ramp : SphRampSettings, optional
        Moving-camera FPS target, upward step and exponential backoff gain.
        Over three stationary seconds the target decays to at most 10 FPS.
    fallback_render_mode : bool
        Force raster SPH. By default, SPH uses compute when the shared device
        has shader-float32-atomic enabled and raster otherwise.
    projection : str
        Mean scalar projection or sum per physical kpc squared.
    point_size : float
        Point diameter in logical screen pixels.
    render_scale : float
        Projection resolution relative to the canvas, between 0.1 and 1.
    fov : float
        Initial camera field of view in degrees, between 1 and 179.
    near_clip : float | None
        Near clipping distance in physical kpc, or None to use 0.1% of the
        initial camera distance to the scene centre.
    movement_speed : float | None
        Fixed speed in physical kpc/s, or None to scale with selection size.
    grid : bool
        Whether to show the spatial reference grid initially.
    grid_blend_mode : {"additive", "normal", "off"}
        Initial grid blend mode. ``grid=False`` starts with the grid hidden.
    boundary : tuple | None
        Positive radius and three-component centre in physical kpc, or None.
    particle_selections : dict[str, object] | None
        Caller-owned halo and cell sources sharing a coordinate frame.
    canvas : object | None
        Existing render canvas, or None to create a Qt window.
    present_method : {"bitmap", "screen"}
        Native Qt presentation mode. Screen mode falls back to bitmap if the
        canvas cannot use a direct WebGPU surface. Supplied canvases set their own mode.
    debug : bool
        Start the native Qt viewer with the live debug overlay visible.
    start_loop : bool
        Whether to start the event loop after creating the viewer.

    Returns
    -------
    ParticleView
        Live viewer state, with controls for updating the scene.

    Notes
    -----
    Coordinates and smoothing lengths are displayed in physical kpc. Particle
    fields load lazily through the supplied object; input arrays and frames are
    preserved. Optional point layers load on demand. A supplied canvas omits Qt.
    Set start_loop=False to embed in an existing event loop.

    Gas with smoothing lengths uses GPU Wendland C2 SPH. Gas without
    smoothing lengths and other particle types use projected point counts.
    SPH requires the embedding application to enable float32-blendable on its
    shared wgpu device before creating any renderer. Enable shader-float32-atomic
    on compatible devices for compute SPH. The CLI requests these features
    automatically, skipping atomics in fallback render mode.

    Automatic colour limits use the 0.1 and 99.9 percentiles of covered pixels.
    Sum projection uses field units/kpc**2; mean uses physical field units.
    Supply particle_selections={"halo": bound, "cell": unmasked} to enable
    ui_v2's Halo/Cell switch. Both sources must already share a coordinate frame.
    The viewer caches arrays per source and never modifies either selection.
    Automatic movement speed follows the current selection's physical size,
    preserving scroll-wheel adjustments across Halo/Cell switches. Supply
    movement_speed in physical kpc/s to keep a fixed speed across selections.
    """
    if particle_type not in ("gas", "stars", "dark_matter"):
        raise ValueError("particle_type must be gas, stars, or dark_matter")
    if projection not in ("mean", "sum"):
        raise ValueError("projection must be mean or sum")
    if present_method not in ("bitmap", "screen"):
        raise ValueError("present_method must be bitmap or screen")
    initial_grid_mode = GridBlendMode(grid_blend_mode) if grid else GridBlendMode.OFF
    if alpha is None:
        alpha = 1.0
    if size_scale is None:
        size_scale = SPH_SIZE_SCALE
    if not np.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError("alpha must be between 0 (exclusive) and 1")
    if not np.isfinite(size_scale) or size_scale <= 0:
        raise ValueError("size_scale must be positive and finite")
    if max_smoothing_length is not None and (
        not np.isfinite(max_smoothing_length) or max_smoothing_length <= 0
    ):
        raise ValueError("max_smoothing_length must be positive and finite, or None")
    validate_sph_near_radius(sph_near_radius)
    if not np.isfinite(point_size) or point_size <= 0:
        raise ValueError("point_size must be positive and finite")
    if not 1 <= fov <= 179:
        raise ValueError("fov must be between 1 and 179 degrees")
    if near_clip is not None and (not np.isfinite(near_clip) or near_clip <= 0):
        raise ValueError("near_clip must be positive and finite, or None")
    if movement_speed is not None and (
        not np.isfinite(movement_speed) or movement_speed <= 0
    ):
        raise ValueError("movement_speed must be positive and finite, or None")
    if not np.isfinite(render_scale) or not 0.1 <= render_scale <= 1:
        raise ValueError("render_scale must be between 0.1 and 1")

    if not hasattr(galaxy, particle_type):
        raise TypeError(
            f"visualize requires a SWIFT dataset/galaxy with a {particle_type!r} particle group"
        )
    selection_sources = {}
    all_cells = False
    if particle_selections is not None:
        if set(particle_selections) != {"halo", "cell"}:
            raise ValueError("particle_selections must contain halo and cell objects")
        selection_sources = {
            False: particle_selections["halo"],
            True: particle_selections["cell"],
        }
        if (
            galaxy is not selection_sources[False]
            and galaxy is not selection_sources[True]
        ):
            raise ValueError(
                "The first argument must be one of particle_selections' objects"
            )
        all_cells = galaxy is selection_sources[True]
    if boundary is not None:
        r, centre_kpc = boundary
        centre_kpc = np.asarray(centre_kpc, dtype=float)
        if (
            not np.isfinite(r)
            or r <= 0
            or centre_kpc.shape != (3,)
            or not np.isfinite(centre_kpc).all()
        ):
            raise ValueError(
                "boundary must contain a positive radius and finite (3,) centre in kpc"
            )
        boundary = float(r), centre_kpc
    selection = read_selection(
        galaxy, particle_type, size_scale, max_smoothing_length=max_smoothing_length
    )
    positions, sizes = selection["positions"], selection["sizes"]
    extent = selection["extent"]
    point_padding = max(extent * 0.05, 0.001)
    max_padding = selection["max_size"] / 2 if sizes is not None else point_padding
    camera = gfx.PerspectiveCamera(fov)
    centre = (selection["lower"].astype(float) + selection["upper"]) / 2
    radius = 0.0
    # Keep float64 distances and bound temporary memory for large snapshots.
    for start in range(0, len(positions), 65536):
        chunk = slice(start, start + 65536)
        offsets = positions[chunk] - centre
        distance = np.sqrt(np.einsum("ij,ij->i", offsets, offsets))
        distance += (
            sizes[chunk].astype(float) / 2 if sizes is not None else point_padding
        )
        radius = max(radius, float(distance.max()))
    if boundary is not None:
        r200_radius, r200_centre = boundary
        radius = max(radius, float(np.linalg.norm(r200_centre - centre)) + r200_radius)
    # pygfx also accepts an explicit bounding sphere despite the WorldObject annotation.
    sphere = (*centre, radius)
    camera.show_object(sphere, scale=1.2)  # ty: ignore[invalid-argument-type]
    far_clip = camera.far
    if near_clip is None:
        # pygfx uses 1% of the framing distance for the perspective near plane.
        near_clip = camera.near / 10
    if near_clip >= far_clip:
        raise ValueError(f"near_clip must be less than the far clip ({far_clip:g} kpc)")
    camera.depth_range = (near_clip, far_clip)

    if cmap is None:
        cmap = DEFAULT_POINT_COLORMAPS.get(particle_type, "twilight")
    settings = ColorMapping(color_by=color_by, logarithmic=logarithmic, cmap=cmap)
    mapping = None
    if sizes is not None:
        if color_limits is not None:
            name = sph_fields(selection, projection, color_by)[0]
            settings.color_limits[name] = color_limits
        mapping = prepare_sph_mapping(selection, projection, settings)
        require_sph_blending(get_shared().device)
    window = None
    if canvas is None:
        from .ui import create_window_renderer

        window, renderer = create_window_renderer(present_method, render_scale)
        canvas = window.canvas
        if sizes is not None:
            # Keep the native pacing ceiling above the moving SPH budget so
            # scheduler delay alone cannot exhaust its timing headroom.
            canvas.set_update_mode(
                "continuous", max_fps=max(60, 1.25 * sph_ramp.target_fps)
            )
    else:
        renderer = gfx.WgpuRenderer(canvas, pixel_scale=render_scale)
    scene = gfx.Scene()
    projection_scene = gfx.Scene()
    background_scene = gfx.Scene()
    background_scene.add(gfx.Background.from_color("#000"))
    background_camera = gfx.NDCCamera()
    # Keep geometry for selection, the SPH upload and the point-density renderer.
    points = gfx.Points(
        particle_geometry(positions, sizes),
        gfx.PointsMaterial(size=point_size, size_space="screen", alpha_mode="blend"),
    )
    r200_circle = None
    if boundary is not None:
        r200_radius, r200_centre = boundary
        angles = np.linspace(0, 2 * np.pi, 513)
        ring = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
        r200_circle = gfx.Line(
            gfx.Geometry(positions=np.asarray(ring * r200_radius, dtype=np.float32)),
            gfx.LineMaterial(
                color="white",
                thickness=1.5,
                thickness_space="screen",
                dash_pattern=(6, 4),
                depth_test=False,
                depth_write=False,
                alpha_mode="blend",
            ),
            render_order=10,
        )
        r200_circle.local.position = r200_centre
        scene.add(r200_circle)
    step = 10.0 ** np.floor(np.log10(max(extent, max_padding, 0.001)))
    floor = gfx.Grid(
        None,
        gfx.GridMaterial(
            major_step=step,
            minor_step=step / 10,
            thickness_space="world",
            major_thickness=step / 100,
            minor_thickness=step / 1000,
            infinite=True,
            opacity=0.16,
            alpha_test=0,
        ),
        orientation="xz",
        visible=False,
    )
    floor.local.y = float(selection["lower"][1]) - max_padding
    scene.add(floor)
    controller = GalaxyFlyController(camera)
    controller_viewport = gfx.Viewport.from_viewport_or_renderer(renderer)
    renderer.add_event_handler(
        lambda event: controller.handle_event(event, controller_viewport),
        "pointer_down",
        "pointer_move",
        "pointer_up",
        "key_down",
        "key_up",
        "wheel",
    )
    view = ParticleView(
        canvas,
        renderer,
        scene,
        projection_scene,
        camera,
        controller,
        points,
        particle_type,
        settings,
        ColorMapping(NUMBER_DENSITY, True, cmap if mapping is None else None),
        point_size,
        alpha,
        grid=floor,
        window=window,
        r200_circle=r200_circle,
        r200_radius=boundary[0] if boundary is not None else None,
        size_scale=size_scale,
        max_smoothing_length=max_smoothing_length,
        sph_near_radius=sph_near_radius,
        sph_ramp=sph_ramp,
        fallback_render_mode=fallback_render_mode,
        projection=projection,
        selection_sources=selection_sources,
        selections={all_cells: selection},
        all_cells=all_cells,
        _initial_movement_scale=movement_scale(selection),
        _initial_movement_speed=controller.speed,
    )
    view.set_grid_blend_mode(initial_grid_mode)
    if movement_speed is not None:
        view.set_movement_speed(movement_speed)
    from .cube import CubeTool

    view.cube_tool = CubeTool(view, centre, radius)
    if mapping is None:
        view.set_colors(
            color_limits=ColorLimits.UNCHANGED if color_limits is None else color_limits
        )
        if particle_type == "gas":
            view.ensure_gas_dots()
            view.update_gas_visibility()
        else:
            view.ensure_point_density(particle_type, points)
    else:
        view.apply_sph_mapping(mapping)
        if color_limits is not None:
            view.color_limits[view.color_by] = view.value_range
        view.update_sph()

    def draw() -> None:
        """Draw the current scene."""
        # Consecutive native draw starts include the preceding presentation.
        frame_start = perf_counter()
        renderer.render(background_scene, background_camera, flush=False)
        # The background render advances the camera and flushes pending
        # pygfx uploads before the projections read any shared GPU buffers.
        if view.splats is not None:
            view.splats.tune_near_radius(frame_start)
            view.splats.render()
        for density in view.point_densities.values():
            density.render()
        if projection_scene.children:
            renderer.render(
                projection_scene, background_camera, clear=False, flush=False
            )
        renderer.render(scene, camera, clear=False)
        if window is not None and not window.debug_panel.isHidden():
            window.update_debug_overlay(frame_start)

    canvas.request_draw(draw)

    def prepare_frame(event: gfx.Event) -> None:
        # pygfx stores event handlers in a set, so registering separate
        # before_render handlers cannot enforce camera-before-overlay order.
        """
        Update scene visibility before rendering a frame.

        Parameters
        ----------
        event : gfx.Event
            Event supplied by the rendering or window system.
        """
        controller.handle_event(event, controller_viewport)
        if r200_circle is not None:
            r200_circle.local.rotation = camera.world.rotation
        for density in view.point_densities.values():
            density.prepare_particles()

    renderer.add_event_handler(prepare_frame, "before_render")
    if window is not None:

        def accept_canvas_input(event: dict) -> None:
            """
            Restart idle timing for a deliberate canvas interaction.

            Parameters
            ----------
            event : dict
                Input event accepted by the canvas.
            """
            if (
                event["event_type"] != "pointer_move"
                or event.get("buttons")
                or event.get("ntouches")
            ):
                view.accept_input()

        canvas.add_event_handler(
            accept_canvas_input,
            "key_down",
            "key_up",
            "char",
            "pointer_down",
            "pointer_up",
            "pointer_move",
            "double_click",
            "wheel",
            order=-1,
        )
        window.attach(view)
        window.attach_overlays(view)
        if debug:
            window.show_debug_overlay(True)
        window.show()
    if start_loop:
        if window is not None:
            window.application.exec()
        else:
            from rendercanvas.auto import loop

            loop.run()
    return view
