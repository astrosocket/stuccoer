"""Load command-line data sources and configure the viewer application."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from swiftgalaxy import SWIFTGalaxy
    from swiftvis.viewer import ParticleView

import argparse
from contextlib import ExitStack
from copy import copy
from math import isfinite

from swiftvis.sph_quality import DEFAULT_SPH_RAMP, SphRampSettings

DEFAULT_SIMULATION = "L1_m9"
FIDUCIAL_SIMULATIONS = ("L1_m8", "L1_m9", "L1_m10", "L2p8_m9")
# Public run names from simulations/hydro.html in the FLAMINGO data release.
MODEL_VARIATIONS = (
    "fgas+2sigma",
    "fgas-2sigma",
    "fgas-4sigma",
    "fgas-8sigma",
    "Mstar-1sigma",
    "Mstar-1sigma_fgas-4sigma",
    "Jet",
    "Jet_fgas-4sigma",
    "Planck",
    "PlanckNu0p24Var",
    "PlanckNu0p24Fix",
    "PlanckNu0p48Fix",
    "LS8",
    "PlanckDCDM12",
    "PlanckDCDM24",
    "LS8_fgas-8sigma",
    "NoCooling",
    "L1_m9_extraDM",
)


def simulation_base_path(
    simulation: str = DEFAULT_SIMULATION,
    model: str | None = None,
) -> str:
    """
    Resolve box/resolution and hydro model to a public hdfstream directory.

    Parameters
    ----------
    simulation : str
        Public FLAMINGO box and resolution name.
    model : str | None
        Public hydro model name, or None for the fiducial run.

    Returns
    -------
    str
        Public hdfstream directory for the requested run.

    Notes
    -----
    An omitted model selects the fiducial run named after the box/resolution.
    The public release's other hydro models are available only in L1_m9.
    See https://dataweb.cosma.dur.ac.uk:8443/flamingo/simulations/hydro.html.
    """
    if simulation not in FIDUCIAL_SIMULATIONS:
        raise ValueError(
            f"Unknown simulation {simulation!r}; choose from {', '.join(FIDUCIAL_SIMULATIONS)}"
        )
    if model is None or model == simulation:
        run = simulation
    elif model in MODEL_VARIATIONS:
        if simulation != "L1_m9":
            raise ValueError(f"Model {model!r} is only available for simulation L1_m9")
        run = model
    else:
        raise ValueError(f"Unknown model {model!r}; use a public hydro run name")
    return f"/FLAMINGO/{simulation}/{run}"


def parser() -> argparse.ArgumentParser:
    """
    Build the command-line argument parser.

    Returns
    -------
    argparse.ArgumentParser
        Parser containing the supported data and rendering options.
    """
    result = argparse.ArgumentParser(
        prog="swiftvis",
        description="Visualize a local SWIFT snapshot or a bound FLAMINGO halo",
    )
    source = result.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--snapshot-file",
        help="local snapshot; loads the supplied selection with swiftsimio.load",
    )
    source.add_argument(
        "--halo-index", type=int, help="zero-based SOAP row in public FLAMINGO data"
    )
    result.add_argument(
        "--all-cells",
        action="store_true",
        help="show all particles in the halo spatial cells through SWIFTGalaxy",
    )
    result.add_argument("--snapshot", type=int, default=77)
    result.add_argument(
        "--simulation", choices=FIDUCIAL_SIMULATIONS, default=DEFAULT_SIMULATION
    )
    result.add_argument(
        "--model",
        choices=(*FIDUCIAL_SIMULATIONS, *MODEL_VARIATIONS),
        help="public run name; defaults to simulation name",
    )
    result.add_argument(
        "--particle-type", choices=("gas", "stars", "dark_matter"), default="gas"
    )
    result.add_argument("--projection", choices=("mean", "sum"), default="mean")
    result.add_argument(
        "--max-smoothing-length",
        type=float,
        metavar="KPC",
        help="maximum gas smoothing length in physical kpc (uncapped by default)",
    )
    result.add_argument(
        "--sph-near-radius",
        type=float,
        metavar="KPC",
        help="fixed near SPH radius in physical kpc (default: adaptive; 0 uses far sampling)",
    )
    result.add_argument(
        "--sph-target-fps",
        type=float,
        default=DEFAULT_SPH_RAMP.target_fps,
        metavar="FPS",
        help="moving-camera FPS target for automatic SPH tuning (default %(default)g)",
    )
    result.add_argument(
        "--sph-ramp-up",
        type=float,
        default=DEFAULT_SPH_RAMP.ramp_up,
        metavar="FRACTION",
        help="fraction of the distance span added per fast frame (default %(default)g)",
    )
    result.add_argument(
        "--sph-ramp-down",
        type=float,
        default=DEFAULT_SPH_RAMP.ramp_down,
        metavar="GAIN",
        help="exponential gain for over-budget frames (default %(default)g)",
    )
    result.add_argument(
        "--fallback-render-mode",
        action="store_true",
        help="force raster SPH (otherwise use compute when FP32 atomics are available)",
    )
    result.add_argument("--color-by")
    result.add_argument(
        "--cmap", help="Matplotlib colormap (defaults to the particle group's palette)"
    )
    result.add_argument("--linear", action="store_true")
    result.add_argument("--color-limits", nargs=2, type=float, metavar=("MIN", "MAX"))
    result.add_argument(
        "--fov",
        type=float,
        default=70.0,
        metavar="DEGREES",
        help="initial camera field of view from 1 to 179 degrees (default %(default)g)",
    )
    result.add_argument(
        "--near-clip",
        type=float,
        metavar="KPC",
        help="near clipping distance in physical kpc (default: 0.1%% of the initial framing distance)",
    )
    result.add_argument(
        "--movement-speed",
        type=float,
        metavar="KPC_PER_SECOND",
        help="fixed camera movement speed in physical kpc/s (default: scale with selection)",
    )
    result.add_argument("--render-scale", type=float, default=0.5)
    result.add_argument(
        "--debug", action="store_true", help="show live rendering diagnostics"
    )
    result.add_argument(
        "--present-method",
        choices=("bitmap", "screen"),
        default="bitmap",
        help="Qt presentation mode; screen falls back to bitmap when unavailable",
    )
    return result


def load_flamingo(
    args: argparse.Namespace, stack: ExitStack
) -> tuple[SWIFTGalaxy, tuple[float, np.ndarray] | None, dict[str, SWIFTGalaxy]]:
    """
    Explicitly open only one public snapshot and its selected SOAP halo.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line options.
    stack : ExitStack
        Context stack owning the opened remote handles.

    Returns
    -------
    tuple[SWIFTGalaxy, tuple[float, np.ndarray] | None, dict[str, SWIFTGalaxy]]
        Selected galaxy, optional boundary and halo/cell source mapping.
    """
    if args.halo_index < 0:
        raise ValueError("halo-index must be nonnegative")

    import hdfstream
    import numpy as np

    from swiftgalaxy import SOAP, SWIFTGalaxy

    base = simulation_base_path(args.simulation, args.model)
    catalogue = hdfstream.open(
        "cosma", f"{base}/SOAP-HBT/halo_properties_{args.snapshot:04d}.hdf5"
    )
    # RemoteFile.__enter__ returns a RemoteGroup, which lacks the filename
    # required by swiftsimio/SWIFTGalaxy. Retain the file and register cleanup.
    stack.callback(catalogue.close)
    count = catalogue["InputHalos/HaloCatalogueIndex"].shape[0]
    halo_index = args.halo_index
    if halo_index >= count:
        raise ValueError(f"halo-index must be below {count}")
    particles = hdfstream.open(
        "cosma",
        f"{base}/snapshots/flamingo_{args.snapshot:04d}/flamingo_{args.snapshot:04d}.hdf5",
    )
    stack.callback(particles.close)
    # Match the prototype's SWIFTGalaxy loader: keep a native-frame backing
    # cache of full-cell fields, then apply membership and coordinate transforms
    # in the displayed galaxy. Both scopes use the same SWIFTGalaxy path.
    halo = SOAP(
        catalogue,
        soap_index=halo_index,
        extra_mask="bound_only",
    )
    cell_halo = copy(halo)
    cell_halo.extra_mask = None
    cell_server = SWIFTGalaxy(particles, cell_halo, auto_recentre=False)
    galaxy = SWIFTGalaxy(particles, halo, _data_server=cell_server)
    cell_galaxy = SWIFTGalaxy(
        particles,
        cell_halo,
        auto_recentre=False,
        coordinate_frame_from=galaxy,
        _data_server=cell_server,
    )
    # SOAP attaches snapshot-specific fields from catalogue metadata at runtime.
    radii = getattr(halo.spherical_overdensity_200_crit, "soradius")
    radius = float(radii.to_physical_value("kpc").squeeze())
    # The CLI recentres by translation only, so the halo marker follows the
    # same minimum-image convention as the displayed particle coordinates.
    catalogue_centre = getattr(halo.input_halos, "halo_centre")
    centre = catalogue_centre.to_physical_value("kpc").reshape(
        3
    ) - galaxy.centre.to_physical_value("kpc").reshape(3)
    if galaxy.metadata.boxsize is not None:
        boxsize = galaxy.metadata.boxsize.to_physical_value("kpc")
        centre = (centre + boxsize / 2) % boxsize - boxsize / 2
    boundary = (radius, centre) if np.isfinite(radius) and radius > 0 else None
    selections = {"halo": galaxy, "cell": cell_galaxy}
    return selections["cell" if args.all_cells else "halo"], boundary, selections


def main(argv: list[str] | None = None) -> ParticleView:
    """
    Load the requested data and run the interactive viewer.

    Parameters
    ----------
    argv : list[str] | None
        Command-line arguments, or None to read sys.argv.

    Returns
    -------
    ParticleView
        Viewer returned after the event loop exits.
    """
    cli = parser()
    args = cli.parse_args(argv)
    if args.max_smoothing_length is not None and (
        not isfinite(args.max_smoothing_length) or args.max_smoothing_length <= 0
    ):
        cli.error("--max-smoothing-length must be positive and finite")
    if not 1 <= args.fov <= 179:
        cli.error("--fov must be between 1 and 179 degrees")
    if args.near_clip is not None and (
        not isfinite(args.near_clip) or args.near_clip <= 0
    ):
        cli.error("--near-clip must be positive and finite")
    if args.movement_speed is not None and (
        not isfinite(args.movement_speed) or args.movement_speed <= 0
    ):
        cli.error("--movement-speed must be positive and finite")
    if not isfinite(args.render_scale) or not 0.1 <= args.render_scale <= 1:
        cli.error("--render-scale must be between 0.1 and 1")
    if args.all_cells and args.snapshot_file:
        cli.error("--all-cells requires --halo-index")
    if args.halo_index is not None and args.halo_index < 0:
        cli.error("--halo-index must be nonnegative")
    last = 78 if args.simulation in ("L1_m8", "L2p8_m9") else 77
    if not 0 <= args.snapshot <= last:
        cli.error(f"--snapshot must be between 0 and {last}")
    try:
        simulation_base_path(args.simulation, args.model)
        sph_ramp = SphRampSettings(
            target_fps=args.sph_target_fps,
            ramp_up=args.sph_ramp_up,
            ramp_down=args.sph_ramp_down,
        )
    except ValueError as exc:
        cli.error(str(exc))
    if args.sph_near_radius is not None:
        from swiftvis.viewer import validate_sph_near_radius

        try:
            validate_sph_near_radius(args.sph_near_radius)
        except ValueError as exc:
            cli.error(str(exc))
    import swiftsimio
    from swiftvis import visualize

    with ExitStack() as stack:
        if args.snapshot_file:
            data = swiftsimio.load(args.snapshot_file)
            boundary = None
            particle_selections = None
        else:
            try:
                data, boundary, particle_selections = load_flamingo(args, stack)
            except ValueError as exc:
                cli.error(str(exc))
        if args.particle_type == "gas":
            import wgpu

            from swiftvis.gpu import SPH_COMPUTE_FEATURE

            features = {"float32-blendable"}
            if not args.fallback_render_mode:
                features.add(SPH_COMPUTE_FEATURE)
            wgpu.preconfigure_default_device(
                "swiftvis-cli", preferred_features=features
            )
        return visualize(
            data,
            particle_type=args.particle_type,
            projection=args.projection,
            max_smoothing_length=args.max_smoothing_length,
            sph_near_radius=args.sph_near_radius,
            sph_ramp=sph_ramp,
            fallback_render_mode=args.fallback_render_mode,
            color_by=args.color_by,
            cmap=args.cmap,
            logarithmic=False if args.linear else None,
            color_limits=tuple(args.color_limits) if args.color_limits else None,
            render_scale=args.render_scale,
            present_method=args.present_method,
            debug=args.debug,
            fov=args.fov,
            near_clip=args.near_clip,
            movement_speed=args.movement_speed,
            boundary=boundary,
            particle_selections=particle_selections,
        )


def run() -> None:
    """Run the CLI and return a successful process exit status."""
    main()
