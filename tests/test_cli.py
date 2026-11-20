"""Regression checks for the standalone CLI entry points."""

import subprocess
import sys
from unittest.mock import Mock

import pytest

from swiftvis.cli import main


def test_module_runs_cli() -> None:
    """Check that Python can start the CLI and parse its help option."""
    result = subprocess.run(
        [sys.executable, "-m", "swiftvis", "--help"],
        capture_output=True,
        check=True,
        text=True,
    )
    assert result.stdout.startswith("usage: swiftvis ")
    assert "--snapshot-file" in result.stdout
    assert "--halo-index" in result.stdout
    assert "--max-smoothing-length KPC" in result.stdout
    assert "--sph-near-radius KPC" in result.stdout
    assert "--sph-target-fps FPS" in result.stdout
    assert "--sph-ramp-up FRACTION" in result.stdout
    assert "--sph-ramp-down GAIN" in result.stdout
    assert "--fallback-render-mode" in result.stdout
    assert "--experimental-sph-compute" not in result.stdout
    assert "--fov" in result.stdout
    assert "--near-clip" in result.stdout
    assert "--backend" not in result.stdout


def test_console_entry_returns_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Check that the console script exits successfully when the viewer closes.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture for replacing the interactive viewer with a mock.
    """
    launch = Mock(return_value=object())
    monkeypatch.setattr(main, "main", launch)

    assert main.run() is None
    launch.assert_called_once_with()


def test_local_cli_passes_loaded_data_to_viewer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Forward the local dataset, field and display options through the CLI.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to isolate snapshot loading and viewer creation.
    """
    import swiftsimio

    import swiftvis

    source = object()
    load = Mock(return_value=source)
    remote = Mock(side_effect=AssertionError("Unexpected remote load"))
    launch = Mock()
    monkeypatch.setattr(swiftsimio, "load", load)
    monkeypatch.setattr(main, "load_flamingo", remote)
    monkeypatch.setattr(swiftvis, "visualize", launch)
    main.main(
        [
            "--snapshot-file",
            "local.hdf5",
            "--particle-type",
            "stars",
            "--linear",
            "--cmap",
            "magma",
            "--render-scale",
            "0.75",
            "--fov",
            "45.5",
            "--near-clip",
            "0.25",
            "--debug",
        ]
    )
    load.assert_called_once_with("local.hdf5")
    remote.assert_not_called()
    assert launch.call_args.args == (source,)
    options = launch.call_args.kwargs
    assert options["particle_type"] == "stars"
    assert options["max_smoothing_length"] is None
    assert options["logarithmic"] is False
    assert options["cmap"] == "magma"
    assert options["render_scale"] == 0.75
    assert options["fov"] == 45.5
    assert options["near_clip"] == 0.25
    assert options["debug"] is True


@pytest.mark.parametrize(
    "near_radius, fallback_render_mode",
    [(None, False), (0.0, True), (125.5, False)],
)
def test_cli_passes_sph_options(
    monkeypatch: pytest.MonkeyPatch,
    near_radius: float | None,
    fallback_render_mode: bool,
) -> None:
    """
    Pass SPH settings to the viewer and request FP32 atomics by default.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to isolate snapshot loading and GPU setup.
    near_radius : float or None
        Physical near cutoff passed on the command line.
    fallback_render_mode : bool
        Whether the command line forces raster SPH.
    """
    import swiftsimio
    import wgpu

    import swiftvis
    from swiftvis.sph_quality import SphRampSettings

    launch = Mock()
    configure = Mock()
    monkeypatch.setattr(swiftsimio, "load", Mock())
    monkeypatch.setattr(wgpu, "preconfigure_default_device", configure)
    monkeypatch.setattr(swiftvis, "visualize", launch)
    args = [
        "--snapshot-file",
        "local.hdf5",
        "--max-smoothing-length",
        "2.5",
        "--sph-target-fps",
        "40",
        "--sph-ramp-up",
        "0.02",
        "--sph-ramp-down",
        "4",
    ]
    if near_radius is not None:
        args.extend(("--sph-near-radius", str(near_radius)))
    features = {"float32-blendable"}
    if fallback_render_mode:
        args.append("--fallback-render-mode")
    else:
        features.add("shader-float32-atomic")
    main.main(args)

    assert launch.call_args.kwargs["max_smoothing_length"] == 2.5
    assert launch.call_args.kwargs["sph_near_radius"] == near_radius
    assert launch.call_args.kwargs["sph_ramp"] == SphRampSettings(
        target_fps=40, ramp_up=0.02, ramp_down=4
    )
    assert launch.call_args.kwargs["fallback_render_mode"] == fallback_render_mode
    configure.assert_called_once_with("swiftvis-cli", preferred_features=features)


@pytest.mark.parametrize(
    "args",
    [
        ["--halo-index", "-1"],
        ["--halo-index", "0", "--simulation", "L1_m8", "--model", "Jet"],
        ["--snapshot-file", "local.hdf5", "--all-cells"],
        ["--snapshot-file", "local.hdf5", "--max-smoothing-length", "0"],
        ["--snapshot-file", "local.hdf5", "--max-smoothing-length", "-1"],
        ["--snapshot-file", "local.hdf5", "--max-smoothing-length", "inf"],
        ["--snapshot-file", "local.hdf5", "--max-smoothing-length", "nan"],
        ["--snapshot-file", "local.hdf5", "--sph-near-radius", "-1"],
        ["--snapshot-file", "local.hdf5", "--sph-near-radius", "inf"],
        ["--snapshot-file", "local.hdf5", "--sph-near-radius", "nan"],
        ["--snapshot-file", "local.hdf5", "--sph-target-fps", "0"],
        ["--snapshot-file", "local.hdf5", "--sph-ramp-up", "1.5"],
        ["--snapshot-file", "local.hdf5", "--sph-ramp-down", "inf"],
        ["--snapshot-file", "local.hdf5", "--movement-speed", "0"],
        ["--snapshot-file", "local.hdf5", "--fov", "0"],
        ["--snapshot-file", "local.hdf5", "--fov", "180"],
        ["--snapshot-file", "local.hdf5", "--fov", "nan"],
        ["--snapshot-file", "local.hdf5", "--near-clip", "0"],
        ["--snapshot-file", "local.hdf5", "--near-clip", "-1"],
        ["--snapshot-file", "local.hdf5", "--near-clip", "inf"],
    ],
)
def test_cli_validates_before_loading(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Reject invalid selection or display options before accessing either data source.

    Parameters
    ----------
    args : list of str
        Invalid command-line arguments.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to detect unexpected inputs to either data loader.
    """
    import swiftsimio

    load = Mock(side_effect=AssertionError("Unexpected snapshot load"))
    monkeypatch.setattr(swiftsimio, "load", load)
    monkeypatch.setattr(main, "load_flamingo", load)
    with pytest.raises(SystemExit) as error:
        main.main(args)
    assert error.value.code == 2
    load.assert_not_called()


def test_import_leaves_graphics_and_data_backends_unloaded() -> None:
    """Import swiftvis in a process without initializing viewer dependencies."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, swiftvis; "
            "assert not {'pygfx', 'wgpu', 'PySide6', 'hdfstream', "
            "'swiftgalaxy', 'swiftsimio'}.intersection(sys.modules)",
        ],
        check=True,
    )
