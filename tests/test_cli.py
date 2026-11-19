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


def test_cli_passes_max_smoothing_length(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Forward the physical smoothing-length cap to the gas viewer.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to isolate snapshot loading and GPU setup.
    """
    import swiftsimio
    import wgpu

    import swiftvis

    launch = Mock()
    monkeypatch.setattr(swiftsimio, "load", Mock())
    monkeypatch.setattr(wgpu, "preconfigure_default_device", Mock())
    monkeypatch.setattr(swiftvis, "visualize", launch)
    main.main(["--snapshot-file", "local.hdf5", "--max-smoothing-length", "2.5"])

    assert launch.call_args.kwargs["max_smoothing_length"] == 2.5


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
