"""Exercise real SWIFT readers and the CLI's lazy Halo/Cell backing cache."""

from collections import Counter
from collections.abc import Callable
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import h5py
import numpy as np
import pygfx as gfx
import pytest
import swiftsimio
import swiftsimio.reader
from swiftsimio import cosmo_array
from swiftsimio.metadata.writer.unit_systems import cosmo_units

from stuccoer.cli import main
from stuccoer.data import render_arrays
from stuccoer.viewer import ParticleView
from tests.render_data import draw_frame


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    """
    Write a small comoving snapshot using the public SWIFT writer.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory in which to create the test snapshot.

    Returns
    -------
    pathlib.Path
        Snapshot with three gas particles, two stars and one top-level cell.
    """
    filename = tmp_path / "snapshot.hdf5"
    comoving_array = partial(cosmo_array, comoving=True, scale_factor=0.5)
    writer = swiftsimio.Writer(
        unit_system=cosmo_units,
        boxsize=comoving_array([8, 8, 8], "Mpc", scale_exponent=1),
        scale_factor=np.float32(0.5),
    )
    gas = getattr(writer, "gas")
    gas.coordinates = comoving_array(
        [[3.9, 4, 4], [4, 4, 4], [4.1, 4, 4]], "Mpc", scale_exponent=1
    )
    gas.velocities = comoving_array(np.zeros((3, 3)), "km/s", scale_exponent=0)
    gas.masses = comoving_array([1.0, 2.0, 3.0], "Msun", scale_exponent=0)
    gas.smoothing_lengths = comoving_array([0.02, 0.03, 0.04], "Mpc", scale_exponent=1)
    gas.internal_energy = comoving_array(np.ones(3), "km**2/s**2", scale_exponent=-2)
    stars = getattr(writer, "stars")
    stars.coordinates = gas.coordinates[:2].copy()
    stars.velocities = gas.velocities[:2].copy()
    stars.masses = gas.masses[:2].copy()
    stars.smoothing_lengths = gas.smoothing_lengths[:2].copy()
    writer.write(str(filename))

    # The initial-conditions writer leaves cell metadata to the simulator.
    with h5py.File(filename, "r+") as handle:
        cells = handle.create_group("Cells")
        cells.create_group("Meta-data").attrs["size"] = [8, 8, 8]
        cells.create_dataset("Centres", data=[[4, 4, 4]])
        for name in ("Counts", "OffsetsInFile", "MinPositions", "MaxPositions"):
            cells.create_group(name)
        for group, count in (("PartType0", 3), ("PartType4", 2)):
            cells["Counts"].create_dataset(group, data=[count])
            cells["OffsetsInFile"].create_dataset(group, data=[0])
            cells["MinPositions"].create_dataset(group, data=[[0, 0, 0]])
            cells["MaxPositions"].create_dataset(group, data=[[8, 8, 8]])
    return filename


def test_smoothing_length_cap_uses_physical_snapshot_units(snapshot: Path) -> None:
    """
    Cap physical smoothing lengths before scaling them to kernel diameters.

    Parameters
    ----------
    snapshot : pathlib.Path
        Comoving SWIFT snapshot with physical smoothing lengths of 10, 15 and 20 kpc.
    """
    source = swiftsimio.load(snapshot)
    gas = getattr(source, "gas")
    lengths = gas.smoothing_lengths.copy()

    _, sizes = render_arrays(source, "gas", 2, max_smoothing_length=12)

    assert sizes is not None
    np.testing.assert_allclose(sizes, [20, 24, 24])
    np.testing.assert_array_equal(gas.smoothing_lengths, lengths)
    assert gas.smoothing_lengths.comoving
    assert gas.smoothing_lengths.units == lengths.units


@pytest.mark.usefixtures("sph_device")
def test_real_swift_dataset_preserves_units_and_coordinate_frame(
    snapshot: Path, offscreen_view: Callable[..., ParticleView]
) -> None:
    """
    Render a local SWIFTDataset with physical geometry and lazy optional stars.

    Parameters
    ----------
    snapshot : pathlib.Path
        Comoving SWIFT snapshot.
    offscreen_view : callable
        Factory for a viewer with a test-owned canvas.
    """
    source = swiftsimio.load(snapshot)
    gas = getattr(source, "gas")
    coordinates = gas.coordinates.copy()
    lengths = gas.smoothing_lengths.copy()
    view = offscreen_view(source, color_by="masses", boundary=(100, [2000, 2000, 2000]))
    assert view.galaxy is source and not view.layers
    assert isinstance(view.points.geometry, gfx.Geometry)
    np.testing.assert_allclose(
        view.points.geometry.positions.data, coordinates.to_physical_value("kpc")
    )
    np.testing.assert_allclose(
        view.points.geometry.sizes.data,
        lengths.to_physical_value("kpc") * view.size_scale,
    )

    ring = view.r200_circle
    assert ring is not None and isinstance(ring.geometry, gfx.Geometry)
    np.testing.assert_allclose(ring.world.position, [2000, 2000, 2000])
    np.testing.assert_allclose(
        np.linalg.norm(ring.geometry.positions.data, axis=1), 100
    )
    view.controller.rotate((0.2, -0.1), (0, 0, 128, 96))
    assert draw_frame(view)[..., :3].any()
    assert abs(
        np.dot(ring.world.rotation, view.camera.world.rotation)
    ) == pytest.approx(1)

    view.set_layer("stars", True)
    assert view.layer_counts["stars"] == 2
    np.testing.assert_array_equal(gas.coordinates, coordinates)
    np.testing.assert_array_equal(gas.smoothing_lengths, lengths)
    assert gas.coordinates.comoving and gas.smoothing_lengths.comoving
    assert gas.coordinates.units == coordinates.units
    assert gas.smoothing_lengths.units == lengths.units


@pytest.mark.parametrize("all_cells", [False, True])
def test_flamingo_scopes_share_lazy_coordinate_and_smoothing_reads(
    snapshot: Path, monkeypatch: pytest.MonkeyPatch, all_cells: bool
) -> None:
    """
    Exercise real SWIFTGalaxy masking and recentering with local FLAMINGO handles.

    Parameters
    ----------
    snapshot : pathlib.Path
        Comoving SWIFT snapshot serving as the local particle handle.
    monkeypatch : pytest.MonkeyPatch
        Fixture intercepting remote opens and recording particle reads.
    all_cells : bool
        Whether the CLI should start in Cell scope.
    """
    hdfstream = pytest.importorskip("hdfstream")
    swiftgalaxy = pytest.importorskip("swiftgalaxy")
    from swiftgalaxy import MaskCollection, Standalone

    class Catalogue(dict):
        """Minimal FLAMINGO catalogue handle exposing its row count."""

        close = Mock()

    catalogue = Catalogue({"InputHalos/HaloCatalogueIndex": np.arange(1)})
    centre = cosmo_array(
        [4, 4, 4], "Mpc", comoving=True, scale_factor=0.5, scale_exponent=1
    )

    def make_catalogue(
        remote: Catalogue, *, soap_index: int, extra_mask: str
    ) -> Standalone:
        """
        Supply spatial and bound masks for the test's single catalogue row.

        Parameters
        ----------
        remote : Catalogue
            Catalogue handle passed through by the CLI.
        soap_index : int
            Selected row.
        extra_mask : str
            CLI request for bound membership.

        Returns
        -------
        Standalone
            Public SWIFTGalaxy catalogue limited to the test cell.
        """
        assert remote is catalogue and soap_index == 0 and extra_mask == "bound_only"
        halo = Standalone(
            centre=centre,
            velocity_centre=cosmo_array(
                np.zeros(3), "km/s", comoving=True, scale_factor=0.5, scale_exponent=0
            ),
            spatial_offsets=cosmo_array(
                [[-1, 1]] * 3, "Mpc", comoving=True, scale_factor=0.5, scale_exponent=1
            ),
            extra_mask=MaskCollection(
                gas=np.array([True, True, False]), stars=np.array([True, False])
            ),
        )
        setattr(
            halo,
            "spherical_overdensity_200_crit",
            SimpleNamespace(soradius=centre[:1] / 10),
        )
        setattr(halo, "input_halos", SimpleNamespace(halo_centre=centre[None, :]))
        return halo

    reads: Counter[str] = Counter()
    original = swiftsimio.reader.read_ranges_from_file

    def count_read(dataset: h5py.Dataset, *args, **kwargs) -> np.ndarray:
        """
        Record a ranged HDF5 read before passing it to swiftsimio.

        Parameters
        ----------
        dataset : h5py.Dataset
            Dataset being read.
        *args, **kwargs : object
            Arguments forwarded to the real ranged reader.

        Returns
        -------
        np.ndarray
            Selected rows from the dataset.
        """
        reads[dataset.name] += 1
        return original(dataset, *args, **kwargs)

    with h5py.File(snapshot, "r") as particles, ExitStack() as stack:
        opened = Mock(side_effect=[catalogue, particles])
        monkeypatch.setattr(hdfstream, "open", opened)
        monkeypatch.setattr(swiftgalaxy, "SOAP", make_catalogue)
        monkeypatch.setattr(swiftsimio.reader, "read_ranges_from_file", count_read)
        args = main.parser().parse_args(
            ["--halo-index", "0", "--model", "Jet"]
            + (["--all-cells"] if all_cells else [])
        )
        source, boundary, scopes = main.load_flamingo(args, stack)
        assert source is scopes["cell" if all_cells else "halo"]
        assert boundary is not None
        assert boundary[0] == pytest.approx(200)
        np.testing.assert_allclose(boundary[1], [0, 0, 0])
        assert not reads["/PartType0/Coordinates"]
        assert not reads["/PartType0/SmoothingLengths"]
        positions, sizes = render_arrays(source, "gas", 2)
        other = scopes["halo" if all_cells else "cell"]
        other_positions, other_sizes = render_arrays(other, "gas", 2)
        expected = [[-50, 0, 0], [0, 0, 0], [50, 0, 0]]
        count = 3 if all_cells else 2
        np.testing.assert_allclose(positions, expected[:count], atol=1e-5)
        np.testing.assert_allclose(other_positions, expected[: 5 - count], atol=1e-5)
        assert sizes is not None and other_sizes is not None
        np.testing.assert_allclose(sizes, [20, 30, 40][:count])
        np.testing.assert_allclose(other_sizes, [20, 30, 40][: 5 - count])
        assert (
            reads["/PartType0/Coordinates"] == reads["/PartType0/SmoothingLengths"] == 1
        )
        assert not reads["/PartType4/Coordinates"]
        assert opened.call_args_list[0].args[1].startswith("/FLAMINGO/L1_m9/Jet/")
    assert not particles.id.valid
    catalogue.close.assert_called()
