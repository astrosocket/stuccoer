"""Regression checks for viewer-owned particle arrays."""

from types import SimpleNamespace
from typing import cast

import numpy as np
from swiftsimio import SWIFTDataset, cosmo_array

from stuccoer.data import physical_positions
from stuccoer.properties import ParticleProperty, load_property


def test_loaded_property_does_not_alias_input() -> None:
    """Check that an ordinary numeric field is copied before returning it."""
    field = np.array([1.0, 2.0])
    source = cast(SWIFTDataset, SimpleNamespace(gas=SimpleNamespace(masses=field)))

    values, units = load_property(source, "gas", ParticleProperty("masses"), len(field))
    values[0] = 0.0

    np.testing.assert_array_equal(field, [1.0, 2.0])
    assert units == "dimensionless"


def test_physical_positions_own_the_converted_array() -> None:
    """Preserve source coordinates, units and cosmological frame."""
    coordinates = cosmo_array(
        np.array([[0.1, 0.2, 0.3], [-0.1, -0.2, -0.3]], dtype=np.float32),
        "Mpc",
        comoving=True,
        scale_factor=0.7,
        scale_exponent=1,
    )
    source = SimpleNamespace(coordinates=coordinates)
    before = np.asarray(coordinates).copy()
    expected = coordinates.to_physical().to_value("kpc").astype(np.float32)
    positions = physical_positions(source)

    assert positions.flags.c_contiguous
    np.testing.assert_array_equal(positions, expected)
    positions[0] = 0
    np.testing.assert_array_equal(np.asarray(coordinates), before)
    assert str(coordinates.units) == "Mpc"
    assert coordinates.comoving


def test_metadata_discovers_components_and_columns_without_reading_particles() -> None:
    """List scalar components, IDs and named columns using only HDF5 metadata."""
    from contextlib import nullcontext
    from unittest.mock import NonCallableMock

    from stuccoer.properties import particle_properties

    fields = {
        "masses": ((4, 1), "f4"),
        "velocities": ((4, 3), "f4"),
        "particle_ids": ((4,), "u8"),
        "fractions": ((4, 2), "f4"),
        "names": ((4,), "S10"),
    }
    handle = {
        name: SimpleNamespace(shape=shape, dtype=np.dtype(dtype))
        for name, (shape, dtype) in fields.items()
    }
    handle["Gas/MassFractions/Oxygen"] = SimpleNamespace(
        shape=(4,), dtype=np.dtype("f4")
    )
    subgroup_metadata = SimpleNamespace(
        field_names=["oxygen"],
        field_paths=["Gas/MassFractions/Oxygen"],
    )
    metadata = SimpleNamespace(
        open_file=lambda: nullcontext(handle),
        field_names=list(fields),
        field_paths=list(fields),
        named_columns={"fractions": ["hydrogen", "helium"]},
        subgroups={
            "mass_fractions": subgroup_metadata,
            "unavailable": subgroup_metadata,
        },
    )
    mass_fractions = SimpleNamespace(oxygen=np.array([0.02, 0.03, 0.01, 0.04]))
    particles = NonCallableMock(
        spec_set=["group_metadata", "mass_fractions"],
        group_metadata=metadata,
        mass_fractions=mass_fractions,
    )
    props = particle_properties(particles)
    assert props == {
        "masses": ParticleProperty("masses", (0,)),
        "particle_ids": ParticleProperty("particle_ids"),
        "velocities[x]": ParticleProperty("velocities", (0,)),
        "velocities[y]": ParticleProperty("velocities", (1,)),
        "velocities[z]": ParticleProperty("velocities", (2,)),
        "fractions.hydrogen": ParticleProperty("fractions", column="hydrogen"),
        "fractions.helium": ParticleProperty("fractions", column="helium"),
        "mass_fractions.oxygen": ParticleProperty(
            "oxygen", subgroups=("mass_fractions",)
        ),
    }

    gas = SimpleNamespace(
        velocities=cosmo_array(
            [[1, 2, 3]] * 4, "km/s", comoving=False, scale_factor=1, scale_exponent=0
        ),
        fractions=SimpleNamespace(hydrogen=np.array([0.7, 0.6, 0.5, 0.4])),
        mass_fractions=mass_fractions,
    )
    source = cast(SWIFTDataset, SimpleNamespace(gas=gas))
    values, units = load_property(source, "gas", props["velocities[y]"], 4)
    np.testing.assert_array_equal(values, [2, 2, 2, 2])
    assert units == "km/s"
    values, units = load_property(source, "gas", props["fractions.hydrogen"], 4)
    np.testing.assert_allclose(values, [0.7, 0.6, 0.5, 0.4])
    assert units == "dimensionless"
    values, units = load_property(source, "gas", props["mass_fractions.oxygen"], 4)
    np.testing.assert_allclose(values, [0.02, 0.03, 0.01, 0.04])
    assert units == "dimensionless"
