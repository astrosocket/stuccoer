"""Shared numeric particle-property discovery and physical-value loading."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from swiftgalaxy import SWIFTGalaxy
    from swiftsimio import SWIFTDataset
    from swiftsimio.metadata.objects import SWIFTGroupMetadata

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ParticleProperty:
    """
    Describe a scalar field, tensor component or named column.

    Attributes
    ----------
    field : str
        Particle field attribute name.
    component : tuple of int, optional
        Tensor indices after the leading particle axis; empty for a scalar.
    column : str or None, optional
        Named column attribute, or None for an unnamed field.
    subgroups : tuple of str, optional
        Attribute path from the particle group to the field's parent group.
    """

    field: str
    component: tuple[int, ...] = ()
    column: str | None = None
    subgroups: tuple[str, ...] = ()


def particle_properties(particles: object) -> dict[str, ParticleProperty]:
    """
    Discover numeric scalars/components from metadata without loading fields.

    Parameters
    ----------
    particles : object
        Particle group exposing metadata and physical particle arrays.

    Returns
    -------
    dict[str, ParticleProperty]
        Display labels mapped to field and component specifications.
    """
    result = {}

    def add(
        name: str,
        shape: tuple[int, ...],
        dtype: np.dtype,
        columns: list[str] | None = None,
        subgroups: tuple[str, ...] = (),
    ) -> None:
        """
        Register numeric scalar and component field choices.

        Parameters
        ----------
        name : str
            Particle field, layer or attribute name.
        shape : tuple[int, ...]
            Shape of the particle field, including its leading particle axis.
        dtype : np.dtype
            Numeric storage dtype reported by the particle field.
        columns : list[str] | None
            Named field columns, if present.
        subgroups : tuple of str
            Attribute path to the field's parent group.
        """
        if len(shape) < 1 or np.dtype(dtype).kind not in "fiub":
            return
        label = ".".join((*subgroups, name))
        if len(shape) == 1:
            result[label] = ParticleProperty(name, subgroups=subgroups)
        elif columns and len(shape) == 2:
            for column in columns:
                result[f"{label}.{column}"] = ParticleProperty(
                    name, column=column, subgroups=subgroups
                )
        elif np.prod(shape[1:]) == 1:
            # Snapshot scalar fields may be stored as (N,1), not just (N,).
            result[label] = ParticleProperty(
                name, (0,) * (len(shape) - 1), subgroups=subgroups
            )
        else:
            for component in np.ndindex(shape[1:]):
                suffix = (
                    "xyz"[component[0]]
                    if shape[1:] == (3,)
                    else ",".join(map(str, component))
                )
                result[f"{label}[{suffix}]"] = ParticleProperty(
                    name, component, subgroups=subgroups
                )

    metadata = getattr(particles, "group_metadata", None)
    if metadata is not None:
        with metadata.open_file() as handle:
            groups: list[tuple[tuple[str, ...], object, SWIFTGroupMetadata]] = [
                ((), particles, metadata)
            ]
            while groups:
                subgroups, group, group_metadata = groups.pop()
                for name, path in zip(
                    group_metadata.field_names, group_metadata.field_paths
                ):
                    dataset = handle[path]
                    add(
                        name,
                        dataset.shape,
                        dataset.dtype,
                        getattr(group_metadata, "named_columns", {}).get(path),
                        subgroups,
                    )
                groups.extend(
                    ((*subgroups, name), subgroup, child_metadata)
                    for name, child_metadata in getattr(
                        group_metadata, "subgroups", {}
                    ).items()
                    if (subgroup := getattr(group, name, None)) is not None
                )
    else:
        for name, value in vars(particles).items():
            if hasattr(value, "shape") and hasattr(value, "dtype"):
                add(name, value.shape, value.dtype)
            elif hasattr(value, "named_columns"):
                for column in value.named_columns:
                    result[f"{name}.{column}"] = ParticleProperty(name, column=column)
    return dict(sorted(result.items()))


def load_property(
    galaxy: SWIFTDataset | SWIFTGalaxy,
    particle_type: str,
    spec: ParticleProperty,
    count: int,
) -> tuple[np.ndarray, str]:
    """
    Read physical particle values, independent of projected colour units.

    Parameters
    ----------
    galaxy : SWIFTDataset | SWIFTGalaxy
        Caller-owned particle dataset or galaxy in the displayed coordinate frame.
    particle_type : str
        Particle group to display: gas, stars or dark matter.
    spec : ParticleProperty
        Field and component specification to load.
    count : int
        Number of selected particles expected in the field.

    Returns
    -------
    tuple[np.ndarray, str]
        Independent physical scalar values and their unit label.
    """
    data = getattr(galaxy, particle_type)
    for subgroup in spec.subgroups:
        data = getattr(data, subgroup)
    data = getattr(data, spec.field)
    if spec.column is not None:
        data = getattr(data, spec.column)
    if spec.component:
        data = data[(slice(None),) + spec.component]
    if hasattr(data, "to_physical"):
        # SWIFT's physical conversion returns a copy.
        data = data.to_physical()
        values = np.asarray(data)
    else:
        values = np.array(data, copy=True)
    if np.shape(data) != (count,):
        raise ValueError(f"{spec.field} must have one value per selected particle")
    return values, str(getattr(data, "units", "dimensionless"))


def prefer_linear(name: str, values: np.ndarray | None = None) -> bool:
    """
    Divergence is signed; retain negative values when selecting a field.

    Parameters
    ----------
    name : str
        Particle field, layer or attribute name.
    values : np.ndarray | None
        Physical scalar values, one per selected particle.

    Returns
    -------
    bool
        True for divergence fields or arrays containing finite negative values.
    """
    if "diverg" in name.lower():
        return True
    return values is not None and bool(np.any(np.isfinite(values) & (values < 0)))
