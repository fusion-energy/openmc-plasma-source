"""What the tokamak and stellarator sources have in common: profiles in the
normalised radius rho, and the neutrons they make."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import numpy as np
from numpy.typing import NDArray
import openmc
from fusion_neutron_utils import (
    PlasmaSource,
    StellaratorShape,
    TokamakShape,
    neutron_emission_density,
    plasma_profile,
)

from .fuel_types import get_neutron_energy_distribution

# Radial intervals of the tables that OpenMC gets
INTERVALS = 200


@dataclass
class PlasmaTables:
    """The neutrons of a plasma, tabulated in rho for an OpenMC source"""

    rho: NDArray
    emission: NDArray
    energies: List[openmc.stats.Univariate]
    plasma: PlasmaSource


def require_openmc(source: str, version: str) -> None:
    """Raises an error if the installed OpenMC does not have a source"""
    if not hasattr(openmc, source):
        raise RuntimeError(
            f"This needs openmc.{source}, which is in OpenMC {version} and newer. "
            f"The installed version is {openmc.__version__}."
        )


def radial_grid(pedestal_rho: Optional[float]) -> NDArray:
    """Values of rho from 0 to 1, with one on the pedestal as the profiles have a
    corner there"""
    if pedestal_rho is None:
        return np.linspace(0.0, 1.0, INTERVALS + 1)
    core = min(max(round(pedestal_rho * INTERVALS), 1), INTERVALS - 1)
    return np.union1d(
        np.linspace(0.0, pedestal_rho, core + 1),
        np.linspace(pedestal_rho, 1.0, INTERVALS - core + 1),
    )


def profile(
    rho, mode, pedestal_rho, centre, peaking_factor, pedestal, separatrix, beta=2.0
) -> NDArray:
    """A density or temperature at rho. L mode has no pedestal and no beta."""
    if mode not in ["L", "H", "A"]:
        raise ValueError(f'Mode {mode} not in available options ["L", "H", "A"]')
    if mode == "L":
        return np.asarray(plasma_profile(rho, centre, peaking_factor))
    return np.asarray(
        plasma_profile(
            rho, centre, peaking_factor, beta, pedestal_rho, pedestal, separatrix
        )
    )


def _energy_distributions(
    ion_temperatures: NDArray, emission: NDArray, fuel: Dict[str, float]
) -> List[openmc.stats.Univariate]:
    """The neutron energy distribution at each rho. OpenMC needs one where there are
    no neutrons as well, which gets that of the nearest rho with neutrons."""
    emitting = np.flatnonzero(emission > 0.0)
    distributions = {
        i: get_neutron_energy_distribution(float(ion_temperatures[i]), fuel)
        for i in emitting
    }
    return [
        distributions[emitting[np.argmin(np.abs(emitting - i))]]
        for i in range(len(emission))
    ]


def plasma_tables(
    shape: Union[TokamakShape, StellaratorShape],
    mode: str,
    pedestal_rho: float,
    ion_density: Dict[str, float],
    ion_temperature: Dict[str, float],
    fuel: Dict[str, float],
    **sector: float,
) -> PlasmaTables:
    """The neutrons of a plasma with the given shape, fuel and profiles

    Args:
        shape: The shape of the plasma
        mode: Confinement mode ("L", "H", "A")
        pedestal_rho: rho of the pedestal
        ion_density: Arguments of the profile of the ion density (m-3)
        ion_temperature: Arguments of the profile of the ion temperature (eV)
        fuel: Isotopes as keys and atom fractions as values
        sector: start_angle and rotation_angle in radians, if not the whole torus
    """
    rho = radial_grid(None if mode == "L" else pedestal_rho)
    densities = profile(rho, mode, pedestal_rho, **ion_density)
    temperatures = profile(rho, mode, pedestal_rho, **ion_temperature)
    fractions = {
        "deuterium_fraction": fuel.get("D", 0.0),
        "tritium_fraction": fuel.get("T", 0.0),
    }
    # One row for each reaction
    emission = neutron_emission_density(densities, temperatures, **fractions).sum(0)
    if not np.any(emission > 0.0):
        raise ValueError(
            "Total neutron source density is zero. This may be caused by "
            "ion temperatures or densities that are too low to produce fusion reactions."
        )
    return PlasmaTables(
        rho=rho,
        emission=emission,
        energies=_energy_distributions(temperatures, emission, fuel),
        plasma=PlasmaSource(shape, rho, densities, temperatures, **fractions, **sector),
    )
