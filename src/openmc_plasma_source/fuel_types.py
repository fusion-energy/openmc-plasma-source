from functools import lru_cache
from typing import Dict, List, Union

import numpy as np
import openmc.stats
from fusion_neutron_utils import (
    neutron_energy_grid,
    neutron_energy_mean_and_std_dev,
    neutron_energy_spectrum,
    relative_neutron_rates,
)


def get_reactions_from_fuel(fuel: Dict[str, float]) -> List[str]:
    active_keys = sorted(k for k, v in fuel.items() if v > 0)
    if ["D", "T"] == active_keys:
        return ["DT", "DD", "TT"]
    elif ["D"] == active_keys:
        return ["DD"]
    elif ["T"] == active_keys:
        return ["TT"]
    else:
        msg = f'reactions of fuel {fuel} could not be found. Supported fuel keys are "T" and "D"'
        raise ValueError(msg)


def _round_ion_temperature(ion_temperature: float) -> float:
    """Rounds a temperature to the centre of a logarithmic bin 5% wide, so that
    nearby temperatures share one cached T+T energy grid."""
    return float(1.05 ** np.round(np.log(ion_temperature) / np.log(1.05)))


@lru_cache(maxsize=None)
def _tt_energy_grid(ion_temperature: float) -> np.ndarray:
    """Energies in eV at which to tabulate the T+T neutron spectrum.

    The grid is cached and shared between callers, so it is read-only.
    """
    grid = np.array(neutron_energy_grid(ion_temperature))
    grid.flags.writeable = False
    return grid


def _reaction_energy_distribution(
    ion_temperature: float, reaction: str
) -> Union[openmc.stats.Normal, openmc.stats.Tabular]:
    """The energy distribution of the neutrons from one reaction, "DD", "DT" or "TT"."""
    if reaction == "TT":
        energies = _tt_energy_grid(_round_ion_temperature(ion_temperature))
        return openmc.stats.Tabular(
            energies, neutron_energy_spectrum(energies, ion_temperature)
        )
    name = {"DD": "D+D=n+He3", "DT": "D+T=n+a"}[reaction]
    mean, std_dev = neutron_energy_mean_and_std_dev(ion_temperature, reaction=name)
    return openmc.stats.Normal(mean_value=mean, std_dev=std_dev)


def get_neutron_energy_distribution(
    ion_temperature: float,
    fuel: Dict[str, float],
) -> openmc.stats.Univariate:
    """Finds the energy distribution and their relative strengths.

    Parameters
    ----------
    ion_temperature : temperature of plasma ions in eV
    fuel : isotopes as keys and atom fractions as values

    Returns
    -------
    energy distribution
    """

    sum_fuel_isotopes = sum(fuel.values())
    if sum_fuel_isotopes > 1.0:
        raise ValueError(
            f"isotope fractions within the fuel must sum to be below 1. Not {sum_fuel_isotopes}"
        )

    if sum_fuel_isotopes < 0.0:
        raise ValueError(
            f"isotope fractions must sum to be above 0. Not {sum_fuel_isotopes}"
        )

    if sum_fuel_isotopes != 1.0:
        raise ValueError(f"isotope fractions must sum to 1. Not {sum_fuel_isotopes}")

    for k, v in fuel.items():
        if k not in ["D", "T"]:
            raise ValueError(
                f'Fuel dictionary keys must be either "D" or "T" not "{k}".'
            )
        if v < 0:
            raise ValueError(f'Fuel dictionary values must be above 0, "{k}" is {v}.')
        if v > 1:
            raise ValueError(f'Fuel dictionary values must be below 1, "{k}" is {v}.')

    reactions = get_reactions_from_fuel(fuel)
    if len(reactions) == 1:
        return _reaction_energy_distribution(ion_temperature, reactions[0])

    dt_share, dd_share, _, tt_share = relative_neutron_rates(
        ion_temperature, deuterium_fraction=fuel["D"], tritium_fraction=fuel["T"]
    )
    # OpenMC multiplies each probability by the integral of its distribution,
    # which is 1 for all of these
    return openmc.stats.Mixture(
        [dd_share, dt_share, tt_share],
        [_reaction_energy_distribution(ion_temperature, r) for r in ("DD", "DT", "TT")],
    )
