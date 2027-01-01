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


def _peak(mean: float, std_dev: float) -> List[openmc.stats.Normal]:
    """Two equally likely Gaussians that together have the shape of a D+T or D+D peak

    The speed of these neutrons is a Gaussian, not their energy, which makes the
    peak slightly lopsided. OpenMC has no distribution with that shape. The two
    Gaussians have its mean, standard deviation, skewness and kurtosis.

    Args:
        mean: Mean neutron energy (eV)
        std_dev: Standard deviation of the neutron energy (eV)
    """
    # The energy is (r + s z)^2 for z from a standard Gaussian, with this s^2
    s_2 = std_dev**2 / 2 / (mean + np.sqrt(mean**2 - std_dev**2 / 2))
    r_2 = mean - s_2
    skewness = 8 * s_2**2 * (3 * r_2 + s_2) / std_dev**3
    kurtosis = 48 * s_2**3 * (4 * r_2 + s_2) / std_dev**4  # above that of a Gaussian

    # Gaussians at mean +- d with variances v +- w, in standard deviations, have the
    # skewness 3 d w and the kurtosis 3 w^2 - 2 d^4. Without w that is a cubic in d^2
    a = skewness**2 / 12
    b = np.sqrt(a**2 + (kurtosis / 6) ** 3)
    d_2 = np.cbrt(a + b) + np.cbrt(a - b)
    d, v = np.sqrt(d_2), 1 - d_2
    w = skewness / (3 * d)
    return [
        openmc.stats.Normal(mean + sign * d * std_dev, std_dev * np.sqrt(v + sign * w))
        for sign in (-1, 1)
    ]


def _reaction_energy_distributions(
    ion_temperature: float, reaction: str
) -> List[Union[openmc.stats.Normal, openmc.stats.Tabular]]:
    """Equally likely distributions that together are the energies of the neutrons from
    one reaction, "DD", "DT" or "TT"."""
    if reaction == "TT":
        energies = _tt_energy_grid(_round_ion_temperature(ion_temperature))
        spectrum = neutron_energy_spectrum(energies, ion_temperature)
        return [openmc.stats.Tabular(energies, spectrum)]
    name = {"DD": "D+D=n+He3", "DT": "D+T=n+a"}[reaction]
    return _peak(*neutron_energy_mean_and_std_dev(ion_temperature, reaction=name))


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
        shares = {reactions[0]: 1.0}
    else:
        dt_share, dd_share, _, tt_share = relative_neutron_rates(
            ion_temperature, deuterium_fraction=fuel["D"], tritium_fraction=fuel["T"]
        )
        shares = {"DD": dd_share, "DT": dt_share, "TT": tt_share}

    probabilities, distributions = [], []
    for reaction, share in shares.items():
        parts = _reaction_energy_distributions(ion_temperature, reaction)
        probabilities += [share / len(parts)] * len(parts)
        distributions += parts
    if len(distributions) == 1:
        return distributions[0]
    # OpenMC multiplies each probability by the integral of its distribution,
    # which is 1 for all of these
    return openmc.stats.Mixture(probabilities, distributions)
