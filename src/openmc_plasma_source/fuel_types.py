import NeSST as nst
import numpy as np
import openmc.stats
from NeSST.constants import E0_DD, E0_DT

from functools import lru_cache
from typing import Dict, List


def neutron_energy_mean(ion_temperature: float, reaction: str) -> float:
    """
    Calculates the mean energy of the neutron emitted during DD or DT
    fusion accounting for temperature of the incident ions. Based on Ballabio
    fits, see Table III of L. Ballabio et al 1998 Nucl. Fusion 38 1723

    Args:
        ion_temperature: the temperature of the ions in eV.
        reaction: the two isotope that fuse, can be either 'DD' or 'DT'.

    Raises:
        ValueError: if the reaction is not 'DD' or 'DT' then a ValueError is raised.

    Returns:
        The mean neutron energy in eV.
    """

    # Thermal shift coefficients from the Ballabio paper. The energies at zero
    # temperature are from relativistic two body kinematics
    if reaction == "DD":
        a_1 = 4.69515
        a_2 = -0.040729
        a_3 = 0.47
        a_4 = 0.81844
        mean = E0_DD  # 2.4487 MeV, in units of eV
    elif reaction == "DT":
        a_1 = 5.30509
        a_2 = 2.4736e-3
        a_3 = 1.84
        a_4 = 1.3818
        mean = E0_DT  # 14.0284 MeV, in units of eV
    else:
        raise ValueError(f'reaction must be either "DD" or "DT" not {reaction}')

    ion_temperature_kev = ion_temperature / 1e3  # Ballabio equation accepts KeV units
    mean_delta = (
        a_1
        * ion_temperature_kev ** (2.0 / 3.0)
        / (1.0 + a_2 * ion_temperature_kev**a_3)
        + a_4 * ion_temperature_kev
    )
    mean_delta *= 1e3  # converting back to eV
    return mean + mean_delta


def neutron_energy_std_dev(ion_temperature: float, reaction: str) -> float:
    """
    Calculates the standard deviation of the neutron energy emitted during DD
     or DT fusion accounting for temperature of the incident ions. Based on
    Ballabio fits, see Table III of L. Ballabio et al 1998 Nucl. Fusion 38 1723

    Args:
        ion_temperature: the temperature of the ions in eV.
        reaction: the two isotope that fuse, can be either 'DD' or 'DT'.

    Raises:
        ValueError: if the reaction is not 'DD' or 'DT' then a ValueError is raised.

    Returns:
        The standard deviation of the neutron energy in eV
    """

    # values from Ballabio paper
    if reaction == "DD":
        w_0 = 82.542
        a_1 = 1.7013e-3
        a_2 = 0.16888
        a_3 = 0.49
        a_4 = 7.9460e-4
    elif reaction == "DT":
        w_0 = 177.259
        a_1 = 5.1068e-4
        a_2 = 7.6223e-3
        a_3 = 1.78
        a_4 = 8.7691e-5
    else:
        raise ValueError(f'reaction must be either "DD" or "DT" not {reaction}')

    ion_temperature_kev = ion_temperature / 1e3  # Ballabio equation accepts KeV units
    delta = (
        a_1
        * ion_temperature_kev ** (2.0 / 3.0)
        / (1.0 + a_2 * ion_temperature_kev**a_3)
        + a_4 * ion_temperature_kev
    )

    FWHM_OVER_SIGMA = 2 * np.sqrt(2 * np.log(2))  # = 2.3548200450309493
    variance = ((w_0 * (1 + delta)) ** 2 * ion_temperature_kev) / FWHM_OVER_SIGMA**2
    variance *= 1e6  # converting keV^2 back to eV^2
    std_dev = np.sqrt(variance)
    return std_dev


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
def _tt_energy_grid(ion_temperature: float, num_points: int = 200) -> np.ndarray:
    """Energy grid for the T+T neutron spectrum, concentrated where it curves.

    The spectrum is first evaluated on a fine grid (logarithmic below 100 keV,
    where it rises steeply from zero, linear above). The points are then
    placed with a density proportional to the square root of the absolute
    second derivative of the spectrum, which is the density that minimises
    the error of linear interpolation (de Boor, "Good approximation by splines
    with variable knots", 1973). A floor of 5% of the mean density keeps
    points in the flat parts. The grid starts at 1 eV rather than 0.

    Below an ion temperature of about 300 eV the peak is still poorly resolved
    (pointwise error of about 33% of the peak at 200 eV).

    The grid is cached and shared between callers, so it is read-only.

    Parameters
    ----------
    ion_temperature : temperature of plasma ions in eV
    num_points : number of points in the returned grid

    Returns
    -------
    energies in eV, increasing
    """
    e_fine = np.unique(
        np.concatenate([np.geomspace(1.0, 1e5, 300), np.linspace(1e5, 12e6, 2000)])
    )
    spectrum = nst.dNdE_TT(e_fine, ion_temperature)
    curvature = np.abs(np.gradient(np.gradient(spectrum, e_fine), e_fine))
    density = np.sqrt(curvature)
    density = density + 0.05 * density.mean()
    cumulative = np.concatenate(
        [[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(e_fine))]
    )
    cumulative /= cumulative[-1]
    grid = np.interp(np.linspace(0.0, 1.0, num_points), cumulative, e_fine)
    grid.flags.writeable = False
    return grid


def get_neutron_energy_distribution(
    ion_temperature: float,
    fuel: Dict[str, float],
) -> openmc.stats.Discrete:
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

    # 1.0 neutron yield, all reactions scaled by this value
    DDmean = neutron_energy_mean(ion_temperature=ion_temperature, reaction="DD")
    DTmean = neutron_energy_mean(ion_temperature=ion_temperature, reaction="DT")
    DD_std_dev = neutron_energy_std_dev(ion_temperature=ion_temperature, reaction="DD")
    DT_std_dev = neutron_energy_std_dev(ion_temperature=ion_temperature, reaction="DT")

    reactions = get_reactions_from_fuel(fuel)

    if reactions == ["TT"]:
        strength_TT = 1.0
        E_pspec = _tt_energy_grid(_round_ion_temperature(ion_temperature))
        dNdE_TT = strength_TT * nst.dNdE_TT(E_pspec, ion_temperature)
        tt_source = openmc.stats.Tabular(E_pspec, dNdE_TT)
        return tt_source

    elif reactions == ["DD"]:
        strength_DD = 1.0
        dd_source = openmc.stats.Normal(mean_value=DDmean, std_dev=DD_std_dev)
        return dd_source

    # DT, DD and TT reaction
    else:
        strength_DD = nst.yield_from_dt_yield_ratio(
            "dd", 1.0, ion_temperature, fuel["D"], fuel["T"]
        )
        strength_TT = nst.yield_from_dt_yield_ratio(
            "tt", 1.0, ion_temperature, fuel["D"], fuel["T"]
        )

        dd_source = openmc.stats.Normal(mean_value=DDmean, std_dev=DD_std_dev)
        # normal could be done with Muir but in this case we have the mean and std dev from NeSST
        # dd_source = openmc.stats.muir(e0=DDmean * 1e6, m_rat=4, kt=ion_temperature)

        dt_source = openmc.stats.Normal(mean_value=DTmean, std_dev=DT_std_dev)
        # normal could be done with Muir but in this case we have the mean and std dev from NeSST
        # dt_source = openmc.stats.muir(e0=DTmean * 1e6, m_rat=5, kt=ion_temperature)

        E_pspec = _tt_energy_grid(_round_ion_temperature(ion_temperature))
        # not scaled by strength_TT, which is in the probabilities below. OpenMC
        # multiplies each probability by the integral of its distribution
        dNdE_TT = nst.dNdE_TT(E_pspec, ion_temperature)

        # removing any zeros from the end of the array
        dNdE_TT = np.trim_zeros(dNdE_TT, "b")
        # making array lengths match
        E_pspec = E_pspec[: len(dNdE_TT)]

        openmc_univariate = [dd_source, dt_source]

        # sometimes bins are empty, or the T+T yield is zero (below 100 eV)
        if strength_TT == 0 or len(E_pspec) == 0:
            total_strength = np.sum([strength_DD, 1.0])
            probabilities = [strength_DD / total_strength, 1.0 / total_strength]
        else:
            total_strength = np.sum([strength_TT, strength_DD, 1.0])
            tt_source = openmc.stats.Tabular(E_pspec, dNdE_TT)
            probabilities = [
                strength_DD / total_strength,
                1.0 / total_strength,
                strength_TT / total_strength,
            ]
            openmc_univariate.append(tt_source)

        return openmc.stats.Mixture(probabilities, openmc_univariate)
        # bug reported for combine_distributions #3105 on openmc
        # return openmc.data.combine_distributions(
        #     dists=openmc_univariate,
        #     probs=probabilities
        # )
