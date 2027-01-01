from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from numpy.typing import NDArray
import openmc
import openmc.checkvalue as cv
from fusion_neutron_utils import (
    PlasmaSource,
    TokamakShape,
    neutron_emission_density,
    neutrons_per_reaction,
    plasma_profile,
    reactivity,
)

from .fuel_types import get_neutron_energy_distribution

# Radial intervals of the tables that OpenMC gets
_INTERVALS = 200
# Poloidal angles of the tables that OpenMC makes, for half of the plasma
_POLOIDAL_ANGLES = 501
# The branch that emits neutrons
_REACTION_BRANCHES = {"DD": "D+D=n+He3", "DT": "D+T=n+a", "TT": "T+T=2n+a"}


@dataclass
class TokamakSource:
    """Result of creating a tokamak source and its derived metadata."""

    source: "openmc.TokamakSource"
    plasma_volume: float
    fusion_power: float


def _radial_grid(minor_radius: float, pedestal_radius: Optional[float]) -> NDArray:
    """Radii from 0 to 1 minor radius, with one on the pedestal as the profiles
    have a corner there"""
    if pedestal_radius is None:
        return np.linspace(0.0, 1.0, _INTERVALS + 1)
    pedestal = pedestal_radius / minor_radius
    core = min(max(round(pedestal * _INTERVALS), 1), _INTERVALS - 1)
    return np.union1d(
        np.linspace(0.0, pedestal, core + 1),
        np.linspace(pedestal, 1.0, _INTERVALS - core + 1),
    )


def _energy_distributions(
    ion_temperatures: NDArray, emission: NDArray, fuel: Dict[str, float]
) -> List[openmc.stats.Univariate]:
    """The neutron energy distribution at each radius. OpenMC needs one at the radii
    without neutrons as well, which get that of the nearest radius with neutrons."""
    emitting = np.flatnonzero(emission > 0.0)
    distributions = {
        i: get_neutron_energy_distribution(float(ion_temperatures[i]), fuel)
        for i in emitting
    }
    return [
        distributions[emitting[np.argmin(np.abs(emitting - i))]]
        for i in range(len(emission))
    ]


def tokamak_source(
    major_radius: float,
    minor_radius: float,
    elongation: float,
    triangularity: float,
    mode: str,
    ion_density_centre: float,
    ion_density_peaking_factor: float,
    ion_density_pedestal: float,
    ion_density_separatrix: float,
    ion_temperature_centre: float,
    ion_temperature_peaking_factor: float,
    ion_temperature_beta: float,
    ion_temperature_pedestal: float,
    ion_temperature_separatrix: float,
    pedestal_radius: float,
    shafranov_factor: float,
    start_angle: float = 0.0,
    rotation_angle: float = 2 * np.pi,
    fuel: Dict[str, float] = {"D": 0.5, "T": 0.5},
    vertical_shift: float = 0.0,
) -> TokamakSource:
    """
    Creates an openmc.TokamakSource, which needs OpenMC 0.16.0 or newer.

    OpenMC samples positions along the flux surfaces of the plasma. The neutron
    emission density and the energy distribution of the neutrons at 201 radii are
    calculated here from the ion density, ion temperature and fuel with
    fusion_neutron_utils. This function greatly relies on models described in [1].

    [1] : Fausser et al, 'Tokamak D-T neutron source models for different
    plasma physics confinement modes', Fus. Eng. and Design,
    https://doi.org/10.1016/j.fusengdes.2012.02.025

    Usage:
        make_source = tokamak_source(**plasma_prms)
        my_source = make_source.source
        my_settings = openmc.Settings()
        my_settings.source = [my_source]

    Args:
        major_radius: Plasma major radius (cm)
        minor_radius: Plasma minor radius (cm)
        elongation: Plasma elongation (dimensionless)
        triangularity: Plasma triangularity (dimensionless)
        mode: Confinement mode ("L", "H", "A")
        ion_density_centre: Ion density at the plasma centre (m-3)
        ion_density_peaking_factor: Ion density peaking factor
            (dimensionless, referred in [1] as ion density exponent)
        ion_density_pedestal: Ion density at pedestal (m-3)
        ion_density_separatrix: Ion density at separatrix (m-3)
        ion_temperature_centre: Ion temperature at the plasma
            centre (eV)
        ion_temperature_peaking_factor: Ion temperature peaking
            factor (dimensionless, referred in [1] as ion temperature
            exponent alpha_T)
        ion_temperature_beta: Ion temperature beta exponent
            (dimensionless, referred in [1] as ion temperature
            exponent beta_T)
        ion_temperature_pedestal: Ion temperature at pedestal (eV)
        ion_temperature_separatrix: Ion temperature at separatrix
            (eV)
        pedestal_radius: Minor radius at pedestal (cm)
        shafranov_factor: Shafranov factor (cm, referred in [1] as
            esh) also known as outward radial displacement of magnetic
            surfaces. From 0 to less than half of the minor radius.
        start_angle: The toroidal angle at which the plasma starts, in
            radians. Must be between -2*pi and 2*pi.
        rotation_angle: The toroidal extent of the plasma, in radians. Must
            be a non-zero value between -2*pi and 2*pi. A negative value
            extends the plasma in the opposite direction from start_angle.
        fuel: Isotopes as keys and atom fractions as values
        vertical_shift: Height of the plasma centre above Z = 0 (cm)

    Returns:
        A TokamakSource containing the openmc.TokamakSource, plasma volume in
        m^3, and total fusion power in MW. The strength of the source is the
        neutron emission rate of the plasma in neutrons per second, which can
        be used to normalise tallies.
    """
    if not hasattr(openmc, "TokamakSource"):
        raise RuntimeError(
            "tokamak_source needs openmc.TokamakSource, which is in OpenMC 0.16.0 "
            f"and newer. The installed version is {openmc.__version__}."
        )

    # Perform sanity checks for inputs not caught by properties
    cv.check_type("major_radius", major_radius, (int, float))
    cv.check_type("minor_radius", minor_radius, (int, float))
    cv.check_type("elongation", elongation, (int, float))
    cv.check_type("triangularity", triangularity, (int, float))
    cv.check_type("ion_density_centre", ion_density_centre, (int, float))
    cv.check_type(
        "ion_density_peaking_factor", ion_density_peaking_factor, (int, float)
    )
    cv.check_type("ion_density_pedestal", ion_density_pedestal, (int, float))
    cv.check_type("ion_density_separatrix", ion_density_separatrix, (int, float))
    cv.check_less_than("minor_radius", minor_radius, major_radius)
    cv.check_less_than("pedestal_radius", pedestal_radius, minor_radius)
    cv.check_greater_than("shafranov_factor", shafranov_factor, 0.0, True)
    cv.check_less_than("shafranov_factor", shafranov_factor, 0.5 * minor_radius)
    cv.check_greater_than("major_radius", major_radius, 0)
    cv.check_greater_than("minor_radius", minor_radius, 0)
    cv.check_greater_than("elongation", elongation, 0)
    cv.check_less_than("triangularity", triangularity, 1.0, True)
    cv.check_greater_than("triangularity", triangularity, -1.0, True)
    cv.check_value("mode", mode, ["H", "L", "A"])
    cv.check_greater_than("ion_density_centre", ion_density_centre, 0)
    cv.check_greater_than("ion_density_pedestal", ion_density_pedestal, 0)
    cv.check_greater_than("ion_density_separatrix", ion_density_separatrix, 0)

    if not (
        isinstance(start_angle, (int, float))
        and not isinstance(start_angle, bool)
        and -2 * np.pi <= start_angle <= 2 * np.pi
    ):
        raise ValueError("start_angle must be a float between -2*pi and 2*pi")

    if not (
        isinstance(rotation_angle, (int, float))
        and not isinstance(rotation_angle, bool)
        and -2 * np.pi <= rotation_angle <= 2 * np.pi
        and rotation_angle != 0
    ):
        raise ValueError(
            "rotation_angle must be a non-zero float between -2*pi and 2*pi"
        )

    radii = _radial_grid(minor_radius, None if mode == "L" else pedestal_radius)
    densities = tokamak_ion_density(
        mode=mode,
        ion_density_centre=ion_density_centre,
        ion_density_peaking_factor=ion_density_peaking_factor,
        ion_density_pedestal=ion_density_pedestal,
        minor_radius=minor_radius,
        pedestal_radius=pedestal_radius,
        ion_density_separatrix=ion_density_separatrix,
        r=radii * minor_radius,
    )
    temperatures = tokamak_ion_temperature(
        r=radii * minor_radius,
        mode=mode,
        pedestal_radius=pedestal_radius,
        ion_temperature_pedestal=ion_temperature_pedestal / 1e3,
        ion_temperature_centre=ion_temperature_centre / 1e3,
        ion_temperature_beta=ion_temperature_beta,
        ion_temperature_peaking_factor=ion_temperature_peaking_factor,
        ion_temperature_separatrix=ion_temperature_separatrix / 1e3,
        minor_radius=minor_radius,
    )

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

    shape = TokamakShape(
        major_radius=major_radius,
        minor_radius=minor_radius,
        elongation=elongation,
        triangularity=triangularity,
        shafranov_factor=shafranov_factor,
        vertical_shift=vertical_shift,
    )
    plasma = PlasmaSource(
        shape,
        rho=radii,
        ion_density=densities,
        ion_temperature=temperatures,
        start_angle=start_angle,
        rotation_angle=rotation_angle,
        **fractions,
    )
    source = openmc.TokamakSource(
        major_radius=major_radius,
        minor_radius=minor_radius,
        elongation=elongation,
        triangularity=triangularity,
        shafranov_shift=shafranov_factor,
        r_over_a=radii,
        emission_density=emission,
        energy=_energy_distributions(temperatures, emission, fuel),
        phi_start=min(start_angle, start_angle + rotation_angle),
        phi_extent=abs(rotation_angle),
        n_alpha=_POLOIDAL_ANGLES,
        vertical_shift=vertical_shift,
        strength=plasma.neutron_rate,
    )
    return TokamakSource(
        source=source,
        plasma_volume=shape.volume * abs(rotation_angle) / (2 * np.pi) * 1e-6,
        fusion_power=plasma.fusion_power * 1e-6,
    )


def _profile(
    r, mode, minor_radius, pedestal_radius, pedestal, separatrix, **core
) -> NDArray:
    """A density or temperature at the minor radii r, in L mode without a pedestal"""
    if mode not in ["L", "H", "A"]:
        raise ValueError(f'Mode {mode} not in available options ["L", "H", "A"]')
    r = np.asarray(r, dtype=float)
    if np.any(r < 0):
        raise ValueError("Minor radius must not be negative")
    if mode != "L":
        core.update(
            pedestal_radius=pedestal_radius / minor_radius,
            pedestal=pedestal,
            separatrix=separatrix,
        )
    return np.asarray(plasma_profile(r / minor_radius, **core))


def tokamak_ion_density(
    mode: str,
    ion_density_centre: float,
    ion_density_peaking_factor: float,
    ion_density_pedestal: float,
    minor_radius: float,
    pedestal_radius: float,
    ion_density_separatrix: float,
    r: Union[float, NDArray],
) -> NDArray:
    """
    Computes the ion density at a given position. The ion density is
    only dependent on the minor radius.

    Args:
        mode: Confinement mode ("L", "H", "A")
        ion_density_centre: Ion density at the plasma centre (m-3)
        ion_density_peaking_factor: Ion density peaking factor
            (dimensionless, referred in [1] as ion density exponent)
        ion_density_pedestal: Ion density at pedestal (m-3)
        minor_radius: Plasma minor radius (cm)
        pedestal_radius: Minor radius at pedestal (cm)
        ion_density_separatrix: Ion density at separatrix (m-3)
        r: Local minor radius (cm)

    Returns:
        ion density (m-3)
    """

    return _profile(
        r,
        mode,
        minor_radius,
        pedestal_radius,
        centre=ion_density_centre,
        peaking_factor=ion_density_peaking_factor,
        pedestal=ion_density_pedestal,
        separatrix=ion_density_separatrix,
    )


def tokamak_ion_temperature(
    r: Union[float, NDArray],
    mode: str,
    pedestal_radius: float,
    ion_temperature_pedestal: float,
    ion_temperature_centre: float,
    ion_temperature_beta: float,
    ion_temperature_peaking_factor: float,
    ion_temperature_separatrix: float,
    minor_radius: float,
) -> NDArray:
    """
    Computes the ion temperature at a given position. The ion
    temperature is only dependent on the minor radius.

    Args:
        r: Local minor radius (cm)
        mode: Confinement mode ("L", "H", "A")
        pedestal_radius: Minor radius at pedestal (cm)
        ion_temperature_pedestal: Ion temperature at pedestal (keV)
        ion_temperature_centre: Ion temperature at the plasma
            centre (keV)
        ion_temperature_beta: Ion temperature beta exponent
            (dimensionless)
        ion_temperature_peaking_factor: Ion temperature peaking
            factor (dimensionless)
        ion_temperature_separatrix: Ion temperature at separatrix
            (keV)
        minor_radius: Plasma minor radius (cm)

    Returns:
        ion temperature (eV)
    """

    return 1e3 * _profile(
        r,
        mode,
        minor_radius,
        pedestal_radius,
        centre=ion_temperature_centre,
        peaking_factor=ion_temperature_peaking_factor,
        # The L mode profile has no beta
        beta=2.0 if mode == "L" else ion_temperature_beta,
        pedestal=ion_temperature_pedestal,
        separatrix=ion_temperature_separatrix,
    )


def tokamak_convert_a_alpha_to_R_Z(
    a: Union[float, NDArray],
    alpha: Union[float, NDArray],
    shafranov_factor: float,
    minor_radius: float,
    major_radius: float,
    triangularity: float,
    elongation: float,
) -> Tuple[NDArray, NDArray]:
    """
    Converts (r, alpha) cylindrical coordinates to (R, Z) cartesian
    coordinates.

    Args:
        a: Minor radius (cm)
        alpha: Poloidal angle (radians)
        shafranov_factor: Shafranov factor (cm)
        minor_radius: Plasma minor radius (cm)
        major_radius: Plasma major radius (cm)
        triangularity: Plasma triangularity (dimensionless)
        elongation: Plasma elongation (dimensionless)

    Returns:
        (R, Z) coordinates (cm, cm)
    """
    a = np.asarray(a)
    alpha = np.asarray(alpha)
    if np.any(a < 0):
        raise ValueError("Radius 'a' must not be negative")

    shafranov_shift = shafranov_factor * (1.0 - (a / minor_radius) ** 2)
    R = (
        major_radius
        + a * np.cos(alpha + (triangularity * np.sin(alpha)))
        + shafranov_shift
    )
    Z = elongation * a * np.sin(alpha)
    return (R, Z)


def tokamak_neutron_source_density(
    ion_density: Union[float, NDArray],
    ion_temperature: Union[float, NDArray],
    reaction: str,
) -> NDArray:
    """
    Computes the neutron source density given ion density and ion
    temperature. T+T gives two neutrons per reaction, D+T and D+D give one.

    Args:
        ion_density: Product of the densities of the two reacting ions (m-6),
            halved if they are the same isotope, e.g. 0.5 * n_D**2 for 'DD'
            and n_D * n_T for 'DT'
        ion_temperature: Ion temperature (eV)
        reaction: The fusion reaction to consider, one of 'DD', 'DT' or 'TT'

    Returns:
        Neutron source density (neutron/s/m3)
    """

    reaction_rate = tokamak_reaction_rate(ion_density, ion_temperature, reaction)
    return reaction_rate * neutrons_per_reaction(_REACTION_BRANCHES[reaction])


def tokamak_reaction_rate(
    ion_density: Union[float, NDArray],
    ion_temperature: Union[float, NDArray],
    reaction: str,
) -> NDArray:
    """Compute the fusion reaction rate density for a reaction.

    Args:
        ion_density: Product of the densities of the two reacting ions (m-6),
            halved if they are the same isotope.
        ion_temperature: Ion temperature (eV).
        reaction: Fusion reaction, one of ``"DD"``, ``"DT"``, or ``"TT"``.

    Returns:
        Fusion reaction rate density (reactions/s/m3).
    """
    try:
        branch = _REACTION_BRANCHES[reaction]
    except KeyError as exc:
        raise ValueError(
            f'Reaction {reaction} not in available options ["DD", "DT", "TT"]'
        ) from exc

    return np.asarray(ion_density) * reactivity(ion_temperature, reaction=branch)
