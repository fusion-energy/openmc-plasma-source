from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from numpy.typing import NDArray
import openmc
import openmc.checkvalue as cv
from fusion_neutron_utils import PlasmaSource, StellaratorShape

from .plasma import plasma_tables, require_openmc


@dataclass
class StellaratorSource:
    """
    What stellarator_source returns

    Attributes:
        source: The source for the settings of an OpenMC model
        plasma_volume: Volume of the plasma (m3)
        fusion_power: Fusion power of the plasma (MW)
        plasma: The plasma in fusion_neutron_utils, for plasma_file_source. It also
            has the neutrons per second of each reaction, in neutron_rates.
    """

    source: "openmc.StellaratorSource"
    plasma_volume: float
    fusion_power: float
    plasma: PlasmaSource


def rotating_ellipse(
    major_radius: float,
    minor_radius: float,
    elongation: float,
    num_field_periods: int,
) -> StellaratorShape:
    """
    The shape of a simple stellarator plasma: an ellipse that makes half a turn
    around a circular axis in each field period.

    Args:
        major_radius: Major radius of the plasma (cm)
        minor_radius: Mean minor radius of the plasma, the square root of the
            product of the two half axes of the ellipse (cm)
        elongation: Long axis of the ellipse over its short axis
        num_field_periods: Number of field periods

    Returns:
        The shape for stellarator_source
    """
    cv.check_greater_than("minor_radius", minor_radius, 0.0)
    cv.check_greater_than("elongation", elongation, 1.0, True)
    # Half axes circle + ellipse and circle - ellipse
    circle = minor_radius * (elongation**0.5 + elongation**-0.5) / 2
    ellipse = minor_radius * (elongation**0.5 - elongation**-0.5) / 2
    return StellaratorShape(
        num_field_periods,
        # R = R0 + circle rho cos(theta) + ellipse rho cos(theta - N phi)
        r_modes=[(0, 0, 0), (1, 1, 0), (1, 1, 1), (1, -1, -1)],
        r_lmn=[major_radius, circle, ellipse, ellipse],
        # Z = circle rho sin(theta) - ellipse rho sin(theta - N phi)
        z_modes=[(1, -1, 0), (1, -1, 1), (1, 1, -1)],
        z_lmn=[circle, -ellipse, ellipse],
    )


def _helical_modes(
    modes: NDArray, coefficients: NDArray
) -> Dict[Tuple[int, int], NDArray]:
    """Turns a series in products of cos or sin of m theta and of n N phi, where
    negative m and n are for sin, into one in cos and sin of m theta - n N phi.

    Args:
        modes: The m and n of each term, one row per term
        coefficients: One row per flux surface and one column per term

    Returns:
        The coefficients of the cos and the sin at each flux surface, for each (m, n)
    """
    series: Dict[Tuple[int, int], NDArray] = {}
    for (m, n), values in zip(modes.tolist(), coefficients.T):
        # One term is half of the sum or of the difference of two angles
        sin = int((m < 0) != (n < 0))
        first = -0.5 if m >= 0 and n < 0 else 0.5
        second = -0.5 if m < 0 and n < 0 else 0.5
        for toroidal, factor in ((abs(n), first), (-abs(n), second)):
            term = series.setdefault((abs(m), toroidal), np.zeros((2, len(values))))
            term[sin] += factor * values
    return series


def stellarator_source(
    shape: StellaratorShape,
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
    pedestal_rho: float,
    fuel: Dict[str, float] = {"D": 0.5, "T": 0.5},
) -> StellaratorSource:
    """
    Creates an openmc.StellaratorSource, which needs OpenMC 0.16.1 or newer.

    OpenMC samples positions along the flux surfaces of the plasma. The neutron
    emission density and the energy distribution of the neutrons at 201 values of
    rho, the square root of the normalised toroidal flux, are calculated here from
    the ion density, ion temperature and fuel with fusion_neutron_utils. The
    profiles are those of tokamak_source, with rho for the minor radius over that of
    the plasma.

    For example::

        shape = rotating_ellipse(1000, 150, elongation=2, num_field_periods=5)
        make_source = stellarator_source(shape, **plasma_prms)
        my_settings = openmc.Settings()
        my_settings.source = [make_source.source]

    Args:
        shape: The shape of the plasma, from rotating_ellipse, from shape_from_vmec
            or shape_from_desc for the file of an equilibrium, or from
            StellaratorShape for Fourier-Zernike coefficients
        mode: Confinement mode ("L", "H", "A")
        ion_density_centre: Ion density at the plasma centre (m-3)
        ion_density_peaking_factor: Ion density peaking factor (dimensionless)
        ion_density_pedestal: Ion density at pedestal (m-3)
        ion_density_separatrix: Ion density at the plasma boundary (m-3)
        ion_temperature_centre: Ion temperature at the plasma centre (eV)
        ion_temperature_peaking_factor: Ion temperature peaking factor
            (dimensionless)
        ion_temperature_beta: Ion temperature beta exponent (dimensionless)
        ion_temperature_pedestal: Ion temperature at pedestal (eV)
        ion_temperature_separatrix: Ion temperature at the plasma boundary (eV)
        pedestal_rho: rho of the pedestal, between 0 and 1
        fuel: Isotopes as keys and atom fractions as values

    Returns:
        A StellaratorSource containing the openmc.StellaratorSource, plasma volume in
        m^3, and total fusion power in MW. The strength of the source is the
        neutron emission rate of the plasma in neutrons per second. OpenMC multiplies
        its tallies by it, so they are per second. Its plasma is for
        plasma_file_source.
    """
    require_openmc("StellaratorSource", "0.16.1")
    cv.check_type("shape", shape, StellaratorShape)
    cv.check_value("mode", mode, ["H", "L", "A"])

    tables = plasma_tables(
        shape,
        mode,
        pedestal_rho,
        ion_density={
            "centre": ion_density_centre,
            "peaking_factor": ion_density_peaking_factor,
            "pedestal": ion_density_pedestal,
            "separatrix": ion_density_separatrix,
        },
        ion_temperature={
            "centre": ion_temperature_centre,
            "peaking_factor": ion_temperature_peaking_factor,
            "beta": ion_temperature_beta,
            "pedestal": ion_temperature_pedestal,
            "separatrix": ion_temperature_separatrix,
        },
        fuel=fuel,
    )

    surfaces = [shape.surface_modes(rho) for rho in tables.rho]
    r_modes, _, z_modes, _ = surfaces[0]
    r_series = _helical_modes(r_modes, np.array([surface[1] for surface in surfaces]))
    z_series = _helical_modes(z_modes, np.array([surface[3] for surface in surfaces]))
    modes = sorted(r_series.keys() | z_series.keys())
    zero = np.zeros((2, len(tables.rho)))
    # Indexed by cos or sin, flux surface and mode
    r_coefficients = np.stack([r_series.get(mode, zero) for mode in modes], axis=-1)
    z_coefficients = np.stack([z_series.get(mode, zero) for mode in modes], axis=-1)
    # OpenMC has the sin terms of R and the cos terms of Z as an option, for a plasma
    # without stellarator symmetry
    asymmetric = {}
    if np.any(r_coefficients[1]) or np.any(z_coefficients[0]):
        asymmetric = {"rmns": r_coefficients[1], "zmnc": z_coefficients[0]}

    source = openmc.StellaratorSource(
        rho=tables.rho,
        emission_density=tables.emission,
        mode_m=[m for m, _ in modes],
        mode_n=[n for _, n in modes],
        rmnc=r_coefficients[0],
        zmns=z_coefficients[1],
        energy=tables.energies,
        num_field_periods=shape.num_field_periods,
        strength=tables.plasma.neutron_rate,
        **asymmetric,
    )
    return StellaratorSource(
        source=source,
        plasma_volume=shape.volume * 1e-6,
        fusion_power=tables.plasma.fusion_power * 1e-6,
        plasma=tables.plasma,
    )
