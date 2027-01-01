import numpy as np
import openmc
import pytest
from fusion_neutron_utils import PlasmaSource

from openmc_plasma_source import (
    StellaratorShape,
    rotating_ellipse,
    stellarator_source,
    tokamak_source,
)
from openmc_plasma_source.plasma import profile, radial_grid
from openmc_plasma_source.stellarator_source import _helical_modes

from .sampling import assert_mean, sample

needs_stellarator_source = pytest.mark.skipif(
    not hasattr(openmc, "StellaratorSource"),
    reason="needs a version of OpenMC with StellaratorSource",
)

PROFILES = {
    "mode": "H",
    "ion_density_centre": 1.09e20,
    "ion_density_peaking_factor": 1,
    "ion_density_pedestal": 1.09e20,
    "ion_density_separatrix": 3e19,
    "ion_temperature_centre": 45.9e3,
    "ion_temperature_peaking_factor": 8.06,
    "ion_temperature_beta": 6,
    "ion_temperature_pedestal": 6.09e3,
    "ion_temperature_separatrix": 0.1e3,
}
# Flat density and temperature, so that the emission is uniform
UNIFORM = {
    **PROFILES,
    "mode": "L",
    "ion_density_peaking_factor": 0,
    "ion_temperature_centre": 20e3,
    "ion_temperature_peaking_factor": 0,
}
ELLIPSE = rotating_ellipse(1000, 150, elongation=2, num_field_periods=5)
# Every combination of cos and sin, so without stellarator symmetry, and with a term
# of second order in rho that moves the axis
ASYMMETRIC = StellaratorShape(
    3,
    r_modes=[(0, 0, 0), (0, 0, 1), (0, 0, -1), (1, 1, 0), (1, 1, 1), (1, -1, -1)]
    + [(1, -1, 1), (1, 1, -1), (2, 0, 0), (2, 2, 0)],
    r_lmn=[800, 30, 12, 150, 20, 25, 8, -6, 10, 7],
    z_modes=[(0, 0, -1), (0, 0, 1), (1, -1, 0), (1, 1, -1), (1, -1, 1), (1, 1, 0)]
    + [(1, 1, 1), (1, -1, -1), (2, -2, 0)],
    z_lmn=[-25, 9, 170, 22, -18, 5, 4, -7, 6],
)


def _product_series(modes, coefficients, num_field_periods, theta, phi):
    """Sum of coefficient times cos or sin of m theta and n N phi"""
    total = np.zeros(np.broadcast(theta, phi).shape)
    for (m, n), coefficient in zip(modes, coefficients):
        poloidal = np.cos(m * theta) if m >= 0 else np.sin(-m * theta)
        angle = abs(n) * num_field_periods * phi
        total += coefficient * poloidal * (np.cos(angle) if n >= 0 else np.sin(angle))
    return total


def test_rotating_ellipse():
    """The ellipse has the half axes that were asked for, lies flat at phi = 0 and is
    upright half a field period on"""
    assert ELLIPSE.volume == pytest.approx(2 * np.pi**2 * 1000 * 150**2)
    theta = np.linspace(0, 2 * np.pi, 721)
    r_modes, r_mn, z_modes, z_mn = ELLIPSE.surface_modes(1.0)
    long, short = 150 * 2**0.5, 150 / 2**0.5
    for phi, half_width, half_height in [(0, long, short), (np.pi / 5, short, long)]:
        r = _product_series(r_modes, r_mn, 5, theta, phi)
        z = _product_series(z_modes, z_mn, 5, theta, phi)
        assert np.ptp(r) / 2 == pytest.approx(half_width, rel=1e-4)
        assert np.ptp(z) / 2 == pytest.approx(half_height, rel=1e-4)
        assert np.mean(r[:-1]) == pytest.approx(1000)


@pytest.mark.parametrize("bad", [{"minor_radius": 0}, {"elongation": 0.9}])
def test_bad_rotating_ellipse(bad):
    arguments = {"major_radius": 1000, "minor_radius": 150, "elongation": 2}
    with pytest.raises(ValueError):
        rotating_ellipse(**{**arguments, **bad}, num_field_periods=5)


@pytest.mark.parametrize("m", [0, 1, -1, 3, -3])
@pytest.mark.parametrize("n", [0, 1, -1, 2, -2])
def test_helical_modes(m, n):
    """The series in one angle is the same function as the product it is from"""
    rng = np.random.default_rng(1)
    theta, phi = rng.uniform(0, 2 * np.pi, (2, 50))
    expected = _product_series([(m, n)], [1.7], 4, theta, phi)
    total = np.zeros(50)
    for (poloidal, toroidal), (cos, sin) in _helical_modes(
        np.array([(m, n)]), np.array([[1.7]])
    ).items():
        angle = poloidal * theta - toroidal * 4 * phi
        total += cos[0] * np.cos(angle) + sin[0] * np.sin(angle)
    np.testing.assert_allclose(total, expected, atol=1e-12)


def test_old_openmc(monkeypatch):
    """An OpenMC without StellaratorSource gives an error that says what is needed"""
    monkeypatch.delattr(openmc, "StellaratorSource", raising=False)
    with pytest.raises(RuntimeError, match="OpenMC 0.16.1"):
        stellarator_source(ELLIPSE, **PROFILES, pedestal_rho=0.8)


@needs_stellarator_source
@pytest.mark.parametrize("shape", [ELLIPSE, ASYMMETRIC])
def test_positions_match_boundary_integrals(shape):
    """Uniform emission, checked against the boundary alone.

    Green's theorem turns the integrals over each poloidal plane into loops over the
    boundary, as in the same test of tokamak_source.
    """
    periods = shape.num_field_periods
    theta, phi = np.meshgrid(
        np.linspace(0, 2 * np.pi, 400, endpoint=False),
        np.linspace(0, 2 * np.pi / periods, 90, endpoint=False),
    )
    r_modes, r_mn, z_modes, z_mn = shape.surface_modes(1.0)
    r = _product_series(r_modes, r_mn, periods, theta, phi)
    z = _product_series(z_modes, z_mn, periods, theta, phi)
    step = 1e-5
    dz = (
        _product_series(z_modes, z_mn, periods, theta + step, phi)
        - _product_series(z_modes, z_mn, periods, theta - step, phi)
    ) / (2 * step)
    volume = np.mean(r**2 / 2 * dz)

    make_source = stellarator_source(shape, **UNIFORM, pedestal_rho=0.8)
    assert make_source.plasma_volume == pytest.approx(
        volume * (2 * np.pi) ** 2 * 1e-6, rel=1e-6
    )
    sampled_r, sampled_z, sampled_phi, _ = sample(make_source.source)
    assert_mean(sampled_r, np.mean(r**3 / 3 * dz) / volume)
    assert_mean(sampled_z, np.mean(r**2 / 2 * z * dz) / volume)
    assert_mean(sampled_z**2, np.mean(r**2 / 2 * z**2 * dz) / volume)
    # The plasma turns with phi in the direction that it should
    for turn in (np.cos, np.sin):
        weight = turn(periods * phi)
        assert_mean(
            sampled_r * turn(periods * sampled_phi),
            np.mean(r**3 / 3 * dz * weight) / volume,
        )
        assert_mean(
            sampled_z * turn(periods * sampled_phi),
            np.mean(r**2 / 2 * z * dz * weight) / volume,
        )


@needs_stellarator_source
@pytest.mark.parametrize("shape", [ELLIPSE, ASYMMETRIC])
def test_neutrons_match_fusion_neutron_utils(shape):
    """A peaked plasma sampled by OpenMC and by fusion_neutron_utils"""
    rho = radial_grid(0.8)
    density = profile(rho, "H", 0.8, 1.09e20, 1, 1.09e20, 3e19)
    temperature = profile(rho, "H", 0.8, 45.9e3, 8.06, 6.09e3, 0.1e3, beta=6)
    plasma = PlasmaSource(shape, rho, density, temperature)
    positions, energies = plasma.sample(2_000_000)
    r = np.hypot(positions[:, 0], positions[:, 1])
    z = positions[:, 2]

    make_source = stellarator_source(shape, **PROFILES, pedestal_rho=0.8)
    assert make_source.source.strength == pytest.approx(plasma.neutron_rate)
    assert make_source.fusion_power == pytest.approx(plasma.fusion_power * 1e-6)
    sampled_r, sampled_z, _, sampled_energies = sample(make_source.source)
    assert_mean(sampled_r, r.mean())
    assert_mean(sampled_r**2, np.mean(r**2))
    assert_mean(sampled_z, z.mean())
    assert_mean(sampled_z**2, np.mean(z**2))
    assert_mean(sampled_energies, energies.mean())
    assert_mean(sampled_energies > 11e6, np.mean(energies > 11e6))


@needs_stellarator_source
def test_a_torus_is_a_tokamak():
    """A circular torus gives the same neutrons as tokamak_source"""
    torus = StellaratorShape(1, [(0, 0, 0), (1, 1, 0)], [906, 290], [(1, -1, 0)], [290])
    stellarator = stellarator_source(torus, **PROFILES, pedestal_rho=0.8)
    tokamak = tokamak_source(
        major_radius=906,
        minor_radius=290,
        elongation=1,
        triangularity=0,
        shafranov_factor=0,
        pedestal_radius=0.8 * 290,
        **PROFILES,
    )
    assert stellarator.plasma_volume == pytest.approx(tokamak.plasma_volume)
    assert stellarator.fusion_power == pytest.approx(tokamak.fusion_power)
    assert stellarator.source.strength == pytest.approx(tokamak.source.strength)
    np.testing.assert_allclose(
        stellarator.source.emission_density, tokamak.source.emission_density
    )
    assert stellarator.source.rmns is None


@needs_stellarator_source
def test_bad_arguments():
    with pytest.raises(TypeError, match="shape"):
        stellarator_source("torus", **PROFILES, pedestal_rho=0.8)
    with pytest.raises(ValueError, match="mode"):
        stellarator_source(ELLIPSE, **{**PROFILES, "mode": "X"}, pedestal_rho=0.8)
    with pytest.raises(ValueError, match="pedestal_radius"):
        stellarator_source(ELLIPSE, **PROFILES, pedestal_rho=1.2)
    with pytest.raises(ValueError, match="too low"):
        cold = {**UNIFORM, "ion_temperature_centre": 1e-3}
        stellarator_source(ELLIPSE, **cold, pedestal_rho=0.8)
