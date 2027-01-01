import NeSST as nst
import numpy as np
import pytest
import scipy.constants as sc
from fusion_neutron_utils import (
    neutron_energy_mean_and_std_dev,
    neutron_energy_spectrum,
)
from NeSST.spectral_model import reac_DD, reac_DT, reac_TT

from openmc_plasma_source import (
    get_neutron_energy_distribution,
    get_reactions_from_fuel,
)


@pytest.mark.parametrize(
    "temperature, fuel",
    [
        (2e3, {"D": 1.0}),
        (2e3, {"T": 1.0}),
        (2e3, {"T": 0.5, "D": 0.5}),
        (2e3, {"T": 0.2, "D": 0.8}),
        (2e3, {"D": 1.0, "T": 0.0}),
        (2e3, {"D": 0.0, "T": 1.0}),
    ],
)
def test_fuel_with_correct_inputs(temperature, fuel):
    # Should accept any non-zero positive inputs to either variable
    get_neutron_energy_distribution(temperature, fuel)


@pytest.mark.parametrize(
    "temperature, fuel",
    [
        (2e3, {"D": 1.1}),
        (2e3, {"T": 0.9}),
        (2e3, {"T": -0.5, "D": 0.5}),
        (2e3, {"T": -0.2, "D": -0.8}),
    ],
)
def test_fuel_with_bad_inputs(temperature, fuel):
    # Should reject any negative numbers and zeros.
    with pytest.raises(ValueError):
        get_neutron_energy_distribution(temperature, fuel)


@pytest.mark.parametrize(
    "temperature, fuel",
    [
        (2e3, {"DD": 1.1}),
        (2e3, {"DT": 0.9}),
        (2e3, {"He3": -0.5, "D": 0.5}),
        (2e3, {1: -0.2, "D": -0.8}),
    ],
)
def test_fuel_with_incorrect_isotopese(temperature, fuel):
    # Should reject anything which is not 'D' or 'T'.
    with pytest.raises(ValueError):
        get_neutron_energy_distribution(temperature, fuel)


@pytest.mark.parametrize(
    "fuel, expected_output",
    [
        ({"D": 1.0}, ["DD"]),
        ({"T": 1.0}, ["TT"]),
        ({"D": 1.0, "T": 0.0}, ["DD"]),
        ({"D": 0.0, "T": 1.0}, ["TT"]),
        ({"T": 0.5, "D": 0.5}, ["DT", "DD", "TT"]),
        ({"D": 0.2, "T": 0.8}, ["DT", "DD", "TT"]),
        ({"coucou": 0.2}, None),
    ],
)
def test_get_reactions_from_fuel(fuel, expected_output):
    """Test the get_reactions_from_fuel function"""
    if expected_output is None:
        with pytest.raises(ValueError, match=f"{fuel}"):
            get_reactions_from_fuel(fuel)
    else:
        assert get_reactions_from_fuel(fuel) == expected_output


@pytest.mark.parametrize(
    "fuel, message",
    [
        ({"T": -0.5, "D": 1.5}, r'must be above 0, "T" is -0.5'),
        ({"D": 1.5, "T": -0.5}, r'must be below 1, "D" is 1.5'),
    ],
)
def test_fuel_value_error_reports_the_value(fuel, message):
    """The error for an out of range fuel fraction names the key and the value"""
    with pytest.raises(ValueError, match=message):
        get_neutron_energy_distribution(20e3, fuel)


def _tt_tabular(temperature, fuel):
    dist = get_neutron_energy_distribution(temperature, fuel)
    if fuel == {"T": 1.0}:
        return dist
    return dist.distribution[-1]


@pytest.mark.parametrize("fuel", [{"T": 1.0}, {"T": 0.5, "D": 0.5}])
@pytest.mark.parametrize(
    "temperature",
    [2e2, 1e3, 2e3, 9.87e3, 1e4, 5e4],  # 9.87e3 is the edge of a bin of the cached grid
)
def test_tt_spectrum_resolved(temperature, fuel):
    """The tabulated T+T spectrum starts above 0 and follows the exact spectrum"""
    tt = _tt_tabular(temperature, fuel)
    assert tt.x[0] > 0.0
    energies = np.linspace(tt.x[0], tt.x[-1], 200001)
    reference = np.array(neutron_energy_spectrum(energies, temperature))
    error = np.abs(np.interp(energies, tt.x, tt.p) - reference)
    assert error.max() < 1.5e-3 * reference.max()


@pytest.mark.parametrize("temperature", [1e4, 5e4])
def test_tt_spectrum_matches_nesst(temperature):
    """At lower temperatures the NeSST spectrum has numerical noise below 1 MeV"""
    tt = _tt_tabular(temperature, {"T": 1.0})
    energies = np.linspace(tt.x[0], tt.x[-1], 20001)
    reference = nst.dNdE_TT(energies, temperature)
    error = np.abs(np.interp(energies, tt.x, tt.p) - reference)
    assert error.max() < 1e-2 * reference.max()


def test_d_only_fuel_does_not_build_tt_grid(monkeypatch):
    """The T+T energy grid is slow to build and D-only fuel has no use for it"""

    def fail(*args, **kwargs):
        raise AssertionError("_tt_energy_grid called for D-only fuel")

    monkeypatch.setattr("openmc_plasma_source.fuel_types._tt_energy_grid", fail)
    get_neutron_energy_distribution(1e4, {"D": 1.0})


@pytest.mark.parametrize("temperature", [1e3, 1e4, 5e4])
@pytest.mark.parametrize("tritium_fraction", [0.1, 0.5, 0.95])
def test_mixture_weights_match_neutron_yields(temperature, tritium_fraction):
    """The DD, DT and TT spectra are sampled in proportion to their neutron yields"""
    f_D, f_T = 1 - tritium_fraction, tritium_fraction
    mixture = get_neutron_energy_distribution(temperature, {"D": f_D, "T": f_T})

    # OpenMC multiplies each probability by the integral of its distribution
    weights = np.array(
        [p * d.integral() for p, d in zip(mixture.probability, mixture.distribution)]
    )
    # Two Gaussians for D+D, two for D+T and one table for T+T
    weights = np.array([weights[:2].sum(), weights[2:4].sum(), weights[4]])
    yields = np.array(
        [
            0.5 * f_D**2 * reac_DD(temperature),
            f_D * f_T * reac_DT(temperature),
            2 * 0.5 * f_T**2 * reac_TT(temperature),  # two neutrons per reaction
        ]
    )
    assert weights / weights.sum() == pytest.approx(yields / yields.sum(), rel=1e-3)


def test_tt_share_has_no_step_at_low_temperature():
    """The T+T reactivity table starts at 100 eV, below that it is extrapolated"""
    fuel = {"D": 0.001, "T": 0.999}
    shares = [
        get_neutron_energy_distribution(temperature, fuel).probability[-1]
        for temperature in (99.0, 101.0)
    ]
    assert shares[0] > 0.3
    assert shares[0] == pytest.approx(shares[1], rel=0.05)


@pytest.mark.parametrize(
    "index, reactants, recoil",
    [
        (0, ("deuteron", "deuteron"), "helion"),
        (2, ("deuteron", "triton"), "alpha particle"),
    ],
)
def test_neutron_energy_at_low_temperature(index, reactants, recoil):
    """The mean tends to the energy from relativistic two body kinematics"""

    def mass(name):
        return sc.value(f"{name} mass energy equivalent in MeV") * 1e6

    total, neutron = sum(mass(name) for name in reactants), mass("neutron")
    expected = (total**2 + neutron**2 - mass(recoil) ** 2) / (2 * total) - neutron
    mixture = get_neutron_energy_distribution(1.0, {"D": 0.5, "T": 0.5})
    mean = np.mean([d.mean_value for d in mixture.distribution[index : index + 2]])
    # the thermal shift at 1 eV is about 50 eV
    assert mean == pytest.approx(expected, abs=100)


@pytest.mark.parametrize("temperature", [1e2, 2e3, 2e4, 5e4])
@pytest.mark.parametrize(
    "fuel, part, reaction",
    [
        ({"D": 0.5, "T": 0.5}, slice(2, 4), "D+T=n+a"),
        ({"D": 0.5, "T": 0.5}, slice(0, 2), "D+D=n+He3"),
        ({"D": 1.0}, slice(0, 2), "D+D=n+He3"),
    ],
)
def test_peaks_are_lopsided(temperature, fuel, part, reaction):
    """The two Gaussians of a peak have its shape, which one Gaussian does not"""
    mixture = get_neutron_energy_distribution(temperature, fuel)
    weights = mixture.probability[part]
    assert weights[0] == pytest.approx(weights[1])
    mean, std_dev = neutron_energy_mean_and_std_dev(temperature, reaction=reaction)
    z = np.linspace(-8, 8, 8001)
    energies, step = mean + z * std_dev, std_dev * (z[1] - z[0])

    def gaussian(mean, std_dev):
        z = (energies - mean) / std_dev
        return np.exp(-(z**2) / 2) / (std_dev * np.sqrt(2 * np.pi))

    peak = np.mean(
        [gaussian(d.mean_value, d.std_dev) for d in mixture.distribution[part]], axis=0
    )
    exact = np.array(neutron_energy_spectrum(energies, temperature, reaction=reaction))

    def moments(density):
        return [np.sum(density * z**power) * step for power in range(5)]

    assert moments(peak) == pytest.approx(moments(exact), abs=1e-6)
    error = np.abs(peak - exact).max()
    assert error < 0.25 * np.abs(gaussian(mean, std_dev) - exact).max()
