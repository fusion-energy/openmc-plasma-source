import NeSST as nst
import numpy as np
import pytest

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
    return dist.distribution[2]


@pytest.mark.parametrize("fuel", [{"T": 1.0}, {"T": 0.5, "D": 0.5}])
@pytest.mark.parametrize("temperature", [2e3, 1e4, 5e4])
def test_tt_spectrum_resolved(temperature, fuel):
    """The tabulated T+T spectrum starts above 0 and follows the NeSST spectrum"""
    tt = _tt_tabular(temperature, fuel)
    assert tt.x[0] > 0.0
    energies = np.linspace(tt.x[0], tt.x[-1], 200001)
    reference = nst.dNdE_TT(energies, temperature)
    scale = tt.p.max() / reference.max()
    error = np.abs(np.interp(energies, tt.x, tt.p) / scale - reference)
    assert error.max() < 5e-3 * reference.max()


def test_d_only_fuel_does_not_build_tt_grid(monkeypatch):
    """The T+T energy grid is slow to build and D-only fuel has no use for it"""

    def fail(*args, **kwargs):
        raise AssertionError("_tt_energy_grid called for D-only fuel")

    monkeypatch.setattr("openmc_plasma_source.fuel_types._tt_energy_grid", fail)
    get_neutron_energy_distribution(1e4, {"D": 1.0})


@pytest.mark.parametrize(
    "temperature, observed",
    [
        (200.0, 2.981e-1),
        (1e3, 5.592e-3),
        (2e3, 1.765e-3),
        (1e4, 1.390e-4),
        (1.1e4, 1.317e-4),
        (4.59e4, 2.720e-6),
        (5e4, 6.515e-5),
    ],
)
def test_tt_grid_binning_effect(monkeypatch, temperature, observed):
    """Compares the T+T spectrum on the grid shared by a temperature bin with
    the one on a grid built for the exact temperature. The values are the
    largest differences observed, as a fraction of the peak, when the binning
    was added. They record behaviour and are not a physics tolerance."""
    binned = get_neutron_energy_distribution(temperature, {"T": 1.0})
    monkeypatch.setattr(
        "openmc_plasma_source.fuel_types._round_ion_temperature", lambda t: t
    )
    exact = get_neutron_energy_distribution(temperature, {"T": 1.0})

    energies = np.union1d(binned.x, exact.x)
    difference = np.interp(energies, binned.x, binned.p) - np.interp(
        energies, exact.x, exact.p
    )
    assert np.abs(difference).max() / exact.p.max() < 1.25 * observed
