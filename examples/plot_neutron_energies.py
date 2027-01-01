"""The neutron energies of a plasma, and why they are not a single Gaussian."""

import matplotlib.pyplot as plt
import numpy as np
from fusion_neutron_utils import neutron_energy_mean_and_std_dev
from openmc.stats import Mixture, Normal, Tabular

from openmc_plasma_source import get_neutron_energy_distribution

ion_temperature = 20e3  # eV
fuel = {"D": 0.5, "T": 0.5}


def gaussian(energies, mean, std_dev):
    z = (energies - mean) / std_dev
    return np.exp(-(z**2) / 2) / (std_dev * np.sqrt(2 * np.pi))


def density(distribution, energies):
    """Probability density (1/eV) of an OpenMC energy distribution"""
    if isinstance(distribution, Normal):
        return gaussian(energies, distribution.mean_value, distribution.std_dev)
    if isinstance(distribution, Tabular):
        return np.interp(energies, distribution.x, distribution.p, left=0, right=0)
    assert isinstance(distribution, Mixture)
    return sum(
        probability * density(part, energies)
        for probability, part in zip(
            distribution.probability, distribution.distribution
        )
    )


energies = np.linspace(0.01e6, 17e6, 4000)
plasma = density(get_neutron_energy_distribution(ion_temperature, fuel), energies)
mean, std_dev = neutron_energy_mean_and_std_dev(ion_temperature, reaction="D+T=n+a")
one_gaussian = gaussian(energies, mean, std_dev)

fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
left.semilogy(energies / 1e6, plasma * 1e6, label="openmc-plasma-source")
left.semilogy(energies / 1e6, one_gaussian * 1e6, "--", label="D-T Gaussian")
left.set(
    xlim=(0, 17),
    ylim=(1e-5, 20),
    xlabel="Neutron energy (MeV)",
    ylabel="Neutrons per MeV",
    title="D-D and T-T neutrons are not in a D-T peak",
)
left.annotate("D-D", (2.5, 0.03), ha="center")
left.annotate("T-T", (6.5, 0.003), ha="center")
left.annotate("D-T", (14.1, 1.5), ha="center")
left.legend(loc="upper left")

z = np.linspace(-4.5, 4.5, 400)
energies = mean + z * std_dev
pure_dt = density(get_neutron_energy_distribution(ion_temperature, fuel), energies)
share = pure_dt.sum() * (energies[1] - energies[0])  # D-T part of all the neutrons
ratio = pure_dt / share / gaussian(energies, mean, std_dev)
right.plot(energies / 1e6, ratio)
right.axhline(1, color="C1", linestyle="--")
right.set(
    xlabel="Neutron energy (MeV)",
    ylabel="D-T peak / Gaussian",
    title="The D-T peak is lopsided",
)
fig.savefig("neutron_energies.png", dpi=130)
print("written neutron_energies.png")
