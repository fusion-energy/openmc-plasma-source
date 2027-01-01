"""The neutron energies of different fuels at 20 keV"""

import numpy as np
from style import BLUE, GREEN, ORANGE, density, plt

from openmc_plasma_source import get_neutron_energy_distribution

energies = np.linspace(0.01e6, 17e6, 3000)
fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), sharey=True)
for ax, fuel, colour, title in (
    (axes[0], {"D": 0.5, "T": 0.5}, BLUE, "Half D, half T"),
    (axes[1], {"D": 0.05, "T": 0.95}, GREEN, "5% D, 95% T"),
    (axes[2], {"D": 1.0}, ORANGE, "Only D"),
):
    spectrum = density(get_neutron_energy_distribution(20e3, fuel), energies) * 1e6
    ax.fill_between(
        energies / 1e6, spectrum, 1e-6, color=colour, alpha=0.15, linewidth=0
    )
    ax.semilogy(energies / 1e6, spectrum, color=colour)
    ax.set(xlim=(0, 17), ylim=(1e-5, 20), xlabel="Neutron energy (MeV)", title=title)
axes[0].set_ylabel("Share of the neutrons per MeV")
plt.show()
