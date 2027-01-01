"""The D+T peak at different radii of one plasma"""

import numpy as np
from style import TOKAMAK, density, label, plt

from openmc_plasma_source import tokamak_source

source = tokamak_source(**TOKAMAK).source
rho = np.asarray(source.r_over_a)
energies = np.linspace(12.3e6, 16e6, 700)

fig, axes = plt.subplots(figsize=(8, 3.8))
# one hue, from the hot centre to the cold edge
for radius, colour, ion_temperature, xy in (
    (0.0, "#0d366b", 45.9, (14.72, 0.45)),
    (0.5, "#2a78d6", None, (14.42, 1.0)),
    (0.8, "#86b6ef", 6.09, (14.2, 1.9)),
):
    i = np.argmin(abs(rho - radius))
    axes.plot(energies / 1e6, density(source.energy[i], energies) * 1e6, color=colour)
    where = {0.0: "centre", 0.5: "halfway to the edge", 0.8: "pedestal"}[radius]
    label(axes, where + (f", {ion_temperature} keV" if ion_temperature else ""), xy)
axes.set(xlim=(12.3, 16), ylim=(0, None))
axes.set(xlabel="Neutron energy (MeV)", ylabel="Share of the neutrons per MeV")
plt.show()
