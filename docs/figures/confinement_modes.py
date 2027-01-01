"""The ion temperature in each confinement mode"""

import numpy as np
from style import BLUE, GREEN, INK, ORANGE, label, plt

from openmc_plasma_source import tokamak_ion_density, tokamak_ion_temperature

r = np.linspace(0, 200, 401)
size = dict(minor_radius=200, pedestal_radius=160)
fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 3.6))
for mode, colour, beta in (("L", ORANGE, 2), ("H", BLUE, 6), ("A", GREEN, 2)):
    temperature = tokamak_ion_temperature(
        r,
        mode=mode,
        ion_temperature_centre=25,
        ion_temperature_peaking_factor=1.5 if mode == "L" else 3,
        ion_temperature_beta=beta,
        ion_temperature_pedestal=5,
        ion_temperature_separatrix=0.1,
        **size,
    )
    density = tokamak_ion_density(
        mode=mode,
        ion_density_centre=1.1e20,
        ion_density_peaking_factor=0.5,
        ion_density_pedestal=0.9e20,
        ion_density_separatrix=3e19,
        r=r,
        **size,
    )
    left.plot(r / 200, density / 1e20, color=colour)
    right.plot(r / 200, temperature / 1e3, color=colour, label=f"{mode} mode")
left.set(xlim=(0, 1), ylim=(0, 1.2), ylabel=r"Ion density ($10^{20}$ m$^{-3}$)")
right.set(xlim=(0, 1), ylim=(0, 27), ylabel="Ion temperature (keV)")
for axes in (left, right):
    axes.set_xlabel("Minor radius / that of the plasma")
    axes.axvline(0.8, color=INK, linewidth=1, linestyle=":")
label(left, "H and A", (0.84, 0.86))
label(left, "L", (0.62, 0.7))
label(left, "pedestal", (0.79, 0.08), ha="right")
right.legend(loc="upper right")
plt.show()
