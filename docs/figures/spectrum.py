"""The energies of all neutrons of a tokamak plasma, and of a D+T peak alone"""

import numpy as np
from style import BLUE, MUTED, TOKAMAK, density, gaussian, label, plt

from fusion_neutron_utils import neutron_energy_mean_and_std_dev
from openmc_plasma_source import (
    tokamak_convert_a_alpha_to_R_Z,
    tokamak_ion_temperature,
    tokamak_source,
)

source = tokamak_source(**TOKAMAK).source
rho = np.asarray(source.r_over_a)
emission = np.asarray(source.emission_density)

# Volume inside each flux surface, and the neutrons between one and the next
names = (
    "shafranov_factor",
    "minor_radius",
    "major_radius",
    "triangularity",
    "elongation",
)
alpha = np.linspace(0, 2 * np.pi, 721)
R, Z = tokamak_convert_a_alpha_to_R_Z(
    rho[:, None] * TOKAMAK["minor_radius"],
    alpha,
    **{name: TOKAMAK[name] for name in names},
)
volume = np.pi * np.sum((R[:, 1:] + R[:, :-1]) ** 2 / 4 * np.diff(Z), axis=1)
neutrons = np.diff(volume) * (emission[1:] + emission[:-1]) / 2
neutrons /= neutrons.sum()

energies = np.linspace(0.01e6, 17e6, 3000)
plasma = sum(n * density(e, energies) for n, e in zip(neutrons, source.energy[1:]))
temperatures = tokamak_ion_temperature(
    rho * TOKAMAK["minor_radius"],
    **{
        name: TOKAMAK[name]
        for name in ("mode", "pedestal_radius", "minor_radius")
        + ("ion_temperature_beta", "ion_temperature_peaking_factor")
    },
    # this function takes keV
    **{
        f"ion_temperature_{name}": TOKAMAK[f"ion_temperature_{name}"] / 1e3
        for name in ("centre", "pedestal", "separatrix")
    },
)
peak = sum(
    n * gaussian(energies, *neutron_energy_mean_and_std_dev(t, reaction="D+T=n+a"))
    for n, t in zip(neutrons, temperatures[1:])
)

fig, axes = plt.subplots(figsize=(8, 4))
axes.fill_between(
    energies / 1e6, plasma * 1e6, 1e-6, color=BLUE, alpha=0.15, linewidth=0
)
axes.semilogy(energies / 1e6, plasma * 1e6, color=BLUE, label="openmc-plasma-source")
axes.semilogy(energies / 1e6, peak * 1e6, "--", color=MUTED, label="D-T Gaussians only")
axes.set(xlim=(0, 17), ylim=(1e-5, 8))
axes.set(xlabel="Neutron energy (MeV)", ylabel="Share of the neutrons per MeV")
label(axes, "D-D", (2.45, 0.022), ha="center")
label(axes, "T-T", (6.3, 0.0018), ha="center")
label(axes, "D-T", (14.05, 2.2), ha="center")
axes.legend(loc="upper left")
plt.show()
