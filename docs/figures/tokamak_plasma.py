"""A tokamak plasma: its profiles, and where the neutrons are born"""

import numpy as np
from style import BLUE, GREEN, INK, ORANGE, TOKAMAK, label, plt

from openmc_plasma_source import tokamak_convert_a_alpha_to_R_Z, tokamak_source
from openmc_plasma_source.plasma import profile

source = tokamak_source(**TOKAMAK).source
rho, emission = np.asarray(source.r_over_a), np.asarray(source.emission_density)


def of(quantity):
    names = "centre", "peaking_factor", "beta", "pedestal", "separatrix"
    values = {name: TOKAMAK.get(f"ion_{quantity}_{name}") for name in names}
    return profile(rho, "H", 0.8, **{k: v for k, v in values.items() if v is not None})


fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.6), width_ratios=(1.25, 1))
density, temperature = of("density"), of("temperature")
left.plot(rho, density / density.max(), color=GREEN, label="ion density")
left.plot(rho, temperature / temperature.max(), color=ORANGE, label="ion temperature")
left.plot(rho, emission / emission.max(), color=BLUE, label="neutron emission")
left.axvline(0.8, color=INK, linewidth=1, linestyle=":")
left.set(xlim=(0, 1), ylim=(0, 1.08), xlabel="Minor radius / that of the plasma")
left.set_ylabel("Share of the largest value")
left.set_title("Profiles")
label(left, "pedestal", (0.79, 0.5), ha="right")
left.legend(loc="lower left")

names = (
    "shafranov_factor",
    "minor_radius",
    "major_radius",
    "triangularity",
    "elongation",
)
alpha = np.linspace(0, 2 * np.pi, 361)
R, Z = tokamak_convert_a_alpha_to_R_Z(
    rho[:, None] * TOKAMAK["minor_radius"],
    alpha,
    **{name: TOKAMAK[name] for name in names},
)
values = np.repeat(emission[:, None], len(alpha), axis=1)
colours = right.pcolormesh(
    R, Z, values, cmap="Blues", shading="gouraud", rasterized=True
)
for surface in (40, 80, 120, 160, 200):
    i = np.argmin(abs(rho - surface / 200))
    right.plot(R[i], Z[i], color=INK, linewidth=0.6, alpha=0.5)
right.grid(False)
right.set(aspect="equal", xlabel="R (cm)", ylabel="Z (cm)")
right.set_title("Neutron emission")
fig.colorbar(colours, ax=right, label=r"neutrons / m$^3$ / s", shrink=0.8)
plt.show()
