"""Cuts through a rotating ellipse at three toroidal angles"""

import numpy as np
from style import INK, PROFILES, plt

from openmc_plasma_source import rotating_ellipse, stellarator_source

shape = rotating_ellipse(
    major_radius=1000, minor_radius=150, elongation=2, num_field_periods=5
)
source = stellarator_source(shape=shape, pedestal_rho=0.8, **PROFILES).source
rho, emission = np.asarray(source.rho), np.asarray(source.emission_density)
m, n = np.asarray(source.mode_m), np.asarray(source.mode_n)
theta = np.linspace(0, 2 * np.pi, 241)

fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9), sharex=True, sharey=True)
for ax, (part, name) in zip(
    axes,
    (
        (0, "Start of a field period"),
        (0.25, "Quarter of a field period"),
        (0.5, "Half a field period"),
    ),
):
    angle = m[:, None] * theta - n[:, None] * 2 * np.pi * part
    R = np.asarray(source.rmnc) @ np.cos(angle)
    Z = np.asarray(source.zmns) @ np.sin(angle)
    values = np.repeat(emission[:, None], len(theta), axis=1)
    colours = ax.pcolormesh(
        R, Z, values, cmap="Blues", shading="gouraud", rasterized=True
    )
    for radius in (0.2, 0.4, 0.6, 0.8, 1):
        i = np.argmin(abs(rho - radius))
        ax.plot(R[i], Z[i], color=INK, linewidth=0.6, alpha=0.5)
    ax.grid(False)
    ax.set(aspect="equal", xlabel="R (cm)", title=name)
axes[0].set_ylabel("Z (cm)")
fig.colorbar(colours, ax=axes, label=r"neutrons / m$^3$ / s", shrink=0.9)
plt.show()
