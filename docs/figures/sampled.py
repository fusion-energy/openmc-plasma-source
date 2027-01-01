"""Neutrons that OpenMC samples from the source"""

from pathlib import Path

import numpy as np
from style import BLUE, TOKAMAK, plt

import openmc
from openmc_plasma_source import tokamak_source

openmc.config["cross_sections"] = (
    Path(__file__).resolve().parents[2] / "examples" / "cross_sections.xml"
)
sphere = openmc.Sphere(r=1e5, boundary_type="vacuum")
model = openmc.Model(openmc.Geometry([openmc.Cell(region=-sphere)]))
model.settings = openmc.Settings(run_mode="fixed source", batches=1, particles=1)
model.settings.source = tokamak_source(**TOKAMAK).source
neutrons = model.sample_external_source(100_000, prn_seed=1)
x, y, z = np.array([neutron.r for neutron in neutrons]).T
energies = np.array([neutron.E for neutron in neutrons]) / 1e6

fig, (left, right) = plt.subplots(1, 2, figsize=(9.5, 4.3), width_ratios=(1, 1.3))
shown = slice(20_000)
left.scatter(
    np.hypot(x, y)[shown], z[shown], s=0.6, color=BLUE, alpha=0.5, linewidths=0
)
left.set(aspect="equal", xlabel="R (cm)", ylabel="Z (cm)", title="Birth positions")
right.hist(energies, np.linspace(0, 17, 171), color=BLUE, log=True)
right.set(xlim=(0, 17), xlabel="Neutron energy (MeV)", ylabel="Neutrons per 0.1 MeV")
right.set_title("Energies of 100,000 neutrons")
plt.show()
