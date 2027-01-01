"""Plot the birth positions of neutrons in a stellarator plasma in 3D, coloured by
energy.

The plasma is a rotating ellipse, or has the shape of an equilibrium if you give the
file of one:

    python stellarator_source_plot.py wout_plasma.nc    (VMEC or VMEC++)
    python stellarator_source_plot.py plasma_output.h5  (DESC)
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import openmc

from openmc_plasma_source import (
    rotating_ellipse,
    shape_from_desc,
    shape_from_vmec,
    stellarator_source,
)

# just making use of a local cross section xml file, replace with your own cross sections or comment out
openmc.config["cross_sections"] = Path(__file__).parent.resolve() / "cross_sections.xml"

N_SAMPLES = 60000

if len(sys.argv) == 1:
    shape = rotating_ellipse(
        major_radius=1000, minor_radius=200, elongation=3, num_field_periods=5
    )
elif sys.argv[1].endswith(".h5"):
    shape = shape_from_desc(sys.argv[1])
else:
    shape = shape_from_vmec(sys.argv[1])

# The profiles of stellarator_source_example.py
source = stellarator_source(
    shape=shape,
    ion_density_centre=1.09e20,
    ion_density_pedestal=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6,
    pedestal_rho=0.8,
    mode="H",
    fuel={"D": 0.5, "T": 0.5},
).source

# Sample neutron birth positions (cm) and energies (MeV) with OpenMC
sphere = openmc.Sphere(r=100000.0, boundary_type="vacuum")
model = openmc.Model(
    geometry=openmc.Geometry([openmc.Cell(region=-sphere)]),
    settings=openmc.Settings(
        run_mode="fixed source", batches=1, particles=1, source=[source]
    ),
)
particles = model.sample_external_source(N_SAMPLES, prn_seed=1)
x, y, z = np.array([particle.r for particle in particles]).T
energy = np.array([particle.E for particle in particles]) / 1e6

fig = plt.figure(figsize=(9, 5.5))
ax = fig.add_subplot(projection="3d")
points = ax.scatter(
    x, y, z, c=energy, cmap="inferno", s=1, linewidths=0, vmin=13, vmax=15
)
ax.set_aspect("equal")
ax.locator_params(nbins=5)
ax.locator_params(axis="z", nbins=2)
ax.set(xlabel="x (cm)", ylabel="y (cm)", zlabel="z (cm)")
ax.view_init(elev=42, azim=-50)
fig.colorbar(points, ax=ax, label="Energy (MeV)", shrink=0.7, pad=0.16, extend="both")
fig.savefig("stellarator_source.png", dpi=120, bbox_inches="tight")
print("wrote stellarator_source.png")
