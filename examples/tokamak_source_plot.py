"""Plot the birth positions of neutrons from two sectors of a tokamak plasma in 3D,
coloured by energy. One of the sectors crosses the 0 / 2*pi seam."""

from pathlib import Path

import numpy as np
import openmc
import plotly.graph_objects as go

from openmc_plasma_source import tokamak_source

# just making use of a local cross section xml file, replace with your own cross sections or comment out
openmc.config["cross_sections"] = Path(__file__).parent.resolve() / "cross_sections.xml"

N_SAMPLES = 30000

# ITER-like plasma parameters (same as examples/tokamak_source_example.py)
PLASMA = dict(
    elongation=1.557,
    ion_density_centre=1.09e20,
    ion_density_pedestal=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6,
    major_radius=906,
    minor_radius=292.258,
    pedestal_radius=0.8 * 292.258,
    mode="H",
    shafranov_factor=44.789,
    triangularity=0.270,
    fuel={"D": 0.5, "T": 0.5},
)

# The two source cases to plot
cases = [
    {
        "start_angle": 0.0,
        "rotation_angle": 1.5 * np.pi,
        "label": "0 -> 270deg (cutaway)",
    },
    {
        "start_angle": 7 * np.pi / 4,
        "rotation_angle": np.pi / 2,
        "label": "315 -> 45deg (crosses seam)",
    },
]


def sample_points(start_angle, rotation_angle):
    """Sample neutron birth positions (cm) and energies (MeV) of a sector with OpenMC."""
    source = tokamak_source(
        **PLASMA, start_angle=start_angle, rotation_angle=rotation_angle
    ).source
    sphere = openmc.Sphere(r=100000.0, boundary_type="vacuum")
    model = openmc.Model(
        geometry=openmc.Geometry([openmc.Cell(region=-sphere)]),
        settings=openmc.Settings(
            run_mode="fixed source", batches=1, particles=1, source=[source]
        ),
    )
    particles = model.sample_external_source(N_SAMPLES, prn_seed=1)
    x, y, z = np.array([particle.r for particle in particles]).T
    return x, y, z, np.array([particle.E for particle in particles]) / 1e6


figure = go.Figure()
for case in cases:
    x, y, z, energy = sample_points(case["start_angle"], case["rotation_angle"])
    figure.add_trace(
        go.Scatter3d(
            x=x,
            y=y,
            z=z,
            mode="markers",
            marker={
                "size": 1.5,
                "color": energy,
                "colorscale": "Inferno",
                "cmin": 13,
                "cmax": 15,
                "colorbar": {"title": "Energy (MeV)", "x": -0.1},
                "opacity": 0.5,
            },
            name=case["label"],
        )
    )
figure.update_layout(
    title="tokamak_source: toroidal sectors (coloured by neutron energy)",
    legend_title="case",
    scene={
        "xaxis_title": "x (cm)",
        "yaxis_title": "y (cm)",
        "zaxis_title": "z (cm)",
        "aspectmode": "data",
    },
)
figure.write_html("tokamak_source.html")
print("wrote tokamak_source.html")

# Static preview with matplotlib (no browser needed).
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig = plt.figure(figsize=(13, 5.5))
axes = []
for col, case in enumerate(cases):
    x, y, z, energy = sample_points(case["start_angle"], case["rotation_angle"])
    ax = fig.add_subplot(1, 2, col + 1, projection="3d")
    points = ax.scatter(x, y, z, c=energy, cmap="inferno", s=1, vmin=13, vmax=15)
    ax.set_aspect("equal")
    ax.locator_params(nbins=5)
    axes.append(ax)
    ax.set_xlabel("x (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_zlabel("z (cm)")
    ax.set_title(case["label"])
    ax.view_init(elev=35, azim=-50)
fig.suptitle("tokamak_source neutron emission")
fig.colorbar(points, ax=axes, label="Energy (MeV)", shrink=0.7, extend="both")
fig.savefig("tokamak_source.png", dpi=120, bbox_inches="tight")
print("wrote tokamak_source.png")
