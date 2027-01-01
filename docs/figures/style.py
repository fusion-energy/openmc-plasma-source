"""What the figures of the documentation have in common"""

import matplotlib.pyplot as plt
import numpy as np

from openmc.stats import Mixture, Normal, Tabular

BLUE, ORANGE, GREEN, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#898781"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "figure.constrained_layout.use": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c3c2b7",
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.7,
        "lines.linewidth": 2,
        "legend.frameon": False,
    }
)

# The plasma of the examples
PROFILES = dict(
    mode="H",
    ion_density_centre=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
)
TOKAMAK = dict(
    major_radius=906,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=44.789,
    pedestal_radius=0.8 * 292.258,
    **PROFILES,
)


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
    parts = zip(distribution.probability, distribution.distribution)
    return sum(probability * density(part, energies) for probability, part in parts)


def label(axes, text, xy, colour=INK, **options):
    axes.annotate(text, xy, color=colour, fontsize=9.5, **options)
