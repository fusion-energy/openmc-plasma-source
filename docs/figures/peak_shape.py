"""The shape of the D+T peak against an exact calculation"""

from math import erf

import numpy as np
from exact_peak import exact_fractions
from style import BLUE, INK, ORANGE, label, plt

from fusion_neutron_utils import neutron_energy_mean_and_std_dev
from openmc_plasma_source import get_neutron_energy_distribution


def fractions(edges, gaussians):
    """Fraction of the neutrons in each bin, for equally likely Gaussians (keV)"""
    below = [[erf((e - m) / s / 2**0.5) / 2 for e in edges] for m, s in gaussians]
    return np.diff(np.mean(below, axis=0))


def peaks(ion_temperature):
    """Bins in keV, and the exact peak, a Gaussian and the peak of the package"""
    mean, std_dev = neutron_energy_mean_and_std_dev(
        ion_temperature, "keV", "keV", reaction="D+T=n+a"
    )
    edges = np.linspace(mean - 6 * std_dev, mean + 6 * std_dev, 481)
    parts = get_neutron_energy_distribution(ion_temperature * 1e3, {"D": 0.5, "T": 0.5})
    package = [
        (part.mean_value / 1e3, part.std_dev / 1e3)
        for part in parts.distribution
        if getattr(part, "mean_value", 0) > 10e6
    ]
    exact = exact_fractions(edges, ion_temperature, "DT")
    return (
        mean,
        std_dev,
        edges,
        exact,
        fractions(edges, [(mean, std_dev)]),
        fractions(edges, package),
    )


fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.9))

mean, std_dev, edges, exact, gaussian, package = peaks(20)
middle = (edges[1:] + edges[:-1]) / 2e3
for values, colour in ((gaussian, ORANGE), (package, BLUE)):
    left.plot(middle, 100 * (values - exact) / exact.max(), color=colour)
left.axhline(0, color=INK, linewidth=1)
left.set(
    xlim=(12.6, 15.6), xlabel="Neutron energy (MeV)", ylabel="% of the peak's height"
)
left.set_title("Difference from the exact D-T peak at 20 keV")
label(left, "Gaussian", (14.56, 0.5))
label(left, "openmc-plasma-source", (14.66, 0.1))

temperatures = [2, 5, 10, 15, 20, 30, 40, 50]
far = {"gaussian": [], "package": []}
for temperature in temperatures:
    mean, std_dev, edges, exact, gaussian, package = peaks(temperature)
    tail = (edges[1:] + edges[:-1]) / 2 > mean + 3 * std_dev
    far["gaussian"].append(100 * gaussian[tail].sum() / exact[tail].sum())
    far["package"].append(100 * package[tail].sum() / exact[tail].sum())
right.plot(temperatures, far["gaussian"], "o-", color=ORANGE, markersize=5)
right.plot(temperatures, far["package"], "o-", color=BLUE, markersize=5)
right.axhline(100, color=INK, linewidth=1)
right.set(
    ylim=(70, 106), xlabel="Ion temperature (keV)", ylabel="% of the exact number"
)
right.set_title("Neutrons over 3 standard deviations above the mean")
label(right, "Gaussian", (31, 86))
label(right, "openmc-plasma-source", (29, 102.3))
plt.show()
