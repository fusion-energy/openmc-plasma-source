"""The D+T and D+D neutron peaks from the collisions of the ions, without a fit to their
shape: two ions with the velocities of a Maxwellian, the fusion cross section of Bosch
and Hale, Nucl. Fusion 32, 611 (1992), and relativistic two-body kinematics."""

import numpy as np

# Rest energies of the bare nuclei in keV, CODATA 2018
NEUTRON, ALPHA, HELION = 939565.42052, 3727379.4066, 2808391.60743
DEUTERON, TRITON = 1875612.94257, 2808921.13298
# Gamow constant and the coefficients A and B of the cross section
DT = (
    34.3827,
    (6.927e4, 7.454e8, 2.050e6, 5.2002e4, 0.0),
    (63.8, -0.995, 6.981e-5, 1.728e-4),
)
DD = 31.3970, (5.3701e4, 3.3027e2, -1.2706e-1, 2.9327e-5, -2.5151e-9), (0, 0, 0, 0)


def exact_fractions(edges, ion_temperature, reaction):
    """Fraction of the neutrons in each energy bin, with everything in keV"""
    gamow, a, b = {"DT": DT, "DD": DD}[reaction]
    target, residual = (TRITON, ALPHA) if reaction == "DT" else (DEUTERON, HELION)
    total = DEUTERON + target
    # Energy of the two ions in their centre of mass, and how often they fuse at it
    relative = np.linspace(0.05, 150 + 20 * ion_temperature, 400)
    factor = np.polyval(a[::-1], relative) / (
        1 + relative * np.polyval(b[::-1], relative)
    )
    rate = factor * np.exp(-gamow / np.sqrt(relative) - relative / ion_temperature)
    rate /= rate.sum()
    # Speed of the centre of mass
    x = np.linspace(0, 6.5, 401)[1:]
    speed = x * np.sqrt(ion_temperature / total)
    speed_weight = x**2 * np.exp(-(x**2) / 2)
    speed_weight /= speed_weight.sum()

    energy = total + relative
    neutron = (energy**2 + NEUTRON**2 - residual**2) / (2 * energy)
    momentum = np.sqrt(neutron**2 - NEUTRON**2)
    gamma = 1 / np.sqrt(1 - speed**2)
    below = np.zeros(len(edges))
    for w, e, p in zip(rate, neutron, momentum):
        # Uniform between the energies of a neutron sent backwards and one sent forwards
        low = gamma * (e - speed * p) - NEUTRON
        high = gamma * (e + speed * p) - NEUTRON
        below += w * np.clip((edges[:, None] - low) / (high - low), 0, 1) @ speed_weight
    return np.diff(below)
