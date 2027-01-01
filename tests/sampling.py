"""Sampling a source with OpenMC, for the tests"""

from pathlib import Path

import numpy as np
import openmc

# OpenMC needs a library to start, but the tests have no materials
openmc.config["cross_sections"] = (
    Path(__file__).parents[1].resolve() / "examples" / "cross_sections.xml"
)


def sample(source, n_samples=100_000):
    """Cylindrical R, Z and phi (cm, radians) and energies (eV) sampled by OpenMC"""
    sphere = openmc.Sphere(r=1e5, boundary_type="vacuum")
    model = openmc.Model(
        geometry=openmc.Geometry([openmc.Cell(region=-sphere)]),
        settings=openmc.Settings(
            run_mode="fixed source", batches=1, particles=1, source=[source]
        ),
    )
    particles = model.sample_external_source(n_samples, prn_seed=1)
    x, y, z = np.array([particle.r for particle in particles]).T
    energies = np.array([particle.E for particle in particles])
    return np.hypot(x, y), z, np.arctan2(y, x) % (2 * np.pi), energies


def assert_mean(samples, expected):
    """The mean of the samples is within 4 standard errors of the expected one"""
    standard_error = np.std(samples) / np.sqrt(len(samples))
    assert abs(np.mean(samples) - expected) < 4 * standard_error
