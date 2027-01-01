"""Neutrons of a plasma in a file, sampled without OpenMC"""

from os import PathLike
from pathlib import Path
from typing import Union

import h5py
import numpy as np
import openmc
from fusion_neutron_utils import PlasmaSource


def plasma_file_source(
    plasma: PlasmaSource,
    path: Union[str, PathLike],
    num_neutrons: int,
    seed: int = 1,
) -> openmc.FileSource:
    """
    Samples neutrons with fusion_neutron_utils, writes them to a file and returns the
    OpenMC source that reads it.

    This is for comparing codes: each of them can start from the same neutrons, so
    that no difference comes from how they sample the plasma. OpenMC picks neutrons
    from the file at random, so the file should have at least as many as the
    simulation has particles. For other uses the source of tokamak_source or
    stellarator_source is better, as it has no limit on the number of neutrons.

    Args:
        plasma: The plasma of the result of tokamak_source or stellarator_source
        path: The HDF5 file to write. A million neutrons take 84 MB.
        num_neutrons: How many neutrons to sample
        seed: Seed of the random numbers

    Returns:
        The source, with the neutron rate of the plasma (neutrons/s) as its strength
    """
    positions, energies = plasma.sample(num_neutrons, seed=seed)
    random = np.random.default_rng(seed)
    cosine = random.uniform(-1.0, 1.0, num_neutrons)
    sine = np.sqrt(1.0 - cosine**2)
    angle = random.uniform(0.0, 2.0 * np.pi, num_neutrons)

    # OpenMC writes the first neutron, which gives the layout that this version has
    openmc.write_source_file([openmc.SourceParticle()], path)
    with h5py.File(path, "r+") as file:
        neutrons = np.repeat(file["source_bank"][:1], num_neutrons)
        for axis, name in enumerate("xyz"):
            neutrons["r"][name] = positions[:, axis]
        neutrons["u"]["x"] = sine * np.cos(angle)
        neutrons["u"]["y"] = sine * np.sin(angle)
        neutrons["u"]["z"] = cosine
        neutrons["E"] = energies
        del file["source_bank"]
        file["source_bank"] = neutrons
    return openmc.FileSource(Path(path), strength=plasma.neutron_rate)
