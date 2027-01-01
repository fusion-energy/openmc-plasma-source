---
file_format: mystnb
kernelspec:
  name: python3
---

# Neutrons in a file

To compare OpenMC with another code, both can start from exactly the same neutrons.
{func}`~openmc_plasma_source.plasma_file_source` samples them from the plasma of a tokamak or
stellarator source and writes them to an HDF5 file.

```{code-cell} ipython3
:tags: [hide-input]
:mystnb:
:  code_prompt_show: Show the plasma
:  code_prompt_hide: Hide the plasma

from openmc_plasma_source import rotating_ellipse, stellarator_source

result = stellarator_source(
    shape=rotating_ellipse(1000, 150, elongation=2, num_field_periods=5),
    mode="L",
    pedestal_rho=0.8,
    ion_density_centre=1.1e20,
    ion_density_peaking_factor=0.5,
    ion_density_pedestal=1e20,
    ion_density_separatrix=3e19,
    ion_temperature_centre=20e3,
    ion_temperature_peaking_factor=1.5,
    ion_temperature_beta=2,
    ion_temperature_pedestal=5e3,
    ion_temperature_separatrix=100,
)
```

```{code-cell} ipython3
from openmc_plasma_source import plasma_file_source

source = plasma_file_source(
    plasma=result.plasma,
    path="neutrons.h5",
    num_neutrons=10_000,
)
```

The source is an `openmc.FileSource` with the neutrons per second of the plasma as its strength.
Each neutron in the file has a position in cm, a direction and an energy in eV:

```{code-cell} ipython3
import h5py

with h5py.File("neutrons.h5") as file:
    neutrons = file["source_bank"]
    print(neutrons["r"][0], neutrons["u"][0], neutrons["E"][0])
```

The neutrons are sampled without OpenMC, by
[fusion_neutron_utils](../shared_physics.md).

For anything else, the source of `tokamak_source` or `stellarator_source` is better. OpenMC
makes new neutrons from it for as long as the simulation runs, and a file has a limited number.
A million neutrons take 84 MB, and the file should have at least as many as the simulation has
particles.

```{code-cell} ipython3
:tags: [remove-cell]

from pathlib import Path

Path("neutrons.h5").unlink()
```
