---
file_format: mystnb
kernelspec:
  name: python3
---

# Ring and point

These have one ion temperature instead of a plasma with profiles. Their neutrons have the same
[energies](../energies.md) as a plasma at that temperature, with the D+T, D+D and T+T neutrons
of the fuel. Both functions return a list with one `openmc.IndependentSource`.

## Ring

For a quick model of a tokamak, when the plasma is not known yet:

```{code-cell} ipython3
import math

from openmc_plasma_source import fusion_ring_source

source = fusion_ring_source(
    radius=700,  # cm
    z_placement=0,  # cm
    start_angle=0,
    rotation_angle=2 * math.pi,
    temperature=20e3,  # eV
    fuel={"D": 0.5, "T": 0.5},
)
```

## Point

For a neutron generator, an inertial confinement target or a test:

```{code-cell} ipython3
from openmc_plasma_source import fusion_point_source

source = fusion_point_source(
    coordinate=(0, 0, 0),  # cm
    temperature=20e3,  # eV
    fuel={"D": 0.5, "T": 0.5},
)
```

## Strength

There is no plasma to find a number of neutrons from, so the strength is 1 and tallies are for
one neutron of the source. For rates per second, set the strength to that of a fusion power:

```{code-cell} ipython3
from fusion_neutron_utils import neutron_rate_from_fusion_power

# 500 MW, D-T plasma at 20 keV
source[0].strength = neutron_rate_from_fusion_power(500e6, 20e3)
print(f"{source[0].strength:.3e} neutrons per second")
```

## Energies for a source of your own

{func}`~openmc_plasma_source.get_neutron_energy_distribution` has the energies alone, for any
other OpenMC source:

```{code-cell} ipython3
import openmc

from openmc_plasma_source import get_neutron_energy_distribution

source = openmc.IndependentSource()
source.space = openmc.stats.Box((-10, -10, -10), (10, 10, 10))
source.energy = get_neutron_energy_distribution(
    ion_temperature=20e3, fuel={"D": 0.5, "T": 0.5}
)
```
