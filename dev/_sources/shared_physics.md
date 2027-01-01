---
file_format: mystnb
kernelspec:
  name: python3
---

# The same physics in yamc

The physics of these sources is not in this package. It is in
[fusion_neutron_utils](https://github.com/fusion-energy/fusion_neutron_utils), a library in Rust
with a Python package, which does not depend on OpenMC or on any other transport code.

Two codes take their plasma sources from it:

| | OpenMC | yamc |
| --- | --- | --- |
| Source made by | This package | [yamc](https://github.com/fusion-neutronics/yamc-and-yani) itself |
| Reaction rates, peaks, T+T spectrum | `fusion_neutron_utils` | `fusion_neutron_utils` |
| Density and temperature profiles | `fusion_neutron_utils` | `fusion_neutron_utils` |
| Plasma shapes, VMEC and DESC files | `fusion_neutron_utils` | `fusion_neutron_utils` |
| Sampling of the neutrons | OpenMC, from tables at 201 radii | `fusion_neutron_utils` |

## Why share it

**It makes the codes easier to compare.** With the same plasma parameters, both start from the
same plasma shape, emission and neutron energies. A difference in the results then comes from the
transport or the nuclear data, and not from the source. To rule out the sampling as well, both
can start from [the same neutrons in a file](sources/file.md).

**It makes the source better tested.** The energies and reaction rates are checked in one place,
against an exact calculation from the collisions of the ions and against published values. A
correction there reaches both codes.

## Use it on its own

The functions are useful without a transport code too:

```{code-cell} ipython3
from fusion_neutron_utils import neutron_energy_mean_and_std_dev, reactivity

mean, std_dev = neutron_energy_mean_and_std_dev(20e3, reaction="D+T=n+a")
rate = reactivity(20e3, reaction="D+T=n+a")
print("D-T at 20 keV")
print(f"  mean energy:        {mean / 1e6:.3f} MeV")
print(f"  standard deviation: {std_dev / 1e3:.0f} keV")
print(f"  reactivity:         {rate:.3e} m3/s")
```

The positions and energies of a plasma can be sampled from the `plasma` of a result:

```{code-cell} ipython3
:tags: [remove-cell]

import sys

sys.path.insert(0, "figures")
from style import TOKAMAK

from openmc_plasma_source import tokamak_source

result = tokamak_source(**TOKAMAK)
```

```{code-cell} ipython3
positions, energies = result.plasma.sample(1000, seed=1)
print(f"{len(positions)} neutrons with a mean energy of {energies.mean() / 1e6:.1f} MeV")
```
