---
file_format: mystnb
kernelspec:
  name: python3
---

# What OpenMC gets

The sources are plain OpenMC objects. Nothing of this package runs during the simulation, and a
model that is exported to XML runs on a machine without it.

```{code-cell} ipython3
:tags: [remove-cell]

import sys

sys.path.insert(0, "figures")
from style import TOKAMAK as plasma
```

```{code-cell} ipython3
from openmc_plasma_source import tokamak_source

source = tokamak_source(**plasma).source
type(source)
```

## Tables in the radius

The source has the emission and the energies at 201 radii. One of them is on the pedestal, where
the profiles have a corner.

```{code-cell} ipython3
for i in (0, 100, 160, 190):
    radius, emission = source.r_over_a[i], source.emission_density[i]
    print(f"r/a = {radius:.2f}  {emission:.2e} neutrons/m3/s")
```

The energies at each radius are a mixture of OpenMC distributions: two Gaussians for the D+T
peak, two for the D+D peak and a table for the T+T neutrons.

```{code-cell} ipython3
centre = source.energy[0]
for probability, part in zip(centre.probability, centre.distribution):
    print(f"{probability:.4f}  {type(part).__name__}")
```

| Step | Done by |
| --- | --- |
| Reaction rates, neutron energies and profiles | `fusion_neutron_utils`, when the source is made |
| The OpenMC source with these tables | `openmc-plasma-source`, when the source is made |
| A radius from the emission and the volume at each radius | OpenMC, for each neutron |
| A place on that flux surface, and an energy of that radius | OpenMC, for each neutron |

These are neutrons that OpenMC sampled from this source:

```{code-cell} ipython3
:tags: [remove-input, remove-stderr]
:mystnb:
:  image:
:    alt: Left, birth positions of neutrons in R and Z, which fill the hot part of a D-shaped plasma. Right, a histogram of their energies with the D-T peak, the D-D peak and the T-T neutrons.

%run figures/sampled.py
```

A stellarator source works in the same way, with the radius $\rho$ and the shape of the flux
surfaces as a Fourier series.

## The same with OpenMC alone

Without this package, the emission and the energies are for the user to work out:

```python
import openmc

source = openmc.TokamakSource(
    major_radius=906,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_shift=44.789,
    r_over_a=radii,
    emission_density=emission,  # your own, one for each radius
    energy=[
        openmc.stats.fusion_neutron_spectrum(temperature, reactants="DT")
        for temperature in ion_temperatures
    ],
    strength=neutrons_per_second,  # your own
)
```

That is the better choice when:

- A plasma code already gives the emission and energies. They can go straight into OpenMC.
- The model file has to be small. The T+T tables make it about 1.8 MB instead of 75 kB.
- One dependency less is worth more than the
  [differences in the energies](energies.md#does-it-matter).
