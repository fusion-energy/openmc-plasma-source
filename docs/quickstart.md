---
file_format: mystnb
kernelspec:
  name: python3
---

# Quickstart

```{code-cell} ipython3
:tags: [remove-cell]

# An empty model needs no nuclear data, but OpenMC asks for a list of it
from pathlib import Path

import openmc

openmc.config["cross_sections"] = Path("../examples/cross_sections.xml").resolve()
```

This makes the source of a large D-T tokamak plasma. Lengths are in cm, densities in
m{sup}`-3`, temperatures in eV and angles in radians.

```{code-cell} ipython3
from openmc_plasma_source import tokamak_source

result = tokamak_source(
    # shape
    major_radius=906,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=44.789,
    # profiles, with a pedestal at 80% of the minor radius
    mode="H",
    pedestal_radius=0.8 * 292.258,
    ion_density_centre=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    # fuel
    fuel={"D": 0.5, "T": 0.5},
)
```

The result has the OpenMC source, and what is known about the plasma:

```{code-cell} ipython3
print(f"Neutrons per second: {result.source.strength:.3e}")
print(f"Fusion power:        {result.fusion_power:.0f} MW")
print(f"Plasma volume:       {result.plasma_volume:.0f} m3")
```

The source goes into the settings of a model like any other. This model has no materials, to
keep it short:

```{code-cell} ipython3
import openmc

wall = openmc.Sphere(r=2000, boundary_type="vacuum")
cell = openmc.Cell(region=-wall)
tally = openmc.Tally(name="flux")
tally.filters = [openmc.CellFilter(cell)]
tally.scores = ["flux"]

settings = openmc.Settings(run_mode="fixed source", batches=10, particles=10_000)
settings.source = result.source

model = openmc.Model(openmc.Geometry([cell]), settings=settings)
model.tallies = [tally]
statepoint = model.run(apply_tally_results=True, output=False)
```

(normalising-tallies)=
## Tallies are per second

The strength of the source is the number of neutrons per second of the plasma. OpenMC multiplies
its tallies by the strength, so they are already the rates of the real machine:

```{code-cell} ipython3
volume = 4 / 3 * 3.14159 * wall.r**3
per_second = tally.mean.item()
print(f"{per_second / volume:.2e} neutrons / cm2 / s on average")
```

Results for one neutron of the source, such as a tritium breeding ratio, are the tally divided
by the strength. Setting `result.source.strength = 1` before the run does the same.

```{code-cell} ipython3
per_neutron = per_second / result.source.strength
print(f"{per_neutron:.0f} cm of track for each neutron")
```

```{code-cell} ipython3
:tags: [remove-cell]

# A neutron born in the plasma crosses less than the diameter of the sphere
assert wall.r / 2 < per_neutron < 2 * wall.r
```

For a model of a sector, see [part of the torus](sources/tokamak.md#part-of-the-torus).

## Next

- [Tokamak](sources/tokamak.md) and [stellarator](sources/stellarator.md) explain each
  argument.
- [Neutron energies](energies.md) shows which neutrons the source has.
- [Examples](examples.md) has complete scripts.

```{code-cell} ipython3
:tags: [remove-cell]

for pattern in ("*.xml", "*.h5", "*.out"):
    for path in Path().glob(pattern):
        path.unlink()
```
