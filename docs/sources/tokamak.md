---
file_format: mystnb
kernelspec:
  name: python3
---

# Tokamak

{func}`~openmc_plasma_source.tokamak_source` makes an
[`openmc.TokamakSource`](https://docs.openmc.org/en/stable/pythonapi/generated/openmc.TokamakSource.html)
from the parameters of a plasma. The model of the plasma is that of
[Fausser et al. (2012)](https://doi.org/10.1016/j.fusengdes.2012.02.025).

```{code-cell} ipython3
from openmc_plasma_source import tokamak_source

plasma = dict(
    major_radius=906,
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=44.789,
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
    fuel={"D": 0.5, "T": 0.5},
)
result = tokamak_source(**plasma)
source = result.source  # the openmc.TokamakSource
```

The emission follows the temperature more than the density, as fusion needs hot ions. In this
plasma nearly all neutrons are born well inside the pedestal:

```{code-cell} ipython3
:tags: [remove-input]
:mystnb:
:  image:
:    alt: Left, ion density, ion temperature and neutron emission against minor radius. Right, the neutron emission in a cut through the plasma with five flux surfaces.

%run ../figures/tokamak_plasma.py
```

## Shape

The flux surface with minor radius $a$ is

$$
\begin{aligned}
R &= R_0 + a \cos(\alpha + \delta \sin\alpha) + \Delta \left(1 - a^2 / A^2\right) \\
Z &= Z_0 + \kappa\, a \sin\alpha
\end{aligned}
$$

for poloidal angles $\alpha$ from 0 to $2\pi$.

| Argument | Symbol | Unit | |
| --- | --- | --- | --- |
| `major_radius` | $R_0$ | cm | |
| `minor_radius` | $A$ | cm | Minor radius of the whole plasma |
| `elongation` | $\kappa$ | | |
| `triangularity` | $\delta$ | | Between -1 and 1 |
| `shafranov_factor` | $\Delta$ | cm | How far the magnetic axis is shifted outwards, less than half of the minor radius |
| `vertical_shift` | $Z_0$ | cm | Height of the plasma centre, 0 by default |

(profiles)=
## Density and temperature profiles

The density and the temperature depend on the minor radius only. `mode` is the confinement
mode, which decides their shape:

```{code-cell} ipython3
:tags: [remove-input]
:mystnb:
:  image:
:    alt: Ion density and ion temperature against minor radius in L, H and A mode.

%run ../figures/confinement_modes.py
```

In L mode there is no pedestal. With $x = a / A$, both are

$$X(x) = X_\text{centre} \left(1 - x^2\right)^{\alpha}$$

In H and A mode, with the pedestal at $x_p$, they are

$$
X(x) = \begin{cases}
X_\text{pedestal} + (X_\text{centre} - X_\text{pedestal}) \left(1 - (x / x_p)^{\beta}\right)^{\alpha} & x < x_p \\
X_\text{separatrix} + (X_\text{pedestal} - X_\text{separatrix}) \dfrac{1 - x}{1 - x_p} & x \ge x_p
\end{cases}
$$

H and A mode use the same formula, with different values of the exponents. The density always
has $\beta = 2$.

| Argument | Symbol | Unit |
| --- | --- | --- |
| `mode` | | `"L"`, `"H"` or `"A"` |
| `pedestal_radius` | $x_p A$ | cm |
| `ion_density_centre`, `ion_density_pedestal`, `ion_density_separatrix` | $X$ | m{sup}`-3` |
| `ion_density_peaking_factor` | $\alpha$ | |
| `ion_temperature_centre`, `ion_temperature_pedestal`, `ion_temperature_separatrix` | $X$ | eV |
| `ion_temperature_peaking_factor` | $\alpha$ | |
| `ion_temperature_beta` | $\beta$ | |

L mode needs the arguments of the pedestal too, but does not use them.

## Fuel

`fuel` has the fractions of deuterium and tritium ions, which add up to 1. It decides which
reactions make neutrons, and so their energies. See
[other fuels](../energies.md#other-fuels).

```{code-cell} ipython3
deuterium = tokamak_source(**{**plasma, "fuel": {"D": 1.0}})
print(f"D-T plasma: {result.fusion_power:7.1f} MW")
print(f"D-D plasma: {deuterium.fusion_power:7.1f} MW")
```

(part-of-the-torus)=
## Part of the torus

For a model of a sector, `start_angle` and `rotation_angle` limit the source to it. The
strength, the fusion power and the volume are then those of the sector:

```{code-cell} ipython3
import math

sector = tokamak_source(**plasma, start_angle=0, rotation_angle=math.pi / 8)
print(f"Whole torus: {result.source.strength:.3e} neutrons per second")
print(f"1/16 of it:  {sector.source.strength:.3e} neutrons per second")
```

OpenMC multiplies its tallies by the strength. With reflective or periodic sides they are the
rates per second in that sector of the machine.

## Profiles on their own

The functions behind the source can be used without it, for a plot or a check. Their
temperatures are in keV, except for the one they return:

```{code-cell} ipython3
from openmc_plasma_source import tokamak_ion_temperature

tokamak_ion_temperature(
    r=[0, 100, 200],
    mode="H",
    minor_radius=292.258,
    pedestal_radius=0.8 * 292.258,
    ion_temperature_centre=45.9,
    ion_temperature_pedestal=6.09,
    ion_temperature_separatrix=0.1,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6,
)
```

The [API reference](../api.md#tokamak-plasma) has all of them.
