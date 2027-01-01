---
file_format: mystnb
kernelspec:
  name: python3
---

# Stellarator

{func}`~openmc_plasma_source.stellarator_source` makes an `openmc.StellaratorSource` from the
shape of a plasma and the same [density and temperature profiles](#profiles) as the tokamak
source. It needs OpenMC 0.16.1 or newer.

```{code-cell} ipython3
from openmc_plasma_source import rotating_ellipse, stellarator_source

shape = rotating_ellipse(
    major_radius=1000,
    minor_radius=150,
    elongation=2,
    num_field_periods=5,
)
result = stellarator_source(
    shape=shape,
    mode="H",
    pedestal_rho=0.8,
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
source = result.source  # the openmc.StellaratorSource
print(f"{source.strength:.3e} neutrons per second, {result.fusion_power:.0f} MW")
```

The profiles are in $\rho$, the square root of the normalised toroidal flux. It is 0 on the
magnetic axis and 1 on the boundary of the plasma, and takes the place of the minor radius over
that of the plasma.

## Rotating ellipse

The shape above is the simplest stellarator: an ellipse that makes half a turn around a
circular axis in each field period. It is useful before there is an equilibrium.

```{code-cell} ipython3
:tags: [remove-input]
:mystnb:
:  image:
:    alt: The neutron emission in cuts through the plasma at the start, a quarter and half of a field period. The ellipse turns from flat to upright.

%run ../figures/stellarator_plasma.py
```

(equilibrium-files)=
## From a VMEC or DESC equilibrium

The shape can come from the output file of an equilibrium code:

```python
from openmc_plasma_source import shape_from_desc, shape_from_vmec

shape = shape_from_vmec("wout_plasma.nc")
shape = shape_from_desc("plasma_output.h5")
```

Only the file is needed. Neither VMEC, VMEC++ nor DESC has to be installed, so this works on
Windows too.

| Code | File | What is read |
| --- | --- | --- |
| VMEC, VMEC++ | `wout` file, in any NetCDF format | The flux surfaces, to which a smooth shape is fitted. `shape.fit_error` is the furthest it is from them in cm |
| DESC | HDF5 output file | The coefficients of the shape. A file with a family of equilibria gives the last one |

Plasmas with and without stellarator symmetry can be read. Only the shape comes from the file.
The density and temperature are those given to `stellarator_source`.

## From coefficients

A shape can also be given as the coefficients of its Fourier-Zernike series, in cm, with the
modes as DESC has them in `R_lmn` and `Z_lmn`. This is the rotating ellipse again:

```{code-cell} ipython3
from openmc_plasma_source import StellaratorShape

shape = StellaratorShape(
    num_field_periods=5,
    r_modes=[(0, 0, 0), (1, 1, 0), (1, 1, 1), (1, -1, -1)],  # l, m, n
    r_lmn=[1000, 159.1, 53.0, 53.0],
    z_modes=[(1, -1, 0), (1, -1, 1), (1, 1, -1)],
    z_lmn=[159.1, -53.0, 53.0],
)
print(f"{shape.volume / 1e6:.0f} m3")
```
