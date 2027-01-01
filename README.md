[![CI testing](https://github.com/fusion-energy/openmc-plasma-source/actions/workflows/ci.yml/badge.svg)](https://github.com/fusion-energy/openmc-plasma-source/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/fusion-energy/openmc-plasma-source/branch/main/graph/badge.svg?token=kDvWo6NGue)](https://codecov.io/gh/fusion-energy/openmc-plasma-source) [![PyPI version](https://badge.fury.io/py/openmc-plasma-source.svg)](https://badge.fury.io/py/openmc-plasma-source)
[![Documentation](https://img.shields.io/badge/docs-online-blue)](https://fusion-energy.github.io/openmc-plasma-source/)

# openmc-plasma-source

Neutron sources of fusion plasmas for [OpenMC](https://github.com/openmc-dev/openmc): tokamaks, stellarators, rings and points.

You give the shape, ion density, ion temperature and fuel of a plasma. You get a native OpenMC source, with the neutron emission and energies at each radius worked out.

## :point_right: [Read the documentation](https://fusion-energy.github.io/openmc-plasma-source/)

It has a [quickstart](https://fusion-energy.github.io/openmc-plasma-source/stable/quickstart.html), a page for [each source](https://fusion-energy.github.io/openmc-plasma-source/stable/sources/tokamak.html), [examples](https://fusion-energy.github.io/openmc-plasma-source/stable/examples.html) and the [API reference](https://fusion-energy.github.io/openmc-plasma-source/stable/api.html).

## Install

```
pip install openmc_plasma_source
```

OpenMC is installed [separately](https://docs.openmc.org/en/stable/quickinstall.html). The tokamak source needs version 0.16.0 or newer and the stellarator source 0.16.1, which is the development version until that is released.

## Examples

### Tokamak

```python
from openmc_plasma_source import tokamak_source

result = tokamak_source(
    major_radius=906,  # cm
    minor_radius=292.258,
    elongation=1.557,
    triangularity=0.270,
    shafranov_factor=44.789,
    mode="H",
    pedestal_radius=0.8 * 292.258,
    ion_density_centre=1.09e20,  # m-3
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,  # eV
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    fuel={"D": 0.5, "T": 0.5},
)
my_source = result.source  # an openmc.TokamakSource, for openmc.Settings
print(result.fusion_power)  # MW
```

### Stellarator

```python
from openmc_plasma_source import rotating_ellipse, stellarator_source

# the simplest stellarator: an ellipse that turns around the axis
shape = rotating_ellipse(
    major_radius=1000,  # cm
    minor_radius=200,
    elongation=3,
    num_field_periods=5,
)
result = stellarator_source(
    shape=shape,
    mode="H",
    pedestal_rho=0.8,
    ion_density_centre=1.09e20,  # m-3
    ion_density_peaking_factor=1,
    ion_density_pedestal=1.09e20,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,  # eV
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    fuel={"D": 0.5, "T": 0.5},
)
my_source = result.source  # an openmc.StellaratorSource, for openmc.Settings
print(result.fusion_power)  # MW
```

![Birth positions and energies of the neutrons of this stellarator](https://raw.githubusercontent.com/fusion-energy/openmc-plasma-source/main/examples/stellarator_source.png)

For a real design, take the shape from the file of an equilibrium. VMEC, VMEC++ and DESC do not have to be installed:

```python
from openmc_plasma_source import shape_from_desc, shape_from_vmec

shape = shape_from_vmec("wout_plasma.nc")
shape = shape_from_desc("plasma_output.h5")
```

The [stellarator page](https://fusion-energy.github.io/openmc-plasma-source/stable/sources/stellarator.html) has more, and the [examples](https://fusion-energy.github.io/openmc-plasma-source/stable/examples.html) are complete scripts that run OpenMC.

## Why use it

OpenMC samples a tokamak or stellarator plasma very well, but needs to be given the emission and energies for every radius. This package finds them, with physics that OpenMC does not have:

- D+T, D+D and T+T neutrons, each with its own share at each radius
- D+T and D+D peaks with the slightly lopsided shape of an exact calculation, instead of a Gaussian
- the neutrons per second of the plasma as the strength of the source, which makes the tallies of OpenMC rates per second
- the fusion power and the plasma volume
- shapes from files of VMEC, VMEC++ and DESC, with none of them installed

![Neutron energies of a D-T plasma at 20 keV](https://raw.githubusercontent.com/fusion-energy/openmc-plasma-source/main/examples/neutron_energies.png)

[Neutron energies](https://fusion-energy.github.io/openmc-plasma-source/stable/energies.html) explains the figure, and when it matters for a result.

The physics is in [fusion_neutron_utils](https://github.com/fusion-energy/fusion_neutron_utils), which the plasma sources of [yamc](https://github.com/fusion-neutronics/yamc-and-yani) use as well. That makes the two codes [easier to compare](https://fusion-energy.github.io/openmc-plasma-source/stable/shared_physics.html).

## Tests

```
pip install ".[tests]"
pytest tests
```

The tests run the example scripts and the code above. Building the documentation runs the code of its pages:

```
pip install ".[docs]"
python -m sphinx -W -b html docs docs/_build/html
```
