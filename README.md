[![CI testing](https://github.com/fusion-energy/openmc-plasma-source/actions/workflows/ci.yml/badge.svg)](https://github.com/fusion-energy/openmc-plasma-source/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/fusion-energy/openmc-plasma-source/branch/main/graph/badge.svg?token=kDvWo6NGue)](https://codecov.io/gh/fusion-energy/openmc-plasma-source) [![PyPI version](https://badge.fury.io/py/openmc-plasma-source.svg)](https://badge.fury.io/py/openmc-plasma-source)

# OpenMC-plasma-source

This python-based package offers a collection of pre-built [OpenMC](https://github.com/openmc-dev/openmc) neutron sources for fusion applications.

## What this adds to OpenMC

OpenMC has a tokamak and a stellarator source. They sample neutrons along the flux surfaces of the plasma, from an emission and an energy distribution that the user gives for each radius. This package works out what to give them from the parameters of the plasma, and returns the OpenMC source ready to use.

| | OpenMC | This package adds |
| --- | --- | --- |
| Emission at each radius | Samples the values it is given | Finds them from the ion density, ion temperature and fuel, with profiles for L, H and A confinement mode |
| Energies at each radius | Samples the distribution it is given | Finds it from the ion temperature at that radius |
| Reactions | Has Gaussian peaks for D+T and D+D | D+T, D+D and T+T neutrons, each with its own share at each radius. D+D and T+T make 1.2% of the neutrons in the tokamak example below |
| Shape of the D+T and D+D peaks | Gaussian | Slightly lopsided, as in an exact calculation from the collisions of the ions. At 20 keV a Gaussian has 14% too few D+T neutrons more than 3 standard deviations above the mean |
| Normalising tallies | Takes a source strength | Finds the neutrons per second, the fusion power and the plasma volume |
| Stellarator shapes | Reads files of VMEC, and files of DESC if DESC is installed, which does not support Windows | Reads files of VMEC, VMEC++ and DESC with none of them installed, so on Windows too. Also makes a rotating ellipse from a few numbers |
| Other sources | | Point and ring sources with the energies of a plasma, and a file of the same neutrons for [another code](#same-neutrons-in-another-code) |

If the emission and energies at each radius are already known, for example from a plasma code, they can go straight into the OpenMC sources without this package.

### Why the energies are better

OpenMC has functions for a Gaussian peak of D+T or D+D neutrons at one temperature. The energies of a plasma differ from that in three ways, and this package has all three. None of them needs an extra argument, as they follow from the ion temperature and the fuel.

![Neutron energies of a D-T plasma at 20 keV](https://raw.githubusercontent.com/fusion-energy/openmc-plasma-source/main/examples/neutron_energies.png)

1. **Three reactions make neutrons, not one.** Fuel of deuterium and tritium also has D+D and T+T reactions. D+D neutrons are near 2.5 MeV. A T+T reaction makes two neutrons that share their energy with an alpha particle, so they have any energy up to about 9 MeV, where a D+T source has nothing. The share of each reaction depends on the temperature, so it changes from the centre of the plasma to the edge. In fuel with more tritium, or with only deuterium, these neutrons are no longer few.
2. **The peak changes with radius.** Hotter ions move faster and spread the neutron energies. In the example below the D+T peak has a standard deviation of 512 keV in the centre, where the ions are at 45.9 keV, and 169 keV where they are at 5 keV. The source has the peaks for the ion temperature at each of 201 radii.
3. **The peaks are lopsided.** The reaction gives the neutron a speed, and the motion of the two ions adds to it or takes away from it. That makes the *speed* of the neutrons a Gaussian. The energy goes with the square of the speed, so its peak leans: more neutrons are far above the mean than far below it. More than 3 standard deviations from the mean, a Gaussian has these errors against an exact calculation from the collisions of the ions:

   | D+T peak | Gaussian, above the mean | Gaussian, below the mean | This package |
   | --- | --- | --- | --- |
   | 10 keV | 11% too few | 12% too many | within 2% |
   | 20 keV | 14% too few | 18% too many | within 2% |
   | 45.9 keV | 21% too few | 30% too many | within 3% |

How much each one changes depends on the result. For the D-T plasma of the example below:

- Without T+T neutrons, the rates of reactions that need 14 MeV neutrons are 0.7% too high for each neutron of the source, and there are no neutrons at all between about 4 and 11 MeV.
- With one temperature for the whole plasma, the Fe54 (n,2n) rate is 22% too low at 20 keV and 13% too high at the 45.9 keV of the centre. Its threshold is close to the D+T peak. Reactions with a lower threshold, such as Fe56 (n,2n), hardly change.
- The lopsided shape shows in a neutron spectrum, such as that of a spectrometer that measures the ion temperature. It changes reaction rates by 0.2% or less.

Tritium breeding and heating change by less than 1%. The [script of the figure](https://github.com/fusion-energy/openmc-plasma-source/blob/main/examples/plot_neutron_energies.py) can be run for other temperatures and fuels.

### The same physics in yamc

The physics comes from [fusion_neutron_utils](https://github.com/fusion-energy/fusion_neutron_utils), which has no dependency on OpenMC. The tokamak and stellarator sources of [yamc](https://github.com/fusion-neutronics/yamc-and-yani), another Monte Carlo neutron transport code, use it too. With the same plasma parameters both codes start from the same plasma shape, emission and neutron energies. That makes the codes easier to compare, as a difference in the results then comes from the transport or the nuclear data and not from the source.

## Installation

OpenMC is required to use this package.

To install openmc_plasma_source, simply run:
```
pip install openmc_plasma_source
```

## Usage

### Tokamak Source

Create a source with a spatial and temperature distribution of a tokamak plasma.
The function returns an `openmc.TokamakSource`, plasma volume, and fusion power.
It needs OpenMC 0.16.0 or newer. OpenMC samples positions along the flux surfaces
of the plasma. The neutron emission and the energy distribution at each radius
come from the ion density, the ion temperature and the fuel, with the D+T, D+D and
T+T neutrons of
[fusion_neutron_utils](https://github.com/fusion-energy/fusion_neutron_utils). The
strength of the returned source, `my_source.strength`, is the total neutron
emission rate of the plasma, which can be used to normalise tallies (OpenMC
tally results are per source neutron).

The equations implemented here are taken from [this paper](https://doi.org/10.1016/j.fusengdes.2012.02.025).

```python
from openmc_plasma_source import tokamak_source

make_source = tokamak_source(
    elongation=1.557,
    ion_density_centre=1.09e20,
    ion_density_pedestal=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6,
    major_radius=906,
    minor_radius=292.258,
    pedestal_radius=0.8 * 292.258,
    mode="H",
    shafranov_factor=44.789,  # cm
    triangularity=0.270,
    fuel={"D": 0.5, "T": 0.5},
)
my_source = make_source.source
```

These arguments are optional:

- `start_angle`: toroidal start angle in radians, 0 by default
- `rotation_angle`: toroidal extent in radians, the full torus by default
- `vertical_shift`: height of the plasma centre above Z = 0 in cm, 0 by default

The plasma volume and total fusion power are returned separately:

```python
print(make_source.plasma_volume)  # plasma volume in m^3
print(make_source.fusion_power)   # total fusion power in MW
```

For a more complete example check out the [example script](https://github.com/fusion-energy/openmc-plasma-source/blob/main/examples/tokamak_source_example.py).

Neutrons sampled from the source, for two toroidal sectors ([script](https://github.com/fusion-energy/openmc-plasma-source/blob/main/examples/tokamak_source_plot.py)):

![Birth positions and energies of neutrons from a tokamak source](https://raw.githubusercontent.com/fusion-energy/openmc-plasma-source/main/examples/tokamak_source.png)

### Stellarator Source

Create a source with the shape of a stellarator plasma. The function returns an
`openmc.StellaratorSource`, plasma volume, and fusion power, like `tokamak_source`.
It needs OpenMC 0.16.1 or newer, which is the development version until that is
released.

The simplest shape is an ellipse that turns around the axis:

```python
from openmc_plasma_source import rotating_ellipse, stellarator_source

shape = rotating_ellipse(
    major_radius=1000,
    minor_radius=150,
    elongation=2,
    num_field_periods=5,
)
make_source = stellarator_source(
    shape=shape,
    ion_density_centre=1.09e20,
    ion_density_pedestal=1.09e20,
    ion_density_peaking_factor=1,
    ion_density_separatrix=3e19,
    ion_temperature_centre=45.9e3,
    ion_temperature_pedestal=6.09e3,
    ion_temperature_separatrix=0.1e3,
    ion_temperature_peaking_factor=8.06,
    ion_temperature_beta=6,
    pedestal_rho=0.8,
    mode="H",
    fuel={"D": 0.5, "T": 0.5},
)
my_source = make_source.source
```

The shape can also come from an equilibrium of VMEC, VMEC++ or
[DESC](https://github.com/PlasmaControl/DESC). Only the output file is needed. None of the
codes has to be installed, so this works on Windows too:

```python
from openmc_plasma_source import shape_from_desc, shape_from_vmec

shape = shape_from_vmec("wout_plasma.nc")
shape = shape_from_desc("plasma_output.h5")
```

Or from coefficients in cm, with the modes as DESC has them in `R_lmn` and `Z_lmn`:

```python
from openmc_plasma_source import StellaratorShape

shape = StellaratorShape(
    num_field_periods=5,
    r_modes=[(0, 0, 0), (1, 1, 0), (1, 1, 1), (1, -1, -1)],  # l, m, n
    r_lmn=[1000, 150, 50, 50],
    z_modes=[(1, -1, 0), (1, -1, 1), (1, 1, -1)],
    z_lmn=[150, -50, 50],
)
```

### Same Neutrons in Another Code

To compare OpenMC with another code, both can start from the same neutrons.
`plasma_file_source` samples them from the plasma of a tokamak or stellarator source
with [fusion_neutron_utils](https://github.com/fusion-energy/fusion_neutron_utils),
which has no dependency on OpenMC, and writes them to a file:

```python
from openmc_plasma_source import plasma_file_source

my_source = plasma_file_source(
    plasma=make_source.plasma,
    path="neutrons.h5",
    num_neutrons=1_000_000,
)
```

### Ring Source

Create a ring source with temperature distribution of a 20,000 eV plasma.

```python
import math

from openmc_plasma_source import fusion_ring_source

my_source = fusion_ring_source(
    radius=700,
    start_angle=0.0,            # toroidal start angle in radians
    rotation_angle=2 * math.pi, # toroidal extent in radians (360deg source)
    temperature=20000.0,
    fuel={"D": 0.5, "T": 0.5},
)
```

### Point Source

Create a point source with temperature distribution of a 20,000 eV plasma.

```python
from openmc_plasma_source import fusion_point_source

my_source = fusion_point_source(
    coordinate=(0, 0, 0),
    temperature=20000.0,
    fuel={"D": 0.09, "T": 0.91},  # note this is mainly tritium fuel so that TT reactions are more likely
)
```

## Testing

The tests also run the scripts in the
[examples](https://github.com/fusion-energy/openmc-plasma-source/tree/main/examples)
folder and the Python code of this README. To run them

```
pip install "openmc_plasma_source[tests]"
pytest tests
```
