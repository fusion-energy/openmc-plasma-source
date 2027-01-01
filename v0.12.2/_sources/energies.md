---
file_format: mystnb
kernelspec:
  name: python3
---

# Neutron energies

OpenMC has functions for a Gaussian peak of D+T or D+D neutrons at one temperature. The
neutrons of a plasma differ from that in three ways, and this package has all three. None of
them needs an extra argument, as they follow from the ion temperature and the fuel.

These are the energies of all neutrons of the [tokamak example](sources/tokamak.md), on a
logarithmic scale:

```{code-cell} ipython3
:tags: [remove-input]
:mystnb:
:  image:
:    alt: Energies of the neutrons of a D-T tokamak plasma. There is a D-T peak at 14 MeV, a D-D peak at 2.5 MeV a hundred times lower, and T-T neutrons from 0 to 10 MeV a thousand times lower. Gaussian D-T peaks alone have only the first.

%run figures/spectrum.py
```

## Three reactions make neutrons

Fuel of deuterium and tritium has D+D and T+T reactions as well as D+T.

| Reaction | Neutrons | Energy |
| --- | --- | --- |
| D + T → n + He4 | 1 | A peak near 14.1 MeV |
| D + D → n + He3 | 1 | A peak near 2.5 MeV |
| T + T → 2n + He4 | 2 | Anything up to about 9 MeV, as three particles share the energy |

The share of each depends on the temperature, so it changes from the centre of the plasma to the
edge. In this plasma:

```{code-cell} ipython3
:tags: [remove-cell]

import sys

sys.path.insert(0, "figures")
from style import TOKAMAK

from openmc_plasma_source import tokamak_source

result = tokamak_source(**TOKAMAK)
```

```{code-cell} ipython3
rates = result.plasma.neutron_rates
for reaction, rate in rates.items():
    print(f"{reaction:10s} {100 * rate / sum(rates.values()):6.2f}% of the neutrons")
```

They are few here, but they are the only neutrons between about 4 and 11 MeV.

(other-fuels)=
### Other fuels

In fuel with more tritium, or with only deuterium, these neutrons are no longer few. At 20 keV,
T+T neutrons are 0.4% of all neutrons in an even mix and 8% in fuel with 95% tritium:

```{code-cell} ipython3
:tags: [remove-input]
:mystnb:
:  image:
:    alt: Neutron energies of three fuels at 20 keV. With 95% tritium there are many more T-T neutrons than in an even mix. With only deuterium there is only the 2.5 MeV peak.

%run figures/fuels.py
```

The deuterium plasma has no tritium at all. The tritium that its own D+D reactions make, and
that can burn in the plasma, is not included.

## The peak changes with radius

Hotter ions move faster, which spreads the energies of the neutrons. The width of a peak is how
neutron spectrometers measure the ion temperature. The source has the energies for the
temperature at each of 201 radii:

```{code-cell} ipython3
:tags: [remove-input]
:mystnb:
:  image:
:    alt: The D-T peak at three radii. It is widest in the centre at 45.9 keV, and narrowest and highest at the pedestal at 6.09 keV.

%run figures/peak_width.py
```

OpenMC picks the radius of a neutron first and then an energy for that radius, so position and
energy go together as they do in the plasma.

(lopsided)=
## The peaks are lopsided

The reaction gives the neutron a speed, and the motion of the two ions adds to it or takes away
from it. That makes the *speed* of the neutrons a Gaussian. The energy goes with the square of
the speed, so its peak leans: more neutrons are far above the mean than far below it.

This is the D+T peak of the package, and a Gaussian with the right mean and width, against an
exact calculation. That starts from the collisions of the ions, with their thermal speeds, the
fusion cross section and relativistic kinematics:

```{code-cell} ipython3
:tags: [remove-input]
:mystnb:
:  image:
:    alt: Left, the difference from the exact D-T peak at 20 keV. A Gaussian is off by up to 0.9% of the height of the peak and the package by less than 0.1%. Right, the number of neutrons over three standard deviations above the mean. A Gaussian has 96% of them at 2 keV and 79% at 50 keV. The package stays within 3% of the exact number.

%run figures/peak_shape.py
```

More than 3 standard deviations from the mean, the errors are:

| D+T peak | Gaussian, above the mean | Gaussian, below the mean | This package |
| --- | --- | --- | --- |
| 10 keV | 11% too few | 12% too many | within 2% |
| 20 keV | 14% too few | 18% too many | within 2% |
| 45.9 keV | 21% too few | 30% too many | within 3% |

OpenMC has no distribution with this shape. The package gives it two Gaussians for each peak,
which together have the right mean, width, skewness and kurtosis.

(does-it-matter)=
## Does it matter for my results?

It depends on the result. For the D-T plasma of this page:

| What is left out | Effect |
| --- | --- |
| T+T neutrons | The rates of reactions that need 14 MeV neutrons are 0.7% too high for each neutron of the source. There are no neutrons between about 4 and 11 MeV |
| The temperature at each radius | With one temperature for the whole plasma, the Fe54 (n,2n) rate is 22% too low at 20 keV and 13% too high at the 45.9 keV of the centre. Its threshold is close to the D+T peak. Reactions with a lower threshold, such as Fe56 (n,2n), hardly change |
| The lopsided shape | Shows in a neutron spectrum, such as that of a spectrometer that measures the ion temperature. Reaction rates change by 0.2% or less |

Tritium breeding and heating change by less than 1%. For those, a simpler source is often good
enough, as long as its strength is right.

The effects are larger in fuel that is not an even mix of deuterium and tritium. A tritium-rich
plasma without its T+T neutrons lacks a real part of its source.

## Where the numbers come from

Everything on this page is calculated by
[fusion_neutron_utils](shared_physics.md) from published data:

| Quantity | Source |
| --- | --- |
| Reaction rates of D+T and D+D | [Bosch and Hale (1992)](https://doi.org/10.1088/0029-5515/32/4/I07) |
| Mean and width of the D+T and D+D peaks | [Ballabio et al. (1998)](https://doi.org/10.1088/0029-5515/38/11/310) |
| Reaction rate and spectrum of T+T | Data of [NeSST](https://github.com/aidancrilly/NeSST), the rate from Hale |
| Density and temperature profiles | [Fausser et al. (2012)](https://doi.org/10.1016/j.fusengdes.2012.02.025) |

Two things are left out. The ions have the speeds of a thermal plasma, so fast ions from heating
beams are not included. The fuel mix is the same at every radius.
