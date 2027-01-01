# openmc-plasma-source

Neutron sources of fusion plasmas for [OpenMC](https://docs.openmc.org). You describe the
plasma: its shape, ion density, ion temperature and fuel. You get back a native OpenMC
source that is ready to run.

```{raw} html
<svg class="flow" viewBox="0 0 860 210" role="img" aria-label="The shape, ion density, ion temperature and fuel of a plasma go into fusion_neutron_utils, which works out the emission and neutron energies. openmc-plasma-source passes them to OpenMC as a source. The tokamak and stellarator sources of yamc use the same physics.">
  <defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L8 4L0 8z"/></marker></defs>
  <rect x="1" y="55" width="170" height="100" rx="8"/>
  <text class="name" x="86" y="82" text-anchor="middle">Your plasma</text>
  <text class="small" x="86" y="104" text-anchor="middle">shape, fuel,</text>
  <text class="small" x="86" y="121" text-anchor="middle">ion density and</text>
  <text class="small" x="86" y="138" text-anchor="middle">ion temperature</text>
  <rect x="220" y="55" width="190" height="100" rx="8"/>
  <text class="name" x="315" y="82" text-anchor="middle">fusion_neutron_utils</text>
  <text class="small" x="315" y="104" text-anchor="middle">the physics: reaction</text>
  <text class="small" x="315" y="121" text-anchor="middle">rates, neutron energies</text>
  <text class="small" x="315" y="138" text-anchor="middle">and plasma shapes</text>
  <rect class="main" x="460" y="10" width="205" height="76" rx="8"/>
  <text class="name" x="562" y="38" text-anchor="middle">openmc-plasma-source</text>
  <text class="small" x="562" y="59" text-anchor="middle">makes it an OpenMC source</text>
  <rect x="715" y="10" width="143" height="76" rx="8"/>
  <text class="name" x="786" y="54" text-anchor="middle">OpenMC</text>
  <rect x="460" y="124" width="398" height="76" rx="8"/>
  <text class="name" x="659" y="152" text-anchor="middle">yamc</text>
  <text class="small" x="659" y="173" text-anchor="middle">its own tokamak and stellarator sources</text>
  <path d="M171 105H214" marker-end="url(#tip)"/>
  <path d="M410 90L454 58" marker-end="url(#tip)"/>
  <path d="M410 120L454 150" marker-end="url(#tip)"/>
  <path d="M665 48H709" marker-end="url(#tip)"/>
</svg>
```

::::{grid} 1 2 2 4
:gutter: 3

:::{grid-item-card} Tokamak
:link: sources/tokamak
:link-type: doc

From the radii, elongation and triangularity.
:::

:::{grid-item-card} Stellarator
:link: sources/stellarator
:link-type: doc

From a VMEC or DESC file, or a rotating ellipse.
:::

:::{grid-item-card} Ring and point
:link: sources/ring_and_point
:link-type: doc

One temperature, for quick models.
:::

:::{grid-item-card} Neutrons in a file
:link: sources/file
:link-type: doc

To start another code from the same neutrons.
:::
::::

## What it adds to OpenMC

OpenMC has a tokamak and a stellarator source. They sample positions along the flux
surfaces of the plasma very well, but the user has to give them the neutron emission and an
energy distribution for every radius. This package works those out from the plasma.

| | OpenMC | This package adds |
| --- | --- | --- |
| Emission at each radius | Samples the values it is given | Finds them from the ion density, ion temperature and fuel, in L, H or A confinement mode |
| Energies at each radius | Samples the distribution it is given | Finds it from the ion temperature at that radius |
| Reactions | Has Gaussian peaks for D+T and D+D | D+T, D+D and T+T neutrons, each with its own share at each radius |
| Shape of the peaks | Gaussian | Slightly lopsided, as in an exact calculation from the collisions of the ions |
| Tallies per second | Multiplies them by the strength it is given | Finds the strength, the neutrons per second of the plasma, with its fusion power and volume |
| Stellarator shapes | Reads files of VMEC, and files of DESC if DESC is installed, which does not support Windows | Reads files of VMEC, VMEC++ and DESC with none of them installed, so on Windows too |

[Neutron energies](energies.md) explains why the energies are better and when that matters.
[What OpenMC gets](openmc.md) shows what goes into the source, and when OpenMC alone is
enough.

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
```

```{toctree}
:hidden:
:caption: Sources

sources/tokamak
sources/stellarator
sources/ring_and_point
sources/file
```

```{toctree}
:hidden:
:caption: Physics

energies
openmc
shared_physics
```

```{toctree}
:hidden:
:caption: Reference

examples
api
```
