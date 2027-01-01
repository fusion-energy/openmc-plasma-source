# Examples

Complete scripts, from the
[examples](https://github.com/fusion-energy/openmc-plasma-source/tree/main/examples) folder.
They run in the tests, so they work with this version. Those that plot neutrons in 3D need
[openmc_source_plotter](https://github.com/fusion-energy/openmc_source_plotter).

The line with `cross_sections` gives OpenMC a small file that comes with the examples, as these
models have no materials. Leave it out to use your own nuclear data.

## Sources in a model

:::{dropdown} Tokamak source
```{literalinclude} ../examples/tokamak_source_example.py
```
:::

:::{dropdown} Stellarator source
```{literalinclude} ../examples/stellarator_source_example.py
```
:::

:::{dropdown} Ring source
```{literalinclude} ../examples/ring_source_example.py
```
:::

:::{dropdown} Point source
```{literalinclude} ../examples/point_source_example.py
```
:::

## Two sectors of a tokamak

Birth positions of neutrons from two sectors, coloured by their energy. One of them crosses the
angle where the torus starts.

```{image} ../examples/tokamak_source.png
:alt: Birth positions and energies of neutrons from two sectors of a tokamak plasma
```

:::{dropdown} Script
```{literalinclude} ../examples/tokamak_source_plot.py
```
:::

## A stellarator

Birth positions of neutrons in an ellipse that turns around the axis, coloured by their energy.
Give the script a file of VMEC, VMEC++ or DESC to plot the neutrons of that plasma instead.

```{image} ../examples/stellarator_source.png
:alt: Birth positions and energies of neutrons in a stellarator plasma
```

:::{dropdown} Script
```{literalinclude} ../examples/stellarator_source_plot.py
```
:::

## Plots of the plasma and the energies

:::{dropdown} Neutron energies, and how they differ from a Gaussian
```{literalinclude} ../examples/plot_neutron_energies.py
```
:::

:::{dropdown} Neutron energies of different fuels
```{literalinclude} ../examples/plot_energy_spectra.py
```
:::

:::{dropdown} Ion temperature in a tokamak
```{literalinclude} ../examples/plot_tokamak_ion_temperature.py
```
:::

:::{dropdown} Neutron emission in a tokamak
```{literalinclude} ../examples/plot_tokamak_neutron_source_density.py
```
:::

:::{dropdown} Ring sources over different angles
```{literalinclude} ../examples/ring_source_angles_plot.py
```
:::
