# API reference

Everything here can be imported from `openmc_plasma_source`. Lengths are in cm, densities in
m{sup}`-3`, temperatures in eV and angles in radians, unless a function says otherwise.

```{eval-rst}
.. currentmodule:: openmc_plasma_source
```

## Sources

```{eval-rst}
.. autofunction:: tokamak_source
.. autoclass:: TokamakSource
   :no-members:
.. autofunction:: stellarator_source
.. autoclass:: StellaratorSource
   :no-members:
.. autofunction:: fusion_ring_source
.. autofunction:: fusion_point_source
.. autofunction:: plasma_file_source
```

## Stellarator shapes

```{eval-rst}
.. autofunction:: rotating_ellipse
.. autofunction:: shape_from_vmec
.. autofunction:: shape_from_desc
.. autoclass:: StellaratorShape
   :members:
```

## Neutron energies

```{eval-rst}
.. autofunction:: get_neutron_energy_distribution
.. autofunction:: get_reactions_from_fuel
```

(tokamak-plasma)=
## Tokamak plasma

```{eval-rst}
.. autofunction:: tokamak_ion_density
.. autofunction:: tokamak_ion_temperature
.. autofunction:: tokamak_neutron_source_density
.. autofunction:: tokamak_reaction_rate
.. autofunction:: tokamak_convert_a_alpha_to_R_Z
```
