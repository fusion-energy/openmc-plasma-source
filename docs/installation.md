# Installation

```bash
pip install openmc_plasma_source
```

This installs everything except OpenMC, which has its own
[installation instructions](https://docs.openmc.org/en/stable/quickinstall.html).

| Source | OpenMC version |
| --- | --- |
| [Tokamak](sources/tokamak.md) | 0.16.0 or newer |
| [Stellarator](sources/stellarator.md) | 0.16.1 or newer, which is the development version until that is released |
| [Ring and point](sources/ring_and_point.md) | Any recent version |

With an older OpenMC, the tokamak and stellarator sources stop with a message that says which
version they need.

One way to get the development version of OpenMC is from these unofficial wheels:

```bash
pip install --extra-index-url https://shimwell.github.io/wheels openmc
```
