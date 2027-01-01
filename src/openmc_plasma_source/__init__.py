try:
    from importlib.metadata import PackageNotFoundError, version
except (ModuleNotFoundError, ImportError):
    from importlib_metadata import PackageNotFoundError, version
try:
    __version__ = version("openmc_plasma_source")
except PackageNotFoundError:
    from setuptools_scm import get_version

    __version__ = get_version(root="..", relative_to=__file__)

__all__ = ["__version__"]

from .equilibrium import shape_from_desc, shape_from_vmec
from .file_source import plasma_file_source
from .fuel_types import get_neutron_energy_distribution, get_reactions_from_fuel
from .point_source import fusion_point_source
from .ring_source import fusion_ring_source
from .stellarator_source import (
    StellaratorShape,
    StellaratorSource,
    rotating_ellipse,
    stellarator_source,
)
from .tokamak_source import *
