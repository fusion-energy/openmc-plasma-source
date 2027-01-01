"""Plasma shapes from the output files of equilibrium codes"""

from os import PathLike
from typing import Union

from fusion_neutron_utils import StellaratorShape


def shape_from_vmec(path: Union[str, PathLike]) -> StellaratorShape:
    """
    The shape of a plasma from the wout file of VMEC or VMEC++. Neither needs to be
    installed.

    The shape is a smooth fit to the flux surfaces of the file. Its fit_error is the
    furthest that it is from them in cm.

    Args:
        path: The wout file, in any NetCDF format

    Returns:
        The shape for stellarator_source
    """
    return StellaratorShape.from_vmec_file(path)


def shape_from_desc(path: Union[str, PathLike]) -> StellaratorShape:
    """
    The shape of a plasma from an HDF5 output file of DESC, which does not need to be
    installed.

    Args:
        path: The file, with one equilibrium or with the family that DESC solved on
            the way to the last one, which is used

    Returns:
        The shape for stellarator_source
    """
    return StellaratorShape.from_desc_file(path)
