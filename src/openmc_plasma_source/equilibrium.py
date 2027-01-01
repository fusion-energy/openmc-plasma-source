"""Plasma shapes from the output files of equilibrium codes"""

from os import PathLike
from typing import Dict, Union

import h5py
import numpy as np
from fusion_neutron_utils import StellaratorShape
from numpy.typing import NDArray
from scipy.io import netcdf_file

_M_TO_CM = 100.0


def _read_wout(path: Union[str, PathLike]) -> Dict[str, NDArray]:
    """The arrays of a VMEC wout file, which is NetCDF 3 or, if it is NetCDF 4, HDF5"""
    names = ("nfp", "xm", "xn", "rmnc", "zmns", "rmns", "zmnc")
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as file:
            return {name: np.array(file[name]) for name in names if name in file}
    with netcdf_file(str(path), mmap=False) as file:
        return {
            name: np.array(file.variables[name][()], dtype=float)
            for name in names
            if name in file.variables
        }


def shape_from_vmec(path: Union[str, PathLike]) -> StellaratorShape:
    """
    The shape of a plasma from the wout file of VMEC or VMEC++. Neither needs to be
    installed.

    The shape is a smooth fit to the flux surfaces of the file. Its fit_error is the
    furthest that it is from them in cm.

    Args:
        path: The wout file, in NetCDF 3 or NetCDF 4 format

    Returns:
        The shape for stellarator_source
    """
    wout = _read_wout(path)
    missing = [k for k in ("nfp", "xm", "xn", "rmnc", "zmns") if k not in wout]
    if missing:
        raise ValueError(f"{path} is not a VMEC wout file, it has no {missing[0]}")
    lengths = {
        name: wout[name] * _M_TO_CM
        for name in ("rmnc", "zmns", "rmns", "zmnc")
        if name in wout and np.any(wout[name])
    }
    return StellaratorShape.from_vmec(
        int(wout["nfp"]), wout["xm"], wout["xn"], **lengths
    )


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
    with h5py.File(path, "r") as file:
        equilibrium = file
        if "_equilibria" in file:
            family = file["_equilibria"]
            equilibrium = family[max((k for k in family if k.isdigit()), key=int)]
        if "_R_lmn" not in equilibrium:
            raise ValueError(f"{path} is not a DESC output file, it has no _R_lmn")
        return StellaratorShape(
            int(equilibrium["_NFP"][()]),
            r_modes=equilibrium["_R_basis/_modes"][()].astype(int).tolist(),
            r_lmn=equilibrium["_R_lmn"][()] * _M_TO_CM,
            z_modes=equilibrium["_Z_basis/_modes"][()].astype(int).tolist(),
            z_lmn=equilibrium["_Z_lmn"][()] * _M_TO_CM,
        )
