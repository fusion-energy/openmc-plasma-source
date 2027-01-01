import h5py
import numpy as np
import pytest
from scipy.io import netcdf_file

from openmc_plasma_source import StellaratorShape, shape_from_desc, shape_from_vmec
from openmc_plasma_source.stellarator_source import _helical_modes

from .test_stellarator_source import ASYMMETRIC, ELLIPSE


def assert_same_surfaces(shape, expected, atol):
    """Both shapes have the same Fourier series at a few flux surfaces"""
    assert shape.num_field_periods == expected.num_field_periods
    for rho in (0.0, 0.3, 0.8, 1.0):
        have, want = shape.surface_modes(rho), expected.surface_modes(rho)
        for modes, values in ((0, 1), (2, 3)):
            have_terms = dict(zip(map(tuple, have[modes].tolist()), have[values]))
            want_terms = dict(zip(map(tuple, want[modes].tolist()), want[values]))
            for mode in have_terms.keys() | want_terms.keys():
                assert have_terms.get(mode, 0.0) == pytest.approx(
                    want_terms.get(mode, 0.0), abs=atol
                )


def write_desc(group, shape):
    """What DESC writes of an equilibrium, as far as its shape goes"""
    group["_NFP"] = shape.num_field_periods
    for name in ("r", "z"):
        modes = getattr(shape, f"{name}_modes")
        group[f"_{name.upper()}_basis/_modes"] = modes.astype(float)
        group[f"_{name.upper()}_lmn"] = getattr(shape, f"{name}_lmn") / 100


def wout_arrays(shape, surfaces=40):
    """The arrays of a VMEC wout file with the surfaces of a shape"""
    rho = np.sqrt(np.linspace(0, 1, surfaces))
    series = [shape.surface_modes(r) for r in rho]
    r = _helical_modes(series[0][0], np.array([s[1] for s in series]))
    z = _helical_modes(series[0][2], np.array([s[3] for s in series]))
    modes = sorted(r.keys() | z.keys())
    zero = np.zeros((2, surfaces))
    tables = {
        name: np.stack([table.get(mode, zero)[part] for mode in modes], axis=-1) / 100
        for name, table, part in (
            ("rmnc", r, 0),
            ("rmns", r, 1),
            ("zmnc", z, 0),
            ("zmns", z, 1),
        )
    }
    periods = shape.num_field_periods
    return {
        "nfp": np.array(periods),
        "xm": np.array([float(m) for m, _ in modes]),
        "xn": np.array([float(n * periods) for _, n in modes]),
        **tables,
    }


@pytest.mark.parametrize("shape", [ELLIPSE, ASYMMETRIC])
def test_desc_equilibrium(shape, tmp_path):
    with h5py.File(tmp_path / "one.h5", "w") as file:
        write_desc(file, shape)
    assert_same_surfaces(shape_from_desc(tmp_path / "one.h5"), shape, atol=1e-9)


def test_desc_family(tmp_path):
    """The last equilibrium of a family is used, also when there are more than 10"""
    with h5py.File(tmp_path / "family.h5", "w") as file:
        for i in range(12):
            write_desc(
                file.create_group(f"_equilibria/{i}"),
                ASYMMETRIC if i == 11 else ELLIPSE,
            )
        file["_equilibria/__class__"] = "list"
    shape = shape_from_desc(tmp_path / "family.h5")
    assert_same_surfaces(shape, ASYMMETRIC, atol=1e-9)


@pytest.mark.parametrize("file_format", ["NetCDF 3", "NetCDF 4"])
@pytest.mark.parametrize("shape", [ELLIPSE, ASYMMETRIC])
def test_vmec_equilibrium(shape, file_format, tmp_path):
    path = tmp_path / "wout_test.nc"
    arrays = wout_arrays(shape)
    if shape is ELLIPSE:
        # As VMEC writes an equilibrium with stellarator symmetry
        del arrays["rmns"], arrays["zmnc"]
    if file_format == "NetCDF 4":
        with h5py.File(path, "w") as file:
            for name, values in arrays.items():
                file[name] = values
    else:
        with netcdf_file(str(path), "w") as file:
            file.createDimension("radius", 40)
            file.createDimension("mn_mode", len(arrays["xm"]))
            for name, values in arrays.items():
                dimensions = ("radius", "mn_mode")[2 - values.ndim :]
                file.createVariable(name, "d", dimensions)[...] = values
    read = shape_from_vmec(path)
    assert isinstance(read, StellaratorShape)
    assert read.fit_error < 1e-3
    assert read.volume == pytest.approx(shape.volume, rel=1e-5)
    assert_same_surfaces(read, shape, atol=1e-3)


def test_other_files_are_refused(tmp_path):
    with h5py.File(tmp_path / "other.h5", "w") as file:
        file["something"] = 1.0
    with pytest.raises(ValueError, match="not a wout file of VMEC"):
        shape_from_vmec(tmp_path / "other.h5")
    with pytest.raises(ValueError, match="not an output file of DESC"):
        shape_from_desc(tmp_path / "other.h5")
    with pytest.raises(OSError):
        shape_from_desc(tmp_path / "missing.h5")
