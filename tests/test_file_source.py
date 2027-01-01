import h5py
import numpy as np
import openmc
import pytest

from openmc_plasma_source import plasma_file_source, tokamak_source

from .sampling import assert_mean, sample

NUM_NEUTRONS = 200_000


@pytest.fixture(scope="module")
def tokamak():
    return tokamak_source(
        elongation=1.557,
        ion_density_centre=1.09e20,
        ion_density_peaking_factor=1,
        ion_density_pedestal=1.09e20,
        ion_density_separatrix=3e19,
        ion_temperature_centre=45.9e3,
        ion_temperature_peaking_factor=8.06,
        ion_temperature_beta=6,
        ion_temperature_pedestal=6.09e3,
        ion_temperature_separatrix=0.1e3,
        major_radius=906,
        minor_radius=292.258,
        pedestal_radius=0.8 * 292.258,
        mode="H",
        shafranov_factor=0.44789,
        triangularity=0.270,
    )


def test_file_has_the_sampled_neutrons(tokamak, tmp_path):
    """Every neutron is in the file as it was sampled, with an isotropic direction"""
    source = plasma_file_source(tokamak.plasma, tmp_path / "a.h5", NUM_NEUTRONS, seed=3)
    assert isinstance(source, openmc.FileSource)
    assert source.strength == pytest.approx(tokamak.source.strength)
    positions, energies = tokamak.plasma.sample(NUM_NEUTRONS, seed=3)
    with h5py.File(tmp_path / "a.h5") as file:
        bank = file["source_bank"][()]
    np.testing.assert_array_equal(
        np.stack([bank["r"][name] for name in "xyz"], axis=-1), positions
    )
    np.testing.assert_array_equal(bank["E"], energies)
    assert np.all(bank["wgt"] == 1.0)
    assert len(np.unique(bank["particle"])) == 1

    u, v, w = (bank["u"][name] for name in "xyz")
    np.testing.assert_allclose(u**2 + v**2 + w**2, 1.0, rtol=1e-12)
    for cosine in (u, v, w):
        assert_mean(cosine, 0.0)
        assert_mean(cosine**2, 1 / 3)
    for product in (u * v, v * w, w * u):
        assert_mean(product, 0.0)
    # Not related to where the neutron is born or to its energy
    for other in (*positions.T, energies):
        for cosine in (u, v, w):
            assert abs(np.corrcoef(cosine, other)[0, 1]) < 4 / NUM_NEUTRONS**0.5


def test_openmc_reads_the_file(tokamak, tmp_path):
    """OpenMC starts neutrons that are in the file and nowhere else"""
    source = plasma_file_source(tokamak.plasma, tmp_path / "b.h5", 1000)
    _, z, _, energies = sample(source, 2000)
    positions, expected = tokamak.plasma.sample(1000)
    neutrons = set(zip(positions[:, 2], expected))
    assert set(zip(z, energies)) <= neutrons


def test_same_plasma_as_the_source(tokamak, tmp_path):
    """The file and the source that OpenMC samples itself are the same plasma"""
    source = plasma_file_source(tokamak.plasma, tmp_path / "c.h5", NUM_NEUTRONS)
    with h5py.File(source.path) as file:
        bank = file["source_bank"][()]
    radius = np.hypot(bank["r"]["x"], bank["r"]["y"])
    for samples, expected in zip(
        sample(tokamak.source, NUM_NEUTRONS),
        (radius, bank["r"]["z"], None, bank["E"]),
    ):
        if expected is not None:
            error = np.hypot(np.std(samples), np.std(expected)) / NUM_NEUTRONS**0.5
            assert abs(np.mean(samples) - np.mean(expected)) < 4 * error
