import warnings
from pathlib import Path

import numpy as np
import openmc
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from openmc_plasma_source import (
    get_neutron_energy_distribution,
    tokamak_convert_a_alpha_to_R_Z,
    tokamak_ion_density,
    tokamak_ion_temperature,
    tokamak_neutron_source_density,
    tokamak_source,
)

# OpenMC needs a library to start, but the tests have no materials
openmc.config["cross_sections"] = (
    Path(__file__).parents[1].resolve() / "examples" / "cross_sections.xml"
)


def sample(source, n_samples=100_000):
    """Cylindrical R, Z and phi (cm, radians) and energies (eV) sampled by OpenMC"""
    sphere = openmc.Sphere(r=1e5, boundary_type="vacuum")
    model = openmc.Model(
        geometry=openmc.Geometry([openmc.Cell(region=-sphere)]),
        settings=openmc.Settings(
            run_mode="fixed source", batches=1, particles=1, source=[source]
        ),
    )
    particles = model.sample_external_source(n_samples, prn_seed=1)
    x, y, z = np.array([particle.r for particle in particles]).T
    energies = np.array([particle.E for particle in particles])
    return np.hypot(x, y), z, np.arctan2(y, x) % (2 * np.pi), energies


def assert_mean(samples, expected):
    """The mean of the samples is within 4 standard errors of the expected one"""
    standard_error = np.std(samples) / np.sqrt(len(samples))
    assert abs(np.mean(samples) - expected) < 4 * standard_error


@pytest.fixture
def tokamak_args_dict():
    """Returns a dict of realistic inputs for tokamak_source"""
    args_dict = {
        "elongation": 1.557,
        "triangularity": 0.270,
        "major_radius": 9.06,
        "minor_radius": 2.92258,
        "pedestal_radius": 0.8 * 2.92258,
        "shafranov_factor": 0.44789,
        "ion_density_centre": 1.09e20,
        "ion_density_peaking_factor": 1,
        "ion_density_pedestal": 1.09e20,
        "ion_density_separatrix": 3e19,
        "ion_temperature_centre": 45.9e3,  # eV, as tokamak_source expects
        "ion_temperature_peaking_factor": 8.06,
        "ion_temperature_pedestal": 6.09e3,
        "ion_temperature_separatrix": 0.1e3,
        "mode": "H",
        "ion_temperature_beta": 6,
    }
    return args_dict


@pytest.fixture
def tokamak_source_example(tokamak_args_dict):
    """Returns a tokamak_source with realistic inputs"""
    return tokamak_source(**tokamak_args_dict).source


def test_creation(tokamak_source_example):
    """Tests that tokamak_source returns an openmc.TokamakSource"""
    assert isinstance(tokamak_source_example, openmc.TokamakSource)


def test_old_openmc(tokamak_args_dict, monkeypatch):
    """An OpenMC without TokamakSource gives an error that says what is needed"""
    monkeypatch.delattr(openmc, "TokamakSource")
    with pytest.raises(RuntimeError, match="OpenMC 0.16.0"):
        tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize(
    "minor_radius,major_radius", [(3.0, 10.0), (3.0, 100), (3.0, 3.00001)]
)
def test_major_radius(tokamak_args_dict, minor_radius, major_radius):
    """Checks that tokamak_source creation accepts valid major radius"""
    tokamak_args_dict["minor_radius"] = minor_radius
    tokamak_args_dict["major_radius"] = major_radius
    tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize(
    "minor_radius,major_radius", [(3, 3), (3, 1), (3, -5), (3, "hello world")]
)
def test_bad_major_radius(tokamak_args_dict, minor_radius, major_radius):
    """Checks that tokamak_source creation rejects invalid major radius"""
    tokamak_args_dict["minor_radius"] = minor_radius
    tokamak_args_dict["major_radius"] = major_radius
    with pytest.raises((ValueError, TypeError)):
        tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize(
    "major_radius,minor_radius", [(10.0, 3.0), (10.0, 9.9), (10.0, 0.1)]
)
def test_minor_radius(tokamak_args_dict, major_radius, minor_radius):
    """Checks that tokamak_source creation accepts valid minor radius"""
    tokamak_args_dict["major_radius"] = major_radius
    tokamak_args_dict["minor_radius"] = minor_radius
    # Set shafranov factor to 0 and pedestal factor to 0.8*minor_radius for safety
    tokamak_args_dict["pedestal_radius"] = 0.8 * minor_radius
    tokamak_args_dict["shafranov_factor"] = 0.0
    tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize(
    "major_radius,minor_radius",
    [(10.0, 10.0), (10.0, 20.0), (10.0, 0), (10.0, -6), (10.0, "hello world")],
)
def test_bad_minor_radius(tokamak_args_dict, major_radius, minor_radius):
    """Checks that tokamak_source creation rejects invalid minor radius"""
    tokamak_args_dict["major_radius"] = major_radius
    tokamak_args_dict["minor_radius"] = minor_radius
    with pytest.raises((ValueError, TypeError)):
        tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize("elongation", [1.0, 1.667, 0.5, 20, 0.001])
def test_elongation(tokamak_args_dict, elongation):
    """Checks that tokamak_source creation accepts valid elongation"""
    tokamak_args_dict["elongation"] = elongation
    tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize("elongation", [0, -5, "hello world"])
def test_bad_elongation(tokamak_args_dict, elongation):
    """Checks that tokamak_source creation rejects invalid elongation"""
    tokamak_args_dict["elongation"] = elongation
    with pytest.raises((ValueError, TypeError)):
        tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize("triangularity", [0.0, 0.5, 0.9, 1.0, -0.5, -0.9, -1.0])
def test_triangularity(tokamak_args_dict, triangularity):
    """Checks that tokamak_source creation accepts valid triangularity"""
    tokamak_args_dict["triangularity"] = triangularity
    tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize("triangularity", [1.1, -1.1, 10, -10, "hello world"])
def test_bad_triangularity(tokamak_args_dict, triangularity):
    """Checks that tokamak_source creation rejects invalid triangularity"""
    tokamak_args_dict["triangularity"] = triangularity
    with pytest.raises((ValueError, TypeError)):
        tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize(
    "major_radius,minor_radius,shaf",
    [
        (10.0, 3.0, 0),
        (10.0, 3.0, 1.0),
        (10.0, 3.0, 1.49),
        (10.0, 5.0, 2.49),
    ],
)
def test_shafranov_factor(tokamak_args_dict, major_radius, minor_radius, shaf):
    """Checks that tokamak_source creation accepts valid Shafranov factor"""
    tokamak_args_dict["major_radius"] = major_radius
    tokamak_args_dict["minor_radius"] = minor_radius
    tokamak_args_dict["pedestal_radius"] = 0.8 * minor_radius
    tokamak_args_dict["shafranov_factor"] = shaf
    tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize(
    "major_radius,minor_radius,shaf",
    [
        (10.0, 3.0, 3.0),
        (10.0, 3.0, -1.0),
        (10.0, 3.0, -3.0),
        (10.0, 3.0, 1.5),
        (10.0, 3.0, -1.5),
        (10.0, 5.0, 2.5),
        (10.0, 5.0, -2.5),
    ],
)
def test_bad_shafranov_factor(tokamak_args_dict, major_radius, minor_radius, shaf):
    """Checks that tokamak_source creation rejects invalid Shafranov factor"""
    tokamak_args_dict["major_radius"] = major_radius
    tokamak_args_dict["minor_radius"] = minor_radius
    tokamak_args_dict["pedestal_radius"] = 0.8 * minor_radius
    tokamak_args_dict["shafranov_factor"] = shaf
    with pytest.raises((ValueError, TypeError)):
        tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize(
    "start_angle, rotation_angle",
    [
        (0, 1),
        (0, 2 * np.pi),
        (np.pi / 4, np.pi / 2),
        (-np.pi, np.pi),
        (3 * np.pi / 4, -np.pi / 4),
        (7 * np.pi / 4, np.pi / 2),  # crosses the 0 / 2*pi seam
    ],
)
def test_angles(tokamak_args_dict, start_angle, rotation_angle):
    """Neutrons are born evenly over the sector, and its strength is its share of the
    neutron rate of the full torus."""
    full_torus = tokamak_source(**tokamak_args_dict)
    sector = tokamak_source(
        **tokamak_args_dict, start_angle=start_angle, rotation_angle=rotation_angle
    )
    share = abs(rotation_angle) / (2 * np.pi)
    assert sector.source.strength == pytest.approx(full_torus.source.strength * share)
    assert sector.fusion_power == pytest.approx(full_torus.fusion_power * share)
    assert sector.plasma_volume == pytest.approx(full_torus.plasma_volume * share)

    phi = sample(sector.source, 20_000)[2]
    start = min(start_angle, start_angle + rotation_angle)
    turned = (phi - start) % (2 * np.pi)
    assert turned.max() <= abs(rotation_angle)
    assert_mean(turned, abs(rotation_angle) / 2)


@pytest.mark.parametrize("start_angle", [3 * np.pi, -3 * np.pi, "hello", (0, 1)])
def test_bad_start_angle(tokamak_args_dict, start_angle):
    """Checks that invalid start_angle values are rejected"""
    tokamak_args_dict["start_angle"] = start_angle
    with pytest.raises((ValueError, TypeError)):
        tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize("rotation_angle", [3 * np.pi, -3 * np.pi, 0, "hello", (0, 1)])
def test_bad_rotation_angle(tokamak_args_dict, rotation_angle):
    """Checks that invalid rotation_angle values are rejected"""
    tokamak_args_dict["rotation_angle"] = rotation_angle
    with pytest.raises((ValueError, TypeError)):
        tokamak_source(**tokamak_args_dict)


def test_ion_density(tokamak_args_dict):
    # test with values of r that are within acceptable ranges.
    r = np.linspace(0.0, tokamak_args_dict["minor_radius"], 100)
    density = tokamak_ion_density(
        r=r,
        mode="L",
        ion_density_centre=tokamak_args_dict["ion_density_centre"],
        ion_density_peaking_factor=tokamak_args_dict["ion_density_peaking_factor"],
        ion_density_pedestal=tokamak_args_dict["ion_density_pedestal"],
        minor_radius=tokamak_args_dict["minor_radius"],
        pedestal_radius=tokamak_args_dict["pedestal_radius"],
        ion_density_separatrix=tokamak_args_dict["ion_density_separatrix"],
    )
    assert isinstance(r, np.ndarray)
    assert len(density) == len(r)
    assert np.all(np.isfinite(density))


def test_bad_ion_density(tokamak_args_dict):
    # It should fail if given a negative r
    with pytest.raises(ValueError) as excinfo:
        r = [0, 5, -6]
        tokamak_ion_density(
            r=r,
            mode="L",
            ion_density_centre=tokamak_args_dict["ion_density_centre"],
            ion_density_peaking_factor=tokamak_args_dict["ion_density_peaking_factor"],
            ion_density_pedestal=tokamak_args_dict["ion_density_pedestal"],
            minor_radius=tokamak_args_dict["minor_radius"],
            pedestal_radius=tokamak_args_dict["pedestal_radius"],
            ion_density_separatrix=tokamak_args_dict["ion_density_separatrix"],
        )
    assert "must not be negative" in str(excinfo.value)


def test_fixture_temperatures_give_fusion_neutrons(tokamak_args_dict):
    """tokamak_source takes eV. If the fixture temperatures are keV values
    passed as eV (45.9 eV core), the neutron rate collapses to about 1e-5 per
    second. At 45.9 keV it is about 1e15 per second, so a rate above 1 per
    second catches a units regression."""
    source = tokamak_source(**tokamak_args_dict).source
    assert source.strength > 1.0


def test_ion_temperature(tokamak_args_dict, tokamak_source_example):
    # test with values of r that are within acceptable ranges.
    r = np.linspace(0.0, 2.9, 100)
    temperature = _ion_temperature(tokamak_args_dict, r, tokamak_args_dict["mode"])
    assert isinstance(temperature, np.ndarray)
    assert len(temperature) == len(r)
    assert np.all(np.isfinite(temperature))


def test_bad_ion_temperature(tokamak_args_dict):
    # It should fail if given a negative r
    with pytest.raises(ValueError) as excinfo:
        r = [0, 5, -6]
        _ion_temperature(tokamak_args_dict, r, tokamak_args_dict["mode"])
    assert "must not be negative" in str(excinfo.value)


def test_convert_a_alpha_to_R_Z(tokamak_args_dict):
    # Similar to  test_source_locations_are_within_correct_range
    # Rather than going in detail, simply tests validity of inputs and outputs
    # Test with suitable values for a and alpha
    a = np.linspace(0.0, 2.9, 100)
    alpha = np.linspace(0.0, 2 * np.pi, 100)
    R, Z = tokamak_convert_a_alpha_to_R_Z(
        a=a,
        alpha=alpha,
        shafranov_factor=tokamak_args_dict["shafranov_factor"],
        minor_radius=tokamak_args_dict["minor_radius"],
        major_radius=tokamak_args_dict["major_radius"],
        triangularity=tokamak_args_dict["triangularity"],
        elongation=tokamak_args_dict["elongation"],
    )
    assert isinstance(R, np.ndarray)
    assert isinstance(Z, np.ndarray)
    assert len(R) == len(a)
    assert len(Z) == len(a)
    assert np.all(np.isfinite(R))
    assert np.all(np.isfinite(Z))


def test_bad_convert_a_alpha_to_R_Z(tokamak_args_dict):
    # Repeat test_convert_a_alpha_to_R_Z, but show that negative a breaks it
    a = np.linspace(0.0, 2.9, 100)
    alpha = np.linspace(0.0, 2 * np.pi, 100)
    with pytest.raises(ValueError) as excinfo:
        tokamak_convert_a_alpha_to_R_Z(
            a=-a,
            alpha=alpha,
            shafranov_factor=tokamak_args_dict["shafranov_factor"],
            minor_radius=tokamak_args_dict["minor_radius"],
            major_radius=tokamak_args_dict["major_radius"],
            triangularity=tokamak_args_dict["triangularity"],
            elongation=tokamak_args_dict["elongation"],
        )
    assert "must not be negative" in str(excinfo.value)


@st.composite
def tokamak_source_strategy(draw):
    """Defines a hypothesis strategy that automatically generates a tokamak_source.
    Geometry attributes are varied, while plasma attributes are fixed.
    """
    # Used to avoid generation of inappropriate float values
    finites = {
        "allow_nan": False,
        "allow_infinity": False,
        "allow_subnormal": False,
    }

    # Specify the base strategies for each geometry input
    major_radius = draw(st.floats(min_value=1e-5, max_value=100.0, **finites))

    minor_radius = draw(
        st.floats(
            min_value=1e-5 * major_radius,
            max_value=np.nextafter(major_radius, major_radius - 1),
            **finites,
        )
    )

    pedestal_radius = draw(
        st.floats(
            min_value=0.8 * minor_radius,
            max_value=np.nextafter(minor_radius, minor_radius - 1),
            **finites,
        )
    )

    elongation = draw(st.floats(min_value=1e-5, max_value=10.0, **finites))

    triangularity = draw(
        st.floats(
            min_value=np.nextafter(-1.0, +1), max_value=np.nextafter(1.0, -1), **finites
        )
    )

    shafranov_factor = draw(
        st.floats(
            min_value=0.0,
            max_value=np.nextafter(0.5 * minor_radius, -1),
            **finites,
        )
    )

    return tokamak_source(
        elongation=elongation,
        triangularity=triangularity,
        major_radius=major_radius,
        minor_radius=minor_radius,
        pedestal_radius=pedestal_radius,
        shafranov_factor=shafranov_factor,
        ion_density_centre=1.09e20,
        ion_density_peaking_factor=1,
        ion_density_pedestal=1.01e20,
        ion_density_separatrix=3e19,
        ion_temperature_centre=45.9e3,
        ion_temperature_peaking_factor=8.06,
        ion_temperature_pedestal=6.09e3,
        ion_temperature_separatrix=0.1e3,
        mode="H",
        ion_temperature_beta=6,
    ).source, {
        "major_radius": major_radius,
        "minor_radius": minor_radius,
        "elongation": elongation,
        "triangularity": triangularity,
    }


@given(tokamak_source=tokamak_source_strategy())
@settings(max_examples=50, suppress_health_check=(HealthCheck.too_slow,))
def test_any_shape_gives_a_source_that_openmc_can_read(tokamak_source):
    """Any valid shape gives a source that emits neutrons, and that is the same after
    it is written for OpenMC and read back."""
    source, shape = tokamak_source
    assert source.strength > 0
    read = openmc.SourceBase.from_xml_element(source.to_xml_element())
    assert isinstance(read, openmc.TokamakSource)
    for name, value in shape.items():
        assert getattr(read, name) == value
    np.testing.assert_allclose(read.emission_density, source.emission_density)


def _uniform_args(**overrides):
    """Flat density and temperature (L mode, zero peaking), so the emission
    per unit volume is uniform and the source is pure geometry."""
    args = {
        "major_radius": 9.06,
        "minor_radius": 2.92258,
        "elongation": 1.0,
        "triangularity": 0.0,
        "shafranov_factor": 0.0,
        "mode": "L",
        "ion_density_centre": 1.0e20,
        "ion_density_peaking_factor": 0,
        "ion_density_pedestal": 1.0e20,
        "ion_density_separatrix": 1.0e19,
        "ion_temperature_centre": 20e3,
        "ion_temperature_peaking_factor": 0,
        "ion_temperature_beta": 2,
        "ion_temperature_pedestal": 5e3,
        "ion_temperature_separatrix": 100,
        "pedestal_radius": 0.8 * 2.92258,
    }
    args.update(overrides)
    return args


@pytest.mark.parametrize(
    "elongation, triangularity, shafranov_factor, vertical_shift",
    [
        (1.0, 0.0, 0.0, 0.0),
        (1.557, 0.27, 0.0, 0.0),
        (1.557, 0.27, 0.44789, 20.0),
        (1.8, 0.5, 0.9, 0.0),
        (1.3, -0.4, 1.2, -5.0),
    ],
)
def test_positions_match_boundary_integrals(
    elongation, triangularity, shafranov_factor, vertical_shift
):
    """Uniform emission in a shaped plasma, checked against the boundary alone.

    Green's theorem turns the area integrals into loop integrals over the last
    closed surface, which the Shafranov shift does not move:
        int R dA = loop R^2/2 dZ,  int R^2 dA = loop R^3/3 dZ,
        int R Z^2 dA = loop R^2 Z^2/2 dZ
    so the reference does not use the flux surfaces that OpenMC samples. For the
    circular plasma the mean radius is R0 + a^2 / (4 R0).
    """
    args = _uniform_args(
        elongation=elongation,
        triangularity=triangularity,
        shafranov_factor=shafranov_factor,
        vertical_shift=vertical_shift,
    )
    R0, a = args["major_radius"], args["minor_radius"]

    # periodic integrands, so the uniform rule converges spectrally
    t = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    R = R0 + a * np.cos(t + triangularity * np.sin(t))
    Z = elongation * a * np.sin(t)
    dZ = elongation * a * np.cos(t)
    I1 = np.mean(R**2 / 2 * dZ)
    I2 = np.mean(R**3 / 3 * dZ)
    I3 = np.mean(R**2 * Z**2 / 2 * dZ)

    r, z, _, _ = sample(tokamak_source(**args).source)
    assert_mean(r, I2 / I1)
    assert_mean(z, vertical_shift)
    assert_mean((z - vertical_shift) ** 2, I3 / I1)


@pytest.mark.parametrize("mode", ["L", "H"])
def test_radial_profile(tokamak_args_dict, mode):
    """In a circular plasma the neutrons born at minor radius r are as many as the
    source density there times r, as the mean of R over the circle is R0."""
    tokamak_args_dict.update(
        mode=mode, elongation=1.0, triangularity=0.0, shafranov_factor=0.0
    )
    if mode == "L":
        tokamak_args_dict["ion_temperature_peaking_factor"] = 1.5
    a = tokamak_args_dict["minor_radius"]
    radii = (np.arange(20_000) + 0.5) * a / 20_000
    density = _ion_density(tokamak_args_dict, radii, mode)
    temperature = _ion_temperature(tokamak_args_dict, radii, mode)
    births = radii * sum(
        tokamak_neutron_source_density(factor * density**2, temperature, reaction)
        # half deuterium and half tritium
        for reaction, factor in [("DT", 0.25), ("DD", 0.125), ("TT", 0.125)]
    )

    r, z, _, _ = sample(tokamak_source(**tokamak_args_dict).source)
    sampled = np.hypot(r - tokamak_args_dict["major_radius"], z)
    for power in (1, 2, 4):
        expected = np.sum(births * radii**power) / np.sum(births)
        assert_mean(sampled**power, expected)


def test_energies_follow_the_temperature(tokamak_args_dict):
    """Each radius has the energy distribution of its own ion temperature"""
    source = tokamak_source(**tokamak_args_dict).source
    assert len(source.energy) == len(source.r_over_a)
    fuel = {"D": 0.5, "T": 0.5}
    for i in (0, 77, 160, 199):
        radius = source.r_over_a[i] * tokamak_args_dict["minor_radius"]
        temperature = float(_ion_temperature(tokamak_args_dict, radius, "H"))
        expected = get_neutron_energy_distribution(temperature, fuel)
        assert source.energy[i].probability == pytest.approx(expected.probability)
        for have, want in zip(source.energy[i].distribution[:2], expected.distribution):
            assert have.mean_value == pytest.approx(want.mean_value)
            assert have.std_dev == pytest.approx(want.std_dev)


def test_sampled_energies_of_a_uniform_plasma():
    """The D+T peak is where it is for the temperature, and the other neutrons are
    their share of the neutron rate"""
    from fusion_neutron_utils import (
        neutron_energy_mean_and_std_dev,
        relative_neutron_rates,
    )

    args = _uniform_args()
    energies = sample(tokamak_source(**args).source)[3]
    temperature = args["ion_temperature_centre"]
    mean, std_dev = neutron_energy_mean_and_std_dev(temperature, reaction="D+T=n+a")
    peak = energies[energies > 11e6]
    assert_mean(peak, mean)
    assert np.std(peak) == pytest.approx(std_dev, rel=0.01)
    dt_share = relative_neutron_rates(
        temperature, deuterium_fraction=0.5, tritium_fraction=0.5
    )[0]
    assert_mean(energies > 11e6, dt_share)


def test_l_mode_edge_without_neutrons(tokamak_args_dict):
    """The L mode temperature is 0 at the plasma edge, where there are no neutrons"""
    tokamak_args_dict["mode"] = "L"
    source = tokamak_source(**tokamak_args_dict).source
    assert source.emission_density[-1] == 0.0
    assert len(source.energy) == len(source.r_over_a)
    assert np.all(np.isfinite(sample(source, 1000)[3]))


def _ion_density(args, r, mode):
    return tokamak_ion_density(
        r=r,
        mode=mode,
        ion_density_centre=args["ion_density_centre"],
        ion_density_peaking_factor=args["ion_density_peaking_factor"],
        ion_density_pedestal=args["ion_density_pedestal"],
        minor_radius=args["minor_radius"],
        pedestal_radius=args["pedestal_radius"],
        ion_density_separatrix=args["ion_density_separatrix"],
    )


def _ion_temperature(args, r, mode):
    """Call tokamak_ion_temperature, which takes keV, with the eV values the
    fixtures hold for tokamak_source."""
    return tokamak_ion_temperature(
        r=r,
        mode=mode,
        pedestal_radius=args["pedestal_radius"],
        ion_temperature_pedestal=args["ion_temperature_pedestal"] / 1e3,
        ion_temperature_centre=args["ion_temperature_centre"] / 1e3,
        ion_temperature_beta=args["ion_temperature_beta"],
        ion_temperature_peaking_factor=args["ion_temperature_peaking_factor"],
        ion_temperature_separatrix=args["ion_temperature_separatrix"] / 1e3,
        minor_radius=args["minor_radius"],
    )


@pytest.mark.parametrize("mode", ["H", "A"])
def test_ion_density_h_a_mode_no_warning(tokamak_args_dict, mode):
    """tokamak_ion_density in H/A mode must not raise a RuntimeWarning."""
    # a non-integer exponent is needed for a negative base to produce NaN
    tokamak_args_dict["ion_density_peaking_factor"] = 1.5
    r = np.linspace(0.0, tokamak_args_dict["minor_radius"], 200)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _ion_density(tokamak_args_dict, r, mode)


@pytest.mark.parametrize("mode", ["H", "A"])
def test_ion_temperature_h_a_mode_no_warning(tokamak_args_dict, mode):
    """tokamak_ion_temperature in H/A mode must not raise a RuntimeWarning."""
    r = np.linspace(0.0, tokamak_args_dict["minor_radius"], 200)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _ion_temperature(tokamak_args_dict, r, mode)


@pytest.mark.parametrize("mode", ["H", "A"])
def test_tokamak_source_h_a_mode_no_warning(tokamak_args_dict, mode):
    """tokamak_source in H/A mode must not raise a RuntimeWarning."""
    tokamak_args_dict["mode"] = mode
    tokamak_args_dict["ion_density_peaking_factor"] = 1.5
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        tokamak_source(**tokamak_args_dict)


@pytest.mark.parametrize("mode", ["L", "H", "A"])
def test_ion_density_all_modes_finite(tokamak_args_dict, mode):
    """Ion density is finite and non-negative for r in [0, minor_radius]."""
    r = np.linspace(0.0, tokamak_args_dict["minor_radius"], 300)
    density = _ion_density(tokamak_args_dict, r, mode)
    assert np.all(np.isfinite(density))
    assert np.all(density >= 0)


@pytest.mark.parametrize("mode", ["L", "H", "A"])
def test_ion_density_boundary_conditions(tokamak_args_dict, mode):
    """Ion density equals ion_density_centre at r=0 and ion_density_separatrix
    (H/A) or 0 (L) at r=minor_radius."""
    # pedestal below centre so the core profile contributes at r=0
    tokamak_args_dict["ion_density_pedestal"] = 0.8e20
    r = np.array([0.0, tokamak_args_dict["minor_radius"]])
    density = _ion_density(tokamak_args_dict, r, mode)

    np.testing.assert_allclose(
        density[0], tokamak_args_dict["ion_density_centre"], rtol=1e-6
    )
    if mode in ["H", "A"]:
        np.testing.assert_allclose(
            density[1], tokamak_args_dict["ion_density_separatrix"], rtol=1e-6
        )
    else:
        np.testing.assert_allclose(density[1], 0.0, atol=1e-6)


@pytest.mark.parametrize("mode", ["L", "H", "A"])
def test_ion_temperature_all_modes_finite(tokamak_args_dict, mode):
    """Ion temperature is finite and non-negative for r in [0, minor_radius]."""
    r = np.linspace(0.0, tokamak_args_dict["minor_radius"], 300)
    temperature = _ion_temperature(tokamak_args_dict, r, mode)
    assert np.all(np.isfinite(temperature))
    assert np.all(temperature >= 0)


@pytest.mark.parametrize("mode", ["H", "A"])
def test_ion_temperature_h_a_boundary_conditions(tokamak_args_dict, mode):
    """In H/A mode, temperature equals ion_temperature_centre at r=0 and
    ion_temperature_separatrix at r=minor_radius (all in eV here)."""
    r = np.array([0.0, tokamak_args_dict["minor_radius"]])
    temperature = _ion_temperature(tokamak_args_dict, r, mode)

    np.testing.assert_allclose(
        temperature[0], tokamak_args_dict["ion_temperature_centre"], rtol=1e-6
    )
    np.testing.assert_allclose(
        temperature[1],
        tokamak_args_dict["ion_temperature_separatrix"],
        rtol=1e-6,
    )


UNIFORM_PLASMA_CASES = pytest.mark.parametrize(
    "elongation, triangularity, shafranov_factor, fuel, rotation_angle",
    [
        (1.0, 0.0, 0.0, {"D": 0.5, "T": 0.5}, 2 * np.pi),
        (1.557, 0.27, 0.44789, {"D": 0.5, "T": 0.5}, 2 * np.pi),
        (1.8, 0.5, 0.9, {"D": 0.9, "T": 0.1}, np.pi / 2),
        (1.3, -0.4, 1.2, {"D": 1.0}, 2 * np.pi),
        (1.557, 0.27, 0.44789, {"T": 1.0}, -np.pi),
    ],
)


def _last_closed_surface_volume_m3(args, rotation_angle):
    """Volume of the plasma sector from the last closed surface alone,
    V = 2 pi int R dA = 2 pi loop R^2/2 dZ, scaled to the sector width."""
    R0, a = args["major_radius"], args["minor_radius"]
    t = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    R = R0 + a * np.cos(t + args["triangularity"] * np.sin(t))
    dZ = args["elongation"] * a * np.cos(t)
    area_moment = 2 * np.pi * np.mean(R**2 / 2 * dZ)  # int R dA in cm^3
    return abs(rotation_angle) * area_moment * 1e-6


@UNIFORM_PLASMA_CASES
def test_strength_is_neutron_rate_of_uniform_plasma(
    elongation, triangularity, shafranov_factor, fuel, rotation_angle
):
    """For uniform density and temperature the neutron emission rate is the
    plasma volume times the neutron source density. The volume comes from the
    last closed surface alone, V = 2 pi int R dA = 2 pi loop R^2/2 dZ, so the
    reference does not use the code's (a, alpha) Jacobian."""
    from NeSST.spectral_model import reac_DD, reac_DT, reac_TT

    args = _uniform_args(
        elongation=elongation,
        triangularity=triangularity,
        shafranov_factor=shafranov_factor,
        fuel=fuel,
        rotation_angle=rotation_angle,
    )
    volume_m3 = _last_closed_surface_volume_m3(args, rotation_angle)

    temperature = args["ion_temperature_centre"]  # eV
    n_d = args["ion_density_centre"] * fuel.get("D", 0.0)
    n_t = args["ion_density_centre"] * fuel.get("T", 0.0)
    # neutrons m^-3 s^-1: DT gives one, DD (n+He3 branch) one, TT two
    source_density = (
        n_d * n_t * reac_DT(temperature)
        + 0.5 * n_d**2 * reac_DD(temperature)
        + 2 * 0.5 * n_t**2 * reac_TT(temperature)
    )

    source = tokamak_source(**args).source
    assert source.strength == pytest.approx(float(volume_m3 * source_density), rel=1e-3)


@UNIFORM_PLASMA_CASES
def test_volume_and_fusion_power_of_uniform_plasma(
    elongation, triangularity, shafranov_factor, fuel, rotation_angle
):
    """For uniform density and temperature the returned plasma volume matches
    the last closed surface, and the fusion power is that volume times the sum
    over reactions of reaction rate density times energy released."""
    from fusion_neutron_utils import reactivity
    from NeSST.spectral_model import reac_DD, reac_DT, reac_TT

    args = _uniform_args(
        elongation=elongation,
        triangularity=triangularity,
        shafranov_factor=shafranov_factor,
        fuel=fuel,
        rotation_angle=rotation_angle,
    )
    volume_m3 = _last_closed_surface_volume_m3(args, rotation_angle)

    temperature = args["ion_temperature_centre"]  # eV
    n_d = args["ion_density_centre"] * fuel.get("D", 0.0)
    n_t = args["ion_density_centre"] * fuel.get("T", 0.0)
    mev_to_j = 1.602176634e-13
    # W m^-3. reac_DD is the D(d,n)He3 branch only. The D(d,p)T branch gives no
    # neutrons but does give power
    reac_DDp = reactivity(temperature, reaction="D+D=p+T")
    power_density = mev_to_j * (
        n_d * n_t * reac_DT(temperature) * 17.589
        + 0.5 * n_d**2 * (reac_DD(temperature) * 3.269 + reac_DDp * 4.033)
        + 0.5 * n_t**2 * reac_TT(temperature) * 11.332
    )

    make_source = tokamak_source(**args)
    assert make_source.plasma_volume == pytest.approx(volume_m3, rel=1e-3)
    assert make_source.fusion_power == pytest.approx(
        float(volume_m3 * power_density) * 1e-6, rel=1e-3
    )


@pytest.mark.parametrize(
    "reaction, neutrons_per_reaction", [("DD", 1), ("DT", 1), ("TT", 2)]
)
def test_neutron_source_density_counts_neutrons(reaction, neutrons_per_reaction):
    """The source density is the reaction rate density times the neutrons per reaction"""
    from NeSST.spectral_model import reac_DD, reac_DT, reac_TT

    reactivity = {"DD": reac_DD, "DT": reac_DT, "TT": reac_TT}[reaction]
    temperatures = np.array([1e3, 1e4, 1e5])  # eV
    densities = np.array([1e39, 5e39, 1e40])  # m-6
    expected = neutrons_per_reaction * densities * reactivity(temperatures)
    source_density = tokamak_neutron_source_density(densities, temperatures, reaction)
    assert source_density == pytest.approx(expected, rel=1e-3)
