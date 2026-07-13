import numpy as np

from couette.numerics.hermite import HermiteFourierDiscretization
from couette.numerics.solenoidal import HermiteFourierSolenoidalSpace


def test_streamwise_mean_space_handles_zero_spanwise_mode() -> None:
    discretization = HermiteFourierDiscretization(4, 1)
    space = HermiteFourierSolenoidalSpace(discretization, 0.0)
    expected = 2 * 4 + 2 * (2 * 4 - 1)
    assert space.reduced_dimension == expected

    rng = np.random.default_rng(12)
    coefficients = rng.normal(size=(3, 3, 4)) + 1j * rng.normal(
        size=(3, 3, 4)
    )
    projected = space.project(coefficients)
    assert np.linalg.norm(space.divergence(projected)) < 1e-11
    assert np.allclose(space.project(projected), projected, atol=1e-11)


def test_reduced_round_trip_is_exact() -> None:
    discretization = HermiteFourierDiscretization(4, 1)
    space = HermiteFourierSolenoidalSpace(discretization, 2.0 * np.pi)
    rng = np.random.default_rng(13)
    reduced = rng.normal(size=space.reduced_dimension) + 1j * rng.normal(
        size=space.reduced_dimension
    )
    full = space.to_full(reduced)
    assert np.linalg.norm(space.divergence(full)) < 1e-11
    assert np.allclose(space.to_reduced(full), reduced, atol=1e-11)
    assert space._basis is None


def test_projection_of_real_coefficients_retains_required_complex_parts() -> None:
    discretization = HermiteFourierDiscretization(4, 1)
    space = HermiteFourierSolenoidalSpace(discretization, 2.0 * np.pi)
    rng = np.random.default_rng(14)
    coefficients = rng.normal(size=(3, 3, 4))
    projected = space.project(coefficients)
    assert np.issubdtype(projected.dtype, np.complexfloating)
    assert np.linalg.norm(space.divergence(projected)) < 1e-11
