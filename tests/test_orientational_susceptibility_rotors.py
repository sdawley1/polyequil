"""S_Q(0) = T chi end to end, and the weights of the cubic box (WP15).

Independent rotors (two-bead chains) in the aligning field U = -h P2(u.n),
optionally in a single-particle crystal field of cubic symmetry,
V = -w (ux^4 + uy^4 + uz^4). The cubic field makes the response along a box
axis differ from that along a body diagonal, as a cubic periodic box may at
finite size, so it tests what isotropic rods (T8) cannot: that S_Q(0), which
averages the five components of Q, equals T (2 chi_axis + 3 chi_diagonal) / 5
(conventions.CHI_COMBINATION) and not T chi of either direction.

Fluctuation side: orientational_structure_factor on zero-field frames.
Response side: mean P2 from field.field_forces at fields of both signs,
through chi_from_response. Joined by orientational_index: X_Q = 0.
References: exact product quadrature over the sphere (rotor_susceptibility).
"""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.conventions import CHI_DEFAULT_FIELD_OVER_T, CHI_DIRECTIONS
from polyequil.indices import Estimate, orientational_index
from polyequil.observables.structure import orientational_structure_factor
from polyequil.orientational_susceptibility.estimate import chi_from_response
from polyequil.orientational_susceptibility.field import field_forces, mean_p2
from tests.conftest import dimers, replica_mean, rotor_susceptibility, sample_rotors

BOX = Box(lo=np.zeros(3), lengths=np.full(3, 30.0))
RATIOS = np.array(
    sorted([-a for a in CHI_DEFAULT_FIELD_OVER_T] + [0.0, *CHI_DEFAULT_FIELD_OVER_T])
)


def _response(rng, cubic, temperature, direction, replicas, rotors):
    """Mean P2 along the field per replica and field strength, by field_forces."""
    order = np.empty((replicas, RATIOS.size))
    first = np.arange(rotors) * 2
    for r in range(replicas):
        for f, ratio in enumerate(RATIOS):
            u = sample_rotors(
                rng, rotors, cubic=cubic, field=ratio, direction=direction
            )
            _, energy, tensor = field_forces(
                dimers(u, rng, BOX).positions,
                first,
                first + 1,
                BOX.lengths,
                strength=ratio * temperature,
                direction=direction,
            )
            order[r, f] = mean_p2(tensor, direction)
            assert energy == pytest.approx(
                -ratio * temperature * rotors * order[r, f], abs=1e-6
            )
    return order


def _fluctuation(rng, cubic, frames, rotors):
    """S_Q(0) of zero-field rotors: mean and standard error over frames."""
    values = [
        orientational_structure_factor(
            dimers(
                sample_rotors(rng, rotors, cubic=cubic, field=0.0, direction=[0, 0, 1]),
                rng,
                BOX,
            ),
            k_max=0.0,
        ).values[0]
        for _ in range(frames)
    ]
    return Estimate(*replica_mean(values))


@pytest.mark.slow
@settings(max_examples=3, deadline=None)
@given(temperature=st.floats(0.5, 2.0), seed=st.integers(0, 2**32 - 1))
def test_free_rotors_have_a_zero_orientational_index_at_any_temperature(
    temperature, seed
):
    """Isotropic rotors at any T: chi = 1 / (5 T), S_Q(0) = 1/5, X_Q = 0.

    T8 of tests/test_orientational_susceptibility.py checks the rod response
    by quadrature at T = 1; this one goes through field_forces at T != 1.
    """
    rng = np.random.default_rng(seed)
    axis = _response(rng, 0.0, temperature, CHI_DIRECTIONS["axis"], 4, 150_000)
    diagonal = _response(rng, 0.0, temperature, CHI_DIRECTIONS["diagonal"], 4, 150_000)
    chi = chi_from_response(RATIOS * temperature, axis, diagonal)
    # the cubic term of the series biases the quadratic fit by ~a^3 / 175: 0.1 %
    tolerance = 5.0 * chi.chi.error * temperature + 4e-4
    assert abs(chi.chi.value * temperature - 0.2) < tolerance
    index = orientational_index(
        _fluctuation(rng, 0.0, 1500, 400), temperature=temperature, chi=chi.chi
    )
    assert abs(float(index.value)) < 5.0 * float(index.error) + 2e-3
    assert float(index.error) < 0.03


@pytest.mark.slow
def test_cubic_crystal_field_needs_the_two_fifths_three_fifths_weights():
    """S_Q(0) = T (2 chi_axis + 3 chi_diagonal) / 5 when the two responses differ."""
    cubic, temperature = 2.5, 0.8  # w / T = 2.5: segments prefer the box axes
    exact_axis = rotor_susceptibility(cubic, CHI_DIRECTIONS["axis"])
    exact_diagonal = rotor_susceptibility(cubic, CHI_DIRECTIONS["diagonal"])
    assert exact_axis > 1.5 * exact_diagonal  # the two classes really differ
    rng = np.random.default_rng(20261213)
    axis = _response(rng, cubic, temperature, CHI_DIRECTIONS["axis"], 6, 200_000)
    diagonal = _response(
        rng, cubic, temperature, CHI_DIRECTIONS["diagonal"], 6, 200_000
    )
    chi = chi_from_response(RATIOS * temperature, axis, diagonal)
    for fit, exact in ((chi.axis, exact_axis), (chi.diagonal, exact_diagonal)):
        # 1 % for the cubic term of <P2>(h), which the quadratic fit leaves in
        error = 5.0 * fit.chi.error + 0.01 * exact
        assert abs(fit.chi.value * temperature - exact) < error
    combined = (2.0 * exact_axis + 3.0 * exact_diagonal) / 5.0
    # for independent rotors S_Q(0) = (3/10) <q:q> = 1/5 whatever the field
    sq0 = _fluctuation(rng, cubic, 2000, 400)
    assert abs(float(sq0.value) - combined) < 5.0 * float(sq0.error)
    index = orientational_index(sq0, temperature=temperature, chi=chi.chi)
    assert abs(float(index.value)) < 5.0 * float(index.error) + 0.01
    # with one direction alone the index is far from zero: the weights matter
    for fit in (chi.axis, chi.diagonal):
        alone = orientational_index(sq0, temperature=temperature, chi=fit.chi)
        assert abs(float(alone.value)) > 5.0 * float(alone.error)
    assert abs(chi.isotropy_z) > 5.0


@settings(max_examples=25, deadline=None)
@given(cubic=st.floats(-3.0, 3.0), seed=st.integers(0, 2**32 - 1))
def test_five_component_average_is_the_weighted_directions_for_any_cubic_field(
    cubic, seed
):
    """The exact identity behind CHI_COMBINATION, on the oracle.

    For one rotor <q_a q_b> is diagonal under cubic symmetry, with two axis
    components and three off-diagonal ones, so (3/10) <|q|^2> = 1/5 always
    and equals (2 T chi_axis + 3 T chi_diagonal) / 5.
    """
    axis = rotor_susceptibility(cubic, CHI_DIRECTIONS["axis"])
    diagonal = rotor_susceptibility(cubic, CHI_DIRECTIONS["diagonal"])
    assert (2.0 * axis + 3.0 * diagonal) / 5.0 == pytest.approx(0.2, rel=1e-8)
    u = sample_rotors(
        np.random.default_rng(seed), 50, cubic=cubic, field=0.0, direction=[0, 0, 1]
    )
    np.testing.assert_allclose(np.linalg.norm(u, axis=1), 1.0, rtol=1e-12)
    assert math.isfinite(float(u.sum()))
