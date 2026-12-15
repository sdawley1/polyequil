import math

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.box import Box
from polyequil.conventions import (
    FORM_FACTOR_VECTOR,
    GUINIER_FIT,
    GUINIER_MIN_DROP,
    GUINIER_MIN_POINTS,
    GUINIER_Q_RG_MAX,
)
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.indices import Estimate
from polyequil.observables import (
    chain_form_factor,
    chain_form_factor_vector,
    debye_function,
    form_factor,
    gaussian_chain_form_factor,
    guinier_fit,
    radius_of_gyration,
)
from polyequil.observables.form_factor import GuinierFit
from polyequil.results import PointSet, SeparableAxes
from polyequil.topology import linear_chains
from tests.conftest import debye_function as debye_oracle
from tests.conftest import (
    frame_from_unwrapped,
    gaussian_chains,
    ideal_chain_form_factor,
    random_walk_frame,
    time_resolved,
    write_gaussian_trajectory,
)
from tests.strategies import equal_chain_frames, wavevectors

BIG_BOX = Box(lo=np.zeros(3), lengths=np.full(3, 20.0))
FORM_FACTOR_METADATA = {"convention": {"quantity": "single-chain form factor"}}


def _series(x, terms=40):
    """2 sum_k (-x)^k / (k + 2)!, summed far beyond double precision for x <= 1."""
    return sum(2.0 * (-x) ** k / math.factorial(k + 2) for k in range(terms))


def _chains(*pieces, box=BIG_BOX):
    """A frame of the given unwrapped chains (equal lengths), each an (N, 3) array."""
    x = np.vstack([np.asarray(p, dtype=float) for p in pieces])
    return frame_from_unwrapped(x, linear_chains([len(p) for p in pieces]), box)


def _rotation(angles):
    a, b, g = angles

    def rz(t):
        return np.array(
            [[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]
        )

    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return rz(a) @ ry @ rz(g)


def _form_factor_result(q, samples, kind="frame"):
    """A retained-sample ensemble result of P(q): samples (T, M, Q)."""
    samples = np.asarray(samples, dtype=float)
    times = np.arange(float(samples.shape[0]))
    if kind == "window":
        times = np.column_stack([times, times + 1.0])
    return time_resolved(
        samples,
        times,
        kind=kind,
        coordinates=SeparableAxes((("q", np.asarray(q, dtype=float)),)),
        metadata=FORM_FACTOR_METADATA,
    )


def _sphere_rule(n_theta=32, n_phi=64):
    """Gauss-Legendre in cos(theta) x uniform phi: unit vectors and weights (sum 1).

    Exact for every spherical harmonic of degree l <= min(2 n_theta - 1,
    n_phi - 1): the phi sum removes m != 0 exactly, and P_l(cos theta) is a
    polynomial of degree l.
    """
    mu, w = np.polynomial.legendre.leggauss(n_theta)
    phi = 2.0 * np.pi * np.arange(n_phi) / n_phi
    s = np.sqrt(1.0 - mu**2)
    n = np.stack(
        [
            np.outer(s, np.cos(phi)).ravel(),
            np.outer(s, np.sin(phi)).ravel(),
            np.repeat(mu, n_phi),
        ],
        axis=1,
    )
    return n, np.repeat(w / 2.0, n_phi) / n_phi, min(2 * n_theta - 1, n_phi - 1)


def _quadrature_bound(t, degree):
    """Bound on the rule's error for cos(q n.r) with q r <= t.

    cos(t n.r^) = sum over even l of (2l + 1) (-1)^(l/2) j_l(t) P_l, |P_l| <= 1
    and |j_l(t)| <= t^l / (2l + 1)!!, so the terms beyond ``degree`` bound it.
    """
    total = 0.0
    for ell in range(degree + 1, degree + 200):
        log_term = ell * math.log(max(t, 1e-300)) - sum(
            math.log(k) for k in range(1, 2 * ell + 2, 2)
        )
        total += (2 * ell + 1) * math.exp(log_term)
    return total


# ============================================================
# DEBYE REFERENCES
# ============================================================


@pytest.mark.parametrize("x", [1e-14, 1e-10, 1e-6, 1e-3, 0.05, 0.099, 0.101, 0.5, 1.0])
def test_debye_function_matches_its_series_at_small_x(x):
    """P = 2 sum_k (-x)^k / (k + 2)! = 1 - x/3 + x^2/12 - ...; no cancellation."""
    rg2 = 2.5
    got = float(debye_function([math.sqrt(x / rg2)], rg2)[0])
    assert got == pytest.approx(_series(x), rel=4e-16, abs=0.0)
    assert abs(got - (1.0 - x / 3.0)) <= x**2 / 12.0 + 1e-16


@pytest.mark.parametrize("x", [2.0, 10.0, 1e3, 1e8])
def test_debye_function_matches_the_closed_form_at_large_x(x):
    got = float(debye_function(math.sqrt(x), 1.0))
    assert got == pytest.approx(float(debye_oracle(x)), rel=1e-14)


def test_debye_function_limits_and_shape():
    q = np.array([[0.0, 1.0], [1e200, 3.0]])
    got = debye_function(q, 4.0)
    assert got.shape == (2, 2) and got[0, 0] == 1.0 and got[1, 0] == 0.0
    assert debye_function(0.0, 1.0).shape == ()


@given(
    st.lists(st.floats(0.0, 1e3, allow_subnormal=False), min_size=1, max_size=8),
    st.floats(1e-3, 1e3),
    st.floats(1e-2, 1e2),
)
@example([0.1], 1.0, 1.0)
def test_debye_function_bounds_monotone_and_scaling(q, rg2, s):
    """0 < P <= 1, non-increasing in q, and P(q; R_g^2) = P(s q; R_g^2 / s^2)."""
    q = np.sort(np.asarray(q))
    p = debye_function(q, rg2)
    assert np.all(p >= 0.0) and np.all(p <= 1.0)
    assert np.all(np.diff(p) <= 1e-15)
    np.testing.assert_allclose(debye_function(s * q, rg2 / s**2), p, rtol=1e-12)


def test_discrete_gaussian_dimer_is_exact():
    """N = 2: P = (1 + exp(-q^2 b^2 / 6)) / 2."""
    q = np.array([0.0, 1e-9, 1e-4, 0.3, 1.0, 5.0, 1e3])
    b = 1.3
    expected = (1.0 + np.exp(-(q**2) * b**2 / 6.0)) / 2.0
    got = gaussian_chain_form_factor(q, n_beads=2, bond=b)
    np.testing.assert_allclose(got, expected, rtol=1e-15, atol=0.0)


def test_discrete_gaussian_limits():
    q = np.array([0.0, 1e200])
    got = gaussian_chain_form_factor(q, n_beads=7, bond=1.0)
    assert got[0] == 1.0 and got[1] == pytest.approx(1.0 / 7.0, rel=1e-15)
    assert np.all(gaussian_chain_form_factor(q, n_beads=1, bond=2.0) == 1.0)


@given(
    st.integers(1, 400),
    st.lists(st.floats(0.0, 30.0, allow_subnormal=False), min_size=1, max_size=6),
    st.floats(0.1, 3.0),
)
@example(50, [1e-7, 0.0063, 0.02], 1.0)  # both sides of the series threshold
def test_discrete_gaussian_matches_the_brute_force_sum(n, q, b):
    q = np.asarray(q)
    expected = ideal_chain_form_factor(np.exp(-(q**2) * b**2 / 6.0), n)
    got = gaussian_chain_form_factor(q, n_beads=n, bond=b)
    np.testing.assert_allclose(got, expected, rtol=2e-13, atol=1e-300)


@pytest.mark.parametrize("x", [0.01, 0.5, 2.0, 8.0])
def test_discrete_gaussian_tends_to_debye_with_rg2_b2_n2_minus_1_over_6n(x):
    """At fixed x = q^2 R_g^2, R_g^2 = b^2 (N^2 - 1) / (6N), the error is O(1/N)."""
    errors = []
    for n in (100, 1000, 10000):
        rg2 = (n**2 - 1) / (6.0 * n)
        q = math.sqrt(x / rg2)
        discrete = float(gaussian_chain_form_factor([q], n_beads=n, bond=1.0)[0])
        errors.append(abs(discrete - float(debye_function(q, rg2))))
    assert errors[2] < 0.2 * errors[1] < 0.04 * errors[0] and errors[2] < 1e-4


def test_discrete_gaussian_guinier_slope_is_its_rg2():
    """(1 - P) / q^2 -> R_g^2 / 3 = b^2 (N^2 - 1) / (18 N) as q -> 0."""
    n, b, q = 40, 1.1, 1e-3  # 1 - P is good to eps / (1 - P) ~ 1e-10 here
    p = float(gaussian_chain_form_factor([q], n_beads=n, bond=b)[0])
    assert (1.0 - p) / q**2 == pytest.approx(b**2 * (n**2 - 1) / (18 * n), rel=1e-5)


# ============================================================
# DIRECTION-RESOLVED FORM FACTOR: EXACT CASES
# ============================================================


@given(
    hnp.arrays(np.float64, 3, elements=st.floats(-3.0, 3.0)),
    wavevectors(),
)
@example(np.array([1.0, 0.0, 0.0]), np.array([[np.pi, 0.0, 0.0]]))
def test_vector_form_factor_of_a_dimer(d, q_vectors):
    """P(q) = (1 + cos(q.d)) / 2 for two beads a vector d apart."""
    frame = _chains([[5.0, 5.0, 5.0], 5.0 + d])
    got = chain_form_factor_vector(frame, q_vectors=q_vectors).values
    np.testing.assert_allclose(got, (1.0 + np.cos(q_vectors @ d)) / 2.0, atol=1e-12)


@pytest.mark.parametrize("n", [2, 5, 9])
def test_vector_form_factor_of_a_rod_along_z(n):
    """P(q z) = (sin(N q a / 2) / (N sin(q a / 2)))^2; P(q x) = 1 (no extent)."""
    a = 1.2
    rod = np.column_stack([np.full(n, 3.0), np.full(n, 4.0), 2.0 + a * np.arange(n)])
    q = np.array([0.1, 0.7, 2.0, 4.1])
    frame = _chains(rod, rod + np.array([6.0, 0.0, 0.0]))
    along = np.column_stack([np.zeros_like(q), np.zeros_like(q), q])
    across = np.column_stack([q, np.zeros_like(q), np.zeros_like(q)])
    expected = (np.sin(n * q * a / 2.0) / (n * np.sin(q * a / 2.0))) ** 2
    got = chain_form_factor_vector(frame, q_vectors=along).values
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)
    got = chain_form_factor_vector(frame, q_vectors=across).values
    np.testing.assert_allclose(got, 1.0, rtol=0.0, atol=1e-15)


def test_vector_form_factor_averages_chains_with_equal_weight():
    """Two dimers along x and y: P(q x) = (1 + (1 + cos q) / 2) / 2."""
    frame = _chains([[1.0, 1, 1], [2.0, 1, 1]], [[5.0, 5, 5], [5.0, 6, 5]])
    got = chain_form_factor_vector(frame, q_vectors=[[2.0, 0.0, 0.0]]).values
    assert got[0] == pytest.approx((1.0 + (1.0 + math.cos(2.0)) / 2.0) / 2.0)


def test_vector_form_factor_crosses_the_boundary_unwrapped():
    """A dimer stored across the periodic boundary is unwrapped first."""
    box = Box(lo=np.zeros(3), lengths=np.full(3, 10.0))
    frame = _chains([[9.5, 5, 5], [10.5, 5, 5]], box=box)
    assert frame.positions[1, 0] == pytest.approx(0.5)
    got = chain_form_factor_vector(frame, q_vectors=[[np.pi, 0.0, 0.0]]).values
    assert got[0] == pytest.approx(0.0, abs=1e-15)


def test_vector_form_factor_result_layout():
    q_vectors = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -2.0, 0.5]])
    frame = random_walk_frame(linear_chains([4, 4]), BIG_BOX, np.random.default_rng(1))
    result = chain_form_factor_vector(frame, q_vectors=q_vectors)
    assert isinstance(result.coordinates, PointSet)
    assert result.coordinates.name == "q"
    assert result.coordinates.components == ("q_x", "q_y", "q_z")
    np.testing.assert_array_equal(result.coordinates.points, q_vectors)
    assert result.values.shape == (3,) and result.values[1] == 1.0
    assert result.convention["normalization"] == FORM_FACTOR_VECTOR
    assert result.convention["units"] == "1"
    assert result.convention["q_units"] == "sigma^-1"


@pytest.mark.parametrize("block", [1, 5, 13])
def test_vector_form_factor_is_the_same_in_blocks(monkeypatch, block):
    """Blocks of wavevectors and chains smaller than one chain's phases."""
    frame = random_walk_frame(linear_chains([4] * 5), BIG_BOX, np.random.default_rng(7))
    q_vectors = np.random.default_rng(8).normal(size=(6, 3))
    expected = chain_form_factor_vector(frame, q_vectors=q_vectors).values
    monkeypatch.setattr(form_factor, "_PHASES_PER_BLOCK", block)
    got = chain_form_factor_vector(frame, q_vectors=q_vectors).values
    np.testing.assert_allclose(got, expected, rtol=1e-13, atol=1e-15)


def test_vector_form_factor_labels_q_in_the_frame_units():
    top = linear_chains([3, 3])
    frame = random_walk_frame(top, BIG_BOX, np.random.default_rng(2), units="real")
    result = chain_form_factor_vector(frame, q_vectors=[[1.0, 0.0, 0.0]])
    assert result.convention["q_units"] == "angstrom^-1"


def test_vector_form_factor_shows_the_anisotropy_of_aligned_chains():
    """Rods along z: P(q z) < P(q x) = 1, while the orientational P cannot tell."""
    rod = np.column_stack([np.zeros(6), np.zeros(6), np.arange(6.0)]) + 3.0
    frame = _chains(rod, rod + np.array([5.0, 5.0, 0.0]))
    got = chain_form_factor_vector(frame, q_vectors=[[0, 0, 1.0], [1.0, 0, 0]])
    assert got.values[0] < 0.6 and got.values[1] == pytest.approx(1.0)


# ============================================================
# DIRECTION-RESOLVED FORM FACTOR: PROPERTIES
# ============================================================


@given(
    equal_chain_frames(min_beads=1),
    wavevectors(),
    st.tuples(*[st.floats(-50, 50, allow_subnormal=False)] * 3),
    hnp.arrays(np.int32, (6, 3), elements=st.integers(-3, 3)),
)
@example(
    random_walk_frame(linear_chains([3, 3]), BIG_BOX, np.random.default_rng(0)),
    np.array([[20.0, -20.0, 7.0]]),
    (50.0, -50.0, 0.0),
    np.array([[3, -3, 0], [0, 1, 2]] + [[0, 0, 0]] * 4, dtype=np.int32),
)
def test_vector_form_factor_is_invariant_under_translation_and_rewrapping(
    frame, q_vectors, vector, chain_shifts
):
    """Translating every bead, or moving each chain by whole box lengths."""
    top = frame.topology
    expected = chain_form_factor_vector(frame, q_vectors=q_vectors).values
    moved = frame_from_unwrapped(frame.unwrapped() + np.array(vector), top, frame.box)
    shifts = chain_shifts[: top.n_chains]
    rewrapped = type(frame)(
        frame.box, frame.positions, frame.images + shifts[top.chain_id], top, 0, 0.0
    )
    for other in (moved, rewrapped):
        got = chain_form_factor_vector(other, q_vectors=q_vectors).values
        np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9)


@given(
    equal_chain_frames(min_beads=1),
    wavevectors(),
    st.tuples(*[st.floats(0, 2 * np.pi)] * 3),
)
@example(
    random_walk_frame(linear_chains([4]), BIG_BOX, np.random.default_rng(3)),
    np.array([[0.0, 0.0, 2.0]]),
    (np.pi / 2, np.pi / 2, 0.0),
)
def test_vector_form_factor_is_invariant_when_chains_and_q_rotate_together(
    frame, q_vectors, angles
):
    rotation = _rotation(angles)
    turned = frame_from_unwrapped(
        frame.unwrapped() @ rotation.T, frame.topology, frame.box
    )
    np.testing.assert_allclose(
        chain_form_factor_vector(turned, q_vectors=q_vectors @ rotation.T).values,
        chain_form_factor_vector(frame, q_vectors=q_vectors).values,
        rtol=1e-9,
        atol=1e-9,
    )


@given(equal_chain_frames(min_beads=1), wavevectors())
@example(
    random_walk_frame(linear_chains([1, 1]), BIG_BOX, np.random.default_rng(4)),
    np.array([[20.0, 20.0, 20.0]]),
)
def test_vector_form_factor_is_bounded_one_at_zero_and_even(frame, q_vectors):
    """0 <= P <= 1, P(0) = 1 exactly, and P(q) = P(-q) to round-off."""
    q_all = np.vstack([np.zeros((1, 3)), q_vectors, -q_vectors])
    values = chain_form_factor_vector(frame, q_vectors=q_all).values
    m = q_vectors.shape[0]
    assert values[0] == 1.0
    assert np.all(values >= 0.0) and np.all(values <= 1.0)
    np.testing.assert_allclose(values[1 : m + 1], values[m + 1 :], rtol=1e-12)


@given(equal_chain_frames(min_beads=1), wavevectors(), st.floats(0.1, 10.0))
@example(
    random_walk_frame(linear_chains([5]), BIG_BOX, np.random.default_rng(5)),
    np.array([[1.0, 2.0, -3.0]]),
    7.5,
)
def test_vector_form_factor_scales_as_q_times_r(frame, q_vectors, s):
    """P(q; s r) = P(s q; r): only the products q.r enter."""
    box = Box(lo=frame.box.lo * s, lengths=frame.box.lengths * s)
    scaled = frame_from_unwrapped(s * frame.unwrapped(), frame.topology, box)
    np.testing.assert_allclose(
        chain_form_factor_vector(scaled, q_vectors=q_vectors).values,
        chain_form_factor_vector(frame, q_vectors=s * q_vectors).values,
        rtol=1e-9,
        atol=1e-9,
    )


@given(equal_chain_frames(min_beads=1), st.floats(0.0, 3.0))
@example(
    random_walk_frame(linear_chains([12, 12]), BIG_BOX, np.random.default_rng(6)),
    3.0,
)
def test_vector_form_factor_averages_over_directions_to_chain_form_factor(frame, q):
    """The exact spherical rule gives chain_form_factor within its error bound."""
    directions, weights, degree = _sphere_rule()
    got = weights @ chain_form_factor_vector(frame, q_vectors=q * directions).values
    expected = float(chain_form_factor(frame, q=[q]).values[0])
    x = frame.unwrapped()
    r_max = max(
        float(np.max(np.linalg.norm(x[top_i][:, None] - x[top_i][None], axis=-1)))
        for top_i in _chain_slices(frame)
    )
    bound = _quadrature_bound(q * r_max, degree)
    assert abs(got - expected) <= bound + 1e-12, (got, expected, bound)


def _chain_slices(frame):
    top = frame.topology
    return [
        slice(int(s), int(s + n))
        for s, n in zip(top.chain_starts, top.chain_lengths, strict=True)
    ]


# ============================================================
# STATISTICAL TESTS ON GAUSSIAN CHAINS (fixed seeds)
# ============================================================

GAUSSIAN_N, GAUSSIAN_CHAINS, GAUSSIAN_REPLICAS, GAUSSIAN_BOND = 20, 100, 8, 1.0
GAUSSIAN_Q = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 1.0, 2.0])
Z = 4.0  # normal standard errors: a false failure at a fixed seed is ~6e-5 per q


def _write_gaussian_replica(path, seed):
    """One frame of the module's Gaussian chains as a replica, root_seed = seed."""
    return write_gaussian_trajectory(
        path,
        n_chains=GAUSSIAN_CHAINS,
        n_beads=GAUSSIAN_N,
        seed=seed,
        bond=GAUSSIAN_BOND,
    )


@pytest.fixture(scope="module")
def gaussian_ensemble(tmp_path_factory):
    out = tmp_path_factory.mktemp("gaussian")
    paths = [
        _write_gaussian_replica(out / f"rep{r}.h5", 1000 + r)
        for r in range(GAUSSIAN_REPLICAS)
    ]
    return TrajectoryEnsemble(paths)


def test_ensemble_form_factor_of_gaussian_chains_matches_the_discrete_formula(
    gaussian_ensemble,
):
    result = gaussian_ensemble.evaluate(chain_form_factor, q=GAUSSIAN_Q.tolist())
    expected = gaussian_chain_form_factor(
        GAUSSIAN_Q, n_beads=GAUSSIAN_N, bond=GAUSSIAN_BOND
    )
    assert result.standard_error is not None
    deviation = np.abs(result.mean[0] - expected)
    assert np.all(deviation <= Z * result.standard_error[0]), (deviation, expected)


def test_guinier_rg2_of_gaussian_chains_matches_radius_of_gyration(gaussian_ensemble):
    """Within errors, after the truncation bias the exact discrete curve shows.

    The two come from the same chains, so the test is paired: each replica's
    difference, less the bias, has mean zero (the unpaired errors are about
    15 times larger than the spread of the differences, so would test little).
    """
    p = gaussian_ensemble.evaluate(
        chain_form_factor, q=GAUSSIAN_Q.tolist(), retain_samples=True
    )
    rg = gaussian_ensemble.evaluate(radius_of_gyration, retain_samples=True)
    fit = guinier_fit(p)
    truth = GAUSSIAN_BOND**2 * (GAUSSIAN_N**2 - 1) / (6.0 * GAUSSIAN_N)
    exact = np.tile(
        gaussian_chain_form_factor(GAUSSIAN_Q, n_beads=GAUSSIAN_N, bond=GAUSSIAN_BOND),
        (1, 2, 1),
    )
    reference = guinier_fit(_form_factor_result(GAUSSIAN_Q, exact))
    # the bias is subtracted point by point, so both fits must use the same q
    np.testing.assert_array_equal(fit.q, reference.q)
    bias = float(reference.rg2.value) - truth
    # Gaussian chains: second-order bias -x Var(s) / (6 <s>^2) <= 0 per point
    assert -(reference.q_rg**2) / 6.0 * truth <= bias <= 0.0
    assert fit.n_points >= GUINIER_MIN_POINTS and fit.q_rg <= GUINIER_Q_RG_MAX
    difference = fit.per_replica - rg.samples[0] - bias
    error = difference.std(ddof=1) / math.sqrt(GAUSSIAN_REPLICAS)
    assert abs(difference.mean()) <= Z * error, (difference, bias)


def test_direction_average_of_gaussian_chains_equals_chain_form_factor():
    frame = gaussian_chains(np.random.default_rng(11), 30, 15, 1.0, BIG_BOX)
    directions, weights, degree = _sphere_rule()
    x = frame.unwrapped()
    r_max = max(
        float(np.max(np.linalg.norm(x[s][:, None] - x[s][None], axis=-1)))
        for s in _chain_slices(frame)
    )
    for q in (0.2, 0.6, 1.0):
        got = weights @ chain_form_factor_vector(frame, q_vectors=q * directions).values
        expected = float(chain_form_factor(frame, q=[q]).values[0])
        assert abs(got - expected) <= _quadrature_bound(q * r_max, degree) + 1e-12


# ============================================================
# GUINIER FIT
# ============================================================


def test_guinier_fit_of_exact_debye_data_is_within_its_truncation_bias():
    """The relative bias is the mean over points of -3 ln P / x - 1, in [-x/12, 0].

    For the Debye function -3 ln P(x) / x - 1 = -x/12 + c x^2 with
    0 < c < 0.0043 on 0 < x <= 1, so the fit's relative bias lies in
    [-max(x)/12, 0] and equals -mean(x)/12 to within 0.0043 mean(x^2).
    """
    rg2 = np.array([4.0, 5.0, 6.0])
    q = np.linspace(0.02, 0.5, 25)
    samples = np.stack([debye_function(q, r) for r in rg2])[None]
    fit = guinier_fit(_form_factor_result(q, samples))
    used = q[: fit.n_points]
    np.testing.assert_array_equal(fit.q, used)
    for r, got in zip(rg2, fit.per_replica, strict=True):
        x = used**2 * r
        relative = got / r - 1.0
        assert -x.max() / 12.0 <= relative <= 0.0
        assert abs(relative + x.mean() / 12.0) <= 0.0043 * np.mean(x**2) + 1e-14
    assert float(fit.rg2.value) == pytest.approx(fit.per_replica.mean(), rel=1e-15)
    expected_error = fit.per_replica.std(ddof=1) / math.sqrt(3)
    assert float(fit.rg2.error) == pytest.approx(expected_error, rel=1e-12)


def test_guinier_fit_keeps_only_q_inside_the_range_and_reports_them():
    """Points beyond q R_g = q_rg_max are left out, from the largest q down."""
    q = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.9, 1.5])
    samples = np.stack([debye_function(q, 4.0), debye_function(q, 4.2)])[None]
    fit = guinier_fit(_form_factor_result(q, samples))
    # R_g ~ 2, so q R_g <= 1 keeps q <= 0.4 and drops 0.6, 0.9 and 1.5
    assert fit.n_points == 5 and fit.q.tolist() == [0.05, 0.1, 0.2, 0.3, 0.4]
    assert fit.q_rg == pytest.approx(0.4 * math.sqrt(float(fit.rg2.value)))
    assert fit.q_rg <= fit.q_rg_max == GUINIER_Q_RG_MAX
    assert fit.convention == GUINIER_FIT
    narrow = guinier_fit(_form_factor_result(q, samples), q_rg_max=0.5)
    assert narrow.q.tolist() == [0.05, 0.1, 0.2]


def test_guinier_fit_takes_q_in_any_order_and_ignores_q_zero():
    q = np.array([0.3, 0.0, 0.1, 0.2])
    samples = np.stack([debye_function(q, 1.0), debye_function(q, 1.1)])[None]
    fit = guinier_fit(_form_factor_result(q, samples))
    assert fit.q.tolist() == [0.1, 0.2, 0.3]


def test_guinier_fit_stops_below_the_first_q_where_p_is_not_positive():
    """The fit ends at the first q where a replica has P <= 0, even inside the range.

    A real chain has P > 0 below q R_g = sqrt(3) (P >= 1 - q^2 R_g^2 / 3), so
    a P of 0 at q = 0.3 is put in by hand: the q beyond it (0.35, 0.4) are
    inside q R_g <= 1 and would be fitted if only the bad column were dropped.
    """
    q = np.array([0.1, 0.15, 0.2, 0.3, 0.35, 0.4])
    good = debye_function(q, 1.0)
    bad = good.copy()
    bad[3] = 0.0
    fit = guinier_fit(_form_factor_result(q, np.stack([good, bad])[None]))
    assert fit.q.tolist() == [0.1, 0.15, 0.2]


@pytest.mark.parametrize("q_rg_max", [0.5, 1.0, 1.5])
def test_guinier_fit_range_boundary_is_q_rg_max(q_rg_max):
    """Exact Guinier curves P = exp(-q^2 R_g^2 / 3) give R_g^2 to round-off, so a
    q at 0.999 q_rg_max / R_g is used and one at 1.001 q_rg_max / R_g is not."""
    rg2 = 4.0
    edge = q_rg_max / math.sqrt(rg2)
    q = np.array([0.1, 0.2, 0.3, 0.999, 1.001]) * edge
    samples = np.exp(-np.outer([rg2, rg2], q**2) / 3.0)[None]
    fit = guinier_fit(_form_factor_result(q, samples), q_rg_max=q_rg_max)
    np.testing.assert_array_equal(fit.q, q[:4])
    assert float(fit.rg2.value) == pytest.approx(rg2, rel=1e-12)
    assert fit.q_rg == pytest.approx(0.999 * q_rg_max, rel=1e-12)


def test_guinier_fit_reads_the_requested_slice_of_a_window_result():
    q = np.linspace(0.05, 0.3, 6)
    first = np.stack([debye_function(q, 1.0), debye_function(q, 1.0)])
    second = np.stack([debye_function(q, 2.0), debye_function(q, 2.0)])
    result = _form_factor_result(q, np.stack([first, second]), kind="window")
    assert float(guinier_fit(result, index=1).rg2.value) == pytest.approx(2.0, rel=1e-2)
    assert float(guinier_fit(result).rg2.value) == pytest.approx(1.0, rel=1e-2)


def test_guinier_fit_of_an_ensemble_result(tmp_path):
    """Through TrajectoryEnsemble: the fit matches the per-replica fits by hand."""
    paths = [_write_gaussian_replica(tmp_path / f"r{r}.h5", r) for r in range(3)]
    ensemble = TrajectoryEnsemble(paths)
    q = [0.1, 0.2, 0.3, 0.4]
    result = ensemble.evaluate(chain_form_factor, q=q, retain_samples=True)
    fit = guinier_fit(result)
    by_hand = np.mean(-3.0 * np.log(result.samples[0]) / np.square(q), axis=1)
    np.testing.assert_allclose(fit.per_replica, by_hand, rtol=1e-12)


@given(
    st.floats(0.5, 20.0),
    st.lists(st.floats(0.5, 2.0), min_size=2, max_size=5),
    st.floats(0.3, 1.5),
)
@example(4.0, [1.0, 1.0], 1.0)
def test_guinier_fit_properties(rg2, spread, q_rg_max):
    """Every used q satisfies the rule; the estimate is the mean of per-replica fits;
    the fit scales as P(q; R_g^2) -> P(s q; R_g^2 / s^2)."""
    q = np.linspace(0.01, 3.0, 300) / math.sqrt(rg2)
    samples = np.stack([debye_function(q, rg2 * f) for f in spread])[None]
    fit = guinier_fit(_form_factor_result(q, samples), q_rg_max=q_rg_max)
    assert fit.n_points >= GUINIER_MIN_POINTS
    assert np.max(fit.q) * math.sqrt(float(fit.rg2.value)) <= q_rg_max * (1 + 1e-12)
    assert float(fit.rg2.value) == pytest.approx(np.mean(fit.per_replica), rel=1e-14)
    assert np.all(fit.per_replica > 0.0)
    scaled = guinier_fit(_form_factor_result(2.0 * q, samples), q_rg_max=q_rg_max)
    assert float(scaled.rg2.value) == pytest.approx(float(fit.rg2.value) / 4.0)


# ============================================================
# ERROR CONTRACT
# ============================================================

ROD = _chains([[1.0, 1, 1], [2.0, 1, 1], [3.0, 1, 1]])


@pytest.mark.parametrize(
    ("q_vectors", "match"),
    [
        ([], "shape"),
        (np.zeros((0, 3)), "at least one"),
        ([1.0, 0.0, 0.0], r"\(M, 3\), got \(3,\)"),
        ([[1.0, 0.0]], r"got \(1, 2\)"),
        (np.zeros((2, 3, 1)), r"got \(2, 3, 1\)"),
        ([[1.0, float("nan"), 0.0]], "nan"),
        ([[float("inf"), 0.0, 0.0]], "inf"),
        ([[True, False, False]], "real numbers"),
        ([["1", "0", "0"]], "real numbers"),
        ([[1j, 0.0, 0.0]], "real numbers"),
        ("abc", "real numbers"),
    ],
)
def test_vector_form_factor_rejects_bad_q_vectors(q_vectors, match):
    with pytest.raises(ValidationError, match=match):
        chain_form_factor_vector(ROD, q_vectors=q_vectors)


def test_vector_form_factor_refuses_chains_of_unequal_length():
    frame = random_walk_frame(linear_chains([3, 5]), BIG_BOX, np.random.default_rng(0))
    with pytest.raises(ValidationError, match=r"equal length.*\[3, 5\]"):
        chain_form_factor_vector(frame, q_vectors=[[1.0, 0.0, 0.0]])


def test_vector_form_factor_refuses_an_overflowing_phase():
    # offsets from the chain centre are -2, 0 and 2: 2e308 is beyond range
    rod = _chains([[1.0, 1, 1], [3.0, 1, 1], [5.0, 1, 1]])
    with pytest.raises(ValidationError, match=r"q\.r overflows.*1e\+308"):
        chain_form_factor_vector(rod, q_vectors=[[1e308, 0.0, 0.0]])


@given(st.one_of(st.integers(max_value=0), st.floats(), st.booleans(), st.text()))
@example(True)
def test_vector_form_factor_threads_that_are_not_a_positive_int_raise(threads):
    with pytest.raises(ValidationError, match="threads"):
        chain_form_factor_vector(ROD, q_vectors=[[1.0, 0, 0]], threads=threads)


BAD_Q = [
    ([-0.1], "-0.1"),
    ([float("nan")], "nan"),
    ([float("inf")], "inf"),
    ([True], "real numbers"),
    (["1"], "real numbers"),
    ([1j], "real numbers"),
]


@pytest.mark.parametrize(("q", "match"), BAD_Q)
def test_debye_function_rejects_bad_q(q, match):
    with pytest.raises(ValidationError, match=match):
        debye_function(q, 1.0)


@pytest.mark.parametrize("rg2", [0.0, -1.0, float("nan"), float("inf"), True, "1"])
def test_debye_function_rejects_bad_rg2(rg2):
    with pytest.raises(ValidationError, match=rf"rg2 .*{rg2!r}"):
        debye_function([1.0], rg2)


@pytest.mark.parametrize(("q", "match"), BAD_Q)
def test_gaussian_chain_form_factor_rejects_bad_q(q, match):
    with pytest.raises(ValidationError, match=match):
        gaussian_chain_form_factor(q, n_beads=3, bond=1.0)


@pytest.mark.parametrize(
    ("n_beads", "match"),
    [(0, "at least 1, got 0"), (-2, "-2"), (True, "True"), (2.0, "2.0"), ("3", "'3'")],
)
def test_gaussian_chain_form_factor_rejects_bad_n_beads(n_beads, match):
    with pytest.raises(ValidationError, match=match):
        gaussian_chain_form_factor([1.0], n_beads=n_beads, bond=1.0)


@pytest.mark.parametrize("bond", [0.0, -1.0, float("nan"), float("inf"), True, "1"])
def test_gaussian_chain_form_factor_rejects_bad_bond(bond):
    with pytest.raises(ValidationError, match=rf"bond .*{bond!r}"):
        gaussian_chain_form_factor([1.0], n_beads=3, bond=bond)


def _good_result(q=(0.1, 0.2, 0.3, 0.4)):
    q = np.asarray(q)
    return _form_factor_result(
        q, np.stack([debye_function(q, 1.0), debye_function(q, 1.2)])[None]
    )


def _relabelled(result, **changes):
    fields = {
        "kind": result.kind,
        "times": result.times,
        "mean": result.mean,
        "standard_deviation": result.standard_deviation,
        "standard_error": result.standard_error,
        "replica_count": result.replica_count,
        "coordinates": result.coordinates,
        "metadata": dict(result.metadata),
        "samples": result.samples,
    }
    fields.update(changes)
    return type(result)(**fields)


@pytest.mark.parametrize(
    ("make", "match"),
    [
        (lambda: np.ones(3), "TimeResolvedResult, got ndarray"),
        (lambda: _relabelled(_good_result(), samples=None), "retain_samples=True"),
        (
            lambda: _relabelled(_good_result(), metadata={}),
            "single-chain form factor, got None",
        ),
        (
            lambda: _relabelled(
                _good_result(), metadata={"convention": {"quantity": "msid"}}
            ),
            "got 'msid'",
        ),
        (
            lambda: _relabelled(
                _good_result(),
                coordinates=SeparableAxes((("k", np.array([0.1, 0.2, 0.3, 0.4])),)),
            ),
            r"single q axis, got \('k',\)",
        ),
        (
            lambda: _form_factor_result([0.1, 0.2, 0.3, 0.1], np.full((1, 2, 4), 0.9)),
            r"distinct.*0\.1",
        ),
    ],
)
def test_guinier_fit_rejects_bad_results(make, match):
    with pytest.raises(ValidationError, match=match):
        guinier_fit(make())


def test_guinier_fit_needs_two_replicas():
    q = np.array([0.1, 0.2, 0.3])
    one = _form_factor_result(q, debye_function(q, 1.0)[None, None])
    with pytest.raises(ValidationError, match="at least two replicas, got 1"):
        guinier_fit(one)


@pytest.mark.parametrize(
    ("index", "match"),
    [(1, r"index 1 is not in \[0, 1\)"), (-1, "-1"), (True, "True"), (0.0, "0.0")],
)
def test_guinier_fit_rejects_a_bad_index(index, match):
    with pytest.raises(ValidationError, match=match):
        guinier_fit(_good_result(), index=index)


@pytest.mark.parametrize(
    "q_rg_max", [0.0, -1.0, float("nan"), float("inf"), True, "1", math.sqrt(3), 2.0]
)
def test_guinier_fit_rejects_a_bad_q_rg_max(q_rg_max):
    with pytest.raises(ValidationError, match=rf"q_rg_max .*{q_rg_max!r}"):
        guinier_fit(_good_result(), q_rg_max=q_rg_max)


def test_guinier_fit_refuses_too_few_points_in_range():
    """Two points inside q R_g <= 1 are fewer than GUINIER_MIN_POINTS: refuse."""
    q = np.array([0.1, 0.4, 1.0, 2.0, 3.0])
    samples = np.stack([debye_function(q, 1.0), debye_function(q, 1.1)])[None]
    with pytest.raises(
        ValidationError, match=r"only 2 of 5 positive .* q R_g <= 0\.5.*at least 3"
    ):
        guinier_fit(_form_factor_result(q, samples), q_rg_max=0.5)


def test_guinier_fit_refuses_when_no_q_is_positive():
    q = np.array([0.0, 0.01])
    samples = np.stack([debye_function(q, 1.0), debye_function(q, 1.1)])[None]
    with pytest.raises(ValidationError, match=r"only 1 of 1 positive"):
        guinier_fit(_form_factor_result(q, samples))


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"rg2": 1.0}, "0-d Estimate"),
        ({"rg2": Estimate(np.ones(1), np.full(1, 0.1))}, "0-d Estimate"),
        ({"per_replica": [1.0]}, "at least two"),
        ({"q": [0.2, 0.1, 0.3]}, "increasing"),
        ({"q": [0.1, 0.2]}, "at least 3"),
        ({"q_rg": float("nan")}, "q_rg"),
        ({"q_rg": 2.0}, "exceeds q_rg_max"),
        ({"q_rg_max": -1.0}, "q_rg_max"),
        ({"q_rg_max": 1.8}, r"\(0, sqrt\(3\)\)"),
        ({"convention": ""}, "convention"),
    ],
)
def test_guinier_fit_type_validates_its_fields(changes, match):
    fields = {
        "rg2": Estimate(1.0, 0.1),
        "per_replica": [0.9, 1.1],
        "q": [0.1, 0.2, 0.3],
        "q_rg": 0.3,
        "q_rg_max": 1.0,
        "convention": GUINIER_FIT,
    }
    fields.update(changes)
    with pytest.raises(ValidationError, match=match):
        GuinierFit(**fields)


def test_guinier_fit_type_equality_and_pickle():
    import pickle

    fit = guinier_fit(_good_result())
    again = pickle.loads(pickle.dumps(fit))
    assert again == fit and again.per_replica.flags.writeable is False
    assert fit != guinier_fit(_good_result(), q_rg_max=0.35)


def test_guinier_fit_refuses_a_negative_rg2():
    """P above 1 by round-off at every q (ln P > 0) is refused by the D-390 floor."""
    q = np.array([1e-3, 2e-3, 3e-3])
    samples = np.full((1, 2, 3), 1.0 + 4e-16)
    with pytest.raises(ValidationError, match=r"q = 0\.001 has 1 - P = -4.*round-off"):
        guinier_fit(_form_factor_result(q, samples))


def test_guinier_fit_refuses_samples_that_are_not_finite():
    q = np.array([0.1, 0.2, 0.3])
    samples = np.full((1, 2, 3), 0.9)
    samples[0, 1, 2] = np.nan
    with pytest.raises(ValidationError, match="must be finite"):
        guinier_fit(_form_factor_result(q, samples))


def test_guinier_fit_refuses_when_every_q_is_zero_or_past_a_zero_of_p():
    zero = _form_factor_result([0.0], np.ones((1, 2, 1)))
    with pytest.raises(ValidationError, match="only 0 of 0 positive"):
        guinier_fit(zero)
    q = np.array([0.0, 5.0, 6.0])
    past = _form_factor_result(q, np.tile([1.0, 0.0, 0.1], (1, 2, 1)))
    with pytest.raises(ValidationError, match="only 0 of 2 positive"):
        guinier_fit(past)


def test_guinier_fit_type_is_not_equal_to_other_types():
    assert guinier_fit(_good_result()) != 1.0


def test_vector_form_factor_evaluates_over_an_ensemble(gaussian_ensemble):
    """Isotropic Gaussian chains: P(q) along any axis is the discrete formula."""
    q_vectors = np.array([[0.3, 0.0, 0.0], [0.0, 0.3, 0.0], [0.0, 0.0, 0.3]])
    result = gaussian_ensemble.evaluate(chain_form_factor_vector, q_vectors=q_vectors)
    assert isinstance(result.coordinates, PointSet)
    expected = gaussian_chain_form_factor([0.3], n_beads=GAUSSIAN_N, bond=1.0)
    assert result.standard_error is not None
    assert np.all(np.abs(result.mean[0] - expected) <= Z * result.standard_error[0])


# ----- D-390: q so small that 1 - P is at round-off -----


def _gaussian_replica_samples(q):
    """chain_form_factor of 4 replicas of 100 Gaussian chains (N = 20), (1, 4, Q)."""
    box = Box(lo=np.zeros(3), lengths=np.full(3, 200.0))
    frames = [
        gaussian_chains(np.random.default_rng(s), 100, 20, 1.0, box) for s in range(4)
    ]
    return np.stack([chain_form_factor(f, q=q).values for f in frames])[None]


def test_regression_D390_q_at_round_off_is_refused():
    """D-390: q = 1e-8 gave R_g^2 25 % low, and q ~ 1e-9 gave 0 +- 0, silently."""
    for q in ([1e-8, 0.1, 0.2, 0.3], [1e-9, 2e-9, 3e-9]):
        result = _form_factor_result(q, _gaussian_replica_samples(q))
        with pytest.raises(
            ValidationError, match=r"q = 1e-0[89] has 1 - P = .* round-off"
        ):
            guinier_fit(result)
    # the edge: q = 1e-3 has 1 - P ~ 1e-6, well above the floor, and is fitted
    q = [1e-3, 0.1, 0.2, 0.3]
    fit = guinier_fit(_form_factor_result(q, _gaussian_replica_samples(q)))
    assert fit.n_points == 4 and 3.0 < float(fit.rg2.value) < 3.6


@given(st.floats(1e-12, 0.25), st.floats(0.5, 20.0))
@example(1e-8, 3.3)
def test_guinier_fit_refuses_every_q_whose_drop_is_below_the_floor(small, rg2):
    """A q with 1 - P below GUINIER_MIN_DROP in any replica is refused, not fitted."""
    q = np.array([small, 0.3, 0.5, 0.7, 0.9]) / math.sqrt(rg2)
    samples = np.stack([debye_function(q, rg2), debye_function(q, 1.1 * rg2)])[None]
    drop = 1.0 - samples[0, :, 0]
    result = _form_factor_result(q, samples)
    if np.min(drop) < GUINIER_MIN_DROP:
        with pytest.raises(ValidationError, match="round-off"):
            guinier_fit(result)
    else:
        fit = guinier_fit(result)
        assert fit.q[0] == q[0]


@pytest.mark.parametrize("offset", [2.0**20, 2.0**26])
def test_vector_form_factor_is_exact_far_from_the_origin(offset):
    """Each chain is centred before its phases are taken.

    Coordinates on a grid of 1/1024 and a box of side 16 make the offset,
    the wrapping and the centres exact, so the centred chains are bit for
    bit those at the origin; phases taken from the raw coordinates instead
    lose about q offset eps (8e-10 relative at 1e6).
    """
    box = Box(lo=np.zeros(3), lengths=np.full(3, 16.0))
    steps = np.round(np.random.default_rng(9).normal(size=(3, 8, 3)) * 1024) / 1024
    x = np.cumsum(steps, axis=1).reshape(-1, 3) + 4.0
    top = linear_chains([8] * 3)
    q_vectors = np.array([[1.0, 2.0, 3.0], [0.3, -0.7, 0.2]])
    near = frame_from_unwrapped(x, top, box)
    far = frame_from_unwrapped(x + offset, top, box)
    np.testing.assert_allclose(
        chain_form_factor_vector(far, q_vectors=q_vectors).values,
        chain_form_factor_vector(near, q_vectors=q_vectors).values,
        rtol=1e-12,
        atol=0.0,
    )
