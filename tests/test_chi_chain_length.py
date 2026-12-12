"""chi(N) extrapolated from the chain lengths, and polyequil-chi-extrapolate.

The fit is checked against exact series, a hand-solved two-point case,
``scipy.optimize.curve_fit``, and the coverage of its error bar over seeded
noisy series, which is known exactly for a linear fit whose error is
inflated by max(1, sqrt(chi2 / dof)).
"""

import json
import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import integrate, optimize, special, stats

from polyequil.conventions import (
    CHI_CHAIN_LENGTH,
    CHI_EXTRAPOLATION_DEFAULT_FORM,
    CHI_EXTRAPOLATION_FORMS,
)
from polyequil.errors import ValidationError
from polyequil.indices import Estimate, orientational_index
from polyequil.orientational_susceptibility import chain_length
from polyequil.orientational_susceptibility.chain_length import (
    chi_extrapolation,
    fit_chain_length,
)
from tests.conftest import make_run_set, strict_json
from tests.strategies import chain_length_series

LADDER = np.array([10.0, 20.0, 40.0, 80.0, 160.0])


def series(chi_inf, a, lengths, power=1.0):
    """Return chi_inf + a N^(-power) at each chain length."""
    return chi_inf + a * np.asarray(lengths, dtype=np.float64) ** -power


# ============================================================
# EXAMPLE TESTS: the fit against exact and independent references
# ============================================================


def test_two_points_by_hand_are_unchecked():
    """Two points, 1/N: the line through them, its error by propagation."""
    n1, n2, c1, c2, s1, s2 = 20.0, 50.0, 0.30, 0.32, 0.01, 0.02
    fit = fit_chain_length([n1, n2], Estimate([c1, c2], [s1, s2]))
    w1, w2 = n1 / (n2 - n1), n2 / (n2 - n1)
    assert float(fit.chi_infinity.value) == pytest.approx(w2 * c2 - w1 * c1, rel=1e-12)
    assert float(fit.chi_infinity.error) == pytest.approx(
        math.hypot(w2 * s2, w1 * s1), rel=1e-12
    )
    assert fit.dof == 0
    assert fit.p_value is None
    assert fit.chi2 == 0.0
    assert fit.scale == 1.0
    result = chi_extrapolation(
        [n1, n2], Estimate([c1, c2], [s1, s2]), target_n=math.inf
    )
    assert result.status == "unchecked: dof = 0"


def test_fit_agrees_with_curve_fit():
    """Coefficients and covariance agree with scipy's absolute-sigma fit."""
    rng = np.random.default_rng(7)
    errors = rng.uniform(0.005, 0.02, LADDER.size)
    chi = series(0.3, -1.5, LADDER) + rng.normal(0.0, errors)
    fit = fit_chain_length(LADDER, Estimate(chi, errors), form="1/N + 1/N^2")
    popt, pcov = optimize.curve_fit(
        lambda n, c, a, b: c + a / n + b / n**2,
        LADDER,
        chi,
        sigma=errors,
        absolute_sigma=True,
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    # curve_fit iterates to a tolerance: agreement far inside the errors
    np.testing.assert_array_less(
        np.abs(fit.coefficients - popt), 1e-5 * np.sqrt(np.diag(pcov))
    )
    # and a covariance from a finite-difference Jacobian
    np.testing.assert_allclose(fit.covariance, pcov, rtol=1e-6)


def test_line_fit_agrees_with_the_closed_form():
    """1/N is a weighted straight line in x = 1/N: Numerical Recipes 15.2."""
    rng = np.random.default_rng(8)
    errors = rng.uniform(0.005, 0.02, LADDER.size)
    chi = series(0.3, -1.5, LADDER) + rng.normal(0.0, errors)
    w, x = 1.0 / errors**2, 1.0 / LADDER
    s, sx, sy, sxx, sxy = w.sum(), w @ x, w @ chi, w @ x**2, w @ (x * chi)
    delta = s * sxx - sx**2
    fit = fit_chain_length(LADDER, Estimate(chi, errors))
    c, a = (sxx * sy - sx * sxy) / delta, (s * sxy - sx * sy) / delta
    np.testing.assert_allclose(fit.coefficients, [c, a], rtol=1e-12)
    np.testing.assert_allclose(
        fit.covariance, np.array([[sxx, -sx], [-sx, s]]) / delta, rtol=1e-12
    )
    residual = (chi - c - a * x) / errors
    assert fit.chi2 == pytest.approx(float(residual @ residual), rel=1e-10)
    assert fit.dof == LADDER.size - 2
    assert fit.p_value == pytest.approx(float(stats.chi2.sf(fit.chi2, fit.dof)))


def exact_coverage(dof):
    """P(|Z| < max(1, sqrt(X / dof))), Z normal and X chi2(dof) independent:
    the coverage of one inflated error bar of a linear fit."""

    def integrand(x):
        return special.erf(max(1.0, math.sqrt(x / dof)) / math.sqrt(2.0)) * (
            stats.chi2.pdf(x, dof)
        )

    below, _ = integrate.quad(integrand, 0.0, dof)
    above, _ = integrate.quad(integrand, dof, np.inf)
    return below + above


def test_coverage_with_a_known_limit():
    """2000 seeded noisy series: the pull is centred and covers as predicted."""
    rng = np.random.default_rng(2026)
    errors = np.array([0.02, 0.015, 0.01, 0.01, 0.008])
    count, pulls = 2000, []
    for _ in range(count):
        chi = series(0.25, 2.0, LADDER) + rng.normal(0.0, errors)
        fit = fit_chain_length(LADDER, Estimate(chi, errors))
        pulls.append(
            (float(fit.chi_infinity.value) - 0.25) / float(fit.chi_infinity.error)
        )
    pulls_array = np.asarray(pulls)
    inside = float(np.mean(np.abs(pulls_array) < 1.0))
    expected = exact_coverage(LADDER.size - 2)
    assert expected > 0.6827
    assert abs(float(pulls_array.mean())) < 0.1
    assert abs(inside - expected) < 3.0 * math.sqrt(expected * (1 - expected) / count)


def test_a_wrong_form_is_noticed():
    """chi_inf + c / sqrt(N) fitted with 1/N: inconsistent, and the
    1/sqrt(N) alternative recovers chi_inf."""
    chi = series(0.3, 0.5, LADDER, power=0.5)
    result = chi_extrapolation(LADDER, Estimate(chi, 1e-3), target_n=math.inf)
    assert result.status.startswith("inconsistent: p = ")
    assert result.fit.scale > 1.0
    assert result.form_spread is not None
    assert result.form_spread > float(result.fit.chi_target.error)
    root = result.alternatives["1/sqrt(N)"]
    assert float(root.chi_infinity.value) == pytest.approx(0.3, abs=1e-10)
    assert root.chi2 < 1e-12


def test_overstated_errors_leave_the_scale_at_one():
    """Errors ten times the noise: the fit is never deflated."""
    rng = np.random.default_rng(11)
    for _ in range(20):
        chi = series(0.3, 1.0, LADDER) + rng.normal(0.0, 0.01, LADDER.size)
        fit = fit_chain_length(LADDER, Estimate(chi, 0.1))
        assert fit.scale == 1.0


def test_flat_series_of_independent_bonds():
    """chi = 1/(5T) at every N (T8): every form returns it, slope zero within
    its error."""
    temperature, rng = 1.0, np.random.default_rng(3)
    errors = np.full(LADDER.size, 0.002)
    chi = 1.0 / (5.0 * temperature) + rng.normal(0.0, errors)
    result = chi_extrapolation(LADDER, Estimate(chi, errors), target_n=math.inf)
    for fit in [result.fit, *result.alternatives.values()]:
        assert abs(float(fit.chi_infinity.value) - 0.2) < 4 * float(
            fit.chi_infinity.error
        )
    slope = result.fit.coefficients[1]
    assert abs(slope) < 4.0 * math.sqrt(result.fit.covariance[1, 1])


def test_target_n_and_the_orientational_index():
    """chi at a finite target is chi_inf + a / N_t, and goes into X_Q."""
    chi = series(0.3, -2.0, LADDER)
    result = chi_extrapolation(LADDER, Estimate(chi, 0.01), target_n=400.0)
    assert float(result.fit.chi_target.value) == pytest.approx(0.3 - 2.0 / 400.0)
    assert result.reach == pytest.approx(400.0 / 160.0)
    assert result.target_n == 400.0
    assert float(result.fit.chi_target.error) < float(result.fit.chi_infinity.error)
    index = orientational_index(
        Estimate(0.3 - 2.0 / 400.0, 0.01), temperature=1.0, chi=result.fit.chi_target
    )
    assert float(index.value) == pytest.approx(0.0, abs=1e-12)


def test_alternatives_are_every_other_form_that_fits():
    """With three points the two-power form fits with dof 0; with two it is
    skipped, and the reason recorded."""
    chi = series(0.3, 1.0, LADDER[:3])
    three = chi_extrapolation(LADDER[:3], Estimate(chi, 0.01), target_n=math.inf)
    assert set(three.alternatives) == set(CHI_EXTRAPOLATION_FORMS) - {"1/N"}
    assert three.alternatives["1/N + 1/N^2"].dof == 0
    two = chi_extrapolation(LADDER[:2], Estimate(chi[:2], 0.01), target_n=math.inf)
    assert "1/N + 1/N^2" not in two.alternatives
    assert "1/N + 1/N^2" in two.skipped
    one = chi_extrapolation(
        LADDER[:1], Estimate(chi[:1], 0.01), target_n=math.inf, form="constant"
    )
    assert one.alternatives == {}
    assert one.form_spread is None
    assert one.status == "unchecked: dof = 0"


def test_the_default_form_is_the_convention():
    assert chain_length.DEFAULT_FORM == CHI_EXTRAPOLATION_DEFAULT_FORM == "1/N"
    assert chain_length.FORMS is CHI_EXTRAPOLATION_FORMS


@pytest.mark.parametrize(
    ("lengths", "values", "kwargs", "match"),
    [
        ([20.0], ([0.3], 0.01), {}, "fewer points"),
        ([20.0, 20.0], ([0.3, 0.31], 0.01), {}, "distinct"),
        ([1.0, 20.0], ([0.3, 0.31], 0.01), {}, "1.0"),
        ([math.nan, 20.0], ([0.3, 0.31], 0.01), {}, "nan"),
        ([10.0, 20.0], ([0.3, 0.31], [0.01, 0.0]), {}, "0.0"),
        ([10.0, 20.0], ([0.3, math.inf], 0.01), {}, "inf"),
        ([10.0, 20.0, 40.0], ([0.3, 0.31], 0.01), {}, "3 chain lengths"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"form": "1/N^3"}, "1/N\\^3"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"target_n": 15.0}, "15"),
        ([10.0, 20.0], ([0.3, 0.31], 0.01), {"target_n": math.nan}, "nan"),
        (
            [1e7, 1e7 + 1, 1e7 + 2],
            ([0.3, 0.31, 0.32], 0.01),
            {"form": "1/N + 1/N^2"},
            "singular",
        ),
        ([True, 20.0], ([0.3, 0.31], 0.01), {}, "True"),
    ],
)
def test_documented_errors_are_raised(lengths, values, kwargs, match):
    chi = Estimate(*values)
    with pytest.raises(ValidationError, match=match):
        fit_chain_length(lengths, chi, **kwargs)
    target = kwargs.pop("target_n", math.inf)
    with pytest.raises(ValidationError, match=match):
        chi_extrapolation(lengths, chi, target_n=target, **kwargs)


def test_chi_must_be_an_estimate():
    with pytest.raises(ValidationError, match="Estimate"):
        fit_chain_length([10.0, 20.0], [0.3, 0.31])


# ============================================================
# PROPERTY TESTS
# ============================================================


@given(chain_length_series())
def test_exact_series_are_recovered(case):
    """A noise-free chi_inf + a / N is returned exactly, chi2 = 0, scale 1."""
    lengths = case["chain_lengths"]
    chi = series(case["chi_inf"], case["a"], lengths)
    fit = fit_chain_length(lengths, Estimate(chi, case["errors"]))
    scale = abs(case["chi_inf"]) + abs(case["a"])
    np.testing.assert_allclose(
        fit.coefficients, [case["chi_inf"], case["a"]], rtol=1e-9, atol=1e-9 * scale
    )
    assert fit.chi2 < 1e-14 * (1.0 + scale / float(np.min(case["errors"]))) ** 2
    assert fit.scale == 1.0
    assert fit.dof == lengths.size - 2


@given(chain_length_series(), st.floats(1.0, 100.0), st.integers(0, 2**32 - 1))
def test_scaling_the_errors_up_never_reduces_the_error(case, factor, seed):
    """Errors times f >= 1: the reported error is max(f, r) s0 >= max(1, r) s0."""
    lengths, errors = case["chain_lengths"], case["errors"]
    rng = np.random.default_rng(seed)
    chi = series(case["chi_inf"], case["a"], lengths) + rng.normal(0.0, errors)
    base = fit_chain_length(lengths, Estimate(chi, errors))
    wider = fit_chain_length(lengths, Estimate(chi, factor * errors))
    assert float(wider.chi_infinity.error) >= float(base.chi_infinity.error) * (
        1.0 - 1e-9
    )
    assert wider.scale >= 1.0
    if base.dof > 0:
        assert base.scale == max(1.0, math.sqrt(base.chi2 / base.dof))


@given(
    chain_length_series(min_size=2), st.sampled_from(sorted(CHI_EXTRAPOLATION_FORMS))
)
def test_every_form_fits_or_is_refused_and_errors_are_finite(case, form):
    """A form fits whenever it has enough distinct points; its errors are
    finite and non-negative, and dof counts the free points."""
    lengths = case["chain_lengths"]
    chi = Estimate(series(case["chi_inf"], case["a"], lengths), case["errors"])
    parameters = 1 + len(CHI_EXTRAPOLATION_FORMS[form])
    if lengths.size < parameters:
        with pytest.raises(ValidationError, match="fewer points"):
            fit_chain_length(lengths, chi, form=form)
        return
    try:
        fit = fit_chain_length(lengths, chi, form=form)
    except ValidationError as error:
        message = str(error)
    else:
        message = ""
    if message:
        assert "singular" in message
        return
    assert fit.dof == lengths.size - parameters
    assert math.isfinite(float(fit.chi_infinity.error))
    assert float(fit.chi_infinity.error) >= 0.0
    assert (fit.p_value is None) == (fit.dof == 0)


# ============================================================
# THE COMMAND
# ============================================================


def write_chi(set_dir, value, error, *, temperature=None, **options):
    """Write the chi.json polyequil-chi would leave in a set (under
    chi/T<temperature> for a set with a thermal history)."""
    out = set_dir / "chi"
    recorded = {"ktheta": 1.5, "segment_bonds": 1, "model": "kg", "temperature": 1.0}
    if temperature is not None:
        out = out / f"T{temperature:g}"
        recorded["temperature"] = temperature
    out.mkdir(parents=True)
    record = {
        "schema": 2,
        "chi": None if value is None else {"value": value, "error": error},
        "options": recorded | options,
    }
    (out / "chi.json").write_text(json.dumps(record))


@pytest.fixture
def kg_sets(tmp_path):
    """Three Kremer-Grest sets, N = 10, 20 and 40, with chi = 0.3 - 1 / N."""
    sets = []
    for n in (10, 20, 40):
        set_dir = make_run_set(tmp_path / f"N{n}", chain_lengths=(n, n))
        write_chi(set_dir, 0.3 - 1.0 / n, 0.01)
        sets.append(set_dir)
    return sets


def run(argv, capsys):
    """Run the command; return (exit code, stdout, stderr)."""
    code = 0
    try:
        chain_length.main([str(a) for a in argv])
    except SystemExit as stop:
        code = stop.code
    out = capsys.readouterr()
    return code, out.out, out.err


def test_command_writes_the_extrapolation(kg_sets, tmp_path, capsys):
    out = tmp_path / "out" / "chi_inf.json"
    code, stdout, stderr = run([*kg_sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 0, stderr
    record = strict_json(out.read_text())
    direct = chi_extrapolation(
        [10, 20, 40],
        Estimate([0.3 - 0.1, 0.3 - 0.05, 0.3 - 0.025], 0.01),
        target_n=math.inf,
    )
    assert record["schema"] == 1
    assert record["fit"]["chi_infinity"]["value"] == pytest.approx(
        float(direct.fit.chi_infinity.value)
    )
    assert record["fit"]["chi_target"]["error"] == pytest.approx(
        float(direct.fit.chi_target.error)
    )
    assert record["target_n"] is None
    assert record["target_n_status"].startswith("+inf")
    assert record["reach"] is None
    assert record["status"] == direct.status == "checked"
    assert [s["chain_length"] for s in record["sets"]] == [10, 20, 40]
    assert set(record["alternatives"]) == {"1/N + 1/N^2", "1/sqrt(N)", "constant"}
    assert record["alternatives"]["1/N + 1/N^2"]["p_value"] is None
    assert record["form_spread"] == pytest.approx(direct.form_spread)
    assert record["conventions"]["chain_length"] == CHI_CHAIN_LENGTH
    assert record["options"] == {
        "model": "kg",
        "temperature": 1.0,
        "ktheta": 1.5,
        "segment_bonds": 1,
    }
    for form in CHI_EXTRAPOLATION_FORMS:
        assert form in stdout
    assert "WARNING" not in stdout


def test_command_warns_when_unchecked(tmp_path, capsys):
    sets = []
    for n in (10, 20):
        sets.append(make_run_set(tmp_path / f"N{n}", chain_lengths=(n,)))
        write_chi(sets[-1], 0.3 - 1.0 / n, 0.01)
    out = tmp_path / "x.json"
    code, stdout, _ = run([*sets, "--target-n", "500", "--out", out], capsys)
    assert code == 0
    assert "WARNING" in stdout and "unchecked" in stdout
    record = strict_json(out.read_text())
    assert record["fit"]["p_value"] is None
    assert record["target_n"] == 500.0
    assert record["reach"] == pytest.approx(25.0)


def test_command_reads_the_record_at_the_temperature(tmp_path, capsys):
    """A set with a thermal history: chi.json under chi/T<temperature>; a
    record of another temperature than the production's is refused."""
    sets = []
    for n in (10, 20, 40):
        set_dir = make_run_set(
            tmp_path / f"N{n}", model="grest", temperatures=(1.0, 0.6),
            chain_lengths=(n,),
        )  # fmt: skip
        write_chi(set_dir, 0.4 - 1.0 / n, 0.01, temperature=0.6, model="grest")
        sets.append(set_dir)
    out = tmp_path / "x.json"
    argv = [*sets, "--target-n", "inf", "--out", out, "--temperature", "0.6"]
    code, _, stderr = run(argv, capsys)
    assert code == 0, stderr
    record = strict_json(out.read_text())
    assert record["options"]["temperature"] == 0.6
    assert record["fit"]["chi_infinity"]["value"] == pytest.approx(0.4)
    code, _, stderr = run([*sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 1  # two temperatures and none named
    assert "temperature" in stderr
    changed(sets, 1, temperature=1.0, subdirectory="T0.6")
    code, _, stderr = run(argv, capsys)
    assert code == 1
    assert sets[1].name in stderr and "0.6" in stderr


def test_command_takes_old_records_without_the_later_options(tmp_path, capsys):
    """A chi.json of before segment_bonds, model and temperature were recorded
    is read with the values those sets used."""
    sets = []
    for n in (10, 20, 40):
        set_dir = make_run_set(tmp_path / f"N{n}", chain_lengths=(n,))
        out = set_dir / "chi"
        out.mkdir()
        record = {"chi": {"value": 0.3 - 1.0 / n, "error": 0.01},
                  "options": {"ktheta": 1.5}}  # fmt: skip
        (out / "chi.json").write_text(json.dumps(record))
        sets.append(set_dir)
    code, _, stderr = run(
        [*sets, "--target-n", "inf", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 0, stderr


def changed(sets, index, subdirectory="", **options):
    """Rewrite one set's chi.json with other options."""
    path = sets[index] / "chi" / subdirectory / "chi.json"
    record = json.loads(path.read_text())
    record["options"] |= options
    path.write_text(json.dumps(record))


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"segment_bonds": 2}, "segment_bonds"),
        ({"ktheta": 0.0}, "ktheta"),
        ({"temperature": 0.9}, "temperature"),
        ({"model": "grest"}, "model"),
    ],
)
def test_command_refuses_sets_that_differ(kg_sets, tmp_path, capsys, change, needle):
    changed(kg_sets, 2, **change)
    out = tmp_path / "x.json"
    code, _, stderr = run([*kg_sets, "--target-n", "inf", "--out", out], capsys)
    assert code == 1
    assert needle in stderr
    assert kg_sets[2].name in stderr
    if needle != "temperature":  # else refused alone: not its production's
        assert kg_sets[0].name in stderr
    assert "Traceback" not in stderr
    assert not out.exists()


def test_command_refuses_equal_chain_lengths(tmp_path, capsys):
    sets = []
    for name in ("a", "b"):
        sets.append(make_run_set(tmp_path / name, chain_lengths=(10,)))
        write_chi(sets[-1], 0.3, 0.01)
    code, _, stderr = run(
        [*sets, "--target-n", "inf", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert "a" in stderr and "b" in stderr and "10" in stderr


def test_command_refuses_a_set_without_chi(kg_sets, tmp_path, capsys):
    (kg_sets[1] / "chi" / "chi.json").unlink()
    code, _, stderr = run(
        [*kg_sets, "--target-n", "inf", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert kg_sets[1].name in stderr and "chi.json" in stderr


def test_command_refuses_a_record_without_chi(kg_sets, tmp_path, capsys):
    path = kg_sets[1] / "chi" / "chi.json"
    record = json.loads(path.read_text())
    record["chi"] = None
    path.write_text(json.dumps(record))
    code, _, stderr = run(
        [*kg_sets, "--target-n", "inf", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert kg_sets[1].name in stderr


def test_command_refuses_a_polydisperse_set(tmp_path, capsys):
    sets = [make_run_set(tmp_path / "N10", chain_lengths=(10,))]
    sets.append(make_run_set(tmp_path / "mixed", chain_lengths=(20, 30)))
    for set_dir in sets:
        write_chi(set_dir, 0.3, 0.01)
    code, _, stderr = run(
        [*sets, "--target-n", "inf", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert "mixed" in stderr and "20" in stderr and "30" in stderr


def test_command_refuses_interpolation(kg_sets, tmp_path, capsys):
    code, _, stderr = run(
        [*kg_sets, "--target-n", "15", "--out", tmp_path / "x.json"], capsys
    )
    assert code == 1
    assert "15" in stderr and "Traceback" not in stderr


@pytest.mark.parametrize("argv", [["--target-n", "nan"], ["--target-n", "-3"],
                                  ["--target-n", "x"], ["--form", "1/N^3"],
                                  ["--target-n", "inf"]])  # fmt: skip
def test_command_usage_errors(kg_sets, tmp_path, capsys, argv):
    extra = (
        []
        if argv[0] == "--target-n" and argv[1] == "inf"
        else ["--out", tmp_path / "x"]
    )
    if argv[0] == "--form":
        extra += ["--target-n", "inf"]
    code, _, stderr = run([*kg_sets, *argv, *extra], capsys)
    assert code == 2
    assert "Traceback" not in stderr


@settings(max_examples=20, deadline=None)
@given(st.floats(allow_nan=True, allow_infinity=True))
def test_any_target_is_used_or_refused(value):
    """--target-n: a number of at least 2 or inf is taken, anything else is a
    usage error."""
    if (math.isfinite(value) and value >= 2.0) or value == math.inf:
        assert chain_length._target_n(repr(value)) == value
    else:
        with pytest.raises(Exception, match="target"):
            chain_length._target_n(repr(value))
