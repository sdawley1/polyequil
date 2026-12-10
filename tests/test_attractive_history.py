"""Tests of the thermal-history schedules (polyequil.attractive.history)."""

import itertools
import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.attractive import history
from polyequil.attractive.history import Stage, schedule, step_temperatures, time_steps
from polyequil.errors import ValidationError

# Temperatures and steps on a grid of 0.01, so that two temperatures of a
# stepwise history never agree to six digits (that case is an error contract).
targets = st.integers(5, 99).map(lambda i: i / 100)
steps = st.integers(1, 120).map(lambda i: i / 100)
timesteps = st.sampled_from([0.0025, 0.005, 0.01, 0.012])
times = st.floats(0.1, 5000.0)
rates = st.floats(1e-6, 1.0)


def check_counts(stages):
    """Step counts are integers in range, and the stages chain in temperature."""
    for stage in stages:
        counts = (stage.ramp_steps, stage.hold_steps, stage.average_steps)
        assert all(type(count) is int and count >= 0 for count in counts)
        assert type(stage.dense_steps) is int
        assert 0 <= stage.dense_steps <= stage.ramp_steps + stage.hold_steps
        assert 1 <= stage.average_steps <= stage.hold_steps
        assert stage.directory == f"T{stage.t_stop:g}"
    assert stages[0].t_start == history.T_PREPARED
    for before, after in itertools.pairwise(stages):
        assert after.t_start == before.t_stop


# ----- time_steps -----


@given(st.floats(0.0, 1e6), timesteps)
def test_time_steps_reproduce_the_time_to_half_a_timestep(time, timestep):
    count = time_steps(time, timestep)
    assert type(count) is int and count >= 0
    assert abs(count * timestep - time) <= 0.5 * timestep * (1 + 1e-9)


def test_time_steps_references_and_validation():
    assert time_steps(500.0, 0.005) == 100_000
    assert time_steps(0.0, 0.005) == 0
    assert time_steps(0.012, 0.005) == 2  # 2.4 steps
    for time, timestep in [(-1.0, 0.005), (math.nan, 0.005), (math.inf, 0.005)]:
        with pytest.raises(ValidationError, match="switch_time"):
            time_steps(time, timestep, "switch_time")
    for timestep in (0.0, -0.005, math.nan):
        with pytest.raises(ValidationError, match="timestep"):
            time_steps(1.0, timestep)


# ----- stepwise temperatures -----


@given(targets, steps)
@example(0.5, 0.1)  # 1 - 3 * 0.1 is 0.7000000000000001 in floating point
@example(0.7, 0.1)
@example(0.5, 0.2)  # the step does not divide the range
def test_step_temperatures_go_down_to_the_target(target, step):
    temperatures = step_temperatures(1.0, target, step)
    assert temperatures[-1] == target  # exactly as given
    path = [1.0, *temperatures]
    drops = [a - b for a, b in itertools.pairwise(path)]
    assert all(drop > 0.0 for drop in drops)  # strictly down
    # every step but the last is the step asked for; the last is at most that
    assert drops[:-1] == pytest.approx([step] * (len(drops) - 1), abs=1e-9)
    assert 0.0 < drops[-1] <= step + 1e-9
    assert len(temperatures) == math.ceil((1.0 - target) / step - 1e-9)


def test_step_temperatures_references():
    assert step_temperatures(1.0, 0.5, 0.1) == [0.9, 0.8, 0.7, 0.6, 0.5]
    assert step_temperatures(1.0, 0.55, 0.15) == [0.85, 0.7, 0.55]
    # a step that does not divide the range: the last step is the remainder
    assert step_temperatures(1.0, 0.5, 0.2) == [0.8, 0.6, 0.5]
    assert step_temperatures(1.0, 0.5, 0.3) == [0.7, 0.5]
    assert step_temperatures(1.0, 0.5, 0.5) == [0.5]
    assert step_temperatures(1.0, 0.5, 7.0) == [0.5]
    assert step_temperatures(2.0, 0.5, 0.75) == [1.25, 0.5]


@pytest.mark.parametrize(
    ("target", "step", "named"),
    [
        (1.0, 0.1, "1.0"),
        (1.2, 0.1, "1.2"),
        (0.0, 0.1, "0.0"),
        (-0.5, 0.1, "-0.5"),
        (0.5, 0.0, "temperature_step"),
        (0.5, -0.1, "-0.1"),
        (0.5, math.nan, "nan"),
        (math.inf, 0.1, "inf"),
        (0.5, 1e-5, "1e-05"),
    ],
)
def test_step_temperatures_validate(target, step, named):
    with pytest.raises(ValidationError, match=named):
        step_temperatures(1.0, target, step)


# ----- schedule -----


@given(st.sampled_from(["isothermal", "quench"]), targets, timesteps, times)
def test_a_jump_is_one_stage_ending_at_the_target(name, target, timestep, hold):
    stages = schedule(name, temperature=target, timestep=timestep, hold_time=hold)
    check_counts(stages)
    (stage,) = stages
    assert (stage.t_start, stage.t_stop, stage.ramp_steps) == (1.0, target, 0)
    assert abs(stage.hold_steps * timestep - hold) <= 0.5 * timestep * (1 + 1e-9)
    dense = min(round(history.DENSE_TIME / timestep), stage.hold_steps)
    assert stage.dense_steps == (dense if name == "quench" else 0)


@given(targets, timesteps, times, rates)
def test_cooling_ramps_down_at_the_rate(target, timestep, hold, rate):
    stages = schedule(
        "cooling", temperature=target, timestep=timestep, hold_time=hold,
        cooling_rate=rate,
    )  # fmt: skip
    check_counts(stages)
    (stage,) = stages
    assert stage.t_start == 1.0 > stage.t_stop == target  # monotone: down
    assert stage.ramp_steps >= 1
    ramp_time = (1.0 - target) / rate
    assert abs(stage.ramp_steps * timestep - ramp_time) <= 0.5 * timestep * (1 + 1e-9)
    assert abs(stage.hold_steps * timestep - hold) <= 0.5 * timestep * (1 + 1e-9)


@given(targets, steps, timesteps, times)
@example(0.5, 0.2, 0.005, 10.0)
def test_stepwise_goes_down_step_by_step(target, step, timestep, step_time):
    stages = schedule(
        "stepwise", temperature=target, timestep=timestep, temperature_step=step,
        step_time=step_time,
    )  # fmt: skip
    check_counts(stages)
    stops = [stage.t_stop for stage in stages]
    assert stops == step_temperatures(1.0, target, step)
    assert stops == sorted(stops, reverse=True) and len(set(stops)) == len(stops)
    assert stops[-1] == target
    assert len({stage.directory for stage in stages}) == len(stages)
    for stage in stages:
        assert stage.ramp_steps == 0 and stage.dense_steps == 0
        assert abs(stage.hold_steps * timestep - step_time) <= 0.5 * timestep * 1.001


def test_schedules_worked_by_hand():
    # hold 100 tau at dt = 0.005: 20000 steps, the volume averaged over 10000
    assert schedule("isothermal", temperature=0.5, timestep=0.005, hold_time=100.0) == [
        Stage("T0.5", 1.0, 0.5, 0, 20_000, 10_000, 0)
    ]
    # isothermal may stay at, or go above, the preparation temperature
    (stage,) = schedule("isothermal", temperature=1.0, timestep=0.005, hold_time=1.0)
    assert (stage.directory, stage.t_start, stage.t_stop) == ("T1", 1.0, 1.0)
    schedule("isothermal", temperature=1.5, timestep=0.005, hold_time=1.0)
    # quench: dense frames for 100 tau = 20000 steps, or the whole of a shorter hold
    assert schedule("quench", temperature=0.3, timestep=0.005, hold_time=500.0) == [
        Stage("T0.3", 1.0, 0.3, 0, 100_000, 50_000, 20_000)
    ]
    assert schedule("quench", temperature=0.3, timestep=0.005, hold_time=50.0) == [
        Stage("T0.3", 1.0, 0.3, 0, 10_000, 5_000, 10_000)
    ]
    # cooling: (1 - 0.4) / 2e-4 = 3000 tau = 600000 steps of 0.005
    assert schedule(
        "cooling", temperature=0.4, timestep=0.005, hold_time=100.0, cooling_rate=2e-4
    ) == [Stage("T0.4", 1.0, 0.4, 600_000, 20_000, 10_000, 0)]
    # stepwise: 25 tau = 5000 steps at each of 0.8, 0.6 and the remainder step 0.5
    assert schedule(
        "stepwise", temperature=0.5, timestep=0.005, temperature_step=0.2,
        step_time=25.0,
    ) == [
        Stage("T0.8", 1.0, 0.8, 0, 5_000, 2_500, 0),
        Stage("T0.6", 0.8, 0.6, 0, 5_000, 2_500, 0),
        Stage("T0.5", 0.6, 0.5, 0, 5_000, 2_500, 0),
    ]  # fmt: skip
    # a hold of an odd number of steps: the smaller half is averaged
    (stage,) = schedule("isothermal", temperature=0.5, timestep=0.005, hold_time=0.015)
    assert (stage.hold_steps, stage.average_steps) == (3, 1)


@pytest.mark.parametrize(
    ("name", "options", "named"),
    [
        ("annealing", {"temperature": 0.5, "hold_time": 1.0}, "annealing"),
        ("isothermal", {"temperature": 0.0, "hold_time": 1.0}, "temperature"),
        ("isothermal", {"temperature": -0.5, "hold_time": 1.0}, "-0.5"),
        ("isothermal", {"temperature": math.nan, "hold_time": 1.0}, "nan"),
        ("isothermal", {"temperature": 0.5}, "needs hold_time"),
        ("isothermal", {"temperature": 0.5, "hold_time": 0.0}, "hold_time"),
        ("isothermal", {"temperature": 0.5, "hold_time": -3.0}, "-3.0"),
        ("isothermal", {"temperature": 0.5, "hold_time": 0.005}, "two timesteps"),
        ("isothermal", {"temperature": 0.5, "hold_time": 1.0, "cooling_rate": 1e-3},
         "cooling_rate is only for history cooling"),
        ("isothermal", {"temperature": 0.5, "hold_time": 1.0, "step_time": 1.0},
         "step_time is only for history stepwise"),
        ("quench", {"temperature": 1.0, "hold_time": 1.0}, "below"),
        ("quench", {"temperature": 1.5, "hold_time": 1.0}, "1.5"),
        ("cooling", {"temperature": 1.2, "hold_time": 1.0, "cooling_rate": 1e-3},
         "1.2"),
        ("cooling", {"temperature": 0.5, "hold_time": 1.0}, "needs cooling_rate"),
        ("cooling", {"temperature": 0.5, "hold_time": 1.0, "cooling_rate": 0.0},
         "cooling_rate"),
        ("cooling", {"temperature": 0.5, "hold_time": 1.0, "cooling_rate": -1e-3},
         "-0.001"),
        ("cooling", {"temperature": 0.5, "hold_time": 1.0, "cooling_rate": 1e6},
         "quench"),
        ("stepwise", {"temperature": 0.5, "step_time": 1.0}, "needs temperature_step"),
        ("stepwise", {"temperature": 0.5, "temperature_step": 0.1}, "needs step_time"),
        ("stepwise", {"temperature": 0.5, "temperature_step": 0.1, "step_time": 1.0,
                      "hold_time": 1.0}, "hold_time is only for"),
        ("stepwise", {"temperature": 1.0, "temperature_step": 0.1, "step_time": 1.0},
         "below"),
        ("stepwise", {"temperature": 0.5, "temperature_step": -0.1, "step_time": 1.0},
         "-0.1"),
        # 0.75 and 0.5 + 2.5e-8, then the target 0.5: two directories T0.5
        ("stepwise", {"temperature": 0.5, "temperature_step": 0.25 - 1.25e-8,
                      "step_time": 1.0}, "six digits"),
    ],
)  # fmt: skip
def test_schedule_validates(name, options, named):
    with pytest.raises(ValidationError, match=named):
        schedule(name, timestep=0.005, **options)


# ----- review follow-up: tiny steps, long runs, no dead field -----


@pytest.mark.parametrize(
    ("target", "step"),
    [(1.0 - 5e-13, 1e-13), (1.0 - 3e-13, 1e-13), (1.0 - 1e-12, 4e-13)],
)
def test_step_temperatures_refuse_steps_that_rounding_would_merge(target, step):
    """Steps below the 12 decimals the temperatures are rounded to gave equal
    temperatures; the result must go down strictly or be refused."""
    with pytest.raises(ValidationError, match="temperature_step"):
        step_temperatures(1.0, target, step)


@given(st.floats(1e-9, 1.0 - 1e-9), st.floats(1e-13, 1.0))
@example(1.0 - 5e-13, 1e-13)
def test_step_temperatures_go_down_strictly_or_are_refused(target, step):
    try:
        temperatures = step_temperatures(1.0, target, step)
    except ValidationError:
        return
    assert temperatures[-1] == target and temperatures[0] < 1.0
    assert all(a > b for a, b in itertools.pairwise(temperatures))


def test_a_stage_longer_than_one_lammps_run_is_refused():
    """`run` takes at most 2^31 - 1 steps in a standard LAMMPS build."""
    assert history.MAX_RUN_STEPS == 2**31 - 1
    limit = history.MAX_RUN_STEPS * 0.005
    for options, named in [
        ({"hold_time": 1.1 * limit}, "hold_time"),
        ({"hold_time": 10.0, "cooling_rate": 0.5 / (1.1 * limit)}, "cooling_rate"),
        ({"hold_time": 0.6 * limit, "cooling_rate": 0.5 / (0.6 * limit)}, "2147483647"),
    ]:
        name = "cooling" if "cooling_rate" in options else "isothermal"
        with pytest.raises(ValidationError, match=named):
            schedule(name, temperature=0.5, timestep=0.005, **options)
    with pytest.raises(ValidationError, match="step_time"):
        schedule("stepwise", temperature=0.5, timestep=0.005, temperature_step=0.1,
                 step_time=1.1 * limit)  # fmt: skip
    with pytest.raises(ValidationError, match="switch_time"):
        time_steps(1.1 * limit, 0.005, "switch_time")
    (stage,) = schedule("isothermal", temperature=0.5, timestep=0.005,
                        hold_time=0.9 * limit)  # fmt: skip
    assert stage.hold_steps < history.MAX_RUN_STEPS


def test_a_stage_has_no_production_switch():
    """Every stage is followed by production: the field that said so is gone."""
    (stage,) = schedule("isothermal", temperature=0.5, timestep=0.005, hold_time=10)
    assert not hasattr(stage, "production")
