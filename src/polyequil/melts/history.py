"""
Thermal histories of the attractive models as lists of constant-pressure stages.

Every history starts from the melt at T = 1 (T_PREPARED: the temperature of
the Kremer-Grest preparation and of the switch-on) and is a list of stages.
One stage is what stage.in runs: the thermostat goes from t_start to t_stop
linearly in time over ramp_steps steps (0: a jump), then stays at t_stop for
hold_steps steps; the volume is averaged over the last average_steps of the
hold. NVT production at the set's mean volume follows every stage.

- isothermal: one stage, a jump of the thermostat from 1 to T and a hold of
  hold_time. It is the same run as a quench; only the frames dumped differ.
- quench: the same stage, with frames dumped densely for the first DENSE_TIME
  after the jump (the stage's trajectory is the product of a quench).
- cooling: one stage, a ramp from 1 to T at cooling_rate, then the hold.
- stepwise: one stage per temperature 1 - DT, 1 - 2 DT, ..., T, each a jump
  from the temperature before and a hold of step_time, each followed by
  production. If DT does not divide 1 - T the last step is the shorter one
  that ends at T (step_temperatures).

Times are in tau and become steps by rounding to the nearest step
(time_steps), so a stage lasts its requested time to within half a timestep;
the rate of a cooling ramp is therefore (1 - T) / (ramp_steps timestep), the
requested one to within that rounding. Temperatures are in epsilon / k_B.
A jump is a jump of the thermostat's target: the kinetic temperature follows
within a few damping times. One stage is one LAMMPS run, which takes at most
MAX_RUN_STEPS steps (2^31 - 1 in a standard build: `run` refuses more); a
longer stage, switch-on or production is refused here.

Choices that are ours: the volume is averaged over the second half of the hold
(AVERAGE_FRACTION); the dense frames of a quench cover 100 tau, the time
the Kremer-Grest production covers densely.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import math
from dataclasses import dataclass

# ----- local -----
from polyequil.errors import ValidationError

# ============================================================
# CONSTANTS
# ============================================================

HISTORIES = ("isothermal", "quench", "cooling", "stepwise")
T_PREPARED = 1.0  # temperature of the KG preparation and of the switch-on
AVERAGE_FRACTION = 0.5  # the volume is averaged over this last part of a hold
DENSE_TIME = 100.0  # tau after a quench with frames on the dense grid
MAX_STAGES = 1000  # more temperature steps than this is a mistyped step
TOLERANCE = 1e-9  # a temperature this close to the target is the target
MAX_RUN_STEPS = 2**31 - 1  # the most steps one LAMMPS `run` takes (smallbig build)
# Options of schedule() that one history each needs; the others refuse them.
HISTORY_OPTIONS = {
    "isothermal": ("hold_time",),
    "quench": ("hold_time",),
    "cooling": ("hold_time", "cooling_rate"),
    "stepwise": ("temperature_step", "step_time"),
}

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True)
class Stage:
    """One constant-pressure stage of a thermal history (stage.in's numbers).

    Parameters
    ----------
    directory : str
        Name of the stage's directory inside a replica: "T" and t_stop.
    t_start, t_stop : float
        Thermostat temperature at the start of the ramp and from its end on,
        epsilon / k_B.
    ramp_steps : int
        Steps of the linear ramp; 0 is a jump to t_stop.
    hold_steps : int
        Steps at t_stop after the ramp, at least 1.
    average_steps : int
        Last steps of the hold over which the volume is averaged, at least 1.
    dense_steps : int
        Frames are dumped on the dense grid until this step (stage.in's
        fastuntil); 0: the sparse grid only.

    Examples
    --------
    >>> stage = schedule("isothermal", temperature=0.5, timestep=0.005, hold_time=10)[0]
    >>> stage.directory, stage.t_start, stage.t_stop, stage.ramp_steps
    ('T0.5', 1.0, 0.5, 0)
    >>> stage.hold_steps, stage.average_steps, stage.dense_steps
    (2000, 1000, 0)
    """

    directory: str
    t_start: float
    t_stop: float
    ramp_steps: int
    hold_steps: int
    average_steps: int
    dense_steps: int


# ============================================================
# PUBLIC API
# ============================================================


def temperature_label(temperature: float) -> str:
    """Return the name of a temperature in directory names, e.g. 'T0.5'."""
    return f"T{temperature:g}"


def time_steps(time: float, timestep: float, name: str = "time") -> int:
    """Return the number of steps nearest to a time.

    Parameters
    ----------
    time : float
        Duration, tau; at least 0.
    timestep : float
        Integration timestep, tau; positive.
    name : str
        What the time is, for the error message.

    Returns
    -------
    int
        round(time / timestep): the steps last the time to within half a
        timestep.

    Raises
    ------
    ValidationError
        If time is negative or not finite, timestep is not positive and
        finite, or the steps are more than MAX_RUN_STEPS, the most one LAMMPS
        run takes.

    Examples
    --------
    >>> time_steps(500.0, 0.005)
    100000
    >>> time_steps(0.012, 0.005)
    2
    """
    if not (math.isfinite(timestep) and timestep > 0.0):
        raise ValidationError(f"timestep must be positive and finite, got {timestep}")
    if not (math.isfinite(time) and time >= 0.0):
        raise ValidationError(f"{name} must be at least 0 and finite, got {time}")
    if time / timestep > MAX_RUN_STEPS:
        raise ValidationError(
            f"{name} = {time} is more than {MAX_RUN_STEPS} steps of {timestep}, "
            "the most one LAMMPS run takes"
        )
    return round(time / timestep)


def step_temperatures(t_start: float, t_stop: float, step: float) -> list[float]:
    """Return the temperatures of stepwise cooling from t_start down to t_stop.

    The temperatures are t_start - step, t_start - 2 step, ..., each rounded
    to 12 decimals (so 1 - 3 * 0.1 is 0.7), down to t_stop, which is always
    the last one, exactly as given. If step does not divide t_start - t_stop,
    the last step is the shorter remainder: from 1 to 0.5 in steps of 0.2 is
    0.8, 0.6, 0.5. A remainder below 1e-9 counts as none.

    Parameters
    ----------
    t_start : float
        Temperature the cooling starts from (it is not in the list).
    t_stop : float
        Last temperature; 0 < t_stop < t_start.
    step : float
        Temperature step, positive.

    Returns
    -------
    list[float]
        Strictly decreasing temperatures ending with t_stop.

    Raises
    ------
    ValidationError
        If a value is not finite, t_stop is not in (0, t_start), step is not
        positive, there would be more than 1000 temperatures, or the step is
        so small that the rounded temperatures do not decrease strictly.

    Examples
    --------
    >>> step_temperatures(1.0, 0.5, 0.1)
    [0.9, 0.8, 0.7, 0.6, 0.5]
    >>> step_temperatures(1.0, 0.5, 0.2)
    [0.8, 0.6, 0.5]
    >>> step_temperatures(1.0, 0.5, 2.0)
    [0.5]
    """
    if not all(map(math.isfinite, (t_start, t_stop, step))):
        raise ValidationError(
            f"need finite temperatures, got {t_start}, {t_stop} and step {step}"
        )
    if not 0.0 < t_stop < t_start:
        raise ValidationError(
            f"stepwise cooling needs 0 < temperature < {t_start}, got {t_stop}"
        )
    if not step > 0.0:
        raise ValidationError(f"temperature_step must be positive, got {step}")
    span = t_start - t_stop
    if span / step > MAX_STAGES:
        raise ValidationError(
            f"temperature_step {step} gives more than {MAX_STAGES} temperatures "
            f"between {t_start} and {t_stop}"
        )
    whole = math.floor(span / step + TOLERANCE)
    temperatures = [round(t_start - k * step, 12) for k in range(1, whole + 1)]
    if temperatures and temperatures[-1] - t_stop <= TOLERANCE:
        temperatures.pop()  # the last whole step lands on the target
    result = [*temperatures, t_stop]
    if any(a <= b for a, b in zip([t_start, *result], result, strict=False)):
        raise ValidationError(
            f"temperature_step {step} is too small: the temperatures between "
            f"{t_start} and {t_stop}, rounded to 12 decimals, do not decrease"
        )
    return result


def schedule(
    history: str,
    *,
    temperature: float,
    timestep: float,
    hold_time: float | None = None,
    cooling_rate: float | None = None,
    temperature_step: float | None = None,
    step_time: float | None = None,
) -> list[Stage]:
    """Return the stages of a thermal history from T = 1 to the target.

    Parameters
    ----------
    history : str
        One of HISTORIES; the module docstring describes each.
    temperature : float
        Target (final) temperature, epsilon / k_B; positive, and below 1
        for every history but isothermal.
    timestep : float
        Timestep of the constant-pressure stages, tau.
    hold_time : float, optional
        isothermal, quench, cooling: time at the target before production,
        tau; at least two timesteps.
    cooling_rate : float, optional
        cooling: -dT/dt, epsilon / (k_B tau); positive.
    temperature_step : float, optional
        stepwise: temperature step, epsilon / k_B; positive.
    step_time : float, optional
        stepwise: time at each temperature, tau; at least two timesteps.

    Returns
    -------
    list[Stage]
        The stages in the order they run; the last one ends at temperature.

    Raises
    ------
    ValidationError
        If history is unknown; an option the history needs is missing, or one
        it does not use is given; a value is out of range or not finite; a
        cooling ramp is shorter than one step; a stage has more than
        MAX_RUN_STEPS steps; or two temperatures of a
        stepwise history would share a directory name (they agree to six
        digits). The message names the value.

    Examples
    --------
    Cooling from 1 to 0.5 at 1e-3 per tau takes 500 tau, 100000 steps of
    0.005:

    >>> (stage,) = schedule(
    ...     "cooling", temperature=0.5, timestep=0.005, hold_time=50.0,
    ...     cooling_rate=1e-3,
    ... )
    >>> stage.ramp_steps, stage.hold_steps, stage.average_steps
    (100000, 10000, 5000)
    >>> stages = schedule(
    ...     "stepwise", temperature=0.5, timestep=0.005, temperature_step=0.2,
    ...     step_time=10.0,
    ... )
    >>> [(s.directory, s.t_start, s.t_stop, s.hold_steps) for s in stages]
    [('T0.8', 1.0, 0.8, 2000), ('T0.6', 0.8, 0.6, 2000), ('T0.5', 0.6, 0.5, 2000)]
    """
    given = {"hold_time": hold_time, "cooling_rate": cooling_rate}
    given |= {"temperature_step": temperature_step, "step_time": step_time}
    _check_options(history, temperature, given)
    if history == "stepwise":
        assert temperature_step is not None and step_time is not None
        stops = step_temperatures(T_PREPARED, temperature, temperature_step)
        hold_steps = _hold_steps(step_time, timestep, "step_time")
        stages = [
            _stage(start, stop, 0, hold_steps)
            for start, stop in zip([T_PREPARED, *stops], stops, strict=False)
        ]
        _check_directories(stages)
        return stages
    assert hold_time is not None
    hold_steps = _hold_steps(hold_time, timestep, "hold_time")
    ramp_steps = dense_steps = 0
    if history == "cooling":
        assert cooling_rate is not None
        ramp_steps = _ramp_steps(temperature, cooling_rate, timestep)
    if history == "quench":
        dense_steps = min(time_steps(DENSE_TIME, timestep), hold_steps)
    return [_stage(T_PREPARED, temperature, ramp_steps, hold_steps, dense_steps)]


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _check_options(
    history: str, temperature: float, given: dict[str, float | None]
) -> None:
    """Raise ValidationError unless the options fit the history."""
    if history not in HISTORIES:
        raise ValidationError(f"history must be one of {HISTORIES}, got {history!r}")
    if not (math.isfinite(temperature) and temperature > 0.0):
        raise ValidationError(
            f"temperature must be positive and finite, got {temperature}"
        )
    if history != "isothermal" and not temperature < T_PREPARED:
        raise ValidationError(
            f"history {history} cools from T = {T_PREPARED:g}: temperature must "
            f"be below it, got {temperature}"
        )
    for name, value in given.items():
        if name in HISTORY_OPTIONS[history]:
            if value is None:
                raise ValidationError(f"history {history} needs {name}")
            if not (math.isfinite(value) and value > 0.0):
                raise ValidationError(
                    f"{name} must be positive and finite, got {value}"
                )
        elif value is not None:
            users = [h for h, names in HISTORY_OPTIONS.items() if name in names]
            raise ValidationError(
                f"{name} is only for history {' or '.join(users)}, not {history}"
            )


def _hold_steps(time: float, timestep: float, name: str) -> int:
    """Return the steps of a hold; it needs two, so that half of it is one."""
    steps = time_steps(time, timestep, name)
    if steps < 2:
        raise ValidationError(
            f"{name} must be at least two timesteps of {timestep}, got {time}"
        )
    return steps


def _ramp_steps(temperature: float, cooling_rate: float, timestep: float) -> int:
    """Return the steps of a linear ramp from T_PREPARED to temperature."""
    time = (T_PREPARED - temperature) / cooling_rate
    if not math.isfinite(time):
        raise ValidationError(f"cooling_rate {cooling_rate} gives no finite ramp")
    steps = time_steps(time, timestep, f"the ramp at cooling_rate {cooling_rate}")
    if steps < 1:
        raise ValidationError(
            f"cooling_rate {cooling_rate} reaches {temperature} in {time:g} tau, "
            f"less than one timestep of {timestep}: that is history quench"
        )
    return steps


def _stage(
    t_start: float, t_stop: float, ramp_steps: int, hold_steps: int, dense: int = 0
) -> Stage:
    """Return a stage followed by production, averaging the end of its hold."""
    average_steps = max(1, math.floor(AVERAGE_FRACTION * hold_steps))
    if ramp_steps + hold_steps > MAX_RUN_STEPS:
        raise ValidationError(
            f"the ramp ({ramp_steps} steps) and the hold ({hold_steps} steps) are "
            f"together more than {MAX_RUN_STEPS} steps, the most one LAMMPS run "
            "takes: use a shorter hold_time or a larger cooling_rate"
        )
    return Stage(
        directory=temperature_label(t_stop),
        t_start=t_start,
        t_stop=t_stop,
        ramp_steps=ramp_steps,
        hold_steps=hold_steps,
        average_steps=average_steps,
        dense_steps=dense,
    )


def _check_directories(stages: list[Stage]) -> None:
    """Raise ValidationError if two stages share a directory name."""
    names = [stage.directory for stage in stages]
    if len(set(names)) != len(names):
        repeated = sorted({name for name in names if names.count(name) > 1})
        raise ValidationError(
            f"temperatures of the steps agree to six digits ({', '.join(repeated)}): "
            "use a temperature_step that gives distinct temperatures"
        )
