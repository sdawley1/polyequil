import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import ValidationError
from polyequil.execution import ExecutionPolicy
from polyequil.observables.pair import pair_correlation
from polyequil.observables.structure import structure_factor
from polyequil.observables.window import window_mean
from polyequil.results import ObservableResult
from polyequil.topology import linear_chains
from polyequil.trajectory import Trajectory, WindowData
from tests import observable_fixtures as fx


def test_window_mean_equals_a_hand_loop(ex_files):
    data = Trajectory(ex_files[0]).window(1000.0, 1100.0).load()
    got = window_mean(data, frame_observable=structure_factor, k_max=1.2)
    frames = [structure_factor(data.frame(i), k_max=1.2) for i in range(data.n_frames)]
    np.testing.assert_allclose(
        got.values, np.mean([f.values for f in frames], axis=0), rtol=1e-14
    )
    assert got.auxiliary["frame_count"] == data.n_frames == 2
    np.testing.assert_array_equal(
        got.auxiliary["shell_counts"], frames[0].auxiliary["shell_counts"]
    )
    assert "window" in got.convention["time_average"]


def test_window_mean_through_the_ensemble(ex_files):
    result = TrajectoryEnsemble(ex_files).evaluate_windows(
        window_mean,
        windows=[(0.0, 45.0), (4000.0, 5000.0)],
        frame_observable=structure_factor,
        k_max=1.0,
        execution=ExecutionPolicy("outer", total_cpus=2),
    )
    assert result.mean.shape[0] == 2
    assert result.has_uncertainty


def test_incompatible_frames_raise(synthetic):
    data = Trajectory(synthetic).window(0.0, 1.0).load()
    with pytest.raises(ValidationError, match="frame 1"):
        window_mean(data, frame_observable=fx.shape_changes)
    with pytest.raises(ValidationError, match="callable"):
        window_mean(data, frame_observable="structure_factor")


def test_documented_errors_are_raised(synthetic):
    """The remaining conditions of the window_mean Raises section (D-003)."""
    data = Trajectory(synthetic).window(0.0, 1.0).load()
    with pytest.raises(ValidationError, match="WindowData"):
        window_mean(data.frame(0), frame_observable=structure_factor, k_max=1.0)
    with pytest.raises(ValidationError, match="ObservableResult"):
        window_mean(data, frame_observable=lambda config, *, threads: 1.0)


def test_regression_D010_frame_dependent_auxiliary_data_are_not_one_frames(ex_files):
    """D-010: the window result carried frame 0's pair counts as the window's."""
    data = Trajectory(ex_files[0]).window(1000.0, 1100.0).load()
    frames = [pair_correlation(data.frame(i), r_max=3.0, n_bins=30) for i in (0, 1)]
    counts = [f.auxiliary["pair_counts"] for f in frames]
    assert not np.array_equal(*counts)
    got = window_mean(data, frame_observable=pair_correlation, r_max=3.0, n_bins=30)
    assert "pair_counts" not in got.auxiliary
    assert got.auxiliary["frame_dependent"] == ("pair_counts",)
    # nearby edge: shell counts fixed by the box are kept, nothing is listed
    sk = window_mean(data, frame_observable=structure_factor, k_max=1.2)
    assert "shell_counts" in sk.auxiliary
    assert sk.auxiliary["frame_dependent"] == ()


def _tagged(config, *, threads=1, tags):
    """A frame observable whose auxiliary ``tag`` is ``tags[step]``."""
    return ObservableResult(
        values=0.0,
        convention={"quantity": "zero"},
        auxiliary={"fixed": np.arange(3), "tag": np.asarray(tags[config.step])},
    )


def _window(n_frames):
    rod = np.array([[0.0, 0, 0], [1, 0, 0]])
    return WindowData(
        topology=linear_chains([2]),
        steps=np.arange(n_frames),
        times=np.arange(n_frames, dtype=np.float64),
        box_lo=np.zeros((n_frames, 3)),
        box_hi=np.full((n_frames, 3), 10.0),
        positions=np.stack([rod] * n_frames),
        images=np.zeros((n_frames, 2, 3), dtype=np.int32),
        velocities=None,
        images_source="dump",
    )


@given(st.lists(st.integers(0, 3), min_size=1, max_size=6))
@example(tags=[5, 7, 7])  # D-010: frame 0 differs from the others
def test_window_keeps_auxiliary_data_only_where_every_frame_agrees(tags):
    got = window_mean(_window(len(tags)), frame_observable=_tagged, tags=tags)
    np.testing.assert_array_equal(got.auxiliary["fixed"], np.arange(3))
    assert got.auxiliary["frame_count"] == len(tags)
    if len(set(tags)) == 1:
        assert got.auxiliary["tag"] == tags[0]
        assert got.auxiliary["frame_dependent"] == ()
    else:
        assert "tag" not in got.auxiliary
        assert got.auxiliary["frame_dependent"] == ("tag",)
