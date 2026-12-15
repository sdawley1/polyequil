"""Observables: pure functions of one frame or window returning ObservableResult."""

from polyequil.observables.autocorrelation import autocorrelation_time
from polyequil.observables.blocking import (
    block_average,
    block_standard_error,
    replica_consistency,
)
from polyequil.observables.chain import (
    bond_angle_distribution,
    chain_form_factor,
    end_to_end_distribution,
    end_to_end_gyration_ratio,
    end_to_end_squared,
    gaussian_end_to_end_distribution,
    gyration_tensor_shape,
    msid,
    radius_of_gyration,
)
from polyequil.observables.dynamics import end_to_end_autocorrelation, msd
from polyequil.observables.extrapolation import (
    small_k_limit,
    small_k_scan,
    small_k_sensitivity,
)
from polyequil.observables.form_factor import (
    chain_form_factor_vector,
    debye_function,
    gaussian_chain_form_factor,
    guinier_fit,
)
from polyequil.observables.number_density import density
from polyequil.observables.pair import pair_correlation
from polyequil.observables.relaxation import (
    chain_relaxation_time,
    crossing_time,
    end_to_end_relaxation_time,
    relaxation_time_scaling,
    rouse_end_to_end_autocorrelation,
)
from polyequil.observables.structure import (
    order_tensor,
    orientational_structure_factor,
    structure_factor,
)
from polyequil.observables.window import window_mean

__all__ = [
    "autocorrelation_time",
    "block_average",
    "block_standard_error",
    "bond_angle_distribution",
    "chain_form_factor",
    "chain_form_factor_vector",
    "chain_relaxation_time",
    "crossing_time",
    "debye_function",
    "density",
    "end_to_end_autocorrelation",
    "end_to_end_distribution",
    "end_to_end_gyration_ratio",
    "end_to_end_relaxation_time",
    "end_to_end_squared",
    "gaussian_chain_form_factor",
    "gaussian_end_to_end_distribution",
    "guinier_fit",
    "gyration_tensor_shape",
    "msd",
    "msid",
    "order_tensor",
    "orientational_structure_factor",
    "pair_correlation",
    "radius_of_gyration",
    "relaxation_time_scaling",
    "replica_consistency",
    "rouse_end_to_end_autocorrelation",
    "small_k_limit",
    "small_k_scan",
    "small_k_sensitivity",
    "structure_factor",
    "window_mean",
]
