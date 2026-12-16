import pytest

import polyequil.observables as observables
from polyequil.observables import (
    autocorrelation,
    blocking,
    chain,
    dynamics,
    extrapolation,
    form_factor,
    number_density,
    pair,
    relaxation,
    structure,
    window,
)

EXPORTED = {
    "autocorrelation_time": autocorrelation,
    "block_average": blocking,
    "block_standard_error": blocking,
    "replica_consistency": blocking,
    "bond_angle_distribution": chain,
    "chain_form_factor": chain,
    "density": number_density,
    "end_to_end_autocorrelation": dynamics,
    "end_to_end_distribution": chain,
    "end_to_end_gyration_ratio": chain,
    "end_to_end_squared": chain,
    "gaussian_end_to_end_distribution": chain,
    "gyration_tensor_shape": chain,
    "msd": dynamics,
    "msid": chain,
    "pair_correlation": pair,
    "chain_relaxation_time": relaxation,
    "crossing_time": relaxation,
    "end_to_end_relaxation_time": relaxation,
    "relaxation_time_scaling": relaxation,
    "rouse_end_to_end_autocorrelation": relaxation,
    "radius_of_gyration": chain,
    "small_k_limit": extrapolation,
    "small_k_scan": extrapolation,
    "small_k_sensitivity": extrapolation,
    "order_tensor": structure,
    "orientational_structure_factor": structure,
    "structure_factor": structure,
    "window_mean": window,
    "chain_form_factor_vector": form_factor,
    "debye_function": form_factor,
    "gaussian_chain_form_factor": form_factor,
    "guinier_fit": form_factor,
}


def test_all_lists_exactly_the_public_observables():
    assert sorted(observables.__all__) == sorted(EXPORTED)


@pytest.mark.parametrize(("name", "module"), EXPORTED.items())
def test_package_name_is_the_submodule_function(name, module):
    assert getattr(observables, name) is getattr(module, name)
