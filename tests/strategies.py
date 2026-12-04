"""Reusable Hypothesis strategies."""

import numpy as np
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp

from polyequil.box import Box
from polyequil.configuration import ChainConfiguration
from polyequil.topology import ChainTopology, linear_chains
from tests.conftest import random_walk_frame

finite = st.floats(
    -1e3, 1e3, allow_nan=False, allow_infinity=False, allow_subnormal=False
)
lengths = st.floats(0.5, 50.0, allow_nan=False, allow_infinity=False)


@st.composite
def boxes(draw: st.DrawFn) -> Box:
    lo = draw(hnp.arrays(np.float64, 3, elements=st.floats(-10, 10)))
    size = draw(hnp.arrays(np.float64, 3, elements=lengths))
    return Box(lo=lo, lengths=size)


@st.composite
def topologies(
    draw: st.DrawFn, max_chains: int = 6, max_length: int = 12, min_length: int = 1
) -> ChainTopology:
    sizes = draw(
        st.lists(st.integers(min_length, max_length), min_size=1, max_size=max_chains)
    )
    return linear_chains(sizes)


def points(n: int) -> st.SearchStrategy[np.ndarray]:
    return hnp.arrays(np.float64, (n, 3), elements=finite)


@st.composite
def frames(draw: st.DrawFn, box: Box) -> ChainConfiguration:
    """Random-walk chains (bond 0.97, every chain at least two beads) in ``box``."""
    top = draw(topologies(min_length=2))
    seed = draw(st.integers(0, 2**32 - 1))
    return random_walk_frame(top, box, np.random.default_rng(seed))


@st.composite
def frames_with_separations(
    draw: st.DrawFn, box: Box
) -> tuple[ChainConfiguration, list[int]]:
    """Random-walk chains (bond 0.97) in ``box`` and valid distinct msid separations."""
    frame = draw(frames(box))
    shortest = int(np.min(frame.topology.chain_lengths))
    ns = draw(st.lists(st.integers(1, shortest - 1), min_size=1, unique=True))
    return frame, ns
