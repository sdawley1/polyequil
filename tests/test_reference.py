"""Tests for polyequil.reference: the registry, the search, and the refusals."""

import hashlib
import shutil
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil import reference
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import FormatError, ValidationError
from polyequil.io.hdf5 import read_header
from polyequil.reference import (
    REFERENCE_SETS,
    ReferenceFile,
    ReferenceSet,
    reference_cache,
    reference_ensemble,
    reference_paths,
)
from polyequil.trajectory import Trajectory
from tests.conftest import EX_FILES, REPO, write_trajectory

FAKE = "fake_set"
N20 = REFERENCE_SETS["kg_N20_k0"]


# ============================================================
# HELPERS
# ============================================================


def sha256(path: Path) -> str:
    """Independent reference: hash the whole file at once."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fake_files(folder: Path, n: int = 2) -> tuple[Path, ...]:
    """Write ``n`` small replica files (distinct seeds) into ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    return tuple(
        write_trajectory(folder / f"fake_rep{r:03d}.h5", seed=r, root_seed=100 + r)
        for r in range(n)
    )


def fake_set(files: tuple[Path, ...], *, url: str | None = None) -> ReferenceSet:
    """A registry entry describing ``files`` (shape fields from N20, unused)."""
    entries = tuple(ReferenceFile(p.name, sha256(p), p.stat().st_size) for p in files)
    return ReferenceSet(
        name=FAKE,
        description="synthetic test set",
        files=entries,
        n_chains=3,
        n_beads_per_chain=5,
        k_theta=0.0,
        density=0.85,
        temperature=1.0,
        dt=0.01,
        box_length=6.0,
        n_frames=4,
        frame_selection="every 10 steps",
        equilibrated_after=0.0,
        notes="none",
        checkout=None,
        url=url,
    )


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    """No environment variable and an empty cache, so only the test's places count."""
    monkeypatch.delenv(reference.REFERENCE_ENV, raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    return tmp_path


@pytest.fixture
def registered(monkeypatch, isolated):
    """Register a fake set whose files sit in ``isolated / "data"``."""
    files = fake_files(isolated / "data")
    entry = fake_set(files)
    monkeypatch.setattr(reference, "REFERENCE_SETS", {**REFERENCE_SETS, FAKE: entry})
    return files


def forbid_network(monkeypatch):
    """Make any URL access fail the test."""

    def refuse(*args, **kwargs):
        raise AssertionError(f"network access attempted: {args}")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


# ============================================================
# THE COMMITTED SET
# ============================================================


def test_registry_checksums_equal_the_committed_files():
    """Also guards the read-only rule: any edit to trajectories/ex changes a hash."""
    assert [f.name for f in N20.files] == [p.name for p in EX_FILES]
    for entry, path in zip(N20.files, EX_FILES, strict=True):
        assert entry.sha256 == sha256(path)
        assert entry.size == path.stat().st_size


def test_default_paths_are_the_checkout_files(isolated, ex_files):
    assert reference_paths() == ex_files


def test_metadata_agrees_with_every_file_header(ex_files):
    """The registry cannot drift from the data it describes."""
    for path in ex_files:
        header = read_header(path)
        attrs = header.attrs
        assert header.n_frames == N20.n_frames == 70
        assert attrs["n_chains"] == N20.n_chains
        assert attrs["n_beads_per_chain"] == N20.n_beads_per_chain
        assert attrs["frame_selection"] == N20.frame_selection
        for key in ("k_theta", "density", "temperature", "dt"):
            assert attrs[key] == getattr(N20, key), key
        for index in (0, header.n_frames - 1):  # NVT: one box throughout
            box = Trajectory(path).frame(index).box.lengths
            np.testing.assert_allclose(box, N20.box_length, rtol=1e-12)


def test_reference_ensemble_has_the_readme_replicas(isolated):
    ensemble = reference_ensemble()
    assert isinstance(ensemble, TrajectoryEnsemble)
    assert len(ensemble) == 3
    seeds = [t.attrs["root_seed"] for t in ensemble.trajectories]
    assert seeds == [20261022, 20261023, 20261024]  # trajectories/ex/README.md
    assert ensemble.topology.n_beads == 2000


def test_n50_sets_are_registered_but_not_distributed(isolated, monkeypatch):
    forbid_network(monkeypatch)
    for name in ("kg_N50_k0", "kg_N50_k1.5"):
        entry = REFERENCE_SETS[name]
        assert entry.url is None
        assert entry.checkout is None
        assert len(entry.files) == 4
        with pytest.raises(ValidationError, match="not distributed yet"):
            reference_paths(name, download=True)
        with pytest.raises(ValidationError, match=rf"{reference.REFERENCE_ENV}"):
            reference_paths(name)


def test_n20_url_is_pinned_to_a_commit():
    """A moving branch URL could serve other bytes; a commit cannot."""
    assert N20.url is not None
    assert N20.url.startswith("https://raw.githubusercontent.com/sdawley1/polyequil/")
    commit = N20.url.split("/")[5]
    assert len(commit) == 40
    assert int(commit, 16) >= 0


# ============================================================
# SEARCH ORDER
# ============================================================


def test_root_argument_is_used_alone(registered, isolated, monkeypatch):
    """An explicit root never falls back to another place."""
    monkeypatch.setenv(reference.REFERENCE_ENV, str(isolated / "data"))
    assert reference_paths(FAKE, root=isolated / "data") == registered
    with pytest.raises(ValidationError, match="empty"):
        reference_paths(FAKE, root=isolated / "empty")


def test_environment_variable_folder_and_subfolder(registered, isolated, monkeypatch):
    monkeypatch.setenv(reference.REFERENCE_ENV, str(isolated / "data"))
    assert reference_paths(FAKE) == registered
    nested = isolated / "env" / FAKE
    shutil.copytree(isolated / "data", nested)
    monkeypatch.setenv(reference.REFERENCE_ENV, str(isolated / "env"))
    assert reference_paths(FAKE) == tuple(nested / p.name for p in registered)


def test_cache_folder_is_searched_last(registered, isolated):
    cached = reference_cache(FAKE)
    shutil.copytree(isolated / "data", cached)
    assert reference_paths(FAKE) == tuple(cached / p.name for p in registered)


def test_cache_path_follows_xdg_then_home(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert reference_cache("kg_N20_k0") == tmp_path / "xdg" / "polyequil" / "kg_N20_k0"
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    expected = tmp_path / "home" / ".cache" / "polyequil" / "kg_N50_k1.5"
    assert reference_cache("kg_N50_k1.5") == expected


def test_checkout_is_found_before_the_cache(isolated, ex_files):
    """With a full (wrong) copy in the cache, the checkout still wins."""
    cached = reference_cache("kg_N20_k0")
    cached.mkdir(parents=True)
    for path in ex_files:
        (cached / path.name).write_bytes(b"not the file")
    assert reference_paths() == ex_files
    assert ex_files[0].parent == REPO / "trajectories" / "ex"


# ============================================================
# REFUSALS
# ============================================================


def test_unknown_name_lists_the_known_ones(isolated):
    with pytest.raises(ValidationError, match=r"'kg_N2'.*kg_N20_k0.*kg_N50_k1\.5"):
        reference_paths("kg_N2")


def test_missing_file_says_where_it_looked(registered, isolated, monkeypatch):
    forbid_network(monkeypatch)
    registered[1].unlink()
    monkeypatch.setenv(reference.REFERENCE_ENV, str(isolated / "nowhere"))
    with pytest.raises(ValidationError) as info:
        reference_paths(FAKE)
    message = str(info.value)
    assert str(isolated / "nowhere") in message
    assert str(reference_cache(FAKE)) in message
    assert "not distributed yet" in message  # the fake set has no URL


def test_without_download_no_url_is_opened(isolated, monkeypatch):
    """Not found + a URL: the error names download=True and opens nothing."""
    forbid_network(monkeypatch)
    entry = REFERENCE_SETS["kg_N20_k0"]
    monkeypatch.setattr(
        reference, "REFERENCE_SETS", {"kg_N20_k0": _without_checkout(entry)}
    )
    with pytest.raises(ValidationError, match=r"download=True"):
        reference_paths()


def _without_checkout(entry: ReferenceSet) -> ReferenceSet:
    """The same set as an installed wheel sees it: no checkout folder."""
    fields = {name: getattr(entry, name) for name in entry.__slots__}
    return ReferenceSet(**{**fields, "checkout": "no/such/folder"})


def test_wrong_checksum_names_the_file(registered, isolated):
    path = registered[1]
    data = bytearray(path.read_bytes())
    data[-1] ^= 0xFF
    path.write_bytes(bytes(data))
    with pytest.raises(FormatError, match=rf"{path.name}.*sha256"):
        reference_paths(FAKE, root=isolated / "data")


def test_wrong_size_names_the_file(registered, isolated):
    path = registered[0]
    with path.open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(FormatError, match=rf"{path.name}.*bytes"):
        reference_paths(FAKE, root=isolated / "data")


def test_corrupt_copy_is_not_skipped_for_a_later_place(registered, isolated):
    """A bad file where the set was found raises; it never falls through."""
    shutil.copytree(isolated / "data", reference_cache(FAKE))
    registered[0].write_bytes(b"corrupt")
    with pytest.raises(FormatError):
        reference_paths(FAKE, root=isolated / "data")


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"name": ""}, "name"),
        ({"files": ()}, "at least one file"),
        ({"url": "https://example.org/no-slash"}, "end with '/'"),
        ({"equilibrated_after": -1.0}, "equilibrated_after"),
        ({"n_frames": 0}, "n_frames"),
    ],
)
def test_reference_set_refuses_bad_fields(change, match):
    fields = {name: getattr(N20, name) for name in N20.__slots__}
    with pytest.raises(ValidationError, match=match):
        ReferenceSet(**{**fields, **change})


def test_reference_set_refuses_duplicate_files():
    fields = {name: getattr(N20, name) for name in N20.__slots__}
    with pytest.raises(ValidationError, match="twice"):
        ReferenceSet(**{**fields, "files": (N20.files[0], N20.files[0])})


@pytest.mark.parametrize(
    ("name", "digest", "size", "match"),
    [
        ("a.h5", "0" * 63, 1, "sha256"),
        ("a.h5", "G" * 64, 1, "sha256"),
        ("a.h5", "0" * 64, 0, "size"),
        ("sub/a.h5", "0" * 64, 1, "plain file name"),
        ("", "0" * 64, 1, "plain file name"),
    ],
)
def test_reference_file_refuses_bad_fields(name, digest, size, match):
    with pytest.raises(ValidationError, match=match):
        ReferenceFile(name, digest, size)


# ============================================================
# DOWNLOAD (file:// URLs only; no test touches the network)
# ============================================================


@pytest.fixture
def served(monkeypatch, isolated):
    """A fake set with a file:// URL serving from ``isolated / "served"``."""
    files = fake_files(isolated / "served")
    entry = fake_set(files, url=(isolated / "served").as_uri() + "/")
    monkeypatch.setattr(reference, "REFERENCE_SETS", {FAKE: entry})
    return files


def test_download_fills_the_cache_and_verifies(served, monkeypatch):
    paths = reference_paths(FAKE, download=True)
    assert paths == tuple(reference_cache(FAKE) / p.name for p in served)
    assert [sha256(p) for p in paths] == [sha256(p) for p in served]
    forbid_network(monkeypatch)  # the second call reads the cache
    assert reference_paths(FAKE, download=True) == paths


def test_download_refuses_a_corrupt_file_and_keeps_nothing(served):
    served[1].write_bytes(b"tampered")
    with pytest.raises(FormatError, match=served[1].name):
        reference_paths(FAKE, download=True)
    cache = reference_cache(FAKE)
    assert sorted(p.name for p in cache.iterdir()) == [served[0].name]


def test_download_reports_an_unreachable_url(served):
    served[0].unlink()
    with pytest.raises(ValidationError, match=rf"could not fetch.*{served[0].name}"):
        reference_paths(FAKE, download=True)


# ============================================================
# PROPERTIES
# ============================================================


@given(
    which=st.integers(0, 1),
    offset=st.floats(0.0, 1.0, exclude_max=True),
    mask=st.integers(1, 255),
)
@example(which=0, offset=0.0, mask=1)  # the HDF5 signature byte
def test_any_flipped_byte_is_reported(which, offset, mask):
    """One changed byte anywhere in any file raises FormatError naming it."""
    with tempfile.TemporaryDirectory() as folder:
        files = fake_files(Path(folder) / "data")
        entry = fake_set(files)
        path = files[which]
        data = bytearray(path.read_bytes())
        data[int(offset * len(data))] ^= mask
        path.write_bytes(bytes(data))
        with pytest.raises(FormatError, match=path.name):
            reference._verified(entry, Path(folder) / "data")


@given(n=st.integers(1, 4), which=st.sampled_from(["root", "env", "sub", "cache"]))
def test_the_one_place_holding_the_set_is_found(n, which):
    """Whichever single place holds an intact copy, that copy is returned."""
    with tempfile.TemporaryDirectory() as base, pytest.MonkeyPatch.context() as mp:
        base_path = Path(base)
        mp.delenv(reference.REFERENCE_ENV, raising=False)
        mp.setenv("XDG_CACHE_HOME", str(base_path / "cache"))
        folder = {
            "root": base_path / "root",
            "env": base_path / "env",
            "sub": base_path / "env" / FAKE,
            "cache": base_path / "cache" / "polyequil" / FAKE,
        }[which]
        files = fake_files(folder, n)
        mp.setattr(reference, "REFERENCE_SETS", {FAKE: fake_set(files)})
        if which in ("env", "sub"):
            mp.setenv(reference.REFERENCE_ENV, str(base_path / "env"))
        root = folder if which == "root" else None
        assert reference_paths(FAKE, root=root) == files
