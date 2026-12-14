"""Tests for polyequil.reference: the registry, the search, and the refusals."""

import hashlib
import http.client
import io
import logging
import shutil
import tempfile
import threading
import time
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
from tests.conftest import REPO, checkout_only, write_trajectory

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
        equilibrated_after_provisional=False,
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


def replaced(entry: ReferenceSet, **change) -> ReferenceSet:
    """A copy of ``entry`` with some fields changed (validated again)."""
    fields = {name: getattr(entry, name) for name in entry.__slots__}
    return ReferenceSet(**{**fields, **change})


def forbid_network(monkeypatch):
    """Make any URL access fail the test."""

    def refuse(*args, **kwargs):
        raise AssertionError(f"network access attempted: {args}")

    monkeypatch.setattr(urllib.request, "urlopen", refuse)


# ============================================================
# THE COMMITTED SET
# ============================================================


def test_registry_checksums_equal_the_committed_files(ex_files):
    """Also guards the read-only rule: any edit to trajectories/ex changes a hash."""
    assert [f.name for f in N20.files] == [p.name for p in ex_files]
    for entry, path in zip(N20.files, ex_files, strict=True):
        assert entry.sha256 == sha256(path)
        assert entry.size == path.stat().st_size


@checkout_only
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


@checkout_only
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


@checkout_only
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
        reference,
        "REFERENCE_SETS",
        {"kg_N20_k0": replaced(entry, checkout="no/such/folder")},
    )
    with pytest.raises(ValidationError, match=r"download=True"):
        reference_paths()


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
        ({"n_chains": -1}, "n_chains"),
        ({"n_beads_per_chain": 0}, "n_beads_per_chain"),
        ({"density": -0.85}, "density"),
        ({"temperature": 0.0}, "temperature"),
        ({"dt": 0.0}, "dt"),
        ({"box_length": float("nan")}, "box_length"),
    ],
)
def test_reference_set_refuses_bad_fields(change, match):
    with pytest.raises(ValidationError, match=match):
        replaced(N20, **change)


def test_reference_set_refuses_duplicate_files():
    with pytest.raises(ValidationError, match="twice"):
        replaced(N20, files=(N20.files[0], N20.files[0]))


@pytest.mark.parametrize(
    ("name", "digest", "size", "match"),
    [
        ("a.h5", "0" * 63, 1, "sha256"),
        ("a.h5", "G" * 64, 1, "sha256"),
        ("a.h5", "0" * 64, 0, "size"),
        ("sub/a.h5", "0" * 64, 1, "plain file name"),
        ("", "0" * 64, 1, "plain file name"),
        ("..", "0" * 64, 1, "plain file name"),
        (".", "0" * 64, 1, "plain file name"),
        ("a\\b.h5", "0" * 64, 1, "plain file name"),
        ("C:x.h5", "0" * 64, 1, "plain file name"),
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


def no_partial_files(folder: Path) -> bool:
    """True if no download leftover (``*.part``) is in ``folder``."""
    return not folder.exists() or not list(folder.glob("*.part"))


class SlowResponse(io.BytesIO):
    """A response that hands out its bytes in small, slow pieces."""

    def read(self, size=-1):
        time.sleep(0.001)
        return super().read(256)


def serve_with(monkeypatch, make_response):
    """Replace urlopen with ``make_response(url)``; record each call's timeout."""
    calls = []

    def fake(url, *, timeout=None):
        calls.append(timeout)
        return make_response(url)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return calls


def local_bytes(url: str) -> bytes:
    return Path(urllib.request.url2pathname(url.removeprefix("file://"))).read_bytes()


def test_download_uses_a_timeout(served, monkeypatch):
    """A stalled connection must not hang the loader forever."""
    calls = serve_with(monkeypatch, lambda url: io.BytesIO(local_bytes(url)))
    reference_paths(FAKE, download=True)
    assert calls == [reference.DOWNLOAD_TIMEOUT_S] * len(served)
    assert 0 < reference.DOWNLOAD_TIMEOUT_S < 600


def test_download_reports_a_dropped_connection_and_keeps_nothing(served, monkeypatch):
    """An HTTPException (not an OSError) is reported, and no .part is left."""

    class Dropped(io.BytesIO):
        def read(self, size=-1):
            raise http.client.IncompleteRead(b"partial")

    serve_with(monkeypatch, lambda url: Dropped())
    with pytest.raises(ValidationError, match=r"could not fetch"):
        reference_paths(FAKE, download=True)
    assert no_partial_files(reference_cache(FAKE))


def test_interrupted_download_leaves_no_partial_file(served, monkeypatch):
    class Interrupted(io.BytesIO):
        def read(self, size=-1):
            raise KeyboardInterrupt

    serve_with(monkeypatch, lambda url: Interrupted())
    with pytest.raises(KeyboardInterrupt):
        reference_paths(FAKE, download=True)
    assert no_partial_files(reference_cache(FAKE))


def test_concurrent_downloads_both_succeed(served, monkeypatch):
    """Two processes (here threads) filling a cold cache at once both succeed."""
    serve_with(monkeypatch, lambda url: SlowResponse(local_bytes(url)))
    results, errors = [], []

    def fetch():
        try:
            results.append(reference_paths(FAKE, download=True))
        except Exception as exc:  # any error is a failure, reported below
            errors.append(exc)

    threads = [threading.Thread(target=fetch) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert results[0] == results[1]
    assert [sha256(p) for p in results[0]] == [sha256(p) for p in served]
    assert no_partial_files(reference_cache(FAKE))


def test_download_with_root_is_refused(served, isolated):
    """root= is searched alone, so download=True could never be used: say so."""
    with pytest.raises(ValidationError, match="root"):
        reference_paths(FAKE, root=isolated / "served", download=True)


def test_corrupt_cache_copy_says_delete_and_retry(served):
    cached = reference_cache(FAKE)
    shutil.copytree(served[0].parent, cached)
    (cached / served[0].name).write_bytes(b"x" * served[0].stat().st_size)
    with pytest.raises(FormatError, match="delete it and retry"):
        reference_paths(FAKE, download=True)


def test_regression_D135_unwritable_cache_raises_validation_error(served, monkeypatch):
    """D-135: a cache folder that cannot be created raised a raw OSError."""
    blocker = reference_cache(FAKE).parents[1]  # XDG_CACHE_HOME itself
    blocker.parent.mkdir(parents=True, exist_ok=True)
    blocker.write_bytes(b"a file where the cache folder should be")
    with pytest.raises(ValidationError, match=r"cache folder.*XDG_CACHE_HOME"):
        reference_paths(FAKE, download=True)


@given(level=st.integers(0, 2))
@example(level=0)  # D-135 repro: XDG_CACHE_HOME is a file
def test_any_unwritable_cache_level_raises_validation_error(level):
    """A file at any level of the cache path gives ValidationError naming it."""
    with tempfile.TemporaryDirectory() as base, pytest.MonkeyPatch.context() as mp:
        base_path = Path(base)
        mp.delenv(reference.REFERENCE_ENV, raising=False)
        mp.setenv("XDG_CACHE_HOME", str(base_path / "cache"))
        files = fake_files(base_path / "served", 1)
        entry = fake_set(files, url=(base_path / "served").as_uri() + "/")
        mp.setattr(reference, "REFERENCE_SETS", {FAKE: entry})
        cache = reference_cache(FAKE)
        blocker = (cache.parents[1], cache.parents[0], cache)[level]
        blocker.parent.mkdir(parents=True, exist_ok=True)
        blocker.write_bytes(b"not a folder")
        with pytest.raises(ValidationError, match=r"XDG_CACHE_HOME") as info:
            reference_paths(FAKE, download=True)
        assert str(reference_cache(FAKE)) in str(info.value)


def test_root_and_environment_expand_the_home_folder(registered, isolated, monkeypatch):
    monkeypatch.setenv("HOME", str(isolated))
    assert reference_paths(FAKE, root="~/data") == registered
    monkeypatch.setenv(reference.REFERENCE_ENV, "~/data")
    assert reference_paths(FAKE) == registered


def test_installed_package_lists_no_checkout_folder(isolated, monkeypatch, tmp_path):
    """Without a pyproject.toml beside it, the package is not in a checkout."""
    forbid_network(monkeypatch)
    monkeypatch.setattr(reference, "_CHECKOUT", tmp_path / "site-packages")
    with pytest.raises(ValidationError) as info:
        reference_paths()
    assert "site-packages" not in str(info.value)


def test_reference_cache_refuses_an_unknown_name():
    with pytest.raises(ValidationError, match="unknown reference set"):
        reference_cache("../../etc")


def test_provisional_equilibration_times_are_flagged():
    assert not N20.equilibrated_after_provisional
    for name in ("kg_N50_k0", "kg_N50_k1.5"):
        entry = REFERENCE_SETS[name]
        assert entry.equilibrated_after_provisional
        assert "MSID" in entry.notes
        assert "220-frame" in entry.notes


# ============================================================
# PROPERTIES
# ============================================================


@pytest.fixture(scope="module")
def flip_source(tmp_path_factory):
    """Two small replica files, written once, and their registry entry."""
    files = fake_files(tmp_path_factory.mktemp("flip"))
    return fake_set(files), [p.read_bytes() for p in files]


@given(
    which=st.integers(0, 1),
    offset=st.floats(0.0, 1.0, exclude_max=True),
    mask=st.integers(1, 255),
)
@example(which=0, offset=0.0, mask=1)  # the HDF5 signature byte
def test_any_flipped_byte_is_reported(flip_source, which, offset, mask):
    """One changed byte anywhere in any file raises FormatError naming it."""
    entry, contents = flip_source
    with tempfile.TemporaryDirectory() as folder:
        for spec, data in zip(entry.files, contents, strict=True):
            (Path(folder) / spec.name).write_bytes(data)
        path = Path(folder) / entry.files[which].name
        data = bytearray(contents[which])
        data[int(offset * len(data))] ^= mask
        path.write_bytes(bytes(data))
        with pytest.raises(FormatError, match=path.name):
            reference._verified(entry, Path(folder))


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


# ============================================================
# LOGGING
# ============================================================


def test_a_found_set_logs_its_folder_at_info(registered, isolated, caplog):
    caplog.set_level(logging.DEBUG, logger="polyequil")
    reference_paths(FAKE, root=isolated / "data")
    (record,) = [r for r in caplog.records if r.name == "polyequil.reference"]
    assert record.levelno == logging.INFO
    assert record.getMessage() == (
        f"reference set {FAKE}: {len(registered)} files verified in {isolated / 'data'}"
    )


def test_a_download_logs_each_file_then_the_cache_hit(served, caplog):
    caplog.set_level(logging.DEBUG, logger="polyequil")
    reference_paths(FAKE, download=True)
    reference_paths(FAKE, download=True)  # the second call reads the cache
    messages = [
        r.getMessage() for r in caplog.records if r.name == "polyequil.reference"
    ]
    entry = reference.REFERENCE_SETS[FAKE]
    cache = reference_cache(FAKE)
    assert messages == [
        *(f"downloading {entry.url}{p.name} into {cache}" for p in served),
        f"reference set {FAKE}: {len(served)} files verified in {cache}",
        f"reference set {FAKE}: {len(served)} files verified in {cache}",
    ]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_regression_D370_a_positive_field_beyond_the_float_range_is_not_finite():
    """D-370: density=10**400 raised a bare OverflowError from math.isfinite."""
    with pytest.raises(
        ValidationError, match=r"density of .* must be positive and finite"
    ):
        replaced(N20, density=10**400)


@given(st.integers(2**1024, 2**1100), st.sampled_from(["density", "temperature"]))
@example(10**400, "density")
def test_every_positive_field_refuses_an_int_beyond_the_float_range(value, field):
    with pytest.raises(ValidationError, match=rf"{field} of .* must be positive"):
        replaced(N20, **{field: value})
