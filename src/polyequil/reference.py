"""
Reference trajectory sets: where they are, what they are, and that they are intact.

The registry :data:`REFERENCE_SETS` is the one definition of every curated
reference set: its files with their SHA-256 and size, and the metadata that
travels with the data (model, chain length, stiffness, density, temperature,
timestep, frame grid, and from when the set is known to be equilibrated).
:func:`reference_paths` finds a set's files and verifies every byte;
:func:`reference_ensemble` opens them as a
:class:`~polyequil.ensemble.TrajectoryEnsemble`.

The files are looked for, in order, in the first of these folders that holds
every file of the set (an explicit ``root`` is used alone):

1. ``$POLYEQUIL_REFERENCE/<name>``, then ``$POLYEQUIL_REFERENCE``;
2. the source checkout the package was imported from (``trajectories/ex``
   for ``kg_N20_k0``; an installed wheel has no checkout);
3. the user cache, ``${XDG_CACHE_HOME:-~/.cache}/polyequil/<name>``.

A copy whose size or SHA-256 differs from the registry is refused with
:class:`~polyequil.errors.FormatError`; the search never falls through to
another folder. ``download=True`` fetches a set that has a URL into the cache
(``urllib`` and ``hashlib`` only), verified before it is kept.

The N = 50 sets are registered with their checksums but are not distributed
yet (``url=None``): they load from a local copy through ``root`` or
``POLYEQUIL_REFERENCE`` only.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import hashlib
import http.client
import logging
import math
import os
import re
import shutil
import tempfile
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

# ----- local -----
from polyequil.ensemble import TrajectoryEnsemble
from polyequil.errors import FormatError, ValidationError

# ============================================================
# CONSTANTS
# ============================================================

REFERENCE_ENV: str = "POLYEQUIL_REFERENCE"
_LOG = logging.getLogger(__name__)
DEFAULT_SET: str = "kg_N20_k0"
CACHE_ENV: str = "XDG_CACHE_HOME"
HASH_CHUNK_BYTES: int = 1 << 20
DOWNLOAD_TIMEOUT_S: float = 60.0  # per socket operation; a stalled server fails
_SHA256 = re.compile(r"[0-9a-f]{64}")
# Where a source checkout's root would be (src/polyequil/reference.py -> ../..);
# it is one only if its pyproject.toml is there, never in an installed wheel.
_CHECKOUT = Path(__file__).resolve().parents[2]
_POSITIVE_FIELDS = (
    "n_chains",
    "n_beads_per_chain",
    "density",
    "temperature",
    "dt",
    "box_length",
    "n_frames",
)

# ============================================================
# TYPES
# ============================================================


@dataclass(frozen=True, slots=True)
class ReferenceFile:
    """One file of a reference set: its plain name, SHA-256 (hex) and size in bytes.

    Parameters
    ----------
    name : str
        File name without any folder (no slash, backslash or colon; not ``.``
        or ``..``).
    sha256 : str
        Lower-case hexadecimal SHA-256 of the whole file (64 characters).
    size : int
        Size in bytes, positive.

    Raises
    ------
    ValidationError
        If ``name`` is not a plain file name, ``sha256`` is not 64
        lower-case hex characters, or ``size`` is not a positive int.

    Examples
    --------
    >>> from polyequil.reference import ReferenceFile
    >>> ReferenceFile("a.h5", "0" * 64, 10).size
    10
    """

    name: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        if self.name in ("", ".", "..") or any(c in self.name for c in "/\\:"):
            raise ValidationError(
                f"a reference file needs a plain file name, got {self.name!r}"
            )
        if not isinstance(self.sha256, str) or not _SHA256.fullmatch(self.sha256):
            raise ValidationError(
                f"sha256 of {self.name} must be 64 lower-case hex digits, "
                f"got {self.sha256!r}"
            )
        if isinstance(self.size, bool) or not isinstance(self.size, int):
            raise ValidationError(f"size of {self.name} must be an int")
        if self.size <= 0:
            raise ValidationError(f"size of {self.name} must be positive: {self.size}")


@dataclass(frozen=True, slots=True)
class ReferenceSet:
    """A curated set of independent replica trajectories and what is known about it.

    Parameters
    ----------
    name : str
        Registry key, e.g. ``"kg_N20_k0"``.
    description : str
        One line: model, system, and how it was prepared.
    files : tuple[ReferenceFile, ...]
        One file per independent replica, in replica order.
    n_chains, n_beads_per_chain : int
        Chains in the box and beads per chain.
    k_theta : float
        Bending stiffness, epsilon (0 for flexible chains).
    density : float
        Monomer number density, sigma^-3.
    temperature : float
        Thermostat temperature, epsilon / k_B.
    dt : float
        Production timestep, tau.
    box_length : float
        Side of the cubic box, sigma.
    n_frames : int
        Frames per replica (one common grid).
    frame_selection : str
        The frame grid, as stored in each file's ``frame_selection`` attribute.
    equilibrated_after : float
        Time in tau from which frames may be treated as equilibrated; earlier
        frames are deliberately out of equilibrium (crude preparation). An
        estimate: its basis (observable, replicas, grid) is in ``notes``.
    equilibrated_after_provisional : bool
        True if that estimate is low-power and may change; read ``notes``
        before relying on it.
    notes : str
        Thermostat, preparation, and how ``equilibrated_after`` was found.
    checkout : str or None
        Folder of the files relative to a source checkout, or None.
    url : str or None
        Base URL (ending in ``/``) the files are downloaded from, or None if
        the set is not distributed.

    Raises
    ------
    ValidationError
        If ``name`` is empty, ``files`` is empty or names a file twice,
        ``url`` does not end with ``/``, a count or physical parameter
        (``n_chains``, ``n_beads_per_chain``, ``density``, ``temperature``,
        ``dt``, ``box_length``, ``n_frames``) is not positive and finite, or
        ``k_theta`` or ``equilibrated_after`` is negative.

    Examples
    --------
    >>> from polyequil.reference import REFERENCE_SETS
    >>> entry = REFERENCE_SETS["kg_N20_k0"]
    >>> len(entry.files), entry.n_beads_per_chain, entry.equilibrated_after
    (3, 20, 1000.0)
    """

    name: str
    description: str
    files: tuple[ReferenceFile, ...]
    n_chains: int
    n_beads_per_chain: int
    k_theta: float
    density: float
    temperature: float
    dt: float
    box_length: float
    n_frames: int
    frame_selection: str
    equilibrated_after: float
    equilibrated_after_provisional: bool
    notes: str
    checkout: str | None
    url: str | None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValidationError("a reference set needs a name")
        if not self.files:
            raise ValidationError(f"reference set {self.name} needs at least one file")
        names = [f.name for f in self.files]
        repeated = sorted({n for n in names if names.count(n) > 1})
        if repeated:
            raise ValidationError(f"{self.name} lists {repeated} twice")
        if self.url is not None and not self.url.endswith("/"):
            raise ValidationError(
                f"the url of {self.name} must end with '/', got {self.url!r}"
            )
        for field in _POSITIVE_FIELDS:
            value = getattr(self, field)
            if not (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                and value > 0
            ):
                raise ValidationError(
                    f"{field} of {self.name} must be positive and finite, got {value!r}"
                )
        for field in ("k_theta", "equilibrated_after"):
            if not getattr(self, field) >= 0.0:
                raise ValidationError(
                    f"{field} of {self.name} must be >= 0, got {getattr(self, field)}"
                )


# ============================================================
# REGISTRY
# ============================================================

_KG_NOTES = (
    "Kremer-Grest melt (FENE k = 30, R0 = 1.5, plus WCA), NVT with a Langevin "
    "thermostat (damping time 2 tau). Started from random walks with a crude "
    "soft push-off; t = 0 is the end of the preparation (the push-off, then "
    "25 tau with FENE and WCA at dt = 0.005), so early frames are out of "
    "equilibrium on purpose. Thermo every 1 tau."
)
_N50_GRID = (
    "t = 0, 20, ..., 80 tau; every 100 tau from 100 to 1000 tau; "
    "every 500 tau from 1500 to 20000 tau"
)


def _n50(k_theta: float, label: str, files: tuple[ReferenceFile, ...]) -> ReferenceSet:
    """Return an N = 50 development set; t_eq from block averaging, provisional."""
    t_eq = 6000.0 if k_theta == 0.0 else 4000.0
    return ReferenceSet(
        name=f"kg_N50_k{label}",
        description=f"Kremer-Grest melt, 100 chains of N = 50, k_theta = {label}",
        files=files,
        n_chains=100,
        n_beads_per_chain=50,
        k_theta=k_theta,
        density=0.85,
        temperature=1.0,
        dt=0.01,
        box_length=18.051655059781123,
        n_frames=53,
        frame_selection=_N50_GRID,
        equilibrated_after=t_eq,
        equilibrated_after_provisional=True,
        notes=_KG_NOTES
        + f" t_eq ~ {t_eq:.0f} tau from block averaging of the MSID on the full "
        "220-frame runs over 4 replicas: provisional (low power), and the 53 "
        "frames kept here cannot re-derive it. Frame-subsampled from 20000 tau "
        "runs.",
        checkout=None,
        url=None,  # not distributed yet: hosting is the maintainer's decision
    )


_SETS: tuple[ReferenceSet, ...] = (
    ReferenceSet(
        name="kg_N20_k0",
        description="Kremer-Grest melt, 100 chains of N = 20, flexible (k_theta = 0)",
        files=(
            ReferenceFile(
                "kg_N20_k0_rep000.h5",
                "e2d2a13c37bfb7b3a92b6a964afec0eabcb495df101633171e27bf151dad35a8",
                6751015,
            ),
            ReferenceFile(
                "kg_N20_k0_rep001.h5",
                "e08b98f7c5c5bb3b82162de1e66480b299d0d306dd254c89187826248030d575",
                6749979,
            ),
            ReferenceFile(
                "kg_N20_k0_rep002.h5",
                "5fc2fb3d30f3488f294230bebc05275e7aa8671192401144eb3d9b6a40b4fcba",
                6751885,
            ),
        ),
        n_chains=100,
        n_beads_per_chain=20,
        k_theta=0.0,
        density=0.85,
        temperature=1.0,
        dt=0.01,
        box_length=13.30057316856495,
        n_frames=70,
        frame_selection="all frames with t < 100 tau, then every 100 tau",
        equilibrated_after=1000.0,
        equilibrated_after_provisional=False,
        notes=_KG_NOTES + " In the full 8-replica ensemble <R^2(19)>/19 reaches "
        "its plateau (~1.52) within ~1000 tau (trajectories/ex/README.md); the "
        "three replicas kept here give 1.557 +/- 0.014 over 1000-5000 tau, so "
        "t_eq is taken from the full ensemble and cannot be re-derived from "
        "M = 3.",
        checkout="trajectories/ex",
        # Pinned to the commit that added the files, so the URL cannot serve
        # other bytes; the checksums are verified anyway.
        url="https://raw.githubusercontent.com/sdawley1/polyequil/"
        "e2a268d80b2c826f11aa2a34f625e07f7e7a3a82/trajectories/ex/",
    ),
    _n50(
        0.0,
        "0",
        (
            ReferenceFile(
                "kg_N50_k0_rep000.h5",
                "b6dfd4ec9d24359d66b6972e67f5395d2ac9f88e5db23ccc8d19a4b734bfc3d0",
                14019764,
            ),
            ReferenceFile(
                "kg_N50_k0_rep001.h5",
                "67522a2f0b7610c6e290cc4d32807e099f88bdfd76748430e2f75a28c45819f2",
                14015907,
            ),
            ReferenceFile(
                "kg_N50_k0_rep002.h5",
                "bc323b09a572c4068530bfb13e9fc234204380540617e5fa779b227e2cdf8b31",
                14027095,
            ),
            ReferenceFile(
                "kg_N50_k0_rep003.h5",
                "0ba63f3b06d20fdaf3e720f9d8d749507ee34b0890827a6537632f3ebe8cad86",
                14023104,
            ),
        ),
    ),
    _n50(
        1.5,
        "1.5",
        (
            ReferenceFile(
                "kg_N50_k1.5_rep000.h5",
                "0084e4bed63237afb56c53b1b563d4975fa78ca0ff84c8958fae79cd7b19c76e",
                14028086,
            ),
            ReferenceFile(
                "kg_N50_k1.5_rep001.h5",
                "5de3eef116e23f76aef05cd1a9b8a0d5de4cbad719367e945b711c2d96984a98",
                14024048,
            ),
            ReferenceFile(
                "kg_N50_k1.5_rep002.h5",
                "6208380a754abaa6922cda65d6f909dd35ce7a67a945b7fde290abee5ce92270",
                14028839,
            ),
            ReferenceFile(
                "kg_N50_k1.5_rep003.h5",
                "cdedb03acda495f24e8653720923216350face5421885f9cfabfb0576df14bd6",
                14023278,
            ),
        ),
    ),
)

REFERENCE_SETS: Mapping[str, ReferenceSet] = MappingProxyType(
    {entry.name: entry for entry in _SETS}
)

# ============================================================
# PUBLIC API
# ============================================================


def reference_cache(name: str) -> Path:
    """Return the cache folder of set ``name``, where downloads are kept.

    It is ``${XDG_CACHE_HOME:-~/.cache}/polyequil/<name>``; ``name`` must be
    registered, so it cannot point outside that folder.

    Examples
    --------
    >>> from polyequil.reference import reference_cache
    >>> reference_cache("kg_N20_k0").parts[-2:]
    ('polyequil', 'kg_N20_k0')
    """
    entry = _lookup(name)
    base = os.environ.get(CACHE_ENV) or str(Path.home() / ".cache")
    return Path(base).expanduser() / "polyequil" / entry.name


def reference_paths(
    name: str = DEFAULT_SET,
    *,
    root: str | Path | None = None,
    download: bool = False,
) -> tuple[Path, ...]:
    """Return the verified files of reference set ``name``, one per replica.

    Parameters
    ----------
    name : str, optional
        A key of :data:`REFERENCE_SETS`; default ``"kg_N20_k0"``.
    root : str or Path or None, optional
        Folder holding the files. When given it is the only place searched;
        None (default) searches ``$POLYEQUIL_REFERENCE/<name>``,
        ``$POLYEQUIL_REFERENCE``, the source checkout, then the user cache.
    download : bool, optional
        If the set is found nowhere, fetch it from its URL into
        :func:`reference_cache` (default False: never opens a URL). Not with
        ``root``, which is searched alone.

    Returns
    -------
    tuple[Path, ...]
        The files in replica order, each with the registry's size and SHA-256.

    Raises
    ------
    ValidationError
        If ``name`` is not registered (the message lists the names), or the set
        is found nowhere; the message lists every folder searched and how to
        get the data (a set without a URL is not distributed yet). Also if
        ``download`` is passed with ``root``, a download cannot be fetched, or
        the cache folder cannot be written.
    FormatError
        If a file of the folder that holds the set (or a downloaded file) has
        the wrong size or SHA-256; the message names it.

    Examples
    --------
    From a source checkout, the three committed N = 20 replicas:

    >>> from polyequil.reference import reference_paths
    >>> [p.name for p in reference_paths("kg_N20_k0")]
    ['kg_N20_k0_rep000.h5', 'kg_N20_k0_rep001.h5', 'kg_N20_k0_rep002.h5']
    >>> reference_paths("kg_N50_k0", root="/nowhere")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    polyequil.errors.ValidationError: reference set kg_N50_k0 not found; ...
    """
    entry = _lookup(name)
    if root is not None and download:
        raise ValidationError(
            f"download=True needs root=None: root={str(root)!r} is searched alone, "
            "and downloads go to reference_cache(name)"
        )
    places = _candidates(entry, root)
    cache = reference_cache(entry.name)
    for folder in places:
        if all((folder / f.name).is_file() for f in entry.files):
            return _logged(entry, _verified(entry, folder, retry=folder == cache))
    if root is None and download and entry.url is not None:
        return _logged(entry, _download(entry))
    raise ValidationError(_not_found(entry, places, root is None))


def reference_ensemble(
    name: str = DEFAULT_SET,
    *,
    root: str | Path | None = None,
    download: bool = False,
) -> TrajectoryEnsemble:
    """Return reference set ``name`` as a ``TrajectoryEnsemble``, one replica per file.

    Parameters
    ----------
    name : str, optional
        A key of :data:`REFERENCE_SETS`; default ``"kg_N20_k0"``.
    root : str or Path or None, optional
        Passed to :func:`reference_paths`.
    download : bool, optional
        Passed to :func:`reference_paths`.

    Returns
    -------
    TrajectoryEnsemble
        One replica per file, in registry order.

    Raises
    ------
    ValidationError
        As :func:`reference_paths`.
    FormatError
        As :func:`reference_paths`.

    Examples
    --------
    >>> from polyequil.reference import reference_ensemble
    >>> ensemble = reference_ensemble()
    >>> len(ensemble), ensemble.topology.n_beads
    (3, 2000)
    """
    return TrajectoryEnsemble(reference_paths(name, root=root, download=download))


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _lookup(name: str) -> ReferenceSet:
    """Return the registry entry, or raise listing the known names."""
    entry = REFERENCE_SETS.get(name)
    if entry is None:
        known = ", ".join(sorted(REFERENCE_SETS))
        raise ValidationError(f"unknown reference set {name!r}; known: {known}")
    return entry


def _candidates(entry: ReferenceSet, root: str | Path | None) -> tuple[Path, ...]:
    """Return the folders to search, in order."""
    if root is not None:
        return (Path(root).expanduser(),)
    places: list[Path] = []
    env = os.environ.get(REFERENCE_ENV)
    if env:
        places += [Path(env).expanduser() / entry.name, Path(env).expanduser()]
    if entry.checkout is not None and (_CHECKOUT / "pyproject.toml").is_file():
        places.append(_CHECKOUT / entry.checkout)
    places.append(reference_cache(entry.name))
    return tuple(places)


def _verified(
    entry: ReferenceSet, folder: Path, *, retry: bool = False
) -> tuple[Path, ...]:
    """Return the set's files in ``folder`` after checking size and SHA-256.

    ``retry`` (the folder is the cache) adds "delete it and retry" to a refusal.
    """
    paths = tuple(folder / f.name for f in entry.files)
    for spec, path in zip(entry.files, paths, strict=True):
        try:
            _check_file(spec, path)
        except FormatError as exc:
            if not retry:
                raise
            raise FormatError(f"{exc}; delete it and retry") from exc
    return paths


def _logged(entry: ReferenceSet, paths: tuple[Path, ...]) -> tuple[Path, ...]:
    """Log where the verified files of a set were found; return them."""
    _LOG.info(
        "reference set %s: %d files verified in %s",
        entry.name, len(paths), paths[0].parent,
    )  # fmt: skip
    return paths


def _check_file(spec: ReferenceFile, path: Path) -> None:
    """Raise FormatError if ``path`` differs from ``spec`` in size or SHA-256."""
    size = path.stat().st_size
    if size != spec.size:
        raise FormatError(
            f"{spec.name} in {path.parent} has {size} bytes, the registry "
            f"says {spec.size}: the copy is incomplete or not this file"
        )
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    if digest.hexdigest() != spec.sha256:
        raise FormatError(
            f"{spec.name} in {path.parent} has sha256 {digest.hexdigest()}, the "
            f"registry says {spec.sha256}: the file is corrupt or was modified"
        )


def _download(entry: ReferenceSet) -> tuple[Path, ...]:
    """Fetch every missing file into the cache, verified before it is kept."""
    assert entry.url is not None, "only sets with a URL are downloaded"
    cache = reference_cache(entry.name)
    for spec in entry.files:
        if not (cache / spec.name).is_file():
            _fetch(entry.url + spec.name, spec, cache)
    return _verified(entry, cache, retry=True)


def _fetch(url: str, spec: ReferenceFile, cache: Path) -> None:
    """Download one file through a private temporary file, verify it, move it in.

    Each call writes its own ``*.part`` file, so concurrent downloads of one
    set (e.g. every rank of a job) never share a partial file; the move is
    atomic and the bytes are identical, so the last one in wins harmlessly.
    """
    try:
        cache.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(
            dir=cache, prefix=f"{spec.name}.", suffix=".part"
        )
    except OSError as exc:
        raise ValidationError(
            f"could not write the cache folder {cache}: {exc}; set {CACHE_ENV} "
            "to a writable folder, or put the files somewhere and pass root="
        ) from exc
    partial = Path(name)
    _LOG.info("downloading %s into %s", url, cache)
    try:
        try:
            with (
                os.fdopen(handle, "wb") as out,
                urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as response,
            ):
                shutil.copyfileobj(response, out)
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise ValidationError(f"could not fetch {url}: {exc}") from exc
        _check_file(spec, partial)
        partial.replace(cache / spec.name)
    finally:
        partial.unlink(missing_ok=True)


def _not_found(entry: ReferenceSet, places: tuple[Path, ...], searched: bool) -> str:
    """Return the message for a set found nowhere: places and remedies."""
    seen = []
    for folder in places:
        held = sum((folder / f.name).is_file() for f in entry.files)
        state = "empty" if held == 0 else f"{held} of {len(entry.files)} files"
        seen.append(f"{folder} ({state})")
    message = f"reference set {entry.name} not found; searched: {'; '.join(seen)}."
    if entry.url is None:
        return (
            f"{message} It is not distributed yet: copy its files into one of "
            f"these folders, or point {REFERENCE_ENV} at them"
        )
    remedy = " Pass download=True to fetch it into the cache," if searched else ""
    return (
        f"{message}{remedy} clone the repository (the files are in "
        f"{entry.checkout}, not in an installed wheel), or point {REFERENCE_ENV} "
        "at a folder that holds them"
    )
