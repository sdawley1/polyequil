import logging
import re

import numpy as np
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from polyequil.box import Box
from polyequil.conventions import IMAGES_FROM_BONDS, IMAGES_FROM_DUMP
from polyequil.errors import FormatError
from polyequil.io.hdf5 import read_frame, read_header, read_thermo
from polyequil.io.lammps import (
    convert_lammps,
    dump_images_source,
    iter_dump,
    read_data,
    read_log,
)
from polyequil.topology import linear_chains
from tests.conftest import random_walk_frame
from tests.strategies import finite_or_not, not_numbers

TOPOLOGY = linear_chains([4, 3])
BOX = Box(lo=np.array([0.0, -1.0, 2.0]), lengths=np.array([5.0, 6.0, 7.0]))


def _frames(count=3, seed=0):
    rng = np.random.default_rng(seed)
    return [random_walk_frame(TOPOLOGY, BOX, rng, step=100 * k) for k in range(count)]


def _write_data(path, frame, style="angle", images=True):
    lines = [
        "test",
        "",
        f"{frame.n_beads} atoms",
        f"{len(TOPOLOGY.bonds)} bonds",
        f"{len(TOPOLOGY.angles)} angles",
        "1 atom types",
        "",
    ]
    for axis, name in enumerate("xyz"):
        lines.append(
            f"{float(BOX.lo[axis])!r} {float(BOX.hi[axis])!r} {name}lo {name}hi"
        )
    lines += ["", "Masses", "", "1 1.0", "", f"Atoms # {style}", ""]
    # write atoms in reverse id order, with mol ids starting at 7
    for i in reversed(range(frame.n_beads)):
        charge = " 0.0" if style == "full" else ""
        x = " ".join(repr(float(v)) for v in frame.positions[i])
        flags = " " + " ".join(str(v) for v in frame.images[i]) if images else ""
        lines.append(f"{i + 1} {TOPOLOGY.chain_id[i] + 7} 1{charge} {x}{flags}")
    lines += ["", "Bonds", ""]
    lines += [
        f"{k + 1} 1 {a + 1} {b + 1}" for k, (a, b) in enumerate(TOPOLOGY.bonds[::-1])
    ]
    lines += ["", "Angles", ""]
    lines += [
        f"{k + 1} 1 {a + 1} {b + 1} {c + 1}"
        for k, (a, b, c) in enumerate(TOPOLOGY.angles)
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _write_dump(path, frames, kind="x"):
    out = []
    for frame in frames:
        out += [
            "ITEM: TIMESTEP",
            str(frame.step),
            "ITEM: NUMBER OF ATOMS",
            str(frame.n_beads),
            "ITEM: BOX BOUNDS pp pp pp",
        ]
        out += [
            f"{float(lo)!r} {float(hi)!r}"
            for lo, hi in zip(BOX.lo, BOX.hi, strict=True)
        ]
        if kind == "x":
            cols, data = (
                "x y z ix iy iz vx vy vz",
                np.hstack([frame.positions, frame.images, frame.velocities]),
            )
        elif kind == "xu":
            cols, data = "xu yu zu", frame.unwrapped()
        else:
            cols, data = "xs ys zs", BOX.to_fractional(frame.positions)
        out.append(f"ITEM: ATOMS {cols} id type")
        order = np.random.default_rng(frame.step).permutation(frame.n_beads)
        for i in order:
            values = " ".join(
                repr(float(v))
                if abs(v - round(v)) > 0 or "i" not in cols
                else str(int(v))
                for v in data[i]
            )
            out.append(f"{values} {i + 1} 1")
    path.write_text("\n".join(out) + "\n")
    return path


@pytest.mark.parametrize("style", ["angle", "full", "bond", "molecular"])
def test_read_data_styles_sort_ids_and_relabel_chains(tmp_path, style):
    frame = _frames(1)[0]
    data = read_data(_write_data(tmp_path / "d.data", frame, style=style))
    assert data.topology == TOPOLOGY and data.box == BOX
    np.testing.assert_array_equal(data.positions, frame.positions)
    np.testing.assert_array_equal(data.images, frame.images)


def test_read_data_without_images_rebuilds_whole_chains(tmp_path):
    frame = _frames(1)[0]
    data = read_data(_write_data(tmp_path / "d.data", frame, images=False))
    x = data.positions + data.images * BOX.lengths
    b = TOPOLOGY.bonds
    truth = frame.unwrapped()
    np.testing.assert_allclose(
        x[b[:, 1]] - x[b[:, 0]], truth[b[:, 1]] - truth[b[:, 0]], atol=1e-12
    )


@pytest.mark.parametrize("kind", ["x", "xu", "xs"])
def test_dump_coordinate_kinds(tmp_path, kind):
    frames = _frames()
    path = _write_dump(tmp_path / f"{kind}.dump", frames, kind=kind)
    read = list(iter_dump(path, TOPOLOGY, dt=0.005))
    assert [f.step for f in read] == [0, 100, 200]
    assert read[1].time == 0.5
    expected = IMAGES_FROM_BONDS if kind == "xs" else IMAGES_FROM_DUMP
    assert dump_images_source(path) == expected
    for got, want in zip(read, frames, strict=True):
        b = TOPOLOGY.bonds
        gu, wu = got.unwrapped(), want.unwrapped()
        np.testing.assert_allclose(
            gu[b[:, 1]] - gu[b[:, 0]], wu[b[:, 1]] - wu[b[:, 0]], atol=1e-9
        )
        if kind != "xs":
            np.testing.assert_allclose(gu, wu, atol=1e-9)
    if kind == "x":
        np.testing.assert_array_equal(read[2].positions, frames[2].positions)
        np.testing.assert_array_equal(read[2].velocities, frames[2].velocities)


def test_read_log_picks_blocks_and_skips_warnings(tmp_path):
    log = tmp_path / "log.lammps"
    log.write_text(
        "LAMMPS (22 Jul 2025)\n   Step   Temp\n  0  1.5\n  10  1.4\nLoop time of 1\n"
        "   Step          Time           Temp\n  0  0.0  1.0\n"
        "WARNING: something happened (src/x.cpp:1)\n  100  1.0  1.1\nLoop time of 2\n"
    )
    last = read_log(log)
    np.testing.assert_array_equal(last["step"], [0, 100])
    assert last["step"].dtype == np.int64
    np.testing.assert_array_equal(last["temp"], [1.0, 1.1])
    assert list(read_log(log, block=0)) == ["step", "temp"]


def test_convert_round_trip(tmp_path):
    frames = _frames()
    data = _write_data(tmp_path / "d.data", frames[0])
    dump = _write_dump(tmp_path / "t.dump", frames)
    log = tmp_path / "log"
    log.write_text("Step Time Temp\n0 0 1\n100 0.5 1\nLoop time\n")
    out = convert_lammps(data, dump, tmp_path / "t.h5", log=log, attrs={"tag": "x"})
    header = read_header(out)
    assert header.n_frames == 3 and header.attrs["dt"] == 0.005
    assert header.attrs["tag"] == "x" and header.images_source == IMAGES_FROM_DUMP
    np.testing.assert_array_equal(
        read_frame(out, 1, header.topology).positions, frames[1].positions
    )
    np.testing.assert_array_equal(read_thermo(out)["temp"], [1.0, 1.0])
    with pytest.raises(FormatError, match="dt is required"):
        convert_lammps(data, dump, tmp_path / "u.h5")


def test_unsupported_inputs_are_format_errors(tmp_path):
    frame = _frames(1)[0]
    data = _write_data(tmp_path / "d.data", frame)
    text = data.read_text().replace(
        "1 atom types", "1 atom types\n0.0 0.0 0.0 xy xz yz"
    )
    (tmp_path / "tri.data").write_text(text)
    with pytest.raises(FormatError, match="triclinic"):
        read_data(tmp_path / "tri.data")
    (tmp_path / "ids.data").write_text(data.read_text().replace("\n7 8 1 ", "\n9 8 1 "))
    with pytest.raises(FormatError, match=r"1\.\.n"):
        read_data(tmp_path / "ids.data")
    dump = _write_dump(tmp_path / "t.dump", [frame])
    (tmp_path / "cut.dump").write_text(
        "\n".join(dump.read_text().splitlines()[:-2]) + "\n"
    )
    with pytest.raises(FormatError, match="truncated"):
        list(iter_dump(tmp_path / "cut.dump", TOPOLOGY, dt=0.01))


# ----- frame headers and rows that are not numbers (D-072) -----


def _corrupted_dump(tmp_path, line, token):
    """A one-frame dump whose first token on ``line`` is replaced by ``token``."""
    path = _write_dump(tmp_path / "t.dump", _frames(1))
    lines = path.read_text().splitlines()
    lines[line] = " ".join([token, *lines[line].split()[1:]])
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize(
    ("line", "token"),
    [
        (5, "np.float64(0.0)"),
        (1, "abc"),
        (3, "7.0"),
        (9, "1,5"),
        (1, "1_000"),  # int() takes these; LAMMPS never writes them
        (1, "-5"),
    ],
)
def test_regression_D072_non_numeric_frame_header_is_a_format_error(
    tmp_path, line, token
):
    """D-072: a bound written as np.float64(0.0) raised a bare ValueError."""
    path = _corrupted_dump(tmp_path, line, token)
    with pytest.raises(FormatError, match=rf"t\.dump frame 0: .*{re.escape(token)}"):
        list(iter_dump(path, TOPOLOGY, dt=0.01))


@given(st.sampled_from([1, 3, 5, 6, 7, 9, 12]), not_numbers)
@example(line=5, token="np.float64(0.0)")  # D-072 repro
def test_any_non_numeric_header_or_row_token_is_a_format_error(
    tmp_path_factory, line, token
):
    """Timestep (line 1), atom count (3), bounds (5-7) and atom rows (9-)."""
    path = _corrupted_dump(tmp_path_factory.mktemp("dump"), line, token)
    with pytest.raises(FormatError, match="frame 0"):
        list(iter_dump(path, TOPOLOGY, dt=0.01))


def test_regression_D099_non_numeric_data_row_is_a_format_error(tmp_path):
    """D-099: read_data raised a bare ValueError for a non-numeric Atoms row."""
    data = _write_data(tmp_path / "d.data", _frames(1)[0])
    text = data.read_text().replace("\n7 8 1 ", "\n7 8 one ")
    (tmp_path / "bad.data").write_text(text)
    with pytest.raises(FormatError, match=r"bad\.data Atoms: .*one"):
        read_data(tmp_path / "bad.data")


@given(st.integers(1, 7), st.integers(0, 5), not_numbers)
@example(atom=7, column=2, token="one")  # D-099 repro
def test_any_non_numeric_token_in_a_data_atoms_row_is_a_format_error(
    tmp_path_factory, atom, column, token
):
    """Any column of any Atoms row of a data file (angle style: id mol type
    x y z, then images)."""
    data = _write_data(tmp_path_factory.mktemp("data") / "d.data", _frames(1)[0])
    lines = data.read_text().splitlines()
    row = lines.index("Atoms # angle") + 2 + (TOPOLOGY.n_beads - atom)
    words = lines[row].split()
    assert words[0] == str(atom)
    words[column] = token
    lines[row] = " ".join(words)
    data.write_text("\n".join(lines) + "\n")
    with pytest.raises(FormatError, match=r"d\.data Atoms: .*not numeric"):
        read_data(data)


# ----- malformed box bounds and column lines (D-100, D-101) -----


def _dump_with(tmp_path, line, text):
    """A one-frame dump whose ``line`` is replaced by ``text``."""
    path = _write_dump(tmp_path / "t.dump", _frames(1))
    lines = path.read_text().splitlines()
    lines[line] = text
    path.write_text("\n".join(lines) + "\n")
    return path


def _atoms_line(tmp_path):
    return _write_dump(tmp_path / "t.dump", _frames(1)).read_text().splitlines()[8]


@pytest.mark.parametrize(
    ("line", "text", "match"),
    [
        (5, "nan 10.0", "bounds"),
        (6, "0.0 inf", "bounds"),
        (7, "3.0 3.0", "bounds"),
        (5, "1.0 0.0", "bounds"),
        (8, "ITEM: ATOMS x y z ix iy iz vx vy vz idx type", "id column"),
        (8, "ITEM: ATOMS x y z ix iy iz vx vy vz id type q", "column"),
    ],
)
def test_regression_D100_malformed_bounds_and_columns_are_format_errors(
    tmp_path, line, text, match
):
    """D-100: these raised ValidationError, ValueError or IndexError, unnamed."""
    path = _dump_with(tmp_path, line, text)
    with pytest.raises(FormatError, match=rf"t\.dump frame 0: .*{match}"):
        list(iter_dump(path, TOPOLOGY, dt=0.01))


@given(
    st.sampled_from([5, 6, 7]),
    st.sampled_from(["nan", "inf", "-inf", "1e400"]) | st.floats(-1e3, 1e3),
    st.booleans(),
)
@example(line=5, bound="nan", upper=False)  # D-100 repro
@example(line=7, bound=9.0, upper=False)  # lo == hi
def test_any_bound_pair_that_is_no_box_is_a_format_error(
    tmp_path_factory, line, bound, upper
):
    """A non-finite bound, or one that leaves hi <= lo, names the frame."""
    tmp = tmp_path_factory.mktemp("dump")
    lo, hi = (
        float(w)
        for w in _write_dump(tmp / "t.dump", _frames(1))
        .read_text()
        .splitlines()[line]
        .split()
    )
    bound = float(bound)
    pair = (lo, bound) if upper else (bound, hi)
    valid = np.all(np.isfinite(pair)) and pair[1] > pair[0]
    path = _dump_with(tmp, line, f"{pair[0]!r} {pair[1]!r}")
    if valid:
        return  # a different, valid box: covered by the round-trip tests
    with pytest.raises(FormatError, match="frame 0: box bounds"):
        list(iter_dump(path, TOPOLOGY, dt=0.01))


@pytest.mark.parametrize(
    "bounds",
    [
        "",
        "abc 10.0 xlo xhi",
        "0.0 xlo xhi",
        "0.0 1.0 2.0 xlo xhi",
        "nan 5.0 xlo xhi",
        "5.0 5.0 xlo xhi",
    ],
)
def test_regression_D101_data_file_bounds_line_missing_or_malformed(tmp_path, bounds):
    """D-101: read_data raised KeyError or IndexError for these x bound lines."""
    data = _write_data(tmp_path / "d.data", _frames(1)[0])
    lines = [
        bounds if line.endswith("xlo xhi") else line
        for line in data.read_text().splitlines()
    ]
    (tmp_path / "bad.data").write_text("\n".join(lines) + "\n")
    with pytest.raises(FormatError, match=r"bad\.data: .*(xlo xhi|bounds)"):
        read_data(tmp_path / "bad.data")


@given(st.sampled_from("xyz"), st.lists(finite_or_not, max_size=3))
@example(axis="x", values=[])  # D-101 repro: the line is missing
@example(axis="z", values=[0.0])
def test_any_data_bounds_line_that_is_no_box_is_a_format_error(
    tmp_path_factory, axis, values
):
    """Unless the line holds exactly two finite numbers with hi > lo."""
    tmp = tmp_path_factory.mktemp("data")
    data = _write_data(tmp / "d.data", _frames(1)[0])
    text = " ".join(repr(v) for v in values)
    lines = [
        f"{text} {axis}lo {axis}hi" if line.endswith(f"{axis}lo {axis}hi") else line
        for line in data.read_text().splitlines()
    ]
    data.write_text("\n".join(lines) + "\n")
    if len(values) == 2 and np.all(np.isfinite(values)) and values[1] > values[0]:
        return  # a valid box
    with pytest.raises(FormatError, match=f"{axis}lo {axis}hi|bounds"):
        read_data(data)


# ----- positions, integer columns, row widths and encodings (D-102) -----


def _edit_data(tmp_path, edit, images=True):
    """A data file passed through ``edit(lines) -> lines``."""
    data = _write_data(tmp_path / "d.data", _frames(1)[0], images=images)
    data.write_text("\n".join(edit(data.read_text().splitlines())) + "\n")
    return data


def _set_word(lines, start, offset, column, token):
    """Replace word ``column`` of the row ``offset`` rows after line ``start``."""
    row = lines.index(start) + 2 + offset
    words = lines[row].split()
    words[column] = token
    return [*lines[:row], " ".join(words), *lines[row + 1 :]]


def _first_atom(column, token):
    return lambda lines: _set_word(lines, "Atoms # angle", 0, column, token)


def _atoms_width(width):
    def edit(lines):
        row = lines.index("Atoms # angle") + 2
        out = list(lines)
        for k in range(TOPOLOGY.n_beads):
            out[row + k] = " ".join(lines[row + k].split()[:width])
        return out

    return edit


@pytest.mark.parametrize(
    ("edit", "images", "match"),
    [
        (_first_atom(3, "nan"), False, "not finite"),  # was AssertionError
        (_first_atom(4, "inf"), False, "not finite"),
        (_first_atom(3, "nan"), True, "not finite"),
        (_first_atom(6, "0.5"), True, "image flag.* not an integer"),
        (_first_atom(7, "nan"), True, "image flag.* not an integer"),
        (_first_atom(8, "1e30"), True, "image flag.* not an integer"),
        (_first_atom(2, "1.5"), True, "atom type.* not an integer"),
        (lambda ls: _set_word(ls, "Bonds", 0, 2, "nan"), True, "not an integer"),
        (lambda ls: _set_word(ls, "Angles", 1, 4, "2.5"), True, "not an integer"),
        (_atoms_width(2), True, "angle.* 6 or 9 columns, got 2"),  # was IndexError
        (_atoms_width(5), True, "angle.* 6 or 9 columns, got 5"),
        (_atoms_width(8), True, "angle.* 6 or 9 columns, got 8"),
    ],
)
def test_regression_D102_malformed_data_files_are_format_errors(
    tmp_path, edit, images, match
):
    """D-102: these raised AssertionError, IndexError or ValidationError, or
    cast a non-integer silently."""
    data = _edit_data(tmp_path, edit, images=images)
    with pytest.raises(FormatError, match=rf"d\.data.*{match}"):
        read_data(data)


def _edit_dump(tmp_path, row, column, token, kind="x"):
    """A one-frame dump whose atom ``row`` has word ``column`` set to ``token``."""
    path = _write_dump(tmp_path / "t.dump", _frames(1), kind=kind)
    lines = path.read_text().splitlines()
    words = lines[9 + row].split()
    words[column] = token
    lines[9 + row] = " ".join(words)
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize(
    ("column", "token", "kind", "match"),
    [
        (0, "nan", "x", "not finite"),
        (2, "-inf", "x", "not finite"),
        (0, "nan", "xu", "not finite"),
        (0, "1e30", "xu", "image flag.* not an integer"),  # beyond int32
        (3, "0.5", "x", "image flag.* not an integer"),  # was read as image 0
        (4, "nan", "x", "image flag.* not an integer"),
        (5, "1e30", "x", "image flag.* not an integer"),
    ],
)
def test_regression_D102_malformed_dump_rows_are_format_errors(
    tmp_path, column, token, kind, match
):
    """D-102: these raised AssertionError or cast to an int32 silently."""
    path = _edit_dump(tmp_path, 0, column, token, kind=kind)
    with pytest.raises(FormatError, match=rf"t\.dump frame 0: .*{match}"):
        list(iter_dump(path, TOPOLOGY, dt=0.01))


INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def _beyond_int32(excess, sign):
    """Return a value ``excess`` beyond the int32 range, on the side of ``sign``."""
    # The range is asymmetric: -2^31 is an int32, 2^31 is not (D-340).
    return 2.0**31 + excess if sign > 0 else -(2.0**31) - 1.0 - excess


@given(
    st.integers(0, TOPOLOGY.n_beads - 1),
    st.integers(3, 5),
    st.one_of(
        st.sampled_from([np.nan, np.inf, -np.inf]),
        st.builds(
            _beyond_int32,
            st.floats(min_value=0.0, max_value=1e300),
            st.sampled_from([1.0, -1.0]),
        ),
        st.builds(
            lambda n, f: n + f,
            st.integers(-(2**20), 2**20),
            st.floats(min_value=0.01, max_value=0.99),
        ),
    ),
)
@example(row=0, column=3, value=0.5)  # D-102 repro: read as image 0
def test_any_image_flag_that_is_no_int32_is_a_format_error(
    tmp_path_factory, row, column, value
):
    path = _edit_dump(tmp_path_factory.mktemp("dump"), row, column, repr(value))
    with pytest.raises(FormatError, match=r"frame 0: .*image flag"):
        list(iter_dump(path, TOPOLOGY, dt=0.01))


@given(
    st.integers(INT32_MIN, INT32_MAX),
    st.floats(min_value=0.0, max_value=1e300),
    st.sampled_from([1.0, -1.0]),
)
@example(flag=INT32_MIN, excess=0.0, sign=-1.0)  # D-340 repro: -2^31 drawn as bad
@example(flag=INT32_MAX, excess=0.0, sign=1.0)
def test_regression_D340_the_int32_minimum_is_a_valid_image_flag(
    tmp_path_factory, flag, excess, sign
):
    """D-340: the bad-flag strategy drew -2^31, a valid int32 the reader accepts."""
    path = _edit_dump(tmp_path_factory.mktemp("dump"), 0, 3, repr(float(flag)))
    (frame,) = list(iter_dump(path, TOPOLOGY, dt=0.01))
    assert flag in frame.images[:, 0]
    assert not INT32_MIN <= _beyond_int32(excess, sign) <= INT32_MAX


@given(
    st.integers(1, TOPOLOGY.n_beads),
    st.integers(3, 5),
    st.sampled_from(["nan", "inf", "-inf", "1e400"]),
)
@example(atom=1, column=3, token="nan")  # D-102 repro: AssertionError
def test_any_non_finite_position_in_a_data_file_is_a_format_error(
    tmp_path_factory, atom, column, token
):
    def edit(lines):
        return _set_word(lines, "Atoms # angle", TOPOLOGY.n_beads - atom, column, token)

    data = _edit_data(tmp_path_factory.mktemp("data"), edit, images=False)
    with pytest.raises(FormatError, match=rf"Atoms: .*atom {atom} .*not finite"):
        read_data(data)


def test_regression_D102_log_step_that_is_no_integer_is_a_format_error(tmp_path):
    """D-102: a step of nan was cast to an int silently."""
    log = tmp_path / "log.lammps"
    log.write_text("Step Temp\n0 1.5\nnan 1.4\nLoop time of 1\n")
    with pytest.raises(FormatError, match=r"log\.lammps: .*step.* not an integer"):
        read_log(log)


@pytest.mark.parametrize("which", ["data", "dump", "log"])
def test_regression_D102_non_utf8_bytes_are_format_errors(tmp_path, which):
    """D-102: these raised UnicodeDecodeError."""
    if which == "data":
        path = _write_data(tmp_path / "d.data", _frames(1)[0])
    elif which == "dump":
        path = _write_dump(tmp_path / "d.dump", _frames(2))
    else:
        path = tmp_path / "d.log"
        path.write_text("Step Temp\n0 1.5\nLoop time of 1\n")
    path.write_bytes(path.read_bytes().replace(b"1", b"\xff", 1))
    readers = {
        "data": lambda: read_data(path),
        "dump": lambda: list(iter_dump(path, TOPOLOGY, dt=0.01)),
        "log": lambda: read_log(path),
    }
    with pytest.raises(FormatError, match=rf"d\.{which}.*UTF-8"):
        readers[which]()
    if which == "dump":
        with pytest.raises(FormatError, match=r"d\.dump.*UTF-8"):
            dump_images_source(path)


# ============================================================
# LOGGING
# ============================================================


@pytest.mark.parametrize("count", [1, 3])
def test_conversion_logs_the_frames_it_wrote_at_info(tmp_path, caplog, count):
    frames = _frames(count)
    data = _write_data(tmp_path / "d.data", frames[0])
    dump = _write_dump(tmp_path / "t.dump", frames)
    caplog.set_level(logging.DEBUG, logger="polyequil")
    out = convert_lammps(data, dump, tmp_path / "t.h5", dt=0.01)
    (record,) = [r for r in caplog.records if r.name == "polyequil.io.lammps"]
    assert record.levelno == logging.INFO
    assert record.getMessage() == (
        f"converted {count} frames of {dump} into {out} "
        f"(image flags: {IMAGES_FROM_DUMP})"
    )
    assert read_header(out).n_frames == count
