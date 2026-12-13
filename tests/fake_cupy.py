"""A NumPy-backed stand-in for CuPy, to drive the device code path without a GPU.

``make_fake_cupy()`` returns a module object that is put in ``sys.modules`` as
``cupy``. Its arrays (:class:`DeviceArray`) hold NumPy data but behave like CuPy
arrays where it matters for testing the generic path: NumPy functions and
ufuncs refuse them, implicit conversion to a host array raises, a host array
inside a device expression raises, and the only way back to the host is
``.get()`` or ``asnumpy``. The arithmetic is NumPy's, so on the same inputs the
stand-in must reproduce the NumPy backend bit for bit. Every namespace call is
recorded in ``module.calls``.

Andrea Aude
12/2026
"""

# ============================================================
# IMPORTS
# ============================================================

# ----- standard library -----
import operator
import types
from collections.abc import Callable
from typing import Any

# ----- third party -----
import numpy as np

# ============================================================
# TYPES
# ============================================================


class DeviceArray:
    """NumPy data that NumPy itself refuses to touch, like a CuPy array."""

    __array_ufunc__ = None  # numpy ufuncs raise TypeError and defer operators

    def __init__(self, data: np.ndarray, calls: list[str]) -> None:
        self._data = data
        self._calls = calls  # the owning module's call record

    def _new(self, data: Any) -> "DeviceArray":
        return DeviceArray(np.asarray(data), self._calls)

    def __array__(self, *args: Any, **kwargs: Any) -> np.ndarray:
        raise TypeError("implicit conversion of a device array to a host array")

    def __array_function__(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("a numpy function was called on a device array")

    def get(self) -> np.ndarray:
        """Return a host copy, as ``cupy.ndarray.get`` does; recorded as ``get``."""
        self._calls.append("get")
        return self._data.copy()

    @property
    def shape(self) -> tuple[int, ...]:
        return self._data.shape

    @property
    def ndim(self) -> int:
        return self._data.ndim

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._data.dtype

    @property
    def T(self) -> "DeviceArray":
        return self._new(self._data.T)

    @property
    def real(self) -> "DeviceArray":
        return self._new(self._data.real)

    @property
    def imag(self) -> "DeviceArray":
        return self._new(self._data.imag)

    def __getitem__(self, key: Any) -> "DeviceArray":
        return self._new(self._data[_index(key)])

    def __setitem__(self, key: Any, value: Any) -> None:
        self._data[_index(key)] = _operand(value)

    def __neg__(self) -> "DeviceArray":
        return self._new(-self._data)


def _binary(op: Callable[[Any, Any], Any], swap: bool = False) -> Callable[..., Any]:
    """Return a dunder that applies ``op`` on the data of device operands only."""

    def method(self: DeviceArray, other: Any) -> DeviceArray:
        a, b = (_operand(other), self._data) if swap else (self._data, _operand(other))
        return self._new(op(a, b))

    return method


def _inplace(op: Callable[[Any, Any], Any]) -> Callable[..., Any]:
    """Return an in-place dunder that writes into the device data."""

    def method(self: DeviceArray, other: Any) -> DeviceArray:
        self._data = op(self._data, _operand(other))
        return self

    return method


for _name, _op in {
    "add": operator.add,
    "sub": operator.sub,
    "mul": operator.mul,
    "truediv": operator.truediv,
    "pow": operator.pow,
    "matmul": operator.matmul,
}.items():
    setattr(DeviceArray, f"__{_name}__", _binary(_op))
    setattr(DeviceArray, f"__r{_name}__", _binary(_op, swap=True))
    setattr(DeviceArray, f"__i{_name}__", _inplace(getattr(operator, f"i{_name}")))

# ============================================================
# PUBLIC API
# ============================================================


class OutOfMemoryError(MemoryError):
    """Stands in for ``cupy.cuda.memory.OutOfMemoryError``."""


def make_fake_cupy(
    device_count: int = 1,
    device_error: Exception | None = None,
    failing_call: str | None = None,
) -> types.ModuleType:
    """Return a stand-in ``cupy`` module with ``device_count`` fake devices.

    With ``device_error`` the device query raises it, as CuPy does on a machine
    without a CUDA driver. With ``failing_call`` that namespace function raises
    :class:`OutOfMemoryError`, as a device can after the availability check.
    ``module.calls`` records every namespace call and every ``get``.
    """
    module = types.ModuleType("cupy")
    calls: list[str] = []

    def recorded(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            if name == failing_call:
                raise OutOfMemoryError(f"out of memory in {name}")
            raw_args = [_operand(a, host_ok=name == "asarray") for a in args]
            data = np.array(function(*raw_args, **kwargs), copy=True)
            return DeviceArray(data, calls)

        return call

    for name in ("asarray", "exp", "outer", "arange", "zeros", "empty"):
        setattr(module, name, recorded(name, getattr(np, name)))

    def device_count_query() -> int:
        if device_error is not None:
            raise device_error
        return device_count

    runtime = types.SimpleNamespace(getDeviceCount=device_count_query)
    module.cuda = types.SimpleNamespace(runtime=runtime)  # type: ignore[attr-defined]
    module.asnumpy = lambda array: array.get()  # type: ignore[attr-defined]
    module.calls = calls  # type: ignore[attr-defined]
    module.ndarray = DeviceArray  # type: ignore[attr-defined]
    return module


# ============================================================
# PRIVATE HELPERS
# ============================================================


def _operand(value: Any, *, host_ok: bool = False) -> Any:
    """Return the data of a device operand; refuse host arrays unless copying in."""
    if isinstance(value, DeviceArray):
        return value._data
    if isinstance(value, np.ndarray) and not host_ok:
        raise TypeError("a host array was used in a device expression")
    return value


def _index(key: Any) -> Any:
    """Translate an index of ints, slices, and device arrays to NumPy data."""
    parts = key if isinstance(key, tuple) else (key,)
    translated = tuple(
        p._data if isinstance(p, DeviceArray) else _scalar_index(p) for p in parts
    )
    return translated if isinstance(key, tuple) else translated[0]


def _scalar_index(part: Any) -> Any:
    if isinstance(part, np.ndarray):
        raise TypeError("a host array was used to index a device array")
    return part
