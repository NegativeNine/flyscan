"""Cache-tiled, allocation-free sparse products for the static reservoir.

Only numerical kernels are JIT-compiled. No fast math, no disk compilation
cache, no nested native thread pool, no approximate or quantized arithmetic.
The NumPy/SciPy backend is the portable reference when Numba is unavailable.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.util
import math

import numpy as np

from .io_utils import FlySecError


def _csr_into(indptr, indices, data, x, out):
    for row in range(len(indptr) - 1):
        for sample in range(x.shape[1]):
            out[row, sample] = 0.0
        for edge in range(indptr[row], indptr[row + 1]):
            source, weight = indices[edge], data[edge]
            for sample in range(x.shape[1]):
                out[row, sample] += weight * x[source, sample]


def _update_into(activity, state, total, leak):
    for row in range(state.shape[0]):
        for sample in range(state.shape[1]):
            value = (1 - leak) * state[row, sample] + leak * activity[row, sample]
            state[row, sample] = value
            total[row, sample] += value


@lru_cache(maxsize=1)
def _compiled():
    from numba import njit
    return (njit(nogil=True, cache=False, fastmath=False)(_csr_into),
            njit(nogil=True, cache=False, fastmath=False)(_update_into))


def backend(requested: str = "auto") -> str:
    if requested not in {"auto", "numpy", "numba"}:
        raise FlySecError("kernel must be auto, numpy, or numba")
    present = importlib.util.find_spec("numba") is not None
    if requested == "numba" and not present:
        raise FlySecError('The numba kernel requires: pip install ".[speed]"')
    return ("numba" if present else "numpy") if requested == "auto" else requested


def tile_rows(neurons: int, features: int, requested: int | None = None) -> int:
    """Bound per-worker hot state, independently of the SGD batch size."""
    if requested is not None:
        if type(requested) is not int or not 8 <= requested <= 2048:
            raise FlySecError("neural_batch_size must be an integer in [8, 2048]")
        return requested
    # Four neuron-major float64 work arrays plus transposed input. A small
    # power-of-two tile helps avoid traversing tens of MiB per recurrence step.
    rows = max(16, min(128, (8 * 1024**2) // (8 * (4 * neurons + features))))
    return 2 ** int(math.log2(rows))


class Workspace:
    """One worker owns this workspace for its entire contiguous row shard."""
    def __init__(self, reservoir, capacity: int, selected_backend: str):
        self.reservoir = reservoir
        self.capacity = capacity
        self.backend = selected_backend
        n, d = reservoir.recurrent.shape[0], reservoir.input_map.shape[1]
        self.inputs = np.empty((d, capacity), dtype=np.float64)
        self.drive = np.empty((n, capacity), dtype=np.float64)
        self.state = np.empty_like(self.drive)
        self.total = np.empty_like(self.drive)
        self.activity = np.empty_like(self.drive)
        self.result = np.empty((capacity, 2 * n), dtype=np.float32)
        self.functions = _compiled() if selected_backend == "numba" else None

    def _product(self, matrix, x, out):
        if self.functions is None:
            out[:] = matrix.dot(x)
        else:
            self.functions[0](matrix.indptr, matrix.indices, matrix.data, x, out)

    def encode(self, normalized: np.ndarray) -> np.ndarray:
        count = len(normalized)
        if count > self.capacity:
            raise FlySecError("Reservoir tile exceeds its workspace")
        # Always use full-sized contiguous buffers, including the last partial
        # tile. Its unused lanes stay zero and cannot affect any other file.
        if count < self.capacity:
            self.inputs[:, count:].fill(0)
        self.inputs[:, :count] = normalized.T
        self._product(self.reservoir.input_map, self.inputs, self.drive)
        self.state.fill(0)
        self.total.fill(0)
        leak = self.reservoir.brain.leak
        for step in range(self.reservoir.steps):
            if step:
                self._product(self.reservoir.recurrent, self.state, self.activity)
                self.activity += self.drive
            else:
                np.copyto(self.activity, self.drive)
            np.tanh(self.activity, out=self.activity)
            if self.functions is None:
                self.activity *= leak
                self.state *= 1 - leak
                self.state += self.activity
                self.total += self.state
            else:
                self.functions[1](self.activity, self.state, self.total, leak)
        # Preserve the historical float32 readout boundary even when the
        # destination cache is float64. This is not a precision change.
        self.total /= self.reservoir.steps
        n = self.drive.shape[0]
        self.result[:count, :n] = self.total[:, :count].T
        self.result[:count, n:] = self.state[:, :count].T
        return self.result[:count]


def warmup(reservoir, selected_backend: str) -> None:
    """Compile before worker launch; no labels or held-out values are read."""
    if selected_backend == "numba":
        Workspace(reservoir, 8, selected_backend).encode(
            np.zeros((8, reservoir.input_map.shape[1]), dtype=np.float64))
