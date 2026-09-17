"""RAM-only execution policy, bounded shared-memory work and resource preflight.

No swap management, process-affinity changes, hidden memmaps or spill paths.
A budget is a conservative allocation check, not an OS memory reservation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Callable

from .io_utils import FlySecError, finite_float

GIB = 1024**3


def cpu_capacity() -> int:
    """Physical cores within affinity, bounded by the current cgroup CPU quota."""
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(range(os.cpu_count() or 1))
    cores = set()
    try:
        for cpu in affinity:
            root = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
            cores.add((root.joinpath("physical_package_id").read_text().strip(),
                       root.joinpath("core_id").read_text().strip()))
        count = len(cores)
    except (OSError, ValueError):
        count = len(affinity)
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, max(1, math.ceil(int(quota) / int(period))))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, count)


def memory_status() -> dict:
    """Available host RAM, constrained by visible Linux cgroup limits when present."""
    total = available = swap = None
    try:
        fields = {line.split(':', 1)[0]: int(line.split()[1]) * 1024
                  for line in Path('/proc/meminfo').read_text().splitlines() if ':' in line}
        total, available, swap = fields['MemTotal'], fields['MemAvailable'], fields.get('SwapTotal', 0)
    except (OSError, ValueError, KeyError):
        try:
            import psutil  # Optional portable fallback, not needed on Linux.
            info = psutil.virtual_memory()
            total, available, swap = info.total, info.available, psutil.swap_memory().total
        except ImportError:
            try:
                total = os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
                available = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
            except (AttributeError, ValueError, OSError):
                pass
    limits = []
    # Check visible v2 root and the process's cgroup plus ancestors. Container
    # namespaces often expose the process group as the root itself.
    roots = {Path('/sys/fs/cgroup')}
    try:
        for line in Path('/proc/self/cgroup').read_text().splitlines():
            if line.startswith('0::'):
                child = Path('/sys/fs/cgroup') / line[3:].lstrip('/')
                if '..' not in child.parts:
                    roots.add(child)
                    roots.update(p for p in child.parents if str(p).startswith('/sys/fs/cgroup'))
    except OSError:
        pass
    for root in roots:
        try:
            limit = root.joinpath('memory.max').read_text().strip()
            if limit != 'max':
                maximum = int(limit)
                current = int(root.joinpath('memory.current').read_text())
                limits.append((maximum, max(0, maximum-current)))
        except (OSError, ValueError):
            pass
    try:
        root = Path('/sys/fs/cgroup/memory')
        maximum = int(root.joinpath('memory.limit_in_bytes').read_text())
        current = int(root.joinpath('memory.usage_in_bytes').read_text())
        if maximum < 2**60:
            limits.append((maximum, max(0, maximum-current)))
    except (OSError, ValueError):
        pass
    if limits:
        total = min([total] + [v[0] for v in limits]) if total else min(v[0] for v in limits)
        available = min([available] + [v[1] for v in limits]) if available is not None else min(v[1] for v in limits)
    return {'total_bytes': total, 'available_bytes': available, 'swap_total_bytes': swap,
            'cgroup_limited': bool(limits), 'swap_disabled_by_application': False}


def _count(value: int | None, name: str, default: int) -> int:
    if value is None:
        return default
    if type(value) is not int or not 1 <= value <= 512:
        raise FlySecError(f'{name} must be an integer in [1, 512]')
    return value


@dataclass(frozen=True)
class Runtime:
    workers: int
    threads: int
    memory_budget_gib: float | None = None

    @classmethod
    def create(cls, workers: int | None = None, threads: int | None = None,
               memory_budget_gib: float | None = None):
        capacity = cpu_capacity()
        threads = min(capacity, _count(threads, 'threads', capacity))
        workers = min(threads, _count(workers, 'workers', min(32, threads)))
        if memory_budget_gib is not None:
            memory_budget_gib = finite_float(memory_budget_gib, 'memory_budget_gib', .001, 65536)
        return cls(workers, threads, memory_budget_gib)

    def check(self, required_bytes: int, *, resident_bytes: int = 0, stage: str = 'allocation') -> dict:
        """Check total planned workload vs user budget, new bytes vs free RAM.

        resident_bytes belongs to this workload and is already allocated. Native
        libraries and other processes can allocate after this check; do not call
        this an enforced hard limit or a guarantee against OS swapping.
        """
        status = memory_status()
        if required_bytes < 0 or resident_bytes < 0:
            raise FlySecError('Memory sizes must be nonnegative')
        available = status['available_bytes']
        if available is None:
            raise FlySecError('Cannot determine available RAM; provide a platform with memory reporting (psutil on non-Linux)')
        safe_total = resident_bytes + int(.80 * available)
        requested = int(self.memory_budget_gib * GIB) if self.memory_budget_gib is not None else safe_total
        ceiling = min(requested, safe_total)
        if required_bytes > ceiling:
            raise FlySecError(
                f'RAM-only {stage} requires about {required_bytes/GIB:.3f} GiB; '
                f'effective budget is {ceiling/GIB:.3f} GiB. Reduce neurons, workers, '
                'batch size or sample fraction, or allocate more RAM. No disk fallback is permitted.')
        return {'stage': stage, 'estimated_peak_bytes': required_bytes, 'already_resident_bytes': resident_bytes,
                'effective_budget_bytes': ceiling, 'requested_budget_gib': self.memory_budget_gib,
                'workers': self.workers, 'native_threads': self.threads,
                'memory': status, 'storage': 'anonymous RAM; no disk-backed working arrays',
                'limitations': 'preflight estimate, not a reservation; OS and native-library allocation can vary'}


def parallel_batches(length: int, batch_size: int, workers: int,
                     function: Callable[[int, int], None]) -> None:
    """Bounded thread queue. A callback owns only its disjoint destination rows."""
    if batch_size < 1 or workers < 1 or length < 0:
        raise FlySecError('Invalid parallel batch dimensions')
    tasks = (length + batch_size - 1) // batch_size
    workers = min(workers, tasks)
    if workers <= 1:
        for start in range(0, length, batch_size):
            function(start, min(length, start + batch_size))
        return

    def run_shard(first, last):
        for batch in range(first, last):
            start = batch * batch_size
            function(start, min(length, start + batch_size))

    # Submit O(workers), not O(batches), futures. Each worker repeatedly touches
    # one contiguous region: better locality and no per-batch scheduler churn.
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='flysec-ram') as executor:
        futures = [executor.submit(run_shard, tasks * i // workers, tasks * (i + 1) // workers)
                   for i in range(workers)]
        try:
            for future in futures:
                future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise


def training_memory_plan(rows: int, all_array_bytes: int, neurons: int, *,
                         workers: int, batch_size: int, lightgbm: bool = False,
                         neural_batch_size: int | None = None, stream_neural: bool = False) -> dict:
    """Conservative named working allocations. Features/norms stay float64.

    The sum deliberately counts some non-overlapping lifetimes. Native LightGBM
    storage is estimated, not known in advance. No dtype truncation for speed.
    """
    from .ember_features import DIMENSION
    from .kernels import tile_rows
    tile = tile_rows(neurons, DIMENSION, neural_batch_size)
    normalized = rows * DIMENSION * 8
    neural = rows * 2 * neurons
    parts = {
        'source_numeric_arrays_and_metadata': all_array_bytes,
        'normalized_inputs_float64': normalized,
        'standardized_neural_features_float64': 0 if stream_neural else neural * 8,
        'labels_indices_scores_and_shuffle': rows * 128,
        'parallel_batch_workspace': workers * batch_size * DIMENSION * 32 + workers * tile * (DIMENSION * 8 + neurons * 48),
        'parallel_head_workspace': 2 * batch_size * (DIMENSION + 2*neurons) * 16,
        'fixed_overhead_reserve': 256 * 1024**2,
    }
    if lightgbm:
        parts['lightgbm_input_float32'] = rows * DIMENSION * 4
        parts['lightgbm_native_estimate'] = rows * DIMENSION * 12 + 512 * 1024**2
    total = math.ceil(sum(parts.values()) * 1.15)
    return {'components_bytes': parts, 'estimated_peak_bytes': total, 'safety_factor': 1.15,
            'rows': rows, 'neurons': neurons, 'feature_dimension': DIMENSION, 'neural_batch_size': tile,
            'stream_neural': stream_neural,
            'note': 'conservative allocation estimate, not measured peak RSS; LightGBM native memory is approximate'}
