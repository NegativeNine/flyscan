"""Bounded CPU-parallel JSON validation/vectorization, with RAM-only IPC.

The parent owns byte snapshots and consumes results in source order. Worker
processes see bounded byte chunks, not the accumulated corpus or file paths to
open. They never publish files, start native kernels, or change the split.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import io
import multiprocessing
from pathlib import Path

import numpy as np

from . import ember_features as features
from .io_utils import FlySecError, parse_json
from .runtime import cpu_capacity

CHUNK_ROWS = 256
CHUNK_BYTES = 4 * 1024**2
PARALLEL_MIN_BYTES = 2 * 1024**2
WORKER_RESERVE_BYTES = 256 * 1024**2


def _chunks(path, payload):
    source = io.BytesIO(payload)
    stream = gzip.GzipFile(fileobj=source) if Path(path).suffix == '.gz' else source
    with stream:
        rows, size, number = [], 0, 0
        while line := stream.readline(features.MAX_LINE_BYTES + 1):
            number += 1
            if len(line) > features.MAX_LINE_BYTES:
                raise FlySecError(f"Oversized EMBER2024 line: {Path(path).name}:{number}")
            if not line.strip():
                continue
            if rows and (len(rows) >= CHUNK_ROWS or size + len(line) > CHUNK_BYTES):
                yield rows
                rows, size = [], 0
            rows.append((number, line))
            size += len(line)
        if rows:
            yield rows


def _worker_init():
    from threadpoolctl import threadpool_limits
    global _native_limit
    _native_limit = threadpool_limits(limits=1)


def _decode(args):
    rows, fields, split, seed_bytes, limit, scoring = args
    metadata, vectors = [], []
    for number, line in rows:
        try:
            record = features.mapping(parse_json(line.decode('utf-8')), 'record')
            sha = features.sample_sha(record)
            selected = scoring or (type(record.get('label')) is int and record['label'] in (0, 1)
                                   and (split == 'challenge' or int.from_bytes(
                                       hashlib.sha256(seed_bytes + sha).digest()[:8], 'big') < limit))
            index = None
            if selected:
                index = len(vectors)
                vectors.append(features.vectorize(record))
            metadata.append((number, {key: record[key] for key in fields if key in record}, index))
        except (FlySecError, UnicodeError) as exc:
            raise FlySecError(f"Feature record at line {number}: {exc}") from exc
    result = np.stack(vectors) if vectors else np.empty((0, features.DIMENSION), np.float32)
    return metadata, result


class RawDecoder:
    """Lazy spawn pool. Tiny fixtures avoid process-startup overhead entirely."""
    def __init__(self, workers=None):
        if workers is not None and (type(workers) is not int or not 1 <= workers <= 32):
            raise FlySecError('ingest_workers must be an integer in [1, 32]')
        self.workers = min(cpu_capacity(), workers if workers is not None else 8)
        self.pool = None
        self.closed = False

    def reserve(self, payload_size):
        return self.workers * WORKER_RESERVE_BYTES if self.workers > 1 and (
            self.pool is not None or payload_size >= PARALLEL_MIN_BYTES) else 0

    def records(self, path, payload, *, fields, split='train', seed_bytes=b'\x00'*4,
                limit=2**64, scoring=False):
        if self.closed:
            raise FlySecError('Raw decoder is closed')
        parallel = self.workers > 1 and len(payload) >= PARALLEL_MIN_BYTES
        if parallel and self.pool is None:
            self.pool = ProcessPoolExecutor(max_workers=self.workers,
                                            mp_context=multiprocessing.get_context('spawn'), initializer=_worker_init)
        jobs = ((chunk, fields, split, seed_bytes, limit, scoring) for chunk in _chunks(path, payload))
        def unpack(result):
            metadata, vectors = result
            for number, record, index in metadata:
                yield number, record, None if index is None else vectors[index]
        if not parallel:
            for args in jobs:
                yield from unpack(_decode(args))
            return
        pending = deque()
        try:
            for args in jobs:
                pending.append(self.pool.submit(_decode, args))
                if len(pending) >= self.workers * 2:
                    yield from unpack(pending.popleft().result())
            while pending:
                yield from unpack(pending.popleft().result())
        except BaseException:
            for future in pending:
                future.cancel()
            raise

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
