"""Live progress of the running processing jobs, for the progress bar.

Kept in memory, not in the database: it changes many times a second during
the GPU work, and SQLite's write lock must never be held through that
(docs/DEV_NOTES.md). The jobs run in this one API process (job_runner), so
memory is where they all are. A finished step's timing is in the job's steps
(processing_service.mark_step_complete); this is only the step under way.

The services a pipeline calls report without knowing about jobs:

    with progress.part(0.0, 0.25, "Placing the photos on the map"):
        for i, frame in enumerate(frames, 1):
            ...
            progress.report(i, len(frames), "photos")

Parts nest (a part of a part), and outside a tracked job - tests, scripts -
every call is a no-op.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from contextlib import contextmanager

# job id -> {"step": key, "fraction": 0..1 of that step, "detail": text}
_live: dict[str, dict] = {}
_local = threading.local()


def _job() -> str | None:
    return getattr(_local, "job_id", None)


@contextmanager
def tracking(job_id: str, step: str | None) -> Iterator[None]:
    """Reports made on this thread go to job_id while the block runs."""
    _local.job_id = job_id
    _local.parts = [(0.0, 1.0, None)]
    _live[job_id] = {"step": step, "fraction": 0.0, "detail": None}
    try:
        yield
    finally:
        _local.job_id = None
        _live.pop(job_id, None)


def step_started(job_id: str, step: str | None) -> None:
    """The tracked job moved on to `step`: its progress starts from nothing."""
    if _job() != job_id:
        return
    _local.parts = [(0.0, 1.0, None)]
    _live[job_id] = {"step": step, "fraction": 0.0, "detail": None}


@contextmanager
def part(lo: float, hi: float, label: str | None = None) -> Iterator[None]:
    """The work inside is [lo, hi] of the enclosing part (the whole step at
    first), described by `label` ("Drawing the map tiles")."""
    job_id = _job()
    if job_id is None:
        yield
        return
    plo, phi, plabel = _local.parts[-1]
    span = (plo + (phi - plo) * lo, plo + (phi - plo) * hi, label or plabel)
    _local.parts.append(span)
    _set(job_id, span[0], span[2])
    try:
        yield
    finally:
        _local.parts.pop()
        _set(job_id, span[1], None)


def report(done: int, total: int, unit: str = "") -> None:
    """`done` of `total` units of the current part are finished."""
    job_id = _job()
    if job_id is None or total <= 0:
        return
    lo, hi, label = _local.parts[-1]
    count = f"{min(done, total):,} of {total:,} {unit}".strip()
    _set(job_id, lo + (hi - lo) * min(done, total) / total, f"{label} - {count}" if label else count)


def at(fraction: float, detail: str | None = None) -> None:
    """The current part is `fraction` done (for work counted in stages)."""
    job_id = _job()
    if job_id is None:
        return
    lo, hi, label = _local.parts[-1]
    _set(job_id, lo + (hi - lo) * max(0.0, min(1.0, fraction)), detail or label)


def _set(job_id: str, fraction: float, detail: str | None) -> None:
    live = _live.get(job_id)
    if live is None:
        return
    live["fraction"] = max(live["fraction"], min(1.0, fraction))  # never backwards within a step
    if detail is not None:
        live["detail"] = detail


def snapshot(job_id: str, step: str | None) -> dict | None:
    """{"fraction", "detail"} of the step under way, if it is `step`."""
    live = _live.get(job_id)
    if live is None or live["step"] != step:
        return None
    return {"fraction": live["fraction"], "detail": live["detail"]}
