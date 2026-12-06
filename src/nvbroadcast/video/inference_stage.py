# NVIDIA Broadcast for Linux
# Copyright (c) 2026 doczeus (https://github.com/Hkshoonya)
# Licensed under GPL-3.0-or-later - see LICENSE file
#
"""Overlap matte inference for later frames with compositing earlier ones.

Inline inference (max_quality/balanced and fused CUDA Fast replace) pairs
every composite with the matte inferred for that same camera frame, which
keeps replaced-background edges from trailing motion. Done serially, one
frame costs inference + matte refinement + compositing, and the capture
thread drops every camera frame that arrives meanwhile.

This module runs that per-frame work as a chain of stages, one worker
thread each (for example model inference -> alpha refinement -> replacement
matte), while the capture thread composites the oldest finished frame.
Every stage still processes frames strictly in order and keeps its own
history, and each composite uses its own frame's matte, so rendered frames
match the serial path. Output trails capture by one frame per stage in
exchange for throughput bounded by the slowest stage instead of their sum.

Each queued frame keeps the caller's ``source`` token (capture timestamp and
capture generation), so a delayed result is always delivered with its own
frame's identity, never with the newer capture that happened to collect it.
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Callable, NamedTuple, Sequence


class StagedFrame(NamedTuple):
    """A frame whose stages have all finished."""

    frame: Any
    prepared: Any
    width: int
    height: int
    source: Any = None


class _Pending(NamedTuple):
    frame: Any
    width: int
    height: int
    source: Any
    future: Future
    submitted: float


def _generation(source) -> Any:
    return getattr(source, "capture_generation", None)


class StageStats:
    """Opt-in per-stage timing log (NVBROADCAST_STAGE_STATS=1), every 5 s."""

    INTERVAL_S = 5.0

    def __init__(self, enabled: bool | None = None):
        if enabled is None:
            enabled = os.getenv("NVBROADCAST_STAGE_STATS") == "1"
        self.enabled = enabled
        self._lock = threading.Lock()
        self._totals: dict[str, list[float]] = {}
        self._since = time.monotonic()

    def record(self, name: str, seconds: float) -> None:
        if not self.enabled:
            return
        with self._lock:
            entry = self._totals.setdefault(name, [0.0, 0, 0.0])
            entry[0] += seconds
            entry[1] += 1
            entry[2] = max(entry[2], seconds)
            now = time.monotonic()
            if now - self._since < self.INTERVAL_S:
                return
            parts = [
                f"{key}={total / count * 1000:.1f}ms(max {peak * 1000:.0f})"
                for key, (total, count, peak) in self._totals.items() if count
            ]
            frames = max((count for _t, count, _p in self._totals.values()), default=0)
            fps = frames / (now - self._since)
            self._totals = {}
            self._since = now
        print(f"[NV Broadcast] stage stats {fps:.1f}/s " + " ".join(parts), flush=True)


class PipelinedInferenceStage:
    """Chain of single-worker stages with one frame in flight per stage."""

    # A frame is only delivered within this age, measured from its own
    # submission. Waiting for it never exceeds the remaining budget; a frame
    # that misses it belongs to a stalled worker and is discarded.
    MAX_PENDING_AGE_S = 0.5
    # Bound for synchronous drains at capture start/stop and policy changes.
    DRAIN_TIMEOUT_S = 2.0

    def __init__(self, first: Callable[[Any, int, int], Any],
                 *rest: Callable[[Any], Any]):
        self._stages: Sequence[Callable] = (first, *rest)
        self.stats = StageStats()
        self._lock = threading.Lock()
        self._executors: list[ThreadPoolExecutor] | None = None
        self._pending: deque[_Pending] = deque()
        # Discarded frames whose stage jobs are still running. New frames
        # wait for them (by being skipped, never by blocking) so a stalled
        # worker cannot build a backlog.
        self._abandoned: list[Future] = []

    @property
    def depth(self) -> int:
        """Frames in flight once the pipeline is full."""
        return len(self._stages)

    def _ensure_executors(self) -> list[ThreadPoolExecutor]:
        if self._executors is None:
            self._executors = [
                ThreadPoolExecutor(max_workers=1,
                                   thread_name_prefix=f"nvb-infer-stage{index}")
                for index in range(len(self._stages))
            ]
        return self._executors

    def _timed(self, index: int, stage: Callable, *args):
        if not self.stats.enabled:
            return stage(*args)
        start = time.perf_counter()
        try:
            return stage(*args)
        finally:
            self.stats.record(f"stage{index}", time.perf_counter() - start)

    def _submit(self, frame, width: int, height: int) -> Future:
        executors = self._ensure_executors()
        future = executors[0].submit(self._timed, 0, self._stages[0], frame, width, height)
        for index, (executor, stage) in enumerate(
                zip(executors[1:], self._stages[1:]), start=1):
            # Each worker waits on its predecessor's result for this frame;
            # single-worker executors keep every stage in frame order.
            future = executor.submit(
                lambda previous=future, stage=stage, index=index:
                    self._timed(index, stage, previous.result()))
        return future

    def _abandon_locked(self) -> None:
        """Discard every queued frame without waiting for its jobs."""
        self._abandoned.extend(pending.future for pending in self._pending)
        self._pending.clear()

    def advance(self, frame, width: int, height: int,
                source: Any = None) -> StagedFrame | None:
        """Queue ``frame`` and return the oldest frame once ``depth`` are queued.

        Returns None while the pipeline (re)fills: on the first frames, after
        a size or capture-generation change, after a stale or late frame, and
        while discarded jobs are still finishing. The returned frame carries
        its own ``source``. The wait for it is bounded by its remaining age
        budget. Exceptions from a stage propagate to the caller for the frame
        that raised them, matching the serial path.
        """
        with self._lock:
            newest = self._pending[-1] if self._pending else None
            if newest is not None and (
                (newest.width, newest.height) != (width, height)
                or _generation(newest.source) != _generation(source)
                or time.monotonic() - newest.submitted > self.MAX_PENDING_AGE_S
            ):
                # Never surface a frame from another size or capture.
                # Stage executors stay ordered, so the discarded jobs still
                # finish before any newer frame touches the matte history.
                self._abandon_locked()
            self._abandoned = [f for f in self._abandoned if not f.done()]
            if self._abandoned:
                return None
            future = self._submit(frame, width, height)
            self._pending.append(
                _Pending(frame, width, height, source, future, time.monotonic()))
            oldest = (self._pending.popleft()
                      if len(self._pending) > self.depth else None)
        if oldest is None:
            return None
        remaining = oldest.submitted + self.MAX_PENDING_AGE_S - time.monotonic()
        try:
            prepared = oldest.future.result(timeout=max(0.0, remaining))
        except FutureTimeout:
            with self._lock:
                self._abandoned.append(oldest.future)
                self._abandon_locked()
            return None
        return StagedFrame(oldest.frame, prepared, oldest.width, oldest.height,
                           oldest.source)

    @property
    def active(self) -> bool:
        with self._lock:
            return bool(self._pending or self._abandoned)

    def drain(self, timeout: float | None = None) -> bool:
        """Discard every in-flight frame and wait for its jobs to finish.

        Used before matte state is reset (capture start/stop, switching to
        the async worker), so no stage job runs alongside the reset. Waits at
        most ``timeout`` seconds (DRAIN_TIMEOUT_S by default); returns False
        if a job was still running then.
        """
        with self._lock:
            self._abandon_locked()
            futures, self._abandoned = self._abandoned, []
        deadline = time.monotonic() + (self.DRAIN_TIMEOUT_S if timeout is None else timeout)
        unfinished = []
        for future in futures:
            try:
                future.result(timeout=max(0.0, deadline - time.monotonic()))
            except FutureTimeout:
                unfinished.append(future)
            except Exception:
                pass
        if unfinished:
            with self._lock:
                self._abandoned.extend(unfinished)
        return not unfinished

    def shutdown(self) -> None:
        self.drain()
        with self._lock:
            executors, self._executors = self._executors, None
        for executor in executors or ():
            executor.shutdown(wait=True, cancel_futures=True)
