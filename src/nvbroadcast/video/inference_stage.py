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
import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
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


class _SerialWorker:
    """One daemon thread that runs submitted jobs in order.

    Used instead of ThreadPoolExecutor, whose non-daemon workers are joined
    when Python exits: a stalled inference job would then keep the process
    alive after Quit. These workers never delay process exit.
    """

    def __init__(self, name: str):
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._lock = threading.Lock()
        self._closed = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)

    def submit(self, fn: Callable, *args) -> Future:
        future: Future = Future()
        with self._lock:
            if self._closed:
                raise RuntimeError("inference stage worker is shut down")
            self._jobs.put((future, fn, args))
            if not self._thread.is_alive() and self._thread.ident is None:
                # Started with its first job, like ThreadPoolExecutor.
                self._thread.start()
        return future

    def _run(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            future, fn, args = job
            if not future.set_running_or_notify_cancel():
                continue
            try:
                result = fn(*args)
            except BaseException as exc:  # delivered to the waiting caller
                future.set_exception(exc)
            else:
                future.set_result(result)

    @property
    def thread(self) -> threading.Thread:
        return self._thread

    def shutdown(self, wait: bool = True) -> None:
        """Stop after the queued jobs; never cancels them."""
        with self._lock:
            if not self._closed:
                self._closed = True
                self._jobs.put(None)
        if (wait and self._thread.ident is not None
                and threading.current_thread() is not self._thread):
            self._thread.join()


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
        self._executors: list[_SerialWorker] | None = None
        self._pending: deque[_Pending] = deque()
        # Discarded frames whose stage jobs are still running. New frames
        # wait for them (by being skipped, never by blocking) so a stalled
        # worker cannot build a backlog.
        self._abandoned: list[Future] = []
        # Callbacks waiting for every discarded job to finish (matte resets,
        # the async-worker handoff). No frame is queued until they have run.
        self._deferred: list[Callable[[], None]] = []
        self._running_deferred = False
        # Set by shutdown(); no frame is queued afterwards.
        self._closed = False

    @property
    def depth(self) -> int:
        """Frames in flight once the pipeline is full."""
        return len(self._stages)

    def _ensure_executors(self) -> list[_SerialWorker]:
        if self._executors is None:
            self._executors = [
                _SerialWorker(f"nvb-infer-stage{index}")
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

    def _expired(self, pending: _Pending, now: float) -> bool:
        return now - pending.submitted > self.MAX_PENDING_AGE_S

    def _drop_expired_locked(self, now: float) -> None:
        """Discard queued frames that are past their age budget.

        Frames are queued in submission order, so expired frames are always
        at the front. A finished one is simply dropped; an unfinished one
        means a stage is stalled, and every queued frame is discarded.
        """
        while self._pending and self._expired(self._pending[0], now):
            if not self._pending[0].future.done():
                self._abandon_locked()
                return
            self._pending.popleft()

    def _busy_locked(self) -> bool:
        """Whether a discarded job or a deferred callback is still pending."""
        self._abandoned = [f for f in self._abandoned if not f.done()]
        return bool(self._abandoned or self._deferred or self._running_deferred)

    def advance(self, frame, width: int, height: int,
                source: Any = None) -> StagedFrame | None:
        """Queue ``frame`` and return the oldest frame once ``depth`` are queued.

        Returns None while the pipeline (re)fills: on the first frames, after
        a size or capture-generation change, when the oldest frame is past its
        age budget, and while discarded jobs or deferred callbacks are still
        pending. The returned frame carries its own ``source`` and is never
        older than MAX_PENDING_AGE_S when this returns; the wait for it is
        bounded by that budget. Exceptions from a stage propagate to the
        caller for the frame that raised them, matching the serial path.
        """
        with self._lock:
            newest = self._pending[-1] if self._pending else None
            if newest is not None and (
                (newest.width, newest.height) != (width, height)
                or _generation(newest.source) != _generation(source)
            ):
                # Never surface a frame from another size or capture.
                # Stage executors stay ordered, so the discarded jobs still
                # finish before any newer frame touches the matte history.
                self._abandon_locked()
            self._drop_expired_locked(time.monotonic())
            if self._closed or self._busy_locked():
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
            if remaining <= 0:
                raise FutureTimeout
            prepared = oldest.future.result(timeout=remaining)
        except FutureTimeout:
            with self._lock:
                if not oldest.future.done():
                    self._abandoned.append(oldest.future)
                    self._abandon_locked()
            return None
        if self._expired(oldest, time.monotonic()):
            # Finished, but only after its budget ran out.
            return None
        return StagedFrame(oldest.frame, prepared, oldest.width, oldest.height,
                           oldest.source)

    @property
    def active(self) -> bool:
        """Whether any frame, discarded job or deferred callback is pending."""
        with self._lock:
            return bool(self._pending) or self._busy_locked()

    @property
    def idle(self) -> bool:
        """No stage job or deferred callback can run alongside the caller."""
        return not self.active

    def drain(self, timeout: float | None = None) -> bool:
        """Discard every in-flight frame and wait (bounded) for its jobs.

        Waits at most ``timeout`` seconds (DRAIN_TIMEOUT_S by default) and
        returns False if a job was still running then. Unfinished jobs stay
        tracked: ``advance`` keeps returning None and ``run_when_idle``
        defers its callback until they finish.
        """
        with self._lock:
            self._abandon_locked()
            futures = list(self._abandoned)
        deadline = time.monotonic() + (self.DRAIN_TIMEOUT_S if timeout is None else timeout)
        for future in futures:
            try:
                future.result(timeout=max(0.0, deadline - time.monotonic()))
            except FutureTimeout:
                break
            except Exception:
                pass
        with self._lock:
            self._abandoned = [f for f in self._abandoned if not f.done()]
            return not self._abandoned

    def retire(self) -> bool:
        """Discard queued frames without waiting; return whether idle.

        For the capture thread: unfinished jobs stay tracked, so a later
        ``advance`` or ``retire`` notices when they finish.
        """
        with self._lock:
            self._abandon_locked()
            return not self._busy_locked()

    def run_when_idle(self, callback: Callable[[], None]) -> bool:
        """Run ``callback`` once no stage job is running.

        Discards queued frames first. Admission stays closed from the start
        of ``callback`` until it returns: ``advance`` queues nothing and
        ``idle`` stays False. Runs ``callback`` now and returns True when
        every job has finished. Otherwise returns False and runs it on the
        worker thread that finishes the last discarded job.
        """
        with self._lock:
            self._abandon_locked()
            if not self._busy_locked():
                run_now = True
                self._running_deferred = True
            else:
                run_now = False
                self._deferred.append(callback)
                futures = list(self._abandoned)
        if run_now:
            try:
                callback()
            finally:
                with self._lock:
                    self._running_deferred = False
            # Callbacks deferred by other threads meanwhile.
            self._run_deferred()
            return True
        for future in futures:
            future.add_done_callback(self._run_deferred)
        # The jobs may all have finished before the callbacks were attached.
        self._run_deferred()
        return False

    def _run_deferred(self, _future: Future | None = None) -> None:
        while True:
            with self._lock:
                self._abandoned = [f for f in self._abandoned if not f.done()]
                if self._abandoned or self._running_deferred or not self._deferred:
                    return
                callbacks, self._deferred = self._deferred, []
                self._running_deferred = True
            try:
                for callback in callbacks:
                    try:
                        callback()
                    except Exception as exc:  # keep later callbacks running
                        print(f"[NV Broadcast] deferred stage reset failed: {exc}",
                              flush=True)
            finally:
                with self._lock:
                    self._running_deferred = False

    def shutdown(self, then: Callable[[], None] | None = None) -> bool:
        """Close the stage without waiting past the drain budget.

        Admission closes for good, and in-flight jobs get at most
        DRAIN_TIMEOUT_S to finish. If they did, the workers are released and
        ``then`` runs now; returns True. Otherwise returns False at once: the
        stalled job keeps its worker and everything it uses, and the workers
        are released and ``then`` runs (for example the effects cleanup) on
        that worker when the job finishes. Queued stage jobs are not
        cancelled, so a later stage never sees a cancelled predecessor.
        The workers are daemon threads and never keep the process alive.
        """
        with self._lock:
            self._closed = True
        self.drain()
        with self._lock:
            executors, self._executors = self._executors, None

        def release() -> None:
            for executor in executors or ():
                executor.shutdown(wait=False)
            if then is not None:
                then()

        if self.run_when_idle(release):
            return True
        # No new work can be submitted; queued jobs still run to completion.
        for executor in executors or ():
            executor.shutdown(wait=False)
        return False
