"""Deliver segmentation and flattening callbacks on the Tk thread."""

from __future__ import annotations

from collections.abc import Callable
import queue
import threading

from aidas.utils.worker_polling import WorkerCompletionGuard


class WorkerDispatchMixin:
    """Own one worker queue at a time and ignore messages from superseded runs."""

    _WORKER_POLL_MS = 50
    _WORKER_BATCH_SIZE = 200
    _ALLOW_POOL_WORKERS = False

    def _start_worker_dispatch(
        self, worker: threading.Thread, on_missing: Callable[[], None],
    ) -> None:
        self._stop_worker_dispatch()
        self._worker_ui_events = queue.Queue()
        self._worker_ui_completion = WorkerCompletionGuard(worker)
        self._worker_ui_missing = on_missing
        self._worker_ui_completed = False
        self._worker_ui_dispatch = (worker, self._worker_ui_events)
        self._worker_ui_poll_after_id = self.after(self._WORKER_POLL_MS, self._poll_worker_dispatch)

    def _post_worker_ui(self, callback: Callable[[], None], *, terminal: bool = False) -> None:
        if self.__dict__.get("_closing", False):
            return
        current = threading.current_thread()
        if current is threading.main_thread():
            callback()
            return
        # Capture both the owner and its queue together. A concurrent restart
        # must never redirect a late message to the next run.
        dispatch = self.__dict__.get("_worker_ui_dispatch")
        if dispatch is not None and (
            current is dispatch[0]
            or (self._ALLOW_POOL_WORKERS and getattr(current, "_aidas_worker_ui_dispatch", None) is dispatch)
        ):
            dispatch[1].put((callback, terminal))

    def _poll_worker_dispatch(self) -> None:
        self._worker_ui_poll_after_id = None
        events = self.__dict__.get("_worker_ui_events")
        if events is None or self.__dict__.get("_closing", False):
            return
        generation = self._worker_ui_generation
        empty = False
        try:
            for _ in range(self._WORKER_BATCH_SIZE):
                try:
                    callback, terminal = events.get_nowait()
                except queue.Empty:
                    empty = True
                    break
                if terminal:
                    if self._worker_ui_completed:
                        continue
                    self._worker_ui_completed = True
                    # The fallback can hold a copy of the original image.
                    self._worker_ui_missing = None
                callback()
                if generation != self._worker_ui_generation:
                    return
        finally:
            # A callback may close the view or start another run.
            if not self.__dict__.get("_closing", False) and generation == self._worker_ui_generation:
                if empty and not self._worker_ui_completed and self._worker_ui_completion.missing_result():
                    self._worker_ui_completed = True
                    missing, self._worker_ui_missing = self._worker_ui_missing, None
                    missing()
                if (generation == self._worker_ui_generation
                        and (not self._worker_ui_completed or not events.empty())):
                    self._worker_ui_poll_after_id = self.after(self._WORKER_POLL_MS, self._poll_worker_dispatch)

    def _stop_worker_dispatch(self) -> None:
        self._worker_ui_generation = self.__dict__.get("_worker_ui_generation", 0) + 1
        pending = self.__dict__.get("_worker_ui_poll_after_id")
        self._worker_ui_poll_after_id = None
        if pending is not None:
            self.after_cancel(pending)
        # Detach without draining a queue that a producer may still be filling.
        self._worker_ui_dispatch = None
        self._worker_ui_events = None
        self._worker_ui_missing = None
        self._worker_ui_completion = None
