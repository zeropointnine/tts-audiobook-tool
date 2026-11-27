from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, ClassVar

from textual.app import ComposeResult
from textual.binding import Binding, BindingType
from textual.css.query import NoMatches

from tts_audiobook_tool import ask, util
from tts_audiobook_tool.app_support.system_sleep import SystemSleepLock
from tts_audiobook_tool.generation_events import GenerationPhase
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.model_worker_protocol import (
    ModelWorkerEvent,
    RealTimePlaybackFinished,
    RealTimePlaybackTerminalStatus,
    RealTimePlaybackUpdate,
    WorkerExited,
)
from tts_audiobook_tool.real_time_playback_events import (
    RealTimePlaybackAwaitingContinue,
    RealTimePlaybackBuffer,
    RealTimePlaybackProgress,
    RealTimePlaybackSegmentText,
    RealTimePlaybackStarted,
)
from tts_audiobook_tool.constants import APP_SAMPLE_RATE
from tts_audiobook_tool.textual.real_time_playback_header import (
    PromptMode,
    RealTimePlaybackHeader,
    RealTimePlaybackSourceText,
    RealTimePlaybackWaveform,
)
from tts_audiobook_tool.textual.worker_app import (
    FINAL_OUTPUT_SETTLE_SECONDS,
    WorkerTextualApp,
    session_failure_result,
    worker_app_css,
)
from tts_audiobook_tool.worker_reset import HardResetCause, HardResetRequest

if TYPE_CHECKING:
    from tts_audiobook_tool.app_types.phrase import PhraseGroup
    from tts_audiobook_tool.state import State


@dataclass(frozen=True)
class RealTimePlaybackModalResult:
    status: RealTimePlaybackTerminalStatus
    message: str = ""
    hard_reset_cause: HardResetCause | None = None

    @property
    def completed(self) -> bool:
        return self.status == RealTimePlaybackTerminalStatus.COMPLETED


_TERMINAL_LABELS: dict[RealTimePlaybackTerminalStatus, str] = {
    RealTimePlaybackTerminalStatus.COMPLETED: "Realtime playback completed",
    RealTimePlaybackTerminalStatus.CANCELLED: "Realtime playback cancelled",
    RealTimePlaybackTerminalStatus.ABORTED: "Realtime playback stopped",
    RealTimePlaybackTerminalStatus.FAILED: "Realtime playback failed",
    RealTimePlaybackTerminalStatus.WORKER_RESET: "Realtime playback stopped; model hard-reset"
}


class RealTimePlaybackApp(WorkerTextualApp[RealTimePlaybackModalResult]):
    """Full-screen realtime playback session: header, divider, waveform and
    source-text bands, live worker log."""

    CSS = worker_app_css("realtime-divider")
    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("p,P", "toggle_pause", show=False, priority=True),
    ]

    DIVIDER_ID: ClassVar[str] = "realtime-divider"
    OUTPUT_SHELL_ID: ClassVar[str] = "realtime-output-shell"
    HEADER_UPDATE_SECONDS: ClassVar[float] = 0.25
    # The waveform's played fill animates faster than the header refresh;
    # its tick only recolors cached rows.
    WAVEFORM_UPDATE_SECONDS: ClassVar[float] = 0.05

    def __init__(
        self,
        state: State,
        phrase_groups: list[PhraseGroup],
        line_range: tuple[int, int] | None,
        on_job_end: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(state)
        self.phrase_groups = phrase_groups
        self.line_range = line_range
        # Called once the run's work ends — at the awaiting-continue prompt
        # (which precedes the terminal result) or at a terminal result on the
        # failure paths. Releases the caller's system-sleep lock so an idle
        # machine is not held awake through the blocking ENTER wait.
        self.on_job_end = on_job_end
        self.processed = 0
        self.total = 0
        self.buffer_seconds = 0.0
        self.is_paused = False
        self._pause_started_at: float | None = None
        self.buffer_updated_at = self.started_at
        # (text, start_sample, end_sample, envelope) for each segment whose
        # audio was added to the stream; used to show which source text is
        # being played and its waveform. The envelope is empty for the final
        # room-reverb tail.
        self.spoken_segments: list[tuple[str, int, int, bytes]] = []
        # (monotonic timestamp, played_samples, total_samples_added) of the
        # most recent segment-anchor event; the playhead extrapolates from it.
        self.play_anchor: tuple[float, int, int] | None = None
        self.waiting_for_continue = False
        self.exit_after_terminal = False
        self.teardown_in_progress = False

    def compose_header(self) -> ComposeResult:
        yield RealTimePlaybackHeader(id="realtime-header")

    def compose_below_divider(self) -> ComposeResult:
        # The waveform and source-text bands sit below the shared divider;
        # the text band closes itself with its own rule, so the two strokes
        # frame both between the header chrome and the worker log.
        yield RealTimePlaybackWaveform(id="realtime-waveform")
        yield RealTimePlaybackSourceText(id="realtime-source")

    def on_mount(self) -> None:
        # No super() call: Textual dispatches on_mount to every class in
        # the MRO, so the base's session startup already runs on its own.
        self.set_interval(self.WAVEFORM_UPDATE_SECONDS, self._update_waveform)
        # Band widths are not final until the first layout pass.
        self.call_after_refresh(self._update_waveform)

    def submit_worker_job(self) -> str:
        return ModelWorker.submit_realtime_playback(
            state=self.state,
            phrase_groups=self.phrase_groups,
            line_range=self.line_range,
        )

    def _on_submit_failure(self, message: str) -> None:
        # A submission failure happens before the session has rendered any
        # worker output, so finalize without the usual settle step.
        self._show_terminal_summary(
            RealTimePlaybackModalResult(
                RealTimePlaybackTerminalStatus.FAILED,
                message,
            )
        )

    def _handle_session_event(self, event: ModelWorkerEvent) -> None:
        if isinstance(event, RealTimePlaybackUpdate):
            self._handle_update(event.update)
        elif isinstance(event, RealTimePlaybackFinished):
            self._begin_finish(event)

    def _handle_update(self, update: object) -> None:
        # Once a reset or terminal flow owns the session, ignore updates that
        # were already queued by the old worker. In particular, an unhealthy
        # realtime run emits AwaitingContinue immediately after ModelUnhealthy;
        # that stale update must not replace the hard-reset prompt or make
        # ENTER signal the dying operation.
        if (
            self.teardown_in_progress
            or self.reset_in_progress
            or self.terminal_result is not None
        ):
            return
        if self._begin_hard_reset_for_update(update):
            self._update_header()
            return
        if isinstance(update, GenerationPhase):
            self.phase = update.label
        elif isinstance(update, RealTimePlaybackStarted):
            self.total = update.total
            self.processed = 0
            self.spoken_segments = []
            self.play_anchor = None
        elif isinstance(update, RealTimePlaybackProgress):
            if update.current_index is not None:
                self._expect_separator()
            self.processed = update.processed
            self.total = update.total
        elif isinstance(update, RealTimePlaybackBuffer):
            self._record_buffer_duration(update.duration_seconds)
        elif isinstance(update, RealTimePlaybackSegmentText):
            self._record_segment(update)
        elif isinstance(update, RealTimePlaybackAwaitingContinue):
            # The batch loop is over: generation and streaming are done, and
            # all that remains is the ENTER-to-finish wait. Release the
            # caller's system-sleep lock before that blocking prompt.
            self._release_sleep_lock()
            self._record_buffer_duration(update.duration_seconds)
            if not self.waiting_for_continue:
                # The batch loop is over. Realtime's trailing info (the
                # continue prompt) prints no dash rule of its own, so the
                # closing divider is inserted here, ahead of it.
                self._append_trailing_divider()
                self._append_lines(
                    [
                        "",
                        f"Press {util.make_hotkey_string('ENTER')} to finish",
                    ]
                )
            self.waiting_for_continue = True
            self.phase = (
                "Playback interrupted"
                if update.interrupted
                else "Playback generation complete"
            )
        self._update_header()

    def _begin_finish(self, event: RealTimePlaybackFinished) -> None:
        # A hard reset in progress owns the terminal summary: the run's own
        # finished event may still arrive (an unhealthy-model abort emits its
        # event just before the loop breaks) and must not preempt the reset.
        if self.reset_in_progress or self.finishing or self.terminal_result is not None:
            return
        self.finishing = True
        if not self.teardown_in_progress:
            self.phase = event.status.value.replace("_", " ").title()
            self._update_header()
        self.set_timer(
            FINAL_OUTPUT_SETTLE_SECONDS,
            lambda: self._finish_from_worker_event(event),
        )

    def _finish_from_worker_event(self, event: RealTimePlaybackFinished) -> None:
        if not self.teardown_in_progress:
            self._finalize_console()
        self._show_terminal_summary(
            RealTimePlaybackModalResult(event.status, event.message)
        )

    def _finalize_failure(self, message: str) -> None:
        if self.terminal_result is not None:
            return
        self._finalize_console()
        self._show_terminal_summary(
            RealTimePlaybackModalResult(
                RealTimePlaybackTerminalStatus.FAILED,
                message,
            )
        )

    def _on_worker_command_failed(self, message: str) -> None:
        self._finalize_failure(message)

    def _on_worker_exit(self, event: WorkerExited) -> None:
        # Synthesized by the client when the worker process died; it is the
        # single death signal (no liveness polling here). A hard reset in
        # progress owns the terminal summary instead.
        self._finalize_worker_exit(
            event.message or "Model worker exited unexpectedly"
        )

    def _finalize_worker_exit(self, message: str) -> None:
        if self.reset_in_progress or self.terminal_result is not None:
            return
        self._finalize_console()
        self._show_terminal_summary(
            RealTimePlaybackModalResult(
                RealTimePlaybackTerminalStatus.FAILED,
                message,
            )
        )

    def _skip_log_updates(self) -> bool:
        return self.terminal_result is not None or self.teardown_in_progress

    def terminal_label(self, result: RealTimePlaybackModalResult) -> str:
        return _TERMINAL_LABELS[result.status]

    def terminal_summary_extra_lines(
        self, result: RealTimePlaybackModalResult
    ) -> list[str]:
        if self.exit_after_terminal:
            return []
        return [
            "",
            f"Press {util.make_hotkey_string('ENTER')} to finish",
        ]

    def _release_sleep_lock(self) -> None:
        """Releases the caller's system-sleep lock. Safe to call repeatedly."""
        if self.on_job_end is not None:
            self.on_job_end()

    def _pre_terminal_summary(self, result: RealTimePlaybackModalResult) -> None:
        # Safety net for the paths that reach a terminal result without an
        # awaiting-continue update (failures, worker exit, resets).
        self._release_sleep_lock()
        super()._pre_terminal_summary(result)
        self.waiting_for_continue = False
        self._record_buffer_duration(0.0)

    def _post_terminal_summary(self, result: RealTimePlaybackModalResult) -> None:
        # The base owns the automatic-exit path, which this session does not
        # use (its exit follows the worker's continue handshake). The deferred
        # exit below is this app's own: it lets the frozen header and the
        # audio teardown settle before the screen closes.
        super()._post_terminal_summary(result)
        if self.exit_after_terminal:
            self.set_timer(0.05, lambda: self.exit(result))

    def _suppress_terminal_summary_ui(self) -> bool:
        return self.teardown_in_progress

    def _begin_hard_reset(self, request: HardResetRequest) -> None:
        # The worker owns the audio stream; its buffered audio won't survive
        # the reset. Drop the local playback estimates before refreshing the UI.
        self._record_buffer_duration(0.0)
        self.spoken_segments.clear()
        self.play_anchor = None
        super()._begin_hard_reset(request)
        self._update_waveform()

    def make_worker_reset_result(
        self,
        message: str,
        cause: HardResetCause,
    ) -> RealTimePlaybackModalResult:
        return RealTimePlaybackModalResult(
            RealTimePlaybackTerminalStatus.WORKER_RESET,
            message,
            hard_reset_cause=cause,
        )

    @property
    def cancel_pending(self) -> bool:
        return super().cancel_pending and not self.waiting_for_continue

    @property
    def cancel_or_reset_blocked(self) -> bool:
        return (
            super().cancel_or_reset_blocked
            or self.waiting_for_continue
            or self.teardown_in_progress
        )

    @property
    def prompt_mode(self) -> PromptMode:
        if self.terminal_result is not None:
            return "finished"
        if self.waiting_for_continue:
            return "awaiting_continue"
        if self.cancel_pending:
            return "cancel_pending"
        return "default"

    def _record_buffer_duration(self, duration_seconds: float) -> None:
        self.buffer_seconds = max(0.0, duration_seconds)
        self.buffer_updated_at = time.monotonic()

    @property
    def interpolated_buffer_seconds(self) -> float:
        """Estimate worker-owned buffer drain between authoritative events."""
        elapsed_since_update = (
            0.0 if self.is_paused
            else max(0.0, time.monotonic() - self.buffer_updated_at)
        )
        return max(0.0, self.buffer_seconds - elapsed_since_update)

    @property
    def _display_buffer_seconds(self) -> float | None:
        """None when playback has stopped, not when it is waiting for more audio."""
        seconds = self.interpolated_buffer_seconds
        if seconds <= 0.0 and (
            self.waiting_for_continue
            or self.exit_after_terminal
            or self.reset_in_progress
            or self.terminal_result is not None
        ):
            return None
        return seconds

    def _record_segment(self, update: RealTimePlaybackSegmentText) -> None:
        anchor = self.play_anchor
        if anchor is not None and update.end_sample < anchor[2]:
            # The stream buffer was reset mid-run (total_samples_added went
            # backwards), so previous sample ranges are stale; start fresh.
            self.spoken_segments = []
        self.spoken_segments.append(
            (update.text, update.start_sample, update.end_sample, update.envelope)
        )
        self.play_anchor = (time.monotonic(), update.played_samples, update.end_sample)

    @property
    def interpolated_played_samples(self) -> int | None:
        """
        Estimate the playback cursor between segment-anchor events.

        The worker owns the audio stream.  Between anchors, samples drain at
        exactly 1x device time while buffered data remains (the stream
        callback never skips or repeats samples), so extrapolate linearly
        from the most recent anchor and clamp at its added total: when the
        buffer drains (underflow) the cursor freezes until the next segment
        arrives.
        """
        anchor = self.play_anchor
        if anchor is None:
            return None
        anchor_at, anchor_played, anchor_added = anchor
        elapsed = 0.0 if self.is_paused else max(0.0, time.monotonic() - anchor_at)
        return min(anchor_added, anchor_played + int(elapsed * APP_SAMPLE_RATE))

    def _active_segment(self) -> tuple[int, int] | None:
        """
        (index into spoken_segments, playhead sample) for the segment the
        estimated playhead is inside, or None when there is no playhead or
        no segment. When the cursor is not inside any segment (typically
        frozen at the end of the last one while underflowed), the index is
        -1, meaning "past the last segment".
        """
        pos = self.interpolated_played_samples
        if pos is None or not self.spoken_segments:
            return None
        active_idx = next(
            (
                i
                for i, (_, start, end, _) in enumerate(self.spoken_segments)
                if start <= pos < end
            ),
            -1,
        )
        return active_idx, pos

    def _current_playing_text(self) -> tuple[str, bool]:
        """
        (text, finished) of the segment the estimated playhead is inside.
        When the cursor is not inside any segment, the last segment is
        returned as finished.
        """
        active = self._active_segment()
        if active is None:
            return "", False
        active_idx, _ = active
        if active_idx >= 0:
            return self.spoken_segments[active_idx][0], False
        return self.spoken_segments[-1][0], True

    def _current_waveform(self) -> tuple[bytes, float]:
        """
        (envelope, played fraction) for the waveform band.

        A segment without an envelope (the final room-reverb tail), or a
        playhead past the last segment, shows the most recent segment that
        has one, fully played. Before any segment: an empty envelope.
        """
        active = self._active_segment()
        if active is None:
            return b"", 0.0
        active_idx, pos = active
        if active_idx >= 0:
            _, start, end, envelope = self.spoken_segments[active_idx]
            if envelope:
                return envelope, (pos - start) / (end - start)
            earlier = self.spoken_segments[:active_idx]
        else:
            earlier = self.spoken_segments
        for _, _, _, envelope in reversed(earlier):
            if envelope:
                return envelope, 1.0
        return b"", 0.0

    def _update_waveform(self) -> None:
        # Freezes with the header during teardown.
        if not self.is_mounted or self.teardown_in_progress:
            return
        try:
            waveform = self.query_one(RealTimePlaybackWaveform)
        except NoMatches:
            # The interval or post-mount refresh can fire after the screen is
            # gone while the app is still shutting down
            return
        envelope, progress = self._current_waveform()
        waveform.show(envelope, progress)

    def _update_header(self) -> None:
        if not self.is_mounted or self.teardown_in_progress:
            return
        try:
            self._refresh_header()
        except NoMatches:
            # As with the waveform: the header interval can fire while the app
            # is shutting down and its widgets are already being removed
            return

    def _refresh_header(self) -> None:
        header = self.query_one(RealTimePlaybackHeader)
        header.update_memory_text()
        header.update_status(self.phase)
        buffer_seconds = self._display_buffer_seconds
        header.update_stats(self.processed, self.total, buffer_seconds)
        # The source-text band renders in one uniform color, so the finished flag
        # (playhead past the last segment) no longer affects rendering.
        playing_text, _ = self._current_playing_text()
        self.query_one(RealTimePlaybackSourceText).update_playing_text(playing_text)
        # Start with a blank key; elapsed time keeps extra worker refreshes
        # from speeding up the flash.
        hide_pause_key = (
            self._pause_started_at is not None
            and int((time.monotonic() - self._pause_started_at) / self.HEADER_UPDATE_SECONDS) % 2 == 0
        )
        header.update_hotkey(
            self.prompt_mode,
            paused=self.is_paused,
            hide_pause_key=hide_pause_key,
            pause_available=self._can_pause_playback(buffer_seconds),
        )

    def _can_pause_playback(self, buffer_seconds: float | None) -> bool:
        return (
            buffer_seconds is not None
            and self.operation_id is not None
            and not self.reset_in_progress
            and not self.finishing
            and not self.teardown_in_progress
            and self.terminal_result is None
        )

    def check_action(self, action: str, parameters: tuple[object, ...]) -> bool | None:
        if action == "toggle_pause":
            return not self.find_active and self._can_pause_playback(self._display_buffer_seconds)
        return super().check_action(action, parameters)

    def action_toggle_pause(self) -> None:
        operation_id = self.operation_id
        if operation_id is None or not self.check_action("toggle_pause", ()):
            return
        paused = not self.is_paused
        if not ModelWorker.set_realtime_playback_paused(operation_id, paused):
            return
        # Freeze current estimates before changing state, and rebase on resume
        # so paused wall-clock time never drains the buffer or moves the text.
        buffer_seconds = self.interpolated_buffer_seconds
        played_samples = self.interpolated_played_samples
        now = time.monotonic()
        self.buffer_seconds = buffer_seconds
        self.buffer_updated_at = now
        if self.play_anchor is not None and played_samples is not None:
            self.play_anchor = (now, played_samples, self.play_anchor[2])
        self.is_paused = paused
        self._pause_started_at = now if paused else None
        self._update_header()

    def action_continue(self) -> None:
        # ENTER must not advance or dismiss the session while a hard reset is
        # replacing the worker, even if an older awaiting-continue update set
        # waiting_for_continue before the reset began.
        if self.reset_in_progress:
            return
        if self.waiting_for_continue and self.operation_id is not None:
            if ModelWorker.continue_realtime_playback(self.operation_id):
                self.waiting_for_continue = False
                self.exit_after_terminal = True
                # Freeze the last rendered header while the worker closes its
                # audio stream and sends the terminal event. Event polling must
                # continue, but teardown should not produce transient status or
                # prompt changes immediately before the full-screen app exits.
                self.teardown_in_progress = True
            return
        if self.terminal_result is not None:
            self.exit(self.terminal_result)

    def action_cancel_or_reset(self) -> None:
        super().action_cancel_or_reset()
        # ESC also snaps the log back to its end: a user who scrolled
        # up to read earlier output still sees the cancellation notice and
        # the latest worker lines.
        self._snap_log_to_tail()

    def action_cancel_or_continue(self) -> None:
        # ESC dismisses the find bar first, then finishes a completed (or
        # waiting-to-finish) session, or interrupts an active worker job.
        if self.find_active:
            self.close_find()
            return
        if self.finishing or self.reset_in_progress or self.teardown_in_progress:
            return
        if self.terminal_result is not None or self.waiting_for_continue:
            self.action_continue()
            return
        self.action_cancel_or_reset()


def _present_console_result(result: RealTimePlaybackModalResult) -> None:
    labels = {
        RealTimePlaybackTerminalStatus.COMPLETED: "Realtime playback completed.",
        RealTimePlaybackTerminalStatus.CANCELLED: "Realtime playback cancelled.",
        RealTimePlaybackTerminalStatus.ABORTED: "Realtime playback stopped.",
        RealTimePlaybackTerminalStatus.FAILED: "Realtime playback failed.",
        RealTimePlaybackTerminalStatus.WORKER_RESET: "Model worker was reset.",
    }
    print(labels[result.status])
    if result.message:
        print(result.message)


def _make_realtime_failure(
    message: str, reset_cause: HardResetCause | None
) -> RealTimePlaybackModalResult:
    return RealTimePlaybackModalResult(
        RealTimePlaybackTerminalStatus.FAILED,
        message,
        hard_reset_cause=reset_cause,
    )


def run_real_time_playback_modal(
    state: State,
    phrase_groups: list[PhraseGroup],
    line_range: tuple[int, int] | None,
) -> RealTimePlaybackModalResult:
    # The lock covers the run only. The textual session releases it as soon as
    # the run reaches a terminal result (before the summary's ENTER wait); the
    # console handoffs below release before they prompt.
    sleep_lock = SystemSleepLock()
    try:
        start_error = ModelWorker.start()
        if start_error:
            result = RealTimePlaybackModalResult(
                RealTimePlaybackTerminalStatus.FAILED,
                start_error,
            )
            sleep_lock.release()
            _present_console_result(result)
            if ask.can_hotkey:
                ask.ask_enter_to_continue()
            return result

        app = RealTimePlaybackApp(
            state,
            phrase_groups,
            line_range,
            on_job_end=sleep_lock.release,
        )
        try:
            result = app.run(inline=False)
        except Exception as exception:
            # A session that recorded its own terminal result has already
            # presented it; only a synthesized failure needs console output.
            reported = app.terminal_result is not None
            result = session_failure_result(
                app,
                _make_realtime_failure,
                f"{type(exception).__name__}: {exception}",
            )
            if not reported:
                sleep_lock.release()
                _present_console_result(result)
            return result
        if result is not None:
            return result
        reported = app.terminal_result is not None
        result = session_failure_result(
            app,
            _make_realtime_failure,
            "Realtime playback interface closed without a result",
        )
        if not reported:
            sleep_lock.release()
            _present_console_result(result)
        return result
    finally:
        sleep_lock.release()
