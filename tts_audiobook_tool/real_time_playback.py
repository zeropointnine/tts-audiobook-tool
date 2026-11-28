"""
Coordinates and drives TTS playback in "real time".
Manages output buffer growth, validate-and-retry handling,
intra-segment pauses, interruption/shutdown behavior.

Similar to `GenerateUtil.generate_files()` but outputs to sound device instead of to files.

Is blocking.
"""

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Protocol

import numpy as np
from tts_audiobook_tool import text_util
from tts_audiobook_tool.app_types import Sound
from tts_audiobook_tool import ask
from tts_audiobook_tool.generate_util import (
    GenerateUtil,
    TranscriptionError,
    TtsModelError,
    end_generation_run_safely,
    get_voice_lora_blocker_text,
    make_consecutive_model_errors_reset_message,
)
from tts_audiobook_tool.gen_timeout_util import (
    GenTimeoutTracker,
    make_backend_gen_timeout_tracker,
)
from tts_audiobook_tool import app_support
from tts_audiobook_tool.app_support import app_memory
from tts_audiobook_tool.app_support.interrupts import Interrupts
from tts_audiobook_tool.model_manager import ModelManager
from tts_audiobook_tool import readiness
from tts_audiobook_tool.project_support.project_book_util import ProjectBookUtil
from tts_audiobook_tool.real_time_playback_events import (
    RealTimePlaybackAwaitingContinue,
    RealTimePlaybackBuffer,
    RealTimePlaybackEvents,
    RealTimePlaybackProgress,
    RealTimePlaybackSegmentText,
    RealTimePlaybackStarted,
)
from tts_audiobook_tool.generation_events import GenerationEvents, GenerationPhase, ModelUnhealthy
from tts_audiobook_tool.sound.loudness_leveling import LoudnessLeveling
from tts_audiobook_tool.sound.noise_bed import NoiseBed
from tts_audiobook_tool.sound.voice_spatial import VoiceSpatialProcessor
from tts_audiobook_tool.project_support.voice_spatial_policy import VoiceSpatialPolicy
from tts_audiobook_tool.sound.sound_pipeline import BreakEffectTracker, SoundPipeline
from tts_audiobook_tool.state import State
from tts_audiobook_tool.tts import Tts
from tts_audiobook_tool.sound.sound_device_stream import SoundDeviceStream
from tts_audiobook_tool.sound.waveform_util import compute_peak_envelope
from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool.constants_config import *
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.l import L
from tts_audiobook_tool.util import *
from tts_audiobook_tool.app_types.validation_result import TranscriptResult, ValidationResult
from tts_audiobook_tool.project_support.segment_transcript_util import SegmentTranscriptUtil
from tts_audiobook_tool.transcriber import Transcriber
from tts_audiobook_tool.tts_models.voice_variation_warning import get_run_warnings


class ContinueEvent(Protocol):
    def wait(self, timeout: float | None = None) -> bool: ...


class RealTimePlaybackRunStatus(str, Enum):
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    ABORTED = "aborted"
    FAILED = "failed"


@dataclass(frozen=True)
class RealTimePlaybackRunResult:
    status: RealTimePlaybackRunStatus
    message: str = ""


def start(
    state: State,
    phrase_groups: list[PhraseGroup],
    line_range: tuple[int, int] | None,
    continue_event: ContinueEvent | None = None,
    *,
    pause_requested: Callable[[], bool] | None = None,
) -> RealTimePlaybackRunResult:
    """Run realtime generation/playback and always release the audio device."""
    stream_holder: list[SoundDeviceStream] = []
    try:
        return _start_impl(
            state,
            phrase_groups,
            line_range,
            continue_event,
            stream_holder,
            pause_requested,
        )
    finally:
        try:
            if stream_holder:
                stream_holder[0].shut_down()
        finally:
            # Realtime runs share the resident worker/model with later jobs;
            # continuation state must not survive failures or teardown errors.
            Tts.clear_continuation()
            end_generation_run_safely()


def _start_impl(
        state: State,
        phrase_groups: list[PhraseGroup],
        line_range: tuple[int, int] | None,
        continue_event: ContinueEvent | None,
        stream_holder: list[SoundDeviceStream],
        pause_requested: Callable[[], bool] | None,
    ) -> RealTimePlaybackRunResult:
    """
    line_range is one-indexed
    """
    if not line_range or line_range == (0, 0):
        line_range = (1, len(phrase_groups))

    # Warm up models
    warm_up_result = ModelManager.warm_up_models(state)
    if warm_up_result.should_stop:
        app_support.print_warm_up_result_stop(warm_up_result)
        if warm_up_result.error:
            app_memory.gc_ram_vram()
        status = (
            RealTimePlaybackRunStatus.CANCELLED
            if warm_up_result.did_interrupt
            else RealTimePlaybackRunStatus.FAILED
        )
        return RealTimePlaybackRunResult(status, warm_up_result.error or "")

    # Do model readiness check now that model instance exists
    instance = Tts.get_instance()
    err = readiness.get_generate_blocker_text(state, verbose=True, instance=instance)
    if err:
        ask.ask_error(err)
        return RealTimePlaybackRunResult(RealTimePlaybackRunStatus.FAILED, err)

    # Print warnings if any, including the voice-variation note for the played lines'
    # voices (the same one-based inclusive range and start clamp as the pre-flight)
    played_indices = range(max(line_range[0] - 1, 0), line_range[1])

    # Per-voice LoRAs of the played lines' voices, validated up front
    err = get_voice_lora_blocker_text(state.project, played_indices)
    if err:
        ask.ask_error(err)
        return RealTimePlaybackRunResult(RealTimePlaybackRunStatus.FAILED, err)
    warnings = get_run_warnings(state.project, instance, played_indices)
    if warnings:
        # The TUI parses each console line independently, so style every line.
        warnings_string = "\n\n".join(
            "\n".join(Ansi.ITALICS + line for line in warning.split("\n"))
            for warning in warnings
        )
        print_feedback(warnings_string + "\n", no_preformat=True, extra_line=False)
    showed_vram_warning = app_memory.show_vram_memory_warning_if_necessary()

    # Realtime playback is a top-level generation run. If the previous run ended
    # normally within one paragraph, there may be no phrase-level break reason to
    # clear rolling continuation state, so force a fresh context at run start.
    Tts.clear_continuation()

    # Outer loop

    Interrupts().set("generating")
    did_interrupt = False
    stream = None
    consecutive_model_errors = 0
    max_consecutive_model_errors = 5
    # The first gen of the run may be dominated by model warm-up or download
    # time, so it alone is exempt from the watchdog. SGL-Omni uses a more
    # generous outer deadline as a last-resort client-worker backstop.
    gen_timeout_tracker = make_backend_gen_timeout_tracker()

    start_index, end_index = line_range
    start_index -= 1
    end_index -= 1
    # line_range is one-indexed; defensively clamp a 0 start so we don't
    # wrap to the last group via negative indexing
    start_index = max(start_index, 0)
    total = max(0, end_index - start_index + 1)
    RealTimePlaybackEvents.emit(
        RealTimePlaybackStarted(total, start_index, end_index)
    )

    # Render-time break effect rules. The tracker is fed one entry per
    # successfully generated segment, in emission order.
    break_effect_tracker = BreakEffectTracker(
        ProjectBookUtil.get_section_start_indices(state.project),
        start_group_index=start_index,
    )

    # Constant noise bed under the output (same setting as concat). Created
    # lazily at the first segment's sample rate; one per run, so the noise
    # stream is seamless across segments.
    # Each segment is loudness leveled like in concat; levels authored against
    # un-leveled speech (room tone, break effects) move with the target.
    # Channels are the requested ones: leveling runs before the output stream
    # opens (device fallback to mono is rare, and only shifts levels by 3 dB).
    spatial_policy = VoiceSpatialPolicy.from_project(state.project)
    loudness = state.project.normalization_type.value
    loudness_channels = spatial_policy.requested_channels
    level_offset_db = LoudnessLeveling.reference_offset_db(loudness, loudness_channels)
    room_tone_db = state.project.room_tone.level_db
    if room_tone_db is not None:
        room_tone_db += level_offset_db
    noise_bed: NoiseBed | None = None
    # Snapshot the whole project's channel policy, independent of this range.
    # One spatial/room processor per run, created after device fallback.
    spatial: VoiceSpatialProcessor | None = None
    # Keep only the latest successful save pending: a later failure/cancel can
    # make it the final segment, whose artifact must include the drained room.
    pending_save = None
    last_segment = None
    final_tail: Sound | None = None
    room_drained = False

    for index in range(start_index, end_index + 1):

        RealTimePlaybackEvents.emit(GenerationPhase("Generating audio"))
        RealTimePlaybackEvents.emit(
            RealTimePlaybackProgress(index - start_index, total, index)
        )

        # Pick up any Ctrl-C pressed during the previous iteration's
        # inter-segment gap (sound prep, buffer print, throttle sleep);
        # generate_full_flow()'s set("generating") would otherwise reset the
        # pending flag and silently swallow the interrupt.
        did_interrupt = did_interrupt or Interrupts().did_interrupt
        if did_interrupt:
            Tts.clear_continuation()
            break

        if not showed_vram_warning:
            b = app_memory.show_vram_memory_warning_if_necessary()
            if b:
                print("\a", end="")
                showed_vram_warning = True

        phrase_group = phrase_groups[index]
        phrase = phrase_group.as_flattened_phrase()

        printt()
        GenerateUtil.print_batch_heading(
            indices=[index],
            voice_index=GenerateUtil.get_line_voice_index(
                state.project, phrase_groups, index
            ),
        )
        printt(f"{COL_DIM_ITALICS}{phrase_group.presentable_text}")
        printt()

        # Validation starts at a fixed buffer threshold; max_retries only
        # controls the number of attempts, not whether transcription runs.
        has_runway = (
            stream is not None
            and stream.buffer_duration >= REQUIRED_BUFFER_SECONDS_FOR_VALIDATION
        )

        result_opt, did_interrupt, consecutive_model_errors = generate_full_flow(
            state,
            phrase_groups,
            index,
            has_runway=has_runway,
            consecutive_model_errors=consecutive_model_errors,
            max_consecutive_model_errors=max_consecutive_model_errors,
            gen_timeout_tracker=gen_timeout_tracker,
        )
        if not did_interrupt:
            # generate_full_flow() clears Interrupts at the end, so re-arm
            # Ctrl-C handling for the outer realtime loop and buffer-throttle sleep.
            Interrupts().set("generating")
        if did_interrupt:
            # The run must stop before the throttle sleep so the flag cannot
            # be clobbered (generate_full_flow() already cleared the
            # Interrupts state). If this segment still produced a sound, the
            # generation had completed before the interrupt was observed, so
            # its audio is complete: fall through and submit it to the stream
            # like any other segment, then stop at the interrupt check after
            # the submit; the run ends, but the audio plays out of the buffer
            # while the session waits for Enter. With no sound there is
            # nothing to submit, so break now.
            if result_opt is None:
                Tts.clear_continuation()
                break
        if result_opt is None:
            printt(f"{COL_ERROR}Couldn't generate sound{COL_DIM}, continuing to next segment")
            printt()
            continue
        validation_result = result_opt
        if pending_save is not None:
            save_played_sound(state, *pending_save)
            pending_save = None

        # Post-processing, in the same order as concat: sentence gaps extended,
        # then playback shaping (gap limiting, resample, high shelf), then the
        # trailing pause/effect, room reverb and the room tone noise bed
        sound = extend_sentence_gaps(state, phrase_group, validation_result)
        original_duration = sound.duration
        sound = SoundPipeline.prepare_generated_sound_for_playback(
            sound=sound,
            high_shelf=state.project.get_high_shelf(),
            limit_silence_gaps=state.project.limit_silence_gaps,
            limit_silence_gaps_duration=state.project.limit_silence_gaps_duration,
            loudness=loudness,
            pan=spatial_policy.pan_for_voice_index(phrase_group.voice_index),
            output_channels=loudness_channels,
            volume_db=spatial_policy.volume_db_for_voice_index(phrase_group.voice_index),
        )

        if sound.data.size > 0 and abs(sound.duration - original_duration) > 0.01:
            trimmed_ms = (original_duration - sound.duration) * 1000
            L.d(f"Trimmed: Duration {original_duration:.3f}s -> {sound.duration:.3f}s (trimmed {trimmed_ms:.0f}ms)")

        # Add appended sound. The trailing break effect or silence pause only
        # separates this segment from the next one, so a run that stops after
        # this segment (end of range, or a pending interrupt) submits neither;
        # skipping the call also leaves the tracker unadvanced, as before.
        if index == end_index or did_interrupt:
            appended_sound = None
        else:
            break_effect = break_effect_tracker.next_break_effect(
                index,
                phrase.reason,
                effects_enabled=state.project.use_break_sound_effect,
                is_final=False,
            )
            effect_result = (
                SoundPipeline.make_break_effect_sound(
                    break_effect, state.project.reason_pauses, sound.sr,
                    level_offset_db=level_offset_db)
                if break_effect is not None
                else None
            )
            if isinstance(effect_result, Sound):
                appended_sound = effect_result.data.astype(sound.data.dtype)
            else:
                if isinstance(effect_result, str):
                    # Fall back to the plain pause
                    printt(f"{COL_ERROR}Error loading sound effect: {effect_result}")
                silence_duration = state.project.reason_pauses.get_pause_for(phrase.reason)
                appended_sound = np.zeros(int(sound.sr * silence_duration), dtype=sound.data.dtype)

        # Actual device channels, not the request, determine spatial processing.
        if not stream:
            stream, started = open_output_stream(spatial_policy.requested_channels, pause_requested)
            stream_holder.append(stream)
            if not started:
                # Abort. Stream is in a not-started state, so no shut_down() is needed;
                # skip the buffer-drain prompt.
                Tts.clear_continuation()
                Interrupts().clear()
                s = "Aborting real-time playback: sound output stream failed to start"
                ask.ask_error(s)
                return RealTimePlaybackRunResult(
                    RealTimePlaybackRunStatus.FAILED,
                    s,
                )

        # Pan narration's direct path only, and feed it to its voice's room.
        # Effects stay centered/dry while advancing every room's tail. Stereo
        # output never enables room spread; mono fallback gets mono rooms.
        if spatial is None:
            spatial = VoiceSpatialProcessor(
                channels=stream.channels, room_reverb_stereo=spatial_policy.room_reverb_stereo,
            )
        sound = spatial.apply(
            sound, pan=spatial_policy.pan_for_voice_index(phrase_group.voice_index),
            room_reverb=spatial_policy.room_reverb_for_voice_index(phrase_group.voice_index),
        )
        if appended_sound is not None:
            appended_sound = spatial.apply(
                Sound(appended_sound.astype(sound.data.dtype), sound.sr), send_end=0,
            ).data

        if appended_sound is None:
            # A known final segment can drain now, before choosing the bed's
            # fade location. A silent/fully decayed room adds no extra frames.
            final_tail = spatial.drain_tail(dtype=sound.data.dtype)
            room_drained = True

        # The bed continues under speech, pauses and the final room drain.
        # Without reverb, retain the legacy final-speech fade and lengths.
        if room_tone_db is not None and sound.data.size > 0:
            if noise_bed is None:
                noise_bed = NoiseBed(sound.sr, room_tone_db)
            sound = noise_bed.apply(sound, is_last=appended_sound is None and final_tail is None)
            if appended_sound is not None and appended_sound.size > 0:
                appended_sound = noise_bed.apply(
                    Sound(appended_sound.astype(sound.data.dtype), sound.sr)).data

        # Final safety limiter, as in concat: reverb can push narration and
        # the tails carried by the appended pause/effect past the ceiling.
        sound = LoudnessLeveling.limit_mix(sound, loudness)[0]
        if appended_sound is not None:
            appended_sound = LoudnessLeveling.limit_mix(
                Sound(appended_sound, sound.sr), loudness)[0].data

        # Add sound to the stream, capturing the half-open sample range it
        # occupies so the app can show which source text is being played.
        segment_start, segment_end = stream.add_data(sound.data)
        if appended_sound is not None:
            # Add page-turn sound
            _, segment_end = stream.add_data(appended_sound)

        if state.project.realtime_save:
            played = sound
            if appended_sound is not None:
                played = Sound(np.concatenate([sound.data, appended_sound]), sound.sr)
            pending_save = (phrase_group, index, validation_result, played)
        last_segment = (phrase_group, index, sound.data.dtype)

        RealTimePlaybackEvents.emit(RealTimePlaybackBuffer(stream.buffer_duration))
        if segment_end > segment_start:
            # Envelope over exactly what was added for this segment (speech
            # plus any page-turn sound), for the app's waveform display.
            envelope = compute_peak_envelope(sound.data, sound.sr)
            if appended_sound is not None:
                envelope += compute_peak_envelope(appended_sound, sound.sr)
            RealTimePlaybackEvents.emit(
                RealTimePlaybackSegmentText(
                    index=index,
                    text=phrase_group.presentable_text,
                    start_sample=segment_start,
                    end_sample=segment_end,
                    played_samples=stream.played_samples,
                    envelope=envelope,
                )
            )

        # Pick up an interrupt pressed during sound prep or the buffer print,
        # or honor one already pending from generation above: stop before
        # throttling playback further.
        did_interrupt = did_interrupt or Interrupts().did_interrupt
        if did_interrupt:
            Tts.clear_continuation()
            break

        # Backpressure follows the actual buffer, not wall-clock time: while
        # audio is paused no samples drain, so generation must stay throttled.
        # After the last segment there is no more generation to throttle; let
        # the user reach the finish prompt even if the stream is still paused.
        if index < end_index and stream.buffer_duration > REAL_TIME_BUFFER_MAX_SECONDS:
            RealTimePlaybackEvents.emit(GenerationPhase("Waiting for audio buffer to drain"))
            printt(f"{COL_DIM_ITALICS}Waiting for audio buffer to drain to {REAL_TIME_BUFFER_MAX_SECONDS:.0f}s ...")
            did_interrupt = wait_for_buffer_runway(stream)
            if did_interrupt:
                break

    # Drain exactly once, after the actual last successful submission. No
    # synthetic pause is needed, and failed/skipped final generations or a
    # cooperative interrupt still let the already submitted room decay finish.
    if spatial is not None and stream is not None and last_segment is not None:
        last_group, last_index, dtype = last_segment
        tail = final_tail if room_drained else spatial.drain_tail(dtype=dtype)
        if tail is not None and tail.data.size > 0:
            if noise_bed is not None:
                tail = noise_bed.apply(tail, is_last=True)
            tail = LoudnessLeveling.limit_mix(tail, loudness)[0]
            tail_start, tail_end = stream.add_data(tail.data)
            if pending_save is not None:
                group, saved_index, validation, played = pending_save
                pending_save = (
                    group, saved_index, validation,
                    Sound(np.concatenate([played.data, tail.data]), played.sr),
                )
            RealTimePlaybackEvents.emit(RealTimePlaybackBuffer(stream.buffer_duration))
            if tail_end > tail_start:
                # No envelope: the app keeps showing the previous segment's
                # waveform (fully played) while the room tail decays.
                RealTimePlaybackEvents.emit(
                    RealTimePlaybackSegmentText(
                        index=last_index,
                        text=last_group.presentable_text,
                        start_sample=tail_start,
                        end_sample=tail_end,
                        played_samples=stream.played_samples,
                    )
                )
    if pending_save is not None:
        save_played_sound(state, *pending_save)

    # Finished. Preserve the legacy behavior: buffered audio continues until
    # the user presses Enter, at which point the stream is closed by start()'s
    # finally block and control returns to the menu.
    was_cancelled = Interrupts().did_interrupt
    Interrupts().clear()
    if not did_interrupt:
        RealTimePlaybackEvents.emit(RealTimePlaybackProgress(total, total))

    buffer_duration = stream.buffer_duration if stream else 0.0
    RealTimePlaybackEvents.emit(
        RealTimePlaybackAwaitingContinue(buffer_duration, did_interrupt)
    )
    printt()
    if continue_event is None:
        ask.ask_enter_to_continue()
    else:
        # The Textual app extrapolates buffer drain and the playhead on its
        # header refresh interval; no worker-side polling is needed here.
        continue_event.wait()

    # Cancellation can arrive while waiting for Enter (for example during
    # application shutdown), so sample the external event again afterwards.
    was_cancelled = was_cancelled or Interrupts().did_interrupt
    printt()

    if was_cancelled:
        status = RealTimePlaybackRunStatus.CANCELLED
    elif did_interrupt:
        status = RealTimePlaybackRunStatus.ABORTED
    else:
        status = RealTimePlaybackRunStatus.COMPLETED
    return RealTimePlaybackRunResult(status)


def wait_for_buffer_runway(stream: SoundDeviceStream) -> bool:
    """Wait for real buffer space, remaining cancellable even while paused.

    Returns True if interrupted. P controls the audio callback independently
    of this wait, so unpausing allows the buffer to drain and generation to
    resume. A single generated segment may overshoot the soft buffer limit.
    """
    while True:
        if Interrupts().did_interrupt:
            return True
        if stream.buffer_duration <= REAL_TIME_BUFFER_MAX_SECONDS:
            return False
        time.sleep(INTERRUPTIBLE_SLEEP_POLL_SECONDS)


def generate_full_flow(
        state: State,
        phrase_groups: list[PhraseGroup],
        index: int,
        has_runway: bool,
        consecutive_model_errors: int = 0,
        max_consecutive_model_errors: int = 5,
        gen_timeout_tracker: GenTimeoutTracker | None = None,
) -> tuple[ValidationResult | None, bool, int]:
    """
    Similar to `GenerateUtil.generate_full_flow()` but simpler control flow.
    Returns tuple: (ValidationResult or None if problem, did_interrupt, consecutive_model_errors)
    The result's sound is the raw generation; the caller does all post-processing.

    Params:
        gen_timeout_tracker:
            The run-shared GEN_TIMEOUT tracker; the run's very first gen is
            exempt from the watchdog (warm-up/download). When None, a fresh
            tracker is used (this call's first attempt is the exempt one).
    """

    if gen_timeout_tracker is None:
        gen_timeout_tracker = make_backend_gen_timeout_tracker()

    Interrupts().set("generating")

    project = state.project
    phrase_group = phrase_groups[index]
    did_interrupt = False

    gen_result: ValidationResult | str = ""
    num_attempts = 1 + project.max_retries if has_runway else 1

    for attempt in range(num_attempts):

        with gen_timeout_tracker.scope() as gen_timeout_guard:
            results = GenerateUtil.generate_and_validate_batch(
                state=state,
                indices=[index],
                phrase_groups=phrase_groups,
                stt_variant=state.prefs.stt_variant,
                stt_config=state.prefs.stt_config,
                force_random_seed=(attempt > 0),
                is_realtime=True,
                is_skip_reason_buffer=not has_runway
            )
        if gen_timeout_guard.did_time_out:
            # The watchdog already reported the timeout and requested the
            # worker reset; abort the run regardless of any pending cancel.
            printt(f"{COL_ERROR}Aborting real-time playback")
            Tts.clear_continuation()
            did_interrupt = True
            break
        result = results[0]
        if isinstance(result, TtsModelError):
            consecutive_model_errors += 1
        else:
            consecutive_model_errors = 0

        if oom := GenerateUtil.make_oom_reset_event(result, index):
            GenerationEvents.emit(oom)
            gen_result = oom.reason
            Tts.clear_continuation()
            did_interrupt = True
            break

        if isinstance(result, (TtsModelError, TranscriptionError)):
            gen_result = result.message
        else:
            gen_result = result

        if consecutive_model_errors >= max_consecutive_model_errors:
            GenerateUtil.print_consecutive_model_errors_message(max_consecutive_model_errors)
            GenerationEvents.emit(
                ModelUnhealthy(
                    reason=make_consecutive_model_errors_reset_message(max_consecutive_model_errors)
                )
            )
            Tts.clear_continuation()
            did_interrupt = True
            break

        # Print result info
        if isinstance(gen_result, str):
            label = "Whisper transcription failed" if isinstance(result, TranscriptionError) else "Model fail"
            printt(f"{COL_ERROR}{label}: {gen_result}")
            printt()
            Tts.clear_continuation()
        else:
            printt(f"Transcript validation: {gen_result.get_ui_message_with_extras()}")

        if Interrupts().did_interrupt:
            did_interrupt = True

        if did_interrupt:
            Tts.clear_continuation()
            break
        is_pass = isinstance(gen_result, ValidationResult) and not gen_result.is_fail
        if isinstance(gen_result, ValidationResult) and gen_result.is_fail:
            Tts.clear_continuation()
        if is_pass:
            break

    Interrupts().clear()

    if isinstance(gen_result, str):
        Tts.clear_continuation()
        return None, did_interrupt, consecutive_model_errors  # is error
    else:
        Tts.clear_continuation_if_reason(phrase_group.last_reason)
        return gen_result, did_interrupt, consecutive_model_errors


def open_output_stream(
        channels: int,
        pause_requested: Callable[[], bool] | None,
) -> tuple[SoundDeviceStream, bool]:
    """
    Creates and starts the realtime output stream. Returns the stream and
    whether it started. A stereo stream that fails to start falls back to
    mono (with a warning), so positioning/reverb never block playback.
    """
    def make(channels: int) -> SoundDeviceStream:
        # Keep other audio users' larger/high-latency stream defaults;
        # realtime's pause hotkey needs a more responsive callback cadence.
        return SoundDeviceStream(
            blocksize=4096, latency="low", pause_requested=pause_requested, channels=channels
        )

    stream = make(channels)
    started = stream.start()
    if started or channels == 1:
        return stream, started
    # Release whatever PortAudio left behind before retrying
    stream.shut_down()
    printt(
        f"{COL_ERROR}Warning: Couldn't open the sound output in stereo{COL_DIM}, "
        "playing in mono (voice positioning and room reverb stereo effect off)"
    )
    printt()
    stream = make(1)
    return stream, stream.start()


def save_played_sound(
        state: State,
        phrase_group: PhraseGroup,
        index: int,
        validation_result: ValidationResult,
        played: Sound,
) -> None:
    """
    Saves a realtime segment as it was played: after all post-processing,
    including its trailing pause or break effect. These files are free-standing
    artifacts (no STT sidecar), not inputs for concat.
    """
    err, saved_path = GenerateUtil.save_sound_and_timing_json(
        state,
        phrase_group,
        index,
        validation_result,
        is_real_time=True,
        voice_tag=getattr(validation_result, "voice_tag", ""),
        sound=played,
    )
    if err:
        printt(f"{COL_ERROR}Couldn't save file: {err} {saved_path}")
    else:
        text = Path(saved_path).name
        link = text_util.make_terminal_hyperlink(url=saved_path, text=text, is_file=True)
        printt(f"Saved: {COL_DIM}{link}")


def extend_sentence_gaps(
        state: State,
        phrase_group: PhraseGroup,
        validation_result: ValidationResult,
) -> Sound:
    """
    Applies the project's "minimum sentence silence inside segments" setting,
    like concat does, but using the in-memory STT word timings rather than the
    sidecar (and capped at the max silence gap, likewise). Realtime only transcribes once the buffer has enough runway (and
    with Whisper enabled), so segments without transcript words are returned
    unchanged.
    """
    sound = validation_result.sound
    if not isinstance(validation_result, TranscriptResult):
        return sound  # STT skipped
    min_gap = SoundPipeline.effective_min_sentence_silence(
        state.project.min_segment_sentence_silence.duration,
        state.project.limit_silence_gaps,
        state.project.limit_silence_gaps_duration,
    )
    if min_gap <= 0 or not validation_result.transcript_words or len(phrase_group.phrases) < 2:
        return sound

    timed_phrases = SegmentTranscriptUtil.make_timed_phrases(phrase_group, validation_result)
    words = Transcriber.words_to_json(validation_result.transcript_words)
    sound, insertions = SoundPipeline.extend_sentence_gaps_with_insertions(
        sound, timed_phrases, words, min_gap
    )
    if insertions:
        added = sum(insertion.duration for insertion in insertions)
        printt(f"{COL_DIM}Extended {len(insertions)} sentence gap(s) (+{added:.2f}s)")
    return sound

# ---

INTERRUPTIBLE_SLEEP_POLL_SECONDS = 0.1
REQUIRED_BUFFER_SECONDS_FOR_VALIDATION = 60.0
