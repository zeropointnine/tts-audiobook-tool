from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
import os
import time

import numpy as np

from tts_audiobook_tool import app_support, ask, text_util
from tts_audiobook_tool.app_types import Sound, SttConfig, SttVariant
from tts_audiobook_tool.app_support import app_hint_util, app_memory
from tts_audiobook_tool.concat_util import ConcatUtil
from tts_audiobook_tool.model_manager import ModelManager
from tts_audiobook_tool.generation_events import (
    GenerationEvents,
    GenerationPhase,
    GenerationProgress,
    GenerationRunEnded,
    GenerationStarted,
    GenerationStats,
    ModelUnhealthy,
)
from tts_audiobook_tool.gen_timeout_util import make_backend_gen_timeout_tracker
from tts_audiobook_tool.project_support.project_util import ProjectUtil
from tts_audiobook_tool.project_support.project_voice_util import ProjectVoiceUtil
from tts_audiobook_tool.project_support.segment_transcript_util import SegmentTranscriptUtil
from tts_audiobook_tool.project_support.segment_staging_util import prune_staged_segments
from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool import readiness
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.app_support.interrupts import Interrupts
from tts_audiobook_tool.sound.sound_pipeline import SoundPipeline
from tts_audiobook_tool.sound.sound_extra_util import SoundExtraUtil
from tts_audiobook_tool.app_types.segment_transcript_data import SegmentTranscriptData
from tts_audiobook_tool.project_support.sound_segment_util import SoundSegmentUtil, get_segment_stt_info_path
from tts_audiobook_tool.state import State
from tts_audiobook_tool.stt import Stt
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.text_ops.range_string_util import RangeStringUtil
from tts_audiobook_tool.text_ops import language_util
from tts_audiobook_tool.tts import Tts
from tts_audiobook_tool.l import L
from tts_audiobook_tool.util import *
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.constants_config import *
from tts_audiobook_tool.validator import Validator
from tts_audiobook_tool.app_types.validation_result import MusicFailResult, SkippedResult, ExcessiveDurationResult, TranscriptResult, TrimmedResult, ValidationResult, WordErrorResult
from tts_audiobook_tool.transcriber import Transcriber
from tts_audiobook_tool.tts_models.voice_variation_warning import get_run_warnings


@dataclass(frozen=True)
class TtsModelError:
    message: str


@dataclass(frozen=True)
class TranscriptionError:
    message: str


GenerationResult = ValidationResult | str | TtsModelError | TranscriptionError


@dataclass(frozen=True)
class SubBatch:
    """
    One model-inference call's worth of items, all of which use a single
    voice sample.

    `voice_selection_index` is None when `GenerateUtil.generate()` resolves
    the voice itself (a single line's assignment, or a model without voice
    samples).
    """
    voice_selection_index: int | None
    items: tuple[tuple[int, int], ...]

# Number of batch iterations applied per group in the windowed word-count
# ordering used to preserve a semblance of index monotonicity.
BATCH_ITERATIONS_PER_GROUP = 5

# Number of per-batch durations kept in the rolling history used to
# extrapolate the estimated time remaining.
BATCH_DURATION_HISTORY_SIZE = 50

# The ETA is first shown once this many durations have been recorded;
# further samples only refine the rolling average.
ETA_MIN_BATCH_DURATIONS = 10


def make_consecutive_model_errors_reset_message(max_consecutive_model_errors: int) -> str:
    """Single source of the reason text for a consecutive-model-errors abort."""
    return (
        f"Too many consecutive TTS model errors ({max_consecutive_model_errors})"
    )


class GenerateUtil:

    @staticmethod
    def generate_files(
            state: State,
            indices_set: set[int],
            batch_size: int,
            is_regen: bool,
            staging_dir: str = "",
    ) -> bool:
        """
        Runs `_generate_files()`, then lets the model release run-scoped memory
        (`Tts.end_generation_run`), however the run ends.
        """
        try:
            return GenerateUtil._generate_files(state, indices_set, batch_size, is_regen, staging_dir)
        finally:
            end_generation_run_safely()

    @staticmethod
    def _generate_files(
            state: State,
            indices_set: set[int],
            batch_size: int,
            is_regen: bool,
            staging_dir: str = "",
    ) -> bool:
        """
        Subroutine for doing a series of audio generations to files
        Prints feedback at end of each item, and summary at end of loop.

        :param batch_size:
            When set to 1, batch mode is effectively disabled.
        :param staging_dir:
            When set, output is saved to this directory for later review instead
            of the project's segments directory: existing project segments are
            left untouched, redundant takes are pruned within the staging
            directory, and the project's generation range is not updated.

        Returns:
            True if ended because interrupted (user pressed control-c)
            or aborted (OOM detected or too many consecutive model errors;
            an abort also emits a ModelUnhealthy event so the main process
            hard-resets the model worker)
        """

        project = state.project
        max_retries = project.max_retries
        stt_variant = state.prefs.stt_variant
        stt_config = state.prefs.stt_config
        showed_vram_warning = False

        GenerationEvents.emit(GenerationPhase("Preparing models"))

        warm_up_result = ModelManager.warm_up_models(state)
        if warm_up_result.should_stop:
            app_support.print_warm_up_result_stop(warm_up_result)
            if warm_up_result.error:
                app_memory.gc_ram_vram()
            return True

        # Do model readiness check now that model instance exists
        instance = Tts.get_instance()
        err = readiness.get_generate_blocker_text(state, verbose=True, instance=instance)
        if err:
            ask.ask_error(err)
            return True

        # Per-voice LoRAs of the voices this run uses, validated up front
        err = get_voice_lora_blocker_text(project, indices_set)
        if err:
            ask.ask_error(err)
            return True

        # Print warnings if any, including the voice-variation note for this run's voices
        warnings = get_run_warnings(state.project, instance, indices_set)
        if warnings:
            # The TUI parses each console line independently, so style every line.
            message = "\n\n".join(
                "\n".join(Ansi.ITALICS + line for line in warning.split("\n"))
                for warning in warnings
            )
            print_feedback(message + "\n", no_preformat=True, extra_line=False)

        showed_vram_warning = app_memory.show_vram_memory_warning_if_necessary()

        # Make 'items' (tuple = phase group index, retry_count)
        sorted_indices = sorted(list(indices_set))
        GenerationEvents.emit(GenerationStarted(total=len(sorted_indices)))
        items: list[tuple[int, int]] = []
        for i in range(len(sorted_indices)):
            index = sorted_indices[i]
            items.append((index, 0))

        # Build a queue of rounds. A "round" is a group of sub-batches (a
        # "batch of batches"); each sub-batch is sent to the model as a single
        # call that can use only one voice sample.
        #
        # See build_generation_queue. With switch keys (voices whose per-voice
        # LoRAs are expensive to switch between), lines are grouped by voice and
        # same-LoRA voices kept adjacent, to minimize switches.
        is_cjk = language_util.is_cjk(state.project.language_code)
        switch_keys = get_voice_switch_keys(project, sorted_indices)
        queue, voice_of_index = build_generation_queue(
            items, project.phrase_groups,
            len(ProjectVoiceUtil.get_voice_values(project, project.get_tts_model_type())),
            batch_size, is_cjk, switch_keys,
        )

        # Metrics-related variables
        num_errored = 0
        num_failed = 0
        num_failed_music = 0
        num_improved = 0
        num_passed = 0
        num_retries = 0
        saved_indices: set[int] = set()
        word_counts: dict[int, int] = {}
        preexisting_word_error_counts = project.sound_segments.get_word_error_counts_in_generate_range()
        best_word_error_counts = dict(preexisting_word_error_counts)
        gen_val_sum_time = 0
        start_time = time.time()
        consecutive_model_errors = 0
        max_consecutive_model_errors = 5
        # Rolling per-batch duration history for the ETA extrapolation. The
        # run's first batch is never recorded (warm-up dominates it).
        batch_durations: list[float] = []
        did_skip_warmup_batch = False
        # Recalculated once per completed batch; never time-interpolated.
        eta_seconds: float | None = None

        Interrupts().set("generating")
        did_interrupt = False
        did_abort_model_errors = False

        # Audiobook generation is a top-level generation run. Start from a
        # fresh rolling-continuation context, independent of any prior run.
        Tts.clear_continuation()

        # Loop through the queue of rounds. Retries (re-added items) are
        # collected and processed at the head of the queue, as their own
        # round(s), before any further items from the main queue.
        pending_retries: list[tuple[int, int]] = []
        current_round: list[SubBatch] = []
        last_voice: int | None = None

        # The first gen may be dominated by model warm-up or download time,
        # so it alone is exempt from the watchdog. SGL-Omni uses a more
        # generous outer deadline as a last-resort client-worker backstop.
        gen_timeout_tracker = make_backend_gen_timeout_tracker()

        while True:

            if Interrupts().did_interrupt:
                did_interrupt = True
                break

            # Start a new round if needed (retries take priority over the queue)
            if not current_round:
                if pending_retries:
                    current_round = make_retry_round(
                        pending_retries, voice_of_index, batch_size, switch_keys=switch_keys,
                        current_key=switch_keys.get(last_voice) if switch_keys and last_voice is not None else None,
                    )
                    pending_retries = []
                elif queue:
                    current_round = queue.pop(0)
                else:
                    break

            sub = current_round.pop(0)

            # Make parallel arrays from 'sub'
            indices = [item[0] for item in sub.items]
            retry_counts = [item[1] for item in sub.items]
            num_retries += sum(retry_count > 0 for retry_count in retry_counts)

            # A rolling-continuation context is per voice sample, so do not
            # carry it across a voice sample change mid-run.
            if (
                sub.voice_selection_index is not None
                and last_voice is not None
                and sub.voice_selection_index != last_voice
            ):
                Tts.clear_continuation()
            last_voice = sub.voice_selection_index

            if not showed_vram_warning:
                b = app_memory.show_vram_memory_warning_if_necessary()
                if b:
                    print("\a", end="")
                    showed_vram_warning = True

            # Print item info and publish a structured progress snapshot.
            # The snapshot carries the previous batch's ETA so the header
            # does not blank the estimate during this batch's inference.
            num_processed = num_passed + num_failed + num_errored
            GenerationEvents.emit(GenerationPhase("Generating audio"))
            GenerationEvents.emit(
                GenerationProgress(
                    processed=num_processed,
                    remaining=len(sorted_indices) - num_processed,
                    total=len(sorted_indices),
                    current_indices=tuple(indices),
                    passed=num_passed,
                    failed=num_failed,
                    errored=num_errored,
                    retries=num_retries,
                    eta_seconds=eta_seconds,
                )
            )
            heading_voice_index = sub.voice_selection_index
            if heading_voice_index is None and len(indices) == 1:
                heading_voice_index = GenerateUtil.get_line_voice_index(
                    project, project.phrase_groups, indices[0]
                )
            GenerateUtil.print_batch_heading(
                indices=indices,
                voice_index=heading_voice_index,
                show_divider=True,
            )

            # Generate and validate. The VRAM sampler keeps logging snapshots
            # while the batch runs -- and while a wedged call is stuck in it --
            # so a timeout or slowdown can be correlated with the memory
            # headroom at the time (worker log: "[vram]" lines).
            gen_start_time = time.time()
            with app_support.vram_sample_scope(
                f"gen batch {num_processed + 1}/{len(sorted_indices)} "
                f"({len(indices)} prompts)"
            ), gen_timeout_tracker.scope() as gen_timeout_guard:
                results = GenerateUtil.generate_and_validate_batch(
                    state=state,
                    indices=indices,
                    phrase_groups=project.phrase_groups,
                    stt_variant=stt_variant, stt_config=stt_config,
                    force_random_seed=is_regen or any(count > 0 for count in retry_counts),
                    is_realtime=False,
                    voice_selection_index=sub.voice_selection_index,
                )
            if gen_timeout_guard.did_time_out:
                # The watchdog already reported the timeout and requested the
                # worker reset; abort the run regardless of any pending cancel.
                printt(f"{COL_ERROR}Aborting generation run")
                Tts.clear_continuation()
                did_interrupt = True
                break
            batch_gen_val_time = time.time() - gen_start_time
            gen_val_sum_time += batch_gen_val_time

            # Include diagnostics in the event: the parent may kill the worker
            # before the normal per-line logging path can run.
            oom = None
            for index, result in zip(indices, results):
                oom = GenerateUtil.make_oom_reset_event(result, index)
                if oom is not None:
                    break
            if oom is not None:
                GenerationEvents.emit(oom)
                Tts.clear_continuation()
                did_interrupt = True
                break

            # Update the rolling duration history for the ETA extrapolation.
            # The first batch is skipped (model warm-up dominates it), and a
            # batch containing a model-derived error is not representative.
            if not did_skip_warmup_batch:
                did_skip_warmup_batch = True
            elif not any(isinstance(result, TtsModelError) for result in results):
                batch_durations.append(batch_gen_val_time)
                if len(batch_durations) > BATCH_DURATION_HISTORY_SIZE:
                    batch_durations.pop(0)

            # Process and print results # TODO: separate biz n print logic
            re_adds: list[tuple[int, int]] = []

            for i, result in enumerate(results):

                is_model_error = isinstance(result, TtsModelError)
                if isinstance(result, TtsModelError):
                    error_string = result.message
                    validation_result = None
                elif isinstance(result, TranscriptionError):
                    error_string = f"Whisper transcription failed: {result.message}"
                    validation_result = None
                elif isinstance(result, str):
                    error_string = result
                    validation_result = None
                else:
                    error_string = ""
                    validation_result = result

                index = indices[i]
                phrase_group = project.phrase_groups[index]
                stt_info: SegmentTranscriptData | None = None
                should_show_viz = False
                message_lines = []

                retry_string = f" (retry #{retry_counts[i]})" if retry_counts[i] else ""
                item_line = f"{COL_ACCENT}Line {index + 1}{retry_string}:" # {COL_DEFAULT}{text_string}"
                message_lines.append(item_line)

                new_retry_count = retry_counts[i] + 1


                if error_string:
                    # Model error
                    if is_model_error:
                        consecutive_model_errors += 1
                    else:
                        consecutive_model_errors = 0
                    did_abort_model_errors = consecutive_model_errors >= max_consecutive_model_errors
                    val_line = f"{COL_ERROR}Error: {error_string}"
                    if did_abort_model_errors:
                        val_line += f"; {COL_ERROR}too many consecutive TTS model errors"
                    elif new_retry_count > max_retries:
                        num_errored += 1
                        val_line += f"; {COL_ERROR}max retries reached"
                    else:
                        re_adds.append((index, new_retry_count))
                        val_line += f"; {COL_DEFAULT}will retry"
                    message_lines.append(val_line)

                elif validation_result:
                    consecutive_model_errors = 0

                    val_line = f"{validation_result.get_ui_message_with_extras()}"
                    validation_word_error_count: int | None = None
                    if isinstance(validation_result, TranscriptResult):
                        validation_word_error_count = SegmentTranscriptUtil.make_generation_word_error_count(validation_result)
                    previous_word_error_count = best_word_error_counts.get(index, None)
                    did_improve = (
                        (is_regen or retry_counts[i] > 0)
                        and validation_word_error_count is not None
                        and previous_word_error_count is not None
                        and validation_word_error_count < previous_word_error_count
                    )
                    if did_improve:
                        num_improved += 1
                    if validation_word_error_count is not None and (
                        previous_word_error_count is None or validation_word_error_count < previous_word_error_count
                    ):
                        best_word_error_counts[index] = validation_word_error_count

                    # Modify validation ui message if needed
                    if not validation_result.is_fail:
                        if is_regen:
                            val_line = val_line.replace("Passed", f"{COL_OK}Passed")
                        else:
                            if new_retry_count > 1:
                                val_line = val_line.replace("Passed", f"{COL_OK}Passed on retry")
                    else:
                        if is_regen:
                            if isinstance(validation_result, WordErrorResult):
                                preexisting_count = preexisting_word_error_counts.get(index, None)
                                new_count = validation_result.num_errors
                                if preexisting_count is not None and validation_result.num_errors < preexisting_count:
                                    val_line += f" (improved from {preexisting_count} to {new_count} word errors)"
                                    preexisting_word_error_counts[index] = new_count
                        elif did_improve and isinstance(validation_result, WordErrorResult):
                            val_line += f" (improved from {previous_word_error_count} to {validation_result.num_errors} word errors)"

                    # Failed or not
                    if validation_result.is_fail:
                        Tts.clear_continuation()
                        if new_retry_count > max_retries:
                            num_failed += 1
                            val_line += f"; {COL_ERROR}max retries reached, tagging as failed"
                        else:
                            re_adds.append((index, new_retry_count))
                            val_line += f"; {COL_DEFAULT}will retry"
                        if isinstance(validation_result, MusicFailResult):
                            num_failed_music += 1
                    else:
                        num_passed += 1

                    # Print STT info
                    if isinstance(validation_result, TranscriptResult):
                        stt_info = SegmentTranscriptUtil.from_validation_result(
                            project=project,
                            phrase_group=phrase_group,
                            index=index,
                            validation_result=validation_result
                        )
                        should_show_viz = (
                            isinstance(validation_result, (MusicFailResult, ExcessiveDurationResult))
                            or (isinstance(validation_result, WordErrorResult) and validation_result.num_errors > 0)
                        )

                    val_line += Ansi.RESET
                    message_lines.append(val_line)

                    # Update word count metrics
                    word_counts[index] = phrase_group.num_words

                    # Save
                    err, saved_path = GenerateUtil.save_sound_and_timing_json(
                        state,
                        phrase_group,
                        index,
                        validation_result,
                        is_real_time=False,
                        voice_tag=getattr(validation_result, "voice_tag", ""),
                        stt_info=stt_info,
                        dir_path=staging_dir or None,
                    )
                    if err:
                        save_line = f"{COL_ERROR}Couldn't save file: {err} {saved_path}"
                    else:
                        saved_indices.add(index)
                        if staging_dir:
                            prune_staged_segments(staging_dir, index)
                        else:
                            project.sound_segments.delete_redundants_for(index)

                        url = saved_path
                        text = Path(saved_path).name
                        link = text_util.make_terminal_hyperlink(url=url, text=text, is_file=True)
                        save_line = f"Saved: {COL_DIM}{link}{Ansi.RESET}"

                    message_lines.append(save_line)

                printt("\n".join(message_lines))

                if validation_result:
                    printt()
                    if stt_info is not None:
                        printt(
                            text_util.combine_ansi_lines(
                                SegmentTranscriptUtil.make_stt_details_lines(
                                    stt_info,
                                    should_show_diff=should_show_viz,
                                )
                            )
                        )
                    else:
                        # Just print source text, in a similar style
                        printt(make_label_value_string("Source text", phrase_group.presentable_text.strip()))

                if i < len(results) - 1:
                    printt()

                if did_abort_model_errors:
                    break

            num_processed = num_passed + num_failed + num_errored

            if re_adds:
                # Pending retries are processed at the head of the queue,
                # as the next round(s) before any further items from the
                # main queue.
                pending_retries.extend(re_adds)

            # Extrapolate the remaining time from the rolling history, once
            # per completed batch (the consumer never interpolates it).
            # Remaining work is counted in sub-batches (one model call
            # each): the current round's remainder, the queued rounds, and
            # a ceil-estimate for the pending retries, whose items have
            # already left the main queue.
            eta_seconds = make_batch_eta_seconds(
                batch_durations,
                remaining_batches=(
                    len(current_round)
                    + sum(len(round) for round in queue)
                    + (len(pending_retries) + batch_size - 1) // batch_size
                ),
            )
            GenerationEvents.emit(
                GenerationProgress(
                    processed=num_processed,
                    remaining=len(sorted_indices) - num_processed,
                    total=len(sorted_indices),
                    passed=num_passed,
                    failed=num_failed,
                    errored=num_errored,
                    retries=num_retries,
                    eta_seconds=eta_seconds,
                )
            )

            if did_abort_model_errors:
                printt()
                GenerateUtil.print_consecutive_model_errors_message(max_consecutive_model_errors)
                GenerationEvents.emit(
                    ModelUnhealthy(
                        reason=make_consecutive_model_errors_reset_message(max_consecutive_model_errors)
                    )
                )
                Tts.clear_continuation()
                did_interrupt = True
                break

            # Memory usage is displayed by the generation header, not the
            # console; keep only the blank-line separator between batches.
            printt()

        # Update the persisted queue once per generation run, based only on files
        # that were actually saved successfully. Staged output is not part of
        # the project until the user accepts it.
        if saved_indices and not staging_dir:
            selected_indices = ProjectUtil.get_indices_to_generate(project)
            remaining_indices = selected_indices - saved_indices
            updated_range_string = RangeStringUtil.make_ranges_string(
                remaining_indices,
                len(project.phrase_groups),
            )
            if updated_range_string != project.generate_range_string:
                project.generate_range_string = updated_range_string
                save_error = project.save()
                if save_error:
                    ask.ask_error(
                        f"Couldn't save updated generation range: {save_error}",
                    )

        if did_interrupt:
            Tts.clear_continuation()

        # Print summary info
        elapsed_line = f"Elapsed: {duration_string(time.time() - start_time)}"
        divider = "-" * len(elapsed_line)
        message = f"{COL_ACCENT}{divider}\n{COL_DEFAULT}{elapsed_line}\n"

        ok = str(num_passed)
        if num_passed == len(sorted_indices):
            ok += " (all)"
        message += f"Lines saved: {COL_OK}{ok}{COL_DEFAULT}\n"
        if Stt.has_instance() and ModelManager.has_yamnet_detector():
            message += f"Num retries triggered due to detected music: {num_failed_music}\n"

        message += f"Num retries: {num_retries}\n"
        if num_improved:
            message += f"Lines improved on retry: {COL_OK}{num_improved}{COL_DEFAULT}\n"

        col = COL_ACCENT if num_failed else ""
        if num_failed:
            message += f"Lines saved, but with excess word errors: {col}{num_failed}{COL_DEFAULT}\n"
        if num_errored:
            message += f"Lines failed to generate: {COL_ERROR}{num_errored}{COL_DEFAULT}\n"
        if DEV:
            message += f"Num words: {sum(word_counts.values())}\n"
            message += f"Gen/val elapsed: {duration_string(gen_val_sum_time)}\n"
        quick_generation_completed_cleanly = (
            is_regen
            and not did_interrupt
            and num_failed == 0
            and num_errored == 0
        )
        # The batch loop is over: publish the run-end boundary before the
        # trailing summary block (whose first line is a dash rule that a
        # Textual consumer promotes to a full-width closing divider).
        GenerationEvents.emit(GenerationRunEnded())
        if not quick_generation_completed_cleanly:
            printt(message)

        # Prevent rolling-continuation state from leaking into a later run when
        # this run ends successfully without a paragraph/section break.
        Tts.clear_continuation()

        Interrupts().clear()
        return did_interrupt

    @staticmethod
    def generate_and_validate_batch(
        state: State,
        indices: list[int],
        phrase_groups: list[PhraseGroup],
        stt_variant: SttVariant,
        stt_config: SttConfig,
        force_random_seed: bool,
        is_realtime: bool,
        is_skip_reason_buffer: bool=False,
        voice_selection_index: int | None=None
    ) -> list[GenerationResult]:
        """
        Generates and validates a batch of prompts from the Project text.
        Prints updates and returns a validation result or error for each prompt.

        :param indices:
            When length is 1, batch mode is disabled
        :param voice_selection_index:
            When set, all items in the batch are generated with this voice
            sample (a batch must be voice-homogeneous). When None, the voice
            is resolved by the existing logic inside `generate()`.
        """

        project = state.project
        save_debug_files = state.prefs.save_debug_files

        # Set print color to dim during any model inference printouts
        print(f"{COL_DIM}", end="")

        # Generate:
        gen_start_time = time.time()
        gen_results = GenerateUtil.generate(
            project=project,
            indices=indices,
            phrase_groups=phrase_groups,
            force_random_seed=force_random_seed,
            is_realtime=is_realtime,
            save_debug_files=save_debug_files,
            print_generation_request=True,
            print_params=True,
            voice_selection_index=voice_selection_index
        )
        printt() # Restore print color, print blank line

        # Print speed info
        print_speed_info(time.time() - gen_start_time, gen_results)

        # Should skip or not
        skip_reason = Stt.should_skip(state, is_skip_reason_buffer)
        if skip_reason:
            GenerationEvents.emit(GenerationPhase("Processing generated audio"))

        num_transcribed = 0
        num_transcription_failures = 0
        transcription_seconds = 0.0
        results: list[GenerationResult] = []

        for i, gen_result in enumerate(gen_results):

            index = indices[i]

            if isinstance(gen_result, TtsModelError):
                err = gen_result.message
                printt(f"{COL_ERROR}Error: {err}")
                results.append(gen_result)
                continue

            if isinstance(gen_result, str):
                err = gen_result
                printt(f"{COL_ERROR}Error: {err}")
                results.append(err)
                continue

            sound, start_trim_time, end_trim_time, original_duration, token_noise_trim_time, voice_tag = gen_result

            if skip_reason:
                validation_result = SkippedResult(sound=sound, message=skip_reason)
                validation_result.generated_start_trim_time = start_trim_time
                validation_result.generated_end_trim_time = end_trim_time
                validation_result.generated_trim_original_duration = original_duration
                validation_result.trailing_token_noise_trim_time = token_noise_trim_time
                validation_result.voice_tag = voice_tag
                results.append((validation_result))
                continue

            # Transcribe
            if not (num_transcribed or num_transcription_failures):
                GenerationEvents.emit(GenerationPhase("Transcribing and validating"))
            transcription_start = time.monotonic()
            transcription = Transcriber.transcribe_to_words(
                sound, project.language_code, stt_variant, stt_config
            )
            transcription_seconds += time.monotonic() - transcription_start
            if isinstance(transcription, str):
                num_transcription_failures += 1
                results.append(TranscriptionError(transcription))
                continue
            num_transcribed += 1

            # Validate
            text = phrase_groups[ indices[i] ].spoken_text(project.language_code)
            validation_result = Validator.validate(
                sound, text, transcription, project.language_code, strictness=project.strictness
            )
            validation_result.generated_start_trim_time = start_trim_time
            validation_result.generated_end_trim_time = end_trim_time
            validation_result.generated_trim_original_duration = original_duration
            validation_result.trailing_token_noise_trim_time = token_noise_trim_time
            validation_result.voice_tag = voice_tag
            results.append(validation_result)

            if save_debug_files and isinstance(validation_result, TrimmedResult):
                GenerateUtil.save_debug_sound(
                    project=project,
                    index=index,
                    label="trim",
                    sound=validation_result.sound,
                    is_realtime=is_realtime
                )

        if num_transcribed or num_transcription_failures:
            printt(
                f"{COL_DEFAULT}Transcription took {transcription_seconds:.1f}s "
                f"({num_transcribed} succeeded, {num_transcription_failures} failed)"
            )

        printt()

        return results

    @staticmethod
    def generate(
            project: Project,
            indices: list[int],
            phrase_groups: list[PhraseGroup],
            force_random_seed: bool,
            is_realtime: bool,
            save_debug_files: bool,
            print_generation_request: bool = False,
            print_params: bool = False,
            voice_selection_index: int | None = None
        ) -> list[tuple[Sound, float | None, float | None, float, float | None, str] | str | TtsModelError]:
        """
        Core audio generation function.

        Returns a list of "results" (same length as that of prompt_text),
        where each result is either a generated Sound or an error string.
        The Sound is trimmed for silence and peak-normalized.

        param indices:
            Use a one-element list to not generate in batch mode
        param voice_selection_index:
            When set, all items are generated with this voice sample (the
            batch must be voice-homogeneous). When None, a single item uses
            its line's assigned voice.
        """

        if len(indices) == 0:
            raise ValueError("Indices cannot be empty")
        if len(indices) > 1 and not project.get_tts_model_type().can_batch():
            raise ValueError("Logic error - Model does not support batching")

        # Make prompts (parallel list to indices)
        prompts = []
        for index in indices:
            prompt = GenerateUtil.phrase_group_to_prompt(phrase_groups[index], project)
            prompts.append(prompt)

        # Generate
        voice_tag = ""
        if Tts.get_active_type().id == "none":
            result = "No active TTS model"
        else:
            voice_values = ProjectVoiceUtil.get_voice_values(project, project.get_tts_model_type())
            if voice_selection_index is None:
                if not voice_values:
                    voice_selection_index = 0
                elif len(indices) > 1:
                    raise ValueError(
                        "Logic error - A multi-item batch must be split into "
                        "per-voice sub-batches with explicit "
                        "voice_selection_index values (see make_multi_voice_rounds)"
                    )
                else:
                    # Invalid (presumably stale) assignments fall back to voice 0.
                    voice_selection_index = ProjectVoiceUtil.get_effective_voice_index(
                        phrase_groups[indices[0]].voice_index, len(voice_values),
                    )
            voice_tag = Tts.get_voice_tag_for_selection_index(project, voice_selection_index)
            result = Tts.generate_using_project(
                project,
                prompts,
                force_random_seed,
                voice_selection_index=voice_selection_index,
                print_generation_request=print_generation_request,
                print_params=print_params
            )

        # `result` is either n generated Sounds or a single error string
        if isinstance(result, str):
            Tts.clear_continuation()
            return [TtsModelError(result) for _ in range(len(prompts))] # return n model errors

        sounds = [result] if isinstance(result, Sound) else result

        results: list[tuple[Sound, float | None, float | None, float, float | None, str] | str | TtsModelError] = [] # TODO: Revisit

        for i, sound in enumerate(sounds):

            if isinstance(sound, str):
                result = TtsModelError(sound)
                results.append(result)
                Tts.clear_continuation()
                Tts.clear_continuation_if_reason(phrase_groups[indices[i]].last_reason)
                continue

            if sound.data.size == 0:
                result = "Model output is empty, discarding"
                Tts.clear_continuation()
            elif np.sum(np.isnan(sound.data)) > 0:
                result = "Model outputted NaN, discarding"
                Tts.clear_continuation()
            else:
                # Save "raw" output
                if save_debug_files:
                    GenerateUtil.save_debug_sound(project, indices[i], "raw", sound, is_realtime=is_realtime)

                # Trim silence ends and peak-normalize
                sound, start_trim_time, end_trim_time, original_duration = SoundPipeline.apply_generate_post_processing_with_info(sound)
                token_noise_trim_time = None

                # Trim model-specific short token-like trailing artifacts.
                # Done before STT transcription so timestamps match the final audio.
                if sound.data.size > 0 and Tts.get_model_support(project).should_trim_trailing_token_noise(project, Tts.get_instance_if_exists()):
                    pre_token_noise_trim_duration = sound.duration
                    if save_debug_files:
                        GenerateUtil.save_debug_sound(project, indices[i], "pre_token_noise_trim", sound, is_realtime=is_realtime)
                    trimmed_sound = SoundExtraUtil.trim_trailing_token_noise(sound)
                    if len(trimmed_sound.data) != len(sound.data):
                        sound = trimmed_sound
                        token_noise_trim_time = pre_token_noise_trim_duration - sound.duration
                        if save_debug_files:
                            GenerateUtil.save_debug_sound(project, indices[i], "post_token_noise_trim", sound, is_realtime=is_realtime)

                # Internal silence gap limiting is not done here: it happens when
                # concatenating, so re-concatenating saved audio with a different
                # threshold doesn't need a regeneration pass. Saved audio is
                # therefore un-cut, which is also what STT timestamps are recorded
                # against.

                if sound.data.size == 0:
                    result = "Model output is silence, discarding"
                    Tts.clear_continuation()
                else:
                    result = (sound, start_trim_time, end_trim_time, original_duration, token_noise_trim_time, voice_tag)

            results.append(result)
            Tts.clear_continuation_if_reason(phrase_groups[indices[i]].last_reason)

        return results

    @staticmethod
    def make_oom_reset_event(result: GenerationResult, index: int) -> ModelUnhealthy | None:
        if isinstance(result, TranscriptionError):
            message = result.message
            reason = f"Whisper ran out of memory while validating line {index + 1}"
        elif isinstance(result, TtsModelError):
            message = result.message
            reason = f"TTS model ran out of memory while generating line {index + 1}"
        elif isinstance(result, str):
            message = result
            reason = f"Ran out of memory while processing line {index + 1}"
        else:
            return None

        if not is_oom_error_message(message):
            return None
        return ModelUnhealthy(reason=f"{reason}: {message}")

    @staticmethod
    def print_consecutive_model_errors_message(max_consecutive_model_errors: int) -> None:
        printt(
            f"{COL_ERROR}Stopping generation: "
            f"Too many consecutive TTS model errors ({max_consecutive_model_errors})."
        )
        printt()

    @staticmethod
    def phrase_group_to_prompt(phrase_group: PhraseGroup, project: Project) -> str:

        prompt = phrase_group.spoken_text(project.language_code)
        return prompt

    @staticmethod
    def save_sound_and_timing_json(
        state: State,
        phrase_group: PhraseGroup,
        index: int,
        validation_result: ValidationResult,
        is_real_time: bool,
        voice_tag: str = "",
        stt_info: SegmentTranscriptData | None = None,
        dir_path: str | None = None,
        sound: Sound | None = None,
    ) -> tuple[str, str]:
        """
        Saves sound segment and timing info json
        Returns error string (if any), saved file path

        :param dir_path:
            Output directory; defaults to the project's realtime or segments
            directory. The sidecar json is always saved alongside the sound.
        :param sound:
            Audio to save instead of `validation_result.sound`. Realtime uses
            this to save what was actually played (it writes no sidecar).
        """

        project = state.project

        # Save sound
        if not dir_path:
            dir_path = project.realtime_path if is_real_time else project.sound_segments_path
        os.makedirs(dir_path, exist_ok=True)

        file_name = SoundSegmentUtil.make_file_name(
            index=index,
            phrase_group=phrase_group,
            project=project,
            validation_result=validation_result,
            tts_model_type=project.get_tts_model_type().value,
            is_real_time=is_real_time,
            voice_tag=voice_tag,
        )
        sound_path = os.path.join(dir_path, file_name)

        err = SoundFileUtil.save_flac(sound if sound is not None else validation_result.sound, sound_path)
        if err:
            return err, sound_path

        if not is_real_time and isinstance(validation_result, TranscriptResult):
            # Make STT/timing sidecar and save to 'parallel' json file
            info = stt_info or SegmentTranscriptUtil.from_validation_result(
                project=project,
                phrase_group=phrase_group,
                index=index,
                validation_result=validation_result
            )
            json_path = get_segment_stt_info_path(sound_path)
            err = SegmentTranscriptUtil.save(json_path, info)
            if err:
                printt(COL_ERROR + str(json_path))
                printt(COL_ERROR + err)

        return "", sound_path

    @staticmethod
    def get_line_voice_index(
        project: Project, phrase_groups: list[PhraseGroup], index: int
    ) -> int | None:
        """
        The voice sample index a single line will be generated with (same
        fallback as `generate()`), or None for a model without voice samples.
        """
        voice_values = ProjectVoiceUtil.get_voice_values(project, project.get_tts_model_type())
        if not voice_values:
            return None
        return ProjectVoiceUtil.get_effective_voice_index(
            phrase_groups[index].voice_index, len(voice_values)
        )

    @staticmethod
    def print_batch_heading(
        indices: list[int],
        voice_index: int | None = None,
        show_divider: bool = True,
    ) -> None:

        line_noun = make_noun("line", "lines", len(indices))
        if len(indices) <= 4:
            indices_string = ", ".join(str(item + 1) for item in indices)
        else:
            index_strings = [str(item + 1) for item in indices[:3]]
            num_more = len(indices) - 3
            indices_string = f"{', '.join(index_strings)}, +{num_more} more"
        processing_string = f"Processing {line_noun} {indices_string}"
        if voice_index is not None:
            processing_string += f" {COL_DIM}(voice {voice_index + 1}){COL_DEFAULT}"

        if show_divider:
            print_accent_separator(processing_string)
        else:
            printt(f"{COL_ACCENT}{processing_string}")
            printt()

    @staticmethod
    def save_debug_sound(project: Project, index: int, label: str, sound: Sound, is_realtime: bool):
        """
        Save a sound as a labeled FLAC file for debugging purposes.
        Written to the project's realtime directory if `is_realtime`, otherwise to the
        sound segments directory.
        """
        dir_path = project.realtime_path if is_realtime else project.sound_segments_path
        os.makedirs(dir_path, exist_ok=True)
        index_string = str(index + 1).zfill(5)
        timestamp = SoundSegmentUtil.make_timestamp_string()

        # Use same start of filename as sound segment files
        if is_realtime:
            file_name = f"[{timestamp}] [{index_string}] [{label}].flac"
        else:
            file_name = f"[{index_string}] [{timestamp}] [{label}].flac"
        path = os.path.join(dir_path, file_name)
        _ = SoundFileUtil.save_flac(sound, path)

    @staticmethod
    def do_generate_using_project_and_state(state: State) -> None:
        """ Generate queued project items and run configured completion actions. """

        indices = ProjectUtil.get_selected_indices_not_generated(state.project)
        if not indices:
            return

        # Show pre-inference hint/warning if necessary
        should_continue = app_hint_util.show_pre_inference_hints(state.prefs, state.project)
        if not should_continue:
            return

        # Main-process UI flow only; see the lazy-import note above.
        from tts_audiobook_tool.menus.voice.voice_menu_shared import VoiceMenuShared
        voice_indices = ProjectVoiceUtil.get_job_voice_indices(state.project, indices)
        if not VoiceMenuShared.validate_voices(state, voice_indices=voice_indices):
            return

        from tts_audiobook_tool.textual.generation_app import run_generation_app
        generation_result = run_generation_app(
            state=state,
            indices=indices,
            batch_size=ProjectVoiceUtil.get_batch_size(state.project),
        )
        if not generation_result.completed:
            return

        app_support.play_done_sound()

        if state.project.gen_auto_concat:
            printt()
            ConcatUtil.auto_concat_after_generation(state)

# ---

def print_speed_info(gen_elapsed: float, gen_results: list) -> None:

    # Elapsed
    message = f"Generated audio in {gen_elapsed:.1f}s"

    # Cumulative duration, speed
    num_sounds = 0
    cum_duration = 0.0
    for item in gen_results:
        if isinstance(item, tuple) and isinstance(item[0], Sound):
            sound = item[0]
            num_sounds += 1
            cum_duration += sound.duration
        elif isinstance(item, Sound):
            num_sounds += 1
            cum_duration += item.duration
    if num_sounds == len(gen_results):
        message += f"; sound duration: {cum_duration:.1f}s; "
        gen_elapsed = max(gen_elapsed, 0.1)
        raw_speed = cum_duration / gen_elapsed
        speed = min(raw_speed, 99.9)
        speed_str = f"{speed:.1f}"
        if speed == 99.9:
            speed_str += "+"
        speed_str += "x"
        message += f"speed: {speed_str}"
        # Publish structured stats only when every result produced audio,
        # mirroring the console message; a partial batch has no meaningful
        # realtime factor (failed results contribute no audio duration).
        realtime_factor = gen_elapsed / cum_duration if cum_duration > 0 else 0.0
        GenerationEvents.emit(
            GenerationStats(
                generation_seconds=gen_elapsed,
                audio_seconds=cum_duration,
                realtime_factor=realtime_factor,
                speed_factor=raw_speed,
            )
        )

    print(message)

def make_batch_eta_seconds(
        batch_durations: list[float],
        remaining_batches: int) -> float | None:
    """
    Extrapolates the estimated remaining seconds of a generation run from
    the rolling per-batch duration history. Returns None until at least
    ETA_MIN_BATCH_DURATIONS samples exist; the history itself holds at
    most BATCH_DURATION_HISTORY_SIZE entries.
    """
    if len(batch_durations) < ETA_MIN_BATCH_DURATIONS:
        return None
    average = sum(batch_durations) / len(batch_durations)
    return average * remaining_batches

def print_eta(saved_elapsed: list[float], num_left) -> None:

    MIN_SAMPLES = 5
    if len(saved_elapsed) < MIN_SAMPLES or num_left <= 0:
        return

    MAX_SAMPLES = 50
    i_start = len(saved_elapsed) - MAX_SAMPLES
    i_start = max(i_start, 0)
    i_end = len(saved_elapsed)
    sum = 0
    for i in range(i_start, i_end):
        elapsed = saved_elapsed[i]
        sum += elapsed
    num_samples = i_end - i_start
    avg = sum / num_samples
    eta = num_left * avg
    printt(f"Est. time remaining: {duration_string(eta)}")

def bucket_items(
        items: list[tuple[int, int]],
        phrase_groups: list[PhraseGroup],
        batch_size: int) -> list[tuple[int, int]]:
    """
    Returns a copy of `items`, sorted by phrase group word count in an alternating
    descending/ascending pattern. Reason for sorting in groups is to preserve the
    ordering of items to some extent. Does not "bucket" per-se.

    Params:
        items: list of tuples (phase group index, retry_count),
               which should be sorted by index
    """

    # Make copy of items, but with added element for word count
    triplets: list[tuple[int, int, int]] = []

    for index, retry_count in items:
        phrase_group = phrase_groups[index]
        num_words = phrase_group.num_words
        triplet = (index, retry_count, num_words)
        triplets.append(triplet)

    group_size = batch_size * BATCH_ITERATIONS_PER_GROUP
    is_descending = True

    # Create a copy of triplets which is sorted in groups of size group_size,
    # alternating between descending and ascending.
    grouped_triplets = []
    for i in range(0, len(triplets), group_size):
        group = triplets[i:i + group_size]
        group.sort(key=lambda x: x[2], reverse=is_descending)
        grouped_triplets.extend(group)
        is_descending = not is_descending

    # "Extract" the index and retry count elements
    sorted_items = []
    for index, retry_count, _ in grouped_triplets:
        sorted_items.append( (index, retry_count) )
    return sorted_items

def effective_voice_indices(
        phrase_groups: list[PhraseGroup],
        indices: list[int],
        num_voice_values: int,
) -> dict[int, int]:
    """
    Maps each item index to the voice sample index that `GenerateUtil.generate`
    will actually use for that line.

    A stale out-of-range per-line selection falls back to voice sample index 0.
    """
    return {
        index: ProjectVoiceUtil.get_effective_voice_index(phrase_groups[index].voice_index, num_voice_values)
        for index in indices
    }

def end_generation_run_safely() -> None:
    """`Tts.end_generation_run()`, logging (not raising) a failure, so it can't mask a run's own outcome."""
    try:
        Tts.end_generation_run()
    except Exception as e:
        L.e(f"end_generation_run failed: {type(e).__name__}: {e}")


def get_voice_lora_blocker_text(project: Project, phrase_indices: Iterable[int] | None) -> str:
    """Problems with the per-voice LoRAs of the voices these lines use
    (`TtsBaseModel.prepare_voice_loras`), as one message, or ""."""
    if Tts.get_model_support(project).voice_lora_mode(project) == "none":
        return ""
    voice_indices = [
        index for index in ProjectVoiceUtil.get_job_voice_indices(project, phrase_indices)
        if ProjectVoiceUtil.active_voice_lora(project, project.voice_references[index]) is not None
    ]
    if not voice_indices:
        return ""
    problems = Tts.get_instance().prepare_voice_loras(project, voice_indices)
    return "\n".join(problems)


SwitchKeys = dict[int, Hashable]


def get_voice_switch_keys(project: Project, phrase_indices: Iterable[int]) -> SwitchKeys | None:
    """
    For a model whose per-voice LoRAs are expensive to switch between (`voice_lora_mode`
    "merged"), each voice slot's switch key: its active LoRA's (target, strength), or None
    for no LoRA. None (no reordering) unless the job's voices have more than one distinct key.
    """
    support = Tts.get_model_support(project)
    if support.voice_lora_mode(project) != "merged":
        return None
    voices = project.voice_references
    keys: SwitchKeys = {}
    for index, voice in enumerate(voices):
        lora = ProjectVoiceUtil.active_voice_lora(project, voice)
        keys[index] = (lora.target, lora.strength) if lora is not None else None
    job_voices = ProjectVoiceUtil.get_job_voice_indices(project, phrase_indices)
    if len({keys[index] for index in job_voices if index in keys}) < 2:
        return None
    return keys


def build_generation_queue(
        items: list[tuple[int, int]],
        phrase_groups: list[PhraseGroup],
        num_voice_values: int,
        batch_size: int,
        is_cjk: bool,
        switch_keys: SwitchKeys | None = None,
) -> tuple[list[list[SubBatch]], dict[int, int] | None]:
    """
    Builds the queue of rounds, and the line -> voice map used for retries (None when
    voices are resolved per line in `generate()`). A "round" is a group of sub-batches
    (a "batch of batches"); each sub-batch is sent to the model as a single call that
    can use only one voice sample.

    When batching with voice samples, lines are grouped into per-voice sub-batches by
    their assigned voice (see make_multi_voice_rounds). With `switch_keys`
    (get_voice_switch_keys), lines are grouped by voice even at batch size 1 (in book
    order within a voice), and voices are ordered to minimize switches between keys.
    Otherwise the queue degenerates to the single-voice shape: a flat, optionally
    word-count-bucketed list of items chunked into sub-batches of batch_size, and
    generate() resolves each voice.
    """
    voice_of_index: dict[int, int] | None = None
    if num_voice_values and (batch_size > 1 or switch_keys is not None):
        voice_of_index = effective_voice_indices(
            phrase_groups, [index for index, _ in items], num_voice_values
        )
    if voice_of_index is not None:
        queue = make_multi_voice_rounds(
            items, phrase_groups, voice_of_index, batch_size,
            sort_by_words=not is_cjk and batch_size > 1,
            switch_keys=switch_keys,
        )
    else:
        if batch_size > 1 and not is_cjk:
            items = bucket_items(items, phrase_groups, batch_size)
        queue = make_single_voice_rounds(items, batch_size)
    return queue, voice_of_index


def order_voices_by_switch_key(
        voice_order: list[int], switch_keys: SwitchKeys, first_key: Hashable | None = None, has_first: bool = False,
) -> list[int]:
    """
    Reorders voices so voices with the same switch key are adjacent: keys in order of
    first appearance (voices keep their order within a key), except that `first_key`,
    when `has_first` and present, goes first (the key already in effect).
    """
    key_order: list[Hashable] = []
    by_key: dict[Hashable, list[int]] = {}
    for voice in voice_order:
        key = switch_keys.get(voice)
        if key not in by_key:
            by_key[key] = []
            key_order.append(key)
        by_key[key].append(voice)
    if has_first and first_key in by_key:
        key_order.remove(first_key)
        key_order.insert(0, first_key)
    return [voice for key in key_order for voice in by_key[key]]


def make_single_voice_rounds(
        items: list[tuple[int, int]],
        batch_size: int,
) -> list[list[SubBatch]]:
    """
    Wraps a flat (possibly word-count-bucketed) queue into a list of rounds,
    each holding a single voice-less sub-batch of up to `batch_size` items.
    The voice is resolved inside `GenerateUtil.generate()` (the single line's
    assignment, or voice 1 for a model without voice samples).
    """
    return [
        [SubBatch(voice_selection_index=None, items=tuple(items[i:i + batch_size]))]
        for i in range(0, len(items), batch_size)
    ]

def make_multi_voice_rounds(
        items: list[tuple[int, int]],
        phrase_groups: list[PhraseGroup],
        voice_of_index: dict[int, int],
        batch_size: int,
        sort_by_words: bool,
        switch_keys: SwitchKeys | None = None,
) -> list[list[SubBatch]]:
    """
    Builds a queue of rounds for a batched project with voice samples
    (or, with `switch_keys`, any project with voice values).
    Each round is a group of per-voice sub-batches ("batches of batches");
    each sub-batch holds at most `batch_size` items that all share one voice
    sample, so each can be sent to the model as a single call.

    The single-speaker windowing principle is applied within practical limits:
    items are walked in index-sorted windows of
    `batch_size * BATCH_ITERATIONS_PER_GROUP * num_voices` items, so each
    voice keeps a comparable per-window share as the single-speaker path.
    Within a window, each voice's items are sorted by word count (alternating
    descending/ascending per window) to pack similar-duration sub-batches
    together, keeping the overall order roughly in book order.

    Params:
        items: (phase group index, retry_count) tuples, sorted by index
        voice_of_index: map from index to voice sample index (see
            effective_voice_indices)
        sort_by_words: False for CJK projects (no word-count sorting)
        switch_keys: voice -> key of an expensive model-side switch (eg a merged
            per-voice LoRA). Each round's voices are then grouped by key, starting
            with the key the previous round ended on (order_voices_by_switch_key),
            so a round costs at most (distinct keys - 1) switches beyond its first.
    """
    if not items:
        return []

    distinct_voices = {voice_of_index[index] for index, _ in items}
    window_size = batch_size * BATCH_ITERATIONS_PER_GROUP * len(distinct_voices)

    rounds: list[list[SubBatch]] = []
    is_descending = True
    last_key: Hashable | None = None
    has_last_key = False

    for i in range(0, len(items), window_size):
        window = items[i:i + window_size]

        # Group the window's items by voice, in order of first appearance so
        # that a round's sub-batches stay roughly in book order.
        by_voice: dict[int, list[tuple[int, int]]] = {}
        voice_order: list[int] = []
        for item in window:
            voice = voice_of_index[item[0]]
            if voice not in by_voice:
                by_voice[voice] = []
                voice_order.append(voice)
            by_voice[voice].append(item)

        if switch_keys is not None:
            voice_order = order_voices_by_switch_key(voice_order, switch_keys, last_key, has_last_key)
            last_key, has_last_key = switch_keys.get(voice_order[-1]), True

        sub_batches: list[SubBatch] = []
        for voice in voice_order:
            group = by_voice[voice]
            if sort_by_words:
                group.sort(key=lambda item: phrase_groups[item[0]].num_words, reverse=is_descending)
            for j in range(0, len(group), batch_size):
                sub_batches.append(SubBatch(
                    voice_selection_index=voice,
                    items=tuple(group[j:j + batch_size]),
                ))
        rounds.append(sub_batches)
        is_descending = not is_descending

    return rounds

def make_retry_round(
        items: list[tuple[int, int]],
        voice_of_index: dict[int, int] | None,
        batch_size: int,
        switch_keys: SwitchKeys | None = None,
        current_key: Hashable | None = None,
) -> list[SubBatch]:
    """
    Builds a single round from pending retries (re-added items). Items keep
    the order they were produced in and are grouped by voice sample (when
    `voice_of_index` is set); no word-count re-bucketing is
    done, matching the single-speaker behavior of processing re-adds promptly.
    With `switch_keys`, voices are grouped by key, starting with `current_key`
    (the one in effect; see order_voices_by_switch_key).
    """
    if voice_of_index is None:
        groups: list[tuple[int | None, list[tuple[int, int]]]] = [(None, list(items))]
    else:
        by_voice: dict[int, list[tuple[int, int]]] = {}
        for item in items:
            by_voice.setdefault(voice_of_index[item[0]], []).append(item)
        voices = sorted(by_voice)
        if switch_keys is not None:
            voices = order_voices_by_switch_key(voices, switch_keys, current_key, True)
        groups = [(voice, by_voice[voice]) for voice in voices]

    sub_batches: list[SubBatch] = []
    for voice, group in groups:
        for i in range(0, len(group), batch_size):
            sub_batches.append(SubBatch(
                voice_selection_index=voice,
                items=tuple(group[i:i + batch_size]),
            ))
    return sub_batches
