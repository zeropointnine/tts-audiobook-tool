from __future__ import annotations

import ntpath

from tts_audiobook_tool import app_support, ask, text_util
from tts_audiobook_tool.app_support import hints
from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsDiscovery
from tts_audiobook_tool.app_types import Hint
from tts_audiobook_tool.app_types.voice import Voice
from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind
from tts_audiobook_tool.tts_models.model_support import max_words_exceeds_recommended
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.model_worker_protocol import ModelStateSnapshot
from tts_audiobook_tool.project_support.project_voice_util import ProjectVoiceUtil
from tts_audiobook_tool.sound.audio_meta_util import AudioMetaUtil
from tts_audiobook_tool.state import PendingBindingNotice, PendingTtsModelChange, State
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType
from tts_audiobook_tool.util import *


class MenuStatus:
    """
    Prints "menu status block" at top of console when in "clear screen mode"
    """

    @staticmethod
    def prepare_tts(state: State) -> None:
        """Reconcile before building menu items or displaying project metadata."""
        from tts_audiobook_tool.tts import Tts, TtsSelectionChangeReason

        previous_id = state.project.tts_model_type
        previous_server_id = state.project.audio_cpp_model_id
        # Captured first: reconciling to a new audio.cpp entry overwrites it.
        last_audio_cpp = (state.project.last_audio_cpp_model_type, state.project.last_audio_cpp_model_id)
        change = Tts.reconcile_project_selection(state.project)
        changed = change.model if change is not None else None
        if changed is not None and state.project.dir_path:
            error = state.project.save()
            if error:
                ask.ask_error(error)
        MenuStatus._queue_binding_notice(state, Tts.bind_project(state.project))
        local_startup_finished = (
            not Tts.is_remote_mode() and getattr(state, "has_shown_main_menu", False)
            and not getattr(state, "pending_project_load_checks", False)
        )
        if getattr(state, "has_shown_tts_model_hint", False) or local_startup_finished or (
            changed is not None and changed.id == "none" and not Tts.is_remote_mode()
        ):
            state.pending_tts_model_change = None
        elif change is not None and changed is not None:
            pending = getattr(state, "pending_tts_model_change", None)
            coalesce = pending is not None and pending.new_model_id == previous_id
            old_id = pending.old_model_id if pending is not None and coalesce else previous_id
            old_server_id = pending.old_audio_cpp_model_id if pending is not None and coalesce else previous_server_id
            new_server_id = state.project.audio_cpp_model_id
            remembered = change.reason in (TtsSelectionChangeReason.RESTORED_AUDIO_CPP,
                                           TtsSelectionChangeReason.LAST_AUDIO_CPP_UNAVAILABLE)
            entry_replaced = change.reason is TtsSelectionChangeReason.SAVED_ENTRY_UNAVAILABLE
            if remembered:
                # Restoring, or failing to restore, the remembered audio.cpp
                # entry is always worth a notice, even from an unselected project.
                announce = old_id != changed.id
            elif entry_replaced:
                # The saved exact entry is gone; even a same-type entry is a change.
                announce = (old_id, old_server_id) != (changed.id, new_server_id)
            else:
                # Clearing selection only announces an unavailable audio.cpp model.
                announce = old_id not in ("none", changed.id) and (
                    changed.id != "none"
                    or TtsModelType.get_by_id(old_id).value.backend_kind is TtsBackendKind.AUDIO_CPP
                )
            state.pending_tts_model_change = (
                PendingTtsModelChange(
                    old_id, changed.id, change.reason.value,
                    *(last_audio_cpp if remembered else ("", "")),
                    # Exact entries are named only when the entry itself changed.
                    old_audio_cpp_model_id=old_server_id if entry_replaced else "",
                    new_audio_cpp_model_id=new_server_id if entry_replaced else "",
                )
                if announce else None
            )

    @staticmethod
    def _queue_binding_notice(state: State, issue: object) -> None:
        """Queue a one-time FYI for an entry failure or incompatible process mode.

        Ordinary history is once per project load, shared with model-change
        notices. Only ambiguity re-arms per (selection, server URL, issue).
        The status row keeps current-state details while an issue persists.
        """
        from tts_audiobook_tool.tts import Tts, TtsBindingIssue

        project = state.project
        if Tts.is_remote_mode() and project.get_tts_model_type().value.backend_kind is TtsBackendKind.LOCAL:
            # Keep the saved-model FYI eligible while discovery is offline.
            issue = TtsBindingIssue("TTS model", _make_last_model_notice(project.tts_model_type), kind="local_in_remote")
        if (not isinstance(issue, TtsBindingIssue) or not Tts.is_remote_mode()
                or (issue.kind != "ambiguous_entry" and getattr(state, "has_shown_tts_model_hint", False))):
            state.binding_notice_key = None
            state.pending_binding_notice = None
            return
        key = (project.tts_model_type, project.audio_cpp_model_id, RemoteTtsDiscovery.get_base_url(), issue.verbose)
        if key == getattr(state, "binding_notice_key", None):
            return
        state.binding_notice_key = key
        state.pending_binding_notice = PendingBindingNotice(
            project.tts_model_type, project.audio_cpp_model_id, issue.kind, issue.verbose, issue.server_ids)

    @staticmethod
    def show_pending_binding_hint(state: State) -> None:
        pending = getattr(state, "pending_binding_notice", None)
        if pending is None:
            return
        state.pending_binding_notice = None
        from tts_audiobook_tool.tts import Tts
        if not Tts.is_remote_mode() or (state.project.tts_model_type, state.project.audio_cpp_model_id) != (
                pending.model_id, pending.audio_cpp_model_id):
            return
        if pending.kind == "ambiguous_entry":
            name = _make_model_name(pending.model_id, pending.audio_cpp_model_id)
            text = (f"Several server entries match this project's TTS model, {name}:\n"
                    f"{', '.join(pending.server_ids)}.\nSelect one in Model settings > TTS model.")
        else:
            if getattr(state, "has_shown_tts_model_hint", False):
                return
            text = _make_last_model_notice(pending.model_id)
        if text:
            hints.print_hint(Hint("", "FYI", text))
            if pending.kind != "ambiguous_entry":
                state.has_shown_tts_model_hint = True

    @staticmethod
    def show_pending_project_hints(state: State, *, is_first_main_menu: bool = False) -> None:
        """Run shared project-load checks once, after rendering a complete menu."""
        MenuStatus.show_pending_tts_model_hint(state, is_first_main_menu=is_first_main_menu)
        MenuStatus.show_pending_binding_hint(state)
        if not getattr(state, "pending_project_load_checks", False):
            return
        if not is_first_main_menu and not getattr(state, "has_shown_main_menu", False):
            return
        state.pending_project_load_checks = False

        from tts_audiobook_tool.tts import Tts

        model = state.project.get_tts_model_type()
        if Tts.is_remote_mode() and model.value.backend_kind is TtsBackendKind.LOCAL:
            # Saved local settings are not recommendations for this runtime.
            return
        max_duration = model.value.ui.get("voice_sample_max_duration_s")
        if max_duration is not None:
            count = 0
            entries = state.project.voice_references
            for index, voice in enumerate(ProjectVoiceUtil.get_voice_values(state.project, model)):
                if not voice:
                    continue
                # An active crop is what generation uses, so its (shorter)
                # duration is what this hint should measure.
                entry = entries[index] if index < len(entries) else Voice(voice)
                path = ProjectVoiceUtil.effective_voice_file_path(state.project, entry)
                duration = AudioMetaUtil.get_audio_duration(path)
                if duration is not None and duration > max_duration:
                    count += 1
            if count:
                samples = "is 1 sample" if count == 1 else f"are {count} samples"
                verb = "exceeds" if count == 1 else "exceed"
                hints.print_hint(Hint("", "FYI", (
                    f"The current model's recommended duration for voice clone samples is {max_duration:g}s,\n"
                    f"but there {samples} for this project that {verb} that value."
                )))

        if model.id == "none" or not state.project.phrase_groups:
            return
        limit = Tts.get_model_support(state.project).get_max_words_range_reco(state.project)[1]
        max_words = state.project.book.segmentation_settings.max_words_per_segment
        if max_words_exceeds_recommended(max_words, limit):
            hints.print_hint(Hint("", "FYI", (
                f"This project's text was segmented with a maximum of {max_words} words per segment,\n"
                f"exceeding the current model's recommended maximum of {limit}.\n"
                "Output accuracy on longer prompts may be degraded."
            )))

    @staticmethod
    def show_pending_tts_model_hint(state: State, *, is_first_main_menu: bool = False) -> None:
        """Consume a deferred notice at startup or when another project is loaded."""
        from tts_audiobook_tool.tts import Tts

        pending = getattr(state, "pending_tts_model_change", None)
        if pending is None:
            return
        if getattr(state, "has_shown_tts_model_hint", False) or state.project.tts_model_type != pending.new_model_id:
            state.pending_tts_model_change = None
            return
        runtime_project_load = (
            getattr(state, "pending_project_load_checks", False)
            and getattr(state, "has_shown_main_menu", False)
        )
        if not Tts.is_remote_mode() and not is_first_main_menu and not runtime_project_load:
            if getattr(state, "has_shown_main_menu", False):
                state.pending_tts_model_change = None
            return
        state.pending_tts_model_change = None

        old_id = pending.old_model_id
        if old_id == "none" and pending.reason in ("restored_audio_cpp", "last_audio_cpp_unavailable"):
            old_id = pending.last_audio_cpp_model_type
        text = _make_last_model_notice(old_id)
        if text:
            # One saved-model FYI is enough; only entry ambiguity adds another notice.
            binding = getattr(state, "pending_binding_notice", None)
            if binding is not None and binding.kind != "ambiguous_entry":
                state.pending_binding_notice = None
            hints.print_hint(Hint("", "FYI", text))
            state.has_shown_tts_model_hint = True

    @staticmethod
    def make_tts_text(
        state: State, worker_models: ModelStateSnapshot | None = None, *, include_server_id: bool = False,
    ) -> str:
        """Format the cached runtime consistently for status rows and headings."""
        from tts_audiobook_tool.tts import Tts

        if Tts.is_remote_mode():
            text = _make_server_tts_text(state)
            if include_server_id and _has_bound_model(state):
                text += f" {QUALIFIER_COLOR}server model id: {Tts._selected_server_model_id}"
            return text
        return _make_local_tts_text(state, worker_models)

    @staticmethod
    def print_block(state: State) -> None:
        MenuStatus.prepare_tts(state)
        lines = []
        worker_models, _ = ModelWorker.get_model_state_blocking()

        project_text = _make_project_text(state)
        lines.append(("Project", project_text))

        text_text = _make_text_text(state)
        lines.append(("Text", text_text))

        lines.append(("TTS model", MenuStatus.make_tts_text(state, worker_models)))

        lines.append(("Voices", _make_voices_text(state)))

        stt_text = _make_stt_text(state, worker_models)
        lines.append(("STT model", stt_text))

        memory_text = _make_memory_text()
        if memory_text:
            lines.append(("Memory", memory_text))

        label_len = 0
        for label, _ in lines:
            label_len = max(label_len, len(label))

        for label, value in lines:
            label = (label + ":").ljust(label_len + 1)
            s = f"{LABEL_COLOR}{label} {VALUE_COLOR}{value}"
            printt(s)


# Display label per backend kind, matching the status block's "TTS model" line.
_BACKEND_KIND_LABELS: dict[TtsBackendKind | None, str] = {
    TtsBackendKind.LOCAL: "local",
    TtsBackendKind.SGL_OMNI: "SGL-Omni",
    TtsBackendKind.AUDIO_CPP: "audio.cpp",
}


def _make_model_name(raw_id: str, server_id: str = "") -> str:
    """Eg: "Chatterbox TTS (local)"; the backend qualifies identically-named models.

    With `server_id`: "Fish Audio Drama 3 (audio.cpp; fish-drama-q8)".
    """
    model = TtsModelType.get_by_id(raw_id)
    if model.id == "none":
        return "None (unselected)" if raw_id == model.id else f"Unknown model: {raw_id}"
    proper_name = model.value.ui["proper_name"]
    qualifiers = [label for label in (_BACKEND_KIND_LABELS.get(model.value.backend_kind), server_id) if label]
    return f"{proper_name} ({'; '.join(qualifiers)})" if qualifiers else proper_name


def _make_last_model_notice(raw_id: str) -> str:
    """One saved-model sentence, independent of runtime availability or change reason."""
    model = TtsModelType.get_by_id(raw_id)
    if model.id == "none":
        return ""
    backend = _BACKEND_KIND_LABELS[model.value.backend_kind].lower()
    return f"This project was last used with TTS model {model.value.ui['proper_name']} ({backend})."


def _make_project_text(state: State) -> str:
    if state.project.dir_path:
        text = text_util.make_terminal_hyperlink(state.project.dir_path, is_file=True)
    else:
        text = COL_ERROR + "required"

    return text

def _make_local_tts_text(
    state: State,
    worker_models: ModelStateSnapshot | None,
) -> str:
    """Eg: Some TTS (special sauce: True) (cuda, loaded)."""

    from tts_audiobook_tool.tts import Tts

    if not _has_bound_model(state):
        reason = ("no supported model installed" if Tts.get_local_model_type().id == "none" else
                  Tts._binding_issue.verbose if Tts._binding_issue is not None else "model unavailable")
        return _make_inactive_tts_text("local", reason)
    text = Tts.get_model_support(state.project).get_menu_text(state.project, None)
    text += f" {QUALIFIER_COLOR}(local)"

    extras = []
    tts_loaded = bool(
        worker_models and worker_models.tts_loaded
        and worker_models.tts_type_id == state.project.get_tts_model_type().id
    )
    if tts_loaded and worker_models and worker_models.tts_device:
        extras.append(worker_models.tts_device)
    if tts_loaded:
        extras.append("loaded")
    if not tts_loaded and state.prefs.tts_force_cpu:
        # Note, showing "force cpu" qualifier only if no instance exists
        extras.append("will force cpu")

    if extras:
        text += f" {QUALIFIER_COLOR}({', '.join(extras)})"
    return text

def _has_bound_model(state: State) -> bool:
    """Check cached binding, including exact entry identity, without discovering/loading."""
    from tts_audiobook_tool.tts import Tts

    selected = state.project.get_tts_model_type()
    if selected.id == "none" or Tts._binding_issue is not None or Tts.get_active_type() != selected:
        return False
    if not Tts.is_remote_mode():
        return selected.value.backend_kind is TtsBackendKind.LOCAL
    snapshot = RemoteTtsDiscovery.get_snapshot()
    return (
        selected.value.backend_kind in (TtsBackendKind.AUDIO_CPP, TtsBackendKind.SGL_OMNI)
        and snapshot.issue is None
        and snapshot.backend_kind is selected.value.backend_kind
        and bool(Tts._selected_server_model_id)
        and (not state.project.audio_cpp_model_id
             or state.project.audio_cpp_model_id == Tts._selected_server_model_id)
    )


def _make_inactive_tts_text(mode: str, reason: str) -> str:
    return f"{COL_ERROR}None active {QUALIFIER_COLOR}({mode} mode; {COL_ERROR}{reason}{QUALIFIER_COLOR})"


# Status-row reason buckets for discovery issues. Codes outside these sets keep
# their granular message: http_error is diagnostic as-is (status code + path),
# and the config-ish codes (invalid_url, not_configured, not_probed) are rare.
_NO_SUPPORTED_MODEL_CODES = frozenset({"no_models", "no_supported_models"})
# The server answered 2xx with a structurally wrong or unrecognizable payload;
# the granular reason stays available in the options-menu/model-select dialogs.
_UNEXPECTED_RESPONSE_CODES = frozenset({
    "invalid_response", "invalid_health", "unrecognized_server", "invalid_models",
})


def _make_server_tts_text(state: State) -> str:
    from tts_audiobook_tool.tts import Tts

    snapshot = RemoteTtsDiscovery.get_snapshot()
    selected = state.project.get_tts_model_type()
    if not _has_bound_model(state):
        if snapshot.issue is not None:
            reason = ("server unreachable" if snapshot.issue.code in {"unavailable", "timeout"} else
                      "no supported models" if snapshot.issue.code in _NO_SUPPORTED_MODEL_CODES else
                      "unexpected response from server" if snapshot.issue.code in _UNEXPECTED_RESPONSE_CODES else
                      snapshot.issue.message)
        elif selected.value.backend_kind is TtsBackendKind.LOCAL:
            reason = "local model unavailable"
        elif selected.id == "none":
            reason = (f"Unknown TTS model: {state.project.tts_model_type}"
                      if state.project.tts_model_type != "none" else "requires selection")
        elif Tts._binding_issue is not None:
            kind = getattr(Tts._binding_issue, "kind", "")
            reason = ("requires selection" if kind == "ambiguous_entry" else
                      "selected entry unavailable" if kind in ("entry_unavailable", "no_match") else
                      Tts._binding_issue.verbose)
        else:
            reason = "selected entry unavailable"
        return _make_inactive_tts_text("remote", reason)

    backend_kind = selected.value.backend_kind
    backend = _BACKEND_KIND_LABELS[backend_kind]
    base_url = RemoteTtsDiscovery.get_base_url()
    if base_url:
        path = "/v1/models?include_session_options=true" if backend_kind is TtsBackendKind.AUDIO_CPP else "/v1/models"
        backend = text_util.make_terminal_hyperlink(f"{base_url}{path}", backend)
    # The qualifier sits outside the hyperlink escape, so the link text stays the backend label.
    qualifiers = [f"{backend} server"]
    # Residency is cached and separate from binding; formatting adds no request.
    if backend_kind is TtsBackendKind.AUDIO_CPP:
        loaded_entry = next((entry for entry in snapshot.models
                             if entry.get("id") == Tts._selected_server_model_id
                             and entry.get("loaded") is True), None)
        if loaded_entry is not None:
            qualifiers.append("loaded")
            path = loaded_entry.get("path")
            if isinstance(path, str):
                # Server path style is independent of the client's OS.
                filename = ntpath.basename(path.strip())
                if filename and filename not in (".", ".."):
                    qualifiers.append(ellipsize(filename, 30))
    return f"{selected.value.ui['proper_name']} {QUALIFIER_COLOR}({', '.join(qualifiers)})"

def _make_voices_text(state: State) -> str:
    """The first voice that has a value (preset, sample, instructions, or LoRA; see
    `ProjectVoiceUtil.resolve_voice_source`), then "+N more" counting every
    other voice. With no such voice, error-colored "required" when the model
    requires a value, else (non-blocking, so not error-colored) what the voices
    lack, eg "no sample set"; see `ProjectVoiceUtil.make_no_voice_value_text`.
    A voice whose resolved source is a LoRA shows as "LoRA <name>"."""
    project = state.project
    from tts_audiobook_tool.tts import Tts
    if Tts.is_remote_mode() and project.get_tts_model_type().value.backend_kind is TtsBackendKind.LOCAL:
        count = len(project.voice_references)
        return f"{count} saved {'voice' if count == 1 else 'voices'}"
    voices = project.voice_references
    sources = [ProjectVoiceUtil.resolve_voice_source(project, voice) for voice in voices]
    first = next((source for source in sources if source.has_value), None)
    if first is None:
        if any(source.kind == "missing" for source in sources):
            return COL_ERROR + "required"
        return ProjectVoiceUtil.make_no_voice_value_text(project)
    value = first.label
    if len(voices) > 1:
        value += f", +{len(voices) - 1} more"
    return value


def _make_text_text(state: State) -> str:
    total_lines = len(state.project.phrase_groups)
    if total_lines == 0:
        return COL_ERROR + "required"
    num_generated = state.project.sound_segments.num_generated()
    text = f"{total_lines} lines"
    language_code = state.project.book.segmentation_settings.language_code.strip()
    if language_code:
        text += f", {language_code}"
    generated_text = f"{num_generated} generated"
    if state.project.sound_segments_path:
        generated_text = text_util.make_terminal_hyperlink(
            state.project.sound_segments_path, generated_text, is_file=True
        )
    text += f" {COL_DIM}({generated_text})"
    return text

def _make_stt_text(
    state: State,
    worker_models: ModelStateSnapshot | None = None,
) -> str:
    from tts_audiobook_tool.stt import Stt
    from tts_audiobook_tool.app_types import SttVariant

    text = "mlx-whisper" if Stt.should_use_mlx_whisper() else "faster-whisper"

    qualifiers = []
    if not Stt.should_use_mlx_whisper():
        qualifiers.append(Stt.get_variant().id) # eg, "large-v3"
        if Stt.get_variant() != SttVariant.DISABLED:
            qualifiers.append(state.prefs.stt_config.status_label) # eg, "cuda", "cuda int8"
    if worker_models and worker_models.stt_loaded:
        qualifiers.append("loaded")
    if qualifiers:
        s2 = ", ".join(qualifiers)
        text += f" {COL_DIM}({s2})"

    return text

def _make_memory_text() -> str:
    text = text_util.strip_ansi_codes(app_support.make_memory_string())
    text = text.replace(":", "") # careful
    return text if text else ""

# ---

LABEL_COLOR = COL_DIM
VALUE_COLOR = COL_MEDIUM
QUALIFIER_COLOR = COL_DIM
