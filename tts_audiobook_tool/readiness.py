from __future__ import annotations

from typing import TYPE_CHECKING

from tts_audiobook_tool.app_types import ReadinessIssue, SttVariant
from tts_audiobook_tool.conversation.chat_config import is_microphone_input_mode
from tts_audiobook_tool.conversation.sound_input_device_util import SoundInputDeviceInfo
from tts_audiobook_tool.sound.sound_output import get_sound_output_error
from tts_audiobook_tool.tts_models.model_spec import TtsBackendKind


REMOTE_LOCAL_SELECTION_MESSAGE = (
    "This app is running in remote mode. The project's saved local model cannot run "
    "in this environment. To generate locally, relaunch using that model's environment."
)

if TYPE_CHECKING:
    from tts_audiobook_tool.state import State
    from tts_audiobook_tool.project import Project


def get_generate_blockers(state: State, *, instance: object | None = None) -> list[ReadinessIssue]:
    """Returns blocking issues that prevent audiobook generation from starting."""
    items = []

    if not state.project.phrase_groups:
        items.append(
            ReadinessIssue("text", "Text must be imported into the project")
        )

    model_errors = get_tts_blockers(state.project, instance)
    if model_errors:
        items.extend(model_errors)

    return items


def refresh_remote_model_state(project: Project) -> None:
    """Bind the project's model with a forced remote check at run start."""
    from tts_audiobook_tool.tts import Tts

    # Binding rejects local-only, unselected, and unknown selections before
    # discovery. Run starts still need a fresh server observation independently.
    selected = project.get_tts_model_type()
    if Tts.is_remote_mode() and (selected.id == "none" or selected.value.backend_kind is TtsBackendKind.LOCAL):
        Tts.get_available_tts_models(refresh=True)
    Tts.bind_project(project, refresh=True)


def get_tts_blockers(project: Project, instance: object | None = None) -> list[ReadinessIssue]:
    """Compatible model checks plus cached server/binding failures; no discovery I/O."""
    from tts_audiobook_tool.tts import Tts

    remote_mode = Tts.is_remote_mode()
    if remote_mode and project.get_tts_model_type().value.backend_kind is TtsBackendKind.LOCAL:
        # Local sample/LoRA/checkpoint requirements cannot make this remote
        # process runnable; do not present them as generation prerequisites.
        issues = [ReadinessIssue("local TTS environment", REMOTE_LOCAL_SELECTION_MESSAGE)]
    else:
        issues = Tts.get_model_support(project).get_blocking_issues(project, instance)
        binding_issue = (Tts._binding_issue if (
            Tts._bound_project_type_id == project.tts_model_type
            and Tts._bound_project_audio_cpp_model_id == project.audio_cpp_model_id
        ) else None)
        if binding_issue is not None and all(issue.verbose != binding_issue.verbose for issue in issues):
            issues.append(binding_issue)

    if remote_mode:
        from tts_audiobook_tool.app_support.remote_tts_discovery import RemoteTtsDiscovery

        remote_issue = RemoteTtsDiscovery.get_snapshot().issue
        if remote_issue is not None and all(issue.verbose != remote_issue.message for issue in issues):
            issues.insert(0, ReadinessIssue("Remote TTS server", remote_issue.message))
    return issues


def get_generate_blocker_text(state: State, verbose=False, *, instance: object | None = None) -> str:
    """Blocker text from cached state, with instance checks after model warm-up."""
    items = get_generate_blockers(state, instance=instance)
    return format_issues(items, verbose)


def get_run_blocker_text(state: State, verbose: bool = True) -> str:
    """Blocker text for a run start, after forcing a remote re-probe.

    Run starts use this instead of ``get_generate_blocker_text`` because a
    stale discovery observation must not decide whether a long run may start.
    Menu labels and headers keep using the cached variant.
    """
    refresh_remote_model_state(state.project)
    return get_generate_blocker_text(state, verbose)


def get_tts_preview_blocker_text(state: State, verbose: bool = False) -> str:
    """Return model/voice blockers for an explicit preview prompt.

    Unlike audiobook generation, a preview supplies its own text and therefore
    does not require imported project phrase groups.
    """
    refresh_remote_model_state(state.project)
    items = get_tts_blockers(state.project)
    return format_issues(items, verbose)


def get_chat_blockers(state: State) -> list[ReadinessIssue]:
    """Returns blocking issues that prevent chat from starting."""
    errors = []

    sound_output_error = get_sound_output_error()
    if sound_output_error:
        errors.append(ReadinessIssue("sound output", sound_output_error))

    if is_microphone_input_mode(state.prefs.chat_input_mode):
        # Even echo mode needs a microphone. Report a shared backend failure only once.
        sound_input_error = SoundInputDeviceInfo.get_check_error()
        if sound_input_error and sound_input_error != sound_output_error:
            errors.append(ReadinessIssue("microphone", sound_input_error))

        if (
            not getattr(state.prefs, "chat_echo_override", False)
            and state.prefs.stt_variant == SttVariant.DISABLED
        ):
            errors.append(
                ReadinessIssue(
                    "Whisper model enabled",
                    "Speech-to-text must be enabled (see Options menu > Whisper model)",
                )
            )

    # LLM settings are irrelevant when input is echoed directly to TTS.
    # Rem, api key and model name may or may not be required depending on endpoint
    if (
        not getattr(state.prefs, "chat_echo_override", False)
        and not state.prefs.llm_url.strip()
    ):
        errors.append(
            ReadinessIssue(
                "LLM settings", "LLM endpoint URL not set (see Options > LLM Settings)"
            )
        )

    # TTS Model generation readiness

    model_errors = get_tts_blockers(state.project)
    if model_errors:
        errors.extend(model_errors)

    return errors


def get_chat_blocker_text(state: State, verbose=False) -> str:
    items = get_chat_blockers(state)
    return format_issues(items, verbose)


def format_issues(issues: list[ReadinessIssue], verbose=False) -> str:
    if not issues:
        return ""
    if len(issues) == 1:
        if verbose:
            return issues[0].verbose
        else:
            return f"requires {issues[0].short}"
    else:
        if verbose:
            verbose_items = [item.verbose for item in issues]
            return "\n".join(verbose_items)
        else:
            short_items = [item.short for item in issues]
            return f"requires: {', '.join(short_items)}"
