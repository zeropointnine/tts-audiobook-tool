from __future__ import annotations
from dataclasses import replace
import os
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationInfo, field_validator, model_validator

from tts_audiobook_tool.app_support import path_norm
from tts_audiobook_tool.app_support.JsonSaveUtil import JsonArtifactType, JsonSaveUtil
from tts_audiobook_tool.app_types import Book, BookSection, SectionMarkerMode, ExportType, HighShelfEq, MinSegmentSentenceSilence, NormalizationType, RoomReverb, RoomReverbStereo, RoomTone, SegmentationStrategy, StreamEndCallback, Strictness
from tts_audiobook_tool.app_types import EpubImageSize
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.l import L
from tts_audiobook_tool.app_types.model_target import TARGET_FIELD, TARGET_TYPE_FIELD, ModelTarget
from tts_audiobook_tool.app_types.phrase import PhraseGroup
from tts_audiobook_tool.app_types.voice import Voice, ensure_voice_slot
from tts_audiobook_tool.project_support.project_serialization_util import ProjectSerializationUtil
from tts_audiobook_tool.project_support.model_settings import ModelSettings, REGISTRY
from tts_audiobook_tool.project_support.model_target_assignment import LEGACY_HF_FIRST_MODEL_IDS
from tts_audiobook_tool.tts_models.tts_model_type import TtsBackendKind, TtsModelType
from tts_audiobook_tool.reason_pauses import ReasonPauses, ReasonPauseTypes
from tts_audiobook_tool.util import *

import tts_audiobook_tool.app_types as app_types_module

app_types_module.PhraseGroup = PhraseGroup
BookSection.__annotations__['phrase_groups'] = list[PhraseGroup]

class Project(BaseModel):
    """
    Project settings. Changes remain in memory until ``save()`` is called explicitly.

    Project spec versions:
    - version 1: project text stored inline in `project.json`
    - version 2: project text stored externally in `project_text.json`
    - version 3: model-specific settings stored in model-keyed `model_settings`
      objects; version-2 flat fields are converted on load
    - version 4: one project-wide ordered voice_references list
    - version 5: voice_references entries are `Voice` objects; `room_reverb`
      moved from the project onto each voice; crop times stored as numbers

    On save, `version` is always normalized to `PROJECT_SPEC_VERSION`.
    """

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        validate_assignment=False,
        populate_by_name=True,
        # Allow model_settings with older Pydantic versions that protect all model_* names.
        protected_namespaces=("model_validate", "model_dump"),
    )

    _sound_segments: Any = PrivateAttr(default=None)
    _on_stream_end: StreamEndCallback | None = PrivateAttr(default=None)

    @property
    def sound_segments(self):
        return self._sound_segments

    @property
    def phrase_groups(self) -> list[PhraseGroup]:
        return self.book.phrase_groups

    @phrase_groups.setter
    def phrase_groups(self, value: list[PhraseGroup]) -> None:
        settings = self.book.segmentation_settings
        self.book = Book(
            sections=[BookSection(phrase_groups=value)],
            title=self.book.title,
            text_source_kind=self.book.text_source_kind or "legacy_flat",
            audio_source_kind=self.book.audio_source_kind or "unknown",
            segmentation_settings=settings,
        )

    @property
    def on_stream_end(self) -> StreamEndCallback | None:
        return self._on_stream_end

    @on_stream_end.setter
    def on_stream_end(self, value: StreamEndCallback | None) -> None:
        self._on_stream_end = value

    def get_high_shelf(self) -> HighShelfEq:
        return HighShelfEq.get_by_id(self.high_shelf) or HighShelfEq.DISABLED

    def has_multiple_book_sections(self) -> bool:
        return len(self.book.sections) > 1

    def can_use_bookmark_section_markers(self) -> bool:
        return not self.has_multiple_book_sections()

    def get_validated_chapter_mode(self, value: SectionMarkerMode | None = None) -> SectionMarkerMode:
        chapter_mode = value or self.chapter_mode
        if self.has_multiple_book_sections() and chapter_mode == SectionMarkerMode.BOOKMARKS:
            return SectionMarkerMode.FILES
        return chapter_mode

    def __setattr__(self, name: str, value: Any) -> None:
        # Invalidate at mutation time, so restoring a previous layout cannot
        # resurrect an obsolete selection. Initialization keeps loaded values.
        invalidate = False
        if name in self.__dict__:
            if name == 'chapter_mode':
                invalidate = self.chapter_mode != value
            elif name == 'marker_indices':
                invalidate = len(self.marker_indices) != len(value)
        super().__setattr__(name, value)
        if invalidate:
            super().__setattr__('create_files', '')

    def normalize_chapter_mode(self) -> bool:
        valid_mode = self.get_validated_chapter_mode()
        if valid_mode == self.chapter_mode:
            return False
        self.chapter_mode = valid_mode
        return True

    # --- Fields ---

    dir_path: str = ""
    version: int = PROJECT_SPEC_VERSION
    # Persist the opaque catalog ID, including IDs unknown to this installation.
    tts_model_type: str = "none"
    # Exact audio.cpp server entry ID; opaque and independent of the catalog ID.
    # Always empty for other backends.
    audio_cpp_model_id: str = ""
    # The most recent complete audio.cpp selection (catalog ID + server ID).
    # Survives switching to a local or SGL-Omni model, so reconnecting to
    # audio.cpp can restore it. Invariant: equals the current pair whenever
    # that pair is a complete audio.cpp selection (see `set_tts_selection`).
    last_audio_cpp_model_type: str = ""
    last_audio_cpp_model_id: str = ""
    model_settings: ModelSettings = Field(default_factory=ModelSettings)
    # Never empty: a project always has at least one (possibly sample-less) voice.
    voice_references: list[Voice] = Field(default_factory=lambda: [Voice()])

    @field_validator("voice_references", mode="before")
    @classmethod
    def _validate_voice_references(cls, value: Any) -> list[Voice]:
        from tts_audiobook_tool.project_support.voice_reference_migration import normalize_voice_references
        return ensure_voice_slot(normalize_voice_references(value))

    def get_voice_chat_room_reverb(self) -> RoomReverb:
        """The room reverb applied to voice chat output: voice 0's setting.

        Chat lines have no assigned voice, so chat uses one room. Off with no voices (not normally
        possible). Concat and realtime playback instead use
        each segment's voice (`VoiceSpatialPolicy.room_reverb_for_voice_index`).
        """
        if not self.voice_references:
            return RoomReverb.OFF
        return self.voice_references[0].room_reverb

    def get_tts_model_type(self) -> TtsModelType:
        """Resolve the saved selection without changing it or auto-detecting."""
        return TtsModelType.get_by_id(self.tts_model_type)

    def set_tts_selection(self, model_id: str, audio_cpp_model_id: str = "") -> None:
        """Assign the selected pair, remembering it if it is a complete audio.cpp selection."""
        self.tts_model_type = model_id
        self.audio_cpp_model_id = audio_cpp_model_id
        self._remember_audio_cpp_selection()

    def _remember_audio_cpp_selection(self) -> None:
        if (self.audio_cpp_model_id
                and self.get_tts_model_type().value.backend_kind is TtsBackendKind.AUDIO_CPP):
            self.last_audio_cpp_model_type = self.tts_model_type
            self.last_audio_cpp_model_id = self.audio_cpp_model_id

    @field_validator("model_settings", mode="before")
    @classmethod
    def _reconcile_model_settings(cls, value: Any) -> ModelSettings:
        """Validate and prune supplied objects; retain whole unknown objects."""
        if isinstance(value, ModelSettings):
            return value
        return REGISTRY.reconcile(value)

    def get_model_setting(self, model_id: str, name: str) -> Any:
        """Read a declared setting; legacy voice access reads the project list."""
        binding = REGISTRY.get(model_id, name)
        if binding.section == "voice_references":
            return [getattr(ref, name) for ref in self.voice_references]
        return REGISTRY.resolve(self.model_settings, binding)

    def set_model_setting(self, model_id: str, name: str, value: Any, *, reset: bool = False) -> None:
        """Write an override; legacy voice access never creates scoped copies."""
        binding = REGISTRY.get(model_id, name)
        if binding.section == "voice_references":
            value = [] if reset else value
            if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
                raise ValueError(f"{model_id}.{name}: expected a list of strings")
            if name == "transcript":
                self.voice_references = [
                    replace(ref, transcript=value[i] if i < len(value) else "")
                    for i, ref in enumerate(self.voice_references)
                ]
            else:
                from tts_audiobook_tool.project_support.voice_reference_migration import normalize_voice_references
                # Replacing the file-name list points entries at different
                # samples, so they are new voices: crop fields and room reverb
                # are not carried over (a crop range belongs to the file it was
                # cut from; new voices default to reverb off).
                self.voice_references = ensure_voice_slot(normalize_voice_references([
                    {"file_name": item, "transcript": self.voice_references[i].transcript if i < len(self.voice_references) else ""}
                    for i, item in enumerate(value)
                ]))
            return
        if reset or (binding.has_sentinel and value == binding.sentinel):
            REGISTRY.assign(self.model_settings, binding, value, reset=True)
        else:
            REGISTRY.assign(self.model_settings, binding, value)

    def get_model_target(self, model_id: str) -> ModelTarget | None:
        """A model's custom target (its `target` / `target_type` pair), or None for its
        default. An untyped stored target comes back with an inferred kind
        (`ModelTarget.from_stored`), decided by the model's old loader rule."""
        return ModelTarget.from_stored(
            self.get_model_setting(model_id, TARGET_FIELD),
            self.get_model_setting(model_id, TARGET_TYPE_FIELD),
            hf_first=model_id in LEGACY_HF_FIRST_MODEL_IDS,
        )

    def set_model_target(self, model_id: str, target: ModelTarget | None) -> None:
        """Writes (or, for None, clears) a model's `target` / `target_type` pair together."""
        if target is None:
            self.set_model_setting(model_id, TARGET_FIELD, "", reset=True)
            self.set_model_setting(model_id, TARGET_TYPE_FIELD, "", reset=True)
            return
        value, kind = target.to_stored()
        self.set_model_setting(model_id, TARGET_FIELD, value)
        self.set_model_setting(model_id, TARGET_TYPE_FIELD, kind)

    language_code: str = PROJECT_DEFAULT_LANGUAGE

    book: Book = Field(default_factory=lambda: Book(sections=[]))
    segmentation_strategy: SegmentationStrategy = PROJECT_DEFAULT_SEGMENTATION_STRATEGY
    max_words: int = MAX_WORDS_PER_SEGMENT_DEFAULT
    dialog_segmentation: bool = False
    word_substitutions: dict[str, str] = Field(default_factory=dict)

    # Generation-range sentinels:
    # - empty string means "all items" for compatibility reasons
    # - string literal "none" means no selection
    generate_range_string: str = Field(default="", alias="generate_range")

    # Output file numbers last confirmed at the Concatenate menu's file selection prompt,
    # as a normalized range string (eg, "1-3, 5" or "all").
    # Cleared when the marker count or section-marker mode changes.
    create_files: str = ""

    marker_indices: set[int] = Field(default_factory=set, alias="markers")
    subdivide_phrases: bool = False
    embed_epub_images: bool = True
    epub_image_size: EpubImageSize = EpubImageSize.get_default()
    export_type: ExportType = list(ExportType)[0]
    use_break_sound_effect: bool = Field(default=PROJECT_DEFAULT_BREAK_EFFECT, alias="use_section_sound_effect")
    normalization_type: NormalizationType = list(NormalizationType)[0]
    high_shelf: str = HighShelfEq.DISABLED.id
    reason_pauses: ReasonPauses = ReasonPauseTypes.default().value
    use_upsampler: bool = False
    realtime_save: bool = PROJECT_DEFAULT_REALTIME_SAVE
    realtime_line_range: tuple[int, int] | None = None
    limit_silence_gaps: bool = PROJECT_DEFAULT_LIMIT_SILENCE_GAPS
    limit_silence_gaps_duration: float = PROJECT_DEFAULT_LIMIT_SILENCE_GAPS_DURATION
    min_segment_sentence_silence: MinSegmentSentenceSilence = MinSegmentSentenceSilence.get_default()
    room_tone: RoomTone = RoomTone.get_default()
    # Project-wide; room reverb itself is per voice (`Voice.room_reverb`).
    room_reverb_stereo: RoomReverbStereo = RoomReverbStereo.get_default()
    gen_auto_concat: bool = PROJECT_DEFAULT_GEN_AUTO_CONCAT
    streaming_chat: bool = PROJECT_DEFAULT_STREAMING_CHAT

    # Rem, UI nomenclature for this is "tolerance"
    strictness: Strictness = list(Strictness)[0]

    max_retries: int = PROJECT_MAX_RETRIES_DEFAULT
    chapter_mode: SectionMarkerMode = list(SectionMarkerMode)[0]

    # Placeholder attribute used when no TTS model exists
    none_voice_file_name: str = ""

    def model_post_init(self, __context: Any) -> None:
        # Seeds projects saved before the last_* fields existed, before any
        # local-mode reconciliation can overwrite their audio.cpp pair.
        self._remember_audio_cpp_selection()

        # A `dir_path` written by another operating system's path grammar is not
        # a directory here. Creating it anyway would litter the working
        # directory with a folder literally named `C:\Users\…`.
        if self.dir_path and not path_norm.looks_foreign(self.dir_path):
            ss_path = os.path.join(self.dir_path, PROJECT_SOUND_SEGMENTS_SUBDIR)
            if not os.path.exists(ss_path):
                try:
                    os.mkdir(ss_path)
                except Exception:
                    pass

        from tts_audiobook_tool.project_support.project_sound_segments import ProjectSoundSegments
        self._sound_segments = ProjectSoundSegments(self)

    @property
    def markers(self) -> set[int]:
        """Return a copy of the positive section-marker indices."""
        return set(self.marker_indices)

    @markers.setter
    def markers(self, value: set[int]) -> None:
        """Store positive marker indices, silently discarding non-positive values."""
        self.marker_indices = {marker for marker in value if marker > 0}

    @model_validator(mode='before')
    @classmethod
    def _normalize_loaded_project_dict(cls, d: Any, info: ValidationInfo) -> Any:
        warnings: list[str] | None = None
        defer_marker_bounds = False
        if isinstance(info.context, dict):
            candidate = info.context.get('warnings')
            if isinstance(candidate, list):
                warnings = candidate
            defer_marker_bounds = info.context.get('defer_marker_bounds') is True
        return ProjectSerializationUtil.normalize_loaded_project_dict(
            d, warnings=warnings, defer_marker_bounds=defer_marker_bounds,
        )

    @property
    def project_text_path(self) -> str:
        if not self.dir_path:
            return ""
        return os.path.join(self.dir_path, PROJECT_TEXT_FILE_NAME)

    def save(self) -> str:

        file_path = os.path.join(self.dir_path, PROJECT_JSON_FILE_NAME)

        def make_payload() -> dict:
            super(Project, self).__setattr__('version', PROJECT_SPEC_VERSION)
            self.normalize_chapter_mode()
            return ProjectSerializationUtil.to_project_json_dict(self)

        err = JsonSaveUtil.save(
            JsonArtifactType.PROJECT,
            file_path,
            make_payload,
        )
        if err:
            printt(f"\n{COL_ERROR}{err}\n")
            return err

        L.d(f"Saved {PROJECT_JSON_FILE_NAME}: {file_path}")
        return ""

    @property
    def sound_segments_path(self) -> str:
        if not self.dir_path:
            return ""  # TODO smth abt project not yet having a dir_path, etc
        return os.path.join(self.dir_path, PROJECT_SOUND_SEGMENTS_SUBDIR)

    @property
    def concat_path(self) -> str:
        if not self.dir_path:
            return ""
        return os.path.join(self.dir_path, PROJECT_CONCAT_SUBDIR)

    @property
    def realtime_path(self) -> str:
        if not self.dir_path:
            return ""
        return os.path.join(self.dir_path, PROJECT_REALTIME_OUTPUT_SUBDIR)

    def kill(self) -> None:
        self.sound_segments.observer.stop()
