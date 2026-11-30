"""
Voice similarity experiment harness. See plans/voice-similarity-validation.md.

Scores every sound segment in a project's "segments" directory against its voice
reference sample with the WeSpeaker ResNet34-LM speaker-verification model (ONNX, CPU),
plus against the project's other voice references for a "different voice" baseline.
Prints one line per segment, then summary distributions and the most notable files
for listening.

Reference resolution, per segment:
    1. The segment file name's voice tag is matched against the tags of the project's
       voice references (the tag records the voice used at generation time).
    2. Otherwise, falls back to the line's current voice assignment.
    Only the project's own voice references are used. When a voice has an active crop,
    only the crop is used (the same rule the app will follow).

Eligibility is an approximation of the planned rules, based on the project's *current*
settings. It is reported per segment, but ineligible segments are still scored.

Note: opens the project the same way the app does, so an out-of-date project.json may be
migrated (with backup) as on a normal open.

Usage:
    ./venv-base/bin/python -m testx.voice_similarity <project_dir> [options]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from tts_audiobook_tool.app_support import app_text, init_logging
from tts_audiobook_tool.app_types import Sound
from tts_audiobook_tool.constants import *
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support.project_load_util import ProjectLoadUtil
from tts_audiobook_tool.project_support.project_voice_util import ProjectVoiceUtil
from tts_audiobook_tool.project_support.sound_segment_util import SoundSegmentUtil, get_segment_stt_info_path
from tts_audiobook_tool.sound.sound_file_util import SoundFileUtil
from tts_audiobook_tool.text_util import make_terminal_hyperlink
from tts_audiobook_tool.tts import Tts
from tts_audiobook_tool.tts_models.tts_model_type import TtsModelType


MODEL_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
MODEL_FILE = "voxceleb_resnet34_LM.onnx"
MODEL_REVISION = "f0c48c298fd835726c27956a5d617bad7115627e"
MODEL_SAMPLE_RATE = 16000

DEFAULT_THRESHOLD = 0.30
DEFAULT_MIN_DURATION = 2.0
DEFAULT_MIN_WORDS = 3
DEFAULT_LIST_COUNT = 15
DEFAULT_SAME_SPEAKER_SIMILARITY = 0.7

# Upper bounds (seconds) of the duration buckets in the summary
DURATION_BUCKETS = [0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, float("inf")]

# Debug artifacts saved alongside real segments
DEBUG_FILE_MARKERS = ("[raw]", "[trim]", "[pre_gap_limit]", "[post_gap_limit]")


# ---------------------------------------------------------------------------
# Speaker verifier (written to be liftable into tts_audiobook_tool/sound/)
# ---------------------------------------------------------------------------

class SpeakerVerifier:
    """WeSpeaker ResNet34-LM speaker embeddings via onnxruntime on CPU."""

    def __init__(self):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        model_path = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, revision=MODEL_REVISION)
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"], sess_options=options)
        self._input_name = self._session.get_inputs()[0].name  # "feats": [B, T, 80]
        self.num_embeds = 0
        self.embed_seconds = 0.0  # resampling + features + inference
        self.inference_seconds = 0.0  # ONNX session.run only

    def embed(self, sound: Sound, use_torchaudio_fbank: bool = False) -> np.ndarray:
        """L2-normalized speaker embedding (256-d)."""
        start = time.perf_counter()
        waveform = SpeakerVerifier.prepare_waveform(sound)
        if use_torchaudio_fbank:
            feats = SpeakerVerifier.fbank_torchaudio(waveform)
        else:
            feats = SpeakerVerifier.fbank_numpy(waveform)
        if len(feats) == 0:
            raise ValueError("Audio too short for feature extraction")
        feats = feats - feats.mean(axis=0, keepdims=True)  # CMN
        inference_start = time.perf_counter()
        output = self._session.run(None, {self._input_name: feats[np.newaxis].astype(np.float32)})[0]
        end = time.perf_counter()
        self.inference_seconds += end - inference_start
        self.embed_seconds += end - start
        self.num_embeds += 1
        embedding = np.asarray(output, dtype=np.float32)[0]
        return embedding / max(float(np.linalg.norm(embedding)), 1e-12)

    @staticmethod
    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))  # inputs are L2-normalized

    @staticmethod
    def prepare_waveform(sound: Sound) -> np.ndarray:
        """16 kHz mono float in int16 scale, as WeSpeaker's frontend expects."""
        import librosa
        data = sound.data
        if data.ndim > 1:
            data = data.mean(axis=-1) if data.shape[-1] <= 2 else data.mean(axis=0)
        data = np.nan_to_num(data.astype(np.float32))
        if sound.sr != MODEL_SAMPLE_RATE:
            data = librosa.resample(data, orig_sr=sound.sr, target_sr=MODEL_SAMPLE_RATE)
        return data.astype(np.float64) * (1 << 15)

    @staticmethod
    def fbank_numpy(waveform: np.ndarray, num_mel_bins: int = 80) -> np.ndarray:
        """
        Kaldi-compatible log mel filterbank, matching torchaudio.compliance.kaldi.fbank with
        frame_length=25, frame_shift=10, dither=0, window_type="hamming", use_energy=False
        and otherwise default options (snip_edges, DC removal, preemphasis 0.97, power
        spectrum, low_freq=20, high_freq=Nyquist).
        """
        sr = MODEL_SAMPLE_RATE
        frame_length = int(sr * 0.025)  # 400
        frame_shift = int(sr * 0.010)  # 160
        n_fft = 1 << (frame_length - 1).bit_length()  # 512

        if len(waveform) < frame_length:
            return np.zeros((0, num_mel_bins), dtype=np.float32)
        num_frames = 1 + (len(waveform) - frame_length) // frame_shift
        strides = (waveform.strides[0] * frame_shift, waveform.strides[0])
        frames = np.lib.stride_tricks.as_strided(
            waveform, shape=(num_frames, frame_length), strides=strides
        ).astype(np.float64)

        frames = frames - frames.mean(axis=1, keepdims=True)
        previous = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
        frames = frames - 0.97 * previous
        frames = frames * np.hamming(frame_length)

        spectrum = np.fft.rfft(frames, n=n_fft)
        power = spectrum.real ** 2 + spectrum.imag ** 2  # [frames, n_fft/2 + 1]

        def mel(f):
            return 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)

        num_fft_bins = n_fft // 2
        mel_low, mel_high = mel(20.0), mel(sr / 2)
        delta = (mel_high - mel_low) / (num_mel_bins + 1)
        bin_mels = mel((sr / n_fft) * np.arange(num_fft_bins))
        left = mel_low + np.arange(num_mel_bins)[:, None] * delta
        center = left + delta
        right = center + delta
        up = (bin_mels[None, :] - left) / (center - left)
        down = (right - bin_mels[None, :]) / (right - center)
        banks = np.maximum(0.0, np.minimum(up, down))
        banks = np.pad(banks, ((0, 0), (0, 1)))  # Nyquist bin gets no weight

        energies = power @ banks.T
        return np.log(np.maximum(energies, np.finfo(np.float32).eps)).astype(np.float32)

    @staticmethod
    def fbank_torchaudio(waveform: np.ndarray, num_mel_bins: int = 80) -> np.ndarray:
        import torch
        import torchaudio.compliance.kaldi as kaldi
        tensor = torch.from_numpy(waveform.astype(np.float32)).unsqueeze(0)
        feats = kaldi.fbank(
            tensor, num_mel_bins=num_mel_bins, frame_length=25, frame_shift=10, dither=0.0,
            sample_frequency=MODEL_SAMPLE_RATE, window_type="hamming", use_energy=False,
        )
        return feats.numpy()


# ---------------------------------------------------------------------------
# Project / segment data
# ---------------------------------------------------------------------------

@dataclass
class VoiceRef:
    index: int  # 0-based voice slot
    label: str
    file_name: str  # stored sample name (the voice tag derives from this, not the crop)
    path: str  # effective reference: the crop when active, else the sample
    is_crop: bool
    duration: float = 0.0
    embedding: np.ndarray | None = None
    error: str = ""
    # Indices of other refs that look like the same speaker (excluded from "other" scores)
    same_speaker: set[int] = field(default_factory=set)


@dataclass
class SegmentInfo:
    path: Path
    index_1b: int
    text_hash: str
    model_tag: str
    voice_tag: str
    legacy_score: int | None  # bracketed word error count tag (99 = hard invalid), if any
    invalid_reason: str  # from the sidecar, if any
    intended_text: str | None = None  # saved TTS prompt, or source text on older takes


@dataclass
class SegmentScore:
    segment: SegmentInfo
    duration: float = 0.0
    num_words: int | None = None
    ref: VoiceRef | None = None
    match_method: str = ""  # "tag" | "index" | ""
    ineligible_reason: str = ""
    own: float | None = None
    best_other: float | None = None
    best_other_ref: VoiceRef | None = None
    verdict: str = ""
    score_verdict: str = ""  # threshold alone, before eligibility gates
    error: str = ""
    others: dict[int, float] = field(default_factory=dict)


def load_voice_refs(project: Project, verifier: SpeakerVerifier) -> list[VoiceRef]:
    refs: list[VoiceRef] = []
    for index, voice in enumerate(project.voice_references):
        if not voice.has_sample:
            continue
        path = ProjectVoiceUtil.effective_voice_file_path(project, voice)
        original = ProjectVoiceUtil.resolve_voice_file_path(project, voice.file_name)
        ref = VoiceRef(
            index=index,
            label=voice.name.strip() or f"voice{index + 1}",
            file_name=voice.file_name,
            path=path,
            is_crop=os.path.normpath(path) != os.path.normpath(original),
        )
        sound = SoundFileUtil.load(path)
        if isinstance(sound, str):
            ref.error = sound
        else:
            ref.duration = sound.duration
            try:
                ref.embedding = verifier.embed(sound)
            except Exception as e:
                ref.error = str(e)
        refs.append(ref)
    return refs


def mark_same_speaker_refs(refs: list[VoiceRef], min_similarity: float) -> None:
    """
    Projects may hold several samples of one speaker (eg narration vs dialog). Scoring a
    segment against such a sibling isn't a "different voice" data point, so ref pairs at or
    above `min_similarity` are excluded from each other's "other" scores.
    """
    for a in refs:
        for b in refs:
            if a is b or a.embedding is None or b.embedding is None:
                continue
            if SpeakerVerifier.cosine(a.embedding, b.embedding) >= min_similarity:
                a.same_speaker.add(b.index)


def get_segment_paths(segments_dir: Path) -> list[Path]:
    return sorted(
        (
            path for path in segments_dir.glob("*.flac")
            if path.is_file() and not any(marker in path.name for marker in DEBUG_FILE_MARKERS)
        ),
        key=lambda path: path.name.lower(),
    )


def parse_segment(path: Path) -> SegmentInfo | None:
    """File name layout: [idx] [hash] [model] [voice] [errors?] text.flac"""
    tags = SoundSegmentUtil.extract_tags_from_file_name(path.name)
    if not tags or len(tags) < 4 or not tags[0].isdigit():
        return None
    legacy_score = int(tags[4]) if len(tags) > 4 and tags[4].isdigit() else None

    invalid_reason = ""
    intended_text = None
    sidecar_path = get_segment_stt_info_path(path)
    if sidecar_path.exists():
        try:
            with open(sidecar_path, encoding="utf-8") as f:
                payload = json.load(f)
            for key in ("prompt", "source"):
                text = payload.get(key)
                if isinstance(text, str) and text.strip():
                    intended_text = text
                    break
            findings = payload.get("findings") or {}
            invalid_reason = findings.get("invalid_reason") or payload.get("exception") or ""
        except Exception:
            invalid_reason = ""

    return SegmentInfo(
        path=path,
        index_1b=int(tags[0]),
        text_hash=tags[1],
        model_tag=tags[2],
        voice_tag=tags[3],
        legacy_score=legacy_score,
        invalid_reason=str(invalid_reason),
        intended_text=intended_text,
    )


def get_segment_word_count(project: Project, segment: SegmentInfo) -> int | None:
    text = segment.intended_text
    if text is None:
        index = segment.index_1b - 1
        if not 0 <= index < len(project.phrase_groups):
            return None
        group = project.phrase_groups[index]
        # The current project text may no longer describe this saved take.
        if SoundSegmentUtil.calc_segment_hash(index, group.text) != segment.text_hash:
            return None
        text = group.spoken_text(project.language_code)
    return app_text.get_word_count(text, vocalizable_only=True)


def get_model_types_for_file_tag(file_tag: str) -> list[TtsModelType]:
    return [model_type for model_type in TtsModelType.all() if model_type.value.file_tag == file_tag]


def get_voice_tags(project: Project, ref: VoiceRef, model_tag: str) -> set[str]:
    """
    Every file name voice tag this voice could have produced under the model: its preset
    tag and LoRA tag (which take precedence over the sample at generation time), and its
    sample tag.
    """
    voice = project.voice_references[ref.index]
    tags = {ProjectVoiceUtil.make_voice_file_name_tag(ref.file_name, model_tag)}
    for model_type in get_model_types_for_file_tag(model_tag):
        model_id = model_type.value.id
        preset = voice.preset_for(model_id)
        if preset:
            try:
                tags.add(Tts.get_model_support_for_type(model_type).get_voice_tag_for_preset(preset))
            except Exception:
                tags.add(ProjectVoiceUtil.make_voice_tag(preset))
        lora = voice.lora_for(model_id)
        if lora is not None:
            tags.add(ProjectVoiceUtil.make_voice_tag(lora.target.display_name()))
    return tags


def resolve_ref(project: Project, segment: SegmentInfo, refs: list[VoiceRef]) -> tuple[VoiceRef | None, str]:
    for ref in refs:
        if segment.voice_tag in get_voice_tags(project, ref, segment.model_tag):
            return ref, "tag"
    # Fallback: the line's current voice assignment
    num_voices = len(project.voice_references)
    phrase_groups = project.phrase_groups
    if num_voices and 0 < segment.index_1b <= len(phrase_groups):
        voice_index = ProjectVoiceUtil.get_effective_voice_index(
            phrase_groups[segment.index_1b - 1].voice_index, num_voices
        )
        for ref in refs:
            if ref.index == voice_index:
                return ref, "index"
    return None, ""


def get_ineligible_reason(project: Project, ref: VoiceRef, model_types: list[TtsModelType]) -> str:
    """
    Approximates the planned eligibility rules using current project settings.
    Returns "" when eligible.
    """
    voice = project.voice_references[ref.index]
    if not model_types:
        return "unknown model"
    for model_type in model_types:
        model_id = model_type.value.id
        if voice.preset_for(model_id):
            return "preset"
        if voice.lora_for(model_id) is not None:
            return "lora"
        if voice.instructions.get(model_id, "").strip():
            try:
                applies = Tts.get_model_support_for_type(model_type).uses_instructions_with_sample(project)
            except Exception:
                applies = True
            if applies:
                return "instructions"
        if model_id == "indextts2_local":
            try:
                emo_voice = project.get_model_setting(model_id, "emo_voice")
                emo_vector = project.get_model_setting(model_id, "emo_vector")
            except Exception:
                emo_voice, emo_vector = "", []
            if emo_voice or emo_vector:
                return "emotion"
    return ""


def score_segment(
        project: Project,
        verifier: SpeakerVerifier,
        segment: SegmentInfo,
        refs: list[VoiceRef],
        threshold: float,
        min_duration: float,
        min_words: int,
) -> SegmentScore:
    result = SegmentScore(segment=segment, num_words=get_segment_word_count(project, segment))
    result.ref, result.match_method = resolve_ref(project, segment, refs)

    sound = SoundFileUtil.load(str(segment.path))
    if isinstance(sound, str):
        result.error = sound
        result.verdict = "ERROR"
        return result
    result.duration = sound.duration

    try:
        embedding = verifier.embed(sound)
    except Exception as e:
        result.error = str(e)
        result.verdict = "ERROR"
        return result

    for ref in refs:
        if ref.embedding is None:
            continue
        score = SpeakerVerifier.cosine(embedding, ref.embedding)
        if result.ref is not None and ref.index == result.ref.index:
            result.own = score
        elif result.ref is not None and ref.index in result.ref.same_speaker:
            continue
        else:
            result.others[ref.index] = score
            if result.best_other is None or score > result.best_other:
                result.best_other = score
                result.best_other_ref = ref

    if result.ref is None:
        result.verdict = "NO-REF"
    elif result.ref.embedding is None:
        result.verdict = "REF-ERROR"
    else:
        assert result.own is not None
        result.score_verdict = "FAIL" if result.own < threshold else "PASS"
        result.ineligible_reason = get_ineligible_reason(
            project, result.ref, get_model_types_for_file_tag(segment.model_tag)
        )
        if result.ineligible_reason:
            result.verdict = f"INELIGIBLE({result.ineligible_reason})"
        elif result.duration < min_duration:
            result.verdict = "SHORT"
        elif min_words > 0 and result.num_words is None:
            result.verdict = "UNKNOWN-WORD-COUNT"
        elif result.num_words is not None and result.num_words < min_words:
            result.verdict = "TOO-FEW-WORDS"
        else:
            result.verdict = result.score_verdict
    return result


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def fmt_score(value: float | None) -> str:
    return f"{value:.3f}" if value is not None else "  -  "


def verdict_color(verdict: str) -> str:
    if verdict == "PASS":
        return COL_OK
    if verdict in ("FAIL", "ERROR", "REF-ERROR"):
        return COL_ERROR
    return COL_DIM


def segment_link(segment: SegmentInfo, max_len: int = 70) -> str:
    name = segment.path.name
    label = name if len(name) <= max_len else name[:max_len - 1] + "…"
    return make_terminal_hyperlink(str(segment.path), label, is_file=True)


def print_score_line(result: SegmentScore) -> None:
    segment = result.segment
    own_col = COL_ERROR if result.verdict == "FAIL" else COL_DEFAULT
    other_label = f" ({result.best_other_ref.label})" if result.best_other_ref else ""
    ref_label = result.ref.label if result.ref else "-"
    if result.ref and result.match_method == "index":
        ref_label += "*"
    existing = ""
    if segment.legacy_score is not None:
        existing = f" [{segment.legacy_score}{(' ' + segment.invalid_reason) if segment.invalid_reason else ''}]"
    words = str(result.num_words) if result.num_words is not None else "?"
    score_note = ""
    if result.score_verdict and result.score_verdict != result.verdict:
        score_color = COL_ERROR if result.score_verdict == "FAIL" else COL_DIM
        score_note = f" {COL_DIM}(score-only: {score_color}{result.score_verdict}{COL_DIM}){COL_DEFAULT}"
    line = (
        f"{COL_ACCENT}[{segment.index_1b:05d}]{COL_DEFAULT} "
        f"{segment.model_tag:<12} {ref_label:<14} {result.duration:6.2f}s  words={words:<3}  "
        f"own={own_col}{fmt_score(result.own)}{COL_DEFAULT}  "
        f"other={fmt_score(result.best_other)}{COL_DIM}{other_label}{COL_DEFAULT}  "
        f"{verdict_color(result.verdict)}{result.verdict}{COL_DEFAULT}{score_note}"
        f"{COL_DIM}{existing}{COL_DEFAULT}  {segment_link(segment)}"
    )
    if result.error:
        line += f"\n    {COL_ERROR}{result.error}{COL_DEFAULT}"
    print(line)


def percentile_string(values: list[float], percentiles: list[int]) -> str:
    if not values:
        return "(none)"
    array = np.asarray(values)
    parts = [f"n={len(values)}", f"min={array.min():.3f}"]
    parts += [f"p{p}={np.percentile(array, p):.3f}" for p in percentiles]
    parts.append(f"max={array.max():.3f}")
    return "  ".join(parts)


def bucket_label(index: int) -> str:
    low = 0.0 if index == 0 else DURATION_BUCKETS[index - 1]
    high = DURATION_BUCKETS[index]
    return f"{low:g}-{high:g}s" if high != float("inf") else f"{low:g}s+"


def print_summary(results: list[SegmentScore], refs: list[VoiceRef], args: argparse.Namespace) -> None:
    print()
    print(f"{COL_ACCENT}{'=' * 30} Summary {'=' * 30}{COL_DEFAULT}")

    counts: dict[str, int] = {}
    for result in results:
        counts[result.verdict] = counts.get(result.verdict, 0) + 1
    print("Verdicts: " + ", ".join(f"{key}={value}" for key, value in sorted(counts.items())))
    num_index_matched = sum(1 for result in results if result.match_method == "index")
    if num_index_matched:
        print(f"{COL_DIM}{num_index_matched} segment(s) matched by line voice assignment, not file name tag (marked *){COL_DEFAULT}")

    def is_included(result: SegmentScore) -> bool:
        if result.own is None or result.ref is None or result.ref.embedding is None:
            return False
        return not args.eligible_only or result.verdict in ("PASS", "FAIL")

    included = [result for result in results if is_included(result)]
    scope = "eligible (PASS/FAIL only)" if args.eligible_only else "all scored with a reference"
    print(f"Distributions over segments: {scope}")

    low_percentiles = [1, 5, 10, 25, 50]
    high_percentiles = [50, 75, 90, 95, 99]

    print()
    print(f"{COL_ACCENT}Own-voice similarity{COL_DEFAULT}")
    print(f"  all            {percentile_string([r.own for r in included if r.own is not None], low_percentiles)}")
    model_tags = sorted({result.segment.model_tag for result in included})
    for model_tag in model_tags:
        values = [r.own for r in included if r.own is not None and r.segment.model_tag == model_tag]
        print(f"  {model_tag:<14} {percentile_string(values, low_percentiles)}")
    for ref in refs:
        values = [r.own for r in included if r.own is not None and r.ref is ref]
        if values:
            crop = " (crop)" if ref.is_crop else ""
            print(f"  {ref.label:<14} {percentile_string(values, low_percentiles)}  {COL_DIM}ref={ref.duration:.1f}s{crop}{COL_DEFAULT}")

    print()
    print(f"{COL_ACCENT}Own-voice similarity by duration{COL_DEFAULT}  {COL_DIM}(below = count under threshold {args.threshold:.2f}){COL_DEFAULT}")
    for index in range(len(DURATION_BUCKETS)):
        low = 0.0 if index == 0 else DURATION_BUCKETS[index - 1]
        high = DURATION_BUCKETS[index]
        values = [r.own for r in included if r.own is not None and low <= r.duration < high]
        if not values:
            continue
        num_below = sum(1 for value in values if value < args.threshold)
        print(f"  {bucket_label(index):<10} {percentile_string(values, [5, 10, 50])}  below={num_below}")

    others = [r.best_other for r in included if r.best_other is not None]
    if others:
        print()
        print(f"{COL_ACCENT}Best other-voice similarity{COL_DEFAULT}  {COL_DIM}(segment vs the closest other project voice, same-speaker refs excluded){COL_DEFAULT}")
        print(f"  all            {percentile_string(others, high_percentiles)}")
        for index in range(len(DURATION_BUCKETS)):
            low = 0.0 if index == 0 else DURATION_BUCKETS[index - 1]
            high = DURATION_BUCKETS[index]
            values = [r.best_other for r in included if r.best_other is not None and low <= r.duration < high]
            if values:
                num_above = sum(1 for value in values if value >= args.threshold)
                print(f"  {bucket_label(index):<10} {percentile_string(values, [50, 90, 95])}  at/above={num_above}")

        valid_refs = [ref for ref in refs if ref.embedding is not None]
        if len(valid_refs) > 1:
            print()
            print(f"{COL_ACCENT}Reference vs reference similarity{COL_DEFAULT}")
            for i, a in enumerate(valid_refs):
                for b in valid_refs[i + 1:]:
                    assert a.embedding is not None and b.embedding is not None
                    print(f"  {a.label:<14} {b.label:<14} {SpeakerVerifier.cosine(a.embedding, b.embedding):.3f}")

    count = args.list_count
    if count > 0 and included:
        print()
        print(f"{COL_ACCENT}Lowest own-voice similarity{COL_DEFAULT}")
        for result in sorted(included, key=lambda r: r.own if r.own is not None else 0.0)[:count]:
            print_score_line(result)
        with_other = [r for r in included if r.best_other is not None]
        if with_other:
            print()
            print(f"{COL_ACCENT}Highest other-voice similarity{COL_DEFAULT}")
            for result in sorted(with_other, key=lambda r: r.best_other or 0.0, reverse=True)[:count]:
                print_score_line(result)


def run_fbank_check(verifier: SpeakerVerifier, paths: list[Path], refs: list[VoiceRef], num_files: int = 5) -> None:
    """Compares numpy vs torchaudio fbank features and the resulting embeddings."""
    print(f"{COL_ACCENT}Fbank check (numpy vs torchaudio.compliance.kaldi){COL_DEFAULT}")
    candidates = [Path(ref.path) for ref in refs if not ref.error][:2] + paths[:num_files]
    for path in candidates:
        sound = SoundFileUtil.load(str(path))
        if isinstance(sound, str):
            print(f"  {path.name}: {sound}")
            continue
        waveform = SpeakerVerifier.prepare_waveform(sound)
        a = SpeakerVerifier.fbank_numpy(waveform)
        b = SpeakerVerifier.fbank_torchaudio(waveform)
        if a.shape != b.shape:
            print(f"  {path.name}: shape mismatch {a.shape} vs {b.shape}")
            continue
        max_diff = float(np.abs(a - b).max()) if a.size else 0.0
        similarity = SpeakerVerifier.cosine(verifier.embed(sound), verifier.embed(sound, use_torchaudio_fbank=True))
        print(f"  frames={a.shape[0]:<5} max_abs_diff={max_diff:.2e}  embedding_cosine={similarity:.6f}  {path.name[:60]}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Score project sound segments against their voice references.")
    parser.add_argument("project_dir", help="Project directory (contains project.json and segments/)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help=f"Provisional fail threshold (default {DEFAULT_THRESHOLD})")
    parser.add_argument("--min-duration", type=float, default=DEFAULT_MIN_DURATION, help=f"Provisional minimum checked duration in seconds (default {DEFAULT_MIN_DURATION})")
    parser.add_argument(
        "--min-words", type=int, default=DEFAULT_MIN_WORDS,
        help=f"Minimum intended spoken words for a verdict (default {DEFAULT_MIN_WORDS}; 0 disables this gate)",
    )
    parser.add_argument("--eligible-only", action="store_true", help="Restrict summary distributions and lists to eligible segments")
    parser.add_argument("--list-count", type=int, default=DEFAULT_LIST_COUNT, help=f"Number of files in each summary list (default {DEFAULT_LIST_COUNT})")
    parser.add_argument("--limit", type=int, default=0, help="Only process the first N segment files")
    parser.add_argument("--quiet", action="store_true", help="Don't print per-segment lines")
    parser.add_argument("--check-fbank", action="store_true", help="Compare numpy and torchaudio fbank features first")
    parser.add_argument("--same-speaker", type=float, default=DEFAULT_SAME_SPEAKER_SIMILARITY, help=f"Ref-vs-ref similarity at which two refs count as the same speaker (default {DEFAULT_SAME_SPEAKER_SIMILARITY})")
    args = parser.parse_args()
    if args.min_words < 0:
        parser.error("--min-words must be nonnegative")

    init_logging(f"{APP_NAME}-voice-similarity")
    Tts.init_local_model_type()

    project = ProjectLoadUtil.load_using_dir_path(args.project_dir, prompt_on_warnings=False)
    if isinstance(project, str):
        print(f"{COL_ERROR}{project}{COL_DEFAULT}")
        return

    try:
        segments_dir = Path(args.project_dir) / PROJECT_SOUND_SEGMENTS_SUBDIR
        paths = get_segment_paths(segments_dir)
        if args.limit > 0:
            paths = paths[:args.limit]

        print(f"Project: {COL_DIM}{args.project_dir}{COL_DEFAULT}")
        print(f"Segments: {COL_DIM}{len(paths)} files{COL_DEFAULT}")
        print(f"Provisional threshold: {COL_DIM}{args.threshold:.2f}{COL_DEFAULT}, min duration: {COL_DIM}{args.min_duration:.2f}s{COL_DEFAULT}")
        print(f"Minimum intended spoken words: {args.min_words or 'off'}")
        print()

        print("Loading speaker verifier...")
        verifier = SpeakerVerifier()
        refs = load_voice_refs(project, verifier)
        mark_same_speaker_refs(refs, args.same_speaker)
        labels = {ref.index: ref.label for ref in refs}
        print(f"{COL_ACCENT}Voice references{COL_DEFAULT}")
        for ref in refs:
            crop = " (crop)" if ref.is_crop else ""
            status = f"{COL_ERROR}{ref.error}{COL_DEFAULT}" if ref.error else f"{ref.duration:.1f}s{crop}"
            same = ""
            if ref.same_speaker:
                same = f"  {COL_DIM}same speaker as: {', '.join(labels[i] for i in sorted(ref.same_speaker))}{COL_DEFAULT}"
            print(f"  {ref.index + 1}. {ref.label:<14} {status}  {COL_DIM}{os.path.basename(ref.path)}{COL_DEFAULT}{same}")
        if not refs:
            print(f"  {COL_ERROR}No voice references with a sample{COL_DEFAULT}")
        print()

        if args.check_fbank:
            run_fbank_check(verifier, paths, refs)

        # Segment loop only: excludes reference embeds and the fbank check
        num_embeds_before = verifier.num_embeds
        embed_seconds_before = verifier.embed_seconds
        inference_seconds_before = verifier.inference_seconds
        loop_start = time.perf_counter()

        results: list[SegmentScore] = []
        for path in paths:
            segment = parse_segment(path)
            if segment is None:
                continue
            result = score_segment(
                project, verifier, segment, refs, args.threshold, args.min_duration, args.min_words,
            )
            results.append(result)
            if not args.quiet:
                print_score_line(result)

        loop_seconds = time.perf_counter() - loop_start
        num_embeds = verifier.num_embeds - num_embeds_before
        inference_seconds = verifier.inference_seconds - inference_seconds_before
        embed_seconds = verifier.embed_seconds - embed_seconds_before
        print()
        print(f"Segments embedded: {num_embeds}, loop time: {loop_seconds:.1f}s")
        if num_embeds:
            print(
                f"Cumulative model inference time: {COL_ACCENT}{inference_seconds:.2f}s{COL_DEFAULT} "
                f"{COL_DIM}({1000 * inference_seconds / num_embeds:.1f} ms avg){COL_DEFAULT}"
            )
            print(
                f"Cumulative embedding time incl. resampling + features: {embed_seconds:.2f}s "
                f"{COL_DIM}({1000 * embed_seconds / num_embeds:.1f} ms avg){COL_DEFAULT}"
            )

        print_summary(results, refs, args)
    finally:
        project.kill()


if __name__ == "__main__":
    main()
