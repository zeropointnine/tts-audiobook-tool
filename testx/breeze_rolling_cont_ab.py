"""
Breeze TTS 2 rolling-continuation A/B prototype (dev tool).

Background
----------
Rolling continuation feeds previously generated segments back as in-context
audio/text so each new segment continues the preceding performance. Three app
models already have an experimental implementation (MOSS, Fish S2, Qwen3 Base;
see docs-dev/tts-rolling-continuation-clear-architecture.md). Breeze TTS 2 is
a natural fit: its voice-clone prompt is already an in-context (transcript,
audio) pair, its forward accepts multiple audio segments per request, and
`generate()` can return the generated codec frames directly
(`return_dict_in_generate=True`), which this prototype caches verbatim — no
waveform re-encode, unlike MOSS.

This script is the temporary implementation. It loads a project's stored
segments and voice 1, then generates the same segment range twice, interleaved
per segment and with the same seed per segment:

  rolling       bootstrap from the voice sample, then condition each segment
                on the sample plus the previously generated (text, frames)
                pairs, pruned against the model's 2048-position trained
                context (frame-aware, with a configurable generation reserve).
  conventional   the app's current batch-1 behavior: every segment conditions
                only on the voice sample (`ref_clone_tata`).

Both passes are pure voice clone: voice instructions are ignored (a
continuation-aware `ref_edit_tata` would also need continuation-aware CFG
branches), and segment text is used exactly as stored in the project (no word
substitutions or other prep). The voice's LoRA, if any, is merged through the
app's `lora_switch` machinery, as a real run would. Segment 0 has identical
context in both passes, so its two outputs should match exactly — a free
determinism check (`return_dict_in_generate` must not change sampling).

Outputs (default under /tmp, like other testx scripts): per-segment WAVs in
`rolling/` and `conventional/`, one concatenated track per pass, and a
`manifest.json` with the run arguments and per-segment stats (prompt
positions, generated frames, history length, errors).

Examples
--------
  ./venv-breeze/bin/python -m testx.breeze_rolling_cont_ab --list
  ./venv-breeze/bin/python -m testx.breeze_rolling_cont_ab --start 40 --count 20
  ./venv-breeze/bin/python -m testx.breeze_rolling_cont_ab \
      --project-dir /path/to/project --seed 7 --max-history 3 --out /tmp/breeze_ab

Requires CUDA (`BreezeModel`). Voice 1 must be configured as intended: the
script prints its sample/transcript/LoRA at startup and stops if the sample or
its transcript is missing — every rolling-continuation segment conditions on
that reference.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
import torch
from transformers import LogitsProcessorList  # type: ignore

from breeze_tts.infer import templates as breeze_templates  # type: ignore
from breeze_tts.infer.audio import encode_prompt_audio  # type: ignore
from breeze_tts.infer.runtime import set_all_seeds, update_generation_config_for_breeze  # type: ignore
from breeze_tts.infer.templates import prepare_inputs  # type: ignore
from breeze_tts.models.logits_process import GeneratedTokenRepetitionPenaltyLogitsProcessor  # type: ignore

from tts_audiobook_tool.app_types import DeviceType
from tts_audiobook_tool.l import L
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.project_support.project_load_util import ProjectLoadUtil
from tts_audiobook_tool.project_support.project_voice_util import ProjectVoiceUtil
from tts_audiobook_tool.project_support.voice_reference_migration import VoiceReferenceMigrationRequired
from tts_audiobook_tool.tts_models.breeze_base_model import BreezeBaseModel, BreezeSampling
from tts_audiobook_tool.tts_models.breeze_model import BreezeModel

MODEL_ID = "breeze_tts_2_local"
DEFAULT_COUNT = 20
DEFAULT_SEED = 1234
DEFAULT_MAX_HISTORY = 2
# Positions kept free of cached history for the next segment's text tokens and
# generated frames; exceeding the trained context is only a quality warning,
# not an error (the app warns the same way).
DEFAULT_RESERVE_FRAMES = 300
# Magic `audio_path` values resolving to in-memory history codes through the
# swapped `_encode_prompt_audio` hook (the app's `_cached_reference_codes`
# pattern), instead of a file on disk.
HISTORY_KEY_PREFIX = "__hist__"


@dataclass
class HistoryItem:
    """One cached accepted segment: its text and generated codec frames."""
    text: str
    codes: torch.Tensor  # (frames, num_codebooks), int16, CPU
    text_tokens: int
    frames: int


def _build_segments(request: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Mirror of upstream's `ref_clone_tata`, extended with generated-history pairs.

    With no history this is exactly the upstream clone template (transcript
    text, reference audio, target text). With history, each cached (text,
    frames) pair is interleaved between the sample and the new text; every
    audio segment is closed with <|audio_eos|> as a turn boundary, matching
    how the reference segment is rendered.
    """
    prefix = breeze_templates._speaker_prefix(request)
    segments: list[dict[str, Any]] = [
        {"type": "text", "text": f"{prefix}{request['ref_text']}"},
        {
            "type": "audio",
            "audio_path": request["ref_audio_path"],
            "append_eos": True,
            "drop_last_frame": False,
        },
    ]
    for index, (history_text, _) in enumerate(request.get("history") or []):
        segments.append({"type": "text", "text": f"{prefix}{history_text}"})
        segments.append({
            "type": "audio",
            "audio_path": f"{HISTORY_KEY_PREFIX}{index}",
            "append_eos": True,
            "drop_last_frame": False,
        })
    segments.append({"type": "text", "text": f"{prefix}{request['text']}"})
    return segments


TEMPLATE = breeze_templates.TemplateSpec(
    name="proto_ref_clone_rolling",
    required_fields=("text", "ref_audio_path", "ref_text"),
    build_segments=_build_segments,
)


@contextmanager
def _served_codes(codes_by_key: dict[str, torch.Tensor]) -> Iterator[None]:
    """
    Swap upstream's module-level encode hook for a cache-backed one, as
    `BreezeModel._cached_reference_codes` does. The reference clip's real path
    is pre-cached (encode once for the whole run); history segments resolve
    through magic keys to their in-memory codes.
    """
    original = breeze_templates._encode_prompt_audio

    def encode(audio_tokenizer: Any, audio_path: str) -> torch.Tensor:
        hit = codes_by_key.get(str(audio_path))
        if hit is not None:
            return hit
        return original(audio_tokenizer, audio_path)

    breeze_templates._encode_prompt_audio = encode
    try:
        yield
    finally:
        breeze_templates._encode_prompt_audio = original


def _generated_codes(model: Any, row: torch.Tensor) -> torch.Tensor:
    """
    Un-patch and trim one row of `BreezeGenerateOutput.sequences`, mirroring
    the library's decode path (generation_breeze.py): these frames are exactly
    what was decoded into the output waveform, in the same token space as the
    reference codes, so they can be fed back as context verbatim.
    """
    num_codebooks = model.config.num_codebooks
    patch_size = row.shape[-1] // num_codebooks
    codes = row.reshape(row.shape[0] * patch_size, num_codebooks)
    # Truncate at the first pad frame (EOS rows are stored as all-pad)
    is_pad_frame = (codes == model.config.codebook_pad_token_id).all(dim=-1)
    eos_positions = is_pad_frame.nonzero()
    if eos_positions.numel() != 0:
        codes = codes[: eos_positions[0].item()]
    return codes.detach().to(torch.int16).cpu().contiguous()


def _generate_once(
        model: BreezeModel,
        request: dict[str, Any],
        codes_by_key: dict[str, torch.Tensor],
        sampling: BreezeSampling,
        seed: int,
) -> tuple[np.ndarray, torch.Tensor, int]:
    """
    One batch-1 generation, as the app's batch path does it (same generation
    config, seeding order and repetition penalty), plus the generated codec
    frames. An empty `history` in the request makes this the conventional
    (upstream clone) path; no CFG here, so a single seed per call suffices.
    """
    assert model._model is not None
    assert model._tokenizer is not None
    assert model._audio_tokenizer is not None
    update_generation_config_for_breeze(model._model, {
        "do_sample": True,
        "temperature": sampling.temperature,
        "top_k": sampling.top_k,
        "top_p": sampling.top_p,
        "depth_decoder_do_sample": True,
        "depth_decoder_temperature": sampling.temperature,
        "depth_decoder_top_k": sampling.top_k,
        "depth_decoder_top_p": sampling.top_p,
        "max_new_tokens": BreezeBaseModel.MAX_NEW_TOKENS,
    })
    set_all_seeds(seed)
    with _served_codes(codes_by_key):
        inputs: dict[str, Any] = prepare_inputs(
            model._tokenizer, model._audio_tokenizer, model._model, [request], TEMPLATE,
            guidance_scale=1.0, guidance_scale_ref=None, guidance_scale_ins=None,
        )
    prompt_positions = int(inputs["attention_mask"].sum().item())
    logits_processor = LogitsProcessorList([
        GeneratedTokenRepetitionPenaltyLogitsProcessor(sampling.repetition_penalty)
    ])
    with torch.inference_mode():
        output = model._model.generate(
            **inputs,
            output_audio=True,
            audio_tokenizer=model._audio_tokenizer,
            logits_processor=logits_processor,
            max_new_tokens=BreezeBaseModel.MAX_NEW_TOKENS,
            return_dict_in_generate=True,
        )
    audio = output.audio[0].detach().float().cpu().numpy().reshape(-1)
    codes = _generated_codes(model._model, output.sequences[0])
    return audio, codes, prompt_positions


def _estimate_positions(ref_text_tokens: int, ref_frames: int, history: list[HistoryItem]) -> int:
    """Prompt positions a continuation request would occupy: one text-token
    run per text segment, one position per audio frame, plus one <|audio_eos|>
    per audio segment."""
    total = ref_text_tokens + ref_frames + 1
    for item in history:
        total += item.text_tokens + item.frames + 1
    return total


def _cache_history_item(
        history: list[HistoryItem],
        item: HistoryItem,
        ref_text_tokens: int,
        ref_frames: int,
        max_history: int,
        reserve_frames: int,
) -> None:
    """Append the newest accepted segment, then prune oldest entries while
    either the segment count or the estimated prompt positions (including a
    generation reserve for the next segment) exceed the limits."""
    history.append(item)
    while len(history) > max_history:
        history.pop(0)
    position_limit = BreezeBaseModel.MAX_POSITIONS - reserve_frames
    while history and _estimate_positions(ref_text_tokens, ref_frames, history) > position_limit:
        history.pop(0)


def _text_token_count(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _write_track(wav_paths: list[Path], out_path: Path, sample_rate: int) -> None:
    arrays = [sf.read(path, dtype="float32")[0] for path in wav_paths if path.exists()]
    if not arrays:
        return
    sf.write(out_path, np.concatenate(arrays), sample_rate)


def _list_segments(project: Project) -> None:
    groups = project.phrase_groups
    print(f"Project segments ({len(groups)} phrase groups, 0-based):")
    for index, group in enumerate(groups):
        text = group.text.strip()
        preview = " ".join(text.split())[:70]
        marker = "" if text else "  (empty, skipped)"
        print(f"  [{index:4d}] {len(text.split()):3d}w  {preview}{marker}")
    voices = project.voice_references
    if voices and voices[0].file_name:
        voice = voices[0]
        lora = voice.loras.get(MODEL_ID)
        print(f"Voice 1: {voice.file_name} | transcript: {voice.transcript!r} | "
              f"LoRA: {lora.target.display_name() if lora else 'none'}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Breeze TTS 2 rolling-continuation vs conventional A/B prototype "
                    "(see the module docstring)."
    )
    parser.add_argument("--project-dir", default=".",
                        help="Project directory containing project.json (default: current directory)")
    parser.add_argument("--start", type=int, default=None,
                        help="First segment index (0-based); prompted for if omitted")
    parser.add_argument("--count", type=int, default=DEFAULT_COUNT,
                        help=f"Number of segments to generate (default {DEFAULT_COUNT})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Fixed seed shared by both passes per segment (default {DEFAULT_SEED})")
    parser.add_argument("--out", default="",
                        help="Output directory (default: /tmp/breeze_rolling_cont_ab/<timestamp>)")
    parser.add_argument("--max-history", type=int, default=DEFAULT_MAX_HISTORY,
                        help=f"Maximum cached segments in the rolling context (default {DEFAULT_MAX_HISTORY})")
    parser.add_argument("--reserve-frames", type=int, default=DEFAULT_RESERVE_FRAMES,
                        help=f"Context positions reserved for the next segment's generation "
                             f"(default {DEFAULT_RESERVE_FRAMES})")
    parser.add_argument("--list", action="store_true",
                        help="List the project's segments and voice 1, then exit (no model load)")
    args = parser.parse_args()

    # Project loading logs warnings through `printt`; the app initializes L, so
    # standalone scripts must too (as other testx scripts do).
    L.init("breeze_rolling_cont_ab")

    project_dir = os.path.abspath(args.project_dir)
    try:
        project = ProjectLoadUtil.load_using_dir_path(
            project_dir, prompt_on_warnings=False, prompt_on_migration=False,
        )
    except VoiceReferenceMigrationRequired as e:
        print(f"Project voice references need a migration the app performs interactively: {e}")
        return 1
    if isinstance(project, str):
        print(f"Couldn't load the project: {project}")
        return 1

    if args.list:
        _list_segments(project)
        return 0

    if project.tts_model_type != MODEL_ID:
        print(f"Note: the project's current model is '{project.tts_model_type}'; "
              f"this prototype forces Breeze TTS 2 (local) regardless.")

    # The experiment's text source: the project's stored segment text, as-is.
    groups = project.phrase_groups
    if not groups:
        print("The project has no text segments (no project_text.json / book payload). "
              "Open it in the app once to load text, or point --project-dir at a project that has it.")
        return 1

    # Voice 1 must be configured as intended; everything downstream conditions on it.
    voices = project.voice_references
    if not voices or not voices[0].file_name:
        print("Voice 1 has no sample. Rolling continuation needs a voice-clone reference; "
              "configure voice 1 in the app first.")
        return 1
    voice = voices[0]
    transcript = voice.transcript.strip()
    if not transcript:
        print("Voice 1 has a sample but no transcript; Breeze requires the reference "
              "transcript alongside the reference audio.")
        return 1
    try:
        ref_path = ProjectVoiceUtil.resolve_model_voice_file_path(project, voice.file_name)
    except Exception as e:
        print(f"Couldn't resolve voice 1's sample: {e}")
        return 1
    if not os.path.isfile(ref_path):
        print(f"Voice 1's sample file doesn't exist: {ref_path}")
        return 1
    lora = voice.loras.get(MODEL_ID)
    instructions = voice.instructions.get(MODEL_ID, "").strip()

    print("Voice 1 is this experiment's only voice source. Make sure it is configured as intended:")
    print(f"  sample:     {ref_path}")
    print(f"  transcript: {transcript!r}   (must match the sample exactly)")
    if lora is not None:
        print(f"  LoRA:       {lora.target.display_name()} @ strength {lora.strength}   (merged onto the base weights)")
    else:
        print("  LoRA:       none (checkpoint weights as shipped)")
    if instructions:
        print(f"  Note: voice 1 has instructions ({instructions[:40]!r}...), but this prototype ignores them:")
        print("        both passes are pure voice clone, for a clean context comparison.")
    print("  Segment text is used exactly as stored in the project (no substitutions or other prep).")
    print()

    if args.count < 1:
        print("--count must be at least 1")
        return 1

    def select_range(start: int) -> list[tuple[int, str]]:
        """Segments in [start, start + count), original project indices, empties skipped."""
        return [
            (index, group.text.strip())
            for index, group in enumerate(groups)
            if group.text.strip() and start <= index < start + args.count
        ]

    if args.start is None:
        if not sys.stdin.isatty():
            print("--start is required when stdin is not a terminal")
            return 1
        answer = input(f"Start segment index (0-based, {len(groups)} segments): ").strip()
        try:
            start = int(answer)
        except ValueError:
            print(f"Not a number: {answer!r}")
            return 1
    else:
        start = args.start

    # Select the segment range (original project indices preserved).
    selected = select_range(start)
    if not selected:
        print(f"No non-empty segments in the requested range "
              f"[{start}, {start + args.count}) of {len(groups)} segments.")
        return 1
    if len(selected) < args.count:
        print(f"Note: only {len(selected)} of {args.count} requested segments are non-empty; "
              f"generating {len(selected)}.")

    if args.out:
        out_dir = Path(args.out)
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = Path("/tmp") / "breeze_rolling_cont_ab" / stamp
    rolling_dir = out_dir / "rolling"
    conventional_dir = out_dir / "conventional"
    rolling_dir.mkdir(parents=True, exist_ok=True)
    conventional_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading Breeze TTS 2 ({BreezeBaseModel.HF_REPO_ID})...")
    try:
        model = BreezeModel(DeviceType.CUDA)
    except Exception as e:
        print(f"Couldn't load the model: {e}")
        return 1

    if lora is not None:
        assert model._loras is not None
        error = model._loras.activate(lora)
        if error:
            print(f"Couldn't apply voice 1's LoRA: {error}")
            return 1
        print(f"LoRA active: {model._loras.active_display}")

    sampling = BreezeBaseModel.resolve_sampling(project)
    sample_rate = BreezeBaseModel.INFO.default_output_sample_rate
    print(f"Sampling: temperature={sampling.temperature}, top_k={sampling.top_k}, "
          f"top_p={sampling.top_p}, repetition_penalty={sampling.repetition_penalty}; seed={args.seed}")

    # Encode the reference clip once for the whole run (as the app's voice-clone
    # cache does); the codes don't depend on the transcript.
    assert model._audio_tokenizer is not None
    ref_codes = encode_prompt_audio(model._audio_tokenizer, ref_path)
    ref_frames = int(ref_codes.shape[0])
    assert model._tokenizer is not None
    ref_text_tokens = _text_token_count(model._tokenizer, transcript)
    print(f"Reference: {ref_frames} frames ({ref_frames / BreezeBaseModel.FRAME_RATE:.1f}s), "
          f"{ref_text_tokens} transcript tokens")

    history: list[HistoryItem] = []
    manifest: dict[str, Any] = {
        "argv": sys.argv,
        "project_dir": project_dir,
        "voice": {
            "path": ref_path,
            "transcript": transcript,
            "lora": (lora.target.display_name() if lora else None),
            "lora_strength": (lora.strength if lora else None),
            "instructions_ignored": instructions or None,
        },
        "sampling": {
            "temperature": sampling.temperature,
            "top_k": sampling.top_k,
            "top_p": sampling.top_p,
            "repetition_penalty": sampling.repetition_penalty,
            "seed": args.seed,
        },
        "budget": {
            "max_history": args.max_history,
            "reserve_frames": args.reserve_frames,
            "max_positions": BreezeBaseModel.MAX_POSITIONS,
        },
        "reference": {"frames": ref_frames, "text_tokens": ref_text_tokens},
        "segments": [],
        "interrupted": False,
    }

    print(f"Generating {len(selected)} segments ({args.start}+): rolling vs conventional, "
          f"interleaved, same seed per segment.\n")
    interrupted = False
    try:
        for position, (seg_index, text) in enumerate(selected):
            words = len(text.split())
            row: dict[str, Any] = {"index": seg_index, "words": words}
            print(f"[{position + 1}/{len(selected)}] segment {seg_index} ({words}w)")

            # --- rolling pass ---
            codes_by_key: dict[str, torch.Tensor] = {ref_path: ref_codes}
            history_pairs = []
            for history_index, item in enumerate(history):
                key = f"{HISTORY_KEY_PREFIX}{history_index}"
                codes_by_key[key] = item.codes
                history_pairs.append((item.text, key))
            request = {
                "id": f"rolling-{seg_index}",
                "text": text,
                "speaker": BreezeBaseModel.SPEAKER,
                "ref_audio_path": ref_path,
                "ref_text": transcript,
                "history": history_pairs,
            }
            started = time.perf_counter()
            try:
                audio, codes, prompt_positions = _generate_once(model, request, codes_by_key, sampling, args.seed)
                seconds = len(audio) / sample_rate
                frames = round(seconds * BreezeBaseModel.FRAME_RATE)
                wav_path = rolling_dir / f"seg_{seg_index:04d}.wav"
                sf.write(wav_path, audio, sample_rate)
                if prompt_positions + frames > BreezeBaseModel.MAX_POSITIONS:
                    print(f"  Warning: prompt + generated audio ({prompt_positions + frames} positions) "
                          f"exceeds the model's {BreezeBaseModel.MAX_POSITIONS}-position context; "
                          f"quality may degrade")
                if codes.shape[0] > 0:
                    _cache_history_item(
                        history,
                        HistoryItem(
                            text=text,
                            codes=codes,
                            text_tokens=_text_token_count(model._tokenizer, text),
                            frames=frames,
                        ),
                        ref_text_tokens, ref_frames,
                        args.max_history, args.reserve_frames,
                    )
                else:
                    print("  Warning: no codec frames generated; history not extended")
                row["rolling"] = {
                    "history_len": len(history_pairs),
                    "prompt_positions": prompt_positions,
                    "frames": frames,
                    "seconds": round(seconds, 1),
                    "elapsed_s": round(time.perf_counter() - started, 1),
                    "wav": str(wav_path),
                }
                print(f"  rolling:     history={len(history_pairs)} prompt={prompt_positions} "
                      f"frames={frames} ({seconds:.1f}s) in {time.perf_counter() - started:.1f}s")
            except Exception as e:
                # App semantics: a failed candidate breaks the chain; the next
                # segment re-bootstraps from the voice sample.
                history.clear()
                row["rolling"] = {"error": str(e)}
                print(f"  rolling:     ERROR {e} (history cleared)")

            # --- conventional pass (stateless; same seed) ---
            request = {
                "id": f"conventional-{seg_index}",
                "text": text,
                "speaker": BreezeBaseModel.SPEAKER,
                "ref_audio_path": ref_path,
                "ref_text": transcript,
                "history": [],
            }
            started = time.perf_counter()
            try:
                audio, _codes, prompt_positions = _generate_once(model, request, {ref_path: ref_codes}, sampling, args.seed)
                seconds = len(audio) / sample_rate
                frames = round(seconds * BreezeBaseModel.FRAME_RATE)
                wav_path = conventional_dir / f"seg_{seg_index:04d}.wav"
                sf.write(wav_path, audio, sample_rate)
                row["conventional"] = {
                    "prompt_positions": prompt_positions,
                    "frames": frames,
                    "seconds": round(seconds, 1),
                    "elapsed_s": round(time.perf_counter() - started, 1),
                    "wav": str(wav_path),
                }
                print(f"  conventional: prompt={prompt_positions} frames={frames} ({seconds:.1f}s) "
                      f"in {time.perf_counter() - started:.1f}s")
            except Exception as e:
                row["conventional"] = {"error": str(e)}
                print(f"  conventional: ERROR {e}")

            manifest["segments"].append(row)
            print()
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted; writing partial results.")

    manifest["interrupted"] = interrupted
    rolling_paths = [Path(row["rolling"]["wav"]) for row in manifest["segments"] if "wav" in row.get("rolling", {})]
    conventional_paths = [Path(row["conventional"]["wav"]) for row in manifest["segments"] if "wav" in row.get("conventional", {})]
    _write_track(rolling_paths, out_dir / "rolling_full.wav", sample_rate)
    _write_track(conventional_paths, out_dir / "conventional_full.wav", sample_rate)
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")

    model.end_generation_run()
    print(f"Done. Outputs in {out_dir}")
    print(f"  rolling_full.wav / conventional_full.wav for continuous listening; "
          f"manifest.json for per-segment stats.")
    print("Note: segment 0 had identical context in both passes, so its two WAVs "
          "should match exactly — compare them first as a determinism check.")
    return 0


if __name__ == "__main__":
    sys.exit(main())