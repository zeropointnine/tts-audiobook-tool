"""Shared helpers for the per-model *_voice_clone_cache tests."""

import math
import os
import struct
import wave

import torch

from tts_audiobook_tool.app_types import Sound


def cache_key_prefix(path: str) -> str:
    """The normalized voice path that TtsBaseModel's voice-clone cache keys start with."""
    return os.path.normcase(os.path.realpath(os.path.abspath(path)))


def write_voice_file(path, content: bytes = b"voice") -> None:
    """
    A tiny real PCM voice file (WAV or FLAC, by suffix) standing in for a
    sample. Models get voice paths through the canonical-reference layer,
    which reads the file, so placeholder bytes no longer do. Different
    `content` gives different audio and size, as different bytes did.
    """
    import numpy as np
    import soundfile

    rng = np.random.default_rng(sum(content))
    samples = (0.1 * rng.standard_normal(100 * (len(content) + 1))).astype(np.float32)
    soundfile.write(str(path), samples, 16000, subtype="PCM_16")


def make_wav(path, seconds=0.2, sr=16000) -> None:
    """Write a small 16-bit PCM mono wav readable by torchaudio."""
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        frames = bytearray()
        for i in range(int(sr * seconds)):
            frames += struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / sr)))
        w.writeframes(bytes(frames))


class FakeDac:
    """Stand-in for a Fish Speech DAC tokenizer (S1 and S2)."""

    sample_rate = 24000

    def __init__(self):
        self.encode_calls: list[tuple] = []
        self.last_tokens: torch.Tensor | None = None

    def parameters(self):
        # Fake the sliver of the nn.Module API the Fish models touch: they read
        # the first parameter's dtype to move reference audio.
        return iter([torch.zeros(2)])

    def encode(self, audios, audio_lengths):
        # audios arrives as (1, 1, T)
        self.encode_calls.append(tuple(audios.shape))
        self.last_tokens = torch.randint(
            0, 1000, (1, max(1, audios.shape[2] // 5)), dtype=torch.int64
        )
        return self.last_tokens, None

    def from_indices(self, tokens):
        return torch.zeros(1, 1, tokens.shape[1] * 5)


def stub_generate(model, monkeypatch, generated: list) -> None:
    """Replace a Fish model's `generate` with a recorder returning a dummy Sound."""
    monkeypatch.setattr(
        model,
        "generate",
        lambda **kwargs: (generated.append(kwargs), Sound([0.0] * 10, 24000))[1],
    )
