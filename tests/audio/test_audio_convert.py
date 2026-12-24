"""File-to-file conversion progress reporting (audio_convert)."""

from __future__ import annotations

from pathlib import Path

import pytest
import soundfile as sf

from audio_fixture_support import sine
from tts_audiobook_tool.sound.audio_convert import transcode_to_aac

pytestmark = pytest.mark.no_ffmpeg_exe


def test_transcode_to_aac_reports_progress(tmp_path: Path) -> None:
    # on_progress must fire during the encode with cumulative seconds that
    # never go backwards, a known total, and a final report at the total
    source = tmp_path / "book.flac"
    sf.write(str(source), sine(440, 48000, 3.0), 48000, subtype="PCM_16")
    output = tmp_path / "book.m4b"

    reports: list[tuple[float, float | None]] = []
    transcode_to_aac(
        str(source), str(output),
        on_progress=lambda done, total: reports.append((done, total)),
    )

    assert output.is_file()
    assert reports, "on_progress was never called"
    assert all(total == pytest.approx(3.0, abs=0.05) for _, total in reports)
    assert [done for done, _ in reports] == sorted(done for done, _ in reports)
    assert reports[-1][0] == pytest.approx(3.0, abs=0.05)
