"""Tests for the periodic VRAM snapshot sampler (app_support.vram_sample_scope)
and its wiring around generation batches."""

import logging
import time
from contextlib import contextmanager

from tts_audiobook_tool import app_support
from tts_audiobook_tool.generate_util import GenerateUtil

from generate_files_test_support import (
    StubValidationResult,
    generate_files_mock_stack,
    make_generate_state,
)


def _vram_messages(caplog) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if "[vram]" in record.getMessage()
    ]


def test_vram_sample_scope_logs_on_interval_and_stops_on_exit(
    caplog, monkeypatch
) -> None:
    """The sampler reports while the scope is open and goes quiet after it closes.

    The snapshot builder is faked: the real one imports torch on first use,
    which would dominate the short intervals this test measures (production
    workers have torch loaded long before the sampler starts).
    """
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(
        app_support, "make_memory_snapshot_string", lambda: "fake | snapshot"
    )

    with app_support.vram_sample_scope("gen batch (2 prompts)", interval_seconds=0.05):
        time.sleep(0.18)

    messages = _vram_messages(caplog)
    assert len(messages) >= 2
    assert "gen batch (2 prompts) +" in messages[0]

    count = len(messages)
    time.sleep(0.15)
    assert len(_vram_messages(caplog)) == count


def test_vram_sample_scope_swallows_snapshot_failures(monkeypatch) -> None:
    """A broken diagnostic stops sampling but never breaks the guarded block."""

    def boom() -> str:
        raise RuntimeError("no diagnostics")

    monkeypatch.setattr(app_support, "make_memory_snapshot_string", boom)

    completed = False
    with app_support.vram_sample_scope("x", interval_seconds=0.05):
        time.sleep(0.12)
        completed = True

    assert completed


def test_generate_files_runs_each_batch_inside_the_sampler(monkeypatch) -> None:
    """Every batch of a generation run is wrapped in a VRAM sampling scope."""
    labels: list[str] = []

    @contextmanager
    def recorder(label: str, **_kwargs: object):
        labels.append(label)
        yield

    monkeypatch.setattr(app_support, "vram_sample_scope", recorder)
    state = make_generate_state(num_groups=2)

    def fast_batch(**_kwargs: object) -> list:
        return [StubValidationResult(False)]

    with generate_files_mock_stack(fast_batch):
        GenerateUtil.generate_files(state, {0, 1}, batch_size=1, is_regen=False)

    assert len(labels) == 2
    assert all(label.startswith("gen batch ") for label in labels)


def test_log_unload_memory_snapshot_keeps_its_labelled_format(caplog) -> None:
    """The unload snapshot still logs one labelled snapshot line (refactor guard)."""
    caplog.set_level(logging.INFO)

    app_support.log_unload_memory_snapshot("test label")

    messages = [
        record.getMessage()
        for record in caplog.records
        if "Unload memory snapshot" in record.getMessage()
    ]
    assert len(messages) == 1
    assert "Unload memory snapshot [test label] | " in messages[0]