from __future__ import annotations

"""
Application-level support helpers that span multiple runtime concerns.

This module is the shared landing place for cross-cutting app behaviors that
do not fit cleanly into the narrower path, hashing, or display helper modules.

It intentionally keeps these convenience functions together at the package root
while the more domain-specific support code lives in dedicated submodules.
"""

import logging
import os
import random
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from tts_audiobook_tool.app_support import app_memory
from tts_audiobook_tool.app_types import ModelWarmUpResult
from tts_audiobook_tool.constants_config import *
from tts_audiobook_tool.constants_hints import *
from tts_audiobook_tool.l import L
from tts_audiobook_tool.util import *

is_logging_initialized = False


def init_logging(name: str = APP_NAME) -> None:

    global is_logging_initialized
    import warnings

    if is_logging_initialized:
        return
    is_logging_initialized = True

    L.init(name)
    L.i("START " + "-" * 60)

    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("filelock").setLevel(logging.WARNING)
    logging.getLogger("numba").setLevel(logging.WARNING)
    logging.getLogger("watchdog.observers.inotify_buffer").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", module="pyloud")
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    logging.getLogger("pocket_tts.models.tts_model").setLevel(logging.WARNING)
    warnings.filterwarnings(
        "ignore",
        message="This search incorrectly ignores the root element.*",
        category=FutureWarning,
        module="ebooklib\\.epub",
    )


def make_worker_log_file_path() -> str:
    """Path of the model worker's log file.

    The worker initializes logging with ``f"{APP_NAME}-worker"``; ``l.L``
    places log files in the temp dir as ``<name>.log``. The main process can
    compute the same path to point users at the worker's own diagnostics.
    """
    import tempfile

    return os.path.join(tempfile.gettempdir(), f"{APP_NAME}-worker.log")


def set_seed(seed: int) -> None:
    """
    Sets random seed across torch, numpy, and random.

    This is oftentimes sufficient to make the inference of torch-based TTS models idempotent.
    (Must be tested carefully to verify, ofc)
    """
    import numpy as np
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


def play_done_sound() -> None:
    _play_notification_sound("done.wav")


def play_fatal_gen_sound() -> None:
    _play_notification_sound("error.wav")


def _play_notification_sound(file_name: str) -> None:
    from tts_audiobook_tool.sound.play_sound_util import PlaySoundUtil

    # Chimes are optional; neither a start error nor a later device failure
    # should interfere with the operation being reported.
    PlaySoundUtil.play_sound_file_async(make_assets_file_path(file_name))

def make_memory_string(base_color=COL_DIM, accent_color=COL_ACCENT, always_one_decimal=False) -> str:
    """ Makes ANSI-formatted memory string"""
    result = app_memory.get_nv_vram()
    if result is None:
        vram_string = ""
    else:
        used, total = result
        vram_string = f"{base_color}VRAM: {accent_color}{make_gb_string(used, always_one_decimal)}{base_color}/{make_gb_string(total, always_one_decimal)}"

    shared_result = app_memory.get_shared_gpu_memory()
    if shared_result is None:
        shared_string = ""
    else:
        _, shared = shared_result
        shared_string = f"{base_color}shared VRAM: {accent_color}{make_gb_string(shared, always_one_decimal)}"

    result = app_memory.get_system_ram()
    if result is None:
        ram_string = ""
    else:
        used, total = result
        ram_string = f"{base_color}RAM: {accent_color}{make_gb_string(used, always_one_decimal)}{base_color}/{make_gb_string(total, always_one_decimal)}"

    parts = [s for s in [vram_string, shared_string, ram_string] if s]
    if not parts:
        return ""
    return f"{base_color}, ".join(parts)


def make_memory_snapshot_string(*, detailed_stats: bool = False) -> str:
    """One " | "-joined memory snapshot: PyTorch CUDA allocator stats plus
    this process's total GPU memory via NVML.

    Best-effort by design: each section reports its own failure inline (eg
    ``torch_cuda_unavailable``) instead of raising, so callers on any machine
    get a usable line. ``detailed_stats`` adds the fragmentation-oriented
    allocator counters (the unload snapshot's full format).
    """
    parts: list[str] = []

    import torch

    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            allocated = torch.cuda.memory_allocated()
            reserved = torch.cuda.memory_reserved()
            max_allocated = torch.cuda.max_memory_allocated()
            max_reserved = torch.cuda.max_memory_reserved()
            parts.extend([
                f"torch_allocated={make_gb_string(allocated)}",
                f"torch_reserved={make_gb_string(reserved)}",
                f"torch_max_allocated={make_gb_string(max_allocated)}",
                f"torch_max_reserved={make_gb_string(max_reserved)}",
            ])

            if detailed_stats:
                stats = torch.cuda.memory_stats()

                def add_stat_bytes(label_text: str, stat_key: str) -> None:
                    value = stats.get(stat_key)
                    if value is not None:
                        parts.append(f"{label_text}={make_gb_string(int(value))}")

                def add_stat_int(label_text: str, stat_key: str) -> None:
                    value = stats.get(stat_key)
                    if value is not None:
                        parts.append(f"{label_text}={int(value)}")

                add_stat_bytes("active_bytes", "active_bytes.all.current")
                add_stat_bytes("inactive_split_bytes", "inactive_split_bytes.all.current")
                add_stat_bytes("requested_bytes", "requested_bytes.all.current")
                add_stat_bytes("allocated_bytes", "allocated_bytes.all.current")
                add_stat_bytes("reserved_bytes", "reserved_bytes.all.current")
                add_stat_int("active_blocks", "active.all.current")
                add_stat_int("segment_count", "segment.all.current")
        except Exception as e:
            parts.append(f"torch_cuda_error={e}")
    else:
        parts.append("torch_cuda_unavailable")

    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        pid = os.getpid()
        process_bytes = None

        try:
            for proc in pynvml.nvmlDeviceGetComputeRunningProcesses(handle):
                if proc.pid == pid:
                    process_bytes = int(proc.usedGpuMemory)
                    break
        except Exception as e:
            parts.append(f"nvml_compute_proc_error={e}")

        try:
            for proc in pynvml.nvmlDeviceGetGraphicsRunningProcesses(handle):
                if proc.pid == pid:
                    used = int(proc.usedGpuMemory)
                    process_bytes = used if process_bytes is None else process_bytes + used
                    break
        except Exception as e:
            parts.append(f"nvml_graphics_proc_error={e}")

        if process_bytes is None:
            parts.append(f"pid_gpu_memory=none pid={pid}")
        else:
            parts.append(f"pid_gpu_memory={make_gb_string(process_bytes)} pid={pid}")

        pynvml.nvmlShutdown()
    except Exception as e:
        parts.append(f"nvml_error={e}")

    return " | ".join(parts)


def log_unload_memory_snapshot(label: str) -> None:
    L.i(f"Unload memory snapshot [{label}] | {make_memory_snapshot_string(detailed_stats=True)}")


# Interval of the periodic VRAM snapshots taken around generation batches.
VRAM_SAMPLE_INTERVAL_SECONDS = 10.0


@contextmanager
def vram_sample_scope(
    label: str,
    interval_seconds: float = VRAM_SAMPLE_INTERVAL_SECONDS,
) -> Iterator[None]:
    """Log a memory snapshot every ``interval_seconds`` while the block runs.

    The sampler is a daemon thread, so it keeps reporting while the thread it
    guards is stuck: a wedged inference still leaves a VRAM timeline in the
    worker log up to the moment the worker is reset. The generation loop wraps
    each batch in one (see ``GenerateUtil``), so a wedge or slowdown can be
    correlated with the memory headroom at the time. Best-effort: any failure
    inside the sampler stops sampling quietly instead of interfering with the
    guarded work.
    """
    stop = threading.Event()
    started_at = time.monotonic()

    def sample() -> None:
        try:
            while not stop.wait(interval_seconds):
                elapsed = time.monotonic() - started_at
                L.i(f"[vram] {label} +{elapsed:.0f}s | {make_memory_snapshot_string()}")
        except Exception:
            pass  # diagnostics must never interfere with the guarded work

    thread = threading.Thread(target=sample, name="vram-sampler", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=2.0)


def print_warm_up_result_stop(result: ModelWarmUpResult) -> None:
    """ Prints user-facing feedback for a failed warm-up result. """
    if result.did_interrupt:
        print_feedback("\nCancelled")
    elif result.error:
        print_feedback(f"\nModel initialization failed:\n\n{result.error}", is_error=True)
