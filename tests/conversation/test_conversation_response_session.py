import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, PropertyMock

import numpy as np
import pytest

from tts_audiobook_tool.app_types import Sound
from tts_audiobook_tool.app_types.phrase import Reason
from tts_audiobook_tool.app_types.timed_phrase import TimedPhrase
from tts_audiobook_tool.conversation.conversation_internals import _TtsChunk
from tts_audiobook_tool.conversation.response_session import ResponseSession
from tts_audiobook_tool.conversation.conversation_types import ChunkingConfig
from tts_audiobook_tool.conversation.llm_session import LlmSession
from tts_audiobook_tool.model_worker import ModelWorker
from tts_audiobook_tool.project import Project
from tts_audiobook_tool.sound.sound_device_stream import PlaybackCursor
from tts_audiobook_tool.tts import Tts


def make_session(
    project_payload: dict | None = None,
    phrase_stt_enabled: bool = False,
    echo_override: bool = False,
    *,
    streaming_tts: bool = False,
) -> ResponseSession:
    project = Project.model_validate(project_payload or {})
    state = SimpleNamespace(
        prefs=SimpleNamespace(chat_save=False, chat_save_mic=False),
        project=project,
    )
    sound_stream = MagicMock()
    sound_stream.channels = 1
    sound_stream.cursor.return_value = PlaybackCursor()
    sound_stream.is_playback_complete = True
    sound_stream.buffer_duration = 0.0
    sound_stream.silence_duration.return_value = 0.0
    session = ResponseSession(
        llm=LlmSession(
            api_endpoint_url="https://api.openai.com/v1/chat/completions",
            token="t",
            model="m",
        ),
        state=state,
        chunking_config=ChunkingConfig(language_code="en", streaming_tts=streaming_tts),
        stt_variant=SimpleNamespace(),
        stt_config=SimpleNamespace(),
        sound_stream=sound_stream,
        phrase_stt_enabled=phrase_stt_enabled,
        echo_override=echo_override,
    )
    # Per-turn state is created in __init__, so on_chunk, snapshot, and the
    # save paths can be exercised without running a turn.
    return session


def queue_reply(session: ResponseSession, text: str) -> None:
    """Stand in for a complete LLM reply: the worker then chunks it and exits."""
    session.on_chunk(text)
    session._finish_llm_text(0.0)


def test_snapshot_is_available_before_run_and_detached_from_mutable_state() -> None:
    session = make_session()
    initial = session.snapshot()

    assert initial.spoken_segments == ()
    assert initial.pending_sentences == ()
    assert initial.render_buffer == "..."
    assert initial.play_position_samples == 0
    assert not initial.playback_audible
    assert not initial.playback_done
    assert not initial.llm_content_received
    assert not initial.interrupted

    with session.state_lock:
        session.spoken_segments.append(("Spoken.", 0, 100))
        session.pending_sentences.append("Pending.")
        session.render_buffer = "Partial"
        session.llm_content_received = True
    session.sound_stream.cursor.return_value = PlaybackCursor(50, True)
    current = session.snapshot()
    with session.state_lock:
        session.spoken_segments.clear()
        session.pending_sentences.clear()

    assert initial.spoken_segments == ()
    assert current.spoken_segments == (("Spoken.", 0, 100),)
    assert current.pending_sentences == ("Pending.",)
    assert current.render_buffer == "Partial"
    assert current.llm_content_received
    assert current.play_position_samples == 50
    assert current.playback_audible


@pytest.mark.parametrize("interrupt_before_run", [False, True])
def test_snapshot_lifecycle_and_pre_run_interrupt(monkeypatch, interrupt_before_run) -> None:
    session = make_session()
    reset = MagicMock(return_value="")
    monkeypatch.setattr(ModelWorker, "reset_chat_session_blocking", reset)
    during = []

    def send(_assembled, **kwargs):
        during.append(session.snapshot())
        assert kwargs["interrupt_event"].is_set() == interrupt_before_run

    monkeypatch.setattr(session.llm, "send", send)
    if interrupt_before_run:
        session.request_interrupt()
        session.request_interrupt()
        assert session.snapshot().interrupted
        session.sound_stream.clear_buffer.assert_not_called()

    result = session.run("Hello")
    final = session.snapshot()

    assert len(during) == 1
    assert not during[0].playback_done
    assert during[0].interrupted == interrupt_before_run
    assert final.playback_done
    assert final.interrupted == interrupt_before_run
    assert result.interrupted == interrupt_before_run
    assert session.sound_stream.clear_buffer.called == interrupt_before_run
    assert reset.call_count == 2  # start and one terminal cleanup


def test_echo_override_routes_input_directly_into_response_pipeline(monkeypatch) -> None:
    session = make_session(echo_override=True)
    monkeypatch.setattr(
        ModelWorker, "reset_chat_session_blocking", MagicMock(return_value="")
    )
    llm = session.llm
    assert llm is not None
    send = MagicMock(side_effect=AssertionError("LLM request attempted"))
    monkeypatch.setattr(llm, "send", send)

    def consume_without_tts() -> None:
        for item in session._iter_tts_chunks():
            text = item.text
            with session.state_lock:
                if session.pending_sentences and session.pending_sentences[0] == text:
                    session.pending_sentences.pop(0)
                session.spoken_segments.append((text, 0, 0))

    monkeypatch.setattr(session, "tts_worker", consume_without_tts)

    result = session.run("Echo this exactly.")

    assert result.text == "Echo this exactly."
    assert session.snapshot().llm_content_received
    assert session.snapshot().text == "Echo this exactly."
    send.assert_not_called()


@pytest.mark.parametrize(
    ("reply", "streaming_tts", "expected_chunks"),
    [
        ("Sure.", True, 1),
        (" ".join(f"word{i}" for i in range(60)) + ".", True, 2),
        (" ".join(f"word{i}" for i in range(60)) + ".", False, 3),
    ],
    ids=["short-reply", "long-streaming", "long-non-streaming"],
)
def test_final_flush_chunks_remaining_text(monkeypatch, reply, streaming_tts, expected_chunks) -> None:
    # A short reply still gets spoken at EOF, but a long final sentence is split.
    session = make_session(streaming_tts=streaming_tts)
    monkeypatch.setattr(ModelWorker, "reset_chat_session_blocking", MagicMock(return_value=""))
    monkeypatch.setattr(session.llm, "send", lambda _prompt, *, on_chunk, **_: on_chunk(reply))
    monkeypatch.setattr(session, "tts_worker", lambda: None)

    session.run("Hello")

    queued_text = [chunk.text for chunk in session._iter_tts_chunks()]
    assert len(queued_text) == expected_chunks
    assert all(0 < len(text.split()) <= session.chunking_config.max_words for text in queued_text)
    assert "".join(queued_text) == reply
    assert session.snapshot().pending_sentences == tuple(queued_text)


def test_tts_log_reports_policy_gaps_and_summary(monkeypatch, caplog) -> None:
    # One turn through the real worker: each chunk start shows its policy and
    # outcome, each completion shows a gap when the buffer had run dry (but not
    # for the turn's first chunk), and the summary totals them.
    from tts_audiobook_tool.constants import APP_SAMPLE_RATE

    session = make_session()
    stream = session.sound_stream
    stream.sample_rate = APP_SAMPLE_RATE
    stream.add_data.side_effect = lambda data: (0, len(data))
    speech = (np.random.default_rng(0).standard_normal(APP_SAMPLE_RATE // 2) * 0.1).astype(np.float32)
    # Buffer and silence readings once each chunk's audio is about to be queued
    readings = iter([(0.0, 5.0), (0.0, 0.4), (3.0, 0.0)])
    two_started = threading.Event()
    synthesized = []

    def synthesize(_state, text, *_args, **_kwargs):
        synthesized.append(text)
        if len(synthesized) == 2:
            two_started.set()
        stream.buffer_duration, stream.silence_duration.return_value = next(readings)
        return (Sound(speech, APP_SAMPLE_RATE),), ""

    monkeypatch.setattr(ModelWorker, "reset_chat_session_blocking", lambda **_: "")
    monkeypatch.setattr(ModelWorker, "synthesize_chat_blocking", synthesize)

    def send(_prompt, *, on_chunk, **_kwargs):
        on_chunk("Before we go any further, here")
        on_chunk(" is what I found. Then we wait.")
        # The reply completes only after two chunks were chosen mid-stream
        assert two_started.wait(5)

    monkeypatch.setattr(session.llm, "send", send)
    with caplog.at_level("INFO"):
        session.run("Hello")

    starts = [m for m in caplog.messages if "[chat] tts chunk" in m and " start |" in m]
    dones = [m for m in caplog.messages if "[chat] tts chunk" in m and " done |" in m]
    assert synthesized == ["Before we go any further, ", "here is what I found. ", "Then we wait."]
    assert "policy=aggressive (first generation): cut | source=llm stream | words=5" in starts[0]
    assert "| buffer=0.00s | policy=aggressive (low buffer): no safe cut | source=llm stream" in starts[1]
    assert "| buffer=0.00s | policy=aggressive (low buffer): no safe cut | source=final flush" in starts[2]
    assert "| wake=text |" in starts[0]
    # Before a turn's first audio, there is no runway and silence isn't a gap
    assert "gap" not in dones[0] and "runway" not in dones[0]
    assert "| gap>=0.40s" in dones[1]
    assert "| runway=3.00s" in dones[2]
    assert all("| audio=" in m and "| synth=" in m and "| rtf=" in m for m in dones)
    summary = next(m for m in caplog.messages if "[chat] tts turn summary" in m)
    assert "chunks=3 | aggressive: 1 cut, 2 no safe cut" in summary
    assert "gaps=1 (>=0.40s total, longest >=0.40s)" in summary


def _finish_synthesis(session: ResponseSession, chunk: _TtsChunk, buffer_duration: float) -> None:
    """Stand in for the worker queuing a chunk's audio."""
    with session.state_lock:
        session.pending_sentences.remove(chunk.text)
        session.spoken_segments.append((chunk.text, 0, 1))
    session.sound_stream.buffer_duration = buffer_duration


def test_non_streaming_chunks_are_chosen_when_synthesis_starts() -> None:
    # The LLM outpaces TTS: the rest of the reply arrives while the first chunk
    # synthesizes. Each later chunk's policy uses the buffer reading at its own
    # synthesis start, not the state when its text arrived.
    session = make_session()
    first_delta = "Well, that is a really interesting question, and"
    rest = (
        " I think, in this case, the answer depends on a few things."
        " First of all, the weather in the mountains changes quickly."
        " Second, bring a map."
    )
    session.on_chunk(first_delta)
    chunks = session._iter_tts_chunks()

    first = next(chunks)
    assert first == _TtsChunk(
        "Well, that is a really interesting question, ", Reason.PHRASE,
        trigger="first generation", cut=True,
    )
    assert session.snapshot().pending_sentences == (first.text,)
    session.on_chunk(rest)
    _finish_synthesis(session, first, buffer_duration=1.2)

    # Low buffer: the confirmed sentence is cut at its first safe phrase prefix
    second = next(chunks)
    assert second.text == "and I think, in this case, "
    assert (second.trigger, second.cut) == ("low buffer", True)
    _finish_synthesis(session, second, buffer_duration=5.0)

    # Enough buffer: a normal chunk of confirmed sentences
    third = next(chunks)
    assert third.trigger is None and third.source == "llm stream"
    assert third.text.startswith("the answer depends on a few things. ")
    _finish_synthesis(session, third, buffer_duration=5.0)

    session._finish_llm_text(0.0)
    tail = list(chunks)
    assert tail and all(chunk.source == "final flush" for chunk in tail)
    spoken = [first, second, third, *tail]
    assert "".join(chunk.text for chunk in spoken) == first_delta + rest
    assert session.tts_buffer == ""


def test_non_streaming_final_flush_checks_runway_before_each_chunk() -> None:
    # Once the reply is complete, each chunk is still shortened only while the buffer is low.
    session = make_session()
    session.spoken_segments.append(("Earlier.", 0, 1))
    first = "Before we go any further, here is what I found. "
    # Too long to be grouped with either neighbor
    tail = "Then, after reading all of the many documents that you sent me last week, I checked them carefully."
    session.on_chunk(first + tail)
    session.sound_stream.buffer_duration = 1.66
    session._finish_llm_text(0.0)
    assert session.snapshot().render_buffer == first + tail
    chunks = session._iter_tts_chunks()

    prefix = next(chunks)
    assert (prefix.text, prefix.source) == ("Before we go any further, ", "final flush")
    assert (prefix.trigger, prefix.cut) == ("low buffer", True)
    assert session.snapshot().render_buffer == "here is what I found. " + tail
    _finish_synthesis(session, prefix, buffer_duration=6.8)

    normal = next(chunks)
    assert (normal.text, normal.trigger) == ("here is what I found. ", None)


def test_non_streaming_interrupt_preserves_buffered_text() -> None:
    # An interrupt stops chunk selection but keeps the unspoken text in the response.
    session = make_session()
    reply = "Before we go any further, here is what I found. Then we wait."
    session.on_chunk(reply)
    session._finish_llm_text(0.0)
    chunks = session._iter_tts_chunks()
    first = next(chunks)

    session.request_interrupt()

    assert list(chunks) == []
    assert session.snapshot().text == reply
    assert session.snapshot().pending_sentences == (first.text,)


def test_non_streaming_worker_rechecks_held_text_as_the_buffer_drains(monkeypatch) -> None:
    # With no new LLM text, held text is reconsidered once the buffer may have run low.
    session = make_session()
    session.spoken_segments.append(("Earlier.", 0, 1))
    monkeypatch.setattr(
        type(session.sound_stream), "buffer_duration",
        PropertyMock(side_effect=[2.0, 1.0]), raising=False,
    )
    session.on_chunk("Before we go any further, here is")
    chunks = session._iter_tts_chunks()

    started = time.monotonic()
    chunk = next(chunks)

    assert time.monotonic() - started >= 0.04  # waited ~0.05s after holding at 2.0s
    assert chunk.text == "Before we go any further, "
    assert (chunk.trigger, chunk.cut) == ("low buffer", True)


@pytest.mark.parametrize("failure", ["llm", "base_exception", "startup", "save"])
def test_terminal_reset_is_engine_owned_on_failures(monkeypatch, failure) -> None:
    session = make_session()
    reset = MagicMock(return_value="")
    monkeypatch.setattr(ModelWorker, "reset_chat_session_blocking", reset)

    def fail(*_args, **_kwargs):
        if failure == "base_exception":
            raise KeyboardInterrupt()
        raise RuntimeError("test failure")

    monkeypatch.setattr(session.llm, "send", lambda *_args, **_kwargs: None)
    if failure in ("llm", "base_exception"):
        monkeypatch.setattr(session.llm, "send", fail)
    elif failure == "startup":
        monkeypatch.setattr("threading.Thread.start", fail)
    else:
        monkeypatch.setattr(session, "save_chat_output_if_needed", fail)

    if failure == "llm":
        session.run("Hello")  # ordinary LLM errors are reported, not raised
    else:
        expected = KeyboardInterrupt if failure == "base_exception" else RuntimeError
        with pytest.raises(expected):
            session.run("Hello")

    assert reset.call_count == 2
    assert session.snapshot().playback_done
    assert session.worker is None or not session.worker.is_alive()


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("mode", ["interrupt", "interrupt_exception", "recovery"])
def test_tts_reset_ordering(monkeypatch, mode, streaming) -> None:
    session = make_session(streaming_tts=streaming)
    operations = []

    def reset(**_kwargs):
        operations.append("reset")
        return ""

    def send(*_args, on_chunk, **_kwargs):
        on_chunk("This is the first sentence here. This is the second sentence here.")

    def synthesize(*_args, **_kwargs):
        operations.append("synthesize")
        if mode.startswith("interrupt"):
            session.request_interrupt()
            if mode == "interrupt_exception":
                raise RuntimeError("interrupted")
            return (None, None, "interrupted") if streaming else (None, "interrupted")
        if streaming:
            return None, None, "recoverable failure"
        raise RuntimeError("recoverable failure")

    monkeypatch.setattr(ModelWorker, "reset_chat_session_blocking", reset)
    monkeypatch.setattr(ModelWorker, "synthesize_chat_blocking", synthesize)
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.conversation_internals."
        "ConversationStreamingTts.generate_to_sound_stream",
        synthesize,
    )
    monkeypatch.setattr(session.llm, "send", send)
    session.run("Hello")

    if mode == "recovery":
        assert operations == ["reset", "synthesize", "reset", "synthesize", "reset", "reset"]
    else:
        assert operations == ["reset", "synthesize", "reset"]
    assert session.worker is not None and not session.worker.is_alive()


def test_settle_waits_for_worker_before_clearing_playback() -> None:
    session = make_session()
    worker = MagicMock()
    session.worker = worker
    order = []
    worker.join.side_effect = lambda: order.append("joined")
    session.sound_stream.clear_buffer.side_effect = lambda: order.append("cleared")

    session._settle_interrupted_turn()

    worker.join.assert_called_once_with()
    assert order == ["joined", "cleared"]


def test_make_display_text_normalizes_line_endings() -> None:
    assert ResponseSession.make_display_text("a\r\nb\rc") == "a\nb\nc"
    assert ResponseSession.make_display_text("a\nb") == "a\nb"


def test_extract_complete_chunks_single_sentence_emits_nothing() -> None:
    chunks, remainder = ResponseSession.extract_complete_chunks(
        "Hi there.", ChunkingConfig(language_code="en")
    )

    assert chunks == []
    assert remainder == "Hi there."


def test_extract_complete_chunks_splits_off_complete_sentences() -> None:
    chunks, remainder = ResponseSession.extract_complete_chunks(
        "Hello there my good friend. How are you doing today?",
        ChunkingConfig(language_code="en"),
    )

    assert len(chunks) == 1
    assert chunks[0].text.strip() == "Hello there my good friend."
    assert chunks[0].reason is Reason.SENTENCE
    assert remainder == "How are you doing today?"


def test_make_stable_chunk_preview_empty_for_single_chunk() -> None:
    assert (
        ResponseSession.make_stable_chunk_preview(
            "One short group of words.", ChunkingConfig(language_code="en")
        )
        == ""
    )


def test_make_stable_chunk_preview_returns_first_chunk_for_long_text() -> None:
    text = " ".join(f"word{i}" for i in range(80)) + "."
    config = ChunkingConfig(language_code="en")

    preview = ResponseSession.make_stable_chunk_preview(text, config)

    assert 0 < len(preview) < len(text)


def select(text: str, buffer_duration: float | None, final: bool = False, streaming: bool = False):
    return ResponseSession.select_buffered_chunk(
        text, ChunkingConfig(language_code="en", streaming_tts=streaming),
        final=final, buffer_duration=buffer_duration,
    )


@pytest.mark.parametrize("final", [False, True], ids=["llm-stream", "final-flush"])
def test_streaming_select_ignores_low_buffer(final) -> None:
    # Streaming TTS starts audio about as soon for a long chunk as a short one,
    # so a low buffer never shortens the confirmed sentence.
    sentence = "Before we go any further, here is what I found. "
    chunk, rest = select(sentence + "Then we", 0.0, final, streaming=True)

    assert chunk is not None and chunk.trigger is None
    assert chunk.text == (sentence + "Then we" if final else sentence)
    assert rest == ("" if final else "Then we")


def test_streaming_select_cuts_first_generation() -> None:
    # The first chunk still takes the aggressive policy, so TTS can start
    # before the LLM confirms the first sentence.
    chunk, rest = select("Hi there, how are you, doing today?", None, streaming=True)

    assert chunk == _TtsChunk(
        "Hi there, how are you, ", Reason.PHRASE, trigger="first generation", cut=True
    )
    assert rest == "doing today?"


def test_streaming_hold_waits_for_text_without_recheck(caplog) -> None:
    # With no low-buffer policy, only new text can change the choice, so a
    # hold schedules no recheck, even with the buffer below the threshold.
    session = make_session(streaming_tts=True)
    session.spoken_segments.append(("Earlier.", 0, 1))
    session.sound_stream.buffer_duration = 0.5
    session.on_chunk("Before we go any further,")

    with caplog.at_level("INFO"):
        assert session._take_buffered_chunk() == (None, None)

    hold = next(m for m in caplog.messages if "[chat] tts hold" in m)
    assert "waiting for a sentence end | policy=normal | buffer=0.50s" in hold
    assert "recheck" not in hold


def test_select_first_generation_cuts_at_phrase_boundary() -> None:
    chunk, rest = select("Hi there, how are you, doing today?", None)

    assert chunk == _TtsChunk(
        "Hi there, how are you, ", Reason.PHRASE, trigger="first generation", cut=True
    )
    assert rest == "doing today?"


@pytest.mark.parametrize(
    ("buffer_duration", "expected"),
    [
        pytest.param(None, "first generation", id="first-generation"),
        pytest.param(0.0, "low buffer", id="drained"),
        pytest.param(1.999, "low buffer", id="below-threshold"),
        pytest.param(2.0, None, id="at-threshold"),
    ],
)
@pytest.mark.parametrize("final", [False, True], ids=["llm-stream", "final-flush"])
def test_select_shortens_confirmed_sentence_only_when_buffer_is_low(
    buffer_duration, expected, final
) -> None:
    # A confirmed sentence is cut at a phrase boundary below the threshold,
    # and sent whole otherwise, both mid-stream and once the reply is complete.
    sentence = "Before we go any further, here is what I found. "
    chunk, rest = select(sentence + "Then we", buffer_duration, final)

    assert chunk is not None
    assert chunk.trigger == expected
    assert chunk.source == ("final flush" if final else "llm stream")
    if expected is None:
        # Mid-stream, the unconfirmed "Then we" can't join the sentence's group
        assert chunk.text == (sentence + "Then we" if final else sentence)
    else:
        assert (chunk.text, chunk.reason) == ("Before we go any further, ", Reason.PHRASE)
        assert chunk.cut
        assert rest == "here is what I found. Then we"


def test_select_marks_normal_chunk_sent_without_a_safe_cut() -> None:
    # Aggressive policy, but the sentence has no phrase boundary: the normal
    # chunk goes out, labelled so the log shows the policy failed to cut.
    chunk, rest = select("Here are three long sentences for you. The", 1.0)

    assert chunk == _TtsChunk("Here are three long sentences for you. ", Reason.SENTENCE,
                              trigger="low buffer", cut=False)
    assert rest == "The"


def test_held_text_is_logged_once_per_idle_period(caplog) -> None:
    # Each new delta re-runs the selection; the log keeps one line per reason.
    session = make_session()
    session.spoken_segments.append(("Earlier.", 0, 1))
    session.sound_stream.buffer_duration = 5.0
    session.on_chunk("Before we go")
    with caplog.at_level("INFO"):
        session._take_buffered_chunk()
        session.on_chunk(" any further,")
        session._take_buffered_chunk()
        session.sound_stream.buffer_duration = 1.0
        session._take_buffered_chunk()

    holds = [m for m in caplog.messages if "[chat] tts hold" in m]
    assert len(holds) == 2
    assert "waiting for a sentence end | policy=normal | buffer=5.00s | buffered=3 words | recheck in 3.05s" in holds[0]
    assert "waiting for a sentence end or a safe cut | policy=aggressive (low buffer) | buffer=1.00s" in holds[1]


@pytest.mark.parametrize("buffer_duration", [None, 1.0, 5.0], ids=["first", "low", "high"])
def test_select_holds_unconfirmed_text_without_a_safe_cut(buffer_duration) -> None:
    # The last phrase may still be growing, so it is never taken mid-stream.
    assert select("Before we go any further,", buffer_duration) == (None, "Before we go any further,")


def test_select_first_generation_needs_five_confirmed_words() -> None:
    # "Sure." is confirmed but too short to be the first chunk; at EOF it is spoken.
    assert select("Sure. Let", None) == (None, "Sure. Let")
    chunk, rest = select("Sure.", None, final=True)
    assert chunk is not None and (chunk.text, chunk.source) == ("Sure.", "final flush")
    assert rest == ""


@pytest.mark.parametrize(
    ("streamed_to", "expected"),
    [
        # The 22-word phrase is still growing: its word-count slices would move
        pytest.param("a voice like", None, id="long-phrase-growing"),
        # Once the comma confirms the phrase, its first slice is a valid cut
        pytest.param("mine, because I", "Sure. The first thing I would say is that long sentences are actually ",
                     id="long-phrase-complete"),
    ],
)
def test_select_never_cuts_inside_the_growing_last_phrase(streamed_to, expected) -> None:
    # Phrases over the word limit are sliced by word count. Slice boundaries of
    # the unconfirmed last phrase depend on how much of it has arrived, so
    # they are not cut points until the phrase ends.
    reply = ("Sure. The first thing I would say is that long sentences are actually"
             " a bit of a workout for a voice like mine, because I have to keep going.")
    text = reply[: reply.index(streamed_to) + len(streamed_to)]

    chunk, rest = select(text, None)

    if expected is None:
        assert (chunk, rest) == (None, text)
    else:
        assert chunk is not None and (chunk.text, chunk.reason) == (expected, Reason.WORD)
        assert rest == text[len(expected):]


@pytest.mark.parametrize("prefix_words", [20, 21])
def test_select_aggressive_prefix_respects_word_limit(prefix_words: int) -> None:
    # Neither phrase alone qualifies: the first is too short, and adding the
    # second only works when the combined prefix fits the limit.
    prefix = "To start with, " + " ".join(["word"] * (prefix_words - 3)) + ", "
    tail = "here comes the rest"
    chunk, rest = select(prefix + tail, None)

    if prefix_words == 20:
        assert chunk is not None and (chunk.text, chunk.reason) == (prefix, Reason.PHRASE)
        assert rest == tail
    else:
        assert (chunk, rest) == (None, prefix + tail)


def test_timed_phrases_map_to_sample_ranges_and_pin_last_segment_to_stream_end() -> (
    None
):
    dummy = object()
    timed = [
        TimedPhrase(text="A", time_start=0.0, time_end=0.05),
        TimedPhrase(text="B", time_start=0.05, time_end=0.1),
    ]

    segments = ResponseSession.timed_phrases_to_spoken_segments(
        dummy, timed, sample_rate=16000, stream_start=100, stream_end=1000
    )

    assert segments == [("A", 100, 900), ("B", 900, 1000)]


def test_timed_phrases_clamp_out_of_range_and_skip_degenerate_spans() -> None:
    dummy = object()
    timed = [
        TimedPhrase(text="A", time_start=0.0, time_end=2.0),  # ends beyond stream_end
        TimedPhrase(text="  ", time_start=0.0, time_end=0.05),  # blank: skipped
        TimedPhrase(text="C", time_start=0.0, time_end=0.0),  # zero length: skipped
    ]

    segments = ResponseSession.timed_phrases_to_spoken_segments(
        dummy, timed, sample_rate=16000, stream_start=0, stream_end=100
    )

    assert segments == [("A", 0, 100)]


def test_timed_phrases_empty_input() -> None:
    dummy = object()
    assert (
        ResponseSession.timed_phrases_to_spoken_segments(dummy, [], 16000, 0, 100) == []
    )


def test_make_spoken_segments_first_chunk_is_single_span_even_with_phrase_stt() -> None:
    session = object.__new__(ResponseSession)
    session.phrase_stt_enabled = True

    segments = session.make_spoken_segments(
        "text", None, 0, 100, is_first_tts_chunk=True
    )

    assert segments == [("text", 0, 100)]


def test_make_spoken_segments_falls_back_to_single_span_when_phrase_stt_disabled() -> (
    None
):
    session = object.__new__(ResponseSession)
    session.phrase_stt_enabled = False

    segments = session.make_spoken_segments(
        "text", None, 0, 100, is_first_tts_chunk=False
    )

    assert segments == [("text", 0, 100)]


def test_make_spoken_segments_uses_phrase_segments_when_available() -> None:
    session = object.__new__(ResponseSession)
    session.phrase_stt_enabled = True
    session.make_phrase_spoken_segments = lambda text, sound, start, end: [
        ("A.", start, start + 50)
    ]

    segments = session.make_spoken_segments(
        "A.", None, 0, 100, is_first_tts_chunk=False
    )

    assert segments == [("A.", 0, 50)]


def test_make_spoken_segments_falls_back_when_phrase_segments_empty() -> None:
    session = object.__new__(ResponseSession)
    session.phrase_stt_enabled = True
    session.make_phrase_spoken_segments = lambda text, sound, start, end: []

    segments = session.make_spoken_segments(
        "text", None, 0, 100, is_first_tts_chunk=False
    )

    assert segments == [("text", 0, 100)]


@pytest.mark.parametrize("streaming", [False, True])
def test_on_chunk_buffers_text_and_signals_worker_once(streaming) -> None:
    # Text waits in the buffer for the worker to chunk; a burst of deltas
    # leaves a single wake-up signal, and confirmed text is displayed.
    session = make_session(streaming_tts=streaming)

    session.on_chunk("Hello there my good friend. ")
    session.on_chunk("Hi again, how")

    assert session.tts_q.get_nowait() == "text"
    assert session.tts_q.empty()
    assert session.tts_buffer == "Hello there my good friend. Hi again, how"
    assert session.snapshot().pending_sentences == ()
    assert session.snapshot().render_buffer == "Hello there my good friend. "
    assert session.llm_content_received is True


def test_on_chunk_is_noop_when_interrupt_requested(monkeypatch) -> None:
    monkeypatch.setattr(Tts, "get_info", lambda project: SimpleNamespace(can_stream=False))
    session = make_session()
    session.interrupt_requested.set()

    session.on_chunk("Hello there my good friend. Hi again.")

    assert session.tts_q.empty()
    assert session.llm_content_received is False


@pytest.mark.parametrize("synthesis_raises", [False, True])
def test_interrupted_active_tts_sentence_remains_in_response_snapshot(
    monkeypatch, synthesis_raises: bool
) -> None:
    monkeypatch.setattr(Tts, "get_info", lambda project: SimpleNamespace(can_stream=False))
    monkeypatch.setattr(
        ModelWorker,
        "reset_chat_session_blocking",
        lambda **_kwargs: "",
    )
    session = make_session()
    text = "This sentence was visible while its audio was being generated."
    queue_reply(session, text)

    def interrupt_during_synthesis(*_args, **_kwargs):
        session.interrupt_requested.set()
        if synthesis_raises:
            raise RuntimeError("cancelled synthesis")
        return None, ""

    monkeypatch.setattr(
        ModelWorker,
        "synthesize_chat_blocking",
        interrupt_during_synthesis,
    )

    session.tts_worker()

    assert session.pending_sentences == [text]
    assert session.snapshot().text == text


def test_interrupt_signal_keeps_buffer_settle_clears_it() -> None:
    # The signal alone must not cut playback: a turn with TTS inference in
    # flight cannot converge until that inference finishes, so the session
    # would wait in silence. Queued audio keeps playing until the engine
    # settles the turn, and the clear happens then.
    session = make_session()

    session.request_interrupt()

    assert session.interrupt_requested.is_set()
    session.sound_stream.clear_buffer.assert_not_called()

    session._settle_interrupted_turn()
    assert session.sound_stream.clear_buffer.call_count == 1

    # Both phases are idempotent.
    session.request_interrupt()
    session._settle_interrupted_turn()
    assert session.sound_stream.clear_buffer.call_count == 2


def test_interrupt_state_exists_before_run() -> None:
    # The per-turn interrupt state is created at construction, so an
    # interrupt requested before run() persists into the turn: the event is
    # set and the poison pill is queued for the not-yet-started worker. The
    # engine's run() must not discard that queue.
    session = make_session()

    session.request_interrupt()

    assert session.interrupt_requested.is_set()
    assert session.tts_q.get_nowait() is None


def test_save_chat_output_skipped_when_disabled(tmp_path, monkeypatch) -> None:
    import tts_audiobook_tool.conversation.conversation_internals as internals

    session = make_session(project_payload={"dir_path": str(tmp_path)})
    session.saved_turn_sounds = [Sound(np.zeros(10, dtype=np.float32), 16000)]
    saved: list[tuple] = []
    monkeypatch.setattr(
        internals.SoundFileUtil,
        "save_flac",
        lambda sound, path: saved.append((sound, path)) or "",
    )

    # chat_save disabled (project dir and sounds present): nothing is written.
    session.save_chat_output_if_needed()

    assert saved == []
    assert not (tmp_path / internals.PROJECT_CHAT_OUTPUT_SUBDIR).exists()


def test_save_chat_output_saves_concatenated_sounds(tmp_path, monkeypatch) -> None:
    import tts_audiobook_tool.conversation.conversation_internals as internals

    session = make_session(project_payload={"dir_path": str(tmp_path)})
    session.prefs.chat_save = True
    session.saved_turn_sounds = [
        Sound(np.zeros(10, dtype=np.float32), 16000),
        Sound(np.zeros(20, dtype=np.float32), 16000),
    ]
    saved: list[tuple] = []

    def fake_save_flac(sound, path):
        saved.append((sound, path))
        return ""

    monkeypatch.setattr(internals.SoundFileUtil, "save_flac", fake_save_flac)
    monkeypatch.setattr(Tts, "get_info", lambda project: SimpleNamespace(file_tag="testmodel"))
    # Chat tags via the generation dispatcher for voice slot 0
    monkeypatch.setattr(
        Tts,
        "get_voice_tag_for_selection_index",
        lambda project, index: f"voice{index + 1}",
    )

    session.save_chat_output_if_needed()

    assert len(saved) == 1
    sound, path = saved[0]
    assert sound.data.size == 30  # both turn sounds concatenated
    assert path.endswith(".flac")
    assert "[chat]" in path
    assert "[testmodel]" in path
    assert "[voice1]" in path


@pytest.mark.parametrize(
    ("room_reverb", "room_reverb_stereo", "channels"),
    [
        ("off", "mono", 1),
        ("off", "all_w100", 2),
        ("medium_drr21", "mono", 1),
        ("medium_drr21", "all_w100", 2),
        ("medium_drr21", "all_w100", 1),  # Actual mono fallback overrides the stereo request.
    ],
)
def test_non_streaming_tts_applies_room_reverb(
    monkeypatch, room_reverb: str, room_reverb_stereo: str, channels: int
) -> None:
    from tts_audiobook_tool.constants import APP_SAMPLE_RATE

    monkeypatch.setattr(Tts, "get_info", lambda project: SimpleNamespace(can_stream=False))
    # Voice chat uses voice 0's room reverb
    session = make_session(project_payload={
        "voice_references": [{"file_name": "voice.flac", "room_reverb": room_reverb}],
        "room_reverb_stereo": room_reverb_stereo,
    })
    session.sound_stream.sample_rate = APP_SAMPLE_RATE
    session.sound_stream.channels = channels
    added: list[np.ndarray] = []

    def add_data(data):
        added.append(np.copy(data))
        return 0, len(data)

    session.sound_stream.add_data.side_effect = add_data
    speech = (np.random.default_rng(0).standard_normal(APP_SAMPLE_RATE // 2) * 0.1).astype(np.float32)
    monkeypatch.setattr(
        ModelWorker,
        "synthesize_chat_blocking",
        lambda *_args, **_kwargs: ((Sound(speech, APP_SAMPLE_RATE),), ""),
    )
    aligned: list[Sound] = []

    def make_spoken_segments(text, sound, start, end, is_first):
        aligned.append(sound)
        return [(text, start, end)]

    monkeypatch.setattr(session, "make_spoken_segments", make_spoken_segments)
    text = "A sentence."
    queue_reply(session, text)

    session.tts_worker()

    assert len(added) == 1 and len(session.saved_turn_sounds) == 1
    played = added[0]
    np.testing.assert_array_equal(played, session.saved_turn_sounds[0].data)
    # Alignment always gets the dry mono sound, the same length as what's played
    assert aligned[0].data.ndim == 1 and len(aligned[0].data) == len(played)
    # The speech is loudness leveled (one gain toward the project's target)
    from tts_audiobook_tool.app_types import NormalizationType
    from tts_audiobook_tool.sound.loudness_leveling import LoudnessLeveling
    specs = NormalizationType.DEFAULT.value
    leveled = LoudnessLeveling.level(Sound(speech, APP_SAMPLE_RATE), specs, channels=channels).sound
    np.testing.assert_allclose(aligned[0].data[: len(speech)], leveled.data, atol=1e-6)
    assert LoudnessLeveling.measure_lufs(Sound(aligned[0].data[:len(speech)], APP_SAMPLE_RATE)) == pytest.approx(
        LoudnessLeveling.target_lufs(specs, channels), abs=0.1
    )
    assert np.max(np.abs(played)) <= 10 ** (LoudnessLeveling.ceiling_db_for(specs) / 20) + 1e-6
    pause = played[len(speech):]
    assert len(pause) > 0
    if room_reverb == "off":
        expected = aligned[0].data if channels == 1 else np.repeat(aligned[0].data[:, None], 2, axis=1)
        np.testing.assert_array_equal(played, expected)
        # Stereo duplication must hit the preset, not add 3 LU to the mono target.
        import pyloudnorm as pyln
        assert pyln.Meter(APP_SAMPLE_RATE).integrated_loudness(played[:len(speech)]) == pytest.approx(
            specs.i, abs=0.1
        )
    else:
        # The reverb tail decays into the (otherwise silent) pause
        assert np.any(pause != 0)
        assert played.ndim == (1 if channels == 1 else 2)
        if channels == 2:
            assert not np.allclose(pause[:, 0], pause[:, 1])
    assert session.snapshot().spoken_segments == ((text, 0, len(played)),)


def test_non_streaming_chunk_is_spoken_while_phrase_alignment_runs(monkeypatch) -> None:
    # The chunk's audio is queued before STT phrase alignment, so its text must
    # already be a spoken segment (not pending) while alignment runs; the
    # phrase segments then replace it in place, covering the same range.
    monkeypatch.setattr(Tts, "get_info", lambda project: SimpleNamespace(can_stream=False))
    session = make_session()
    session.sound_stream.sample_rate = 48000
    session.sound_stream.add_data.side_effect = lambda data: (1000, 1000 + len(data))
    monkeypatch.setattr(
        ModelWorker,
        "synthesize_chat_blocking",
        lambda *_args, **_kwargs: ((Sound(np.zeros(4800, np.float32), 48000),), ""),
    )
    session.spoken_segments = [("Earlier.", 0, 1000)]
    text = "First half, second half."
    seen_during_alignment = []

    def align(text, sound, start, end, is_first):
        seen_during_alignment.append(session.snapshot())
        mid = (start + end) // 2
        return [("First half,", start, mid), (" second half.", mid, end)]

    monkeypatch.setattr(session, "make_spoken_segments", align)
    queue_reply(session, text)

    session.tts_worker()

    during = seen_during_alignment[0]
    assert during.pending_sentences == ()
    (_, start, end) = during.spoken_segments[1]
    assert during.spoken_segments[1][0] == text
    final = session.snapshot().spoken_segments
    assert final[0] == ("Earlier.", 0, 1000)
    assert [segment[0] for segment in final[1:]] == ["First half,", " second half."]
    assert (final[1][1], final[-1][2]) == (start, end)


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("preset", ["default", "stronger"])
def test_non_streaming_chat_limits_reverb_mix_before_playback_and_save(monkeypatch, channels, preset) -> None:
    from tts_audiobook_tool.constants import APP_SAMPLE_RATE
    from tts_audiobook_tool.sound.loudness_leveling import LoudnessLeveling

    # Force high wet peaks in both speech and pause; alignment must still receive
    # dry mono audio while playback and saving share the final limited mix.
    session = make_session(project_payload={"normalization_type": preset})
    session.sound_stream.sample_rate = APP_SAMPLE_RATE
    session.sound_stream.channels = channels
    monkeypatch.setattr(Tts, "get_info", lambda project: SimpleNamespace(can_stream=False))
    speech = (np.random.default_rng(7).standard_normal(APP_SAMPLE_RATE) * 0.1).astype(np.float32)
    monkeypatch.setattr(
        ModelWorker, "synthesize_chat_blocking",
        lambda *_args, **_kwargs: ((Sound(speech, APP_SAMPLE_RATE),), ""),
    )
    wet_sounds: list[Sound] = []

    def apply_room(sound, send_end):
        assert send_end == len(speech)
        data = np.full(len(sound.data), 0.9, dtype=np.float32)
        if channels == 2:
            data = np.stack([data, data * 0.5], axis=1)
        wet = Sound(data, sound.sr)
        wet_sounds.append(wet)
        return wet

    monkeypatch.setattr(session, "get_room_reverb", lambda: SimpleNamespace(apply=apply_room))
    aligned: list[Sound] = []

    def align(text, sound, start, end, is_first):
        aligned.append(sound)
        return [(text, start, end)]

    monkeypatch.setattr(session, "make_spoken_segments", align)
    session.sound_stream.add_data.side_effect = lambda data: (0, len(data))
    text = "A sentence."
    queue_reply(session, text)
    session.tts_worker()

    session.sound_stream.add_data.assert_called_once()
    played = session.sound_stream.add_data.call_args.args[0]
    assert len(played) > len(speech)
    ceiling = 10 ** (LoudnessLeveling.ceiling_db_for(session.project.normalization_type.value) / 20)
    assert np.max(np.abs(wet_sounds[0].data)) > ceiling
    assert np.max(np.abs(played)) <= ceiling + 1e-6
    assert np.max(np.abs(played[len(speech):])) <= ceiling + 1e-6
    np.testing.assert_array_equal(session.saved_turn_sounds[0].data, played)
    assert aligned[0].data.ndim == 1
    np.testing.assert_array_equal(aligned[0].data[len(speech):], 0)
    if channels == 2:
        np.testing.assert_allclose(played[:, 1], played[:, 0] * 0.5, atol=1e-6)


@pytest.mark.parametrize("error", [None, "model exploded"])
def test_streaming_segment_is_marked_inferencing_while_it_generates(monkeypatch, error) -> None:
    # Streaming audio plays while its chunk is still generated: from its first
    # audio the chunk is a spoken segment, and the snapshot marks it as still
    # being inferenced until generation returns, whatever the outcome.
    session = make_session(streaming_tts=True)
    session.sound_stream.sample_rate = 24000
    during = []

    def fake_generate(*, on_segment_range, on_before_audio, **_kwargs):
        during.append(session.snapshot())
        on_before_audio()
        on_segment_range(0, 100)
        during.append(session.snapshot())
        on_segment_range(0, 150)
        return (None, None, error) if error else ((0, 150), None, None)

    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.conversation_internals."
        "ConversationStreamingTts.generate_to_sound_stream",
        fake_generate,
    )
    monkeypatch.setattr(ModelWorker, "reset_chat_session_blocking", lambda **_kwargs: "")
    text = "A sentence."
    queue_reply(session, text)

    session.tts_worker()

    before_audio, after_audio = during
    assert before_audio.pending_sentences == (text,)
    assert before_audio.inferencing_segment is None
    assert after_audio.pending_sentences == ()
    assert after_audio.spoken_segments == ((text, 0, 100),)
    assert after_audio.inferencing_segment == 0
    final = session.snapshot()
    assert final.inferencing_segment is None
    assert final.spoken_segments == ((text, 0, 150),)


def test_streaming_gaps_are_logged_within_and_between_chunks(caplog) -> None:
    # Streamed audio is queued piece by piece, so playback can run dry inside
    # a chunk too. The turn's first piece has nothing before it; after that,
    # every piece queued after playback had gone silent counts as a gap.
    from tts_audiobook_tool.conversation.chat_tts_log import ChatTtsLog

    log = ChatTtsLog()

    def chunk(readings: list[tuple[float, float]]) -> None:
        log.chunk_start(text="x", source="llm stream", trigger=None, cut=False, wake="text", buffer=0.0)
        for runway, silence in readings:
            log.streamed_audio(runway=runway, silence=silence)
        log.audio_queued(1.0)
        log.chunk_done()

    with caplog.at_level("INFO"):
        chunk([(0.0, 9.0), (0.0, 0.25), (0.5, 0.0)])  # starved once mid-chunk
        chunk([(2.0, 0.0), (0.0, 0.0)])  # buffer empty but still playing: no gap
        chunk([(0.0, 0.1), (0.0, 0.2)])  # dry before the chunk and within it
        log.summary(interrupted=False)

    dones = [m for m in caplog.messages if " done |" in m]
    assert "| gap>=0.25s" in dones[0]
    assert "| runway=2.00s" in dones[1] and "gap" not in dones[1]
    assert "| gap>=0.30s" in dones[2]
    summary = next(m for m in caplog.messages if "turn summary" in m)
    assert "gaps=3 (>=0.55s total, longest >=0.25s)" in summary
