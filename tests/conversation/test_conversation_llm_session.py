import json
import threading
from unittest.mock import MagicMock

import pytest

from tts_audiobook_tool.conversation.llm_session import LlmSession


def make_response(json_data=None, lines=None, status_error=None) -> MagicMock:
    """A fake requests.Response for non-streaming or SSE-streaming calls."""
    response = MagicMock()
    if status_error is not None:
        response.raise_for_status.side_effect = status_error
    else:
        response.raise_for_status.return_value = None
    if lines is not None:
        response.iter_lines.return_value = iter(lines)
    else:
        response.json.return_value = json_data
    return response


def sse(*data_objects: str, done: bool = False) -> list[str]:
    lines = [f"data: {obj}" for obj in data_objects]
    if done:
        lines.append("data: [DONE]")
    return lines


def make_openai_llm(**kwargs) -> LlmSession:
    params = {
        "api_endpoint_url": "https://api.openai.com/v1/chat/completions",
        "token": "test-token",
        "model": "test-model",
    }
    params.update(kwargs)
    return LlmSession(**params)


def make_anthropic_llm(**kwargs) -> LlmSession:
    params = {
        "api_endpoint_url": "https://api.anthropic.com/v1/messages",
        "token": "test-token",
        "model": "test-model",
        "max_tokens": 100,
    }
    params.update(kwargs)
    return LlmSession(**params)


def test_detect_api_type_by_url() -> None:
    assert make_openai_llm().resolved_api_type == "openai"
    assert make_anthropic_llm().resolved_api_type == "anthropic"


def test_explicit_api_type_overrides_url_detection() -> None:
    llm = make_anthropic_llm(api_type="openai")
    assert llm.resolved_api_type == "openai"


def test_anthropic_requires_max_tokens() -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        LlmSession(
            api_endpoint_url="https://api.anthropic.com/v1/messages",
            token="t",
            model="m",
            max_tokens=None,
        )


def make_anthropic_llm_without_max_tokens(**kwargs) -> LlmSession:
    return LlmSession(api_endpoint_url="https://api.anthropic.com/v1/messages", token="t", model="m", **kwargs)


def test_anthropic_falls_back_to_default_max_tokens() -> None:
    # The app's callers configure no max_tokens; Anthropic requires one, so
    # the caller-supplied default fills in.
    llm = make_anthropic_llm_without_max_tokens(anthropic_default_max_tokens=32_000)

    payload = llm.build_anthropic_payload([{"role": "user", "content": "Hi"}])

    assert payload["max_tokens"] == 32_000


def test_anthropic_max_tokens_in_extra_params_wins_over_default() -> None:
    # A user-set max_tokens in extra params satisfies the requirement on its
    # own and overrides the default in the request.
    llm = make_anthropic_llm_without_max_tokens(
        extra_params={"max_tokens": 8_000}, anthropic_default_max_tokens=32_000)

    payload = llm.build_anthropic_payload([{"role": "user", "content": "Hi"}])

    assert payload["max_tokens"] == 8_000


def test_anthropic_max_tokens_in_extra_params_alone_is_enough() -> None:
    llm = make_anthropic_llm_without_max_tokens(extra_params={"max_tokens": 8_000})

    assert llm.build_anthropic_payload([{"role": "user", "content": "Hi"}])["max_tokens"] == 8_000


def test_anthropic_default_max_tokens_is_not_sent_to_openai() -> None:
    # OpenAI's reasoning models reject max_tokens, so the Anthropic-only
    # default must not leak into OpenAI-format requests.
    llm = make_openai_llm(anthropic_default_max_tokens=32_000)

    assert "max_tokens" not in llm.build_openai_payload([{"role": "user", "content": "Hi"}])


def test_system_prompt_is_immutable_session_configuration() -> None:
    llm = make_openai_llm(system_prompt="captured")

    assert llm.system_prompt == "captured"
    with pytest.raises(AttributeError):
        llm.system_prompt = "changed"  # type: ignore[misc]
    assert llm.build_openai_payload([])["messages"] == [
        {"role": "system", "content": "captured"}
    ]


def test_build_openai_payload_includes_system_prompt_and_params() -> None:
    llm = make_openai_llm(system_prompt="sys", temperature=0.2, max_tokens=77,
                          extra_params={"reasoning_effort": "high"})

    payload = llm.build_openai_payload([{"role": "user", "content": "Hi"}])

    assert payload == {
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Hi"},
        ],
        "temperature": 0.2,
        "reasoning_effort": "high",
        "max_tokens": 77,
    }


def test_build_openai_payload_omits_system_and_max_tokens_when_unset() -> None:
    llm = make_openai_llm()

    payload = llm.build_openai_payload([{"role": "user", "content": "Hi"}])

    assert payload["messages"] == [{"role": "user", "content": "Hi"}]
    assert "max_tokens" not in payload


def test_build_anthropic_payload_puts_system_separately_and_merges_params() -> None:
    llm = make_anthropic_llm(system_prompt="sys", temperature=0.5,
                             extra_params={"top_k": 3})

    payload = llm.build_anthropic_payload([{"role": "user", "content": "Hi"}])

    assert payload["system"] == "sys"
    assert payload["messages"] == [{"role": "user", "content": "Hi"}]
    assert payload["temperature"] == 0.5
    assert payload["max_tokens"] == 100
    assert payload["top_k"] == 3


def test_build_anthropic_payload_forces_temperature_one_for_thinking() -> None:
    llm = make_anthropic_llm(temperature=0.5,
                             extra_params={"thinking": {"type": "enabled"}})

    payload = llm.build_anthropic_payload([{"role": "user", "content": "Hi"}])

    assert payload["temperature"] == 1.0


def test_build_anthropic_payload_rejects_consecutive_roles() -> None:
    llm = make_anthropic_llm()

    with pytest.raises(ValueError, match="alternating"):
        llm.build_anthropic_payload([
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
        ])


def test_send_openai_non_stream_records_history(monkeypatch) -> None:
    llm = make_openai_llm(system_prompt="sys")
    posted: list[dict] = []

    def fake_post(url, headers=None, json=None, **kwargs):
        posted.append({"url": url, "headers": headers, "json": json})
        return make_response({"choices": [{"message": {"content": "Hello back"}}]})

    monkeypatch.setattr("tts_audiobook_tool.conversation.llm_session.requests.post", fake_post)

    reply = llm.send("Hi")

    assert reply == "Hello back"
    assert llm.history == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello back"},
    ]
    assert posted[0]["url"] == "https://api.openai.com/v1/chat/completions"
    assert posted[0]["headers"]["Authorization"] == "Bearer test-token"
    assert posted[0]["json"]["messages"][0] == {"role": "system", "content": "sys"}


def test_send_openai_streaming_streams_content_and_reasoning_chunks(monkeypatch) -> None:
    llm = make_openai_llm()
    lines = sse(
        '{"choices": [{"delta": {"reasoning_content": "hmm"}}]}',
        '{"choices": [{"delta": {"content": "Hello"}}]}',
        '{"choices": [{"delta": {"content": " world"}}]}',
        done=True,
    )
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *args, **kwargs: make_response(lines=lines),
    )

    chunks: list[str] = []
    reply = llm.send("Hi", on_chunk=chunks.append)

    assert reply == "Hello world"
    assert chunks == ["Hello", " world"]
    assert llm.history == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello world"},
    ]


def test_send_openai_streaming_reads_openrouter_reasoning_field(monkeypatch) -> None:
    # OpenRouter streams thinking as delta.reasoning rather than delta.reasoning_content
    llm = make_openai_llm(api_endpoint_url="https://openrouter.ai/api/v1/chat/completions")
    lines = sse(
        '{"choices": [{"delta": {"reasoning": "Let me "}}]}',
        '{"choices": [{"delta": {"reasoning": "think."}}]}',
        '{"choices": [{"delta": {"content": "Answer"}}]}',
        done=True,
    )
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *args, **kwargs: make_response(lines=lines),
    )

    reasoning: list[str] = []
    reply = llm.send("Hi", on_chunk=lambda _t: None, on_reasoning=reasoning.append)

    assert reply == "Answer"
    assert reasoning == ["Let me ", "think."]


def test_send_openai_error_rolls_back_user_message(monkeypatch) -> None:
    llm = make_openai_llm()
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *args, **kwargs: make_response(status_error=RuntimeError("HTTP 500")),
    )

    with pytest.raises(RuntimeError):
        llm.send("Hi")

    assert llm.history == []


def test_send_interrupt_before_any_content_rolls_back_user_message(monkeypatch) -> None:
    llm = make_openai_llm()
    lines = sse('{"choices": [{"delta": {"reasoning_content": "hmm"}}]}', done=True)
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *args, **kwargs: make_response(lines=lines),
    )
    interrupt = threading.Event()
    interrupt.set()

    reply = llm.send("Hi", on_chunk=lambda _chunk: None, interrupt_event=interrupt)

    assert reply == ""
    assert llm.history == []


def test_send_interrupt_after_content_returns_partial_reply(monkeypatch) -> None:
    llm = make_openai_llm()
    lines = sse(
        '{"choices": [{"delta": {"content": "Hel"}}]}',
        '{"choices": [{"delta": {"content": "lo world"}}]}',
        done=True,
    )
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *args, **kwargs: make_response(lines=lines),
    )
    interrupt = threading.Event()

    def on_chunk(chunk: str) -> None:
        interrupt.set()  # interrupt after the first chunk

    reply = llm.send("Hi", on_chunk=on_chunk, interrupt_event=interrupt)

    assert reply == "Hel"
    assert llm.history == [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hel"},
    ]


def test_send_openai_streaming_empty_reply_rolls_back_user_message(
    monkeypatch,
) -> None:
    llm = make_openai_llm()
    # Reasoning-only stream: no content deltas, no interrupt.
    lines = sse('{"choices": [{"delta": {"reasoning_content": "hmm"}}]}', done=True)
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *args, **kwargs: make_response(lines=lines),
    )

    reply = llm.send("Hi", on_chunk=lambda _chunk: None)

    assert reply == ""
    # No empty assistant message may be appended: it would be rejected by
    # the Anthropic API on the next request.
    assert llm.history == []


def test_send_anthropic_thinking_only_reply_rolls_back_user_message(
    monkeypatch,
) -> None:
    llm = make_anthropic_llm()
    # Non-streaming response whose content blocks carry no text at all.
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *args, **kwargs: make_response(
            {"content": [{"type": "thinking", "thinking": "let me think"}]}
        ),
    )

    reply = llm.send("Hi")

    assert reply == ""
    assert llm.history == []


def test_send_anthropic_non_stream_extracts_text_blocks(monkeypatch) -> None:
    llm = make_anthropic_llm()
    content = [
        {"type": "thinking", "thinking": "let me think"},
        {"type": "text", "text": "Hi "},
        {"type": "text", "text": "there"},
    ]
    posted: list[dict] = []

    def fake_post(url, headers=None, json=None, **kwargs):
        posted.append({"headers": headers, "json": json})
        return make_response({"content": content})

    monkeypatch.setattr("tts_audiobook_tool.conversation.llm_session.requests.post", fake_post)

    reply = llm.send("Hi")

    assert reply == "Hi there"
    assert posted[0]["headers"]["x-api-key"] == "test-token"
    assert posted[0]["headers"]["anthropic-version"] == "2023-06-01"


def test_send_anthropic_streaming_collects_text_deltas(monkeypatch) -> None:
    llm = make_anthropic_llm()
    lines = [
        "data: " + '{"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hm"}}',
        "data: " + '{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hello"}}',
        "data: " + '{"type": "content_block_delta", "delta": {"type": "text_delta", "text": " world"}}',
    ]
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *args, **kwargs: make_response(lines=lines),
    )

    chunks: list[str] = []
    reply = llm.send("Hi", on_chunk=chunks.append)

    assert reply == "Hello world"
    assert chunks == ["Hello", " world"]


def test_extract_anthropic_text_skips_non_text_blocks() -> None:
    llm = make_anthropic_llm()

    text = llm.extract_anthropic_text([
        {"type": "thinking", "thinking": "nope"},
        {"type": "text", "text": "a"},
        {"type": "tool_use", "id": "x"},
        {"type": "text", "text": "b"},
    ])

    assert text == "ab"


def test_clear_empties_history() -> None:
    llm = make_openai_llm()
    llm.history = [{"role": "user", "content": "x"}]

    llm.clear()

    assert llm.history == []


def test_cancel_active_request_closes_blocked_stream_and_rolls_back_empty_turn(
    monkeypatch,
) -> None:
    llm = make_openai_llm()
    response = make_response()
    iterating = threading.Event()
    released = threading.Event()

    def blocked_lines(*args, **kwargs):
        iterating.set()
        assert released.wait(timeout=2.0)
        raise OSError("stream closed")
        yield  # pragma: no cover

    response.iter_lines.side_effect = blocked_lines
    response.close.side_effect = released.set
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *args, **kwargs: response,
    )
    replies: list[str] = []
    thread = threading.Thread(
        target=lambda: replies.append(llm.send("Hi", on_chunk=lambda _: None))
    )
    thread.start()
    assert iterating.wait(timeout=1.0)

    llm.cancel_active_request()
    thread.join(timeout=2.0)

    assert not thread.is_alive()
    assert replies == [""]
    assert llm.history == []
    assert response.close.call_count >= 1

def test_send_openai_streaming_ignores_empty_choices_usage_chunk(
    monkeypatch,
) -> None:
    llm = make_openai_llm()
    lines = sse(
        '{"choices": [{"delta": {"content": "Hi"}}]}',
        '{"choices": [], "usage": {"total_tokens": 42}}',
    )
    chunks: list[str] = []
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: make_response(lines=lines),
    )

    reply = llm.send("hello", on_chunk=chunks.append)

    assert reply == "Hi"
    assert chunks == ["Hi"]
    assert llm.history[-1] == {"role": "assistant", "content": "Hi"}


def test_send_openai_streaming_ignores_error_and_unparseable_lines(
    monkeypatch,
) -> None:
    llm = make_openai_llm()
    lines = [
        "data: {not json at all",
        'data: {"error": {"message": "transient upstream error"}}',
        'data: {"choices": [{"delta": {"content": "OK"}}]}',
    ]
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: make_response(lines=lines),
    )

    reply = llm.send("hello", on_chunk=lambda _t: None)

    assert reply == "OK"
    assert llm.history[-1] == {"role": "assistant", "content": "OK"}


def test_send_openai_streaming_tolerates_missing_delta_object(
    monkeypatch,
) -> None:
    llm = make_openai_llm()
    # Some providers send a final chunk with finish_reason and no delta.
    lines = sse(
        '{"choices": [{"delta": {"content": "Hey"}}]}',
        '{"choices": [{"finish_reason": "stop"}]}',
    )
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: make_response(lines=lines),
    )

    reply = llm.send("hello", on_chunk=lambda _t: None)

    assert reply == "Hey"


def test_openai_streaming_records_an_output_limit_hit_during_reasoning(monkeypatch) -> None:
    # A reasoning model that runs out of output tokens while thinking: the
    # stream ends normally with finish_reason "length" and no answer.
    llm = make_openai_llm()
    lines = sse(
        '{"choices": [{"delta": {"reasoning_content": "Let me count..."}}]}',
        '{"choices": [{"delta": {}, "finish_reason": "length"}]}',
        done=True,
    )
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: make_response(lines=lines),
    )

    reply = llm.send("hello", on_chunk=lambda _t: None, on_reasoning=lambda _t: None)

    assert reply == ""
    assert llm.last_finish_reason == "length"
    assert llm.hit_output_limit


def test_finish_reason_is_reset_per_request(monkeypatch) -> None:
    llm = make_openai_llm()
    responses = iter([
        make_response(lines=sse('{"choices": [{"delta": {"content": "x"}, "finish_reason": "length"}]}')),
        make_response(lines=sse('{"choices": [{"delta": {"content": "y"}}]}')),
    ])
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: next(responses),
    )
    llm.send("one", on_chunk=lambda _t: None)
    assert llm.hit_output_limit
    llm.send("two", on_chunk=lambda _t: None)
    assert llm.last_finish_reason is None and not llm.hit_output_limit


def test_anthropic_streaming_records_stop_reason(monkeypatch) -> None:
    llm = make_anthropic_llm()
    lines = sse(
        '{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}}',
        '{"type": "message_delta", "delta": {"stop_reason": "max_tokens"}}',
    )
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: make_response(lines=lines),
    )

    assert llm.send("hello", on_chunk=lambda _t: None) == "Hi"
    assert llm.last_finish_reason == "max_tokens"
    assert llm.hit_output_limit


def test_non_streaming_records_finish_reason(monkeypatch) -> None:
    llm = make_openai_llm()
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: make_response(json_data={
            "choices": [{"message": {"content": "Hi"}, "finish_reason": "stop"}]}),
    )
    llm.send("hello")
    assert llm.last_finish_reason == "stop" and not llm.hit_output_limit


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("reasoning_tokens", [None, 0, 7])
def test_openai_records_provider_usage(monkeypatch, streaming, reasoning_tokens) -> None:
    # The final streaming usage event has no choices and follows finish_reason.
    llm = make_openai_llm()
    usage = {"prompt_tokens": 42, "completion_tokens": 12}
    if reasoning_tokens is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning_tokens}
    response = make_response(
        json_data={"choices": [{"message": {"content": "Hi"}}], "usage": usage},
        lines=sse(
            '{"choices": [{"delta": {"content": "Hi"}, "finish_reason": "stop"}], "usage": null}',
            json.dumps({"choices": [], "usage": usage}),
            done=True,
        ) if streaming else None,
    )
    post = MagicMock(return_value=response)
    monkeypatch.setattr("tts_audiobook_tool.conversation.llm_session.requests.post", post)

    assert llm.send("hello", on_chunk=(lambda _: None) if streaming else None) == "Hi"
    assert llm.last_input_tokens == 42
    assert llm.last_output_tokens == 12
    assert llm.last_reasoning_tokens == reasoning_tokens
    payload = post.call_args.kwargs["json"]
    if streaming:
        assert payload["stream_options"] == {"include_usage": True}
    else:
        assert "stream_options" not in payload


@pytest.mark.parametrize("options", [
    {"include_usage": False, "custom": "kept"},
    {"custom": "kept"},
    None,
])
def test_openai_stream_usage_respects_extra_params(monkeypatch, options) -> None:
    # Opt-outs and other provider options survive without mutating configuration.
    extra_params = {"stream_options": options}
    llm = make_openai_llm(extra_params=extra_params)
    post = MagicMock(return_value=make_response(lines=sse(done=True)))
    monkeypatch.setattr("tts_audiobook_tool.conversation.llm_session.requests.post", post)

    llm.send("hello", on_chunk=lambda _: None)

    expected = {"include_usage": True, **options} if isinstance(options, dict) else options
    assert post.call_args.kwargs["json"]["stream_options"] == expected
    assert extra_params == {"stream_options": options}
    assert llm.last_input_tokens is None
    assert llm.last_output_tokens is None
    assert llm.last_reasoning_tokens is None


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("reasoning_usage, expected_reasoning", [
    ({}, None),
    ({"reasoning_tokens": 0}, 0),
    ({"output_tokens_details": {"reasoning_tokens": 7}}, 7),
])
def test_anthropic_records_provider_usage(
    monkeypatch, streaming, reasoning_usage, expected_reasoning,
) -> None:
    # Anthropic streaming output counts are cumulative; do not sum snapshots.
    llm = make_anthropic_llm()
    usage = {"input_tokens": 42, "output_tokens": 12, **reasoning_usage}
    response = make_response(
        json_data={"content": [{"type": "text", "text": "Hi"}], "usage": usage},
        lines=sse(
            '{"type": "message_start", "message": {"usage": {"input_tokens": 40, "output_tokens": 1}}}',
            '{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}}',
            json.dumps({"type": "message_delta", "usage": usage}),
            '{"type": "message_delta", "usage": {"output_tokens": 12}}',
            '{"type": "message_stop"}',
        ) if streaming else None,
    )
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: response,
    )

    assert llm.send("hello", on_chunk=(lambda _: None) if streaming else None) == "Hi"
    assert llm.last_input_tokens == 42
    assert llm.last_output_tokens == 12
    assert llm.last_reasoning_tokens == expected_reasoning


@pytest.mark.parametrize("mode", ["missing", "error", "interrupted"])
def test_token_usage_resets_per_send(monkeypatch, mode) -> None:
    # Metadata from an earlier reply must not leak into a new or skipped send.
    llm = make_openai_llm()
    assert llm.last_input_tokens is None
    assert llm.last_output_tokens is None
    assert llm.last_reasoning_tokens is None
    post = MagicMock(return_value=make_response(json_data={
        "choices": [{"message": {"content": "Hi"}}],
        "usage": {"prompt_tokens": 42, "completion_tokens": 12, "completion_tokens_details": {"reasoning_tokens": 7}},
    }))
    monkeypatch.setattr("tts_audiobook_tool.conversation.llm_session.requests.post", post)
    llm.send("first")
    assert (llm.last_input_tokens, llm.last_output_tokens, llm.last_reasoning_tokens) == (42, 12, 7)
    if mode == "error":
        post.side_effect = RuntimeError("request failed")
        with pytest.raises(RuntimeError):
            llm.send("second")
    elif mode == "interrupted":
        interrupt = threading.Event()
        interrupt.set()
        assert llm.send("second", interrupt_event=interrupt) == ""
        assert post.call_count == 1
    else:
        post.return_value = make_response(json_data={"choices": [{"message": {"content": "Hi"}}]})
        llm.send("second")
    assert llm.last_input_tokens is None
    assert llm.last_output_tokens is None
    assert llm.last_reasoning_tokens is None


@pytest.mark.parametrize("usage", [
    None,
    {"total_tokens": 42},
    {"prompt_tokens": "42", "completion_tokens": "12", "completion_tokens_details": None},
    {"prompt_tokens": True, "completion_tokens": True, "completion_tokens_details": {"reasoning_tokens": -1}},
    {"prompt_tokens": -1},
    {"prompt_tokens": 1.5},
])
def test_invalid_or_missing_token_counts_remain_unknown(monkeypatch, usage) -> None:
    # Never substitute total tokens, coerce values, or estimate from text.
    llm = make_openai_llm()
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: make_response(json_data={
            "choices": [{"message": {"content": "Hi"}}], "usage": usage,
        }),
    )

    llm.send("hello")

    assert llm.last_input_tokens is None
    assert llm.last_output_tokens is None
    assert llm.last_reasoning_tokens is None


@pytest.mark.parametrize("input_key, output_key", [
    ("prompt_tokens", "completion_tokens"),
    ("input_tokens", "output_tokens"),
])
def test_input_usage_snapshots_replace_counts_and_preserve_missing_or_invalid_fields(
    input_key, output_key,
) -> None:
    # Usage snapshots are cumulative, not deltas; zero is real usage.
    llm = make_openai_llm()
    llm._record_usage({input_key: 40}, output_key, input_key)
    llm._record_usage({input_key: 42}, output_key, input_key)
    assert llm.last_input_tokens == 42
    for value in [None, True, -1, "12", 1.5]:
        llm._record_usage({input_key: value}, output_key, input_key)
        assert llm.last_input_tokens == 42
    llm._record_usage({output_key: 12}, output_key, input_key)
    assert llm.last_input_tokens == 42
    llm._record_usage({input_key: 0}, output_key, input_key)
    assert llm.last_input_tokens == 0


@pytest.mark.parametrize("streaming", [False, True])
def test_anthropic_input_usage_includes_cached_prompt_tokens(monkeypatch, streaming) -> None:
    # Cached reads/creation are separate cumulative components, not extra deltas.
    llm = make_anthropic_llm()
    usage = {"input_tokens": 2, "cache_creation_input_tokens": 10, "cache_read_input_tokens": 30}
    response = make_response(
        json_data={"content": [{"type": "text", "text": "Hi"}], "usage": usage},
        lines=sse(
            json.dumps({"type": "message_start", "message": {"usage": usage}}),
            '{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}}',
            '{"type": "message_delta", "usage": {"output_tokens": 12}}',
            '{"type": "message_delta", "usage": {"cache_read_input_tokens": 40}}',
            '{"type": "message_delta", "usage": {"cache_creation_input_tokens": true, "cache_read_input_tokens": -1}}',
        ) if streaming else None,
    )
    post = MagicMock(return_value=response)
    monkeypatch.setattr("tts_audiobook_tool.conversation.llm_session.requests.post", post)

    assert llm.send("hello", on_chunk=(lambda _: None) if streaming else None) == "Hi"
    assert llm.last_input_tokens == (52 if streaming else 42)

    # Cached components from the previous request cannot leak into a new one.
    post.return_value = make_response(json_data={
        "content": [{"type": "text", "text": "Hi"}], "usage": {"input_tokens": 3},
    })
    llm.send("again")
    assert llm.last_input_tokens == 3


def test_anthropic_input_usage_survives_partial_stream_cancellation(monkeypatch) -> None:
    # Anthropic reports input at message_start, before the final output total.
    llm = make_anthropic_llm()
    lines = sse(
        '{"type": "message_start", "message": {"usage": {"input_tokens": 42}}}',
        '{"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}}',
        '{"type": "message_delta", "usage": {"output_tokens": 12}}',
    )
    monkeypatch.setattr(
        "tts_audiobook_tool.conversation.llm_session.requests.post",
        lambda *a, **k: make_response(lines=lines),
    )

    assert llm.send("hello", on_chunk=lambda _: llm.cancel_active_request()) == "Hi"
    assert llm.last_input_tokens == 42
    assert llm.last_output_tokens is None


@pytest.mark.parametrize("api", ["openai", "anthropic"])
def test_response_acknowledged_before_reading_stream(monkeypatch, api):
    # Successful headers are observable even when no model tokens have arrived.
    llm = make_openai_llm() if api == "openai" else make_anthropic_llm()
    events = []
    response = make_response()

    def iter_lines(**_kwargs):
        assert events == ["ack"]
        events.append("body")
        return iter(())

    response.iter_lines.side_effect = iter_lines
    monkeypatch.setattr("requests.post", lambda *a, **kw: response)
    llm.send("Hi", on_chunk=lambda _: None, on_response=lambda: events.append("ack"))
    assert events == ["ack", "body"]
    response.close.assert_called_once()


@pytest.mark.parametrize("api", ["openai", "anthropic"])
def test_http_error_is_not_successful_acknowledgement(monkeypatch, api):
    # An error response must not make the UI imply that inference was accepted.
    import requests

    llm = make_openai_llm() if api == "openai" else make_anthropic_llm()
    response = make_response(status_error=requests.HTTPError("rejected"))
    monkeypatch.setattr("requests.post", lambda *a, **kw: response)
    acknowledged = []
    with pytest.raises(requests.HTTPError):
        llm.send("Hi", on_chunk=lambda _: None, on_response=lambda: acknowledged.append(True))
    assert acknowledged == []
