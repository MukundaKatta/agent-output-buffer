"""Tests for agent_output_buffer."""

from __future__ import annotations

import pytest

from agent_output_buffer import AgentOutputBuffer, BufferState

# ---------------------------------------------------------------------------
# BufferState constants
# ---------------------------------------------------------------------------


def test_state_idle_value():
    assert BufferState.IDLE == "idle"


def test_state_streaming_value():
    assert BufferState.STREAMING == "streaming"


def test_state_done_value():
    assert BufferState.DONE == "done"


# ---------------------------------------------------------------------------
# Initial state
# ---------------------------------------------------------------------------


def test_initial_state_idle():
    buf = AgentOutputBuffer()
    assert buf.state == BufferState.IDLE


def test_initial_is_idle():
    assert AgentOutputBuffer().is_idle() is True


def test_initial_is_empty():
    assert AgentOutputBuffer().is_empty() is True


def test_initial_chunk_count():
    assert AgentOutputBuffer().chunk_count() == 0


def test_initial_char_count():
    assert AgentOutputBuffer().char_count() == 0


def test_initial_result_none():
    assert AgentOutputBuffer().result is None


# ---------------------------------------------------------------------------
# push
# ---------------------------------------------------------------------------


def test_push_returns_self():
    buf = AgentOutputBuffer()
    assert buf.push("x") is buf


def test_push_changes_state_to_streaming():
    buf = AgentOutputBuffer()
    buf.push("hello")
    assert buf.state == BufferState.STREAMING
    assert buf.is_streaming() is True


def test_push_increments_chunk_count():
    buf = AgentOutputBuffer()
    buf.push("a")
    buf.push("b")
    assert buf.chunk_count() == 2


def test_push_accumulates_chars():
    buf = AgentOutputBuffer()
    buf.push("hello ")
    buf.push("world")
    assert buf.char_count() == 11


def test_push_after_done_raises():
    buf = AgentOutputBuffer()
    buf.push("x")
    buf.flush()
    with pytest.raises(RuntimeError):
        buf.push("y")


def test_push_all():
    buf = AgentOutputBuffer()
    buf.push_all(["a", "b", "c"])
    assert buf.chunk_count() == 3


def test_push_all_returns_self():
    buf = AgentOutputBuffer()
    assert buf.push_all([]) is buf


# ---------------------------------------------------------------------------
# peek
# ---------------------------------------------------------------------------


def test_peek_empty():
    assert AgentOutputBuffer().peek() == ""


def test_peek_assembled():
    buf = AgentOutputBuffer()
    buf.push("hello ")
    buf.push("world")
    assert buf.peek() == "hello world"


def test_peek_with_join():
    buf = AgentOutputBuffer()
    buf.push_all(["a", "b", "c"])
    assert buf.peek(join=", ") == "a, b, c"


def test_peek_does_not_change_state():
    buf = AgentOutputBuffer()
    buf.push("x")
    buf.peek()
    assert buf.is_streaming() is True


def test_last_chunk_none():
    assert AgentOutputBuffer().last_chunk() is None


def test_last_chunk_value():
    buf = AgentOutputBuffer()
    buf.push("first")
    buf.push("last")
    assert buf.last_chunk() == "last"


# ---------------------------------------------------------------------------
# flush
# ---------------------------------------------------------------------------


def test_flush_returns_assembled():
    buf = AgentOutputBuffer()
    buf.push("hello ")
    buf.push("world")
    assert buf.flush() == "hello world"


def test_flush_state_done():
    buf = AgentOutputBuffer()
    buf.push("x")
    buf.flush()
    assert buf.is_done() is True
    assert buf.state == BufferState.DONE


def test_flush_result_stored():
    buf = AgentOutputBuffer()
    buf.push("hello")
    text = buf.flush()
    assert buf.result == text


def test_flush_with_join():
    buf = AgentOutputBuffer()
    buf.push_all(["a", "b", "c"])
    assert buf.flush(join="-") == "a-b-c"


def test_flush_empty_buffer():
    buf = AgentOutputBuffer()
    assert buf.flush() == ""


def test_flush_twice_raises():
    buf = AgentOutputBuffer()
    buf.push("x")
    buf.flush()
    with pytest.raises(RuntimeError):
        buf.flush()


# ---------------------------------------------------------------------------
# reset
# ---------------------------------------------------------------------------


def test_reset_returns_to_idle():
    buf = AgentOutputBuffer()
    buf.push("x")
    buf.flush()
    buf.reset()
    assert buf.is_idle() is True


def test_reset_clears_chunks():
    buf = AgentOutputBuffer()
    buf.push("x")
    buf.reset()
    assert buf.chunk_count() == 0


def test_reset_clears_result():
    buf = AgentOutputBuffer()
    buf.push("x")
    buf.flush()
    buf.reset()
    assert buf.result is None


def test_reset_allows_reuse():
    buf = AgentOutputBuffer()
    buf.push("first")
    buf.flush()
    buf.reset()
    buf.push("second")
    assert buf.flush() == "second"


def test_reset_returns_self():
    buf = AgentOutputBuffer()
    assert buf.reset() is buf


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_word_count():
    buf = AgentOutputBuffer()
    buf.push_all(["hello ", "world ", "foo"])
    assert buf.word_count() == 3


def test_word_count_empty():
    assert AgentOutputBuffer().word_count() == 0


def test_line_count():
    buf = AgentOutputBuffer()
    buf.push("line1\nline2\nline3")
    assert buf.line_count() == 3


def test_line_count_empty():
    assert AgentOutputBuffer().line_count() == 0


def test_line_count_no_newline():
    buf = AgentOutputBuffer()
    buf.push("single line")
    assert buf.line_count() == 1


# ---------------------------------------------------------------------------
# Content checks
# ---------------------------------------------------------------------------


def test_contains_true():
    buf = AgentOutputBuffer()
    buf.push("hello world")
    assert buf.contains("world") is True


def test_contains_false():
    buf = AgentOutputBuffer()
    buf.push("hello")
    assert buf.contains("xyz") is False


def test_starts_with_true():
    buf = AgentOutputBuffer()
    buf.push("Hello, world")
    assert buf.starts_with("Hello") is True


def test_starts_with_false():
    buf = AgentOutputBuffer()
    buf.push("world")
    assert buf.starts_with("Hello") is False


def test_ends_with_true():
    buf = AgentOutputBuffer()
    buf.push("hello world")
    assert buf.ends_with("world") is True


def test_ends_with_false():
    buf = AgentOutputBuffer()
    buf.push("hello")
    assert buf.ends_with("xyz") is False


# ---------------------------------------------------------------------------
# Dunder
# ---------------------------------------------------------------------------


def test_len():
    buf = AgentOutputBuffer()
    buf.push("hello")  # 5 chars
    buf.push(" world")  # 6 chars
    assert len(buf) == 11


def test_repr():
    buf = AgentOutputBuffer()
    buf.push("abc")
    r = repr(buf)
    assert "streaming" in r
    assert "chunks=1" in r


# ---------------------------------------------------------------------------
# Chaining
# ---------------------------------------------------------------------------


def test_streaming_pipeline():
    chunks = ["The", " quick", " brown", " fox"]
    buf = AgentOutputBuffer()
    for chunk in chunks:
        buf.push(chunk)
    result = buf.flush()
    assert result == "The quick brown fox"
    assert buf.word_count() == 4  # word_count works on flushed chunks too
