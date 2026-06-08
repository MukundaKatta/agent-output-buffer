"""Standard-library ``unittest`` suite for :mod:`agent_output_buffer`.

These tests have no third-party dependencies and run with::

    python3 -m unittest discover -s tests

They exercise the real ``AgentOutputBuffer`` / ``BufferState`` API,
including the input-validation hardening added in ``push`` / ``push_all``.
"""

from __future__ import annotations

import unittest

from agent_output_buffer import AgentOutputBuffer, BufferState


class BufferStateTests(unittest.TestCase):
    def test_state_constants(self):
        self.assertEqual(BufferState.IDLE, "idle")
        self.assertEqual(BufferState.STREAMING, "streaming")
        self.assertEqual(BufferState.DONE, "done")


class InitialStateTests(unittest.TestCase):
    def setUp(self):
        self.buf = AgentOutputBuffer()

    def test_starts_idle(self):
        self.assertEqual(self.buf.state, BufferState.IDLE)
        self.assertTrue(self.buf.is_idle())
        self.assertFalse(self.buf.is_streaming())
        self.assertFalse(self.buf.is_done())

    def test_starts_empty(self):
        self.assertTrue(self.buf.is_empty())
        self.assertEqual(self.buf.chunk_count(), 0)
        self.assertEqual(self.buf.char_count(), 0)
        self.assertEqual(len(self.buf), 0)

    def test_result_none(self):
        self.assertIsNone(self.buf.result)

    def test_last_chunk_none(self):
        self.assertIsNone(self.buf.last_chunk())

    def test_peek_empty_string(self):
        self.assertEqual(self.buf.peek(), "")


class PushTests(unittest.TestCase):
    def setUp(self):
        self.buf = AgentOutputBuffer()

    def test_push_returns_self(self):
        self.assertIs(self.buf.push("x"), self.buf)

    def test_push_transitions_to_streaming(self):
        self.buf.push("hello")
        self.assertEqual(self.buf.state, BufferState.STREAMING)
        self.assertTrue(self.buf.is_streaming())
        self.assertFalse(self.buf.is_empty())

    def test_push_increments_chunk_count(self):
        self.buf.push("a").push("b")
        self.assertEqual(self.buf.chunk_count(), 2)

    def test_push_accumulates_chars(self):
        self.buf.push("hello ").push("world")
        self.assertEqual(self.buf.char_count(), 11)
        self.assertEqual(len(self.buf), 11)

    def test_push_empty_string_counts_as_chunk(self):
        self.buf.push("")
        self.assertEqual(self.buf.chunk_count(), 1)
        self.assertEqual(self.buf.char_count(), 0)
        self.assertFalse(self.buf.is_empty())

    def test_push_after_done_raises_runtime_error(self):
        self.buf.push("x").flush()
        with self.assertRaises(RuntimeError):
            self.buf.push("y")

    def test_push_non_string_raises_type_error(self):
        for bad in (123, 1.5, None, ["a"], {"a": 1}, b"bytes"):
            with self.subTest(value=bad):
                with self.assertRaises(TypeError):
                    AgentOutputBuffer().push(bad)  # type: ignore[arg-type]

    def test_push_type_error_does_not_mutate_state(self):
        with self.assertRaises(TypeError):
            self.buf.push(42)  # type: ignore[arg-type]
        self.assertTrue(self.buf.is_idle())
        self.assertEqual(self.buf.chunk_count(), 0)


class PushAllTests(unittest.TestCase):
    def setUp(self):
        self.buf = AgentOutputBuffer()

    def test_push_all_from_list(self):
        self.buf.push_all(["a", "b", "c"])
        self.assertEqual(self.buf.chunk_count(), 3)

    def test_push_all_returns_self(self):
        self.assertIs(self.buf.push_all([]), self.buf)

    def test_push_all_accepts_generator(self):
        self.buf.push_all(c for c in ("x", "y"))
        self.assertEqual(self.buf.peek(), "xy")

    def test_push_all_accepts_tuple(self):
        self.buf.push_all(("1", "2"))
        self.assertEqual(self.buf.chunk_count(), 2)

    def test_push_all_rejects_bare_string(self):
        with self.assertRaises(TypeError):
            self.buf.push_all("abc")  # type: ignore[arg-type]
        # Nothing should have been pushed.
        self.assertTrue(self.buf.is_idle())
        self.assertEqual(self.buf.chunk_count(), 0)

    def test_push_all_propagates_element_type_error(self):
        with self.assertRaises(TypeError):
            self.buf.push_all(["ok", 5])  # type: ignore[list-item]


class PeekTests(unittest.TestCase):
    def setUp(self):
        self.buf = AgentOutputBuffer()
        self.buf.push_all(["a", "b", "c"])

    def test_peek_assembles_without_separator(self):
        self.assertEqual(self.buf.peek(), "abc")

    def test_peek_with_join(self):
        self.assertEqual(self.buf.peek(join=", "), "a, b, c")

    def test_peek_does_not_change_state(self):
        self.buf.peek()
        self.assertTrue(self.buf.is_streaming())
        self.assertIsNone(self.buf.result)

    def test_last_chunk(self):
        self.assertEqual(self.buf.last_chunk(), "c")


class FlushTests(unittest.TestCase):
    def setUp(self):
        self.buf = AgentOutputBuffer()

    def test_flush_returns_assembled(self):
        self.buf.push("hello ").push("world")
        self.assertEqual(self.buf.flush(), "hello world")

    def test_flush_sets_done(self):
        self.buf.push("x").flush()
        self.assertTrue(self.buf.is_done())
        self.assertEqual(self.buf.state, BufferState.DONE)

    def test_flush_stores_result(self):
        self.buf.push("hello")
        text = self.buf.flush()
        self.assertEqual(self.buf.result, text)

    def test_flush_with_join(self):
        self.buf.push_all(["a", "b", "c"])
        self.assertEqual(self.buf.flush(join="-"), "a-b-c")

    def test_flush_empty_buffer(self):
        self.assertEqual(self.buf.flush(), "")
        self.assertTrue(self.buf.is_done())

    def test_flush_twice_raises(self):
        self.buf.push("x").flush()
        with self.assertRaises(RuntimeError):
            self.buf.flush()


class ResetTests(unittest.TestCase):
    def setUp(self):
        self.buf = AgentOutputBuffer()
        self.buf.push("x").flush()

    def test_reset_returns_to_idle(self):
        self.buf.reset()
        self.assertTrue(self.buf.is_idle())

    def test_reset_clears_chunks_and_result(self):
        self.buf.reset()
        self.assertEqual(self.buf.chunk_count(), 0)
        self.assertIsNone(self.buf.result)
        self.assertTrue(self.buf.is_empty())

    def test_reset_returns_self(self):
        self.assertIs(self.buf.reset(), self.buf)

    def test_reset_allows_reuse(self):
        self.buf.reset()
        self.buf.push("second")
        self.assertEqual(self.buf.flush(), "second")


class StatisticsTests(unittest.TestCase):
    def test_word_count(self):
        buf = AgentOutputBuffer()
        buf.push_all(["hello ", "world ", "foo"])
        self.assertEqual(buf.word_count(), 3)

    def test_word_count_empty(self):
        self.assertEqual(AgentOutputBuffer().word_count(), 0)

    def test_word_count_collapses_whitespace(self):
        buf = AgentOutputBuffer()
        buf.push("a   b\t c\n d")
        self.assertEqual(buf.word_count(), 4)

    def test_line_count(self):
        buf = AgentOutputBuffer()
        buf.push("line1\nline2\nline3")
        self.assertEqual(buf.line_count(), 3)

    def test_line_count_empty(self):
        self.assertEqual(AgentOutputBuffer().line_count(), 0)

    def test_line_count_single_line(self):
        buf = AgentOutputBuffer()
        buf.push("single line")
        self.assertEqual(buf.line_count(), 1)

    def test_line_count_spanning_chunks(self):
        buf = AgentOutputBuffer()
        buf.push_all(["first li", "ne\nsecond line"])
        self.assertEqual(buf.line_count(), 2)


class ContentCheckTests(unittest.TestCase):
    def setUp(self):
        self.buf = AgentOutputBuffer()
        self.buf.push("Hello, world")

    def test_contains(self):
        self.assertTrue(self.buf.contains("world"))
        self.assertFalse(self.buf.contains("xyz"))

    def test_contains_spanning_chunk_boundary(self):
        buf = AgentOutputBuffer()
        buf.push_all(["foo", "bar"])
        # "obar" only exists once the chunks are assembled.
        self.assertTrue(buf.contains("obar"))

    def test_starts_with(self):
        self.assertTrue(self.buf.starts_with("Hello"))
        self.assertFalse(self.buf.starts_with("world"))

    def test_ends_with(self):
        self.assertTrue(self.buf.ends_with("world"))
        self.assertFalse(self.buf.ends_with("Hello"))


class DunderTests(unittest.TestCase):
    def test_len_matches_char_count(self):
        buf = AgentOutputBuffer()
        buf.push("hello").push(" world")
        self.assertEqual(len(buf), buf.char_count())
        self.assertEqual(len(buf), 11)

    def test_repr_contains_state_and_counts(self):
        buf = AgentOutputBuffer()
        buf.push("abc")
        r = repr(buf)
        self.assertIn("streaming", r)
        self.assertIn("chunks=1", r)
        self.assertIn("chars=3", r)


class IntegrationTests(unittest.TestCase):
    def test_streaming_pipeline(self):
        chunks = ["The", " quick", " brown", " fox"]
        buf = AgentOutputBuffer()
        for chunk in chunks:
            buf.push(chunk)
        result = buf.flush()
        self.assertEqual(result, "The quick brown fox")
        self.assertEqual(buf.word_count(), 4)
        self.assertEqual(buf.chunk_count(), 4)
        self.assertEqual(buf.last_chunk(), " fox")

    def test_reuse_after_reset_is_independent(self):
        buf = AgentOutputBuffer()
        buf.push_all(["run", " one"]).flush()
        buf.reset()
        buf.push_all(["run", " two"])
        self.assertEqual(buf.peek(), "run two")
        self.assertEqual(buf.flush(), "run two")


if __name__ == "__main__":
    unittest.main()
