"""Collect and assemble streaming LLM output chunks.

Buffer text chunks from a streaming LLM response into a single string.
Track word/char counts, detect content patterns, and flush the result
with optional post-processing.

Example::

    from agent_output_buffer import AgentOutputBuffer

    buf = AgentOutputBuffer()

    # Simulate streaming chunks
    for chunk in stream_llm():
        buf.push(chunk)

    text = buf.flush()
    print(buf.char_count())   # total chars received
    print(buf.chunk_count())  # number of push() calls
    print(buf.word_count())   # approximate word count

    # State machine: IDLE -> STREAMING -> DONE (after flush)
    from agent_output_buffer import BufferState
    assert buf.state == BufferState.DONE
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable


class BufferState:
    """Well-known buffer state constants."""

    IDLE = "idle"
    STREAMING = "streaming"
    DONE = "done"


class AgentOutputBuffer:
    """Accumulate streaming text chunks into an assembled string.

    Lifecycle:
    - ``IDLE``      — created, no chunks pushed yet.
    - ``STREAMING`` — at least one chunk has been pushed.
    - ``DONE``      — :meth:`flush` has been called.

    After ``flush()`` the buffer can be reset with :meth:`reset`.
    """

    def __init__(self) -> None:
        self._chunks: list[str] = []
        self._state: str = BufferState.IDLE
        self._flushed: str | None = None

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def push(self, chunk: str) -> AgentOutputBuffer:
        """Append *chunk* to the buffer.

        Args:
            chunk: A string chunk of streamed output.

        Raises:
            TypeError: If *chunk* is not a ``str``.
            RuntimeError: If the buffer is already in the DONE state.

        Returns:
            ``self`` for chaining.
        """
        if not isinstance(chunk, str):
            raise TypeError(
                f"chunk must be a str, got {type(chunk).__name__}"
            )
        if self._state == BufferState.DONE:
            raise RuntimeError(
                "Cannot push to a finished buffer; call reset() first"
            )
        self._chunks.append(chunk)
        self._state = BufferState.STREAMING
        return self

    def push_all(self, chunks: Iterable[str]) -> AgentOutputBuffer:
        """Append multiple chunks from any iterable of strings.

        Passing a bare ``str`` is rejected, since iterating a string yields
        individual characters — almost always a mistake. Use :meth:`push`
        for a single string chunk.

        Args:
            chunks: An iterable of string chunks.

        Raises:
            TypeError: If *chunks* is a ``str``, or any element is not a
                ``str`` (the latter raised by :meth:`push`).
            RuntimeError: If the buffer is already in the DONE state.

        Returns:
            ``self`` for chaining.
        """
        if isinstance(chunks, str):
            raise TypeError(
                "push_all() expects an iterable of strings, not a single str; "
                "use push() for one chunk"
            )
        for chunk in chunks:
            self.push(chunk)
        return self

    # ------------------------------------------------------------------
    # Flush / reset
    # ------------------------------------------------------------------

    def flush(self, *, join: str = "") -> str:
        """Join all chunks and mark the buffer as DONE.

        Args:
            join: String used to join chunks (default ``""`` — no separator).

        Returns:
            The assembled text.

        Raises:
            RuntimeError: If the buffer is already DONE.
        """
        if self._state == BufferState.DONE:
            raise RuntimeError(
                "Buffer already flushed; call reset() to reuse"
            )
        self._flushed = join.join(self._chunks)
        self._state = BufferState.DONE
        return self._flushed

    def reset(self) -> AgentOutputBuffer:
        """Clear all chunks and return to IDLE state.

        Returns:
            ``self`` for chaining.
        """
        self._chunks.clear()
        self._state = BufferState.IDLE
        self._flushed = None
        return self

    # ------------------------------------------------------------------
    # Peek (without flushing)
    # ------------------------------------------------------------------

    def peek(self, *, join: str = "") -> str:
        """Return the assembled text without changing state or marking done."""
        return join.join(self._chunks)

    def last_chunk(self) -> str | None:
        """Return the most recently pushed chunk, or ``None`` if empty."""
        return self._chunks[-1] if self._chunks else None

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def chunk_count(self) -> int:
        """Number of :meth:`push` calls made."""
        return len(self._chunks)

    def char_count(self) -> int:
        """Total number of characters across all chunks."""
        return sum(len(c) for c in self._chunks)

    def word_count(self) -> int:
        """Approximate word count (splits on whitespace)."""
        return len(self.peek().split())

    def is_empty(self) -> bool:
        """``True`` if no chunks have been pushed."""
        return len(self._chunks) == 0

    # ------------------------------------------------------------------
    # Content checks
    # ------------------------------------------------------------------

    def contains(self, substring: str) -> bool:
        """Return ``True`` if *substring* appears in the assembled text."""
        return substring in self.peek()

    def starts_with(self, prefix: str) -> bool:
        """Return ``True`` if the assembled text starts with *prefix*."""
        return self.peek().startswith(prefix)

    def ends_with(self, suffix: str) -> bool:
        """Return ``True`` if the assembled text ends with *suffix*."""
        return self.peek().endswith(suffix)

    def line_count(self) -> int:
        """Number of lines in the assembled text (empty buffer = 0)."""
        text = self.peek()
        if not text:
            return 0
        return len(text.splitlines())

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------

    @property
    def state(self) -> str:
        """Current :class:`BufferState` value."""
        return self._state

    def is_idle(self) -> bool:
        """``True`` if no chunks have been received yet."""
        return self._state == BufferState.IDLE

    def is_streaming(self) -> bool:
        """``True`` if chunks are being received."""
        return self._state == BufferState.STREAMING

    def is_done(self) -> bool:
        """``True`` after :meth:`flush` has been called."""
        return self._state == BufferState.DONE

    @property
    def result(self) -> str | None:
        """The flushed text, or ``None`` if not yet flushed."""
        return self._flushed

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self.char_count()

    def __repr__(self) -> str:
        return (
            f"AgentOutputBuffer(state={self._state!r}, "
            f"chunks={self.chunk_count()}, "
            f"chars={self.char_count()})"
        )
