# agent-output-buffer

Collect and assemble streaming LLM output chunks.

```python
from agent_output_buffer import AgentOutputBuffer, BufferState

buf = AgentOutputBuffer()

# Simulate streaming chunks
for chunk in stream_llm():
    buf.push(chunk)

text = buf.flush()
print(buf.state)            # "done"
print(buf.char_count())     # total chars received
print(buf.chunk_count())    # number of push() calls
print(buf.word_count())     # approximate word count

# Peek without flushing
preview = buf.peek()

# Reset and reuse
buf.reset()
buf.push("new run")
print(buf.flush())
```

## Install

```bash
pip install agent-output-buffer
```

## Features

- State machine: `IDLE` → `STREAMING` → `DONE`
- `push(chunk)` and `push_all(chunks)` for streaming input
- `flush(join="")` joins all chunks and marks buffer done
- `peek(join="")` inspects assembled text without changing state
- Statistics: `char_count()`, `chunk_count()`, `word_count()`, `line_count()`
- Content checks: `contains()`, `starts_with()`, `ends_with()`
- `reset()` to reuse the buffer for the next run
- Zero dependencies

## API

```python
buf = AgentOutputBuffer()

buf.push(chunk)              -> self   # raises RuntimeError if DONE
buf.push_all(chunks)         -> self
buf.flush(join="")           -> str    # raises RuntimeError if already DONE
buf.peek(join="")            -> str    # non-destructive view
buf.reset()                  -> self

buf.state                    -> str
buf.result                   -> str | None
buf.is_idle()                -> bool
buf.is_streaming()           -> bool
buf.is_done()                -> bool

buf.chunk_count()            -> int
buf.char_count()             -> int
buf.word_count()             -> int
buf.line_count()             -> int
buf.is_empty()               -> bool
buf.last_chunk()             -> str | None

buf.contains(substring)      -> bool
buf.starts_with(prefix)      -> bool
buf.ends_with(suffix)        -> bool
```

## License

MIT
