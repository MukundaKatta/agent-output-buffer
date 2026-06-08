# agent-output-buffer

Collect and assemble streaming LLM output chunks into a single string, with a
small state machine, statistics, and content checks. Pure standard library,
zero dependencies, and fully type-hinted (ships a `py.typed` marker).

## Why

When you stream a response from an LLM, you receive many small text deltas.
`AgentOutputBuffer` accumulates those chunks, tracks where you are in the
lifecycle (`IDLE` → `STREAMING` → `DONE`), and assembles the final text on
demand — while exposing handy stats (`char_count`, `word_count`, `line_count`)
and content checks (`contains`, `starts_with`, `ends_with`) along the way.

## Usage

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

### Error handling

```python
buf = AgentOutputBuffer()

buf.push(42)            # TypeError: chunk must be a str, got int
buf.push_all("abc")     # TypeError: iterating a str yields characters; use push()

buf.push("x").flush()
buf.push("y")           # RuntimeError: cannot push to a finished buffer
buf.flush()             # RuntimeError: already flushed; call reset() to reuse
```

`push()` rejects non-string chunks up front, and `push_all()` rejects a bare
string (which would otherwise be silently iterated character-by-character).
Validation happens before any state mutation, so a rejected call leaves the
buffer untouched.

## Features

- State machine: `IDLE` → `STREAMING` → `DONE`
- `push(chunk)` and `push_all(chunks)` for streaming input (input-validated)
- `push_all` accepts any iterable of strings (lists, tuples, generators)
- `flush(join="")` joins all chunks and marks buffer done
- `peek(join="")` inspects assembled text without changing state
- Statistics: `char_count()`, `chunk_count()`, `word_count()`, `line_count()`
- Content checks: `contains()`, `starts_with()`, `ends_with()`
- `reset()` to reuse the buffer for the next run
- Zero dependencies

## API

```python
buf = AgentOutputBuffer()

buf.push(chunk)              -> self   # TypeError if not str; RuntimeError if DONE
buf.push_all(chunks)         -> self   # TypeError if a bare str is passed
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

## Development

The test suite uses only the standard-library `unittest` module — no test
runner or third-party dependencies are required:

```bash
pip install -e .
python3 -m unittest discover -s tests -v
```

Linting (optional):

```bash
pip install -e ".[dev]"
ruff check src tests
```

## License

MIT
