# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Install dependencies
poetry install --with dev,docs

# Run all tests
poetry run pytest --cov

# Run a single test file
poetry run pytest tests/test_encoders/test_prefix_coder.py

# Run a single test by name
poetry run pytest -k "test_name"

# Type checking
poetry run mypy codinglab

# Linting and formatting
poetry run ruff check codinglab
poetry run ruff format codinglab

# Run all pre-commit hooks (what CI runs)
poetry run pre-commit run --all-files
```

## Architecture

`codinglab` is a streaming pipeline library for information coding experiments. The pipeline flows:

**Sender → Channel → Receiver**, with an **Encoder/Decoder** shared between sender and receiver.

### Core abstractions (`codinglab/interfaces.py`)

All components are defined as `typing.Protocol` with `@runtime_checkable`:

- `Encoder[SourceChar, ChannelChar]` — `encode(message)` + `code_table` property
- `Decoder[SourceChar, ChannelChar]` — `decode(encoded)` + `code_table` property
- `Sender[SourceChar, ChannelChar]` — `message_stream(n)` iterator + `get_last_message()`
- `Channel[ChannelChar]` — `transmit_stream(messages)` iterator
- `Receiver[SourceChar, ChannelChar]` — `receive_stream(messages)` iterator + `get_last_message()`

### Key types (`codinglab/types.py`)

- `Message[Symbol]` — dataclass with `id: int` and `data: Sequence[Symbol]`
- `TransmissionEvent` — enum of pipeline events (`SOURCE_GENERATED`, `ENCODED`, `TRANSMITTED`, `RECEIVED`, `DECODED`, `VALIDATED`, `ERROR`)
- `TransmissionLog[Symbol]` — log entry with timestamp, event, message, and extra data dict
- `TransmissionLogger` — protocol: `log(entry)` method

### Encoders (`codinglab/encoders/`)

- `IdentityEncoder` — passthrough, no transformation
- `PrefixEncoderDecoder` (abstract base) — implements both `Encoder` and `Decoder` protocols for prefix codes; subclasses must implement `_build_prefix_code_tree()`. Uses `PrefixCodeTree` for decoding.
- `ShannonFanoEliasBinaryCoder` — homework stub, extends `PrefixEncoderDecoder` with `BinaryAlphabet` channel

### Senders (`codinglab/senders/`)

- `BaseSender` — abstract base with logging support
- `FixedMessagesSender` — sends a fixed list of messages
- `ProbabilisticSender` — generates random messages from a symbol distribution with configurable `probabilities`, `message_length_range`, and `seed`

### Channels (`codinglab/channels/`)

- `NoiselessChannel` — passes messages through unchanged

### Receivers (`codinglab/receivers/`)

- `BaseReceiver` — abstract, wraps a `Decoder`
- `TrackingReceiver` — extends base with `TransmissionStats` (tracks total messages, success rate, symbol counts, timing, average code length). Required by `ExperimentRunner`.

### Experiment framework (`codinglab/experiment.py`)

- `ExperimentRunner(sender, channel, receiver)` — runs the pipeline for `num_messages`, returns `ExperimentResult`
- `ExperimentResult` — holds `TransmissionStats`, timing, and metadata; `summary()` prints key metrics

### Logging (`codinglab/logger.py`)

Available loggers: `NullLogger`, `ConsoleLogger`, `PlainLogger`, `PandasLogger`. Most components accept an optional `logger` parameter. `PandasLogger` accumulates logs into a DataFrame (`.dataframe` property) for analysis.

## Homework context

This is an academic repo for HSE Information Theory Lab 01. Students implement coding algorithms by subclassing `PrefixEncoderDecoder`. The primary task is implementing `ShannonFanoEliasBinaryCoder` in `codinglab/encoders/shannon_fano_elias_binary.py`. Work goes in branches (e.g. `hw01/task01`) and is submitted via PR.

The homework notebook is `notebooks/hw-template-01.ipynb`.
