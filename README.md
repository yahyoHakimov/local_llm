# local_llm

A Telegram bot whose replies are written by a language model running on your
own machine. It was built to answer one question: can a local model replace a
cloud one for customer chat, and at what speed?

- Text messages go to the local model with a system prompt and a description
  of the business.
- Voice messages are first turned into text by a small speech server
  (`stt_server.py`), then answered the same way.
- Every reply is one trace in [LangSmith](https://smith.langchain.com): the
  full prompt, the answer, the time it took and the tokens in and out.

```
Telegram ──> main.py ──> local LLM (any OpenAI-compatible server)
                │
                ├──> stt_server.py (voice → text)
                └──> LangSmith (traces)
```

## What you need

- Python 3.12+ and [uv](https://docs.astral.sh/uv/)
- A model behind an OpenAI-compatible endpoint: vLLM, Ollama or llama.cpp
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- A LangSmith API key (optional: set `LANGSMITH_TRACING=false` to go without)

## Setup

```bash
git clone https://github.com/yahyoHakimov/local_llm.git
cd local_llm
uv sync

cp .env.example .env              # addresses, model name, keys
cp prompt.example.py prompt.py    # the prompt and your business's details
```

Fill in `.env`:

| Setting | What it is |
| --- | --- |
| `LLM_BASE_URL` | The model server's address, ending in `/v1` |
| `LLM_MODEL` | The model's name exactly as `GET $LLM_BASE_URL/models` lists it |
| `LLM_API_KEY` | The server's key, if it asks for one |
| `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT` | Tracing |
| `TELEGRAM_BOT_TOKEN` | The bot's token |
| `STT_BASE_URL` | The speech server's address, ending in `/v1` |
| `STT_API_KEY` | The speech server's key; `LLM_API_KEY` is used when it is empty |

`.env` and `prompt.py` are in `.gitignore`: keys and business details stay on
your machine. With tracing on, every prompt and reply is sent to LangSmith.

## Run

```bash
uv run main.py
```

Write to the bot in Telegram. `/reset` forgets the conversation; the bot keeps
the last 20 messages of each chat in memory and loses them on restart.

Each reply is logged with its cost:

```
chat=123 time=4.0s tokens_in=6760 tokens_out=51
chat=123 voice=8s stt=8.0s language=uz heard='assalomu alaykum. ...'
```

Voice messages are saved in `voices/` next to what was heard in them, so the
same recordings can be run through another speech model and compared.

## The speech server

`stt_server.py` is a small FastAPI app that serves a Whisper model on CPU
behind an OpenAI-style endpoint:

```
POST /v1/audio/transcriptions   multipart: file, optional language
GET  /health
```

Run it on the machine that has the model server, in any environment with
`torch`, `transformers`, `librosa`, `fastapi`, `uvicorn`, `python-multipart`
and `ffmpeg`:

```bash
STT_API_KEY=choose-a-key uvicorn stt_server:app --host 0.0.0.0 --port 8001
```

| Setting | Default | What it is |
| --- | --- | --- |
| `STT_MODEL` | `Kotib/uzbek_stt_v1` | Any Whisper model on Hugging Face |
| `STT_LANGUAGE` | `uz` | The language to transcribe in; empty lets the model choose among `uz`, `ru`, `en` |
| `STT_API_KEY` | empty | When set, requests must send it as a Bearer token |
| `STT_THREADS` | `16` | CPU threads |

## What we found

Measured on an NVIDIA DGX Spark with `google/gemma-4-26B-A4B-it` served by
vLLM. A handful of messages, not a benchmark.

- **Text replies:** 2 to 6 seconds for a prompt of about 7 000 tokens.
- **Uzbek speech:** plain `whisper-large-v3-turbo` does not know Uzbek. It
  heard an 8-second Uzbek voice message as English nonsense. A Whisper medium
  model tuned on Uzbek (`Kotib/uzbek_stt_v1`) transcribed the same recording
  correctly.
- **Speech on CPU:** about 8 seconds for an 8-second voice message. The GPU
  was full with the chat model.
- **Images:** the same Gemma model reads pictures without a separate model: a
  test image with a product name and a price was described correctly in
  5.4 seconds.

## Files

| File | What it does |
| --- | --- |
| `main.py` | The bot: text and voice handlers, the model call, tracing |
| `stt_server.py` | The speech-to-text server |
| `prompt.example.py` | A sample prompt and an invented shop, to copy to `prompt.py` |
| `.env.example` | The settings, to copy to `.env` |
