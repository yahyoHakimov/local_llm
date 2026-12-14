"""A Telegram bot answered by the local LLM, every answer traced in LangSmith.

    uv run main.py

Whoever writes to the bot gets a reply written by the local model from a
direct-message prompt and one business's context (prompt.py).
Settings are in .env (see .env.example).

A voice message is turned into text first, by the speech-to-text server on
the GPU machine (stt_server.py), and reaches the model as one line of text:
[Voice message, transcribed: "..."].

Each answer is one trace in LangSmith: the full prompt, the reply, how long
it took and how many tokens went in and out. One chat is one thread there.

/reset in the chat forgets the conversation so far.
"""

import io
import json
import logging
import os
import re
import sys
import time
from collections import defaultdict, deque
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

# Before the LangChain imports: LangSmith reads its settings from the environment.
load_dotenv()

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langsmith import traceable  # noqa: E402
from telegram import Update  # noqa: E402
from telegram.constants import ChatAction  # noqa: E402
from telegram.ext import (  # noqa: E402
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from prompt import ACCOUNT_CONTEXT, DM_NO_POST_HINT, DM_SYSTEM_PROMPT  # noqa: E402

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("local_llm")

# The temperature the replies are written at.
TEMPERATURE = 0.7
TIMEOUT_SECONDS = 120
# Earlier messages kept per chat, in memory only: a restart forgets them.
HISTORY_MESSAGES = 20
TELEGRAM_MAX_CHARS = 4096
# Longer voice messages are refused: the speech model runs on CPU, about five
# seconds of work for every thirty seconds of sound.
VOICE_MAX_SECONDS = 120
STT_TIMEOUT_SECONDS = 120
# Send what was heard into the chat before the reply. For testing only: the
# real product never shows the customer its transcript.
SHOW_TRANSCRIPT = True
# Every voice message is kept here with what was heard in it, so the same
# recordings can be run through another speech model and compared.
VOICES_DIR = Path(__file__).parent / "voices"

# The markdown the prompt forbids and models write anyway; Telegram would show
# the raw symbols.
_EMPHASIS_RE = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)


def setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value or "SPARK_IP" in value:
        sys.exit(f"{name} is not set: fill it in .env")
    return value


def plain_text(reply: str) -> str:
    reply = _EMPHASIS_RE.sub(r"\2", reply)
    reply = _INLINE_CODE_RE.sub(r"\1", reply)
    return _HEADING_RE.sub("", reply).strip()


def build_chain():
    model = ChatOpenAI(
        base_url=setting("LLM_BASE_URL"),
        model=setting("LLM_MODEL"),
        api_key=os.getenv("LLM_API_KEY") or "local",
        temperature=TEMPERATURE,
        timeout=TIMEOUT_SECONDS,
        max_retries=0,
    )
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", DM_SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            ("user", "{content}"),
        ]
    ).partial(
        # The slots, filled for a chat with no
        # post to offer, no phone to ask for and nothing known about the customer.
        context=f"Business context: Account context:\n{ACCOUNT_CONTEXT}",
        prompt="",
        forward_hint=DM_NO_POST_HINT,
        phone_hint="",
        customer_hint="",
        language_hint="",
        max_length_hint="",
        live_data_rules="",
    )
    return (prompt | model).with_config(run_name="dm_reply")


chain = build_chain()
MODEL_NAME = os.environ["LLM_MODEL"]
STT_BASE_URL = setting("STT_BASE_URL").rstrip("/")
# The speech server was started with the chat model's key.
STT_API_KEY = os.getenv("STT_API_KEY") or os.environ["LLM_API_KEY"]
histories: dict[int, deque] = defaultdict(lambda: deque(maxlen=HISTORY_MESSAGES))


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    histories.pop(update.effective_chat.id, None)
    await update.message.reply_text("Suhbat tozalandi.")


@traceable(run_type="tool", name="transcribe", process_inputs=lambda inputs: {
    "bytes": len(inputs["audio"]), "seconds": inputs["seconds"],
})
async def transcribe(audio: bytes, seconds: int) -> dict:
    """What was said in a voice message: {"text", "language", "duration", ...}."""
    async with httpx.AsyncClient(timeout=STT_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{STT_BASE_URL}/audio/transcriptions",
            headers={"Authorization": f"Bearer {STT_API_KEY}"},
            files={"file": ("voice.ogg", audio, "audio/ogg")},
        )
    response.raise_for_status()
    return response.json()


@traceable(name="voice_message", process_inputs=lambda inputs: {"seconds": inputs["seconds"]})
async def answer_voice_traced(update, context, audio: bytes, seconds: int) -> str:
    """One trace for a voice message: the transcription, then the reply."""
    heard = await transcribe(audio, seconds)
    text = (heard.get("text") or "").strip()
    logger.info(
        "chat=%s voice=%ss stt=%ss language=%s %s heard=%r",
        update.effective_chat.id,
        seconds,
        heard.get("processing_seconds"),
        heard.get("language"),
        heard.get("language_scores"),
        text,
    )
    VOICES_DIR.mkdir(exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S")
    (VOICES_DIR / f"{name}.ogg").write_bytes(audio)
    (VOICES_DIR / f"{name}.json").write_text(json.dumps(heard, ensure_ascii=False, indent=2))
    if SHOW_TRANSCRIPT:
        await update.message.reply_text(f"🎙 {text or '(hech narsa eshitilmadi)'}")
    content = (
        f'[Voice message, transcribed: "{text}"]'
        if text
        else "[Voice message — it could not be transcribed]"
    )
    await reply_to(update, context, content)
    return content


async def answer_voice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    voice = update.message.voice or update.message.audio
    seconds = voice.duration or 0
    if seconds > VOICE_MAX_SECONDS:
        await update.message.reply_text(
            f"Ovozli xabar juda uzun ({seconds}s). Sinov uchun {VOICE_MAX_SECONDS}s gacha."
        )
        return
    await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)
    try:
        file = await voice.get_file()
        buffer = io.BytesIO()
        await file.download_to_memory(buffer)
        await answer_voice_traced(
            update,
            context,
            buffer.getvalue(),
            seconds,
            langsmith_extra={"metadata": {"session_id": str(update.effective_chat.id)}},
        )
    except Exception as error:
        logger.exception("chat=%s the voice message failed", update.effective_chat.id)
        await update.message.reply_text(f"Ovozni o'qib bo'lmadi: {type(error).__name__}")


async def answer(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await reply_to(update, context, update.message.text)


async def reply_to(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> None:
    """Draft a reply to ``text`` (typed, or a voice message already in words) and send it."""
    chat_id = update.effective_chat.id
    history = histories[chat_id]

    await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
    started = time.perf_counter()
    try:
        result = await chain.ainvoke(
            {"history": list(history), "content": text},
            config={
                "tags": [MODEL_NAME],
                # session_id groups one chat's traces into one LangSmith thread.
                "metadata": {"session_id": str(chat_id), "model": MODEL_NAME},
            },
        )
    except Exception as error:
        logger.exception("chat=%s the model call failed", chat_id)
        await update.message.reply_text(f"Model javob bermadi: {type(error).__name__}")
        return
    seconds = time.perf_counter() - started

    reply = plain_text(result.text)
    usage = result.usage_metadata or {}
    logger.info(
        "chat=%s time=%.1fs tokens_in=%s tokens_out=%s",
        chat_id,
        seconds,
        usage.get("input_tokens", "?"),
        usage.get("output_tokens", "?"),
    )
    if not reply:
        await update.message.reply_text("Model bo'sh javob qaytardi.")
        return

    history.append(HumanMessage(content=text))
    history.append(AIMessage(content=reply))
    for start in range(0, len(reply), TELEGRAM_MAX_CHARS):
        await update.message.reply_text(reply[start : start + TELEGRAM_MAX_CHARS])


def main() -> None:
    app = Application.builder().token(setting("TELEGRAM_BOT_TOKEN")).build()
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, answer))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, answer_voice))
    logger.info("bot started, model=%s, tracing=%s", MODEL_NAME, os.getenv("LANGSMITH_TRACING"))
    app.run_polling(allowed_updates=["message"])


if __name__ == "__main__":
    main()
