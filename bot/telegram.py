"""The Telegram side of the bot: what arrives, and what is sent back.

Whoever writes to the bot gets a reply written by the local model from a
direct-message prompt and one business's context (prompts/prompt.py). Settings are in
.env (see .env.example).

The model reads text only, so media is put into words first:

    voice   the speech server writes down what was said (bot/media/audio.py)
    video   ffmpeg splits it; the speech server hears the sound and the
            model looks at a few frames (bot/media/video.py)
    photo   the model looks at it and says what it shows (bot/media/image.py)
    sticker its emoji stands for it; the picture itself is not looked at

and reaches the model as one line: [Voice message, transcribed: "..."],
[Video: ...], [Photo: ...], [Sticker: 😀].

The model is in bot/llm.py.

Each answer is one trace in LangSmith: the full prompt, the reply, how long
it took and how many tokens went in and out. One chat is one thread there.

/reset in the chat forgets the conversation so far.
"""

import io
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

from bot import config  # first: it loads .env before LangChain is imported
from langsmith import traceable
from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

from bot import llm
from bot.media.audio import transcribe, voice_line
from bot.media.image import photo_to_text
from bot.media.video import WATCH_SECONDS, video_to_text

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("local_llm")

TELEGRAM_MAX_CHARS = 4096
# Telegram hands a bot no file larger than this.
TELEGRAM_MAX_BYTES = 20 * 1024 * 1024
# Longer voice messages are refused.
VOICE_MAX_SECONDS = 120
# Send what was heard and seen into the chat before the reply. For testing
# only: a real product never shows the customer this.
SHOW_TRANSCRIPT = True
# Every voice message and video is kept with what was made of it, so the same
# files can be run through another model and compared.
DATA_DIR = Path(__file__).parent.parent / "data"
VOICES_DIR = DATA_DIR / "voices"
VIDEOS_DIR = DATA_DIR / "videos"
PHOTOS_DIR = DATA_DIR / "photos"


def keep(folder: Path, suffix: str, media: bytes, result: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d-%H%M%S")
    (folder / f"{name}{suffix}").write_bytes(media)
    (folder / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))


async def download(media) -> bytes:
    file = await media.get_file()
    buffer = io.BytesIO()
    await file.download_to_memory(buffer)
    return buffer.getvalue()


def thread(update: Update) -> dict:
    # session_id groups one chat's traces into one LangSmith thread.
    return {"metadata": {"session_id": str(update.effective_chat.id)}}


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    llm.forget(update.effective_chat.id)
    await update.message.reply_text("Suhbat tozalandi.")


async def reply_to(update: Update, context: ContextTypes.DEFAULT_TYPE, text: str) -> None:
    """Draft a reply to ``text`` (typed, or media already in words) and send it."""
    chat_id = update.effective_chat.id
    await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
    try:
        reply = await llm.reply(chat_id, text)
    except Exception as error:
        logger.exception("chat=%s the model call failed", chat_id)
        await update.message.reply_text(f"Model javob bermadi: {type(error).__name__}")
        return
    logger.info(
        "chat=%s time=%.1fs tokens_in=%s tokens_out=%s",
        chat_id, reply.seconds, reply.tokens_in, reply.tokens_out,
    )  # fmt: skip
    if not reply.text:
        await update.message.reply_text("Model bo'sh javob qaytardi.")
        return
    for start in range(0, len(reply.text), TELEGRAM_MAX_CHARS):
        await update.message.reply_text(reply.text[start : start + TELEGRAM_MAX_CHARS])


async def answer(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await reply_to(update, context, update.message.text)


@traceable(name="voice_message", process_inputs=lambda inputs: {"seconds": inputs["seconds"]})
async def answer_voice_traced(update, context, audio: bytes, seconds: int) -> str:
    """One trace for a voice message: the transcription, then the reply."""
    heard = await transcribe(audio)
    text = (heard.get("text") or "").strip()
    logger.info(
        "chat=%s voice=%ss stt=%ss language=%s heard=%r",
        update.effective_chat.id, seconds, heard.get("processing_seconds"),
        heard.get("language"), text,
    )  # fmt: skip
    keep(VOICES_DIR, ".ogg", audio, heard)
    if SHOW_TRANSCRIPT:
        await update.message.reply_text(f"🎙 {text or '(hech narsa eshitilmadi)'}")
    content = voice_line(text)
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
        audio = await download(voice)
        await answer_voice_traced(update, context, audio, seconds, langsmith_extra=thread(update))
    except Exception as error:
        logger.exception("chat=%s the voice message failed", update.effective_chat.id)
        await update.message.reply_text(f"Ovozni o'qib bo'lmadi: {type(error).__name__}")


@traceable(name="video_message", process_inputs=lambda inputs: {"caption": inputs["caption"]})
async def answer_video_traced(update, context, video: bytes, caption: str) -> str:
    """One trace for a video: watching and listening, then the reply."""
    result = await video_to_text(video)
    logger.info(
        "chat=%s video=%.0fs frames=%s seconds=%s problems=%s line=%r",
        update.effective_chat.id, result.duration, result.frames, result.seconds,
        result.problems, result.line,
    )  # fmt: skip
    keep(VIDEOS_DIR, ".mp4", video, result.as_dict())
    if SHOW_TRANSCRIPT:
        await update.message.reply_text(
            f"👁 {result.seen or '(ko‘rib bo‘lmadi)'}\n"
            f"🎙 {result.heard or '(gap yo‘q)'}\n"
            f"⏱ {result.seconds}"
        )
    content = f"{result.line}\n{caption}" if caption else result.line
    await reply_to(update, context, content)
    return content


async def answer_video(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # An animation is a GIF, which Telegram keeps as a video without sound.
    message = update.message
    video = message.video or message.video_note or message.animation or message.document
    caption = update.message.caption or ""
    if (video.file_size or 0) > TELEGRAM_MAX_BYTES:
        # Telegram will not give the file, so the model is told it was not watched.
        content = "[Video — too large to watch]"
        await reply_to(update, context, f"{content}\n{caption}" if caption else content)
        return
    await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)
    try:
        data = await download(video)
        await answer_video_traced(update, context, data, caption, langsmith_extra=thread(update))
    except Exception as error:
        logger.exception("chat=%s the video failed", update.effective_chat.id)
        await update.message.reply_text(f"Videoni o'qib bo'lmadi: {type(error).__name__}")


@traceable(name="photo_message", process_inputs=lambda inputs: {"caption": inputs["caption"]})
async def answer_photo_traced(update, context, image: bytes, caption: str) -> str:
    """One trace for a photo: looking at it, then the reply."""
    started = time.perf_counter()
    line = await photo_to_text(image)
    seconds = round(time.perf_counter() - started, 1)
    logger.info("chat=%s photo look=%ss line=%r", update.effective_chat.id, seconds, line)
    keep(PHOTOS_DIR, ".jpg", image, {"line": line, "seconds": seconds})
    if SHOW_TRANSCRIPT:
        await update.message.reply_text(f"👁 {line}\n⏱ {seconds}s")
    content = f"{line}\n{caption}" if caption else line
    await reply_to(update, context, content)
    return content


async def answer_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # A photo comes in several sizes, the largest last; sent as a file it is a document.
    photo = update.message.photo[-1] if update.message.photo else update.message.document
    caption = update.message.caption or ""
    await context.bot.send_chat_action(update.effective_chat.id, ChatAction.TYPING)
    try:
        if (photo.file_size or 0) > TELEGRAM_MAX_BYTES:
            raise ValueError("the file is over Telegram's limit for bots")
        image = await download(photo)
        await answer_photo_traced(update, context, image, caption, langsmith_extra=thread(update))
    except Exception:
        logger.exception("chat=%s the photo failed", update.effective_chat.id)
        await reply_to(update, context, f"[Photo]\n{caption}" if caption else "[Photo]")


async def answer_sticker(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    # Every sticker names the emoji it stands for, which says enough of the mood.
    emoji = update.message.sticker.emoji
    await reply_to(update, context, f"[Sticker: {emoji}]" if emoji else "[Sticker]")


def main() -> None:
    app = Application.builder().token(config.setting("TELEGRAM_BOT_TOKEN")).build()
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, answer))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, answer_voice))
    app.add_handler(
        MessageHandler(
            filters.VIDEO | filters.VIDEO_NOTE | filters.ANIMATION | filters.Document.VIDEO,
            answer_video,
        )
    )
    app.add_handler(MessageHandler(filters.PHOTO | filters.Document.IMAGE, answer_photo))
    app.add_handler(MessageHandler(filters.Sticker.ALL, answer_sticker))
    logger.info(
        "bot started, model=%s, tracing=%s, video: first %ss",
        config.LLM_MODEL, os.getenv("LANGSMITH_TRACING"), WATCH_SECONDS,
    )  # fmt: skip
    app.run_polling(allowed_updates=["message"])

