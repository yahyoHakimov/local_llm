"""Sound to text: the speech-to-text server (stt/server.py) does the work."""

import httpx
from langsmith import traceable

from bot import config

STT_TIMEOUT_SECONDS = 120


@traceable(
    run_type="tool",
    name="transcribe",
    process_inputs=lambda inputs: {"bytes": len(inputs["audio"])},
)
async def transcribe(audio: bytes) -> dict:
    """What was said in an ogg recording: {"text", "language", "duration", ...}."""
    async with httpx.AsyncClient(timeout=STT_TIMEOUT_SECONDS) as client:
        response = await client.post(
            f"{config.STT_BASE_URL}/audio/transcriptions",
            headers={"Authorization": f"Bearer {config.STT_API_KEY}"},
            files={"file": ("audio.ogg", audio, "audio/ogg")},
        )
    response.raise_for_status()
    return response.json()


def voice_line(text: str) -> str:
    """A voice message as the model reads it."""
    if text:
        return f'[Voice message, transcribed: "{text}"]'
    return "[Voice message — it could not be transcribed]"
