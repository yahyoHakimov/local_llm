"""A video to one line of text.

ffmpeg splits the file into its sound and a few frames. The sound goes to the
speech server and the frames to the chat model, both at once, and what was
heard and seen is joined into the line the reply is drafted from:

    [Video: <what it shows> Said in the video: "<the words>"]

ffmpeg runs as its own process, so the bot keeps serving other chats
meanwhile. When one half fails the line is built from the other.
"""

import asyncio
import json
import logging
import math
import re
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from langsmith import traceable

from bot.media.audio import transcribe
from bot.media.image import describe_frames

logger = logging.getLogger("local_llm")

# Only this much of a video is watched and listened to: the speech model needs
# about a second of work for each second of sound.
WATCH_SECONDS = 60
# One frame for about every three seconds, within these bounds.
MIN_FRAMES = 2
MAX_FRAMES = 8
SECONDS_PER_FRAME = 3
# The longer side of a frame handed to the model.
FRAME_PIXELS = 768
# Quieter than this is silence. The speech model invents words for silence, so
# it is not asked.
SILENCE_DB = -50.0
FFMPEG_TIMEOUT_SECONDS = 60

_MEAN_VOLUME_RE = re.compile(r"mean_volume:\s*(-?[\d.]+|-inf) dB")


@dataclass
class VideoText:
    line: str
    seen: str = ""
    heard: str = ""
    duration: float = 0.0
    frames: int = 0
    seconds: dict[str, float] = field(default_factory=dict)
    problems: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


async def _run(*command: str) -> tuple[str, str]:
    process = await asyncio.create_subprocess_exec(
        *command, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(), FFMPEG_TIMEOUT_SECONDS)
    except TimeoutError:
        process.kill()
        raise
    if process.returncode:
        raise RuntimeError(f"{command[0]} failed: {err.decode(errors='replace')[-300:]}")
    return out.decode(errors="replace"), err.decode(errors="replace")


async def _probe(path: Path) -> tuple[float, bool]:
    """The video's length in seconds and whether it has a sound track."""
    out, _ = await _run(
        "ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
        "-of", "json", str(path),
    )  # fmt: skip
    info = json.loads(out)
    kinds = {stream.get("codec_type") for stream in info.get("streams", [])}
    if "video" not in kinds:
        raise RuntimeError("the file has no picture")
    return float(info.get("format", {}).get("duration") or 0), "audio" in kinds


async def _sound(path: Path, folder: Path) -> bytes | None:
    """The sound track as ogg, or None when it is silent."""
    target = folder / "sound.ogg"
    _, err = await _run(
        "ffmpeg", "-nostdin", "-y", "-i", str(path), "-t", str(WATCH_SECONDS), "-vn",
        "-af", "volumedetect", "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-b:a", "24k",
        str(target),
    )  # fmt: skip
    found = _MEAN_VOLUME_RE.search(err)
    if found and (found[1] == "-inf" or float(found[1]) < SILENCE_DB):
        return None
    return target.read_bytes()


async def _frames(path: Path, folder: Path, watched: float) -> list[bytes]:
    """Frames spread evenly over the watched part, as JPEG."""
    count = max(MIN_FRAMES, min(MAX_FRAMES, math.ceil(watched / SECONDS_PER_FRAME)))
    size = FRAME_PIXELS
    scale = (
        f"scale=w='if(gt(iw,ih),min({size},iw),-2)':h='if(gt(iw,ih),-2,min({size},ih))'"
    )
    await _run(
        "ffmpeg", "-nostdin", "-y", "-i", str(path), "-t", str(WATCH_SECONDS), "-an",
        "-vf", f"fps={count}/{max(watched, 1):.3f},{scale}", "-frames:v", str(count),
        "-q:v", "4", str(folder / "frame_%02d.jpg"),
    )  # fmt: skip
    return [frame.read_bytes() for frame in sorted(folder.glob("frame_*.jpg"))]


async def _timed(name: str, seconds: dict[str, float], work):
    started = time.perf_counter()
    try:
        return await work
    finally:
        seconds[name] = round(time.perf_counter() - started, 1)


async def _hear(path: Path, folder: Path, seconds: dict[str, float]) -> str:
    sound = await _timed("sound", seconds, _sound(path, folder))
    if sound is None:
        return ""
    heard = await _timed("speech", seconds, transcribe(sound))
    return (heard.get("text") or "").strip()


async def _see(path: Path, folder: Path, watched: float, result: VideoText) -> str:
    frames = await _timed("frames", result.seconds, _frames(path, folder, watched))
    if not frames:
        raise RuntimeError("no frame could be read")
    result.frames = len(frames)
    return await _timed(
        "look", result.seconds, describe_frames(frames, watched / len(frames))
    )


def _line(seen: str, heard: str, duration: float) -> str:
    if not seen and not heard:
        return "[Video — not watched]"
    parts = []
    if seen:
        parts.append(seen)
    if heard:
        parts.append(f'Said in the video: "{heard}"')
    elif seen:
        parts.append("Nothing is said in it, or the sound could not be read.")
    if duration > WATCH_SECONDS:
        parts.append(
            f"Only the first {WATCH_SECONDS} seconds of {duration:.0f} were watched."
        )
    return f"[Video: {' '.join(parts)}]"


@traceable(name="video_to_text", process_inputs=lambda inputs: {"bytes": len(inputs["video"])})
async def video_to_text(video: bytes) -> VideoText:
    """Watch and listen to a video; the result's ``line`` is what the model reads."""
    result = VideoText(line="[Video — not watched]")
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="video_") as name:
        folder = Path(name)
        path = folder / "video"
        path.write_bytes(video)
        try:
            result.duration, has_sound = await _probe(path)
        except Exception as error:
            logger.exception("the video could not be opened")
            result.problems.append(f"open: {error}")
            return result
        watched = min(result.duration, WATCH_SECONDS) or WATCH_SECONDS

        async def nothing() -> str:
            return ""

        heard, seen = await asyncio.gather(
            _hear(path, folder, result.seconds) if has_sound else nothing(),
            _see(path, folder, watched, result),
            return_exceptions=True,
        )
    for name, value in (("sound", heard), ("picture", seen)):
        if isinstance(value, BaseException):
            logger.error("the video's %s failed: %r", name, value)
            result.problems.append(f"{name}: {type(value).__name__}: {value}")
    result.heard = heard if isinstance(heard, str) else ""
    result.seen = seen if isinstance(seen, str) else ""
    result.seconds["total"] = round(time.perf_counter() - started, 1)
    result.line = _line(result.seen, result.heard, result.duration)
    return result
