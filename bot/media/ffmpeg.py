"""ffmpeg and ffprobe as their own processes, so the bot keeps serving other chats."""

import asyncio

TIMEOUT_SECONDS = 60


def fit(pixels: int) -> str:
    """The filter that shrinks a picture until its longer side is ``pixels``; never enlarges."""
    return (
        f"scale=w='if(gt(iw,ih),min({pixels},iw),-2)':h='if(gt(iw,ih),-2,min({pixels},ih))'"
    )


async def run(*command: str, stdin: bytes | None = None) -> tuple[bytes, str]:
    """Run a command; its output and what it wrote to stderr. Raises when it fails."""
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.PIPE if stdin is not None else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(process.communicate(stdin), TIMEOUT_SECONDS)
    except TimeoutError:
        process.kill()
        raise
    notes = err.decode(errors="replace")
    if process.returncode:
        raise RuntimeError(f"{command[0]} failed: {notes[-300:]}")
    return out, notes
