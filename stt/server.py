"""Speech to text: tinyasr on CPU behind an OpenAI-style endpoint.

    POST /v1/audio/transcriptions   (multipart: file, optional language)
    GET  /health

tinyasr (https://github.com/dkaraush/tinyasr, GPL-3.0) is a Rust library that
runs small Zipformer models. Its Uzbek model is 33 MB and wrote down a
7-second voice message in 0.05 seconds on 4 cores, with the same words as the
Whisper medium model this server ran before, which needed 9 seconds on 16
(2026-12-14, four recordings).

The library is built once as a shared object and loaded here:

    cargo rustc --release --features c-api --crate-type cdylib

    TINYASR_LIB      the built libtinyasr.so
    TINYASR_MODELS   the folder with <model>.tzf.gz and silero_vad.onnx.gz
    STT_MODEL        the model file's name without .tzf.gz
    STT_LANGUAGE     the model's own language codes, comma-separated. With
                     several the pass runs in each and the surest wins.

The Uzbek model writes Latin, Cyrillic or Latin with Russian words. Left to
choose it wrote two of four Uzbek recordings in Cyrillic, so the default names
the two Latin ones.
"""

import ctypes
import gzip
import io
import json
import os
import time
from ctypes import POINTER, c_char_p, c_float, c_size_t, c_uint32, c_void_p
from pathlib import Path

import librosa
import numpy as np
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile

LIB = os.getenv("TINYASR_LIB", "/app/libtinyasr.so")
MODELS = Path(os.getenv("TINYASR_MODELS", "/app/models"))
MODEL = os.getenv("STT_MODEL", "uz")
DEFAULT_LANGUAGE = os.getenv("STT_LANGUAGE", "uz-Latn,uz-Latin-Russian")
API_KEY = os.getenv("STT_API_KEY", "")
THREADS = int(os.getenv("STT_THREADS", "4"))
SAMPLE_RATE = 16_000
# Letters the Uzbek model sometimes borrows from Turkish: "tuşdim" for "tushdim",
# "qança" for "qancha".
FOREIGN_LETTERS = str.maketrans({"ş": "sh", "Ş": "Sh", "ç": "ch", "Ç": "Ch"})

lib = ctypes.CDLL(LIB)
lib.tinyasr_load.restype = c_void_p
lib.tinyasr_load.argtypes = [c_char_p, c_size_t, c_char_p, c_size_t, c_char_p, c_size_t]
lib.tinyasr_set_threads.argtypes = [c_void_p, c_uint32]
lib.tinyasr_lang_count.restype = c_uint32
lib.tinyasr_lang_count.argtypes = [c_void_p]
lib.tinyasr_lang.restype = c_char_p
lib.tinyasr_lang.argtypes = [c_void_p, c_uint32]
lib.tinyasr_file_new.restype = c_void_p
lib.tinyasr_file_new.argtypes = [c_void_p, POINTER(c_float), c_size_t, c_char_p, c_uint32]
lib.tinyasr_file_next.restype = c_char_p
lib.tinyasr_file_next.argtypes = [c_void_p]
lib.tinyasr_file_lang.restype = c_char_p
lib.tinyasr_file_lang.argtypes = [c_void_p]
lib.tinyasr_file_free.argtypes = [c_void_p]


def load_models() -> int:
    recognizer = gzip.decompress((MODELS / f"{MODEL}.tzf.gz").read_bytes())
    voice_detector = gzip.decompress((MODELS / "silero_vad.onnx.gz").read_bytes())
    reason = ctypes.create_string_buffer(512)
    loaded = lib.tinyasr_load(
        recognizer, len(recognizer), voice_detector, len(voice_detector), reason, len(reason)
    )
    if not loaded:
        raise RuntimeError(f"tinyasr could not load {MODEL}: {reason.value.decode()}")
    lib.tinyasr_set_threads(loaded, THREADS)
    return loaded


# One set of models serves every request; each request reads its own file object.
models = load_models()
LANGUAGES = [lib.tinyasr_lang(models, i).decode() for i in range(lib.tinyasr_lang_count(models))]

app = FastAPI()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": f"tinyasr/{MODEL}", "languages": LANGUAGES}


def recognize(audio: np.ndarray, languages: str) -> tuple[str, str]:
    """The words in 16 kHz mono sound, and the language code they were written in."""
    samples = np.ascontiguousarray(audio, dtype=np.float32)
    recording = lib.tinyasr_file_new(
        models, samples.ctypes.data_as(POINTER(c_float)), len(samples), languages.encode(), 0
    )
    try:
        words = []
        # A long recording comes back piece by piece, a silent one as no piece at all.
        while (piece := lib.tinyasr_file_next(recording)) is not None:
            words.extend(word["text"] for word in json.loads(piece))
        language = (lib.tinyasr_file_lang(recording) or b"").decode()
    finally:
        lib.tinyasr_file_free(recording)
    return " ".join(words).translate(FOREIGN_LETTERS).strip(), language


@app.post("/v1/audio/transcriptions")
def transcribe(
    file: UploadFile = File(...),
    language: str = Form(""),
    model_name: str = Form("", alias="model"),
    authorization: str = Header(""),
) -> dict:
    if API_KEY and authorization != f"Bearer {API_KEY}":
        raise HTTPException(status_code=401, detail="Unauthorized")
    started = time.perf_counter()
    try:
        audio, _ = librosa.load(io.BytesIO(file.file.read()), sr=SAMPLE_RATE, mono=True)
    except Exception as error:
        raise HTTPException(status_code=400, detail=f"cannot read audio: {error}") from error

    # A code the model lacks is ignored by the library, which would then choose
    # among all of them, Cyrillic included.
    asked = [code for code in language.split(",") if code in LANGUAGES]
    text, written_in = recognize(audio, ",".join(asked) or DEFAULT_LANGUAGE)
    return {
        "text": text,
        "language": written_in,
        "duration": round(len(audio) / SAMPLE_RATE, 2),
        "processing_seconds": round(time.perf_counter() - started, 2),
    }
