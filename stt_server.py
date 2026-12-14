"""Speech to text on the Spark: Whisper on CPU behind an OpenAI-style endpoint.

    POST /v1/audio/transcriptions   (multipart: file, optional language)
    GET  /health

Runs on CPU because the GPU's memory is taken by the chat model: on the
Spark's shared memory a second CUDA process could not even start
(2026-12-14). Started in a container from the image the chat model already
uses, which has torch, transformers and ffmpeg in it.

The model is Kotib/uzbek_stt_v1, Whisper medium tuned on Uzbek. Plain
whisper-large-v3-turbo, tried first (2026-12-14), does not know Uzbek: on a
real voice message it scored the language uz 0.0 / ru 0.47 / en 0.53 and wrote
"Salam, no lablan banshe, you can see the next day of the day." for "salom.
nimalar bilan bandsiz? sizda qanday mahsulotlar bor? ayta olasizmi?".

The language is STT_LANGUAGE unless the request names one. Set it to "" to
let the model choose among LANGUAGES by its own scores, which only makes
sense for a model that knows all of them.
"""

import io
import os
import time

import librosa
import torch
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from transformers import WhisperForConditionalGeneration, WhisperProcessor

MODEL = os.getenv("STT_MODEL", "Kotib/uzbek_stt_v1")
DEFAULT_LANGUAGE = os.getenv("STT_LANGUAGE", "uz")
API_KEY = os.getenv("STT_API_KEY", "")
LANGUAGES = ("uz", "ru", "en")
SAMPLE_RATE = 16_000
CHUNK_SECONDS = 30  # Whisper's window

torch.set_num_threads(int(os.getenv("STT_THREADS", "16")))
processor = WhisperProcessor.from_pretrained(MODEL)
model = WhisperForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float32).eval()
LANGUAGE_TOKENS = {
    code: processor.tokenizer.convert_tokens_to_ids(f"<|{code}|>") for code in LANGUAGES
}

app = FastAPI()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": MODEL}


def language_scores(features: torch.Tensor) -> dict[str, float]:
    """How likely each of LANGUAGES is, as shares that add up to 1."""
    start = torch.tensor([[model.generation_config.decoder_start_token_id]])
    logits = model(features, decoder_input_ids=start).logits[0, -1]
    shares = torch.softmax(logits[list(LANGUAGE_TOKENS.values())], dim=0)
    return {code: round(share.item(), 3) for code, share in zip(LANGUAGE_TOKENS, shares)}


@app.post("/v1/audio/transcriptions")
@torch.inference_mode()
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

    step = CHUNK_SECONDS * SAMPLE_RATE
    texts = []
    scores: dict[str, float] = {}
    for offset in range(0, max(len(audio), 1), step):
        features = processor(
            audio[offset : offset + step], sampling_rate=SAMPLE_RATE, return_tensors="pt"
        ).input_features
        if language not in LANGUAGES:
            language = DEFAULT_LANGUAGE
        if language not in LANGUAGES:
            # A second pass through the encoder, so only when nobody named a language.
            scores = language_scores(features)
            language = max(scores, key=scores.get)
        ids = model.generate(features, language=language, task="transcribe", max_new_tokens=440)
        texts.append(processor.batch_decode(ids, skip_special_tokens=True)[0].strip())

    return {
        "text": " ".join(part for part in texts if part),
        "language": language,
        "language_scores": scores,
        "duration": round(len(audio) / SAMPLE_RATE, 2),
        "processing_seconds": round(time.perf_counter() - started, 2),
    }
