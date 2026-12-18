import gc
import os
import site
import sys
import wave
from pathlib import Path

import ctranslate2
from deep_translator import GoogleTranslator
from faster_whisper import BatchedInferencePipeline, WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps
import numpy as np
import torch
from tqdm import tqdm


_DLL_HANDLES: list[object] = []


def _register_nvidia_dlls() -> None:
    """Adds pip-installed NVIDIA CUDA DLL directories on Windows so CTranslate2 finds them."""
    if sys.platform != "win32":
        return

    search_roots = [Path(sys.prefix) / "Lib" / "site-packages"]
    search_roots.extend(Path(p) for p in site.getsitepackages())

    seen: set[Path] = set()
    for root in search_roots:
        for candidate in (root / "torch" / "lib", *list((root / "nvidia").glob("*/bin"))):
            resolved = candidate.resolve()
            if resolved in seen or not resolved.is_dir():
                continue
            seen.add(resolved)
            _DLL_HANDLES.append(os.add_dll_directory(str(resolved)))
            os.environ["PATH"] = f"{resolved}{os.pathsep}{os.environ.get('PATH', '')}"


def _load_wav_as_float32(audio_path: Path) -> np.ndarray:
    """
    Reads a 16kHz mono 16-bit PCM WAV directly using Python's built-in wave module,
    completely bypassing PyAV (av).
    """
    with wave.open(str(audio_path), "rb") as wf:
        frames = wf.readframes(wf.getnframes())
    audio_int16 = np.frombuffer(frames, dtype=np.int16)
    return audio_int16.astype(np.float32) / 32768.0


def _run_faster_whisper_batched(
    audio_array: np.ndarray,
    model_size: str,
    whisper_task: str,
    device: str,
    compute_type: str,
    batch_size: int = 8,
) -> tuple[list[tuple[float, float, str]], str]:
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    try:
        if device == "cuda":
            batched = BatchedInferencePipeline(model=model)
            bs = batch_size
            while True:
                try:
                    segments_generator, info = batched.transcribe(
                        audio_array,
                        task=whisper_task,
                        batch_size=bs,
                        vad_filter=True,
                        vad_parameters={"min_silence_duration_ms": 500},
                    )
                    raw_segments = [
                        (float(seg.start), float(seg.end), seg.text.strip())
                        for seg in segments_generator
                        if seg.text.strip()
                    ]
                    return raw_segments, info.language
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and bs > 1:
                        bs = max(1, bs // 2)
                        continue
                    raise

        segments_generator, info = model.transcribe(
            audio_array,
            task=whisper_task,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )
        raw_segments = [
            (float(seg.start), float(seg.end), seg.text.strip())
            for seg in segments_generator
            if seg.text.strip()
        ]
        return raw_segments, info.language
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _merge_vad_windows(
    speech_ts: list[dict],
    max_window_samples: int = 30 * 16000,
) -> list[tuple[int, int]]:
    """Groups adjacent Silero VAD speech intervals into <=30s audio windows."""
    if not speech_ts:
        return []

    windows: list[tuple[int, int]] = []
    cur_start = int(speech_ts[0]["start"])
    cur_end = int(speech_ts[0]["end"])

    for item in speech_ts[1:]:
        s = int(item["start"])
        e = int(item["end"])
        if e - cur_start <= max_window_samples:
            cur_end = max(cur_end, e)
        else:
            windows.append((cur_start, cur_end))
            cur_start, cur_end = s, e

    windows.append((cur_start, cur_end))
    return windows


def _run_pytorch_whisper_cuda(
    audio_array: np.ndarray,
    model_size: str,
    whisper_task: str,
) -> tuple[list[tuple[float, float, str]], str]:
    """
    Runs Whisper on PyTorch CUDA (FP16) over Silero-VAD speech windows.
    Used when CTranslate2 CUDA libraries (e.g. cublas64_12.dll) are unavailable.
    """
    import whisper

    speech_ts = get_speech_timestamps(
        audio_array,
        VadOptions(min_silence_duration_ms=500),
        sampling_rate=16000,
    )
    windows = _merge_vad_windows(speech_ts)
    if not windows:
        return [], "en"

    model = whisper.load_model(model_size, device="cuda")
    raw_segments: list[tuple[float, float, str]] = []
    detected_lang: str | None = None

    try:
        for s_sample, e_sample in tqdm(windows, desc="Transcribing speech (PyTorch CUDA FP16)", unit="win"):
            chunk = audio_array[s_sample:e_sample]
            if chunk.size < 1600:
                continue
            result = model.transcribe(
                chunk,
                task=whisper_task,
                language=detected_lang,
                fp16=True,
                verbose=False,
            )
            if detected_lang is None:
                detected_lang = result.get("language", "en")
            offset_sec = s_sample / 16000.0
            for seg in result.get("segments", []):
                text = (seg.get("text") or "").strip()
                if text:
                    raw_segments.append((
                        offset_sec + float(seg["start"]),
                        offset_sec + float(seg["end"]),
                        text,
                    ))
        return raw_segments, detected_lang or "en"
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()


def _translate_with_retry(translator: GoogleTranslator, text: str, retries: int = 4) -> str:
    import time

    for attempt in range(retries):
        try:
            res = translator.translate(text)
            return res if res is not None else text
        except Exception:
            if attempt + 1 >= retries:
                raise
            time.sleep(1.0 * (2 ** attempt))
    return text


def _translate_segments_concurrent(
    raw_segments: list[tuple[float, float, str]],
    target_lang: str,
    max_chars: int = 3800,
) -> list[str]:
    """
    Packs segments into ~3800-character multi-segment payloads separated by `|||`,
    keeping Google Translate request rate safely below 5 req/s while cutting HTTP calls ~25x.
    """
    import time

    texts = [text for _, _, text in raw_segments]
    chunks: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0
    sep = "\n|||\n"

    for t in texts:
        add_len = len(t) + (len(sep) if cur else 0)
        if cur and cur_len + add_len > max_chars:
            chunks.append(cur)
            cur = [t]
            cur_len = len(t)
        else:
            cur.append(t)
            cur_len += add_len
    if cur:
        chunks.append(cur)

    translator = GoogleTranslator(source="auto", target=target_lang)
    translated_all: list[str] = []

    for chunk in tqdm(chunks, desc="Translating segments (batched)", unit="batch"):
        if len(chunk) == 1:
            translated_all.append(_translate_with_retry(translator, chunk[0]))
            time.sleep(0.25)
            continue

        joined = sep.join(chunk)
        translated_joined = _translate_with_retry(translator, joined)
        parts = [p.strip() for p in translated_joined.split("|||")]
        if len(parts) == len(chunk):
            translated_all.extend(parts)
            time.sleep(0.25)
            continue

        # Fallback to individual paced requests only if delimiter count changed
        for item in chunk:
            translated_all.append(_translate_with_retry(translator, item))
            time.sleep(0.25)

    return translated_all


def transcribe_and_translate(
    audio_path: Path,
    model_size: str = "medium",
    target_lang: str = "en",
) -> tuple[list[dict], str]:
    """
    Transcribes source audio and translates segments into 'en', 'hi', or 'mr'.
    Runs on CUDA GPU via batched faster-whisper or PyTorch Whisper FP16,
    falling back to CPU only when CUDA is unavailable.
    """
    _register_nvidia_dlls()

    audio_array = _load_wav_as_float32(audio_path)
    whisper_task = "translate" if target_lang == "en" else "transcribe"

    raw_segments: list[tuple[float, float, str]] | None = None
    detected_lang = "en"

    if ctranslate2.get_cuda_device_count() > 0:
        try:
            raw_segments, detected_lang = _run_faster_whisper_batched(
                audio_array, model_size, whisper_task, "cuda", "int8_float16"
            )
        except RuntimeError as exc:
            print(f"      -> CTranslate2 CUDA unavailable ({exc}); switching to PyTorch CUDA FP16 Whisper...")

    if raw_segments is None and torch.cuda.is_available():
        try:
            raw_segments, detected_lang = _run_pytorch_whisper_cuda(
                audio_array, model_size, whisper_task
            )
        except Exception as exc:
            print(f"      -> PyTorch CUDA Whisper failed ({exc}); falling back to CPU...")

    if raw_segments is None:
        raw_segments, detected_lang = _run_faster_whisper_batched(
            audio_array, model_size, whisper_task, "cpu", "int8"
        )

    if target_lang != "en" and detected_lang != target_lang and raw_segments:
        translated_texts = _translate_segments_concurrent(raw_segments, target_lang)
    else:
        translated_texts = [text for _, _, text in raw_segments]

    segments = [
        {"start": start, "end": end, "text": text}
        for (start, end, _), text in zip(raw_segments, translated_texts)
    ]
    return segments, detected_lang
