import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import os
import subprocess
import wave
from pathlib import Path

import edge_tts
import numpy as np
import torch
from tqdm import tqdm


SAMPLE_RATE = 24000


def _get_duration_sec(media_path: Path) -> float:
    """Returns exact media duration in seconds using ffprobe (fast WAV header fast-path)."""
    if media_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(media_path), "rb") as wf:
                return wf.getnframes() / float(wf.getframerate())
        except wave.Error:
            pass

    cmd = [
        "ffprobe",
        "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(media_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


async def _generate_tts_clip(
    text: str,
    voice: str,
    out_mp3: Path,
    semaphore: asyncio.Semaphore,
    retries: int = 3,
) -> None:
    """Generates a single TTS audio clip using Edge-TTS with bounded concurrency and retries."""
    async with semaphore:
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                communicate = edge_tts.Communicate(text, voice)
                await communicate.save(str(out_mp3))
                return
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < retries:
                    await asyncio.sleep(0.5 * (2 ** attempt))
        assert last_exc is not None
        raise last_exc


def _decode_and_fit_clip(args: tuple[int, Path, float]) -> tuple[int, np.ndarray]:
    """
    Decodes an MP3 clip to 24kHz mono float32 PCM and applies ffmpeg `atempo`
    (capped at 1.30x) if it exceeds `target_duration_sec`.
    """
    idx, raw_mp3, target_duration_sec = args

    decode_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(raw_mp3),
        "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1",
        "pipe:1",
    ]
    raw_res = subprocess.run(decode_cmd, capture_output=True, check=True)
    pcm = np.frombuffer(raw_res.stdout, dtype=np.float32)

    actual_duration_sec = len(pcm) / float(SAMPLE_RATE)
    if target_duration_sec > 0.2 and actual_duration_sec > target_duration_sec:
        speed_factor = min(actual_duration_sec / target_duration_sec, 1.30)
        fit_cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", str(raw_mp3),
            "-filter:a", f"atempo={speed_factor:.3f}",
            "-f", "f32le", "-ar", str(SAMPLE_RATE), "-ac", "1",
            "pipe:1",
        ]
        fit_res = subprocess.run(fit_cmd, capture_output=True, check=True)
        pcm = np.frombuffer(fit_res.stdout, dtype=np.float32)

    return idx, pcm.copy()


def _assemble_track_on_device(
    clips: list[tuple[int, np.ndarray]],
    total_duration_sec: float,
    out_wav: Path,
) -> Path:
    """
    Assembles all time-aligned TTS clips onto a single 24kHz mono WAV track
    using CUDA PyTorch tensor accumulation when available (with CPU fallback).
    """
    total_samples = max(1, int(round(total_duration_sec * SAMPLE_RATE)))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    try:
        mix = torch.zeros(total_samples, dtype=torch.float32, device=device)
        for start_sample, pcm in clips:
            if pcm.size == 0 or start_sample >= total_samples:
                continue
            start = max(0, start_sample)
            avail = min(pcm.size, total_samples - start)
            if avail <= 0:
                continue
            clip_t = torch.from_numpy(pcm[:avail]).to(device, non_blocking=True)
            mix[start : start + avail] += clip_t
        pcm_int16 = (mix.clamp(-1.0, 1.0) * 32767.0).short().cpu().numpy()
        del mix
        if device == "cuda":
            torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        mix_np = np.zeros(total_samples, dtype=np.float32)
        for start_sample, pcm in clips:
            if pcm.size == 0 or start_sample >= total_samples:
                continue
            start = max(0, start_sample)
            avail = min(pcm.size, total_samples - start)
            if avail > 0:
                mix_np[start : start + avail] += pcm[:avail]
        pcm_int16 = (np.clip(mix_np, -1.0, 1.0) * 32767.0).astype(np.int16)

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_int16.tobytes())

    return out_wav


async def _build_dubbed_track_async(
    segments: list[dict],
    total_duration_sec: float,
    work_dir: Path,
    default_voice: str,
    voice_map: dict[str, str] | None = None,
) -> Path:
    clips_dir = work_dir / "tts_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    semaphore = asyncio.Semaphore(12)
    tts_tasks: list[asyncio.Task[None]] = []
    clip_specs: list[tuple[int, Path, float, int]] = []

    for idx, seg in enumerate(segments):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        raw_mp3 = clips_dir / f"seg_{idx:04d}_raw.mp3"
        seg_gender = seg.get("gender")
        seg_voice = (
            voice_map.get(seg_gender, default_voice)
            if voice_map and seg_gender
            else default_voice
        )
        target_window_sec = float(seg["end"]) - float(seg["start"])
        start_sample = int(round(float(seg["start"]) * SAMPLE_RATE))

        tts_tasks.append(asyncio.create_task(_generate_tts_clip(text, seg_voice, raw_mp3, semaphore)))
        clip_specs.append((idx, raw_mp3, target_window_sec, start_sample))

    pbar = tqdm(total=len(tts_tasks), desc="Synthesizing TTS (concurrent)", unit="seg")
    for coro in asyncio.as_completed(tts_tasks):
        await coro
        pbar.update(1)
    pbar.close()

    decode_inputs = [(idx, raw_mp3, target_dur) for idx, raw_mp3, target_dur, _ in clip_specs]
    start_sample_by_idx = {idx: start_sample for idx, _, _, start_sample in clip_specs}

    workers = min(12, max(2, os.cpu_count() or 4))
    aligned_clips: list[tuple[int, np.ndarray]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, pcm in tqdm(
            pool.map(_decode_and_fit_clip, decode_inputs),
            total=len(decode_inputs),
            desc="Time-aligning TTS clips",
            unit="seg",
        ):
            aligned_clips.append((start_sample_by_idx[idx], pcm))

    final_dub_wav = work_dir / "dubbed_audio.wav"
    return _assemble_track_on_device(aligned_clips, total_duration_sec, final_dub_wav)


def synthesize_dubbed_audio(
    segments: list[dict],
    source_audio_path: Path,
    work_dir: Path,
    voice: str = "en-US-AndrewNeural",
    voice_map: dict[str, str] | None = None,
) -> Path:
    """
    Synthesizes a dubbed audio track from translated segments concurrently,
    aligns each clip to its original timestamp on GPU, and returns the final WAV path.
    """
    total_duration_sec = _get_duration_sec(source_audio_path)
    return asyncio.run(
        _build_dubbed_track_async(segments, total_duration_sec, work_dir, voice, voice_map)
    )
