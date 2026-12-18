import gc
import subprocess
import sys
import wave
from pathlib import Path

import julius
import numpy as np
import static_ffmpeg
import torch
import torch.nn.functional as F
from demucs.apply import BagOfModels
from demucs.audio import prevent_clip
from demucs.pretrained import get_model
from tqdm import tqdm


def _select_device() -> str:
    """Returns 'cuda' when a CUDA GPU is available, otherwise 'cpu'."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_stereo_float32(audio_path: Path, target_sr: int) -> torch.Tensor:
    """
    Loads audio into a [2, T] float32 CPU tensor at `target_sr`.
    Fast-paths PCM16 stereo WAV via stdlib `wave`, falling back to ffmpeg.
    """
    try:
        with wave.open(str(audio_path), "rb") as wf:
            if wf.getsampwidth() == 2 and wf.getframerate() == target_sr and wf.getnchannels() in (1, 2):
                channels = wf.getnchannels()
                raw = wf.readframes(wf.getnframes())
                pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
                if channels == 1:
                    stereo = np.stack([pcm, pcm], axis=0)
                else:
                    stereo = pcm.reshape(-1, 2).T.copy()
                return torch.from_numpy(stereo)
    except wave.Error:
        pass

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(audio_path),
        "-f", "f32le", "-ar", str(target_sr), "-ac", "2",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True, check=True)
    stereo = np.frombuffer(res.stdout, dtype=np.float32).reshape(-1, 2).T.copy()
    return torch.from_numpy(stereo)


def _save_pcm16_wav(tensor: torch.Tensor, path: Path, samplerate: int) -> None:
    """Saves a [C, T] float32 tensor as a 16-bit PCM WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = prevent_clip(tensor, mode="rescale")
    pcm = (clipped.clamp(-1.0, 1.0).t().contiguous().cpu().numpy() * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(tensor.shape[0])
        wf.setsampwidth(2)
        wf.setframerate(samplerate)
        wf.writeframes(pcm.tobytes())


def _separate_single_model_cuda(
    model: torch.nn.Module,
    norm_wav: torch.Tensor,
    vocals_idx: int,
    overlap: float = 0.15,
    initial_batch_size: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs batched FP16 Demucs inference on CUDA with overlap-add windowing,
    accumulating only vocals and non-vocals stems in CPU RAM.
    Automatically reduces batch size on CUDA OOM.
    """
    seg_len = int(model.segment * model.samplerate)
    stride = int((1.0 - overlap) * seg_len)
    total_len = norm_wav.shape[-1]
    offsets = list(range(0, total_len, stride))

    non_vocal_indices = [idx for idx in range(len(model.sources)) if idx != vocals_idx]

    batch_size = initial_batch_size
    while True:
        vocals_out = torch.zeros(2, total_len, dtype=torch.float32)
        bg_out = torch.zeros(2, total_len, dtype=torch.float32)
        sum_w = torch.zeros(total_len, dtype=torch.float32)

        weight = torch.cat([
            torch.arange(1, seg_len // 2 + 1, dtype=torch.float32),
            torch.arange(seg_len - seg_len // 2, 0, -1, dtype=torch.float32),
        ])
        weight = weight / weight.max()

        try:
            model = model.to("cuda").eval()
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                for i in tqdm(
                    range(0, len(offsets), batch_size),
                    desc="Separating stems (CUDA FP16)",
                    unit="batch",
                ):
                    batch_offsets = offsets[i : i + batch_size]
                    batch_chunks = []
                    for off in batch_offsets:
                        chunk = norm_wav[:, off : off + seg_len]
                        if chunk.shape[-1] < seg_len:
                            chunk = F.pad(chunk, (0, seg_len - chunk.shape[-1]))
                        batch_chunks.append(chunk)

                    gpu_in = torch.stack(batch_chunks).to("cuda", non_blocking=True)
                    gpu_out = model(gpu_in).float()
                    b_vocals = gpu_out[:, vocals_idx].cpu()
                    b_bg = gpu_out[:, non_vocal_indices].sum(dim=1).cpu()

                    for j, off in enumerate(batch_offsets):
                        valid = min(seg_len, total_len - off)
                        w_slice = weight[:valid]
                        vocals_out[:, off : off + valid] += b_vocals[j, :, :valid] * w_slice
                        bg_out[:, off : off + valid] += b_bg[j, :, :valid] * w_slice
                        sum_w[off : off + valid] += w_slice

            vocals_out /= sum_w
            bg_out /= sum_w
            return vocals_out, bg_out
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_size <= 1:
                raise
            batch_size = max(1, batch_size // 2)
            print(f"      -> Demucs CUDA OOM; retrying with batch_size={batch_size}")


def _resample_vocals_16k_mono(vocals: torch.Tensor, src_sr: int, device: str) -> torch.Tensor:
    """Downmixes vocals to mono and resamples to 16kHz using GPU when available."""
    mono = vocals.mean(dim=0, keepdim=True)
    if device == "cuda":
        try:
            # Process in 5-minute chunks so even very long tracks fit comfortably in 4GB VRAM
            chunk_samples = src_sr * 300
            parts = []
            with torch.inference_mode():
                for start in range(0, mono.shape[-1], chunk_samples):
                    seg = mono[:, start : start + chunk_samples].to("cuda")
                    parts.append(julius.resample_frac(seg, src_sr, 16000).cpu())
            return torch.cat(parts, dim=-1)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    return julius.resample_frac(mono, src_sr, 16000)


def _fallback_demucs_cli(
    audio_path: Path,
    separated_root: Path,
    vocals_16k_path: Path,
    model_name: str,
) -> tuple[Path, Path]:
    """Subprocess fallback using `demucs.separate` CLI if direct CUDA separation fails."""
    cpu_cmd = [
        sys.executable,
        "-m",
        "demucs.separate",
        "--two-stems=vocals",
        "-n", model_name,
        "-d", "cpu",
        "-o", str(separated_root),
        str(audio_path),
    ]
    subprocess.run(cpu_cmd, check=True)

    stem_dir = separated_root / model_name / audio_path.stem
    vocals_path = stem_dir / "vocals.wav"
    no_vocals_path = stem_dir / "no_vocals.wav"
    if not vocals_path.is_file() or not no_vocals_path.is_file():
        raise FileNotFoundError(f"Expected Demucs stems not found in {stem_dir}")

    resample_cmd = [
        "ffmpeg", "-y", "-i", str(vocals_path),
        "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        str(vocals_16k_path),
    ]
    subprocess.run(resample_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return vocals_16k_path, no_vocals_path


def separate_vocals_and_background(
    audio_path: Path,
    work_dir: Path,
    model_name: str = "htdemucs",
) -> tuple[Path, Path]:
    """
    Separates source audio into isolated vocals and background stems using Demucs
    (`htdemucs`) with batched FP16 CUDA inference when available.
    Saves `vocals_16k.wav` (16kHz mono) for Whisper and `no_vocals.wav` (44.1kHz stereo)
    for final remixing.
    """
    static_ffmpeg.add_paths()
    work_dir.mkdir(parents=True, exist_ok=True)
    separated_root = work_dir / "demucs_output"
    stem_dir = separated_root / model_name / audio_path.stem
    vocals_path = stem_dir / "vocals.wav"
    no_vocals_path = stem_dir / "no_vocals.wav"
    vocals_16k_path = work_dir / "vocals_16k.wav"

    if vocals_16k_path.exists():
        vocals_16k_path.unlink()

    device = _select_device()
    if device != "cuda":
        return _fallback_demucs_cli(audio_path, separated_root, vocals_16k_path, model_name)

    try:
        bag_or_model = get_model(model_name)
        models = list(bag_or_model.models) if isinstance(bag_or_model, BagOfModels) else [bag_or_model]
        weights = bag_or_model.weights if isinstance(bag_or_model, BagOfModels) else None
        samplerate = bag_or_model.samplerate
        sources = bag_or_model.sources
        vocals_idx = sources.index("vocals")

        wav = _load_stereo_float32(audio_path, samplerate)
        ref = wav.mean(0)
        mean = ref.mean()
        std = ref.std() + 1e-8
        norm_wav = (wav - mean) / std
        del wav, ref

        vocals_accum = torch.zeros_like(norm_wav)
        bg_accum = torch.zeros_like(norm_wav)
        v_weight_total = 0.0
        bg_weight_total = 0.0

        for m_idx, sub_model in enumerate(models):
            v_est, bg_est = _separate_single_model_cuda(sub_model, norm_wav, vocals_idx)
            sub_model.to("cpu")
            if weights is not None:
                vw = weights[m_idx][vocals_idx]
                bgw = sum(w for k, w in enumerate(weights[m_idx]) if k != vocals_idx) / max(1, len(sources) - 1)
            else:
                vw, bgw = 1.0, 1.0
            vocals_accum += v_est * vw
            bg_accum += bg_est * bgw
            v_weight_total += vw
            bg_weight_total += bgw
            del v_est, bg_est

        del norm_wav, bag_or_model, models
        gc.collect()
        torch.cuda.empty_cache()

        vocals = (vocals_accum / v_weight_total) * std + mean
        no_vocals = (bg_accum / bg_weight_total) * std + mean * (len(sources) - 1)
        del vocals_accum, bg_accum

        _save_pcm16_wav(vocals, vocals_path, samplerate)
        _save_pcm16_wav(no_vocals, no_vocals_path, samplerate)
        del no_vocals

        vocals_16k = _resample_vocals_16k_mono(vocals, samplerate, device)
        del vocals
        _save_pcm16_wav(vocals_16k, vocals_16k_path, 16000)
        del vocals_16k
        torch.cuda.empty_cache()
        return vocals_16k_path, no_vocals_path
    except Exception as exc:
        print(f"      -> CUDA Demucs failed ({exc}); falling back to CPU CLI...")
        gc.collect()
        torch.cuda.empty_cache()
        return _fallback_demucs_cli(audio_path, separated_root, vocals_16k_path, model_name)
