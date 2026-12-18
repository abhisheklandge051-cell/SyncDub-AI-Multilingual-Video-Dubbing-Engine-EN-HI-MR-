import subprocess
import sys
from pathlib import Path
import static_ffmpeg


def lipsync_video(
    video_path: Path,
    dubbed_audio_path: Path,
    work_dir: Path,
    resize_factor: int = 2,
    checkpoint_path: Path | None = None,
) -> Path:
    """
    Runs Wav2Lip inference on source_video.mp4 using the voice-only dubbed_audio.wav
    track (not the mixed track) with --resize_factor 2 to keep VRAM usage low.
    Returns path to lipsynced_video.mp4.
    """
    static_ffmpeg.add_paths()
    work_dir.mkdir(parents=True, exist_ok=True)

    wav2lip_dir = Path(__file__).resolve().parent / "Wav2Lip"
    inference_script = wav2lip_dir / "inference.py"
    ckpt = (checkpoint_path or (wav2lip_dir / "checkpoints" / "wav2lip_gan.pth")).resolve()

    if not inference_script.is_file():
        raise FileNotFoundError(f"Wav2Lip inference script not found: {inference_script}")
    if not ckpt.is_file():
        raise FileNotFoundError(f"Wav2Lip checkpoint not found: {ckpt}")
    if not video_path.is_file():
        raise FileNotFoundError(f"Source video not found: {video_path}")
    if not dubbed_audio_path.is_file():
        raise FileNotFoundError(f"Dubbed audio not found: {dubbed_audio_path}")

    output_video_path = (work_dir / "lipsynced_video.mp4").resolve()
    if output_video_path.exists():
        output_video_path.unlink()

    (wav2lip_dir / "temp").mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        str(inference_script),
        "--checkpoint_path", str(ckpt),
        "--face", str(video_path.resolve()),
        "--audio", str(dubbed_audio_path.resolve()),
        "--outfile", str(output_video_path),
        "--resize_factor", str(resize_factor),
        "--no_audio",
    ]
    subprocess.run(cmd, cwd=str(wav2lip_dir), check=True)

    if not output_video_path.is_file():
        raise FileNotFoundError(
            f"Wav2Lip finished without producing output video: {output_video_path}"
        )

    return output_video_path
