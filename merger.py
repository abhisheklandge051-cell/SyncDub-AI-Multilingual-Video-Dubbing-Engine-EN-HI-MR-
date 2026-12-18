import subprocess
from pathlib import Path


def merge_video_and_audio(
    video_path: Path,
    dubbed_audio_path: Path,
    output_path: Path,
    background_audio_path: Path | None = None,
    dubbed_volume: float = 1.0,
    background_volume: float = 0.85,
) -> Path:
    """
    Layers dubbed_audio_path over background_audio_path (no_vocals.wav) when provided,
    then replaces the original audio track in video_path without re-encoding video.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if background_audio_path is not None and background_audio_path.is_file():
        filter_complex = (
            f"[1:a]volume={dubbed_volume}[dub];"
            f"[2:a]volume={background_volume}[bg];"
            "[dub][bg]amix=inputs=2:duration=first:normalize=0[aout]"
        )
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(video_path),
            "-i", str(dubbed_audio_path),
            "-i", str(background_audio_path),
            "-filter_complex", filter_complex,
            "-map", "0:v:0",
            "-map", "[aout]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(output_path),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-i", str(video_path),
            "-i", str(dubbed_audio_path),
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            str(output_path),
        ]

    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    return output_path
