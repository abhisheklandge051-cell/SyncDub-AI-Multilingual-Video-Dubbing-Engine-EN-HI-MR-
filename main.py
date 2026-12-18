import argparse
import os
import shutil
import sys
import time
from pathlib import Path
import static_ffmpeg

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

# Inject bundled ffmpeg and ffprobe binaries into PATH for this process
static_ffmpeg.add_paths()

from downloader import (
    CookieAuthRequiredError,
    CookieExtractionError,
    download_and_extract,
)
from separator import separate_vocals_and_background
from transcriber import transcribe_and_translate
from synthesizer import synthesize_dubbed_audio
from lipsync import lipsync_video
from merger import merge_video_and_audio

LANGUAGE_VOICES = {
    "en": "en-US-AndrewNeural",
    "hi": "hi-IN-MadhurNeural",
    "mr": "mr-IN-ManoharNeural",
}

LANGUAGE_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "mr": "Marathi",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Automated YouTube Video Dubbing Pipeline (Any Language -> EN / HI / MR)"
    )
    parser.add_argument(
        "url",
        nargs="?",
        help="YouTube video URL to dub",
    )
    parser.add_argument(
        "-l", "--lang",
        choices=["en", "hi", "mr"],
        help="Target dubbing language: en (English), hi (Hindi), or mr (Marathi)",
    )
    parser.add_argument(
        "-o", "--output",
        default=None,
        help="Output path for the final dubbed MP4 video (default: unique output/dubbed_<lang>_<timestamp>.mp4)",
    )
    parser.add_argument(
        "-m", "--model",
        default="medium",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Whisper model size (default: medium)",
    )
    parser.add_argument(
        "-v", "--voice",
        default=None,
        help="Optional Edge-TTS voice override (auto-selected by language if omitted)",
    )
    parser.add_argument(
        "--cookies",
        default=None,
        help="Optional Netscape cookies.txt file for authenticated YouTube downloads",
    )
    parser.add_argument(
        "--cookies-from-browser",
        default=None,
        help=(
            "Optional browser to load YouTube cookies from "
            "(e.g. firefox, chrome, edge, brave; supports yt-dlp BROWSER[:PROFILE] syntax)"
        ),
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="Keep intermediate downloaded files and TTS clips",
    )
    return parser.parse_args()


def _resolve_cookie_sources(args: argparse.Namespace) -> tuple[str | None, str | None]:
    cookie_file = args.cookies.strip().strip("\"'") if args.cookies else None
    cookies_from_browser = (
        args.cookies_from_browser.strip() if args.cookies_from_browser else None
    )

    if not cookie_file and not cookies_from_browser:
        default_cookies = Path("cookies.txt")
        if default_cookies.is_file():
            cookie_file = str(default_cookies)
            print(f"      -> Using detected {default_cookies}")

    return cookie_file, cookies_from_browser


def _download_with_cookie_retry(
    url: str,
    work_dir: Path,
    cookie_file: str | None,
    cookies_from_browser: str | None,
) -> tuple[Path, Path]:
    while True:
        try:
            return download_and_extract(
                url,
                work_dir,
                cookie_file=cookie_file,
                cookies_from_browser=cookies_from_browser,
            )
        except (CookieAuthRequiredError, CookieExtractionError) as exc:
            if not sys.stdin.isatty():
                raise

            print(f"\nCookie issue: {exc}")
            prompt = (
                "Enter 'firefox' or path to exported cookies.txt (or press Enter to exit): "
                if sys.platform == "win32"
                else "Enter browser name (e.g. firefox, chrome, edge) or path to cookies.txt (or press Enter to exit): "
            )
            entry = input(prompt).strip().strip("\"'")
            if not entry:
                raise

            if "main.py" in entry or "python" in entry.lower():
                raise CookieExtractionError(
                    "Detected a terminal command instead of a browser name or cookies.txt path. "
                    "Exit the prompt first (press Enter), then run the command in PowerShell."
                )

            candidate = Path(entry).expanduser()
            if candidate.is_file() or entry.lower().endswith(".txt") or "/" in entry or "\\" in entry:
                cookie_file = entry
                cookies_from_browser = None
            else:
                cookies_from_browser = entry
                cookie_file = None


def _build_unique_output_path(requested_output: str | None, target_lang: str) -> Path:
    """
    Returns a non-existing output file path so every pipeline run writes a new file.
    """
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    if requested_output:
        candidate = Path(requested_output)
        if not candidate.exists():
            return candidate
        stem, suffix = candidate.stem, candidate.suffix or ".mp4"
        parent = candidate.parent
        numbered = parent / f"{stem}_{timestamp}{suffix}"
    else:
        parent = Path("output")
        stem, suffix = f"dubbed_{target_lang}_{timestamp}", ".mp4"
        numbered = parent / f"{stem}{suffix}"

    counter = 1
    while numbered.exists():
        numbered = parent / f"{stem}_{counter}{suffix}"
        counter += 1
    return numbered


def main() -> None:
    args = parse_args()
    url = args.url or input("Enter YouTube URL: ").strip()

    if not url:
        print("Error: A valid YouTube URL is required.", file=sys.stderr)
        sys.exit(1)

    target_lang = args.lang
    if not target_lang:
        choice = input("Select target language [1: English, 2: Hindi, 3: Marathi] (default 1): ").strip()
        target_lang = {"1": "en", "2": "hi", "3": "mr"}.get(choice, "en")

    lang_name = LANGUAGE_NAMES[target_lang]
    selected_voice = args.voice or LANGUAGE_VOICES[target_lang]
    output_path = _build_unique_output_path(args.output, target_lang)

    start_time = time.time()
    work_dir = Path("temp_dub_workspace")

    try:
        print("\n[1/6] Downloading YouTube video and extracting audio...")
        cookie_file, cookies_from_browser = _resolve_cookie_sources(args)
        video_path, audio_path = _download_with_cookie_retry(
            url,
            work_dir,
            cookie_file=cookie_file,
            cookies_from_browser=cookies_from_browser,
        )
        print(f"      -> Saved video to {video_path}")

        print("\n[2/6] Separating vocals and background audio (Demucs htdemucs)...")
        vocals_16k_path, no_vocals_path = separate_vocals_and_background(audio_path, work_dir)
        print(f"      -> Isolated vocals: {vocals_16k_path} | Background: {no_vocals_path}")

        print(f"\n[3/6] Transcribing and translating speech to {lang_name} (model: {args.model})...")
        segments, detected_lang = transcribe_and_translate(
            vocals_16k_path, model_size=args.model, target_lang=target_lang
        )
        print(f"      -> Detected language: '{detected_lang}' | Extracted {len(segments)} speech segments")

        if not segments:
            print("Warning: No speech segments were detected in the video.", file=sys.stderr)
            sys.exit(1)

        print(f"\n[4/6] Synthesizing time-aligned {lang_name} speech (voice: {selected_voice})...")
        dubbed_audio_path = synthesize_dubbed_audio(
            segments, vocals_16k_path, work_dir, voice=selected_voice
        )

        print("\n[5/6] Lip-syncing video to dubbed speech (Wav2Lip)...")
        lipsynced_video_path = lipsync_video(
            video_path,
            dubbed_audio_path,
            work_dir,
            resize_factor=2,
        )
        print(f"      -> Saved lip-synced video to {lipsynced_video_path}")

        print(f"\n[6/6] Remixing dubbed {lang_name} audio with background track and lip-synced video...")
        final_file = merge_video_and_audio(
            lipsynced_video_path,
            dubbed_audio_path,
            output_path,
            background_audio_path=no_vocals_path,
        )

        elapsed = time.time() - start_time
        print(f"\nDone in {elapsed:.1f}s! Final dubbed video saved at: {final_file.resolve()}")

    except Exception as exc:
        print(f"\nPipeline failed: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if not args.keep_temp and work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
