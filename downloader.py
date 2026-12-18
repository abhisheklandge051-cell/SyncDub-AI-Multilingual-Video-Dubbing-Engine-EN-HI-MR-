import re
import subprocess
import sys
from pathlib import Path
import yt_dlp
from yt_dlp.cookies import (
    SUPPORTED_BROWSERS,
    SUPPORTED_KEYRINGS,
    CookieLoadError,
    YoutubeDLCookieJar,
)


class CookieAuthRequiredError(RuntimeError):
    """Raised when YouTube requires authenticated cookies to extract a video."""


class CookieExtractionError(RuntimeError):
    """Raised when loading or decrypting cookies from a file or browser fails."""


class _YdlLogCapture:
    """Captures yt-dlp log lines for cookie diagnostics while preserving console output."""

    def __init__(self) -> None:
        self.messages: list[str] = []

    def debug(self, msg: str) -> None:
        self.messages.append(msg)
        if not msg.startswith("[debug] "):
            print(msg)

    def info(self, msg: str) -> None:
        self.messages.append(msg)
        print(msg)

    def warning(self, msg: str) -> None:
        self.messages.append(msg)
        print(f"WARNING: {msg}", file=sys.stderr)

    def error(self, msg: str) -> None:
        self.messages.append(msg)
        print(msg, file=sys.stderr)


def _parse_cookies_from_browser(
    spec: str,
) -> tuple[str, str | None, str | None, str | None]:
    """
    Parses yt-dlp BROWSER[+KEYRING][:PROFILE][::CONTAINER] syntax into the
    (browser_name, profile, keyring, container) tuple expected by YoutubeDL.
    """
    mobj = re.fullmatch(
        r"""(?x)
        (?P<name>[^+:]+)
        (?:\s*\+\s*(?P<keyring>[^:]+))?
        (?:\s*:\s*(?!:)(?P<profile>.+?))?
        (?:\s*::\s*(?P<container>.+))?
        """,
        spec.strip(),
    )
    if mobj is None:
        raise ValueError(f"Invalid --cookies-from-browser value: {spec!r}")

    browser_name, keyring, profile, container = mobj.group(
        "name", "keyring", "profile", "container"
    )
    browser_name = browser_name.lower()
    if browser_name not in SUPPORTED_BROWSERS:
        supported = ", ".join(sorted(SUPPORTED_BROWSERS))
        raise ValueError(
            f"Unsupported browser {browser_name!r}. Supported browsers: {supported}"
        )

    if keyring is not None:
        keyring = keyring.upper()
        if keyring not in SUPPORTED_KEYRINGS:
            supported_kr = ", ".join(sorted(SUPPORTED_KEYRINGS))
            raise ValueError(
                f"Unsupported keyring {keyring!r}. Supported keyrings: {supported_kr}"
            )

    return browser_name, profile, keyring, container


def _prepare_cookie_file(cookie_file: str, work_dir: Path) -> str:
    """
    Validates a Netscape cookies.txt file and strips any UTF-8 BOM if present.
    """
    path = Path(cookie_file).expanduser()
    if not path.is_file():
        raise CookieExtractionError(f"Cookie file not found: {path}")

    raw_bytes = path.read_bytes()
    target_path = path
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        target_path = work_dir / "sanitized_cookies.txt"
        target_path.write_bytes(raw_bytes[len(b"\xef\xbb\xbf"):])

    jar = YoutubeDLCookieJar(str(target_path))
    try:
        jar.load()
    except Exception as exc:
        raise CookieExtractionError(
            f"Invalid Netscape cookies file ({path}): {exc}. "
            "Export cookies in Netscape format (e.g. using a browser extension) and try again."
        ) from exc

    return str(target_path)


def _classify_cookie_failure(
    exc: Exception,
    captured_logs: list[str],
    *,
    used_cookies: bool,
    browser_spec: str | None,
) -> RuntimeError | None:
    """
    Translates yt-dlp cookie/auth failures into actionable error messages.
    Returns None if the failure is unrelated to cookies or authentication.
    """
    combined = "\n".join([str(exc), *captured_logs]).lower()

    browser_db_markers = (
        "could not copy chrome cookie database",
        "failed to load cookies",
        "cookies database",
        "could not be decrypted",
        "permissionerror",
        "dpapi",
    )
    if isinstance(exc, CookieLoadError) or any(m in combined for m in browser_db_markers):
        browser_hint = (
            f"Could not read usable cookies from browser {browser_spec!r}. "
            if browser_spec
            else "Could not load cookies. "
        )
        return CookieExtractionError(
            browser_hint
            + "On Windows, Chrome/Edge lock their cookie database while running and use "
            "App-Bound encryption. Either close Chrome/Edge completely, use Firefox "
            "(--cookies-from-browser firefox), or export a Netscape cookies.txt file "
            "and pass --cookies cookies.txt."
        )

    auth_markers = (
        "sign in to confirm you",
        "not a bot",
        "use --cookies-from-browser or --cookies",
        "sign in to confirm your age",
        "login_required",
    )
    if any(m in combined for m in auth_markers):
        if used_cookies:
            return CookieAuthRequiredError(
                "YouTube rejected the provided cookies or still requested sign-in. "
                "Ensure you are signed into YouTube in that browser/cookies.txt, refresh "
                "the exported cookies.txt, or try --cookies-from-browser firefox."
            )
        return CookieAuthRequiredError(
            "YouTube requires authenticated cookies for this video ('Sign in to confirm "
            "you're not a bot'). Pass --cookies-from-browser firefox (or chrome/edge) "
            "or --cookies path/to/cookies.txt."
        )

    return None


def download_and_extract(
    url: str,
    work_dir: Path,
    cookie_file: str | None = None,
    cookies_from_browser: str | None = None,
) -> tuple[Path, Path]:
    """
    Downloads a YouTube video and extracts a 16kHz mono WAV audio track.
    Returns paths to (video_file, wav_audio_file).
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    video_path = work_dir / "source_video.mp4"
    audio_path = work_dir / "source_audio.wav"

    # Remove stale files if re-running in the same workspace
    if video_path.exists():
        video_path.unlink()
    if audio_path.exists():
        audio_path.unlink()

    log_capture = _YdlLogCapture()
    ydl_opts = {
        # Prefer <=720p MP4+M4A for container compatibility, with broad fallbacks
        "format": (
            "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/"
            "bestvideo[height<=720]+bestaudio/"
            "best[height<=720]/"
            "bestvideo+bestaudio/best"
        ),
        "outtmpl": str(video_path),
        "merge_output_format": "mp4",
        "logger": log_capture,
        "quiet": False,
        "no_warnings": False,
        "retries": 10,
        "fragment_retries": 10,
        "socket_timeout": 30,
        "continuedl": True,
        "concurrent_fragment_downloads": 8,
    }


    if cookie_file:
        ydl_opts["cookiefile"] = _prepare_cookie_file(cookie_file, work_dir)
    if cookies_from_browser:
        ydl_opts["cookiesfrombrowser"] = _parse_cookies_from_browser(cookies_from_browser)

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
    except (yt_dlp.utils.DownloadError, CookieLoadError) as exc:
        cookie_err = _classify_cookie_failure(
            exc,
            log_capture.messages,
            used_cookies=bool(cookie_file or cookies_from_browser),
            browser_spec=cookies_from_browser,
        )
        if cookie_err is not None:
            raise cookie_err from exc
        raise

    # Extract full-quality 44.1kHz stereo WAV so Demucs preserves stereo background music
    cmd = [
        "ffmpeg",
        "-y",
        "-i", str(video_path),
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        str(audio_path),
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)

    return video_path, audio_path
