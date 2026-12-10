import os
import sys
import re
import json
import time
import shutil
import logging
import subprocess
import unicodedata
import math
import urllib.parse
import urllib.request
import contextlib
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Union, Callable
from PIL import Image, ImageDraw, ImageFont
from backend.cpu_budget import (
    apply_torch_thread_cap,
    get_cpu_budget,
    get_subprocess_creationflags,
    heavy_cpu_guard,
    inject_ffmpeg_thread_args,
)
logger = logging.getLogger("cheat-clip-pro.video-engine")

BASE_DIR = Path(__file__).resolve().parent
TEMP_DIR = BASE_DIR / "temp_clips"
EXPORTS_DIR = BASE_DIR / "exports"
FONTS_DIR = BASE_DIR / "fonts"
WATERMARKS_DIR = BASE_DIR / "watermarks"
CHANNEL_WATERMARKS_DIR = WATERMARKS_DIR / "channels"
COOKIES_PATH = BASE_DIR / "cookies.txt"
ROOT_COOKIES_PATH = BASE_DIR.parent / "cookies.txt"



def normalize_to_netscape(raw_content: str) -> str:
    """Cleans raw cookie input, strips UTF BOMs and null bytes, and auto-converts
    JSON cookies, HTTP Cookie headers, or misaligned columns to valid Netscape format for yt-dlp.
    """
    if not raw_content:
        return ""

    text = (
        raw_content.replace("\ufeff", "")
        .replace("\ufffe", "")
        .replace("\x00", "")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
        .strip()
    )

    if not text:
        return ""

    # 1. Check for JSON format (Cookie-Editor, EditThisCookie, etc.)
    if text.startswith("[") or text.startswith("{"):
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and "cookies" in parsed and isinstance(parsed["cookies"], list):
                parsed = parsed["cookies"]
            elif isinstance(parsed, dict):
                parsed = [parsed]
            if isinstance(parsed, list) and len(parsed) > 0 and isinstance(parsed[0], dict):
                lines = [
                    "# Netscape HTTP Cookie File",
                    "# http://curl.haxx.se/rfc/cookie_spec.html",
                    "# Converted automatically from JSON format by CheatClip Pro",
                    "",
                ]
                count = 0
                for item in parsed:
                    domain = str(item.get("domain") or item.get("host") or "").strip()
                    if not domain:
                        domain = ".youtube.com"
                    flag = "TRUE" if domain.startswith(".") else "FALSE"
                    path = str(item.get("path") or "/").strip()
                    secure = "TRUE" if item.get("secure") else "FALSE"
                    exp = item.get("expirationDate") or item.get("expires") or item.get("expiry") or 0
                    try:
                        exp_int = int(float(exp))
                    except Exception:
                        exp_int = 0
                    if exp_int <= 0:
                        exp_int = 2147483647

                    name = str(item.get("name") or "").strip()
                    val = str(item.get("value") or "").strip()
                    if name:
                        lines.append(f"{domain}\t{flag}\t{path}\t{secure}\t{exp_int}\t{name}\t{val}")
                        count += 1

                if count > 0:
                    return "\n".join(lines) + "\n"
        except Exception:
            pass

    # 2. Check for HTTP Cookie header format (e.g. from browser DevTools Network tab or curl: "Cookie: SID=...; HSID=...")
    clean_header = text
    if clean_header.lower().startswith("cookie:"):
        clean_header = clean_header[7:].strip()
    if ";" in clean_header and "=" in clean_header and "\t" not in clean_header:
        pairs = clean_header.split(";")
        header_lines = [
            "# Netscape HTTP Cookie File",
            "# http://curl.haxx.se/rfc/cookie_spec.html",
            "# Converted automatically from HTTP Cookie header by CheatClip Pro",
            "",
        ]
        cookie_count = 0
        for pair in pairs:
            pair = pair.strip()
            if not pair or "=" not in pair:
                continue
            k, v = pair.split("=", 1)
            name = k.strip()
            val = v.strip()
            if name:
                header_lines.append(f".youtube.com\tTRUE\t/\tTRUE\t2147483647\t{name}\t{val}")
                cookie_count += 1
        if cookie_count > 0:
            return "\n".join(header_lines) + "\n"

    # 3. Handle standard Netscape text and space-to-tab repair
    lines = text.split("\n")
    cleaned_lines = []
    has_header = False

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if "# Netscape HTTP Cookie File" in stripped:
            has_header = True
            cleaned_lines.append(stripped)
            continue
        if stripped.startswith("#") and not stripped.startswith("#HttpOnly_"):
            cleaned_lines.append(stripped)
            continue

        # If line has spaces instead of tabs, convert 2+ spaces to tabs
        if "\t" not in stripped:
            parts = re.split(r'\s{2,}|\t', stripped)
            if len(parts) >= 6:
                stripped = "\t".join(parts)

        cleaned_lines.append(stripped)

    if not has_header:
        cleaned_lines.insert(0, "# Netscape HTTP Cookie File")
        cleaned_lines.insert(1, "# http://curl.haxx.se/rfc/cookie_spec.html")
        cleaned_lines.insert(2, "")

    return "\n".join(cleaned_lines) + "\n"


@contextlib.contextmanager
def ephemeral_cookies_file(cookies_content: Optional[str]):
    """Creates a temporary Netscape cookies file for a single task and ensures it is deleted immediately."""
    if not cookies_content or len(str(cookies_content).strip()) < 10:
        yield None
        return

    normalized = normalize_to_netscape(str(cookies_content))
    if not normalized or len(normalized.strip()) < 10:
        yield None
        return

    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    temp_file = tempfile.NamedTemporaryFile(
        mode="w",
        prefix="yt_cookie_",
        suffix=".txt",
        dir=str(TEMP_DIR),
        delete=False,
        encoding="utf-8"
    )
    temp_path = Path(temp_file.name)
    try:
        temp_file.write(normalized)
        temp_file.flush()
        temp_file.close()
        yield temp_path
    finally:
        try:
            if temp_path.exists():
                temp_path.unlink()
        except Exception:
            pass


def get_effective_cookies_path() -> Optional[Path]:
    """Returns valid cookies file path if persistent file exists on disk (fallback)."""
    if COOKIES_PATH.exists() and COOKIES_PATH.stat().st_size > 0:
        return COOKIES_PATH
    if ROOT_COOKIES_PATH.exists() and ROOT_COOKIES_PATH.stat().st_size > 0:
        return ROOT_COOKIES_PATH
    return None

CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"
CASCADES_DIR = BASE_DIR / "cascades"
YUNET_MODEL_PATH = CASCADES_DIR / "face_detection_yunet.onnx"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
FONTS_DIR.mkdir(parents=True, exist_ok=True)
WATERMARKS_DIR.mkdir(parents=True, exist_ok=True)
CHANNEL_WATERMARKS_DIR.mkdir(parents=True, exist_ok=True)
CASCADES_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR = TEMP_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_watermark_asset_path(
    wm_type: Optional[str],
    file_path: Optional[str] = None,
    url: Optional[str] = None,
    text: Optional[str] = None,
    allow_channel_fallback: bool = True,
) -> Optional[str]:
    """Resolves a watermark image across permanent WATERMARKS_DIR, CHANNEL_WATERMARKS_DIR,
    UPLOADS_DIR, and TEMP_DIR without touching unrelated creator fallbacks."""
    search_dirs = [WATERMARKS_DIR, CHANNEL_WATERMARKS_DIR, UPLOADS_DIR, TEMP_DIR]

    for idx, candidate in enumerate((file_path, url)):
        if not candidate:
            continue
        cleaned = str(candidate).strip()
        if not cleaned:
            continue
        if idx == 0 and os.path.exists(cleaned):
            return str(os.path.abspath(cleaned))
        base = os.path.basename(cleaned.split("?")[0])
        if base:
            for d in search_dirs:
                cand = d / base
                if cand.exists() and cand.is_file():
                    return str(cand.resolve())

    if allow_channel_fallback and wm_type in ("badge", "image"):
        prefix = "wm_badge_" if wm_type == "badge" else "wm_avatar_"
        if text:
            clean_name = re.sub(r"[^a-zA-Z0-9_-]", "_", text).strip("_").lower()
            if clean_name:
                for d in (CHANNEL_WATERMARKS_DIR, WATERMARKS_DIR, UPLOADS_DIR):
                    cand = d / f"{prefix}ch_{clean_name}.png"
                    if cand.exists():
                        return str(cand.resolve())
        matches: List[Path] = []
        for d in (CHANNEL_WATERMARKS_DIR, WATERMARKS_DIR, UPLOADS_DIR):
            if d.exists():
                matches.extend(d.glob(f"{prefix}*.png"))
        if matches:
            matches.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            return str(matches[0].resolve())

    return file_path

def _ffmpeg_has_filter(executable: str, filter_name: str) -> bool:
    """Returns whether an FFmpeg binary exposes the requested filter."""
    try:
        result = subprocess.run(
            [executable, "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=8,
        )
        return result.returncode == 0 and re.search(
            rf"(?m)^\s*\S+\s+{re.escape(filter_name)}\s+", result.stdout or ""
        ) is not None
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_ffmpeg_in_path():
    """Auto-detect FFmpeg if it was installed via winget, scoop, or local paths but not in PATH."""
    current_path = os.environ.get("PATH") or os.environ.get("Path") or ""
    path_parts = current_path.split(os.pathsep) if current_path else []

    # Ensure Python runtime directories and Scripts are in PATH
    try:
        py_dir = Path(sys.executable).parent
        for p in [py_dir, py_dir / "Scripts", py_dir / "bin"]:
            if p.exists():
                p_str = str(p.resolve())
                if p_str not in path_parts:
                    path_parts.insert(0, p_str)
    except Exception:
        pass

    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path or not _ffmpeg_has_filter(ffmpeg_path, "subtitles"):
        local_app_data = os.environ.get("LOCALAPPDATA", "")
        user_profile = os.environ.get("USERPROFILE", "")
        prog_files = os.environ.get("ProgramFiles", "C:\\Program Files")
        prog_files_x86 = os.environ.get("ProgramFiles(x86)", "C:\\Program Files (x86)")

        candidate_roots = [
            Path(local_app_data) / "Microsoft" / "WinGet" / "Packages" if local_app_data else None,
            Path(local_app_data) / "Programs" / "ffmpeg" / "bin" if local_app_data else None,
            Path(user_profile) / "scoop" / "apps" / "ffmpeg" / "current" / "bin" if user_profile else None,
            Path(user_profile) / "scoop" / "shims" if user_profile else None,
            Path(prog_files) / "ffmpeg" / "bin",
            Path(prog_files_x86) / "ffmpeg" / "bin",
            Path("C:/ffmpeg/bin"),
            Path("C:/Program Files/ffmpeg/bin"),
        ]

        # Homebrew's standard formula omits libass; ffmpeg-full is keg-only.
        if sys.platform == "darwin":
            candidate_roots.extend([
                Path("/opt/homebrew/opt/ffmpeg-full/bin"),
                Path("/usr/local/opt/ffmpeg-full/bin"),
            ])

        for root in candidate_roots:
            if root and root.exists():
                executable = root / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
                if executable.exists() and _ffmpeg_has_filter(str(executable), "subtitles"):
                    r_str = str(root.resolve())
                    if r_str not in path_parts:
                        path_parts.insert(0, r_str)
                    logger.info(f"Auto-added subtitle-capable FFmpeg to PATH: {r_str}")
                    break
                for exe in root.glob("**/ffmpeg.exe" if os.name == "nt" else "**/ffmpeg"):
                    if not _ffmpeg_has_filter(str(exe), "subtitles"):
                        continue
                    bin_dir = str(exe.parent.resolve())
                    if bin_dir not in path_parts:
                        path_parts.insert(0, bin_dir)
                    logger.info(f"Auto-added subtitle-capable FFmpeg to PATH: {bin_dir}")
                    break

    # Re-assign unified PATH
    new_path = os.pathsep.join(path_parts)
    os.environ["PATH"] = new_path
    os.environ["Path"] = new_path


ensure_ffmpeg_in_path()

# Global lazy-loaded whisper model and thread lock for PyTorch attention safety
_WHISPER_MODEL = None
_WHISPER_LOCK = threading.Lock()


def get_whisper_model():
    global _WHISPER_MODEL
    with _WHISPER_LOCK:
        if _WHISPER_MODEL is None:
            try:
                import whisper
                apply_torch_thread_cap()
                # Prefer 'small' model (better vocabulary & multi-lingual accuracy, esp. Indonesian speech)
                # Falls back to 'base' if 'small' cannot be loaded
                try:
                    logger.info("Loading Whisper 'small' model for high-accuracy word-level timestamps...")
                    _WHISPER_MODEL = whisper.load_model("small")
                except Exception as e_small:
                    logger.warning(f"Could not load Whisper 'small' model ({e_small}). Falling back to 'base'...")
                    _WHISPER_MODEL = whisper.load_model("base")
            except Exception as e:
                logger.warning(f"Could not load Whisper model: {e}")
                _WHISPER_MODEL = False
    return _WHISPER_MODEL if _WHISPER_MODEL is not False else None


def release_whisper_model():
    """Explicitly frees Whisper PyTorch model from RAM to preserve memory on low-spec servers."""
    global _WHISPER_MODEL
    with _WHISPER_LOCK:
        if _WHISPER_MODEL is not None and _WHISPER_MODEL is not False:
            try:
                del _WHISPER_MODEL
                _WHISPER_MODEL = None
                import gc
                gc.collect()
                logger.info("Whisper model unloaded from memory to free server RAM.")
            except Exception:
                pass


def check_encoder_support(encoder_name: str) -> bool:
    """Check if a specific FFmpeg video encoder is operational on this system."""
    try:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "color=c=black:s=1080x1920:d=0.2",
            "-c:v", encoder_name, "-f", "null", "-"
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=5)
        return res.returncode == 0
    except Exception:
        return False


ENCODER_CONFIGS: Dict[str, Tuple[str, List[str]]] = {
    "nvenc": ("h264_nvenc", ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"]),
    "amf": ("h264_amf", ["-c:v", "h264_amf", "-quality", "speed", "-rc", "cbr", "-b:v", "6M"]),
    "qsv": ("h264_qsv", ["-c:v", "h264_qsv", "-preset", "veryfast", "-global_quality", "23", "-look_ahead", "0"]),
    "cpu": ("libx264", ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-threads", "2"]),
}

_DETECTED_SUPPORT: Optional[Dict[str, Any]] = None


def get_system_gpu_name() -> Optional[str]:
    """Detects the physical GPU model name on the host system."""
    # Try nvidia-smi query first
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                universal_newlines=True,
                timeout=3,
                stderr=subprocess.DEVNULL
            ).strip()
            if out:
                return out.split("\n")[0].strip()
        except Exception:
            pass

    # On Windows, query CIM VideoController
    if sys.platform.startswith("win"):
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name"],
                universal_newlines=True,
                timeout=4,
                stderr=subprocess.DEVNULL
            ).strip()
            lines = [l.strip() for l in out.split("\n") if l.strip()]
            for l in lines:
                if any(k in l.lower() for k in ["nvidia", "geforce", "rtx", "gtx", "radeon", "intel arc", "arc"]):
                    return l
            if lines:
                return lines[0]
        except Exception:
            pass

    return None


def detect_hardware_support() -> Dict[str, Any]:
    """Detects host GPU/CPU hardware acceleration support and caches the result."""
    global _DETECTED_SUPPORT
    if _DETECTED_SUPPORT is not None:
        return _DETECTED_SUPPORT

    has_nvenc = check_encoder_support("h264_nvenc")
    has_amf = check_encoder_support("h264_amf")
    has_qsv = check_encoder_support("h264_qsv")

    if has_nvenc:
        recommended = "nvenc"
    elif has_amf:
        recommended = "amf"
    elif has_qsv:
        recommended = "qsv"
    else:
        recommended = "cpu"

    gpu_name = get_system_gpu_name()

    _DETECTED_SUPPORT = {
        "nvenc": has_nvenc,
        "amf": has_amf,
        "qsv": has_qsv,
        "cpu": True,
        "recommended": recommended,
        "gpu_name": gpu_name,
    }
    return _DETECTED_SUPPORT


def get_preferred_video_encoder() -> Tuple[str, List[str]]:
    """
    Auto-detects the fastest available hardware encoder:
    1. NVIDIA NVENC (h264_nvenc)
    2. AMD AMF (h264_amf)
    3. Intel QuickSync (h264_qsv)
    4. Universal CPU software encoding (libx264)
    """
    support = detect_hardware_support()
    rec = support.get("recommended", "cpu")
    if rec in ENCODER_CONFIGS:
        codec, args = ENCODER_CONFIGS[rec]
        logger.info(f"Hardware acceleration auto-select: {codec} (rec: {rec}) enabled.")
        return codec, args

    return ENCODER_CONFIGS["cpu"]


def resolve_encoder(user_selection: Optional[str] = "auto") -> Tuple[str, List[str]]:
    """
    Resolves user selection ('auto', 'nvenc', 'amf', 'qsv', 'cpu', 'client_gpu') to (codec_name, ffmpeg_args).
    Always prioritizes dedicated hardware GPU acceleration (e.g. h264_nvenc) and never defaults to CPU.
    """
    sel = (user_selection or "auto").lower().strip()
    if sel in ("auto", "client_gpu", "browser_wasm"):
        return get_preferred_video_encoder()

    if sel in ("cpu", "libx264"):
        return ENCODER_CONFIGS["cpu"]

    if sel in ENCODER_CONFIGS:
        return ENCODER_CONFIGS[sel]

    # Check direct codec names
    for key, (codec, args) in ENCODER_CONFIGS.items():
        if sel == codec or sel == key:
            return codec, args

    return get_preferred_video_encoder()


ACTIVE_ENCODER_NAME, ACTIVE_ENCODER_ARGS = get_preferred_video_encoder()
USE_NVENC = (ACTIVE_ENCODER_NAME == "h264_nvenc")


def format_section_time(seconds: float) -> str:
    """Format seconds into HH:MM:SS.cs for yt-dlp section cutting."""
    total_seconds = max(0.0, seconds)
    h = int(total_seconds // 3600)
    m = int((total_seconds % 3600) // 60)
    s = int(total_seconds % 60)
    cs = int(round((total_seconds - int(total_seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h:02d}:{m:02d}:{s:02d}.{cs:02d}"


def get_yt_dlp_cookies_args() -> List[str]:
    """Returns yt-dlp cookies arguments if cookies.txt exists and is non-empty."""
    eff = get_effective_cookies_path()
    if eff:
        return ["--cookies", str(eff)]
    return []


def get_yt_dlp_base_cmd(
    include_cookies: bool = True,
    cookies_path: Optional[Union[str, Path]] = None,
    proxy: Optional[str] = None,
) -> List[str]:
    """
    Returns base command for yt-dlp with JavaScript runtime, cookies, and optional proxy.
    Matches the fast, reliable cheat-clip-pro baseline command without extra remote component overhead.
    Tries standalone 'yt-dlp' executable first, then falls back to python module:
    [sys.executable, "-m", "yt_dlp"] which works 100% of the time if installed via pip.
    """
    if shutil.which("yt-dlp"):
        cmd = ["yt-dlp"]
    else:
        try:
            import yt_dlp
            cmd = [sys.executable, "-m", "yt_dlp"]
        except ImportError:
            raise RuntimeError(
                "yt-dlp is not installed in this Python environment. "
                "Please run 'pip install yt-dlp' or 'pip install -r backend/requirements.txt'."
            )

    # Prefer deno (fast challenge solver for modern YouTube player), then node
    if shutil.which("deno"):
        cmd.extend(["--js-runtimes", "deno"])
    elif shutil.which("node"):
        cmd.extend(["--js-runtimes", "node"])

    # Proxy support (custom proxy or environment proxy fallback)
    try:
        from backend.utils.proxy import get_proxy_url
        proxy_url = proxy or get_proxy_url()
    except Exception:
        proxy_url = proxy or os.environ.get("PROXY_URL") or os.environ.get("WEBSHARE_PROXY")
    if proxy_url:
        cmd.extend(["--proxy", proxy_url])

    if cookies_path and Path(cookies_path).exists() and Path(cookies_path).stat().st_size > 0:
        logger.info(f"Using ephemeral YouTube cookies from: {cookies_path}")
        cmd.extend(["--cookies", str(cookies_path)])
    elif include_cookies:
        eff = get_effective_cookies_path()
        if eff and eff.exists() and eff.stat().st_size > 0:
            logger.info(f"Using YouTube cookies from: {eff}")
            cmd.extend(["--cookies", str(eff)])

    cmd.append("--force-ipv4")
    return cmd


def is_valid_mp4(file_path: Union[str, Path]) -> bool:
    """
    Checks if an MP4 file exists, is non-empty, and has a valid moov atom / container header
    that FFmpeg or ffprobe can read without errors.
    """
    p = Path(file_path)
    if not p.exists():
        return False
    try:
        size = p.stat().st_size
        if size < 10000:
            return False
    except Exception:
        return False

    # Check using ffprobe if available
    try:
        probe_cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(p)
        ]
        res = subprocess.run(probe_cmd, capture_output=True, text=True, timeout=8)
        if res.returncode == 0 and res.stdout.strip():
            try:
                dur = float(res.stdout.strip())
                if dur > 0.05:
                    return True
            except Exception:
                return True
        err = (res.stderr or "").lower()
        if "moov atom not found" in err or "invalid data" in err:
            return False
    except FileNotFoundError:
        pass
    except Exception:
        pass

    # Fallback check using ffmpeg
    try:
        ffmpeg_cmd = [
            "ffmpeg", "-v", "error",
            "-i", str(p),
            "-t", "0.1",
            "-f", "null", "-"
        ]
        res = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, timeout=8)
        if res.returncode == 0:
            return True
        err = (res.stderr or "").lower()
        if "moov atom not found" in err or "invalid data" in err:
            return False
    except Exception:
        pass

    return False


def get_video_file_metadata(file_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Extracts duration, dimensions, FPS, and stream metadata for a local video file.
    """
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"Video file not found: {p}")
    
    title = p.stem
    duration = 0.0
    width = 1920
    height = 1080
    fps = 30.0
    has_audio = True

    # Try ffprobe first
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration:stream=width,height,r_frame_rate,codec_type",
            "-of", "json",
            str(p)
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
        if res.returncode == 0 and res.stdout:
            data = json.loads(res.stdout)
            format_info = data.get("format", {})
            if "duration" in format_info:
                duration = float(format_info["duration"])
            
            streams = data.get("streams", [])
            audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
            has_audio = len(audio_streams) > 0

            video_streams = [s for s in streams if s.get("codec_type") == "video"]
            if video_streams:
                v = video_streams[0]
                width = int(v.get("width", 1920))
                height = int(v.get("height", 1080))
                r_fps = str(v.get("r_frame_rate", "30/1"))
                if "/" in r_fps:
                    num, den = r_fps.split("/")
                    fps = float(num) / max(1.0, float(den))
                else:
                    fps = float(r_fps)
    except Exception as e:
        logger.warning(f"ffprobe metadata extraction failed for {p}: {e}")

    # Fallback to OpenCV if duration or dimensions not found
    if duration <= 0 or width <= 0 or height <= 0:
        try:
            import cv2
            cap = cv2.VideoCapture(str(p))
            if cap.isOpened():
                frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                cap_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                if cap_fps > 0:
                    fps = cap_fps
                    duration = frame_count / cap_fps
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or width)
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or height)
                cap.release()
        except Exception as e:
            logger.warning(f"OpenCV metadata fallback failed: {e}")

    return {
        "title": title,
        "duration": round(duration, 2),
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "has_audio": has_audio,
        "file_path": str(p),
        "size_bytes": p.stat().st_size
    }


def compute_audio_energy_heatmap(file_path: Union[str, Path], duration: float, num_points: int = 100) -> List[Dict[str, float]]:
    """
    Analyzes audio RMS energy / amplitude across the video timeline to generate realistic
    heatmap engagement telemetry matching YouTube's replay heatmap format (0.0 to 1.0).
    """
    p = Path(file_path)
    if duration <= 0:
        duration = 60.0
    
    seg_dur = duration / max(1, num_points)
    raw_scores = [0.2] * num_points
    
    try:
        temp_wav = TEMP_DIR / f"temp_heat_{p.stem}_{int(time.time())}.wav"
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(p),
            "-vn", "-ac", "1", "-ar", "8000",
            "-f", "wav",
            str(temp_wav)
        ]
        res = subprocess.run(cmd, capture_output=True, timeout=30)
        if res.returncode == 0 and temp_wav.exists() and temp_wav.stat().st_size > 100:
            import wave
            import numpy as np
            with wave.open(str(temp_wav), "rb") as wf:
                n_frames = wf.getnframes()
                audio_bytes = wf.readframes(n_frames)
                audio_data = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
                
                if len(audio_data) > 0:
                    samples_per_seg = int(len(audio_data) / num_points)
                    if samples_per_seg > 0:
                        for i in range(num_points):
                            chunk = audio_data[i * samples_per_seg : (i + 1) * samples_per_seg]
                            if len(chunk) > 0:
                                rms = float(np.sqrt(np.mean(chunk**2)))
                                raw_scores[i] = rms
            try:
                temp_wav.unlink()
            except Exception:
                pass
    except Exception as e:
        logger.warning(f"Audio energy heatmap calculation fallback used: {e}")

    min_v = min(raw_scores)
    max_v = max(raw_scores)
    diff = max_v - min_v
    
    heatmap = []
    for i in range(num_points):
        st = round(i * seg_dur, 2)
        et = round(min(duration, (i + 1) * seg_dur), 2)
        if diff > 0.0001:
            val = round(0.1 + 0.9 * ((raw_scores[i] - min_v) / diff), 3)
        else:
            val = round(0.3 + 0.4 * (0.5 + 0.5 * math.sin(i * 0.2)), 3)
        heatmap.append({
            "start_time": st,
            "end_time": et,
            "value": max(0.05, min(1.0, val))
        })
    return heatmap


def transcribe_local_video_file(
    file_path: Union[str, Path],
    progress_callback=None,
    target_language: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Transcribes speech from a local video or audio file using OpenAI Whisper.
    Strictly focuses on Bahasa Indonesia or English.
    Returns standard transcript segments formatted as:
    [{"text": "...", "start": 0.0, "duration": 3.5}, ...]
    """
    p = Path(file_path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")

    whisper_model = get_whisper_model()
    if whisper_model is None:
        raise RuntimeError(
            "Whisper speech recognition model could not be loaded on this system. "
            "Please ensure `openai-whisper` is installed and FFmpeg is in PATH."
        )

    if progress_callback:
        progress_callback("Running Whisper AI", f"Extracting dialogue from {p.name} with Whisper...", 30)

    logger.info(f"Transcribing local file with Whisper: {p} (target_language={target_language})")
    whisper_prompt = (
        "Transkrip video percakapan dalam Bahasa Indonesia." if target_language == "id"
        else "Video dialogue transcript in English." if target_language == "en"
        else "Transkrip video percakapan dalam Bahasa Indonesia atau English."
    )
    transcribe_kwargs: Dict[str, Any] = {
        "word_timestamps": False,  # Dialogue segment detection does not need word timestamps; avoids find_alignment DTW tensor shape mismatch
        "fp16": False,
        "verbose": False,
        "condition_on_previous_text": False,
        "initial_prompt": whisper_prompt,
    }
    if target_language in ("id", "en"):
        transcribe_kwargs["language"] = target_language

    result = None
    with _WHISPER_LOCK, heavy_cpu_guard():
        apply_torch_thread_cap()
        try:
            result = whisper_model.transcribe(str(p), **transcribe_kwargs)
        except RuntimeError as e:
            err_str = str(e).lower()
            if "dimension" in err_str or "tensor" in err_str or "size" in err_str:
                logger.warning(f"Whisper attention tensor mismatch ({e}), retrying without prompt/condition...")
                minimal_kwargs: Dict[str, Any] = {
                    "word_timestamps": False,
                    "fp16": False,
                    "verbose": False,
                    "condition_on_previous_text": False,
                }
                if target_language in ("id", "en"):
                    minimal_kwargs["language"] = target_language
                result = whisper_model.transcribe(str(p), **minimal_kwargs)
            else:
                raise

    if not result:
        return []

    segments = result.get("segments", [])
    transcript_lines = []

    for seg in segments:
        text = seg.get("text", "").strip()
        if not text:
            continue
        start = round(float(seg.get("start", 0.0)), 2)
        end = round(float(seg.get("end", start + 2.0)), 2)
        dur = round(max(0.4, end - start), 2)
        transcript_lines.append({
            "text": text,
            "start": start,
            "duration": dur
        })

    logger.info(f"Whisper transcribed {len(transcript_lines)} dialogue segments from {p.name}")
    return transcript_lines


def download_clip_segment(
    video_url: str,
    start_time: float,
    end_time: float,
    output_filename: str,
    cookies_content: Optional[str] = None,
    on_process_spawned: Optional[Callable[[subprocess.Popen], None]] = None
) -> str:
    """
    Downloads or slices the requested time slice in high definition (1080p).
    If video_url is a local file (uploaded video), uses direct FFmpeg slicing.
    Otherwise downloads using yt-dlp.
    """
    output_path = TEMP_DIR / output_filename
    if output_path.exists():
        try:
            output_path.unlink()
        except Exception:
            pass

    def _run_subproc(sub_cmd: List[str], timeout: float) -> subprocess.CompletedProcess:
        proc = subprocess.Popen(
            sub_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=get_subprocess_creationflags(),
        )
        if on_process_spawned:
            try:
                on_process_spawned(proc)
            except Exception:
                pass
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
            return subprocess.CompletedProcess(sub_cmd, proc.returncode, stdout, stderr)
        except subprocess.TimeoutExpired:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
                else:
                    proc.kill()
            except Exception:
                pass
            proc.communicate()
            raise

    # Check if video_url points to a local file (e.g. uploaded or Google Drive cached video)
    clean_raw = urllib.parse.unquote(video_url.strip())
    clean_base = os.path.basename(clean_raw.split("?")[0])
    local_source = None

    if os.path.exists(clean_raw):
        local_source = Path(clean_raw)
    elif os.path.exists(video_url):
        local_source = Path(video_url)
    elif clean_raw.startswith("/api/video/"):
        candidate = UPLOADS_DIR / clean_base
        if candidate.exists():
            local_source = candidate
    elif (UPLOADS_DIR / clean_base).exists():
        local_source = UPLOADS_DIR / clean_base
    elif (TEMP_DIR / clean_base).exists():
        local_source = TEMP_DIR / clean_base
    elif (EXPORTS_DIR / clean_base).exists():
        local_source = EXPORTS_DIR / clean_base

    if not local_source:
        all_local_files: List[Path] = []
        for d in [UPLOADS_DIR, TEMP_DIR, EXPORTS_DIR]:
            if d.exists():
                all_local_files.extend([
                    f for f in d.iterdir()
                    if f.is_file() and f.suffix.lower() in [".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"] and "_clip_" not in f.name
                ])

        clean_lower = clean_base.lower()
        # 1. Exact case-insensitive or stem match
        for f in all_local_files:
            if f.name.lower() == clean_lower or f.stem.lower() == clean_lower or clean_lower in f.name.lower() or f.stem.lower() in clean_lower:
                local_source = f
                break

        if not local_source:
            # 2. Drive ID or Upload ID match
            match_id = re.search(r'(gdrive_[a-zA-Z0-9_-]+|upload_[a-zA-Z0-9_-]+)', clean_raw)
            if match_id:
                raw_id = match_id.group(1).replace("gdrive_", "").replace("upload_", "")
                for f in all_local_files:
                    if raw_id in f.name:
                        local_source = f
                        break

    clip_duration = max(1.0, end_time - start_time)

    if local_source and local_source.exists():
        # If user provided cookies and this local_source was a low-res guest-mode file (< 720p), skip it to download genuine 1080p
        is_direct_upload = "upload_" in clean_raw.lower() or "gdrive_" in clean_raw.lower()
        if not is_direct_upload and (cookies_content or get_effective_cookies_path()):
            try:
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=height", "-of", "csv=p=0", str(local_source)],
                    capture_output=True, text=True, timeout=5
                )
                h = int(probe.stdout.strip()) if probe.stdout.strip().isdigit() else 0
                if h > 0 and h < 720:
                    logger.info(f"Local source {local_source.name} is low resolution ({h}p < 720p) and cookies are active. Skipping cache to download genuine 1080p.")
                    local_source = None
            except Exception:
                pass

    if local_source and local_source.exists():
        logger.info(f"Slicing local/gdrive video: {local_source} [{start_time:.2f}s -> {end_time:.2f}s] to {output_path}")
        slice_timeout = max(300, min(1200, int(clip_duration * 6) + 90))
        slice_cmd = inject_ffmpeg_thread_args([
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", str(start_time),
            "-to", str(end_time),
            "-i", str(local_source),
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-c:a", "aac", "-b:a", "192k",
            "-avoid_negative_ts", "make_zero",
            "-movflags", "+faststart",
            str(output_path)
        ])
        with heavy_cpu_guard():
            res = _run_subproc(slice_cmd, timeout=slice_timeout)
        if output_path.exists() and is_valid_mp4(output_path):
            return str(output_path)
        if output_path.exists():
            try:
                output_path.unlink()
            except Exception:
                pass
        raise RuntimeError(f"Failed to slice video clip from source '{local_source.name}': {res.stderr or 'Corrupted video stream'}")

    # Guard: if it was a Google Drive or Upload request, never send to YouTube
    # Exception: if it was a YouTube audio cache file (e.g. /api/video/yt_audio_iLijjSEI_40.mp4), resolve back to original YouTube video
    from backend.utils.text import is_twitch_url, extract_twitch_info, get_twitch_canonical_url
    yt_audio_match = re.search(r'yt_audio_([a-zA-Z0-9_-]{11})', clean_raw)
    tw_audio_match = re.search(r'twitch_audio_(twitch_\d+|twitch_clip_[a-zA-Z0-9_-]+|\d+|[a-zA-Z0-9_-]+)', clean_raw)
    if yt_audio_match:
        yt_id = yt_audio_match.group(1)
        clean_url = f"https://www.youtube.com/watch?v={yt_id}"
        logger.info(f"Resolved cached audio reference '{clean_raw}' back to genuine YouTube stream: {clean_url}")
    elif tw_audio_match or is_twitch_url(clean_raw):
        tw_info = extract_twitch_info(clean_raw)
        clean_url = get_twitch_canonical_url(tw_info) if tw_info else clean_raw
        logger.info(f"Resolved Twitch reference '{clean_raw}' back to genuine Twitch stream: {clean_url}")
    elif "gdrive" in clean_raw.lower() or "upload_" in clean_raw.lower() or clean_raw.startswith("/api/video/"):
        raise RuntimeError(f"Source video file not found on disk for '{clean_raw}'. Please re-analyze the video.")
    else:
        # Sanitize video URL
        if is_twitch_url(video_url):
            tw_info = extract_twitch_info(video_url)
            clean_url = get_twitch_canonical_url(tw_info) if tw_info else video_url.strip()
        else:
            clean_url = video_url.strip()
            if not clean_url.startswith("http"):
                clean_url = f"https://www.youtube.com/watch?v={clean_url}"

    t_start_fmt = format_section_time(start_time)
    t_end_fmt = format_section_time(end_time)

    # Dynamic timeout: Base 300s, plus 5s per second of clip duration (max 1200s / 20 min).
    # Ensures clips > 1 minute (e.g. 70s, 90s, 120s, 180s) have ample time to download and merge without timing out.
    timeout_sec = max(300, min(1200, int(clip_duration * 5) + 90))

    with ephemeral_cookies_file(cookies_content) as temp_cookies:
        has_cookies = temp_cookies is not None or get_effective_cookies_path() is not None
        # If cookies are present, try with cookies first; if rejected by YouTube (or any reload/bot error), try guest mode.
        attempts = [True, False] if has_cookies else [False]
        last_err_snippet = "unknown"

        for use_cookies in attempts:
            mode_label = "with cookies" if use_cookies else "guest mode (without cookies)"
            base_cmd = get_yt_dlp_base_cmd(include_cookies=use_cookies, cookies_path=temp_cookies if use_cookies else None)
            logger.info(f"Downloading HD section ({clip_duration:.1f}s) {t_start_fmt} -> {t_end_fmt} for {clean_url} ({mode_label}, timeout: {timeout_sec}s)")

            # Method 1: yt-dlp --download-sections with multi-fragment acceleration, socket timeout, & retries
            cmd = [
                *base_cmd,
                "--download-sections", f"*{t_start_fmt}-{t_end_fmt}",
                "--force-keyframes-at-cuts",
                "-f", "bestvideo[height<=1080]+bestaudio/best[height<=1080]/bestvideo+bestaudio/best",
                "-N", "4",
                "--socket-timeout", "20",
                "--fragment-retries", "5",
                "--retries", "5",
                "--file-access-retries", "3",
                "-o", str(output_path),
                "--merge-output-format", "mp4",
                "--no-warnings",
                clean_url
            ]
            try:
                res = _run_subproc(cmd, timeout=timeout_sec)
                if res.returncode == 0 and is_valid_mp4(output_path):
                    logger.info(f"Successfully downloaded section ({mode_label}): {output_path} ({output_path.stat().st_size} bytes)")
                    return str(output_path)
                # If not valid or returncode != 0, clean up any incomplete/corrupt partial file immediately
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                raw_err = ((res.stderr or "") or (res.stdout or "")).strip() if res else ""
                last_err_snippet = raw_err[:300] if raw_err else "empty output or invalid file (moov atom missing)"
                if res and res.returncode != 0:
                    logger.warning(f"Method 1 download-sections failed ({mode_label}, rc={res.returncode}): {last_err_snippet}")
            except subprocess.TimeoutExpired:
                logger.warning(f"yt-dlp download-sections timed out after {timeout_sec}s for {clean_url} ({mode_label}).")
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                last_err_snippet = f"download-sections timed out after {timeout_sec}s due to network lag"
            except Exception as e:
                logger.warning(f"yt-dlp download-sections failed ({e}) ({mode_label}).")
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                last_err_snippet = str(e)

            # Method 2: Fallback - Extract direct stream URLs with yt-dlp and slice using FFmpeg with network reconnect
            logger.info(f"Direct section download fallback ({last_err_snippet}), trying stream URL trimming with auto-reconnect ({mode_label})...")
            try:
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                url_cmd = [
                    *base_cmd,
                    "--socket-timeout", "20",
                    "-g",
                    "-f", "bestvideo[height<=1080]+bestaudio/best[height<=1080]/bestvideo+bestaudio/best",
                    clean_url
                ]
                url_res = _run_subproc(url_cmd, timeout=30)
                if url_res.returncode == 0 and url_res.stdout.strip():
                    urls = url_res.stdout.strip().split("\n")
                    video_stream = urls[0]
                    audio_stream = urls[1] if len(urls) > 1 else urls[0]

                    trim_timeout = max(240, min(900, int(clip_duration * 4.5) + 60))
                    trim_cmd = [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-reconnect", "1",
                        "-reconnect_at_eof", "1",
                        "-reconnect_streamed", "1",
                        "-reconnect_delay_max", "5",
                        "-ss", str(start_time),
                        "-i", video_stream,
                        "-ss", str(start_time),
                        "-i", audio_stream,
                        "-t", str(clip_duration),
                        "-map", "0:v:0", "-map", "1:a:0?",
                        *ACTIVE_ENCODER_ARGS,
                        "-c:a", "aac",
                        "-b:a", "192k",
                        "-avoid_negative_ts", "make_zero",
                        "-movflags", "+faststart",
                        str(output_path)
                    ]
                    trim_res = _run_subproc(trim_cmd, timeout=trim_timeout)
                    if trim_res.returncode == 0 and is_valid_mp4(output_path):
                        logger.info(f"Successfully trimmed stream URLs with FFmpeg ({mode_label}): {output_path} ({output_path.stat().st_size} bytes)")
                        return str(output_path)
                    else:
                        if output_path.exists():
                            try:
                                output_path.unlink()
                            except Exception:
                                pass
                        last_err_snippet = trim_res.stderr[:300] if (trim_res and trim_res.stderr) else "stream trimming failed"
            except Exception as e:
                logger.error(f"Fallback stream trimming failed ({mode_label}): {e}")
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                last_err_snippet = str(e)

            # Method 3: Fallback - Download at 720p (vastly lower bandwidth, skips SABR/1080p throttling)
            logger.info(f"Method 3: Attempting fast 720p fallback section download for {clean_url} ({mode_label})...")
            try:
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                cmd_720p = [
                    *base_cmd,
                    "--download-sections", f"*{t_start_fmt}-{t_end_fmt}",
                    "--force-keyframes-at-cuts",
                    "-f", "bestvideo[height<=720]+bestaudio/best[height<=720]/best",
                    "-N", "4",
                    "--socket-timeout", "20",
                    "--fragment-retries", "5",
                    "--retries", "5",
                    "-o", str(output_path),
                    "--merge-output-format", "mp4",
                    "--no-warnings",
                    clean_url
                ]
                timeout_720p = max(200, min(600, int(clip_duration * 4) + 60))
                res_720p = _run_subproc(cmd_720p, timeout=timeout_720p)
                if res_720p.returncode == 0 and is_valid_mp4(output_path):
                    logger.info(f"Successfully downloaded 720p fallback section ({mode_label}): {output_path} ({output_path.stat().st_size} bytes)")
                    return str(output_path)
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                if res_720p and res_720p.stderr:
                    last_err_snippet = res_720p.stderr[:300]
            except Exception as e:
                logger.warning(f"720p fallback failed ({mode_label}): {e}")
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                last_err_snippet = str(e)

            # Method 4: Fallback - Download at 480p / lowest bandwidth (guaranteed to succeed on high lag)
            logger.info(f"Method 4: Attempting low-bandwidth 480p fallback section download for {clean_url} ({mode_label})...")
            try:
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                cmd_480p = [
                    *base_cmd,
                    "--download-sections", f"*{t_start_fmt}-{t_end_fmt}",
                    "--force-keyframes-at-cuts",
                    "-f", "bestvideo[height<=480]+bestaudio/best[height<=480]/18/best",
                    "-N", "2",
                    "--socket-timeout", "20",
                    "--fragment-retries", "3",
                    "--retries", "3",
                    "-o", str(output_path),
                    "--merge-output-format", "mp4",
                    "--no-warnings",
                    clean_url
                ]
                timeout_480p = max(150, min(450, int(clip_duration * 3) + 45))
                res_480p = _run_subproc(cmd_480p, timeout=timeout_480p)
                if res_480p.returncode == 0 and is_valid_mp4(output_path):
                    logger.info(f"Successfully downloaded 480p fallback section ({mode_label}): {output_path} ({output_path.stat().st_size} bytes)")
                    return str(output_path)
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                if res_480p and res_480p.stderr:
                    last_err_snippet = res_480p.stderr[:300]
            except Exception as e:
                logger.warning(f"480p fallback failed ({mode_label}): {e}")
                if output_path.exists():
                    try:
                        output_path.unlink()
                    except Exception:
                        pass
                last_err_snippet = str(e)

            # If cookies were used and failed due to reload / session error or bot block, log and proceed to guest mode
            if use_cookies:
                logger.warning(f"Download with cookies failed ({last_err_snippet}). Automatically attempting guest mode fallback...")

    # Ensure any corrupt partial file is unlinked
    if output_path.exists():
        try:
            output_path.unlink()
        except Exception:
            pass

    err_lower = last_err_snippet.lower()
    if "reloaded" in err_lower or "reload" in err_lower:
        raise RuntimeError("YouTube rejected the session cookies ('The page needs to be reloaded'). Your cookies.txt may have expired or need refreshing. Please re-export fresh cookies from an active YouTube tab using the 🍪 Cookies Manager button in the top navbar.")
    if "confirm you're not a bot" in err_lower or "sign in" in err_lower or "login" in err_lower:
        raise RuntimeError("YouTube blocked video download (Bot verification). Please import/save fresh YouTube cookies using the 🍪 Cookies Manager button in the top navbar.")
    if "timed out" in err_lower or "timeout" in err_lower:
        raise RuntimeError("Video download timed out due to slow internet connection or lag. You can retry this clip anytime.")
    raise RuntimeError(f"Failed to download video clip segment from YouTube ({last_err_snippet}). Check your internet connection or cookies.")


def download_full_raw_video(
    video_url: str,
    output_path: Union[str, Path],
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    cookies_content: Optional[str] = None
) -> str:
    """
    Downloads the full raw video from YouTube in maximum quality (up to 1080p),
    or copies the local uploaded / Google Drive video file directly.
    """
    local_source = None
    if os.path.exists(video_url):
        local_source = Path(video_url)
    elif video_url.startswith("/api/video/"):
        candidate = UPLOADS_DIR / os.path.basename(video_url.split("?")[0])
        if candidate.exists():
            local_source = candidate
    if not local_source or not local_source.exists():
        clean_name = os.path.basename(video_url.split("?")[0]).strip()
        from backend.routers.media import _find_video_file_on_disk
        local_source = _find_video_file_on_disk(clean_name)

    if local_source and local_source.exists():
        logger.info(f"Copying local source video to raw output: {local_source} -> {output_path}")
        shutil.copyfile(str(local_source), str(output_path))
        if progress_callback:
            progress_callback({"percent": 100.0, "downloaded": "Complete", "total": "Complete", "speed": "", "eta": ""})
        return str(output_path)

    from backend.utils.text import is_twitch_url, extract_twitch_info, get_twitch_canonical_url
    clean_url = video_url.strip()
    if is_twitch_url(clean_url):
        tw_info = extract_twitch_info(clean_url)
        clean_url = get_twitch_canonical_url(tw_info) if tw_info else clean_url
    elif not clean_url.startswith("http"):
        clean_url = f"https://www.youtube.com/watch?v={clean_url}"

    with ephemeral_cookies_file(cookies_content) as temp_cookies:
        has_cookies = temp_cookies is not None or get_effective_cookies_path() is not None
        attempts = [True, False] if has_cookies else [False]

        for use_cookies in attempts:
            base_cmd = get_yt_dlp_base_cmd(include_cookies=use_cookies, cookies_path=temp_cookies if use_cookies else None)
            mode_label = "with cookies" if use_cookies else "guest mode (without cookies)"
            cmd = [
                *base_cmd,
                "--no-colors",
                "-f", "bestvideo[height<=1080]+bestaudio/best[height<=1080]/bestvideo+bestaudio/best",
                "-o", str(output_path),
                "--merge-output-format", "mp4",
                "--newline",
                "--progress-template", "download:%(progress._percent_str)s|%(progress._downloaded_bytes_str)s|%(progress._total_bytes_str)s|%(progress._speed_str)s|%(progress._eta_str)s",
                clean_url
            ]
            logger.info(f"Downloading full raw video ({mode_label}) from {clean_url} to {output_path}...")

            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                creationflags=get_subprocess_creationflags(),
            )
            for line in iter(process.stdout.readline, ''):
                raw_line = line.strip()
                if not raw_line:
                    continue
                clean_line = re.sub(r'\x1b\[[0-9;]*[a-zA-Z]', '', raw_line).strip()

                if clean_line.startswith("download:") and progress_callback:
                    raw_data = clean_line[len("download:"):].strip()
                    parts = raw_data.split("|")
                    if len(parts) >= 5:
                        pct_str, dl_str, tot_str, spd_str, eta_str = parts[0], parts[1], parts[2], parts[3], parts[4]
                        try:
                            clean_pct = re.sub(r'[^0-9.]', '', pct_str)
                            pct_val = float(clean_pct) if clean_pct else 0.0
                        except Exception:
                            pct_val = 0.0
                        progress_callback({
                            "percent": pct_val,
                            "downloaded": dl_str.strip() if dl_str and dl_str != "NA" else f"{pct_val:.1f}%",
                            "total": tot_str.strip() if tot_str and tot_str != "NA" else "",
                            "speed": spd_str.strip() if spd_str and spd_str != "NA" else "",
                            "eta": eta_str.strip() if eta_str and eta_str != "NA" else ""
                        })
                elif "[download]" in clean_line and progress_callback:
                    match = re.search(r'([0-9]+(?:\.[0-9]+)?)\s*%', clean_line)
                    if match:
                        try:
                            pct_val = float(match.group(1))
                        except Exception:
                            pct_val = 0.0
                        spd_match = re.search(r'at\s+([0-9.]+\s*[a-zA-Z]+/s)', clean_line)
                        eta_match = re.search(r'ETA\s+([0-9:]+)', clean_line)
                        tot_match = re.search(r'of\s+~?([0-9.]+\s*[a-zA-Z]+)', clean_line)
                        progress_callback({
                            "percent": pct_val,
                            "downloaded": f"{pct_val:.1f}%",
                            "total": tot_match.group(1) if tot_match else "",
                            "speed": spd_match.group(1) if spd_match else "",
                            "eta": eta_match.group(1) if eta_match else ""
                        })
            process.stdout.close()
            returncode = process.wait()

            if os.path.exists(output_path) and os.path.getsize(output_path) > 10000:
                logger.info(f"Full raw video downloaded successfully ({mode_label}, {os.path.getsize(output_path)} bytes)")
                return str(output_path)

            if use_cookies:
                logger.warning(f"Full raw video download with cookies exited with code {returncode}. Retrying in guest mode...")

    raise RuntimeError("Failed to download raw video. Please check your cookies or network connection.")


_NON_REDUPLICATION_WORDS = {
    'mama', 'papa', 'caca', 'dada', 'koko', 'kuku', 'pipi', 'susu', 'baba', 'nana', 'tata',
    'noon', 'good', 'feed', 'peep', 'seek', 'book', 'look', 'took', 'foot', 'root', 'soot',
    'boot', 'cool', 'fool', 'pool', 'tool', 'wool', 'boom', 'doom', 'zoom', 'room', 'moon',
    'soon', 'loop', 'poop', 'poor', 'door', 'floor', 'beef', 'jeep', 'keep', 'weep', 'deep'
}


def format_indonesian_reduplication(text: str) -> str:
    """
    Normalizes Indonesian reduplication words and common spacing patterns:
    1. Spaced duplicate words: 'lari lari' -> 'lari-lari', 'jalan jalan' -> 'jalan-jalan'
    2. Glued duplicate words: 'larilari' -> 'lari-lari', 'jalanjalan' -> 'jalan-jalan', 'tibatiba' -> 'tiba-tiba'
    3. Stuck punctuation spacing: 'kata,kata' -> 'kata, kata'
    """
    if not text:
        return ""

    def _replace_spaced_dup(m):
        word = m.group(1)
        if word.lower() in _NON_REDUPLICATION_WORDS:
            return m.group(0)
        return f"{word}-{word}"

    formatted = re.sub(r'\b([a-zA-Z]{3,})\s+\1\b', _replace_spaced_dup, text, flags=re.IGNORECASE)

    def _replace_glued_dup(m):
        match_str = m.group(1)
        length = len(match_str)
        if length % 2 == 0 and length >= 6:
            half = length // 2
            part1 = match_str[:half]
            part2 = match_str[half:]
            if part1.lower() == part2.lower() and part1.lower() not in _NON_REDUPLICATION_WORDS:
                return f"{part1}-{part2}"
        return match_str

    formatted = re.sub(r'\b([a-zA-Z]{3,})\b', _replace_glued_dup, formatted)
    formatted = re.sub(r'([a-zA-Z0-9])([,\.!?:;])([a-zA-Z0-9])', r'\1\2 \3', formatted)
    return formatted


def is_laughter_token(token: str) -> bool:
    """
    Checks if a token is purely a non-lexical laughter or filler token.
    """
    if not token:
        return False
    clean = re.sub(r'[^a-zA-Z]', '', token.lower())
    if not clean:
        return False
    if re.fullmatch(r'(?:wk+|ha+|he+|hi+|ck+|wkwk+|haha+|hehe+|hihi+|ckck+|huhu+)+', clean):
        return True
    if clean in ("laughter", "laughs", "laughing", "tertawa", "ketawa", "giggle", "snicker", "snickering"):
        return True
    return False


def clean_caption_text(text: str) -> str:
    """
    Cleans transcripted subtitle/caption text by:
    1. Removing sound/action tags like [LAUGHTER], [APPLAUSE], [MUSIC], (laughter), *cheering*.
    2. Removing common sound effect and laughter words (wkwk, haha, etc.).
    3. Stripping all symbols EXCEPT '.', ',', '%', '&', '$', '?', '-' (preserving hyphens for Indonesian reduplication).
    4. Applying Indonesian reduplication formatting ('larilari' -> 'lari-lari').
    5. Normalizing whitespace.
    """
    if not text:
        return ""
    # 1. Remove bracketed, parenthesized, or asterisk tags (e.g. [LAUGHTER], (music), *cheering*)
    t = re.sub(r'\[.*?\]|\(.*?\)|[\*].*?[\*]', ' ', text)
    # 2. Remove common unbracketed sound tags and laughter tokens
    t = re.sub(r'\b(laughter|applause|music|cheering|snickering|giggle|cough|laughs|laughing|tertawa|ketawa)\b', ' ', t, flags=re.IGNORECASE)
    t = re.sub(r'\b(?:wkwk[wka]*|haha[ha]*|hehe[he]*|hihi[hi]*|ckck[ck]*|wkwk+|haha+|hehe+|hihi+)\b', ' ', t, flags=re.IGNORECASE)
    # 3. Strip leading and trailing ellipses / periods (e.g. "...Stroavirus..." -> "Stroavirus")
    t = re.sub(r'^\s*[\.\,\…\:\;]+\s*', '', t)
    t = re.sub(r'\s*[\.\,\…\:\;]+\s*$', '', t)
    # 4. Remove all symbols except . , % & $ ? - (keep letters, digits, whitespace, . , % & $ ? -)
    t = re.sub(r'[^\w\s.,%&$?\-]|_', '', t)
    # 5. Collapse multiple spaces and trim
    t = re.sub(r'\s+', ' ', t).strip()
    # If the string consists purely of punctuation, clear it
    if re.fullmatch(r'[\.\,\%\&\$\?\- ]+', t):
        return ""
    # 6. Apply Indonesian reduplication formatting
    t = format_indonesian_reduplication(t)
    return t


def align_whisper_with_reference(
    whisper_words: List[Dict[str, Any]],
    fallback_transcript: Optional[List[Dict[str, Any]]],
    clip_start_time: float = 0.0,
    clip_end_time: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Dynamically aligns acoustic Whisper words with polished AI analysis transcript reference words.
    Uses SequenceMatcher / Subsequence alignment to:
    1. Lock onto anchor phrases (handling clips cut anywhere mid-speech, ignoring preceding or following context).
    2. Correct phonetic mishearings ('di layak' -> 'di layar', 'blending' -> 'branding', 'Berecharakter' -> 'Beri karakter').
    3. Adopt clean punctuation, proper Indonesian spacing, and proper noun capitalization from the analysis transcript.
    4. Perfectly preserve Whisper's acoustic millisecond start/end timestamps.
    """
    if not whisper_words or not fallback_transcript:
        return whisper_words

    ref_lines: List[str] = []
    for line in fallback_transcript:
        l_text = line.get("text", "").strip()
        if not l_text:
            continue
        l_start = float(line.get("start", 0.0))
        l_end = float(line.get("end", l_start + 5.0))
        if clip_end_time > clip_start_time:
            # Include lines within 15s window around the clip
            if l_end < clip_start_time - 15.0 or l_start > clip_end_time + 15.0:
                continue
        ref_lines.append(clean_caption_text(l_text))

    if not ref_lines:
        ref_lines = [clean_caption_text(line.get("text", "")) for line in fallback_transcript if line.get("text")]

    ref_text = " ".join(ref_lines)
    ref_tokens = [tok for tok in ref_text.split() if tok]
    if not ref_tokens:
        return whisper_words

    def norm(w: str) -> str:
        return re.sub(r'[^a-zA-Z0-9]', '', w).lower()

    norm_ref = [norm(w) for w in ref_tokens]
    norm_wh = [norm(w.get("word", "")) for w in whisper_words]

    import difflib
    matcher = difflib.SequenceMatcher(None, norm_ref, norm_wh, autojunk=False)
    opcodes = matcher.get_opcodes()

    aligned = [dict(w) for w in whisper_words]

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for r_idx, w_idx in zip(range(i1, i2), range(j1, j2)):
                aligned[w_idx]["word"] = ref_tokens[r_idx]
        elif tag == "replace":
            # 1-to-1 word replacement (e.g. 'layak' -> 'layar', 'blending' -> 'branding')
            if (i2 - i1) == (j2 - j1):
                for r_idx, w_idx in zip(range(i1, i2), range(j1, j2)):
                    rw = norm_ref[r_idx]
                    ww = norm_wh[w_idx]
                    if rw and ww:
                        sim = difflib.SequenceMatcher(None, rw, ww).ratio()
                        if sim >= 0.38 or len(rw) == len(ww):
                            aligned[w_idx]["word"] = ref_tokens[r_idx]
            # 1 word in Whisper replaced by multiple words in Ref (e.g. 'Berecharakter' -> 'Beri karakter', 'misalkan' -> 'misal kan')
            elif (j2 - j1) == 1 and (i2 - i1) > 1:
                joined_ref = "".join(norm_ref[i1:i2])
                if difflib.SequenceMatcher(None, joined_ref, norm_wh[j1]).ratio() >= 0.55:
                    aligned[j1]["word"] = " ".join(ref_tokens[i1:i2])
            # Multiple words in Whisper replaced by multiple words in Ref
            elif (j2 - j1) > 1 and (i2 - i1) >= 1:
                joined_wh = "".join(norm_wh[j1:j2])
                joined_ref = "".join(norm_ref[i1:i2])
                if difflib.SequenceMatcher(None, joined_ref, joined_wh).ratio() >= 0.55:
                    ref_slice = ref_tokens[i1:i2]
                    for offset, w_idx in enumerate(range(j1, j2)):
                        if offset < len(ref_slice):
                            aligned[w_idx]["word"] = ref_slice[offset]

    return aligned


def transcribe_clip_words(
    video_path: str,
    fallback_transcript: Optional[List[Dict[str, Any]]] = None,
    clip_start_time: float = 0.0,
    clip_end_time: float = 0.0,
    target_language: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    Transcribes word-level timestamps directly from the sliced clip audio using Whisper AI.
    Listens directly to the audio waveform of the sliced clip (0.0s = start of clip) for 100% acoustic accuracy.
    Applies explicit language constraints, custom Indonesian/English initial prompt context,
    condition_on_previous_text=False, and hallucination suppression to eliminate phantom/corrupted words.
    Falls back to transcript distribution only if Whisper AI is not available.
    """
    # Auto-detect language from fallback transcript if not explicitly provided
    if not target_language and fallback_transcript:
        try:
            from backend.utils.text import detect_transcript_language
            detected = detect_transcript_language(fallback_transcript[:50])
            if detected and detected.get("code") in ("id", "en"):
                target_language = detected["code"]
        except Exception:
            pass

    # 1. Primary: Run Whisper directly on sliced clip audio for exact acoustic timestamps
    whisper_model = get_whisper_model()
    if whisper_model is not None and os.path.exists(video_path):
        try:
            logger.info(f"Running Whisper acoustic word transcription on: {os.path.basename(video_path)} (target_language={target_language})...")

            if target_language == "id":
                base_prompt = "Transkrip percakapan video dalam Bahasa Indonesia. Kosakata percakapan, gaming, dan santai."
            elif target_language == "en":
                base_prompt = "Video dialogue transcript in English. Conversational, gaming, and clear speech."
            else:
                base_prompt = "Transkrip video percakapan Bahasa Indonesia atau English."

            # Do NOT pass the clip's own speech into initial_prompt!
            # In OpenAI Whisper, initial_prompt is treated as PRECEDING already-spoken text.
            # Passing clip lines causes Whisper to hallucinate that the first 6 seconds were already spoken
            # and skip straight to subsequent sentences (causing the 6-second silent delay bug).
            initial_prompt = base_prompt

            transcribe_kwargs: Dict[str, Any] = {
                "word_timestamps": True,
                "fp16": False,
                "verbose": False,
                "condition_on_previous_text": False,  # Prevents repetition loops and hallucinations across silence
                "initial_prompt": initial_prompt,
            }
            if target_language in ("id", "en"):
                transcribe_kwargs["language"] = target_language

            result = None
            with _WHISPER_LOCK, heavy_cpu_guard():
                apply_torch_thread_cap()
                try:
                    result = whisper_model.transcribe(
                        video_path,
                        **transcribe_kwargs
                    )
                except RuntimeError as re_err:
                    logger.warning(f"Whisper word_timestamps failed ({re_err}). Retrying with standard segment timestamps...")
                    transcribe_kwargs["word_timestamps"] = False
                    result = whisper_model.transcribe(
                        video_path,
                        **transcribe_kwargs
                    )

            words = []
            if result:
                for segment in result.get("segments", []):
                    seg_words = segment.get("words", [])
                    if seg_words:
                        for w in seg_words:
                            word_clean = clean_caption_text(w.get("word", "").strip())
                            if is_laughter_token(word_clean):
                                continue
                            # Skip ellipses, single punctuation, or empty tokens
                            if word_clean and word_clean not in (".", "..", "...", ",", "?", "-"):
                                st = max(0.0, float(w.get("start", 0.0)))
                                et = max(st + 0.12, float(w.get("end", st + 0.25)))
                                words.append({
                                    "word": word_clean,
                                    "start": round(st, 2),
                                    "end": round(et, 2)
                                })
                    else:
                        # Segment timestamps fallback: interpolate words across start and end
                        seg_text = clean_caption_text(segment.get("text", "").strip())
                        seg_st = max(0.0, float(segment.get("start", 0.0)))
                        seg_et = max(seg_st + 0.5, float(segment.get("end", seg_st + 2.0)))
                        tokens = [tok for tok in seg_text.split() if not is_laughter_token(tok)]
                        if tokens:
                            step_dur = (seg_et - seg_st) / len(tokens)
                            for idx, tok in enumerate(tokens):
                                w_st = seg_st + (idx * step_dur)
                                w_et = w_st + max(0.15, step_dur * 0.95)
                                words.append({
                                    "word": tok,
                                    "start": round(w_st, 2),
                                    "end": round(w_et, 2)
                                })

            if words:
                logger.info(f"Whisper successfully transcribed {len(words)} acoustic words for clip.")
                if fallback_transcript:
                    try:
                        words = align_whisper_with_reference(words, fallback_transcript, clip_start_time, clip_end_time)
                        logger.info(f"Polished {len(words)} Whisper acoustic words with AI analysis reference alignment.")
                    except Exception as align_err:
                        logger.warning(f"Error aligning Whisper words with reference transcript: {align_err}")
                return words
        except Exception as e:
            logger.warning(f"Whisper acoustic transcription error: {e}")

    # 2. Secondary fallback: Use fallback_transcript if Whisper model is unavailable
    if fallback_transcript:
        words = []
        for line in fallback_transcript:
            line_text = line.get("text", "").strip()
            if not line_text:
                continue

            cleaned_line = clean_caption_text(line_text)
            if not cleaned_line:
                continue

            l_start = float(line.get("start", 0.0))
            if "end" in line and float(line.get("end", 0.0)) > l_start:
                l_end = float(line.get("end", 0.0))
            elif "duration" in line and float(line.get("duration", 0.0)) > 0:
                l_end = l_start + float(line.get("duration", 0.0))
            else:
                words_cnt = max(1, len(cleaned_line.split()))
                l_end = l_start + max(1.8, words_cnt * 0.38)

            if clip_end_time > clip_start_time:
                if l_end < clip_start_time - 0.5 or l_start > clip_end_time + 0.5:
                    continue
                rel_start = max(0.0, l_start - clip_start_time)
                rel_end = max(rel_start + 0.15, l_end - clip_start_time)
            else:
                rel_start = max(0.0, l_start)
                rel_end = max(rel_start + 0.15, l_end)

            line_words = cleaned_line.split()
            if not line_words:
                continue
            # Natural speech timing calibration: respect line duration unless trailing silence is detected
            raw_line_dur = max(0.4, rel_end - rel_start)
            max_plausible_dur = len(line_words) * 0.52 + 0.25
            spoken_dur = min(raw_line_dur, max_plausible_dur)
            weights = [max(2, len(re.sub(r'[^a-zA-Z0-9]', '', w)) or len(w)) for w in line_words]
            total_w = sum(weights) or 1
            cur_s = rel_start
            for i, w in enumerate(line_words):
                w_dur = max(0.14, min(0.60, spoken_dur * (weights[i] / total_w)))
                w_e = cur_s + w_dur
                words.append({
                    "word": w,
                    "start": round(cur_s, 2),
                    "end": round(w_e, 2)
                })
                cur_s = w_e
        if words:
            logger.info(f"Fallback: using transcript words for clip range [{clip_start_time:.1f}s -> {clip_end_time:.1f}s].")
            return words

    return []


def format_ass_timestamp(seconds: float) -> str:
    """Format seconds into ASS timestamp format: H:MM:SS.cs"""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    cs = int(round((seconds - int(seconds)) * 100))
    if cs >= 100:
        cs = 99
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def apply_text_case(text: str, mode: str) -> str:
    """Applies uppercase, capitalize (Title Case), or lowercase to text."""
    clean = text.strip()
    if mode == "uppercase":
        return clean.upper()
    elif mode == "lowercase":
        return clean.lower()
    elif mode == "capitalize":
        return clean.title()
    return clean


def wrap_title_smart(text: str, max_single_len: int = 22, lines_mode: str = "auto") -> Tuple[str, int]:
    """
    Wraps title cleanly into 1, 2, or 3 balanced lines separated by \\N.
    Supports explicit lines_mode: 'auto', '1', '2', or '3'.
    Strictly caps at 3 lines max (never 4 lines).
    Prevents orphan single-word lines (widow words) when total words >= 4.
    Preserves manual newlines if present (collapsed to max 3 lines with anti-orphan balancing).
    Returns (formatted_title, line_count).
    """
    raw = text.strip()
    if not raw:
        return "", 1

    # Preserve manual newlines if the user specifically broke lines, capped at max 3 lines
    if "\n" in raw:
        lines = [l.strip() for l in raw.split("\n") if l.strip()]
        while len(lines) > 3:
            lines[-2] = lines[-2] + " " + lines[-1]
            lines.pop()
        # Prevent 1-word orphan line if multiple lines exist and total words >= 4
        all_manual_words = sum(len(l.split()) for l in lines)
        if all_manual_words >= 4:
            for idx in range(len(lines)):
                w_list = lines[idx].split()
                if len(w_list) == 1:
                    if idx > 0:
                        prev_w = lines[idx - 1].split()
                        if len(prev_w) > 2:
                            w_list.insert(0, prev_w.pop())
                            lines[idx - 1] = " ".join(prev_w)
                            lines[idx] = " ".join(w_list)
                    elif idx < len(lines) - 1:
                        next_w = lines[idx + 1].split()
                        if len(next_w) > 2:
                            w_list.append(next_w.pop(0))
                            lines[idx + 1] = " ".join(next_w)
                            lines[idx] = " ".join(w_list)
        return "\\N".join(lines), len(lines)

    words = raw.split()
    total_words = len(words)
    total_len = len(raw)

    if str(lines_mode) == "1":
        return raw, 1

    if str(lines_mode) == "2":
        if total_words <= 1:
            return raw, 1
        best_diff = float("inf")
        best_split = max(1, total_words // 2)
        for k in range(1, total_words):
            l1 = " ".join(words[:k])
            l2 = " ".join(words[k:])
            diff = abs(len(l1) - len(l2))
            if diff < best_diff:
                best_diff = diff
                best_split = k
        return f"{' '.join(words[:best_split])}\\N{' '.join(words[best_split:])}", 2

    if str(lines_mode) == "3":
        if total_words <= 1:
            return raw, 1
        if total_words == 2:
            return "\\N".join(words), 2
        best_score = float("inf")
        best_split = (1, 2)
        for i in range(1, total_words - 1):
            for j in range(i + 1, total_words):
                l1 = " ".join(words[:i])
                l2 = " ".join(words[i:j])
                l3 = " ".join(words[j:])
                lengths = [len(l1), len(l2), len(l3)]
                score = max(lengths) - min(lengths)
                if score < best_score:
                    best_score = score
                    best_split = (i, j)
        i, j = best_split
        return f"{' '.join(words[:i])}\\N{' '.join(words[i:j])}\\N{' '.join(words[j:])}", 3

    # Default 'auto':
    if total_words <= 1 or total_len <= max_single_len:
        return raw, 1
    if total_words == 2:
        return "\\N".join(words), 2
    if total_words == 3:
        if total_len <= max_single_len:
            return raw, 1
        return f"{words[0]} {words[1]}\\N{words[2]}", 2

    # For >= 4 words: strictly 2 or 3 lines max, and NEVER leave 1 lonely word on any line
    # (Each line will have at least 2 words)
    target_lines = 3 if (total_words >= 6 and total_len > max_single_len * 1.2) else 2

    if target_lines == 2:
        best_diff = float("inf")
        best_split = total_words // 2
        for k in range(2, total_words - 1):
            l1 = " ".join(words[:k])
            l2 = " ".join(words[k:])
            diff = abs(len(l1) - len(l2))
            if diff < best_diff:
                best_diff = diff
                best_split = k
        lines = [" ".join(words[:best_split]), " ".join(words[best_split:])]
        return "\\N".join(lines), 2
    else:
        best_score = float("inf")
        best_split = (2, 4)
        for i in range(2, total_words - 3):
            for j in range(i + 2, total_words - 1):
                l1 = " ".join(words[:i])
                l2 = " ".join(words[i:j])
                l3 = " ".join(words[j:])
                lengths = [len(l1), len(l2), len(l3)]
                score = max(lengths) - min(lengths)
                if score < best_score:
                    best_score = score
                    best_split = (i, j)
        i, j = best_split
        lines = [" ".join(words[:i]), " ".join(words[i:j]), " ".join(words[j:])]
        return "\\N".join(lines), 3


def is_emoji_char(ch: str) -> bool:
    """Checks if a character is an emoji, symbol, or emoji presentation modifier."""
    code = ord(ch)
    if (0x1F000 <= code <= 0x1FAFF or
        0x2600 <= code <= 0x27BF or
        0x2300 <= code <= 0x23FF or
        0x2B50 <= code <= 0x2B55 or
        code == 0x200D or
        0xFE00 <= code <= 0xFE0F or
        code == 0x20E3):
        return True
    cat = unicodedata.category(ch)
    return cat in ('So', 'Sk')


def has_emoji(text: Optional[str]) -> bool:
    """Returns True if the string contains one or more emoji characters."""
    if not text:
        return False
    return any(is_emoji_char(ch) for ch in text)


def split_text_and_emojis(text: str) -> List[Tuple[str, str]]:
    """Splits text into contiguous runs of ('emoji', text) and ('text', text)."""
    segments = []
    if not text:
        return segments
    current_type = None
    current_buf = []
    for ch in text:
        t = 'emoji' if is_emoji_char(ch) else 'text'
        if current_type is None:
            current_type = t
            current_buf.append(ch)
        elif t == current_type:
            current_buf.append(ch)
        else:
            segments.append((current_type, "".join(current_buf)))
            current_type = t
            current_buf = [ch]
    if current_buf:
        segments.append((current_type, "".join(current_buf)))
    return segments


def get_font(font_name: str, size: int) -> ImageFont.FreeTypeFont:
    """Resolves font with fallback to Outfit, Montserrat, or default font."""
    fonts_dir = str(FONTS_DIR)
    clean_name = font_name.replace(".ttf", "").replace(".otf", "").strip() if font_name else "Outfit"
    for ext in [".ttf", ".otf", ""]:
        for name_candidate in [clean_name, font_name]:
            p = os.path.join(fonts_dir, f"{name_candidate}{ext}")
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, size)
                except Exception:
                    pass
    for fb in ["Outfit.ttf", "Montserrat.ttf", "Inter.ttf"]:
        p_fb = os.path.join(fonts_dir, fb)
        if os.path.exists(p_fb):
            try:
                return ImageFont.truetype(p_fb, size)
            except Exception:
                pass
    return ImageFont.load_default()


def get_emoji_font(size: int) -> Optional[ImageFont.FreeTypeFont]:
    """Finds and loads a color emoji font (seguiemj.ttf, NotoColorEmoji.ttf, etc.)."""
    env_emoji = os.environ.get("EMOJI_FONT_PATH", "").strip()
    candidates = [
        env_emoji if env_emoji else None,
        str(FONTS_DIR / "seguiemj.ttf"),
        str(FONTS_DIR / "NotoColorEmoji.ttf"),
        "C:/Windows/Fonts/seguiemj.ttf",
        "/usr/share/fonts/truetype/noto/NotoColorEmoji.ttf",
        "/usr/share/fonts/google-noto-color-emoji/NotoColorEmoji.ttf",
        "/usr/share/fonts/opentype/noto/NotoColorEmoji.otf",
        "/usr/share/fonts/truetype/ancient-scripts/Symbola_hint.ttf",
    ]
    for c in candidates:
        if c and os.path.exists(c):
            try:
                return ImageFont.truetype(c, size)
            except Exception as e:
                logger.debug(f"Could not load emoji font {c}: {e}")
    return None


def get_ffmpeg_safe_font_path(font_name: str = "Montserrat") -> str:
    """Returns an escaped font file path safe for FFmpeg drawtext filter to avoid Fontconfig errors on Windows."""
    fonts_dir = Path(FONTS_DIR)
    clean_name = font_name.replace(".ttf", "").replace(".otf", "").strip() if font_name else "Montserrat"
    candidates = [
        fonts_dir / f"{clean_name}.ttf",
        fonts_dir / f"{clean_name}.otf",
        fonts_dir / "Montserrat.ttf",
        fonts_dir / "Inter.ttf",
        fonts_dir / "Poppins.ttf",
        fonts_dir / "Bebas Neue.ttf",
        fonts_dir / "Anton.ttf",
    ]
    for c in candidates:
        if c.exists():
            clean = str(c.resolve()).replace("\\", "/")
            return clean.replace(":", "\\:")
    win_font = Path("C:/Windows/Fonts/arial.ttf")
    if win_font.exists():
        clean = str(win_font.resolve()).replace("\\", "/")
        return clean.replace(":", "\\:")
    return ""


def _parse_hex_rgb(hex_str: Optional[str], default_rgb: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    """Parses #RGB or #RRGGBB hex color strings safely into an (r, g, b) tuple."""
    h = (hex_str or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) < 6:
        return default_rgb
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return default_rgb


def _render_text_watermark_image(
    text: str,
    font_name: str = "Montserrat",
    font_size: int = 48,
    font_color: Tuple[int, int, int] = (255, 255, 255),
    border_color: Tuple[int, int, int] = (0, 0, 0),
    border_width: int = 2,
) -> Optional[Image.Image]:
    """Renders text watermark (handles, labels, hashtags, emojis) to an RGBA PIL Image."""
    clean_text = str(text or "").strip()
    if not clean_text:
        return None

    text_font = get_font(font_name, font_size)
    emoji_font = get_emoji_font(int(font_size * 0.90))

    segments = split_text_and_emojis(clean_text)
    if not segments:
        segments = [('text', clean_text)]

    temp_img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    temp_draw = ImageDraw.Draw(temp_img)

    seg_widths = []
    max_h = 0
    for kind, chunk in segments:
        f = emoji_font if (kind == 'emoji' and emoji_font) else text_font
        bbox = temp_draw.textbbox((0, 0), chunk, font=f)
        w = max(1, bbox[2] - bbox[0])
        h = max(1, bbox[3] - bbox[1])
        seg_widths.append(w)
        max_h = max(max_h, h)

    safe_bw = max(0, int(border_width))
    total_w = sum(seg_widths)
    pad = max(6, int(font_size * 0.20))
    canvas_w = total_w + (pad * 2) + (safe_bw * 4)
    canvas_h = max_h + (pad * 2) + (safe_bw * 4)

    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cur_x = pad + safe_bw
    y_pos = pad + safe_bw

    for (kind, chunk), w in zip(segments, seg_widths):
        if kind == 'emoji' and emoji_font:
            draw.text((cur_x, y_pos), chunk, font=emoji_font, embedded_color=True)
        elif safe_bw > 0:
            draw.text(
                (cur_x, y_pos),
                chunk,
                font=text_font,
                fill=(*font_color, 255),
                stroke_width=safe_bw,
                stroke_fill=(*border_color, 235),
            )
        else:
            draw.text(
                (cur_x, y_pos),
                chunk,
                font=text_font,
                fill=(*font_color, 255),
            )
        cur_x += w

    return img


def render_text_watermark_png(
    text: str,
    output_png_path: str,
    font_name: str = "Montserrat",
    font_size: int = 48,
    font_color: Tuple[int, int, int] = (255, 255, 255),
    border_color: Tuple[int, int, int] = (0, 0, 0),
    border_width: int = 2
) -> Optional[str]:
    """
    Renders text watermark (handles, usernames, hashtags, emojis) to a transparent PNG.
    Guarantees 100% immune to Fontconfig errors on Windows/Linux/Docker and supports color emojis.
    """
    img = _render_text_watermark_image(
        text=text,
        font_name=font_name,
        font_size=font_size,
        font_color=font_color,
        border_color=border_color,
        border_width=border_width,
    )
    if img is None:
        return None
    os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
    img.save(output_png_path, "PNG")
    return output_png_path


def render_composite_source_watermark_png(
    label_text: str,
    label_position: str,
    base_img: Optional[Image.Image],
    output_png_path: str,
    canvas_w: int = 1080,
    wm_size: float = 20.0,
    label_color: Optional[str] = "#f8fafc",
    label_outline_width: float = 2.0,
    label_outline_color: Optional[str] = "#0f172a",
) -> Optional[str]:
    """Composites source attribution label ('Sumber : YouTube Channel', etc.) with logo/badge/handle PNG."""
    clean_label = str(label_text or "").strip()
    if not clean_label:
        if base_img is None:
            return None
        os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
        base_img.save(output_png_path, "PNG")
        return output_png_path

    label_font_px = max(22, min(96, int(round(canvas_w * (max(5.0, float(wm_size)) / 100.0) * 0.11))))
    raw_outline_w = float(label_outline_width if label_outline_width is not None else 2.0)
    border_w = 0 if raw_outline_w <= 0 else max(1, int(round(raw_outline_w * max(1.0, label_font_px / 28.0))))
    fg_rgb = _parse_hex_rgb(label_color, (248, 250, 252))
    outline_rgb = _parse_hex_rgb(label_outline_color, (15, 23, 42))
    label_img = _render_text_watermark_image(
        text=clean_label,
        font_name="Montserrat",
        font_size=label_font_px,
        font_color=fg_rgb,
        border_color=outline_rgb,
        border_width=border_w,
    )
    if label_img is None and base_img is None:
        return None
    if label_img is None:
        os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
        base_img.save(output_png_path, "PNG")
        return output_png_path
    if base_img is None:
        os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
        label_img.save(output_png_path, "PNG")
        return output_png_path

    pos = (label_position or "top").lower().strip()
    gap = max(6, int(round(label_font_px * 0.25)))

    if pos == "left":
        comp_w = label_img.width + gap + base_img.width
        comp_h = max(label_img.height, base_img.height)
        comp = Image.new("RGBA", (comp_w, comp_h), (0, 0, 0, 0))
        comp.paste(label_img, (0, (comp_h - label_img.height) // 2), mask=label_img)
        comp.paste(base_img, (label_img.width + gap, (comp_h - base_img.height) // 2), mask=base_img)
    elif pos == "bottom":
        comp_w = max(label_img.width, base_img.width)
        comp_h = base_img.height + gap + label_img.height
        comp = Image.new("RGBA", (comp_w, comp_h), (0, 0, 0, 0))
        comp.paste(base_img, ((comp_w - base_img.width) // 2, 0), mask=base_img)
        comp.paste(label_img, ((comp_w - label_img.width) // 2, base_img.height + gap), mask=label_img)
    else:
        comp_w = max(label_img.width, base_img.width)
        comp_h = label_img.height + gap + base_img.height
        comp = Image.new("RGBA", (comp_w, comp_h), (0, 0, 0, 0))
        comp.paste(label_img, ((comp_w - label_img.width) // 2, 0), mask=label_img)
        comp.paste(base_img, ((comp_w - base_img.width) // 2, label_img.height + gap), mask=base_img)

    os.makedirs(os.path.dirname(os.path.abspath(output_png_path)), exist_ok=True)
    comp.save(output_png_path, "PNG")
    return output_png_path


def render_title_overlay_png(
    title_text: str,
    output_png_path: str,
    font_name: str = "Montserrat",
    target_aspect_ratio: str = "9:16",
    font_size_preset: str = "medium",
    text_case: str = "uppercase",
    title_position: str = "auto",
    title_y_percent: Optional[float] = None,
    canvas_w: int = 1080,
    canvas_h: int = 1920,
    title_font_size_preset: Optional[str] = None,
    streamer_preset: Optional[str] = "none",
    title_font_name: Optional[str] = None,
    title_font_size_px: Optional[int] = None,
    title_text_case: Optional[str] = None,
    title_x_percent: Optional[float] = 50.0,
    title_lines_mode: Optional[str] = "auto",
    title_bg_enabled: bool = False,
    title_bg_color: Optional[str] = "#000000",
    title_bg_opacity: Optional[float] = 80.0,
    title_outline_width: Optional[float] = None,
    title_outline_color: Optional[str] = None
) -> Optional[str]:
    """
    Renders the title with full-color emojis and bold styled typography into a transparent
    1080x1920 PNG overlay for seamless FFmpeg compositing.
    Supports title_lines_mode ('auto', '1', '2', '3') and optional title background box.
    """
    if not title_text or title_position == "none":
        return None

    effective_title_font = title_font_name or font_name or "Montserrat"
    effective_title_case = title_text_case or text_case or "uppercase"
    effective_title_preset = (title_font_size_preset or font_size_preset or "medium").lower()

    if effective_title_preset == "small":
        max_wrap_len = 24
    elif effective_title_preset == "big":
        max_wrap_len = 13
    else:  # medium
        max_wrap_len = 19

    # Format Title & Determine Line Count
    formatted_title, title_line_count = wrap_title_smart(
        apply_text_case(title_text, effective_title_case),
        max_single_len=max_wrap_len,
        lines_mode=title_lines_mode or "auto"
    )

    if not formatted_title:
        return None

    # Distinct, calibrated title font sizes based on preset or explicit px
    # Scaled by 1.30x so export perfectly matches the live framing preview (WYSIWYG)
    if title_font_size_px and int(title_font_size_px) > 0:
        if target_aspect_ratio == "16:9_landscape":
            title_font_size = max(24, int(round(int(title_font_size_px) * 1.30 * (1080 / 1920))))
        else:
            title_font_size = max(24, int(round(int(title_font_size_px) * 1.30)))
    elif effective_title_preset == "small":
        title_font_size = 58 if title_line_count >= 3 else 68
    elif effective_title_preset == "big":
        title_font_size = 106 if title_line_count >= 3 else 124
    else:  # medium
        title_font_size = 82 if title_line_count >= 3 else 94

    # Create dummy draw to measure line widths and prevent edge overflow
    temp_draw = ImageDraw.Draw(Image.new("RGBA", (canvas_w, canvas_h)))
    text_font = get_font(effective_title_font, title_font_size)
    emoji_font = get_emoji_font(int(title_font_size * 0.90))

    lines = [l.strip() for l in formatted_title.split("\\N") if l.strip()]
    if not lines:
        lines = [formatted_title]

    # Measure maximum line width to prevent clipping off screen edges
    max_line_w = 0
    for line in lines:
        seg_w = 0
        for kind, chunk in split_text_and_emojis(line):
            f = emoji_font if (kind == 'emoji' and emoji_font) else text_font
            bbox = temp_draw.textbbox((0, 0), chunk, font=f)
            seg_w += (bbox[2] - bbox[0])
        max_line_w = max(max_line_w, seg_w)

    # Safe title width: ensure 11-13% side margins (~74-78% of canvas) so text never touches screen edges or looks oversized
    max_allowed_w = int(canvas_w * (0.74 if title_bg_enabled else 0.78))
    if max_line_w > max_allowed_w and max_line_w > 0:
        scale_factor = max_allowed_w / max_line_w
        title_font_size = max(24, int(title_font_size * scale_factor))
        text_font = get_font(effective_title_font, title_font_size)
        emoji_font = get_emoji_font(int(title_font_size * 0.90))

    # Content boundaries for aspect ratios
    if target_aspect_ratio == "16:9_landscape":
        content_top = 0
        content_bot = 1080
    elif streamer_preset == "split_top_cam":
        if target_aspect_ratio == "16:9":
            content_top = 352
            content_bot = 1568
        elif target_aspect_ratio == "4:3":
            content_top = 150
            content_bot = 1770
        else:  # 1:1 and 9:16
            content_top = 0
            content_bot = 1920
    else:
        if target_aspect_ratio == "1:1":
            content_top = 420
            content_bot = 1500
        elif target_aspect_ratio == "4:3":
            content_top = 555
            content_bot = 1365
        elif target_aspect_ratio == "16:9":
            content_top = 656
            content_bot = 1264
        else:  # 9:16
            content_top = 0
            content_bot = 1920

    line_step = int(title_font_size * 1.15)
    pad_h = int(title_font_size * 0.40)
    pad_v = int(title_font_size * 0.22)
    radius = int(title_font_size * 0.22)

    est_title_h = int((title_line_count - 1) * line_step + title_font_size * 1.15)

    # Title Positioning (100% WYSIWYG matching framing preview):
    if target_aspect_ratio == "16:9_landscape":
        effective_title_y_pct = float(title_y_percent) if title_y_percent is not None else (5.5 if title_line_count >= 3 else (6.5 if title_line_count == 2 else 8.0))
        if abs(effective_title_y_pct - 50.0) < 0.1:
            title_y = max(10, min(1000 - est_title_h - 10, int(round((1080 - est_title_h) / 2.0))))
        else:
            title_y = max(10, min(1000, int(round(1080 * (effective_title_y_pct / 100.0)))))
    elif title_y_percent is not None:
        effective_title_y_pct = float(title_y_percent)
        if abs(effective_title_y_pct - 50.0) < 0.1:
            title_y = max(10, min(1920 - est_title_h - 10, int(round((1920 - est_title_h) / 2.0))))
        else:
            title_y = max(10, min(1800, int(round(1920 * (effective_title_y_pct / 100.0)))))
    else:
        if streamer_preset == "split_top_cam":
            effective_title_y_pct = 3.5 if title_line_count >= 3 else 4.5
        elif target_aspect_ratio == "1:1":
            effective_title_y_pct = 11.5 if title_line_count >= 3 else (13.5 if title_line_count == 2 else 17.0)
        elif target_aspect_ratio == "4:3":
            effective_title_y_pct = 17.3 if title_line_count >= 3 else (19.3 if title_line_count == 2 else 23.6)
        elif target_aspect_ratio == "16:9":
            effective_title_y_pct = 22.6 if title_line_count >= 3 else (24.5 if title_line_count == 2 else 28.8)
        else:  # 9:16
            effective_title_y_pct = 12.0 if title_line_count >= 3 else (14.5 if title_line_count == 2 else 17.0)
        title_y = max(10, min(1800, int(round(1920 * (effective_title_y_pct / 100.0)))))

    # Create transparent canvas
    img = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    if title_outline_width is not None and float(title_outline_width) > 0:
        stroke_width = max(1, int(round(float(title_outline_width) * 1.2)))
    else:
        stroke_width = max(2, int(title_font_size * 0.04)) if title_outline_width is None else 0
    shadow_offset = max(2, int(title_font_size * 0.025)) if (stroke_width > 0 and not title_bg_enabled) else 0

    # Reference baseline height for uppercase text
    t_ref_bbox = draw.textbbox((0, 0), "HGY", font=text_font)
    t_ref_mid = (t_ref_bbox[1] + t_ref_bbox[3]) / 2.0

    def _parse_rgba(hex_str: str, op_pct: float = 80.0):
        h = (hex_str or "#000000").lstrip('#')
        if len(h) == 3:
            h = "".join([c * 2 for c in h])
        r = int(h[0:2], 16) if len(h) >= 2 else 0
        g = int(h[2:4], 16) if len(h) >= 4 else 0
        b = int(h[4:6], 16) if len(h) >= 6 else 0
        a = int(round(255 * (max(0.0, min(100.0, op_pct if op_pct is not None else 80.0)) / 100.0)))
        return (r, g, b, a)

    # 1. Precalculate line metrics and positions
    line_data = []
    t_x_pct = 50.0 if title_x_percent is None else float(title_x_percent)
    target_center_x = canvas_w * (t_x_pct / 100.0)

    for line_idx, line in enumerate(lines):
        line_top = title_y + (line_idx * line_step)
        segments = split_text_and_emojis(line)

        segment_widths = []
        for kind, chunk in segments:
            f = emoji_font if (kind == 'emoji' and emoji_font) else text_font
            bbox = draw.textbbox((0, 0), chunk, font=f)
            w = bbox[2] - bbox[0]
            segment_widths.append(w)

        total_line_w = sum(segment_widths)
        start_x = max(16.0, min(canvas_w - total_line_w - 16.0, target_center_x - (total_line_w / 2.0)))
        line_data.append({
            "line_top": line_top,
            "start_x": start_x,
            "total_line_w": total_line_w,
            "segments": segments,
            "segment_widths": segment_widths
        })

    # 2. Draw unified rounded background box behind all lines if enabled
    if title_bg_enabled and line_data:
        bg_fill = _parse_rgba(title_bg_color or "#000000", title_bg_opacity)
        min_box_x = min(d["start_x"] for d in line_data)
        max_box_x = max(d["start_x"] + d["total_line_w"] for d in line_data)
        box_top = line_data[0]["line_top"] - pad_v
        box_bottom = line_data[-1]["line_top"] + int(title_font_size * 1.15) + pad_v
        unified_box = [
            min_box_x - pad_h,
            box_top,
            max_box_x + pad_h,
            box_bottom
        ]
        draw.rounded_rectangle(unified_box, radius=radius, fill=bg_fill)

    # 3. Draw text and outline over the background box
    for ld in line_data:
        line_top = ld["line_top"]
        start_x = ld["start_x"]
        segments = ld["segments"]
        segment_widths = ld["segment_widths"]

        # Draw shadow only if background box is disabled
        if shadow_offset > 0:
            cur_x = start_x
            for (kind, chunk), w in zip(segments, segment_widths):
                if kind != 'emoji':
                    draw.text(
                        (cur_x + shadow_offset, line_top + shadow_offset),
                        chunk,
                        font=text_font,
                        fill=(0, 0, 0, 160),
                        stroke_width=stroke_width,
                        stroke_fill=(0, 0, 0, 160)
                    )
                cur_x += w

        # Draw stroke outline and text / emoji glyphs
        cur_x = start_x
        for (kind, chunk), w in zip(segments, segment_widths):
            if kind == 'emoji' and emoji_font:
                e_bbox = draw.textbbox((0, 0), chunk, font=emoji_font)
                e_mid = (e_bbox[1] + e_bbox[3]) / 2.0
                offset_y = t_ref_mid - e_mid

                draw.text(
                    (cur_x, line_top + offset_y),
                    chunk,
                    font=emoji_font,
                    embedded_color=True
                )
            else:
                title_stroke_color = _parse_rgba(title_outline_color or "#000000", 100.0) if title_outline_color else (0, 0, 0, 255)
                draw.text(
                    (cur_x, line_top),
                    chunk,
                    font=text_font,
                    fill=(255, 255, 255, 255),
                    stroke_width=stroke_width,
                    stroke_fill=title_stroke_color
                )
            cur_x += w

    os.makedirs(os.path.dirname(output_png_path), exist_ok=True)
    img.save(output_png_path, "PNG")
    return output_png_path


def escape_ass_text(text: str) -> str:
    """Escapes special ASS subtitle control characters (curly braces, backslashes) to prevent tag injection."""
    if not text:
        return ""
    return str(text).replace("{", "｛").replace("}", "｝").replace("\\", "＼")


def generate_ass_file(
    words: List[Dict[str, Any]],
    style_preset: str,
    font_name: str,
    output_ass_path: str,
    target_aspect_ratio: str = "9:16",
    font_size_preset: str = "medium",
    text_case: str = "uppercase",
    title_text: Optional[str] = None,
    title_position: str = "auto",
    title_duration: str = "entire",
    duration_seconds: float = 60.0,
    title_y_percent: Optional[float] = None,
    subtitle_y_percent: Optional[float] = None,
    subtitle_position_mode: str = "bottom",
    subtitle_center_y_percent: float = 50.0,
    skip_title: bool = False,
    title_font_size_preset: Optional[str] = None,
    streamer_preset: Optional[str] = "none",
    title_font_name: Optional[str] = None,
    font_size_px: Optional[int] = None,
    title_font_size_px: Optional[int] = None,
    title_text_case: Optional[str] = None,
    title_x_percent: Optional[float] = 50.0,
    subtitle_offset_seconds: Optional[float] = 0.0,
    words_per_chunk: Optional[int] = 0,
    subtitle_bg_enabled: bool = False,
    subtitle_bg_color: Optional[str] = "#000000",
    subtitle_bg_opacity: Optional[float] = 80.0,
    subtitle_bg_mode: Optional[str] = "full",
    subtitle_word_animation: Optional[str] = "stay",
    title_lines_mode: Optional[str] = "auto",
    title_bg_enabled: bool = False,
    title_bg_color: Optional[str] = "#000000",
    title_bg_opacity: Optional[float] = 80.0,
    subtitle_outline_width: Optional[float] = None,
    subtitle_outline_color: Optional[str] = None,
    title_outline_width: Optional[float] = None,
    title_outline_color: Optional[str] = None,
    hook_mode: Optional[str] = "normal",
    hook_teaser_duration: float = 0.0,
    hook_teaser_transition: Optional[str] = "split",
    custom_chunks: Optional[List[Dict[str, Any]]] = None
) -> str:
    """
    Generates an Advanced SubStation Alpha (.ass) subtitle and title file with karaoke / word-level animation.
    Enforces WrapStyle: 2 and short 1-to-3 word chunks so subtitles are ALWAYS strictly 1 line.
    Uses \\an2\\pos(540, Y) for bottom or \\an5\\pos(540, Y) for center to permanently freeze subtitle in place.
    Keeps title and subtitle snug and close to video content (top & bottom) without touching.
    Supports subtitle_position_mode ('bottom' | 'center') with custom center Y position.
    Supports subtitle and title background boxes (BorderStyle=3) with customizable color & opacity.
    """
    effective_title_preset = (title_font_size_preset or font_size_preset or "medium").lower()
    effective_title_case = title_text_case or text_case or "uppercase"

    if effective_title_preset == "small":
        max_wrap_len = 24
    elif effective_title_preset == "big":
        max_wrap_len = 13
    else:  # medium
        max_wrap_len = 19

    # 1. Format Title & Determine Line Count
    if title_text and title_position != "none":
        sanitized_title = escape_ass_text(apply_text_case(title_text, effective_title_case))
        formatted_title, title_line_count = wrap_title_smart(
            sanitized_title,
            max_single_len=max_wrap_len,
            lines_mode=title_lines_mode or "auto"
        )
    else:
        formatted_title, title_line_count = "", 1

    is_landscape = (target_aspect_ratio == "16:9_landscape")
    canvas_w = 1920 if is_landscape else 1080
    canvas_h = 1080 if is_landscape else 1920
    center_x = 960 if is_landscape else 540

    # 2. Font Sizes based on preset, with automatic scale-down for 3+ line titles
    if is_landscape:
        if font_size_preset == "small":
            sub_font_size = 40
        elif font_size_preset == "big":
            sub_font_size = 58
        else:
            sub_font_size = 48

        if effective_title_preset == "small":
            title_font_size = 38 if title_line_count >= 3 else 44
        elif effective_title_preset == "big":
            title_font_size = 64 if title_line_count >= 3 else 74
        else:
            title_font_size = 50 if title_line_count >= 3 else 58
    else:
        if font_size_preset == "small":
            sub_font_size = 65
        elif font_size_preset == "big":
            sub_font_size = 94
        else:  # medium
            sub_font_size = 78

        if effective_title_preset == "small":
            title_font_size = 65 if title_line_count >= 3 else 68
        elif effective_title_preset == "big":
            title_font_size = 106 if title_line_count >= 3 else 124
        else:  # medium
            title_font_size = 85 if title_line_count >= 3 else 94

    if font_size_px and int(font_size_px) > 0:
        sub_font_size = int(font_size_px)
    if title_font_size_px and int(title_font_size_px) > 0:
        if is_landscape:
            title_font_size = max(24, int(round(int(title_font_size_px) * 1.30 * (1080 / 1920))))
        else:
            title_font_size = max(24, int(round(int(title_font_size_px) * 1.30)))

    # 3. Content boundaries for aspect ratios
    if is_landscape:
        content_top = 0
        content_bot = 1080
    elif streamer_preset == "split_top_cam":
        if target_aspect_ratio == "16:9":
            content_top = 352
            content_bot = 1568
        elif target_aspect_ratio == "4:3":
            content_top = 150
            content_bot = 1770
        else:  # 1:1 and 9:16
            content_top = 0
            content_bot = 1920
    else:
        if target_aspect_ratio == "1:1":
            content_top = 420
            content_bot = 1500
        elif target_aspect_ratio == "4:3":
            content_top = 555
            content_bot = 1365
        elif target_aspect_ratio == "16:9":
            content_top = 656
            content_bot = 1264
        else:  # 9:16
            content_top = 0
            content_bot = 1920

    # Title line step matching 1.08x line height of live preview CSS box model
    line_step = int(title_font_size * 1.08)
    est_title_h = int(title_line_count * line_step)
    est_sub_h = int(sub_font_size * 1.08)
    sub_align = 5 if subtitle_position_mode == "center" else 2

    # Ensure title line width does not overflow screen edges in ASS
    title_lines_check = [l.strip() for l in formatted_title.split("\\N") if l.strip()]
    if title_lines_check:
        max_allowed_w = canvas_w - 70
        test_font = get_font(title_font_name or font_name, title_font_size)
        temp_draw = ImageDraw.Draw(Image.new("RGBA", (canvas_w, canvas_h)))
        max_w = 0
        for tl in title_lines_check:
            bbox = temp_draw.textbbox((0, 0), tl, font=test_font)
            max_w = max(max_w, bbox[2] - bbox[0])
        if max_w > max_allowed_w and max_w > 0:
            scale_factor = max_allowed_w / max_w
            title_font_size = max(30, int(title_font_size * scale_factor))
            line_step = int(title_font_size * 1.08)
            est_title_h = int(title_line_count * line_step)

    # Title Positioning (100% WYSIWYG matching framing preview):
    if is_landscape:
        effective_title_y_pct = float(title_y_percent) if title_y_percent is not None else (5.5 if title_line_count >= 3 else (6.5 if title_line_count == 2 else 8.0))
        title_y = max(10, min(1000, int(round(1080 * (effective_title_y_pct / 100.0)))))
    elif title_y_percent is not None:
        effective_title_y_pct = float(title_y_percent)
        title_y = max(10, min(1800, int(round(1920 * (effective_title_y_pct / 100.0)))))
    else:
        if streamer_preset == "split_top_cam":
            effective_title_y_pct = 3.5 if title_line_count >= 3 else 4.5
        elif target_aspect_ratio == "1:1":
            effective_title_y_pct = 11.5 if title_line_count >= 3 else (13.5 if title_line_count == 2 else 17.0)
        elif target_aspect_ratio == "4:3":
            effective_title_y_pct = 17.3 if title_line_count >= 3 else (19.3 if title_line_count == 2 else 23.6)
        elif target_aspect_ratio == "16:9":
            effective_title_y_pct = 22.6 if title_line_count >= 3 else (24.5 if title_line_count == 2 else 28.8)
        else:  # 9:16
            effective_title_y_pct = 12.0 if title_line_count >= 3 else (14.5 if title_line_count == 2 else 17.0)
        title_y = max(10, min(1800, int(round(1920 * (effective_title_y_pct / 100.0)))))

    # Subtitle Positioning:
    if is_landscape:
        if subtitle_position_mode == "center":
            sub_y = int(round(1080 * (subtitle_center_y_percent / 100.0)))
            sub_y = max(40, min(1040, sub_y))
        else:
            effective_sub_pct = float(subtitle_y_percent) if subtitle_y_percent is not None else 10.0
            sub_y = int(round(1080 * (1.0 - (effective_sub_pct / 100.0))))
            sub_y = max(40, min(1040, sub_y))
    elif subtitle_position_mode == "center":
        sub_y = int(round(1920 * (subtitle_center_y_percent / 100.0)))
        sub_y = max(content_top + 40, min(content_bot - 40, sub_y))
    else:
        # Bottom subtitle
        if subtitle_y_percent is not None:
            sub_y = int(round(1920 * (1.0 - (float(subtitle_y_percent) / 100.0))))
        else:
            if streamer_preset == "split_top_cam":
                default_sub_pct = 18.0 if (target_aspect_ratio in ["9:16", "1:1"]) else (10.0 if target_aspect_ratio == "4:3" else 18.0)
                sub_y = int(round(1920 * (1.0 - (default_sub_pct / 100.0))))
            else:
                default_sub_y = content_bot + est_sub_h + 12
                sub_y = default_sub_y

        if streamer_preset == "split_top_cam" or target_aspect_ratio in ("9:16", "9:16_split", "9:16_adaptive"):
            sub_y = max(60, min(1880, sub_y))
        else:
            min_safe_sub_y = content_bot + est_sub_h + 8
            sub_y = max(sub_y, min_safe_sub_y)

    # Preset color schemes (ASS uses &HAABBGGRR in hex)
    if style_preset == "viral_pop":
        primary_color = "&H00FFFFFF"
        outline_color = "&H00000000"
        back_color = "&H80000000"
        highlight_color = "&H0000E6FF"  # #FFE600 Lemon Yellow
        outline_w = 4.8
        shadow_w = 2.0
    elif style_preset == "beast_punch":
        primary_color = "&H00FFFFFF"
        outline_color = "&H00111111"
        back_color = "&HA0000000"
        highlight_color = "&H0066FF00"  # #00FF66 High-voltage Neon Green
        outline_w = 5.0
        shadow_w = 2.2
    elif style_preset == "cyber_violet":
        primary_color = "&H00FFFFFF"
        outline_color = "&H00330033"
        back_color = "&H80500050"
        highlight_color = "&H00EF46D9"  # #D946EF Vivid Magenta
        outline_w = 4.8
        shadow_w = 2.0
    elif style_preset == "fire_red":
        primary_color = "&H00FFFFFF"
        outline_color = "&H00000020"
        back_color = "&H90000060"
        highlight_color = "&H002E2EFF"  # #FF2E2E Blazing Fire Red
        outline_w = 4.8
        shadow_w = 2.0
    elif style_preset == "electric_cyan":
        primary_color = "&H00FFFFFF"
        outline_color = "&H00102020"
        back_color = "&H90002030"
        highlight_color = "&H00FFF000"  # #00F0FF Electric Cyan
        outline_w = 4.8
        shadow_w = 2.0
    elif style_preset == "golden_aura":
        primary_color = "&H00FFFFFF"
        outline_color = "&H000a1220"
        back_color = "&HA0001830"
        highlight_color = "&H0000B8FF"  # #FFB800 Warm Gold
        outline_w = 4.8
        shadow_w = 2.0
    else:  # clean_minimal or none
        primary_color = "&H00FFFFFF"
        outline_color = "&H00111111"
        back_color = "&HB0000000"
        highlight_color = "&H00E0E0E0"
        outline_w = 3.6
        shadow_w = 1.8

    # Helper to convert hex color (#000000) and opacity (0-100) to ASS color (&HAABBGGRR)
    def _hex_to_ass(hex_color: str, opacity_pct: float = 80.0) -> str:
        h = (hex_color or "#000000").lstrip('#')
        if len(h) == 3:
            h = "".join([c * 2 for c in h])
        rr = h[0:2] if len(h) >= 2 else "00"
        gg = h[2:4] if len(h) >= 4 else "00"
        bb = h[4:6] if len(h) >= 6 else "00"
        alpha_val = int(round((100.0 - max(0.0, min(100.0, opacity_pct if opacity_pct is not None else 80.0))) * 2.55))
        return f"&H{alpha_val:02X}{bb}{gg}{rr}&"

    if subtitle_bg_enabled:
        sub_box_color = _hex_to_ass(subtitle_bg_color or "#000000", subtitle_bg_opacity if subtitle_bg_opacity is not None else 80.0)
    else:
        sub_box_color = None

    sub_border_style = 1
    sub_outline_color = _hex_to_ass(subtitle_outline_color, 100.0) if subtitle_outline_color else outline_color
    sub_outline_w = float(subtitle_outline_width) if subtitle_outline_width is not None else outline_w
    sub_shadow_w = shadow_w if sub_outline_w > 0 else 0.0

    if title_bg_enabled:
        title_border_style = 3
        title_outline_color = _hex_to_ass(title_bg_color or "#000000", title_bg_opacity if title_bg_opacity is not None else 80.0)
        title_box_back = title_outline_color
        title_outline_w = 4.8
        title_shadow_w = 0.0
    else:
        title_box_back = "&H00000000"
        title_outline_color = _hex_to_ass(title_outline_color, 100.0) if title_outline_color else "&H00000000"
        title_border_style = 1
        title_outline_w = float(title_outline_width) if title_outline_width is not None else 4.4
        title_shadow_w = 2.0 if title_outline_w > 0 else 0.0

    eff_title_font = (title_font_name or font_name or "Outfit").replace(".ttf", "").replace(".otf", "").strip()
    eff_sub_font = (font_name or "Outfit").replace(".ttf", "").replace(".otf", "").strip()

    # Single-weight display fonts (Anton, Bebas Neue, Impact) must use Bold: 0
    # because forcing Bold: -1 causes libass to mismatch and fallback to Arial
    t_bold = 0 if any(k in eff_title_font.lower() for k in ["anton", "bebas", "impact"]) else -1
    s_bold = 0 if any(k in eff_sub_font.lower() for k in ["anton", "bebas", "impact"]) else -1

    box_style_line = ""
    if subtitle_bg_enabled and sub_box_color:
        box_style_line = (
            f"Style: SubBoxDraw,{eff_sub_font},{sub_font_size},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1\n"
            f"Style: SubBoxStyle,{eff_sub_font},{sub_font_size},&H00FFFFFF,&H000000FF,{sub_box_color},{sub_box_color},{s_bold},0,0,0,100,100,0,0,3,4.5,0,{sub_align},40,40,0,1\n"
        )

    ass_header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {canvas_w}
PlayResY: {canvas_h}
ScaledBorderAndShadow: yes
WrapStyle: 2
Collisions: Reverse

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: TitleStyle,{eff_title_font},{title_font_size},&H00FFFFFF,&H000000FF,{title_outline_color},{title_box_back},{t_bold},0,0,0,100,100,0,0,{title_border_style},{title_outline_w},{title_shadow_w},8,40,40,0,1
{box_style_line}Style: SubStyle,{eff_sub_font},{sub_font_size},{primary_color},&H000000FF,{sub_outline_color},{back_color},{s_bold},0,0,0,100,100,0,0,1,{sub_outline_w},{sub_shadow_w},2,40,40,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    events = []
    is_teaser = (hook_mode == "teaser_frame")
    trans_style = (hook_teaser_transition or "split").lower() if is_teaser else "cut"
    trans_dur = 0.0 if trans_style == "cut" else 0.5
    teaser_dur = float(hook_teaser_duration if hook_teaser_duration is not None else 5.0) if is_teaser else 0.0
    teaser_shift = (teaser_dur + trans_dur) if is_teaser else 0.0

    # 3. Add Title Event with selectable visibility duration (5s, 10s, or entire clip)
    # When hook_mode is 'teaser_frame', the title is exclusively on the opening cover, so skip adding it to main video
    if formatted_title and title_position != "none" and not skip_title and not has_emoji(title_text) and not is_teaser:
        t_start_sec = 0.0
        if title_duration == "5s":
            t_end_sec = min(5.0, duration_seconds)
        elif title_duration == "10s":
            t_end_sec = min(10.0, duration_seconds)
        else:
            t_end_sec = max(1.0, duration_seconds)

        start_time_str = format_ass_timestamp(t_start_sec)
        end_time_str = format_ass_timestamp(t_end_sec)
        title_lines = [l.strip() for l in formatted_title.split("\\N") if l.strip()]
        base_ass_y = max(10, title_y - int(title_font_size * 0.15))
        for line_idx, t_line in enumerate(title_lines):
            line_y = base_ass_y + (line_idx * line_step)
            events.append(
                f"Dialogue: 1,{start_time_str},{end_time_str},TitleStyle,,0,0,0,,{{\\q2\\an8\\pos({center_x},{line_y})}}{t_line}"
            )

    # 4. Add Subtitle Events if captions are enabled (guaranteed ZERO vertical glitch / jumping)
    if (words or custom_chunks) and style_preset != "none":
        # Step A: Sanitize and sort all word timestamps
        valid_words = []
        for w in words:
            raw_text = clean_caption_text(w.get("word", "").strip())
            if not raw_text or is_laughter_token(raw_text):
                continue
            w_text = escape_ass_text(apply_text_case(raw_text, text_case))
            sub_off = float(subtitle_offset_seconds or 0.0)
            base_st = float(w.get("start", 0.0)) + sub_off
            st = max(0.0, base_st) + teaser_shift
            base_et = float(w.get("end", base_st + 0.25)) + sub_off
            et = max(st + 0.05, base_et + teaser_shift)
            valid_words.append({"word_text": w_text, "start": st, "end": et, "raw": w})

        valid_words.sort(key=lambda x: x["start"])

        if custom_chunks and isinstance(custom_chunks, list) and len(custom_chunks) > 0:
            # Preserve exact user-curated rows/chunks from the script editor (100% WYSIWYG sync)
            chunks = []
            # Safety check: if chunks are in absolute timestamps, detect min start and normalize to clip time
            all_starts = []
            for c in custom_chunks:
                for w in c.get("words", []):
                    if "start" in w:
                        all_starts.append(float(w["start"]))
                if "start" in c:
                    all_starts.append(float(c["start"]))
            min_all_start = min(all_starts) if all_starts else 0.0
            shift_offset = min_all_start if (duration_seconds and min_all_start > float(duration_seconds) * 0.75) else 0.0

            for c in custom_chunks:
                c_words = c.get("words", [])
                if not c_words and "text" in c:
                    sub_toks = str(c.get("text", "")).split()
                    c_s = max(0.0, float(c.get("start", 0.0)) - shift_offset)
                    c_e = max(c_s + 0.1, float(c.get("end", c_s + 0.3)) - shift_offset)
                    dur = max(0.1, c_e - c_s) / max(1, len(sub_toks))
                    c_words = [{"word": t, "start": c_s + wi * dur, "end": c_s + (wi + 1) * dur} for wi, t in enumerate(sub_toks)]

                chunk_items = []
                for w in c_words:
                    raw_text = clean_caption_text((w.get("text") or w.get("word") or "").strip())
                    if not raw_text or is_laughter_token(raw_text):
                        continue
                    w_text = escape_ass_text(apply_text_case(raw_text, text_case))
                    sub_off = float(subtitle_offset_seconds or 0.0)
                    raw_w_start = float(w.get("start", 0.0)) - shift_offset
                    raw_w_end = float(w.get("end", raw_w_start + 0.25)) - shift_offset
                    st = max(0.0, raw_w_start + sub_off) + teaser_shift
                    et = max(st + 0.05, raw_w_end + sub_off + teaser_shift)
                    chunk_items.append({"word_text": w_text, "start": st, "end": et, "raw": w})
                if chunk_items:
                    chunk_items.sort(key=lambda item: item["start"])
                    chunks.append(chunk_items)
            chunks.sort(key=lambda ch: ch[0]["start"])
        else:
            # Step B: Pack into compact chunks according to words_per_chunk preference
            # words_per_chunk: 1 = single word (viral style), 2 = 2 words, 3 = 3 words, 0/None = dynamic auto
            target_w_limit = int(words_per_chunk or 0)
            if target_w_limit not in (1, 2, 3):
                target_w_limit = 0  # auto

            chunks = []
            current_chunk = []
            current_chars = 0
            for item in valid_words:
                w_len = len(item["word_text"])
                has_pause = bool(current_chunk and (item["start"] - current_chunk[-1]["end"] >= 0.35))
                ends_sentence = bool(current_chunk and any(current_chunk[-1]["word_text"].endswith(p) for p in [".", "?", "!"]))

                if target_w_limit == 1:
                    should_split = bool(current_chunk)
                elif target_w_limit == 2:
                    should_split = (len(current_chunk) >= 2) or has_pause or ends_sentence
                elif target_w_limit == 3:
                    should_split = (len(current_chunk) >= 3) or has_pause or ends_sentence
                else:
                    should_split = (len(current_chunk) >= 3) or has_pause or ends_sentence or (current_chunk and (current_chars + w_len > 22))

                if should_split:
                    chunks.append(current_chunk)
                    current_chunk = [item]
                    current_chars = w_len
                else:
                    current_chunk.append(item)
                    current_chars += w_len + 1
            if current_chunk:
                chunks.append(current_chunk)

            # Step B2: Anti-orphan balancing pass: strictly prevent single-word chunks within the same speech cadence
            # But NEVER merge across a speech pause gap (>= 0.35s)
            if target_w_limit != 1 and len(valid_words) >= 2 and len(chunks) > 1:
                changed = True
                passes = 0
                while changed and passes < 10:
                    changed = False
                    passes += 1
                    i = 0
                    while i < len(chunks):
                        if len(chunks[i]) == 1 and len(chunks) > 1:
                            if i > 0:
                                prev_chunk = chunks[i - 1]
                                has_pause_gap = (chunks[i][0]["start"] - prev_chunk[-1]["end"] >= 0.35)
                                if not has_pause_gap:
                                    if len(prev_chunk) >= 3:
                                        chunks[i].insert(0, prev_chunk.pop())
                                        changed = True
                                    else:
                                        prev_chunk.extend(chunks[i])
                                        chunks.pop(i)
                                        changed = True
                                        continue
                            elif i < len(chunks) - 1:
                                next_chunk = chunks[i + 1]
                                has_pause_gap = (next_chunk[0]["start"] - chunks[i][-1]["end"] >= 0.35)
                                if not has_pause_gap:
                                    if len(next_chunk) >= 3:
                                        chunks[i].append(next_chunk.pop(0))
                                        changed = True
                                    else:
                                        chunks[i].extend(next_chunk)
                                        chunks.pop(i + 1)
                                        changed = True
                                        continue
                        i += 1

        # Step C: Enforce strictly non-overlapping, monotonically ordered chunk boundaries
        chunks.sort(key=lambda ch: ch[0]["start"])
        chunk_bounds = []
        for chunk in chunks:
            c_start = chunk[0]["start"]
            c_end = max(c_start + 0.2, chunk[-1]["end"])
            chunk_bounds.append([c_start, c_end])

        # Clamp strictly against subsequent chunk start times so two chunks can NEVER render together
        for i in range(len(chunk_bounds) - 1):
            cur_s, cur_e = chunk_bounds[i]
            nxt_s, nxt_e = chunk_bounds[i + 1]
            if nxt_s < cur_s + 0.08:
                nxt_s = cur_s + 0.08
                chunk_bounds[i + 1][0] = nxt_s
                chunk_bounds[i + 1][1] = max(nxt_s + 0.12, nxt_e)
            if cur_e > nxt_s:
                chunk_bounds[i][1] = nxt_s
            elif nxt_s - cur_e <= 0.12:
                # Bridge tiny micro-gaps (<= 0.12s) within spoken cadence so box doesn't flicker
                chunk_bounds[i][1] = nxt_s

        # Final chunk ends naturally with spoken speech (do not stretch indefinitely to clip end)
        if chunk_bounds and duration_seconds and float(duration_seconds) > 0:
            last_s, last_e = chunk_bounds[-1]
            vid_end = min(float(duration_seconds) + teaser_shift, last_e + 0.25)
            chunk_bounds[-1][1] = vid_end

        # Prepare measurements and bezier generator for smooth rounded subtitle background boxes (Pill Box)
        sub_box_hex = (subtitle_bg_color or "#000000").lstrip('#')
        if len(sub_box_hex) == 3:
            sub_box_hex = "".join([ch * 2 for ch in sub_box_hex])
        box_rr = sub_box_hex[0:2] if len(sub_box_hex) >= 2 else "00"
        box_gg = sub_box_hex[2:4] if len(sub_box_hex) >= 4 else "00"
        box_bb = sub_box_hex[4:6] if len(sub_box_hex) >= 6 else "00"
        box_bgr = f"&H{box_bb}{box_gg}{box_rr}&"
        box_alpha_int = int(round((100.0 - max(0.0, min(100.0, float(subtitle_bg_opacity) if subtitle_bg_opacity is not None else 80.0))) * 2.55))
        box_alpha = f"&H{box_alpha_int:02X}&"

        # Calibrated font metrics matching libass script resolution (PlayResY: 1920)
        # Each font has a measured scale ratio between FreeType ASS rendering and PIL pixel metrics
        font_key = eff_sub_font.lower()
        if "outfit" in font_key:
            font_scale = 0.791
        elif "bebas" in font_key:
            font_scale = 0.770
        elif "inter" in font_key:
            font_scale = 0.694
        elif "montserrat" in font_key:
            font_scale = 0.641
        elif "anton" in font_key:
            font_scale = 0.575
        elif "poppins" in font_key:
            font_scale = 0.562
        else:
            font_scale = 0.791

        measure_font_size = max(12, int(round(sub_font_size * font_scale)))
        sub_measure_draw = ImageDraw.Draw(Image.new("RGBA", (100, 100)))
        sub_measure_font = get_font(eff_sub_font, measure_font_size)

        def _make_rounded_rect_path(x0: float, y0: float, x1: float, y1: float, radius: float) -> str:
            radius = max(2.0, min(radius, (x1 - x0) / 2.0, (y1 - y0) / 2.0))
            c = radius * 0.55228475
            return (
                f"m {int(round(x0 + radius))} {int(round(y0))} "
                f"l {int(round(x1 - radius))} {int(round(y0))} "
                f"b {x1 - radius + c:.1f} {y0:.1f} {x1:.1f} {y0 + radius - c:.1f} {x1:.1f} {y0 + radius:.1f} "
                f"l {int(round(x1))} {int(round(y1 - radius))} "
                f"b {x1:.1f} {y1 - radius + c:.1f} {x1 - radius + c:.1f} {y1:.1f} {x1 - radius:.1f} {y1:.1f} "
                f"l {int(round(x0 + radius))} {int(round(y1))} "
                f"b {x0 + radius - c:.1f} {y1:.1f} {x0:.1f} {y1 - radius + c:.1f} {x0:.1f} {y1 - radius:.1f} "
                f"l {int(round(x0))} {int(round(y0 + radius))} "
                f"b {x0:.1f} {y0 + radius - c:.1f} {x0 + radius - c:.1f} {y0:.1f} {x0 + radius:.1f} {y0:.1f}"
            )

        # Step D: Partition each chunk into strictly contiguous active-word time slices
        for chunk_idx, chunk in enumerate(chunks):
            c_start, c_end = chunk_bounds[chunk_idx]
            if c_end <= c_start:
                c_end = c_start + 0.25
            num_words = len(chunk)

            last_word_end = chunk[-1]["end"]
            has_pause_tail = (c_end > last_word_end + 0.35)

            if num_words == 1:
                if has_pause_tail:
                    active_end = min(c_end, max(c_start + 0.06, min(last_word_end + 0.25, c_end - 0.1)))
                    time_slices = [(c_start, active_end)]
                    idle_slice = (active_end, c_end) if (c_end - active_end >= 0.04) else None
                else:
                    time_slices = [(c_start, c_end)]
                    idle_slice = None
            else:
                points = [c_start]
                for w_i in range(1, num_words):
                    raw_st = chunk[w_i]["start"]
                    min_step = min(0.08, max(0.02, (c_end - c_start) / float(max(1, num_words * 2))))
                    min_allowed = points[-1] + min_step
                    max_allowed = c_end - min_step * (num_words - w_i)
                    if min_allowed > max_allowed:
                        pt = points[-1] + (c_end - points[-1]) / (num_words - w_i + 1)
                    else:
                        pt = max(min_allowed, min(max_allowed, raw_st))
                    points.append(pt)

                if has_pause_tail:
                    active_end = min(c_end, max(points[-1] + 0.06, min(last_word_end + 0.2, c_end - 0.1)))
                    points.append(active_end)
                    time_slices = [(points[k], points[k + 1]) for k in range(num_words)]
                    idle_slice = (active_end, c_end) if (c_end - active_end >= 0.04) else None
                else:
                    points.append(c_end)
                    time_slices = [(points[k], points[k + 1]) for k in range(num_words)]
                    idle_slice = None

            plain_chunk_text = " ".join(item["word_text"] for item in chunk)
            chunk_w = sub_measure_font.getlength(plain_chunk_text)
            chunk_bbox = sub_measure_draw.textbbox((0, 0), plain_chunk_text, font=sub_measure_font)
            chunk_h = chunk_bbox[3] - chunk_bbox[1]

            # Calculate text vertical center based on ASS alignment
            # In libass, \an5 places text vertical center directly at sub_y
            # \an2 (bottom) places baseline at sub_y, so text center is sub_y - 0.49 * sub_font_size
            # \an8 (top) places top at sub_y, so text center is sub_y + 0.49 * sub_font_size
            if sub_align == 5:
                text_center_y = sub_y
            elif sub_align == 8:
                text_center_y = sub_y + int(round(sub_font_size * 0.49))
            else:  # \an2 (bottom-center)
                text_center_y = sub_y - int(round(sub_font_size * 0.49))

            if subtitle_bg_mode == "full":
                # Balanced, spacious pill container matching Live Preview CSS (WYSIWYG 1:1)
                pad_h = max(18, int(round(sub_font_size * 0.58)))
                pad_v = max(10, int(round(sub_font_size * 0.36)))
                corner_radius = max(8, int(round(sub_font_size * 0.40)))
                half_h = int(round(sub_font_size * 0.32 + pad_v))
                c_x0 = int(round(center_x - chunk_w / 2.0 - pad_h))
                c_x1 = int(round(center_x + chunk_w / 2.0 + pad_h))
                c_y0 = int(round(text_center_y - half_h))
                c_y1 = int(round(text_center_y + half_h))
            else:  # karaoke_word
                pad_h_single = max(16, int(round(sub_font_size * 0.52)))
                pad_v = max(8, int(round(sub_font_size * 0.30)))
                corner_radius = max(6, int(round(sub_font_size * 0.28)))
                half_h = int(round(sub_font_size * 0.30 + pad_v))
                c_y0 = int(round(text_center_y - half_h))
                c_y1 = int(round(text_center_y + half_h))

            # 1. Render steady smooth rounded pill box on Layer 0 if subtitle_bg_mode == 'full'
            if subtitle_bg_enabled and subtitle_bg_mode == "full" and sub_box_color:
                pill_path = _make_rounded_rect_path(c_x0, c_y0, c_x1, c_y1, corner_radius)
                events.append(
                    f"Dialogue: 0,{format_ass_timestamp(c_start)},{format_ass_timestamp(c_end)},SubBoxDraw,,0,0,0,,{{\\pos(0,0)\\1c{box_bgr}\\1a{box_alpha}\\bord0\\shad0\\p1}}{pill_path}{{\\p0}}"
                )

            for active_idx, (w_start, w_end) in enumerate(time_slices):
                if w_end <= w_start:
                    continue

                dur_ms = max(60, int((w_end - w_start) * 1000))
                pop_ms = min(70, max(25, int(dur_ms * 0.35)))
                settle_ms = min(160, max(pop_ms + 25, int(dur_ms * 0.70)))

                # 2. Render word-specific highlight pill box on Layer 0 if subtitle_bg_mode == 'karaoke_word'
                if subtitle_bg_enabled and subtitle_bg_mode == "karaoke_word" and sub_box_color:
                    prefix_text = " ".join(item["word_text"] for item in chunk[:active_idx]) + (" " if active_idx > 0 else "")
                    prefix_w = sub_measure_font.getlength(prefix_text) if prefix_text else 0.0
                    cur_w_w = sub_measure_font.getlength(chunk[active_idx]["word_text"])
                    space_w = sub_measure_font.getlength(" ")

                    line_start_x = center_x - chunk_w / 2.0
                    if num_words == 1:
                        w_x0 = int(round(line_start_x - pad_h_single))
                        w_x1 = int(round(line_start_x + cur_w_w + pad_h_single))
                    else:
                        pad_l = max(2, min(int(round(sub_font_size * 0.12)), int(space_w * 0.45))) if active_idx > 0 else int(round(sub_font_size * 0.35))
                        pad_r = max(2, min(int(round(sub_font_size * 0.12)), int(space_w * 0.45))) if active_idx < num_words - 1 else int(round(sub_font_size * 0.35))
                        w_x0 = int(round(line_start_x + prefix_w - pad_l))
                        w_x1 = int(round(line_start_x + prefix_w + cur_w_w + pad_r))

                    w_pill_path = _make_rounded_rect_path(w_x0, c_y0, w_x1, c_y1, corner_radius)
                    events.append(
                        f"Dialogue: 0,{format_ass_timestamp(w_start)},{format_ass_timestamp(w_end)},SubBoxDraw,,0,0,0,,{{\\pos(0,0)\\1c{box_bgr}\\1a{box_alpha}\\bord0\\shad0\\p1}}{w_pill_path}{{\\p0}}"
                    )

                is_word_pop = str(subtitle_word_animation or "stay").strip().lower() == "pop"
                scale_in = rf"\fscx100\fscy100\t(0,{pop_ms},\fscx108\fscy108)" if is_word_pop else ""
                scale_reset = r"\fscx100\fscy100" if is_word_pop else ""

                line_parts = []
                for idx, item in enumerate(chunk):
                    w_txt = item["word_text"]
                    if idx == active_idx:
                        # Highlight color/outline always applies; scale animation runs only in 'pop' mode
                        active_tag = (
                            r"{\c" + highlight_color + r"\3c" + sub_outline_color + rf"\bord{sub_outline_w:.1f}" +
                            scale_in + r"}" +
                            w_txt +
                            r"{" + scale_reset + r"\c" + primary_color + r"\3c" + sub_outline_color + rf"\bord{sub_outline_w:.1f}" + r"}"
                        )
                        line_parts.append(active_tag)
                    else:
                        line_parts.append(w_txt)

                styled_line = " ".join(line_parts)
                # 3. Lock position to sub_y with Layer 1 so text with outline is drawn over the box
                events.append(
                    f"Dialogue: 1,{format_ass_timestamp(w_start)},{format_ass_timestamp(w_end)},SubStyle,,0,0,0,,{{\\q2\\an{sub_align}\\pos({center_x},{sub_y})}}{styled_line}"
                )

            # Keep caption text visible during natural speech pauses until next chunk starts
            if idle_slice and idle_slice[1] > idle_slice[0]:
                unhighlighted_tail = " ".join(item["word_text"] for item in chunk)
                events.append(
                    f"Dialogue: 1,{format_ass_timestamp(idle_slice[0])},{format_ass_timestamp(idle_slice[1])},SubStyle,,0,0,0,,{{\\q2\\an{sub_align}\\pos({center_x},{sub_y})}}{unhighlighted_tail}"
                )

    ass_content = ass_header + "\n".join(events) + "\n"
    os.makedirs(os.path.dirname(os.path.abspath(output_ass_path)), exist_ok=True)
    with open(output_ass_path, "w", encoding="utf-8") as f:
        f.write(ass_content)

    return output_ass_path


def detect_image_saliency_center(frame) -> Tuple[float, float]:
    """Computes visual saliency center of mass using classical NumPy Spectral Residual saliency."""
    from backend.video.face_tracker import detect_image_saliency_center as _sal_center
    return _sal_center(frame)


def detect_video_saliency_and_motion_center(sampled_small_frames: List[Any]) -> Tuple[float, float]:
    """Computes combined visual saliency + inter-frame motion center for non-facecam videos."""
    from backend.video.face_tracker import detect_video_saliency_and_motion_center as _vid_sal
    return _vid_sal(sampled_small_frames)


def analyze_clip_framing_timeline(
    video_path: str,
    clip_duration: float = 30.0,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
    facecam_position: str = "auto",
    streamer_preset: str = "none",
    clip_start_offset: float = 0.0,
    force_retrack: bool = False,
) -> Dict[str, Any]:
    """Generates stabilized dynamic `framing_keyframes` from local classical CV speaker tracking."""
    from backend.video.face_tracker import analyze_clip_framing_timeline as _tl
    return _tl(
        video_path=video_path,
        clip_duration=clip_duration,
        aspect_ratio=aspect_ratio,
        camera_zoom=camera_zoom,
        facecam_position=facecam_position,
        streamer_preset=streamer_preset,
        temp_dir=TEMP_DIR,
        cascades_dir=CASCADES_DIR,
        base_dir=BASE_DIR,
        clip_start_offset=clip_start_offset,
        force_retrack=force_retrack,
    )


def analyze_frame_sequence_framing_timeline(
    frames_with_ts: List[Tuple[float, str]],
    clip_start: float = 0.0,
    clip_duration: float = 30.0,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
    cache_key_id: Optional[str] = None,
    force_retrack: bool = False,
) -> Dict[str, Any]:
    """Generates stabilized dynamic `framing_keyframes` from extracted preview frames."""
    from backend.video.face_tracker import analyze_frame_sequence_framing_timeline as _seq_tl
    return _seq_tl(
        frames_with_ts=frames_with_ts,
        clip_start=clip_start,
        clip_duration=clip_duration,
        aspect_ratio=aspect_ratio,
        camera_zoom=camera_zoom,
        cascades_dir=CASCADES_DIR,
        base_dir=BASE_DIR,
        temp_dir=TEMP_DIR,
        cache_key_id=cache_key_id,
        force_retrack=force_retrack,
    )


def detect_speaker_face_box(
    source_path: str,
    facecam_position: str = "auto",
    streamer_preset: str = "none"
) -> Dict[str, Any]:
    """
    Detects active speaker face/head or salient object coordinates using pure Python classical CV.
    Delegated to backend.video.face_tracker (zero deep learning).
    """
    from backend.video.face_tracker import detect_speaker_face_box as _detect_box
    return _detect_box(
        source_path=source_path,
        facecam_position=facecam_position,
        streamer_preset=streamer_preset,
        temp_dir=TEMP_DIR,
        cascades_dir=CASCADES_DIR,
        base_dir=BASE_DIR,
    )


def detect_speaker_center_ratio(video_path: str, facecam_position: str = "auto", streamer_preset: str = "none") -> float:
    """
    Detects speaker faces across sample frames and returns the smoothed horizontal center ratio (0.0 to 1.0).
    Defaults to 0.5 (center) if no face is detected.
    """
    box = detect_speaker_face_box(video_path, facecam_position=facecam_position, streamer_preset=streamer_preset)
    return float(box.get("cx", 0.5))


def build_ffmpeg_filtergraph(
    aspect_ratio: str,
    background_style: str,
    face_center_ratio: float = 0.5,
    streamer_preset: str = "none",
    title_text: Optional[str] = None,
    title_position: str = "auto",
    ass_subtitles_path: Optional[str] = None,
    face_box: Optional[Dict[str, Any]] = None,
    title_y_percent: Optional[float] = None,
    crop_x_percent: Optional[float] = None,
    podcast_top_crop_x: Optional[float] = None,
    podcast_bottom_crop_x: Optional[float] = None,
    podcast_top_zoom: Optional[float] = 1.25,
    podcast_bottom_zoom: Optional[float] = 1.25,
    podcast_mirror_bottom: Optional[bool] = False,
    podcast_divider: Optional[bool] = True,
    camera_zoom: Optional[float] = 1.0,
    framing_keyframes: Optional[List[Dict[str, Any]]] = None,
    podcast_keyframes: Optional[List[Dict[str, Any]]] = None
) -> Tuple[str, str]:
    """
    Constructs the FFmpeg -filter_complex chain with proper aspect ratio center-cropping.
    Canvas is always 1080x1920 (9:16). Delegated to backend.video.filtergraph.
    """
    from backend.video.filtergraph import build_ffmpeg_filtergraph as _build_fg
    return _build_fg(
        aspect_ratio=aspect_ratio,
        background_style=background_style,
        face_center_ratio=face_center_ratio,
        streamer_preset=streamer_preset,
        title_text=title_text,
        title_position=title_position,
        ass_subtitles_path=ass_subtitles_path,
        face_box=face_box,
        title_y_percent=title_y_percent,
        crop_x_percent=crop_x_percent,
        podcast_top_crop_x=podcast_top_crop_x,
        podcast_bottom_crop_x=podcast_bottom_crop_x,
        podcast_top_zoom=podcast_top_zoom,
        podcast_bottom_zoom=podcast_bottom_zoom,
        podcast_mirror_bottom=podcast_mirror_bottom,
        podcast_divider=podcast_divider,
        camera_zoom=camera_zoom,
        framing_keyframes=framing_keyframes,
        podcast_keyframes=podcast_keyframes
    )


def check_has_audio(video_path: str) -> bool:
    """Checks if the video file contains a readable audio stream."""
    try:
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=codec_type",
            "-of", "csv=p=0",
            str(video_path)
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=8)
        return bool(res.stdout and res.stdout.strip())
    except Exception:
        return True


def _run_ffmpeg_command_with_progress(
    cmd: List[str],
    total_duration: float,
    timeout: float,
    progress_callback: Optional[Callable[[float], None]] = None,
    on_process_spawned: Optional[Callable[[subprocess.Popen], None]] = None
) -> Tuple[int, str]:
    """
    Executes an FFmpeg command with -progress pipe:1 and streams progress to callback.
    Captures stderr asynchronously to prevent pipe deadlocks and provide complete error reporting.
    """
    full_cmd = list(cmd)
    if "-progress" not in full_cmd:
        full_cmd.insert(1, "pipe:1")
        full_cmd.insert(1, "-progress")
        full_cmd.insert(3, "-nostats")
    full_cmd = inject_ffmpeg_thread_args(full_cmd)

    with heavy_cpu_guard():
        process = subprocess.Popen(
            full_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            creationflags=get_subprocess_creationflags(),
        )
        if on_process_spawned:
            try:
                on_process_spawned(process)
            except Exception:
                pass
        stderr_lines: List[str] = []

        def _read_stderr():
            if process.stderr:
                for line in iter(process.stderr.readline, ''):
                    stderr_lines.append(line)
                try:
                    process.stderr.close()
                except Exception:
                    pass

        t = threading.Thread(target=_read_stderr, daemon=True)
        t.start()

        start_time = time.time()
        try:
            if process.stdout:
                for line in iter(process.stdout.readline, ''):
                    if timeout and (time.time() - start_time) > timeout:
                        process.kill()
                        raise subprocess.TimeoutExpired(full_cmd, timeout)
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith("out_time_us="):
                        try:
                            us_val = int(line.split("=", 1)[1])
                            cur_sec = us_val / 1_000_000.0
                            if total_duration > 0 and progress_callback:
                                frac = min(0.99, max(0.0, cur_sec / total_duration))
                                progress_callback(frac)
                        except Exception:
                            pass
                    elif line == "progress=end":
                        if progress_callback:
                            progress_callback(1.0)
                try:
                    process.stdout.close()
                except Exception:
                    pass
        except subprocess.TimeoutExpired:
            raise
        except Exception as e:
            logger.warning(f"Error while reading FFmpeg progress: {e}")
        finally:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            t.join(timeout=2)

        stderr_text = "".join(stderr_lines).strip()
        return process.returncode, stderr_text


def render_clip_to_mp4(
    video_path: str,
    output_mp4_path: str,
    aspect_ratio: str = "9:16",
    background_style: str = "black",
    enable_face_tracking: bool = True,
    streamer_preset: str = "none",
    facecam_position: str = "auto",
    title_text: Optional[str] = None,
    title_position: str = "auto",
    ass_subtitles_path: Optional[str] = None,
    clip_duration: float = 30.0,
    clip_start: Optional[float] = 0.0,
    # Title Overlay (for full-color emojis and styling)
    title_overlay_path: Optional[str] = None,
    title_duration: str = "entire",
    # Watermark options (Legacy fallback)
    watermark_enabled: bool = False,
    watermark_type: str = "image",
    watermark_image_path: Optional[str] = None,
    watermark_text: Optional[str] = None,
    watermark_size: float = 20.0,
    watermark_opacity: float = 1.0,
    watermark_x_percent: float = 50.0,
    watermark_y_percent: float = 8.0,
    # Source Channel Watermark
    source_watermark_enabled: Optional[bool] = None,
    source_watermark_type: str = "image",
    source_watermark_image_path: Optional[str] = None,
    source_watermark_text: Optional[str] = None,
    source_watermark_size: float = 20.0,
    source_watermark_opacity: float = 1.0,
    source_watermark_x_percent: float = 50.0,
    source_watermark_y_percent: float = 8.0,
    source_watermark_label_enabled: bool = False,
    source_watermark_label_text: Optional[str] = None,
    source_watermark_label_position: str = "top",
    source_watermark_label_color: Optional[str] = "#f8fafc",
    source_watermark_label_outline_width: float = 2.0,
    source_watermark_label_outline_color: Optional[str] = "#0f172a",
    # Creator Watermark
    creator_watermark_enabled: Optional[bool] = None,
    creator_watermark_type: str = "image",
    creator_watermark_image_path: Optional[str] = None,
    creator_watermark_text: Optional[str] = None,
    creator_watermark_size: float = 20.0,
    creator_watermark_opacity: float = 1.0,
    creator_watermark_x_percent: float = 50.0,
    creator_watermark_y_percent: float = 92.0,
    # Background Music options
    bgm_enabled: bool = False,
    bgm_path: Optional[str] = None,
    bgm_volume: float = 0.25,
    bgm_start_offset: float = 0.0,
    # Hook SFX options (plays at frame 0)
    hook_sfx_enabled: bool = False,
    hook_sfx_path: Optional[str] = None,
    hook_sfx_volume: float = 1.0,
    # Raw voice / original audio boost (0.0 to 2.0)
    original_audio_volume: float = 1.0,
    # Hardware acceleration selection ('auto', 'nvenc', 'amf', 'qsv', 'cpu')
    hardware_accel: Optional[str] = "auto",
    title_y_percent: Optional[float] = None,
    crop_x_percent: Optional[float] = None,
    podcast_top_crop_x: Optional[float] = None,
    podcast_bottom_crop_x: Optional[float] = None,
    podcast_top_zoom: Optional[float] = 1.25,
    podcast_bottom_zoom: Optional[float] = 1.25,
    podcast_mirror_bottom: Optional[bool] = False,
    podcast_divider: Optional[bool] = True,
    camera_zoom: Optional[float] = 1.0,
    framing_keyframes: Optional[List[Dict[str, Any]]] = None,
    podcast_keyframes: Optional[List[Dict[str, Any]]] = None,
    title_x_percent: Optional[float] = 50.0,
    # Hook Teaser Frame Template options
    hook_mode: Optional[str] = "normal",
    hook_teaser_duration: float = 5.0,
    hook_teaser_transition: Optional[str] = "split",
    hook_teaser_frame_time: Optional[float] = None,
    hook_teaser_custom_image: Optional[str] = None,
    title_font_name: Optional[str] = None,
    title_font_size_preset: Optional[str] = None,
    title_font_size_px: Optional[int] = None,
    title_text_case: Optional[str] = None,
    title_lines_mode: Optional[str] = "auto",
    title_bg_enabled: bool = False,
    title_bg_color: Optional[str] = "#000000",
    title_bg_opacity: Optional[float] = 80.0,
    title_outline_width: Optional[float] = None,
    title_outline_color: Optional[str] = None,
    progress_callback: Optional[Callable[[float], None]] = None,
    on_process_spawned: Optional[Callable[[subprocess.Popen], None]] = None
) -> str:
    """
    Renders the final 1080x1920 short-form video with layout, aspect ratio, titles, subtitles,
    watermark branding, background music with start offset, and hook sound effect at frame 0.
    Supports Hook Teaser Frame Template with 5 cinematic transition effects.
    """
    if not os.path.exists(video_path) or os.path.getsize(video_path) < 1000:
        raise RuntimeError(f"Input video file is missing or empty: {video_path}")

    if not is_valid_mp4(video_path):
        raise RuntimeError(
            "Source video segment is incomplete or corrupted ('moov atom not found'). "
            "This usually happens when internet lags during download. Please retry rendering this clip."
        )

    if ass_subtitles_path and os.path.exists(ass_subtitles_path):
        ffmpeg_path = shutil.which("ffmpeg")
        if not ffmpeg_path or not _ffmpeg_has_filter(ffmpeg_path, "subtitles"):
            raise RuntimeError(
                "Subtitle rendering requires an FFmpeg build with libass (the 'subtitles' filter). "
                "On macOS, install it with 'brew install ffmpeg-full' and restart the backend."
            )

    dur = max(1.0, float(clip_duration))
    is_streamer = streamer_preset in ["pip_corner", "split_top_cam"]
    default_cx = 0.85 if is_streamer else 0.50
    default_cy = 0.78 if is_streamer else 0.35
    face_box = {"found": False, "cx": default_cx, "cy": default_cy, "w": 0.22, "h": 0.25}
    effective_framing_keyframes = framing_keyframes
    effective_crop_x_percent = crop_x_percent
    if crop_x_percent is not None:
        face_box = {"found": True, "cx": max(0.05, min(0.95, float(crop_x_percent) / 100.0)), "cy": default_cy, "w": 0.22, "h": 0.25}
    elif (
        aspect_ratio in ("9:16", "9:16_adaptive", "1:1", "4:3")
        and enable_face_tracking
        and not is_streamer
        and (facecam_position or "auto").lower().strip() == "auto"
        and not framing_keyframes
        and not podcast_keyframes
    ):
        tl = analyze_clip_framing_timeline(
            video_path=video_path,
            clip_duration=dur,
            aspect_ratio=aspect_ratio,
            camera_zoom=float(camera_zoom or 1.0),
            facecam_position=facecam_position,
            streamer_preset=streamer_preset,
        )
        if isinstance(tl, dict):
            face_box = tl.get("primary_box") or face_box
            auto_kfs = tl.get("keyframes") or []
            if len(auto_kfs) > 1 or any(kf.get("layoutType") == "split" for kf in auto_kfs):
                effective_framing_keyframes = auto_kfs
            elif len(auto_kfs) == 1:
                effective_crop_x_percent = float(auto_kfs[0].get("cropX", 50))
    elif enable_face_tracking or is_streamer:
        face_box = detect_speaker_face_box(
            video_path,
            facecam_position=facecam_position,
            streamer_preset=streamer_preset
        )

    is_teaser = (hook_mode == "teaser_frame")
    teaser_dur = max(1.0, min(10.0, float(hook_teaser_duration if hook_teaser_duration is not None else 5.0))) if is_teaser else 0.0
    trans_style = (hook_teaser_transition or "split").lower() if is_teaser else "cut"
    trans_dur = 0.0 if trans_style == "cut" else 0.5
    intro_dur = (teaser_dur + trans_dur) if is_teaser else 0.0
    offset = intro_dur
    effective_dur = (dur + intro_dur) if is_teaser else dur

    canvas_w = 1920 if aspect_ratio == "16:9_landscape" else 1080
    canvas_h = 1080 if aspect_ratio == "16:9_landscape" else 1920

    filter_complex, out_video_map = build_ffmpeg_filtergraph(
        aspect_ratio=aspect_ratio,
        background_style=background_style,
        face_center_ratio=float(face_box.get("cx", 0.5)),
        streamer_preset=streamer_preset,
        title_text=title_text if not (title_overlay_path and os.path.exists(title_overlay_path)) and not is_teaser else None,
        title_position=title_position,
        ass_subtitles_path=ass_subtitles_path if not is_teaser else None,
        face_box=face_box,
        title_y_percent=title_y_percent,
        crop_x_percent=effective_crop_x_percent,
        podcast_top_crop_x=podcast_top_crop_x,
        podcast_bottom_crop_x=podcast_bottom_crop_x,
        podcast_top_zoom=podcast_top_zoom,
        podcast_bottom_zoom=podcast_bottom_zoom,
        podcast_mirror_bottom=podcast_mirror_bottom,
        podcast_divider=podcast_divider,
        camera_zoom=camera_zoom,
        framing_keyframes=effective_framing_keyframes,
        podcast_keyframes=podcast_keyframes
    )

    filter_chains = [filter_complex]
    extra_input_args = []
    input_idx_counter = 1
    temp_files_to_cleanup = []

    # 0. Hook Teaser Frame Template: Composite still frame & transition to main video
    if is_teaser:
        raw_still_path = None
        resolved_teaser_img = resolve_watermark_asset_path("image", hook_teaser_custom_image, allow_channel_fallback=False) if hook_teaser_custom_image else None
        if resolved_teaser_img and os.path.exists(resolved_teaser_img):
            raw_still_path = resolved_teaser_img
        else:
            c_start = float(clip_start or 0.0)
            if hook_teaser_frame_time is not None and float(hook_teaser_frame_time) > 0.0:
                raw_ht = float(hook_teaser_frame_time)
                # If frame time was passed as absolute timestamp from full video timeline, convert to relative clip time
                if raw_ht >= c_start and c_start > 0.0:
                    t_extract = raw_ht - c_start
                else:
                    t_extract = raw_ht
            else:
                # High-retention moment from the clip (e.g. 20% into the clip or 0.8s, avoiding black intro)
                t_extract = min(max(0.8, dur * 0.20), max(0.8, dur - 1.0))

            t_extract = max(0.1, min(max(0.1, dur - 0.5), t_extract))
            temp_extracted_frame = str(TEMP_DIR / f"teaser_frame_{int(time.time()*1000)}.jpg")
            try:
                cmd_extract = [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-ss", f"{t_extract:.2f}",
                    "-i", str(video_path),
                    "-frames:v", "1",
                    "-q:v", "2",
                    temp_extracted_frame
                ]
                subprocess.run(cmd_extract, timeout=15, check=True)
                if os.path.exists(temp_extracted_frame) and os.path.getsize(temp_extracted_frame) > 0:
                    raw_still_path = temp_extracted_frame
                    temp_files_to_cleanup.append(temp_extracted_frame)
            except Exception as e:
                logger.warning(f"Fast extract teaser frame failed: {e}")

            if not raw_still_path or not os.path.exists(raw_still_path) or os.path.getsize(raw_still_path) == 0:
                try:
                    cmd_extract_fallback = [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-i", str(video_path),
                        "-ss", f"{t_extract:.2f}",
                        "-frames:v", "1",
                        "-q:v", "2",
                        temp_extracted_frame
                    ]
                    subprocess.run(cmd_extract_fallback, timeout=15, check=True)
                    if os.path.exists(temp_extracted_frame) and os.path.getsize(temp_extracted_frame) > 0:
                        raw_still_path = temp_extracted_frame
                        if temp_extracted_frame not in temp_files_to_cleanup:
                            temp_files_to_cleanup.append(temp_extracted_frame)
                except Exception as ex2:
                    logger.warning(f"Fallback extract teaser frame failed: {ex2}")

            if not raw_still_path or not os.path.exists(raw_still_path) or os.path.getsize(raw_still_path) == 0:
                try:
                    cmd_solid = [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-f", "lavfi", "-i", f"color=c=#0f172a:s={canvas_w}x{canvas_h}:d=1",
                        "-frames:v", "1",
                        temp_extracted_frame
                    ]
                    subprocess.run(cmd_solid, timeout=10, check=True)
                    if os.path.exists(temp_extracted_frame):
                        raw_still_path = temp_extracted_frame
                        if temp_extracted_frame not in temp_files_to_cleanup:
                            temp_files_to_cleanup.append(temp_extracted_frame)
                except Exception as ex3:
                    logger.warning(f"Solid frame generation failed: {ex3}")

        if raw_still_path and os.path.exists(raw_still_path):
            teaser_input_idx = input_idx_counter
            input_idx_counter += 1
            cover_loop_dur = (teaser_dur + trans_dur) if trans_style != "cut" else teaser_dur
            extra_input_args.extend(["-loop", "1", "-t", f"{cover_loop_dur:.2f}", "-i", str(raw_still_path)])

            # Render centered title for teaser frame
            rendered_t_png = None
            if title_text and title_position != "none":
                teaser_title_png = str(TEMP_DIR / f"teaser_title_{int(time.time()*1000)}.png")
                try:
                    rendered_t_png = render_title_overlay_png(
                        title_text=title_text,
                        output_png_path=teaser_title_png,
                        font_name=title_font_name or "Montserrat",
                        target_aspect_ratio=aspect_ratio,
                        font_size_preset=title_font_size_preset or "medium",
                        text_case=title_text_case or "uppercase",
                        title_position="auto",
                        title_y_percent=50.0,
                        canvas_w=canvas_w,
                        canvas_h=canvas_h,
                        title_font_size_preset=title_font_size_preset or "medium",
                        streamer_preset=streamer_preset,
                        title_font_name=title_font_name,
                        title_font_size_px=title_font_size_px,
                        title_text_case=title_text_case,
                        title_x_percent=50.0,
                        title_lines_mode=title_lines_mode or "auto",
                        title_bg_enabled=title_bg_enabled,
                        title_bg_color=title_bg_color or "#000000",
                        title_bg_opacity=title_bg_opacity if title_bg_opacity is not None else 80.0,
                        title_outline_width=title_outline_width,
                        title_outline_color=title_outline_color or "#000000"
                    )
                    if rendered_t_png and os.path.exists(rendered_t_png):
                        temp_files_to_cleanup.append(rendered_t_png)
                except Exception as ex_t:
                    logger.warning(f"Could not render teaser centered title: {ex_t}")

            teaser_title_idx = None
            if rendered_t_png and os.path.exists(rendered_t_png):
                teaser_title_idx = input_idx_counter
                input_idx_counter += 1
                extra_input_args.extend(["-i", str(rendered_t_png)])

            # Full Screen Canvas Cover (1080x1920 fill canvas without black bars)
            if aspect_ratio == "16:9_landscape":
                bg_scale_crop = f"scale={canvas_w}:{canvas_h}:force_original_aspect_ratio=increase,crop={canvas_w}:{canvas_h}"
            else:
                if crop_x_percent is not None:
                    cover_crop_ratio = max(0.0, min(1.0, float(crop_x_percent) / 100.0))
                else:
                    safe_cx = float(face_box.get("cx", 0.5)) if face_box else 0.5
                    if 0.46 <= safe_cx <= 0.54:
                        safe_cx = 0.50
                    safe_cx = max(0.22, min(0.78, safe_cx))
                    cover_crop_ratio = max(0.0, min(1.0, (safe_cx - 0.158) / 0.684))

                bg_scale_crop = (
                    f"scale='if(gt(a,9/16),-1,{canvas_w})':'if(gt(a,9/16),{canvas_h},-1)',"
                    f"crop={canvas_w}:{canvas_h}:'max(0,min(in_w-out_w,(in_w-out_w)*{cover_crop_ratio:.4f}))':'(in_h-out_h)/2'"
                )

            filter_chains.append(
                f"[{teaser_input_idx}:v]fps=30,{bg_scale_crop},eq=brightness=-0.12:contrast=1.08,"
                f"setsar=1,format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[v_teaser_bg]"
            )
            if teaser_title_idx is not None:
                filter_chains.append(
                    f"[v_teaser_bg][{teaser_title_idx}:v]overlay=0:0:eval=init[v_teaser_full]"
                )
                teaser_out_map = "[v_teaser_full]"
            else:
                teaser_out_map = "[v_teaser_bg]"

            if trans_style == "cut":
                filter_chains.append(
                    f"{out_video_map}fps=30,setsar=1,format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS[v_main_sync]"
                )
                filter_chains.append(
                    f"{teaser_out_map}[v_main_sync]concat=n=2:v=1:a=0,format=yuv420p[v_comb_trans]"
                )
            else:
                filter_chains.append(
                    f"{out_video_map}fps=30,setsar=1,format=yuv420p,settb=AVTB,setpts=PTS-STARTPTS,tpad=start_duration={trans_dur:.2f}:start_mode=clone[v_main_sync]"
                )
                xfade_names = {
                    "split": "horzopen",
                    "shatter": "pixelize",
                    "zoom": "zoomin",
                    "flash": "fadewhite"
                }
                xf_name = xfade_names.get(trans_style, "horzopen")
                xf_offset = max(0.1, teaser_dur)
                filter_chains.append(
                    f"{teaser_out_map}[v_main_sync]xfade=transition={xf_name}:duration={trans_dur:.2f}:offset={xf_offset:.2f},format=yuv420p[v_comb_trans]"
                )
            out_video_map = "[v_comb_trans]"
        else:
            logger.warning("Teaser frame extraction failed; falling back to normal render mode without teaser.")
            is_teaser = False
            teaser_dur = 0.0
            trans_dur = 0.0
            intro_dur = 0.0
            offset = 0.0
            effective_dur = dur

    # 1. Apply Title Overlay (Full-Color Emojis & Titles for Main Video)
    # When hook_mode is teaser_frame, the title is exclusively on the opening cover, so skip adding it to main video
    if not is_teaser and title_overlay_path and os.path.exists(title_overlay_path):
        t_idx = input_idx_counter
        input_idx_counter += 1
        extra_input_args.extend(["-i", str(title_overlay_path)])

        if title_duration == "5s":
            t_end_sec = min(5.0, dur)
            enable_expr = f":enable='between(t,0,{t_end_sec:.2f})'"
        elif title_duration == "10s":
            t_end_sec = min(10.0, dur)
            enable_expr = f":enable='between(t,0,{t_end_sec:.2f})'"
        else:
            enable_expr = ""

        overlay_title_cmd = f"{out_video_map}[{t_idx}:v]overlay=0:0{enable_expr}[v_with_title_overlay]"
        filter_chains.append(overlay_title_cmd)
        out_video_map = "[v_with_title_overlay]"

    # 2. Apply Dual Watermark Overlays (Source Watermark & Creator Watermark)
    canvas_w = 1920 if aspect_ratio == "16:9_landscape" else 1080

    def _apply_watermark_layer(
        wm_type,
        wm_image_path,
        wm_text,
        wm_size,
        wm_opacity,
        wm_x_percent,
        wm_y_percent,
        tag_id,
        label_enabled: bool = False,
        label_text: Optional[str] = None,
        label_position: str = "top",
        label_color: Optional[str] = "#f8fafc",
        label_outline_width: float = 2.0,
        label_outline_color: Optional[str] = "#0f172a",
    ):
        nonlocal out_video_map, input_idx_counter
        if float(wm_size) <= 0:
            return
        raw_op = float(wm_opacity)
        eff_opacity = max(0.05, min(1.0, raw_op / 100.0 if raw_op > 1.0 else raw_op))
        wm_x_ratio = max(-1.0, min(2.0, float(wm_x_percent) / 100.0))
        wm_y_ratio = max(-1.0, min(2.0, float(wm_y_percent) / 100.0))

        enable_wm = f":enable='gte(t,{offset:.2f})'" if is_teaser else ""

        resolved_img = resolve_watermark_asset_path(
            wm_type=wm_type,
            file_path=wm_image_path,
            text=wm_text,
            allow_channel_fallback=(tag_id == "src"),
        )
        wm_w = max(16, min(5400, int(canvas_w * (float(wm_size) / 100.0))))
        wm_font_size = max(14, min(900, int(180 * (float(wm_size) / 100.0))))

        has_label = bool(label_enabled and (label_text or "").strip())
        if has_label:
            base_img = None
            if (wm_type in ["image", "badge"]) and resolved_img and os.path.exists(resolved_img):
                try:
                    loaded = Image.open(resolved_img).convert("RGBA")
                    target_h = max(1, int(round(loaded.height * (wm_w / max(1, loaded.width)))))
                    base_img = loaded.resize((wm_w, target_h), Image.Resampling.LANCZOS)
                except Exception as ex_wm:
                    logger.warning(f"Failed to load base watermark image {resolved_img}: {ex_wm}")
            if base_img is None and wm_text and wm_text.strip():
                base_img = _render_text_watermark_image(
                    text=wm_text.strip(),
                    font_name="Montserrat",
                    font_size=wm_font_size,
                    border_width=max(2, int(wm_font_size * 0.055)),
                )
            comp_png_path = str(TEMP_DIR / f"wm_{tag_id}_comp_{int(time.time() * 1000)}.png")
            rendered_comp = render_composite_source_watermark_png(
                label_text=(label_text or "").strip(),
                label_position=label_position or "top",
                base_img=base_img,
                output_png_path=comp_png_path,
                canvas_w=canvas_w,
                wm_size=wm_size,
                label_color=label_color,
                label_outline_width=label_outline_width,
                label_outline_color=label_outline_color,
            )
            if rendered_comp and os.path.exists(rendered_comp):
                temp_files_to_cleanup.append(rendered_comp)
                wm_idx = input_idx_counter
                input_idx_counter += 1
                extra_input_args.extend(["-i", str(rendered_comp)])
                wm_prep = f"[{wm_idx}:v]format=rgba,colorchannelmixer=aa={eff_opacity:.2f}[wm_{tag_id}_proc]"
                filter_chains.append(wm_prep)
                overlay_cmd = (
                    f"{out_video_map}[wm_{tag_id}_proc]overlay="
                    f"x='main_w*{wm_x_ratio:.4f}-overlay_w/2':"
                    f"y='main_h*{wm_y_ratio:.4f}-overlay_h/2'{enable_wm}:eval=init[v_wm_{tag_id}]"
                )
                filter_chains.append(overlay_cmd)
                out_video_map = f"[v_wm_{tag_id}]"
                return

        if (wm_type in ["image", "badge"]) and resolved_img and os.path.exists(resolved_img):
            wm_idx = input_idx_counter
            input_idx_counter += 1
            extra_input_args.extend(["-i", str(resolved_img)])

            wm_prep = f"[{wm_idx}:v]format=rgba,colorchannelmixer=aa={eff_opacity:.2f},scale={wm_w}:-1[wm_{tag_id}_proc]"
            filter_chains.append(wm_prep)

            overlay_cmd = (
                f"{out_video_map}[wm_{tag_id}_proc]overlay="
                f"x='main_w*{wm_x_ratio:.4f}-overlay_w/2':"
                f"y='main_h*{wm_y_ratio:.4f}-overlay_h/2'{enable_wm}:eval=init[v_wm_{tag_id}]"
            )
            filter_chains.append(overlay_cmd)
            out_video_map = f"[v_wm_{tag_id}]"

        elif wm_text and wm_text.strip():
            wm_png_filename = f"wm_{tag_id}_{int(time.time() * 1000)}.png"
            wm_png_path = TEMP_DIR / wm_png_filename
            rendered_wm = render_text_watermark_png(
                text=wm_text.strip(),
                output_png_path=str(wm_png_path),
                font_name="Montserrat",
                font_size=wm_font_size,
                border_width=max(2, int(wm_font_size * 0.055))
            )

            if rendered_wm and os.path.exists(rendered_wm):
                temp_files_to_cleanup.append(rendered_wm)
                wm_idx = input_idx_counter
                input_idx_counter += 1
                extra_input_args.extend(["-i", str(rendered_wm)])

                wm_prep = f"[{wm_idx}:v]format=rgba,colorchannelmixer=aa={eff_opacity:.2f}[wm_{tag_id}_proc]"
                filter_chains.append(wm_prep)

                overlay_cmd = (
                    f"{out_video_map}[wm_{tag_id}_proc]overlay="
                    f"x='main_w*{wm_x_ratio:.4f}-overlay_w/2':"
                    f"y='main_h*{wm_y_ratio:.4f}-overlay_h/2'{enable_wm}:eval=init[v_wm_{tag_id}]"
                )
                filter_chains.append(overlay_cmd)
                out_video_map = f"[v_wm_{tag_id}]"
            else:
                clean_text = wm_text.replace("'", "").replace(":", "\\:").replace("%", "").strip()
                safe_font = get_ffmpeg_safe_font_path()
                font_arg = f":fontfile='{safe_font}'" if safe_font else ""
                overlay_x_expr = f"w*{wm_x_ratio:.4f}-text_w/2"
                overlay_y_expr = f"h*{wm_y_ratio:.4f}-text_h/2"
                drawtext_cmd = (
                    f"{out_video_map}drawtext=text='{clean_text}'{font_arg}:fontsize={wm_font_size}:"
                    f"fontcolor=white@{eff_opacity:.2f}:borderw=2:bordercolor=black@{eff_opacity:.2f}:"
                    f"x='{overlay_x_expr}':y='{overlay_y_expr}'{enable_wm}[v_wm_{tag_id}]"
                )
                filter_chains.append(drawtext_cmd)
                out_video_map = f"[v_wm_{tag_id}]"

    # Apply Source Watermark if enabled
    if source_watermark_enabled:
        _apply_watermark_layer(
            source_watermark_type, source_watermark_image_path, source_watermark_text,
            source_watermark_size, source_watermark_opacity, source_watermark_x_percent,
            source_watermark_y_percent, "src",
            label_enabled=bool(source_watermark_label_enabled),
            label_text=source_watermark_label_text,
            label_position=source_watermark_label_position or "top",
            label_color=source_watermark_label_color,
            label_outline_width=source_watermark_label_outline_width,
            label_outline_color=source_watermark_label_outline_color,
        )
    # Apply Creator Watermark if enabled
    if creator_watermark_enabled:
        _apply_watermark_layer(
            creator_watermark_type, creator_watermark_image_path, creator_watermark_text,
            creator_watermark_size, creator_watermark_opacity, creator_watermark_x_percent,
            creator_watermark_y_percent, "creator"
        )
    # Fallback to legacy single watermark if neither source nor creator watermark was explicitly set
    if source_watermark_enabled is None and creator_watermark_enabled is None and watermark_enabled:
        _apply_watermark_layer(
            watermark_type, watermark_image_path, watermark_text,
            watermark_size, watermark_opacity, watermark_x_percent,
            watermark_y_percent, "legacy"
        )

    # 1.5 Burn Subtitles on combined video stream if teaser frame mode is active
    if is_teaser and ass_subtitles_path and os.path.exists(ass_subtitles_path):
        raw_ass = str(Path(ass_subtitles_path).resolve()).replace("\\", "/")
        escaped_ass = raw_ass.replace(":", "\\:").replace("'", "'\\''")
        if FONTS_DIR.exists() and (any(FONTS_DIR.glob("*.ttf")) or any(FONTS_DIR.glob("*.otf")) or any(FONTS_DIR.glob("*.woff*"))):
            raw_fonts = str(FONTS_DIR.resolve()).replace("\\", "/")
            escaped_fonts = raw_fonts.replace("'", "'\\''").replace(":", "\\:")
            filter_chains.append(f"{out_video_map}subtitles=filename='{escaped_ass}':fontsdir='{escaped_fonts}'[v_with_sub]")
        else:
            filter_chains.append(f"{out_video_map}subtitles=filename='{escaped_ass}'[v_with_sub]")
        out_video_map = "[v_with_sub]"

    # 2. Audio Processing (Original Audio with Boost, BGM with start offset, and Hook SFX at frame 0)
    audio_inputs_to_mix = []
    has_orig_audio = check_has_audio(video_path)
    if has_orig_audio:
        orig_vol = max(0.0, min(2.0, float(original_audio_volume)))
        delay_filter = f"adelay=delays={int(offset*1000)}:all=1," if (is_teaser and offset > 0) else ""
        if abs(orig_vol - 1.0) > 0.01:
            filter_chains.append(f"[0:a:0]{delay_filter}asetpts=PTS-STARTPTS,volume={orig_vol:.3f}[v_orig_boosted]")
            audio_inputs_to_mix.append("[v_orig_boosted]")
        else:
            filter_chains.append(f"[0:a:0]{delay_filter}asetpts=PTS-STARTPTS[v_orig_pts]")
            audio_inputs_to_mix.append("[v_orig_pts]")

    # BGM input with start offset & looping
    if bgm_enabled and bgm_path and os.path.exists(bgm_path):
        bgm_idx = input_idx_counter
        input_idx_counter += 1
        offset_sec = max(0.0, float(bgm_start_offset))
        if offset_sec > 0.0:
            extra_input_args.extend(["-ss", f"{offset_sec:.2f}"])
        extra_input_args.extend(["-stream_loop", "-1", "-i", str(bgm_path)])

        vol = max(0.0, min(1.0, float(bgm_volume)))
        fade_st = max(0.0, effective_dur - 1.5)
        filter_chains.append(
            f"[{bgm_idx}:a]asetpts=PTS-STARTPTS,volume={vol:.3f},afade=t=out:st={fade_st:.2f}:d=1.5[bgm_proc]"
        )
        audio_inputs_to_mix.append("[bgm_proc]")

    # Hook SFX input placed at the very first frame (t=0)
    if hook_sfx_enabled and hook_sfx_path and os.path.exists(hook_sfx_path):
        sfx_idx = input_idx_counter
        input_idx_counter += 1
        extra_input_args.extend(["-i", str(hook_sfx_path)])

        sfx_vol = max(0.0, min(2.0, float(hook_sfx_volume)))
        filter_chains.append(
            f"[{sfx_idx}:a]asetpts=PTS-STARTPTS,atrim=end={effective_dur:.2f},volume={sfx_vol:.3f}[sfx_proc]"
        )
        audio_inputs_to_mix.append("[sfx_proc]")

    # Mix audio streams together
    if len(audio_inputs_to_mix) > 1:
        mix_inputs_str = "".join(audio_inputs_to_mix)
        filter_chains.append(
            f"{mix_inputs_str}amix=inputs={len(audio_inputs_to_mix)}:duration=first:dropout_transition=2:normalize=0[a_final]"
        )
        out_audio_map = "[a_final]"
    elif len(audio_inputs_to_mix) == 1:
        single_stream = audio_inputs_to_mix[0]
        if single_stream == "[0:a:0]":
            out_audio_map = "0:a:0"
        else:
            filter_chains.append(f"{single_stream}anull[a_final]")
            out_audio_map = "[a_final]"
    else:
        out_audio_map = "0:a:0?"

    final_filter_complex = ";".join(filter_chains)

    # Video encoder (resolved from user choice: auto, nvenc, amf, qsv, cpu)
    chosen_encoder_name, chosen_encoder_args = resolve_encoder(hardware_accel)
    v_codec_args = chosen_encoder_args

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        *extra_input_args,
        "-filter_complex", final_filter_complex,
        "-map", out_video_map,
        "-map", out_audio_map,
        *v_codec_args,
        "-c:a", "aac", "-b:a", "192k",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-t", f"{effective_dur:.2f}",
        "-shortest",
        str(output_mp4_path)
    ]

    # Check if FFmpeg is installed and accessible
    if not shutil.which("ffmpeg"):
        raise RuntimeError("FFmpeg is not installed or not found in system PATH. Please install FFmpeg (e.g. 'winget install Gyan.FFmpeg') and restart your terminal.")

    # Dynamic timeouts scaled to clip duration
    render_timeout = max(360, min(2400, int(effective_dur * 8) + 120))
    cpu_render_timeout = max(480, min(3000, int(effective_dur * 12) + 180))

    logger.info(f"Rendering final vertical clip to {output_mp4_path} with {chosen_encoder_name} (Duration: {effective_dur:.1f}s, Timeout: {render_timeout}s, Selection: {hardware_accel}, BGM: {bgm_enabled}, Watermark: {watermark_enabled}, Teaser: {is_teaser})...")

    res_code = -1
    err_text = ""
    try:
        res_code, err_text = _run_ffmpeg_command_with_progress(
            cmd,
            total_duration=effective_dur,
            timeout=render_timeout,
            progress_callback=progress_callback,
            on_process_spawned=on_process_spawned
        )
    except subprocess.TimeoutExpired:
        logger.warning(f"Hardware encoder ({chosen_encoder_name}) timed out after {render_timeout}s.")
        res_code = -1
        err_text = f"Timed out after {render_timeout}s"
        err_text = f"Timed out after {render_timeout}s"

    if res_code != 0 or not (os.path.exists(output_mp4_path) and is_valid_mp4(output_mp4_path)):
        err_msg_initial = err_text[:250] if err_text else f"Timed out after {render_timeout}s"
        logger.warning(f"Hardware encoder ({chosen_encoder_name}) failed or timed out: {err_msg_initial}")
        # Automatic fallback to universal CPU encoding (libx264) if chosen hardware encoder fails
        if chosen_encoder_name != "libx264":
            logger.info(f"Retrying render with universal multi-threaded CPU encoder (libx264, timeout: {cpu_render_timeout}s)...")
            cpu_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(video_path),
                *extra_input_args,
                "-filter_complex", final_filter_complex,
                "-map", out_video_map,
                "-map", out_audio_map,
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-threads", "2",
                "-c:a", "aac", "-b:a", "192k",
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                "-shortest",
                str(output_mp4_path)
            ]
            cpu_res_code = -1
            cpu_err_text = ""
            try:
                cpu_res_code, cpu_err_text = _run_ffmpeg_command_with_progress(
                    cpu_cmd,
                    total_duration=dur,
                    timeout=cpu_render_timeout,
                    progress_callback=progress_callback,
                    on_process_spawned=on_process_spawned
                )
            except subprocess.TimeoutExpired:
                logger.error(f"FFmpeg CPU fallback timed out after {cpu_render_timeout}s.")
                if os.path.exists(output_mp4_path):
                    try:
                        os.unlink(output_mp4_path)
                    except Exception:
                        pass
                raise RuntimeError(f"FFmpeg rendering timed out after {cpu_render_timeout}s for clip of duration {dur:.1f}s.")

            if cpu_res_code == 0 and os.path.exists(output_mp4_path) and is_valid_mp4(output_mp4_path):
                logger.info(f"Successfully rendered with CPU fallback: {output_mp4_path}")
                if progress_callback:
                    progress_callback(1.0)
                return str(output_mp4_path)
            else:
                if os.path.exists(output_mp4_path):
                    try:
                        os.unlink(output_mp4_path)
                    except Exception:
                        pass
                active_err = cpu_err_text or err_text or "Unknown FFmpeg error"
                if "moov atom not found" in active_err.lower():
                    raise RuntimeError("FFmpeg rendering failed: Source video segment is incomplete ('moov atom not found'). Please retry rendering this clip.")
                logger.error(f"FFmpeg CPU fallback also failed: {active_err}")
                raise RuntimeError(f"FFmpeg rendering failed: {active_err}")
        else:
            if os.path.exists(output_mp4_path):
                try:
                    os.unlink(output_mp4_path)
                except Exception:
                    pass
            if "moov atom not found" in err_text.lower():
                raise RuntimeError("FFmpeg rendering failed: Source video segment is incomplete ('moov atom not found'). Please retry rendering this clip.")
            logger.error(f"FFmpeg render error: {err_text}")
            raise RuntimeError(f"FFmpeg rendering failed: {err_text or 'Unknown FFmpeg error'}")

    for tmp_f in temp_files_to_cleanup:
        if tmp_f and os.path.exists(tmp_f):
            try:
                os.unlink(tmp_f)
            except Exception:
                pass

    if progress_callback:
        progress_callback(1.0)
    return str(output_mp4_path)


def _resolve_local_frame_source(video_url: str, video_id: str, safe_id: str) -> Optional[Path]:
    """Resolves an uploaded or cached local MP4 file matching video_url or video_id."""
    clean_vurl = urllib.parse.unquote(video_url.strip()) if video_url else ""
    clean_vbase = os.path.basename(clean_vurl.split("?")[0]) if clean_vurl else ""

    if clean_vurl and os.path.exists(clean_vurl):
        return Path(clean_vurl)
    if video_url and os.path.exists(video_url):
        return Path(video_url)
    if clean_vurl and clean_vurl.startswith("/api/video/") and (UPLOADS_DIR / clean_vbase).exists():
        return UPLOADS_DIR / clean_vbase
    if clean_vbase and (UPLOADS_DIR / clean_vbase).exists():
        return UPLOADS_DIR / clean_vbase
    if (UPLOADS_DIR / f"{safe_id}.mp4").exists():
        return UPLOADS_DIR / f"{safe_id}.mp4"

    for q in [clean_vbase, safe_id, video_id, video_id.replace("gdrive_", "").replace("upload_", "")]:
        if not q or len(q) < 3:
            continue
        for candidate in UPLOADS_DIR.glob(f"*{q}*"):
            if candidate.is_file() and is_valid_mp4(candidate) and "_clip_" not in candidate.name:
                return candidate
    return None


def _resolve_remote_frame_target_url(video_url: str, video_id: str) -> str:
    """Normalizes Twitch/YouTube URLs for yt-dlp single-URL stream resolution or slicing."""
    from backend.utils.text import is_twitch_url, extract_twitch_info, get_twitch_canonical_url
    if video_url and is_twitch_url(video_url):
        tw_info = extract_twitch_info(video_url)
        return get_twitch_canonical_url(tw_info) if tw_info else video_url.strip()
    if is_twitch_url(video_id):
        tw_info = extract_twitch_info(video_id)
        return get_twitch_canonical_url(tw_info) if tw_info else video_id
    return video_url.strip() if video_url else f"https://www.youtube.com/watch?v={video_id}"


def _extract_single_frame_ffmpeg(
    media_source: str,
    seek_ts: float,
    out_path: Path,
    is_remote: bool = False,
) -> bool:
    """Extracts one JPEG frame from local file or direct HTTP media stream using FFmpeg."""
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if is_remote and media_source.startswith("http"):
        cmd.extend(["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "2"])
    cmd.extend([
        "-ss", f"{max(0.2, seek_ts):.2f}",
        "-i", media_source,
        "-vframes", "1",
        "-q:v", "3" if is_remote else "2",
        "-strict", "-1",
        str(out_path),
    ])
    cmd = inject_ffmpeg_thread_args(cmd, include_filter_threads=False)
    try:
        subprocess.run(
            cmd,
            capture_output=True,
            timeout=14 if is_remote else 10,
            creationflags=get_subprocess_creationflags(),
        )
    except Exception:
        return False
    return out_path.exists() and out_path.stat().st_size > 1500


def extract_clip_frame(video_url: str, video_id: str, timestamp: float = 0.0, cookies_content: Optional[str] = None) -> Optional[str]:
    """
    Extracts a single JPEG image frame at timestamp for the real video preview.
    Caches the frame on disk in TEMP_DIR / 'frames'.
    Guarantees returning a real video frame, never a promotional thumbnail.
    """
    frames_dir = TEMP_DIR / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', video_id)
    sec = max(0, int(round(timestamp)))
    seek_ts = max(0.2, float(timestamp))
    frame_path = frames_dir / f"{safe_id}_{sec}.jpg"

    if frame_path.exists() and frame_path.stat().st_size > 1500:
        return str(frame_path)

    # 0. Check if this is an uploaded or gdrive local video in UPLOADS_DIR or specified by video_url
    local_source = _resolve_local_frame_source(video_url, video_id, safe_id)
    if local_source and local_source.exists():
        if _extract_single_frame_ffmpeg(str(local_source), seek_ts, frame_path, is_remote=False):
            return str(frame_path)

    # 1. Check local full raw downloads/exports (skip individual _clip_ exports so timestamps match accurately)
    local_candidates = list(TEMP_DIR.glob(f"*{safe_id}*.mp4")) + list(EXPORTS_DIR.glob(f"*{safe_id}*.mp4"))
    for candidate in local_candidates:
        if (
            candidate.exists()
            and candidate.stat().st_size > 10000
            and "slice_" not in candidate.name
            and "_clip_" not in candidate.name
            and is_valid_mp4(candidate)
        ):
            if _extract_single_frame_ffmpeg(str(candidate), seek_ts, frame_path, is_remote=False):
                return str(frame_path)

    # 2. Extract a tiny 1-second slice of progressive/720p video using yt-dlp + ffmpeg (with guest-mode fallback)
    try:
        clean_url = _resolve_remote_frame_target_url(video_url, video_id)
        with ephemeral_cookies_file(cookies_content) as temp_cookies:
            has_cookies = temp_cookies is not None or get_effective_cookies_path() is not None
            attempts = [True, False] if has_cookies else [False]
            t_start = seek_ts
            t_end = seek_ts + 1.0
            t_start_fmt = format_section_time(t_start)
            t_end_fmt = format_section_time(t_end)

            for use_cookies in attempts:
                temp_slice = frames_dir / f"slice_{safe_id}_{sec}_{uuid.uuid4().hex[:4]}.mp4"
                try:
                    base_cmd = get_yt_dlp_base_cmd(
                        include_cookies=use_cookies,
                        cookies_path=temp_cookies if use_cookies else None,
                    )
                    slice_cmd = [
                        *base_cmd,
                        "-f", "bestvideo[height<=720][ext=mp4]/18/best[height<=720]/best",
                        "--socket-timeout", "15",
                        "--download-sections", f"*{t_start_fmt}-{t_end_fmt}",
                        "-o", str(temp_slice),
                        "--no-warnings",
                        clean_url
                    ]
                    subprocess.run(
                        slice_cmd,
                        capture_output=True,
                        text=True,
                        timeout=20,
                        creationflags=get_subprocess_creationflags(),
                    )
                    if temp_slice.exists() and temp_slice.stat().st_size > 1000:
                        _extract_single_frame_ffmpeg(str(temp_slice), 0.2, frame_path, is_remote=False)
                finally:
                    if temp_slice.exists():
                        try:
                            temp_slice.unlink()
                        except Exception:
                            pass

                if frame_path.exists() and frame_path.stat().st_size > 1500:
                    return str(frame_path)
    except Exception as e:
        logger.warning(f"Slice frame extraction failed for {video_id}: {e}")

    # 3. Check any existing frame for this video in frames_dir matching timestamp
    existing_frames = []
    for f in frames_dir.glob(f"{safe_id}_*.jpg"):
        try:
            ts_val = float(f.stem.split("_")[-1])
            if abs(ts_val - seek_ts) <= 15.0:
                existing_frames.append(f)
        except Exception:
            pass
    if existing_frames:
        return str(existing_frames[0])

    return None


def extract_clip_frames_batch(
    video_url: str,
    video_id: str,
    timestamps: List[float],
    cookies_content: Optional[str] = None,
) -> List[int]:
    """
    Pre-warms JPEG preview frames for all clip timestamps in one batch.
    Resolves remote stream URL once via yt-dlp -g and runs polite parallel FFmpeg seeks,
    falling back to single-slice extraction for any remaining missing frames.
    Returns sorted list of ready integer second timestamps.
    """
    frames_dir = TEMP_DIR / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', video_id)

    unique_secs = sorted({max(0, int(round(ts))) for ts in timestamps if ts is not None})[:40]
    if not unique_secs:
        return []

    ready_secs = set()
    missing_secs: List[int] = []
    for sec in unique_secs:
        frame_path = frames_dir / f"{safe_id}_{sec}.jpg"
        if frame_path.exists() and frame_path.stat().st_size > 1500:
            ready_secs.add(sec)
        else:
            missing_secs.append(sec)

    if not missing_secs:
        return sorted(ready_secs)

    local_source = _resolve_local_frame_source(video_url, video_id, safe_id)
    if local_source and local_source.exists():
        def _extract_local_sec(sec_val: int) -> Optional[int]:
            out = frames_dir / f"{safe_id}_{sec_val}.jpg"
            ok = _extract_single_frame_ffmpeg(str(local_source), max(0.2, float(sec_val)), out, is_remote=False)
            return sec_val if ok else None

        worker_cap = max(1, get_cpu_budget().prewarm_workers)
        with ThreadPoolExecutor(max_workers=worker_cap) as pool:
            for done_sec in pool.map(_extract_local_sec, missing_secs):
                if done_sec is not None:
                    ready_secs.add(done_sec)
        return sorted(ready_secs)

    # Local-only uploads/gdrive should never try yt-dlp
    if video_id.startswith("upload_") or video_id.startswith("gdrive_"):
        return sorted(ready_secs)

    # Resolve direct stream URL ONCE via yt-dlp -g for fast HTTP-range FFmpeg seeks (with guest-mode fallback)
    stream_url: Optional[str] = None
    try:
        clean_url = _resolve_remote_frame_target_url(video_url, video_id)
        with ephemeral_cookies_file(cookies_content) as temp_cookies:
            has_cookies = temp_cookies is not None or get_effective_cookies_path() is not None
            attempts = [True, False] if has_cookies else [False]
            for use_cookies in attempts:
                mode_label = "with cookies" if use_cookies else "guest mode"
                base_cmd = get_yt_dlp_base_cmd(
                    include_cookies=use_cookies,
                    cookies_path=temp_cookies if use_cookies else None,
                )
                url_cmd = [
                    *base_cmd,
                    "-g",
                    "-f", "bestvideo[height<=720][ext=mp4]/18/best[height<=720]/best",
                    "--socket-timeout", "15",
                    "--no-warnings",
                    "--no-playlist",
                    clean_url,
                ]
                res = subprocess.run(url_cmd, capture_output=True, text=True, timeout=18)
                if res.returncode == 0 and res.stdout:
                    lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip().startswith("http")]
                    if lines:
                        stream_url = lines[0]
                        break
                err_txt = ((res.stderr or "") or (res.stdout or "")).strip()[:200]
                logger.warning(f"Batch stream URL resolution failed for {video_id} ({mode_label}): {err_txt or f'rc={res.returncode}'}")
    except Exception as e:
        logger.warning(f"Batch stream URL resolution failed for {video_id}: {e}")

    still_missing: List[int] = []
    if stream_url:
        def _extract_remote_sec(sec_val: int) -> Tuple[int, bool]:
            out = frames_dir / f"{safe_id}_{sec_val}.jpg"
            ok = _extract_single_frame_ffmpeg(stream_url, max(0.2, float(sec_val)), out, is_remote=True)
            return (sec_val, ok)

        worker_cap = max(1, get_cpu_budget().prewarm_workers)
        with ThreadPoolExecutor(max_workers=worker_cap) as pool:
            for sec_val, ok in pool.map(_extract_remote_sec, missing_secs):
                if ok:
                    ready_secs.add(sec_val)
                else:
                    still_missing.append(sec_val)
    else:
        still_missing = list(missing_secs)

    # Fallback: bounded slice extraction if direct stream URL wasn't seekable (e.g., segmented manifest)
    if still_missing:
        def _fallback_slice(sec_val: int) -> Optional[int]:
            out = extract_clip_frame(video_url, video_id, float(sec_val), cookies_content)
            expected = frames_dir / f"{safe_id}_{sec_val}.jpg"
            if expected.exists() and expected.stat().st_size > 1500:
                return sec_val
            if out and os.path.exists(out):
                return sec_val
            return None

        fallback_cap = max(1, min(2, get_cpu_budget().prewarm_workers))
        with ThreadPoolExecutor(max_workers=fallback_cap) as pool:
            for done_sec in pool.map(_fallback_slice, still_missing):
                if done_sec is not None:
                    ready_secs.add(done_sec)

    return sorted(ready_secs)
