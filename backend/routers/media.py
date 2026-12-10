import asyncio
import hashlib
import json
import logging
import os
import re
import subprocess
import urllib.parse
import uuid
import io
from pathlib import Path
from typing import Optional, Tuple

import requests
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel
from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile, status
from fastapi.responses import FileResponse, StreamingResponse

from backend.utils.text import canonical_video_url
from backend.video.face_tracker import (
    derive_timeline_from_stream_raw_obs,
    get_raw_obs_scan_ts,
    get_shared_mp4_timeline_cache_path,
    get_shared_raw_clip_path,
)
from backend.video_engine import _resolve_local_frame_source
from backend.services.youtube_service import (
    _clean_channel_name,
    _is_valid_channel_avatar_url,
    fetch_video_metadata,
    fetch_youtube_channel_avatar,
    get_youtube_oembed_info,
)
from backend.cpu_budget import (
    get_subprocess_creationflags,
    heavy_cpu_guard,
    inject_ffmpeg_thread_args,
)
from backend.config import (
    CHANNEL_WATERMARKS_DIR,
    EXPORTS_DIR,
    TEMP_DIR,
    UPLOADS_DIR,
    FONTS_DIR,
    WATERMARKS_DIR,
    analyze_clip_framing_timeline,
    analyze_frame_sequence_framing_timeline,
    detect_speaker_face_box,
    download_clip_segment,
    extract_clip_frame,
    extract_clip_frames_batch,
    get_video_file_metadata,
    is_valid_mp4,
    logger,
)

router = APIRouter(tags=["Media"])


MAX_VIDEO_UPLOAD_BYTES = 4 * 1024 * 1024 * 1024   # 4 GB
MAX_AUDIO_UPLOAD_BYTES = 100 * 1024 * 1024        # 100 MB
MAX_SFX_UPLOAD_BYTES = 50 * 1024 * 1024           # 50 MB
MAX_IMAGE_UPLOAD_BYTES = 25 * 1024 * 1024         # 25 MB
MAX_FONT_UPLOAD_BYTES = 50 * 1024 * 1024          # 50 MB


def _is_safe_path(target_path: Path) -> bool:
    """Ensures the resolved file path is strictly located within allowed media directories."""
    try:
        resolved = target_path.resolve()
        allowed_roots = [
            UPLOADS_DIR.resolve(),
            TEMP_DIR.resolve(),
            EXPORTS_DIR.resolve(),
            FONTS_DIR.resolve(),
            WATERMARKS_DIR.resolve(),
            CHANNEL_WATERMARKS_DIR.resolve(),
        ]
        return any(resolved == root or resolved.is_relative_to(root) for root in allowed_roots)
    except Exception:
        return False


async def _save_uploaded_file_chunked(file: UploadFile, save_path: Path, max_bytes: int) -> int:
    """
    Streams upload content in 1MB chunks to disk while enforcing a strict maximum size limit
    to prevent memory exhaustion (OOM) and disk flood attacks.
    """
    total_written = 0
    chunk_size = 1024 * 1024  # 1 MB
    try:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "wb") as f:
            while chunk := await file.read(chunk_size):
                total_written += len(chunk)
                if total_written > max_bytes:
                    f.close()
                    if save_path.exists():
                        save_path.unlink()
                    limit_mb = round(max_bytes / (1024 * 1024))
                    raise HTTPException(
                        status_code=413,
                        detail=f"Uploaded file exceeds the maximum allowed size limit of {limit_mb} MB."
                    )
                f.write(chunk)
        return total_written
    except HTTPException:
        raise
    except Exception as e:
        if save_path.exists():
            try:
                save_path.unlink()
            except Exception:
                pass
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {str(e)}")


@router.post("/api/upload-video")
async def upload_video(
    file: UploadFile = File(...),
    client_duration: Optional[float] = Form(None),
    client_width: Optional[int] = Form(None),
    client_height: Optional[int] = Form(None),
    original_filename: Optional[str] = Form(None),
):
    """
    Handles local video or browser-extracted audio uploads (.mp4, .mov, .mkv, .webm, .avi, .wav, .mp3, etc.).
    Extracts metadata and saves to uploads folder.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    display_filename = original_filename or file.filename
    ext = os.path.splitext(file.filename)[1].lower()
    allowed = [".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".wmv", ".wav", ".mp3", ".m4a", ".ogg", ".aac", ".flac"]
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported media format. Allowed: {', '.join(allowed)}")
    
    actual_ext = os.path.splitext(file.filename)[1].lower()
    base_display = os.path.splitext(display_filename)[0]
    clean_base = re.sub(r'[^a-zA-Z0-9_.-]', '_', base_display)
    unique_id = f"upload_{uuid.uuid4().hex[:10]}"
    unique_name = f"{unique_id}_{clean_base}{actual_ext}"
    save_path = UPLOADS_DIR / unique_name
    
    try:
        bytes_written = await _save_uploaded_file_chunked(file, save_path, MAX_VIDEO_UPLOAD_BYTES)
        meta = await asyncio.to_thread(get_video_file_metadata, save_path)
        
        final_duration = meta.get("duration") or (client_duration if client_duration and client_duration > 0 else 0.0)
        final_width = (client_width if client_width and client_width > 0 else meta.get("width")) or 1920
        final_height = (client_height if client_height and client_height > 0 else meta.get("height")) or 1080
        
        logger.info(f"Uploaded media '{display_filename}' -> saved as '{unique_name}' ({final_duration}s, {final_width}x{final_height}, {bytes_written} bytes)")
        
        return {
            "success": True,
            "video_id": save_path.stem,
            "unique_id": unique_id,
            "filename": display_filename,
            "saved_name": unique_name,
            "file_path": str(save_path),
            "video_url": f"/api/video/{unique_name}",
            "duration": final_duration,
            "width": final_width,
            "height": final_height,
            "has_audio": True,
            "size_bytes": bytes_written
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to upload video: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to process video upload: {str(e)}")


def _is_incomplete_download_file(path: Path) -> bool:
    """Returns True for partial yt-dlp downloads or internal sync scratch files."""
    name_lower = path.name.lower()
    return (
        name_lower.endswith((".part", ".ytdl", ".tmp", ".temp"))
        or ".part-" in name_lower
        or "-frag" in name_lower
        or name_lower.startswith("sync_audio_")
        or name_lower.startswith("sync_slice_")
    )


def _probe_audio_and_duration(file_path: Path) -> Tuple[bool, float]:
    """Verifies via a single ffprobe call that the file has an audio stream and returns its duration."""
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=index",
                "-show_entries", "format=duration",
                "-of", "json",
                str(file_path),
            ],
            capture_output=True,
            text=True,
            timeout=8,
        )
        if res.returncode != 0 or not res.stdout:
            return (False, 0.0)
        data = json.loads(res.stdout)
        has_audio = bool(data.get("streams"))
        dur_raw = (data.get("format") or {}).get("duration")
        dur = float(dur_raw) if dur_raw not in (None, "N/A", "") else 0.0
        return (has_audio, dur)
    except Exception:
        return (False, 0.0)


def _find_video_file_on_disk(file_name: str) -> Optional[Path]:
    import urllib.parse
    clean_name = urllib.parse.unquote(os.path.basename(file_name.split("?")[0])).strip()
    
    # Check direct paths
    for base in [UPLOADS_DIR, TEMP_DIR, EXPORTS_DIR]:
        candidate = base / clean_name
        if (
            candidate.exists()
            and candidate.is_file()
            and _is_safe_path(candidate)
            and not _is_incomplete_download_file(candidate)
        ):
            return candidate

    # Search directory listings without regex/glob pitfalls
    all_files: list[Path] = []
    for d in [UPLOADS_DIR, TEMP_DIR, EXPORTS_DIR]:
        if d.exists():
            all_files.extend([
                f for f in d.iterdir()
                if (
                    f.is_file()
                    and _is_safe_path(f)
                    and not f.name.startswith("yt_audio_")
                    and not f.name.startswith("twitch_audio_")
                    and not _is_incomplete_download_file(f)
                )
            ])

    # Prioritize real video files over raw audio / temp clips
    video_exts = {".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v"}
    all_files.sort(key=lambda f: (0 if f.suffix.lower() in video_exts else 1, -f.stat().st_size if f.exists() else 0))

    clean_lower = clean_name.lower()
    
    # 1. Exact case-insensitive match
    for f in all_files:
        if f.name.lower() == clean_lower:
            return f

    # 2. Match without extension
    stem_lower = os.path.splitext(clean_lower)[0]
    for f in all_files:
        if f.stem.lower() == stem_lower or f.stem.lower() == clean_lower:
            return f

    # 3. Match Google Drive or Upload ID substring
    drive_match = re.search(r'([a-zA-Z0-9_-]{20,})', clean_name)
    if drive_match:
        fid = drive_match.group(1)
        for f in all_files:
            if fid in f.name:
                return f

    upload_match = re.search(r'(upload_[a-zA-Z0-9]{6,})', clean_name)
    if upload_match:
        uid = upload_match.group(1)
        for f in all_files:
            if uid in f.name:
                return f

    # 4. Containment matching
    for f in all_files:
        if clean_lower in f.name.lower() or f.stem.lower() in clean_lower:
            return f

    return None


def resolve_media_source_path(source_str: str) -> Optional[Path]:
    """
    Resolves a file path on disk from raw filename, relative API path, or URL.
    Handles /api/download-rendered/, /api/video/, /api/audio/, and raw filenames.
    """
    if not source_str:
        return None
    clean = source_str.strip()
    if "://" in clean:
        clean = urllib.parse.urlparse(clean).path
    if clean.startswith("/api/download-rendered/"):
        clean = clean[len("/api/download-rendered/"):]
    elif clean.startswith("/api/video/"):
        clean = clean[len("/api/video/"):]
    elif clean.startswith("/api/audio/"):
        clean = clean[len("/api/audio/"):]

    clean = clean.split("?")[0]
    clean = urllib.parse.unquote(os.path.basename(clean)).strip()
    return _find_video_file_on_disk(clean)


@router.get("/api/clip-audio")
async def extract_clip_audio_stream(
    source_url: Optional[str] = None,
    file_name: Optional[str] = None,
    start_time: float = 0.0,
    duration: Optional[float] = None,
):
    """
    Extracts high-fidelity uncompressed 44.1kHz stereo WAV audio from a media file on the server.
    Used by Client GPU (WebCodecs) renderer to reliably decode and mux audio without container errors.
    """
    target = file_name or source_url
    if not target:
        raise HTTPException(status_code=400, detail="Missing source_url or file_name parameter")

    file_path = resolve_media_source_path(target)
    if not file_path or not file_path.exists() or not _is_safe_path(file_path):
        raise HTTPException(status_code=404, detail="Media source file not found on server")

    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(max(0.0, start_time)),
        "-i", str(file_path),
    ]
    if duration and duration > 0:
        cmd.extend(["-t", str(duration)])

    cmd.extend([
        "-vn",
        "-c:a", "pcm_s16le",
        "-ar", "44100",
        "-ac", "2",
        "-f", "wav",
        "pipe:1"
    ])

    try:
        proc = await asyncio.to_thread(
            subprocess.run,
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=max(30, int((duration or 10) * 2) + 15)
        )
        if proc.returncode != 0 or not proc.stdout:
            err = proc.stderr.decode("utf-8", errors="ignore")
            logger.warning(f"Audio extraction ffmpeg error for {file_path.name}: {err}")
            raise HTTPException(status_code=500, detail="Failed to extract audio track")

        return Response(
            content=proc.stdout,
            media_type="audio/wav",
            headers={
                "Content-Disposition": f'inline; filename="{file_path.stem}_audio.wav"',
                "Content-Type": "audio/wav",
                "Cache-Control": "public, max-age=3600"
            }
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Audio extraction timed out")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in extract_clip_audio_stream: {e}")
        raise HTTPException(status_code=500, detail=str(e))


_ACOUSTIC_AUDIO_LOCKS: dict[str, asyncio.Lock] = {}
_PREWARM_FRAME_LOCKS: dict[str, asyncio.Lock] = {}


def _get_video_lock(registry: dict[str, asyncio.Lock], video_id: str) -> asyncio.Lock:
    lock = registry.get(video_id)
    if lock is None:
        lock = asyncio.Lock()
        registry[video_id] = lock
    return lock


def _get_acoustic_lock(video_id: str) -> asyncio.Lock:
    return _get_video_lock(_ACOUSTIC_AUDIO_LOCKS, video_id)


class ClipAcousticSyncRequest(BaseModel):
    video_id: str
    video_url: Optional[str] = None
    start_time: float = 0.0
    end_time: float = 0.0
    language: Optional[str] = None
    fallback_transcript: Optional[list] = None
    cookies: Optional[str] = None


class ClipFramesPrewarmRequest(BaseModel):
    video_id: str
    video_url: Optional[str] = None
    timestamps: list[float] = []
    cookies: Optional[str] = None


def _slice_audio_wav_sync(source_path: Path, wav_path: Path, start_time: float, duration: float) -> bool:
    """Slices [start_time, start_time + duration] audio into a 16kHz mono PCM WAV file."""
    cmd = inject_ffmpeg_thread_args([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-ss", str(start_time),
        "-i", str(source_path),
        "-t", str(duration),
        "-vn",
        "-c:a", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        str(wav_path),
    ], include_filter_threads=False)
    with heavy_cpu_guard():
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=45,
            creationflags=get_subprocess_creationflags(),
        )
    if proc.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 1024:
        err_msg = (proc.stderr or b"").decode("utf-8", errors="ignore").strip()
        logger.warning(f"Failed to slice audio from '{source_path.name}' ({proc.returncode}): {err_msg or 'empty output'}")
        if wav_path.exists():
            try:
                wav_path.unlink()
            except Exception:
                pass
        return False
    return True


def _find_cached_audio_or_media_with_audio(
    video_id: str,
    video_url: Optional[str] = None,
    min_required_end: float = 0.0,
) -> Optional[Path]:
    """Finds a valid completed full-source audio/media file covering [0..min_required_end]."""
    def _covers_range(cand: Path) -> bool:
        has_audio, dur = _probe_audio_and_duration(cand)
        if not has_audio:
            return False
        if min_required_end > 1.0 and dur > 0.0 and dur < min_required_end:
            return False
        return True

    for pattern in (f"yt_audio_{video_id}.*", f"twitch_audio_*{video_id}*.*"):
        for cand in TEMP_DIR.glob(pattern):
            if (
                cand.is_file()
                and not _is_incomplete_download_file(cand)
                and cand.stat().st_size > 10000
                and _covers_range(cand)
            ):
                return cand

    is_local_only = video_id.startswith("upload_") or video_id.startswith("gdrive_")
    if is_local_only or (video_url and "/api/video/" in video_url):
        for lookup_key in (video_id, video_url or ""):
            if not lookup_key:
                continue
            local_cand = resolve_media_source_path(lookup_key)
            if (
                local_cand
                and local_cand.exists()
                and not _is_incomplete_download_file(local_cand)
                and "_clip_" not in local_cand.name.lower()
                and local_cand.stat().st_size > 1024
                and _covers_range(local_cand)
            ):
                return local_cand

    for cand in EXPORTS_DIR.glob(f"*{video_id}_raw_*"):
        if (
            cand.is_file()
            and not _is_incomplete_download_file(cand)
            and cand.stat().st_size > 10000
            and _covers_range(cand)
        ):
            return cand

    return None


@router.post("/api/clip-acoustic-sync")
async def api_clip_acoustic_sync(req: ClipAcousticSyncRequest):
    """
    Transcribes word-level acoustic timestamps directly from the audio of the specified clip segment.
    Prefers cached/lightweight audio-only stream so batch syncing multiple clips stays fast.
    """
    video_id = (req.video_id or "").strip()
    if not video_id:
        raise HTTPException(status_code=400, detail="Missing video_id parameter")

    start_time = max(0.0, float(req.start_time or 0.0))
    end_time = max(start_time + 0.5, float(req.end_time or (start_time + 30.0)))
    duration = end_time - start_time
    min_needed = start_time + 0.5

    safe_vid = re.sub(r'[^a-zA-Z0-9_-]', '_', video_id)[:16] or "clip"
    temp_clip_wav = TEMP_DIR / f"sync_audio_{safe_vid}_{int(start_time)}_{int(end_time)}_{uuid.uuid4().hex[:6]}.wav"
    temp_downloaded_slice: Optional[Path] = None
    audio_ready = False

    # 1. Try existing usable source on disk first
    source_media_path = await asyncio.to_thread(
        _find_cached_audio_or_media_with_audio, video_id, req.video_url, min_needed
    )
    if source_media_path:
        audio_ready = await asyncio.to_thread(
            _slice_audio_wav_sync, source_media_path, temp_clip_wav, start_time, duration
        )

    # 2. Fallback for remote YouTube/Twitch streams: download & cache audio-only track once, then slice
    is_local_only = video_id.startswith("upload_") or video_id.startswith("gdrive_")
    if not audio_ready and not is_local_only:
        async with _get_acoustic_lock(video_id):
            # Re-check in case an earlier concurrent request just finished caching yt_audio
            cached_after_wait = await asyncio.to_thread(
                _find_cached_audio_or_media_with_audio, video_id, req.video_url, min_needed
            )
            if cached_after_wait:
                audio_ready = await asyncio.to_thread(
                    _slice_audio_wav_sync, cached_after_wait, temp_clip_wav, start_time, duration
                )

            if not audio_ready:
                try:
                    from backend.services.youtube_service import download_youtube_audio_file
                    is_twitch = video_id.startswith("twitch_") or ("twitch.tv" in (req.video_url or "").lower())
                    audio_target = (req.video_url or video_id) if is_twitch else video_id
                    cached_audio = await asyncio.to_thread(
                        download_youtube_audio_file,
                        audio_target,
                        TEMP_DIR,
                        None,
                        req.cookies,
                        None,
                    )
                    if cached_audio and Path(cached_audio).exists() and not _is_incomplete_download_file(Path(cached_audio)):
                        audio_ready = await asyncio.to_thread(
                            _slice_audio_wav_sync, Path(cached_audio), temp_clip_wav, start_time, duration
                        )
                except Exception as audio_err:
                    logger.warning(f"Audio-only download fallback failed for acoustic sync ({video_id}): {audio_err}")

        # Last-resort fallback: download just the time slice via download_clip_segment
        if not audio_ready:
            try:
                from backend.video_engine import download_clip_segment
                target_url = req.video_url or f"https://www.youtube.com/watch?v={video_id}"
                temp_mp4_name = f"sync_slice_{safe_vid}_{int(start_time)}_{int(end_time)}_{uuid.uuid4().hex[:6]}.mp4"
                downloaded_slice = await asyncio.to_thread(
                    download_clip_segment,
                    target_url,
                    start_time,
                    end_time,
                    temp_mp4_name,
                    req.cookies,
                )
                if downloaded_slice and os.path.exists(downloaded_slice):
                    temp_downloaded_slice = Path(downloaded_slice)
                    audio_ready = await asyncio.to_thread(
                        _slice_audio_wav_sync, temp_downloaded_slice, temp_clip_wav, 0.0, duration
                    )
            except Exception as e:
                logger.warning(f"Could not download slice for acoustic sync: {e}")

    # 3. Run acoustic transcription with transcribe_clip_words
    from backend.video_engine import transcribe_clip_words
    words = []
    audio_to_transcribe = str(temp_clip_wav) if (audio_ready and temp_clip_wav.exists()) else None

    try:
        if not audio_to_transcribe:
            raise HTTPException(
                status_code=422,
                detail="Gagal mengekstrak atau mengunduh trek suara klip untuk Auto-Sync Suara.",
            )

        words = await asyncio.to_thread(
            transcribe_clip_words,
            audio_to_transcribe,
            req.fallback_transcript,
            start_time,
            end_time,
            req.language,
        )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in acoustic transcription: {e}")
        raise HTTPException(status_code=500, detail=f"Gagal menyinkronkan suara klip: {e}")
    finally:
        for tmp_file in (temp_clip_wav, temp_downloaded_slice):
            if tmp_file and tmp_file.exists():
                try:
                    tmp_file.unlink()
                except Exception:
                    pass

    return {
        "success": True,
        "words": words or [],
        "clip_start": start_time,
        "clip_end": end_time,
    }


def _stream_file_with_range(file_path: Path, request: Request, cache_control: Optional[str] = None):
    """Streams a verified local media file with HTTP 206 Partial Content byte-range support."""
    file_size = file_path.stat().st_size
    ext = os.path.splitext(file_path.name)[1].lower()
    if ext == ".webm":
        media_type = "video/webm"
    elif ext == ".mov":
        media_type = "video/quicktime"
    elif ext == ".mkv":
        media_type = "video/x-matroska"
    elif ext == ".avi":
        media_type = "video/x-msvideo"
    elif ext == ".wav":
        media_type = "audio/wav"
    elif ext == ".mp3":
        media_type = "audio/mpeg"
    elif ext in [".m4a", ".aac", ".ogg", ".flac"]:
        media_type = f"audio/{ext[1:]}"
    else:
        media_type = "video/mp4"

    extra_headers = {"Cache-Control": cache_control} if cache_control else {}
    range_header = request.headers.get("range")
    if not range_header:
        def iter_full():
            with open(file_path, "rb") as f:
                while chunk := f.read(1024 * 512):
                    yield chunk

        return StreamingResponse(
            iter_full(),
            status_code=200,
            media_type=media_type,
            headers={
                "Content-Length": str(file_size),
                "Accept-Ranges": "bytes",
                "Content-Type": media_type,
                "Content-Disposition": f'inline; filename="{file_path.name}"',
                **extra_headers,
            }
        )

    range_match = re.match(r"bytes=(\d+)-(\d*)", range_header)
    if not range_match:
        return Response(status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE)

    start = int(range_match.group(1))
    end = int(range_match.group(2)) if range_match.group(2) else file_size - 1

    if start >= file_size or end >= file_size or start > end:
        return Response(
            status_code=status.HTTP_416_REQUESTED_RANGE_NOT_SATISFIABLE,
            headers={"Content-Range": f"bytes */{file_size}"}
        )

    content_length = end - start + 1

    def iter_range():
        with open(file_path, "rb") as f:
            f.seek(start)
            bytes_left = content_length
            while bytes_left > 0:
                chunk_size = min(1024 * 512, bytes_left)
                data = f.read(chunk_size)
                if not data:
                    break
                bytes_left -= len(data)
                yield data

    return StreamingResponse(
        iter_range(),
        status_code=206,
        media_type=media_type,
        headers={
            "Content-Range": f"bytes {start}-{end}/{file_size}",
            "Accept-Ranges": "bytes",
            "Content-Length": str(content_length),
            "Content-Type": media_type,
            "Content-Disposition": f'inline; filename="{file_path.name}"',
            **extra_headers,
        }
    )


@router.get("/api/video/{file_name:path}")
def get_video_file(file_name: str, request: Request):
    """
    Streams local video files with HTTP byte ranges support (HTTP 206 Partial Content)
    for smooth seeking, immediate playback start, and previewing without loading the whole file.
    """
    file_path = _find_video_file_on_disk(file_name)
    if not file_path or not file_path.exists() or not _is_safe_path(file_path):
        raise HTTPException(status_code=404, detail="Video file not found")
    return _stream_file_with_range(file_path, request)


@router.get("/api/clip-raw")
def get_shared_raw_clip_stream(
    request: Request,
    video_id: str,
    clip_start: float = 0.0,
    clip_end: float = 30.0,
):
    """
    Streams the WYSIWYG pre-cached local raw MP4 slice `[clip_start, clip_end]` with HTTP Range
    so Live Preview plays frame-identical source pixels alongside OpenCV & FFmpeg without iframe lag.
    """
    shared_raw = get_shared_raw_clip_path(TEMP_DIR, video_id, float(clip_start), float(clip_end))
    if not shared_raw or not shared_raw.exists() or not _is_safe_path(shared_raw) or not is_valid_mp4(shared_raw):
        raise HTTPException(status_code=404, detail="Pre-cached clip MP4 not ready yet")
    return _stream_file_with_range(shared_raw, request, cache_control="public, max-age=3600")


@router.post("/api/upload-bgm")
async def upload_bgm(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    ext = os.path.splitext(file.filename)[1].lower()
    allowed = [".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"]
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format. Allowed: {', '.join(allowed)}")
    
    clean_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', file.filename)
    unique_name = f"bgm_{uuid.uuid4().hex[:8]}_{clean_name}"
    save_path = UPLOADS_DIR / unique_name
    
    try:
        bytes_written = await _save_uploaded_file_chunked(file, save_path, MAX_AUDIO_UPLOAD_BYTES)
        return {
            "success": True,
            "filename": file.filename,
            "saved_name": unique_name,
            "file_path": str(save_path),
            "url": f"/api/audio/{unique_name}",
            "size_bytes": bytes_written
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to upload BGM: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/audio/{file_name}")
def get_audio_file(file_name: str):
    clean_name = os.path.basename(file_name)
    file_path = UPLOADS_DIR / clean_name
    if not file_path.exists() or not _is_safe_path(file_path):
        raise HTTPException(status_code=404, detail="Audio file not found")
    media_type = "audio/mpeg" if clean_name.endswith(".mp3") else "audio/wav" if clean_name.endswith(".wav") else "application/octet-stream"
    return FileResponse(file_path, media_type=media_type, filename=clean_name)


@router.post("/api/upload-sfx")
async def upload_hook_sfx(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    ext = os.path.splitext(file.filename)[1].lower()
    allowed = [".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"]
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format. Allowed: {', '.join(allowed)}")

    clean_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', file.filename)
    unique_name = f"sfx_{uuid.uuid4().hex[:8]}_{clean_name}"
    save_path = UPLOADS_DIR / unique_name

    try:
        bytes_written = await _save_uploaded_file_chunked(file, save_path, MAX_SFX_UPLOAD_BYTES)
        return {
            "success": True,
            "filename": file.filename,
            "saved_name": unique_name,
            "file_path": str(save_path),
            "url": f"/api/audio/{unique_name}",
            "size_bytes": bytes_written
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to upload Hook SFX: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/api/upload-watermark")
async def upload_watermark(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    ext = os.path.splitext(file.filename)[1].lower()
    allowed = [".png", ".jpg", ".jpeg", ".webp", ".svg"]
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported image format. Allowed: {', '.join(allowed)}")
    # Save creator watermarks in permanent WATERMARKS_DIR (protected from temp auto-cleanup)
    WATERMARKS_DIR.mkdir(parents=True, exist_ok=True)
    clean_name = re.sub(r'[^a-zA-Z0-9_.-]', '_', file.filename)
    unique_name = f"wm_{uuid.uuid4().hex[:8]}_{clean_name}"
    save_path = WATERMARKS_DIR / unique_name
    
    try:
        bytes_written = await _save_uploaded_file_chunked(file, save_path, MAX_IMAGE_UPLOAD_BYTES)
        return {
            "success": True,
            "filename": file.filename,
            "saved_name": unique_name,
            "file_path": str(save_path),
            "url": f"/api/watermark/{unique_name}",
            "size_bytes": bytes_written
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to upload watermark: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/api/watermark/{file_name}")
def get_watermark_file(file_name: str):
    clean_name = os.path.basename(file_name)
    file_path = None
    for base_dir in (WATERMARKS_DIR, CHANNEL_WATERMARKS_DIR, UPLOADS_DIR):
        cand = base_dir / clean_name
        if cand.exists() and cand.is_file() and _is_safe_path(cand):
            file_path = cand
            break
    if file_path is None:
        raise HTTPException(status_code=404, detail="Watermark file not found")
    media_type = (
        "image/svg+xml" if clean_name.endswith(".svg")
        else "image/png" if clean_name.endswith(".png")
        else "image/jpeg" if (clean_name.endswith(".jpg") or clean_name.endswith(".jpeg"))
        else "image/webp"
    )
    return FileResponse(file_path, media_type=media_type, filename=clean_name)


@router.delete("/api/watermark/{file_name}")
def delete_watermark_file(file_name: str):
    """Deletes an uploaded creator watermark asset when explicitly removed by the user."""
    clean_name = os.path.basename(file_name)
    if not clean_name.startswith("wm_") or clean_name.startswith(("wm_avatar_ch_", "wm_badge_ch_")):
        return {"success": True, "deleted": False}
    deleted = False
    for base_dir in (WATERMARKS_DIR, UPLOADS_DIR):
        cand = base_dir / clean_name
        if cand.exists() and cand.is_file() and _is_safe_path(cand):
            try:
                cand.unlink()
                deleted = True
            except Exception as e:
                logger.warning(f"Failed to delete watermark {cand}: {e}")
    return {"success": True, "deleted": deleted}


class FetchChannelBrandingRequest(BaseModel):
    url: str
    channel_name: Optional[str] = None
    avatar_url: Optional[str] = None
    proxy: Optional[str] = None
    cookies: Optional[str] = None
    force_refresh: Optional[bool] = False


def generate_channel_branding_assets(
    avatar_url: str,
    channel_name: str,
    uploads_dir: Path,
    force_refresh: bool = False,
) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    """
    Downloads channel avatar and generates:
    1. Circular avatar transparent PNG
    2. Stylized rounded pill badge (circular avatar + channel name)
    Returns (avatar_name, avatar_file_path, badge_name, badge_file_path).
    """
    uploads_dir.mkdir(parents=True, exist_ok=True)
    clean_name = re.sub(r'[^a-zA-Z0-9_-]', '_', channel_name or "").strip('_').lower()[:32] or "channel"
    avatar_filename = f"wm_avatar_ch_{clean_name}.png"
    avatar_path = uploads_dir / avatar_filename
    badge_filename = f"wm_badge_ch_{clean_name}.png"
    badge_path = uploads_dir / badge_filename

    # Cache hit: reuse existing channel assets without redownloading unless force_refresh is requested
    if (
        not force_refresh
        and avatar_path.exists()
        and avatar_path.stat().st_size > 500
        and badge_path.exists()
        and badge_path.stat().st_size > 500
    ):
        try:
            os.utime(avatar_path, None)
            os.utime(badge_path, None)
        except Exception:
            pass
        logger.info(f"Reusing cached branding assets for channel '{channel_name}': {avatar_filename}, {badge_filename}")
        return avatar_filename, str(avatar_path), badge_filename, str(badge_path)

    raw_img = None
    if avatar_url and avatar_url.startswith('http'):
        try:
            req = requests.get(
                avatar_url,
                timeout=8,
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/120.0.0.0 Safari/537.36'}
            )
            if req.status_code == 200:
                raw_img = req.content
        except Exception as e:
            logger.warning(f"Failed to download channel avatar from {avatar_url}: {e}")

    if not raw_img:
        return None, None, None, None

    try:
        avatar = Image.open(io.BytesIO(raw_img)).convert("RGBA")
    except Exception as e:
        logger.warning(f"Failed to open avatar image: {e}")
        return None, None, None, None

    # 1. Circular avatar (256x256)
    size = (256, 256)
    avatar_resized = avatar.resize(size, Image.Resampling.LANCZOS)
    mask = Image.new('L', size, 0)
    draw_mask = ImageDraw.Draw(mask)
    draw_mask.ellipse((0, 0, size[0], size[1]), fill=255)

    circular_avatar = Image.new('RGBA', size, (0, 0, 0, 0))
    circular_avatar.paste(avatar_resized, (0, 0), mask=mask)

    # Subtle anti-aliased white ring
    draw_ring = ImageDraw.Draw(circular_avatar)
    draw_ring.ellipse((2, 2, size[0] - 3, size[1] - 3), outline=(255, 255, 255, 220), width=6)

    circular_avatar.save(str(avatar_path), "PNG")

    # 2. Pill Badge (Circular Avatar + Channel Name Text)
    badge_avatar_size = (112, 112)
    badge_avatar = circular_avatar.resize(badge_avatar_size, Image.Resampling.LANCZOS)

    # Resolve font for text
    font = None
    for fn in ["arial.ttf", "segoeui.ttf", "calibri.ttf", "DejaVuSans-Bold.ttf", "Montserrat-Bold.ttf"]:
        try:
            p = FONTS_DIR / fn
            if p.exists():
                font = ImageFont.truetype(str(p), 46)
                break
            font = ImageFont.truetype(fn, 46)
            break
        except Exception:
            continue
    if font is None:
        try:
            font = ImageFont.load_default()
        except Exception:
            font = None

    temp_img = Image.new('RGBA', (1, 1))
    temp_draw = ImageDraw.Draw(temp_img)
    display_name = channel_name.strip() or "Channel"
    bbox = temp_draw.textbbox((0, 0), display_name, font=font) if font else (0, 0, len(display_name) * 20, 46)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]

    padding_x = 20
    padding_y = 14
    spacing = 16
    badge_h = badge_avatar_size[1] + (padding_y * 2)
    badge_w = padding_x + badge_avatar_size[0] + spacing + text_w + padding_x + 12

    badge = Image.new('RGBA', (badge_w, badge_h), (0, 0, 0, 0))
    draw_badge = ImageDraw.Draw(badge)

    # Draw rounded dark glass pill background
    r = badge_h // 2
    draw_badge.rounded_rectangle(
        [(0, 0), (badge_w, badge_h)],
        radius=r,
        fill=(12, 12, 18, 220),
        outline=(255, 255, 255, 75),
        width=3
    )

    # Paste avatar
    badge.paste(badge_avatar, (padding_x, padding_y), mask=badge_avatar)

    # Draw text
    text_x = padding_x + badge_avatar_size[0] + spacing
    text_y = (badge_h - text_h) // 2 - 3
    # Subtle drop shadow
    draw_badge.text((text_x + 2, text_y + 2), display_name, font=font, fill=(0, 0, 0, 180))
    # Main crisp white text
    draw_badge.text((text_x, text_y), display_name, font=font, fill=(255, 255, 255, 255))

    badge.save(str(badge_path), "PNG")

    return avatar_filename, str(avatar_path), badge_filename, str(badge_path)


@router.post("/api/fetch-channel-branding")
async def fetch_channel_branding(payload: FetchChannelBrandingRequest):
    """
    Fetches channel avatar and name from a YouTube video URL or channel URL,
    downloads the avatar, and creates circular avatar PNG and pill badge PNG
    available for instant use as a video watermark.
    """
    url = (payload.url or "").strip()
    force_refresh = bool(payload.force_refresh)

    # Discard placeholder names ("Creator", etc.) and poisoned thumbnail URLs (i.ytimg.com, wm_*_ch_creator)
    raw_channel_hint = _clean_channel_name(payload.channel_name)
    raw_avatar_hint = (payload.avatar_url or "").strip()
    if not _is_valid_channel_avatar_url(raw_avatar_hint):
        raw_avatar_hint = ""

    # On explicit Refresh Channel with a source URL, bypass cached hints so YouTube metadata is re-fetched fresh
    channel_name = "" if (force_refresh and url) else raw_channel_hint
    avatar_url = "" if (force_refresh and url) else raw_avatar_hint
    channel_url = ""

    if url and (not avatar_url or not channel_name):
        try:
            metadata = await asyncio.to_thread(fetch_video_metadata, url, payload.proxy, payload.cookies)
            if not channel_name:
                channel_name = _clean_channel_name(metadata.get("channel"))
            if not avatar_url:
                cand_av = (metadata.get("channel_avatar_url") or "").strip()
                if _is_valid_channel_avatar_url(cand_av):
                    avatar_url = cand_av
            channel_url = (metadata.get("channel_url") or "").strip()
        except Exception as e:
            logger.warning(f"fetch_video_metadata error in fetch-channel-branding: {e}")

    is_yt_url = url.startswith("http") and ("youtube.com" in url or "youtu.be" in url)
    if is_yt_url and (not channel_name or not channel_url):
        try:
            oembed = await asyncio.to_thread(get_youtube_oembed_info, url, payload.proxy)
            if not channel_name:
                channel_name = _clean_channel_name(oembed.get("channel"))
            if not channel_url:
                channel_url = (oembed.get("channel_url") or "").strip()
        except Exception as e:
            logger.warning(f"oEmbed fallback error in fetch-channel-branding: {e}")

    if not avatar_url and channel_url:
        try:
            cand_av = await asyncio.to_thread(fetch_youtube_channel_avatar, channel_url, payload.proxy, payload.cookies) or ""
            if _is_valid_channel_avatar_url(cand_av):
                avatar_url = cand_av
        except Exception:
            pass

    if not avatar_url and is_yt_url:
        try:
            cand_av = await asyncio.to_thread(fetch_youtube_channel_avatar, url, payload.proxy, payload.cookies) or ""
            if _is_valid_channel_avatar_url(cand_av):
                avatar_url = cand_av
        except Exception:
            pass

    # Fallback only to validated non-placeholder hints if live fetch yielded nothing
    if not channel_name:
        channel_name = raw_channel_hint
    if not avatar_url:
        avatar_url = raw_avatar_hint

    # Clean up legacy poisoned creator placeholder files if present when refreshing or resolving branding
    if force_refresh or (channel_name and avatar_url):
        for stale_name in ("wm_avatar_ch_creator.png", "wm_badge_ch_creator.png"):
            stale_path = CHANNEL_WATERMARKS_DIR / stale_name
            if stale_path.exists():
                try:
                    stale_path.unlink()
                except Exception:
                    pass

    avatar_filename, avatar_file_path, badge_filename, badge_file_path = None, None, None, None
    if avatar_url and channel_name:
        avatar_filename, avatar_file_path, badge_filename, badge_file_path = await asyncio.to_thread(
            generate_channel_branding_assets,
            avatar_url,
            channel_name,
            CHANNEL_WATERMARKS_DIR,
            force_refresh,
        )

    avatar_ver = f"?v={int(os.path.getmtime(avatar_file_path))}" if avatar_file_path and os.path.exists(avatar_file_path) else ""
    badge_ver = f"?v={int(os.path.getmtime(badge_file_path))}" if badge_file_path and os.path.exists(badge_file_path) else ""

    return {
        "success": True,
        "channel": channel_name or "Creator",
        "avatar_url": avatar_url or "",
        "channel_url": channel_url,
        "avatar": {
            "filename": avatar_filename or "",
            "file_path": avatar_file_path or "",
            "url": f"/api/watermark/{avatar_filename}{avatar_ver}" if avatar_filename else "",
        } if avatar_filename else None,
        "badge": {
            "filename": badge_filename or "",
            "file_path": badge_file_path or "",
            "url": f"/api/watermark/{badge_filename}{badge_ver}" if badge_filename else "",
        } if badge_filename else None,
    }


@router.get("/api/clip-frame")
async def get_clip_frame(
    video_id: str,
    timestamp: float = 0.0,
    video_url: Optional[str] = None,
    cookies: Optional[str] = None
):
    """
    Returns an extracted real video frame at timestamp for the real video preview.
    Guarantees returning a real video frame, never a promotional thumbnail.
    """
    try:
        effective_vurl = video_url or canonical_video_url(video_id)
        frame_path = await asyncio.to_thread(extract_clip_frame, effective_vurl, video_id, timestamp, cookies)
        if frame_path and os.path.exists(frame_path):
            return FileResponse(frame_path, media_type="image/jpeg", headers={"Cache-Control": "public, max-age=3600"})
    except Exception as e:
        logger.warning(f"Failed to serve extracted frame for {video_id}: {e}")

    raise HTTPException(status_code=404, detail="Real video frame could not be extracted yet")


@router.post("/api/clip-frames/prewarm")
async def prewarm_clip_frames(req: ClipFramesPrewarmRequest):
    """
    Pre-warms JPEG preview frames for multiple clip timestamps in one batch.
    Shared by both Reel Timeline thumbnails and Hook Teaser previews.
    """
    if not req.video_id or not req.timestamps:
        return {"status": "ok", "video_id": req.video_id, "ready_timestamps": []}

    effective_vurl = req.video_url or canonical_video_url(req.video_id)
    async with _get_video_lock(_PREWARM_FRAME_LOCKS, req.video_id):
        ready_secs = await asyncio.to_thread(
            extract_clip_frames_batch,
            effective_vurl,
            req.video_id,
            req.timestamps,
            req.cookies,
        )
    if req.timestamps and not ready_secs:
        logger.warning(f"Frame prewarm returned 0/{len(req.timestamps)} frames for {req.video_id}")
    return {"status": "ok", "video_id": req.video_id, "ready_timestamps": ready_secs}


@router.get("/api/detect-face")
async def detect_face(
    video_id: str,
    timestamp: float = 0.0,
    video_url: Optional[str] = None,
    facecam_position: Optional[str] = "auto",
    streamer_preset: Optional[str] = "none",
    cookies: Optional[str] = None
):
    """
    Detects speaker face coordinates (cx, cy, w, h) on the video at timestamp.
    Returns normalized coordinates and the frame URL.
    """
    is_streamer = (streamer_preset or "none") in ["split_top_cam", "pip_corner"]
    default_cx = 0.85 if is_streamer else 0.5
    default_cy = 0.78 if is_streamer else 0.35
    default_res = {
        "found": False,
        "cx": default_cx,
        "cy": default_cy,
        "w": 0.22,
        "h": 0.25,
        "frame_url": f"/api/clip-frame?video_id={video_id}&timestamp={timestamp}"
    }
    try:
        # First try to extract or get the cached frame
        effective_vurl = video_url or canonical_video_url(video_id)
        frame_path = await asyncio.to_thread(extract_clip_frame, effective_vurl, video_id, timestamp, cookies)
        if frame_path and os.path.exists(frame_path):
            box = await asyncio.to_thread(
                detect_speaker_face_box,
                frame_path,
                facecam_position or "auto",
                streamer_preset or "none"
            )
            box["frame_url"] = f"/api/clip-frame?video_id={video_id}&timestamp={timestamp}"
            return box

        # If frame extract didn't complete, check local candidates
        safe_id = re.sub(r'[^a-zA-Z0-9_-]', '_', video_id)
        local_candidates = list(TEMP_DIR.glob(f"*{safe_id}*.mp4")) + list(EXPORTS_DIR.glob(f"*{safe_id}*.mp4"))
        for candidate in local_candidates:
            if candidate.exists() and candidate.stat().st_size > 10000 and "slice_" not in candidate.name and is_valid_mp4(candidate):
                box = await asyncio.to_thread(
                    detect_speaker_face_box,
                    str(candidate),
                    facecam_position or "auto",
                    streamer_preset or "none"
                )
                box["frame_url"] = f"/api/clip-frame?video_id={video_id}&timestamp={timestamp}"
                return box
    except Exception as e:
        logger.warning(f"Face detection API error: {e}")

    return default_res


@router.get("/api/detect-face-timeline")
async def detect_face_timeline(
    video_id: str,
    clip_start: float = 0.0,
    clip_end: float = 30.0,
    aspect_ratio: str = "9:16",
    camera_zoom: float = 1.0,
    video_url: Optional[str] = None,
    facecam_position: Optional[str] = "auto",
    streamer_preset: Optional[str] = "none",
    cookies: Optional[str] = None,
    force_retrack: bool = False,
    cache_only: bool = False,
):
    """
    Analyzes frames across `[clip_start, clip_end]` using local classical CV + active-speaker
    motion tracking and returns stabilized dynamic `keyframes` and `primary_box`.
    """
    dur = max(1.0, float(clip_end) - float(clip_start)) if float(clip_end) > float(clip_start) else 30.0
    pos = (facecam_position or "auto").lower().strip()
    preset = (streamer_preset or "none").lower().strip()

    if pos != "auto" or preset != "none":
        return await asyncio.to_thread(
            analyze_clip_framing_timeline,
            "",
            clip_duration=dur,
            aspect_ratio=aspect_ratio,
            camera_zoom=camera_zoom,
            facecam_position=pos,
            streamer_preset=preset,
        )

    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "_", video_id or "clip")
    zoom_f = float(camera_zoom or 1.0)
    effective_vurl = video_url or canonical_video_url(video_id)
    local_source = _resolve_local_frame_source(effective_vurl, video_id, safe_id)
    shared_raw_probe = get_shared_raw_clip_path(TEMP_DIR, video_id, float(clip_start), float(clip_end))
    raw_src_path = local_source if (local_source and local_source.exists()) else (shared_raw_probe if (shared_raw_probe and shared_raw_probe.exists()) else None)
    raw_src_offset = float(clip_start) if (local_source and local_source.exists()) else 0.0
    expected_raw_ts = get_raw_obs_scan_ts(TEMP_DIR, str(raw_src_path), raw_src_offset, dur) if raw_src_path else None

    raw_preview_url: Optional[str] = None
    if (
        shared_raw_probe is not None
        and shared_raw_probe.exists()
        and is_valid_mp4(shared_raw_probe)
    ):
        raw_preview_url = (
            f"/api/clip-raw?video_id={urllib.parse.quote(video_id)}"
            f"&clip_start={float(clip_start)}&clip_end={float(clip_end)}"
        )

    shared_mp4_cache = get_shared_mp4_timeline_cache_path(
        TEMP_DIR,
        video_id,
        float(clip_start),
        float(clip_end),
        aspect_ratio=aspect_ratio,
        camera_zoom=zoom_f,
    )
    if not force_retrack and shared_mp4_cache is not None and shared_mp4_cache.exists():
        try:
            with open(shared_mp4_cache, "r", encoding="utf-8") as sf:
                cached_mp4 = json.load(sf)
            cache_matches_scan = expected_raw_ts is None or cached_mp4.get("raw_scan_ts") == expected_raw_ts
            if isinstance(cached_mp4, dict) and cached_mp4.get("keyframes") and cache_matches_scan:
                cached_mp4.setdefault("source", "mp4_precision")
                cached_mp4["cached"] = True
                if raw_preview_url:
                    cached_mp4["raw_preview_url"] = raw_preview_url
                return cached_mp4
        except Exception:
            pass

    if cache_only and not force_retrack:
        stream_cache_id_probe = f"{safe_id}_{round(float(clip_start), 1)}_{round(float(clip_end), 1)}"
        derived_probe = await asyncio.to_thread(
            derive_timeline_from_stream_raw_obs,
            TEMP_DIR,
            stream_cache_id_probe,
            dur=dur,
            aspect_ratio=aspect_ratio,
            camera_zoom=zoom_f,
        )
        if derived_probe is not None and derived_probe.get("keyframes"):
            derived_probe["cached"] = True
            return derived_probe
        cache_key_probe = f"tl_v10_{safe_id}_{round(float(clip_start), 1)}_{round(float(clip_end), 1)}_{aspect_ratio}_{round(zoom_f, 2)}"
        cache_hash_probe = hashlib.md5(cache_key_probe.encode("utf-8")).hexdigest()[:12]
        cache_file_probe = TEMP_DIR / f"api_face_tl_v10_{cache_hash_probe}.json"
        if cache_file_probe.exists():
            try:
                with open(cache_file_probe, "r", encoding="utf-8") as cf:
                    cached_probe = json.load(cf)
                if isinstance(cached_probe, dict) and cached_probe.get("keyframes"):
                    cached_probe.setdefault("source", "stream_preview")
                    cached_probe["cached"] = True
                    return cached_probe
            except Exception:
                pass
        return {"cached": False, "keyframes": [], "sampled_frames": 0}

    if local_source and local_source.exists() and is_valid_mp4(local_source):
        try:
            def _run_local_timeline():
                with heavy_cpu_guard():
                    return analyze_clip_framing_timeline(
                        str(local_source),
                        clip_duration=dur,
                        aspect_ratio=aspect_ratio,
                        camera_zoom=zoom_f,
                        facecam_position=pos,
                        streamer_preset=preset,
                        clip_start_offset=float(clip_start),
                        force_retrack=force_retrack,
                    )

            local_res = await asyncio.to_thread(_run_local_timeline)
            if isinstance(local_res, dict) and local_res.get("keyframes"):
                local_res["source"] = "local_mp4"
                if shared_mp4_cache is not None:
                    try:
                        with open(shared_mp4_cache, "w", encoding="utf-8") as sf:
                            json.dump(local_res, sf)
                    except Exception:
                        pass
                return local_res
        except Exception as local_err:
            logger.debug(f"Local MP4 timeline analysis skipped cleanly: {local_err}")

    # Step 3: WYSIWYG pre-cache raw MP4 slice on Studio open so Live Preview matches Export BEFORE rendering
    is_remote_video = bool(
        video_id
        and not video_id.startswith(("upload_", "gdrive_", "test", "unittest"))
        and not effective_vurl.startswith(("/api/video/", "blob:"))
    )
    precache_error_msg: Optional[str] = None
    if is_remote_video:
        shared_raw = get_shared_raw_clip_path(TEMP_DIR, video_id, float(clip_start), float(clip_end))
        if shared_raw is not None:
            lock_key = f"mp4_{safe_id}_{round(float(clip_start), 1)}_{round(float(clip_end), 1)}"
            async with _get_video_lock(_PREWARM_FRAME_LOCKS, lock_key):
                if not force_retrack and shared_mp4_cache is not None and shared_mp4_cache.exists():
                    try:
                        with open(shared_mp4_cache, "r", encoding="utf-8") as sf:
                            cached_mp4 = json.load(sf)
                        if isinstance(cached_mp4, dict) and cached_mp4.get("keyframes"):
                            cached_mp4.setdefault("source", "mp4_precision")
                            if shared_raw.exists() and is_valid_mp4(shared_raw):
                                cached_mp4["raw_preview_url"] = (
                                    f"/api/clip-raw?video_id={urllib.parse.quote(video_id)}"
                                    f"&clip_start={float(clip_start)}&clip_end={float(clip_end)}"
                                )
                            return cached_mp4
                    except Exception:
                        pass

                try:
                    if not (shared_raw.exists() and is_valid_mp4(shared_raw)):
                        tmp_dl = await asyncio.to_thread(
                            download_clip_segment,
                            effective_vurl,
                            float(clip_start),
                            float(clip_end),
                            f"pre_{shared_raw.name}",
                            cookies,
                        )
                        if tmp_dl and os.path.exists(tmp_dl) and is_valid_mp4(tmp_dl):
                            os.replace(tmp_dl, shared_raw)

                    if shared_raw.exists() and is_valid_mp4(shared_raw):
                        def _run_mp4_timeline():
                            with heavy_cpu_guard():
                                return analyze_clip_framing_timeline(
                                    str(shared_raw),
                                    clip_duration=dur,
                                    aspect_ratio=aspect_ratio,
                                    camera_zoom=zoom_f,
                                    facecam_position=pos,
                                    streamer_preset=preset,
                                    force_retrack=force_retrack,
                                )

                        mp4_res = await asyncio.to_thread(_run_mp4_timeline)
                        if isinstance(mp4_res, dict) and mp4_res.get("keyframes"):
                            mp4_res["source"] = "mp4_precision"
                            mp4_res["raw_preview_url"] = (
                                f"/api/clip-raw?video_id={urllib.parse.quote(video_id)}"
                                f"&clip_start={float(clip_start)}&clip_end={float(clip_end)}"
                            )
                            if shared_mp4_cache is not None:
                                try:
                                    with open(shared_mp4_cache, "w", encoding="utf-8") as sf:
                                        json.dump(mp4_res, sf)
                                except Exception:
                                    pass
                            return mp4_res
                except Exception as precache_err:
                    precache_error_msg = str(precache_err)
                    logger.warning(f"WYSIWYG preview MP4 pre-cache fell back to stream frames: {precache_err}")

    stream_cache_id = f"{safe_id}_{round(float(clip_start), 1)}_{round(float(clip_end), 1)}"
    cache_key = f"tl_v10_{safe_id}_{round(float(clip_start), 1)}_{round(float(clip_end), 1)}_{aspect_ratio}_{round(zoom_f, 2)}"
    cache_hash = hashlib.md5(cache_key.encode("utf-8")).hexdigest()[:12]
    cache_file = TEMP_DIR / f"api_face_tl_v10_{cache_hash}.json"
    if not force_retrack:
        derived_stream = await asyncio.to_thread(
            derive_timeline_from_stream_raw_obs,
            TEMP_DIR,
            stream_cache_id,
            dur=dur,
            aspect_ratio=aspect_ratio,
            camera_zoom=zoom_f,
        )
        if derived_stream is not None and derived_stream.get("keyframes"):
            return derived_stream
        if cache_file.exists():
            try:
                with open(cache_file, "r", encoding="utf-8") as cf:
                    cached = json.load(cf)
                if isinstance(cached, dict) and cached.get("keyframes"):
                    cached.setdefault("source", "stream_preview")
                    return cached
            except Exception:
                pass

    try:
        max_sec = max(0, int(round(float(clip_end) if float(clip_end) > float(clip_start) else float(clip_start) + dur)))
        # Extract paired bursts [t, t+1s] across duration-adaptive anchors (up to 24 anchors / 48 frames for 3m clips)
        n_anchors = max(6, min(24, int(round(dur / 5.5)) + 3))
        span = max(0.5, dur - 1.4)
        paired_secs = set()
        for i in range(n_anchors):
            anchor = int(round(float(clip_start) + 0.3 + i * span / max(1, n_anchors - 1)))
            paired_secs.add(max(0, anchor))
            if anchor + 1 <= max_sec:
                paired_secs.add(anchor + 1)
        sec_list = sorted(paired_secs)[:48]

        async with _get_video_lock(_PREWARM_FRAME_LOCKS, video_id):
            ready_secs = await asyncio.to_thread(
                extract_clip_frames_batch,
                effective_vurl,
                video_id,
                sec_list,
                cookies,
            )

        frames_dir = TEMP_DIR / "frames"
        frames_with_ts = [
            (float(s), str(frames_dir / f"{safe_id}_{s}.jpg"))
            for s in ready_secs
            if (frames_dir / f"{safe_id}_{s}.jpg").exists()
        ]

        def _run_seq_timeline():
            with heavy_cpu_guard():
                return analyze_frame_sequence_framing_timeline(
                    frames_with_ts,
                    clip_start=float(clip_start),
                    clip_duration=dur,
                    aspect_ratio=aspect_ratio,
                    camera_zoom=zoom_f,
                    cache_key_id=stream_cache_id,
                    force_retrack=force_retrack,
                )

        res = await asyncio.to_thread(_run_seq_timeline)
        res["sampled_frames"] = len(frames_with_ts)
        if len(frames_with_ts) == 0:
            res["source"] = "fallback_center"
            res["tracking_failed"] = True
            if precache_error_msg:
                res["fallback_reason"] = precache_error_msg[:220]
        else:
            res["source"] = "stream_preview"
            res["tracking_failed"] = False
        if len(frames_with_ts) >= 2:
            try:
                with open(cache_file, "w", encoding="utf-8") as cf:
                    json.dump(res, cf)
            except Exception:
                pass
        return res
    except Exception as e:
        logger.warning(f"Face timeline detection API error: {e}")

    return {
        "primary_box": {"found": False, "type": "face", "cx": 0.5, "cy": 0.35, "w": 0.22, "h": 0.25},
        "keyframes": [
            {
                "id": "kf_auto_0",
                "startTime": 0.0,
                "endTime": round(dur, 1),
                "cropX": 50,
                "label": "Tengah (50%)",
            }
        ],
        "sampled_frames": 0,
        "source": "fallback_center",
        "tracking_failed": True,
        "fallback_reason": (precache_error_msg or "stream_frames_unavailable")[:220],
    }


@router.post("/api/upload-font")
async def upload_font(file: UploadFile = File(...)):
    """
    Handles custom font file uploads (.ttf, .otf, .woff, .woff2).
    Saves to fonts directory so preview and libass / ffmpeg can immediately render with it.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    
    ext = os.path.splitext(file.filename)[1].lower()
    allowed = [".ttf", ".otf", ".woff", ".woff2"]
    if ext not in allowed:
        raise HTTPException(status_code=400, detail=f"Unsupported font format. Allowed: {', '.join(allowed)}")

    clean_stem = re.sub(r'[^a-zA-Z0-9_\-\s]', '_', os.path.splitext(file.filename)[0]).strip()
    if not clean_stem:
        clean_stem = f"CustomFont_{uuid.uuid4().hex[:6]}"
    
    saved_filename = f"{clean_stem}{ext}"
    save_path = FONTS_DIR / saved_filename

    try:
        bytes_written = await _save_uploaded_file_chunked(file, save_path, MAX_FONT_UPLOAD_BYTES)
        
        # Extract font family name using PIL ImageFont
        font_family = clean_stem
        try:
            from PIL import ImageFont
            loaded_f = ImageFont.truetype(str(save_path), 24)
            names = loaded_f.getname()
            if names and names[0]:
                font_family = str(names[0]).strip()
        except Exception as font_err:
            logger.info(f"Could not read font table name ({font_err}); using stem '{clean_stem}'")

        logger.info(f"Uploaded custom font: '{file.filename}' -> saved as '{saved_filename}' (Family: '{font_family}', {bytes_written} bytes)")

        return {
            "success": True,
            "font_name": font_family,
            "filename": saved_filename,
            "url": f"/api/font-file/{saved_filename}",
            "size_bytes": bytes_written
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to upload font: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to save custom font: {str(e)}")


@router.get("/api/fonts")
def list_available_fonts():
    """
    Returns the complete list of built-in and uploaded custom fonts.
    """
    default_builtin = [
        "Outfit",
        "Montserrat",
        "Inter",
        "Impact",
        "Bebas Neue",
        "Anton",
        "Poppins",
        "Arial Black",
    ]
    fonts_map = {}
    for name in default_builtin:
        fonts_map[name.lower()] = {
            "name": name,
            "is_custom": False,
            "filename": None,
            "url": None
        }

    # Discover fonts on disk
    if FONTS_DIR.exists():
        for f in FONTS_DIR.iterdir():
            if not f.is_file():
                continue
            ext = f.suffix.lower()
            if ext not in [".ttf", ".otf", ".woff", ".woff2"]:
                continue
            # Skip emoji helper fonts
            if f.name.lower() in ["seguiemj.ttf", "notocoloremoji.ttf"]:
                continue

            font_family = f.stem
            try:
                from PIL import ImageFont
                loaded = ImageFont.truetype(str(f), 24)
                names = loaded.getname()
                if names and names[0]:
                    font_family = str(names[0]).strip()
            except Exception:
                pass

            key = font_family.lower()
            is_builtin = key in fonts_map and not fonts_map[key]["is_custom"]
            if is_builtin:
                # Keep builtin fonts using Google Fonts / system fonts in frontend
                fonts_map[key]["filename"] = f.name
                fonts_map[key]["url"] = None
            else:
                fonts_map[key] = {
                    "name": font_family,
                    "is_custom": True,
                    "filename": f.name,
                    "url": f"/api/font-file/{f.name}"
                }

    return {"success": True, "fonts": list(fonts_map.values())}


@router.get("/api/font-file/{file_name}")
def get_font_file(file_name: str):
    """
    Serves font binary with correct MIME type for frontend FontFace and CSS loading.
    """
    clean_name = os.path.basename(file_name)
    file_path = FONTS_DIR / clean_name
    if not file_path.exists() or not _is_safe_path(file_path):
        raise HTTPException(status_code=404, detail="Font file not found")

    ext = os.path.splitext(clean_name)[1].lower()
    media_type = "font/woff2" if ext == ".woff2" else "font/woff" if ext == ".woff" else "font/otf" if ext == ".otf" else "font/ttf"
    return FileResponse(file_path, media_type=media_type, filename=clean_name)
