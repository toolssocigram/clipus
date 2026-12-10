import asyncio
import json
import logging
import os
import re
import subprocess
import zipfile
from typing import Any, Dict, List, Optional
from urllib.parse import quote

from backend.config import (
    EXPORTS_DIR,
    TEMP_DIR,
    download_clip_segment,
    generate_ass_file,
    has_emoji,
    is_valid_mp4,
    logger,
    render_clip_to_mp4,
    render_title_overlay_png,
    resolve_watermark_asset_path,
    transcribe_clip_words,
)
from backend.schemas.render import RenderBatchRequest, RenderSettingsModel
from backend.utils.text import is_twitch_url, extract_twitch_info, get_twitch_canonical_url, canonical_video_url, extract_video_id
from backend.video.face_tracker import (
    analyze_clip_framing_timeline,
    get_shared_mp4_timeline_cache_path,
    get_shared_raw_clip_path,
)

UPLOADS_DIR = TEMP_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def resolve_watermark_image_path(
    wm_type: Optional[str],
    file_path: Optional[str],
    url: Optional[str] = None,
    text: Optional[str] = None,
    allow_channel_fallback: bool = True,
) -> Optional[str]:
    return resolve_watermark_asset_path(
        wm_type=wm_type,
        file_path=file_path,
        url=url,
        text=text,
        allow_channel_fallback=allow_channel_fallback,
    )


def _extract_watermark_render_kwargs(settings: RenderSettingsModel) -> Dict[str, Any]:
    """Builds unified watermark kwargs shared by single-clip and merged compilation renders."""
    src_type = getattr(settings, "source_watermark_type", "image") or "image"
    creator_type = getattr(settings, "creator_watermark_type", "image") or "image"
    return {
        "watermark_enabled": bool(settings.watermark_enabled),
        "watermark_type": settings.watermark_type or "image",
        "watermark_image_path": resolve_watermark_image_path(
            settings.watermark_type or "image",
            settings.watermark_file_path,
            getattr(settings, "watermark_url", None),
            settings.watermark_text,
            allow_channel_fallback=False,
        ),
        "watermark_text": settings.watermark_text,
        "watermark_size": float(settings.watermark_size if settings.watermark_size is not None else 20.0),
        "watermark_opacity": float((settings.watermark_opacity if settings.watermark_opacity is not None else 80.0) / 100.0),
        "watermark_x_percent": float(settings.watermark_x if settings.watermark_x is not None else 90.0),
        "watermark_y_percent": float(settings.watermark_y if settings.watermark_y is not None else 8.0),
        "source_watermark_enabled": getattr(settings, "source_watermark_enabled", None),
        "source_watermark_type": src_type,
        "source_watermark_image_path": resolve_watermark_image_path(
            src_type,
            getattr(settings, "source_watermark_file_path", None),
            getattr(settings, "source_watermark_url", None),
            getattr(settings, "source_watermark_text", None),
            allow_channel_fallback=True,
        ),
        "source_watermark_text": getattr(settings, "source_watermark_text", None),
        "source_watermark_size": float(getattr(settings, "source_watermark_size", 20.0) if getattr(settings, "source_watermark_size", None) is not None else 20.0),
        "source_watermark_opacity": float((getattr(settings, "source_watermark_opacity", 100.0) if getattr(settings, "source_watermark_opacity", None) is not None else 100.0) / 100.0),
        "source_watermark_x_percent": float(getattr(settings, "source_watermark_x", 50.0) if getattr(settings, "source_watermark_x", None) is not None else 50.0),
        "source_watermark_y_percent": float(getattr(settings, "source_watermark_y", 8.0) if getattr(settings, "source_watermark_y", None) is not None else 8.0),
        "source_watermark_label_enabled": bool(getattr(settings, "source_watermark_label_enabled", False)),
        "source_watermark_label_text": getattr(settings, "source_watermark_label_text", None),
        "source_watermark_label_position": getattr(settings, "source_watermark_label_position", "top") or "top",
        "source_watermark_label_color": getattr(settings, "source_watermark_label_color", "#f8fafc") or "#f8fafc",
        "source_watermark_label_outline_width": float(
            getattr(settings, "source_watermark_label_outline_width", 2.0)
            if getattr(settings, "source_watermark_label_outline_width", None) is not None
            else 2.0
        ),
        "source_watermark_label_outline_color": getattr(settings, "source_watermark_label_outline_color", "#0f172a") or "#0f172a",
        "creator_watermark_enabled": getattr(settings, "creator_watermark_enabled", None),
        "creator_watermark_type": creator_type,
        "creator_watermark_image_path": resolve_watermark_image_path(
            creator_type,
            getattr(settings, "creator_watermark_file_path", None),
            getattr(settings, "creator_watermark_url", None),
            getattr(settings, "creator_watermark_text", None),
            allow_channel_fallback=False,
        ),
        "creator_watermark_text": getattr(settings, "creator_watermark_text", None),
        "creator_watermark_size": float(getattr(settings, "creator_watermark_size", 20.0) if getattr(settings, "creator_watermark_size", None) is not None else 20.0),
        "creator_watermark_opacity": float((getattr(settings, "creator_watermark_opacity", 100.0) if getattr(settings, "creator_watermark_opacity", None) is not None else 100.0) / 100.0),
        "creator_watermark_x_percent": float(getattr(settings, "creator_watermark_x", 50.0) if getattr(settings, "creator_watermark_x", None) is not None else 50.0),
        "creator_watermark_y_percent": float(getattr(settings, "creator_watermark_y", 92.0) if getattr(settings, "creator_watermark_y", None) is not None else 92.0),
    }


RENDER_BATCHES: Dict[str, Dict[str, Any]] = {}
BATCH_REQUESTS: Dict[str, RenderBatchRequest] = {}
# Concurrency gate: serialize video rendering (1 active render job at a time) to prevent CPU starvation on low-spec servers
_RENDER_SEMAPHORE = asyncio.Semaphore(1)

ACTIVE_BATCH_PROCESSES: Dict[str, subprocess.Popen] = {}
ACTIVE_BATCH_TASKS: Dict[str, asyncio.Task] = {}
CANCELLED_BATCH_IDS: set = set()


def kill_process_tree(pid: int):
    """Cleanly terminates a process and all its child subprocesses (FFmpeg, yt-dlp)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        else:
            try:
                import signal
                os.kill(pid, signal.SIGKILL)
            except Exception:
                pass
    except Exception as e:
        logger.warning(f"Error terminating process {pid}: {e}")


def register_batch_process(batch_id: str, proc: subprocess.Popen):
    ACTIVE_BATCH_PROCESSES[batch_id] = proc


def unregister_batch_process(batch_id: str, proc: Optional[subprocess.Popen] = None):
    if batch_id in ACTIVE_BATCH_PROCESSES:
        if proc is None or ACTIVE_BATCH_PROCESSES[batch_id] == proc:
            ACTIVE_BATCH_PROCESSES.pop(batch_id, None)


def is_batch_cancelled(batch_id: str) -> bool:
    return batch_id in CANCELLED_BATCH_IDS


def cancel_batch_rendering(batch_id: str) -> bool:
    """Terminates active render subprocesses and flags the batch as cancelled."""
    CANCELLED_BATCH_IDS.add(batch_id)
    logger.info(f"Cancellation initiated for batch {batch_id}")

    # 1. Kill active subprocess if any
    proc = ACTIVE_BATCH_PROCESSES.get(batch_id)
    if proc:
        logger.info(f"Terminating active render process {proc.pid} for batch {batch_id}")
        kill_process_tree(proc.pid)
        ACTIVE_BATCH_PROCESSES.pop(batch_id, None)

    # 2. Cancel asyncio task if running
    task = ACTIVE_BATCH_TASKS.get(batch_id)
    if task and not task.done():
        logger.info(f"Cancelling active asyncio task for batch {batch_id}")
        task.cancel()

    # 3. Update in-memory batch state immediately so UI updates right away
    batch = RENDER_BATCHES.get(batch_id)
    if batch:
        batch["overall_status"] = "cancelled"
        batch["error_message"] = "Render process was cancelled by the user."
        for clip in batch.get("clips", []):
            if clip.get("status") in ["pending", "downloading", "transcribing", "rendering"]:
                clip["status"] = "cancelled"
                clip["error_message"] = "Cancelled by user"
        save_render_batches()

    return True

BATCH_STATE_FILE = TEMP_DIR / "render_batches_state.json"


def save_render_batches():
    """Safely saves active/completed batches to disk to survive server reloads."""
    try:
        data = {}
        for b_id, b_data in list(RENDER_BATCHES.items()):
            data[b_id] = {
                "batch_id": b_data.get("batch_id"),
                "total_clips": b_data.get("total_clips"),
                "current_clip_index": b_data.get("current_clip_index"),
                "overall_status": b_data.get("overall_status"),
                "clips": b_data.get("clips", []),
                "zip_url": b_data.get("zip_url"),
                "is_merged": b_data.get("is_merged", False),
                "merged_segments_count": b_data.get("merged_segments_count")
            }
        with open(BATCH_STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
    except Exception as e:
        logger.debug(f"Failed to persist batch states: {e}")


def load_render_batches():
    """Loads previously saved batches on server startup."""
    if not BATCH_STATE_FILE.exists():
        return
    try:
        if BATCH_STATE_FILE.stat().st_size == 0:
            return
        with open(BATCH_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict):
                for b_id, b_data in data.items():
                    if b_id not in RENDER_BATCHES:
                        if b_data.get("overall_status") == "running":
                            b_data["overall_status"] = "interrupted"
                        RENDER_BATCHES[b_id] = b_data
    except Exception as e:
        logger.debug(f"Failed to load batch states: {e}")


load_render_batches()


def _resolve_clip_video_id(batch_id: str, clip: Dict[str, Any], target_url: str) -> Optional[str]:
    req_obj = BATCH_REQUESTS.get(batch_id)
    vid = (req_obj.video_id if req_obj else None) or clip.get("video_id")
    if not vid and target_url:
        vid = extract_video_id(target_url)
        if not vid and "/api/video/" in target_url:
            vid = os.path.basename(target_url.split("?")[0]).rsplit(".", 1)[0]
    return vid


async def render_single_batch_clip(
    batch_id: str,
    idx: int,
    clip: Dict[str, Any],
    settings: RenderSettingsModel,
    target_url: str,
    transcript: Optional[List[Dict[str, Any]]] = None,
    total_clips: int = 1,
    cookies_content: Optional[str] = None
):
    batch = RENDER_BATCHES.get(batch_id)
    if not batch:
        return

    clip_status = batch["clips"][idx]
    if is_batch_cancelled(batch_id):
        clip_status["status"] = "cancelled"
        clip_status["error_message"] = "Cancelled by user"
        return

    clip_status["status"] = "downloading"
    clip_status["progress_percent"] = 15
    clip_status["error_message"] = None
    clip_status["error"] = None

    raw_path = None
    ass_path = None
    title_overlay_path = None
    out_path = None
    using_shared_raw = False
    shared_raw = None

    try:
        # 1. Reuse WYSIWYG preview raw cache if available, otherwise download once
        start_t = float(clip.get("start_time", 0.0))
        end_t = float(clip.get("end_time", start_t + 30.0))
        vid = _resolve_clip_video_id(batch_id, clip, target_url)
        shared_raw = get_shared_raw_clip_path(TEMP_DIR, vid, start_t, end_t) if vid else None

        if shared_raw is not None and shared_raw.exists() and is_valid_mp4(shared_raw):
            raw_path = str(shared_raw)
            using_shared_raw = True
            clip_status["progress_percent"] = 35
            logger.info(f"Reusing WYSIWYG cached raw clip for batch {batch_id} clip {idx}")
        else:
            seg_filename = f"{batch_id}_clip_{idx}_raw.mp4"
            raw_path = await asyncio.to_thread(
                download_clip_segment,
                target_url,
                start_t,
                end_t,
                seg_filename,
                cookies_content,
                lambda p: register_batch_process(batch_id, p)
            )
            unregister_batch_process(batch_id)

        if is_batch_cancelled(batch_id):
            clip_status["status"] = "cancelled"
            clip_status["error_message"] = "Cancelled by user"
            if raw_path and not using_shared_raw and os.path.exists(raw_path):
                try:
                    os.unlink(raw_path)
                except Exception:
                    pass
            return

        if not raw_path or not os.path.exists(raw_path) or not is_valid_mp4(raw_path):
            raise RuntimeError(
                "Source video segment is incomplete or corrupted ('moov atom not found'). "
                "Network lag interrupted the download. Please retry rendering this clip."
            )

        # 2. Transcribe & Generate Subtitles / Title (.ass)
        clip_status["status"] = "transcribing"
        clip_status["progress_percent"] = 40

        display_title = None
        base_title = (
            clip.get("custom_title")
            or clip.get("title_suggestion")
            or clip.get("title")
            or f"Clip {idx+1}"
        ).strip()

        if settings.title_position != "none":
            pfx = settings.title_prefix or ""
            sfx = settings.title_suffix or ""
            if pfx or sfx:
                display_title = f"{pfx}{base_title}{sfx}".strip()
            elif total_clips == 1 and settings.title_text and settings.title_text.strip() and not (clip.get("custom_title") or clip.get("title_suggestion")):
                display_title = settings.title_text.strip()
            else:
                display_title = base_title

        clip_status["title"] = display_title or base_title
        clip_status["base_title"] = base_title

        skip_ass_title = False
        duration_sec = max(1.0, end_t - start_t)

        # Render high-fidelity transparent title overlay PNG (supports rounded background box, crisp outline & color emojis)
        if display_title and settings.title_position != "none":
            title_png_filename = f"{batch_id}_clip_{idx}_title.png"
            title_png_path = str(TEMP_DIR / title_png_filename)
            try:
                canvas_w = 1920 if (settings.aspect_ratio == "16:9_landscape") else 1080
                canvas_h = 1080 if (settings.aspect_ratio == "16:9_landscape") else 1920
                rendered_overlay = await asyncio.to_thread(
                    render_title_overlay_png,
                    title_text=display_title,
                    output_png_path=title_png_path,
                    font_name=settings.title_font or settings.caption_font or "Outfit",
                    target_aspect_ratio=settings.aspect_ratio or "9:16",
                    font_size_preset=settings.title_font_size or settings.font_size or "medium",
                    text_case=settings.title_text_case or settings.text_case or "uppercase",
                    title_position=settings.title_position or "auto",
                    title_y_percent=settings.title_y_percent,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                    title_font_size_preset=settings.title_font_size or settings.font_size or "medium",
                    streamer_preset=settings.streamer_preset or "none",
                    title_font_name=settings.title_font or settings.caption_font or "Outfit",
                    title_font_size_px=settings.title_font_size_px,
                    title_text_case=settings.title_text_case or settings.text_case or "uppercase",
                    title_x_percent=getattr(settings, "title_x_percent", 50.0),
                    title_lines_mode=getattr(settings, "title_lines_mode", "auto") or "auto",
                    title_bg_enabled=bool(getattr(settings, "title_bg_enabled", False)),
                    title_bg_color=getattr(settings, "title_bg_color", "#000000") or "#000000",
                    title_bg_opacity=getattr(settings, "title_bg_opacity", 80.0),
                    title_outline_width=getattr(settings, "title_outline_width", 3.0),
                    title_outline_color=getattr(settings, "title_outline_color", "#000000")
                )
                if rendered_overlay and os.path.exists(rendered_overlay):
                    title_overlay_path = rendered_overlay
                    skip_ass_title = True
                    logger.info(f"Rendered high-fidelity title overlay: {title_overlay_path}")
            except Exception as ex:
                logger.warning(f"Could not render title overlay: {ex}")
                skip_ass_title = False

        # Detect language from transcript or video context
        target_lang = None
        if transcript:
            try:
                from backend.utils.text import detect_transcript_language
                detected = detect_transcript_language(transcript[:50], display_title or "")
                if detected and detected.get("code") in ("id", "en"):
                    target_lang = detected["code"]
            except Exception:
                pass

        if settings.caption_style != "none" or (display_title and settings.title_position != "none" and not skip_ass_title):
            words = []
            if settings.caption_style != "none":
                # Check for custom_caption_chunks or custom_words sent directly from frontend script editor / preview
                custom_chunks = clip.get("custom_caption_chunks") or clip.get("custom_words")
                shifted_custom_chunks = []
                if custom_chunks and isinstance(custom_chunks, list) and len(custom_chunks) > 0:
                    logger.info(f"Using {len(custom_chunks)} custom preview caption chunks for clip {idx} (skipping Whisper re-transcription)")
                    for c_item in custom_chunks:
                        if isinstance(c_item, dict):
                            raw_cs = float(c_item.get("start", 0.0))
                            raw_ce = float(c_item.get("end", raw_cs + 0.4))
                            c_start = max(0.0, raw_cs - start_t) if raw_cs >= start_t - 0.5 else max(0.0, raw_cs)
                            c_end = max(c_start + 0.05, raw_ce - start_t) if raw_cs >= start_t - 0.5 else max(c_start + 0.05, raw_ce)

                            c_words = c_item.get("words")
                            shifted_words = []
                            if c_words and isinstance(c_words, list):
                                for w in c_words:
                                    w_text = w.get("text") or w.get("word") or ""
                                    if w_text:
                                        raw_s = float(w.get("start", 0.0))
                                        raw_e = float(w.get("end", raw_s + 0.3))
                                        w_start = max(0.0, raw_s - start_t) if raw_s >= start_t - 0.5 else max(0.0, raw_s)
                                        w_end = max(w_start + 0.05, raw_e - start_t) if raw_s >= start_t - 0.5 else max(w_start + 0.05, raw_e)
                                        shifted_words.append({"text": w_text, "word": w_text, "start": w_start, "end": w_end})
                                        words.append({"word": w_text, "start": w_start, "end": w_end})
                            elif "text" in c_item:
                                c_text = str(c_item.get("text", "")).strip()
                                sub_tokens = c_text.split()
                                if sub_tokens:
                                    t_dur = max(0.1, c_end - c_start) / len(sub_tokens)
                                    for wi, tok in enumerate(sub_tokens):
                                        w_s = c_start + wi * t_dur
                                        w_e = c_start + (wi + 1) * t_dur
                                        shifted_words.append({"text": tok, "word": tok, "start": w_s, "end": w_e})
                                        words.append({"word": tok, "start": w_s, "end": w_e})

                            if shifted_words:
                                shifted_custom_chunks.append({
                                    "start": c_start,
                                    "end": c_end,
                                    "words": shifted_words,
                                    "text": c_item.get("text", "")
                                })
                if not words:
                    words = await asyncio.to_thread(
                        transcribe_clip_words,
                        raw_path,
                        transcript,
                        start_t,
                        end_t,
                        target_lang
                    )
            ass_filename = f"{batch_id}_clip_{idx}.ass"
            ass_path = str(TEMP_DIR / ass_filename)
            await asyncio.to_thread(
                generate_ass_file,
                words=words,
                custom_chunks=shifted_custom_chunks if (shifted_custom_chunks and len(shifted_custom_chunks) > 0) else None,
                style_preset=settings.caption_style,
                font_name=settings.caption_font or "Outfit",
                output_ass_path=ass_path,
                target_aspect_ratio=settings.aspect_ratio,
                font_size_preset=settings.font_size,
                text_case=settings.text_case,
                title_text=display_title if not skip_ass_title else None,
                title_position=settings.title_position,
                title_duration=settings.title_duration if settings.title_duration else "entire",
                duration_seconds=duration_sec,
                title_y_percent=settings.title_y_percent,
                subtitle_y_percent=settings.subtitle_y_percent,
                subtitle_position_mode=settings.subtitle_position_mode if settings.subtitle_position_mode else "bottom",
                subtitle_center_y_percent=settings.subtitle_center_y_percent if settings.subtitle_center_y_percent is not None else 50.0,
                skip_title=skip_ass_title,
                title_font_size_preset=settings.title_font_size or settings.font_size or "medium",
                streamer_preset=settings.streamer_preset or "none",
                title_font_name=settings.title_font or settings.caption_font or "Outfit",
                font_size_px=settings.font_size_px,
                title_font_size_px=settings.title_font_size_px,
                title_text_case=settings.title_text_case or settings.text_case or "uppercase",
                title_x_percent=getattr(settings, "title_x_percent", 50.0),
                subtitle_offset_seconds=getattr(settings, "subtitle_offset_seconds", 0.0),
                words_per_chunk=getattr(settings, "words_per_chunk", 0),
                subtitle_bg_enabled=bool(getattr(settings, "subtitle_bg_enabled", False)),
                subtitle_bg_color=getattr(settings, "subtitle_bg_color", "#000000") or "#000000",
                subtitle_bg_opacity=getattr(settings, "subtitle_bg_opacity", 80.0),
                subtitle_bg_mode=getattr(settings, "subtitle_bg_mode", "full") or "full",
                subtitle_word_animation=getattr(settings, "subtitle_word_animation", "stay") or "stay",
                subtitle_outline_width=getattr(settings, "subtitle_outline_width", 4.0),
                subtitle_outline_color=getattr(settings, "subtitle_outline_color", "#000000"),
                title_lines_mode=getattr(settings, "title_lines_mode", "auto") or "auto",
                title_bg_enabled=bool(getattr(settings, "title_bg_enabled", False)),
                title_bg_color=getattr(settings, "title_bg_color", "#000000") or "#000000",
                title_bg_opacity=getattr(settings, "title_bg_opacity", 80.0),
                title_outline_width=getattr(settings, "title_outline_width", 3.0),
                title_outline_color=getattr(settings, "title_outline_color", "#000000"),
                hook_mode=getattr(settings, "hook_mode", "normal") or "normal",
                hook_teaser_duration=float(getattr(settings, "hook_teaser_duration", 5.0) or 5.0),
                hook_teaser_transition=getattr(settings, "hook_teaser_transition", "split") or "split"
            )

        # 3. Render Final Vertical MP4
        if is_batch_cancelled(batch_id):
            clip_status["status"] = "cancelled"
            clip_status["error_message"] = "Cancelled by user"
            if raw_path and os.path.exists(raw_path):
                try:
                    os.unlink(raw_path)
                except Exception:
                    pass
            return

        clip_status["status"] = "rendering"
        clip_status["progress_percent"] = 50

        raw_clip_num = clip.get("clip_number")
        display_idx = int(raw_clip_num) if isinstance(raw_clip_num, (int, float)) and int(raw_clip_num) > 0 else (idx + 1)
        raw_clip_title = (display_title or clip.get("title_suggestion") or clip.get("title") or f"Clip {display_idx}").strip()
        clean_clip_title = re.sub(r'[\\/*?:"<>|]', "", raw_clip_title).strip()
        clean_clip_title = re.sub(r'\s+', " ", clean_clip_title) or f"Clip {display_idx}"
        prefix_str = f"{settings.file_name_prefix.strip()} " if getattr(settings, "file_name_prefix", None) and settings.file_name_prefix.strip() else ""
        suffix_str = f" {settings.file_name_suffix.strip()}" if getattr(settings, "file_name_suffix", None) and settings.file_name_suffix.strip() else ""
        out_filename = f"{prefix_str}{display_idx}. {clean_clip_title}{suffix_str}.mp4"
        out_filename = re.sub(r'[\\/*?:"<>|]', "", out_filename).strip()
        if not out_filename.lower().endswith(".mp4"):
            out_filename += ".mp4"
        out_path = str(EXPORTS_DIR / out_filename)
        base_name, ext = os.path.splitext(out_filename)
        counter = 1
        while os.path.exists(out_path):
            out_filename = f"{base_name} ({counter}){ext}"
            out_path = str(EXPORTS_DIR / out_filename)
            counter += 1

        # Reuse pre-warmed WYSIWYG framing timeline if already available, otherwise compute once before render
        pre_framing_keyframes = getattr(settings, "framing_keyframes", None)
        pre_crop_x_percent = getattr(settings, "crop_x_percent", None)
        is_auto_916 = (
            (settings.aspect_ratio or "9:16") in ("9:16", "9:16_adaptive", "1:1", "4:3")
            and bool(getattr(settings, "enable_face_tracking", True))
            and not pre_framing_keyframes
            and not getattr(settings, "podcast_keyframes", None)
            and pre_crop_x_percent is None
            and (getattr(settings, "streamer_preset", "none") or "none") == "none"
            and (getattr(settings, "facecam_position", "auto") or "auto").lower().strip() == "auto"
        )
        shared_tl_cache = (
            get_shared_mp4_timeline_cache_path(
                TEMP_DIR,
                vid,
                start_t,
                end_t,
                aspect_ratio=settings.aspect_ratio,
                camera_zoom=float(getattr(settings, "camera_zoom", 1.0) or 1.0),
            )
            if (is_auto_916 and vid)
            else None
        )
        if is_auto_916 and raw_path and os.path.exists(raw_path):
            tl_data = None
            if shared_tl_cache is not None and shared_tl_cache.exists():
                try:
                    with open(shared_tl_cache, "r", encoding="utf-8") as sf:
                        cached_tl = json.load(sf)
                    if isinstance(cached_tl, dict) and cached_tl.get("keyframes"):
                        tl_data = cached_tl
                except Exception:
                    tl_data = None
            if tl_data is None:
                try:
                    from backend.cpu_budget import heavy_cpu_guard
                    def _run_pre_tl():
                        with heavy_cpu_guard():
                            return analyze_clip_framing_timeline(
                                video_path=raw_path,
                                clip_duration=max(1.0, end_t - start_t),
                                aspect_ratio=settings.aspect_ratio,
                                camera_zoom=float(getattr(settings, "camera_zoom", 1.0) or 1.0),
                                temp_dir=TEMP_DIR,
                            )

                    tl_data = await asyncio.to_thread(_run_pre_tl)
                    if shared_tl_cache is not None and isinstance(tl_data, dict) and tl_data.get("keyframes"):
                        payload = dict(tl_data)
                        payload["source"] = "mp4_precision"
                        with open(shared_tl_cache, "w", encoding="utf-8") as sf:
                            json.dump(payload, sf)
                except Exception as pre_tl_err:
                    logger.debug(f"Pre-render MP4 framing cache skipped cleanly: {pre_tl_err}")
            if isinstance(tl_data, dict):
                auto_kfs = tl_data.get("keyframes") or []
                if len(auto_kfs) > 1 or any(kf.get("layoutType") == "split" for kf in auto_kfs):
                    pre_framing_keyframes = auto_kfs
                elif len(auto_kfs) == 1:
                    pre_crop_x_percent = float(auto_kfs[0].get("cropX", 50))

        def _on_single_clip_progress(frac: float):
            clip_status["progress_percent"] = min(98, int(50.0 + frac * 48.0))

        await asyncio.to_thread(
            render_clip_to_mp4,
            video_path=raw_path,
            output_mp4_path=out_path,
            aspect_ratio=settings.aspect_ratio,
            background_style=settings.background_style,
            enable_face_tracking=settings.enable_face_tracking,
            streamer_preset=settings.streamer_preset,
            facecam_position=getattr(settings, "facecam_position", "auto") or "auto",
            title_text=display_title,
            title_position=settings.title_position,
            ass_subtitles_path=ass_path,
            clip_duration=duration_sec,
            clip_start=start_t,
            title_overlay_path=title_overlay_path,
            title_duration=settings.title_duration if settings.title_duration else "entire",
            **_extract_watermark_render_kwargs(settings),
            bgm_enabled=bool(settings.bgm_enabled),
            bgm_path=settings.bgm_file_path,
            bgm_volume=float((settings.bgm_volume if settings.bgm_volume is not None else 25.0) / 100.0),
            bgm_start_offset=float(settings.bgm_start_offset or 0.0),
            hook_sfx_enabled=bool(settings.hook_sfx_enabled),
            hook_sfx_path=settings.hook_sfx_file_path,
            hook_sfx_volume=float((settings.hook_sfx_volume if settings.hook_sfx_volume is not None else 100.0) / 100.0),
            original_audio_volume=float((settings.original_audio_volume if settings.original_audio_volume is not None else 100.0) / 100.0),
            hardware_accel=settings.hardware_accel or "auto",
            title_y_percent=settings.title_y_percent,
            crop_x_percent=pre_crop_x_percent,
            podcast_top_crop_x=getattr(settings, "podcast_top_crop_x", None),
            podcast_bottom_crop_x=getattr(settings, "podcast_bottom_crop_x", None),
            podcast_top_zoom=float(getattr(settings, "podcast_top_zoom", 1.25) or 1.25),
            podcast_bottom_zoom=float(getattr(settings, "podcast_bottom_zoom", 1.25) or 1.25),
            podcast_mirror_bottom=bool(getattr(settings, "podcast_mirror_bottom", False)),
            podcast_divider=bool(getattr(settings, "podcast_divider", True)),
            camera_zoom=float(getattr(settings, "camera_zoom", 1.0) or 1.0),
            framing_keyframes=pre_framing_keyframes,
            podcast_keyframes=getattr(settings, "podcast_keyframes", None),
            title_x_percent=getattr(settings, "title_x_percent", 50.0),
            hook_mode=getattr(settings, "hook_mode", "normal") or "normal",
            hook_teaser_duration=float(getattr(settings, "hook_teaser_duration", 5.0) or 5.0),
            hook_teaser_transition=getattr(settings, "hook_teaser_transition", "split") or "split",
            hook_teaser_frame_time=float(settings.hook_teaser_frame_time) if getattr(settings, "hook_teaser_frame_time", None) is not None else None,
            hook_teaser_custom_image=getattr(settings, "hook_teaser_custom_image", None),
            title_font_name=settings.title_font or settings.caption_font or "Outfit",
            title_font_size_preset=settings.title_font_size or settings.font_size or "medium",
            title_font_size_px=settings.title_font_size_px,
            title_text_case=settings.title_text_case or settings.text_case or "uppercase",
            title_lines_mode=getattr(settings, "title_lines_mode", "auto") or "auto",
            title_bg_enabled=bool(getattr(settings, "title_bg_enabled", False)),
            title_bg_color=getattr(settings, "title_bg_color", "#000000") or "#000000",
            title_bg_opacity=getattr(settings, "title_bg_opacity", 80.0),
            title_outline_width=getattr(settings, "title_outline_width", 3.0),
            title_outline_color=getattr(settings, "title_outline_color", "#000000"),
            progress_callback=_on_single_clip_progress,
            on_process_spawned=lambda p: register_batch_process(batch_id, p)
        )
        unregister_batch_process(batch_id)

        if is_batch_cancelled(batch_id):
            clip_status["status"] = "cancelled"
            clip_status["error_message"] = "Cancelled by user"
            if out_path and os.path.exists(out_path):
                try:
                    os.unlink(out_path)
                except Exception:
                    pass
            return

        if not os.path.exists(out_path) or not is_valid_mp4(out_path):
            raise RuntimeError("Rendered MP4 file is incomplete or missing. Please retry rendering.")

        clip_status["status"] = "completed"
        clip_status["progress_percent"] = 100
        clip_status["download_url"] = f"/api/download-rendered/{quote(out_filename)}"
        clip_status["output_path"] = out_path

        # Retain downloaded raw clip atomically in shared cache for instant re-renders & preview parity
        if raw_path and not using_shared_raw and os.path.exists(raw_path):
            moved_to_cache = False
            if shared_raw is not None:
                try:
                    os.replace(raw_path, shared_raw)
                    moved_to_cache = True
                except Exception:
                    moved_to_cache = False
            if not moved_to_cache:
                try:
                    os.unlink(raw_path)
                except Exception:
                    pass
        if ass_path and os.path.exists(ass_path):
            try:
                os.unlink(ass_path)
            except Exception:
                pass
        if title_overlay_path and os.path.exists(title_overlay_path):
            try:
                os.unlink(title_overlay_path)
            except Exception:
                pass

    except Exception as e:
        if is_batch_cancelled(batch_id):
            logger.info(f"Render clip {idx} in batch {batch_id} cancelled.")
            clip_status["status"] = "cancelled"
            clip_status["error_message"] = "Cancelled by user"
            clip_status["error"] = "Cancelled by user"
            if raw_path and not using_shared_raw and os.path.exists(raw_path):
                try:
                    os.unlink(raw_path)
                except Exception:
                    pass
            if out_path and os.path.exists(out_path):
                try:
                    os.unlink(out_path)
                except Exception:
                    pass
            return

        logger.error(f"Error rendering clip {idx} in batch {batch_id}: {e}")
        clip_status["status"] = "error"
        err_msg = str(e)
        if "moov atom not found" in err_msg.lower():
            err_msg = "Download interrupted by internet lag ('moov atom not found'). Click Retry to re-download."
        elif "timed out" in err_msg.lower() or "timeout" in err_msg.lower():
            if clip_status.get("status") == "rendering":
                err_msg = "Video rendering timed out. Try switching to 'Universal CPU (libx264)' in Studio Settings or retry."
            else:
                err_msg = "Video download timed out due to slow/laggy internet connection. Click Retry to try again."
        clip_status["error_message"] = err_msg
        clip_status["error"] = err_msg

        # Clean up any partial raw video (never remove already-valid shared cache)
        if raw_path and not using_shared_raw and os.path.exists(raw_path):
            try:
                os.unlink(raw_path)
            except Exception:
                pass


def update_batch_summary_and_zip(batch_id: str, settings: RenderSettingsModel):
    """
    Updates the batch ZIP archive and computes overall status and friendly messages.
    """
    batch = RENDER_BATCHES.get(batch_id)
    if not batch:
        return

    if is_batch_cancelled(batch_id) or batch.get("overall_status") == "cancelled":
        batch["overall_status"] = "cancelled"
        save_render_batches()
        return

    try:
        completed_clips = [c for c in batch["clips"] if c.get("status") == "completed" and c.get("download_url")]
        user_wants_zip = bool(settings and getattr(settings, "create_zip", False))
        # Skip creating ZIP if there is only 1 clip unless explicitly requested
        should_create_zip = user_wants_zip or (len(completed_clips) > 1)

        if completed_clips and should_create_zip:
            zip_filename = f"cheat_clip_pro_{batch_id}.zip"
            zip_path = EXPORTS_DIR / zip_filename
            title_counts: Dict[str, int] = {}
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zipf:
                for c in completed_clips:
                    fname = c["download_url"].split("?")[0].split("/")[-1]
                    fpath = EXPORTS_DIR / fname
                    if fpath.exists():
                        raw_title = (c.get("base_title") or c.get("title") or "").strip()
                        c_num = c.get("clip_number")
                        num_prefix = f"{int(c_num)}. " if isinstance(c_num, (int, float)) and int(c_num) > 0 else ""
                        clean_title = re.sub(r'[\\/*?:"<>|]', "", raw_title) or f"clip_{c.get('clip_index', 1)}"
                        fn_pfx = re.sub(r'[\\/*?:"<>|]', "", settings.file_name_prefix or "")
                        fn_sfx = re.sub(r'[\\/*?:"<>|]', "", settings.file_name_suffix or "")
                        formatted_name = f"{fn_pfx}{num_prefix}{clean_title}{fn_sfx}".strip() or clean_title
                        count = title_counts.get(formatted_name, 0)
                        title_counts[formatted_name] = count + 1
                        arc_name = f"{formatted_name}.mp4" if count == 0 else f"{formatted_name} ({count}).mp4"
                        zipf.write(fpath, arcname=arc_name)
            batch["zip_url"] = f"/api/download-batch-zip/{batch_id}"
        else:
            batch["zip_url"] = None
    except Exception as e:
        logger.warning(f"Failed to create batch zip: {e}")

    # Determine overall status and error messaging
    failed_clips = [c for c in batch["clips"] if c.get("status") == "error"]
    running_clips = [c for c in batch["clips"] if c.get("status") in ["downloading", "transcribing", "rendering", "pending"]]

    if running_clips:
        batch["overall_status"] = "running"
    elif len(failed_clips) == len(batch["clips"]):
        batch["overall_status"] = "error"
        batch["error_message"] = f"All {len(batch['clips'])} clip(s) failed. You can click 'Retry' to try again."
    elif len(failed_clips) > 0:
        batch["overall_status"] = "completed"
        batch["warning_message"] = f"{len(failed_clips)} of {len(batch['clips'])} clips encountered errors. You can retry failed clips anytime."
    else:
        batch["overall_status"] = "completed"
        batch["warning_message"] = None

    save_render_batches()


async def render_merged_batch_clips(
    batch_id: str,
    clips: List[Dict[str, Any]],
    settings: RenderSettingsModel,
    target_url: str,
    transcript: Optional[List[Dict[str, Any]]] = None,
    cookies_content: Optional[str] = None
):
    batch = RENDER_BATCHES.get(batch_id)
    if not batch:
        return

    clip_status = batch["clips"][0]
    if is_batch_cancelled(batch_id):
        clip_status["status"] = "cancelled"
        clip_status["error_message"] = "Cancelled by user"
        return

    clip_status["status"] = "downloading"
    clip_status["progress_percent"] = 10
    clip_status["error_message"] = None
    clip_status["error"] = None

    part_paths: List[str] = []
    raw_merged_path: Optional[str] = None
    ass_path: Optional[str] = None
    title_overlay_path: Optional[str] = None
    out_path: Optional[str] = None

    try:
        total_segments = len(clips)
        # 1. Download / slice each segment
        for i, seg in enumerate(clips):
            if is_batch_cancelled(batch_id):
                clip_status["status"] = "cancelled"
                clip_status["error_message"] = "Cancelled by user"
                return

            clip_status["progress_percent"] = 10 + int((i / max(1, total_segments)) * 25)
            s_t = float(seg.get("start_time", 0.0))
            e_t = float(seg.get("end_time", s_t + 30.0))
            part_filename = f"{batch_id}_part_{i}_raw.mp4"
            p_path = await asyncio.to_thread(
                download_clip_segment,
                target_url,
                s_t,
                e_t,
                part_filename,
                cookies_content,
                lambda p: register_batch_process(batch_id, p)
            )
            unregister_batch_process(batch_id)

            if is_batch_cancelled(batch_id):
                clip_status["status"] = "cancelled"
                clip_status["error_message"] = "Cancelled by user"
                return

            if not p_path or not os.path.exists(p_path) or not is_valid_mp4(p_path):
                raise RuntimeError(
                    f"Segment #{i+1} ({s_t:.1f}s - {e_t:.1f}s) is incomplete or corrupted. Please retry rendering."
                )
            part_paths.append(p_path)

        # 2. Concatenate raw video segments
        if is_batch_cancelled(batch_id):
            clip_status["status"] = "cancelled"
            clip_status["error_message"] = "Cancelled by user"
            return

        clip_status["status"] = "transcribing"
        clip_status["progress_percent"] = 40

        raw_merged_filename = f"{batch_id}_merged_raw.mp4"
        raw_merged_path = str(TEMP_DIR / raw_merged_filename)

        if len(part_paths) == 1:
            raw_merged_path = part_paths[0]
        else:
            inputs = []
            filter_parts = []
            for idx_p, p in enumerate(part_paths):
                inputs.extend(["-i", p])
                filter_parts.append(f"[{idx_p}:v][{idx_p}:a]")
            filter_str = f"{''.join(filter_parts)}concat=n={len(part_paths)}:v=1:a=1[v][a]"
            from backend.cpu_budget import get_subprocess_creationflags, inject_ffmpeg_thread_args
            concat_cmd = inject_ffmpeg_thread_args([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                *inputs,
                "-filter_complex", filter_str,
                "-map", "[v]", "-map", "[a]",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                "-c:a", "aac", "-b:a", "192k",
                "-avoid_negative_ts", "make_zero",
                "-movflags", "+faststart",
                raw_merged_path
            ])
            concat_timeout = max(180, total_segments * 60)
            logger.info(f"Concatenating {len(part_paths)} segments into {raw_merged_path}")
            concat_p = subprocess.Popen(concat_cmd, creationflags=get_subprocess_creationflags())
            register_batch_process(batch_id, concat_p)
            try:
                await asyncio.to_thread(concat_p.communicate, timeout=concat_timeout)
            finally:
                unregister_batch_process(batch_id)

            if is_batch_cancelled(batch_id):
                clip_status["status"] = "cancelled"
                clip_status["error_message"] = "Cancelled by user"
                return
            if concat_p.returncode != 0:
                raise RuntimeError("Failed to concatenate video segments")

        # 3. Transcribe & generate time-shifted subtitles
        target_lang = None
        if transcript:
            try:
                from backend.utils.text import detect_transcript_language
                detected = detect_transcript_language(transcript[:50])
                if detected and detected.get("code") in ("id", "en"):
                    target_lang = detected["code"]
            except Exception:
                pass

        total_duration_sec = 0.0
        merged_words = []
        for i, seg in enumerate(clips):
            s_t = float(seg.get("start_time", 0.0))
            e_t = float(seg.get("end_time", s_t + 30.0))
            seg_dur = max(0.1, e_t - s_t)
            if settings.caption_style != "none":
                seg_words = []
                custom_chunks = seg.get("custom_caption_chunks") or seg.get("custom_words")
                if custom_chunks and isinstance(custom_chunks, list) and len(custom_chunks) > 0:
                    for c_item in custom_chunks:
                        if isinstance(c_item, dict):
                            c_words = c_item.get("words")
                            if c_words and isinstance(c_words, list):
                                for w in c_words:
                                    w_text = w.get("text") or w.get("word") or ""
                                    if w_text:
                                        raw_s = float(w.get("start", 0.0))
                                        raw_e = float(w.get("end", raw_s + 0.3))
                                        w_start = max(0.0, raw_s - s_t) if raw_s >= s_t - 0.5 else max(0.0, raw_s)
                                        w_end = max(w_start + 0.05, raw_e - s_t) if raw_s >= s_t - 0.5 else max(w_start + 0.05, raw_e)
                                        seg_words.append({"word": w_text, "start": w_start, "end": w_end})
                            elif "text" in c_item:
                                c_text = str(c_item.get("text", "")).strip()
                                raw_s = float(c_item.get("start", 0.0))
                                raw_e = float(c_item.get("end", raw_s + 0.4))
                                c_start = max(0.0, raw_s - s_t) if raw_s >= s_t - 0.5 else max(0.0, raw_s)
                                c_end = max(c_start + 0.05, raw_e - s_t) if raw_s >= s_t - 0.5 else max(c_start + 0.05, raw_e)
                                sub_tokens = c_text.split()
                                if sub_tokens:
                                    t_dur = max(0.1, c_end - c_start) / len(sub_tokens)
                                    for wi, tok in enumerate(sub_tokens):
                                        seg_words.append({
                                            "word": tok,
                                            "start": c_start + wi * t_dur,
                                            "end": c_start + (wi + 1) * t_dur
                                        })
                if not seg_words:
                    seg_words = await asyncio.to_thread(
                        transcribe_clip_words,
                        part_paths[i],
                        transcript,
                        s_t,
                        e_t,
                        target_lang
                    )
                for w in seg_words:
                    w_copy = dict(w)
                    w_start = float(w.get("start", 0.0))
                    w_end = float(w.get("end", w_start + 0.15))
                    w_copy["start"] = round(total_duration_sec + max(0.0, w_start), 3)
                    w_copy["end"] = round(max(w_copy["start"] + 0.1, total_duration_sec + max(0.0, w_end)), 3)
                    merged_words.append(w_copy)
            total_duration_sec += seg_dur

        total_duration_sec = max(1.0, total_duration_sec)

        display_title = clip_status.get("title") or clip_status.get("base_title") or "Highlight Video"
        skip_ass_title = False

        if display_title and settings.title_position != "none":
            title_png_filename = f"{batch_id}_merged_title.png"
            title_png_path = str(TEMP_DIR / title_png_filename)
            try:
                canvas_w = 1920 if (settings.aspect_ratio == "16:9_landscape") else 1080
                canvas_h = 1080 if (settings.aspect_ratio == "16:9_landscape") else 1920
                rendered_overlay = await asyncio.to_thread(
                    render_title_overlay_png,
                    title_text=display_title,
                    output_png_path=title_png_path,
                    font_name=settings.title_font or settings.caption_font or "Outfit",
                    target_aspect_ratio=settings.aspect_ratio or "9:16",
                    font_size_preset=settings.title_font_size or settings.font_size or "medium",
                    text_case=settings.title_text_case or settings.text_case or "uppercase",
                    title_position=settings.title_position or "auto",
                    title_y_percent=settings.title_y_percent,
                    canvas_w=canvas_w,
                    canvas_h=canvas_h,
                    title_font_size_preset=settings.title_font_size or settings.font_size or "medium",
                    streamer_preset=settings.streamer_preset or "none",
                    title_font_name=settings.title_font or settings.caption_font or "Outfit",
                    title_font_size_px=settings.title_font_size_px,
                    title_text_case=settings.title_text_case or settings.text_case or "uppercase",
                    title_x_percent=getattr(settings, "title_x_percent", 50.0),
                    title_lines_mode=getattr(settings, "title_lines_mode", "auto") or "auto",
                    title_bg_enabled=bool(getattr(settings, "title_bg_enabled", False)),
                    title_bg_color=getattr(settings, "title_bg_color", "#000000") or "#000000",
                    title_bg_opacity=getattr(settings, "title_bg_opacity", 80.0),
                    title_outline_width=getattr(settings, "title_outline_width", 3.0),
                    title_outline_color=getattr(settings, "title_outline_color", "#000000")
                )
                if rendered_overlay and os.path.exists(rendered_overlay):
                    title_overlay_path = rendered_overlay
                    skip_ass_title = True
                    logger.info(f"Rendered high-fidelity title overlay for merged clip: {title_overlay_path}")
            except Exception as ex:
                logger.warning(f"Could not render title overlay for merged clip: {ex}")
                skip_ass_title = False

        if settings.caption_style != "none" or (display_title and settings.title_position != "none" and not skip_ass_title):
            ass_filename = f"{batch_id}_merged.ass"
            ass_path = str(TEMP_DIR / ass_filename)
            await asyncio.to_thread(
                generate_ass_file,
                words=merged_words,
                style_preset=settings.caption_style,
                font_name=settings.caption_font or "Outfit",
                output_ass_path=ass_path,
                target_aspect_ratio=settings.aspect_ratio,
                font_size_preset=settings.font_size,
                text_case=settings.text_case,
                title_text=display_title if not skip_ass_title else None,
                title_position=settings.title_position,
                title_duration=settings.title_duration if settings.title_duration else "entire",
                duration_seconds=total_duration_sec,
                title_y_percent=settings.title_y_percent,
                subtitle_y_percent=settings.subtitle_y_percent,
                subtitle_position_mode=settings.subtitle_position_mode if settings.subtitle_position_mode else "bottom",
                subtitle_center_y_percent=settings.subtitle_center_y_percent if settings.subtitle_center_y_percent is not None else 50.0,
                skip_title=skip_ass_title,
                title_font_size_preset=settings.title_font_size or settings.font_size or "medium",
                streamer_preset=settings.streamer_preset or "none",
                title_font_name=settings.title_font or settings.caption_font or "Outfit",
                font_size_px=settings.font_size_px,
                title_font_size_px=settings.title_font_size_px,
                title_text_case=settings.title_text_case or settings.text_case or "uppercase",
                title_x_percent=getattr(settings, "title_x_percent", 50.0),
                subtitle_offset_seconds=getattr(settings, "subtitle_offset_seconds", 0.0),
                words_per_chunk=getattr(settings, "words_per_chunk", 0),
                subtitle_bg_enabled=bool(getattr(settings, "subtitle_bg_enabled", False)),
                subtitle_bg_color=getattr(settings, "subtitle_bg_color", "#000000") or "#000000",
                subtitle_bg_opacity=getattr(settings, "subtitle_bg_opacity", 80.0),
                subtitle_bg_mode=getattr(settings, "subtitle_bg_mode", "full") or "full",
                subtitle_word_animation=getattr(settings, "subtitle_word_animation", "stay") or "stay",
                subtitle_outline_width=getattr(settings, "subtitle_outline_width", 4.0),
                subtitle_outline_color=getattr(settings, "subtitle_outline_color", "#000000"),
                title_lines_mode=getattr(settings, "title_lines_mode", "auto") or "auto",
                title_bg_enabled=bool(getattr(settings, "title_bg_enabled", False)),
                title_bg_color=getattr(settings, "title_bg_color", "#000000") or "#000000",
                title_bg_opacity=getattr(settings, "title_bg_opacity", 80.0),
                title_outline_width=getattr(settings, "title_outline_width", 3.0),
                title_outline_color=getattr(settings, "title_outline_color", "#000000"),
                hook_mode=getattr(settings, "hook_mode", "normal") or "normal",
                hook_teaser_duration=float(getattr(settings, "hook_teaser_duration", 5.0) or 5.0),
                hook_teaser_transition=getattr(settings, "hook_teaser_transition", "split") or "split"
            )

        # 4. Render Final Single MP4
        if is_batch_cancelled(batch_id):
            clip_status["status"] = "cancelled"
            clip_status["error_message"] = "Cancelled by user"
            return

        clip_status["status"] = "rendering"
        clip_status["progress_percent"] = 55

        raw_comp_title = (clip_status.get("base_title") or clip_status.get("title") or "Highlight Compilation").strip()
        clean_comp_title = re.sub(r'[\\/*?:"<>|]', "", raw_comp_title).strip()
        clean_comp_title = re.sub(r'\s+', " ", clean_comp_title) or "Kompilasi Klip"
        prefix_str = f"{settings.file_name_prefix.strip()} " if getattr(settings, "file_name_prefix", None) and settings.file_name_prefix.strip() else ""
        suffix_str = f" {settings.file_name_suffix.strip()}" if getattr(settings, "file_name_suffix", None) and settings.file_name_suffix.strip() else ""
        out_filename = f"{prefix_str}Kompilasi - {clean_comp_title}{suffix_str}.mp4"
        out_filename = re.sub(r'[\\/*?:"<>|]', "", out_filename).strip()
        if not out_filename.lower().endswith(".mp4"):
            out_filename += ".mp4"
        out_path = str(EXPORTS_DIR / out_filename)
        base_name, ext = os.path.splitext(out_filename)
        counter = 1
        while os.path.exists(out_path):
            out_filename = f"{base_name} ({counter}){ext}"
            out_path = str(EXPORTS_DIR / out_filename)
            counter += 1

        def _on_compilation_progress(frac: float):
            clip_status["progress_percent"] = min(98, int(55.0 + frac * 43.0))

        await asyncio.to_thread(
            render_clip_to_mp4,
            video_path=raw_merged_path,
            output_mp4_path=out_path,
            aspect_ratio=settings.aspect_ratio,
            background_style=settings.background_style,
            enable_face_tracking=settings.enable_face_tracking,
            streamer_preset=settings.streamer_preset,
            facecam_position=getattr(settings, "facecam_position", "auto") or "auto",
            title_text=display_title,
            title_position=settings.title_position,
            ass_subtitles_path=ass_path,
            clip_duration=total_duration_sec,
            clip_start=0.0,
            title_overlay_path=title_overlay_path,
            title_duration=settings.title_duration if settings.title_duration else "entire",
            **_extract_watermark_render_kwargs(settings),
            bgm_enabled=bool(settings.bgm_enabled),
            bgm_path=settings.bgm_file_path,
            bgm_volume=float((settings.bgm_volume if settings.bgm_volume is not None else 25.0) / 100.0),
            bgm_start_offset=float(settings.bgm_start_offset or 0.0),
            hook_sfx_enabled=bool(settings.hook_sfx_enabled),
            hook_sfx_path=settings.hook_sfx_file_path,
            hook_sfx_volume=float((settings.hook_sfx_volume if settings.hook_sfx_volume is not None else 100.0) / 100.0),
            original_audio_volume=float((settings.original_audio_volume if settings.original_audio_volume is not None else 100.0) / 100.0),
            hardware_accel=settings.hardware_accel or "auto",
            title_y_percent=settings.title_y_percent,
            crop_x_percent=getattr(settings, "crop_x_percent", None),
            podcast_top_crop_x=getattr(settings, "podcast_top_crop_x", None),
            podcast_bottom_crop_x=getattr(settings, "podcast_bottom_crop_x", None),
            podcast_top_zoom=float(getattr(settings, "podcast_top_zoom", 1.25) or 1.25),
            podcast_bottom_zoom=float(getattr(settings, "podcast_bottom_zoom", 1.25) or 1.25),
            podcast_mirror_bottom=bool(getattr(settings, "podcast_mirror_bottom", False)),
            podcast_divider=bool(getattr(settings, "podcast_divider", True)),
            camera_zoom=float(getattr(settings, "camera_zoom", 1.0) or 1.0),
            framing_keyframes=getattr(settings, "framing_keyframes", None),
            podcast_keyframes=getattr(settings, "podcast_keyframes", None),
            title_x_percent=getattr(settings, "title_x_percent", 50.0),
            hook_mode=getattr(settings, "hook_mode", "normal") or "normal",
            hook_teaser_duration=float(getattr(settings, "hook_teaser_duration", 5.0) or 5.0),
            hook_teaser_transition=getattr(settings, "hook_teaser_transition", "split") or "split",
            hook_teaser_frame_time=float(settings.hook_teaser_frame_time) if getattr(settings, "hook_teaser_frame_time", None) is not None else None,
            hook_teaser_custom_image=getattr(settings, "hook_teaser_custom_image", None),
            title_font_name=settings.title_font or settings.caption_font or "Outfit",
            title_font_size_preset=settings.title_font_size or settings.font_size or "medium",
            title_font_size_px=settings.title_font_size_px,
            title_text_case=settings.title_text_case or settings.text_case or "uppercase",
            title_lines_mode=getattr(settings, "title_lines_mode", "auto") or "auto",
            title_bg_enabled=bool(getattr(settings, "title_bg_enabled", False)),
            title_bg_color=getattr(settings, "title_bg_color", "#000000") or "#000000",
            title_bg_opacity=getattr(settings, "title_bg_opacity", 80.0),
            title_outline_width=getattr(settings, "title_outline_width", 3.0),
            title_outline_color=getattr(settings, "title_outline_color", "#000000"),
            progress_callback=_on_compilation_progress,
            on_process_spawned=lambda p: register_batch_process(batch_id, p)
        )
        unregister_batch_process(batch_id)

        if is_batch_cancelled(batch_id):
            clip_status["status"] = "cancelled"
            clip_status["error_message"] = "Cancelled by user"
            if out_path and os.path.exists(out_path):
                try:
                    os.unlink(out_path)
                except Exception:
                    pass
            return

        if not os.path.exists(out_path) or not is_valid_mp4(out_path):
            raise RuntimeError("Merged MP4 file is incomplete or missing. Please retry rendering.")

        clip_status["status"] = "completed"
        clip_status["progress_percent"] = 100
        clip_status["download_url"] = f"/api/download-rendered/{quote(out_filename)}"
        clip_status["output_path"] = out_path

    except Exception as e:
        if is_batch_cancelled(batch_id):
            logger.info(f"Merged batch {batch_id} cancelled.")
            clip_status["status"] = "cancelled"
            clip_status["error_message"] = "Cancelled by user"
            clip_status["error"] = "Cancelled by user"
            return

        logger.error(f"Error rendering merged batch {batch_id}: {e}")
        clip_status["status"] = "error"
        err_msg = str(e)
        clip_status["error_message"] = err_msg
        clip_status["error"] = err_msg

    finally:
        for p in part_paths:
            if p and os.path.exists(p) and p != raw_merged_path:
                try:
                    os.unlink(p)
                except Exception:
                    pass
        if raw_merged_path and os.path.exists(raw_merged_path):
            try:
                os.unlink(raw_merged_path)
            except Exception:
                pass


async def process_batch_rendering(batch_id: str, request: RenderBatchRequest):
    async with _RENDER_SEMAPHORE:
        batch = RENDER_BATCHES.get(batch_id)
        if not batch or is_batch_cancelled(batch_id):
            return

        curr_t = asyncio.current_task()
        if curr_t:
            ACTIVE_BATCH_TASKS[batch_id] = curr_t

        try:
            clips = request.clips
            settings = request.settings

            # Normalize video URL for history or direct URL
            target_url = (request.video_url or "").strip()
            if "yt_audio_" in target_url:
                match_yt = re.search(r'yt_audio_([a-zA-Z0-9_-]{11})', target_url)
                if match_yt:
                    target_url = f"https://www.youtube.com/watch?v={match_yt.group(1)}"
            elif request.video_id and (request.video_id.startswith("gdrive_") or request.video_id.startswith("upload_")):
                if not target_url.startswith("/api/video/"):
                    target_url = f"/api/video/{request.video_id}"
            elif request.video_id and is_twitch_url(request.video_id):
                tw_info = extract_twitch_info(request.video_id)
                target_url = get_twitch_canonical_url(tw_info) if tw_info else request.video_id
            elif target_url and is_twitch_url(target_url):
                tw_info = extract_twitch_info(target_url)
                target_url = get_twitch_canonical_url(tw_info) if tw_info else target_url
            elif not target_url:
                if request.video_id:
                    target_url = f"https://www.youtube.com/watch?v={request.video_id}"
            elif not target_url.startswith("http") and not target_url.startswith("/api/video/"):
                target_url = f"https://www.youtube.com/watch?v={target_url}"

            cookies_content = getattr(request, "cookies", None)
            is_merged = bool(settings and getattr(settings, "render_mode", "separate") == "merged")
            if is_merged:
                batch["current_clip_index"] = 0
                await render_merged_batch_clips(
                    batch_id=batch_id,
                    clips=clips,
                    settings=settings,
                    target_url=target_url,
                    transcript=request.transcript,
                    cookies_content=cookies_content
                )
                batch["current_clip_index"] = 1
            else:
                for idx, clip in enumerate(clips):
                    if is_batch_cancelled(batch_id):
                        break
                    batch["current_clip_index"] = idx
                    await render_single_batch_clip(
                        batch_id=batch_id,
                        idx=idx,
                        clip=clip,
                        settings=settings,
                        target_url=target_url,
                        transcript=request.transcript,
                        total_clips=len(clips),
                        cookies_content=cookies_content
                    )
                    batch["current_clip_index"] = idx + 1
                    if is_batch_cancelled(batch_id):
                        break

            if is_batch_cancelled(batch_id):
                batch["overall_status"] = "cancelled"
                batch["error_message"] = "Render process was cancelled by the user."
                for c in batch.get("clips", []):
                    if c.get("status") in ["pending", "downloading", "transcribing", "rendering"]:
                        c["status"] = "cancelled"
                        c["error_message"] = "Cancelled by user"
                save_render_batches()
                return

            update_batch_summary_and_zip(batch_id, settings)
        except asyncio.CancelledError:
            logger.info(f"Batch {batch_id} cancelled via asyncio task cancellation")
            batch["overall_status"] = "cancelled"
            batch["error_message"] = "Render process was cancelled by the user."
            for c in batch.get("clips", []):
                if c.get("status") in ["pending", "downloading", "transcribing", "rendering"]:
                    c["status"] = "cancelled"
                    c["error_message"] = "Cancelled by user"
            save_render_batches()
        finally:
            ACTIVE_BATCH_TASKS.pop(batch_id, None)
            ACTIVE_BATCH_PROCESSES.pop(batch_id, None)


async def process_batch_retry(batch_id: str, clip_indices: List[int]):
    async with _RENDER_SEMAPHORE:
        batch = RENDER_BATCHES.get(batch_id)
        request = BATCH_REQUESTS.get(batch_id)
        if not batch or not request:
            logger.error(f"Cannot retry batch {batch_id}: batch or request data not found")
            return

        CANCELLED_BATCH_IDS.discard(batch_id)
        curr_t = asyncio.current_task()
        if curr_t:
            ACTIVE_BATCH_TASKS[batch_id] = curr_t

        try:
            batch["overall_status"] = "running"
            clips = request.clips
            settings = request.settings
            target_url = (request.video_url or "").strip()
            if "yt_audio_" in target_url:
                match_yt = re.search(r'yt_audio_([a-zA-Z0-9_-]{11})', target_url)
                if match_yt:
                    target_url = f"https://www.youtube.com/watch?v={match_yt.group(1)}"
            elif request.video_id and (request.video_id.startswith("gdrive_") or request.video_id.startswith("upload_")):
                if not target_url.startswith("/api/video/"):
                    target_url = f"/api/video/{request.video_id}"
            elif not target_url:
                if request.video_id:
                    target_url = f"https://www.youtube.com/watch?v={request.video_id}"
            elif not target_url.startswith("http") and not target_url.startswith("/api/video/"):
                target_url = f"https://www.youtube.com/watch?v={target_url}"

            cookies_content = getattr(request, "cookies", None)
            is_merged = bool(batch.get("is_merged")) or bool(settings and getattr(settings, "render_mode", "separate") == "merged")
            if is_merged:
                batch["current_clip_index"] = 0
                await render_merged_batch_clips(
                    batch_id=batch_id,
                    clips=clips,
                    settings=settings,
                    target_url=target_url,
                    transcript=request.transcript,
                    cookies_content=cookies_content
                )
                batch["current_clip_index"] = 1
            else:
                for idx in clip_indices:
                    if is_batch_cancelled(batch_id):
                        break
                    if 0 <= idx < len(clips):
                        batch["current_clip_index"] = idx
                        await render_single_batch_clip(
                            batch_id=batch_id,
                            idx=idx,
                            clip=clips[idx],
                            settings=settings,
                            target_url=target_url,
                            transcript=request.transcript,
                            total_clips=len(clips),
                            cookies_content=cookies_content
                        )
                    if is_batch_cancelled(batch_id):
                        break

            if is_batch_cancelled(batch_id):
                batch["overall_status"] = "cancelled"
                batch["error_message"] = "Render process was cancelled by the user."
                for c in batch.get("clips", []):
                    if c.get("status") in ["pending", "downloading", "transcribing", "rendering"]:
                        c["status"] = "cancelled"
                        c["error_message"] = "Cancelled by user"
                save_render_batches()
                return

            update_batch_summary_and_zip(batch_id, settings)
        except asyncio.CancelledError:
            logger.info(f"Retry for batch {batch_id} cancelled via asyncio task cancellation")
            batch["overall_status"] = "cancelled"
            batch["error_message"] = "Render process was cancelled by the user."
            for c in batch.get("clips", []):
                if c.get("status") in ["pending", "downloading", "transcribing", "rendering"]:
                    c["status"] = "cancelled"
                    c["error_message"] = "Cancelled by user"
            save_render_batches()
        finally:
            ACTIVE_BATCH_TASKS.pop(batch_id, None)
            ACTIVE_BATCH_PROCESSES.pop(batch_id, None)
