import asyncio
import json
import logging
import os
import re
from typing import List, Optional, Tuple

from fastapi import APIRouter, HTTPException, Header
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from google import genai
from google.genai import types
from pathlib import Path

from backend.gemini_health import (
    build_prioritized_models,
    get_health_status_for_keys,
    get_persisted_config,
    get_resting_key_indices,
    is_key_model_resting,
    mark_key_rested,
    record_gemini_failure,
    record_gemini_success,
    reset_key_health,
    update_persisted_config,
)

from backend.config import (
    TEMP_DIR,
    UPLOADS_DIR,
    compute_audio_energy_heatmap,
    get_video_file_metadata,
    logger,
    transcribe_local_video_file,
)
from backend.schemas.analyze import (
    AnalyzeRequest,
    AnalyzeResponse,
    HeatmapPoint,
    TranscriptLine,
    VideoAnalysis,
    ViralClip,
)
from backend.services.ai_service import (
    KNOWN_FLASH_MODELS,
    build_gemini_key_schedule,
    discover_flash_models_for_keys,
    get_flash_models_for_key,
    list_available_gemini_models,
    resolve_gemini_keys,
)
from backend.services.openrouter_service import (
    fetch_openrouter_available_models,
    get_openrouter_fallback_chain,
    analyze_with_openrouter,
)
from backend.services.gdrive_service import (
    download_google_drive_video,
    is_google_drive_url,
)
from backend.services.system_service import (
    is_server_environment,
    is_update_allowed,
)
from backend.services.youtube_service import (
    download_youtube_audio_file,
    fetch_transcript,
    fetch_video_metadata,
    get_supadata_keys,
    get_supadata_usage_data,
)
from backend.security import mask_sensitive_text
from backend.utils.heatmap import get_average_heatmap_value
from backend.utils.proxy import get_proxy_url
from backend.utils.sse import _sse
from backend.video_engine import clean_caption_text
from backend.utils.text import (
    detect_transcript_language,
    validate_transcript_language,
    extract_video_id,
    lowercase_hashtags_in_string,
    parse_manual_subtitles,
    sanitize_first_person_title,
    is_twitch_url,
    extract_twitch_info,
    get_twitch_canonical_url,
    canonical_video_url,
)


def _classify_gemini_error(err: Exception) -> Tuple[str, str]:
    """Classifies a Gemini API error into (category, concise summary)."""
    err_str = str(err).lower()
    if any(x in err_str for x in ("429", "quota", "resource exhausted", "resource_exhausted", "rate limit")):
        return "quota", "quota limit reached"
    if any(x in err_str for x in (
        "401", "403", "api_key_invalid", "api key not valid", "invalid api key",
        "invalid key", "permission_denied", "unauthenticated", "key expired", "key not found"
    )):
        return "invalid", "invalid or restricted API key"
    if any(x in err_str for x in ("404", "not found", "not supported")):
        return "not_found", "model unavailable or deprecated"
    if isinstance(err, TimeoutError) or any(x in err_str for x in ("504", "deadline_exceeded", "deadline expired", "timed out", "timeout")):
        return "error", "timed out (504)"
    if any(x in err_str for x in ("503", "unavailable", "overloaded", "500", "internal")):
        return "error", "temporarily busy"
    if "400" in err_str or "invalid_argument" in err_str:
        return "error", "request parameter rejected"
    return "error", "request failed"


def _format_parsed_dict(data: dict, channel: str, lang_code: str) -> dict:
    raw_clips = data.get("clips") or []
    formatted_clips = []
    for c in raw_clips:
        if not isinstance(c, dict):
            continue
        title = sanitize_first_person_title(str(c.get('title', '')), channel, lang=lang_code)
        title_sug = sanitize_first_person_title(str(c.get('title_suggestion', '')), channel, lang=lang_code)
        formatted_clips.append({
            "title": title,
            "start_time": float(c.get('start_time', 0.0) or 0.0),
            "end_time": float(c.get('end_time', 0.0) or 0.0),
            "hook_time": float(c.get('hook_time')) if c.get('hook_time') is not None else None,
            "virality_score": int(c.get('virality_score', 0) or 0),
            "key_quotes": c.get('key_quotes') if isinstance(c.get('key_quotes'), list) else [],
            "title_suggestion": title_sug,
            "caption_suggestion": str(c.get('caption_suggestion', '') or ''),
            "hashtag_suggestion": str(c.get('hashtag_suggestion', '') or ''),
        })
    return {
        "summary": str(data.get("summary", "") or ""),
        "clips": formatted_clips
    }


def parse_lenient_json_analysis(raw_text: str, channel: str = "", lang_code: str = "en") -> Optional[dict]:
    """Robust parser that extracts and repairs structured analysis even if truncated, unescaped, or containing trailing commas."""
    if not raw_text or not raw_text.strip():
        return None
    
    clean_text = raw_text.strip()
    if clean_text.startswith("```"):
        clean_text = re.sub(r"^```[a-zA-Z]*\n?", "", clean_text)
        clean_text = re.sub(r"\n?```$", "", clean_text)
    clean_text = clean_text.strip()

    # 1. Standard json parse
    try:
        data = json.loads(clean_text)
        if isinstance(data, dict):
            return _format_parsed_dict(data, channel, lang_code)
    except Exception:
        pass

    # 2. Fix trailing commas (e.g. [...,])
    try:
        no_trailing_commas = re.sub(r',\s*([\]}])', r'\1', clean_text)
        data = json.loads(no_trailing_commas)
        if isinstance(data, dict):
            return _format_parsed_dict(data, channel, lang_code)
    except Exception:
        pass

    # 3. Truncated JSON repair (recovers clips when output was cut off mid-response)
    try:
        last_brace_idx = clean_text.rfind("}")
        if last_brace_idx != -1:
            truncated_candidate = clean_text[:last_brace_idx + 1]
            if '"clips"' in truncated_candidate:
                if not truncated_candidate.endswith("]}"):
                    if truncated_candidate.endswith("]"):
                        truncated_candidate += "}"
                    else:
                        truncated_candidate += "\n]}"
                truncated_candidate = re.sub(r',\s*([\]}])', r'\1', truncated_candidate)
                data = json.loads(truncated_candidate)
                if isinstance(data, dict):
                    return _format_parsed_dict(data, channel, lang_code)
    except Exception:
        pass

    # 4. Lenient Regex-based Clip Extraction (recovers individual clips even with corrupted JSON syntax)
    try:
        clips_list = []
        summary_match = re.search(r'"summary"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', clean_text)
        summary = summary_match.group(1).encode().decode('unicode_escape') if summary_match else ""

        raw_clip_blocks = re.findall(r'\{[^{}]*?"(?:title|start_time)"[^{}]*?\}', clean_text, re.DOTALL)
        for block in raw_clip_blocks:
            try:
                clip_obj = json.loads(block)
            except Exception:
                title_m = re.search(r'"title"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', block)
                start_m = re.search(r'"start_time"\s*:\s*([\d\.]+)', block)
                end_m = re.search(r'"end_time"\s*:\s*([\d\.]+)', block)
                hook_m = re.search(r'"hook_time"\s*:\s*([\d\.]+)', block)
                score_m = re.search(r'"virality_score"\s*:\s*(\d+)', block)
                sug_m = re.search(r'"title_suggestion"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', block)
                cap_m = re.search(r'"caption_suggestion"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', block)
                tag_m = re.search(r'"hashtag_suggestion"\s*:\s*"([^"\\]*(?:\\.[^"\\]*)*)"', block)
                quotes_m = re.findall(r'"([^"\\]*(?:\\.[^"\\]*)*)"', block)

                clip_obj = {
                    "title": title_m.group(1) if title_m else "",
                    "start_time": float(start_m.group(1)) if start_m else 0.0,
                    "end_time": float(end_m.group(1)) if end_m else 0.0,
                    "hook_time": float(hook_m.group(1)) if hook_m else None,
                    "virality_score": int(score_m.group(1)) if score_m else 75,
                    "key_quotes": quotes_m[:2] if quotes_m else [],
                    "title_suggestion": sug_m.group(1) if sug_m else "",
                    "caption_suggestion": cap_m.group(1) if cap_m else "",
                    "hashtag_suggestion": tag_m.group(1) if tag_m else "",
                }

            if clip_obj.get("start_time", 0.0) or clip_obj.get("end_time", 0.0) or clip_obj.get("title"):
                clips_list.append(clip_obj)

        if clips_list:
            return _format_parsed_dict({"summary": summary, "clips": clips_list}, channel, lang_code)
    except Exception as e:
        logger.warning(f"Lenient regex parsing error: {e}")

    return None


def compact_transcript_for_ai(
    enriched_transcript: list,
    has_heatmap: bool = False,
    max_chunk_duration: float = 12.0,
    max_words: int = 35,
    max_lines: int = 1500,
) -> list:
    """Coalesces fragmented subtitle snippets into coherent sentence units for AI analysis.
    Reduces prompt token payload by 50-70% and prevents 504 DEADLINE_EXCEEDED timeouts.
    """
    if not enriched_transcript:
        return []

    compacted = []
    curr_start = None
    curr_end = None
    curr_texts = []
    curr_engagements = []

    def _flush_chunk():
        combined_text = " ".join(curr_texts).strip()
        max_eng = max(curr_engagements) if curr_engagements else 0.0
        eng_str = f"|{max_eng:.2f}" if (has_heatmap and max_eng > 0) else ""
        compacted.append(f"{curr_start:.1f}|{curr_end:.1f}{eng_str} {combined_text}")

    for item in enriched_transcript:
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        text = str(item.get("text", "")).strip()
        eng = float(item.get("engagement", 0.0))
        if not text:
            continue

        if curr_start is None:
            curr_start = start
            curr_end = end
            curr_texts = [text]
            curr_engagements = [eng]
            continue

        chunk_duration = end - curr_start
        word_count = sum(len(t.split()) for t in curr_texts)
        silence_gap = start - curr_end
        last_text = curr_texts[-1] if curr_texts else ""
        ends_sentence = last_text.endswith((".", "!", "?", "。", "！", "？"))

        should_flush = (
            chunk_duration >= max_chunk_duration
            or word_count >= max_words
            or silence_gap > 1.8
            or (ends_sentence and chunk_duration >= 5.0)
        )
        if should_flush:
            _flush_chunk()
            curr_start = start
            curr_end = end
            curr_texts = [text]
            curr_engagements = [eng]
        else:
            curr_end = max(curr_end, end)
            curr_texts.append(text)
            curr_engagements.append(eng)

    if curr_texts and curr_start is not None:
        _flush_chunk()

    if len(compacted) > max_lines:
        logger.warning(f"Compacted transcript has {len(compacted)} lines, truncating to {max_lines}")
        compacted = compacted[:max_lines]

    return compacted


def _build_heatmap_fallback_lines(heatmap: list, max_peaks: int = 30) -> list:
    """Synthesizes timestamped transcript markers from retention heatmap peaks when subtitles are unavailable."""
    sorted_heatmap = sorted(heatmap, key=lambda x: x.get("value", 0.0), reverse=True)
    lines = []
    for idx, pt in enumerate(sorted_heatmap[:max_peaks]):
        pt_start = float(pt.get("start_time", 0.0))
        pt_end = float(pt.get("end_time", pt_start + 10.0))
        lines.append({
            "start": pt_start,
            "duration": max(5.0, pt_end - pt_start),
            "text": f"[Puncak Retensi Tayangan Ulang #{idx + 1} ({int(pt.get('value', 0.0) * 100)}%)]",
        })
    lines.sort(key=lambda x: x["start"])
    return lines


def _extract_parsed_analysis(resp_candidate, channel: str, lang_code: str) -> Optional[dict]:
    """Extracts structured VideoAnalysis clips or repairs raw text JSON from a Gemini response."""
    if hasattr(resp_candidate, "parsed") and resp_candidate.parsed is not None:
        parsed = resp_candidate.parsed
        raw_clips = getattr(parsed, "clips", []) or []
        if raw_clips:
            return {
                "summary": getattr(parsed, "summary", ""),
                "clips": [
                    {
                        "title": sanitize_first_person_title(getattr(c, "title", ""), channel, lang=lang_code),
                        "start_time": getattr(c, "start_time", 0.0),
                        "end_time": getattr(c, "end_time", 0.0),
                        "hook_time": getattr(c, "hook_time", None),
                        "virality_score": getattr(c, "virality_score", 0),
                        "key_quotes": getattr(c, "key_quotes", []),
                        "title_suggestion": sanitize_first_person_title(getattr(c, "title_suggestion", ""), channel, lang=lang_code),
                        "caption_suggestion": getattr(c, "caption_suggestion", ""),
                        "hashtag_suggestion": getattr(c, "hashtag_suggestion", ""),
                    }
                    for c in raw_clips
                ],
            }

    if hasattr(resp_candidate, "text") and resp_candidate.text:
        return parse_lenient_json_analysis(resp_candidate.text, channel, lang_code)
    return None


def _serialize_heatmap_points(heatmap: Optional[list]) -> List[HeatmapPoint]:
    """Converts raw heatmap dictionaries into validated HeatmapPoint schema instances."""
    return [
        HeatmapPoint(
            start_time=float(pt.get("start_time", 0.0)),
            end_time=float(pt.get("end_time", 0.0)),
            value=float(pt.get("value", 0.0)),
        )
        for pt in (heatmap or [])
    ]


def _serialize_transcript_lines(enriched_transcript: list) -> List[TranscriptLine]:
    """Converts enriched transcript dicts into validated TranscriptLine schema instances."""
    return [
        TranscriptLine(
            start=float(line["start"]),
            end=float(line["end"]),
            text=line["text"],
            engagement=line.get("engagement"),
        )
        for line in enriched_transcript
    ]


def _build_gemini_gen_config_kwargs(model_name: str, include_thinking: bool = True) -> dict:
    """Builds safe GenerateContentConfig kwargs tailored to the Gemini model's limits."""
    model_lower = (model_name or "").lower()
    # Gemini 2.0/1.5 Flash reject max_output_tokens > 8192 with 400 INVALID_ARGUMENT.
    max_output_tokens = 8192 if any(v in model_lower for v in ("2.0", "1.5")) else 16384
    cfg = {
        "response_mime_type": "application/json",
        "response_schema": VideoAnalysis,
        "temperature": 0.2,
        "max_output_tokens": max_output_tokens,
    }
    if include_thinking and ("2.5" in model_lower or "thinking" in model_lower):
        cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return cfg


router = APIRouter(tags=["Analyze"])


@router.get("/api/health")
def health_check(refresh: bool = False):
    is_vercel = bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))
    keys = get_supadata_keys()
    proxy = get_proxy_url()
    has_gemini = bool(os.environ.get("GEMINI_API_KEY"))
    supadata_info = get_supadata_usage_data(force=refresh) if keys else {
        "total_keys": 0,
        "total_limit": 0,
        "total_used": 0,
        "total_remaining": 0,
        "usage_percent": 0.0,
        "active_keys": 0,
        "exhausted_keys": 0,
        "keys_detail": [],
        "status": "not_configured"
    }
    return {
        "status": "ok",
        "message": "OCYPUS CLIP PRO API is active",
        "is_vercel": is_vercel,
        "is_server": is_server_environment(),
        "allow_app_updates": is_update_allowed(),
        "proxy_configured": bool(proxy),
        "gemini_env_configured": has_gemini,
        "supadata_keys_count": len(keys),
        "supadata": supadata_info
    }


@router.get("/api/supadata-usage")
def supadata_usage_endpoint(refresh: bool = False):
    """Returns real-time usage and remaining credit quota across all configured Supadata API keys."""
    return get_supadata_usage_data(force=refresh)


class GeminiHealthStatusRequest(BaseModel):
    api_keys: List[str] = []


class GeminiHealthConfigRequest(BaseModel):
    daily_rest_mode: Optional[str] = None
    proven_models_only: Optional[bool] = None


class GeminiHealthResetRequest(BaseModel):
    api_key: Optional[str] = None
    reset_all: bool = False
    clear_models: bool = False


@router.post("/api/gemini-health/status")
def gemini_health_status_endpoint(req: GeminiHealthStatusRequest):
    """Returns persisted per-key rest countdowns, limit type (rpm/daily), and proven working models."""
    resolved = resolve_gemini_keys(api_keys=req.api_keys, env_fallback=False)
    return get_health_status_for_keys(resolved)


@router.post("/api/gemini-health/config")
def gemini_health_config_endpoint(req: GeminiHealthConfigRequest):
    """Persists daily rest duration policy and proven-models-only preference."""
    return update_persisted_config(
        daily_rest_mode=req.daily_rest_mode,
        proven_models_only=req.proven_models_only,
    )


@router.post("/api/gemini-health/reset")
def gemini_health_reset_endpoint(req: GeminiHealthResetRequest):
    """Manually clears cooldown/invalid lock for a specific Gemini API key or all keys."""
    return reset_key_health(
        api_key=req.api_key,
        reset_all=req.reset_all,
        clear_models=req.clear_models,
    )


@router.get("/api/models")
def list_available_models(
    api_key: str = "",
    x_gemini_api_key: Optional[str] = Header(None, alias="X-Gemini-API-Key"),
    x_gemini_api_keys: Optional[str] = Header(None, alias="X-Gemini-API-Keys"),
    authorization: Optional[str] = Header(None, alias="Authorization"),
):
    """Fetches list of available Gemini models using the user's API keys, prioritizing Flash models (newest first).
    Accepts keys securely via X-Gemini-API-Keys, X-Gemini-API-Key, Authorization Bearer, or api_key query fallback.
    """
    token_from_auth = authorization.replace("Bearer ", "").strip() if (authorization and authorization.startswith("Bearer ")) else None
    resolved = resolve_gemini_keys(
        api_keys=[x_gemini_api_keys] if x_gemini_api_keys else None,
        api_key=(x_gemini_api_key or token_from_auth or api_key or "").strip(),
        env_fallback=True,
    )
    models = list_available_gemini_models(api_keys=resolved)
    return {"models": models}


@router.get("/api/openrouter-models")
async def list_openrouter_models_endpoint(
    api_key: str = "",
    x_openrouter_api_key: Optional[str] = Header(None, alias="X-OpenRouter-API-Key"),
    authorization: Optional[str] = Header(None, alias="Authorization"),
):
    """Fetches list of available OpenRouter text-based LLM models.
    Accepts API key securely via X-OpenRouter-API-Key or Authorization Bearer header, with query parameter fallback.
    """
    token_from_auth = authorization.replace("Bearer ", "").strip() if (authorization and authorization.startswith("Bearer ")) else None
    effective_key = (x_openrouter_api_key or token_from_auth or api_key or "").strip()
    models = await fetch_openrouter_available_models(effective_key)
    return {"models": models}


@router.post("/api/analyze")
async def analyze_video(request: AnalyzeRequest):
    """Stream real-time progress via Server-Sent Events, then deliver the final result."""

    async def stream():
        api_provider = (request.api_provider or "gemini").lower().strip()
        is_manual = api_provider == "manual"
        gemini_keys = resolve_gemini_keys(api_keys=request.api_keys, api_key=request.api_key, env_fallback=True)
        openrouter_key = (request.openrouter_key or request.api_key or os.environ.get("OPENROUTER_API_KEY") or '').strip()
        is_mock = any(k.lower() == "mock" for k in gemini_keys) if api_provider == "gemini" else False

        if is_manual:
            pass
        elif api_provider == "openrouter":
            if not openrouter_key:
                yield _sse({"error": "OpenRouter API Key is required. Please enter it in AI Engine Settings.", "status": 400})
                return
        else:
            if not gemini_keys:
                yield _sse({"error": "Gemini API Key is required. Enter it in the web interface.", "status": 400})
                return

        # ── Step 1: Detect Source Type & Extract Metadata ───────────────────
        req_clean = request.url.strip()
        is_uploaded = False
        is_gdrive = is_google_drive_url(req_clean)
        uploaded_file_path: Optional[Path] = None
        channel = ""
        channel_avatar_url = ""
        channel_url = ""

        if is_gdrive:
            yield _sse({
                "step": 1,
                "step_progress": 10,
                "overall_progress": 5,
                "stage": "Connecting to Google Drive",
                "detail": "Resolving Google Drive sharing link & preparing download...",
                "message": "Connecting to Google Drive..."
            })
            loop = asyncio.get_running_loop()
            gdrive_queue: asyncio.Queue = asyncio.Queue()

            def gdrive_progress(stage: str, detail: str, step_pct: int = 30):
                loop.call_soon_threadsafe(gdrive_queue.put_nowait, {
                    "step": 1,
                    "step_progress": step_pct,
                    "overall_progress": min(22, 5 + int(step_pct * 0.17)),
                    "stage": stage,
                    "detail": detail,
                    "message": detail
                })

            try:
                task = asyncio.create_task(
                    asyncio.to_thread(download_google_drive_video, req_clean, gdrive_progress)
                )
                while not task.done():
                    try:
                        evt = await asyncio.wait_for(gdrive_queue.get(), timeout=0.2)
                        yield _sse(evt)
                    except asyncio.TimeoutError:
                        pass
                while not gdrive_queue.empty():
                    yield _sse(gdrive_queue.get_nowait())

                uploaded_file_path = await task
                is_uploaded = True
            except Exception as e:
                yield _sse({"error": f"Failed to fetch video from Google Drive: {str(e)}", "status": 400})
                return
        elif req_clean.startswith("upload_") or req_clean.startswith("/api/video/") or req_clean.startswith("file://") or os.path.exists(req_clean):
            is_uploaded = True
        elif (UPLOADS_DIR / os.path.basename(req_clean.split("?")[0])).exists():
            is_uploaded = True
        else:
            from backend.routers.media import _find_video_file_on_disk
            found_candidate = _find_video_file_on_disk(req_clean)
            if found_candidate and found_candidate.exists():
                is_uploaded = True
                uploaded_file_path = found_candidate

        if is_uploaded:
            if uploaded_file_path is None:
                from backend.routers.media import _find_video_file_on_disk
                found = _find_video_file_on_disk(req_clean)
                if found and found.exists():
                    uploaded_file_path = found
                elif os.path.exists(req_clean):
                    uploaded_file_path = Path(req_clean)
                elif (UPLOADS_DIR / os.path.basename(req_clean.split("?")[0])).exists():
                    uploaded_file_path = UPLOADS_DIR / os.path.basename(req_clean.split("?")[0])
                elif (TEMP_DIR / os.path.basename(req_clean.split("?")[0])).exists():
                    uploaded_file_path = TEMP_DIR / os.path.basename(req_clean.split("?")[0])
                else:
                    yield _sse({"error": "Uploaded video file not found on disk. Please upload again.", "status": 404})
                    return

            video_id = uploaded_file_path.stem
            canonical_url = req_clean if is_gdrive else f"/api/video/{uploaded_file_path.name}"
            video_url = f"/api/video/{uploaded_file_path.name}"
            source_type = "gdrive" if is_gdrive else "upload"

            yield _sse({
                "step": 1,
                "step_progress": 30,
                "overall_progress": 8,
                "stage": "Inspecting Video File",
                "detail": f"Reading streams & container metadata from {uploaded_file_path.name}...",
                "message": f"Inspecting video file: {uploaded_file_path.name}..."
            })

            try:
                metadata = await asyncio.to_thread(get_video_file_metadata, uploaded_file_path)
                title = metadata.get("title") or (uploaded_file_path.stem.replace("gdrive_", "GDrive: ") if is_gdrive else uploaded_file_path.stem)
                channel = "Google Drive" if is_gdrive else "Local Upload"
                duration = metadata.get("duration", 0.0)
                is_live = False
                live_status = "not_live"
                yield _sse({
                    "step": 1,
                    "step_progress": 100,
                    "overall_progress": 25,
                    "stage": "Video Verified",
                    "detail": f"Loaded video \"{title[:45]}\" ({int(duration)}s, {metadata.get('width')}x{metadata.get('height')})",
                    "message": f"Loaded video — \"{title[:45]}\" ({int(duration)}s)"
                })
            except Exception as e:
                yield _sse({"error": f"Failed to probe uploaded video metadata: {str(e)}", "status": 500})
                return

            logger.info(f"Local video loaded: title='{title}', duration={duration}s, path={uploaded_file_path}")

            # ── Step 2: Heatmap via acoustic energy ──────────────────────────
            yield _sse({
                "step": 2,
                "step_progress": 40,
                "overall_progress": 35,
                "stage": "Computing Acoustic Heatmap",
                "detail": "Analyzing audio energy envelope & speech intensity peaks...",
                "message": "Computing audio engagement curve..."
            })
            try:
                heatmap = await asyncio.to_thread(compute_audio_energy_heatmap, uploaded_file_path, duration)
                yield _sse({
                    "step": 2,
                    "step_progress": 100,
                    "overall_progress": 50,
                    "stage": "Acoustic Peaks Decoded",
                    "detail": f"Acoustic engagement heatmap parsed — {len(heatmap)} audience interest data points generated.",
                    "message": f"Acoustic energy heatmap loaded ({len(heatmap)} points)."
                })
            except Exception as e:
                logger.warning(f"Heatmap calculation error: {e}")
                heatmap = []
                yield _sse({
                    "step": 2,
                    "step_progress": 100,
                    "overall_progress": 50,
                    "stage": "Dialogue Fallback",
                    "detail": "Proceeding with full dialogue transcript analysis.",
                    "message": "Proceeding with speech transcription..."
                })

            # ── Step 3: Speech Recognition via Whisper AI ───────────────────
            expected_video_lang = None
            req_lang = (request.transcript_language or "").lower().strip()
            if req_lang in ("id", "in"):
                expected_video_lang = "id"
            elif req_lang == "en":
                expected_video_lang = "en"

            if request.subtitles:
                yield _sse({
                    "step": 3,
                    "step_progress": 30,
                    "overall_progress": 55,
                    "stage": "Parsing Subtitles",
                    "detail": "Parsing custom SRT/TXT subtitle timestamps...",
                    "message": "Parsing manual subtitles..."
                })
                try:
                    transcript_lines = parse_manual_subtitles(request.subtitles, duration)
                    if not transcript_lines:
                        raise Exception("Custom subtitles parsed into empty array.")
                    check_man = validate_transcript_language(transcript_lines, title=title)
                    if not is_manual and not check_man['is_supported']:
                        yield _sse({
                            "error": f"Bahasa subtitle tidak didukung: terdeteksi {check_man['name']}. Ocypus Clip Pro hanya memproses bahasa Indonesia dan Inggris.",
                            "status": 400
                        })
                        return
                    yield _sse({
                        "step": 3,
                        "step_progress": 100,
                        "overall_progress": 70,
                        "stage": "Subtitles Ready",
                        "detail": f"Custom subtitles parsed — {len(transcript_lines)} timestamped lines loaded ({check_man['name']}).",
                        "message": f"Custom subtitles parsed — {len(transcript_lines)} lines loaded successfully ({check_man['name']})."
                    })
                except Exception as e:
                    yield _sse({"error": f"Failed to parse manual subtitles: {str(e)}", "status": 400})
                    return
            elif is_manual:
                transcript_lines = []
                yield _sse({
                    "step": 3,
                    "step_progress": 100,
                    "overall_progress": 70,
                    "stage": "Manual Mode Ready",
                    "detail": "Manual mode — skipping full-video transcription (per-clip captions remain available in Studio).",
                    "message": "Manual mode — skipping full-video Whisper transcription."
                })
            else:
                loop = asyncio.get_running_loop()
                progress_queue = asyncio.Queue()

                def whisper_progress(stage: str, detail: str, step_pct: int = 30):
                    loop.call_soon_threadsafe(progress_queue.put_nowait, {
                        "step": 3,
                        "step_progress": step_pct,
                        "overall_progress": min(68, 50 + int(step_pct * 0.2)),
                        "stage": stage,
                        "detail": detail,
                        "message": detail
                    })

                yield _sse({
                    "step": 3,
                    "step_progress": 25,
                    "overall_progress": 55,
                    "stage": "Transcribing with Whisper",
                    "detail": "Running OpenAI Whisper neural speech model on video audio track...",
                    "message": "Transcribing video dialogue with Whisper AI..."
                })

                try:
                    task = asyncio.create_task(
                        asyncio.to_thread(transcribe_local_video_file, uploaded_file_path, whisper_progress, expected_video_lang)
                    )
                    try:
                        while not task.done():
                            try:
                                evt = await asyncio.wait_for(progress_queue.get(), timeout=0.2)
                                yield _sse(evt)
                            except asyncio.TimeoutError:
                                pass

                        while not progress_queue.empty():
                            yield _sse(progress_queue.get_nowait())

                        transcript_lines = await task
                    finally:
                        if task and not task.done():
                            task.cancel()
                        elif task and not task.cancelled():
                            try:
                                task.exception()
                            except (asyncio.CancelledError, Exception):
                                pass
                    if not transcript_lines:
                        if is_mock:
                            transcript_lines = [
                                {"text": "Hello and welcome to this video.",            "start":  0.0, "duration": 3.0},
                                {"text": "Today we are looking at how this app works.",  "start":  3.0, "duration": 4.0},
                                {"text": "It finds viral hotspots and highlights them.",  "start":  7.0, "duration": 4.0},
                                {"text": "This works locally on any uploaded file.",     "start": 11.0, "duration": 3.0},
                            ]
                        else:
                            yield _sse({
                                "error": "No spoken words were detected in this video file. Ensure the video contains clear audible speech.",
                                "status": 400
                            })
                            return

                    check_up = validate_transcript_language(transcript_lines, title=title)
                    if not check_up['is_supported']:
                        yield _sse({
                            "error": (
                                f"Video ini terdeteksi menggunakan percakapan dalam bahasa {check_up['name']}. "
                                "Ocypus Clip Pro difokuskan khusus untuk video dalam Bahasa Indonesia dan Bahasa Inggris saja."
                            ),
                            "status": 400
                        })
                        return

                    yield _sse({
                        "step": 3,
                        "step_progress": 100,
                        "overall_progress": 70,
                        "stage": "Dialogue Transcribed",
                        "detail": f"Whisper speech-to-text complete ({check_up['name']}) — {len(transcript_lines)} timestamped dialogue sentences ready.",
                        "message": f"Whisper transcribed {len(transcript_lines)} dialogue segments successfully ({check_up['name']})."
                    })
                except Exception as e:
                    if is_mock:
                        transcript_lines = [
                            {"text": "Sample speech from uploaded mock video.", "start": 0.0, "duration": 4.0},
                            {"text": "Highlighting viral moments automatically.", "start": 4.0, "duration": 5.0}
                        ]
                    else:
                        yield _sse({"error": f"Whisper transcription failed: {str(e)}", "status": 500})
                        return

        elif is_twitch_url(req_clean):
            # ── Twitch extraction path ──────────────────────────────────────
            source_type = "twitch"
            video_url = None
            tw_info = extract_twitch_info(req_clean)
            if not tw_info:
                yield _sse({"error": "Invalid Twitch URL. Please provide a valid Twitch VOD (e.g. https://www.twitch.tv/videos/12345678) or Clip link.", "status": 400})
                return
            
            canonical_url = get_twitch_canonical_url(tw_info)
            video_id = f"twitch_{tw_info['id']}" if tw_info["type"] == "vod" else f"twitch_clip_{tw_info['id']}"

            yield _sse({
                "step": 1,
                "step_progress": 30,
                "overall_progress": 8,
                "stage": "Connecting to Twitch",
                "detail": f"Connecting to Twitch & fetching {'VOD' if tw_info['type'] == 'vod' else 'Clip'} metadata...",
                "message": "Connecting to Twitch — fetching video title and duration..."
            })

            try:
                metadata = await asyncio.to_thread(fetch_video_metadata, canonical_url, request.proxy, request.cookies)
                title    = metadata["title"]
                channel  = metadata.get("channel", "Twitch Streamer")
                duration = metadata["duration"]
                heatmap  = metadata.get("heatmap") or []
                is_live  = metadata.get("is_live", False)
                live_status = metadata.get("live_status", "not_live")
                
                yield _sse({
                    "step": 1,
                    "step_progress": 100,
                    "overall_progress": 25,
                    "stage": "Twitch Video Verified",
                    "detail": f"Loaded metadata for \"{title[:45]}\" ({int(duration)}s)",
                    "message": f"Connected to Twitch — \"{title[:45]}\" ({int(duration)}s)"
                })
            except Exception as e:
                msg = e.detail if isinstance(e, HTTPException) else str(e)
                yield _sse({"error": f"Failed to fetch Twitch video details: {msg}", "status": 500})
                return

            logger.info(f"Twitch metadata fetched: title='{title}', duration={duration}s, heatmap_pts={len(heatmap)}")

            # ── Step 2: Heatmap ──────────────────────────────────────────────
            yield _sse({
                "step": 2,
                "step_progress": 100,
                "overall_progress": 50,
                "stage": "Dialogue Fallback",
                "detail": "No native replay telemetry for Twitch — relying on Whisper AI dialogue & audio peak analysis.",
                "message": "No replay telemetry for Twitch — analyzing transcript content..."
            })

            # ── Step 3: Transcription (Whisper AI or Manual) ────────────────
            if request.subtitles:
                yield _sse({
                    "step": 3,
                    "step_progress": 30,
                    "overall_progress": 55,
                    "stage": "Parsing Subtitles",
                    "detail": "Parsing custom SRT/TXT subtitle timestamps...",
                    "message": "Parsing manual subtitles..."
                })
                try:
                    transcript_lines = parse_manual_subtitles(request.subtitles, duration)
                    if not transcript_lines:
                        raise Exception("Custom subtitles parsed into empty array.")
                    check_man = validate_transcript_language(transcript_lines, expected_video_lang=None, title=title)
                    if not is_manual and not check_man['is_supported']:
                        yield _sse({
                            "error": f"Bahasa subtitle tidak didukung: terdeteksi {check_man['name']}. Ocypus Clip Pro hanya memproses bahasa Indonesia dan Inggris.",
                            "status": 400
                        })
                        return
                    yield _sse({
                        "step": 3,
                        "step_progress": 100,
                        "overall_progress": 70,
                        "stage": "Subtitles Ready",
                        "detail": f"Custom subtitles parsed — {len(transcript_lines)} timestamped lines loaded ({check_man['name']}).",
                        "message": f"Custom subtitles parsed — {len(transcript_lines)} lines loaded successfully ({check_man['name']})."
                    })
                except Exception as e:
                    yield _sse({"error": f"Failed to parse manual subtitles: {str(e)}", "status": 400})
                    return
            else:
                loop = asyncio.get_running_loop()
                whisper_audio_queue = asyncio.Queue()
                def audio_dl_progress(stage: str, detail: str, step_pct: int = 40):
                    loop.call_soon_threadsafe(whisper_audio_queue.put_nowait, {
                        "step": 3,
                        "step_progress": step_pct,
                        "overall_progress": min(62, 54 + int(step_pct * 0.12)),
                        "stage": stage,
                        "detail": detail,
                        "message": detail
                    })

                yield _sse({
                    "step": 3,
                    "step_progress": 25,
                    "overall_progress": 55,
                    "stage": "Downloading Audio Track",
                    "detail": "Downloading Twitch audio stream for Whisper speech transcription...",
                    "message": "Downloading Twitch audio stream..."
                })

                audio_path = None
                try:
                    audio_dl_task = asyncio.create_task(
                        asyncio.to_thread(download_youtube_audio_file, video_id, None, request.proxy, request.cookies, audio_dl_progress)
                    )
                    while not audio_dl_task.done():
                        try:
                            evt = await asyncio.wait_for(whisper_audio_queue.get(), timeout=0.2)
                            yield _sse(evt)
                        except asyncio.TimeoutError:
                            pass
                    while not whisper_audio_queue.empty():
                        yield _sse(whisper_audio_queue.get_nowait())

                    audio_path = await audio_dl_task
                except Exception as dl_err:
                    logger.warning(f"Twitch audio download for Whisper failed: {dl_err}")

                if not audio_path or not Path(audio_path).exists():
                    if is_manual:
                        heatmap = heatmap or []
                        transcript_lines = []
                        yield _sse({
                            "step": 3,
                            "step_progress": 100,
                            "overall_progress": 70,
                            "stage": "Manual Mode Ready",
                            "detail": "Manual mode — Twitch player is ready without audio transcription.",
                            "message": "Manual mode — Twitch player ready."
                        })
                    else:
                        yield _sse({"error": "Failed to download Twitch audio track for transcription. Please check the URL or try again.", "status": 500})
                        return
                else:
                    # Compute acoustic energy heatmap from the audio track
                    try:
                        heatmap = await asyncio.to_thread(compute_audio_energy_heatmap, audio_path, duration)
                    except Exception as e:
                        logger.warning(f"Twitch acoustic heatmap error: {e}")
                        heatmap = []

                    if is_manual:
                        transcript_lines = []
                        yield _sse({
                            "step": 3,
                            "step_progress": 100,
                            "overall_progress": 70,
                            "stage": "Manual Mode Ready",
                            "detail": "Manual mode — Twitch acoustic heatmap ready without full-video transcription.",
                            "message": "Manual mode — Twitch player and acoustic heatmap ready."
                        })
                    else:
                        yield _sse({
                            "step": 3,
                            "step_progress": 60,
                            "overall_progress": 60,
                            "stage": "Transcribing with Whisper",
                            "detail": "Running OpenAI Whisper neural speech model on Twitch audio track...",
                            "message": "Transcribing dialogue with Whisper AI..."
                        })

                        whisper_trans_queue = asyncio.Queue()
                        def whisper_trans_progress(stage: str, detail: str, step_pct: int = 50):
                            loop.call_soon_threadsafe(whisper_trans_queue.put_nowait, {
                                "step": 3,
                                "step_progress": step_pct,
                                "overall_progress": min(68, 58 + int(step_pct * 0.12)),
                                "stage": stage,
                                "detail": detail,
                                "message": detail
                            })

                        expected_video_lang = None
                        req_lang = (request.transcript_language or "").lower().strip()
                        if req_lang in ("id", "in"):
                            expected_video_lang = "id"
                        elif req_lang == "en":
                            expected_video_lang = "en"

                        try:
                            w_task = asyncio.create_task(
                                asyncio.to_thread(transcribe_local_video_file, audio_path, whisper_trans_progress, expected_video_lang)
                            )
                            while not w_task.done():
                                try:
                                    evt = await asyncio.wait_for(whisper_trans_queue.get(), timeout=0.2)
                                    yield _sse(evt)
                                except asyncio.TimeoutError:
                                    pass
                            while not whisper_trans_queue.empty():
                                yield _sse(whisper_trans_queue.get_nowait())

                            transcript_lines = await w_task
                        except Exception as e:
                            yield _sse({"error": f"Whisper speech transcription failed: {str(e)}", "status": 500})
                            return

                        if not transcript_lines:
                            yield _sse({"error": "No spoken dialogue detected in this Twitch video by Whisper AI.", "status": 400})
                            return

                        yield _sse({
                            "step": 3,
                            "step_progress": 100,
                            "overall_progress": 70,
                            "stage": "Subtitles Ready",
                            "detail": f"Subtitles generated by Whisper AI — {len(transcript_lines)} dialogue sentences with timestamps ready.",
                            "message": f"Whisper AI speech transcription complete — {len(transcript_lines)} lines parsed."
                        })

        else:
            # ── YouTube extraction path ──────────────────────────────────────
            source_type = "youtube"
            video_url = None
            video_id = extract_video_id(request.url)
            if not video_id:
                if not is_mock:
                    yield _sse({"error": "Invalid YouTube URL or file reference. Please check and try again.", "status": 400})
                    return
                video_id = "dQw4w9WgXcQ"

            canonical_url = f"https://www.youtube.com/watch?v={video_id}"

            yield _sse({
                "step": 1,
                "step_progress": 30,
                "overall_progress": 8,
                "stage": "Connecting to YouTube",
                "detail": "Connecting to YouTube & fetching video metadata...",
                "message": "Connecting to YouTube — fetching video title and duration..."
            })

            channel = ""
            expected_video_lang = None
            req_lang = (request.transcript_language or "").lower().strip()
            if req_lang in ("id", "in"):
                expected_video_lang = "id"
            elif req_lang == "en":
                expected_video_lang = "en"

            try:
                metadata = await asyncio.to_thread(fetch_video_metadata, canonical_url, request.proxy, request.cookies)
                title    = metadata["title"]
                channel  = metadata.get("channel", "")
                channel_avatar_url = metadata.get("channel_avatar_url", "")
                channel_url = metadata.get("channel_url", "")
                duration = metadata["duration"]
                heatmap  = metadata.get("heatmap") or []
                is_live  = metadata.get("is_live", False)
                live_status = metadata.get("live_status", "not_live")
                
                # If transcript_language was not explicitly provided by request, infer from metadata
                if not expected_video_lang:
                    audio_lang_raw = (metadata.get("audio_language") or "").lower().strip()
                    if audio_lang_raw in ("id", "in"):
                        expected_video_lang = "id"
                    elif audio_lang_raw == "en":
                        expected_video_lang = "en"
                yield _sse({
                    "step": 1,
                    "step_progress": 100,
                    "overall_progress": 25,
                    "stage": "Video Verified",
                    "detail": f"Loaded metadata for \"{title[:45]}\" ({int(duration)}s)",
                    "message": f"Connected — \"{title[:45]}\" ({int(duration)}s)"
                })
            except Exception as e:
                if is_mock:
                    title = "Mock YouTube Video"
                    channel = "Ocypus Clip Pro"
                    duration = 212.0
                    heatmap = []
                    is_live = False
                    live_status = "not_live"
                    yield _sse({
                        "step": 1,
                        "step_progress": 100,
                        "overall_progress": 25,
                        "stage": "Video Verified",
                        "detail": "Loaded mock video metadata (212s)",
                        "message": "Mock video metadata loaded"
                    })
                else:
                    msg = e.detail if isinstance(e, HTTPException) else str(e)
                    yield _sse({"error": f"Failed to fetch video details: {msg}", "status": 500})
                    return

            logger.info(f"Metadata fetched: title='{title}', duration={duration}s, heatmap_pts={len(heatmap)}")

            # ── Step 2: Heatmap ──────────────────────────────────────────────────
            yield _sse({
                "step": 2,
                "step_progress": 40,
                "overall_progress": 35,
                "stage": "Scraping Retention",
                "detail": "Extracting viewer replay telemetry and retention curve...",
                "message": "Scraping player viewer retention curve..."
            })
            if heatmap:
                yield _sse({
                    "step": 2,
                    "step_progress": 100,
                    "overall_progress": 50,
                    "stage": "Retention Decoded",
                    "detail": f"Viewer retention heatmap loaded — {len(heatmap)} audience interest data points parsed.",
                    "message": f"Viewer retention heatmap loaded — {len(heatmap)} data points scraped."
                })
            else:
                yield _sse({
                    "step": 2,
                    "step_progress": 100,
                    "overall_progress": 50,
                    "stage": "Dialogue Fallback",
                    "detail": "No heatmap curve available — relying on full transcript dialogue analysis.",
                    "message": "No heatmap available for this video — will rely on transcript content analysis."
                })

            # ── Step 3: Transcript ───────────────────────────────────────────────
            if request.subtitles:
                yield _sse({
                    "step": 3,
                    "step_progress": 30,
                    "overall_progress": 55,
                    "stage": "Parsing Subtitles",
                    "detail": "Parsing custom SRT/TXT subtitle timestamps...",
                    "message": "Parsing manual subtitles..."
                })
                try:
                    transcript_lines = parse_manual_subtitles(request.subtitles, duration)
                    if not transcript_lines:
                        raise Exception("Custom subtitles parsed into empty array.")
                    check_man = validate_transcript_language(transcript_lines, expected_video_lang=None, title=title)
                    if not is_manual and not check_man['is_supported']:
                        yield _sse({
                            "error": f"Bahasa subtitle tidak didukung: terdeteksi {check_man['name']}. Ocypus Clip Pro hanya memproses bahasa Indonesia dan Inggris.",
                            "status": 400
                        })
                        return
                    if not is_manual and check_man['mismatch_detected']:
                        yield _sse({
                            "error": check_man['error_message'],
                            "status": 400
                        })
                        return

                    yield _sse({
                        "step": 3,
                        "step_progress": 100,
                        "overall_progress": 70,
                        "stage": "Subtitles Ready",
                        "detail": f"Custom subtitles parsed — {len(transcript_lines)} timestamped lines loaded ({check_man['name']}).",
                        "message": f"Custom subtitles parsed — {len(transcript_lines)} lines loaded successfully ({check_man['name']})."
                    })
                except Exception as e:
                    yield _sse({"error": f"Failed to parse manual subtitles: {str(e)}", "status": 400})
                    return
            else:
                loop = asyncio.get_running_loop()
                progress_queue = asyncio.Queue()

                def progress_callback(stage: str, detail: str, step_pct: int = 30):
                    loop.call_soon_threadsafe(progress_queue.put_nowait, {
                        "step": 3,
                        "step_progress": step_pct,
                        "overall_progress": min(68, 50 + int(step_pct * 0.2)),
                        "stage": stage,
                        "detail": detail,
                        "message": detail
                    })

                # Initial stage event
                yield _sse({
                    "step": 3,
                    "step_progress": 25,
                    "overall_progress": 55,
                    "stage": "Fetching Subtitles",
                    "detail": "Initializing multi-tier subtitle extraction pipeline...",
                    "message": "Initializing multi-tier subtitle extraction pipeline..."
                })

                try:
                    task = asyncio.create_task(
                        asyncio.to_thread(fetch_transcript, video_id, request.proxy, progress_callback, request.cookies, expected_video_lang)
                    )

                    while not task.done():
                        try:
                            evt = await asyncio.wait_for(progress_queue.get(), timeout=0.2)
                            yield _sse(evt)
                        except asyncio.TimeoutError:
                            pass

                    while not progress_queue.empty():
                        yield _sse(progress_queue.get_nowait())

                    transcript_lines = await task
                    # Validate that fetched transcript is strictly ID or EN and matches authentic spoken audio
                    val = validate_transcript_language(transcript_lines, expected_video_lang=expected_video_lang, title=title)
                    if not is_manual and (not val['is_supported'] or val['mismatch_detected']):
                        logger.warning(f"Fetched YouTube transcript rejected by language validator: {val.get('error_message')}. Discarding to trigger Whisper AI fallback...")
                        transcript_lines = []
                        raise Exception(f"Transcript language validation rejected: {val.get('error_message')}")

                    yield _sse({
                        "step": 3,
                        "step_progress": 100,
                        "overall_progress": 70,
                        "stage": "Subtitles Ready",
                        "detail": f"Subtitles loaded ({val['name']}) — {len(transcript_lines)} dialogue sentences with timestamps ready.",
                        "message": f"Subtitles loaded ({val['name']}) — {len(transcript_lines)} lines parsed successfully."
                    })
                except Exception as e:
                    if is_mock:
                        transcript_lines = [
                            {"text": "Hello and welcome to this video.",            "start":  0.0, "duration": 3.0},
                            {"text": "Today we are looking at how this app works.",  "start":  3.0, "duration": 4.0},
                            {"text": "It finds viral hotspots and highlights them.",  "start":  7.0, "duration": 4.0},
                            {"text": "Most people think it's magic.",               "start": 11.0, "duration": 3.0},
                            {"text": "But it uses YouTube player heatmaps.",         "start": 14.0, "duration": 4.0},
                            {"text": "And processes them with Gemini AI models.",    "start": 18.0, "duration": 4.0},
                            {"text": "This is changing how editors crop videos.",    "start": 22.0, "duration": 5.0},
                            {"text": "If you want to grow on TikTok, try it.",      "start": 27.0, "duration": 5.0},
                            {"text": "We will explore the code next.",               "start": 32.0, "duration": 3.0},
                        ]
                        yield _sse({
                            "step": 3,
                            "step_progress": 100,
                            "overall_progress": 70,
                            "stage": "Subtitles Ready",
                            "detail": "Mock mode — 9 sample dialogue lines loaded.",
                            "message": "Mock mode — using sample transcript."
                        })
                    elif is_manual:
                        logger.info(f"Direct YouTube subtitles unavailable for {video_id} in Manual Mode — continuing without blocking.")
                        transcript_lines = []
                        yield _sse({
                            "step": 3,
                            "step_progress": 100,
                            "overall_progress": 70,
                            "stage": "Manual Mode Ready",
                            "detail": "Subtitles unavailable for this video — retention heatmap and player remain ready for manual clipping.",
                            "message": "Subtitles unavailable — continuing in Manual Mode."
                        })
                    elif is_live or live_status in ('is_live', 'is_upcoming', 'post_live'):
                        yield _sse({
                            "error": (
                                "No subtitles could be retrieved because this video is currently live, "
                                "upcoming, or recently completed (post-live processing). Subtitles are only "
                                "available once the live stream ends and YouTube finishes processing the video. "
                                "You can upload custom subtitles manually to analyze this video."
                            ),
                            "status": 400
                        })
                        return
                    else:
                        # ── Automatic Whisper AI Neural Speech Recognition Fallback ───
                        logger.info(f"Direct subtitles unavailable for {video_id}. Attempting automatic Whisper AI speech transcription fallback...")
                        yield _sse({
                            "step": 3,
                            "step_progress": 35,
                            "overall_progress": 56,
                            "stage": "AI Speech Fallback",
                            "detail": "Direct YouTube subtitles restricted (Bot check / No CC). Downloading audio track & transcribing with Whisper AI...",
                            "message": "Direct subtitles restricted — downloading audio & running Whisper AI..."
                        })

                        audio_path = None
                        try:
                            whisper_audio_queue = asyncio.Queue()
                            def audio_dl_progress(stage: str, detail: str, step_pct: int = 40):
                                loop.call_soon_threadsafe(whisper_audio_queue.put_nowait, {
                                    "step": 3,
                                    "step_progress": step_pct,
                                    "overall_progress": min(62, 54 + int(step_pct * 0.12)),
                                    "stage": stage,
                                    "detail": detail,
                                    "message": detail
                                })

                            audio_dl_task = asyncio.create_task(
                                asyncio.to_thread(download_youtube_audio_file, video_id, None, request.proxy, request.cookies, audio_dl_progress)
                            )
                            while not audio_dl_task.done():
                                try:
                                    evt = await asyncio.wait_for(whisper_audio_queue.get(), timeout=0.2)
                                    yield _sse(evt)
                                except asyncio.TimeoutError:
                                    pass
                            while not whisper_audio_queue.empty():
                                yield _sse(whisper_audio_queue.get_nowait())

                            audio_path = await audio_dl_task
                        except Exception as dl_err:
                            logger.warning(f"Audio download for Whisper failed: {dl_err}")

                        if audio_path and Path(audio_path).exists():
                            yield _sse({
                                "step": 3,
                                "step_progress": 60,
                                "overall_progress": 60,
                                "stage": "Transcribing with Whisper",
                                "detail": "Running OpenAI Whisper neural speech model on video audio track...",
                                "message": "Transcribing dialogue with Whisper AI..."
                            })

                            whisper_trans_queue = asyncio.Queue()
                            def whisper_trans_progress(stage: str, detail: str, step_pct: int = 50):
                                loop.call_soon_threadsafe(whisper_trans_queue.put_nowait, {
                                    "step": 3,
                                    "step_progress": step_pct,
                                    "overall_progress": min(68, 58 + int(step_pct * 0.12)),
                                    "stage": stage,
                                    "detail": detail,
                                    "message": detail
                                })

                            try:
                                w_task = asyncio.create_task(
                                    asyncio.to_thread(transcribe_local_video_file, audio_path, whisper_trans_progress, expected_video_lang)
                                )
                                try:
                                    while not w_task.done():
                                        try:
                                            evt = await asyncio.wait_for(whisper_trans_queue.get(), timeout=0.2)
                                            yield _sse(evt)
                                        except asyncio.TimeoutError:
                                            pass
                                    while not whisper_trans_queue.empty():
                                        yield _sse(whisper_trans_queue.get_nowait())

                                    transcript_lines = await w_task
                                finally:
                                    if w_task and not w_task.done():
                                        w_task.cancel()
                                    elif w_task and not w_task.cancelled():
                                        try:
                                            w_task.exception()
                                        except (asyncio.CancelledError, Exception):
                                            pass
                            except Exception as w_err:
                                logger.warning(f"Whisper transcription failed: {w_err}")
                                transcript_lines = []

                            if transcript_lines:
                                w_check = validate_transcript_language(transcript_lines, expected_video_lang=expected_video_lang, title=title)
                                if not w_check['is_supported']:
                                    yield _sse({
                                        "error": (
                                            f"Audio video ini terdeteksi menggunakan percakapan dalam bahasa {w_check['name']}. "
                                            "Ocypus Clip Pro difokuskan khusus untuk video dalam Bahasa Indonesia dan Bahasa Inggris saja."
                                        ),
                                        "status": 400
                                    })
                                    return

                                if duration <= 0.0:
                                    try:
                                        audio_meta = await asyncio.to_thread(get_video_file_metadata, audio_path)
                                        duration = float(audio_meta.get("duration") or 0.0)
                                    except Exception:
                                        pass
                                    if duration <= 0.0 and transcript_lines:
                                        last = transcript_lines[-1]
                                        duration = float(last.get("start", 0.0) + last.get("duration", 0.0))

                                if (not heatmap or len(heatmap) == 0) and duration > 0.0:
                                    try:
                                        heatmap = await asyncio.to_thread(compute_audio_energy_heatmap, audio_path, duration)
                                    except Exception as hm_err:
                                        logger.warning(f"Heatmap calculation from audio failed: {hm_err}")

                                yield _sse({
                                    "step": 3,
                                    "step_progress": 100,
                                    "overall_progress": 70,
                                    "stage": "Subtitles Ready",
                                    "detail": f"Whisper speech-to-text complete ({w_check['name']}) — {len(transcript_lines)} dialogue sentences with timestamps ready.",
                                    "message": f"Whisper transcribed {len(transcript_lines)} lines parsed successfully ({w_check['name']})."
                                })
                            elif heatmap and len(heatmap) > 0 and duration > 0:
                                logger.info(f"Subtitles/Whisper empty for {video_id}, falling back to Heatmap retention peaks...")
                                yield _sse({
                                    "step": 3,
                                    "step_progress": 100,
                                    "overall_progress": 70,
                                    "stage": "Heatmap Fallback",
                                    "detail": "Subtitel dibatasi server. Menggunakan data Heatmap retensi penonton YouTube untuk menemukan momen terbaik...",
                                    "message": "Subtitel tidak tersedia — beralih ke analisis Heatmap tayangan ulang."
                                })
                                transcript_lines = _build_heatmap_fallback_lines(heatmap)
                            else:
                                msg = e.detail if isinstance(e, HTTPException) else str(e)
                                yield _sse({"error": f"Speech transcription failed: {msg}", "status": 400})
                                return
                        elif heatmap and len(heatmap) > 0 and duration > 0:
                            logger.info(f"Subtitles/audio blocked for {video_id}, falling back to Heatmap retention peaks...")
                            yield _sse({
                                "step": 3,
                                "step_progress": 100,
                                "overall_progress": 70,
                                "stage": "Heatmap Fallback",
                                "detail": "Subtitel dibatasi server. Menggunakan data Heatmap retensi penonton YouTube untuk menemukan momen terbaik...",
                                "message": "Subtitel tidak tersedia — beralih ke analisis Heatmap tayangan ulang."
                            })
                            transcript_lines = _build_heatmap_fallback_lines(heatmap)
                        else:
                            msg = e.detail if isinstance(e, HTTPException) else str(e)
                            yield _sse({"error": msg, "status": 400})
                            return

        # Estimate duration from transcript if missing
        if duration == 0.0 and transcript_lines:
            last = transcript_lines[-1]
            duration = last.get("start", 0.0) + last.get("duration", 0.0)

        # Slice transcript based on custom search range if provided
        start_bound = 0.0
        end_bound = duration
        if request.range_start is not None or request.range_end is not None:
            start_bound = request.range_start if request.range_start is not None else 0.0
            end_bound = request.range_end if request.range_end is not None else duration

            if start_bound < 0.0:
                start_bound = 0.0
            if end_bound > duration:
                end_bound = duration

            if start_bound >= end_bound:
                yield _sse({"error": "Invalid search range: start time must be less than end time.", "status": 400})
                return

            filtered_lines = []
            for line in transcript_lines:
                ls = line.get("start", 0.0)
                le = ls + line.get("duration", 0.0)
                if max(ls, start_bound) < min(le, end_bound):
                    filtered_lines.append(line)
            
            transcript_lines = filtered_lines
            if not transcript_lines and not is_manual:
                yield _sse({"error": f"No subtitles found in the specified range {start_bound}s to {end_bound}s.", "status": 400})
                return
            
            if not is_manual:
                duration = end_bound - start_bound
                logger.info(f"Filtered transcript to custom range: {start_bound}s to {end_bound}s (duration: {duration}s)")

        # Enrich transcript with heatmap engagement scores
        enriched_transcript = []
        for line in transcript_lines:
            ls   = line.get("start", 0.0)
            ld   = line.get("duration", 0.0)
            le   = ls + ld
            score = get_average_heatmap_value(ls, le, heatmap)
            enriched_transcript.append({
                "start":      round(ls, 2),
                "end":        round(le, 2),
                "text":       line.get("text", ""),
                "engagement": round(score, 3)
            })

        # ── Mock short-circuit ───────────────────────────────────────────────
        if is_mock:
            mock_stages = [
                ("Context Assembly", "Aligning 9 transcript dialogue lines with retention telemetry...", 30, 78),
                ("Viral Hook & Curiosity Detection", "Scanning transcript dialogue for viral hooks & curiosity gaps...", 65, 88),
                ("Virality Scoring & Selection", "Calculating virality coefficients and formatting clip candidates...", 92, 95),
            ]
            for s_name, s_detail, s_prog, o_prog in mock_stages:
                yield _sse({
                    "step": 4,
                    "step_progress": s_prog,
                    "overall_progress": o_prog,
                    "stage": s_name,
                    "detail": s_detail,
                    "model": "gemini-2.5-flash (Mock)",
                    "message": f"Mock AI ({s_name}): {s_detail}"
                })
                await asyncio.sleep(0.7)

            mock_clips = [
                ViralClip(title="Finding hotspots using heatmaps",  start_time=11.0, end_time=22.0, hook_time=14.0, virality_score=95,
                          key_quotes=["Uses YouTube player heatmaps.", "Processes using Gemini AI."],
                          transcript="Most people think it's magic. But it uses YouTube player heatmaps.",
                          title_suggestion="Unlock Video Virality Secrets",
                          caption_suggestion="Stop guessing what works! Here's how to use heatmaps to find viral hotspots in seconds. 🔥",
                          hashtag_suggestion="#viralclips #videoediting #heatmaps #aitools"),
                ViralClip(title="Grow on TikTok or Reels",          start_time=22.0, end_time=32.0, hook_time=27.0, virality_score=88,
                          key_quotes=["Changing how editors crop videos.", "If you want to grow on TikTok, try it."],
                          transcript="This is changing how editors crop videos. If you want to grow on TikTok, try it.",
                          title_suggestion="The Ultimate TikTok Growth Hack",
                          caption_suggestion="Want to scale your TikTok views? This tool will revolutionize your workflow. 🚀",
                          hashtag_suggestion="#tiktokgrowth #reels #shorts #editingtips"),
                ViralClip(title="Introductory overview of the tool", start_time=0.0,  end_time=11.0, hook_time=3.0, virality_score=72,
                          key_quotes=["Hello and welcome.", "Finds viral hotspots."],
                          transcript="Hello and welcome. It finds viral hotspots and highlights them.",
                          title_suggestion="Meet Ocypus Clip Pro AI",
                          caption_suggestion="Say hello to your new AI co-editor. Find the absolute best parts of any video instantly.",
                          hashtag_suggestion="#ocypusclippro #aiediting #growthmindset"),
            ]
            mock_heatmap = [
                HeatmapPoint(start_time=i*10.0, end_time=(i+1)*10.0,
                             value=0.2 + (0.6 if i in [2,5,8,12,16] else 0.1))
                for i in range(20)
            ] if not heatmap else [
                HeatmapPoint(start_time=float(pt.get('start_time',0.0)),
                             end_time=float(pt.get('end_time',0.0)),
                             value=float(pt.get('value',0.0)))
                for pt in heatmap
            ]
            result = AnalyzeResponse(
                video_id=video_id, title=title, channel=channel, duration=duration or 200.0,
                heatmap=mock_heatmap,
                summary="Mock analysis: this video explains how OCYPUS CLIP PRO works. #aitools #videoediting #productivity",
                clips=mock_clips,
                model="Mock Gemini"
            )
            yield _sse({
                "step": 4,
                "step_progress": 100,
                "overall_progress": 100,
                "stage": "Analysis Complete",
                "detail": "Generated 3 viral clip candidates successfully.",
                "done": True,
                "result": result.model_dump()
            })
            return

        # ── Manual Mode (No AI API Key) short-circuit ────────────────────────
        if is_manual:
            yield _sse({
                "step": 4,
                "step_progress": 100,
                "overall_progress": 100,
                "stage": "Manual Mode Ready",
                "detail": "Video, viewer retention heatmap, and player loaded — ready for manual clip creation.",
                "model": "Manual Mode (No AI)",
                "message": "Manual Mode ready — create custom or heatmap-guided clips directly."
            })
            final_result = AnalyzeResponse(
                video_id=video_id,
                title=title,
                channel=channel,
                channel_avatar_url=channel_avatar_url,
                channel_url=channel_url,
                duration=duration,
                heatmap=_serialize_heatmap_points(heatmap),
                summary="Mode Manual aktif (tanpa API Key AI). Gunakan grafik retensi penonton atau pemutar video di sebelah kiri untuk memilih detik dan menyusun klip Anda sendiri.",
                clips=[],
                transcript=_serialize_transcript_lines(enriched_transcript),
                model="Manual Mode (No AI)",
                used_key_index=None,
                video_url=video_url,
                source_type=source_type
            )
            yield _sse({"done": True, "result": final_result.model_dump()})
            return

        is_long_video = duration > 3600
        is_auto_clip_count = False
        target_count_num = None
        if request.target_clip_count is not None:
            if isinstance(request.target_clip_count, str) and request.target_clip_count.lower() == 'auto':
                is_auto_clip_count = True
            else:
                try:
                    target_count_num = int(request.target_clip_count)
                    if target_count_num <= 0:
                        is_auto_clip_count = True
                except (ValueError, TypeError):
                    is_auto_clip_count = True
        else:
            is_auto_clip_count = True

        if not is_auto_clip_count and target_count_num:
            N = target_count_num
            if N <= 5:
                min_clips = max(1, N - 1)
                max_clips = N + 2
            elif N <= 10:
                min_clips = max(1, N - 2)
                max_clips = N + 3
            else:
                min_clips = max(1, N - 5)
                max_clips = N + 5
            clip_range = f"{min_clips}-{max_clips}"
            clip_count_instruction = (
                f"TARGET CLIP COUNT: Approximately {clip_range} clips. "
                f"Identify the highest-quality, most viral segments within this range."
            )
        else:
            if duration <= 300:
                auto_clip_target = "3-5"
            elif duration <= 900:
                auto_clip_target = "5-10"
            elif duration <= 1800:
                auto_clip_target = "8-15"
            elif duration <= 3600:
                auto_clip_target = "10-20"
            else:
                auto_clip_target = "15-25"

            clip_range = f"{auto_clip_target} clips (AI-selected based on viral potential)"
            clip_count_instruction = (
                f"DYNAMIC AUTO CLIP COUNT & TOPIC CURATION RULES:\n"
                f"- Extract approximately {auto_clip_target} high-impact, standalone viral clips based on the most captivating moments in this video.\n"
                f"- High-Interest Standalone Topics Required: Every single clip MUST focus on an interesting, distinct, and compelling topic, idea, debate, story, funny moment, or revelation. Do NOT produce repetitive, weak, or trivial filler clips."
            )

        # ── Step 4: Build prompt & Detect Language ─────────────────────────────
        detected_lang = detect_transcript_language(enriched_transcript, title)
        if not detected_lang.get('is_supported', True):
            yield _sse({
                "error": (
                    f"Transkrip video terdeteksi dalam bahasa {detected_lang.get('name')}. "
                    "Ocypus Clip Pro difokuskan khusus untuk video dalam Bahasa Indonesia dan Bahasa Inggris saja."
                ),
                "status": 400
            })
            return

        lang_code = detected_lang.get('code', 'en')
        if lang_code not in ('id', 'en'):
            yield _sse({
                "error": f"Bahasa transkrip ({lang_code}) tidak valid. Ocypus Clip Pro hanya memproses bahasa Indonesia dan Inggris.",
                "status": 400
            })
            return

        lang_name = detected_lang.get('name', 'English')
        logger.info(f"Detected video language: {lang_name} ({lang_code}) - confidence {detected_lang.get('confidence', 0.0)}")

        # Compact fragmented subtitle snippets into coherent sentence chunks to reduce
        # prompt token usage by 50-70% and prevent 504 DEADLINE_EXCEEDED / TPM limits.
        transcript_dump = compact_transcript_for_ai(
            enriched_transcript,
            has_heatmap=bool(heatmap),
            max_chunk_duration=12.0,
            max_words=35,
            max_lines=1800 if is_long_video else 1200,
        )
        if not transcript_dump:
            transcript_dump = []
            for line in enriched_transcript:
                eng = f"|{line['engagement']:.2f}" if heatmap and line['engagement'] > 0 else ""
                transcript_dump.append(f"{line['start']:.1f}|{line['end']:.1f}{eng} {line['text']}")

            MAX_LINES = 2500 if is_long_video else 1500
            if len(transcript_dump) > MAX_LINES:
                logger.warning(f"Transcript {len(transcript_dump)} lines — truncating to {MAX_LINES}.")
                transcript_dump = transcript_dump[:MAX_LINES]

        transcript_text = "\n".join(transcript_dump)

        is_auto_duration = str(request.duration).lower() == "auto"
        if is_auto_duration:
            dur_range = "Auto dynamic length (~20s to ~180s max)"
            min_target_duration = 18.0
            max_target_duration = 180.0
            duration_instruction = (
                "DYNAMIC AUTO CLIP DURATION GUIDELINES:\n"
                "- STRICT MINIMUM DURATION: Every clip MUST be at least 18-20 seconds long. NEVER create micro-clips of 2, 3, 5, or 8 seconds! A 3-second clip is completely useless as a standalone Short/Reel/TikTok.\n"
                "- Intelligently adjust the duration of each individual clip based on its natural narrative flow and context so that the setup, premise, context, punchline, and resolution are fully included.\n"
                "- Generate variant clip durations naturally: ranging flexibly from approximately 20 seconds up to around 180 seconds (3 minutes maximum). Keep punchy jokes/highlights concise (~25-60s), while allowing deeper discussions, explanations, or multi-part stories to run 90s-180s until the speaker finishes their complete thought.\n"
                "- Strict maximum constraint: No clip should ever exceed 180 seconds (3 minutes). Always ensure clips begin and end cleanly at complete sentence boundaries without mid-word or mid-sentence cuts."
            )
        else:
            duration_presets = {
                "15s": {"target": "14-22s", "min": 12.0, "max": 25.0},
                "30s": {"target": "25-42s", "min": 20.0, "max": 48.0},
                "60s": {"target": "48-75s", "min": 40.0, "max": 85.0},
                "90s": {"target": "75-105s", "min": 60.0, "max": 120.0},
                "120s": {"target": "100-140s", "min": 85.0, "max": 160.0},
                "180s": {"target": "150-210s", "min": 125.0, "max": 235.0},
            }
            preset_info = duration_presets.get(str(request.duration), {"target": "25-42s", "min": 20.0, "max": 48.0})
            dur_range = preset_info["target"]
            min_target_duration = preset_info["min"]
            max_target_duration = preset_info["max"]
            duration_instruction = (
                f"STRICT CLIP DURATION REQUIREMENTS (Target: {preset_info['target']}):\n"
                f"- ABSOLUTE MINIMUM DURATION: No clip may be shorter than {int(min_target_duration)} seconds! NEVER return tiny snippets or 3-second soundbites.\n"
                f"- Include sufficient context: Ensure every clip contains the full setup, premise, conversation/gameplay context, and conclusion so it functions as a complete, engaging standalone video.\n"
                f"- Target duration range: {preset_info['target']}. Keep the clip length around this window while always completing the speaker's final sentence."
            )

        heatmap_note = (
            "Columns: start|end|audience_interest(0-1). Prioritise high-interest peaks."
            if heatmap else
            "No audience interest data. Use content hooks, energy, and story arcs."
        )
        focus_instruction = ""
        if request.custom_prompt and request.custom_prompt.strip():
            focus_instruction = (
                f"CRITICAL USER SEARCH FOCUS:\n"
                f"The user specifically wants you to find clips matching the following query/theme: \"{request.custom_prompt.strip()}\".\n"
                f"Prioritize and tailor your selection of viral clips to fit this request, while still ensuring they make good standalone clips.\n"
                f"IMPORTANT: Regardless of the language this query was typed in, your generated titles, summaries, quotes, and captions MUST REMAIN IN THE VIDEO'S SPOKEN LANGUAGE ({lang_name}). DO NOT translate the video's content to match the language of the search query.\n\n"
            )

        channel_context = f"- Channel / Host / Creator: {channel}\n" if channel else ""

        prompt = (
            f"You are an expert viral video clip editor finding top clip candidates for TikTok, Instagram Reels, and YouTube Shorts.\n"
            f"Analyze this YouTube video transcript and find {clip_range} high-performing, standalone clip candidates.\n\n"
            f"VIDEO CONTEXT:\n"
            f"- Video Title: {title}\n"
            f"{channel_context}"
            f"- Video Duration: {int(start_bound)}s to {int(end_bound)}s (Total: {int(duration)}s) | Target clip length: {dur_range}\n"
            f"- Heatmap: {heatmap_note}\n"
            f"- DETECTED VIDEO SPOKEN LANGUAGE: {lang_name} (Code: '{lang_code}')\n\n"
            f"================================================================================\n"
            f"CRITICAL MANDATORY LANGUAGE RULE (ZERO TRANSLATION):\n"
            f"================================================================================\n"
            f"THE MAIN SPOKEN LANGUAGE OF THIS VIDEO IS: {lang_name.upper()} (Language Code: '{lang_code}').\n"
            f"YOU MUST GENERATE 100% OF ALL CONTENT STRICTLY AND EXCLUSIVELY IN {lang_name.upper()}.\n\n"
            f"1. NEVER TRANSLATE TO ANY OTHER LANGUAGE!\n"
            f"   - If the video is in English -> ALL titles, title suggestions, summaries, captions, hashtags, and quotes MUST BE 100% IN ENGLISH. Do NOT write Indonesian, Spanish, or any other language!\n"
            f"   - If the video is in Indonesian -> ALL titles, title suggestions, summaries, captions, hashtags, and quotes MUST BE 100% IN INDONESIAN. Do NOT write English, Arabic, or any other language!\n"
            f"   - CRITICAL GUARD FOR INDONESIAN VIDEOS: If speakers use occasional Arabic loanwords or Islamic greetings/phrases (e.g., 'Assalamu\'alaikum', 'Bismillah', 'Alhamdulillah', 'Insya Allah', or Arabic quotes), DO NOT TRANSLATE INTO ARABIC! The video language is 100% BAHASA INDONESIA. All titles, suggestions, and captions MUST be written strictly in BAHASA INDONESIA.\n"
            f"   - If the video is in another language -> ALL output MUST strictly match that language.\n"
            f"   - Even if the user's prompt or search query was written in another language, your output MUST REMAIN 100% IN {lang_name.upper()}.\n"
            f"2. Strict field requirements in {lang_name.upper()}:\n"
            f"   - `summary`: In {lang_name.upper()}.\n"
            f"   - `title`: Catchy title in {lang_name.upper()}, max 8 words.\n"
            f"   - `title_suggestion`: Alternative title in {lang_name.upper()}.\n"
            f"   - `caption_suggestion`: Engaging social caption in {lang_name.upper()}.\n"
            f"   - `hashtag_suggestion`: Relevant hashtags in {lang_name.upper()}.\n"
            f"   - `key_quotes`: MUST be verbatim spoken quotes directly from the transcript in {lang_name.upper()}.\n"
            f"================================================================================\n\n"
            f"{duration_instruction}\n\n"
            f"{clip_count_instruction}\n\n"
            f"{focus_instruction}"
            f"CRITICAL TITLE & ATTRIBUTION RULES (NO FIRST-PERSON 'I' OR 'ME'):\n"
            f"1. NEVER write clip titles or title suggestions using first-person pronouns ('I', 'me', 'my', 'mine', 'myself', or equivalents in other languages such as 'saya', 'aku', 'gue')!\n"
            f"2. The user posting or curating these clips is a third-party editor, NOT the person speaking in the video. Titles must NEVER make it look like the clip is expressing the user's personal opinion, story, or reaction (e.g. NEVER write 'Why I think this is bad', 'How I made $100K', 'My biggest mistake', or 'I was shocked' / in Indonesian: NEVER 'Kenapa saya...', 'Cara aku...', 'Opini gue...').\n"
            f"3. ALWAYS attribute statements to the context of the video and the actual person speaking:\n"
            f"   - Use the actual name of the speaker, host, or guest from the video title, channel name ({channel or 'Host'}), or transcript dialogue (e.g. '{channel or 'Speaker'} Explains...', 'Why {channel or 'Host'} Shocked Fans', '[Name] Reveals The Truth' / in Indonesian: '{channel or 'Host'} Menjelaskan...', 'Alasan {channel or 'Host'} Mengungkapkan...').\n"
            f"   - If the speaker's name is not explicitly stated, use their role or descriptive title (e.g. 'Host Reacts...', 'CEO Reveals...', 'Expert Explains...', 'Guest Breaks Down...' / in Indonesian: 'Host Menjelaskan...', 'Pakar Membongkar...').\n"
            f"   - Or use objective, curiosity-driven framing (e.g. 'The Real Truth About...', 'How To Master...', 'Why Most People Fail At...', 'The Harsh Reality of...' / in Indonesian: 'Fakta Sebenarnya Tentang...', 'Cara Menguasai...').\n"
            f"4. Keep titles snappy, viral, engaging, and under 8 words.\n\n"
            f"Transcript (start|end[|interest] text):\n---\n{transcript_text}\n---\n\n"
            f"Rules: use exact seconds from transcript; clips must start/end at sentence boundaries; do not overlap.\n"
            f"TRANSCRIPT POLISHING & GRAMMAR GUIDELINES:\n"
            f"1. In Indonesian quotes, captions, and dialogue: always format reduplication words with hyphens (e.g. 'lari-lari', 'jalan-jalan', 'tiba-tiba', NEVER glued 'larilari').\n"
            f"2. Never output pure non-lexical laughter tokens (e.g. 'hahaha', 'wkwkwk', '[laughter]') as dialogue or quotes. Use meaningful spoken dialogue.\n"
            f"3. Maintain clean punctuation and spacing after commas, question marks, and periods.\n"
            f"Return clips sorted by virality_score desc."
        )

        requested_model = (request.model or 'gemini-2.5-flash').strip()
        if any(dep in requested_model.lower() for dep in ['gemini-1.0', 'gemini-pro-vision']):
            logger.info(f"Requested model '{requested_model}' is outdated. Upgrading to gemini-2.5-flash.")
            requested_model = 'gemini-2.5-flash'

        yield _sse({
            "step": 4,
            "step_progress": 10,
            "overall_progress": 72,
            "stage": "Language & Context Assembly",
            "detail": f"Source language: {lang_name} ({lang_code}). Aligning {len(transcript_dump)} dialogue segments for {requested_model}...",
            "model": requested_model,
            "message": f"Verified language: {lang_name}. Zero-translation rule enforced for {requested_model}."
        })

        # ── Step 4: AI Model API call (Gemini or OpenRouter) with dynamic fallback and retry ───
        response = None
        last_error = None
        encountered_quota_error = None
        encountered_auth_error = None
        analysis_data = None
        successful_model = None
        successful_key_slot = None

        if api_provider == "openrouter":
            req_open_model = (request.openrouter_model or request.model or "google/gemini-2.5-flash").strip()
            models_to_try = get_openrouter_fallback_chain(req_open_model)
            logger.info(f"OpenRouter model chain for {req_open_model}: {models_to_try}")

            for idx, model_name in enumerate(models_to_try):
                next_model_hint = models_to_try[idx + 1] if idx + 1 < len(models_to_try) else None
                MAX_RETRIES = 1
                MODEL_TIMEOUT_SEC = 120.0

                for attempt in range(MAX_RETRIES):
                    if attempt > 0:
                        wait = 2
                        yield _sse({
                            "step": 4,
                            "step_progress": 25,
                            "overall_progress": 75,
                            "stage": "Transient Retry",
                            "detail": f"{model_name} busy — waiting {wait}s before retry...",
                            "model": model_name,
                            "message": f"{model_name} busy — waiting {wait}s before retry..."
                        })
                        await asyncio.sleep(wait)

                    yield _sse({
                        "step": 4,
                        "step_progress": 18,
                        "overall_progress": 74,
                        "stage": "OpenRouter Neural Dispatch",
                        "detail": f"Dispatched {len(transcript_dump)} lines to {model_name} via OpenRouter...",
                        "model": model_name,
                        "message": f"Calling OpenRouter model {model_name}..."
                    })

                    task = asyncio.create_task(analyze_with_openrouter(
                        api_key=openrouter_key,
                        model_name=model_name,
                        prompt=prompt,
                        timeout=MODEL_TIMEOUT_SEC
                    ))

                    call_start = asyncio.get_event_loop().time()
                    timed_out = False
                    while not task.done():
                        done, _ = await asyncio.wait([task], timeout=1.5)
                        if not done:
                            elapsed = int(asyncio.get_event_loop().time() - call_start)
                            if elapsed >= MODEL_TIMEOUT_SEC:
                                logger.warning(f"OpenRouter {model_name} exceeded {MODEL_TIMEOUT_SEC}s timeout.")
                                task.cancel()
                                timed_out = True
                                last_error = TimeoutError(f"{model_name} inference timed out after {MODEL_TIMEOUT_SEC}s")
                                break

                            step_prog = min(96, 20 + int(elapsed * 1.5))
                            overall_prog = 70 + int(step_prog * 0.28)
                            yield _sse({
                                "step": 4,
                                "keepalive": True,
                                "step_progress": step_prog,
                                "overall_progress": overall_prog,
                                "stage": "AI Retention & Virality Synthesis",
                                "detail": f"Analyzing video transcript moments using OpenRouter {model_name} ({elapsed}s)...",
                                "model": model_name,
                                "elapsed": elapsed,
                                "message": f"[{model_name} | {elapsed}s] Analyzing moments..."
                            })

                    if timed_out:
                        break

                    try:
                        validated_res = await task
                        analysis_data = validated_res.model_dump()
                        successful_model = model_name
                        logger.info(f"OpenRouter analysis succeeded using {successful_model} with {len(analysis_data.get('clips', []))} clips.")
                        break
                    except Exception as e:
                        last_error = e
                        logger.warning(f"Error from OpenRouter {model_name}: {mask_sensitive_text(str(e))}")
                        err_str = str(e).lower()
                        if isinstance(e, PermissionError) or any(x in err_str for x in (
                            '401', '403', 'missing authentication', 'user not found', 'no auth credentials', 'invalid api key'
                        )):
                            encountered_auth_error = e
                            break
                        if any(x in err_str for x in ('429', 'quota', 'credit', 'rate limit', 'balance')):
                            encountered_quota_error = e
                        break

                if analysis_data or encountered_auth_error:
                    break
                elif next_model_hint:
                    yield _sse({
                        "step": 4,
                        "step_progress": 35,
                        "overall_progress": 76,
                        "stage": "OpenRouter Model Fallback",
                        "detail": f"{model_name} issue — switching to {next_model_hint} within same family...",
                        "model": next_model_hint,
                        "message": f"Switching to OpenRouter fallback model {next_model_hint}..."
                    })

            if analysis_data is None:
                err_report = str(encountered_auth_error or encountered_quota_error or last_error or "OpenRouter analysis failed.")
                yield _sse({
                    "error": f"OpenRouter Error: {err_report}",
                    "status": 401 if encountered_auth_error else 500
                })
                return
        else:
            persisted_resting = get_resting_key_indices(gemini_keys)
            combined_cooldowns = list(dict.fromkeys(list(request.cooldown_key_indices or []) + persisted_resting))
            ordered_keys = build_gemini_key_schedule(
                gemini_keys,
                preferred_index=request.preferred_key_index or 0,
                cooldown_indices=combined_cooldowns,
            )
            clients_by_slot = {
                slot_num: genai.Client(api_key=key_val, http_options=types.HttpOptions(timeout=120000))
                for slot_num, key_val in ordered_keys
            }
            total_keys = len(ordered_keys)

            # Discover all available Flash models across healthy API keys
            discovered_flash = await asyncio.to_thread(
                discover_flash_models_for_keys,
                [clients_by_slot[slot_num] for slot_num, _ in ordered_keys],
            )

            # Build models_to_try prioritizing proven working models (and honoring proven_models_only)
            models_to_try = build_prioritized_models(
                requested_model=requested_model,
                discovered_flash=discovered_flash,
                client_proven=request.proven_models,
                proven_only=request.proven_models_only,
                fallback_pool=KNOWN_FLASH_MODELS,
            )
            logger.info(f"Flash fallback chain prepared: {models_to_try} across {total_keys} Gemini API key(s)")

            dead_key_slots = set()
            key_quota_models: dict[int, set[str]] = {}
            MODEL_TIMEOUT_SEC = 120.0  # 120s best-practice timeout for comprehensive video analysis
            MAX_RETRIES = 2
            health_meta_after_win = None

            for idx, model_name in enumerate(models_to_try):
                next_model_hint = models_to_try[idx + 1] if idx + 1 < len(models_to_try) else None
                active_keys = [(s, k) for s, k in ordered_keys if s not in dead_key_slots]
                if not active_keys:
                    break

                # Check if at least one non-resting (key, model) remains in the whole schedule before skipping resting ones
                any_non_resting_left = any(
                    not is_key_model_resting(k, m_rem)
                    for m_rem in models_to_try[idx:]
                    for s_rem, k in ordered_keys
                    if s_rem not in dead_key_slots
                )

                for key_pos, (slot_num, key_val) in enumerate(active_keys):
                    if any_non_resting_left and is_key_model_resting(key_val, model_name):
                        next_k = active_keys[key_pos + 1][0] if key_pos + 1 < len(active_keys) else slot_num
                        yield _sse({
                            "step": 4,
                            "step_progress": 16,
                            "overall_progress": 73,
                            "stage": "Smart Key Skip",
                            "detail": f"API Key #{slot_num} sedang masa istirahat (cooldown) untuk {model_name} — melewati otomatis...",
                            "model": model_name,
                            "key_slot": next_k,
                            "total_keys": total_keys,
                        })
                        continue

                    client = clients_by_slot[slot_num]
                    next_key_slot = active_keys[key_pos + 1][0] if key_pos + 1 < len(active_keys) else None
                    key_badge = f" (Key #{slot_num}/{total_keys})" if total_keys > 1 else ""

                    for attempt in range(MAX_RETRIES):
                        if attempt > 0:
                            wait = 2
                            yield _sse({
                                "step": 4,
                                "step_progress": 25,
                                "overall_progress": 75,
                                "stage": "Transient Retry",
                                "detail": f"{model_name}{key_badge} busy or timed out — waiting {wait}s before retry ({attempt + 1}/{MAX_RETRIES})...",
                                "model": model_name,
                                "key_slot": slot_num,
                                "total_keys": total_keys,
                                "message": f"{model_name}{key_badge} busy — waiting {wait}s before retry {attempt + 1}/{MAX_RETRIES}..."
                            })
                            await asyncio.sleep(wait)

                        yield _sse({
                            "step": 4,
                            "step_progress": 18,
                            "overall_progress": 74,
                            "stage": "Neural Model Dispatch",
                            "detail": f"Dispatched {len(transcript_dump)} lines to {model_name}{key_badge}...",
                            "model": model_name,
                            "key_slot": slot_num,
                            "total_keys": total_keys,
                            "message": f"Calling {model_name}{key_badge} (attempt {attempt + 1}/{MAX_RETRIES})..."
                        })

                        gen_config_kwargs = _build_gemini_gen_config_kwargs(model_name, include_thinking=True)

                        # Execute Gemini call with heartbeat and balanced timeout
                        task = asyncio.create_task(asyncio.to_thread(
                            client.models.generate_content,
                            model=model_name,
                            contents=prompt,
                            config=types.GenerateContentConfig(**gen_config_kwargs)
                        ))

                        call_start = asyncio.get_event_loop().time()
                        timed_out = False
                        while not task.done():
                            done, _ = await asyncio.wait([task], timeout=1.5)
                            if not done:
                                elapsed = int(asyncio.get_event_loop().time() - call_start)
                                if elapsed >= MODEL_TIMEOUT_SEC:
                                    logger.warning(f"Model {model_name} on Key #{slot_num} exceeded {MODEL_TIMEOUT_SEC}s timeout. Cancelling task...")
                                    task.cancel()
                                    await asyncio.gather(task, return_exceptions=True)
                                    timed_out = True
                                    last_error = TimeoutError(f"{model_name} inference timed out after {MODEL_TIMEOUT_SEC}s")
                                    break

                                if elapsed < 8:
                                    stage = "Neural Context Loading"
                                    detail = f"Transmitting {len(transcript_dump)} timestamped dialogue segments to {model_name}{key_badge}..."
                                    step_prog = min(35, 12 + int(elapsed * 2.8))
                                elif elapsed < 20:
                                    stage = "Retention Spike Cross-Analysis"
                                    detail = f"Correlating viewer retention peaks against speaker dialogue to isolate viral moments..."
                                    step_prog = min(55, 35 + int((elapsed - 8) * 1.6))
                                elif elapsed < 40:
                                    stage = "Viral Hook & Curiosity Detection"
                                    detail = f"Scanning transcript dialogue for opening hooks, punchlines, controversial takes & emotional peaks..."
                                    step_prog = min(75, 55 + int((elapsed - 20) * 1.0))
                                elif elapsed < 65:
                                    stage = "Coherence & Sentence Boundary Snapping"
                                    detail = f"Ensuring clip candidates start and end naturally on sentence boundaries without mid-word cuts..."
                                    step_prog = min(88, 75 + int((elapsed - 40) * 0.5))
                                elif elapsed < 90:
                                    stage = "Virality Scoring & Selection"
                                    display_clip_count = "all high-value" if is_auto_clip_count else f"the top {clip_range}"
                                    detail = f"Calculating virality coefficients (1-100) and selecting {display_clip_count} highest potential clips..."
                                    step_prog = min(94, 88 + int((elapsed - 65) * 0.24))
                                else:
                                    stage = "Social Media Metadata Synthesis"
                                    detail = f"Drafting attention-grabbing titles, social captions, and targeted hashtags ({elapsed}s)..."
                                    step_prog = min(96, 94 + min(2, int((elapsed - 90) * 0.07)))

                                overall_prog = 70 + int(step_prog * 0.28)
                                yield _sse({
                                    "step": 4,
                                    "keepalive": True,
                                    "step_progress": step_prog,
                                    "overall_progress": overall_prog,
                                    "stage": stage,
                                    "detail": detail,
                                    "model": model_name,
                                    "key_slot": slot_num,
                                    "total_keys": total_keys,
                                    "elapsed": elapsed,
                                    "message": f"[{model_name}{key_badge} | {elapsed}s] {stage}: {detail}"
                                })

                        if timed_out:
                            if attempt + 1 < MAX_RETRIES:
                                continue
                            timeout_msg = (
                                f"API Key #{slot_num} timed out on {model_name} — switching to API Key #{next_key_slot}..."
                                if next_key_slot is not None
                                else f"{model_name} timed out — switching to fallback {next_model_hint}..."
                                if next_model_hint is not None
                                else f"{model_name} timed out."
                            )
                            yield _sse({
                                "step": 4,
                                "step_progress": 35,
                                "overall_progress": 76,
                                "stage": "API Key Failover" if next_key_slot is not None else "Flash Fallback",
                                "detail": timeout_msg,
                                "model": next_model_hint if next_key_slot is None and next_model_hint else model_name,
                                "key_slot": next_key_slot or slot_num,
                                "total_keys": total_keys,
                                "key_status": {"slot": slot_num, "status": "error"},
                                "message": timeout_msg
                            })
                            break

                        try:
                            resp_candidate = await task
                            last_error = None
                            parsed_data = _extract_parsed_analysis(resp_candidate, channel, lang_code)

                            if parsed_data is not None:
                                clips_found = len(parsed_data.get('clips', []))
                                if clips_found == 0 and next_model_hint is not None:
                                    logger.warning(f"{model_name} (Key #{slot_num}) returned 0 clips. Switching to next flash model {next_model_hint}...")
                                    yield _sse({
                                        "step": 4,
                                        "step_progress": 40,
                                        "overall_progress": 78,
                                        "stage": "Flash Model Fallback",
                                        "detail": f"{model_name} returned 0 clips — switching to {next_model_hint} for deeper extraction...",
                                        "model": next_model_hint,
                                        "key_slot": slot_num,
                                        "total_keys": total_keys,
                                        "message": f"{model_name} returned 0 clips — switching to {next_model_hint}..."
                                    })
                                    last_error = Exception(f"{model_name} returned 0 clips")
                                    break

                                response = resp_candidate
                                analysis_data = parsed_data
                                successful_model = model_name
                                successful_key_slot = slot_num
                                health_meta_after_win = record_gemini_success(key_val, model_name)
                                yield _sse({
                                    "step": 4,
                                    "step_progress": 96,
                                    "overall_progress": 96,
                                    "key_slot": slot_num,
                                    "total_keys": total_keys,
                                    "key_status": {"slot": slot_num, "status": "ok"},
                                    "model": model_name,
                                    "health_meta": health_meta_after_win,
                                })
                                break
                            else:
                                last_error = Exception(f"{model_name} returned empty or unparseable response")
                                break
                        except Exception as e:
                            last_error = e
                            err_str = str(e).lower()
                            logger.warning(f"Error from {model_name} (Key #{slot_num}, attempt {attempt + 1}): {mask_sensitive_text(str(e))}")

                            # Retry immediately without thinking_config if rejected by this model
                            if "thinking" in err_str and "thinking_config" in gen_config_kwargs:
                                logger.info(f"Model {model_name} rejected thinking_config. Retrying without it...")
                                fallback_cfg = _build_gemini_gen_config_kwargs(model_name, include_thinking=False)
                                try:
                                    resp_candidate = await asyncio.to_thread(
                                        client.models.generate_content,
                                        model=model_name,
                                        contents=prompt,
                                        config=types.GenerateContentConfig(**fallback_cfg)
                                    )
                                    last_error = None
                                    parsed_data = _extract_parsed_analysis(resp_candidate, channel, lang_code)
                                    if parsed_data is not None:
                                        response = resp_candidate
                                        analysis_data = parsed_data
                                        successful_model = model_name
                                        successful_key_slot = slot_num
                                        health_meta_after_win = record_gemini_success(key_val, model_name)
                                        yield _sse({
                                            "step": 4,
                                            "step_progress": 96,
                                            "overall_progress": 96,
                                            "key_slot": slot_num,
                                            "total_keys": total_keys,
                                            "key_status": {"slot": slot_num, "status": "ok"},
                                            "model": model_name,
                                            "health_meta": health_meta_after_win,
                                        })
                                        break
                                except Exception as e2:
                                    last_error = e2
                                    err_str = str(e2).lower()
                                    e = e2

                            err_cat, err_summary = _classify_gemini_error(e)
                            is_transient = any(x in err_str for x in (
                                '504', 'deadline_exceeded', 'deadline expired', 'timed out',
                                'timeout', '503', 'unavailable', 'overloaded', '500', 'internal'
                            ))
                            if is_transient and (attempt + 1 < MAX_RETRIES):
                                continue

                            outcome = record_gemini_failure(
                                key_val,
                                model_name,
                                err_cat,
                                str(e),
                                daily_rest_mode=request.daily_rest_mode,
                            )

                            if err_cat == "quota":
                                encountered_quota_error = e
                                key_stat = "quota"
                                q_set = key_quota_models.setdefault(slot_num, set())
                                q_set.add(model_name)
                                # Escalate key to full daily rest if all candidate models hit 429 on this key
                                if outcome.limit_type != "daily" and len(q_set) >= len(models_to_try):
                                    esc_until = mark_key_rested(
                                        key_val,
                                        limit_type="daily",
                                        daily_rest_mode=request.daily_rest_mode,
                                    )
                                    cooldown_limit_type = "daily"
                                    cooldown_until_ms = esc_until
                                else:
                                    cooldown_limit_type = outcome.limit_type
                                    cooldown_until_ms = outcome.cooldown_until_ms
                            elif err_cat == "invalid":
                                dead_key_slots.add(slot_num)
                                encountered_auth_error = encountered_auth_error or e
                                key_stat = "invalid"
                                cooldown_limit_type = "invalid"
                                cooldown_until_ms = None
                            else:
                                key_stat = "error"
                                cooldown_limit_type = outcome.limit_type
                                cooldown_until_ms = outcome.cooldown_until_ms

                            has_remaining_keys = len(dead_key_slots) < total_keys
                            if next_key_slot is not None:
                                switch_stage = "API Key Failover"
                                switch_detail = f"API Key #{slot_num} {err_summary} — switching automatically to API Key #{next_key_slot} ({model_name})..."
                                switch_model = model_name
                                switch_slot = next_key_slot
                            elif next_model_hint is not None and has_remaining_keys:
                                switch_stage = "Flash Fallback"
                                switch_detail = f"{model_name} {err_summary} across active keys — switching to fallback model {next_model_hint}..."
                                switch_model = next_model_hint
                                switch_slot = slot_num
                            else:
                                switch_stage = "API Key Status"
                                switch_detail = f"API Key #{slot_num} {err_summary}."
                                switch_model = model_name
                                switch_slot = slot_num

                            fail_sse = {
                                "step": 4,
                                "step_progress": 35,
                                "overall_progress": 76,
                                "stage": switch_stage,
                                "detail": switch_detail,
                                "model": switch_model,
                                "key_slot": switch_slot,
                                "total_keys": total_keys,
                                "key_status": {"slot": slot_num, "status": key_stat},
                                "message": switch_detail,
                            }
                            if cooldown_until_ms is not None or cooldown_limit_type in ("daily", "rpm", "invalid"):
                                fail_sse["cooldown_meta"] = {
                                    "slot": slot_num,
                                    "limit_type": cooldown_limit_type,
                                    "cooldown_until_ms": cooldown_until_ms,
                                    "model": model_name,
                                }
                            yield _sse(fail_sse)
                            break

                    if analysis_data is not None and response is not None:
                        break

                if analysis_data is not None and response is not None:
                    break

        if analysis_data is None:
            # Prioritize reporting quota errors, then auth/not-found/other errors across all configured keys
            error_to_report = encountered_quota_error or encountered_auth_error or last_error
            multi_key_note = f"all {len(gemini_keys)} configured Gemini API keys" if api_provider != "openrouter" and len(gemini_keys) > 1 else "this API key"
            if error_to_report is not None:
                err_str = str(error_to_report).lower()
                safe_report = mask_sensitive_text(str(error_to_report))
                if any(x in err_str for x in ('429', 'quota', 'resource exhausted', 'resource_exhausted', 'rate limit')):
                    yield _sse({
                        "error": f"Quota limit reached across {multi_key_note} and available Gemini Flash models. Free keys have per-minute/daily request limits. Please add another API key, generate a fresh free key at aistudio.google.com, or wait 30–60 seconds before trying again.",
                        "status": 429
                    })
                elif any(x in err_str for x in ('504', 'deadline_exceeded', 'deadline expired', 'timed out', 'timeout')):
                    yield _sse({
                        "error": f"Server Google Gemini mengalami batas waktu tunggu (504 DEADLINE_EXCEEDED) pada {multi_key_note}. Silakan coba beberapa saat lagi, gunakan video yang lebih pendek, atau ganti API key.",
                        "status": 504
                    })
                elif any(x in err_str for x in ('503', 'unavailable', 'overloaded')):
                    yield _sse({
                        "error": f"Google Gemini servers are currently experiencing high demand across {multi_key_note}. Please try another Gemini API key or wait a few moments.",
                        "status": 503
                    })
                elif any(x in err_str for x in ('401', '403', 'api_key_invalid', 'api key not valid', 'invalid api key', 'invalid key', 'permission_denied', 'unauthenticated')):
                    yield _sse({
                        "error": f"Invalid or restricted Gemini API key ({multi_key_note}). Please check your API keys or generate fresh ones at aistudio.google.com.",
                        "status": 401
                    })
                elif any(x in err_str for x in ('404', 'not found', 'not supported')):
                    models_preview = ', '.join(models_to_try[:3])
                    yield _sse({
                        "error": f"All tested Gemini Flash models ({models_preview}...) were unavailable or not supported for {multi_key_note}. Please change or add a Gemini API key at aistudio.google.com.",
                        "status": 404
                    })
                else:
                    logger.error(f"Gemini error after all fallback models/keys: {safe_report}")
                    yield _sse({
                        "error": f"AI analysis failed across {multi_key_note} ({safe_report}). Please check your Gemini API keys or try again in a few moments.",
                        "status": 500
                    })
            else:
                yield _sse({
                    "error": f"No response received after trying {multi_key_note} and available Gemini Flash models. Please check your Gemini API keys or try again in a few moments.",
                    "status": 500
                })
            return

        # Fallback clip synthesis if 0 clips were returned after all models
        if len(analysis_data.get('clips', [])) == 0 and enriched_transcript:
            logger.info("Generating fallback clips from heatmap and transcript segments...")
            sorted_lines = sorted(enriched_transcript, key=lambda l: l.get('engagement', 0.0), reverse=True)
            candidate_starts = []
            for l in sorted_lines:
                s = l['start']
                if not any(abs(s - existing) < 25.0 for existing in candidate_starts):
                    candidate_starts.append(s)
                if len(candidate_starts) >= 5:
                    break

            fallback_durations = {
                "15s": 15.0,
                "30s": 30.0,
                "60s": 60.0,
                "90s": 90.0,
                "120s": 120.0,
                "180s": 180.0,
            }
            fallback_clips_list = []
            for i, st in enumerate(candidate_starts):
                if request.duration == "auto":
                    auto_lens = [30.0, 60.0, 95.0, 45.0, 120.0, 75.0, 150.0, 175.0]
                    target_len = auto_lens[i % len(auto_lens)]
                else:
                    target_len = fallback_durations.get(str(request.duration), 30.0)
                et = min(duration, st + min(max_target_duration, target_len))
                seg_lines = [l['text'] for l in enriched_transcript if max(l['start'], st) < min(l['end'], et)]
                seg_text = " ".join(seg_lines).strip()
                preview = seg_text[:60] + "..." if len(seg_text) > 60 else seg_text or f"Viral Highlight #{i+1}"
                if lang_code == 'id':
                    fallback_clips_list.append({
                        "title": f"Momen Menarik #{i+1}",
                        "start_time": st,
                        "end_time": et,
                        "hook_time": st,
                        "virality_score": max(70, int(95 - i * 5)),
                        "key_quotes": [seg_text[:80]] if seg_text else [],
                        "title_suggestion": f"Cuplikan Pilihan #{i+1}",
                        "caption_suggestion": f"Momen terbaik dari video: {preview} #viral #trending",
                        "hashtag_suggestion": "#viral #shorts #trending"
                    })
                else:
                    fallback_clips_list.append({
                        "title": f"Key Highlight #{i+1}",
                        "start_time": st,
                        "end_time": et,
                        "hook_time": st,
                        "virality_score": max(70, int(95 - i * 5)),
                        "key_quotes": [seg_text[:80]] if seg_text else [],
                        "title_suggestion": f"Must Watch Moment #{i+1}",
                        "caption_suggestion": f"Key highlight from video: {preview} #viral #trending",
                        "hashtag_suggestion": "#viral #shorts #trending"
                    })
            analysis_data['clips'] = fallback_clips_list
            if not analysis_data.get('summary'):
                if lang_code == 'id':
                    analysis_data['summary'] = f"Analisis video \"{title}\" menemukan {len(fallback_clips_list)} segmen cuplikan pilihan. #viral #highlights"
                else:
                    analysis_data['summary'] = f"Analysis of \"{title}\" identifying {len(fallback_clips_list)} key segments. #viral #highlights"

        clip_count = len(analysis_data.get('clips', []))
        yield _sse({
            "step": 4,
            "step_progress": 98,
            "overall_progress": 98,
            "stage": "Clip Verification & Alignment",
            "detail": f"Verified {clip_count} clip segments with precise video timestamps and key quotes in {lang_name}.",
            "model": successful_model or requested_model,
            "message": f"Found {clip_count} viral clip candidates ({lang_name}) with {successful_model or requested_model} — reconstructing transcripts..."
        })
        logger.info(f"Gemini analysis complete with {successful_model or requested_model}. Found {clip_count} clips in {lang_name}.")

        # Reconstruct clip transcripts from enriched_transcript
        final_clips = []
        for raw_clip in analysis_data.get('clips', []):
            start = raw_clip.get('start_time', 0.0)
            end   = raw_clip.get('end_time', 0.0)
            hook  = raw_clip.get('hook_time')
            if hook is None or not (start <= hook <= end):
                hook = start
            
            # Enforce max duration constraint (e.g. 90s max for auto)
            if (end - start) > max_target_duration:
                max_end = start + max_target_duration
                best_end = max_end
                for l in enriched_transcript:
                    l_end = float(l.get('end', 0.0))
                    if start + min_target_duration <= l_end <= max_end:
                        best_end = l_end
                end = best_end

            # Enforce minimum duration constraint: expand micro-clips (e.g. 3s, 5s) to at least min_target_duration
            clip_dur = end - start
            if clip_dur < min_target_duration:
                deficit = min_target_duration - clip_dur
                expand_backward = deficit / 2.0
                expand_forward = deficit / 2.0
                
                # Check video start/end boundaries
                new_start = max(start_bound, start - expand_backward)
                new_end = min(end_bound, end + expand_forward)

                # Snap new_start backward to previous sentence/dialogue line start if available
                matching_starts = [
                    float(l.get('start', 0.0)) for l in enriched_transcript
                    if start_bound <= float(l.get('start', 0.0)) <= new_start + 1.5
                ]
                if matching_starts:
                    new_start = min(matching_starts, key=lambda s_val: abs(s_val - new_start))

                # Snap new_end forward to subsequent sentence/dialogue line end if available
                matching_ends = [
                    float(l.get('end', 0.0)) for l in enriched_transcript
                    if new_end - 1.5 <= float(l.get('end', 0.0)) <= end_bound
                ]
                if matching_ends:
                    new_end = min(matching_ends, key=lambda e_val: abs(e_val - new_end))

                # Ensure minimum length is satisfied
                if (new_end - new_start) >= min_target_duration or (new_end - new_start) > clip_dur:
                    start = round(new_start, 2)
                    end = round(new_end, 2)

            if hook is None or not (start <= hook <= end):
                hook = start
            
            clip_lines = [
                clean_caption_text(line.get("text", ""))
                for line in enriched_transcript
                if max(line.get("start", 0.0), start) < min(line.get("end", 0.0), end)
            ]
            clip_lines = [cl for cl in clip_lines if cl]
            
            # Ensure hashtags are always lowercase
            caption_sug = lowercase_hashtags_in_string(raw_clip.get('caption_suggestion', ''))
            hashtag_sug = lowercase_hashtags_in_string(raw_clip.get('hashtag_suggestion', ''))
            
            final_clips.append(ViralClip(
                title=sanitize_first_person_title(raw_clip.get('title', ''), channel, lang=lang_code),
                start_time=start,
                end_time=end,
                hook_time=hook,
                virality_score=raw_clip.get('virality_score', 0),
                key_quotes=raw_clip.get('key_quotes') or [],
                transcript=" ".join(clip_lines),
                title_suggestion=sanitize_first_person_title(raw_clip.get('title_suggestion', ''), channel, lang=lang_code),
                caption_suggestion=caption_sug,
                hashtag_suggestion=hashtag_sug
            ))

        # Enforce max constraint of ~200 clips for auto clip count
        if is_auto_clip_count and len(final_clips) > 200:
            final_clips = final_clips[:200]

        response_heatmap = _serialize_heatmap_points(heatmap)
        response_transcript = _serialize_transcript_lines(enriched_transcript)

        # Ensure hashtags are lowercase in the overall summary
        clean_summary = lowercase_hashtags_in_string(analysis_data.get("summary", ""))

        final_result = AnalyzeResponse(
            video_id=video_id,
            title=title,
            channel=channel,
            channel_avatar_url=channel_avatar_url,
            channel_url=channel_url,
            duration=duration,
            heatmap=response_heatmap,
            summary=clean_summary,
            clips=final_clips,
            transcript=response_transcript,
            model=successful_model or requested_model,
            used_key_index=successful_key_slot,
            video_url=video_url,
            source_type=source_type
        )

        done_payload = {"done": True, "result": final_result.model_dump()}
        try:
            done_payload["health_meta"] = get_persisted_config()
        except Exception:
            pass
        yield _sse(done_payload)

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection":    "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )
