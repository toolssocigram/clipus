import asyncio
from contextlib import asynccontextmanager
import logging
import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware

# Initialize environment and configuration
import backend.config
from backend.config import logger
from backend.routers import (
    analyze_router,
    cookies_router,
    downloads_router,
    media_router,
    render_router,
    system_router,
)
# Re-exports for backwards compatibility
from backend.schemas.analyze import (
    AnalyzeRequest,
    AnalyzeResponse,
    HeatmapPoint,
    TranscriptLine,
    VideoAnalysis,
    ViralClip,
    ViralClipGemini,
)
from backend.schemas.downloads import (
    CookiesSaveRequest,
    RawClipDownloadRequest,
    RawVideoDownloadRequest,
)
from backend.schemas.render import (
    RenderBatchRequest,
    RenderSettingsModel,
    RetryBatchRequest,
)
from backend.cpu_budget import apply_cpu_budget_to_runtime
from backend.services.download_service import (
    raw_clip_download_jobs,
    raw_download_jobs,
)
from backend.services.render_service import (
    BATCH_REQUESTS,
    RENDER_BATCHES,
)
from backend.services.system_service import auto_cleanup_expired_files


def _get_storage_cleanup_config():
    ttl_seconds = max(0, int(os.environ.get("TEMP_MAX_AGE_SECONDS", "0")))
    max_quota_gb = max(0.1, float(os.environ.get("TEMP_STORAGE_QUOTA_GB", "5.0")))
    max_quota_bytes = int(max_quota_gb * 1024 * 1024 * 1024)
    interval_seconds = max(60, int(os.environ.get("CLEANUP_INTERVAL_SECONDS", "1800")))
    return ttl_seconds, max_quota_gb, max_quota_bytes, interval_seconds


async def background_storage_cleanup_worker():
    """
    Background worker that runs periodically (default 30m, configurable via CLEANUP_INTERVAL_SECONDS):
    1. Time-based TTL is disabled by default (`TEMP_MAX_AGE_SECONDS=0`) so multi-hour curation stays cached.
    2. 5GB Max Quota ceiling (FIFO purge oldest files down to 80% when total storage exceeds quota).
    """
    # Initial pause on startup
    await asyncio.sleep(15)
    while True:
        interval_seconds = 1800
        try:
            ttl_seconds, _max_quota_gb, max_quota_bytes, interval_seconds = _get_storage_cleanup_config()
            auto_cleanup_expired_files(max_age_seconds=ttl_seconds, max_storage_bytes=max_quota_bytes)
        except Exception as e:
            logger.warning(f"[Auto-Cleanup] Background worker encountered an error: {e}")

        await asyncio.sleep(interval_seconds)


from backend.security import install_security_logging, mask_sensitive_text
from fastapi.responses import JSONResponse


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Ensure all logger handlers (including Uvicorn) have the security masking filter attached
    install_security_logging()
    cpu_budget = apply_cpu_budget_to_runtime()
    logger.info(
        f"[CPU-Budget] Preset: {cpu_budget.preset} "
        f"({cpu_budget.threads}/{cpu_budget.total_cores} threads, "
        f"~{cpu_budget.target_percent}% cap, Prewarm workers: {cpu_budget.prewarm_workers}, "
        f"BelowNormal: {cpu_budget.below_normal_priority})."
    )
    # Startup: spawn auto-cleanup background task
    ttl_seconds, max_quota_gb, _max_quota_bytes, interval_seconds = _get_storage_cleanup_config()
    ttl_label = (
        f"{ttl_seconds // 3600}h"
        if (ttl_seconds > 0 and ttl_seconds % 3600 == 0)
        else (f"{ttl_seconds}s" if ttl_seconds > 0 else "Disabled (Quota-Only)")
    )
    cleanup_task = asyncio.create_task(background_storage_cleanup_worker())
    logger.info(
        f"[Auto-Cleanup] Storage daemon active (Interval: {interval_seconds // 60}m, TTL: {ttl_label}, Quota: {max_quota_gb:g}GB)."
    )
    yield
    # Shutdown: cancel task cleanly
    cleanup_task.cancel()
    try:
        await cleanup_task
    except asyncio.CancelledError:
        pass


# Initialize FastAPI Application
app = FastAPI(
    title="OCYPUS CLIP PRO API",
    description="High-performance backend API for Ocypus Clip Pro auto-clipper and video studio",
    version="2.0.0",
    lifespan=lifespan
)

# CORS configuration supporting configurable ALLOWED_ORIGINS and local development
allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "").strip()
if allowed_origins_env:
    allow_origins = [orig.strip() for orig in allowed_origins_env.split(",") if orig.strip()]
else:
    allow_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_origin_regex=r"^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Adds standard security headers to all responses."""
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "SAMEORIGIN"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    return response


@app.exception_handler(Exception)
async def sanitized_exception_handler(request: Request, exc: Exception):
    """Catches unhandled errors, logs a redacted error string, and returns a sanitized response."""
    safe_err = mask_sensitive_text(str(exc))
    logger.error(f"Internal server error on {request.method} {request.url.path}: {safe_err}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please try again or check logs."}
    )


# Include Modular Routers
app.include_router(analyze_router)
app.include_router(render_router)
app.include_router(media_router)
app.include_router(cookies_router)
app.include_router(downloads_router)
app.include_router(system_router)

# Mount built frontend in production container if dist/ exists
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

dist_dir = Path(__file__).resolve().parent.parent / "dist"
if dist_dir.exists() and (dist_dir / "index.html").exists():
    if (dist_dir / "assets").exists():
        app.mount("/assets", StaticFiles(directory=dist_dir / "assets"), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        file_candidate = dist_dir / full_path
        if full_path and file_candidate.exists() and file_candidate.is_file():
            return FileResponse(file_candidate)
        return FileResponse(dist_dir / "index.html")
    
    logger.info("Ocypus Clip PRO production frontend mounted from dist/.")
else:
    logger.info("Ocypus Clip PRO backend routers mounted successfully.")

if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run("backend.main:app", host=host, port=port, reload=True)
