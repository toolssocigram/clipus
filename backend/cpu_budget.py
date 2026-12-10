import contextlib
import json
import logging
import math
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

logger = logging.getLogger("cheat-clip-pro.cpu-budget")

CpuPreset = Literal["eco", "balanced", "max"]
VALID_CPU_PRESETS = ("eco", "balanced", "max")
DEFAULT_CPU_PRESET: CpuPreset = "balanced"

_BASE_DIR = Path(__file__).resolve().parent
_TEMP_DIR = _BASE_DIR / "temp_clips"
_CONFIG_PATH = _TEMP_DIR / "cpu_preset.json"

_PRESET_LOCK = threading.Lock()
_HEAVY_JOB_COND = threading.Condition()
_ACTIVE_HEAVY_JOBS = 0
_THREAD_GUARD_TLS = threading.local()
_CACHED_PRESET: Optional[CpuPreset] = None


@dataclass(frozen=True)
class CpuBudget:
    preset: CpuPreset
    total_cores: int
    threads: int
    target_percent: int
    ffmpeg_threads: int
    ffmpeg_filter_threads: int
    prewarm_workers: int
    frame_yield_sleep: float
    yield_every_n_frames: int
    heavy_concurrency: int
    below_normal_priority: bool


def normalize_cpu_preset(value: Optional[str]) -> CpuPreset:
    cleaned = (value or "").strip().lower()
    if cleaned in VALID_CPU_PRESETS:
        return cleaned  # type: ignore[return-value]
    return DEFAULT_CPU_PRESET


def _read_preset_from_disk() -> CpuPreset:
    env_override = os.environ.get("OCYPUS_CPU_PRESET")
    if env_override and env_override.strip().lower() in VALID_CPU_PRESETS:
        return normalize_cpu_preset(env_override)
    try:
        if _CONFIG_PATH.exists():
            data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return normalize_cpu_preset(data.get("preset"))
    except Exception as exc:
        logger.debug(f"[CPU-Budget] Could not read persisted preset: {exc}")
    return DEFAULT_CPU_PRESET


def _write_preset_to_disk(preset: CpuPreset) -> None:
    try:
        _TEMP_DIR.mkdir(parents=True, exist_ok=True)
        _CONFIG_PATH.write_text(json.dumps({"preset": preset}, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning(f"[CPU-Budget] Could not persist preset '{preset}': {exc}")


def get_active_cpu_preset() -> CpuPreset:
    global _CACHED_PRESET
    with _PRESET_LOCK:
        if _CACHED_PRESET is None:
            _CACHED_PRESET = _read_preset_from_disk()
        return _CACHED_PRESET


def compute_cpu_budget(preset: Optional[str] = None, total_cores: Optional[int] = None) -> CpuBudget:
    resolved_preset = normalize_cpu_preset(preset) if preset is not None else get_active_cpu_preset()
    cores = max(1, int(total_cores if total_cores is not None else (os.cpu_count() or 4)))

    if resolved_preset == "eco":
        threads = max(1, math.floor(cores * 0.50))
        return CpuBudget(
            preset="eco",
            total_cores=cores,
            threads=threads,
            target_percent=50,
            ffmpeg_threads=threads,
            ffmpeg_filter_threads=max(1, threads // 2),
            prewarm_workers=1,
            frame_yield_sleep=0.012,
            yield_every_n_frames=1,
            heavy_concurrency=1,
            below_normal_priority=True,
        )

    if resolved_preset == "max":
        return CpuBudget(
            preset="max",
            total_cores=cores,
            threads=cores,
            target_percent=100,
            ffmpeg_threads=0,
            ffmpeg_filter_threads=0,
            prewarm_workers=min(4, max(2, cores // 2)),
            frame_yield_sleep=0.0,
            yield_every_n_frames=0,
            heavy_concurrency=2,
            below_normal_priority=False,
        )

    # Default 'balanced': target ~75-80% while reserving at least 1 core for OS & Browser preview when >=3 cores
    if cores >= 3:
        threads = max(1, min(cores - 1, math.floor(cores * 0.80)))
    elif cores == 2:
        threads = 1
    else:
        threads = 1

    return CpuBudget(
        preset="balanced",
        total_cores=cores,
        threads=threads,
        target_percent=80,
        ffmpeg_threads=threads,
        ffmpeg_filter_threads=max(1, threads // 2),
        prewarm_workers=1 if threads <= 3 else 2,
        frame_yield_sleep=0.004,
        yield_every_n_frames=2,
        heavy_concurrency=1,
        below_normal_priority=True,
    )


def get_cpu_budget() -> CpuBudget:
    return compute_cpu_budget(get_active_cpu_preset())


def apply_opencv_thread_cap(budget: Optional[CpuBudget] = None) -> None:
    b = budget or get_cpu_budget()
    cv2_mod = sys.modules.get("cv2")
    if cv2_mod is None:
        return
    try:
        cv2_mod.setNumThreads(0 if b.preset == "max" else b.threads)
    except Exception:
        pass


def apply_torch_thread_cap(budget: Optional[CpuBudget] = None) -> None:
    b = budget or get_cpu_budget()
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        torch_mod.set_num_threads(b.threads)
    except Exception:
        pass
    try:
        torch_mod.set_num_interop_threads(1 if b.preset != "max" else max(1, b.threads // 2))
    except Exception:
        # PyTorch raises RuntimeError if interop parallel work already started; ignore cleanly
        pass


def apply_cpu_budget_to_runtime(preset: Optional[str] = None) -> CpuBudget:
    budget = compute_cpu_budget(preset)
    thread_str = str(budget.threads)
    for var_name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[var_name] = thread_str

    apply_opencv_thread_cap(budget)
    apply_torch_thread_cap(budget)
    return budget


def set_active_cpu_preset(preset: str, persist: bool = True) -> CpuBudget:
    global _CACHED_PRESET
    normalized = normalize_cpu_preset(preset)
    with _PRESET_LOCK:
        _CACHED_PRESET = normalized
        if persist:
            _write_preset_to_disk(normalized)
    budget = apply_cpu_budget_to_runtime(normalized)
    with _HEAVY_JOB_COND:
        _HEAVY_JOB_COND.notify_all()
    logger.info(
        f"[CPU-Budget] Applied preset '{budget.preset}' ({budget.threads}/{budget.total_cores} threads, ~{budget.target_percent}% cap)."
    )
    return budget


def get_cpu_preset_summary() -> Dict[str, Any]:
    budget = get_cpu_budget()
    presets_meta = []
    for p_key in VALID_CPU_PRESETS:
        b = compute_cpu_budget(p_key, total_cores=budget.total_cores)
        presets_meta.append(
            {
                "id": b.preset,
                "threads": b.threads,
                "total_cores": b.total_cores,
                "target_percent": b.target_percent,
                "prewarm_workers": b.prewarm_workers,
                "below_normal_priority": b.below_normal_priority,
            }
        )
    return {
        "preset": budget.preset,
        "total_cores": budget.total_cores,
        "effective_threads": budget.threads,
        "target_percent": budget.target_percent,
        "prewarm_workers": budget.prewarm_workers,
        "below_normal_priority": budget.below_normal_priority,
        "available_presets": presets_meta,
    }


def get_subprocess_creationflags() -> int:
    if os.name == "nt" and get_cpu_budget().below_normal_priority:
        return int(getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000))
    return 0


def inject_ffmpeg_thread_args(cmd: List[str], include_filter_threads: bool = True) -> List[str]:
    """
    Normalizes an FFmpeg CLI command to obey the active CPU budget:
    - Updates/clamps any explicit `-threads` flags inside cmd.
    - Injects global `-threads` and optional `-filter_threads` right after the executable.
    """
    if not cmd:
        return cmd
    budget = get_cpu_budget()
    out = list(cmd)
    if budget.ffmpeg_threads <= 0:
        # In 'max' mode, expand any artificial -threads <= 2 cap (such as cpu preset default) to all cores
        i = 0
        while i < len(out):
            if out[i] == "-threads" and i + 1 < len(out):
                out[i + 1] = str(budget.threads)
                i += 2
                continue
            i += 1
        return out

    thread_str = str(budget.ffmpeg_threads)
    filter_str = str(budget.ffmpeg_filter_threads)

    # Update any explicit -threads / -filter_threads already present
    i = 0
    has_global_threads = False
    has_filter_threads = False
    while i < len(out):
        if out[i] == "-threads" and i + 1 < len(out):
            out[i + 1] = thread_str
            if i <= 3:
                has_global_threads = True
            i += 2
            continue
        if out[i] == "-filter_threads" and i + 1 < len(out):
            out[i + 1] = filter_str
            has_filter_threads = True
            i += 2
            continue
        i += 1

    # Insert global thread flags immediately after the executable (index 1)
    exe_name = os.path.basename(str(out[0])).lower()
    if "ffmpeg" in exe_name:
        inject_args: List[str] = []
        if not has_global_threads:
            inject_args.extend(["-threads", thread_str])
        if include_filter_threads and not has_filter_threads and budget.ffmpeg_filter_threads > 0:
            inject_args.extend(["-filter_threads", filter_str])
        if inject_args:
            out[1:1] = inject_args
    return out


@contextlib.contextmanager
def heavy_cpu_guard():
    """
    Re-entrant per-thread semaphore that serializes CPU-intensive stages
    (Whisper, OpenCV tracking, heavy FFmpeg) under eco/balanced presets so
    concurrent requests queue gracefully instead of pinning 100% CPU.
    """
    global _ACTIVE_HEAVY_JOBS
    depth = getattr(_THREAD_GUARD_TLS, "depth", 0)
    if depth > 0:
        _THREAD_GUARD_TLS.depth = depth + 1
        try:
            yield
        finally:
            _THREAD_GUARD_TLS.depth = depth
        return

    with _HEAVY_JOB_COND:
        while _ACTIVE_HEAVY_JOBS >= get_cpu_budget().heavy_concurrency:
            _HEAVY_JOB_COND.wait(timeout=0.5)
        _ACTIVE_HEAVY_JOBS += 1
    _THREAD_GUARD_TLS.depth = 1
    try:
        yield
    finally:
        _THREAD_GUARD_TLS.depth = 0
        with _HEAVY_JOB_COND:
            _ACTIVE_HEAVY_JOBS = max(0, _ACTIVE_HEAVY_JOBS - 1)
            _HEAVY_JOB_COND.notify_all()
