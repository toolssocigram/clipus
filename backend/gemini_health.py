import hashlib
import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger("cheat-clip-pro.gemini-health")

_BASE_DIR = Path(__file__).resolve().parent
_TEMP_DIR = _BASE_DIR / "temp_clips"
_HEALTH_PATH = _TEMP_DIR / "gemini_health.json"

_HEALTH_LOCK = threading.Lock()

VALID_DAILY_REST_MODES = ("pacific_midnight", "24h", "1h")
DEFAULT_DAILY_REST_MODE = "pacific_midnight"
DEFAULT_PROVEN_MODELS_ONLY = True
RPM_COOLDOWN_SECONDS = 90
PT_RESET_BUFFER_MINUTES = 5

ACTIVE_DEFAULT_FLASH_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
]


@dataclass(frozen=True)
class CooldownOutcome:
    limit_type: str  # "rpm" | "daily" | "invalid" | "not_found" | "error"
    cooldown_until_ms: Optional[int]
    key_rested: bool


def _now_ms() -> int:
    return int(time.time() * 1000)


def normalize_daily_rest_mode(mode: Optional[str]) -> str:
    cleaned = (mode or "").strip().lower()
    if cleaned in VALID_DAILY_REST_MODES:
        return cleaned
    return DEFAULT_DAILY_REST_MODE


def _us_pacific_dst_bounds_utc(year: int) -> Tuple[datetime, datetime]:
    """
    Returns (dst_start_utc, dst_end_utc) for US Pacific Time (`America/Los_Angeles`)
    using the post-2007 rule: 2nd Sunday of March 02:00 PST (=10:00 UTC) to
    1st Sunday of November 02:00 PDT (=09:00 UTC), without requiring system `tzdata`.
    """
    mar1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    days_to_first_sun_mar = (6 - mar1.weekday()) % 7
    second_sun_mar = 1 + days_to_first_sun_mar + 7
    dst_start_utc = datetime(year, 3, second_sun_mar, 10, 0, tzinfo=timezone.utc)

    nov1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    days_to_first_sun_nov = (6 - nov1.weekday()) % 7
    first_sun_nov = 1 + days_to_first_sun_nov
    dst_end_utc = datetime(year, 11, first_sun_nov, 9, 0, tzinfo=timezone.utc)
    return dst_start_utc, dst_end_utc


def _pacific_utc_offset(utc_dt: datetime) -> timedelta:
    dst_start, dst_end = _us_pacific_dst_bounds_utc(utc_dt.year)
    if dst_start <= utc_dt < dst_end:
        return timedelta(hours=-7)
    return timedelta(hours=-8)


def get_next_pacific_midnight_ms(now_ms: Optional[int] = None) -> int:
    """
    Computes epoch milliseconds for the next 00:05 US Pacific Time
    (right after Google Gemini resets Free Tier RPD quotas).
    """
    cur_ms = now_ms if now_ms is not None else _now_ms()
    utc_now = datetime.fromtimestamp(cur_ms / 1000.0, tz=timezone.utc)
    cur_offset = _pacific_utc_offset(utc_now)
    pt_now = utc_now + cur_offset

    # Next local Pacific calendar day at 00:05 PT
    next_pt_date = pt_now.date() + timedelta(days=1)
    naive_target = datetime(
        next_pt_date.year, next_pt_date.month, next_pt_date.day, 0, PT_RESET_BUFFER_MINUTES, 0
    )
    # Approximate UTC using UTC-8 first then refine offset for that target instant (DST transition days)
    approx_utc = naive_target.replace(tzinfo=timezone.utc) - cur_offset
    target_offset = _pacific_utc_offset(approx_utc)
    exact_utc = naive_target.replace(tzinfo=timezone.utc) - target_offset
    if int(exact_utc.timestamp() * 1000) <= cur_ms:
        next_pt_date = next_pt_date + timedelta(days=1)
        naive_target = datetime(
            next_pt_date.year, next_pt_date.month, next_pt_date.day, 0, PT_RESET_BUFFER_MINUTES, 0
        )
        exact_utc = naive_target.replace(tzinfo=timezone.utc) - _pacific_utc_offset(
            naive_target.replace(tzinfo=timezone.utc) + timedelta(hours=8)
        )
    return int(exact_utc.timestamp() * 1000)


def compute_cooldown_until_ms(
    limit_type: str,
    daily_rest_mode: str = DEFAULT_DAILY_REST_MODE,
    retry_delay_sec: Optional[float] = None,
    now_ms: Optional[int] = None,
) -> int:
    cur_ms = now_ms if now_ms is not None else _now_ms()
    if limit_type == "daily":
        mode = normalize_daily_rest_mode(daily_rest_mode)
        if mode == "24h":
            return cur_ms + (24 * 3600 * 1000)
        if mode == "1h":
            return cur_ms + (3600 * 1000)
        return get_next_pacific_midnight_ms(cur_ms)

    wait_sec = RPM_COOLDOWN_SECONDS
    if retry_delay_sec is not None and retry_delay_sec > 0:
        wait_sec = max(45, min(300, int(round(retry_delay_sec)) + 5))
    return cur_ms + (wait_sec * 1000)


def classify_gemini_quota_detail(err_text: str) -> Tuple[str, Optional[float]]:
    """
    Analyzes a 429 / RESOURCE_EXHAUSTED error message from Google GenAI SDK to distinguish:
    - 'daily': daily request quota (RPD) or free_tier_requests exhausted / limit: 0
    - 'rpm': per-minute / burst rate limit (RPM / TPM)
    Returns `(limit_type, optional_retry_delay_seconds)`.
    """
    lower = (err_text or "").lower()
    retry_sec: Optional[float] = None
    m_retry = re.search(r"retry(?:\s*in|delay)?[\s:\"']+([0-9]+(?:\.[0-9]+)?)\s*s", lower)
    if m_retry:
        try:
            retry_sec = float(m_retry.group(1))
        except ValueError:
            retry_sec = None

    has_rpm_hint = any(
        tok in lower
        for tok in ("perminute", "per_minute", "per minute", "requestsperminute", "tokensperminute", "persecond", "rpm", "tpm")
    )
    has_daily_hint = any(
        tok in lower
        for tok in (
            "perday",
            "per_day",
            "per day",
            "requestsperday",
            "generaterequestsperday",
            "daily",
            "limit: 0",
            "limit:0",
        )
    )
    if not has_daily_hint and "free_tier" in lower and not has_rpm_hint:
        # Gemini free_tier_requests quota exceeded without PerMinute marker is almost always RPD or limit=0
        if "requests" in lower and retry_sec is None:
            has_daily_hint = True

    if has_daily_hint and not has_rpm_hint:
        return "daily", retry_sec
    if has_daily_hint and retry_sec is not None and retry_sec > 180:
        return "daily", retry_sec
    return "rpm", retry_sec


def is_persistable_api_key(api_key: Optional[str]) -> bool:
    clean = (api_key or "").strip()
    if len(clean) < 20:
        return False
    low = clean.lower()
    if low.startswith(("mock", "test", "key-", "bad-", "good-", "dummy")):
        return False
    return True


def key_fingerprint(api_key: str) -> str:
    return hashlib.sha256(api_key.strip().encode("utf-8")).hexdigest()[:16]


def _default_state() -> Dict[str, Any]:
    return {
        "daily_rest_mode": DEFAULT_DAILY_REST_MODE,
        "last_working_model": None,
        "proven_models_only": DEFAULT_PROVEN_MODELS_ONLY,
        "model_stats": {},
        "key_health": {},
    }


def _load_state_unlocked() -> Dict[str, Any]:
    try:
        if _HEALTH_PATH.exists():
            data = json.loads(_HEALTH_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                base = _default_state()
                base.update(data)
                if not isinstance(base.get("model_stats"), dict):
                    base["model_stats"] = {}
                if not isinstance(base.get("key_health"), dict):
                    base["key_health"] = {}
                base["daily_rest_mode"] = normalize_daily_rest_mode(base.get("daily_rest_mode"))
                return base
    except Exception as exc:
        logger.debug(f"[Gemini-Health] Could not load state: {exc}")
    return _default_state()


def _save_state_unlocked(state: Dict[str, Any]) -> None:
    try:
        _TEMP_DIR.mkdir(parents=True, exist_ok=True)
        _HEALTH_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning(f"[Gemini-Health] Could not save state: {exc}")


def _prune_expired_unlocked(state: Dict[str, Any], now_ms: Optional[int] = None) -> bool:
    cur_ms = now_ms if now_ms is not None else _now_ms()
    changed = False
    kh = state.get("key_health") or {}
    for fp, entry in list(kh.items()):
        if not isinstance(entry, dict):
            del kh[fp]
            changed = True
            continue
        k_until = int(entry.get("key_until_ms") or 0)
        if k_until > 0 and k_until <= cur_ms:
            entry["key_until_ms"] = 0
            entry.pop("limit_type", None)
            changed = True
        models_map = entry.get("models")
        if isinstance(models_map, dict):
            for m_name, m_info in list(models_map.items()):
                if not isinstance(m_info, dict) or int(m_info.get("until_ms") or 0) <= cur_ms:
                    del models_map[m_name]
                    changed = True
    return changed


def get_persisted_config() -> Dict[str, Any]:
    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        if _prune_expired_unlocked(state):
            _save_state_unlocked(state)
        return {
            "daily_rest_mode": state.get("daily_rest_mode", DEFAULT_DAILY_REST_MODE),
            "last_working_model": state.get("last_working_model"),
            "proven_models_only": bool(state.get("proven_models_only", DEFAULT_PROVEN_MODELS_ONLY)),
            "proven_models": _ordered_proven_models_unlocked(state),
        }


def update_persisted_config(
    daily_rest_mode: Optional[str] = None,
    proven_models_only: Optional[bool] = None,
) -> Dict[str, Any]:
    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        if daily_rest_mode is not None:
            state["daily_rest_mode"] = normalize_daily_rest_mode(daily_rest_mode)
        if proven_models_only is not None:
            state["proven_models_only"] = bool(proven_models_only)
        _save_state_unlocked(state)
        return {
            "daily_rest_mode": state["daily_rest_mode"],
            "last_working_model": state.get("last_working_model"),
            "proven_models_only": bool(state.get("proven_models_only", DEFAULT_PROVEN_MODELS_ONLY)),
            "proven_models": _ordered_proven_models_unlocked(state),
        }


def _ordered_proven_models_unlocked(state: Dict[str, Any]) -> List[str]:
    stats = state.get("model_stats") or {}
    last_ok = state.get("last_working_model")
    candidates: List[Tuple[int, int, int, str]] = []
    for m_name, m_meta in stats.items():
        if not isinstance(m_meta, dict):
            continue
        succ = int(m_meta.get("success") or 0)
        if succ <= 0:
            continue
        # Deprioritize if recently 404 after last success
        last_ok_ms = int(m_meta.get("last_success_ms") or 0)
        is_last = 1 if (last_ok and m_name == last_ok) else 0
        candidates.append((is_last, last_ok_ms, succ, m_name))
    candidates.sort(reverse=True)
    return [item[3] for item in candidates]


def record_gemini_success(api_key: Optional[str], model_name: str) -> Dict[str, Any]:
    """Records a successful Gemini generation and promotes `model_name` as sticky default."""
    if not is_persistable_api_key(api_key):
        return {
            "last_working_model": model_name,
            "proven_models": [model_name] if model_name else [],
        }
    now_ms = _now_ms()
    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        stats = state.setdefault("model_stats", {})
        m_entry = stats.setdefault(model_name, {"success": 0, "fail_404": 0, "last_success_ms": 0})
        m_entry["success"] = int(m_entry.get("success") or 0) + 1
        m_entry["last_success_ms"] = now_ms
        m_entry["fail_404"] = 0
        state["last_working_model"] = model_name

        fp = key_fingerprint(api_key or "")
        kh = state.setdefault("key_health", {})
        k_entry = kh.setdefault(fp, {"key_until_ms": 0, "invalid": False, "models": {}})
        k_entry["invalid"] = False
        k_entry["key_until_ms"] = 0
        k_entry.pop("limit_type", None)
        if isinstance(k_entry.get("models"), dict):
            k_entry["models"].pop(model_name, None)

        _save_state_unlocked(state)
        return {
            "last_working_model": state["last_working_model"],
            "proven_models": _ordered_proven_models_unlocked(state),
        }


def record_gemini_failure(
    api_key: Optional[str],
    model_name: str,
    category: str,
    err_text: str,
    daily_rest_mode: Optional[str] = None,
) -> CooldownOutcome:
    """
    Updates persisted cooldowns / failure statistics and computes the exact rest duration.
    Only persists key records when `api_key` looks like a real user key (skipping short test mocks).
    """
    now_ms = _now_ms()
    if category == "quota":
        limit_type, retry_sec = classify_gemini_quota_detail(err_text)
    elif category == "invalid":
        limit_type, retry_sec = "invalid", None
    elif category == "not_found":
        limit_type, retry_sec = "not_found", None
    else:
        limit_type, retry_sec = "error", None

    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        active_mode = normalize_daily_rest_mode(daily_rest_mode or state.get("daily_rest_mode"))
        until_ms: Optional[int] = None
        if limit_type in ("rpm", "daily"):
            until_ms = compute_cooldown_until_ms(
                limit_type,
                daily_rest_mode=active_mode,
                retry_delay_sec=retry_sec,
                now_ms=now_ms,
            )

        if not is_persistable_api_key(api_key):
            return CooldownOutcome(
                limit_type=limit_type,
                cooldown_until_ms=until_ms,
                key_rested=(category == "invalid" or limit_type == "daily"),
            )

        if daily_rest_mode:
            state["daily_rest_mode"] = active_mode

        if category == "not_found":
            stats = state.setdefault("model_stats", {})
            m_entry = stats.setdefault(model_name, {"success": 0, "fail_404": 0, "last_success_ms": 0})
            m_entry["fail_404"] = int(m_entry.get("fail_404") or 0) + 1

        key_rested = False
        fp = key_fingerprint(api_key or "")
        kh = state.setdefault("key_health", {})
        k_entry = kh.setdefault(fp, {"key_until_ms": 0, "invalid": False, "models": {}})
        models_map = k_entry.setdefault("models", {})
        if category == "invalid":
            k_entry["invalid"] = True
            key_rested = True
        elif limit_type in ("rpm", "daily") and until_ms is not None:
            models_map[model_name] = {
                "until_ms": until_ms,
                "limit_type": limit_type,
            }
            if limit_type == "daily":
                existing_until = int(k_entry.get("key_until_ms") or 0)
                if until_ms > existing_until:
                    k_entry["key_until_ms"] = until_ms
                k_entry["limit_type"] = "daily"
                key_rested = True

        _save_state_unlocked(state)
        return CooldownOutcome(
            limit_type=limit_type,
            cooldown_until_ms=until_ms,
            key_rested=key_rested,
        )


def mark_key_rested(
    api_key: Optional[str],
    limit_type: str = "daily",
    daily_rest_mode: Optional[str] = None,
) -> Optional[int]:
    """Escalates a key to full key-level rest (e.g. after all models on that key hit 429)."""
    now_ms = _now_ms()
    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        active_mode = normalize_daily_rest_mode(daily_rest_mode or state.get("daily_rest_mode"))
        until_ms = compute_cooldown_until_ms(limit_type, daily_rest_mode=active_mode, now_ms=now_ms)
        if is_persistable_api_key(api_key):
            fp = key_fingerprint(api_key or "")
            kh = state.setdefault("key_health", {})
            k_entry = kh.setdefault(fp, {"key_until_ms": 0, "invalid": False, "models": {}})
            k_entry["key_until_ms"] = max(int(k_entry.get("key_until_ms") or 0), until_ms)
            k_entry["limit_type"] = limit_type
            _save_state_unlocked(state)
        return until_ms


def get_resting_key_indices(keys: List[str]) -> List[int]:
    """Returns 0-based indices of persistable keys currently in cooldown or marked invalid."""
    if not keys:
        return []
    now_ms = _now_ms()
    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        if _prune_expired_unlocked(state, now_ms):
            _save_state_unlocked(state)
        kh = state.get("key_health") or {}
        resting: List[int] = []
        for idx, k in enumerate(keys):
            if not is_persistable_api_key(k):
                continue
            entry = kh.get(key_fingerprint(k))
            if not isinstance(entry, dict):
                continue
            if entry.get("invalid") or int(entry.get("key_until_ms") or 0) > now_ms:
                resting.append(idx)
        return resting


def is_key_model_resting(api_key: Optional[str], model_name: str) -> bool:
    if not is_persistable_api_key(api_key):
        return False
    now_ms = _now_ms()
    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        if _prune_expired_unlocked(state, now_ms):
            _save_state_unlocked(state)
        entry = (state.get("key_health") or {}).get(key_fingerprint(api_key or ""))
        if not isinstance(entry, dict):
            return False
        if entry.get("invalid") or int(entry.get("key_until_ms") or 0) > now_ms:
            return True
        m_info = (entry.get("models") or {}).get(model_name)
        return bool(isinstance(m_info, dict) and int(m_info.get("until_ms") or 0) > now_ms)


def build_prioritized_models(
    requested_model: str,
    discovered_flash: List[str],
    client_proven: Optional[List[str]] = None,
    proven_only: Optional[bool] = None,
    fallback_pool: Optional[List[str]] = None,
) -> List[str]:
    """
    Orders candidate Gemini Flash models with proven working models prioritized at the front.
    When `proven_only` is True and at least 1 proven working model exists, restricts candidates
    to proven working models (respecting requested_model only if proven or nothing else proven).
    """
    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        stats = state.get("model_stats") or {}
        disk_proven = _ordered_proven_models_unlocked(state)
        use_proven_only = bool(proven_only if proven_only is not None else state.get("proven_models_only", DEFAULT_PROVEN_MODELS_ONLY))
        last_ok = state.get("last_working_model")

    combined_proven = list(dict.fromkeys([m.strip() for m in (client_proven or []) if m and m.strip()] + disk_proven))
    # Exclude models that consistently returned 404 with 0 recorded successes
    dead_models = {
        m_name
        for m_name, m_meta in stats.items()
        if isinstance(m_meta, dict) and int(m_meta.get("fail_404") or 0) >= 2 and int(m_meta.get("success") or 0) == 0
    }

    if use_proven_only and combined_proven:
        ordered: List[str] = []
        if requested_model and requested_model in combined_proven and requested_model not in dead_models:
            ordered.append(requested_model)
        elif last_ok and last_ok in combined_proven and last_ok not in dead_models:
            ordered.append(last_ok)
        for pm in combined_proven:
            if pm not in ordered and pm not in dead_models:
                ordered.append(pm)
        if ordered:
            return ordered[:4]

    pool_defaults = list(fallback_pool or ACTIVE_DEFAULT_FLASH_MODELS)
    models_to_try: List[str] = []

    is_legacy_req = bool(
        requested_model
        and any(v in requested_model.lower() for v in ("1.0", "1.5", "pro-vision"))
    )
    if discovered_flash and requested_model not in discovered_flash and is_legacy_req:
        models_to_try.append(discovered_flash[0])
    elif requested_model and requested_model not in dead_models:
        models_to_try.append(requested_model)
    elif is_legacy_req and discovered_flash:
        models_to_try.append(discovered_flash[0])

    # Promote proven working models right at/near the top before unverified models
    for pm in combined_proven:
        if pm not in models_to_try and pm not in dead_models:
            models_to_try.append(pm)

    for fm in discovered_flash:
        if fm not in models_to_try and fm not in dead_models and "1.5" not in fm.lower():
            models_to_try.append(fm)

    for km in pool_defaults:
        if km not in models_to_try and km not in dead_models:
            models_to_try.append(km)

    if not models_to_try and requested_model:
        models_to_try.append(requested_model)
    return models_to_try[:4]


def get_health_status_for_keys(keys: List[str]) -> Dict[str, Any]:
    now_ms = _now_ms()
    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        if _prune_expired_unlocked(state, now_ms):
            _save_state_unlocked(state)
        kh = state.get("key_health") or {}
        mode = state.get("daily_rest_mode", DEFAULT_DAILY_REST_MODE)

        key_statuses: List[Dict[str, Any]] = []
        for idx, k in enumerate(keys):
            entry = kh.get(key_fingerprint(k)) if is_persistable_api_key(k) else None
            if not isinstance(entry, dict):
                key_statuses.append({
                    "slot": idx + 1,
                    "status": "ready",
                    "limit_type": None,
                    "cooldown_until_ms": None,
                    "rested_models": [],
                })
                continue
            is_invalid = bool(entry.get("invalid"))
            k_until = int(entry.get("key_until_ms") or 0)
            is_resting = k_until > now_ms
            rested_models = [
                m_name
                for m_name, m_info in (entry.get("models") or {}).items()
                if isinstance(m_info, dict) and int(m_info.get("until_ms") or 0) > now_ms
            ]
            key_statuses.append({
                "slot": idx + 1,
                "status": "invalid" if is_invalid else ("quota" if is_resting else "ready"),
                "limit_type": entry.get("limit_type") if is_resting else None,
                "cooldown_until_ms": k_until if is_resting else None,
                "rested_models": rested_models,
            })

        return {
            "daily_rest_mode": mode,
            "next_pacific_reset_ms": get_next_pacific_midnight_ms(now_ms),
            "last_working_model": state.get("last_working_model"),
            "proven_models_only": bool(state.get("proven_models_only", DEFAULT_PROVEN_MODELS_ONLY)),
            "proven_models": _ordered_proven_models_unlocked(state),
            "keys": key_statuses,
        }


def reset_key_health(
    api_key: Optional[str] = None,
    reset_all: bool = False,
    clear_models: bool = False,
) -> Dict[str, Any]:
    with _HEALTH_LOCK:
        state = _load_state_unlocked()
        kh = state.setdefault("key_health", {})
        if reset_all:
            kh.clear()
        elif api_key and is_persistable_api_key(api_key):
            kh.pop(key_fingerprint(api_key), None)
        if clear_models:
            state["model_stats"] = {}
            state["last_working_model"] = None
        _save_state_unlocked(state)
        return {
            "success": True,
            "last_working_model": state.get("last_working_model"),
            "proven_models": _ordered_proven_models_unlocked(state),
        }
