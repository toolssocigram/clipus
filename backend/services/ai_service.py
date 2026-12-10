import json
import logging
import os
import re
from typing import Iterable, List, Optional, Tuple

from google import genai

from backend.config import logger

KNOWN_FLASH_MODELS = [
    'gemini-2.5-flash',
    'gemini-2.5-flash-lite',
    'gemini-2.0-flash',
    'gemini-2.0-flash-lite',
]


def parse_gemini_model_sort_key(name: str):
    """Sort key for Gemini models: parses major and minor versions (e.g. 3.7, 3.6, 3.5, 2.5, 2.0, 1.5),
    tier (standard > lite/8b > preview/exp), so newest and most capable models come first."""
    name_clean = (name or "").split('/')[-1].lower()
    m = re.search(r'(\d+)(?:\.(\d+))?', name_clean)
    if m:
        major = int(m.group(1))
        minor = int(m.group(2)) if m.group(2) is not None else 0
    else:
        major, minor = 0, 0

    if 'lite' in name_clean or '8b' in name_clean:
        tier = 2
    elif 'exp' in name_clean or 'preview' in name_clean:
        tier = 1
    else:
        tier = 3

    return (major, minor, tier, name_clean)


def _split_key_tokens(raw: str) -> List[str]:
    """Splits comma, newline, or whitespace separated API key strings into clean tokens."""
    if not raw or not isinstance(raw, str):
        return []
    stripped = raw.strip()
    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed if str(item).strip()]
        except Exception:
            pass
    return [k.strip(" \"'") for k in re.split(r"[,\r\n\s]+", stripped) if k.strip(" \"'")]


def resolve_gemini_keys(
    api_keys: Optional[Iterable[str]] = None,
    api_key: Optional[str] = None,
    env_fallback: bool = True,
) -> List[str]:
    """Resolves deduplicated non-empty Gemini API keys in user-configured order."""
    ordered: List[str] = []
    seen = set()

    def _add(token: str) -> None:
        clean = token.strip()
        if clean and clean not in seen:
            seen.add(clean)
            ordered.append(clean)

    if api_keys:
        for entry in api_keys:
            if isinstance(entry, str):
                for tok in _split_key_tokens(entry):
                    _add(tok)

    if api_key:
        for tok in _split_key_tokens(api_key):
            _add(tok)

    if not ordered and env_fallback:
        for env_name in ("GEMINI_API_KEYS", "GEMINI_API_KEY"):
            for tok in _split_key_tokens(os.environ.get(env_name) or ""):
                _add(tok)

    return ordered


def build_gemini_key_schedule(
    keys: List[str],
    preferred_index: int = 0,
    cooldown_indices: Optional[Iterable[int]] = None,
) -> List[Tuple[int, str]]:
    """Builds `(1-based slot_num, api_key)` order starting with healthy preferred key
    and deferring temporarily cooled-down/invalid keys to the end as final fallbacks."""
    if not keys:
        return []
    total = len(keys)
    start_idx = preferred_index if 0 <= preferred_index < total else 0
    cooldown_set = {idx for idx in (cooldown_indices or []) if 0 <= idx < total}

    rotated = [(start_idx + offset) % total for offset in range(total)]
    healthy = [(idx + 1, keys[idx]) for idx in rotated if idx not in cooldown_set]
    deferred = [(idx + 1, keys[idx]) for idx in rotated if idx in cooldown_set]
    return healthy + deferred


def _list_flash_from_client(client: genai.Client) -> List[str]:
    """Queries flash models from a single Gemini client; raises on transport/auth errors."""
    discovered: List[str] = []
    exclude_keywords = [
        'tuning', 'thinking', 'vision', 'image', 'tts',
        'omni', 'customtools', 'embed', 'realtime', 'robotics'
    ]
    models_page = client.models.list()
    for m in models_page:
        name = m.name or ""
        short_name = name.split('/')[-1]
        if "gemini" in short_name.lower() and "flash" in short_name.lower():
            if m.supported_actions and "generateContent" not in m.supported_actions:
                continue
            if not any(x in short_name.lower() for x in exclude_keywords):
                if short_name not in discovered:
                    discovered.append(short_name)
    return discovered


def _finalize_flash_models(discovered: List[str]) -> List[str]:
    """Merges live discovered Flash models with known fallback presets, prioritizing proven/stable versions."""
    filtered_discovered = [m for m in discovered if "1.5" not in m.lower() and "1.0" not in m.lower()]
    combined_pool = list(dict.fromkeys(filtered_discovered + KNOWN_FLASH_MODELS))
    ordered = sorted(combined_pool, key=parse_gemini_model_sort_key, reverse=True)
    return ordered[:6]


def get_flash_models_for_key(client: genai.Client) -> List[str]:
    """Dynamically query all available flash models for the given API key.
    Discovers newer versions (e.g., 3.7, 3.6, 3.5) and earlier versions (2.5, 2.0, 1.5),
    merging with known fallback models and sorting in descending order of version/capability."""
    discovered: List[str] = []
    try:
        discovered = _list_flash_from_client(client)
    except Exception as e:
        logger.warning(f"Could not dynamically list models: {e}")

    return _finalize_flash_models(discovered)


def discover_flash_models_for_keys(clients: Iterable[genai.Client]) -> List[str]:
    """Attempts dynamic Flash model discovery across multiple clients until one responds."""
    discovered: List[str] = []
    for client in clients:
        try:
            discovered = _list_flash_from_client(client)
            if discovered:
                break
        except Exception as e:
            logger.warning(f"Could not dynamically list models for candidate key: {e}")
    return _finalize_flash_models(discovered)


def list_available_gemini_models(api_key: str = "", api_keys: Optional[List[str]] = None) -> List[str]:
    """Fetches list of available Gemini models across configured API keys, prioritizing Flash models (newest first)."""
    default_models = [
        'gemini-2.5-flash',
        'gemini-2.5-flash-lite',
        'gemini-2.0-flash',
        'gemini-2.0-flash-lite',
        'gemini-2.5-pro'
    ]
    resolved_keys = resolve_gemini_keys(api_keys=api_keys, api_key=api_key)
    if not resolved_keys or (len(resolved_keys) == 1 and resolved_keys[0].lower() == "mock"):
        return default_models

    exclude_keywords = [
        'tuning', 'thinking', 'vision', 'image', 'tts',
        'omni', 'customtools', 'embed', 'realtime', 'robotics'
    ]
    for key_to_use in resolved_keys:
        if key_to_use.lower() == "mock":
            continue
        try:
            client = genai.Client(api_key=key_to_use)
            models_page = client.models.list()

            flash_models = []
            pro_models = []
            other_models = []

            for m in models_page:
                name = m.name or ""
                if "gemini" in name.lower():
                    if m.supported_actions and "generateContent" not in m.supported_actions:
                        continue

                    short_name = name.split('/')[-1]
                    if any(x in short_name.lower() for x in exclude_keywords):
                        continue

                    if "flash" in short_name.lower():
                        if short_name not in flash_models:
                            flash_models.append(short_name)
                    elif "pro" in short_name.lower():
                        if short_name not in pro_models:
                            pro_models.append(short_name)
                    elif any(x in short_name.lower() for x in ['lite', 'exp']):
                        if short_name not in other_models:
                            other_models.append(short_name)

            # Sort flash models by version descending while prioritizing modern active fallbacks
            ordered_flash = sorted(
                list(dict.fromkeys([m for m in flash_models if "1.5" not in m.lower()] + KNOWN_FLASH_MODELS)),
                key=parse_gemini_model_sort_key,
                reverse=True
            )
            ordered_pro = sorted(pro_models, key=parse_gemini_model_sort_key, reverse=True)
            ordered_other = sorted(other_models, key=parse_gemini_model_sort_key, reverse=True)

            raw_list = ordered_flash + ordered_pro + ordered_other
            # Bubble any proven working models cleanly to the top so user's dropdown defaults to proven models
            try:
                from backend.gemini_health import get_persisted_config
                proven = get_persisted_config().get("proven_models") or []
                if proven:
                    prioritized = [m for m in proven if m in raw_list]
                    rest = [m for m in raw_list if m not in prioritized]
                    final_list = prioritized + rest
                else:
                    final_list = raw_list
            except Exception:
                final_list = raw_list
            if final_list:
                return final_list
        except Exception as e:
            logger.warning(f"Error listing models with candidate key: {e}")

    return default_models
