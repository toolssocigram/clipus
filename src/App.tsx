import { useState, useEffect, useRef, useMemo, useCallback, lazy, Suspense } from 'react';
import { HeatmapTimeline } from './components/HeatmapTimeline';
import { LanguageSwitcher } from './components/LanguageSwitcher';
import { ThemeSwitcher } from './components/ThemeSwitcher';
import { resilientFetch } from './utils/api';
import { getStoredCookies, hasStoredCookies } from './utils/cookieUtils';
import { extractAudioFromVideoClient } from './utils/audioExtractor';
import { renderClipClientSide, triggerBrowserDownload } from './services/clientRenderer';
import { renderClipWebCodecs, isWebCodecsGpuSupported } from './services/webcodecsRenderer';
import { buildCaptionChunksForClip } from './services/captionUtils';
import { isMobileDevice, requestWakeLock, releaseWakeLock } from './utils/deviceUtils';
import { computeClipFrameTimestamp, getSavedHookFramePrefs, prewarmClipFramesBatch } from './utils/framePrewarm';
import { LayoutMetricsSync } from './utils/layoutMetricsSync';
import { useLanguage } from './locales';
import { HackerApiKeyInput } from './components/HackerApiKeyInput';
import { ManualClipBuilder } from './components/ManualClipBuilder';
import { extractTopRetentionPeaks, parseFlexibleTime } from './utils/manualClipUtils';
import {
  AUTO_PROCESS_STORAGE_KEY,
  AUTO_SYNC_AUDIO_STORAGE_KEY,
  CPU_PRESET_STORAGE_KEY,
  TRACKING_SCOPE_STORAGE_KEY,
  getClipKey,
  loadBoolPref,
  loadCpuPresetPref,
  loadSyncedClipKeysSet,
  loadTrackedClipsMap,
  loadTrackingScopePref,
  saveTrackedClipsMap,
  syncClipAudioFromResults,
  trackClipFramingFromResults,
  type ClipTrackRecord,
} from './utils/clipPrepPipeline';

// Lazy-loaded modal and heavy studio components to minimize initial bundle size and speed up page load
const ClipStudioSection = lazy(() =>
  import('./components/ClipStudioSection').then(m => ({ default: m.ClipStudioSection }))
);
const CookiesModal = lazy(() =>
  import('./components/CookiesModal').then(m => ({ default: m.CookiesModal }))
);
const CookieWarningModal = lazy(() =>
  import('./components/CookieWarningModal').then(m => ({ default: m.CookieWarningModal }))
);
const ClipTrimmerModal = lazy(() =>
  import('./components/ClipTrimmerModal').then(m => ({ default: m.ClipTrimmerModal }))
);
const AppUpdateModal = lazy(() =>
  import('./components/AppUpdateModal').then(m => ({ default: m.AppUpdateModal }))
);
import {
  Play,
  Download,
  RotateCw,
  Copy,
  Check,
  ChevronDown,
  ChevronUp,
  Bot,
  Bookmark,
  FileText,
  AlertTriangle,
  Upload,
  CheckCircle2,
  Clock,
  ExternalLink,
  X,
  Trash2,
  Heart,
  RefreshCw,
  Layers,
  ChevronRight,
  FileVideo,
  Film,
  Scissors,
  Sparkles,
  Plus
} from 'lucide-react';
import type {
  AnalyzeResponse,
  ViralClip,
  RenderSettings,
  BatchRenderProgress,
  CpuPresetOption,
  CpuPresetSummary,
  DurationPreset,
  TrackingScopeOption,
} from './types';

// Declare YT global variables for TypeScript
declare global {
  interface Window {
    YT: any;
    onYouTubeIframeAPIReady: (() => void) | undefined;
  }
}

const VALID_DURATION_PRESETS: DurationPreset[] = ['15s', '30s', '60s', '90s', '120s', '180s', 'auto'];

const GEMINI_COOLDOWN_META_KEY = 'ocypus_gemini_cooldown_meta_v1';
const GEMINI_PROVEN_MODELS_KEY = 'ocypus_gemini_proven_models_v1';
const GEMINI_LAST_WORKING_MODEL_KEY = 'ocypus_gemini_last_working_model_v1';
const GEMINI_PROVEN_ONLY_KEY = 'ocypus_gemini_proven_only_v1';
const GEMINI_DAILY_REST_MODE_KEY = 'ocypus_gemini_daily_rest_mode_v1';

type GeminiRestMode = 'pacific_midnight' | '24h' | '1h';
interface StoredGeminiKeyMeta {
  untilMs?: number;
  limitType?: 'rpm' | 'daily' | 'invalid';
  status?: 'ok' | 'quota' | 'invalid' | 'error';
}

function readStoredGeminiKeyMeta(): Record<string, StoredGeminiKeyMeta> {
  try {
    const raw = localStorage.getItem(GEMINI_COOLDOWN_META_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, StoredGeminiKeyMeta>;
    const now = Date.now();
    const cleaned: Record<string, StoredGeminiKeyMeta> = {};
    for (const [k, v] of Object.entries(parsed || {})) {
      if (!v || typeof v !== 'object') continue;
      if (v.status === 'invalid') {
        cleaned[k] = v;
      } else if (typeof v.untilMs === 'number' && v.untilMs > now) {
        cleaned[k] = v;
      }
    }
    return cleaned;
  } catch {
    return {};
  }
}

function writeStoredGeminiKeyMeta(meta: Record<string, StoredGeminiKeyMeta>): void {
  try {
    localStorage.setItem(GEMINI_COOLDOWN_META_KEY, JSON.stringify(meta));
  } catch {
    // Ignore private mode storage failures
  }
}

function formatRestDurationCompact(untilMs: number, nowMs: number, langUnitHour = 'j'): string {
  const diffMin = Math.max(1, Math.ceil((untilMs - nowMs) / 60000));
  if (diffMin >= 60) {
    const hrs = Math.floor(diffMin / 60);
    const mins = diffMin % 60;
    return mins > 0 ? `${hrs}${langUnitHour} ${mins}m` : `${hrs}${langUnitHour}`;
  }
  return `${diffMin}m`;
}

const OCYPUS_ACTIVE_SESSION_KEY = 'ocypus_active_session_v1';

interface PersistedUploadedVideoInfo {
  videoId: string;
  filename: string;
  savedName: string;
  duration: number;
  videoUrl: string;
  filePath: string;
  width: number;
  height: number;
}

interface PersistedWorkspaceSession {
  workflowTab: 'source' | 'clips' | 'clipper' | 'history';
  sourceMode: 'youtube' | 'twitch' | 'gdrive' | 'upload';
  url: string;
  gdriveUrl: string;
  twitchUrl: string;
  uploadedVideoInfo: PersistedUploadedVideoInfo | null;
  cacheKey: string;
  activeClipKey: string;
  activeBatchId: string;
  updatedAt: number;
}

interface InitialWorkspaceSessionState {
  workflowTab: 'source' | 'clips' | 'clipper' | 'history';
  sourceMode: 'youtube' | 'twitch' | 'gdrive' | 'upload';
  url: string;
  gdriveUrl: string;
  twitchUrl: string;
  uploadedVideoInfo: PersistedUploadedVideoInfo | null;
  cacheKey: string;
  result: AnalyzeResponse | null;
  activeClip: ViralClip | null;
  activeBatchId: string;
}

function readInitialWorkspaceSession(): InitialWorkspaceSessionState {
  const fallback: InitialWorkspaceSessionState = {
    workflowTab: 'source',
    sourceMode: 'youtube',
    url: '',
    gdriveUrl: '',
    twitchUrl: '',
    uploadedVideoInfo: null,
    cacheKey: '',
    result: null,
    activeClip: null,
    activeBatchId: '',
  };
  if (typeof window === 'undefined') return fallback;
  try {
    const rawSession = localStorage.getItem(OCYPUS_ACTIVE_SESSION_KEY);
    if (!rawSession) return fallback;
    const parsed = JSON.parse(rawSession) as Partial<PersistedWorkspaceSession> | null;
    if (!parsed || typeof parsed !== 'object') return fallback;

    const sourceMode: 'youtube' | 'twitch' | 'gdrive' | 'upload' =
      parsed.sourceMode === 'twitch' || parsed.sourceMode === 'gdrive' || parsed.sourceMode === 'upload'
        ? parsed.sourceMode
        : 'youtube';
    const url = typeof parsed.url === 'string' ? parsed.url : '';
    const gdriveUrl = typeof parsed.gdriveUrl === 'string' ? parsed.gdriveUrl : '';
    const twitchUrl = typeof parsed.twitchUrl === 'string' ? parsed.twitchUrl : '';
    const uploadedVideoInfo =
      parsed.uploadedVideoInfo &&
      typeof parsed.uploadedVideoInfo === 'object' &&
      typeof parsed.uploadedVideoInfo.videoId === 'string'
        ? parsed.uploadedVideoInfo
        : null;

    let cacheKey = typeof parsed.cacheKey === 'string' ? parsed.cacheKey : '';
    let result: AnalyzeResponse | null = null;
    if (cacheKey && cacheKey.startsWith('cheat_clip_cache_')) {
      const rawResult = localStorage.getItem(cacheKey);
      if (rawResult) {
        try {
          const parsedResult = JSON.parse(rawResult) as AnalyzeResponse;
          if (parsedResult && typeof parsedResult.video_id === 'string' && Array.isArray(parsedResult.clips)) {
            result = parsedResult;
          }
        } catch {
          result = null;
        }
      }
      if (!result) {
        cacheKey = '';
      }
    }

    let activeClip: ViralClip | null = null;
    if (result && Array.isArray(result.clips) && result.clips.length > 0) {
      const activeClipKey = typeof parsed.activeClipKey === 'string' ? parsed.activeClipKey : '';
      if (activeClipKey) {
        activeClip = result.clips.find((c) => getClipKey(c) === activeClipKey) || null;
      }
      if (!activeClip) {
        activeClip = result.clips[0] || null;
      }
    }

    let workflowTab: 'source' | 'clips' | 'clipper' | 'history' =
      parsed.workflowTab === 'clips' || parsed.workflowTab === 'clipper' || parsed.workflowTab === 'history'
        ? parsed.workflowTab
        : 'source';

    if ((workflowTab === 'clips' || workflowTab === 'clipper') && !result) {
      workflowTab = 'source';
    }
    if (workflowTab === 'clipper' && result && (!Array.isArray(result.clips) || result.clips.length === 0)) {
      workflowTab = 'clips';
    }

    const activeBatchId =
      typeof parsed.activeBatchId === 'string' && !parsed.activeBatchId.startsWith('client_')
        ? parsed.activeBatchId
        : '';

    return {
      workflowTab,
      sourceMode,
      url,
      gdriveUrl,
      twitchUrl,
      uploadedVideoInfo,
      cacheKey,
      result,
      activeClip,
      activeBatchId,
    };
  } catch {
    return fallback;
  }
}

export default function App() {
  const { t, language } = useLanguage();
  const [initialSession] = useState<InitialWorkspaceSessionState>(() => readInitialWorkspaceSession());
  const [url, setUrl] = useState(initialSession.url);
  const [gdriveUrl, setGdriveUrl] = useState(initialSession.gdriveUrl);
  const [twitchUrl, setTwitchUrl] = useState(initialSession.twitchUrl);
  const [sourceMode, setSourceMode] = useState<'youtube' | 'twitch' | 'gdrive' | 'upload'>(initialSession.sourceMode);
  const [uploadedVideoFile, setUploadedVideoFile] = useState<File | null>(null);
  const [uploadedVideoInfo, setUploadedVideoInfo] = useState<PersistedUploadedVideoInfo | null>(
    initialSession.uploadedVideoInfo
  );
  const [isUploadingVideo, setIsUploadingVideo] = useState(false);
  const [isDragOverVideo, setIsDragOverVideo] = useState(false);
  const videoFileInputRef = useRef<HTMLInputElement | null>(null);
  const [durationPref, setDurationPref] = useState<DurationPreset>(() => {
    const saved = localStorage.getItem('cheat_clip_duration_pref');
    if (saved && VALID_DURATION_PRESETS.includes(saved as DurationPreset)) return saved as DurationPreset;
    return '30s';
  });
  const [geminiApiKeys, setGeminiApiKeys] = useState<string[]>(() => {
    try {
      const rawList = localStorage.getItem('cheat_clip_gemini_api_keys');
      if (rawList) {
        const parsed = JSON.parse(rawList);
        if (Array.isArray(parsed) && parsed.length > 0) {
          return parsed.map((k: unknown) => (typeof k === 'string' ? k : ''));
        }
      }
    } catch {
      // Ignore malformed storage and migrate legacy single key
    }
    const legacySingle = localStorage.getItem('cheat_clip_gemini_api_key') || '';
    return [legacySingle];
  });
  const [lastWorkingGeminiKey, setLastWorkingGeminiKey] = useState<string>(
    () => localStorage.getItem('cheat_clip_last_working_gemini_key') || ''
  );
  const [geminiKeyStatuses, setGeminiKeyStatuses] = useState<Record<string, 'ok' | 'quota' | 'invalid' | 'error'>>(() => {
    const meta = readStoredGeminiKeyMeta();
    const initial: Record<string, 'ok' | 'quota' | 'invalid' | 'error'> = {};
    for (const [k, v] of Object.entries(meta)) {
      if (v.status) initial[k] = v.status;
    }
    return initial;
  });
  const [geminiKeyCooldowns, setGeminiKeyCooldowns] = useState<Record<string, number>>(() => {
    const meta = readStoredGeminiKeyMeta();
    const now = Date.now();
    const initial: Record<string, number> = {};
    for (const [k, v] of Object.entries(meta)) {
      if (typeof v.untilMs === 'number' && v.untilMs > now) {
        initial[k] = v.untilMs;
      }
    }
    return initial;
  });
  const [geminiKeyLimitTypes, setGeminiKeyLimitTypes] = useState<Record<string, 'rpm' | 'daily' | 'invalid'>>(() => {
    const meta = readStoredGeminiKeyMeta();
    const initial: Record<string, 'rpm' | 'daily' | 'invalid'> = {};
    for (const [k, v] of Object.entries(meta)) {
      if (v.limitType) initial[k] = v.limitType;
    }
    return initial;
  });
  const [provenGeminiModels, setProvenGeminiModels] = useState<string[]>(() => {
    try {
      const raw = localStorage.getItem(GEMINI_PROVEN_MODELS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw);
        if (Array.isArray(parsed)) {
          return parsed.filter((m): m is string => typeof m === 'string' && !m.includes('1.5') && !m.includes('1.0'));
        }
      }
    } catch {
      // Ignore malformed storage
    }
    return [];
  });
  const [lastWorkingGeminiModel, setLastWorkingGeminiModel] = useState<string>(() => {
    const saved = localStorage.getItem(GEMINI_LAST_WORKING_MODEL_KEY) || '';
    if (saved && !saved.includes('1.5') && !saved.includes('1.0') && !saved.includes('vision')) {
      return saved;
    }
    return '';
  });
  const [provenModelsOnly, setProvenModelsOnly] = useState<boolean>(() =>
    loadBoolPref(GEMINI_PROVEN_ONLY_KEY, true)
  );
  const [dailyRestMode, setDailyRestMode] = useState<GeminiRestMode>(() => {
    const saved = localStorage.getItem(GEMINI_DAILY_REST_MODE_KEY);
    return (saved === '24h' || saved === '1h' || saved === 'pacific_midnight') ? saved : 'pacific_midnight';
  });
  const [nowTickMs, setNowTickMs] = useState<number>(() => Date.now());
  const [activeProcessingKeySlot, setActiveProcessingKeySlot] = useState<number | null>(null);

  const validGeminiKeys = useMemo(
    () => Array.from(new Set(geminiApiKeys.map((k) => k.trim()).filter(Boolean))),
    [geminiApiKeys]
  );

  // Persist resting/invalid key health metadata across reloads
  useEffect(() => {
    const now = Date.now();
    const meta: Record<string, StoredGeminiKeyMeta> = {};
    const keys = new Set([
      ...Object.keys(geminiKeyStatuses),
      ...Object.keys(geminiKeyCooldowns),
      ...Object.keys(geminiKeyLimitTypes),
    ]);
    keys.forEach((k) => {
      if (!k) return;
      const st = geminiKeyStatuses[k];
      const until = geminiKeyCooldowns[k];
      const lt = geminiKeyLimitTypes[k];
      if (st === 'invalid' || (typeof until === 'number' && until > now)) {
        meta[k] = {
          ...(typeof until === 'number' && until > now ? { untilMs: until } : {}),
          ...(lt ? { limitType: lt } : {}),
          ...(st ? { status: st } : {}),
        };
      }
    });
    writeStoredGeminiKeyMeta(meta);
  }, [geminiKeyStatuses, geminiKeyCooldowns, geminiKeyLimitTypes]);

  const hasActiveGeminiCooldown = useMemo(
    () => Object.values(geminiKeyCooldowns).some((until) => typeof until === 'number' && until > 0),
    [geminiKeyCooldowns]
  );

  // Refresh remaining countdown badge every 15s while at least one key is resting
  useEffect(() => {
    if (!hasActiveGeminiCooldown) return;
    setNowTickMs(Date.now());
    const timer = window.setInterval(() => {
      setNowTickMs(Date.now());
    }, 15_000);
    return () => window.clearInterval(timer);
  }, [hasActiveGeminiCooldown]);

  // Prune expired quota cooldowns once the wall-clock tick crosses untilMs
  useEffect(() => {
    const expiredKeys = Object.entries(geminiKeyCooldowns)
      .filter(([, until]) => typeof until !== 'number' || until <= nowTickMs)
      .map(([k]) => k);
    if (expiredKeys.length === 0) return;
    setGeminiKeyCooldowns((prev) => {
      const next = { ...prev };
      expiredKeys.forEach((k) => { delete next[k]; });
      return next;
    });
    setGeminiKeyLimitTypes((prev) => {
      let changed = false;
      const next = { ...prev };
      expiredKeys.forEach((k) => {
        if (k in next && next[k] !== 'invalid') {
          delete next[k];
          changed = true;
        }
      });
      return changed ? next : prev;
    });
    setGeminiKeyStatuses((prev) => {
      let changed = false;
      const next = { ...prev };
      expiredKeys.forEach((k) => {
        if (next[k] === 'quota') {
          delete next[k];
          changed = true;
        }
      });
      return changed ? next : prev;
    });
  }, [nowTickMs, geminiKeyCooldowns]);

  const promoteProvenModel = useCallback((modelName?: string | null) => {
    const clean = (modelName || '').trim();
    if (!clean || clean.includes('1.5') || clean.includes('1.0') || clean.includes('vision')) return;
    setLastWorkingGeminiModel(clean);
    setSelectedModel(clean);
    setProvenGeminiModels((prev) => {
      const next = [clean, ...prev.filter((m) => m !== clean)].slice(0, 6);
      try {
        localStorage.setItem(GEMINI_PROVEN_MODELS_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage errors
      }
      return next;
    });
    try {
      localStorage.setItem(GEMINI_LAST_WORKING_MODEL_KEY, clean);
      localStorage.setItem('cheat_clip_selected_model', clean);
    } catch {
      // Ignore storage errors
    }
  }, []);

  const handleResetGeminiKey = useCallback(async (keyVal: string) => {
    const clean = keyVal.trim();
    if (!clean) return;
    setGeminiKeyStatuses((prev) => {
      const copy = { ...prev };
      delete copy[clean];
      return copy;
    });
    setGeminiKeyCooldowns((prev) => {
      const copy = { ...prev };
      delete copy[clean];
      return copy;
    });
    setGeminiKeyLimitTypes((prev) => {
      const copy = { ...prev };
      delete copy[clean];
      return copy;
    });
    try {
      await fetch('/api/gemini-health/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ api_key: clean }),
      });
    } catch {
      // Non-fatal: local reset already applied
    }
  }, []);

  const handleClearProvenModels = useCallback(async () => {
    setProvenGeminiModels([]);
    setLastWorkingGeminiModel('');
    try {
      localStorage.removeItem(GEMINI_PROVEN_MODELS_KEY);
      localStorage.removeItem(GEMINI_LAST_WORKING_MODEL_KEY);
    } catch {
      // Ignore storage errors
    }
    try {
      await fetch('/api/gemini-health/reset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ clear_models: true }),
      });
    } catch {
      // Non-fatal
    }
  }, []);

  const handleChangeDailyRestMode = useCallback(async (mode: GeminiRestMode) => {
    setDailyRestMode(mode);
    try {
      localStorage.setItem(GEMINI_DAILY_REST_MODE_KEY, mode);
    } catch {
      // Ignore storage errors
    }
    try {
      await fetch('/api/gemini-health/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ daily_rest_mode: mode }),
      });
    } catch {
      // Non-fatal
    }
  }, []);

  const handleToggleProvenModelsOnly = useCallback(async (nextVal: boolean) => {
    setProvenModelsOnly(nextVal);
    try {
      localStorage.setItem(GEMINI_PROVEN_ONLY_KEY, nextVal ? 'true' : 'false');
    } catch {
      // Ignore storage errors
    }
    try {
      await fetch('/api/gemini-health/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ proven_models_only: nextVal }),
      });
    } catch {
      // Non-fatal
    }
  }, []);

  const persistGeminiApiKeys = useCallback((nextKeys: string[]) => {
    const normalized = nextKeys.length > 0 ? nextKeys : [''];
    setGeminiApiKeys(normalized);
    try {
      localStorage.setItem('cheat_clip_gemini_api_keys', JSON.stringify(normalized));
      const firstValid = normalized.find((k) => k.trim())?.trim() || '';
      localStorage.setItem('cheat_clip_gemini_api_key', firstValid);
    } catch {
      // Ignore storage errors in private mode
    }
  }, []);

  const handleUpdateGeminiKey = useCallback((index: number, val: string) => {
    const prevKey = (geminiApiKeys[index] || '').trim();
    const nextKeys = geminiApiKeys.map((k, i) => (i === index ? val : k));
    persistGeminiApiKeys(nextKeys);

    const nextTrimmed = val.trim();
    if (prevKey !== nextTrimmed) {
      setGeminiKeyStatuses((prev) => {
        const copy = { ...prev };
        delete copy[prevKey];
        delete copy[nextTrimmed];
        return copy;
      });
      setGeminiKeyCooldowns((prev) => {
        const copy = { ...prev };
        delete copy[prevKey];
        delete copy[nextTrimmed];
        return copy;
      });
      setGeminiKeyLimitTypes((prev) => {
        const copy = { ...prev };
        delete copy[prevKey];
        delete copy[nextTrimmed];
        return copy;
      });
    }
    if (nextTrimmed) setError(null);
  }, [geminiApiKeys, persistGeminiApiKeys]);

  const handleAddGeminiKey = useCallback(() => {
    persistGeminiApiKeys([...geminiApiKeys, '']);
  }, [geminiApiKeys, persistGeminiApiKeys]);

  const handleRemoveGeminiKey = useCallback((index: number) => {
    if (geminiApiKeys.length <= 1) {
      persistGeminiApiKeys(['']);
      return;
    }
    const removedKey = (geminiApiKeys[index] || '').trim();
    const nextKeys = geminiApiKeys.filter((_, i) => i !== index);
    persistGeminiApiKeys(nextKeys);
    if (removedKey) {
      if (lastWorkingGeminiKey === removedKey) {
        setLastWorkingGeminiKey('');
        localStorage.removeItem('cheat_clip_last_working_gemini_key');
      }
      setGeminiKeyStatuses((prev) => {
        const copy = { ...prev };
        delete copy[removedKey];
        return copy;
      });
      setGeminiKeyCooldowns((prev) => {
        const copy = { ...prev };
        delete copy[removedKey];
        return copy;
      });
      setGeminiKeyLimitTypes((prev) => {
        const copy = { ...prev };
        delete copy[removedKey];
        return copy;
      });
    }
  }, [geminiApiKeys, lastWorkingGeminiKey, persistGeminiApiKeys]);
  const [apiProvider, setApiProvider] = useState<'gemini' | 'openrouter' | 'manual'>(() => {
    const saved = localStorage.getItem('cheat_clip_api_provider');
    return (saved === 'openrouter' || saved === 'gemini' || saved === 'manual') ? saved : 'gemini';
  });
  const [manualPreviewRange, setManualPreviewRange] = useState<{ start_time: number; end_time: number } | null>(null);
  const activeCacheKeyRef = useRef<string>(initialSession.cacheKey);
  const [openRouterKey, setOpenRouterKey] = useState<string>(() => localStorage.getItem('cheat_clip_openrouter_key') || '');
  const [openRouterModel, setOpenRouterModel] = useState<string>(() => {
    const saved = localStorage.getItem('cheat_clip_openrouter_model');
    return saved || 'google/gemini-2.5-flash';
  });
  const [openRouterModels, setOpenRouterModels] = useState<Array<{ id: string; name: string; description?: string; context_length?: number; recommended?: boolean }>>([]);
  const [loadingOpenRouterModels, setLoadingOpenRouterModels] = useState(false);
  const [customOpenRouterModel, setCustomOpenRouterModel] = useState<string>('');
  const [isCustomOpenRouterModel, setIsCustomOpenRouterModel] = useState<boolean>(false);
  const [isCookiesModalOpen, setIsCookiesModalOpen] = useState(false);
  const [isUpdateModalOpen, setIsUpdateModalOpen] = useState(false);
  const [allowAppUpdates, setAllowAppUpdates] = useState<boolean>(() => {
    if (typeof window !== 'undefined') {
      const host = window.location.hostname;
      return host === 'localhost' || host === '127.0.0.1';
    }
    return false;
  });
  const [hasCookies, setHasCookies] = useState<boolean>(() => hasStoredCookies());
  const [cookieWarningState, setCookieWarningState] = useState<{
    isOpen: boolean;
    actionType: 'render' | 'download';
    onProceed: () => void;
  }>({
    isOpen: false,
    actionType: 'render',
    onProceed: () => { },
  });
  const [isDownloadingRaw, setIsDownloadingRaw] = useState(false);
  const [showDownloadFullConfirmModal, setShowDownloadFullConfirmModal] = useState(false);
  const [rawDownloadProgress, setRawDownloadProgress] = useState<{
    jobId: string;
    status: string;
    percent: number;
    downloaded: string;
    total: string;
    speed: string;
    eta: string;
    downloadUrl?: string;
    filename?: string;
    error?: string;
  } | null>(null);
  const [clipDownloadStates, setClipDownloadStates] = useState<Record<string, {
    status: 'idle' | 'downloading' | 'ready' | 'error';
    error?: string;
  }>>({});
  const [trimmerClip, setTrimmerClip] = useState<ViralClip | null>(null);

  // AI model selection and custom focus prompt states
  const [selectedModel, setSelectedModel] = useState<string>(() => {
    const lastProven = localStorage.getItem(GEMINI_LAST_WORKING_MODEL_KEY);
    const cleanProven =
      lastProven && !lastProven.includes('1.5') && !lastProven.includes('1.0') && !lastProven.includes('vision')
        ? lastProven
        : '';
    const saved = localStorage.getItem('cheat_clip_selected_model');
    // Auto-migrate outdated 1.0 / 1.5 models to proven model or gemini-2.5-flash
    if (saved && (saved.includes('1.5') || saved.includes('1.0') || saved.includes('vision'))) {
      const nextDefault = cleanProven || 'gemini-2.5-flash';
      localStorage.setItem('cheat_clip_selected_model', nextDefault);
      return nextDefault;
    }
    return saved || cleanProven || 'gemini-2.5-flash';
  });
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [loadingModels, setLoadingModels] = useState(false);
  const [customPrompt, setCustomPrompt] = useState<string>('');
  const [targetClipCount, setTargetClipCount] = useState<number>(() => {
    const val = localStorage.getItem('cheat_clip_target_clip_count');
    return val ? Number(val) : 10;
  });
  const [clipCountMode, setClipCountMode] = useState<'auto' | 'custom'>(() => {
    const saved = localStorage.getItem('cheat_clip_clip_count_mode');
    return (saved === 'auto' || saved === 'custom') ? saved : 'auto';
  });

  // Custom range selection states
  const [rangeType, setRangeType] = useState<'entire' | 'custom'>('entire');
  const [customRangeStart, setCustomRangeStart] = useState<string>('');
  const [customRangeEnd, setCustomRangeEnd] = useState<string>('');

  // Manual subtitles states
  const [subtitlesSource, setSubtitlesSource] = useState<'youtube' | 'manual'>('youtube');
  const [manualSubtitlesContent, setManualSubtitlesContent] = useState<string>('');
  const [manualSubtitlesFileName, setManualSubtitlesFileName] = useState<string>('');
  const [transcriptLanguage, setTranscriptLanguage] = useState<'id' | 'en'>(() => {
    const saved = localStorage.getItem('cheat_clip_transcript_language');
    if (saved === 'id' || saved === 'en') return saved;
    return 'en';
  });
  const [workflowTab, setWorkflowTab] = useState<'source' | 'clips' | 'clipper' | 'history'>(initialSession.workflowTab);
  const [autoProcessAfterAnalyze, setAutoProcessAfterAnalyze] = useState<boolean>(() =>
    loadBoolPref(AUTO_PROCESS_STORAGE_KEY, false)
  );
  const [trackingScope, setTrackingScope] = useState<TrackingScopeOption>(() =>
    loadTrackingScopePref()
  );
  const [autoSyncAudioAfterTrack, setAutoSyncAudioAfterTrack] = useState<boolean>(() =>
    loadBoolPref(AUTO_SYNC_AUDIO_STORAGE_KEY, false)
  );
  const [cpuPreset, setCpuPreset] = useState<CpuPresetOption>(() => loadCpuPresetPref());
  const [cpuPresetInfo, setCpuPresetInfo] = useState<CpuPresetSummary | null>(null);
  const [trackedClipsMap, setTrackedClipsMap] = useState<Record<string, ClipTrackRecord>>({});
  const [syncedClipsMap, setSyncedClipsMap] = useState<Record<string, boolean>>({});
  const [clipPrepStageMap, setClipPrepStageMap] = useState<Record<string, 'queued' | 'tracking' | 'syncing'>>({});
  const [externalSubtitlesVersion, setExternalSubtitlesVersion] = useState<number>(0);
  const [batchTrackQueueState, setBatchTrackQueueState] = useState<{
    active: boolean;
    done: number;
    total: number;
    stage: 'track' | 'sync';
    currentTitle: string;
  } | null>(null);
  const batchTrackAbortRef = useRef<AbortController | null>(null);
  const [showLanguageConfirmModal, setShowLanguageConfirmModal] = useState<boolean>(false);
  const [skipLanguageConfirm, setSkipLanguageConfirm] = useState<boolean>(false);

  const parseTimeToSeconds = parseFlexibleTime;

  // Loading & process states
  const [loading, setLoading] = useState(false);
  const [currentStep, setCurrentStep] = useState(1);
  const [error, setError] = useState<string | null>(null);
  const [loadingTooLong, setLoadingTooLong] = useState(false);
  const analyzeAbortRef = useRef<AbortController | null>(null);

  // Real-time progress and cognitive stage tracking
  const [stepProgress, setStepProgress] = useState<Record<number, number>>({ 1: 0, 2: 0, 3: 0, 4: 0 });
  const [overallProgress, setOverallProgress] = useState<number>(0);
  const [aiStage, setAiStage] = useState<string>('');
  const [aiDetail, setAiDetail] = useState<string>('');
  const [activeProcessingModel, setActiveProcessingModel] = useState<string>('');
  const [loadingElapsedTime, setLoadingElapsedTime] = useState<number>(0);

  // Active timer during loading so the user always sees live activity
  useEffect(() => {
    let interval: number | null = null;
    let tooLongTimer: number | null = null;
    if (loading) {
      setLoadingElapsedTime(0);
      setLoadingTooLong(false);
      interval = window.setInterval(() => {
        setLoadingElapsedTime(prev => prev + 1);
      }, 1000);
      // Show "taking too long" warning after 35 seconds
      tooLongTimer = window.setTimeout(() => {
        setLoadingTooLong(true);
      }, 35000);
    } else {
      setLoadingElapsedTime(0);
      setLoadingTooLong(false);
    }
    return () => {
      if (interval !== null) clearInterval(interval);
      if (tooLongTimer !== null) clearTimeout(tooLongTimer);
    };
  }, [loading]);

  // Check YouTube cookies configuration in browser localStorage
  useEffect(() => {
    const checkCookies = () => {
      setHasCookies(hasStoredCookies());
    };

    checkCookies();

    // Recheck on window focus, cross-tab storage changes, or in-app cookie updates
    window.addEventListener('focus', checkCookies);
    window.addEventListener('storage', checkCookies);
    window.addEventListener('cheatclip_cookies_updated', checkCookies);

    return () => {
      window.removeEventListener('focus', checkCookies);
      window.removeEventListener('storage', checkCookies);
      window.removeEventListener('cheatclip_cookies_updated', checkCookies);
    };
  }, []);

  // Query server update permissions (disabled on remote VPS/Docker for security)
  useEffect(() => {
    fetch('/api/system/version')
      .then((res) => res.json())
      .then((data) => {
        if (data && typeof data.allow_update === 'boolean') {
          setAllowAppUpdates(data.allow_update);
        } else if (data && data.is_server) {
          setAllowAppUpdates(false);
        }
      })
      .catch(() => {
        const host = window.location.hostname;
        setAllowAppUpdates(host === 'localhost' || host === '127.0.0.1');
      });
  }, []);

  // Sync saved CPU budget preset with backend runtime on startup
  useEffect(() => {
    const savedPreset = loadCpuPresetPref();
    fetch('/api/system/cpu-preset', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ preset: savedPreset }),
    })
      .then((res) => (res.ok ? res.json() : fetch('/api/system/cpu-preset').then((r) => (r.ok ? r.json() : null))))
      .then((data: CpuPresetSummary | null) => {
        if (data && data.preset) {
          setCpuPreset(data.preset);
          setCpuPresetInfo(data);
        }
      })
      .catch(() => {
        // Backend might still be booting; ignored safely
      });
  }, []);

  const handleSelectCpuPreset = useCallback(async (nextPreset: CpuPresetOption) => {
    setCpuPreset(nextPreset);
    try {
      localStorage.setItem(CPU_PRESET_STORAGE_KEY, nextPreset);
    } catch {
      // ignore storage failure
    }
    try {
      const res = await fetch('/api/system/cpu-preset', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ preset: nextPreset }),
      });
      if (res.ok) {
        const data = (await res.json()) as CpuPresetSummary;
        setCpuPresetInfo(data);
      }
    } catch {
      // ignore offline update
    }
  }, []);

  // Results
  const [result, setResult] = useState<AnalyzeResponse | null>(initialSession.result);
  const [activeClip, setActiveClip] = useState<ViralClip | null>(initialSession.activeClip);
  const [expandedClipIndex, setExpandedClipIndex] = useState<number | null>(null);

  // Sync persisted clip tracked / audio-synced badges whenever active video changes
  useEffect(() => {
    if (batchTrackAbortRef.current) {
      batchTrackAbortRef.current.abort();
      batchTrackAbortRef.current = null;
    }
    setClipPrepStageMap({});
    setBatchTrackQueueState(null);
    if (!result?.video_id) {
      setTrackedClipsMap({});
      setSyncedClipsMap({});
      return;
    }
    setTrackedClipsMap(loadTrackedClipsMap(result.video_id));
    setSyncedClipsMap(loadSyncedClipKeysSet(result.video_id));
  }, [result?.video_id]);

  const leftPanelRef = useRef<HTMLDivElement>(null);
  const [leftPanelHeight, setLeftPanelHeight] = useState<number | null>(null);

  useEffect(() => {
    if (!result) return;
    const updateHeight = () => {
      if (leftPanelRef.current) {
        setLeftPanelHeight(leftPanelRef.current.clientHeight);
      }
    };

    updateHeight();
    window.addEventListener('resize', updateHeight);

    const observer = new ResizeObserver(updateHeight);
    if (leftPanelRef.current) {
      observer.observe(leftPanelRef.current);
    }

    return () => {
      window.removeEventListener('resize', updateHeight);
      observer.disconnect();
    };
  }, [result, activeClip, expandedClipIndex]);

  // Search & Filtering States
  const [searchQuery, setSearchQuery] = useState('');
  const [viralityFilter, setViralityFilter] = useState<'all' | 'high' | 'medium' | 'marked'>('all');
  const [sortBy, setSortBy] = useState<'virality' | 'time' | 'duration' | 'marked'>('virality');

  // Assistance feature: Checklist for marked clips
  const [markedClips, setMarkedClips] = useState<Record<string, boolean>>({});
  const [loadingDetails, setLoadingDetails] = useState('');

  // Clip Studio & Auto-Clipper states
  const [batchProgress, setBatchProgress] = useState<BatchRenderProgress | null>(null);
  const [isLaunchingRender, setIsLaunchingRender] = useState(false);
  const [isCancellingRender, setIsCancellingRender] = useState(false);
  const batchEventSourceRef = useRef<EventSource | null>(null);
  const clientRenderCancelledRef = useRef(false);

  const listenToBatchProgress = useCallback((batchId: string) => {
    if (batchEventSourceRef.current) {
      batchEventSourceRef.current.close();
      batchEventSourceRef.current = null;
    }
    const eventSource = new EventSource(`/api/render-progress/${batchId}`);
    batchEventSourceRef.current = eventSource;

    eventSource.onmessage = (event) => {
      try {
        const progressData: BatchRenderProgress = JSON.parse(event.data);
        setBatchProgress(progressData);
        if (progressData.overall_status === 'completed' || progressData.overall_status === 'error' || progressData.overall_status === 'cancelled') {
          eventSource.close();
          if (batchEventSourceRef.current === eventSource) {
            batchEventSourceRef.current = null;
          }
        }
      } catch (err) {
        console.error('Failed to parse progress SSE:', err);
      }
    };

    eventSource.onerror = (err) => {
      console.error('SSE connection error:', err);
      eventSource.close();
      if (batchEventSourceRef.current === eventSource) {
        batchEventSourceRef.current = null;
      }
    };
  }, []);

  // Close SSE connection on unmount and handle mobile tab visibility reconnection
  const activeBatchIdRef = useRef<string | null>(null);

  useEffect(() => {
    if (batchProgress?.overall_status === 'running') {
      activeBatchIdRef.current = batchProgress.batch_id;
      requestWakeLock();
    } else {
      activeBatchIdRef.current = null;
      if (!loading) {
        releaseWakeLock();
      }
    }
  }, [batchProgress?.overall_status, batchProgress?.batch_id, loading]);

  useEffect(() => {
    if (loading) {
      requestWakeLock();
    } else if (batchProgress?.overall_status !== 'running') {
      releaseWakeLock();
    }
  }, [loading, batchProgress?.overall_status]);

  useEffect(() => {
    const handleVisibilityChange = () => {
      if (document.visibilityState === 'visible') {
        const runningBatchId = activeBatchIdRef.current;
        if (runningBatchId && !runningBatchId.startsWith('client_')) {
          listenToBatchProgress(runningBatchId);
        }
        if (loading || activeBatchIdRef.current) {
          requestWakeLock();
        }
      }
    };

    document.addEventListener('visibilitychange', handleVisibilityChange);
    return () => {
      document.removeEventListener('visibilitychange', handleVisibilityChange);
      if (batchEventSourceRef.current) {
        batchEventSourceRef.current.close();
        batchEventSourceRef.current = null;
      }
      releaseWakeLock();
    };
  }, [listenToBatchProgress, loading]);

  const markedClipsList = useMemo(() => {
    if (!result?.clips) return [];
    return result.clips.filter(c => !!markedClips[`${c.start_time}_${c.end_time}`]);
  }, [result?.clips, markedClips]);

  const isCurrentVideoYouTube = useCallback(() => {
    if (sourceMode === 'upload' || sourceMode === 'gdrive' || sourceMode === 'twitch') return false;
    if (result?.source_type === 'upload' || result?.source_type === 'gdrive' || result?.source_type === 'twitch') return false;
    if (result?.video_id?.startsWith('upload_') || result?.video_id?.startsWith('gdrive_') || result?.video_id?.startsWith('twitch_')) return false;
    if (result?.video_url?.includes('/api/video/') || result?.video_url?.includes('twitch.tv')) return false;
    return true;
  }, [sourceMode, result?.source_type, result?.video_id, result?.video_url]);

  const handleStartBatchRender = async (settings: RenderSettings, forceProceed = false) => {
    if (!result) return;

    if (!forceProceed && isCurrentVideoYouTube() && !hasStoredCookies()) {
      const skipped = sessionStorage.getItem('cheatclip_skip_cookie_warning') === 'true';
      if (!skipped) {
        setCookieWarningState({
          isOpen: true,
          actionType: 'render',
          onProceed: () => {
            setCookieWarningState(prev => ({ ...prev, isOpen: false }));
            handleStartBatchRender(settings, true);
          }
        });
        return;
      }
    }

    setIsLaunchingRender(true);

    const requiresServerSplitPipeline =
      settings.aspectRatio === '9:16_split' || settings.aspectRatio === '9:16_adaptive';
    const isClientMode = !isMobileDevice() && !requiresServerSplitPipeline && (
      settings.renderEngine === 'client' ||
      settings.hardwareAccel === 'browser_wasm' ||
      settings.hardwareAccel === 'client_gpu' ||
      (sourceMode === 'upload' && Boolean(uploadedVideoFile))
    );

    if (isClientMode) {
      try {
        const batchId = `client_${Date.now()}`;
        const selectedClips = settings.selectedClips;

        setBatchProgress({
          batch_id: batchId,
          total_clips: selectedClips.length,
          current_clip_index: 0,
          overall_status: 'running',
          clips: selectedClips.map((c, i) => {
            const base = (c.title_suggestion || c.title || `Clip #${i + 1}`).trim();
            const pfx = settings.titlePrefix || '';
            const sfx = settings.titleSuffix || '';
            const fullTitle = (pfx || sfx) ? `${pfx}${base}${sfx}`.trim() : base;
            return {
              clip_index: i,
              title: fullTitle,
              base_title: base,
              status: i === 0 ? 'rendering' : 'pending',
              progress_percent: 0,
            };
          })
        });

        setIsLaunchingRender(false);
        clientRenderCancelledRef.current = false;

        for (let i = 0; i < selectedClips.length; i++) {
          if (clientRenderCancelledRef.current) break;
          const clip = selectedClips[i];
          const base = (clip.title_suggestion || clip.title || `Clip #${i + 1}`).trim();
          const pfx = (settings.fileNamePrefix || '').replace(/[\\/*?:"<>|]/g, '');
          const sfx = (settings.fileNameSuffix || '').replace(/[\\/*?:"<>|]/g, '');
          const cleanBase = base.replace(/[\\/*?:"<>|]/g, '').trim();
          const filename = `${pfx}${cleanBase}${sfx}`.trim() || `clip_${i + 1}`;

          setBatchProgress(prev => {
            if (!prev) return prev;
            return {
              ...prev,
              current_clip_index: i,
              clips: prev.clips.map((c, idx) => idx === i ? { ...c, status: 'downloading', progress_percent: 5 } : c)
            };
          });

          // Step 1: Acquire raw video stream (0% server load, stream proxy / local blob)
          let rawSourceUrl = '';
          if (sourceMode === 'upload' && uploadedVideoFile) {
            rawSourceUrl = URL.createObjectURL(uploadedVideoFile);
          } else if (result.source_type === 'upload' || result.video_id?.startsWith('upload_') || result.video_id?.startsWith('gdrive_')) {
            rawSourceUrl = `/api/video/${result.video_id}`;
          } else {
            const userCookies = getStoredCookies();
            const targetUrl = result.video_url || (url.trim() ? url.trim() : `https://www.youtube.com/watch?v=${result.video_id}`);
            const rawReq = await fetch('/api/download-raw-clip', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                video_url: targetUrl,
                video_id: result.video_id,
                start_time: clip.start_time,
                end_time: clip.end_time,
                title: clip.title,
                cookies: userCookies || undefined,
              })
            });
            if (!rawReq.ok) {
              const err = await rawReq.json().catch(() => ({}));
              throw new Error(err.detail || 'Failed to request raw clip stream');
            }
            const rawData = await rawReq.json();
            const jobId = rawData.job_id;

            rawSourceUrl = await new Promise<string>((resolve, reject) => {
              const pollInterval = setInterval(async () => {
                try {
                  const statusRes = await fetch(`/api/download-raw-clip-status/${jobId}`);
                  if (!statusRes.ok) {
                    clearInterval(pollInterval);
                    reject(new Error('Failed to retrieve raw stream status'));
                    return;
                  }
                  const statusData = await statusRes.json();
                  if (statusData.status === 'ready' && statusData.download_url) {
                    clearInterval(pollInterval);
                    resolve(statusData.download_url);
                  } else if (statusData.status === 'failed') {
                    clearInterval(pollInterval);
                    reject(new Error(statusData.error || 'Failed to acquire raw clip segment'));
                  }
                } catch (e) {
                  clearInterval(pollInterval);
                  reject(e);
                }
              }, 600);
            });
          }

          // Step 2: Render in client browser via GPU Hardware Encoder (WebCodecs) or WASM
          let blob: Blob;
          const useWebCodecsGpu = (settings.hardwareAccel === 'client_gpu' || (!settings.hardwareAccel && isWebCodecsGpuSupported())) && isWebCodecsGpuSupported();

          if (useWebCodecsGpu) {
            try {
              const isPreTrimmed = !(sourceMode === 'upload' && uploadedVideoFile);
              const clipChunks = buildCaptionChunksForClip(
                result.transcript,
                clip.start_time,
                clip.end_time,
                clip.transcript
              );

              blob = await renderClipWebCodecs({
                videoSourceUrl: rawSourceUrl,
                startTime: isPreTrimmed ? 0 : clip.start_time,
                endTime: isPreTrimmed ? undefined : clip.end_time,
                clipTimeOffset: isPreTrimmed ? clip.start_time : 0,
                aspectRatio: settings.aspectRatio as any,
                backgroundStyle: settings.backgroundStyle as any,
                titleText: (clip as any).formatted_title || settings.titleText || (clip.title_suggestion || clip.title),
                titleYPercent: settings.titleYPercent,
                titleFont: settings.titleFont,
                titleDuration: settings.titleDuration,
                titleFontSizePx: settings.titleFontSizePx,
                subtitlesEnabled: settings.subtitlesEnabled,
                captionChunks: (clip as any).custom_caption_chunks || clipChunks,
                captionStyle: settings.captionStyle,
                captionFont: settings.captionFont,
                fontSizePx: settings.fontSizePx,
                textCase: settings.textCase,
                subtitleYPercent: settings.subtitleYPercent,
                subtitleOffsetSeconds: settings.subtitleOffsetSeconds,
                subtitlePositionMode: settings.subtitlePositionMode,
                subtitleCenterYPercent: settings.subtitleCenterYPercent,
                subtitleWordAnimation: settings.subtitleWordAnimation || 'stay',
                fileName: `${filename}.mp4`,
                onProgress: (pct, stage) => {
                  setBatchProgress(prev => {
                    if (!prev) return prev;
                    return {
                      ...prev,
                      clips: prev.clips.map((c, idx) => idx === i ? {
                        ...c,
                        status: 'rendering',
                        progress_percent: pct,
                        error_message: stage
                      } : c)
                    };
                  });
                }
              });
            } catch (gpuErr) {
              console.warn('[Client GPU] WebCodecs hardware render failed, fallback to WASM engine:', gpuErr);
              // Graceful fallback to WASM engine
              blob = await renderClipClientSide({
                videoSourceUrl: rawSourceUrl,
                startTime: (sourceMode === 'upload' && uploadedVideoFile) ? clip.start_time : undefined,
                endTime: (sourceMode === 'upload' && uploadedVideoFile) ? clip.end_time : undefined,
                aspectRatio: settings.aspectRatio as any,
                backgroundStyle: settings.backgroundStyle as any,
                titleText: (clip as any).formatted_title || settings.titleText || (clip.title_suggestion || clip.title),
                fileName: `${filename}.mp4`,
                onProgress: (pct, stage) => {
                  setBatchProgress(prev => {
                    if (!prev) return prev;
                    return {
                      ...prev,
                      clips: prev.clips.map((c, idx) => idx === i ? {
                        ...c,
                        status: 'rendering',
                        progress_percent: pct,
                        error_message: stage
                      } : c)
                    };
                  });
                }
              });
            }
          } else {
            blob = await renderClipClientSide({
              videoSourceUrl: rawSourceUrl,
              startTime: (sourceMode === 'upload' && uploadedVideoFile) ? clip.start_time : undefined,
              endTime: (sourceMode === 'upload' && uploadedVideoFile) ? clip.end_time : undefined,
              aspectRatio: settings.aspectRatio as any,
              backgroundStyle: settings.backgroundStyle as any,
              titleText: (clip as any).formatted_title || settings.titleText || (clip.title_suggestion || clip.title),
              fileName: `${filename}.mp4`,
              onProgress: (pct, stage) => {
                setBatchProgress(prev => {
                  if (!prev) return prev;
                  return {
                    ...prev,
                    clips: prev.clips.map((c, idx) => idx === i ? {
                      ...c,
                      status: 'rendering',
                      progress_percent: pct,
                      error_message: stage
                    } : c)
                  };
                });
              }
            });
          }

          // Step 3: Trigger automatic download and update status
          const downloadBlobUrl = URL.createObjectURL(blob);
          triggerBrowserDownload(blob, `${filename}.mp4`);

          setBatchProgress(prev => {
            if (!prev) return prev;
            return {
              ...prev,
              clips: prev.clips.map((c, idx) => idx === i ? {
                ...c,
                status: 'completed',
                progress_percent: 100,
                download_url: downloadBlobUrl
              } : c)
            };
          });
        }

        if (clientRenderCancelledRef.current) {
          return;
        }

        setBatchProgress(prev => prev ? { ...prev, overall_status: 'completed' } : null);
        return;
      } catch (clientErr: any) {
        console.error('Client rendering failed:', clientErr);
        setBatchProgress(prev => {
          if (!prev) return prev;
          return {
            ...prev,
            overall_status: 'error',
            error_message: clientErr.message || 'Client-side rendering error'
          };
        });
        return;
      } finally {
        setIsLaunchingRender(false);
      }
    }

    try {
      const userCookies = getStoredCookies();
      let renderVideoId = result.video_id;
      let renderVideoUrl = (result.video_url && !result.video_url.startsWith('blob:'))
        ? result.video_url
        : (result.video_id?.startsWith('upload_') || result.video_id?.startsWith('gdrive_'))
          ? `/api/video/${result.video_id}`
          : url || `https://www.youtube.com/watch?v=${result.video_id}`;

      if (sourceMode === 'upload' && uploadedVideoFile) {
        const savedIsAudioOnly = !/\.(mp4|mov|mkv|webm|avi)$/i.test(uploadedVideoInfo?.savedName || '');
        if (savedIsAudioOnly) {
          const fd = new FormData();
          fd.append('file', uploadedVideoFile);
          fd.append('client_duration', String(uploadedVideoInfo?.duration || 0));
          fd.append('client_width', String(uploadedVideoInfo?.width || 1920));
          fd.append('client_height', String(uploadedVideoInfo?.height || 1080));
          fd.append('original_filename', uploadedVideoFile.name);
          const upResp = await fetch('/api/upload-video', { method: 'POST', body: fd });
          if (upResp.ok) {
            const upData = await upResp.json();
            renderVideoId = upData.video_id;
            renderVideoUrl = `/api/video/${upData.video_id}`;
            setUploadedVideoInfo(prev => prev ? {
              ...prev,
              videoId: upData.video_id,
              savedName: upData.saved_name,
              filePath: upData.file_path,
            } : prev);
          }
        }
      }

      const resp = await fetch('/api/render-batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_url: renderVideoUrl,
          video_id: renderVideoId,
          clips: settings.selectedClips,
          cookies: userCookies || undefined,
          settings: {
            aspect_ratio: settings.aspectRatio,
            background_style: settings.backgroundStyle,
            enable_face_tracking: settings.enableFaceTracking,
            streamer_preset: settings.streamerPreset,
            facecam_position: settings.facecamPosition || 'auto',
            title_text: settings.titleText,
            title_prefix: settings.titlePrefix || '',
            title_suffix: settings.titleSuffix || '',
            file_name_prefix: settings.fileNamePrefix || '',
            file_name_suffix: settings.fileNameSuffix || '',
            title_position: settings.titlePosition,
            title_duration: settings.titleDuration || 'entire',
            subtitles_enabled: settings.captionStyle !== 'none',
            caption_style: settings.captionStyle,
            caption_font: settings.captionFont,
            title_font: settings.titleFont || settings.captionFont || 'Outfit',
            font_size: settings.fontSize,
            title_font_size: settings.titleFontSize || settings.fontSize || 'medium',
            font_size_px: settings.fontSizePx,
            title_font_size_px: settings.titleFontSizePx,
            text_case: settings.textCase,
            title_text_case: settings.titleTextCase || settings.textCase,
            title_y_percent: settings.titleYPercent,
            title_x_percent: settings.titleXPercent !== undefined ? settings.titleXPercent : 50.0,
            crop_x_percent: settings.cropXPercent !== undefined ? settings.cropXPercent : null,
            camera_zoom: settings.cameraZoom !== undefined ? settings.cameraZoom : 1.0,
            podcast_top_crop_x: settings.podcastTopCropX !== undefined ? settings.podcastTopCropX : null,
            podcast_bottom_crop_x: settings.podcastBottomCropX !== undefined ? settings.podcastBottomCropX : null,
            podcast_top_zoom: settings.podcastTopZoom !== undefined ? settings.podcastTopZoom : 1.25,
            podcast_bottom_zoom: settings.podcastBottomZoom !== undefined ? settings.podcastBottomZoom : 1.25,
            podcast_mirror_bottom: settings.podcastMirrorBottom || false,
            podcast_divider: settings.podcastDivider !== undefined ? settings.podcastDivider : true,
            podcast_framing_mode: settings.podcastFramingMode || 'static',
            podcast_keyframes: settings.podcastKeyframes || null,
            framing_mode: settings.framingMode || 'static',
            framing_keyframes: settings.framingKeyframes || null,
            subtitle_y_percent: settings.subtitleYPercent,
            subtitle_offset_seconds: settings.subtitleOffsetSeconds !== undefined ? settings.subtitleOffsetSeconds : 0.0,
            subtitle_position_mode: settings.subtitlePositionMode || 'bottom',
            subtitle_center_y_percent: settings.subtitleCenterYPercent !== undefined ? settings.subtitleCenterYPercent : 50.0,
            words_per_chunk: settings.wordsPerChunk !== undefined ? settings.wordsPerChunk : 0,
            subtitle_bg_enabled: settings.subtitleBgEnabled || false,
            subtitle_bg_color: settings.subtitleBgColor || '#000000',
            subtitle_bg_opacity: settings.subtitleBgOpacity !== undefined ? settings.subtitleBgOpacity : 80.0,
            subtitle_bg_mode: settings.subtitleBgMode || 'full',
            subtitle_word_animation: settings.subtitleWordAnimation || 'stay',
            subtitle_outline_width: settings.subtitleOutlineWidth !== undefined ? settings.subtitleOutlineWidth : 4.0,
            subtitle_outline_color: settings.subtitleOutlineColor || '#000000',
            title_lines_mode: settings.titleLinesMode || 'auto',
            title_bg_enabled: settings.titleBgEnabled || false,
            title_bg_color: settings.titleBgColor || '#000000',
            title_bg_opacity: settings.titleBgOpacity !== undefined ? settings.titleBgOpacity : 80.0,
            title_outline_width: settings.titleOutlineWidth !== undefined ? settings.titleOutlineWidth : 3.0,
            title_outline_color: settings.titleOutlineColor || '#000000',
            create_zip: settings.createZip || false,
            // Background Music
            bgm_enabled: settings.bgmEnabled || false,
            bgm_file_path: settings.bgmFilePath || null,
            bgm_volume: settings.bgmVolume !== undefined ? settings.bgmVolume : 25.0,
            bgm_start_offset: settings.bgmStartOffset || 0.0,
            // Hook SFX
            hook_sfx_enabled: settings.hookSfxEnabled || false,
            hook_sfx_file_path: settings.hookSfxFilePath || null,
            hook_sfx_volume: settings.hookSfxVolume !== undefined ? settings.hookSfxVolume : 100.0,
            // Hook Teaser Frame Template
            hook_mode: settings.hookMode || 'normal',
            hook_teaser_duration: settings.hookTeaserDuration !== undefined ? settings.hookTeaserDuration : 5.0,
            hook_teaser_transition: settings.hookTeaserTransition || 'split',
            hook_teaser_frame_time: settings.hookTeaserFrameTime !== undefined ? settings.hookTeaserFrameTime : null,
            hook_teaser_custom_image: settings.hookTeaserCustomImage || null,
            // Raw Voice Audio Boost
            original_audio_volume: settings.originalAudioVolume !== undefined ? settings.originalAudioVolume : 100.0,
            // Watermark (Legacy fallback)
            watermark_enabled: settings.watermarkEnabled || false,
            watermark_type: settings.watermarkType || 'image',
            watermark_file_path: settings.watermarkFilePath || null,
            watermark_text: settings.watermarkText || null,
            watermark_size: settings.watermarkSize !== undefined ? settings.watermarkSize : 20.0,
            watermark_opacity: settings.watermarkOpacity !== undefined ? settings.watermarkOpacity : 100.0,
            watermark_x: settings.watermarkX !== undefined ? settings.watermarkX : 50.0,
            watermark_y: settings.watermarkY !== undefined ? settings.watermarkY : 8.0,
            // Source Channel Watermark
            source_watermark_enabled: settings.sourceWatermarkEnabled !== undefined ? settings.sourceWatermarkEnabled : true,
            source_watermark_type: settings.sourceWatermarkType || 'image',
            source_watermark_file_path: settings.sourceWatermarkFilePath || null,
            source_watermark_url: settings.sourceWatermarkUrl || null,
            source_watermark_text: settings.sourceWatermarkText || null,
            source_watermark_size: settings.sourceWatermarkSize !== undefined ? settings.sourceWatermarkSize : 20.0,
            source_watermark_opacity: settings.sourceWatermarkOpacity !== undefined ? settings.sourceWatermarkOpacity : 100.0,
            source_watermark_x: settings.sourceWatermarkX !== undefined ? settings.sourceWatermarkX : 50.0,
            source_watermark_y: settings.sourceWatermarkY !== undefined ? settings.sourceWatermarkY : 8.0,
            source_watermark_label_enabled: Boolean(settings.sourceWatermarkLabelEnabled),
            source_watermark_label_text: settings.sourceWatermarkLabelText || null,
            source_watermark_label_position: settings.sourceWatermarkLabelPosition || 'top',
            source_watermark_label_color: settings.sourceWatermarkLabelColor || '#f8fafc',
            source_watermark_label_outline_width: settings.sourceWatermarkLabelOutlineWidth !== undefined ? settings.sourceWatermarkLabelOutlineWidth : 2,
            source_watermark_label_outline_color: settings.sourceWatermarkLabelOutlineColor || '#0f172a',
            // Creator Watermark
            creator_watermark_enabled: settings.creatorWatermarkEnabled !== undefined ? settings.creatorWatermarkEnabled : true,
            creator_watermark_type: settings.creatorWatermarkType || 'image',
            creator_watermark_file_path: settings.creatorWatermarkFilePath || null,
            creator_watermark_url: settings.creatorWatermarkUrl || null,
            creator_watermark_text: settings.creatorWatermarkText || null,
            creator_watermark_size: settings.creatorWatermarkSize !== undefined ? settings.creatorWatermarkSize : 20.0,
            creator_watermark_opacity: settings.creatorWatermarkOpacity !== undefined ? settings.creatorWatermarkOpacity : 100.0,
            creator_watermark_x: settings.creatorWatermarkX !== undefined ? settings.creatorWatermarkX : 50.0,
            creator_watermark_y: settings.creatorWatermarkY !== undefined ? settings.creatorWatermarkY : 92.0,
            // Hardware Acceleration / Encoder
            hardware_accel: settings.hardwareAccel || 'auto',
            // Multi-Segment Merged Highlight Video
            render_mode: settings.renderMode || 'separate',
            compilation_title: settings.compilationTitle || null,
          },
          transcript: result.transcript,
        }),
      });

      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.detail || 'Failed to start batch render job');
      }

      const data = await resp.json();
      const batchId = data.batch_id;

      // Initialize inline batch progress on the side under live preview (no modal)
      const isMerged = settings.renderMode === 'merged';
      setBatchProgress({
        batch_id: batchId,
        total_clips: isMerged ? 1 : settings.selectedClips.length,
        current_clip_index: 0,
        overall_status: 'running',
        clips: isMerged ? [{
          clip_index: 0,
          title: settings.compilationTitle || (settings.selectedClips[0]?.title_suggestion || settings.selectedClips[0]?.title || 'Highlight Compilation') + ` (${settings.selectedClips.length} Segments)`,
          status: 'pending',
          progress_percent: 0,
        }] : settings.selectedClips.map((c, i) => {
          const base = (c.title_suggestion || c.title || `Clip #${i + 1}`).trim();
          const pfx = settings.titlePrefix || '';
          const sfx = settings.titleSuffix || '';
          const fullTitle = (pfx || sfx) ? `${pfx}${base}${sfx}`.trim() : base;
          return {
            clip_index: i,
            title: fullTitle,
            status: 'pending',
            progress_percent: 0,
          };
        })
      });

      // Listen to SSE progress
      listenToBatchProgress(batchId);
    } catch (err: any) {
      alert(err.message || 'Error launching batch render');
    } finally {
      setIsLaunchingRender(false);
    }
  };

  const handleCancelRender = useCallback(async () => {
    if (!batchProgress?.batch_id) return;
    const batchId = batchProgress.batch_id;

    setIsCancellingRender(true);

    if (batchId.startsWith('client_')) {
      clientRenderCancelledRef.current = true;
      setBatchProgress(prev => {
        if (!prev) return prev;
        return {
          ...prev,
          overall_status: 'cancelled',
          error_message: 'Render process was cancelled by the user.',
          clips: prev.clips.map(c =>
            (c.status === 'downloading' || c.status === 'transcribing' || c.status === 'rendering' || c.status === 'pending')
              ? { ...c, status: 'cancelled', error_message: 'Cancelled by user' }
              : c
          )
        };
      });
      setIsCancellingRender(false);
      return;
    }

    try {
      setBatchProgress(prev => {
        if (!prev) return prev;
        return {
          ...prev,
          overall_status: 'cancelling',
        };
      });

      await fetch(`/api/render-batch/${batchId}/cancel`, {
        method: 'POST',
      });

      if (batchEventSourceRef.current) {
        batchEventSourceRef.current.close();
        batchEventSourceRef.current = null;
      }

      setBatchProgress(prev => {
        if (!prev) return prev;
        return {
          ...prev,
          overall_status: 'cancelled',
          error_message: 'Render process was cancelled by the user.',
          clips: prev.clips.map(c =>
            (c.status === 'downloading' || c.status === 'transcribing' || c.status === 'rendering' || c.status === 'pending')
              ? { ...c, status: 'cancelled', error_message: 'Cancelled by user' }
              : c
          )
        };
      });
    } catch (err) {
      console.error('Failed to cancel render batch:', err);
    } finally {
      setIsCancellingRender(false);
    }
  }, [batchProgress?.batch_id]);

  const handleRetryBatchClip = async (clipIndex?: number) => {
    if (!batchProgress?.batch_id) return;
    const batchId = batchProgress.batch_id;
    try {
      // Optimistically update the UI to show 'pending' / retrying state for selected clip(s)
      setBatchProgress(prev => {
        if (!prev) return prev;
        return {
          ...prev,
          overall_status: 'running',
          clips: prev.clips.map(c => {
            if (clipIndex === undefined || c.clip_index === clipIndex) {
              if (c.status === 'error' || c.status === 'cancelled' || c.status === 'pending') {
                return { ...c, status: 'pending', progress_percent: 0, error: undefined };
              }
            }
            return c;
          })
        };
      });

      const userCookies = getStoredCookies();
      const resp = await fetch(`/api/render-batch/${batchId}/retry`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          clip_indices: clipIndex !== undefined ? [clipIndex] : undefined,
          cookies: userCookies || undefined,
        }),
      });

      if (!resp.ok) {
        const errJson = await resp.json().catch(() => ({}));
        throw new Error(errJson.detail || 'Failed to retry rendering');
      }

      // Reconnect SSE to track retry progress
      listenToBatchProgress(batchId);
    } catch (err: any) {
      alert(err.message || 'Error retrying clip rendering');
    }
  };

  // History feature: previously analyzed videos from localStorage
  interface HistoryEntry {
    video_id: string;
    title: string;
    duration_pref: string;
    clip_count: number;
    analyzed_at: string;
    thumbnail: string;
    url: string;
    source_type?: 'youtube' | 'upload' | 'gdrive' | 'twitch';
    video_url?: string;
    range_suffix?: string;
    summary?: string;
    clip_titles?: string[];
    key_quotes?: string[];
  }
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [showHistory, setShowHistory] = useState(true);
  const [historySearchQuery, setHistorySearchQuery] = useState('');
  const [confirmClearAll, setConfirmClearAll] = useState(false);

  // Audio/video playback state tracking
  const [currentTime, setCurrentTime] = useState(0);
  const playerRef = useRef<any>(null);
  const directVideoPlayerRef = useRef<HTMLVideoElement | null>(null);
  const twitchPlayerRef = useRef<any>(null);
  const trackingInterval = useRef<number | null>(null);
  const clipEndIntervalRef = useRef<number | null>(null);
  const loadingSectionRef = useRef<HTMLElement | null>(null);
  const [toastMessage, setToastMessageState] = useState<string | null>(null);
  const toastTimeoutRef = useRef<number | null>(null);

  const setToastMessage = useCallback((msg: string | null, durationMs = 4000) => {
    if (toastTimeoutRef.current) {
      clearTimeout(toastTimeoutRef.current);
      toastTimeoutRef.current = null;
    }
    setToastMessageState(msg);
    if (msg && durationMs > 0) {
      toastTimeoutRef.current = window.setTimeout(() => {
        setToastMessageState(null);
        toastTimeoutRef.current = null;
      }, durationMs);
    }
  }, []);
  const [isClearingGlobalTemp, setIsClearingGlobalTemp] = useState<boolean>(false);
  const [showGlobalClearModal, setShowGlobalClearModal] = useState<boolean>(false);

  const executeGlobalClearTemp = async () => {
    if (isClearingGlobalTemp) return;
    setIsClearingGlobalTemp(true);
    try {
      const resp = await fetch('/api/clear-temp', { method: 'POST' });
      if (resp.ok) {
        const data = await resp.json();
        setToastMessage(data.message || t.header.clearedTempSuccess);
        setTimeout(() => setToastMessage(null), 3500);
      } else {
        setToastMessage(t.header.clearedTempFailed);
        setTimeout(() => setToastMessage(null), 3000);
      }
    } catch (e) {
      console.error('Failed to clear temp folder:', e);
      setToastMessage(t.header.clearedTempError);
      setTimeout(() => setToastMessage(null), 3000);
    } finally {
      setIsClearingGlobalTemp(false);
      setShowGlobalClearModal(false);
    }
  };
  const [copyTimestampMenuTarget, setCopyTimestampMenuTarget] = useState<'toolbar' | 'overview' | null>(null);
  const [copyTimestampScope, setCopyTimestampScope] = useState<'all' | 'marked'>('all');

  // Close timestamp format menu on click outside or escape
  useEffect(() => {
    if (!copyTimestampMenuTarget) return;
    const handleClickOutside = () => setCopyTimestampMenuTarget(null);
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setCopyTimestampMenuTarget(null);
    };
    document.addEventListener('click', handleClickOutside);
    window.addEventListener('keydown', handleKeyDown);
    return () => {
      document.removeEventListener('click', handleClickOutside);
      window.removeEventListener('keydown', handleKeyDown);
    };
  }, [copyTimestampMenuTarget]);

  // Automatically scroll down to the loading progress section when analysis starts
  useEffect(() => {
    if (loading) {
      const scrollTimer = setTimeout(() => {
        if (loadingSectionRef.current) {
          loadingSectionRef.current.scrollIntoView({ behavior: 'smooth', block: 'start' });
        } else {
          const el = document.getElementById('loading-progress-section');
          el?.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }, 100);
      return () => clearTimeout(scrollTimer);
    }
  }, [loading]);

  // Initialize YouTube IFrame API
  useEffect(() => {
    // Check if script is already injected
    const existingScript = document.getElementById('youtube-iframe-api-script');
    if (!existingScript) {
      const tag = document.createElement('script');
      tag.id = 'youtube-iframe-api-script';
      tag.src = 'https://www.youtube.com/iframe_api';
      const firstScriptTag = document.getElementsByTagName('script')[0];
      firstScriptTag.parentNode?.insertBefore(tag, firstScriptTag);
    }

    // Set global callback
    window.onYouTubeIframeAPIReady = () => {
      // Re-trigger player init if a result is already loaded
      if (result) {
        initPlayer(result.video_id);
      }
    };

    return () => {
      stopTracking();
      if (clipEndIntervalRef.current !== null) {
        clearInterval(clipEndIntervalRef.current);
      }
    };
  }, [result]);

  // Fetch available AI models when any valid Gemini API key is configured
  const validGeminiKeysSignature = validGeminiKeys.join('|');
  useEffect(() => {
    const fetchModels = async () => {
      const candidateKeys = validGeminiKeysSignature
        .split('|')
        .filter((k) => k.length >= 20 && k.toLowerCase() !== 'mock');
      if (candidateKeys.length === 0) {
        setAvailableModels([]);
        return;
      }
      const storedMeta = readStoredGeminiKeyMeta();
      const nowMs = Date.now();
      const isKeyBlocked = (k: string) => {
        const m = storedMeta[k];
        return Boolean(m && (m.status === 'invalid' || (typeof m.untilMs === 'number' && m.untilMs > nowMs)));
      };
      const preferredStored = localStorage.getItem('cheat_clip_last_working_gemini_key') || '';
      const primaryHealthy =
        (preferredStored && candidateKeys.includes(preferredStored) && !isKeyBlocked(preferredStored) ? preferredStored : '') ||
        candidateKeys.find((k) => !isKeyBlocked(k)) ||
        candidateKeys[0];

      setLoadingModels(true);
      try {
        const [modelsResult, healthResult] = await Promise.allSettled([
          resilientFetch('/api/models', {
            headers: {
              'X-Gemini-API-Key': primaryHealthy,
              'X-Gemini-API-Keys': candidateKeys.join(','),
            },
            maxRetries: 3,
            retryDelay: 800,
            silent: true,
          }),
          resilientFetch('/api/gemini-health/status', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ api_keys: candidateKeys }),
            maxRetries: 2,
            retryDelay: 800,
            silent: true,
          }),
        ]);

        let healthData: {
          daily_rest_mode?: GeminiRestMode;
          last_working_model?: string | null;
          proven_models_only?: boolean;
          proven_models?: string[];
          keys?: Array<{
            slot: number;
            status: 'ready' | 'quota' | 'invalid';
            limit_type?: 'rpm' | 'daily' | 'invalid' | null;
            cooldown_until_ms?: number | null;
          }>;
        } | null = null;

        if (healthResult.status === 'fulfilled' && healthResult.value.ok) {
          healthData = await healthResult.value.json();
          if (healthData) {
            if (
              healthData.daily_rest_mode === 'pacific_midnight' ||
              healthData.daily_rest_mode === '24h' ||
              healthData.daily_rest_mode === '1h'
            ) {
              setDailyRestMode(healthData.daily_rest_mode);
              try {
                localStorage.setItem(GEMINI_DAILY_REST_MODE_KEY, healthData.daily_rest_mode);
              } catch {
                // Ignore storage errors
              }
            }
            if (typeof healthData.proven_models_only === 'boolean') {
              setProvenModelsOnly(healthData.proven_models_only);
              try {
                localStorage.setItem(GEMINI_PROVEN_ONLY_KEY, healthData.proven_models_only ? 'true' : 'false');
              } catch {
                // Ignore storage errors
              }
            }
            if (Array.isArray(healthData.proven_models)) {
              const cleanProven = healthData.proven_models.filter(
                (m): m is string => typeof m === 'string' && !m.includes('1.5') && !m.includes('1.0')
              );
              if (cleanProven.length > 0) {
                setProvenGeminiModels(cleanProven);
                try {
                  localStorage.setItem(GEMINI_PROVEN_MODELS_KEY, JSON.stringify(cleanProven));
                } catch {
                  // Ignore storage errors
                }
              }
            }
            if (
              healthData.last_working_model &&
              !healthData.last_working_model.includes('1.5') &&
              !healthData.last_working_model.includes('1.0') &&
              !healthData.last_working_model.includes('vision')
            ) {
              const lwModel = healthData.last_working_model;
              setLastWorkingGeminiModel(lwModel);
              try {
                localStorage.setItem(GEMINI_LAST_WORKING_MODEL_KEY, lwModel);
              } catch {
                // Ignore storage errors
              }
            }
            if (Array.isArray(healthData.keys)) {
              const syncNow = Date.now();
              setGeminiKeyStatuses((prev) => {
                const next = { ...prev };
                healthData!.keys!.forEach((kInfo) => {
                  const kStr = candidateKeys[kInfo.slot - 1];
                  if (!kStr) return;
                  if (kInfo.status === 'invalid') {
                    next[kStr] = 'invalid';
                  } else if (kInfo.status === 'quota' && kInfo.cooldown_until_ms && kInfo.cooldown_until_ms > syncNow) {
                    next[kStr] = 'quota';
                  } else if (kInfo.status === 'ready' && (next[kStr] === 'quota' || next[kStr] === 'invalid')) {
                    delete next[kStr];
                  }
                });
                return next;
              });
              setGeminiKeyCooldowns((prev) => {
                const next = { ...prev };
                healthData!.keys!.forEach((kInfo) => {
                  const kStr = candidateKeys[kInfo.slot - 1];
                  if (!kStr) return;
                  if (kInfo.status === 'quota' && kInfo.cooldown_until_ms && kInfo.cooldown_until_ms > syncNow) {
                    next[kStr] = kInfo.cooldown_until_ms;
                  } else {
                    delete next[kStr];
                  }
                });
                return next;
              });
              setGeminiKeyLimitTypes((prev) => {
                const next = { ...prev };
                healthData!.keys!.forEach((kInfo) => {
                  const kStr = candidateKeys[kInfo.slot - 1];
                  if (!kStr) return;
                  if (kInfo.status === 'invalid') {
                    next[kStr] = 'invalid';
                  } else if (kInfo.status === 'quota' && kInfo.cooldown_until_ms && kInfo.cooldown_until_ms > syncNow) {
                    next[kStr] = kInfo.limit_type === 'rpm' ? 'rpm' : 'daily';
                  } else {
                    delete next[kStr];
                  }
                });
                return next;
              });
            }
          }
        }

        if (modelsResult.status === 'fulfilled' && modelsResult.value.ok) {
          const data = await modelsResult.value.json();
          if (data.models && data.models.length > 0) {
            setAvailableModels(data.models);
            const backendWinModel = healthData?.last_working_model;
            const localWinModel = localStorage.getItem(GEMINI_LAST_WORKING_MODEL_KEY) || '';
            const preferredWin =
              (backendWinModel && data.models.includes(backendWinModel) ? backendWinModel : '') ||
              (localWinModel && data.models.includes(localWinModel) ? localWinModel : '');
            setSelectedModel((currModel) => {
              if (preferredWin && !localStorage.getItem('cheat_clip_selected_model')) {
                localStorage.setItem('cheat_clip_selected_model', preferredWin);
                return preferredWin;
              }
              if (!data.models.includes(currModel) || currModel.includes('1.5') || currModel.includes('1.0') || currModel.includes('vision')) {
                const fallback = preferredWin || data.models.find((m: string) => m.includes('flash')) || data.models[0] || 'gemini-2.5-flash';
                localStorage.setItem('cheat_clip_selected_model', fallback);
                return fallback;
              }
              return currModel;
            });
          }
        }
      } catch (err) {
        console.error('Failed to retrieve available models:', err);
      } finally {
        setLoadingModels(false);
      }
    };

    const delayDebounce = setTimeout(() => {
      fetchModels();
    }, 600);

    return () => clearTimeout(delayDebounce);
  }, [validGeminiKeysSignature]);

  // OpenRouter models retrieval
  useEffect(() => {
    let isCancelled = false;
    const fetchOpenRouterModels = async () => {
      setLoadingOpenRouterModels(true);
      try {
        const cleanKey = openRouterKey.trim();
        const res = await resilientFetch('/api/openrouter-models', {
          headers: cleanKey ? {
            'X-OpenRouter-API-Key': cleanKey,
            'Authorization': `Bearer ${cleanKey}`
          } : undefined,
          maxRetries: 2,
          retryDelay: 800,
          silent: true
        });
        if (res.ok && !isCancelled) {
          const data = await res.json();
          if (data.models && Array.isArray(data.models) && data.models.length > 0) {
            setOpenRouterModels(data.models);
          }
        }
      } catch (err) {
        console.error('Failed to retrieve OpenRouter models:', err);
      } finally {
        if (!isCancelled) setLoadingOpenRouterModels(false);
      }
    };

    fetchOpenRouterModels();
    return () => {
      isCancelled = true;
    };
  }, [openRouterKey]);

  // Sync marked clips with local storage based on active video ID
  useEffect(() => {
    if (result?.video_id) {
      const saved = localStorage.getItem(`marked_clips_${result.video_id}`);
      if (saved) {
        try {
          setMarkedClips(JSON.parse(saved));
        } catch (_) {
          setMarkedClips({});
        }
      } else {
        setMarkedClips({});
      }
    } else {
      setMarkedClips({});
    }
  }, [result]);

  // Clear expanded clip index when filters or sorting change
  useEffect(() => {
    setExpandedClipIndex(null);
  }, [sortBy, viralityFilter, searchQuery]);

  const toggleMarkedClip = (clipId: string) => {
    if (!result?.video_id) return;
    const updated = {
      ...markedClips,
      [clipId]: !markedClips[clipId]
    };
    setMarkedClips(updated);
    localStorage.setItem(`marked_clips_${result.video_id}`, JSON.stringify(updated));
  };

  const toggleAllMarkedClips = (forceSelect?: boolean) => {
    if (!result?.video_id || !result.clips || result.clips.length === 0) return;
    const allCurrentlyMarked = result.clips.every(c => !!markedClips[`${c.start_time}_${c.end_time}`]);
    const shouldSelect = forceSelect !== undefined ? forceSelect : !allCurrentlyMarked;

    const updated: Record<string, boolean> = { ...markedClips };
    if (shouldSelect) {
      result.clips.forEach(clip => {
        updated[`${clip.start_time}_${clip.end_time}`] = true;
      });
    } else {
      result.clips.forEach(clip => {
        delete updated[`${clip.start_time}_${clip.end_time}`];
      });
    }
    setMarkedClips(updated);
    localStorage.setItem(`marked_clips_${result.video_id}`, JSON.stringify(updated));
  };

  // Scan localStorage and build the history list from cache keys
  const refreshHistory = () => {
    const entries: HistoryEntry[] = [];
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (key && key.startsWith('cheat_clip_cache_')) {
        try {
          const raw = localStorage.getItem(key);
          if (!raw) continue;
          const data: AnalyzeResponse = JSON.parse(raw);

          if (!data || !data.video_id) continue;

          const video_id = data.video_id;
          const rest = key.substring('cheat_clip_cache_'.length);
          const suffix = rest.substring(video_id.length + 1); // skip video_id and trailing '_'
          const duration_pref = suffix.split('_')[0];
          const range_suffix = suffix.substring(duration_pref.length);

          // Try reading cached timestamp stored separately
          const tsKey = `cheat_clip_ts_${video_id}_${duration_pref}${range_suffix}`;
          const analyzed_at = localStorage.getItem(tsKey) || new Date().toISOString();
          const clip_titles = (data.clips || []).map((c: any) => c.title || '').filter(Boolean);
          const key_quotes = (data.clips || []).flatMap((c: any) => c.key_quotes || []).filter(Boolean);

          const isGDrive = data.source_type === 'gdrive' || video_id.startsWith('gdrive_');
          const isUpload = data.source_type === 'upload' || video_id.startsWith('upload_');
          const isTwitch = data.source_type === 'twitch' || video_id.startsWith('twitch_');
          const sourceType: 'youtube' | 'upload' | 'gdrive' | 'twitch' = isTwitch ? 'twitch' : (isGDrive ? 'gdrive' : (isUpload ? 'upload' : 'youtube'));

          // Determine appropriate link and thumbnail
          let itemUrl = `https://www.youtube.com/watch?v=${video_id}`;
          if (isTwitch) {
            itemUrl = data.video_url || (video_id.startsWith('twitch_clip_') ? `https://clips.twitch.tv/${video_id.replace('twitch_clip_', '')}` : `https://www.twitch.tv/videos/${video_id.replace('twitch_', '')}`);
          } else if (isGDrive) {
            const gdriveIdMatch = video_id.match(/gdrive_([a-zA-Z0-9_-]+)/);
            const gdriveId = gdriveIdMatch ? gdriveIdMatch[1] : '';
            itemUrl = gdriveId ? `https://drive.google.com/file/d/${gdriveId}/view` : (data.video_url || '');
          } else if (isUpload) {
            itemUrl = data.video_url || `/api/video/${video_id}`;
          }

          const thumb = (isGDrive || isUpload || isTwitch)
            ? `/api/frame/${encodeURIComponent(video_id)}?t=2`
            : `https://img.youtube.com/vi/${video_id}/mqdefault.jpg`;

          entries.push({
            video_id,
            title: data.title,
            duration_pref,
            clip_count: data.clips?.length || 0,
            analyzed_at,
            thumbnail: thumb,
            url: itemUrl,
            source_type: sourceType,
            video_url: data.video_url,
            range_suffix,
            summary: data.summary || '',
            clip_titles,
            key_quotes
          });
        } catch (_) {
          // Skip malformed entries
        }
      }
    }
    // Sort by most recent first
    entries.sort((a, b) => new Date(b.analyzed_at).getTime() - new Date(a.analyzed_at).getTime());
    setHistory(entries);
  };

  // Load history on mount
  useEffect(() => {
    refreshHistory();
  }, []);

  const triggerFramePrewarmForResult = useCallback((analysisData: AnalyzeResponse | null | undefined, fallbackUrl?: string) => {
    if (!analysisData?.video_id || !analysisData.clips?.length) return;
    const { hookMode, hookTeaserFrameTime } = getSavedHookFramePrefs();
    const warmTimestamps = analysisData.clips.map(c =>
      computeClipFrameTimestamp(c, hookMode, hookTeaserFrameTime)
    );
    void prewarmClipFramesBatch(
      analysisData.video_id,
      analysisData.video_url || fallbackUrl,
      warmTimestamps,
      getStoredCookies() || undefined
    );
  }, []);

  const handleStopBatchQueue = useCallback(() => {
    if (batchTrackAbortRef.current) {
      batchTrackAbortRef.current.abort();
      batchTrackAbortRef.current = null;
    }
    setClipPrepStageMap({});
    setBatchTrackQueueState(null);
    setToastMessage(t.results.batchQueueStoppedToast, 3000);
  }, [setToastMessage, t.results.batchQueueStoppedToast]);

  const runClipPrepQueue = useCallback(async (
    clipsToProcess: ViralClip[],
    targetResult: AnalyzeResponse,
    options?: { forceRetrack?: boolean; syncAudio?: boolean; fallbackUrl?: string }
  ) => {
    if (!targetResult?.video_id || !clipsToProcess.length) return;
    if (batchTrackAbortRef.current) {
      batchTrackAbortRef.current.abort();
    }
    const controller = new AbortController();
    batchTrackAbortRef.current = controller;

    const isBatch = clipsToProcess.length > 1;
    const shouldSyncAudio = options?.syncAudio ?? autoSyncAudioAfterTrack;
    const targetVideoId = targetResult.video_id;
    const targetVideoUrl = targetResult.video_url || options?.fallbackUrl || url;

    if (isBatch) {
      const initialStages: Record<string, 'queued' | 'tracking' | 'syncing'> = {};
      clipsToProcess.forEach((c) => {
        initialStages[getClipKey(c)] = 'queued';
      });
      setClipPrepStageMap(initialStages);
    }

    let localTracked = loadTrackedClipsMap(targetVideoId);
    const localSynced = loadSyncedClipKeysSet(targetVideoId);
    let processedCount = 0;

    try {
      for (let i = 0; i < clipsToProcess.length; i++) {
        if (controller.signal.aborted) break;
        const clip = clipsToProcess[i];
        const ck = getClipKey(clip);
        const clipTitle = clip.title_suggestion || clip.title || `#${i + 1}`;

        setClipPrepStageMap((prev) => ({ ...prev, [ck]: 'tracking' }));
        if (isBatch) {
          setBatchTrackQueueState({
            active: true,
            done: i,
            total: clipsToProcess.length,
            stage: 'track',
            currentTitle: clipTitle,
          });
        }

        const trackRes = await trackClipFramingFromResults({
          videoId: targetVideoId,
          videoUrl: targetVideoUrl,
          clip,
          forceRetrack: options?.forceRetrack ?? false,
          signal: controller.signal,
        });
        if (controller.signal.aborted) break;

        if (trackRes.ok) {
          localTracked = {
            ...localTracked,
            [ck]: {
              source: trackRes.source,
              keyframeCount: trackRes.keyframeCount,
              trackedAt: Date.now(),
            },
          };
          saveTrackedClipsMap(targetVideoId, localTracked);
          setTrackedClipsMap(localTracked);
        }

        if (shouldSyncAudio && (!localSynced[ck] || options?.forceRetrack)) {
          setClipPrepStageMap((prev) => ({ ...prev, [ck]: 'syncing' }));
          if (isBatch) {
            setBatchTrackQueueState({
              active: true,
              done: i,
              total: clipsToProcess.length,
              stage: 'sync',
              currentTitle: clipTitle,
            });
          }
          const syncRes = await syncClipAudioFromResults({
            videoId: targetVideoId,
            videoUrl: targetVideoUrl,
            clip,
            transcript: targetResult.transcript,
            language: transcriptLanguage,
            signal: controller.signal,
          });
          if (controller.signal.aborted) break;
          if (syncRes.ok) {
            localSynced[ck] = true;
            setSyncedClipsMap((prev) => ({ ...prev, [ck]: true }));
            setExternalSubtitlesVersion((v) => v + 1);
          }
        }

        processedCount += 1;
        setClipPrepStageMap((prev) => {
          const next = { ...prev };
          delete next[ck];
          return next;
        });
        if (isBatch) {
          setBatchTrackQueueState({
            active: true,
            done: i + 1,
            total: clipsToProcess.length,
            stage: 'track',
            currentTitle: clipTitle,
          });
        }
      }

      if (!controller.signal.aborted && processedCount > 0) {
        if (isBatch) {
          setToastMessage(t.results.batchQueueDoneToast(processedCount), 4000);
        } else {
          const onlyTitle = clipsToProcess[0].title_suggestion || clipsToProcess[0].title || 'Klip';
          setToastMessage(t.results.trackSingleDoneToast(onlyTitle), 3000);
        }
      }
    } catch (err: unknown) {
      if (!(err instanceof Error && err.name === 'AbortError')) {
        console.warn('Clip prep queue error:', err);
      }
    } finally {
      if (batchTrackAbortRef.current === controller) {
        batchTrackAbortRef.current = null;
        setClipPrepStageMap({});
        setBatchTrackQueueState(null);
      }
    }
  }, [autoSyncAudioAfterTrack, setToastMessage, t.results, transcriptLanguage, url]);

  const finalizeLoadedAnalysisResult = useCallback((
    loadedData: AnalyzeResponse,
    sourceUrl: string,
    opts?: { isManual?: boolean; isCachedOrHistory?: boolean }
  ) => {
    const hasClips = Boolean(loadedData.clips && loadedData.clips.length > 0);
    const isManual = Boolean(opts?.isManual || !hasClips);
    const shouldAutoSingleStudio =
      autoProcessAfterAnalyze && trackingScope === 'single' && !isManual;
    const shouldAutoFreshBatchQueue =
      autoProcessAfterAnalyze && trackingScope === 'all' && !isManual && !opts?.isCachedOrHistory;

    setResult(loadedData);
    setWorkflowTab(shouldAutoSingleStudio ? 'clipper' : 'clips');
    setLoading(false);

    if (hasClips) {
      // Opsi B: Eagerly prewarm lightweight JPEG reel thumbnails for all clips (throttled by backend CPU preset)
      triggerFramePrewarmForResult(loadedData, sourceUrl);
    }

    if (shouldAutoSingleStudio) {
      setActiveClip(loadedData.clips[0]);
      window.setTimeout(() => {
        const studioEl = document.getElementById('clip-studio-section') || document.querySelector('.dashboard-grid');
        if (studioEl) {
          studioEl.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }, 250);
    } else {
      setActiveClip(null);
    }

    if (shouldAutoFreshBatchQueue) {
      void runClipPrepQueue(loadedData.clips, loadedData, {
        syncAudio: autoSyncAudioAfterTrack,
        fallbackUrl: sourceUrl,
      });
    }
  }, [
    autoProcessAfterAnalyze,
    autoSyncAudioAfterTrack,
    runClipPrepQueue,
    trackingScope,
    triggerFramePrewarmForResult,
  ]);

  const loadFromHistory = (entry: HistoryEntry) => {
    const rangeSuffix = entry.range_suffix || '';
    const cacheKey = `cheat_clip_cache_${entry.video_id}_${entry.duration_pref}${rangeSuffix}`;
    const raw = localStorage.getItem(cacheKey);
    if (!raw) return;
    try {
      const data: AnalyzeResponse = JSON.parse(raw);
      activeCacheKeyRef.current = cacheKey;
      const isManualEntry =
        entry.duration_pref === 'manual' ||
        rangeSuffix.includes('_model_manual') ||
        data.model === 'Manual Mode (No AI)';
      if (isManualEntry) {
        setApiProvider('manual');
        localStorage.setItem('cheat_clip_api_provider', 'manual');
      }

      const isGDrive = data.source_type === 'gdrive' || entry.source_type === 'gdrive' || entry.video_id.startsWith('gdrive_');
      const isUpload = data.source_type === 'upload' || entry.source_type === 'upload' || entry.video_id.startsWith('upload_');
      const isTwitch = data.source_type === 'twitch' || entry.source_type === 'twitch' || entry.video_id.startsWith('twitch_');

      if (isTwitch) {
        setSourceMode('twitch');
        setUrl(entry.url);
        setTwitchUrl(entry.url);
        setGdriveUrl('');
        setUploadedVideoInfo(null);
        setUploadedVideoFile(null);
      } else if (isGDrive) {
        setSourceMode('gdrive');
        setUrl('');
        const gdriveIdMatch = entry.video_id.match(/gdrive_([a-zA-Z0-9_-]+)/);
        const gdriveId = gdriveIdMatch ? gdriveIdMatch[1] : '';
        const targetGDriveUrl = (entry.url && entry.url.includes('drive.google.com'))
          ? entry.url
          : (gdriveId ? `https://drive.google.com/file/d/${gdriveId}/view` : entry.video_id);
        setGdriveUrl(targetGDriveUrl);
        setUploadedVideoInfo(null);
        setUploadedVideoFile(null);
      } else if (isUpload) {
        setSourceMode('upload');
        setUrl('');
        setGdriveUrl('');
        setUploadedVideoInfo({
          videoId: data.video_id,
          filename: data.title || data.video_id,
          savedName: data.video_url?.replace('/api/video/', '') || data.video_id,
          duration: data.duration,
          videoUrl: data.video_url || `/api/video/${data.video_id}`,
          filePath: '',
          width: 1080,
          height: 1920
        });
        setUploadedVideoFile(null);
      } else {
        setSourceMode('youtube');
        setUrl(entry.url || `https://www.youtube.com/watch?v=${entry.video_id}`);
        setGdriveUrl('');
        setUploadedVideoInfo(null);
        setUploadedVideoFile(null);
      }

      setDurationPref(
        VALID_DURATION_PRESETS.includes(entry.duration_pref as DurationPreset)
          ? (entry.duration_pref as DurationPreset)
          : '30s'
      );

      // Restore clip count mode
      if (entry.range_suffix?.includes('_clips_auto')) {
        setClipCountMode('auto');
      } else {
        const clipMatch = entry.range_suffix?.match(/_clips_(\d+)/);
        if (clipMatch) {
          setClipCountMode('custom');
          setTargetClipCount(Number(clipMatch[1]));
        }
      }

      // Restore subtitle source state
      if (entry.range_suffix?.includes('_manual')) {
        setSubtitlesSource('manual');
      } else {
        setSubtitlesSource('youtube');
      }

      // Restore transcript language if available in range_suffix
      if (entry.range_suffix?.includes('_lang_en')) {
        setTranscriptLanguage('en');
      } else if (entry.range_suffix?.includes('_lang_id')) {
        setTranscriptLanguage('id');
      }

      // Restore range inputs if they were custom
      if (entry.range_suffix) {
        const cleanRangeSuffix = entry.range_suffix.replace('_manual', '');
        const rangeMatch = cleanRangeSuffix.match(/_range_([^_]+)_([^_]+)/);
        if (rangeMatch) {
          setRangeType('custom');
          const startVal = rangeMatch[1];
          const endVal = rangeMatch[2];

          setCustomRangeStart(startVal !== '0' ? formatSeconds(Number(startVal)) : '');
          setCustomRangeEnd(endVal !== 'end' ? formatSeconds(Number(endVal)) : '');
        } else {
          setRangeType('entire');
          setCustomRangeStart('');
          setCustomRangeEnd('');
        }
      } else {
        setRangeType('entire');
        setCustomRangeStart('');
        setCustomRangeEnd('');
      }

      // Destroy any existing player immediately before state resets
      destroyPlayer();
      setLoading(true);
      setError(null);
      setResult(null);
      setActiveClip(null);
      setCurrentStep(1);
      setStepProgress({ 1: 100, 2: 0, 3: 0, 4: 0 });
      setOverallProgress(25);
      setLoadingDetails(t.loading.loadingFromHistory);
      setTimeout(() => {
        setCurrentStep(4);
        setStepProgress({ 1: 100, 2: 100, 3: 100, 4: 85 });
        setOverallProgress(90);
        setAiStage(t.loading.restoringHotspots);
        setAiDetail(t.loading.reconstructingTimestamps);
        setLoadingDetails(t.loading.reconstructingTimestamps);
        setTimeout(() => {
          setStepProgress({ 1: 100, 2: 100, 3: 100, 4: 100 });
          setOverallProgress(100);
          const isManualHistory =
            entry.duration_pref === 'manual' ||
            rangeSuffix.includes('_model_manual') ||
            data.model === 'Manual Mode (No AI)';
          setShowHistory(true);
          finalizeLoadedAnalysisResult(data, entry.url, {
            isManual: isManualHistory,
            isCachedOrHistory: true,
          });
          // Force recreate the player since we destroyed it
          setTimeout(() => initPlayer(data.video_id, true), 150);
        }, 500);
      }, 600);
    } catch (_) {
      setToastMessage(t.form.historyLoadFailed);
      setTimeout(() => setToastMessage(null), 3000);
    }
  };

  const deleteHistoryEntry = (entry: HistoryEntry, e: React.MouseEvent) => {
    e.stopPropagation();
    const rangeSuffix = entry.range_suffix || '';
    const cacheKey = `cheat_clip_cache_${entry.video_id}_${entry.duration_pref}${rangeSuffix}`;
    const tsKey = `cheat_clip_ts_${entry.video_id}_${entry.duration_pref}${rangeSuffix}`;
    localStorage.removeItem(cacheKey);
    localStorage.removeItem(tsKey);
    refreshHistory();
    setToastMessage(t.form.removedFromHistory(entry.title));
    setTimeout(() => setToastMessage(null), 3000);
  };

  const clearAllHistory = () => {
    const toRemove: string[] = [];
    for (let i = 0; i < localStorage.length; i++) {
      const key = localStorage.key(i);
      if (key && (key.startsWith('cheat_clip_cache_') || key.startsWith('cheat_clip_ts_'))) {
        toRemove.push(key);
      }
    }
    toRemove.forEach(k => localStorage.removeItem(k));
    setHistory([]);
    setToastMessage(t.form.allHistoryCleared);
    setTimeout(() => setToastMessage(null), 3000);
  };

  const formatRelativeTime = (iso: string) => {
    const diff = Date.now() - new Date(iso).getTime();
    const mins = Math.floor(diff / 60000);
    if (mins < 1) return t.relativeTime.justNow;
    if (mins < 60) return t.relativeTime.minsAgo(mins);
    const hrs = Math.floor(mins / 60);
    if (hrs < 24) return t.relativeTime.hrsAgo(hrs);
    const days = Math.floor(hrs / 24);
    return t.relativeTime.daysAgo(days);
  };


  const destroyPlayer = () => {
    stopTracking();
    if (twitchPlayerRef.current) {
      twitchPlayerRef.current = null;
      const twContainer = document.getElementById('twitch-player-container');
      if (twContainer) {
        twContainer.innerHTML = '<div id="twitch-player"></div>';
      }
    }
    if (playerRef.current) {
      try {
        if (typeof playerRef.current.destroy === 'function') {
          playerRef.current.destroy();
        }
      } catch (e) {
        console.warn('Error destroying player:', e);
      }
      playerRef.current = null;
    }
    const container = document.getElementById('youtube-player-container');
    if (container) {
      container.innerHTML = '<div id="youtube-player"></div>';
    }
  };

  const initTwitchPlayer = (videoId: string, forceRecreate = false) => {
    const isClip = videoId.startsWith('twitch_clip_');
    const rawId = isClip ? videoId.replace('twitch_clip_', '') : videoId.replace('twitch_', '');
    const container = document.getElementById('twitch-player-container');
    if (!container) {
      setTimeout(() => initTwitchPlayer(videoId, forceRecreate), 100);
      return;
    }

    if (twitchPlayerRef.current) {
      twitchPlayerRef.current = null;
      try {
        container.innerHTML = '<div id="twitch-player"></div>';
      } catch (_) {}
    }

    if ((window as any).Twitch && (window as any).Twitch.Player) {
      if (!document.getElementById('twitch-player')) {
        container.innerHTML = '<div id="twitch-player"></div>';
      }
      try {
        const opts: any = {
          width: '100%',
          height: '100%',
          autoplay: false,
          parent: [window.location.hostname || 'localhost', 'localhost', '127.0.0.1']
        };
        if (isClip) {
          opts.clip = rawId;
        } else {
          opts.video = rawId;
        }
        const player = new (window as any).Twitch.Player('twitch-player', opts);
        twitchPlayerRef.current = player;
        player.addEventListener((window as any).Twitch.Player.PLAY, () => {
          startTracking();
        });
        player.addEventListener((window as any).Twitch.Player.PAUSE, () => {
          stopTracking();
          if (player.getCurrentTime) {
            setCurrentTime(player.getCurrentTime());
          }
        });
        player.addEventListener((window as any).Twitch.Player.READY, () => {
          console.log('Twitch Player Ready');
        });
      } catch (err) {
        console.error('Error instantiating Twitch Player:', err);
      }
    } else {
      setTimeout(() => initTwitchPlayer(videoId, forceRecreate), 200);
    }
  };

  const initPlayer = (videoId: string, forceRecreate = false) => {
    if (!videoId || videoId.startsWith('upload_') || videoId.startsWith('gdrive_')) {
      return;
    }
    if (videoId.startsWith('twitch_')) {
      initTwitchPlayer(videoId, forceRecreate);
      return;
    }
    // If player already exists and we're not forcing recreate, try to load new video
    if (!forceRecreate && playerRef.current && typeof playerRef.current.loadVideoById === 'function') {
      try {
        playerRef.current.loadVideoById(videoId);
        return;
      } catch (e) {
        console.error('Failed to load video on existing player, will recreate...', e);
      }
    }

    // Ensure target container is rendered in the DOM before instantiating the player.
    // If React hasn't completed mounting the dashboard yet, wait and retry.
    const container = document.getElementById('youtube-player-container');
    if (!container) {
      setTimeout(() => initPlayer(videoId, forceRecreate), 100);
      return;
    }

    // Destroy any stale player first
    if (playerRef.current) {
      destroyPlayer();
    }

    // Create player if YT API is loaded
    if (window.YT && window.YT.Player) {
      if (!document.getElementById('youtube-player')) {
        container.innerHTML = '<div id="youtube-player"></div>';
      }
      try {
        playerRef.current = new window.YT.Player('youtube-player', {
          videoId: videoId,
          playerVars: {
            autoplay: 0,
            modestbranding: 1,
            rel: 0,
            controls: 1,
            fs: 1,
          },
          events: {
            onReady: () => {
              console.log('YouTube Player Ready');
            },
            onStateChange: (event: any) => {
              // YT.PlayerState.PLAYING = 1
              if (event.data === 1) {
                startTracking();
              } else {
                stopTracking();
                // Update currentTime on pause/stop to sync cursor
                if (playerRef.current && playerRef.current.getCurrentTime) {
                  setCurrentTime(playerRef.current.getCurrentTime());
                }
              }
            },
          },
        });
      } catch (err) {
        console.error('Error instantiating YouTube Player:', err);
        // Fallback retry in case of transient iframe injection issues
        setTimeout(() => initPlayer(videoId, forceRecreate), 300);
      }
    } else {
      // Try again in 200ms if global window.YT is not ready yet
      setTimeout(() => initPlayer(videoId, forceRecreate), 200);
    }
  };

  const startTracking = () => {
    stopTracking();
    trackingInterval.current = window.setInterval(() => {
      if (twitchPlayerRef.current && typeof twitchPlayerRef.current.getCurrentTime === 'function') {
        setCurrentTime(twitchPlayerRef.current.getCurrentTime());
      } else if (playerRef.current && typeof playerRef.current.getCurrentTime === 'function') {
        setCurrentTime(playerRef.current.getCurrentTime());
      }
    }, 200);
  };

  const stopTracking = () => {
    if (trackingInterval.current !== null) {
      clearInterval(trackingInterval.current);
      trackingInterval.current = null;
    }
  };

  const handleSeek = (seconds: number) => {
    if (directVideoPlayerRef.current) {
      const vid = directVideoPlayerRef.current;
      setCurrentTime(seconds);
      if (vid.readyState >= 1) {
        vid.currentTime = seconds;
        vid.play().catch(() => { });
      } else {
        const onLoaded = () => {
          vid.currentTime = seconds;
          vid.play().catch(() => { });
          vid.removeEventListener('loadedmetadata', onLoaded);
        };
        vid.addEventListener('loadedmetadata', onLoaded);
        vid.load();
      }
      return;
    }
    if (twitchPlayerRef.current && typeof twitchPlayerRef.current.seek === 'function') {
      twitchPlayerRef.current.seek(seconds);
      setCurrentTime(seconds);
      try {
        twitchPlayerRef.current.play();
      } catch (_) {}
      return;
    }
    if (playerRef.current && typeof playerRef.current.seekTo === 'function') {
      playerRef.current.seekTo(seconds, true);
      setCurrentTime(seconds);
      // If paused, play it
      if (playerRef.current.getPlayerState() !== 1) {
        playerRef.current.playVideo();
      }
    }
  };

  const batchReconnectAttemptedRef = useRef(false);
  const restoredBatchPendingRef = useRef<string>(initialSession.activeBatchId);

  // Restore player embed, thumbnail prewarm, and any in-flight server batch render after reload
  useEffect(() => {
    const restoredResult = initialSession.result;
    let playerTimer: number | null = null;
    let prewarmTimer: number | null = null;

    if (restoredResult?.video_id) {
      playerTimer = window.setTimeout(() => {
        initPlayer(restoredResult.video_id, true);
      }, 150);

      const restoredSourceUrl =
        initialSession.sourceMode === 'gdrive'
          ? initialSession.gdriveUrl
          : initialSession.sourceMode === 'twitch'
            ? initialSession.twitchUrl
            : initialSession.sourceMode === 'upload'
              ? initialSession.uploadedVideoInfo?.videoUrl || ''
              : initialSession.url;

      prewarmTimer = window.setTimeout(() => {
        triggerFramePrewarmForResult(restoredResult, restoredSourceUrl);
      }, 350);
    }

    if (
      !batchReconnectAttemptedRef.current &&
      initialSession.activeBatchId &&
      !initialSession.activeBatchId.startsWith('client_')
    ) {
      batchReconnectAttemptedRef.current = true;
      try {
        listenToBatchProgress(initialSession.activeBatchId);
      } catch {
        // Ignore stale batch reconnect failure (e.g., backend restarted)
      }
    }

    const pendingBatchClearTimer = window.setTimeout(() => {
      restoredBatchPendingRef.current = '';
    }, 5000);

    return () => {
      if (playerTimer !== null) clearTimeout(playerTimer);
      if (prewarmTimer !== null) clearTimeout(prewarmTimer);
      clearTimeout(pendingBatchClearTimer);
    };
  }, [initialSession, listenToBatchProgress, triggerFramePrewarmForResult]);

  // Persist active workspace session state across browser reloads / restarts
  useEffect(() => {
    try {
      if (activeCacheKeyRef.current && !localStorage.getItem(activeCacheKeyRef.current)) {
        activeCacheKeyRef.current = '';
      }
      if (batchProgress?.batch_id) {
        restoredBatchPendingRef.current = '';
      }
      const cacheKey = result && activeCacheKeyRef.current ? activeCacheKeyRef.current : '';
      const activeClipKey = activeClip ? getClipKey(activeClip) : '';
      const activeBatchId = batchProgress
        ? batchProgress.batch_id &&
          batchProgress.overall_status === 'running' &&
          !batchProgress.batch_id.startsWith('client_')
          ? batchProgress.batch_id
          : ''
        : restoredBatchPendingRef.current;

      const payload: PersistedWorkspaceSession = {
        workflowTab,
        sourceMode,
        url,
        gdriveUrl,
        twitchUrl,
        uploadedVideoInfo,
        cacheKey,
        activeClipKey,
        activeBatchId,
        updatedAt: Date.now(),
      };
      localStorage.setItem(OCYPUS_ACTIVE_SESSION_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage access / quota errors
    }
  }, [
    workflowTab,
    sourceMode,
    url,
    gdriveUrl,
    twitchUrl,
    uploadedVideoInfo,
    result,
    activeClip,
    batchProgress,
    history,
  ]);

  const playClip = (clip: ViralClip) => {
    setActiveClip(clip);
    handleSeek(clip.start_time);

    if (clipEndIntervalRef.current !== null) {
      clearInterval(clipEndIntervalRef.current);
    }

    // Automatically stop video at end time (optional user experience feature)
    // We can monitor playback and pause if it goes past end_time
    const intervalId = window.setInterval(() => {
      let curr = 0;
      if (directVideoPlayerRef.current) {
        curr = directVideoPlayerRef.current.currentTime;
        if (curr >= clip.end_time) {
          directVideoPlayerRef.current.pause();
          clearInterval(intervalId);
          if (clipEndIntervalRef.current === intervalId) {
            clipEndIntervalRef.current = null;
          }
        }
      } else if (twitchPlayerRef.current && typeof twitchPlayerRef.current.getCurrentTime === 'function') {
        curr = twitchPlayerRef.current.getCurrentTime();
        if (curr >= clip.end_time) {
          twitchPlayerRef.current.pause();
          clearInterval(intervalId);
          if (clipEndIntervalRef.current === intervalId) {
            clipEndIntervalRef.current = null;
          }
        }
      } else if (playerRef.current && typeof playerRef.current.getCurrentTime === 'function') {
        curr = playerRef.current.getCurrentTime();
        if (curr >= clip.end_time) {
          playerRef.current.pauseVideo();
          clearInterval(intervalId);
          if (clipEndIntervalRef.current === intervalId) {
            clipEndIntervalRef.current = null;
          }
        }
      } else {
        clearInterval(intervalId);
        if (clipEndIntervalRef.current === intervalId) {
          clipEndIntervalRef.current = null;
        }
      }
    }, 300);

    clipEndIntervalRef.current = intervalId;
  };

  const isGoogleDriveUrl = (urlStr: string): boolean => {
    if (!urlStr) return false;
    return /(?:drive\.google\.com|docs\.google\.com|drive\.usercontent\.google\.com)/i.test(urlStr.trim());
  };

  const extractGoogleDriveId = (urlStr: string): string | null => {
    if (!urlStr) return null;
    const trimmed = urlStr.trim();
    const patterns = [
      /\/file\/d\/([a-zA-Z0-9_-]{20,})/,
      /[?&]id=([a-zA-Z0-9_-]{20,})/,
      /drive\.google\.com\/uc\?.*id=([a-zA-Z0-9_-]{20,})/,
      /drive\.google\.com\/open\?id=([a-zA-Z0-9_-]{20,})/,
    ];
    for (const pattern of patterns) {
      const match = trimmed.match(pattern);
      if (match && match[1]) return match[1];
    }
    if (/^[a-zA-Z0-9_-]{25,45}$/.test(trimmed)) {
      return trimmed;
    }
    return null;
  };

  const isTwitchUrl = (urlStr: string): boolean => {
    if (!urlStr) return false;
    const trimmed = urlStr.trim();
    return (
      trimmed.includes('twitch.tv') ||
      trimmed.startsWith('twitch_') ||
      /(?:twitch\.tv\/videos\/|clips\.twitch\.tv\/|twitch\.tv\/[^/]+\/clip\/)/.test(trimmed)
    );
  };

  const extractTwitchId = (urlStr: string): { type: 'vod' | 'clip'; id: string } | null => {
    if (!urlStr) return null;
    const trimmed = urlStr.trim();
    const mVod = trimmed.match(/(?:twitch\.tv\/videos\/|twitch\.tv\/[a-zA-Z0-9_]+\/v\/|twitch_vod_|twitch_)(\d+)/);
    if (mVod && mVod[1]) {
      return { type: 'vod', id: mVod[1] };
    }
    const mClip = trimmed.match(/(?:clips\.twitch\.tv\/|twitch\.tv\/[^/]+\/clip\/|twitch_clip_)([a-zA-Z0-9_-]+)/);
    if (mClip && mClip[1]) {
      return { type: 'clip', id: mClip[1] };
    }
    return null;
  };

  const extractVideoId = (urlStr: string): string | null => {
    if (!urlStr) return null;
    const trimmed = urlStr.trim();
    if (isGoogleDriveUrl(trimmed)) {
      const gId = extractGoogleDriveId(trimmed);
      return gId ? `gdrive_${gId}` : null;
    }
    if (isTwitchUrl(trimmed)) {
      const tw = extractTwitchId(trimmed);
      if (tw) {
        return tw.type === 'vod' ? `twitch_${tw.id}` : `twitch_clip_${tw.id}`;
      }
    }
    if (/^[a-zA-Z0-9_-]{11}$/.test(trimmed)) {
      return trimmed;
    }
    const patterns = [
      /[?&]v=([a-zA-Z0-9_-]{11})/,
      /(?:youtu\.be\/|(?:www\.|m\.)?youtube(?:-nocookie)?\.com\/(?:embed|v|shorts|live)\/)([a-zA-Z0-9_-]{11})/,
      /(?:v=|\/v\/|embed\/|shorts\/|live\/|youtu\.be\/|\/embed\/|\/watch\?v=|\/watch\?.+&v=)([a-zA-Z0-9_-]{11})/
    ];
    for (const pattern of patterns) {
      const match = trimmed.match(pattern);
      if (match && match[1]) {
        return match[1];
      }
    }
    return null;
  };

  const handleFormSubmit = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if (apiProvider !== 'manual' && sourceMode === 'youtube' && subtitlesSource === 'youtube' && !skipLanguageConfirm) {
      setShowLanguageConfirmModal(true);
      return;
    }
    handleAnalyze(e);
  };

  const handleAnalyze = async (
    e?: React.FormEvent,
    providerOverride?: 'gemini' | 'openrouter' | 'manual'
  ) => {
    if (e) e.preventDefault();
    const effectiveProvider = providerOverride || apiProvider;
    if (providerOverride && providerOverride !== apiProvider) {
      setApiProvider(providerOverride);
      localStorage.setItem('cheat_clip_api_provider', providerOverride);
    }

    if (sourceMode === 'upload') {
      if (!uploadedVideoFile && !uploadedVideoInfo) {
        setError(t.errors.chooseVideoFilePrompt);
        return;
      }
    } else if (sourceMode === 'gdrive') {
      if (!gdriveUrl.trim()) return;
      if (!isGoogleDriveUrl(gdriveUrl)) {
        setError('Please enter a valid Google Drive video sharing link (e.g. https://drive.google.com/file/d/...)');
        return;
      }
    } else {
      if (!url.trim()) return;
    }

    // Require an API key unless running in Manual (No API Key) mode
    if (effectiveProvider === 'gemini') {
      if (validGeminiKeys.length === 0) {
        setError(t.errors.apiKeyRequired);
        return;
      }
    } else if (effectiveProvider === 'openrouter') {
      if (!openRouterKey.trim()) {
        setError('OpenRouter API Key is required. Please paste your key in AI Engine Settings.');
        return;
      }
    }

    let rangeStartSecs: number | undefined = undefined;
    let rangeEndSecs: number | undefined = undefined;

    if (rangeType === 'custom') {
      const parsedStart = parseTimeToSeconds(customRangeStart);
      const parsedEnd = parseTimeToSeconds(customRangeEnd);

      if (customRangeStart.trim() && parsedStart === null) {
        setError(t.errors.invalidStart);
        return;
      }
      if (customRangeEnd.trim() && parsedEnd === null) {
        setError(t.errors.invalidEnd);
        return;
      }

      if (parsedStart !== null) rangeStartSecs = parsedStart;
      if (parsedEnd !== null) rangeEndSecs = parsedEnd;

      if (rangeStartSecs !== undefined && rangeEndSecs !== undefined && rangeStartSecs >= rangeEndSecs) {
        setError(t.errors.startLessThanEnd);
        return;
      }
    }

    if (subtitlesSource === 'manual' && !manualSubtitlesContent.trim()) {
      setError(t.errors.chooseSubtitleFile);
      return;
    }

    const rangeSuffix = (rangeStartSecs !== undefined || rangeEndSecs !== undefined)
      ? `_range_${rangeStartSecs ?? 0}_${rangeEndSecs ?? 'end'}`
      : '';
    const manualSuffix = subtitlesSource === 'manual' ? '_manual' : '';

    // Determine target video identifier
    let targetAnalyzeUrl = sourceMode === 'gdrive' ? gdriveUrl.trim() : (sourceMode === 'twitch' ? (twitchUrl.trim() || url.trim()) : url.trim());
    let videoId = extractVideoId(targetAnalyzeUrl);
    let currentVideoInfo = uploadedVideoInfo;

    if (sourceMode === 'upload') {
      setLoading(true);
      setWorkflowTab('clips');
      setError(null);
      setResult(null);
      setActiveClip(null);
      setCurrentStep(1);
      setStepProgress({ 1: 20, 2: 0, 3: 0, 4: 0 });
      setOverallProgress(5);
      setManualPreviewRange(null);
      setActiveProcessingModel(effectiveProvider === 'manual' ? 'Manual Mode (No AI)' : selectedModel);

      if (!currentVideoInfo && uploadedVideoFile) {
        setIsUploadingVideo(true);
        setLoadingDetails(t.form.uploadingVideo);
        setAiStage('Extracting Audio for AI');
        setAiDetail(`Extracting lightweight audio track in browser from ${uploadedVideoFile.name}...`);

        try {
          const { audioFile, metadata } = await extractAudioFromVideoClient(uploadedVideoFile, (stage) => {
            setAiDetail(stage);
          });

          setAiStage('Uploading AI Audio');
          setAiDetail(`Uploading compressed audio track (${(audioFile.size / (1024 * 1024)).toFixed(1)} MB)...`);

          // Upload lightweight audio file (.wav) to /api/upload-video
          const upData = await new Promise<any>((resolve, reject) => {
            const xhr = new XMLHttpRequest();
            xhr.open('POST', '/api/upload-video');
            xhr.upload.onprogress = (event) => {
              if (event.lengthComputable && event.total > 0) {
                const pct = Math.round((event.loaded / event.total) * 100);
                const loadedMb = (event.loaded / (1024 * 1024)).toFixed(1);
                const totalMb = (event.total / (1024 * 1024)).toFixed(1);
                setAiDetail(`Uploading audio track (${pct}% - ${loadedMb}/${totalMb} MB)...`);
                setStepProgress(prev => ({ ...prev, 1: Math.min(95, pct) }));
              }
            };
            xhr.onload = () => {
              if (xhr.status >= 200 && xhr.status < 300) {
                try {
                  resolve(JSON.parse(xhr.responseText));
                } catch {
                  reject(new Error('Invalid JSON response from upload server'));
                }
              } else {
                try {
                  const errJson = JSON.parse(xhr.responseText);
                  reject(new Error(errJson.detail || 'Failed to upload audio file'));
                } catch {
                  reject(new Error(`Upload failed with status code ${xhr.status}`));
                }
              }
            };
            xhr.onerror = () => reject(new Error('Network error during audio upload'));
            xhr.onabort = () => reject(new Error('Audio upload cancelled'));

            const formData = new FormData();
            formData.append('file', audioFile);
            formData.append('client_duration', String(metadata.duration || 0));
            formData.append('client_width', String(metadata.width || 1920));
            formData.append('client_height', String(metadata.height || 1080));
            formData.append('original_filename', uploadedVideoFile.name);
            xhr.send(formData);
          });

          currentVideoInfo = {
            videoId: upData.video_id,
            filename: uploadedVideoFile.name,
            savedName: upData.saved_name,
            duration: upData.duration || metadata.duration,
            videoUrl: metadata.objectUrl, // Direct local Blob URL for in-browser video playback!
            filePath: upData.file_path,
            width: metadata.width || upData.width || 1920,
            height: metadata.height || upData.height || 1080,
          };
          setUploadedVideoInfo(currentVideoInfo);
          setIsUploadingVideo(false);
        } catch (uploadErr: any) {
          setIsUploadingVideo(false);
          setLoading(false);
          setError(uploadErr.message || 'Failed to extract or upload audio');
          return;
        }
      }

      if (currentVideoInfo) {
        targetAnalyzeUrl = currentVideoInfo.savedName || currentVideoInfo.videoId;
        videoId = currentVideoInfo.videoId;
      }
    }

    // Check localStorage cache first to avoid redundant API/Gemini processing (for YouTube URLs)
    const cacheDurationPart = effectiveProvider === 'manual' ? 'manual' : durationPref;
    const activeCacheModelSuffix = effectiveProvider === 'manual'
      ? '_model_manual'
      : effectiveProvider === 'openrouter'
        ? `_model_openrouter_${openRouterModel.replace(/[^a-zA-Z0-9_-]/g, '_')}`
        : `_model_${selectedModel}`;

    if (sourceMode === 'youtube' && videoId) {
      const promptSuffix = effectiveProvider !== 'manual' && customPrompt.trim() ? `_prompt_${customPrompt.trim().replace(/[^a-zA-Z0-9]/g, '_')}` : '';
      const modelSuffix = activeCacheModelSuffix;
      const clipsSuffix = effectiveProvider === 'manual' ? '' : (clipCountMode === 'auto' ? '_clips_auto' : `_clips_${targetClipCount}`);
      const langSuffix = subtitlesSource === 'youtube' ? `_lang_${transcriptLanguage}` : '';
      const cacheKey = `cheat_clip_cache_${videoId}_${cacheDurationPart}${modelSuffix}${clipsSuffix}${promptSuffix}${rangeSuffix}${manualSuffix}${langSuffix}`;

      const cachedData = localStorage.getItem(cacheKey);
      if (cachedData) {
        try {
          const parsedData: AnalyzeResponse = JSON.parse(cachedData);
          activeCacheKeyRef.current = cacheKey;
          setManualPreviewRange(null);

          setLoading(true);
          setError(null);
          setResult(null);
          setActiveClip(null);
          setCurrentStep(1);
          setStepProgress({ 1: 100, 2: 0, 3: 0, 4: 0 });
          setOverallProgress(25);
          setLoadingDetails('Checking cache... Found matching clip analysis in memory!');

          await new Promise(r => setTimeout(r, 300));
          setCurrentStep(2);
          setStepProgress({ 1: 100, 2: 100, 3: 0, 4: 0 });
          setOverallProgress(50);
          setLoadingDetails('Loading cached audience interest heatmap points...');
          await new Promise(r => setTimeout(r, 300));
          setCurrentStep(3);
          setStepProgress({ 1: 100, 2: 100, 3: 100, 4: 0 });
          setOverallProgress(75);
          setLoadingDetails(subtitlesSource === 'manual' ? 'Loading manual subtitles and transcript...' : 'Loading native subtitles and transcript...');
          await new Promise(r => setTimeout(r, 300));
          setCurrentStep(4);
          setStepProgress({ 1: 100, 2: 100, 3: 100, 4: 100 });
          setOverallProgress(100);
          setAiStage('Restoring Cached Highlights');
          setAiDetail('Reconstructing engagement timestamps, viral hooks, and social metadata from memory...');
          setLoadingDetails('Reconstructing viral hotspots...');
          await new Promise(r => setTimeout(r, 250));

          finalizeLoadedAnalysisResult(parsedData, targetAnalyzeUrl, {
            isManual: effectiveProvider === 'manual',
            isCachedOrHistory: true,
          });

          setTimeout(() => {
            initPlayer(parsedData.video_id);
          }, 100);

          return;
        } catch (e) {
          console.warn('Failed to parse cached clip data, requesting fresh analysis:', e);
        }
      }
    }

    setManualPreviewRange(null);
    setLoading(true);
    setError(null);
    setResult(null);
    setActiveClip(null);
    setCurrentStep(1);
    setStepProgress({ 1: 20, 2: 0, 3: 0, 4: 0 });
    setOverallProgress(5);
    setWorkflowTab('clips');
    const isGDrive = isGoogleDriveUrl(targetAnalyzeUrl);
    setAiStage(isGDrive ? 'Connecting to Google Drive' : effectiveProvider === 'manual' ? 'Loading Video & Retention' : 'Initializing Analysis Pipeline');
    setAiDetail(sourceMode === 'upload' ? 'Inspecting local video container & audio track...' : isGDrive ? 'Connecting to Google Drive and resolving video...' : 'Connecting to YouTube and resolving media stream metadata...');
    const effectiveModel =
      effectiveProvider === 'manual'
        ? 'Manual Mode (No AI)'
        : effectiveProvider === 'openrouter'
          ? openRouterModel
          : selectedModel;
    setActiveProcessingModel(effectiveModel);
    setActiveProcessingKeySlot(null);
    setLoadingDetails(sourceMode === 'upload' ? 'Inspecting local video file...' : isGDrive ? 'Connecting to Google Drive...' : 'Connecting to YouTube...');

    // Create AbortController for cancellation support
    const abortCtrl = new AbortController();
    analyzeAbortRef.current = abortCtrl;

    let resultData: AnalyzeResponse | null = null;
    const sentGeminiKeys = effectiveProvider === 'gemini' ? validGeminiKeys : [];
    const nowMs = Date.now();
    const cooldownIndices = sentGeminiKeys
      .map((k, idx) => ((geminiKeyCooldowns[k] || 0) > nowMs || geminiKeyStatuses[k] === 'invalid' ? idx : -1))
      .filter((idx) => idx >= 0);

    let preferredKeyIndex = 0;
    if (sentGeminiKeys.length > 0) {
      const lastOkIdx = lastWorkingGeminiKey ? sentGeminiKeys.indexOf(lastWorkingGeminiKey) : -1;
      if (lastOkIdx >= 0 && !cooldownIndices.includes(lastOkIdx)) {
        preferredKeyIndex = lastOkIdx;
      } else {
        const firstHealthyIdx = sentGeminiKeys.findIndex((_, idx) => !cooldownIndices.includes(idx));
        if (firstHealthyIdx >= 0) preferredKeyIndex = firstHealthyIdx;
      }
    }

    const markWinningKey = (slotNum?: number, winModel?: string) => {
      if (winModel && effectiveProvider === 'gemini') {
        promoteProvenModel(winModel);
      }
      if (!slotNum || slotNum < 1 || slotNum > sentGeminiKeys.length) return;
      const winKey = sentGeminiKeys[slotNum - 1];
      setLastWorkingGeminiKey(winKey);
      try {
        localStorage.setItem('cheat_clip_last_working_gemini_key', winKey);
      } catch {
        // Ignore storage error
      }
      setGeminiKeyStatuses((prev) => ({ ...prev, [winKey]: 'ok' }));
      setGeminiKeyCooldowns((prev) => {
        if (!prev[winKey]) return prev;
        const copy = { ...prev };
        delete copy[winKey];
        return copy;
      });
      setGeminiKeyLimitTypes((prev) => {
        if (!prev[winKey]) return prev;
        const copy = { ...prev };
        delete copy[winKey];
        return copy;
      });
    };

    const handleKeyProgressEvent = (event: {
      key_slot?: number;
      model?: string;
      key_status?: { slot: number; status: 'ok' | 'quota' | 'invalid' | 'error' };
      cooldown_meta?: {
        slot: number;
        limit_type?: 'rpm' | 'daily' | 'invalid';
        cooldown_until_ms?: number | null;
        model?: string;
      };
      health_meta?: {
        last_working_model?: string | null;
        proven_models?: string[];
      };
    }) => {
      if (event.key_slot !== undefined) {
        setActiveProcessingKeySlot(Number(event.key_slot));
      }
      if (event.health_meta && Array.isArray(event.health_meta.proven_models) && effectiveProvider === 'gemini') {
        const cleanProven = event.health_meta.proven_models.filter(
          (m) => typeof m === 'string' && !m.includes('1.5') && !m.includes('1.0')
        );
        if (cleanProven.length > 0) {
          setProvenGeminiModels(cleanProven);
          try {
            localStorage.setItem(GEMINI_PROVEN_MODELS_KEY, JSON.stringify(cleanProven));
          } catch {
            // Ignore storage errors
          }
        }
        if (event.health_meta.last_working_model) {
          promoteProvenModel(event.health_meta.last_working_model);
        }
      }
      if (event.key_status && typeof event.key_status.slot === 'number') {
        const slotIdx = event.key_status.slot - 1;
        const targetKey = sentGeminiKeys[slotIdx];
        if (!targetKey) return;
        const stat = event.key_status.status as 'ok' | 'quota' | 'invalid' | 'error';
        if (stat === 'ok') {
          markWinningKey(event.key_status.slot, event.model);
        } else {
          setGeminiKeyStatuses((prev) => ({ ...prev, [targetKey]: stat }));
          if (stat === 'quota') {
            const meta = event.cooldown_meta?.slot === event.key_status.slot ? event.cooldown_meta : undefined;
            const untilMs =
              meta?.cooldown_until_ms && meta.cooldown_until_ms > Date.now()
                ? meta.cooldown_until_ms
                : Date.now() + 90_000;
            const limitType: 'rpm' | 'daily' = meta?.limit_type === 'daily' ? 'daily' : 'rpm';
            setGeminiKeyCooldowns((prev) => ({ ...prev, [targetKey]: untilMs }));
            setGeminiKeyLimitTypes((prev) => ({ ...prev, [targetKey]: limitType }));
          } else if (stat === 'invalid') {
            setGeminiKeyLimitTypes((prev) => ({ ...prev, [targetKey]: 'invalid' }));
          }
        }
      }
    };

    try {
      const userCookies = getStoredCookies();
      const response = await fetch('/api/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: abortCtrl.signal,
        body: JSON.stringify({
          url: targetAnalyzeUrl,
          duration: durationPref,
          api_key: effectiveProvider === 'gemini' ? (sentGeminiKeys[preferredKeyIndex] || undefined) : undefined,
          api_keys: effectiveProvider === 'gemini' ? sentGeminiKeys : undefined,
          preferred_key_index: effectiveProvider === 'gemini' ? preferredKeyIndex : undefined,
          cooldown_key_indices: effectiveProvider === 'gemini' && cooldownIndices.length > 0 ? cooldownIndices : undefined,
          model: effectiveProvider === 'gemini' ? selectedModel : undefined,
          proven_models: effectiveProvider === 'gemini' && provenGeminiModels.length > 0 ? provenGeminiModels : undefined,
          proven_models_only: effectiveProvider === 'gemini' ? provenModelsOnly : undefined,
          daily_rest_mode: effectiveProvider === 'gemini' ? dailyRestMode : undefined,
          api_provider: effectiveProvider,
          openrouter_key: effectiveProvider === 'openrouter' ? (openRouterKey.trim() || undefined) : undefined,
          openrouter_model: effectiveProvider === 'openrouter' ? openRouterModel : undefined,
          custom_prompt: effectiveProvider !== 'manual' ? (customPrompt.trim() || undefined) : undefined,
          range_start: rangeStartSecs,
          range_end: rangeEndSecs,
          subtitles: subtitlesSource === 'manual' ? manualSubtitlesContent : undefined,
          subtitles_filename: subtitlesSource === 'manual' ? manualSubtitlesFileName : undefined,
          transcript_language: subtitlesSource === 'youtube' ? transcriptLanguage : undefined,
          target_clip_count: clipCountMode === 'auto' ? 'auto' : targetClipCount,
          cookies: userCookies || undefined,
        }),
      });

      if (!response.body) throw new Error('No response stream from server.');

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';
      let streamDone = false;

      while (!streamDone) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        // SSE events are separated by double newlines
        const parts = buffer.split('\n\n');
        buffer = parts.pop() ?? '';

        for (const part of parts) {
          for (const line of part.split('\n')) {
            if (!line.startsWith('data: ')) continue;
            let event: any;
            try { event = JSON.parse(line.slice(6)); } catch { continue; }

            handleKeyProgressEvent(event);

            if (event.error) {
              throw new Error(event.error);
            } else if (event.done) {
              resultData = event.result as AnalyzeResponse;
              markWinningKey(
                resultData?.used_key_index,
                effectiveProvider === 'gemini' ? resultData?.model : undefined
              );
              setStepProgress({ 1: 100, 2: 100, 3: 100, 4: 100 });
              setOverallProgress(100);
              streamDone = true;
              break;
            } else {
              if (event.step !== undefined) {
                const s = Number(event.step);
                setCurrentStep(s);
                setStepProgress(prev => {
                  const updated = { ...prev };
                  for (let prevStep = 1; prevStep < s; prevStep++) {
                    updated[prevStep] = 100;
                  }
                  if (event.step_progress !== undefined) {
                    updated[s] = Math.max(updated[s] || 0, Number(event.step_progress));
                  }
                  return updated;
                });
              }
              if (event.overall_progress !== undefined) {
                setOverallProgress(Number(event.overall_progress));
              }
              if (event.stage) {
                setAiStage(event.stage);
              }
              if (event.detail) {
                setAiDetail(event.detail);
              }
              if (event.model) {
                setActiveProcessingModel(event.model);
              }
              if (event.message) {
                setLoadingDetails(event.message);
              }
            }
          }
          if (streamDone) break;
        }
      }

      // Flush remaining data in decoder and parse trailing buffer
      buffer += decoder.decode();
      if (!resultData && buffer.trim()) {
        const parts = buffer.split('\n\n');
        for (const part of parts) {
          for (const line of part.split('\n')) {
            if (!line.startsWith('data: ')) continue;
            try {
              const event = JSON.parse(line.slice(6));
              handleKeyProgressEvent(event);
              if (event.error) throw new Error(event.error);
              if (event.done && event.result) {
                resultData = event.result as AnalyzeResponse;
                markWinningKey(
                  resultData?.used_key_index,
                  effectiveProvider === 'gemini' ? resultData?.model : undefined
                );
                setStepProgress({ 1: 100, 2: 100, 3: 100, 4: 100 });
                setOverallProgress(100);
                break;
              }
            } catch (err: any) {
              if (err.message && !err.message.includes('JSON')) throw err;
            }
          }
          if (resultData) break;
        }
      }

      if (!resultData) {
        throw new Error('Connection to the server was closed before analysis completed. On mobile devices, ensure your browser screen stays awake and network is stable, then try again.');
      }

      // Cache the successful response safely (handling mobile Safari quota limits)
      if (resultData.video_id) {
        try {
          const promptSuffix = effectiveProvider !== 'manual' && customPrompt.trim() ? `_prompt_${customPrompt.trim().replace(/[^a-zA-Z0-9]/g, '_')}` : '';
          const modelSuffix = activeCacheModelSuffix;
          const clipsSuffix = effectiveProvider === 'manual' ? '' : (clipCountMode === 'auto' ? '_clips_auto' : `_clips_${targetClipCount}`);
          const langSuffix = subtitlesSource === 'youtube' ? `_lang_${transcriptLanguage}` : '';
          const targetCacheKey = `cheat_clip_cache_${resultData.video_id}_${cacheDurationPart}${modelSuffix}${clipsSuffix}${promptSuffix}${rangeSuffix}${manualSuffix}${langSuffix}`;
          const tsKey = `cheat_clip_ts_${resultData.video_id}_${cacheDurationPart}${modelSuffix}${clipsSuffix}${promptSuffix}${rangeSuffix}${manualSuffix}${langSuffix}`;
          activeCacheKeyRef.current = targetCacheKey;

          // Ensure persisted cache stores durable server URL, not temporary blob URL
          const persistData = {
            ...resultData,
            video_url: resultData.video_url?.startsWith('blob:')
              ? (currentVideoInfo?.savedName ? `/api/video/${currentVideoInfo.savedName}` : `/api/video/${resultData.video_id}`)
              : resultData.video_url
          };
          localStorage.setItem(targetCacheKey, JSON.stringify(persistData));
          localStorage.setItem(tsKey, new Date().toISOString());
          refreshHistory();
        } catch (storageErr) {
          console.warn('Could not cache analysis to localStorage (likely quota limit on mobile device):', storageErr);
        }
      }

      // For direct video preview on local upload, preserve the fast in-memory objectUrl
      if (sourceMode === 'upload' && currentVideoInfo) {
        if (currentVideoInfo.videoUrl) {
          resultData.video_url = currentVideoInfo.videoUrl;
        } else if (!resultData.video_url || resultData.video_url.endsWith('.wav')) {
          resultData.video_url = currentVideoInfo.savedName ? `/api/video/${currentVideoInfo.savedName}` : `/api/video/${currentVideoInfo.videoId}`;
        }
      }

      finalizeLoadedAnalysisResult(resultData, targetAnalyzeUrl, {
        isManual: effectiveProvider === 'manual',
        isCachedOrHistory: false,
      });
      setTimeout(() => initPlayer(resultData!.video_id), 100);

    } catch (err: any) {
      // If user manually cancelled, reset silently
      if (err?.name === 'AbortError') {
        setLoading(false);
        setCurrentStep(1);
        setStepProgress({ 1: 0, 2: 0, 3: 0, 4: 0 });
        setOverallProgress(0);
        return;
      }
      const msg = String(err?.message || '');
      if (
        msg.includes('Failed to fetch') ||
        msg.includes('NetworkError') ||
        msg.includes('503') ||
        msg.includes('ECONNREFUSED') ||
        msg.includes('server on port 8000') ||
        msg.includes('not running')
      ) {
        setError(
          '[CONN] Backend API Server is unreachable (Port 8000).\n' +
          'Please ensure the full app is running in your terminal (`npm run dev`).\n' +
          'If Python dependencies were not installed yet, run: `pip install -r requirements.txt`'
        );
      } else {
        setError(msg || 'An unexpected error occurred during analysis.');
      }
      setLoading(false);
    }
  };

  const handleCancelAnalyze = () => {
    if (analyzeAbortRef.current) {
      analyzeAbortRef.current.abort();
      analyzeAbortRef.current = null;
    }
    setLoading(false);
    setCurrentStep(1);
    setStepProgress({ 1: 0, 2: 0, 3: 0, 4: 0 });
    setOverallProgress(0);
    setLoadingTooLong(false);
  };

  const formatSeconds = (secs: number) => {
    const h = Math.floor(secs / 3600);
    const m = Math.floor((secs % 3600) / 60);
    const s = Math.floor(secs % 60);
    if (h > 0) {
      return `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
    }
    return `${m}:${s.toString().padStart(2, '0')}`;
  };

  const extractHashtagsAndText = (summary: string) => {
    if (!summary) return { text: '', hashtags: [] as string[] };
    const hashtagRegex = /#\w+/g;
    const hashtags = (summary.match(hashtagRegex) || []).map(tag => tag.toLowerCase());
    const text = summary.replace(hashtagRegex, '').replace(/\s+/g, ' ').trim();
    return { text, hashtags };
  };

  const handleCopyText = (text: string, label: string) => {
    navigator.clipboard.writeText(text).then(() => {
      setToastMessage(t.results.copiedGeneralToast(label));
      setTimeout(() => {
        setToastMessage(null);
      }, 3000);
    });
  };

  const handleRefreshPlayer = () => {
    if (!result) return;
    const isDirect = Boolean(
      result.video_url ||
      result.source_type === 'upload' ||
      result.source_type === 'gdrive' ||
      result.video_id?.startsWith('upload_') ||
      result.video_id?.startsWith('gdrive_')
    );
    if (isDirect) {
      if (directVideoPlayerRef.current) {
        directVideoPlayerRef.current.load();
        directVideoPlayerRef.current.currentTime = currentTime;
        directVideoPlayerRef.current.play().catch(() => { });
      }
    } else {
      initPlayer(result.video_id, true);
    }
  };

  const handleDownloadRawVideo = async (forceProceed?: boolean | React.MouseEvent) => {
    if (!result || !result.video_id) return;

    const isForced = forceProceed === true;

    // Show confirmation modal before starting full-video download (prevents accidental clicks)
    if (!isForced) {
      setShowDownloadFullConfirmModal(true);
      return;
    }

    // For local upload with uploaded video file, trigger immediate direct browser download
    if (sourceMode === 'upload' && uploadedVideoFile) {
      triggerBrowserDownload(uploadedVideoFile, uploadedVideoFile.name);
      setToastMessage(`${t.rawDownload.completedToast} (${uploadedVideoFile.name})`);
      return;
    }

    if (isCurrentVideoYouTube() && !hasStoredCookies()) {
      const skipped = sessionStorage.getItem('cheatclip_skip_cookie_warning') === 'true';
      if (!skipped) {
        setCookieWarningState({
          isOpen: true,
          actionType: 'download',
          onProceed: () => {
            setCookieWarningState(prev => ({ ...prev, isOpen: false }));
            handleDownloadRawVideo(true);
          }
        });
        return;
      }
    }

    const targetUrl = (result.video_url && !result.video_url.startsWith('blob:'))
      ? result.video_url
      : (result.video_id?.startsWith('gdrive_') || result.video_id?.startsWith('upload_'))
        ? `/api/video/${result.video_id}`
        : (url.trim() ? url.trim() : `https://www.youtube.com/watch?v=${result.video_id}`);
    setIsDownloadingRaw(true);
    setRawDownloadProgress({
      jobId: '',
      status: 'starting',
      percent: 0,
      downloaded: '',
      total: '',
      speed: '',
      eta: ''
    });
    setToastMessage(t.rawDownload.initiatingToast);

    try {
      const userCookies = getStoredCookies();
      const res = await fetch("/api/download-raw-video", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_url: targetUrl,
          video_id: result.video_id,
          title: result.title,
          cookies: userCookies || undefined,
        })
      });
      const startData = await res.json();
      if (!res.ok || !startData.job_id) {
        throw new Error(startData.detail || t.rawDownload.failedToast);
      }

      const jobId = startData.job_id;
      setRawDownloadProgress({
        jobId,
        status: 'downloading',
        percent: 0,
        downloaded: '',
        total: '',
        speed: '',
        eta: ''
      });

      // Poll download progress every 750ms
      await new Promise<void>((resolve, reject) => {
        const intervalId = setInterval(async () => {
          try {
            const statusRes = await fetch(`/api/download-raw-status/${jobId}`);
            if (!statusRes.ok) {
              clearInterval(intervalId);
              reject(new Error(t.rawDownload.failedToast));
              return;
            }
            const statusData = await statusRes.json();
            setRawDownloadProgress({
              jobId,
              status: statusData.status,
              percent: statusData.progress_percent || 0,
              downloaded: statusData.downloaded || '',
              total: statusData.total || '',
              speed: statusData.speed || '',
              eta: statusData.eta || '',
              downloadUrl: statusData.download_url,
              filename: statusData.filename,
              error: statusData.error
            });

            if (statusData.status === 'ready') {
              clearInterval(intervalId);
              setToastMessage(t.rawDownload.completedToast);
              const a = document.createElement("a");
              a.href = statusData.download_url || `/api/download-rendered/${statusData.filename}`;
              a.download = statusData.filename || `${result.title || result.video_id} (Full Video).mp4`;
              document.body.appendChild(a);
              a.click();
              a.remove();
              setTimeout(() => {
                setIsDownloadingRaw(false);
                setRawDownloadProgress(null);
              }, 4000);
              resolve();
            } else if (statusData.status === 'failed') {
              clearInterval(intervalId);
              setIsDownloadingRaw(false);
              reject(new Error(statusData.error || t.rawDownload.failedToast));
            }
          } catch (pollErr) {
            clearInterval(intervalId);
            setIsDownloadingRaw(false);
            reject(pollErr);
          }
        }, 750);
      });
    } catch (err: any) {
      setError(err.message || t.rawDownload.failedToast);
      setIsDownloadingRaw(false);
      setRawDownloadProgress(null);
    }
  };

  const persistResultToCache = useCallback((updatedResult: AnalyzeResponse) => {
    const cacheKey = activeCacheKeyRef.current;
    if (!cacheKey || !updatedResult?.video_id) return;
    try {
      const persistData = {
        ...updatedResult,
        video_url: updatedResult.video_url?.startsWith('blob:')
          ? (uploadedVideoInfo?.savedName ? `/api/video/${uploadedVideoInfo.savedName}` : `/api/video/${updatedResult.video_id}`)
          : updatedResult.video_url,
      };
      localStorage.setItem(cacheKey, JSON.stringify(persistData));
      refreshHistory();
    } catch {
      // Ignore storage quota errors
    }
  }, [uploadedVideoInfo]);

  const handleApplyAdjustedClipToResults = (adjustedClip: ViralClip) => {
    if (result && result.clips && trimmerClip) {
      const oldKey = `${trimmerClip.start_time}_${trimmerClip.end_time}`;
      const newKey = `${adjustedClip.start_time}_${adjustedClip.end_time}`;

      // Clip selection is keyed by its timestamps. Preserve the selected state
      // when changing either boundary so the adjusted clip is still rendered.
      setMarkedClips(prev => {
        if (!prev[oldKey] || oldKey === newKey) return prev;
        const next = { ...prev };
        delete next[oldKey];
        next[newKey] = true;
        if (result.video_id) {
          localStorage.setItem(`marked_clips_${result.video_id}`, JSON.stringify(next));
        }
        return next;
      });

      const updatedResult: AnalyzeResponse = {
        ...result,
        clips: result.clips.map(c =>
          (c.start_time === trimmerClip.start_time && c.end_time === trimmerClip.end_time)
            ? adjustedClip
            : c
        ),
      };
      setResult(updatedResult);
      setActiveClip(adjustedClip);
      persistResultToCache(updatedResult);
    }
  };

  const handleAddManualClips = (newClips: ViralClip[]) => {
    if (!result || !newClips || newClips.length === 0) return;

    const existingKeys = new Set(result.clips.map((c) => `${c.start_time}_${c.end_time}`));
    const uniqueNew = newClips.filter((c) => !existingKeys.has(`${c.start_time}_${c.end_time}`));
    const toAppend = uniqueNew.length > 0 ? uniqueNew : newClips;
    const nextClips = [...result.clips, ...toAppend];

    setMarkedClips((prev) => {
      const next = { ...prev };
      toAppend.forEach((c) => {
        next[`${c.start_time}_${c.end_time}`] = true;
      });
      localStorage.setItem(`marked_clips_${result.video_id}`, JSON.stringify(next));
      return next;
    });

    const updatedResult: AnalyzeResponse = { ...result, clips: nextClips };
    setResult(updatedResult);
    setActiveClip(toAppend[0]);
    setManualPreviewRange(null);
    persistResultToCache(updatedResult);
    triggerFramePrewarmForResult(
      { ...updatedResult, clips: toAppend },
      result.video_url || url
    );
  };

  const handleDeleteClip = (clipToRemove: ViralClip, e?: React.MouseEvent) => {
    if (e) e.stopPropagation();
    if (!result) return;
    const removeKey = `${clipToRemove.start_time}_${clipToRemove.end_time}`;
    const remaining = result.clips.filter(
      (c) => !(c.start_time === clipToRemove.start_time && c.end_time === clipToRemove.end_time)
    );

    setMarkedClips((prev) => {
      if (!prev[removeKey]) return prev;
      const next = { ...prev };
      delete next[removeKey];
      localStorage.setItem(`marked_clips_${result.video_id}`, JSON.stringify(next));
      return next;
    });

    if (activeClip?.start_time === clipToRemove.start_time && activeClip?.end_time === clipToRemove.end_time) {
      setActiveClip(remaining[0] || null);
    }

    const updatedResult: AnalyzeResponse = { ...result, clips: remaining };
    setResult(updatedResult);
    persistResultToCache(updatedResult);
    setToastMessage(t.results.deletedClipToast(clipToRemove.title));
  };

  const handleClearAllManualClips = () => {
    if (!result) return;
    setMarkedClips({});
    localStorage.setItem(`marked_clips_${result.video_id}`, JSON.stringify({}));
    setActiveClip(null);
    const updatedResult: AnalyzeResponse = { ...result, clips: [] };
    setResult(updatedResult);
    persistResultToCache(updatedResult);
  };

  const handleDownloadRawClip = async (clip: ViralClip, e?: React.MouseEvent, forceProceed = false) => {
    if (e) e.stopPropagation();
    if (!result || !result.video_id) return;

    // For local upload with uploaded video file, slice and download directly in browser via WASM
    if (sourceMode === 'upload' && uploadedVideoFile) {
      const clipKey = `${clip.start_time}_${clip.end_time}`;
      if (clipDownloadStates[clipKey]?.status === 'downloading') return;

      setClipDownloadStates(prev => ({
        ...prev,
        [clipKey]: { status: 'downloading' }
      }));
      setToastMessage(`${t.results.downloadingRawClip} "${clip.title}"`);

      try {
        const rawSourceUrl = URL.createObjectURL(uploadedVideoFile);
        const blob = await renderClipClientSide({
          videoSourceUrl: rawSourceUrl,
          startTime: clip.start_time,
          endTime: clip.end_time,
          aspectRatio: '16:9',
          backgroundStyle: 'crop',
          titleText: undefined,
          fileName: `${clip.title}.mp4`,
        });
        triggerBrowserDownload(blob, `${clip.title} (raw).mp4`);
        URL.revokeObjectURL(rawSourceUrl);
        setClipDownloadStates(prev => ({
          ...prev,
          [clipKey]: { status: 'ready' }
        }));
        setToastMessage(`[OK] ${clip.title} (raw)`);
        setTimeout(() => {
          setClipDownloadStates(prev => ({
            ...prev,
            [clipKey]: { status: 'idle' }
          }));
        }, 4000);
      } catch (err: any) {
        setClipDownloadStates(prev => ({
          ...prev,
          [clipKey]: { status: 'idle' }
        }));
        setToastMessage(`Failed to export raw clip: ${err?.message || err}`);
      }
      return;
    }

    if (!forceProceed && isCurrentVideoYouTube() && !hasStoredCookies()) {
      const skipped = sessionStorage.getItem('cheatclip_skip_cookie_warning') === 'true';
      if (!skipped) {
        setCookieWarningState({
          isOpen: true,
          actionType: 'download',
          onProceed: () => {
            setCookieWarningState(prev => ({ ...prev, isOpen: false }));
            handleDownloadRawClip(clip, undefined, true);
          }
        });
        return;
      }
    }

    const clipKey = `${clip.start_time}_${clip.end_time}`;
    if (clipDownloadStates[clipKey]?.status === 'downloading') return;

    setClipDownloadStates(prev => ({
      ...prev,
      [clipKey]: { status: 'downloading' }
    }));
    setToastMessage(`${t.results.downloadingRawClip} "${clip.title}"`);

    const targetUrl = (result.video_url && !result.video_url.startsWith('blob:'))
      ? result.video_url
      : (result.video_id?.startsWith('gdrive_') || result.video_id?.startsWith('upload_'))
        ? `/api/video/${result.video_id}`
        : (url.trim() ? url.trim() : `https://www.youtube.com/watch?v=${result.video_id}`);

    try {
      const userCookies = getStoredCookies();
      const res = await fetch("/api/download-raw-clip", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          video_url: targetUrl,
          video_id: result.video_id,
          start_time: clip.start_time,
          end_time: clip.end_time,
          title: clip.title,
          cookies: userCookies || undefined,
        })
      });

      const startData = await res.json();
      if (!res.ok || !startData.job_id) {
        throw new Error(startData.detail || "Failed to start clip download");
      }

      const jobId = startData.job_id;

      await new Promise<void>((resolve, reject) => {
        const intervalId = setInterval(async () => {
          try {
            const statusRes = await fetch(`/api/download-raw-clip-status/${jobId}`);
            if (!statusRes.ok) {
              clearInterval(intervalId);
              reject(new Error("Failed to get clip download status"));
              return;
            }
            const statusData = await statusRes.json();
            if (statusData.status === 'ready') {
              clearInterval(intervalId);
              setClipDownloadStates(prev => ({
                ...prev,
                [clipKey]: { status: 'ready' }
              }));
              setToastMessage(`[OK] ${clip.title} (raw)`);
              const a = document.createElement("a");
              a.href = statusData.download_url;
              a.download = statusData.filename || `${clip.title} (raw).mp4`;
              document.body.appendChild(a);
              a.click();
              a.remove();
              setTimeout(() => {
                setClipDownloadStates(prev => ({
                  ...prev,
                  [clipKey]: { status: 'idle' }
                }));
              }, 4000);
              resolve();
            } else if (statusData.status === 'failed') {
              clearInterval(intervalId);
              setClipDownloadStates(prev => ({
                ...prev,
                [clipKey]: { status: 'error', error: statusData.error }
              }));
              reject(new Error(statusData.error || "Clip download failed"));
            }
          } catch (pollErr) {
            clearInterval(intervalId);
            reject(pollErr);
          }
        }, 750);
      });
    } catch (err: any) {
      setClipDownloadStates(prev => ({
        ...prev,
        [clipKey]: { status: 'error', error: err.message }
      }));
      setError(err.message || "Failed to download clip");
    }
  };

  const handleCopyClip = (clip: ViralClip, e: React.MouseEvent) => {
    e.stopPropagation(); // Prevent card trigger
    let copyText = `CLIP: ${clip.title}
Timestamp: ${formatSeconds(clip.start_time)} - ${formatSeconds(clip.end_time)}
Virality Score: ${clip.virality_score}%

Transcript:
"${clip.transcript}"`;

    if (clip.key_quotes && clip.key_quotes.length > 0) {
      copyText += `\n\nKey Quotes:\n` + clip.key_quotes.map(q => `"${q}"`).join('\n');
    }
    if (clip.title_suggestion) {
      copyText += `\n\nTitle Suggestion: ${clip.title_suggestion}`;
    }
    if (clip.caption_suggestion) {
      const captionText = (() => {
        const lowercaseHashtags = (clip.hashtag_suggestion || '').toLowerCase();
        if (!lowercaseHashtags) return clip.caption_suggestion;
        if (clip.caption_suggestion.toLowerCase().includes(lowercaseHashtags)) return clip.caption_suggestion;
        return `${clip.caption_suggestion} ${lowercaseHashtags}`;
      })();
      copyText += `\n\nCaption Suggestion: ${captionText}`;
    }

    navigator.clipboard.writeText(copyText).then(() => {
      setToastMessage(t.results.copiedDetailsToast(clip.title));
      setTimeout(() => {
        setToastMessage(null);
      }, 3000);
    });
  };

  const handleCopyTimestamp = (clip: ViralClip, e?: React.MouseEvent) => {
    if (e) e.stopPropagation();
    const ts = `${formatSeconds(clip.start_time)} - ${formatSeconds(clip.end_time)}`;
    navigator.clipboard.writeText(ts).then(() => {
      setToastMessage(t.results.copiedTimestampToast(ts));
      setTimeout(() => setToastMessage(null), 3000);
    });
  };

  const handleCopyTimestampsFormat = (format: 'only' | 'with_title' | 'youtube', scope: 'all' | 'marked' = copyTimestampScope, e?: React.MouseEvent) => {
    if (e) e.stopPropagation();
    setCopyTimestampMenuTarget(null);
    if (!result || !result.clips || result.clips.length === 0) return;

    const targetClips = scope === 'marked'
      ? result.clips.filter(clip => !!markedClips[`${clip.start_time}_${clip.end_time}`])
      : result.clips;

    if (targetClips.length === 0) {
      if (scope === 'marked') {
        setToastMessage(t.results.noMarkedClipsToCopyToast);
      }
      return;
    }

    let text = '';
    if (format === 'only') {
      text = targetClips
        .map(clip => `${formatSeconds(clip.start_time)} - ${formatSeconds(clip.end_time)}`)
        .join('\n');
      if (scope === 'marked') {
        setToastMessage(t.results.copiedMarkedTimestampsOnlyToast(targetClips.length));
      } else {
        setToastMessage(t.results.copiedTimestampsOnlyToast(targetClips.length));
      }
    } else if (format === 'with_title') {
      text = targetClips
        .map(clip => `${formatSeconds(clip.start_time)} - ${formatSeconds(clip.end_time)} | ${clip.title}`)
        .join('\n');
      if (scope === 'marked') {
        setToastMessage(t.results.copiedMarkedTimestampsWithTitlesToast(targetClips.length));
      } else {
        setToastMessage(t.results.copiedTimestampsWithTitlesToast(targetClips.length));
      }
    } else if (format === 'youtube') {
      text = targetClips
        .map(clip => `${formatSeconds(clip.start_time)} ${clip.title}`)
        .join('\n');
      if (scope === 'marked') {
        setToastMessage(t.results.copiedMarkedTimestampsYoutubeToast(targetClips.length));
      } else {
        setToastMessage(t.results.copiedTimestampsYoutubeToast(targetClips.length));
      }
    }

    navigator.clipboard.writeText(text).then(() => {
      setTimeout(() => setToastMessage(null), 3000);
    });
  };

  const toggleTimestampMenu = (target: 'toolbar' | 'overview', e: React.MouseEvent) => {
    e.stopPropagation();
    setCopyTimestampMenuTarget(prev => prev === target ? null : target);
  };

  const renderTimestampFormatMenu = (align: 'left' | 'right' = 'right') => {
    const totalCount = result?.clips?.length || 0;
    const markedCount = (result?.clips || []).filter(
      clip => !!markedClips[`${clip.start_time}_${clip.end_time}`]
    ).length;
    const currentScopeCount = copyTimestampScope === 'marked' ? markedCount : totalCount;

    return (
      <div
        className="timestamp-dropdown-menu"
        onClick={(e) => e.stopPropagation()}
        style={{ [align]: 0 }}
      >
        {/* Scope Picker: All Clips vs Marked Only */}
        <div className="timestamp-scope-selector">
          <button
            type="button"
            className={`timestamp-scope-btn ${copyTimestampScope === 'all' ? 'active' : ''}`}
            onClick={(e) => {
              e.stopPropagation();
              setCopyTimestampScope('all');
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
              <Layers size={13} /> {t.results.copyScopeAll}
            </span>
            <span className="timestamp-scope-count">{totalCount}</span>
          </button>
          <button
            type="button"
            className={`timestamp-scope-btn scope-marked ${copyTimestampScope === 'marked' ? 'active' : ''}`}
            onClick={(e) => {
              e.stopPropagation();
              setCopyTimestampScope('marked');
            }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
              <Bookmark size={13} /> {t.results.copyScopeMarked}
            </span>
            <span className="timestamp-scope-count">{markedCount}</span>
          </button>
        </div>

        {/* Empty notice if marked is selected but no clips are marked */}
        {copyTimestampScope === 'marked' && markedCount === 0 && (
          <div className="timestamp-menu-empty-notice" style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', color: 'var(--badge-error-text, #ff1e27)' }}>
            <AlertTriangle size={14} color="var(--badge-error-text, #ff1e27)" /> {t.results.noMarkedClipsNotice}
          </div>
        )}

        <div style={{ padding: '0.2rem 0.6rem 0.15rem', fontSize: '0.68rem', fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
          {t.results.copyScopeHeader(copyTimestampScope, currentScopeCount)}
        </div>

        <button
          type="button"
          className="timestamp-menu-item"
          onClick={(e) => handleCopyTimestampsFormat('only', copyTimestampScope, e)}
          disabled={copyTimestampScope === 'marked' && markedCount === 0}
          style={copyTimestampScope === 'marked' && markedCount === 0 ? { opacity: 0.45, cursor: 'not-allowed' } : undefined}
        >
          <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--secondary)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
            {t.results.copyFormatOnlyTimestamps}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontFamily: 'monospace' }}>
            {t.results.copyFormatOnlyTimestampsDesc}
          </span>
        </button>

        <button
          type="button"
          className="timestamp-menu-item"
          onClick={(e) => handleCopyTimestampsFormat('with_title', copyTimestampScope, e)}
          disabled={copyTimestampScope === 'marked' && markedCount === 0}
          style={copyTimestampScope === 'marked' && markedCount === 0 ? { opacity: 0.45, cursor: 'not-allowed' } : undefined}
        >
          <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--primary)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
            {t.results.copyFormatWithTitles}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontFamily: 'monospace' }}>
            {t.results.copyFormatWithTitlesDesc}
          </span>
        </button>

        <div style={{ height: '1px', background: 'var(--border-muted, rgba(15, 23, 42, 0.08))', margin: '0.15rem 0' }} />

        <button
          type="button"
          className="timestamp-menu-item"
          onClick={(e) => handleCopyTimestampsFormat('youtube', copyTimestampScope, e)}
          disabled={copyTimestampScope === 'marked' && markedCount === 0}
          style={copyTimestampScope === 'marked' && markedCount === 0 ? { opacity: 0.45, cursor: 'not-allowed' } : undefined}
        >
          <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--accent)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
            {t.results.copyFormatYoutube}
          </span>
          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontFamily: 'monospace' }}>
            {t.results.copyFormatYoutubeDesc}
          </span>
        </button>
      </div>
    );
  };

  const handleExportJSON = () => {
    if (!result) return;
    const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(result.clips, null, 2));
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", `ocypus_clip_pro_${result.video_id}.json`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();

    setToastMessage(t.results.downloadedJsonToast);
    setTimeout(() => setToastMessage(null), 3000);
  };

  const handleExportSRT = () => {
    if (!result || !result.transcript) {
      setToastMessage(t.results.noTranscriptToExport);
      setTimeout(() => setToastMessage(null), 3000);
      return;
    }

    const formatSRTTime = (secs: number): string => {
      const h = Math.floor(secs / 3600);
      const m = Math.floor((secs % 3600) / 60);
      const s = Math.floor(secs % 60);
      const ms = Math.floor((secs % 1) * 1000);
      return `${h.toString().padStart(2, '0')}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')},${ms.toString().padStart(3, '0')}`;
    };

    let srtText = '';
    result.transcript.forEach((line, index) => {
      srtText += `${index + 1}\n`;
      srtText += `${formatSRTTime(line.start)} --> ${formatSRTTime(line.end)}\n`;
      srtText += `${line.text}\n\n`;
    });

    const dataStr = "data:text/plain;charset=utf-8," + encodeURIComponent(srtText);
    const downloadAnchor = document.createElement('a');
    downloadAnchor.setAttribute("href", dataStr);
    downloadAnchor.setAttribute("download", `ocypus_clip_pro_${result.video_id}.srt`);
    document.body.appendChild(downloadAnchor);
    downloadAnchor.click();
    downloadAnchor.remove();

    setToastMessage(t.results.downloadedSrtToast);
    setTimeout(() => setToastMessage(null), 3000);
  };

  const handleCopyAllMarkdown = () => {
    if (!result) return;
    let md = `# Viral Clips from "${result.title}"\n\n`;
    md += `**Overall Summary**: ${result.summary}\n\n`;
    result.clips.forEach((clip, index) => {
      md += `## ${index + 1}. ${clip.title} (${clip.virality_score}% Virality)\n`;
      md += `- **Timestamp**: ${formatSeconds(clip.start_time)} - ${formatSeconds(clip.end_time)} (Duration: ${formatSeconds(clip.end_time - clip.start_time)})\n`;
      if (clip.key_quotes && clip.key_quotes.length > 0) {
        md += `- **Key Quotes**:\n`;
        clip.key_quotes.forEach(q => md += `  - *"${q}"*\n`);
      }
      if (clip.title_suggestion) {
        md += `- **Title Suggestion**: ${clip.title_suggestion}\n`;
      }
      if (clip.caption_suggestion) {
        const captionText = (() => {
          const lowercaseHashtags = (clip.hashtag_suggestion || '').toLowerCase();
          if (!lowercaseHashtags) return clip.caption_suggestion;
          if (clip.caption_suggestion.toLowerCase().includes(lowercaseHashtags)) return clip.caption_suggestion;
          return `${clip.caption_suggestion} ${lowercaseHashtags}`;
        })();
        md += `- **Caption Suggestion**: ${captionText}\n`;
      }
      md += `- **Transcript**:\n  > ${clip.transcript.replace(/\n/g, '\n  > ')}\n\n`;
    });

    navigator.clipboard.writeText(md).then(() => {
      setToastMessage(t.results.copiedMarkdownToast);
      setTimeout(() => setToastMessage(null), 3000);
    });
  };

  // Filter clips based on query and virality filters
  const filteredClips = useMemo(() => {
    if (!result?.clips) return [];
    return result.clips.filter(clip => {
      const matchesSearch = searchQuery.trim() === '' ||
        clip.title.toLowerCase().includes(searchQuery.toLowerCase()) ||
        clip.transcript.toLowerCase().includes(searchQuery.toLowerCase());

      const matchesVirality = viralityFilter === 'all' ||
        (viralityFilter === 'high' && clip.virality_score >= 90) ||
        (viralityFilter === 'medium' && clip.virality_score < 90) ||
        (viralityFilter === 'marked' && !!markedClips[`${clip.start_time}_${clip.end_time}`]);

      return matchesSearch && matchesVirality;
    });
  }, [result?.clips, searchQuery, viralityFilter, markedClips]);

  // Sort the filtered clips based on selected sortBy
  const sortedClips = useMemo(() => {
    return [...filteredClips].sort((a, b) => {
      if (sortBy === 'virality') {
        return b.virality_score - a.virality_score;
      } else if (sortBy === 'time') {
        return a.start_time - b.start_time;
      } else if (sortBy === 'duration') {
        return (b.end_time - b.start_time) - (a.end_time - a.start_time);
      } else if (sortBy === 'marked') {
        const aMarked = !!markedClips[`${a.start_time}_${a.end_time}`];
        const bMarked = !!markedClips[`${b.start_time}_${b.end_time}`];
        if (aMarked && !bMarked) return -1;
        if (!aMarked && bMarked) return 1;
        return b.virality_score - a.virality_score;
      }
      return 0;
    });
  }, [filteredClips, sortBy, markedClips]);

  const manualPeakMarkers = useMemo(() => {
    if (!result?.heatmap || result.heatmap.length === 0) return [] as number[];
    const dur = result.duration > 0 ? result.duration : 300;
    const spacing = Math.max(20, Math.min(45, Math.floor(dur / 14)));
    return extractTopRetentionPeaks(result.heatmap, dur, 8, spacing).map((pk) => pk.peakTime);
  }, [result?.heatmap, result?.duration]);

  const defaultManualDurationSec = useMemo(() => {
    const map: Record<DurationPreset, number> = {
      '15s': 30,
      '30s': 30,
      '60s': 60,
      '90s': 90,
      '120s': 120,
      '180s': 180,
      'auto': 60,
    };
    return map[durationPref] || 60;
  }, [durationPref]);

  // Filter history entries based on query (matches video title, url, id, summary, clip titles, and quotes)
  const filteredHistory = useMemo(() => {
    if (!historySearchQuery.trim()) return history;
    const q = historySearchQuery.trim().toLowerCase();
    return history.filter(entry => {
      const matchesVideoTitle = (entry.title || '').toLowerCase().includes(q);
      const matchesUrl = (entry.url || '').toLowerCase().includes(q) || (entry.video_id || '').toLowerCase().includes(q);
      const matchesDuration = (entry.duration_pref || '').toLowerCase().includes(q);
      const matchesSummary = (entry.summary || '').toLowerCase().includes(q);
      const matchesClips = (entry.clip_titles || []).some(t => t.toLowerCase().includes(q));
      const matchesQuotes = (entry.key_quotes || []).some(k => k.toLowerCase().includes(q));

      return matchesVideoTitle || matchesUrl || matchesDuration || matchesSummary || matchesClips || matchesQuotes;
    });
  }, [history, historySearchQuery]);

  // Smooth scroll active clip card into view in the sidebar list ONLY when activeClip changes
  const prevActiveClipKeyRef = useRef<string | null>(null);
  useEffect(() => {
    if (!activeClip) return;
    const clipKey = `${activeClip.start_time}_${activeClip.end_time}`;
    if (prevActiveClipKeyRef.current === clipKey) return;
    prevActiveClipKeyRef.current = clipKey;

    if (sortedClips) {
      const index = sortedClips.findIndex(
        c => c.start_time === activeClip.start_time && c.end_time === activeClip.end_time
      );
      if (index !== -1) {
        const element = document.getElementById(`clip-card-${index}`);
        if (element) {
          element.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      }
    }
  }, [activeClip]);

  // Find current subtitle line with slight gap tolerance to prevent jitter
  const currentSubtitle = result?.transcript?.find(
    line => currentTime >= (line.start - 0.05) && currentTime <= (line.end + 0.25)
  );

  return (
    <>
      {/* Toast Notification */}
      {toastMessage && (
        <div className="toast-msg" role="status" aria-live="polite">
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" style={{ flexShrink: 0 }}>
            <polyline points="20 6 9 17 4 12"></polyline>
          </svg>
          <span className="toast-text">{toastMessage}</span>
          <button
            type="button"
            className="toast-close-btn"
            onClick={() => setToastMessage(null)}
            title="Dismiss notification"
            aria-label="Dismiss notification"
          >
            ✕
          </button>
        </div>
      )}

      {/* Full-Width Cyber Header Bar (johansa.com style - Edge-to-Edge Solid Dark) */}
      <div className="app-header-wrapper">
        <div className="app-header-inner">
          <header className="app-header">
            <div className="header-logo">
              <div>
                <div className="logo-title-row">
                  <span className="prompt-marker">
                    &gt;_
                  </span>
                  <h1 className="logo-title">
                    OCYPUS CLIP PRO
                  </h1>
                  <span className="status-dot" title="Online"></span>
                </div>
                <p className="header-subtitle">
                  &gt; {t.header.subtitle}
                </p>
              </div>
            </div>
            <div className="header-nav">
              <button
                type="button"
                className={`header-nav-btn${hasCookies ? ' cookies-active' : ''}`}
                onClick={() => setIsCookiesModalOpen(true)}
                title={hasCookies ? t.header.cookiesTooltipActive : t.header.cookiesTooltipSetup}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                  <Bookmark size={13} /> {t.header.cookiesBtn}
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                  {hasCookies ? (
                    <>
                      <Check size={12} style={{ color: '#00ff66' }} />
                      <span style={{ color: '#00ff66' }}>{t.header.cookiesStatusActive}</span>
                    </>
                  ) : (
                    <>
                      <span style={{ width: 6, height: 6, borderRadius: '50%', background: 'var(--text-muted)', display: 'inline-block' }} />
                      <span>{t.header.cookiesStatusSetup}</span>
                    </>
                  )}
                </span>
              </button>
              {allowAppUpdates && (
                <button
                  type="button"
                  className="header-nav-btn"
                  onClick={() => setShowGlobalClearModal(true)}
                  disabled={isClearingGlobalTemp}
                  title={t.header.clearTempTooltip}
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                    <Trash2 size={13} /> {isClearingGlobalTemp ? t.header.clearingTempBtn : t.header.clearTempBtn}
                  </span>
                </button>
              )}
              {allowAppUpdates && (
                <button
                  type="button"
                  className="header-nav-btn"
                  onClick={() => setIsUpdateModalOpen(true)}
                  title={t.header.updateBtnTooltip}
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}>
                    <RefreshCw size={13} /> {t.header.updateBtn}
                  </span>
                </button>
              )}
              <ThemeSwitcher />
              <LanguageSwitcher />
              <a
                href="https://tako.id/johansa"
                target="_blank"
                rel="noopener noreferrer"
                className="header-nav-btn support-btn"
                style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}
              >
                <Heart size={13} /> {t.header.supportProject}
              </a>
            </div>
          </header>
        </div>
      </div>

      <div className="app-container">
        {/* Workflow Navigation Tabs Pipeline (01 SOURCE -> 02 RECOMMENDED CLIPS -> 03 AUTO CLIPPER | HISTORY CLIPS) */}
        <nav className="workflow-tab-bar" aria-label="Workflow Navigation">
          <button
            type="button"
            id="tab-step-source"
            className={`workflow-tab-btn ${workflowTab === 'source' ? 'active' : ''} ${result ? 'step-done' : ''}`}
            onClick={() => setWorkflowTab('source')}
          >
            <span className="workflow-step-num">
              {result ? <Check size={11} strokeWidth={3} /> : '01'}
            </span>
            <FileVideo size={15} className="workflow-step-icon" />
            <span className="workflow-step-title">SOURCE</span>
          </button>

          <div className={`workflow-process-connector ${result ? 'completed' : ''}`} aria-hidden="true">
            <span className="connector-line" />
            <span className="connector-arrow-box">
              <ChevronRight size={13} strokeWidth={2.5} />
            </span>
            <span className="connector-line" />
          </div>

          <button
            type="button"
            id="tab-step-clips"
            className={`workflow-tab-btn ${workflowTab === 'clips' ? 'active' : ''} ${loading ? 'is-analyzing' : ''} ${result?.clips && result.clips.length > 0 ? 'step-has-content' : ''}`}
            onClick={() => {
              setWorkflowTab('clips');
            }}
            disabled={!loading && !result}
            title={
              loading
                ? 'Sedang menganalisa video...'
                : result
                  ? 'Lihat hasil rekomendasi klip'
                  : 'Selesaikan analisis video terlebih dahulu'
            }
          >
            <span className="workflow-step-num">02</span>
            {loading ? (
              <RefreshCw size={15} className="spinner-icon workflow-step-icon" />
            ) : (
              <Film size={15} className="workflow-step-icon" />
            )}
            <span className="workflow-step-title">
              {loading ? 'ANALYZING...' : 'RECOMMENDED CLIPS'}
            </span>
            {loading ? (
              <span className="workflow-tab-count analyzing-badge">
                {overallProgress}%
              </span>
            ) : result?.clips ? (
              <span className="workflow-tab-count">[{result.clips.length}]</span>
            ) : null}
          </button>

          <div className={`workflow-process-connector ${markedClipsList.length > 0 ? 'completed' : ''}`} aria-hidden="true">
            <span className="connector-line" />
            <span className="connector-arrow-box">
              <ChevronRight size={13} strokeWidth={2.5} />
            </span>
            <span className="connector-line" />
          </div>

          <button
            type="button"
            id="tab-step-clipper"
            className={`workflow-tab-btn ${workflowTab === 'clipper' ? 'active' : ''} ${markedClipsList.length > 0 ? 'step-has-content' : ''}`}
            onClick={() => {
              if (result) setWorkflowTab('clipper');
            }}
            disabled={!result}
            title={!result ? 'Selesaikan analisis video terlebih dahulu' : 'Buka Auto Clipper Studio'}
          >
            <span className="workflow-step-num">03</span>
            <Scissors size={15} className="workflow-step-icon" />
            <span className="workflow-step-title">AUTO CLIPPER</span>
            {markedClipsList.length > 0 && (
              <span className="workflow-tab-count">
                [{markedClipsList.length} READY]
              </span>
            )}
          </button>

          <div style={{ width: '1px', height: '24px', background: 'var(--border-color)', margin: '0 0.25rem', flexShrink: 0 }} aria-hidden="true" />

          {/* Dedicated Standalone History Clips Tab */}
          <button
            type="button"
            id="tab-step-history"
            className={`workflow-tab-btn ${workflowTab === 'history' ? 'active' : ''} ${history.length > 0 ? 'step-has-content' : ''}`}
            onClick={() => {
              setShowHistory(true);
              setWorkflowTab('history');
            }}
            title="Buka riwayat video dan klip tersimpan"
            style={{ flex: '0 0 auto', padding: '0.75rem 1.15rem' }}
          >
            <Clock size={15} className="workflow-step-icon" />
            <span className="workflow-step-title">HISTORY CLIPS</span>
            {history.length > 0 && (
              <span className="workflow-tab-count">[{history.length}]</span>
            )}
          </button>
        </nav>

        {/* Main Form controls panel */}
        <section className="glass-panel" style={{ display: workflowTab === 'source' ? 'flex' : 'none', flexDirection: 'column', gap: '1.5rem' }}>

          <form onSubmit={handleFormSubmit} style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            {/* Source Selector Tabs: YouTube vs Google Drive vs Upload Video File */}
            <div style={{ display: 'flex', gap: '0.5rem', marginBottom: '0.25rem', flexWrap: 'wrap' }}>
              {/* YouTube Tab */}
              <button
                type="button"
                id="source-mode-youtube"
                className={`source-tab-btn ${sourceMode === 'youtube' ? 'active' : ''}`}
                onClick={() => {
                  setSourceMode('youtube');
                  setError(null);
                }}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.5rem',
                  padding: '0.6rem 1.15rem',
                  borderRadius: 'var(--radius-sm)',
                  border: sourceMode === 'youtube' ? '1.5px solid #b91c1c' : '1.5px solid var(--border-color)',
                  background: sourceMode === 'youtube' ? '#dc2626' : 'var(--bg-surface-elevated, #ffffff)',
                  color: sourceMode === 'youtube' ? '#ffffff' : 'var(--text-strong, #1e293b)',
                  cursor: 'pointer',
                  fontWeight: 700,
                  fontSize: '0.85rem',
                  transition: 'all 0.18s ease',
                  boxShadow: sourceMode === 'youtube' ? '0 4px 14px rgba(220, 38, 38, 0.35)' : '0 1px 3px rgba(0, 0, 0, 0.04)'
                }}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" style={{ color: sourceMode === 'youtube' ? '#ffffff' : '#ef4444' }}>
                  <path d="M23.498 6.186a3.016 3.016 0 0 0-2.122-2.136C19.505 3.545 12 3.545 12 3.545s-7.505 0-9.377.505A3.017 3.017 0 0 0 .502 6.186C0 8.07 0 12 0 12s0 3.93.502 5.814a3.016 3.016 0 0 0 2.122 2.136c1.871.505 9.376.505 9.376.505s7.505 0 9.377-.505a3.015 3.015 0 0 0 2.122-2.136C24 15.93 24 12 24 12s0-3.93-.502-5.814zM9.545 15.568V8.432L15.818 12l-6.273 3.568z" />
                </svg>
                {t.form.tabYoutube}
              </button>

              {/* Twitch Tab */}
              <button
                type="button"
                id="source-mode-twitch"
                className={`source-tab-btn ${sourceMode === 'twitch' ? 'active' : ''}`}
                onClick={() => {
                  setSourceMode('twitch');
                  setError(null);
                }}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.5rem',
                  padding: '0.6rem 1.15rem',
                  borderRadius: 'var(--radius-sm)',
                  border: sourceMode === 'twitch' ? '1.5px solid #7e22ce' : '1.5px solid var(--border-color)',
                  background: sourceMode === 'twitch' ? '#9333ea' : 'var(--bg-surface-elevated, #ffffff)',
                  color: sourceMode === 'twitch' ? '#ffffff' : 'var(--text-strong, #1e293b)',
                  cursor: 'pointer',
                  fontWeight: 700,
                  fontSize: '0.85rem',
                  transition: 'all 0.18s ease',
                  boxShadow: sourceMode === 'twitch' ? '0 4px 14px rgba(147, 51, 234, 0.35)' : '0 1px 3px rgba(0, 0, 0, 0.04)'
                }}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" style={{ color: sourceMode === 'twitch' ? '#ffffff' : '#a855f7' }}>
                  <path d="M11.571 4.714h1.715v5.143H11.57zm4.715 0H18v5.143h-1.714zM6 0L1.714 4.286v15.428h5.143V24l4.286-4.286h3.428L22.286 12V0zm14.571 11.143l-3.428 3.428h-3.429l-3 3v-3H6.857V1.714h13.714Z" />
                </svg>
                {t.form.tabTwitch}
              </button>


              {/* Google Drive Tab */}
              <button
                type="button"
                id="source-mode-gdrive"
                className={`source-tab-btn ${sourceMode === 'gdrive' ? 'active' : ''}`}
                onClick={() => {
                  setSourceMode('gdrive');
                  setError(null);
                }}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.5rem',
                  padding: '0.6rem 1.15rem',
                  borderRadius: 'var(--radius-sm)',
                  border: sourceMode === 'gdrive' ? '1.5px solid #15803d' : '1.5px solid var(--border-color)',
                  background: sourceMode === 'gdrive' ? '#16a34a' : 'var(--bg-surface-elevated, #ffffff)',
                  color: sourceMode === 'gdrive' ? '#ffffff' : 'var(--text-strong, #1e293b)',
                  cursor: 'pointer',
                  fontWeight: 700,
                  fontSize: '0.85rem',
                  transition: 'all 0.18s ease',
                  boxShadow: sourceMode === 'gdrive' ? '0 4px 14px rgba(22, 163, 74, 0.35)' : '0 1px 3px rgba(0, 0, 0, 0.04)'
                }}
              >
                <svg width="17" height="17" viewBox="0 0 87.3 78" fill="none">
                  <path d="m6.6 66.85 3.85 6.65c.8 1.4 1.95 2.5 3.3 3.3l13.75-23.8H0c0 1.55.4 3.1 1.2 4.5z" fill="#0066da" />
                  <path d="m43.65 25-13.75-23.8c-1.35.8-2.5 1.9-3.3 3.3l-25.4 44c-.8 1.4-1.2 2.95-1.2 4.5h27.5z" fill="#00ac47" />
                  <path d="m73.55 76.8c1.35-.8 2.5-1.9 3.3-3.3l1.6-2.75 7.65-13.25c.8-1.4 1.2-2.95 1.2-4.5H59.8l5.85 10.1z" fill="#ea4335" />
                  <path d="m43.65 25 13.75-23.8c-1.35-.8-2.9-1.2-4.5-1.2h-18.5c-1.6 0-3.15.45-4.5 1.2z" fill="#00832d" />
                  <path d="m59.8 53h27.5c0-1.55-.4-3.1-1.2-4.5l-25.4-44c-.8-1.4-1.95-2.5-3.3-3.3l-13.75 23.8z" fill="#ffba00" />
                  <path d="m73.55 76.8c1.35 0 2.9-.4 4.25-1.2l-14.1-22.6H27.5l13.75 23.8h32.3z" fill="#2684fc" />
                </svg>
                {t.form.tabGdrive}
              </button>

              {/* Upload Video File Tab */}
              <button
                type="button"
                id="source-mode-upload"
                className={`source-tab-btn ${sourceMode === 'upload' ? 'active' : ''}`}
                onClick={() => {
                  setSourceMode('upload');
                  setError(null);
                }}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.5rem',
                  padding: '0.6rem 1.15rem',
                  borderRadius: 'var(--radius-sm)',
                  border: sourceMode === 'upload' ? '1.5px solid #0369a1' : '1.5px solid var(--border-color)',
                  background: sourceMode === 'upload' ? '#0284c7' : 'var(--bg-surface-elevated, #ffffff)',
                  color: sourceMode === 'upload' ? '#ffffff' : 'var(--text-strong, #1e293b)',
                  cursor: 'pointer',
                  fontWeight: 700,
                  fontSize: '0.85rem',
                  transition: 'all 0.18s ease',
                  boxShadow: sourceMode === 'upload' ? '0 4px 14px rgba(2, 132, 199, 0.35)' : '0 1px 3px rgba(0, 0, 0, 0.04)'
                }}
              >
                <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ color: sourceMode === 'upload' ? '#ffffff' : '#0ea5e9' }}>
                  <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
                  <polyline points="17 8 12 3 7 8"></polyline>
                  <line x1="12" y1="3" x2="12" y2="15"></line>
                </svg>
                {t.form.tabUpload}
              </button>
            </div>

            {/* YouTube input mode */}
            {sourceMode === 'youtube' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem', width: '100%' }}>
                <label style={{ fontSize: '0.85rem', fontWeight: 500, color: 'var(--text-secondary)' }}>{t.form.urlLabel}</label>
                <div className="form-main-input-row">
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'stretch',
                      position: 'relative',
                      flex: 1,
                      height: '48px',
                      background: 'var(--bg-input, #ffffff)',
                      border: '1.5px solid var(--border-input, #cbd5e1)',
                      borderRadius: 'var(--radius-md)',
                      boxShadow: '0 2px 6px rgba(0, 0, 0, 0.04)',
                      overflow: 'hidden',
                      transition: 'border-color 0.15s ease, box-shadow 0.15s ease',
                    }}
                    className="hacker-api-key-container"
                  >
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        padding: '0 0.95rem',
                        background: 'var(--badge-violet-bg, #ede9fe)',
                        borderRight: '1.5px solid var(--border-input, #cbd5e1)',
                        color: 'var(--badge-violet-text, #5b21b6)',
                        fontFamily: 'var(--font-sans)',
                        fontSize: '0.8rem',
                        fontWeight: 700,
                        letterSpacing: '0.03em',
                        userSelect: 'none',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      LINK &gt;
                    </div>
                    <input
                      id="youtube-url-input"
                      type="text"
                      value={url}
                      onChange={(e) => setUrl(e.target.value)}
                      disabled={loading}
                      placeholder={t.form.urlPlaceholder}
                      autoComplete="off"
                      spellCheck={false}
                      required={sourceMode === 'youtube'}
                      style={{
                        flex: 1,
                        height: '100%',
                        background: 'transparent',
                        border: 'none',
                        outline: 'none',
                        padding: '0 0.95rem',
                        fontFamily: 'var(--font-sans)',
                        fontSize: '0.92rem',
                        fontWeight: 500,
                        color: 'var(--text-primary)',
                        caretColor: 'var(--primary)',
                      }}
                    />
                    {url && !loading && (
                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          padding: '0 0.45rem',
                          background: 'transparent',
                          borderLeft: '1px solid var(--border-muted, #e2e8f0)',
                        }}
                      >
                        <button
                          type="button"
                          onClick={() => setUrl('')}
                          title="Clear URL"
                          style={{
                            background: 'transparent',
                            border: 'none',
                            color: 'var(--text-muted)',
                            cursor: 'pointer',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            padding: '0.35rem 0.5rem',
                            borderRadius: 'var(--radius-sm)',
                            transition: 'color 0.15s ease',
                          }}
                          onMouseEnter={(e) => (e.currentTarget.style.color = '#ff1e27')}
                          onMouseLeave={(e) => (e.currentTarget.style.color = 'var(--text-muted)')}
                        >
                          <X size={14} />
                        </button>
                      </div>
                    )}
                  </div>
                  <button
                    id="analyze-btn"
                    type="submit"
                    className="glowing-btn"
                    disabled={loading || !url.trim()}
                    style={{ height: '48px', padding: '0 2.5rem', flexShrink: 0 }}
                  >
                    {loading ? (
                      <>
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" className="spinner-icon" style={{ animation: 'spin 1s linear infinite' }}>
                          <circle cx="12" cy="12" r="10" strokeDasharray="32" strokeDashoffset="8"></circle>
                        </svg>
                        {t.form.processing}
                      </>
                    ) : (
                      <>
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                          <polygon points="5 3 19 12 5 21 5 3"></polygon>
                        </svg>
                        {apiProvider === 'manual' ? t.form.loadManualBtn : t.form.hackClips}
                      </>
                    )}
                  </button>
                </div>
              </div>
            )}

            {/* Twitch input mode */}
            {sourceMode === 'twitch' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem', width: '100%' }}>
                <label style={{ fontSize: '0.85rem', fontWeight: 500, color: 'var(--text-secondary)' }}>{t.form.twitchUrlLabel}</label>
                <div className="form-main-input-row">
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'stretch',
                      position: 'relative',
                      flex: 1,
                      height: '48px',
                      background: 'var(--bg-input, #ffffff)',
                      border: '1.5px solid var(--border-input, #cbd5e1)',
                      borderRadius: 'var(--radius-md)',
                      boxShadow: '0 2px 6px rgba(0, 0, 0, 0.04)',
                      overflow: 'hidden',
                      transition: 'border-color 0.15s ease, box-shadow 0.15s ease',
                    }}
                    className="hacker-api-key-container"
                  >
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        padding: '0 0.95rem',
                        background: 'var(--badge-violet-bg, rgba(145, 70, 255, 0.08))',
                        borderRight: '1px solid var(--border-muted, #e2e8f0)',
                        color: 'var(--badge-violet-text, #9146ff)',
                        fontFamily: 'var(--font-sans)',
                        fontSize: '0.8rem',
                        fontWeight: 700,
                        letterSpacing: '0.03em',
                        userSelect: 'none',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      TWITCH &gt;
                    </div>
                    <input
                      id="twitch-url-input"
                      type="text"
                      value={twitchUrl || url}
                      onChange={(e) => {
                        setTwitchUrl(e.target.value);
                        setUrl(e.target.value);
                      }}
                      disabled={loading}
                      placeholder={t.form.twitchUrlPlaceholder}
                      autoComplete="off"
                      spellCheck={false}
                      required={sourceMode === 'twitch'}
                      style={{
                        flex: 1,
                        height: '100%',
                        background: 'transparent',
                        border: 'none',
                        outline: 'none',
                        padding: '0 0.95rem',
                        fontFamily: 'var(--font-sans)',
                        fontSize: '0.92rem',
                        fontWeight: 500,
                        color: 'var(--text-primary)',
                        caretColor: '#9146ff',
                      }}
                    />
                    {(twitchUrl || url) && !loading && (
                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          padding: '0 0.45rem',
                          background: 'transparent',
                          borderLeft: '1px solid var(--border-muted, #e2e8f0)',
                        }}
                      >
                        <button
                          type="button"
                          onClick={() => { setTwitchUrl(''); setUrl(''); }}
                          title="Clear URL"
                          style={{
                            background: 'transparent',
                            border: 'none',
                            color: 'var(--text-muted)',
                            cursor: 'pointer',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            padding: '0.35rem 0.5rem',
                            borderRadius: 'var(--radius-sm)',
                            transition: 'color 0.15s ease',
                          }}
                          onMouseEnter={(e) => (e.currentTarget.style.color = '#ff1e27')}
                          onMouseLeave={(e) => (e.currentTarget.style.color = 'var(--text-muted)')}
                        >
                          <X size={14} />
                        </button>
                      </div>
                    )}
                  </div>

                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={loading || !(twitchUrl.trim() || url.trim())}
                    style={{
                      height: '48px',
                      padding: '0 1.5rem',
                      display: 'flex',
                      alignItems: 'center',
                      gap: '0.5rem',
                      whiteSpace: 'nowrap',
                      borderRadius: 'var(--radius-sm)',
                      background: loading || !(twitchUrl.trim() || url.trim()) ? 'var(--bg-control, #cbd5e1)' : '#7c3aed',
                      border: loading || !(twitchUrl.trim() || url.trim()) ? '1.5px solid var(--border-color, #94a3b8)' : '1.5px solid #6d28d9',
                      color: loading || !(twitchUrl.trim() || url.trim()) ? 'var(--text-muted, #64748b)' : '#ffffff',
                      boxShadow: loading || !(twitchUrl.trim() || url.trim()) ? 'none' : '0 4px 12px rgba(124, 58, 237, 0.3)',
                      opacity: loading || !(twitchUrl.trim() || url.trim()) ? 0.75 : 1
                    }}
                  >
                    {loading ? (
                      <>
                        <div className="spinner" />
                        <span>{t.form.processing}</span>
                      </>
                    ) : (
                      <>
                        <Sparkles size={16} color="currentColor" />
                        <span>{apiProvider === 'manual' ? t.form.loadManualBtn : t.form.hackClips}</span>
                      </>
                    )}
                  </button>
                </div>
                <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
                  {t.form.twitchNotice}
                </p>
              </div>
            )}

            {/* Google Drive input mode */}
            {sourceMode === 'gdrive' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', width: '100%' }}>
                <label style={{ fontSize: '0.85rem', fontWeight: 500, color: 'var(--text-secondary)' }}>{t.form.gdriveUrlLabel}</label>
                <div className="form-main-input-row">
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'stretch',
                      position: 'relative',
                      flex: 1,
                      height: '48px',
                      background: 'var(--bg-input, #ffffff)',
                      border: '1.5px solid var(--border-input, #cbd5e1)',
                      borderRadius: 'var(--radius-md)',
                      boxShadow: '0 2px 6px rgba(0, 0, 0, 0.04)',
                      overflow: 'hidden',
                      transition: 'border-color 0.15s ease, box-shadow 0.15s ease',
                    }}
                    className="hacker-api-key-container"
                  >
                    <div
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        padding: '0 0.95rem',
                        background: 'var(--badge-violet-bg, #ede9fe)',
                        borderRight: '1.5px solid var(--border-input, #cbd5e1)',
                        color: 'var(--badge-violet-text, #5b21b6)',
                        fontFamily: 'var(--font-sans)',
                        fontSize: '0.8rem',
                        fontWeight: 700,
                        letterSpacing: '0.03em',
                        userSelect: 'none',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      LINK &gt;
                    </div>
                    <input
                      id="gdrive-url-input"
                      type="text"
                      value={gdriveUrl}
                      onChange={(e) => setGdriveUrl(e.target.value)}
                      disabled={loading}
                      placeholder={t.form.gdriveUrlPlaceholder}
                      autoComplete="off"
                      spellCheck={false}
                      required={sourceMode === 'gdrive'}
                      style={{
                        flex: 1,
                        height: '100%',
                        background: 'transparent',
                        border: 'none',
                        outline: 'none',
                        padding: '0 0.95rem',
                        fontFamily: 'var(--font-sans)',
                        fontSize: '0.92rem',
                        fontWeight: 500,
                        color: 'var(--text-primary)',
                        caretColor: 'var(--primary)',
                      }}
                    />
                    {gdriveUrl && !loading && (
                      <div
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          padding: '0 0.45rem',
                          background: 'transparent',
                          borderLeft: '1px solid var(--border-muted, #e2e8f0)',
                        }}
                      >
                        <button
                          type="button"
                          onClick={() => setGdriveUrl('')}
                          title="Clear URL"
                          style={{
                            background: 'transparent',
                            border: 'none',
                            color: 'var(--text-muted)',
                            cursor: 'pointer',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            padding: '0.35rem 0.5rem',
                            borderRadius: 'var(--radius-sm)',
                            transition: 'color 0.15s ease',
                          }}
                          onMouseEnter={(e) => (e.currentTarget.style.color = '#ff1e27')}
                          onMouseLeave={(e) => (e.currentTarget.style.color = 'var(--text-muted)')}
                        >
                          <X size={14} />
                        </button>
                      </div>
                    )}
                  </div>
                  <button
                    id="analyze-gdrive-btn"
                    type="submit"
                    className="glowing-btn"
                    disabled={loading || !gdriveUrl.trim()}
                    style={{ height: '48px', padding: '0 2.5rem', flexShrink: 0 }}
                  >
                    {loading ? (
                      <>
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" className="spinner-icon" style={{ animation: 'spin 1s linear infinite' }}>
                          <circle cx="12" cy="12" r="10" strokeDasharray="32" strokeDashoffset="8"></circle>
                        </svg>
                        {t.form.processing}
                      </>
                    ) : (
                      <>
                        <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                          <polygon points="5 3 19 12 5 21 5 3"></polygon>
                        </svg>
                        {apiProvider === 'manual' ? t.form.loadManualBtn : t.form.hackClips}
                      </>
                    )}
                  </button>
                </div>
                <span style={{ fontSize: '0.74rem', color: 'var(--text-muted)', lineHeight: 1.3, fontWeight: 400, display: 'flex', alignItems: 'flex-start', gap: '0.35rem' }}>
                  <svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor" style={{ flexShrink: 0, marginTop: '1px', opacity: 0.7 }}><path d="M8 1a7 7 0 1 1 0 14A7 7 0 0 1 8 1zm0 1.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11zM8 5a.75.75 0 1 1 0 1.5A.75.75 0 0 1 8 5zm-.75 2.5h1.5v4h-1.5v-4z"/></svg>
                  <span>{t.form.gdriveNotice}</span>
                </span>
              </div>
            )}

            {/* Upload Local Video mode */}
            {sourceMode === 'upload' && (
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
                <input
                  type="file"
                  ref={videoFileInputRef}
                  accept="video/*,.mp4,.mov,.mkv,.webm,.avi,.m4v"
                  style={{ display: 'none' }}
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (file) {
                      setUploadedVideoFile(file);
                      setUploadedVideoInfo(null);
                      setError(null);
                    }
                  }}
                />

                {!uploadedVideoFile && !uploadedVideoInfo ? (
                  <div
                    onDragOver={(e) => {
                      e.preventDefault();
                      setIsDragOverVideo(true);
                    }}
                    onDragLeave={() => setIsDragOverVideo(false)}
                    onDrop={(e) => {
                      e.preventDefault();
                      setIsDragOverVideo(false);
                      const file = e.dataTransfer.files?.[0];
                      if (file) {
                        setUploadedVideoFile(file);
                        setUploadedVideoInfo(null);
                        setError(null);
                      }
                    }}
                    onClick={() => videoFileInputRef.current?.click()}
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: '0.85rem',
                      padding: '2.5rem 1.5rem',
                      borderRadius: 'var(--radius-lg)',
                      border: isDragOverVideo ? '2px dashed var(--primary)' : '1px dashed var(--border-color, #cbd5e1)',
                      background: isDragOverVideo ? 'var(--badge-violet-soft-bg, rgba(131, 58, 180, 0.08))' : 'var(--bg-surface-subtle, #f8fafc)',
                      boxShadow: isDragOverVideo ? '0 0 20px rgba(131, 58, 180, 0.2)' : 'none',
                      cursor: 'pointer',
                      transition: 'all 0.2s ease'
                    }}
                  >
                    <div style={{
                      width: '56px',
                      height: '56px',
                      borderRadius: 'var(--radius-md)',
                      background: 'var(--badge-info-bg, rgba(8, 145, 178, 0.1))',
                      border: '1px solid var(--badge-info-border, #0891b2)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      color: 'var(--badge-info-text, #0891b2)',
                      boxShadow: '0 2px 8px rgba(8, 145, 178, 0.2)'
                    }}>
                      <svg width="28" height="28" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                        <polygon points="23 7 16 12 23 17 23 7"></polygon>
                        <rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect>
                      </svg>
                    </div>
                    <div style={{ textAlign: 'center' }}>
                      <div style={{ fontSize: '1rem', fontWeight: 600, color: 'var(--text-primary)', marginBottom: '0.25rem' }}>
                        {t.form.dropVideoTitle}
                      </div>
                      <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>
                        {t.form.dropVideoSubtitle}
                      </div>
                    </div>
                    <button
                      type="button"
                      className="action-link-btn"
                      style={{
                        marginTop: '0.25rem',
                        padding: '0.45rem 1.2rem',
                        borderRadius: 'var(--radius-sm)',
                        background: 'var(--badge-info-bg, rgba(8, 145, 178, 0.12))',
                        border: '1px solid var(--badge-info-border, #0891b2)',
                        color: 'var(--badge-info-text, #0891b2)',
                        fontSize: '0.82rem',
                        fontWeight: 700,
                        fontFamily: 'var(--font-sans)',
                        boxShadow: '0 2px 6px rgba(8, 145, 178, 0.15)'
                      }}
                    >
                      {t.form.chooseVideoFile}
                    </button>
                  </div>
                ) : (
                  <div style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    padding: '1.25rem 1.5rem',
                    borderRadius: 'var(--radius-lg)',
                    background: 'var(--bg-surface-elevated, #ffffff)',
                    border: '1px solid var(--badge-info-border, #0891b2)',
                    boxShadow: '0 2px 12px rgba(8, 145, 178, 0.1)',
                    flexWrap: 'wrap',
                    gap: '1rem'
                  }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', minWidth: 0 }}>
                      <div style={{
                        width: '44px',
                        height: '44px',
                        borderRadius: 'var(--radius-md)',
                        background: 'rgba(59, 130, 246, 0.1)',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        color: '#2563eb',
                        flexShrink: 0
                      }}>
                        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
                          <polygon points="23 7 16 12 23 17 23 7"></polygon>
                          <rect x="1" y="5" width="15" height="14" rx="2" ry="2"></rect>
                        </svg>
                      </div>
                      <div style={{ minWidth: 0 }}>
                        <div style={{
                          fontSize: '0.95rem',
                          fontWeight: 600,
                          color: 'var(--text-primary)',
                          whiteSpace: 'nowrap',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis'
                        }}>
                          {uploadedVideoFile?.name || uploadedVideoInfo?.filename}
                        </div>
                        <div style={{ display: 'flex', gap: '0.5rem', fontSize: '0.78rem', color: 'var(--text-muted)', marginTop: '0.2rem', alignItems: 'center' }}>
                          {uploadedVideoFile && (
                            <span>[PKG] {(uploadedVideoFile.size / (1024 * 1024)).toFixed(1)} MB</span>
                          )}
                          {uploadedVideoInfo && uploadedVideoInfo.duration > 0 && (
                            <span> {Math.round(uploadedVideoInfo.duration)}s</span>
                          )}
                          <span>•</span>
                          <span style={{ color: '#10b981', fontWeight: 600 }}>* Whisper AI Auto-Transcribe</span>
                        </div>
                      </div>
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                      <button
                        type="button"
                        onClick={() => {
                          setUploadedVideoFile(null);
                          setUploadedVideoInfo(null);
                          if (videoFileInputRef.current) videoFileInputRef.current.value = '';
                        }}
                        disabled={loading}
                        style={{
                          padding: '0.5rem 1rem',
                          borderRadius: 'var(--radius-sm)',
                          background: 'var(--bg-item, #ffffff)',
                          border: '1px solid var(--border-color, #cbd5e1)',
                          color: 'var(--text-secondary)',
                          fontSize: '0.8rem',
                          fontWeight: 600,
                          cursor: 'pointer'
                        }}
                      >
                        {t.form.changeVideo}
                      </button>
                      <button
                        id="analyze-uploaded-btn"
                        type="submit"
                        className="glowing-btn"
                        disabled={loading || isUploadingVideo}
                        style={{ height: '42px', padding: '0 2rem' }}
                      >
                        {isUploadingVideo ? (
                          <>
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" className="spinner-icon" style={{ animation: 'spin 1s linear infinite' }}>
                              <circle cx="12" cy="12" r="10" strokeDasharray="32" strokeDashoffset="8"></circle>
                            </svg>
                            {t.form.uploadingVideo}
                          </>
                        ) : loading ? (
                          <>
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" className="spinner-icon" style={{ animation: 'spin 1s linear infinite' }}>
                              <circle cx="12" cy="12" r="10" strokeDasharray="32" strokeDashoffset="8"></circle>
                            </svg>
                            {t.form.processing}
                          </>
                        ) : (
                          <>
                            <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5">
                              <polygon points="5 3 19 12 5 21 5 3"></polygon>
                            </svg>
                            {apiProvider === 'manual' ? t.form.loadManualBtn : t.form.hackClips}
                          </>
                        )}
                      </button>
                    </div>
                  </div>
                )}
              </div>
            )}

            <div className="form-settings-grid">
              {/* Card 1: AI Engine Configuration (Uniform Solid Surface) */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem', padding: '1.25rem', borderRadius: 'var(--radius-lg)', background: 'var(--bg-module, #e8eef6)', border: '1.5px solid var(--module-border, #bcc8d7)', boxShadow: '0 4px 14px rgba(15, 23, 42, 0.06)' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <h3 style={{ fontSize: '0.9rem', color: 'var(--module-accent-cyan, #0e7490)', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.05em', display: 'flex', alignItems: 'center', gap: '0.4rem', margin: 0 }}>
                    [AI] {t.form.aiSettingsTitle}
                  </h3>
                  <span style={{ fontSize: '0.7rem', color: 'var(--module-accent-cyan, #0891b2)', fontFamily: 'var(--font-mono)', fontWeight: 700 }}>
                    {apiProvider === 'manual'
                      ? 'ENGINE: MANUAL_NO_API'
                      : apiProvider === 'gemini'
                        ? 'ENGINE: GOOGLE_GEMINI'
                        : 'ENGINE: OPENROUTER_MULTILLM'}
                  </span>
                </div>

                {/* Provider Selection Tabs */}
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(115px, 1fr))', gap: '0.4rem', background: 'var(--bg-input, #ffffff)', padding: '4px', border: '1.5px solid var(--border-color, #cbd5e1)', borderRadius: 'var(--radius-md)', boxShadow: '0 1px 3px rgba(0,0,0,0.04)' }}>
                  <button
                    type="button"
                    onClick={() => {
                      setApiProvider('gemini');
                      localStorage.setItem('cheat_clip_api_provider', 'gemini');
                      setError(null);
                    }}
                    style={{
                      padding: '0.55rem 0.6rem',
                      background: apiProvider === 'gemini' ? '#0891b2' : 'transparent',
                      color: apiProvider === 'gemini' ? '#ffffff' : 'var(--text-body, #334155)',
                      borderRadius: '6px',
                      border: 'none',
                      fontWeight: 800,
                      fontFamily: 'var(--font-sans)',
                      fontSize: '0.73rem',
                      cursor: 'pointer',
                      letterSpacing: '0.03em',
                      transition: 'all 0.15s ease',
                      boxShadow: apiProvider === 'gemini' ? '0 2px 8px rgba(8, 145, 178, 0.35)' : 'none',
                    }}
                  >
                    {t.form.providerGemini}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setApiProvider('openrouter');
                      localStorage.setItem('cheat_clip_api_provider', 'openrouter');
                      setError(null);
                    }}
                    style={{
                      padding: '0.55rem 0.6rem',
                      background: apiProvider === 'openrouter' ? '#0891b2' : 'transparent',
                      color: apiProvider === 'openrouter' ? '#ffffff' : 'var(--text-body, #334155)',
                      borderRadius: '6px',
                      border: 'none',
                      fontWeight: 800,
                      fontFamily: 'var(--font-sans)',
                      fontSize: '0.73rem',
                      cursor: 'pointer',
                      letterSpacing: '0.03em',
                      transition: 'all 0.15s ease',
                      boxShadow: apiProvider === 'openrouter' ? '0 2px 8px rgba(8, 145, 178, 0.35)' : 'none',
                    }}
                  >
                    {t.form.providerOpenRouter}
                  </button>
                  <button
                    type="button"
                    id="provider-mode-manual"
                    onClick={() => {
                      setApiProvider('manual');
                      localStorage.setItem('cheat_clip_api_provider', 'manual');
                      setError(null);
                    }}
                    style={{
                      padding: '0.55rem 0.6rem',
                      background: apiProvider === 'manual' ? '#16a34a' : 'transparent',
                      color: apiProvider === 'manual' ? '#ffffff' : 'var(--text-body, #334155)',
                      borderRadius: '6px',
                      border: 'none',
                      fontWeight: 800,
                      fontFamily: 'var(--font-sans)',
                      fontSize: '0.73rem',
                      cursor: 'pointer',
                      letterSpacing: '0.03em',
                      transition: 'all 0.15s ease',
                      boxShadow: apiProvider === 'manual' ? '0 2px 8px rgba(22, 163, 74, 0.35)' : 'none',
                    }}
                  >
                    {t.form.providerManual}
                  </button>
                </div>

                {/* Provider Content: MANUAL / GEMINI / OPENROUTER */}
                {apiProvider === 'manual' ? (
                  <div
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '0.75rem',
                      padding: '1rem',
                      borderRadius: 'var(--radius-md)',
                      background: 'var(--bg-surface-elevated, #ffffff)',
                      border: '1.5px solid var(--badge-success-border, #86efac)',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                      <span
                        style={{
                          fontSize: '0.72rem',
                          fontWeight: 800,
                          color: 'var(--badge-success-text, #15803d)',
                          background: 'var(--badge-success-bg, #dcfce7)',
                          border: '1px solid var(--badge-success-border, #86efac)',
                          borderRadius: '4px',
                          padding: '0.18rem 0.55rem',
                          letterSpacing: '0.03em',
                        }}
                      >
                        {t.form.manualModeTitle}
                      </span>
                    </div>
                    <p style={{ margin: 0, fontSize: '0.82rem', color: 'var(--text-secondary)', lineHeight: 1.5 }}>
                      {t.form.manualModeDesc}
                    </p>
                    <ul style={{ margin: 0, paddingLeft: '1.15rem', display: 'flex', flexDirection: 'column', gap: '0.35rem', fontSize: '0.78rem', color: 'var(--module-text-primary)', fontWeight: 500 }}>
                      <li>{t.form.manualModeFeature1}</li>
                      <li>{t.form.manualModeFeature2}</li>
                      <li>{t.form.manualModeFeature3}</li>
                    </ul>
                  </div>
                ) : apiProvider === 'gemini' ? (
                  <>
                    {/* Multi-Gemini API Keys input */}
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                      <label style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.4rem', fontSize: '0.875rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                        <span style={{ display: 'inline-flex', alignItems: 'center' }}>
                          {t.form.apiKeyLabel}
                          {validGeminiKeys.length > 1 && (
                            <span style={{ marginLeft: '0.4rem', fontSize: '0.7rem', fontWeight: 700, color: 'var(--badge-info-text, #0369a1)', background: 'var(--badge-info-bg, #e0f2fe)', border: '1px solid var(--badge-info-border, #7dd3fc)', borderRadius: '4px', padding: '0.1rem 0.4rem' }}>
                              {validGeminiKeys.length} KEYS
                            </span>
                          )}
                          <span style={{ marginLeft: '0.4rem', fontSize: '0.7rem', fontWeight: 800, color: 'var(--badge-error-text, #b91c1c)', background: 'var(--badge-error-bg, #fee2e2)', border: '1px solid var(--badge-error-border, #fca5a5)', borderRadius: '4px', padding: '0.1rem 0.45rem', letterSpacing: '0.05em' }}>{t.form.apiKeyRequired}</span>
                        </span>
                        <div style={{ display: 'flex', gap: '0.55rem', alignItems: 'center' }}>
                          <button
                            type="button"
                            onClick={handleAddGeminiKey}
                            disabled={loading}
                            style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '0.25rem',
                              fontSize: '0.73rem',
                              fontWeight: 700,
                              color: 'var(--badge-violet-text, #6d28d9)',
                              background: 'var(--badge-violet-bg, #ede9fe)',
                              border: '1px solid var(--badge-violet-border, #c4b5fd)',
                              borderRadius: '6px',
                              padding: '0.22rem 0.55rem',
                              cursor: loading ? 'not-allowed' : 'pointer',
                              transition: 'var(--transition-smooth)',
                            }}
                          >
                            <Plus size={12} /> {t.form.addGeminiKey}
                          </button>
                          <a
                            href="https://aistudio.google.com/"
                            target="_blank"
                            rel="noopener noreferrer"
                            style={{ color: 'var(--module-accent-violet, var(--primary))', textDecoration: 'none', fontSize: '0.75rem', fontWeight: 600, transition: 'var(--transition-smooth)', display: 'inline-flex', alignItems: 'center', gap: '0.25rem' }}
                            className="action-link-btn"
                          >
                            <ExternalLink size={12} /> {t.form.getFreeKey}
                          </a>
                        </div>
                      </label>

                      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                        {geminiApiKeys.map((keyVal, idx) => {
                          const trimmedVal = keyVal.trim();
                          const status = trimmedVal ? geminiKeyStatuses[trimmedVal] : undefined;
                          const cooldownUntil = trimmedVal ? (geminiKeyCooldowns[trimmedVal] || 0) : 0;
                          const isCoolingDown = cooldownUntil > nowTickMs;
                          const limitType = trimmedVal ? geminiKeyLimitTypes[trimmedVal] : undefined;
                          const isLastActive = Boolean(trimmedVal && lastWorkingGeminiKey === trimmedVal && geminiApiKeys.length > 1);
                          const canResetKey = Boolean(trimmedVal && (status === 'invalid' || status === 'quota' || status === 'error' || isCoolingDown));
                          const minsLeft = isCoolingDown ? Math.max(1, Math.ceil((cooldownUntil - nowTickMs) / 60000)) : 0;
                          const remStr = isCoolingDown
                            ? formatRestDurationCompact(cooldownUntil, nowTickMs, language === 'en' ? 'h' : 'j')
                            : '';
                          const isDailyRest = isCoolingDown && (limitType === 'daily' || (cooldownUntil - nowTickMs > 5 * 60_000));
                          const quotaBadgeText = remStr
                            ? (isDailyRest ? t.form.keyRestDailyBadge(remStr) : t.form.keyRestRpmBadge(minsLeft))
                            : t.form.keyStatusQuota;

                          const statusMeta =
                            status === 'invalid'
                              ? { label: t.form.keyStatusInvalid, color: 'var(--badge-error-text, #b91c1c)', bg: 'var(--badge-error-bg, #fee2e2)', border: 'var(--badge-error-border, #fca5a5)' }
                              : status === 'quota' || isCoolingDown
                                ? { label: quotaBadgeText, color: 'var(--badge-warning-text, #b45309)', bg: 'var(--badge-warning-bg, #fef3c7)', border: 'var(--badge-warning-border, #fcd34d)' }
                                : status === 'error'
                                  ? { label: t.form.keyStatusError, color: 'var(--text-secondary, #475569)', bg: 'var(--bg-control, #e2e8f0)', border: 'var(--border-color, #cbd5e1)' }
                                  : status === 'ok' || isLastActive
                                    ? { label: t.form.keyStatusOk, color: 'var(--badge-success-text, #047857)', bg: 'var(--badge-success-bg, #d1fae5)', border: 'var(--badge-success-border, #6ee7b7)' }
                                    : null;

                          return (
                            <div key={idx} style={{ display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
                              {(geminiApiKeys.length > 1 || statusMeta || canResetKey) && (
                                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.4rem', flexWrap: 'wrap', fontSize: '0.7rem', color: 'var(--module-text-muted)' }}>
                                  <span style={{ fontWeight: 700, color: idx === 0 ? 'var(--module-text-primary, #0f172a)' : 'var(--module-text-secondary, #475569)' }}>
                                    {idx === 0 ? t.form.primaryKeyTag(idx + 1) : t.form.backupKeyTag(idx + 1)}
                                  </span>
                                  {(statusMeta || canResetKey) && (
                                    <div style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem', flexWrap: 'wrap' }}>
                                      {statusMeta && (
                                        <span style={{
                                          fontSize: '0.68rem',
                                          fontWeight: 700,
                                          color: statusMeta.color,
                                          background: statusMeta.bg,
                                          border: `1px solid ${statusMeta.border}`,
                                          borderRadius: '4px',
                                          padding: '0.05rem 0.4rem',
                                        }}>
                                          {statusMeta.label}
                                        </span>
                                      )}
                                      {canResetKey && (
                                        <button
                                          type="button"
                                          onClick={() => handleResetGeminiKey(trimmedVal)}
                                          disabled={loading}
                                          title={t.form.keyRestResetTooltip}
                                          style={{
                                            display: 'inline-flex',
                                            alignItems: 'center',
                                            gap: '0.2rem',
                                            fontSize: '0.66rem',
                                            fontWeight: 700,
                                            padding: '0.05rem 0.38rem',
                                            borderRadius: '4px',
                                            border: '1px solid var(--module-border, rgba(148,163,184,0.4))',
                                            background: 'var(--bg-control, #f1f5f9)',
                                            color: 'var(--module-text-primary, #0f172a)',
                                            cursor: loading ? 'not-allowed' : 'pointer',
                                          }}
                                        >
                                          ↻ {t.form.keyRestResetBtn}
                                        </button>
                                      )}
                                    </div>
                                  )}
                                </div>
                              )}
                              <div style={{ display: 'flex', alignItems: 'stretch', gap: '0.4rem' }}>
                                <div style={{ flex: 1, minWidth: 0 }}>
                                  <HackerApiKeyInput
                                    id={idx === 0 ? 'gemini-key-input' : `gemini-key-input-${idx + 1}`}
                                    value={keyVal}
                                    onChange={(val) => handleUpdateGeminiKey(idx, val)}
                                    disabled={loading}
                                    placeholder={idx === 0 ? t.form.apiKeyPlaceholder : t.form.keyBackupPlaceholder(idx + 1)}
                                    error={idx === 0 && validGeminiKeys.length === 0}
                                    revealLabel={t.form.revealKey}
                                    maskLabel={t.form.maskKey}
                                    prefixText={geminiApiKeys.length > 1 ? `#${idx + 1}` : 'KEY >'}
                                  />
                                </div>
                                {geminiApiKeys.length > 1 && (
                                  <button
                                    type="button"
                                    onClick={() => handleRemoveGeminiKey(idx)}
                                    disabled={loading}
                                    title={t.form.removeKeyLabel}
                                    aria-label={t.form.removeKeyLabel}
                                    style={{
                                      display: 'inline-flex',
                                      alignItems: 'center',
                                      justifyContent: 'center',
                                      padding: '0 0.6rem',
                                      background: 'var(--badge-error-soft-bg, #fff1f2)',
                                      border: '1px solid var(--badge-error-soft-border, #fecdd3)',
                                      borderRadius: '4px',
                                      color: 'var(--badge-error-text, #dc2626)',
                                      cursor: loading ? 'not-allowed' : 'pointer',
                                      flexShrink: 0,
                                    }}
                                  >
                                    <Trash2 size={14} />
                                  </button>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>

                      {validGeminiKeys.length === 0 && (
                        <span style={{ fontSize: '0.75rem', color: 'var(--module-error-text, #ff1e27)', display: 'flex', alignItems: 'center', gap: '0.3rem', fontWeight: 600 }}>
                          <AlertTriangle size={13} color="var(--module-error-text, #ff1e27)" />
                          {t.form.apiKeyErrorHint}
                        </span>
                      )}
                      <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.35 }}>
                        {t.form.multiKeyHint}
                      </span>

                      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem', marginTop: '0.3rem', paddingTop: '0.5rem', borderTop: '1px solid var(--module-divider, rgba(148,163,184,0.2))' }}>
                        <label style={{ fontSize: '0.74rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                          {t.form.keyRestPolicyLabel}
                        </label>
                        <div className="duration-selector duration-selector-3">
                          {([
                            { id: 'pacific_midnight', label: t.form.keyRestPolicyPt },
                            { id: '24h', label: t.form.keyRestPolicy24h },
                            { id: '1h', label: t.form.keyRestPolicy1h },
                          ] as const).map((opt) => (
                            <button
                              key={opt.id}
                              type="button"
                              className={`duration-btn ${dailyRestMode === opt.id ? 'active' : ''}`}
                              onClick={() => handleChangeDailyRestMode(opt.id)}
                              disabled={loading}
                              style={{ fontSize: '0.7rem', padding: '0.35rem 0.4rem' }}
                            >
                              {opt.label}
                            </button>
                          ))}
                        </div>
                        <span style={{ fontSize: '0.68rem', color: 'var(--module-text-muted)', lineHeight: 1.35 }}>
                          {t.form.keyRestPolicyHint}
                        </span>
                      </div>
                    </div>

                    {/* Gemini AI Model Selection */}
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                      <label style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.875rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                        <span>{t.form.aiModelLabel}</span>
                        {loadingModels && (
                          <span style={{ fontSize: '0.72rem', color: 'var(--module-accent-violet, var(--primary))', animation: 'pulse 1.5s infinite ease-in-out' }}>
                            ⏳ {t.form.fetchingModels}
                          </span>
                        )}
                      </label>
                      {(() => {
                        const baseModels = availableModels.length > 0
                          ? availableModels.filter((m) => !m.includes('1.5') && !m.includes('1.0'))
                          : [
                              'gemini-2.5-flash',
                              'gemini-2.5-flash-lite',
                              'gemini-2.0-flash',
                              'gemini-2.0-flash-lite',
                              'gemini-2.5-pro',
                            ];
                        const provenSet = new Set(provenGeminiModels);
                        const orderedModels = Array.from(new Set([
                          ...provenGeminiModels.filter((m) => m && !m.includes('1.5') && !m.includes('1.0')),
                          ...baseModels,
                          ...(selectedModel ? [selectedModel] : []),
                        ]));
                        const fallbackHints: Record<string, string> = {
                          'gemini-2.5-flash': 'Fast & recommended - Free tier friendly',
                          'gemini-2.5-flash-lite': 'Ultra-fast & lightweight',
                          'gemini-2.0-flash': 'Fast & responsive',
                          'gemini-2.0-flash-lite': 'Lightweight flash',
                          'gemini-2.5-pro': 'Creative & complex - High quota',
                        };
                        return (
                          <select
                            className="form-input"
                            value={selectedModel}
                            onChange={(e) => {
                              setSelectedModel(e.target.value);
                              localStorage.setItem('cheat_clip_selected_model', e.target.value);
                            }}
                            disabled={loading}
                            style={{ padding: '0.6rem 1rem', fontSize: '0.875rem', height: '42px', cursor: 'pointer', appearance: 'auto', background: 'var(--bg-input, #ffffff)', border: '1px solid var(--border-input, #cbd5e1)', borderRadius: 'var(--radius-sm)', color: 'var(--text-primary)' }}
                          >
                            {orderedModels.map((m) => {
                              const tag = provenSet.has(m)
                                ? ` (${t.form.provenModelSuffix})`
                                : (availableModels.length === 0 && fallbackHints[m] ? ` (${fallbackHints[m]})` : '');
                              return (
                                <option key={m} value={m}>
                                  {m}{tag}
                                </option>
                              );
                            })}
                          </select>
                        );
                      })()}

                      {/* Proven Models Priority Mode */}
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem', marginTop: '0.15rem' }}>
                        <label style={{ fontSize: '0.74rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                          {t.form.provenModelModeLabel}
                        </label>
                        <div className="duration-selector duration-selector-2">
                          <button
                            type="button"
                            className={`duration-btn ${provenModelsOnly ? 'active' : ''}`}
                            onClick={() => handleToggleProvenModelsOnly(true)}
                            disabled={loading}
                            style={{ fontSize: '0.7rem', padding: '0.35rem 0.5rem' }}
                          >
                            {t.form.provenModelOnlyOn}
                          </button>
                          <button
                            type="button"
                            className={`duration-btn ${!provenModelsOnly ? 'active' : ''}`}
                            onClick={() => handleToggleProvenModelsOnly(false)}
                            disabled={loading}
                            style={{ fontSize: '0.7rem', padding: '0.35rem 0.5rem' }}
                          >
                            {t.form.provenModelOnlyOff}
                          </button>
                        </div>

                        {provenGeminiModels.length > 0 && (
                          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.4rem', flexWrap: 'wrap', marginTop: '0.15rem' }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem', flexWrap: 'wrap' }}>
                              <span style={{ fontSize: '0.68rem', fontWeight: 700, color: 'var(--badge-success-text, #047857)' }}>
                                {t.form.provenModelsBadgeLabel}
                              </span>
                              {provenGeminiModels.map((pm) => (
                                <span
                                  key={pm}
                                  style={{
                                    fontSize: '0.66rem',
                                    fontWeight: 700,
                                    color: 'var(--badge-success-text, #047857)',
                                    background: 'var(--badge-success-bg, #d1fae5)',
                                    border: '1px solid var(--badge-success-border, #6ee7b7)',
                                    borderRadius: '4px',
                                    padding: '0.05rem 0.38rem',
                                  }}
                                >
                                  {pm === lastWorkingGeminiModel ? `★ ${pm}` : pm}
                                </span>
                              ))}
                            </div>
                            <button
                              type="button"
                              onClick={handleClearProvenModels}
                              disabled={loading}
                              style={{
                                fontSize: '0.66rem',
                                fontWeight: 600,
                                padding: '0.05rem 0.4rem',
                                borderRadius: '4px',
                                border: '1px solid var(--module-border, rgba(148,163,184,0.4))',
                                background: 'var(--bg-control, #f1f5f9)',
                                color: 'var(--module-text-secondary, #475569)',
                                cursor: loading ? 'not-allowed' : 'pointer',
                              }}
                            >
                              {t.form.provenModelResetBtn}
                            </button>
                          </div>
                        )}
                        <span style={{ fontSize: '0.68rem', color: 'var(--module-text-muted)', lineHeight: 1.35 }}>
                          {t.form.provenModelHint}
                        </span>
                      </div>

                      <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.4, marginTop: '0.1rem' }}>
                        NOTE: <strong>{t.form.resilienceTip}</strong> {t.form.resilienceDesc}
                      </span>
                    </div>
                  </>
                ) : (
                  <>
                    {/* OpenRouter API Key input */}
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                      <label style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.4rem', fontSize: '0.875rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                        <span style={{ display: 'inline-flex', alignItems: 'center' }}>
                          {t.form.openrouterKeyLabel}
                          <span style={{ marginLeft: '0.4rem', fontSize: '0.7rem', fontWeight: 800, color: 'var(--badge-error-text, #b91c1c)', background: 'var(--badge-error-bg, #fee2e2)', border: '1px solid var(--badge-error-border, #fca5a5)', borderRadius: '4px', padding: '0.1rem 0.45rem', letterSpacing: '0.05em' }}>{t.form.apiKeyRequired}</span>
                        </span>
                        <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
                          <a
                            href="https://openrouter.ai/settings/keys"
                            target="_blank"
                            rel="noopener noreferrer"
                            style={{ color: 'var(--module-accent-violet, var(--primary))', textDecoration: 'none', fontSize: '0.75rem', fontWeight: 600, transition: 'var(--transition-smooth)', display: 'inline-flex', alignItems: 'center', gap: '0.25rem' }}
                            className="action-link-btn"
                          >
                            <ExternalLink size={12} /> {t.form.openrouterGetFreeKey}
                          </a>
                        </div>
                      </label>
                      <HackerApiKeyInput
                        id="openrouter-key-input"
                        value={openRouterKey}
                        onChange={(val) => {
                          setOpenRouterKey(val);
                          localStorage.setItem('cheat_clip_openrouter_key', val);
                          if (val.trim()) setError(null);
                        }}
                        disabled={loading}
                        placeholder={t.form.openrouterKeyPlaceholder}
                        error={!openRouterKey.trim()}
                        revealLabel={t.form.revealKey}
                        maskLabel={t.form.maskKey}
                      />
                      {!openRouterKey.trim() && (
                        <span style={{ fontSize: '0.75rem', color: 'var(--module-error-text, #dc2626)', display: 'flex', alignItems: 'center', gap: '0.3rem', fontWeight: 600 }}>
                          <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><circle cx="12" cy="12" r="10" /><line x1="12" y1="8" x2="12" y2="12" /></svg>
                          {t.form.apiKeyErrorHint}
                        </span>
                      )}
                    </div>

                    {/* OpenRouter Model Selection */}
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <label style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                          {t.form.openrouterModelLabel}
                        </label>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          {loadingOpenRouterModels && (
                            <span style={{ fontSize: '0.72rem', color: 'var(--module-accent-violet, var(--primary))', animation: 'pulse 1.5s infinite ease-in-out' }}>
                              ⏳ {t.form.fetchingModels}
                            </span>
                          )}
                          <span
                            onClick={() => setIsCustomOpenRouterModel(!isCustomOpenRouterModel)}
                            style={{
                              cursor: 'pointer',
                              color: isCustomOpenRouterModel ? 'var(--module-accent-violet, var(--primary))' : 'var(--module-text-muted)',
                              fontSize: '0.72rem',
                              fontFamily: 'var(--font-mono)',
                              textDecoration: 'underline'
                            }}
                          >
                            {isCustomOpenRouterModel ? '[SELECT PRESET]' : '[CUSTOM ID]'}
                          </span>
                        </div>
                      </div>

                      {isCustomOpenRouterModel ? (
                        <input
                          type="text"
                          className="form-input"
                          placeholder="e.g. qwen/qwen-2.5-72b-instruct or deepseek/deepseek-r1"
                          value={customOpenRouterModel || openRouterModel}
                          onChange={(e) => {
                            const val = e.target.value.trim();
                            setCustomOpenRouterModel(val);
                            setOpenRouterModel(val);
                            localStorage.setItem('cheat_clip_openrouter_model', val);
                          }}
                          disabled={loading}
                          style={{ height: '42px', fontFamily: 'var(--font-mono)', fontSize: '0.85rem' }}
                        />
                      ) : (
                        <select
                          className="form-input"
                          value={openRouterModel}
                          onChange={(e) => {
                            setOpenRouterModel(e.target.value);
                            localStorage.setItem('cheat_clip_openrouter_model', e.target.value);
                          }}
                          disabled={loading}
                          style={{ padding: '0.6rem 1rem', fontSize: '0.875rem', height: '42px', cursor: 'pointer', appearance: 'auto', background: 'var(--bg-input, #ffffff)', border: '1px solid var(--border-input, #cbd5e1)', borderRadius: 'var(--radius-sm)', color: 'var(--text-primary)' }}
                        >
                          {openRouterModels.length > 0 ? (
                            openRouterModels.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.name || m.id} {m.recommended ? '[RECOMMENDED]' : ''}
                              </option>
                            ))
                          ) : (
                            <>
                              <option value="google/gemini-2.5-flash">Google: Gemini 2.5 Flash [RECOMMENDED]</option>
                              <option value="google/gemini-2.0-flash-001">Google: Gemini 2.0 Flash</option>
                              <option value="anthropic/claude-3.5-sonnet">Anthropic: Claude 3.5 Sonnet [RECOMMENDED]</option>
                              <option value="anthropic/claude-3.5-haiku">Anthropic: Claude 3.5 Haiku</option>
                              <option value="deepseek/deepseek-chat">DeepSeek: DeepSeek V3 [RECOMMENDED]</option>
                              <option value="meta-llama/llama-3.3-70b-instruct">Meta: Llama 3.3 70B Instruct</option>
                              <option value="openai/gpt-4o-mini">OpenAI: GPT-4o Mini</option>
                              <option value="openai/gpt-4o">OpenAI: GPT-4o</option>
                              <option value="qwen/qwen-2.5-72b-instruct">Qwen: Qwen 2.5 72B Instruct</option>
                              <option value="mistralai/mistral-large-2411">Mistral: Mistral Large 2</option>
                              <option value="google/gemini-2.5-pro">Google: Gemini 2.5 Pro</option>
                            </>
                          )}
                        </select>
                      )}
                      <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.4, marginTop: '0.2rem', display: 'flex', alignItems: 'flex-start', gap: '0.35rem' }}>
                        <svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor" style={{ flexShrink: 0, marginTop: '1px', opacity: 0.7 }}><path d="M8 1a7 7 0 1 1 0 14A7 7 0 0 1 8 1zm0 1.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11zM8 5a.75.75 0 1 1 0 1.5A.75.75 0 0 1 8 5zm-.75 2.5h1.5v4h-1.5v-4z"/></svg>
                        <span><strong>Same-Family Fallback:</strong> {t.form.openrouterResilienceDesc}</span>
                      </span>
                    </div>
                  </>
                )}

              </div>

              {/* Card 2: Clip Parameters & Focus (Uniform Solid Surface) */}
              <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem', padding: '1.25rem', borderRadius: 'var(--radius-lg)', background: 'var(--bg-module, #e8eef6)', border: '1.5px solid var(--module-border, #bcc8d7)', boxShadow: '0 4px 14px rgba(15, 23, 42, 0.06)' }}>
                <h3 style={{ fontSize: '0.9rem', color: 'var(--module-accent-secondary, var(--secondary))', fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.05em', display: 'flex', alignItems: 'center', gap: '0.4rem', marginBottom: '0.25rem' }}>
                  * {t.form.clipCustomizationTitle}
                </h3>

                {/* Preferred Duration Selector */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                  <label style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>{t.form.targetDuration}</label>
                  <div className="duration-selector" id="duration-selector-group">
                    {([
                      { value: '15s', label: t.form.dur15s },
                      { value: '30s', label: t.form.dur30s },
                      { value: '60s', label: t.form.dur60s },
                      { value: '90s', label: t.form.dur90s },
                      { value: '120s', label: t.form.dur120s },
                      { value: '180s', label: t.form.dur180s },
                      { value: 'auto', label: t.form.durAuto, isAuto: true },
                    ] as Array<{ value: DurationPreset; label: string; isAuto?: boolean }>).map((opt) => (
                      <button
                        key={opt.value}
                        type="button"
                        className={`duration-btn ${opt.isAuto ? 'duration-btn-auto ' : ''}${durationPref === opt.value ? 'active' : ''}`}
                        onClick={() => {
                          setDurationPref(opt.value);
                          localStorage.setItem('cheat_clip_duration_pref', opt.value);
                        }}
                        disabled={loading}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                  {durationPref === 'auto' && (
                    <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.3, marginTop: '0.1rem', display: 'flex', alignItems: 'flex-start', gap: '0.35rem' }}>
                      <svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor" style={{ flexShrink: 0, marginTop: '1px', opacity: 0.7 }}><path d="M8 1a7 7 0 1 1 0 14A7 7 0 0 1 8 1zm0 1.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11zM8 5a.75.75 0 1 1 0 1.5A.75.75 0 0 1 8 5zm-.75 2.5h1.5v4h-1.5v-4z"/></svg>
                      <span>{t.form.durAutoTip}</span>
                    </span>
                  )}
                </div>

                {apiProvider === 'manual' ? (
                  <div
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '0.65rem',
                      padding: '0.95rem',
                      borderRadius: 'var(--radius-md)',
                      background: 'var(--bg-surface-elevated, #ffffff)',
                      border: '1.5px solid var(--border-color, #cbd5e1)',
                    }}
                  >
                    <strong style={{ fontSize: '0.84rem', color: 'var(--module-text-primary)' }}>
                      {t.form.manualRightCardTitle}
                    </strong>
                    <p style={{ margin: 0, fontSize: '0.78rem', color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                      {t.form.manualRightCardDesc}
                    </p>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem', fontSize: '0.76rem', color: 'var(--module-text-secondary)', fontWeight: 600 }}>
                      <span>{t.form.manualStepHint1}</span>
                      <span>{t.form.manualStepHint2}</span>
                      <span>{t.form.manualStepHint3}</span>
                    </div>
                  </div>
                ) : (
                  <>
                {/* Focus Prompt Search Keyword */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
                  <label style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                    {t.form.findSpecificMoments} <span style={{ color: 'var(--module-text-muted)', fontSize: '0.75rem', fontWeight: 400 }}>{t.form.optional}</span>
                  </label>
                  <input
                    type="text"
                    className="form-input"
                    placeholder={t.form.promptPlaceholder}
                    value={customPrompt}
                    onChange={(e) => setCustomPrompt(e.target.value)}
                    disabled={loading}
                    style={{ height: '42px' }}
                  />
                </div>

                {/* Target Clip Count Selector & Slider */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', marginTop: '0.25rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <label style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                      {t.form.targetClipCount}
                    </label>
                    <span style={{
                      fontSize: '0.8rem',
                      fontWeight: 700,
                      color: 'var(--badge-violet-text, #5b21b6)',
                      background: 'var(--badge-violet-bg, #ede9fe)',
                      border: '1.5px solid var(--badge-violet-border, #c4b5fd)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '0.15rem 0.6rem'
                    }}>
                      {clipCountMode === 'auto' ? t.form.clipCountAutoBadge : t.form.approxClips(targetClipCount)}
                    </span>
                  </div>

                  {/* Auto vs Custom Count Option Buttons */}
                  <div className="duration-selector duration-selector-2" id="clip-count-mode-group">
                    <button
                      type="button"
                      className={`duration-btn ${clipCountMode === 'auto' ? 'active' : ''}`}
                      onClick={() => {
                        setClipCountMode('auto');
                        localStorage.setItem('cheat_clip_clip_count_mode', 'auto');
                      }}
                      disabled={loading}
                    >
                      {t.form.clipCountAuto}
                    </button>
                    <button
                      type="button"
                      className={`duration-btn ${clipCountMode === 'custom' ? 'active' : ''}`}
                      onClick={() => {
                        setClipCountMode('custom');
                        localStorage.setItem('cheat_clip_clip_count_mode', 'custom');
                      }}
                      disabled={loading}
                    >
                      {t.form.clipCountCustom}
                    </button>
                  </div>

                  {clipCountMode === 'custom' ? (
                    <>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginTop: '0.25rem' }}>
                        <span style={{ fontSize: '0.75rem', color: 'var(--module-text-muted)', width: '10px' }}>1</span>
                        <input
                          type="range"
                          min="1"
                          max="50"
                          value={targetClipCount}
                          onChange={(e) => {
                            const val = Number(e.target.value);
                            setTargetClipCount(val);
                            localStorage.setItem('cheat_clip_target_clip_count', String(val));
                          }}
                          disabled={loading}
                          style={{
                            flex: 1,
                            '--slider-progress': `${Math.max(0, Math.min(100, ((targetClipCount - 1) / (50 - 1)) * 100))}%`
                          } as React.CSSProperties}
                        />
                        <span style={{ fontSize: '0.75rem', color: 'var(--module-text-muted)', width: '20px', textAlign: 'right' }}>50</span>
                      </div>
                      <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.3, display: 'flex', alignItems: 'flex-start', gap: '0.35rem' }}>
                        <svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor" style={{ flexShrink: 0, marginTop: '1px', opacity: 0.7 }}><path d="M8 1a7 7 0 1 1 0 14A7 7 0 0 1 8 1zm0 1.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11zM8 5a.75.75 0 1 1 0 1.5A.75.75 0 0 1 8 5zm-.75 2.5h1.5v4h-1.5v-4z"/></svg>
                        <span>{t.form.clipCountTip(targetClipCount, targetClipCount <= 5 ? `${Math.max(1, targetClipCount - 1)}-${targetClipCount + 2}` : targetClipCount <= 10 ? `${Math.max(1, targetClipCount - 2)}-${targetClipCount + 3}` : `${targetClipCount - 5}-${targetClipCount + 5}`)}</span>
                      </span>
                    </>
                  ) : (
                    <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.3, marginTop: '0.1rem', display: 'flex', alignItems: 'flex-start', gap: '0.35rem' }}>
                      <svg width="11" height="11" viewBox="0 0 16 16" fill="currentColor" style={{ flexShrink: 0, marginTop: '1px', opacity: 0.7 }}><path d="M8 1a7 7 0 1 1 0 14A7 7 0 0 1 8 1zm0 1.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11zM8 5a.75.75 0 1 1 0 1.5A.75.75 0 0 1 8 5zm-.75 2.5h1.5v4h-1.5v-4z"/></svg>
                      <span>{t.form.clipCountAutoTip}</span>
                    </span>
                  )}
                </div>
                  </>
                )}
              </div>
            </div>

            {/* Subtitles Source Section */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', borderTop: '1px solid var(--border-color)', paddingTop: '1.25rem', marginTop: '0.5rem' }}>
              <label style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--text-secondary)' }}>{t.form.subtitlesSource}</label>
              <div style={{ display: 'flex', gap: '1.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.9rem', cursor: 'pointer' }}>
                  <input
                    type="radio"
                    name="subtitlesSource"
                    checked={subtitlesSource === 'youtube'}
                    onChange={() => setSubtitlesSource('youtube')}
                    style={{ accentColor: 'var(--primary)' }}
                    disabled={loading}
                  />
                  {sourceMode === 'youtube' ? t.form.autoFetchYoutube : t.form.autoTranscript}
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.9rem', cursor: 'pointer' }}>
                  <input
                    type="radio"
                    name="subtitlesSource"
                    checked={subtitlesSource === 'manual'}
                    onChange={() => setSubtitlesSource('manual')}
                    style={{ accentColor: 'var(--primary)' }}
                    disabled={loading}
                  />
                  {t.form.uploadCustomSubtitles}
                </label>

                {subtitlesSource === 'manual' && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                    <input
                      type="file"
                      accept=".srt,.txt"
                      id="manual-subtitle-file"
                      style={{ display: 'none' }}
                      disabled={loading}
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (!file) return;
                        setManualSubtitlesFileName(file.name);
                        const reader = new FileReader();
                        reader.onload = (evt) => {
                          const text = evt.target?.result as string;
                          setManualSubtitlesContent(text);
                          setToastMessage(t.form.subtitlesLoaded(file.name));
                          setTimeout(() => setToastMessage(null), 3000);
                        };
                        reader.readAsText(file);
                      }}
                    />
                    <label
                      htmlFor="manual-subtitle-file"
                      className="form-input"
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '0.5rem',
                        padding: '0.5rem 1rem',
                        cursor: 'pointer',
                        background: 'var(--bg-input, #ffffff)',
                        border: '1px solid var(--border-input, #cbd5e1)',
                        borderRadius: 'var(--radius-sm)',
                        fontSize: '0.85rem',
                        width: 'auto',
                        color: 'var(--text-primary)',
                        transition: 'var(--transition-smooth)'
                      }}
                    >
                      {t.form.chooseSrtTxt}
                    </label>
                    {manualSubtitlesFileName && (
                      <span style={{ fontSize: '0.85rem', color: 'var(--primary)', fontWeight: '500', display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
                        <svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" style={{ flexShrink: 0, opacity: 0.85 }}><path d="M4.5 3h-1A1.5 1.5 0 0 0 2 4.5v8A1.5 1.5 0 0 0 3.5 14h9a1.5 1.5 0 0 0 1.5-1.5v-8A1.5 1.5 0 0 0 12.5 3h-1v.5a.5.5 0 0 1-1 0V3h-4v.5a.5.5 0 0 1-1 0V3zm3 0V1.5a.5.5 0 0 0-1 0V3h1zm2 0h-1V1.5a.5.5 0 0 1 1 0V3zM5 3V1.5a.5.5 0 0 0-1 0V3h1z"/></svg>
                        {manualSubtitlesFileName}
                      </span>
                    )}
                  </div>
                )}
              </div>

              {subtitlesSource === 'youtube' && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem', marginTop: '0.25rem', padding: '0.85rem 1.1rem', background: 'var(--bg-module, #e8eef6)', border: '1.5px solid var(--module-border, #bcc8d7)', borderRadius: 'var(--radius-md)', boxShadow: '0 2px 8px rgba(0, 0, 0, 0.05)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '0.5rem' }}>
                    <label style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--module-text-secondary)', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" style={{ flexShrink: 0, opacity: 0.75 }}><circle cx="12" cy="12" r="10"/><path d="M2 12h20M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>
                      <span>{t.form.transcriptLanguage}</span>
                    </label>
                    <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)' }}>
                      {t.form.transcriptLanguageHint}
                    </span>
                  </div>
                  <div style={{ display: 'flex', gap: '0.65rem', flexWrap: 'wrap', width: '100%', maxWidth: '440px' }}>
                    <button
                      type="button"
                      className={`duration-btn ${transcriptLanguage === 'en' ? 'active' : ''}`}
                      onClick={() => {
                        setTranscriptLanguage('en');
                        localStorage.setItem('cheat_clip_transcript_language', 'en');
                      }}
                      disabled={loading}
                      style={{
                        flex: '1 1 140px',
                        padding: '0.6rem 0.9rem',
                        fontSize: '0.82rem',
                        fontWeight: 500,
                        whiteSpace: 'nowrap',
                        textAlign: 'center',
                        borderRadius: 'var(--radius-sm)'
                      }}
                    >
                      {t.form.langEnglish}
                    </button>
                    <button
                      type="button"
                      className={`duration-btn ${transcriptLanguage === 'id' ? 'active' : ''}`}
                      onClick={() => {
                        setTranscriptLanguage('id');
                        localStorage.setItem('cheat_clip_transcript_language', 'id');
                      }}
                      disabled={loading}
                      style={{
                        flex: '1 1 160px',
                        padding: '0.6rem 0.9rem',
                        fontSize: '0.82rem',
                        fontWeight: 500,
                        whiteSpace: 'nowrap',
                        textAlign: 'center',
                        borderRadius: 'var(--radius-sm)'
                      }}
                    >
                      {t.form.langIndonesian}
                    </button>
                  </div>
                </div>
              )}

              {subtitlesSource === 'youtube' && (
                <span style={{ fontSize: '0.8rem', color: 'var(--text-secondary)', opacity: 0.8, display: 'flex', alignItems: 'flex-start', gap: '0.4rem', marginTop: '0.15rem', lineHeight: '1.4' }}>
                  <svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" style={{ flexShrink: 0, marginTop: '2px', opacity: 0.7 }}><path d="M8 1a7 7 0 1 1 0 14A7 7 0 0 1 8 1zm0 1.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 0 0 0-11zM8 5a.75.75 0 1 1 0 1.5A.75.75 0 0 1 8 5zm-.75 2.5h1.5v4h-1.5v-4z"/></svg>
                  <span><strong>{t.form.subtitlesTipTitle}</strong> {t.form.subtitlesTipDesc} <a href="https://downsub.com/" target="_blank" rel="noopener noreferrer" style={{ color: 'var(--secondary)', textDecoration: 'underline', fontWeight: '500' }}>downsub.com</a> {t.form.andUploadOption}</span>
                </span>
              )}
            </div>

            {/* Custom Search Range Section */}
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', borderTop: '1px solid var(--border-color)', paddingTop: '1.25rem', marginTop: '0.5rem' }}>
              <label style={{ fontSize: '0.875rem', fontWeight: 600, color: 'var(--text-secondary)' }}>{t.form.analysisRange}</label>
              <div style={{ display: 'flex', gap: '1.5rem', flexWrap: 'wrap', alignItems: 'center' }}>
                <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.9rem', cursor: 'pointer' }}>
                  <input
                    type="radio"
                    name="rangeType"
                    checked={rangeType === 'entire'}
                    onChange={() => setRangeType('entire')}
                    style={{ accentColor: 'var(--primary)' }}
                    disabled={loading}
                  />
                  {t.form.entireVideo}
                </label>
                <label style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', fontSize: '0.9rem', cursor: 'pointer' }}>
                  <input
                    type="radio"
                    name="rangeType"
                    checked={rangeType === 'custom'}
                    onChange={() => setRangeType('custom')}
                    style={{ accentColor: 'var(--primary)' }}
                    disabled={loading}
                  />
                  {t.form.customRange}
                </label>

                {rangeType === 'custom' && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                    <input
                      type="text"
                      className="form-input"
                      placeholder={t.form.startPlaceholder}
                      value={customRangeStart}
                      onChange={(e) => setCustomRangeStart(e.target.value)}
                      style={{ width: '150px', padding: '0.5rem 0.75rem', fontSize: '0.875rem' }}
                      disabled={loading}
                    />
                    <span style={{ color: 'var(--text-muted)' }}>{t.form.to}</span>
                    <input
                      type="text"
                      className="form-input"
                      placeholder={t.form.endPlaceholder}
                      value={customRangeEnd}
                      onChange={(e) => setCustomRangeEnd(e.target.value)}
                      style={{ width: '150px', padding: '0.5rem 0.75rem', fontSize: '0.875rem' }}
                      disabled={loading}
                    />
                  </div>
                )}
              </div>
              {rangeType === 'custom' && (
                <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                  {t.form.rangeFormatHint}
                </span>
              )}
            </div>

            {/* Post-Analysis Workflow Rules & CPU Usage Preset */}
            <div style={{
              display: 'flex',
              flexDirection: 'column',
              gap: '1rem',
              borderTop: '1px solid var(--border-color)',
              paddingTop: '1.25rem',
              marginTop: '0.5rem'
            }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem' }}>
                <label style={{ fontSize: '0.875rem', fontWeight: 700, color: 'var(--module-accent-primary, var(--primary))', textTransform: 'uppercase', letterSpacing: '0.04em' }}>
                  * {t.form.workflowSectionTitle}
                </label>
                {(() => {
                  const fallbackTotalCores = Math.max(1, (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : 4);
                  const fallbackPct = cpuPreset === 'eco' ? 50 : cpuPreset === 'max' ? 100 : 80;
                  const fallbackThreads = cpuPreset === 'eco'
                    ? Math.max(1, Math.floor(fallbackTotalCores * 0.5))
                    : cpuPreset === 'max'
                    ? fallbackTotalCores
                    : Math.max(1, fallbackTotalCores >= 3 ? Math.min(fallbackTotalCores - 1, Math.floor(fallbackTotalCores * 0.8)) : 1);
                  const activeThreads = cpuPresetInfo?.effective_threads ?? fallbackThreads;
                  const activeTotalCores = cpuPresetInfo?.total_cores ?? fallbackTotalCores;
                  const activePct = cpuPresetInfo?.target_percent ?? fallbackPct;
                  return (
                    <span style={{
                      fontSize: '0.73rem',
                      fontWeight: 700,
                      color: 'var(--badge-violet-text, #5b21b6)',
                      background: 'var(--badge-violet-bg, #ede9fe)',
                      border: '1.5px solid var(--badge-violet-border, #c4b5fd)',
                      borderRadius: 'var(--radius-sm)',
                      padding: '0.18rem 0.6rem'
                    }}>
                      CPU: {activeThreads}/{activeTotalCores} Thread (~{activePct}%)
                    </span>
                  );
                })()}
              </div>

              <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1rem' }}>
                {/* Auto-Process After Analysis + Tracking Scope */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem', padding: '1rem 1.1rem', borderRadius: 'var(--radius-md)', background: 'var(--bg-module, #e8eef6)', border: '1.5px solid var(--module-border, #bcc8d7)' }}>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
                    <label style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                      {t.form.autoProcessLabel}
                    </label>
                    <div className="duration-selector duration-selector-2">
                      <button
                        type="button"
                        className={`duration-btn ${!autoProcessAfterAnalyze ? 'active' : ''}`}
                        onClick={() => {
                          setAutoProcessAfterAnalyze(false);
                          try { localStorage.setItem(AUTO_PROCESS_STORAGE_KEY, 'false'); } catch {}
                        }}
                        disabled={loading}
                      >
                        {t.form.autoProcessOff}
                      </button>
                      <button
                        type="button"
                        className={`duration-btn ${autoProcessAfterAnalyze ? 'active' : ''}`}
                        onClick={() => {
                          setAutoProcessAfterAnalyze(true);
                          try { localStorage.setItem(AUTO_PROCESS_STORAGE_KEY, 'true'); } catch {}
                        }}
                        disabled={loading}
                      >
                        {t.form.autoProcessOn}
                      </button>
                    </div>
                    <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.35 }}>
                      {autoProcessAfterAnalyze ? t.form.autoProcessDescOn : t.form.autoProcessDescOff}
                    </span>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem', borderTop: '1px solid var(--module-divider, rgba(0,0,0,0.08))', paddingTop: '0.75rem' }}>
                    <label style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                      {t.form.trackingScopeLabel}
                    </label>
                    <div className="duration-selector duration-selector-2">
                      <button
                        type="button"
                        className={`duration-btn ${trackingScope === 'single' ? 'active' : ''}`}
                        onClick={() => {
                          setTrackingScope('single');
                          try { localStorage.setItem(TRACKING_SCOPE_STORAGE_KEY, 'single'); } catch {}
                        }}
                        disabled={loading}
                      >
                        {t.form.trackingScopeSingle}
                      </button>
                      <button
                        type="button"
                        className={`duration-btn ${trackingScope === 'all' ? 'active' : ''}`}
                        onClick={() => {
                          setTrackingScope('all');
                          try { localStorage.setItem(TRACKING_SCOPE_STORAGE_KEY, 'all'); } catch {}
                        }}
                        disabled={loading}
                      >
                        {t.form.trackingScopeAll}
                      </button>
                    </div>
                    <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.35 }}>
                      {trackingScope === 'all' ? t.form.trackingScopeAllTip : t.form.trackingScopeSingleTip}
                    </span>
                  </div>
                </div>

                {/* Also Acoustic Sync + CPU Preset */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem', padding: '1rem 1.1rem', borderRadius: 'var(--radius-md)', background: 'var(--bg-module, #e8eef6)', border: '1.5px solid var(--module-border, #bcc8d7)' }}>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
                    <label style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                      {t.form.autoSyncAudioLabel}
                    </label>
                    <div className="duration-selector duration-selector-2">
                      <button
                        type="button"
                        className={`duration-btn ${!autoSyncAudioAfterTrack ? 'active' : ''}`}
                        onClick={() => {
                          setAutoSyncAudioAfterTrack(false);
                          try { localStorage.setItem(AUTO_SYNC_AUDIO_STORAGE_KEY, 'false'); } catch {}
                        }}
                        disabled={loading}
                      >
                        {t.form.autoSyncAudioOff}
                      </button>
                      <button
                        type="button"
                        className={`duration-btn ${autoSyncAudioAfterTrack ? 'active' : ''}`}
                        onClick={() => {
                          setAutoSyncAudioAfterTrack(true);
                          try { localStorage.setItem(AUTO_SYNC_AUDIO_STORAGE_KEY, 'true'); } catch {}
                        }}
                        disabled={loading}
                      >
                        {t.form.autoSyncAudioOn}
                      </button>
                    </div>
                    <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.35 }}>
                      {t.form.autoSyncAudioTip}
                    </span>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem', borderTop: '1px solid var(--module-divider, rgba(0,0,0,0.08))', paddingTop: '0.75rem' }}>
                    <label style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                      {t.form.cpuBudgetLabel}
                    </label>
                    <div className="duration-selector duration-selector-3">
                      <button
                        type="button"
                        className={`duration-btn ${cpuPreset === 'eco' ? 'active' : ''}`}
                        onClick={() => void handleSelectCpuPreset('eco')}
                      >
                        {t.form.cpuBudgetEco}
                      </button>
                      <button
                        type="button"
                        className={`duration-btn ${cpuPreset === 'balanced' ? 'active' : ''}`}
                        onClick={() => void handleSelectCpuPreset('balanced')}
                      >
                        {t.form.cpuBudgetBalanced}
                      </button>
                      <button
                        type="button"
                        className={`duration-btn ${cpuPreset === 'max' ? 'active' : ''}`}
                        onClick={() => void handleSelectCpuPreset('max')}
                      >
                        {t.form.cpuBudgetMax}
                      </button>
                    </div>
                    {(() => {
                      const fallbackTotalCores = Math.max(1, (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? navigator.hardwareConcurrency : 4);
                      const fallbackThreads = cpuPreset === 'eco'
                        ? Math.max(1, Math.floor(fallbackTotalCores * 0.5))
                        : cpuPreset === 'max'
                        ? fallbackTotalCores
                        : Math.max(1, fallbackTotalCores >= 3 ? Math.min(fallbackTotalCores - 1, Math.floor(fallbackTotalCores * 0.8)) : 1);
                      return (
                        <span style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', lineHeight: 1.35 }}>
                          {t.form.cpuBudgetTip(
                            cpuPreset,
                            cpuPresetInfo?.effective_threads ?? fallbackThreads,
                            cpuPresetInfo?.total_cores ?? fallbackTotalCores
                          )}
                        </span>
                      );
                    })()}
                  </div>
                </div>
              </div>
            </div>
          </form>
        </section>



        {/* Error state */}
        {error && (() => {
          const errorLower = error.toLowerCase();
          const isSubtitleError =
            errorLower.includes('subtitle') || errorLower.includes('transcript');
          const isApiOrProviderError =
            errorLower.includes('api key') ||
            errorLower.includes('quota') ||
            errorLower.includes('flash model') ||
            errorLower.includes('aistudio') ||
            errorLower.includes('rate limit') ||
            errorLower.includes('high demand') ||
            errorLower.includes('overloaded') ||
            errorLower.includes('openrouter') ||
            errorLower.includes('resource exhausted');
          const isValidationMissingError =
            errorLower.includes('wajib') ||
            errorLower.includes('is required') ||
            errorLower.includes('please choose') ||
            errorLower.includes('silakan pilih') ||
            errorLower.includes('valid google drive') ||
            errorLower.includes('invalid start') ||
            errorLower.includes('invalid end') ||
            errorLower.includes('format waktu') ||
            errorLower.includes('start time must') ||
            errorLower.includes('waktu mulai');

          const handleFocusApiKeyInput = () => {
            const needsTabSwitch = workflowTab !== 'source';
            if (needsTabSwitch) {
              setWorkflowTab('source');
            }
            const targetInputId =
              apiProvider === 'openrouter' ? 'openrouter-key-input' : 'gemini-key-input';
            window.setTimeout(() => {
              const keyInput = document.getElementById(targetInputId) as HTMLInputElement | null;
              if (keyInput) {
                keyInput.scrollIntoView({ behavior: 'smooth', block: 'center' });
                keyInput.focus();
                keyInput.select();
              }
            }, needsTabSwitch ? 60 : 0);
          };

          return (
            <section className="glass-panel" style={{ borderColor: 'var(--badge-error-border, #ef4444)', background: 'var(--badge-error-soft-bg, #fef2f2)', boxShadow: '0 4px 12px rgba(239, 68, 68, 0.08)', borderRadius: 'var(--radius-lg)' }}>
              <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'flex-start' }}>
                <span style={{ display: 'flex', color: 'var(--badge-error-text, #dc2626)', lineHeight: 1, marginTop: '2px' }}>
                  <AlertTriangle size={24} />
                </span>
                <div style={{ flex: 1 }}>
                  <h4 style={{ color: 'var(--badge-error-text, #dc2626)', margin: 0, fontSize: '1.05rem', fontWeight: 800, letterSpacing: '0.02em' }}>{t.errors.analysisFailed}</h4>
                  {isSubtitleError ? (
                    <>
                      <div style={{
                        fontSize: '0.825rem',
                        color: 'var(--badge-error-text, #991b1b)',
                        marginTop: '0.5rem',
                        lineHeight: '1.6',
                        whiteSpace: 'pre-wrap',
                        background: 'var(--bg-input, #ffffff)',
                        padding: '0.75rem 1rem',
                        borderRadius: 'var(--radius-sm)',
                        border: '1px solid var(--badge-error-soft-border, #fecaca)',
                        fontFamily: 'monospace',
                        maxHeight: '260px',
                        overflowY: 'auto'
                      }}>
                        {error}
                      </div>
                      <div style={{ marginTop: '0.85rem', display: 'flex', flexWrap: 'wrap', gap: '0.65rem', alignItems: 'center' }}>
                        <button
                          type="button"
                          className="error-action-btn is-retry"
                          onClick={() => handleAnalyze()}
                          disabled={loading}
                        >
                          <RefreshCw size={14} className={loading ? "spinner-icon" : ""} />
                          {t.errors.tryAgain}
                        </button>
                        <button
                          type="button"
                          className="error-action-btn is-source-back"
                          onClick={() => {
                            const needsTabSwitch = workflowTab !== 'source';
                            if (needsTabSwitch) {
                              setWorkflowTab('source');
                            }
                            setSubtitlesSource('manual');
                            window.setTimeout(() => {
                              const fileInput = document.getElementById('manual-subtitle-file');
                              if (fileInput) fileInput.click();
                            }, needsTabSwitch ? 60 : 0);
                          }}
                        >
                          <Upload size={14} />
                          {t.form.uploadCustomSubtitles}
                        </button>
                        {workflowTab !== 'source' && (
                          <button
                            type="button"
                            className="error-action-btn is-source-back"
                            onClick={() => setWorkflowTab('source')}
                          >
                            <FileVideo size={14} />
                            {t.errors.backToSourceAction}
                          </button>
                        )}
                      </div>
                      <div style={{ marginTop: '0.75rem', padding: '0.6rem 0.85rem', background: 'var(--badge-warning-bg, #fffbeb)', borderRadius: 'var(--radius-sm)', border: '1.5px solid var(--badge-warning-border, #fcd34d)', fontSize: '0.8rem', color: 'var(--badge-warning-text, #92400e)', lineHeight: '1.5' }}>
                        <strong>Tip:</strong> {t.errors.noSubtitlesTip}
                      </div>
                    </>
                  ) : (
                    <>
                      <p style={{ fontSize: '0.875rem', color: 'var(--badge-error-text, #991b1b)', marginTop: '0.35rem', lineHeight: '1.5', whiteSpace: 'pre-wrap' }}>{error}</p>
                      {(isApiOrProviderError || !isValidationMissingError || workflowTab !== 'source') && (
                        <div style={{ marginTop: '0.85rem', display: 'flex', flexWrap: 'wrap', gap: '0.65rem', alignItems: 'center' }}>
                          {!isValidationMissingError && (
                            <button
                              type="button"
                              className="error-action-btn is-retry"
                              onClick={() => handleAnalyze()}
                              disabled={loading}
                            >
                              <RefreshCw size={14} className={loading ? "spinner-icon" : ""} />
                              {t.errors.tryAgain}
                            </button>
                          )}
                          {isApiOrProviderError && (
                            <>
                              <button
                                type="button"
                                className="error-action-btn is-key-fix"
                                onClick={handleFocusApiKeyInput}
                              >
                                <ExternalLink size={13} />
                                {t.errors.changeApiKeyAction}
                              </button>
                              <button
                                type="button"
                                className="error-action-btn is-retry"
                                style={{ background: '#16a34a', borderColor: '#15803d', color: '#ffffff' }}
                                onClick={() => handleAnalyze(undefined, 'manual')}
                                disabled={loading}
                              >
                                <Scissors size={13} />
                                {t.form.providerManual}
                              </button>
                              <a
                                href={
                                  apiProvider === 'openrouter'
                                    ? 'https://openrouter.ai/settings/keys'
                                    : 'https://aistudio.google.com/app/apikey'
                                }
                                target="_blank"
                                rel="noreferrer"
                                style={{
                                  color: 'var(--primary)',
                                  fontSize: '0.8rem',
                                  textDecoration: 'underline',
                                  fontWeight: 600,
                                  display: 'inline-flex',
                                  alignItems: 'center',
                                  gap: '0.25rem'
                                }}
                              >
                                <ExternalLink size={12} />
                                {apiProvider === 'openrouter'
                                  ? t.errors.openrouterKeyLink
                                  : t.errors.getNewKeyLink}
                              </a>
                            </>
                          )}
                          {workflowTab !== 'source' && (
                            <button
                              type="button"
                              className="error-action-btn is-source-back"
                              onClick={() => setWorkflowTab('source')}
                            >
                              <FileVideo size={14} />
                              {t.errors.backToSourceAction}
                            </button>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            </section>
          );
        })()}

        {/* Dedicated Standalone HISTORY CLIPS SECTION */}
        {workflowTab === 'history' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem', width: '100%' }}>
            {history.length > 0 ? (
              <section
                className="history-highlight-panel"
                aria-label="Previously analyzed clips"
                style={{ marginTop: 0, marginBottom: 0, borderRadius: 'var(--radius-lg)' }}
              >
                {/* Header Row */}
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '1rem' }}>
                  <div
                    style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', cursor: 'pointer', userSelect: 'none' }}
                    onClick={() => setShowHistory(h => !h)}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', width: '36px', height: '36px', borderRadius: 'var(--radius-sm)', background: 'var(--badge-violet-bg, #ede9fe)', border: '1.5px solid var(--badge-violet-border, #c4b5fd)', color: 'var(--badge-violet-text, #5b21b6)' }}>
                      <Clock size={18} />
                    </div>
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <h3 style={{ margin: 0, fontSize: '1rem', fontWeight: 600, color: 'var(--module-text-primary)' }}>
                          {t.form.previouslyAnalyzed}
                        </h3>
                        <span style={{
                          background: 'var(--badge-violet-bg, #ede9fe)',
                          color: 'var(--badge-violet-text, #5b21b6)',
                          fontSize: '0.75rem',
                          fontWeight: 700,
                          padding: '0.15rem 0.65rem',
                          borderRadius: 'var(--radius-full)',
                          border: '1.5px solid var(--badge-violet-border, #c4b5fd)'
                        }}>
                          {history.length}
                        </span>
                      </div>
                      <p style={{ margin: '0.2rem 0 0 0', fontSize: '0.76rem', color: 'var(--module-text-muted)' }}>
                        {t.form.historySubtitle}
                      </p>
                    </div>
                  </div>

                  {/* Actions: Search bar, Clear All, Collapse Toggle */}
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
                    {/* Search Bar */}
                    <div style={{ position: 'relative', display: 'flex', alignItems: 'center' }}>
                      <span style={{ position: 'absolute', left: '0.75rem', fontSize: '0.85rem', color: 'var(--text-muted)', pointerEvents: 'none' }}>
                        🔍
                      </span>
                      <input
                        type="text"
                        className="history-search-input"
                        placeholder={t.form.searchHistoryPlaceholder}
                        value={historySearchQuery}
                        onChange={(e) => setHistorySearchQuery(e.target.value)}
                        style={{ paddingRight: historySearchQuery ? '2rem' : '0.85rem', borderRadius: 'var(--radius-sm)', fontWeight: 400 }}
                      />
                      {historySearchQuery && (
                        <button
                          type="button"
                          onClick={() => setHistorySearchQuery('')}
                          style={{
                            position: 'absolute',
                            right: '0.6rem',
                            background: 'none',
                            border: 'none',
                            color: 'var(--text-muted)',
                            cursor: 'pointer',
                            fontSize: '0.85rem',
                            padding: 0
                          }}
                          title={t.form.clearSearch}
                        >
                          ✕
                        </button>
                      )}
                    </div>

                    {/* Clear all with confirmation */}
                    {confirmClearAll ? (
                      <div style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '0.45rem',
                        background: 'var(--badge-error-soft-bg, #fef2f2)',
                        padding: '0.25rem 0.55rem',
                        borderRadius: 'var(--radius-sm)',
                        border: '1px solid var(--badge-error-soft-border, #fecaca)',
                        animation: 'fadeIn 0.2s ease'
                      }}>
                        <span style={{ fontSize: '0.74rem', color: 'var(--badge-error-text, #dc2626)', fontWeight: 700, display: 'inline-flex', alignItems: 'center', gap: '0.25rem' }}>
                          <AlertTriangle size={13} color="var(--badge-error-text, #dc2626)" />
                          {t.form.areYouSure}
                        </span>
                        <button
                          type="button"
                          onClick={() => {
                            clearAllHistory();
                            setConfirmClearAll(false);
                          }}
                          style={{
                            fontSize: '0.74rem',
                            color: '#fff',
                            background: '#dc2626',
                            border: '1px solid #dc2626',
                            borderRadius: 'var(--radius-sm)',
                            padding: '0.25rem 0.55rem',
                            cursor: 'pointer',
                            fontWeight: 700,
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '0.25rem'
                          }}
                        >
                          <Check size={12} /> {t.form.confirmClear}
                        </button>
                        <button
                          type="button"
                          onClick={() => setConfirmClearAll(false)}
                          style={{
                            fontSize: '0.74rem',
                            color: 'var(--text-secondary)',
                            background: 'var(--bg-item, #ffffff)',
                            border: '1px solid var(--border-color, #cbd5e1)',
                            borderRadius: 'var(--radius-sm)',
                            padding: '0.25rem 0.45rem',
                            cursor: 'pointer',
                            fontWeight: 500,
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '0.25rem'
                          }}
                        >
                          <X size={12} /> {t.form.cancel}
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        onClick={() => setConfirmClearAll(true)}
                        style={{
                          fontSize: '0.75rem',
                          color: 'var(--badge-error-text, #e11d48)',
                          background: 'var(--badge-error-soft-bg, #fff1f2)',
                          border: '1px solid var(--badge-error-soft-border, #fecdd3)',
                          borderRadius: 'var(--radius-sm)',
                          padding: '0.45rem 0.75rem',
                          cursor: 'pointer',
                          fontWeight: 700,
                          transition: 'all 0.2s ease',
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '0.35rem'
                        }}
                      >
                        <Trash2 size={13} />
                        {t.form.clearAll}
                      </button>
                    )}

                    {/* Toggle button */}
                    <button
                      type="button"
                      onClick={() => setShowHistory(h => !h)}
                      style={{
                        background: 'var(--bg-item, #ffffff)',
                        border: '1px solid var(--border-color, #cbd5e1)',
                        color: 'var(--text-secondary)',
                        borderRadius: 'var(--radius-sm)',
                        padding: '0.45rem 0.7rem',
                        cursor: 'pointer',
                        fontSize: '0.8rem',
                        fontWeight: 600,
                        display: 'inline-flex',
                        alignItems: 'center',
                        justifyContent: 'center'
                      }}
                      title={showHistory ? "Minimize" : "Expand"}
                    >
                      {showHistory ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                    </button>
                  </div>
                </div>

                {/* Expanded content */}
                {showHistory && (
                  <div style={{ marginTop: '1.25rem' }}>
                    {historySearchQuery.trim() && (
                      <div style={{ fontSize: '0.78rem', color: 'var(--module-text-muted)', marginBottom: '0.75rem', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span>{t.form.showingHistoryCount(filteredHistory.length, history.length)}</span>
                        <button
                          type="button"
                          onClick={() => setHistorySearchQuery('')}
                          style={{ background: 'none', border: 'none', color: 'var(--module-accent-violet, var(--primary))', cursor: 'pointer', fontSize: '0.78rem', textDecoration: 'underline' }}
                        >
                          {t.form.clearSearch}
                        </button>
                      </div>
                    )}

                    {filteredHistory.length === 0 ? (
                      <div style={{
                        padding: '2rem 1rem',
                        textAlign: 'center',
                        background: 'var(--bg-surface-subtle, #f8fafc)',
                        borderRadius: 'var(--radius-md)',
                        border: '1px dashed var(--border-color, #cbd5e1)'
                      }}>
                        <span style={{ fontSize: '1.75rem', display: 'block', marginBottom: '0.5rem', color: 'var(--primary)' }}>📋</span>
                        <p style={{ margin: 0, fontSize: '0.875rem', color: 'var(--text-secondary)' }}>
                          {t.form.noHistoryMatch}
                        </p>
                        {historySearchQuery && (
                          <button
                            type="button"
                            onClick={() => setHistorySearchQuery('')}
                            style={{
                              marginTop: '0.75rem',
                              fontSize: '0.78rem',
                              background: 'var(--badge-violet-bg, #ede9fe)',
                              border: '1.5px solid var(--badge-violet-border, #c4b5fd)',
                              color: 'var(--badge-violet-text, #5b21b6)',
                              fontWeight: 700,
                              borderRadius: 'var(--radius-sm)',
                              padding: '0.35rem 0.8rem',
                              cursor: 'pointer'
                            }}
                          >
                            {t.form.clearSearch}
                          </button>
                        )}
                      </div>
                    ) : (
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.65rem', maxHeight: '420px', overflowY: 'auto', paddingRight: '0.35rem' }}>
                        {filteredHistory.map((entry) => {
                          const q = historySearchQuery.trim().toLowerCase();
                          const matchedClip = q ? entry.clip_titles?.find(t => t.toLowerCase().includes(q)) : null;
                          const matchedQuote = (!matchedClip && q) ? entry.key_quotes?.find(k => k.toLowerCase().includes(q)) : null;

                          return (
                            <div
                              key={`${entry.video_id}_${entry.duration_pref}_${entry.range_suffix || ''}`}
                              className="history-entry-card"
                              onClick={() => loadFromHistory(entry)}
                            >
                              {/* Thumbnail with overlay duration badge */}
                              <div style={{ position: 'relative', flexShrink: 0 }}>
                                <img
                                  src={entry.thumbnail}
                                  alt=""
                                  onError={(e) => {
                                    (e.target as HTMLImageElement).src = 'data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" width="84" height="48" viewBox="0 0 84 48"><rect width="84" height="48" fill="%23f1f5f9"/><polygon points="36,18 52,24 36,30" fill="%23833ab4"/></svg>';
                                  }}
                                  style={{ width: '84px', height: '48px', objectFit: 'cover', borderRadius: '6px', background: 'var(--bg-control, #f1f5f9)', display: 'block' }}
                                />
                                <span style={{
                                  position: 'absolute',
                                  bottom: '3px',
                                  right: '3px',
                                  background: 'rgba(0, 0, 0, 0.75)',
                                  color: '#fff',
                                  fontSize: '0.65rem',
                                  fontWeight: 700,
                                  padding: '0.1rem 0.35rem',
                                  borderRadius: '4px',
                                  lineHeight: 1
                                }}>
                                  {entry.duration_pref === 'auto' ? 'Auto' : entry.duration_pref === 'manual' ? 'Manual' : entry.duration_pref}
                                </span>
                              </div>

                              {/* Title and details */}
                              <div style={{ flex: 1, minWidth: 0 }}>
                                <div style={{
                                  fontSize: '0.88rem',
                                  fontWeight: 600,
                                  color: 'var(--text-primary)',
                                  whiteSpace: 'nowrap',
                                  overflow: 'hidden',
                                  textOverflow: 'ellipsis'
                                }}>
                                  {entry.title}
                                </div>
                                <div style={{ display: 'flex', gap: '0.65rem', marginTop: '0.25rem', fontSize: '0.74rem', color: 'var(--text-muted)', flexWrap: 'wrap', alignItems: 'center' }}>
                                  <span style={{ color: 'var(--primary)', fontWeight: 600 }}>{t.form.clipsCountMeta(entry.clip_count)}</span>
                                  <span>•</span>
                                  <span> {entry.duration_pref === 'auto' ? 'Auto' : entry.duration_pref === 'manual' ? 'Manual' : entry.duration_pref}</span>
                                  <span>•</span>
                                  <span> {formatRelativeTime(entry.analyzed_at)}</span>
                                  <span>•</span>
                                  {entry.source_type === 'gdrive' ? (
                                    <a
                                      href={entry.url}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      onClick={(e) => e.stopPropagation()}
                                      style={{ color: 'var(--badge-success-text, #059669)', textDecoration: 'none', opacity: 0.9, fontWeight: 600 }}
                                    >
                                      -&gt; Google Drive
                                    </a>
                                  ) : entry.source_type === 'upload' ? (
                                    <span style={{ color: 'var(--badge-info-text, #0284c7)', opacity: 0.9, fontWeight: 600 }}>
                                      [+] Local Video
                                    </span>
                                  ) : (
                                    <a
                                      href={entry.url}
                                      target="_blank"
                                      rel="noopener noreferrer"
                                      onClick={(e) => e.stopPropagation()}
                                      style={{ color: 'var(--badge-error-text, #dc2626)', textDecoration: 'none', opacity: 0.9, fontWeight: 600 }}
                                    >
                                      -&gt; YouTube
                                    </a>
                                  )}
                                </div>

                                {/* Matched clip/quote search preview */}
                                {matchedClip && (
                                  <div style={{ fontSize: '0.72rem', color: 'var(--primary)', marginTop: '0.25rem', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                                    <span style={{ fontWeight: 600 }}>* {t.form.matchedClipLabel}:</span>
                                    <span style={{ fontStyle: 'italic', textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap' }}>"{matchedClip}"</span>
                                  </div>
                                )}
                                {matchedQuote && (
                                  <div style={{ fontSize: '0.72rem', color: 'var(--badge-info-text, #0284c7)', marginTop: '0.25rem', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                                    <span style={{ fontWeight: 600 }}>// {t.form.matchedQuoteLabel}:</span>
                                    <span style={{ fontStyle: 'italic', textOverflow: 'ellipsis', overflow: 'hidden', whiteSpace: 'nowrap' }}>"{matchedQuote}"</span>
                                  </div>
                                )}
                              </div>

                              {/* Action buttons */}
                              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexShrink: 0 }}>
                                <button
                                  type="button"
                                  onClick={(e) => { e.stopPropagation(); loadFromHistory(entry); }}
                                  style={{
                                    background: '#7c3aed',
                                    border: '1.5px solid #6d28d9',
                                    color: '#ffffff',
                                    borderRadius: 'var(--radius-sm)',
                                    padding: '0.42rem 0.85rem',
                                    fontSize: '0.78rem',
                                    fontWeight: 800,
                                    cursor: 'pointer',
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    gap: '0.35rem',
                                    boxShadow: '0 2px 8px rgba(124, 58, 237, 0.35)',
                                    transition: 'all 0.15s ease'
                                  }}
                                >
                                  <Play size={12} fill="#ffffff" stroke="#ffffff" />
                                  {t.form.loadVideo}
                                </button>
                                <button
                                  type="button"
                                  onClick={(e) => deleteHistoryEntry(entry, e)}
                                  style={{
                                    background: 'var(--badge-error-soft-bg, #fff1f2)',
                                    border: '1px solid var(--badge-error-soft-border, #fecdd3)',
                                    color: 'var(--badge-error-text, #e11d48)',
                                    borderRadius: 'var(--radius-sm)',
                                    padding: '0.42rem 0.65rem',
                                    cursor: 'pointer',
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    justifyContent: 'center',
                                    transition: 'all 0.15s ease'
                                  }}
                                  title={t.form.removeFromHistory}
                                >
                                  <Trash2 size={13} />
                                </button>
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </section>
            ) : (
              <section className="glass-panel" style={{ padding: '3.5rem 1.5rem', textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1rem', width: '100%' }}>
                <div style={{ width: '56px', height: '56px', borderRadius: '50%', background: 'var(--badge-violet-bg, #ede9fe)', border: '1.5px solid var(--badge-violet-border, #c4b5fd)', color: 'var(--badge-violet-text, #5b21b6)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  <Clock size={28} />
                </div>
                <div>
                  <h3 style={{ fontSize: '1.2rem', fontWeight: 600, color: 'var(--text-primary)', marginBottom: '0.4rem' }}>
                    {t.emptyStates.noHistoryTitle}
                  </h3>
                  <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', maxWidth: '440px', margin: '0 auto' }}>
                    {t.emptyStates.noHistoryDesc}
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => setWorkflowTab('source')}
                  style={{ marginTop: '0.5rem' }}
                >
                  <FileVideo size={16} />
                  <span>{t.emptyStates.startAnalysisBtn}</span>
                </button>
              </section>
            )}
          </div>
        )}

        {/* Tab 02: RECOMMENDED CLIPS SECTION */}
        {workflowTab === 'clips' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem', width: '100%' }}>

            {/* Empty state only when genuinely idle (never during active analysis or error) */}
            {!loading && !result && !error && (
              <section className="glass-panel" style={{ padding: '3.5rem 1.5rem', textAlign: 'center', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1rem', width: '100%' }}>
                <div style={{ width: '56px', height: '56px', borderRadius: '50%', background: 'var(--badge-violet-bg, #ede9fe)', border: '1.5px solid var(--badge-violet-border, #c4b5fd)', color: 'var(--badge-violet-text, #5b21b6)', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  <Film size={28} />
                </div>
                <div>
                  <h3 style={{ fontSize: '1.2rem', fontWeight: 600, color: 'var(--text-primary)', marginBottom: '0.4rem' }}>
                    {t.emptyStates.noClipsTitle}
                  </h3>
                  <p style={{ fontSize: '0.85rem', color: 'var(--text-muted)', maxWidth: '460px', margin: '0 auto', lineHeight: 1.5 }}>
                    {t.emptyStates.noClipsDesc}
                  </p>
                </div>
                <div style={{ display: 'flex', gap: '0.75rem', marginTop: '0.5rem', flexWrap: 'wrap', justifyContent: 'center' }}>
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => setWorkflowTab('source')}
                  >
                    <FileVideo size={16} />
                    <span>{t.emptyStates.goToSourceBtn}</span>
                  </button>
                  {history.length > 0 && (
                    <button
                      type="button"
                      className="btn btn-secondary"
                      onClick={() => setWorkflowTab('history')}
                    >
                      <Clock size={16} />
                      <span>{t.emptyStates.historyClipsBtn(history.length)}</span>
                    </button>
                  )}
                </div>
              </section>
            )}

            {/* Decoding Video / Analyzing Progress Section */}
            {loading && (
              <section
                ref={loadingSectionRef}
                id="loading-progress-section"
                className="glass-panel"
                style={{
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '1.5rem',
                  alignItems: 'center',
                  padding: '2rem 1.75rem',
                  scrollMarginTop: '2.5rem'
                }}
              >
                <div style={{ width: '100%', maxWidth: '620px' }}>
                  <div style={{ textAlign: 'center', marginBottom: '1.75rem' }}>
                    <h3 style={{ marginBottom: '0.4rem', fontSize: '1.4rem' }} className="text-gradient">
                      {apiProvider === 'manual' ? t.loading.manualDecodingTitle : t.loading.decodingEngagement}
                    </h3>
                    <p style={{ fontSize: '0.82rem', color: 'var(--text-muted)', margin: 0 }}>
                      {apiProvider === 'manual' ? t.loading.manualDecodingSubtitle : t.loading.decodingSubtitle}
                    </p>
                  </div>

                  {/* Master Progress Bar */}
                  <div style={{ marginBottom: '2rem', padding: '0.85rem 1rem', background: 'var(--bg-surface-elevated, #ffffff)', borderRadius: 'var(--radius-md)', border: '1px solid var(--border-muted, #e2e8f0)', boxShadow: 'var(--shadow-sm)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.45rem' }}>
                      <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                        {t.loading.pipelineCompletion}
                      </span>
                      <span style={{ fontSize: '0.88rem', fontWeight: 700, color: 'var(--primary)', fontVariantNumeric: 'tabular-nums' }}>
                        {overallProgress}%
                      </span>
                    </div>
                    <div style={{ height: '7px', background: 'var(--bg-control, #f1f5f9)', borderRadius: 'var(--radius-full)', overflow: 'hidden' }}>
                      <div
                        style={{
                          height: '100%',
                          background: 'linear-gradient(90deg, var(--primary) 0%, var(--secondary) 100%)',
                          width: `${overallProgress}%`,
                          borderRadius: 'var(--radius-full)',
                          transition: 'width 0.4s ease'
                        }}
                      />
                    </div>
                  </div>

                  {/* Stepper with Individual Progress Bars */}
                  <div className="stepper-container">
                    {/* Step 1 */}
                    <div className={`step-item ${currentStep === 1 ? 'active' : currentStep > 1 ? 'completed' : ''}`}>
                      <div className="step-circle">{currentStep > 1 ? '✓' : '1'}</div>
                      <div className="step-content">
                        <div className="step-header-row">
                          <span className="step-label">{t.loading.step1Label}</span>
                          <span className="step-percentage">
                            {currentStep > 1 ? '100%' : `${stepProgress[1] || 0}%`}
                          </span>
                        </div>
                        <div className="step-mini-bar-track">
                          <div
                            className="step-mini-bar-fill"
                            style={{ width: `${currentStep > 1 ? 100 : (stepProgress[1] || 0)}%` }}
                          />
                        </div>
                        {currentStep === 1 && (
                          <span className="step-subtext">{t.loading.step1Subtext}</span>
                        )}
                      </div>
                    </div>

                    {/* Step 2 */}
                    <div className={`step-item ${currentStep === 2 ? 'active' : currentStep > 2 ? 'completed' : ''}`}>
                      <div className="step-circle">{currentStep > 2 ? '✓' : '2'}</div>
                      <div className="step-content">
                        <div className="step-header-row">
                          <span className="step-label">{t.loading.step2Label}</span>
                          <span className="step-percentage">
                            {currentStep > 2 ? '100%' : currentStep === 2 ? `${stepProgress[2] || 0}%` : '0%'}
                          </span>
                        </div>
                        <div className="step-mini-bar-track">
                          <div
                            className="step-mini-bar-fill"
                            style={{ width: `${currentStep > 2 ? 100 : currentStep === 2 ? (stepProgress[2] || 0) : 0}%` }}
                          />
                        </div>
                        {currentStep === 2 && (
                          <span className="step-subtext">{t.loading.step2Subtext}</span>
                        )}
                      </div>
                    </div>

                    {/* Step 3 */}
                    <div className={`step-item ${currentStep === 3 ? 'active' : currentStep > 3 ? 'completed' : ''}`}>
                      <div className="step-circle">{currentStep > 3 ? '✓' : '3'}</div>
                      <div className="step-content">
                        <div className="step-header-row">
                          <span className="step-label">{t.loading.step3Label}</span>
                          <span className="step-percentage">
                            {currentStep > 3 ? '100%' : currentStep === 3 ? `${stepProgress[3] || 0}%` : '0%'}
                          </span>
                        </div>
                        <div className="step-mini-bar-track">
                          <div
                            className="step-mini-bar-fill"
                            style={{ width: `${currentStep > 3 ? 100 : currentStep === 3 ? (stepProgress[3] || 0) : 0}%` }}
                          />
                        </div>
                        {currentStep === 3 && (
                          <div style={{ marginTop: '0.45rem', display: 'flex', flexDirection: 'column', gap: '0.35rem' }}>
                            <div style={{
                              display: 'inline-flex',
                              alignItems: 'center',
                              gap: '0.4rem',
                              padding: '0.2rem 0.6rem',
                              background: 'rgba(59, 130, 246, 0.12)',
                              border: '1px solid rgba(59, 130, 246, 0.25)',
                              borderRadius: 'var(--radius-sm)',
                              fontSize: '0.75rem',
                              color: '#2563eb',
                              fontWeight: 600,
                              width: 'fit-content'
                            }}>
                              <span className="spinner-icon" style={{ fontSize: '0.75rem' }}>[~]</span>
                              <span>{aiStage || t.loading.step3Label}</span>
                            </div>
                            <span className="step-subtext" style={{ color: 'var(--text-secondary)', lineHeight: 1.4 }}>
                              {aiDetail || loadingDetails || t.loading.step3Subtext}
                            </span>
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Step 4 */}
                    <div className={`step-item ${currentStep === 4 ? 'active' : ''}`}>
                      <div className="step-circle">{currentStep > 4 ? '✓' : '4'}</div>
                      <div className="step-content">
                        <div className="step-header-row">
                          <span className="step-label">
                            {apiProvider === 'manual' ? t.loading.manualStep4Label : t.loading.step4Label}
                          </span>
                          <span className="step-percentage">
                            {currentStep === 4 ? `${stepProgress[4] || 0}%` : '0%'}
                          </span>
                        </div>
                        <div className="step-mini-bar-track">
                          <div
                            className="step-mini-bar-fill"
                            style={{ width: `${currentStep === 4 ? (stepProgress[4] || 0) : 0}%` }}
                          />
                        </div>

                        {currentStep === 4 && (
                          <div className="ai-activity-card">
                            <div className="ai-activity-topbar">
                              <div className="ai-engine-badge">
                                <span style={{ fontSize: '0.85rem' }}>*</span>
                                <span>{apiProvider === 'manual' ? t.manual.builderTitle : t.loading.aiEngineBadge}</span>
                                {activeProcessingModel && (
                                  <span style={{ opacity: 0.85, fontWeight: 500 }}>
                                    ({activeProcessingModel}{activeProcessingKeySlot && validGeminiKeys.length > 1 ? ` · Key #${activeProcessingKeySlot}` : ''})
                                  </span>
                                )}
                              </div>
                              <div className="ai-timer-badge">
                                <span>{t.loading.timeElapsed(loadingElapsedTime)}</span>
                              </div>
                            </div>

                            <div>
                              <div className="ai-stage-title">
                                <span style={{ animation: 'spin 2.5s linear infinite', display: 'inline-block' }}>
                                  {apiProvider === 'manual' ? '[MAN]' : '[AI]'}
                                </span>
                                <span>{aiStage || (apiProvider === 'manual' ? t.loading.manualStep4Label : t.loading.synthesizingHighlights)}</span>
                              </div>
                            </div>

                            <div className="ai-stage-detail">
                              {aiDetail || loadingDetails || (apiProvider === 'manual' ? t.loading.manualStep4Subtext : t.loading.evaluatingGradients)}
                            </div>

                            {/* 4 Micro-phase progress pills */}
                            {apiProvider !== 'manual' && (
                              <div className="ai-subphases-row">
                                <div className={`ai-subphase-pill ${(stepProgress[4] || 0) >= 25 ? 'completed' : (stepProgress[4] || 0) >= 5 ? 'active' : ''}`}>
                                  {t.loading.subphase1}
                                </div>
                                <div className={`ai-subphase-pill ${(stepProgress[4] || 0) >= 55 ? 'completed' : (stepProgress[4] || 0) >= 25 ? 'active' : ''}`}>
                                  {t.loading.subphase2}
                                </div>
                                <div className={`ai-subphase-pill ${(stepProgress[4] || 0) >= 80 ? 'completed' : (stepProgress[4] || 0) >= 55 ? 'active' : ''}`}>
                                  {t.loading.subphase3}
                                </div>
                                <div className={`ai-subphase-pill ${(stepProgress[4] || 0) >= 95 ? 'completed' : (stepProgress[4] || 0) >= 80 ? 'active' : ''}`}>
                                  {t.loading.subphase4}
                                </div>
                              </div>
                            )}
                          </div>
                        )}
                      </div>
                    </div>
                  </div>

                  <div style={{ marginTop: '1.75rem', textAlign: 'center', fontSize: '0.82rem', color: 'var(--text-muted)' }}>
                    <span className="pulsing-text">[SYS] {loadingDetails}</span>
                  </div>

                  {/* Cancel button & Yellow Warning row */}
                  <div style={{
                    marginTop: '1.5rem',
                    paddingTop: '1.25rem',
                    borderTop: '1px solid var(--border-muted, rgba(0, 0, 0, 0.08))',
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    gap: '0.85rem',
                    width: '100%'
                  }}>
                    <button
                      type="button"
                      onClick={handleCancelAnalyze}
                      style={{
                        background: 'var(--badge-error-soft-bg, #fff1f2)',
                        border: '1px solid var(--badge-error-soft-border, #fecdd3)',
                        color: 'var(--badge-error-text, #e11d48)',
                        borderRadius: 'var(--radius-sm)',
                        padding: '0.45rem 1.25rem',
                        fontSize: '0.8rem',
                        fontWeight: 700,
                        cursor: 'pointer',
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '0.45rem',
                        transition: 'all 0.2s ease'
                      }}
                    >
                      <X size={14} />
                      <span>{t.studio?.cancelBtn || 'Cancel Analysis'}</span>
                    </button>

                    {/* Yellow Warning when process is taking longer than usual */}
                    {loadingTooLong && (
                      <div style={{
                        display: 'flex',
                        alignItems: 'flex-start',
                        gap: '0.5rem',
                        padding: '0.65rem 0.95rem',
                        background: 'var(--badge-warning-bg, #fffbeb)',
                        border: '1px solid var(--badge-warning-border, #fde68a)',
                        borderRadius: 'var(--radius-sm)',
                        color: 'var(--badge-warning-text, #92400e)',
                        fontSize: '0.76rem',
                        lineHeight: '1.5',
                        textAlign: 'left',
                        maxWidth: '540px'
                      }}>
                        <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: '2px', color: '#f59e0b' }} />
                        <span>
                          <strong>Proses analisis memakan waktu lebih lama dari biasanya.</strong> Jika Anda menggunakan free-tier AI model (seperti Gemini Flash / OpenRouter Free), antrean model sering kali mengalami delay atau rate limit. Anda dapat tetap menunggu atau batalkan proses ini dan coba ulangi.
                        </span>
                      </div>
                    )}
                  </div>
                </div>
              </section>
            )}

            {/* Dashboard Grid for Active Video */}
            {result && (
              <>
                <main className="dashboard-grid">
                  {/* Left panel: Player + Heatmap */}
                  <div className="sticky-player-panel" ref={leftPanelRef}>
                    <div className="glass-panel" style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column', gap: '1.25rem', background: 'var(--bg-module, #e8eef6)', border: '1.5px solid var(--module-border, #bcc8d7)' }}>
                      <h2 style={{ fontSize: '1.25rem', lineHeight: 1.3, color: 'var(--module-text-primary)' }}>{result.title}</h2>

                      <div className="video-wrapper" style={{ position: 'relative' }}>
                        {(result.video_url || result.source_type === 'upload' || result.source_type === 'gdrive' || result.video_id?.startsWith('upload_') || result.video_id?.startsWith('gdrive_')) ? (
                          <video
                            key={`direct-player-${result.video_id}`}
                            ref={directVideoPlayerRef}
                            src={result.video_url ? encodeURI(result.video_url) : `/api/video/${encodeURIComponent(result.video_id)}`}
                            controls
                            playsInline
                            preload="auto"
                            style={{
                              position: 'absolute',
                              top: 0,
                              left: 0,
                              width: '100%',
                              height: '100%',
                              borderRadius: 'var(--radius-md)',
                              objectFit: 'contain',
                              background: '#000',
                              zIndex: 2
                            }}
                            onTimeUpdate={(e) => {
                              setCurrentTime(e.currentTarget.currentTime);
                            }}
                            onPlay={() => startTracking()}
                            onPause={() => stopTracking()}
                            onError={(e) => {
                              const vid = e.currentTarget;
                              const fallback = `/api/video/${encodeURIComponent(result.video_id)}`;
                              if (vid.src !== fallback && !vid.src.endsWith(fallback)) {
                                console.warn('[Player] Direct video failed, attempting fallback to server stream:', fallback);
                                vid.src = fallback;
                                vid.load();
                              }
                            }}
                          />
                        ) : (result.source_type === 'twitch' || result.video_id?.startsWith('twitch_')) ? (
                          <div id="twitch-player-container" style={{ width: '100%', height: '100%', position: 'absolute', top: 0, left: 0 }}>
                            <div id="twitch-player"></div>
                          </div>
                        ) : (
                          <div id="youtube-player-container" style={{ width: '100%', height: '100%', position: 'absolute', top: 0, left: 0 }}>
                            <div id="youtube-player"></div>
                          </div>
                        )}
                        {subtitlesSource === 'manual' && currentSubtitle && (
                          <div className="video-subtitle-overlay">
                            <span>{currentSubtitle.text}</span>
                          </div>
                        )}
                      </div>

                      {/* Refresh Player control */}
                      {/* Player control buttons: Refresh Player & Download Raw Video */}
                      <div style={{ display: 'flex', gap: '0.6rem', marginTop: '0.25rem', marginBottom: '0.25rem' }}>
                        <button
                          type="button"
                          onClick={handleRefreshPlayer}
                          style={{
                            flex: 1,
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            gap: '0.45rem',
                            fontSize: '0.78rem',
                            padding: '0.6rem 1rem',
                            borderRadius: 'var(--radius-sm)',
                            cursor: 'pointer',
                            background: 'var(--bg-item, #ffffff)',
                            border: '1.5px solid var(--module-border, #bcc8d7)',
                            color: 'var(--text-heading, #0f172a)',
                            textTransform: 'uppercase',
                            letterSpacing: '0.04em',
                            fontWeight: 700,
                            boxShadow: '0 2px 6px rgba(15, 23, 42, 0.08)',
                            transition: 'all 0.16s ease'
                          }}
                        >
                          <RotateCw size={13} />
                          {t.results.refreshPlayer}
                        </button>

                        <button
                          type="button"
                          onClick={handleDownloadRawVideo}
                          disabled={isDownloadingRaw}
                          title="Download full original YouTube video at highest 1080p resolution"
                          style={{
                            flex: 1,
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            gap: '0.45rem',
                            fontSize: '0.78rem',
                            padding: '0.6rem 1rem',
                            borderRadius: 'var(--radius-sm)',
                            cursor: isDownloadingRaw ? 'not-allowed' : 'pointer',
                            background: isDownloadingRaw ? '#94a3b8' : '#7c3aed',
                            border: isDownloadingRaw ? '1.5px solid #64748b' : '1.5px solid #6d28d9',
                            color: '#ffffff',
                            textTransform: 'uppercase',
                            letterSpacing: '0.04em',
                            fontWeight: 700,
                            boxShadow: isDownloadingRaw ? 'none' : '0 3px 10px rgba(124, 58, 237, 0.32)',
                            transition: 'all 0.16s ease'
                          }}
                        >
                          {isDownloadingRaw ? (
                            <>
                              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" className="spinner-icon" style={{ animation: 'spin 1s linear infinite' }}>
                                <circle cx="12" cy="12" r="10" strokeDasharray="32" strokeDashoffset="8"></circle>
                              </svg>
                              {t.results.downloadingRawVideo}
                            </>
                          ) : (
                            <>
                              <Download size={13} />
                              {t.results.downloadRawVideo}
                            </>
                          )}
                        </button>
                      </div>

                      {/* Raw Video Download Real-time Progress Bar */}
                      {rawDownloadProgress && (
                        <div className="raw-download-progress-card">
                          <div className="progress-card-header">
                            <span className="progress-card-title">
                              {rawDownloadProgress.status === 'ready' ? (
                                <span style={{ color: 'var(--badge-success-text, #15803d)', fontWeight: 700 }}>[OK] {t.rawDownload.readyBadge}</span>
                              ) : (
                                <>
                                  <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" className="spinner-icon">
                                    <circle cx="12" cy="12" r="10" strokeDasharray="32" strokeDashoffset="8"></circle>
                                  </svg>
                                  <span>{t.rawDownload.downloadingTitle(rawDownloadProgress.percent.toFixed(1))}</span>
                                </>
                              )}
                            </span>
                            {rawDownloadProgress.eta && rawDownloadProgress.status !== 'ready' && (
                              <span className="progress-card-eta">{t.rawDownload.eta(rawDownloadProgress.eta)}</span>
                            )}
                          </div>
                          <div className="progress-track">
                            <div
                              className="progress-fill-bar"
                              style={{
                                width: `${Math.min(100, Math.max(0, rawDownloadProgress.percent))}%`,
                                background: rawDownloadProgress.status === 'ready' ? 'linear-gradient(90deg, #22c55e 0%, #4ade80 100%)' : undefined
                              }}
                            />
                          </div>
                          <div className="progress-card-meta">
                            <span>
                              {rawDownloadProgress.downloaded || t.rawDownload.connecting} {rawDownloadProgress.total ? `/ ${rawDownloadProgress.total}` : ''}
                            </span>
                            <span>{rawDownloadProgress.speed || ''}</span>
                          </div>
                        </div>
                      )}

                      {/* Heatmap Timeline component */}
                      <HeatmapTimeline
                        duration={result.duration}
                        heatmap={result.heatmap}
                        currentTime={currentTime}
                        onSeek={handleSeek}
                        activeClip={activeClip}
                        previewRange={manualPreviewRange}
                        peakMarkers={manualPeakMarkers}
                      />
                    </div>

                    {/* AI Summary card */}
                    <div className="glass-panel" style={{ padding: '1.25rem', display: 'flex', flexDirection: 'column', gap: '1.25rem', background: 'var(--bg-module, #e8eef6)', border: '1.5px solid var(--module-border, #bcc8d7)' }}>
                      <div>
                        <h3 style={{ fontSize: '1.05rem', color: 'var(--module-accent-primary, var(--primary))', marginBottom: '0.5rem', textTransform: 'uppercase', letterSpacing: '0.05em' }}>{t.results.videoSummary}</h3>
                        {result.model === 'Manual Mode (No AI)' ? (
                          <p style={{ fontSize: '0.875rem', color: 'var(--module-text-secondary)', lineHeight: 1.5 }}>
                            {t.manual.summaryBanner}
                          </p>
                        ) : (() => {
                          const { text, hashtags } = extractHashtagsAndText(result.summary);
                          return (
                            <>
                              {hashtags.length > 0 && (
                                <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginBottom: '0.75rem' }}>
                                  {hashtags.map((tag, idx) => (
                                    <span
                                      key={idx}
                                      className="summary-hashtag-highlight"
                                      style={{
                                        color: 'var(--badge-success-text, #15803d)',
                                        fontWeight: 700,
                                        background: 'var(--badge-success-bg, #dcfce7)',
                                        padding: '2px 7px',
                                        borderRadius: '5px',
                                        border: '1.5px solid var(--badge-success-border, #86efac)',
                                        fontSize: '0.75rem',
                                        display: 'inline-block'
                                      }}
                                    >
                                      {tag}
                                    </span>
                                  ))}
                                </div>
                              )}
                              <p style={{ fontSize: '0.875rem', color: 'var(--module-text-secondary)', lineHeight: 1.5 }}>{text}</p>
                            </>
                          );
                        })()}
                      </div>

                      <div style={{ borderTop: '1px solid var(--module-divider, var(--border-color))', paddingTop: '1rem' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.75rem' }}>
                          <h3 style={{ fontSize: '1.05rem', color: 'var(--module-accent-secondary, var(--secondary))', margin: 0, textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                            {t.results.generatedClipsOverview(result.clips.length)}
                          </h3>
                          <div style={{ position: 'relative', display: 'inline-block' }}>
                            <button
                              type="button"
                              onClick={(e) => toggleTimestampMenu('overview', e)}
                              title={t.results.copyAllTimestampsTooltip}
                              style={{
                                fontSize: '0.72rem',
                                padding: '0.25rem 0.6rem',
                                display: 'flex',
                                alignItems: 'center',
                                gap: '0.25rem',
                                borderRadius: 'var(--radius-sm)',
                                background: copyTimestampMenuTarget === 'overview' ? 'var(--badge-violet-bg, #ede9fe)' : 'var(--bg-item, #ffffff)',
                                border: `1.5px solid ${copyTimestampMenuTarget === 'overview' ? 'var(--border-active, #8b5cf6)' : 'var(--module-border, #bcc8d7)'}`,
                                color: copyTimestampMenuTarget === 'overview' ? 'var(--badge-violet-text, #5b21b6)' : 'var(--text-heading, #0f172a)',
                                cursor: 'pointer',
                                fontWeight: 700,
                                boxShadow: '0 1px 4px rgba(15, 23, 42, 0.06)',
                                transition: 'var(--transition-smooth)'
                              }}
                              onMouseEnter={(e) => {
                                e.currentTarget.style.background = 'var(--badge-violet-bg, #ede9fe)';
                                e.currentTarget.style.borderColor = 'var(--border-active, #8b5cf6)';
                                e.currentTarget.style.color = 'var(--badge-violet-text, #5b21b6)';
                              }}
                              onMouseLeave={(e) => {
                                if (copyTimestampMenuTarget !== 'overview') {
                                  e.currentTarget.style.background = 'var(--bg-item, #ffffff)';
                                  e.currentTarget.style.borderColor = 'var(--module-border, #bcc8d7)';
                                  e.currentTarget.style.color = 'var(--text-heading, #0f172a)';
                                }
                              }}
                            >
                              {t.results.copyAllTimestamps} ▼
                            </button>
                            {copyTimestampMenuTarget === 'overview' && renderTimestampFormatMenu('right')}
                          </div>
                        </div>
                        <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', maxHeight: '250px', overflowY: 'auto', paddingRight: '0.5rem' }}>
                          {result.clips.map((clip, idx) => {
                            const isSelected = activeClip?.start_time === clip.start_time && activeClip?.end_time === clip.end_time;
                            const clipKey = `${clip.start_time}_${clip.end_time}`;
                            const isMarked = !!markedClips[clipKey];
                            return (
                              <div
                                key={idx}
                                onClick={() => setActiveClip(clip)}
                                style={{
                                  display: 'flex',
                                  justifyContent: 'space-between',
                                  alignItems: 'center',
                                  fontSize: '0.8rem',
                                  padding: '0.5rem',
                                  borderRadius: 'var(--radius-sm)',
                                  background: isSelected
                                    ? '#7c3aed'
                                    : 'var(--bg-item, #ffffff)',
                                  border: isSelected
                                    ? '1.5px solid #6d28d9'
                                    : '1.5px solid var(--border-color, #cbd5e1)',
                                  color: isSelected ? '#ffffff' : 'var(--text-primary)',
                                  cursor: 'pointer',
                                  transition: 'var(--transition-smooth)',
                                  boxShadow: isSelected ? '0 2px 8px rgba(124, 58, 237, 0.3)' : '0 1px 2px rgba(0,0,0,0.03)',
                                  opacity: 1
                                }}
                              >
                                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flex: 1, overflow: 'hidden' }}>
                                  <input
                                    type="checkbox"
                                    checked={isMarked}
                                    onChange={(e) => {
                                      e.stopPropagation();
                                      toggleMarkedClip(clipKey);
                                    }}
                                    style={{
                                      width: '14px',
                                      height: '14px',
                                      cursor: 'pointer',
                                      accentColor: 'var(--secondary)'
                                    }}
                                  />
                                  <span style={{
                                    fontWeight: isSelected ? 700 : 500,
                                    color: isSelected
                                      ? '#ffffff'
                                      : (isMarked ? 'var(--secondary)' : 'var(--text-secondary)'),
                                    whiteSpace: 'nowrap',
                                    overflow: 'hidden',
                                    textOverflow: 'ellipsis'
                                  }}>
                                    {idx + 1}. {clip.title}
                                  </span>
                                </div>
                                <div className="sidebar-clip-item-right">
                                  <span className={`virality-mini-badge ${clip.virality_score >= 85 ? 'score-high' : clip.virality_score >= 70 ? 'score-mid' : 'score-low'}`}>
                                    {clip.virality_score}%
                                  </span>
                                  <span
                                    onClick={(e) => handleCopyTimestamp(clip, e)}
                                    title={t.results.copyTimestampTooltip}
                                    className={`virality-mini-ts ${isSelected ? 'is-selected' : ''}`}
                                  >
                                    {formatSeconds(clip.start_time)} - {formatSeconds(clip.end_time)}
                                  </span>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Right panel: Suggested Clips scrollable list */}
                  <div
                    className="glass-panel"
                    style={{
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '1.25rem',
                      maxHeight: leftPanelHeight ? `${leftPanelHeight}px` : '80vh',
                      background: 'var(--bg-surface, #ffffff)',
                      border: '1.5px solid var(--border-color)',
                      borderRadius: 'var(--radius-lg)',
                      padding: '1.25rem',
                      overflowY: 'auto'
                    }}
                  >
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.75rem', borderBottom: '1px solid var(--border-color)', paddingBottom: '1.25rem' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <h2 style={{ fontSize: '1.35rem', fontWeight: 600 }}>{t.results.recommendedClips}</h2>
                        <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)', fontWeight: 500 }}>{t.results.sortLabel(sortBy.toUpperCase())}</span>
                      </div>

                      {/* Analysis Metadata Info Bar */}
                      <div style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: '1rem',
                        padding: '0.7rem 1rem',
                        borderRadius: 'var(--radius-sm)',
                        background: 'var(--bg-module, #e8eef6)',
                        border: '1.5px solid var(--module-border, #bcc8d7)',
                        boxShadow: '0 2px 6px rgba(15, 23, 42, 0.05)',
                        fontSize: '0.8rem',
                        color: 'var(--module-text-secondary)',
                        flexWrap: 'wrap'
                      }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                          <Bot size={15} color="var(--module-accent-primary, var(--primary))" />
                          <span>{t.results.aiModelBadge}</span>
                          <strong style={{ color: 'var(--module-accent-primary, var(--primary))', fontWeight: 600 }}>
                            {result.model || selectedModel}{result.used_key_index && (validGeminiKeys.length > 1 || result.used_key_index > 1) ? ` · Key #${result.used_key_index}` : ''}
                          </strong>
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                          <FileText size={14} />
                          <span>{t.results.generatedClipsBadge}</span>
                          <strong style={{ color: 'var(--module-text-primary)', fontWeight: 600 }}>
                            {result.clips.length}
                          </strong>
                        </div>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                          <Bookmark size={14} color="var(--module-accent-secondary, var(--secondary))" />
                          <span>{t.results.markedClipsBadge}</span>
                          <strong style={{ color: 'var(--module-accent-secondary, var(--secondary))', fontWeight: 600 }}>
                            {result.clips.filter(clip => !!markedClips[`${clip.start_time}_${clip.end_time}`]).length}
                          </strong>
                        </div>
                      </div>

                      {/* Manual Clip Builder (Always expanded in Manual Mode; toggleable in AI mode) */}
                      <ManualClipBuilder
                        duration={result.duration}
                        heatmap={result.heatmap}
                        transcript={result.transcript}
                        currentTime={currentTime}
                        existingClipCount={result.clips.length}
                        markedCount={markedClipsList.length}
                        isManualSession={result.model === 'Manual Mode (No AI)' || apiProvider === 'manual'}
                        defaultDurationSec={defaultManualDurationSec}
                        onSeek={handleSeek}
                        onPreviewRange={playClip}
                        onPreviewHighlightChange={setManualPreviewRange}
                        onAddClips={handleAddManualClips}
                        onClearAllClips={handleClearAllManualClips}
                        onOpenClipper={() => setWorkflowTab('clipper')}
                        onNotify={(msg) => setToastMessage(msg)}
                      />

                      {/* Search & Filter Controls */}
                      <div className="filter-controls-bar">
                        <input
                          type="text"
                          className="form-input search-filter-input"
                          placeholder={t.results.searchPlaceholder}
                          value={searchQuery}
                          onChange={(e) => setSearchQuery(e.target.value)}
                          style={{ padding: '0.6rem 1rem', fontSize: '0.875rem' }}
                        />

                        <select
                          className="form-input virality-filter-select"
                          value={viralityFilter}
                          onChange={(e) => setViralityFilter(e.target.value as any)}
                          style={{ width: 'auto', padding: '0.6rem 2rem 0.6rem 1rem', fontSize: '0.875rem', cursor: 'pointer' }}
                        >
                          <option value="all">{t.results.filterAllScores}</option>
                          <option value="high">{t.results.filterHigh}</option>
                          <option value="medium">{t.results.filterMidLow}</option>
                          <option value="marked">{t.results.filterMarkedOnly}</option>
                        </select>

                        <select
                          className="form-input virality-filter-select"
                          value={sortBy}
                          onChange={(e) => setSortBy(e.target.value as any)}
                          style={{ width: 'auto', padding: '0.6rem 2rem 0.6rem 1rem', fontSize: '0.875rem', cursor: 'pointer' }}
                        >
                          <option value="virality">{t.results.sortVirality}</option>
                          <option value="time">{t.results.sortTime}</option>
                          <option value="duration">{t.results.sortDuration}</option>
                          <option value="marked">{t.results.sortMarked}</option>
                        </select>
                      </div>

                      {/* Stats and Exports */}
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.8rem', color: 'var(--text-secondary)', marginTop: '0.25rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                          <span>{t.results.showingClipsCount(sortedClips.length, result.clips.length)}</span>
                          {result.clips && result.clips.length > 0 && (
                            <button
                              type="button"
                              className="action-link-btn mark-all-clips-btn"
                              onClick={() => toggleAllMarkedClips()}
                              title={result.clips.every(clip => !!markedClips[`${clip.start_time}_${clip.end_time}`]) ? t.results.unmarkAllClips : t.results.markAllClips}
                              style={{
                                background: result.clips.every(clip => !!markedClips[`${clip.start_time}_${clip.end_time}`]) ? 'var(--badge-error-bg, #fee2e2)' : 'var(--badge-violet-bg, #ede9fe)',
                                border: result.clips.every(clip => !!markedClips[`${clip.start_time}_${clip.end_time}`]) ? '1.5px solid var(--badge-error-border, #fca5a5)' : '1.5px solid var(--badge-violet-border, #c4b5fd)',
                                color: result.clips.every(clip => !!markedClips[`${clip.start_time}_${clip.end_time}`]) ? 'var(--badge-error-text, #b91c1c)' : 'var(--badge-violet-text, #5b21b6)',
                                opacity: 1,
                                borderRadius: 'var(--radius-sm)',
                                padding: '0.28rem 0.7rem',
                                fontSize: '0.74rem',
                                fontWeight: 700,
                                cursor: 'pointer',
                                display: 'inline-flex',
                                alignItems: 'center',
                                gap: '0.3rem',
                                boxShadow: '0 1px 4px rgba(15, 23, 42, 0.06)',
                                transition: 'var(--transition-smooth)'
                              }}
                            >
                              {result.clips.every(clip => !!markedClips[`${clip.start_time}_${clip.end_time}`])
                                ? t.results.unmarkAllClips
                                : t.results.markAllClips}
                            </button>
                          )}
                          {result.clips && result.clips.length > 0 && (() => {
                            const markedTargets = result.clips.filter(c => !!markedClips[getClipKey(c)]);
                            const batchTargets = markedTargets.length > 0 ? markedTargets : result.clips;
                            if (batchTrackQueueState?.active) {
                              return (
                                <button
                                  type="button"
                                  className="action-link-btn"
                                  onClick={handleStopBatchQueue}
                                  style={{
                                    background: 'var(--badge-error-bg, #fee2e2)',
                                    border: '1.5px solid var(--badge-error-border, #fca5a5)',
                                    color: 'var(--badge-error-text, #b91c1c)',
                                    borderRadius: 'var(--radius-sm)',
                                    padding: '0.28rem 0.7rem',
                                    fontSize: '0.74rem',
                                    fontWeight: 700,
                                    cursor: 'pointer',
                                    display: 'inline-flex',
                                    alignItems: 'center',
                                    gap: '0.3rem',
                                  }}
                                >
                                  <X size={12} /> {t.results.trackStopBtn}
                                </button>
                              );
                            }
                            return (
                              <button
                                type="button"
                                className="action-link-btn"
                                onClick={() => void runClipPrepQueue(batchTargets, result, { syncAudio: autoSyncAudioAfterTrack })}
                                style={{
                                  background: '#7c3aed',
                                  border: '1.5px solid #6d28d9',
                                  color: '#ffffff',
                                  borderRadius: 'var(--radius-sm)',
                                  padding: '0.28rem 0.7rem',
                                  fontSize: '0.74rem',
                                  fontWeight: 700,
                                  cursor: 'pointer',
                                  display: 'inline-flex',
                                  alignItems: 'center',
                                  gap: '0.3rem',
                                }}
                              >
                                <Sparkles size={12} />
                                {markedTargets.length > 0
                                  ? t.results.trackMarkedBtn(batchTargets.length)
                                  : t.results.trackAllBtn(batchTargets.length)}
                              </button>
                            );
                          })()}
                        </div>
                        <div style={{ display: 'flex', gap: '0.55rem', alignItems: 'center', flexWrap: 'wrap' }}>
                          <div style={{ position: 'relative', display: 'inline-block' }}>
                            <button
                              type="button"
                              className="toolbar-action-btn toolbar-btn-timestamps"
                              onClick={(e) => toggleTimestampMenu('toolbar', e)}
                              title={t.results.copyAllTimestampsTooltip}
                            >
                              {t.results.copyAllTimestamps} ▼
                            </button>
                            {copyTimestampMenuTarget === 'toolbar' && renderTimestampFormatMenu('left')}
                          </div>
                          <button
                            type="button"
                            className="toolbar-action-btn toolbar-btn-copy-md"
                            onClick={handleCopyAllMarkdown}
                          >
                            {t.results.copyAllMd}
                          </button>
                          <button
                            type="button"
                            className="toolbar-action-btn toolbar-btn-json"
                            onClick={handleExportJSON}
                          >
                            {t.results.downloadJson}
                          </button>
                          {result.transcript && (
                            <button
                              type="button"
                              className="toolbar-action-btn toolbar-btn-srt"
                              onClick={handleExportSRT}
                            >
                              {t.results.downloadSrt}
                            </button>
                          )}
                        </div>
                      </div>
                    </div>

                    {batchTrackQueueState?.active && (
                      <div style={{
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '0.45rem',
                        padding: '0.75rem 1rem',
                        borderRadius: 'var(--radius-md)',
                        background: 'var(--badge-violet-bg, #ede9fe)',
                        border: '1.5px solid var(--badge-violet-border, #c4b5fd)',
                      }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
                          <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--badge-violet-text, #5b21b6)', display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
                            <RefreshCw size={13} className="spinner-icon" />
                            {t.results.batchQueueProgress(
                              Math.min(batchTrackQueueState.done + 1, batchTrackQueueState.total),
                              batchTrackQueueState.total,
                              batchTrackQueueState.stage === 'sync' ? t.results.batchQueueStageSync : t.results.batchQueueStageTrack,
                              batchTrackQueueState.currentTitle
                            )}
                          </span>
                          <span style={{ fontSize: '0.74rem', fontWeight: 700, color: 'var(--badge-violet-text, #5b21b6)' }}>
                            {Math.round((batchTrackQueueState.done / Math.max(1, batchTrackQueueState.total)) * 100)}%
                          </span>
                        </div>
                        <div style={{ width: '100%', height: '6px', background: 'rgba(124, 58, 237, 0.16)', borderRadius: '999px', overflow: 'hidden' }}>
                          <div style={{
                            width: `${Math.round((batchTrackQueueState.done / Math.max(1, batchTrackQueueState.total)) * 100)}%`,
                            height: '100%',
                            background: '#7c3aed',
                            transition: 'width 0.25s ease',
                          }} />
                        </div>
                      </div>
                    )}

                    <div className="clips-list" style={{ maxHeight: 'none', flex: 1 }}>
                      {sortedClips.length === 0 ? (
                        <div style={{ textAlign: 'center', padding: '2.5rem 1rem', color: 'var(--text-muted)', fontSize: '0.9rem', display: 'flex', flexDirection: 'column', gap: '0.4rem' }}>
                          {result.clips.length === 0 && result.model === 'Manual Mode (No AI)' ? (
                            <>
                              <strong style={{ color: 'var(--text-primary)', fontSize: '0.95rem' }}>{t.manual.emptyManualStateTitle}</strong>
                              <span style={{ fontSize: '0.82rem' }}>{t.manual.emptyManualStateDesc}</span>
                            </>
                          ) : (
                            t.results.noClipsMatch
                          )}
                        </div>
                      ) : (
                        sortedClips.map((clip, index) => {
                          const isActive = activeClip?.start_time === clip.start_time && activeClip?.end_time === clip.end_time;
                          const isExpanded = expandedClipIndex === index;

                          return (
                            <div
                              key={index}
                              id={`clip-card-${index}`}
                              className={`clip-card ${isActive ? 'active' : ''}`}
                              onClick={() => {
                                setActiveClip(clip);
                                setExpandedClipIndex(isExpanded ? null : index);
                              }}
                            >
                              {/* Header */}
                              <div className="clip-header">
                                <div style={{ display: 'flex', alignItems: 'center', marginTop: '0.25rem' }}>
                                  <input
                                    type="checkbox"
                                    checked={!!markedClips[`${clip.start_time}_${clip.end_time}`]}
                                    onChange={(e) => {
                                      e.stopPropagation();
                                      toggleMarkedClip(`${clip.start_time}_${clip.end_time}`);
                                    }}
                                    style={{
                                      width: '18px',
                                      height: '18px',
                                      cursor: 'pointer',
                                      accentColor: 'var(--primary)'
                                    }}
                                  />
                                </div>
                                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.25rem', flex: 1 }}>
                                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                                    <span className={`clip-title ${markedClips[`${clip.start_time}_${clip.end_time}`] ? 'is-marked' : ''}`}>
                                      {clip.title}
                                    </span>
                                    <button
                                      type="button"
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        handleCopyText(clip.title, 'Title');
                                      }}
                                      className="copy-title-btn"
                                      title={t.results.copyTitleTooltip}
                                      style={{ display: 'inline-flex', alignItems: 'center', gap: '0.25rem' }}
                                    >
                                      <Copy size={12} /> {t.results.copyMini}
                                    </button>
                                  </div>
                                  <div className="score-meta">
                                    <span
                                      className="timestamp-pill"
                                      onClick={(e) => handleCopyTimestamp(clip, e)}
                                      title={t.results.copyTimestampTooltip}
                                    >
                                      {formatSeconds(clip.start_time)} - {formatSeconds(clip.end_time)}
                                    </span>
                                    <span>{t.results.durationLabel(formatSeconds(clip.end_time - clip.start_time))}</span>
                                    {clip.hook_time !== undefined && (
                                      <span
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          handleSeek(clip.hook_time!);
                                        }}
                                        style={{
                                          display: 'inline-flex',
                                          alignItems: 'center',
                                          gap: '2px',
                                          fontSize: '0.72rem',
                                          fontWeight: 700,
                                          color: 'var(--badge-success-text, #15803d)',
                                          background: 'var(--badge-success-bg, #dcfce7)',
                                          border: '1.5px solid var(--badge-success-border, #86efac)',
                                          borderRadius: 'var(--radius-sm)',
                                          padding: '0.12rem 0.5rem',
                                          cursor: 'pointer',
                                          whiteSpace: 'nowrap'
                                        }}
                                        title={t.results.hookClickHint}
                                      >
                                        {t.results.hookLabel(formatSeconds(clip.hook_time))}
                                      </span>
                                    )}
                                  </div>
                                </div>
                                <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '0.35rem' }}>
                                  <div className={`score-badge ${clip.virality_score >= 85 ? 'score-high' : clip.virality_score >= 70 ? 'score-medium' : 'score-low'}`}>
                                    <span>{t.results.viralityBadge(clip.virality_score)}</span>
                                  </div>
                                  {!!markedClips[`${clip.start_time}_${clip.end_time}`] && (
                                    <div style={{
                                      display: 'flex',
                                      alignItems: 'center',
                                      gap: '4px',
                                      fontSize: '0.65rem',
                                      fontWeight: 700,
                                      color: 'var(--badge-violet-text, #5b21b6)',
                                      background: 'var(--badge-violet-bg, #ede9fe)',
                                      padding: '0.15rem 0.48rem',
                                      borderRadius: 'var(--radius-sm)',
                                      border: '1.5px solid var(--badge-violet-border, #c4b5fd)'
                                    }}>
                                      {t.results.markedBadge}
                                    </div>
                                  )}
                                  {(() => {
                                    const ck = getClipKey(clip);
                                    const stage = clipPrepStageMap[ck];
                                    const isTracked = !!trackedClipsMap[ck];
                                    const isSynced = !!syncedClipsMap[ck];
                                    if (stage === 'tracking' || stage === 'syncing') {
                                      return (
                                        <div style={{
                                          display: 'flex', alignItems: 'center', gap: '4px', fontSize: '0.65rem', fontWeight: 700,
                                          color: '#92400e', background: '#fef3c7', padding: '0.15rem 0.48rem',
                                          borderRadius: 'var(--radius-sm)', border: '1.5px solid #fcd34d'
                                        }}>
                                          <RefreshCw size={10} className="spinner-icon" />
                                          {stage === 'syncing' ? t.results.syncingClipBtn : t.results.trackingClipBtn}
                                        </div>
                                      );
                                    }
                                    if (stage === 'queued') {
                                      return (
                                        <div style={{
                                          fontSize: '0.65rem', fontWeight: 700, color: 'var(--text-muted)',
                                          background: 'var(--bg-surface-subtle, #f1f5f9)', padding: '0.15rem 0.48rem',
                                          borderRadius: 'var(--radius-sm)', border: '1.5px solid var(--border-color)'
                                        }}>
                                          QUEUE
                                        </div>
                                      );
                                    }
                                    return (
                                      <>
                                        {isTracked && (
                                          <div style={{
                                            fontSize: '0.65rem', fontWeight: 700, color: 'var(--badge-success-text, #15803d)',
                                            background: 'var(--badge-success-bg, #dcfce7)', padding: '0.15rem 0.48rem',
                                            borderRadius: 'var(--radius-sm)', border: '1.5px solid var(--badge-success-border, #86efac)'
                                          }}>
                                            ✓ {t.results.trackedBadge}
                                          </div>
                                        )}
                                        {isSynced && (
                                          <div style={{
                                            fontSize: '0.65rem', fontWeight: 700, color: '#0369a1',
                                            background: '#e0f2fe', padding: '0.15rem 0.48rem',
                                            borderRadius: 'var(--radius-sm)', border: '1.5px solid #7dd3fc'
                                          }}>
                                            ✓ {t.results.syncedBadge}
                                          </div>
                                        )}
                                      </>
                                    );
                                  })()}
                                </div>
                              </div>

                              {/* Key spoken quotes */}
                              {clip.key_quotes && clip.key_quotes.length > 0 && (
                                <div className="clip-quotes">
                                  {clip.key_quotes.map((quote, qIdx) => (
                                    <div key={qIdx} className="quote-item">"{quote}" </div>
                                  ))}
                                </div>
                              )}

                              {/* Suggestions: Title, Caption */}
                              {(clip.title_suggestion || clip.caption_suggestion) && (
                                <div className="clip-suggestions">
                                  {clip.title_suggestion && (
                                    <div className="suggestion-item" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
                                      <div style={{ flex: 1 }}>
                                        <span className="suggestion-label">{t.results.titlePrefix}</span>{' '}
                                        <span className="suggestion-value">{clip.title_suggestion}</span>
                                      </div>
                                      <button
                                        type="button"
                                        className="copy-mini-btn"
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          handleCopyText(clip.title_suggestion!, 'Title');
                                        }}
                                        title={t.results.copyTitleTooltip}
                                        style={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'center' }}
                                      >
                                        <Copy size={12} />
                                      </button>
                                    </div>
                                  )}
                                  {clip.caption_suggestion && (
                                    <div className="suggestion-item" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
                                      <div style={{ flex: 1 }}>
                                        <span className="suggestion-label">{t.results.captionPrefix}</span>{' '}
                                        <span className="suggestion-value">
                                          {(() => {
                                            const lowercaseHashtags = (clip.hashtag_suggestion || '').toLowerCase();
                                            if (!lowercaseHashtags) return clip.caption_suggestion;
                                            if (clip.caption_suggestion.toLowerCase().includes(lowercaseHashtags)) return clip.caption_suggestion;
                                            return `${clip.caption_suggestion} ${lowercaseHashtags}`;
                                          })()}
                                        </span>
                                      </div>
                                      <button
                                        type="button"
                                        className="copy-mini-btn"
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          const captionText = (() => {
                                            const caption = clip.caption_suggestion || '';
                                            const lowercaseHashtags = (clip.hashtag_suggestion || '').toLowerCase();
                                            if (!lowercaseHashtags) return caption;
                                            if (caption.toLowerCase().includes(lowercaseHashtags)) return caption;
                                            return `${caption} ${lowercaseHashtags}`;
                                          })();
                                          handleCopyText(captionText, 'Caption');
                                        }}
                                        title={t.results.copyCaptionTooltip}
                                        style={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'center' }}
                                      >
                                        <Copy size={12} />
                                      </button>
                                    </div>
                                  )}
                                </div>
                              )}

                              {/* Row 1: Primary Actions (Preview + Track Single Clip + Open Studio on Left, Download Clip on Right) */}
                              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '0.6rem', borderTop: '1px solid var(--module-divider, rgba(0,0,0,0.06))', paddingTop: '0.75rem', gap: '0.5rem', flexWrap: 'wrap' }}>
                                <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                                  <button
                                    type="button"
                                    className="glowing-btn"
                                    style={{
                                      padding: '0.45rem 1rem',
                                      fontSize: '0.78rem',
                                      borderRadius: 'var(--radius-sm)',
                                      boxShadow: 'none',
                                      whiteSpace: 'nowrap',
                                      background: '#7c3aed',
                                      color: '#ffffff',
                                      fontWeight: 700,
                                      border: '1px solid #6d28d9',
                                      display: 'inline-flex',
                                      alignItems: 'center',
                                      gap: '0.35rem'
                                    }}
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      playClip(clip);
                                    }}
                                  >
                                    <Play size={13} fill="#fff" />
                                    {t.results.previewClip}
                                  </button>

                                  {(() => {
                                    const ck = getClipKey(clip);
                                    const prepStage = clipPrepStageMap[ck];
                                    const isBusy = prepStage === 'tracking' || prepStage === 'syncing' || !!batchTrackQueueState?.active;
                                    return (
                                      <button
                                        type="button"
                                        disabled={isBusy}
                                        onClick={(e) => {
                                          e.stopPropagation();
                                          void runClipPrepQueue([clip], result, { syncAudio: autoSyncAudioAfterTrack });
                                        }}
                                        style={{
                                          padding: '0.45rem 0.8rem',
                                          fontSize: '0.76rem',
                                          borderRadius: 'var(--radius-sm)',
                                          whiteSpace: 'nowrap',
                                          background: trackedClipsMap[ck] ? 'var(--badge-success-bg, #dcfce7)' : 'var(--bg-item, #ffffff)',
                                          color: trackedClipsMap[ck] ? 'var(--badge-success-text, #15803d)' : 'var(--text-heading, #0f172a)',
                                          fontWeight: 700,
                                          border: trackedClipsMap[ck] ? '1.5px solid var(--badge-success-border, #86efac)' : '1.5px solid var(--module-border, #bcc8d7)',
                                          cursor: isBusy ? 'wait' : 'pointer',
                                          display: 'inline-flex',
                                          alignItems: 'center',
                                          gap: '0.35rem',
                                          opacity: isBusy ? 0.7 : 1,
                                        }}
                                      >
                                        <RefreshCw size={12} className={(prepStage === 'tracking' || prepStage === 'syncing') ? 'spinner-icon' : ''} />
                                        {prepStage === 'syncing'
                                          ? t.results.syncingClipBtn
                                          : prepStage === 'tracking'
                                          ? t.results.trackingClipBtn
                                          : autoSyncAudioAfterTrack
                                          ? t.results.trackClipWithSyncBtn
                                          : t.results.trackClipBtn}
                                      </button>
                                    );
                                  })()}

                                  <button
                                    type="button"
                                    onClick={(e) => {
                                      e.stopPropagation();
                                      setActiveClip(clip);
                                      setWorkflowTab('clipper');
                                      window.setTimeout(() => {
                                        (document.getElementById('clip-studio-section') || document.querySelector('.dashboard-grid'))
                                          ?.scrollIntoView({ behavior: 'smooth', block: 'start' });
                                      }, 120);
                                    }}
                                    style={{
                                      padding: '0.45rem 0.75rem',
                                      fontSize: '0.76rem',
                                      borderRadius: 'var(--radius-sm)',
                                      whiteSpace: 'nowrap',
                                      background: 'var(--bg-item, #ffffff)',
                                      color: 'var(--module-accent-primary, var(--primary))',
                                      fontWeight: 700,
                                      border: '1.5px solid var(--module-border, #bcc8d7)',
                                      cursor: 'pointer',
                                      display: 'inline-flex',
                                      alignItems: 'center',
                                      gap: '0.3rem',
                                    }}
                                  >
                                    <Scissors size={12} />
                                    {t.results.openInStudioBtn}
                                  </button>
                                </div>

                                {(() => {
                                  const clipKey = `${clip.start_time}_${clip.end_time}`;
                                  const clipDlState = clipDownloadStates[clipKey];
                                  const isDl = clipDlState?.status === 'downloading';
                                  const isReady = clipDlState?.status === 'ready';

                                  return (
                                    <button
                                      type="button"
                                      className={`clip-dl-btn ${isReady ? 'state-ready' : 'state-downloading'}`}
                                      disabled={isDl}
                                      onClick={(e) => {
                                        e.stopPropagation();
                                        setTrimmerClip(clip);
                                      }}
                                      title={t.results.downloadRawClipTooltip}
                                      style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}
                                    >
                                      {isDl ? (
                                        <>
                                          <svg width="11" height="11" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" className="spinner-icon" style={{ animation: 'spin 1s linear infinite' }}>
                                            <circle cx="12" cy="12" r="10" strokeDasharray="32" strokeDashoffset="8"></circle>
                                          </svg>
                                          <span>{t.results.downloadingRawClip}</span>
                                        </>
                                      ) : isReady ? (
                                        <>
                                          <CheckCircle2 size={13} />
                                          <span>{t.results.downloadedRawClip}</span>
                                        </>
                                      ) : (
                                        <>
                                          <Download size={13} />
                                          <span>{t.results.downloadRawClip}</span>
                                        </>
                                      )}
                                    </button>
                                  );
                                })()}
                              </div>

                              {/* Row 2: Secondary Utilities (Copy Timestamp, Copy Details, Show Transcript) */}
                              <div style={{ display: 'flex', justifyContent: 'flex-end', alignItems: 'center', gap: '0.45rem', marginTop: '0.4rem', flexWrap: 'wrap' }}>
                                <button
                                  type="button"
                                  style={{ padding: '0.35rem 0.7rem', fontSize: '0.76rem', fontWeight: 700, width: 'auto', borderRadius: 'var(--radius-sm)', cursor: 'pointer', background: 'var(--bg-item, #ffffff)', border: '1.5px solid var(--module-border, #bcc8d7)', color: 'var(--text-heading, #0f172a)', whiteSpace: 'nowrap', display: 'inline-flex', alignItems: 'center', gap: '0.3rem', boxShadow: '0 1px 4px rgba(15, 23, 42, 0.07)' }}
                                  onClick={(e) => handleCopyTimestamp(clip, e)}
                                  title={t.results.copyTimestampTooltip}
                                >
                                  <Clock size={12} />
                                  {t.results.copyTimestamp}
                                </button>
                                <button
                                  type="button"
                                  style={{ padding: '0.35rem 0.7rem', fontSize: '0.76rem', fontWeight: 700, width: 'auto', borderRadius: 'var(--radius-sm)', cursor: 'pointer', background: 'var(--bg-item, #ffffff)', border: '1.5px solid var(--module-border, #bcc8d7)', color: 'var(--text-heading, #0f172a)', whiteSpace: 'nowrap', display: 'inline-flex', alignItems: 'center', gap: '0.3rem', boxShadow: '0 1px 4px rgba(15, 23, 42, 0.07)' }}
                                  onClick={(e) => handleCopyClip(clip, e)}
                                >
                                  <Copy size={12} />
                                  {t.results.copyDetails}
                                </button>
                                <button
                                  type="button"
                                  style={{ padding: '0.35rem 0.65rem', fontSize: '0.76rem', fontWeight: 700, width: 'auto', borderRadius: 'var(--radius-sm)', cursor: 'pointer', background: 'var(--badge-error-soft-bg, #fff1f2)', border: '1.5px solid var(--badge-error-soft-border, #fecdd3)', color: 'var(--badge-error-text, #e11d48)', whiteSpace: 'nowrap', display: 'inline-flex', alignItems: 'center', gap: '0.3rem' }}
                                  onClick={(e) => handleDeleteClip(clip, e)}
                                  title={t.results.deleteClipTooltip}
                                >
                                  <Trash2 size={12} />
                                  {t.results.deleteClipBtn}
                                </button>
                                <span className="clip-transcript-toggle-btn">
                                  {isExpanded ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
                                  {isExpanded ? t.results.hideTranscript : t.results.showTranscript}
                                </span>
                              </div>

                              {/* Expandable transcript text block */}
                              {isExpanded && (
                                <div
                                  className="transcript-box"
                                  onClick={(e) => e.stopPropagation()} /* Prevents collapse */
                                  style={{ borderRadius: 'var(--radius-md)', background: 'var(--bg-surface-subtle, #f8fafc)', border: '1px solid var(--border-muted, #e2e8f0)' }}
                                >
                                  <div style={{ fontSize: '0.75rem', fontWeight: 600, color: 'var(--primary)', marginBottom: '0.25rem', textTransform: 'uppercase' }}>{t.results.transcriptTitle}</div>
                                  {clip.transcript}
                                </div>
                              )}
                            </div>
                          );
                        })
                      )}
                    </div>
                  </div>
                </main>
              </>
            )}
          </div>
        )}



        {/* Global CSS spinner keyframe animation injection */}
        <style>{`
        @keyframes spin {
          0% { transform: rotate(0deg); }
          100% { transform: rotate(360deg); }
        }
        @keyframes pulse {
          0% { opacity: 0.6; }
          50% { opacity: 1; }
          100% { opacity: 0.6; }
        }
        .spinner-icon {
          animation: spin 1s linear infinite;
        }
        .pulsing-text {
          animation: pulse 2s infinite ease-in-out;
        }
        .nav-link:hover {
          color: var(--primary) !important;
        }
      `}</style>
        {/* Embedded Clip Studio Section with side inline batch progress */}
        {result && (
          <div style={{ display: workflowTab === 'clipper' ? 'block' : 'none' }}>
            <Suspense fallback={
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', minHeight: '360px', color: 'var(--text-muted)' }}>
                <span className="pulsing-text">Loading Studio Engine...</span>
              </div>
            }>
              <ClipStudioSection
                key={result.video_id}
                videoUrl={result.video_url || url}
                videoId={result.video_id}
                channelName={result.channel}
                channelAvatarUrl={result.channel_avatar_url}
                allClips={result.clips}
                transcript={result.transcript || []}
                markedClips={markedClipsList}
                activeClip={activeClip}
                onStartRender={handleStartBatchRender}
                isRendering={isLaunchingRender}
                onToggleMarkClip={(clip) => toggleMarkedClip(`${clip.start_time}_${clip.end_time}`)}
                onToggleAllClips={toggleAllMarkedClips}
                batchProgress={batchProgress}
                onDismissProgress={() => {
                  if (batchEventSourceRef.current) {
                    batchEventSourceRef.current.close();
                    batchEventSourceRef.current = null;
                  }
                  setBatchProgress(null);
                }}
                onRetryClip={handleRetryBatchClip}
                onCancelRender={handleCancelRender}
                isCancellingRender={isCancellingRender}
                allowAppUpdates={allowAppUpdates}
                onOpenCookiesModal={() => setIsCookiesModalOpen(true)}
                onBackToClips={() => setWorkflowTab('clips')}
                isStudioActive={workflowTab === 'clipper'}
                autoTrackEnabled={autoProcessAfterAnalyze}
                autoSyncAfterTrack={autoSyncAudioAfterTrack}
                onPreviewClipChange={(clip) => setActiveClip(clip)}
                externalSubtitlesVersion={externalSubtitlesVersion}
                onClipTracked={(clip, source, keyframeCount) => {
                  if (!result?.video_id) return;
                  const ck = getClipKey(clip);
                  setTrackedClipsMap((prev) => {
                    const next = {
                      ...prev,
                      [ck]: { source, keyframeCount, trackedAt: Date.now() },
                    };
                    saveTrackedClipsMap(result.video_id, next);
                    return next;
                  });
                }}
                onClipAcousticSynced={(clip) => {
                  const ck = getClipKey(clip);
                  setSyncedClipsMap((prev) => ({ ...prev, [ck]: true }));
                }}
              />
            </Suspense>
          </div>
        )}

        {/* Viewport & Attribution Footer Container (Compact Single-Row Light Card) */}
        <div className="app-footer-attribution-card">
          <div className="app-footer-vport-wrap">
            <LayoutMetricsSync />
          </div>
          <span className="app-footer-sep" aria-hidden="true">·</span>
          <div className="app-footer-moded-row">
            <span className="app-footer-moded-label">Moded by</span>
            <a
              href="https://www.instagram.com/rotibalap/"
              target="_blank"
              rel="noopener noreferrer"
              className="app-footer-moded-link"
              title="Instagram @rotibalap"
            >
              <svg
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <rect x="2" y="2" width="20" height="20" rx="5" ry="5" />
                <path d="M16 11.37A4 4 0 1 1 12.63 8 4 4 0 0 1 16 11.37z" />
                <line x1="17.5" y1="6.5" x2="17.51" y2="6.5" />
              </svg>
              <span>Rotibalap</span>
            </a>
          </div>
        </div>

        {/* Transcript Language Confirmation Notice Modal before Hack Clips */}
        {showLanguageConfirmModal && (
          <div className="custom-confirm-modal-overlay" style={{ zIndex: 10000 }}>
            <div className="custom-confirm-modal-card" style={{ maxWidth: '520px', textAlign: 'left', alignItems: 'stretch', background: 'var(--bg-surface, #ffffff)', border: '1.5px solid var(--border-color, #cbd5e1)', borderRadius: 'var(--radius-lg)', boxShadow: '0 20px 45px rgba(15, 23, 42, 0.22)', padding: '1.75rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', borderBottom: '1.5px solid var(--border-muted, #e2e8f0)', paddingBottom: '0.85rem', marginBottom: '1.15rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                  <span style={{ color: 'var(--badge-violet-text, #7c3aed)', fontFamily: 'var(--font-mono)', fontWeight: 800, fontSize: '1.1rem' }}>&gt;_</span>
                  <span style={{ fontFamily: 'var(--font-sans)', fontWeight: 800, fontSize: '0.95rem', color: 'var(--text-heading, #0f172a)', letterSpacing: '0.02em' }}>
                    SYS // KONFIRMASI BAHASA AUDIO VIDEO
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setShowLanguageConfirmModal(false)}
                  style={{ background: 'var(--bg-control, #f1f5f9)', border: '1px solid var(--border-color, #cbd5e1)', color: 'var(--text-muted)', cursor: 'pointer', fontSize: '0.9rem', width: '28px', height: '28px', borderRadius: '6px', display: 'flex', alignItems: 'center', justifyContent: 'center' }}
                  aria-label="Tutup"
                >
                  ✕
                </button>
              </div>

              <p style={{ fontSize: '0.88rem', color: 'var(--text-body, #334155)', lineHeight: '1.55', marginBottom: '1.25rem' }}>
                Ocypus Clip Pro akan mengambil subtitle/transkrip otomatis dari YouTube sesuai bahasa yang Anda pilih.
                Pastikan audio video ini sesuai agar deteksi momen viral AI tidak meleset:
              </p>

              <div style={{ marginBottom: '1.25rem' }}>
                <label style={{ fontSize: '0.75rem', fontFamily: 'var(--font-sans)', fontWeight: 700, color: 'var(--text-secondary, #475569)', display: 'block', marginBottom: '0.5rem', textTransform: 'uppercase', letterSpacing: '0.03em' }}>
                  &gt; PILIHAN TARGET BAHASA TRANSKRIP:
                </label>
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '0.75rem' }}>
                  <button
                    type="button"
                    onClick={() => {
                      setTranscriptLanguage('en');
                      localStorage.setItem('cheat_clip_transcript_language', 'en');
                    }}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: '0.5rem',
                      padding: '0.85rem',
                      fontFamily: 'var(--font-sans)',
                      fontWeight: 800,
                      fontSize: '0.88rem',
                      cursor: 'pointer',
                      borderRadius: '8px',
                      background: transcriptLanguage === 'en' ? '#7c3aed' : 'var(--bg-item, #ffffff)',
                      border: transcriptLanguage === 'en' ? '2px solid #6d28d9' : '1.5px solid var(--border-color, #cbd5e1)',
                      color: transcriptLanguage === 'en' ? '#ffffff' : 'var(--text-strong, #1e293b)',
                      boxShadow: transcriptLanguage === 'en' ? '0 4px 14px rgba(124, 58, 237, 0.35)' : '0 1px 3px rgba(0, 0, 0, 0.04)',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    <span>[EN]</span>
                    <span>ENGLISH</span>
                    {transcriptLanguage === 'en' && <span style={{ color: '#ffffff', marginLeft: '0.25rem' }}>✓</span>}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setTranscriptLanguage('id');
                      localStorage.setItem('cheat_clip_transcript_language', 'id');
                    }}
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: '0.5rem',
                      padding: '0.85rem',
                      fontFamily: 'var(--font-sans)',
                      fontWeight: 800,
                      fontSize: '0.88rem',
                      cursor: 'pointer',
                      borderRadius: '8px',
                      background: transcriptLanguage === 'id' ? '#7c3aed' : 'var(--bg-item, #ffffff)',
                      border: transcriptLanguage === 'id' ? '2px solid #6d28d9' : '1.5px solid var(--border-color, #cbd5e1)',
                      color: transcriptLanguage === 'id' ? '#ffffff' : 'var(--text-strong, #1e293b)',
                      boxShadow: transcriptLanguage === 'id' ? '0 4px 14px rgba(124, 58, 237, 0.35)' : '0 1px 3px rgba(0, 0, 0, 0.04)',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    <span>[ID]</span>
                    <span>INDONESIA</span>
                    {transcriptLanguage === 'id' && <span style={{ color: '#ffffff', marginLeft: '0.25rem' }}>✓</span>}
                  </button>
                </div>
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem', marginBottom: '1.5rem', fontSize: '0.82rem', color: 'var(--text-secondary, #475569)' }}>
                <input
                  type="checkbox"
                  id="skip-lang-check"
                  checked={skipLanguageConfirm}
                  onChange={(e) => setSkipLanguageConfirm(e.target.checked)}
                  style={{ width: '17px', height: '17px', accentColor: '#7c3aed', cursor: 'pointer' }}
                />
                <label htmlFor="skip-lang-check" style={{ cursor: 'pointer' }}>
                  Jangan tampilkan konfirmasi ini lagi (ingat untuk sesi ini)
                </label>
              </div>

              <div style={{ display: 'flex', gap: '0.75rem', justifyContent: 'flex-end' }}>
                <button
                  type="button"
                  className="btn-confirm-cancel"
                  onClick={() => setShowLanguageConfirmModal(false)}
                  style={{ padding: '0.65rem 1.25rem', fontFamily: 'var(--font-sans)', fontWeight: 700, borderRadius: '8px', background: 'var(--bg-control, #f1f5f9)', border: '1.5px solid var(--border-color, #cbd5e1)', color: 'var(--text-secondary, #475569)', cursor: 'pointer' }}
                >
                  BATAL
                </button>
                <button
                  type="button"
                  className="glowing-btn"
                  onClick={() => {
                    setShowLanguageConfirmModal(false);
                    handleAnalyze();
                  }}
                  style={{ padding: '0.65rem 1.75rem', borderRadius: '8px', fontWeight: 800 }}
                >
                  LANJUTKAN HACK CLIPS →
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Lazy Loaded Modals */}
        <Suspense fallback={null}>
          {/* Cookie Pre-check Warning Modal */}
          <CookieWarningModal
            isOpen={cookieWarningState.isOpen}
            actionType={cookieWarningState.actionType}
            onClose={() => setCookieWarningState(prev => ({ ...prev, isOpen: false }))}
            onProceedAnyway={cookieWarningState.onProceed}
            onOpenCookiesModal={() => {
              setCookieWarningState(prev => ({ ...prev, isOpen: false }));
              setIsCookiesModalOpen(true);
            }}
          />

          {/* YouTube Cookies Modal */}
          <CookiesModal
            isOpen={isCookiesModalOpen}
            onClose={() => {
              setIsCookiesModalOpen(false);
              setHasCookies(hasStoredCookies());
            }}
            onCookieStatusChange={setHasCookies}
          />

          {/* App Update & Restart Modal */}
          <AppUpdateModal
            isOpen={isUpdateModalOpen}
            onClose={() => setIsUpdateModalOpen(false)}
          />

          {/* Clip Trimmer & Context Editor Modal */}
          <ClipTrimmerModal
            isOpen={Boolean(trimmerClip)}
            clip={trimmerClip}
            videoId={result?.video_id || ''}
            videoUrl={result?.video_url}
            sourceType={result?.source_type}
            videoTitle={result?.title}
            videoDuration={result?.duration || 0}
            transcript={result?.transcript}
            onClose={() => setTrimmerClip(null)}
            onApply={handleApplyAdjustedClipToResults}
            onDownload={async (adjustedClip) => {
              handleApplyAdjustedClipToResults(adjustedClip);
              await handleDownloadRawClip(adjustedClip);
            }}
          />
        </Suspense>

        {/* Full Video Download Confirmation Modal (prevents accidental clicks) */}
        {showDownloadFullConfirmModal && result && (
          <div className="custom-confirm-modal-overlay" style={{ zIndex: 10060 }}>
            <div className="custom-confirm-modal-card" style={{ maxWidth: '460px' }}>
              <div
                className="confirm-modal-icon-wrap"
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  background: 'var(--badge-violet-bg, #ede9fe)',
                  borderColor: 'var(--badge-violet-border, #c4b5fd)',
                  color: 'var(--badge-violet-text, #7c3aed)',
                }}
              >
                <Download size={24} />
              </div>
              <h3 className="confirm-modal-title">Unduh Video Asli Lengkap?</h3>
              <p className="confirm-modal-desc" style={{ marginBottom: '0.9rem' }}>
                Pastikan Anda memang ingin mengunduh video lengkap dari awal hingga akhir (bukan hanya potongan klip tertentu) agar tidak salah klik.
              </p>
              <div
                style={{
                  width: '100%',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: '0.4rem',
                  marginBottom: '1.35rem',
                  padding: '0.85rem 1rem',
                  borderRadius: '10px',
                  background: 'var(--bg-module, #e8eef6)',
                  border: '1.5px solid var(--module-border, #bcc8d7)',
                  textAlign: 'left',
                  fontSize: '0.78rem',
                }}
              >
                <div style={{ fontWeight: 700, color: 'var(--module-text-primary, #0f172a)', wordBreak: 'break-word' }}>
                  {result.title}
                </div>
                <div style={{ color: 'var(--module-text-secondary, #475569)', fontWeight: 600 }}>
                  {sourceMode === 'upload' && uploadedVideoFile
                    ? `Berkas Lokal: ${uploadedVideoFile.name}`
                    : 'Format: MP4 Resolusi Maksimal (hingga 1080p)'}
                </div>
              </div>
              <div className="confirm-modal-actions">
                <button
                  type="button"
                  className="btn-confirm-cancel"
                  onClick={() => setShowDownloadFullConfirmModal(false)}
                >
                  {t.studio.cancelBtn || 'Batal'}
                </button>
                <button
                  type="button"
                  className="btn-confirm-purge"
                  style={{ background: '#7c3aed', borderColor: '#6d28d9', boxShadow: '0 4px 14px rgba(124, 58, 237, 0.3)' }}
                  onClick={() => {
                    setShowDownloadFullConfirmModal(false);
                    handleDownloadRawVideo(true);
                  }}
                >
                  Ya, Unduh Video
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Global Fancy Clear Temp Confirmation Modal */}
        {showGlobalClearModal && (
          <div className="custom-confirm-modal-overlay">
            <div className="custom-confirm-modal-card">
              <div className="confirm-modal-icon-wrap" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                <Trash2 size={24} color="#ff1e27" />
              </div>
              <h3 className="confirm-modal-title">{t.studio.confirmModalTitle}</h3>
              <p className="confirm-modal-desc" style={{ marginBottom: '1rem' }}>
                {t.studio.confirmModalDesc}
              </p>
              <div style={{
                width: '100%',
                display: 'flex',
                flexDirection: 'column',
                gap: '0.5rem',
                margin: '0 0 1.5rem 0',
                padding: '0.85rem 1rem',
                borderRadius: 'var(--radius-sm)',
                background: 'var(--bg-surface-subtle, #f8fafc)',
                border: '1px solid var(--border-muted, #e2e8f0)',
                textAlign: 'left',
                fontSize: '0.78rem'
              }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--badge-success-text, #16a34a)' }}>
                  <span>✓</span>
                  <strong>{t.studio.confirmModalNotice}</strong>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--badge-info-text, #0284c7)' }}>
                  <span>[SEC]</span>
                  <strong>{t.header.confirmModalCookieNotice}</strong>
                </div>
              </div>
              <div className="confirm-modal-actions">
                <button
                  type="button"
                  className="btn-confirm-cancel"
                  onClick={() => setShowGlobalClearModal(false)}
                  disabled={isClearingGlobalTemp}
                >
                  {t.studio.cancelBtn}
                </button>
                <button
                  type="button"
                  className="btn-confirm-purge"
                  onClick={executeGlobalClearTemp}
                  disabled={isClearingGlobalTemp}
                >
                  {isClearingGlobalTemp ? t.studio.purgingBtn : t.studio.purgeBtn}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </>
  );
}

