import { packAcousticWordsToChunks, type CaptionChunk } from '../services/captionUtils';
import { getStoredCookies } from './cookieUtils';
import type {
  AspectRatioOption,
  CpuPresetOption,
  FramingKeyframe,
  TrackingScopeOption,
  TranscriptLine,
  ViralClip,
} from '../types';

export const AUTO_PROCESS_STORAGE_KEY = 'ocypus_auto_process_after_analyze';
export const TRACKING_SCOPE_STORAGE_KEY = 'ocypus_tracking_scope';
export const AUTO_SYNC_AUDIO_STORAGE_KEY = 'ocypus_auto_sync_audio';
export const CPU_PRESET_STORAGE_KEY = 'ocypus_cpu_preset';
export const STUDIO_PREFS_STORAGE_KEY = 'cheat_clip_studio_preferences';

export interface SavedStudioTrackingConfig {
  aspectRatio: AspectRatioOption;
  cameraZoom: number;
  facecamPosition: string;
  streamerPreset: string;
  enableFaceTracking: boolean;
  isManualCropX: boolean;
  wordsPerChunk: number;
}

export interface ClipTrackRecord {
  source: string;
  keyframeCount: number;
  trackedAt: number;
}

export function loadBoolPref(key: string, fallback: boolean): boolean {
  try {
    const val = localStorage.getItem(key);
    if (val === 'true') return true;
    if (val === 'false') return false;
  } catch {
    // ignore storage access errors
  }
  return fallback;
}

export function loadTrackingScopePref(): TrackingScopeOption {
  try {
    const val = localStorage.getItem(TRACKING_SCOPE_STORAGE_KEY);
    if (val === 'single' || val === 'all') return val;
  } catch {
    // ignore
  }
  return 'single';
}

export function loadCpuPresetPref(): CpuPresetOption {
  try {
    const val = localStorage.getItem(CPU_PRESET_STORAGE_KEY);
    if (val === 'eco' || val === 'balanced' || val === 'max') return val;
  } catch {
    // ignore
  }
  return 'balanced';
}

export function getClipKey(clip: Pick<ViralClip, 'start_time' | 'end_time'>): string {
  return `${clip.start_time}_${clip.end_time}`;
}

export function readSavedStudioTrackingConfig(): SavedStudioTrackingConfig {
  const defaults: SavedStudioTrackingConfig = {
    aspectRatio: '9:16',
    cameraZoom: 1.0,
    facecamPosition: 'auto',
    streamerPreset: 'none',
    enableFaceTracking: true,
    isManualCropX: false,
    wordsPerChunk: 0,
  };
  try {
    const raw = localStorage.getItem(STUDIO_PREFS_STORAGE_KEY);
    if (!raw) return defaults;
    const parsed = JSON.parse(raw) as Record<string, any>;
    const aspectRatio = (parsed.aspectRatio || defaults.aspectRatio) as AspectRatioOption;
    const aspectCfg = parsed.framingByAspect?.[aspectRatio];
    return {
      aspectRatio,
      cameraZoom: typeof aspectCfg?.cameraZoom === 'number'
        ? aspectCfg.cameraZoom
        : (typeof parsed.cameraZoom === 'number' ? parsed.cameraZoom : defaults.cameraZoom),
      facecamPosition: String(aspectCfg?.facecamPosition || parsed.facecamPosition || defaults.facecamPosition),
      streamerPreset: String(parsed.streamerPreset || defaults.streamerPreset),
      enableFaceTracking: parsed.enableFaceTracking !== undefined ? Boolean(parsed.enableFaceTracking) : defaults.enableFaceTracking,
      isManualCropX: aspectCfg?.isManualCropX !== undefined
        ? Boolean(aspectCfg.isManualCropX)
        : Boolean(parsed.isManualCropX),
      wordsPerChunk: typeof parsed.wordsPerChunk === 'number' ? parsed.wordsPerChunk : defaults.wordsPerChunk,
    };
  } catch {
    return defaults;
  }
}

export function loadTrackedClipsMap(videoId?: string): Record<string, ClipTrackRecord> {
  if (!videoId) return {};
  try {
    const raw = localStorage.getItem(`tracked_clips_${videoId}`);
    return raw ? (JSON.parse(raw) as Record<string, ClipTrackRecord>) : {};
  } catch {
    return {};
  }
}

export function saveTrackedClipsMap(videoId: string, map: Record<string, ClipTrackRecord>): void {
  if (!videoId) return;
  try {
    localStorage.setItem(`tracked_clips_${videoId}`, JSON.stringify(map));
  } catch {
    // ignore storage quota failure
  }
}

export function loadSyncedClipKeysSet(videoId?: string): Record<string, boolean> {
  if (!videoId) return {};
  try {
    const raw = localStorage.getItem(`custom_subs_${videoId}`);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Record<string, CaptionChunk[]>;
    const out: Record<string, boolean> = {};
    for (const [k, v] of Object.entries(parsed)) {
      if (Array.isArray(v) && v.length > 0) {
        out[k] = true;
      }
    }
    return out;
  } catch {
    return {};
  }
}

export function persistSyncedClipSubtitles(
  videoId: string,
  clipKey: string,
  chunks: CaptionChunk[]
): Record<string, CaptionChunk[]> {
  let existing: Record<string, CaptionChunk[]> = {};
  try {
    const raw = localStorage.getItem(`custom_subs_${videoId}`);
    if (raw) {
      existing = JSON.parse(raw) as Record<string, CaptionChunk[]>;
    }
  } catch {
    existing = {};
  }
  const updated = {
    ...existing,
    [clipKey]: chunks,
  };
  try {
    localStorage.setItem(`custom_subs_${videoId}`, JSON.stringify(updated));
  } catch {
    // ignore quota error
  }
  return updated;
}

export async function trackClipFramingFromResults(params: {
  videoId: string;
  videoUrl?: string;
  clip: ViralClip;
  forceRetrack?: boolean;
  signal?: AbortSignal;
}): Promise<{
  ok: boolean;
  source: string;
  keyframeCount: number;
  trackingFailed: boolean;
  keyframes?: FramingKeyframe[];
}> {
  const { videoId, videoUrl, clip, forceRetrack = false, signal } = params;
  const cfg = readSavedStudioTrackingConfig();

  const needsTimeline =
    (cfg.aspectRatio === '9:16' ||
      cfg.aspectRatio === '9:16_adaptive' ||
      cfg.aspectRatio === '1:1' ||
      cfg.aspectRatio === '4:3') &&
    cfg.enableFaceTracking &&
    !cfg.isManualCropX &&
    cfg.facecamPosition === 'auto' &&
    cfg.streamerPreset === 'none';

  if (!needsTimeline) {
    return {
      ok: true,
      source: 'static_preset',
      keyframeCount: 1,
      trackingFailed: false,
    };
  }

  const userCookies = getStoredCookies();
  const cookiesParam = userCookies ? `&cookies=${encodeURIComponent(userCookies)}` : '';
  const forceParam = forceRetrack ? '&force_retrack=true' : '';
  const url =
    `/api/detect-face-timeline?video_id=${encodeURIComponent(videoId)}` +
    `&clip_start=${encodeURIComponent(clip.start_time)}` +
    `&clip_end=${encodeURIComponent(clip.end_time)}` +
    `&aspect_ratio=${encodeURIComponent(cfg.aspectRatio)}` +
    `&camera_zoom=${encodeURIComponent(cfg.cameraZoom)}` +
    `&video_url=${encodeURIComponent(videoUrl || '')}` +
    `&facecam_position=${encodeURIComponent(cfg.facecamPosition)}` +
    `&streamer_preset=${encodeURIComponent(cfg.streamerPreset)}${cookiesParam}${forceParam}`;

  const resp = await fetch(url, { signal });
  if (!resp.ok) {
    return { ok: false, source: 'error', keyframeCount: 0, trackingFailed: true };
  }
  const data = await resp.json();
  const keyframes = Array.isArray(data?.keyframes) ? (data.keyframes as FramingKeyframe[]) : [];
  const trackingFailed = Boolean(data?.tracking_failed || data?.source === 'fallback_center' || data?.sampled_frames === 0);
  return {
    ok: keyframes.length > 0 && !trackingFailed,
    source: String(data?.source || (trackingFailed ? 'fallback_center' : 'stream_preview')),
    keyframeCount: keyframes.length,
    trackingFailed,
    keyframes,
  };
}

export async function syncClipAudioFromResults(params: {
  videoId: string;
  videoUrl?: string;
  clip: ViralClip;
  transcript?: TranscriptLine[];
  language?: string;
  signal?: AbortSignal;
}): Promise<{ ok: boolean; chunksCount: number; error?: string }> {
  const { videoId, videoUrl, clip, transcript, language, signal } = params;
  const cfg = readSavedStudioTrackingConfig();
  const lang =
    language ||
    (typeof window !== 'undefined' ? localStorage.getItem('cheat_clip_transcript_language') : null) ||
    'id';

  const resp = await fetch('/api/clip-acoustic-sync', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    signal,
    body: JSON.stringify({
      video_id: videoId,
      video_url: videoUrl || '',
      start_time: clip.start_time,
      end_time: clip.end_time,
      language: lang,
      fallback_transcript: transcript || [],
      cookies: getStoredCookies() || undefined,
    }),
  });

  if (!resp.ok) {
    let detail = `HTTP ${resp.status}`;
    try {
      const errJson = await resp.json();
      if (errJson?.detail) detail = String(errJson.detail);
    } catch {
      // ignore json failure
    }
    return { ok: false, chunksCount: 0, error: detail };
  }

  const data = await resp.json();
  if (!data || data.success === false) {
    return { ok: false, chunksCount: 0, error: data?.error || 'Acoustic sync failed' };
  }

  if (Array.isArray(data.words) && data.words.length > 0) {
    const newChunks = packAcousticWordsToChunks(data.words, clip.start_time, cfg.wordsPerChunk || 0);
    if (newChunks.length > 0) {
      persistSyncedClipSubtitles(videoId, getClipKey(clip), newChunks);
      return { ok: true, chunksCount: newChunks.length };
    }
  }
  return { ok: false, chunksCount: 0 };
}
