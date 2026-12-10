import type { HookModeOption, ViralClip } from '../types';

const STUDIO_PREFS_STORAGE_KEY = 'cheat_clip_studio_preferences';

const readyFrameKeys = new Set<string>();
const inFlightBatches = new Map<string, Promise<number[]>>();
const frameListeners = new Set<() => void>();

function notifyFrameListeners(): void {
  frameListeners.forEach((listener) => {
    try {
      listener();
    } catch {
      // ignore subscriber callback error
    }
  });
}

export function subscribeFramePrewarm(listener: () => void): () => void {
  frameListeners.add(listener);
  return () => {
    frameListeners.delete(listener);
  };
}

export function getSavedHookFramePrefs(): { hookMode: HookModeOption; hookTeaserFrameTime: number } {
  try {
    const raw = localStorage.getItem(STUDIO_PREFS_STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as { hookMode?: HookModeOption; hookTeaserFrameTime?: number };
      return {
        hookMode: parsed.hookMode === 'teaser_frame' ? 'teaser_frame' : 'normal',
        hookTeaserFrameTime: typeof parsed.hookTeaserFrameTime === 'number' ? parsed.hookTeaserFrameTime : 0,
      };
    }
  } catch {
    // ignore storage parse failure
  }
  return { hookMode: 'normal', hookTeaserFrameTime: 0 };
}

export function computeClipFrameTimestamp(
  clip: Pick<ViralClip, 'start_time' | 'end_time'>,
  hookMode: HookModeOption,
  hookTeaserFrameTime: number
): number {
  const clipDur = Math.max(1, (clip.end_time || 0) - (clip.start_time || 0));
  const offset =
    hookMode === 'teaser_frame'
      ? (typeof hookTeaserFrameTime === 'number' ? hookTeaserFrameTime : Math.min(2.0, clipDur * 0.2))
      : Math.min(2.0, clipDur * 0.2);
  return Math.max(0, Math.round((clip.start_time || 0) + offset));
}

export function isClipFrameReady(videoId: string | undefined, sec: number): boolean {
  if (!videoId) return false;
  return readyFrameKeys.has(`${videoId}::${Math.max(0, Math.round(sec))}`);
}

export function getClipFrameUrl(videoId: string, sec: number): string {
  const normalizedSec = Math.max(0, Math.round(sec));
  return `/api/clip-frame?video_id=${encodeURIComponent(videoId)}&timestamp=${normalizedSec}&v=real`;
}

export async function prewarmClipFramesBatch(
  videoId: string | undefined,
  videoUrl: string | undefined,
  timestamps: number[],
  cookies?: string
): Promise<number[]> {
  if (!videoId || !timestamps || timestamps.length === 0) return [];

  const uniqueSecs = Array.from(
    new Set(timestamps.map((ts) => Math.max(0, Math.round(ts))))
  ).sort((a, b) => a - b);

  const missingSecs = uniqueSecs.filter((sec) => !readyFrameKeys.has(`${videoId}::${sec}`));
  if (missingSecs.length === 0) {
    return uniqueSecs;
  }

  const batchKey = `${videoId}::${missingSecs.join(',')}`;
  const existingPromise = inFlightBatches.get(batchKey);
  if (existingPromise) {
    return existingPromise;
  }

  const requestPromise = (async () => {
    try {
      const resp = await fetch('/api/clip-frames/prewarm', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          video_id: videoId,
          video_url: videoUrl || undefined,
          timestamps: missingSecs,
          cookies: cookies || undefined,
        }),
      });
      if (!resp.ok) return [];
      const data = (await resp.json()) as { ready_timestamps?: number[] };
      const ready = Array.isArray(data.ready_timestamps) ? data.ready_timestamps : [];
      if (ready.length > 0) {
        ready.forEach((sec) => readyFrameKeys.add(`${videoId}::${Math.max(0, Math.round(sec))}`));
        notifyFrameListeners();
      }
      return ready;
    } catch {
      return [];
    } finally {
      inFlightBatches.delete(batchKey);
    }
  })();

  inFlightBatches.set(batchKey, requestPromise);
  return requestPromise;
}
