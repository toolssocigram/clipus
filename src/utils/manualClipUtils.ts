import type { HeatmapPoint, TranscriptLine, ViralClip } from '../types';

export interface RetentionPeak {
  peakTime: number;
  startTime: number;
  endTime: number;
  valuePct: number;
}

export interface RangeRetentionStats {
  hasHeatmapData: boolean;
  avgPct: number;
  peakPct: number;
  peakTime: number | null;
  score: number;
}

/** Formats seconds into `M:SS` or `H:MM:SS` clock notation. */
export function formatClockTime(secs: number): string {
  const safe = Number.isFinite(secs) && secs > 0 ? Math.floor(secs) : 0;
  const h = Math.floor(safe / 3600);
  const m = Math.floor((safe % 3600) / 60);
  const s = safe % 60;
  if (h > 0) {
    return `${h}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
  }
  return `${m}:${s.toString().padStart(2, '0')}`;
}

/** Parses `SS`, `MM:SS`, or `HH:MM:SS` into total seconds; returns null if invalid. */
export function parseFlexibleTime(val: string): number | null {
  const clean = (val || '').trim();
  if (!clean) return null;
  if (/^\d+(\.\d+)?$/.test(clean)) {
    return parseFloat(clean);
  }
  const parts = clean.split(':').map((p) => p.trim());
  if (parts.length < 2 || parts.length > 3 || parts.some((p) => p === '' || !/^\d+(\.\d+)?$/.test(p))) {
    return null;
  }
  const nums = parts.map(Number);
  if (nums.some((n) => !Number.isFinite(n) || n < 0)) return null;
  if (nums.length === 2) {
    return nums[0] * 60 + nums[1];
  }
  return nums[0] * 3600 + nums[1] * 60 + nums[2];
}

/** Computes overlap-weighted average and peak viewer retention (%) within [start, end]. */
export function computeRangeRetentionStats(
  start: number,
  end: number,
  heatmap: HeatmapPoint[] = []
): RangeRetentionStats {
  if (!heatmap || heatmap.length === 0 || end <= start) {
    return {
      hasHeatmapData: false,
      avgPct: 0,
      peakPct: 0,
      peakTime: null,
      score: 75,
    };
  }

  let weightedSum = 0;
  let totalOverlap = 0;
  let maxVal = -1;
  let maxTime: number | null = null;

  for (const pt of heatmap) {
    const ptStart = Number(pt.start_time) || 0;
    const ptEnd = Math.max(ptStart + 0.1, Number(pt.end_time) || ptStart + 1);
    const overlap = Math.min(end, ptEnd) - Math.max(start, ptStart);
    if (overlap > 0) {
      const val = Math.max(0, Math.min(1, Number(pt.value) || 0));
      weightedSum += val * overlap;
      totalOverlap += overlap;
      if (val > maxVal) {
        maxVal = val;
        maxTime = (Math.max(start, ptStart) + Math.min(end, ptEnd)) / 2;
      }
    }
  }

  if (totalOverlap <= 0) {
    // Fallback to nearest point midpoint if segments have slight gaps
    const mid = (start + end) / 2;
    let nearest = heatmap[0];
    let bestDist = Infinity;
    for (const pt of heatmap) {
      const ptMid = ((Number(pt.start_time) || 0) + (Number(pt.end_time) || 0)) / 2;
      const d = Math.abs(ptMid - mid);
      if (d < bestDist) {
        bestDist = d;
        nearest = pt;
      }
    }
    const val = Math.max(0, Math.min(1, Number(nearest.value) || 0));
    const pct = Math.round(val * 100);
    return {
      hasHeatmapData: true,
      avgPct: pct,
      peakPct: pct,
      peakTime: ((Number(nearest.start_time) || 0) + (Number(nearest.end_time) || 0)) / 2,
      score: Math.max(15, Math.min(100, pct)),
    };
  }

  const avgPct = Math.round((weightedSum / totalOverlap) * 100);
  const peakPct = Math.round(Math.max(0, maxVal) * 100);
  // Weighted score prioritizes peak retention while reflecting sustained interest
  const blended = Math.round(peakPct * 0.65 + avgPct * 0.35);
  return {
    hasHeatmapData: true,
    avgPct,
    peakPct,
    peakTime: maxTime,
    score: Math.max(15, Math.min(100, blended)),
  };
}

/** Finds non-overlapping highest retention peaks inside [rangeStart, rangeEnd]. */
export function extractTopRetentionPeaks(
  heatmap: HeatmapPoint[] = [],
  duration: number,
  maxPeaks = 8,
  minSpacingSec = 25,
  rangeStart = 0,
  rangeEnd?: number
): RetentionPeak[] {
  if (!heatmap || heatmap.length === 0) return [];
  const effectiveEnd = rangeEnd && rangeEnd > rangeStart ? rangeEnd : duration || Infinity;

  const candidates = heatmap
    .map((pt) => {
      const s = Number(pt.start_time) || 0;
      const e = Math.max(s + 1, Number(pt.end_time) || s + 5);
      const mid = (s + e) / 2;
      return {
        startTime: s,
        endTime: e,
        peakTime: mid,
        valuePct: Math.round(Math.max(0, Math.min(1, Number(pt.value) || 0)) * 100),
      };
    })
    .filter((pt) => pt.peakTime >= rangeStart && pt.peakTime <= effectiveEnd && pt.valuePct > 0)
    .sort((a, b) => b.valuePct - a.valuePct);

  const selected: RetentionPeak[] = [];
  for (const cand of candidates) {
    if (selected.some((existing) => Math.abs(existing.peakTime - cand.peakTime) < minSpacingSec)) {
      continue;
    }
    selected.push(cand);
    if (selected.length >= maxPeaks) break;
  }
  return selected;
}

/** Collects transcript dialogue overlapping [start, end] and sample quotes. */
export function extractTranscriptSlice(
  transcript: TranscriptLine[] = [],
  start: number,
  end: number
): { text: string; keyQuotes: string[] } {
  if (!transcript || transcript.length === 0) {
    return { text: '', keyQuotes: [] };
  }
  const overlapping = transcript.filter((line) => Math.max(line.start, start) < Math.min(line.end, end));
  if (overlapping.length === 0) {
    return { text: '', keyQuotes: [] };
  }
  const cleanedLines = overlapping.map((l) => (l.text || '').trim()).filter(Boolean);
  const fullText = cleanedLines.join(' ').trim();

  const quotes: string[] = [];
  if (fullText) {
    quotes.push(fullText.length > 90 ? `${fullText.slice(0, 87).trim()}...` : fullText);
  }
  return { text: fullText, keyQuotes: quotes };
}

export interface BuildManualClipParams {
  startTime: number;
  endTime: number;
  title?: string;
  clipIndex?: number;
  duration: number;
  heatmap?: HeatmapPoint[];
  transcript?: TranscriptLine[];
  captionPrefix?: string;
}

/** Creates a complete ViralClip record backed by heatmap retention stats & transcript slice. */
export function buildManualClipObject({
  startTime,
  endTime,
  title,
  clipIndex = 1,
  duration,
  heatmap = [],
  transcript = [],
  captionPrefix = 'Manual highlight',
}: BuildManualClipParams): ViralClip {
  const maxDur = duration > 0 ? duration : Math.max(endTime, 1);
  const start = Math.max(0, Math.round(Math.min(startTime, maxDur - 1) * 100) / 100);
  const end = Math.min(maxDur, Math.max(start + 1, Math.round(endTime * 100) / 100));

  const retention = computeRangeRetentionStats(start, end, heatmap);
  const { text, keyQuotes } = extractTranscriptSlice(transcript, start, end);
  const fallbackLabel = `Manual Clip #${clipIndex}`;
  const cleanTitle = (title || '').trim() || fallbackLabel;
  const hookTime =
    retention.peakTime !== null && retention.peakTime >= start && retention.peakTime <= end
      ? Math.round(retention.peakTime * 100) / 100
      : start;

  const snippet = text ? (text.length > 85 ? `${text.slice(0, 82).trim()}...` : text) : `${formatClockTime(start)} - ${formatClockTime(end)}`;

  return {
    title: cleanTitle,
    start_time: start,
    end_time: end,
    hook_time: hookTime,
    virality_score: retention.score,
    key_quotes: keyQuotes,
    transcript: text,
    title_suggestion: cleanTitle,
    caption_suggestion: `${captionPrefix} (${formatClockTime(start)} - ${formatClockTime(end)}): ${snippet} #shorts #clips`,
    hashtag_suggestion: '#shorts #reels #clips',
  };
}

/** Generates non-overlapping manual clips centered around top heatmap retention spikes. */
export function generateClipsFromRetentionPeaks(params: {
  count: number;
  clipDurationSec: number;
  rangeStart: number;
  rangeEnd: number;
  totalDuration: number;
  heatmap: HeatmapPoint[];
  transcript?: TranscriptLine[];
  startingIndex?: number;
  titlePrefix?: string;
}): ViralClip[] {
  const {
    count,
    clipDurationSec,
    rangeStart,
    rangeEnd,
    totalDuration,
    heatmap,
    transcript = [],
    startingIndex = 1,
    titlePrefix = 'Retention Pick',
  } = params;

  const safeStart = Math.max(0, rangeStart);
  const safeEnd = Math.min(totalDuration > 0 ? totalDuration : rangeEnd, Math.max(safeStart + 5, rangeEnd));
  const targetDur = Math.max(5, Math.min(clipDurationSec, safeEnd - safeStart));
  const spacing = Math.max(15, targetDur * 0.85);
  const peaks = extractTopRetentionPeaks(heatmap, totalDuration, count * 2, spacing, safeStart, safeEnd);

  const clips: ViralClip[] = [];
  for (const peak of peaks) {
    if (clips.length >= count) break;
    // Place peak ~20% into the clip so viewer gets natural setup before the highlight
    let cStart = Math.max(safeStart, peak.peakTime - targetDur * 0.2);
    let cEnd = cStart + targetDur;
    if (cEnd > safeEnd) {
      cEnd = safeEnd;
      cStart = Math.max(safeStart, cEnd - targetDur);
    }

    const overlapsExisting = clips.some(
      (c) => Math.min(c.end_time, cEnd) - Math.max(c.start_time, cStart) > targetDur * 0.35
    );
    if (overlapsExisting) continue;

    clips.push(
      buildManualClipObject({
        startTime: cStart,
        endTime: cEnd,
        title: `${titlePrefix} #${startingIndex + clips.length}`,
        clipIndex: startingIndex + clips.length,
        duration: totalDuration,
        heatmap,
        transcript,
      })
    );
  }

  return clips.sort((a, b) => a.start_time - b.start_time);
}

/** Generates sequential clips either by splitting [rangeStart, rangeEnd] equally or stepping by fixed duration. */
export function generateSequentialManualClips(params: {
  mode: 'split_equal' | 'fixed_step';
  count: number;
  clipDurationSec: number;
  rangeStart: number;
  rangeEnd: number;
  totalDuration: number;
  heatmap: HeatmapPoint[];
  transcript?: TranscriptLine[];
  startingIndex?: number;
  titlePrefix?: string;
}): ViralClip[] {
  const {
    mode,
    count,
    clipDurationSec,
    rangeStart,
    rangeEnd,
    totalDuration,
    heatmap,
    transcript = [],
    startingIndex = 1,
    titlePrefix = 'Manual Clip',
  } = params;

  const safeStart = Math.max(0, rangeStart);
  const safeEnd = Math.min(totalDuration > 0 ? totalDuration : rangeEnd, Math.max(safeStart + 2, rangeEnd));
  const span = safeEnd - safeStart;
  if (span < 2 || count < 1) return [];

  const clips: ViralClip[] = [];
  if (mode === 'split_equal') {
    const segLen = span / count;
    for (let i = 0; i < count; i++) {
      const cStart = safeStart + i * segLen;
      const cEnd = i === count - 1 ? safeEnd : safeStart + (i + 1) * segLen;
      if (cEnd - cStart < 2) continue;
      clips.push(
        buildManualClipObject({
          startTime: cStart,
          endTime: cEnd,
          title: `${titlePrefix} #${startingIndex + clips.length}`,
          clipIndex: startingIndex + clips.length,
          duration: totalDuration,
          heatmap,
          transcript,
        })
      );
    }
    return clips;
  }

  const stepDur = Math.max(5, clipDurationSec);
  for (let i = 0; i < count; i++) {
    const cStart = safeStart + i * stepDur;
    if (cStart >= safeEnd - 1) break;
    const cEnd = Math.min(safeEnd, cStart + stepDur);
    if (cEnd - cStart < 2) break;
    clips.push(
      buildManualClipObject({
        startTime: cStart,
        endTime: cEnd,
        title: `${titlePrefix} #${startingIndex + clips.length}`,
        clipIndex: startingIndex + clips.length,
        duration: totalDuration,
        heatmap,
        transcript,
      })
    );
  }
  return clips;
}
