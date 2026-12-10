/**
 * Fast Classical Client-Side Face & Active-Speaker Tracker
 *
 * Runs 100% locally in the browser using YCrCb skin-head spatial clustering +
 * inter-frame motion diff (zero deep learning dependencies or server roundtrips).
 */
import type { FramingKeyframe } from '../types';

export interface DetectedFaceBox {
  found: boolean;
  cx: number; // 0.0 to 1.0 (horizontal center)
  cy: number; // 0.0 to 1.0 (vertical center)
  w: number;  // normalized width
  h: number;  // normalized height
  type: 'face' | 'salient_object';
}

export interface ClientFramingTimelineResult {
  primaryBox: DetectedFaceBox;
  keyframes: FramingKeyframe[];
}

interface CanvasSpeakerCandidate {
  cx: number;
  cy: number;
  w: number;
  h: number;
  score: number;
  motion?: number;
}

const SAMPLE_W = 160;
const SAMPLE_H = 90;

export function mapCxToCropPercent(
  cx: number,
  aspectRatio: string = '9:16',
  cameraZoom: number = 1.0
): number {
  const zoom = Math.max(1.0, Math.min(2.5, Number(cameraZoom || 1.0)));
  let halfW = 0.5 / zoom;
  if (aspectRatio === '9:16' || aspectRatio === '9:16_split' || aspectRatio === '9:16_adaptive') {
    halfW = ((9 / 16) / (16 / 9)) / (2 * zoom);
  } else if (aspectRatio === '1:1') {
    halfW = (1 / (16 / 9)) / (2 * zoom);
  } else if (aspectRatio === '4:3') {
    halfW = ((4 / 3) / (16 / 9)) / (2 * zoom);
  }
  const span = Math.max(0.05, 1.0 - 2.0 * halfW);
  const safeCx = Math.max(halfW, Math.min(1.0 - halfW, cx));
  const ratio = Math.max(0.0, Math.min(1.0, (safeCx - halfW) / span));
  return Math.round(ratio * 100);
}

function formatCropLabel(cropX: number): string {
  if (cropX >= 45 && cropX <= 55) return `Tengah (${cropX}%)`;
  if (cropX < 45) return `Fokus Kiri (${cropX}%)`;
  return `Fokus Kanan (${cropX}%)`;
}

/**
 * Extracts per-speaker horizontal skin-head clusters (instead of averaging two co-hosts
 * into empty wall space between them) and computes luma grayscale buffer for motion diff.
 */
function analyzeCanvasSkinClusters(
  ctx: CanvasRenderingContext2D
): { candidates: CanvasSpeakerCandidate[]; gray: Uint8Array } {
  const imgData = ctx.getImageData(0, 0, SAMPLE_W, SAMPLE_H);
  const data = imgData.data;
  const gray = new Uint8Array(SAMPLE_W * SAMPLE_H);

  const numBins = 20; // 8px wide vertical strips
  const binW = SAMPLE_W / numBins;
  const binWeight = new Float32Array(numBins);
  const binSumX = new Float32Array(numBins);
  const binSumY = new Float32Array(numBins);
  const binMinY = new Float32Array(numBins).fill(SAMPLE_H);
  const binMaxY = new Float32Array(numBins).fill(0);

  const maxRow = Math.floor(SAMPLE_H * 0.72);
  let totalSkinPixels = 0;

  for (let y = 0; y < SAMPLE_H; y++) {
    for (let x = 0; x < SAMPLE_W; x++) {
      const idx = (y * SAMPLE_W + x) * 4;
      const r = data[idx];
      const g = data[idx + 1];
      const b = data[idx + 2];
      const luma = 0.299 * r + 0.587 * g + 0.114 * b;
      gray[y * SAMPLE_W + x] = luma;

      if (y < 4 || y >= maxRow || x < 4 || x >= SAMPLE_W - 4) continue;

      const cr = 128 + 0.5 * r - 0.418688 * g - 0.081312 * b;
      const cb = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b;
      const isSkin =
        luma >= 36 &&
        cr >= 131 && cr <= 175 &&
        cb >= 75 && cb <= 131 &&
        r > g && r > b && r - g >= 10;

      if (isSkin) {
        totalSkinPixels++;
        const bin = Math.min(numBins - 1, Math.floor(x / binW));
        // Subtle vertical gradient texture signal (helps reject flat walls)
        const upIdx = Math.max(0, y - 1) * SAMPLE_W + x;
        const grad = Math.abs(luma - gray[upIdx]);
        const pxWeight = 1.0 + Math.min(1.5, grad * 0.08);
        binWeight[bin] += pxWeight;
        binSumX[bin] += x * pxWeight;
        binSumY[bin] += y * pxWeight;
        if (y < binMinY[bin]) binMinY[bin] = y;
        if (y > binMaxY[bin]) binMaxY[bin] = y;
      }
    }
  }

  // Guard against wall/warm-scene flood (>38% skin)
  if (totalSkinPixels > SAMPLE_W * SAMPLE_H * 0.38) {
    return { candidates: [], gray };
  }

  // Group contiguous active bins into separate speaker clusters
  const candidates: CanvasSpeakerCandidate[] = [];
  let b = 0;
  while (b < numBins) {
    if (binWeight[b] < 6) {
      b++;
      continue;
    }
    const startBin = b;
    let cWeight = 0;
    let cSumX = 0;
    let cSumY = 0;
    let cMinY = SAMPLE_H;
    let cMaxY = 0;

    while (b < numBins && binWeight[b] >= 6) {
      cWeight += binWeight[b];
      cSumX += binSumX[b];
      cSumY += binSumY[b];
      if (binMinY[b] < cMinY) cMinY = binMinY[b];
      if (binMaxY[b] > cMaxY) cMaxY = binMaxY[b];
      b++;
    }
    const spanBins = b - startBin;
    const normW = Math.max(0.05, (spanBins * binW) / SAMPLE_W);
    const normH = Math.max(0.06, (cMaxY - cMinY + 2) / SAMPLE_H);
    const cx = (cSumX / cWeight) / SAMPLE_W;
    const cy = (cSumY / cWeight) / SAMPLE_H;

    if (cWeight >= 14 && normW <= 0.40 && cy <= 0.68) {
      candidates.push({
        cx: Math.max(0.16, Math.min(0.84, cx)),
        cy: Math.max(0.12, Math.min(0.70, cy)),
        w: normW,
        h: normH,
        score: cWeight,
      });
    }
  }

  return { candidates, gray };
}

function computeCandidateMotion(
  prevGray: Uint8Array | null,
  currGray: Uint8Array,
  cand: CanvasSpeakerCandidate
): number {
  if (!prevGray) return 0;
  const x0 = Math.max(0, Math.floor((cand.cx - cand.w * 0.6) * SAMPLE_W));
  const x1 = Math.min(SAMPLE_W, Math.ceil((cand.cx + cand.w * 0.6) * SAMPLE_W));
  const y0 = Math.max(0, Math.floor((cand.cy - cand.h * 0.2) * SAMPLE_H));
  const y1 = Math.min(SAMPLE_H, Math.ceil((cand.cy + cand.h * 0.7) * SAMPLE_H));
  if (x1 <= x0 || y1 <= y0) return 0;

  let diffSum = 0;
  let pixels = 0;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = y * SAMPLE_W + x;
      diffSum += Math.abs(currGray[idx] - prevGray[idx]);
      pixels++;
    }
  }
  return pixels > 0 ? diffSum / pixels : 0;
}

function computeFrameMeanDiff(prevGray: Uint8Array | null, currGray: Uint8Array): number {
  if (!prevGray) return 0;
  let total = 0;
  for (let i = 0; i < currGray.length; i++) {
    total += Math.abs(currGray[i] - prevGray[i]);
  }
  return total / currGray.length;
}

interface ShapeFaceResult {
  boundingBox: { x: number; y: number; width: number; height: number };
}

type BrowserFaceDetectorCtor = new (opts: { fastMode: boolean; maxDetectedFaces: number }) => {
  detect: (el: HTMLVideoElement) => Promise<ShapeFaceResult[]>;
};

export async function detectFaceClientSide(
  videoElement: HTMLVideoElement | null,
  facecamPosition: string = 'auto',
  streamerPreset: string = 'none'
): Promise<DetectedFaceBox> {
  if (facecamPosition === 'left') {
    return { found: true, cx: 0.28, cy: 0.35, w: 0.25, h: 0.35, type: 'face' };
  }
  if (facecamPosition === 'right') {
    return { found: true, cx: 0.72, cy: 0.35, w: 0.25, h: 0.35, type: 'face' };
  }
  if (facecamPosition === 'center') {
    return { found: true, cx: 0.50, cy: 0.35, w: 0.25, h: 0.35, type: 'face' };
  }

  const isStreamer = streamerPreset === 'split_top_cam' || streamerPreset === 'pip_corner';
  if (!videoElement || videoElement.readyState < 2 || videoElement.videoWidth === 0) {
    return {
      found: false,
      cx: isStreamer ? 0.85 : 0.50,
      cy: isStreamer ? 0.78 : 0.35,
      w: 0.25,
      h: 0.35,
      type: 'face',
    };
  }

  const vWidth = videoElement.videoWidth;
  const vHeight = videoElement.videoHeight;

  // 1. Native Browser Shape Detection API (if exposed)
  const FaceDetectorCtor = (window as Window & { FaceDetector?: BrowserFaceDetectorCtor }).FaceDetector;
  if (typeof FaceDetectorCtor === 'function') {
    try {
      const detector = new FaceDetectorCtor({ fastMode: true, maxDetectedFaces: 3 });
      const faces = await detector.detect(videoElement);
      if (faces && faces.length > 0) {
        const largestFace = faces.reduce((best, cur) => {
          const area = cur.boundingBox.width * cur.boundingBox.height;
          const bestArea = best.boundingBox.width * best.boundingBox.height;
          return area > bestArea ? cur : best;
        }, faces[0]);

        const box = largestFace.boundingBox;
        return {
          found: true,
          cx: Math.max(0.16, Math.min(0.84, (box.x + box.width / 2) / vWidth)),
          cy: Math.max(0.15, Math.min(0.75, (box.y + box.height / 2) / vHeight)),
          w: box.width / vWidth,
          h: box.height / vHeight,
          type: 'face',
        };
      }
    } catch {
      // Fall back to classical canvas clustering
    }
  }

  // 2. Classical YCrCb Skin-Head Spatial Clustering (no midpoint averaging of co-hosts!)
  try {
    const canvas = document.createElement('canvas');
    canvas.width = SAMPLE_W;
    canvas.height = SAMPLE_H;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) {
      return { found: false, cx: 0.50, cy: 0.35, w: 0.25, h: 0.35, type: 'face' };
    }

    ctx.drawImage(videoElement, 0, 0, SAMPLE_W, SAMPLE_H);
    const { candidates } = analyzeCanvasSkinClusters(ctx);
    if (candidates.length > 0) {
      const best = candidates.reduce((a, b) => (b.score > a.score ? b : a), candidates[0]);
      return {
        found: true,
        cx: best.cx,
        cy: best.cy,
        w: best.w,
        h: best.h,
        type: 'face',
      };
    }
  } catch {
    // Ignore canvas errors on tainted frames
  }

  return { found: false, cx: 0.50, cy: 0.35, w: 0.25, h: 0.35, type: 'face' };
}

export function mapCxToSplitBoxCropPercent(
  cx: number,
  boxZoom: number = 1.25
): number {
  const z = Math.max(1.0, Math.min(2.5, Number(boxZoom || 1.25)));
  const halfW = Math.min(0.45, ((9 / 8) / (16 / 9)) / (2 * z));
  const span = Math.max(0.05, 1.0 - 2.0 * halfW);
  const safeCx = Math.max(halfW, Math.min(1.0 - halfW, cx));
  const ratio = Math.max(0.0, Math.min(1.0, (safeCx - halfW) / span));
  return Math.round(ratio * 100);
}

interface ClientRawSample {
  t: number;
  isCut: boolean;
  candidates: CanvasSpeakerCandidate[];
  best: CanvasSpeakerCandidate;
}

const clientRawObsCache = new Map<string, { firstBox: DetectedFaceBox; samples: ClientRawSample[] }>();

function extractClientDuoPair(candidates: CanvasSpeakerCandidate[]): { isDuo: boolean; leftCx: number; rightCx: number } {
  const fg = candidates
    .filter((c) => c.cy <= 0.65 && c.w >= 0.045)
    .sort((a, b) => b.score - a.score);
  const distinct: CanvasSpeakerCandidate[] = [];
  for (const c of fg) {
    if (!distinct.some((d) => Math.abs(d.cx - c.cx) < 0.14)) {
      distinct.push(c);
    }
    if (distinct.length >= 2) break;
  }
  if (distinct.length < 2) {
    return { isDuo: false, leftCx: candidates[0]?.cx ?? 0.5, rightCx: candidates[0]?.cx ?? 0.5 };
  }
  distinct.sort((a, b) => a.cx - b.cx);
  const sep = distinct[1].cx - distinct[0].cx;
  if (sep < 0.14) {
    return { isDuo: false, leftCx: distinct[0].cx, rightCx: distinct[1].cx };
  }
  return { isDuo: true, leftCx: distinct[0].cx, rightCx: distinct[1].cx };
}

function buildSplitBoxMetrics(
  duoSamples: Array<{ leftCx: number; rightCx: number; bestCx: number }>,
  fallbackBestCx: number,
  aspectRatio: string,
  cameraZoom: number
) {
  const sortedB = [...duoSamples.map((d) => d.bestCx)].sort((a, b) => a - b);
  const medB = sortedB.length > 0 ? sortedB[Math.floor(sortedB.length / 2)] : fallbackBestCx;
  const cropX = mapCxToCropPercent(medB, aspectRatio, cameraZoom);
  if (duoSamples.length === 0) {
    const soloBox = mapCxToSplitBoxCropPercent(medB, 1.25);
    return {
      cropX,
      topCropX: soloBox,
      bottomCropX: soloBox >= 55 ? 30 : 70,
      splitZoom: 1.25,
    };
  }
  const sortedL = duoSamples.map((d) => d.leftCx).sort((a, b) => a - b);
  const sortedR = duoSamples.map((d) => d.rightCx).sort((a, b) => a - b);
  const medL = sortedL[Math.floor(sortedL.length / 2)];
  const medR = sortedR[Math.floor(sortedR.length / 2)];
  const sep = Math.max(0.14, medR - medL);
  const splitZoom = sep < 0.52
    ? Number(Math.max(1.25, Math.min(1.85, 0.3164 / Math.max(0.14, sep * 0.52))).toFixed(2))
    : 1.25;
  return {
    cropX,
    topCropX: mapCxToSplitBoxCropPercent(medL, splitZoom),
    bottomCropX: mapCxToSplitBoxCropPercent(medR, splitZoom),
    splitZoom,
  };
}

function deriveClientTimelineFromSamples(
  samples: ClientRawSample[],
  firstBox: DetectedFaceBox,
  dur: number,
  aspectRatio: string,
  cameraZoom: number
): ClientFramingTimelineResult {
  if (samples.length === 0) {
    const fallbackKf: FramingKeyframe = {
      id: `kf_auto_${Date.now()}_0`,
      startTime: 0,
      endTime: Number(dur.toFixed(1)),
      cropX: 50,
      label: 'Tengah (50%)',
      ...(aspectRatio === '9:16_adaptive' ? { layoutType: 'full' as const, fullFocusTarget: 'top' as const, topCropX: 50, bottomCropX: 70 } : {}),
      ...(aspectRatio === '9:16_split' ? { layoutType: 'split' as const, topCropX: 30, bottomCropX: 70, topZoom: 1.25, bottomZoom: 1.25 } : {}),
    };
    return { primaryBox: firstBox, keyframes: [fallbackKf] };
  }

  if (aspectRatio === '9:16_split') {
    const duoList = samples
      .map((s) => ({ ...extractClientDuoPair(s.candidates), bestCx: s.best.cx }))
      .filter((d) => d.isDuo);
    const sb = buildSplitBoxMetrics(duoList, samples[0].best.cx, aspectRatio, cameraZoom);
    return {
      primaryBox: firstBox,
      keyframes: [{
        id: `kf_auto_${Date.now()}_0`,
        startTime: 0,
        endTime: Number(dur.toFixed(1)),
        cropX: sb.cropX,
        topCropX: sb.topCropX,
        bottomCropX: sb.bottomCropX,
        topZoom: sb.splitZoom,
        bottomZoom: sb.splitZoom,
        layoutType: 'split',
        label: `Split Duo (${sb.topCropX}%/${sb.bottomCropX}%)`,
      }],
    };
  }

  const rawCrops = samples.map((pt) => mapCxToCropPercent(pt.best.cx, aspectRatio, cameraZoom));
  const fullSegs: FramingKeyframe[] = [];
  let activeCrop = rawCrops[0];
  let segStart = 0;
  let pendingCrop: number | null = null;
  let pendingHits = 0;

  for (let i = 1; i < samples.length; i++) {
    const pct = rawCrops[i];
    const pt = samples[i];
    if (Math.abs(pct - activeCrop) <= 8) {
      pendingCrop = null;
      pendingHits = 0;
      continue;
    }
    if (pendingCrop !== null && Math.abs(pct - pendingCrop) <= 10) {
      pendingHits++;
    } else {
      pendingCrop = pct;
      pendingHits = 1;
    }
    const reqHits = pt.isCut ? 1 : 2;
    if (pendingHits >= reqHits && pt.t - segStart >= 1.3) {
      const cutT = Number(Math.max(segStart + 1.3, pt.t).toFixed(1));
      if (cutT < dur - 0.6) {
        fullSegs.push({
          id: `kf_auto_${Date.now()}_${fullSegs.length}`,
          startTime: Number(segStart.toFixed(1)),
          endTime: cutT,
          cropX: activeCrop,
          label: formatCropLabel(activeCrop),
        });
        segStart = cutT;
        activeCrop = pendingCrop;
      }
      pendingCrop = null;
      pendingHits = 0;
    }
  }
  fullSegs.push({
    id: `kf_auto_${Date.now()}_${fullSegs.length}`,
    startTime: Number(segStart.toFixed(1)),
    endTime: Number(dur.toFixed(1)),
    cropX: activeCrop,
    label: formatCropLabel(activeCrop),
  });

  if (aspectRatio !== '9:16_adaptive') {
    return { primaryBox: firstBox, keyframes: fullSegs };
  }

  const rows = samples.map((s) => {
    const duo = extractClientDuoPair(s.candidates);
    return { ...s, ...duo, mode: (duo.isDuo ? 'split' : 'full') as 'split' | 'full' };
  });

  const spans: Array<{ st: number; et: number; mode: 'split' | 'full'; rows: typeof rows }> = [];
  let actMode = rows[0].mode;
  let spanStart = 0;
  let spanRows = [rows[0]];
  let pendMode: 'split' | 'full' | null = null;
  let pendCount = 0;
  let pendStart = 0;
  let pendRows: typeof rows = [];

  for (let i = 1; i < rows.length; i++) {
    const r = rows[i];
    if (r.mode === actMode) {
      spanRows.push(r);
      pendMode = null;
      pendCount = 0;
      pendRows = [];
      continue;
    }
    if (pendMode === r.mode) {
      pendCount++;
      pendRows.push(r);
    } else {
      pendMode = r.mode;
      pendCount = 1;
      pendStart = r.t;
      pendRows = [r];
    }
    const req = r.isCut ? 1 : 2;
    const minHold = r.isCut ? 0.35 : 1.5;
    if (pendCount >= req && r.t - spanStart >= minHold) {
      const cutT = Number(Math.max(spanStart + minHold, r.isCut ? r.t : pendStart).toFixed(1));
      if (cutT < dur - 0.5) {
        spans.push({ st: spanStart, et: cutT, mode: actMode, rows: spanRows });
        spanStart = cutT;
        actMode = pendMode;
        spanRows = [...pendRows];
        pendMode = null;
        pendCount = 0;
        pendRows = [];
      }
    }
  }
  spans.push({ st: spanStart, et: Number(dur.toFixed(1)), mode: actMode, rows: spanRows });

  const adaptiveKfs: FramingKeyframe[] = [];
  for (const sp of spans) {
    if (sp.et - sp.st < 0.25) continue;
    if (sp.mode === 'split') {
      const duoRows = sp.rows.filter((x) => x.isDuo).map((x) => ({ leftCx: x.leftCx, rightCx: x.rightCx, bestCx: x.best.cx }));
      const sb = buildSplitBoxMetrics(duoRows, sp.rows[0]?.best.cx ?? 0.5, aspectRatio, cameraZoom);
      adaptiveKfs.push({
        id: `kf_auto_${Date.now()}_${adaptiveKfs.length}`,
        startTime: Number(sp.st.toFixed(1)),
        endTime: Number(sp.et.toFixed(1)),
        cropX: sb.cropX,
        topCropX: sb.topCropX,
        bottomCropX: sb.bottomCropX,
        topZoom: sb.splitZoom,
        bottomZoom: sb.splitZoom,
        layoutType: 'split',
        fullFocusTarget: 'top',
        label: `Split Duo (${sb.topCropX}%/${sb.bottomCropX}%)`,
      });
    } else {
      const overlaps = fullSegs.filter((f) => Math.min(sp.et, f.endTime) - Math.max(sp.st, f.startTime) >= 0.25);
      if (overlaps.length > 0) {
        for (const f of overlaps) {
          adaptiveKfs.push({
            ...f,
            id: `kf_auto_${Date.now()}_${adaptiveKfs.length}`,
            startTime: Number(Math.max(sp.st, f.startTime).toFixed(1)),
            endTime: Number(Math.min(sp.et, f.endTime).toFixed(1)),
            layoutType: 'full',
            fullFocusTarget: 'top',
            topCropX: f.cropX,
            bottomCropX: 70,
          });
        }
      } else {
        const cropX = mapCxToCropPercent(sp.rows[0]?.best.cx ?? 0.5, aspectRatio, cameraZoom);
        adaptiveKfs.push({
          id: `kf_auto_${Date.now()}_${adaptiveKfs.length}`,
          startTime: Number(sp.st.toFixed(1)),
          endTime: Number(sp.et.toFixed(1)),
          cropX,
          layoutType: 'full',
          fullFocusTarget: 'top',
          topCropX: cropX,
          bottomCropX: 70,
          label: formatCropLabel(cropX),
        });
      }
    }
  }
  if (adaptiveKfs.length > 0) {
    adaptiveKfs[0].startTime = 0;
    adaptiveKfs[adaptiveKfs.length - 1].endTime = Number(dur.toFixed(1));
  }
  return {
    primaryBox: firstBox,
    keyframes: adaptiveKfs.length > 0 ? adaptiveKfs : fullSegs,
  };
}

/**
 * Analyzes `[clipStart, clipEnd]` of a local `blob:` video using a hidden detached video element
 * so active Live Preview playback never stutters.
 */
export async function analyzeVideoFramingClientSide(
  videoUrl: string,
  clipStart: number,
  clipEnd: number,
  aspectRatio: string = '9:16',
  cameraZoom: number = 1.0,
  forceRetrack: boolean = false
): Promise<ClientFramingTimelineResult | null> {
  const dur = Math.max(1.0, clipEnd - clipStart);
  if (!videoUrl) return null;

  const rawCacheKey = `${videoUrl}__${clipStart.toFixed(1)}__${clipEnd.toFixed(1)}`;
  if (!forceRetrack) {
    const cachedRaw = clientRawObsCache.get(rawCacheKey);
    if (cachedRaw) {
      return deriveClientTimelineFromSamples(cachedRaw.samples, cachedRaw.firstBox, dur, aspectRatio, cameraZoom);
    }
  }

  const probe = document.createElement('video');
  probe.muted = true;
  probe.playsInline = true;
  probe.preload = 'auto';
  probe.src = videoUrl;

  const seekTo = (sec: number) =>
    new Promise<boolean>((resolve) => {
      let settled = false;
      const done = (ok: boolean) => {
        if (settled) return;
        settled = true;
        probe.onseeked = null;
        probe.onerror = null;
        resolve(ok);
      };
      const timer = window.setTimeout(() => done(false), 1800);
      probe.onseeked = () => {
        window.clearTimeout(timer);
        done(true);
      };
      probe.onerror = () => {
        window.clearTimeout(timer);
        done(false);
      };
      probe.currentTime = sec;
    });

  try {
    await new Promise<void>((resolve, reject) => {
      if (probe.readyState >= 1) {
        resolve();
        return;
      }
      const timer = window.setTimeout(() => reject(new Error('timeout')), 3500);
      probe.onloadedmetadata = () => {
        window.clearTimeout(timer);
        resolve();
      };
      probe.onerror = () => {
        window.clearTimeout(timer);
        reject(new Error('load error'));
      };
    });

    const canvas = document.createElement('canvas');
    canvas.width = SAMPLE_W;
    canvas.height = SAMPLE_H;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;

    const numSamples = Math.max(8, Math.min(28, Math.round(dur / 3.0) + 2));
    const rawSamples: ClientRawSample[] = [];
    let prevGray: Uint8Array | null = null;
    let firstBox: DetectedFaceBox | null = null;

    for (let i = 0; i < numSamples; i++) {
      const relT = Math.min(Math.max(0.2, (i * Math.max(0.5, dur - 0.5)) / Math.max(1, numSamples - 1)), Math.max(0.2, dur - 0.1));
      const ok = await seekTo(clipStart + relT);
      if (!ok || probe.videoWidth === 0) continue;

      ctx.drawImage(probe, 0, 0, SAMPLE_W, SAMPLE_H);
      const { candidates, gray } = analyzeCanvasSkinClusters(ctx);
      const isCut = computeFrameMeanDiff(prevGray, gray) > 26;

      if (candidates.length > 0) {
        let best = candidates[0];
        let bestScore = -1;
        for (const c of candidates) {
          const mot = !isCut ? computeCandidateMotion(prevGray, gray, c) : 0;
          const total = c.score * (0.75 + Math.min(2.6, mot * 0.2));
          if (total > bestScore) {
            bestScore = total;
            best = c;
          }
        }
        if (!firstBox) {
          firstBox = { found: true, cx: best.cx, cy: best.cy, w: best.w, h: best.h, type: 'face' };
        }
        rawSamples.push({ t: relT, isCut, candidates, best });
      }
      prevGray = gray;
    }

    const resolvedBox: DetectedFaceBox = firstBox || { found: rawSamples.length > 0, cx: 0.5, cy: 0.35, w: 0.25, h: 0.35, type: 'face' };
    clientRawObsCache.set(rawCacheKey, { firstBox: resolvedBox, samples: rawSamples });
    return deriveClientTimelineFromSamples(rawSamples, resolvedBox, dur, aspectRatio, cameraZoom);
  } catch {
    return null;
  } finally {
    probe.removeAttribute('src');
    probe.load();
  }
}
