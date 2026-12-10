import { getFontFamilyWithFallback, getFontWeightForFamily } from '../services/captionUtils';
import type { AspectRatioOption, BackgroundStyle } from '../types';

export type ThumbnailOutputMode = 'canvas' | 'youtube_16_9';

export interface ThumbnailWatermarkSpec {
  enabled: boolean;
  type: 'image' | 'text' | 'badge';
  text?: string;
  imageUrl?: string;
  xPercent: number;
  yPercent: number;
  sizePercent: number;
  opacityPercent: number;
}

export interface StudioThumbnailCaptureOptions {
  clipTitle: string;
  aspectRatio: AspectRatioOption;
  backgroundStyle: BackgroundStyle;
  cropPercent: number;
  cameraZoom: number;
  outputMode: ThumbnailOutputMode;
  directVideo?: HTMLVideoElement | null;
  podcastCanvas?: HTMLCanvasElement | null;
  isDirectSource: boolean;
  videoId?: string;
  videoUrl?: string;
  currentTimeSec: number;
  cookies?: string;
  isTeaserActive?: boolean;
  teaserImageUrl?: string;
  titleText?: string;
  showTitle?: boolean;
  titleFont?: string;
  titleFontSizePx?: number;
  titleXPercent?: number;
  titleYPercent?: number;
  titleOutlineWidth?: number;
  titleOutlineColor?: string;
  titleBgEnabled?: boolean;
  titleBgColor?: string;
  titleBgOpacity?: number;
  sourceWatermark?: ThumbnailWatermarkSpec;
  creatorWatermark?: ThumbnailWatermarkSpec;
}

export function sanitizeThumbnailBaseName(rawName: string): string {
  return (rawName || '').replace(/[\\/*?:"<>|]/g, '').trim() || 'Ocypus Clip';
}

export function triggerImageDownload(blobOrUrl: Blob | string, filename: string): void {
  const isBlob = typeof blobOrUrl !== 'string';
  const href = isBlob ? URL.createObjectURL(blobOrUrl) : blobOrUrl;
  const link = document.createElement('a');
  link.href = href;
  link.download = filename;
  link.style.display = 'none';
  document.body.appendChild(link);
  link.click();
  window.setTimeout(() => {
    document.body.removeChild(link);
    if (isBlob) URL.revokeObjectURL(href);
  }, 1500);
}

/**
 * Maps a rendered clip `/api/download-rendered/...` URL to `/api/download-thumbnail/...`.
 */
export function buildClipThumbnailHref(
  downloadUrl: string | undefined,
  finalClipName: string,
  mode: 'native' | 'youtube_16_9' = 'native'
): string {
  if (!downloadUrl || downloadUrl.startsWith('blob:')) return '';
  const cleanUrl = downloadUrl.split('?')[0];
  const prefix = '/api/download-rendered/';
  const idx = cleanUrl.indexOf(prefix);
  if (idx === -1) return '';
  const fileName = decodeURIComponent(cleanUrl.slice(idx + prefix.length));
  if (!fileName) return '';
  return `/api/download-thumbnail/${encodeURIComponent(fileName)}?title=${encodeURIComponent(finalClipName)}&mode=${mode}`;
}

function hexToRgba(hex: string, opacityPct: number): string {
  const clean = (hex || '#000000').replace('#', '');
  const r = parseInt(clean.substring(0, 2), 16) || 0;
  const g = parseInt(clean.substring(2, 4), 16) || 0;
  const b = parseInt(clean.substring(4, 6), 16) || 0;
  const a = Math.max(0, Math.min(1, opacityPct / 100));
  return `rgba(${r}, ${g}, ${b}, ${a.toFixed(2)})`;
}

function drawRoundedRectPath(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
): void {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

function loadImageElement(src: string): Promise<HTMLImageElement | null> {
  if (!src) return Promise.resolve(null);
  return new Promise((resolve) => {
    const img = new Image();
    if (!src.startsWith('/') && !src.startsWith('blob:') && !src.startsWith('data:')) {
      img.crossOrigin = 'anonymous';
    }
    img.onload = () => resolve(img.naturalWidth > 0 ? img : null);
    img.onerror = () => resolve(null);
    img.src = src;
  });
}

function drawSourceAspectCrop(
  ctx: CanvasRenderingContext2D,
  src: CanvasImageSource,
  srcW: number,
  srcH: number,
  dx: number,
  dy: number,
  dw: number,
  dh: number,
  cropPct: number,
  zoom: number
): void {
  const z = Math.max(1.0, Math.min(2.5, zoom || 1.0));
  const targetRatio = dw / Math.max(1, dh);
  const srcRatio = srcW / Math.max(1, srcH);

  let sw: number;
  let sh: number;
  if (srcRatio > targetRatio) {
    sh = Math.min(srcH, srcH / z);
    sw = Math.min(srcW, sh * targetRatio);
  } else {
    sw = Math.min(srcW, srcW / z);
    sh = Math.min(srcH, sw / targetRatio);
  }

  const maxOffsetX = Math.max(0, srcW - sw);
  const sx = maxOffsetX * (Math.max(0, Math.min(100, cropPct)) / 100);
  const sy = Math.max(0, (srcH - sh) / 2);
  ctx.drawImage(src, sx, sy, sw, sh, dx, dy, dw, dh);
}

function renderTitleOverlay(
  ctx: CanvasRenderingContext2D,
  cw: number,
  ch: number,
  opts: StudioThumbnailCaptureOptions
): void {
  const rawTitle = (opts.titleText || '').trim();
  if (!opts.showTitle || !rawTitle) return;

  const lines = rawTitle
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);
  if (lines.length === 0) return;

  const scaleFactor = cw / (opts.aspectRatio === '16:9_landscape' ? 1920 : 1080);
  const basePx = opts.titleFontSizePx || 68;
  const fontSize = Math.max(22, Math.round(basePx * scaleFactor * (opts.isTeaserActive ? 1.12 : 1.0)));
  const fontFamily = opts.titleFont || 'Outfit';
  const fontStr = `${getFontWeightForFamily(fontFamily)} ${fontSize}px ${getFontFamilyWithFallback(fontFamily)}`;

  ctx.save();
  ctx.font = fontStr;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';

  const lineHeight = fontSize * 1.12;
  const totalHeight = lines.length * lineHeight;
  const maxLineWidth = Math.max(...lines.map((l) => ctx.measureText(l).width));
  const centerX = cw * (Math.max(15, Math.min(85, opts.titleXPercent ?? 50)) / 100);
  const startY = opts.isTeaserActive
    ? Math.max(24, (ch - totalHeight) / 2)
    : Math.round(ch * ((opts.titleYPercent ?? 12) / 100));

  if (opts.titleBgEnabled) {
    const padX = 28 * scaleFactor;
    const padY = 14 * scaleFactor;
    ctx.fillStyle = hexToRgba(opts.titleBgColor || '#000000', opts.titleBgOpacity ?? 75);
    drawRoundedRectPath(
      ctx,
      centerX - maxLineWidth / 2 - padX,
      startY - padY,
      maxLineWidth + padX * 2,
      totalHeight + padY * 2,
      18 * scaleFactor
    );
    ctx.fill();
  }

  const outlineW = opts.titleOutlineWidth ?? 3;
  lines.forEach((line, idx) => {
    const ly = startY + idx * lineHeight;
    ctx.shadowColor = 'rgba(0, 0, 0, 0.9)';
    ctx.shadowBlur = 8 * scaleFactor;
    ctx.shadowOffsetX = 0;
    ctx.shadowOffsetY = 3 * scaleFactor;

    if (outlineW > 0) {
      ctx.strokeStyle = opts.titleOutlineColor || '#000000';
      ctx.lineWidth = Math.max(2, outlineW * 1.6 * scaleFactor);
      ctx.lineJoin = 'round';
      ctx.strokeText(line, centerX, ly);
    }

    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(line, centerX, ly);
  });

  ctx.restore();
}

async function renderWatermarkSpec(
  ctx: CanvasRenderingContext2D,
  cw: number,
  ch: number,
  spec: ThumbnailWatermarkSpec | undefined
): Promise<void> {
  if (!spec || !spec.enabled || spec.sizePercent <= 0) return;

  const cx = cw * (Math.max(0, Math.min(100, spec.xPercent)) / 100);
  const cy = ch * (Math.max(0, Math.min(100, spec.yPercent)) / 100);
  const alpha = Math.max(0.05, Math.min(1, spec.opacityPercent / 100));

  ctx.save();
  ctx.globalAlpha = alpha;

  if ((spec.type === 'image' || spec.type === 'badge') && spec.imageUrl) {
    const img = await loadImageElement(spec.imageUrl);
    if (img) {
      const targetW = Math.max(24, (cw * spec.sizePercent) / 100);
      const targetH = targetW * (img.naturalHeight / Math.max(1, img.naturalWidth));
      ctx.drawImage(img, cx - targetW / 2, cy - targetH / 2, targetW, targetH);
      ctx.restore();
      return;
    }
  }

  const txt = (spec.text || '').trim();
  if (txt) {
    const fontSize = Math.max(18, Math.round((spec.sizePercent / 100) * 56 * (cw / 320)));
    ctx.font = `700 ${fontSize}px Outfit, Arial, sans-serif`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.shadowColor = 'rgba(0,0,0,0.85)';
    ctx.shadowBlur = 6;
    ctx.lineWidth = Math.max(2, fontSize * 0.14);
    ctx.strokeStyle = '#000000';
    ctx.strokeText(txt, cx, cy);
    ctx.fillStyle = '#FFFFFF';
    ctx.fillText(txt, cx, cy);
  }

  ctx.restore();
}

function wrapInYouTube16x9Canvas(srcCanvas: HTMLCanvasElement): HTMLCanvasElement {
  const out = document.createElement('canvas');
  out.width = 1280;
  out.height = 720;
  const ctx = out.getContext('2d');
  if (!ctx) return srcCanvas;

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, 1280, 720);

  if (srcCanvas.width >= srcCanvas.height) {
    drawSourceAspectCrop(ctx, srcCanvas, srcCanvas.width, srcCanvas.height, 0, 0, 1280, 720, 50, 1.0);
    return out;
  }

  // Fill soft blurred 16:9 backdrop behind sharp vertical clip frame (matches backend mode="youtube_16_9")
  ctx.save();
  ctx.filter = 'blur(26px) brightness(0.65) saturate(1.25)';
  drawSourceAspectCrop(ctx, srcCanvas, srcCanvas.width, srcCanvas.height, -32, -32, 1344, 784, 50, 1.0);
  ctx.restore();

  const targetH = 720;
  const targetW = Math.round(targetH * (srcCanvas.width / Math.max(1, srcCanvas.height)));
  const dx = Math.round((1280 - targetW) / 2);
  ctx.save();
  ctx.shadowColor = 'rgba(0, 0, 0, 0.7)';
  ctx.shadowBlur = 24;
  ctx.drawImage(srcCanvas, 0, 0, srcCanvas.width, srcCanvas.height, dx, 0, targetW, targetH);
  ctx.restore();

  return out;
}

function canvasToJpegBlob(canvas: HTMLCanvasElement, quality = 0.93): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => (blob ? resolve(blob) : reject(new Error('Failed to encode thumbnail JPEG'))),
      'image/jpeg',
      quality
    );
  });
}

/**
 * Extracts a JPEG thumbnail directly in-browser from a client-rendered `blob:` MP4
 * (or delegates cleanly to backend `/api/download-thumbnail/...` for server MP4s).
 */
export async function downloadRenderedClipThumbnail(
  downloadUrl: string,
  finalClipName: string,
  mode: 'native' | 'youtube_16_9' = 'native'
): Promise<void> {
  const serverHref = buildClipThumbnailHref(downloadUrl, finalClipName, mode);
  if (serverHref) {
    const suffix = mode === 'youtube_16_9' ? ' - YouTube 16x9.jpg' : ' - Thumbnail.jpg';
    triggerImageDownload(serverHref, sanitizeThumbnailBaseName(finalClipName) + suffix);
    return;
  }

  if (!downloadUrl.startsWith('blob:')) return;

  const vid = document.createElement('video');
  vid.muted = true;
  vid.playsInline = true;
  vid.preload = 'auto';

  await new Promise<void>((resolve, reject) => {
    vid.onloadeddata = () => resolve();
    vid.onerror = () => reject(new Error('Failed to load rendered blob video for thumbnail'));
    vid.src = downloadUrl;
  });

  const targetT = vid.duration > 0.2 ? Math.min(0.6, vid.duration * 0.2) : 0;
  if (targetT > 0.05) {
    await new Promise<void>((resolve) => {
      const done = () => {
        vid.removeEventListener('seeked', done);
        resolve();
      };
      vid.addEventListener('seeked', done);
      vid.currentTime = targetT;
      window.setTimeout(done, 800);
    });
  }

  const vw = vid.videoWidth || 1080;
  const vh = vid.videoHeight || 1920;
  const nativeCanvas = document.createElement('canvas');
  nativeCanvas.width = vw;
  nativeCanvas.height = vh;
  const nCtx = nativeCanvas.getContext('2d');
  if (!nCtx) throw new Error('Canvas 2D unavailable');
  nCtx.drawImage(vid, 0, 0, vw, vh);

  const finalCanvas = mode === 'youtube_16_9' ? wrapInYouTube16x9Canvas(nativeCanvas) : nativeCanvas;
  const blob = await canvasToJpegBlob(finalCanvas);
  const suffix = mode === 'youtube_16_9' ? ' - YouTube 16x9.jpg' : ' - Thumbnail.jpg';
  triggerImageDownload(blob, sanitizeThumbnailBaseName(finalClipName) + suffix);
  vid.src = '';
}

/**
 * Captures the exact active Live Preview frame (supporting both `<video>`/`<canvas>` MP4 Sync
 * and backend `/api/clip-frame` during YouTube fallback) together with active Title & Watermarks.
 */
export async function downloadStudioPreviewThumbnail(
  opts: StudioThumbnailCaptureOptions
): Promise<void> {
  const isLandscape = opts.aspectRatio === '16:9_landscape';
  const CW = isLandscape ? 1920 : 1080;
  const CH = isLandscape ? 1080 : 1920;

  const studioCanvas = document.createElement('canvas');
  studioCanvas.width = CW;
  studioCanvas.height = CH;
  const ctx = studioCanvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context unavailable');

  ctx.fillStyle = '#000000';
  ctx.fillRect(0, 0, CW, CH);

  let sourceDrawable: CanvasImageSource | null = null;
  let srcW = 1280;
  let srcH = 720;

  // 1. Acquire highest-precision visual source for current frame
  if (opts.isTeaserActive && opts.teaserImageUrl) {
    const img = await loadImageElement(opts.teaserImageUrl);
    if (img) {
      sourceDrawable = img;
      srcW = img.naturalWidth;
      srcH = img.naturalHeight;
    }
  }

  if (
    !sourceDrawable &&
    (opts.aspectRatio === '9:16_split' || opts.aspectRatio === '9:16_adaptive') &&
    opts.isDirectSource &&
    opts.podcastCanvas &&
    opts.podcastCanvas.width > 0
  ) {
    // Already composited 9:16 frame (split or adaptive full)
    ctx.drawImage(opts.podcastCanvas, 0, 0, CW, CH);
  } else {
    if (!sourceDrawable && opts.directVideo && opts.directVideo.readyState >= 2 && opts.directVideo.videoWidth > 0) {
      sourceDrawable = opts.directVideo;
      srcW = opts.directVideo.videoWidth;
      srcH = opts.directVideo.videoHeight;
    }

    if (!sourceDrawable && opts.videoId) {
      const frameUrl =
        `/api/clip-frame?video_id=${encodeURIComponent(opts.videoId)}` +
        `&timestamp=${encodeURIComponent(opts.currentTimeSec.toFixed(2))}` +
        `&video_url=${encodeURIComponent(opts.videoUrl || '')}` +
        (opts.cookies ? `&cookies=${encodeURIComponent(opts.cookies)}` : '');
      const img = await loadImageElement(frameUrl);
      if (img) {
        sourceDrawable = img;
        srcW = img.naturalWidth;
        srcH = img.naturalHeight;
      }
    }

    if (!sourceDrawable) {
      throw new Error('Frame video belum siap untuk dijadikan thumbnail. Putar atau geser timeline sejenak lalu coba lagi.');
    }

    // Draw background + cropped main frame matching backend filtergraph geometry
    if (isLandscape) {
      drawSourceAspectCrop(ctx, sourceDrawable, srcW, srcH, 0, 0, CW, CH, 50, opts.cameraZoom);
    } else if (opts.aspectRatio === '16:9' || opts.aspectRatio === '4:3' || opts.aspectRatio === '1:1') {
      const fgH =
        opts.aspectRatio === '1:1' ? 1080 : opts.aspectRatio === '4:3' ? 810 : 608;
      const fgY = Math.round((CH - fgH) / 2);

      if (opts.backgroundStyle === 'blurred') {
        ctx.save();
        ctx.filter = 'blur(26px) brightness(0.75) saturate(1.25)';
        drawSourceAspectCrop(ctx, sourceDrawable, srcW, srcH, -24, -24, CW + 48, CH + 48, 50, 1.0);
        ctx.restore();
      }
      drawSourceAspectCrop(
        ctx,
        sourceDrawable,
        srcW,
        srcH,
        0,
        fgY,
        CW,
        fgH,
        opts.cropPercent,
        opts.cameraZoom
      );
    } else {
      drawSourceAspectCrop(
        ctx,
        sourceDrawable,
        srcW,
        srcH,
        0,
        0,
        CW,
        CH,
        opts.cropPercent,
        opts.cameraZoom
      );
    }
  }

  // 2. Burn Title Hook & Watermarks identically to render
  renderTitleOverlay(ctx, CW, CH, opts);
  if (!opts.isTeaserActive) {
    await renderWatermarkSpec(ctx, CW, CH, opts.sourceWatermark);
    await renderWatermarkSpec(ctx, CW, CH, opts.creatorWatermark);
  }

  const finalCanvas = opts.outputMode === 'youtube_16_9' ? wrapInYouTube16x9Canvas(studioCanvas) : studioCanvas;
  const blob = await canvasToJpegBlob(finalCanvas);
  const suffix = opts.outputMode === 'youtube_16_9' ? ' - YouTube 16x9.jpg' : ' - Thumbnail.jpg';
  triggerImageDownload(blob, sanitizeThumbnailBaseName(opts.clipTitle) + suffix);
}
