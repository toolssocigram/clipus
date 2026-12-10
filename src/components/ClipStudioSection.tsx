import React, { useState, useEffect, useRef, useMemo, useCallback } from 'react';
import { 
  AlertTriangle, 
  RefreshCw, 
  Copy, 
  Check, 
  RotateCcw, 
  ArrowLeft, 
  ArrowRight, 
  X,
  XCircle,
  Music,
  FileCode,
  Play,
  Pause,
  ChevronDown,
  ChevronUp,
  Download,
  Clock,
  Image as ImageIcon
} from 'lucide-react';
import { useLanguage } from '../locales';
import { resilientFetch } from '../utils/api';
import { getStoredCookies, hasStoredCookies } from '../utils/cookieUtils';
import { detectFaceClientSide, analyzeVideoFramingClientSide, mapCxToCropPercent } from '../utils/clientFaceDetector';
import { isMobileDevice } from '../utils/deviceUtils';
import {
  computeClipFrameTimestamp,
  getClipFrameUrl,
  isClipFrameReady,
  prewarmClipFramesBatch,
  subscribeFramePrewarm,
} from '../utils/framePrewarm';
import {
  buildClipThumbnailHref,
  downloadRenderedClipThumbnail,
  downloadStudioPreviewThumbnail,
  type ThumbnailOutputMode,
} from '../utils/thumbnailExporter';
import { isWebCodecsGpuSupported } from '../services/webcodecsRenderer';
import type {
  ViralClip,
  RenderSettings,
  AspectRatioOption,
  BackgroundStyle,
  CaptionStyle,
  CaptionFont,
  TitlePosition,
  StreamerPreset,
  FacecamPosition,
  FontSizeOption,
  TextCaseOption,
  TitleDurationOption,
  SubtitlePositionMode,
  SubtitleWordAnimation,
  BatchRenderProgress,
  HardwareAccelOption,
  HardwareAccelInfo,
  FontItem,
  TranscriptLine,
  HookModeOption,
  HookTeaserTransitionOption,
  FramingKeyframe,
} from '../types';
import { getFontWeightForFamily, getFontFamilyWithFallback, wrapTitleSmart, buildCaptionChunksForClip, packAcousticWordsToChunks } from '../services/captionUtils';

export type StudioLayoutMode = 'classic' | 'docked_bottom' | 'three_columns' | 'timeline_top';

const isPlaceholderChannelName = (val?: string | null): boolean => {
  const clean = (val || '').trim().replace(/^@+/, '').toLowerCase();
  return !clean || clean === 'creator' || clean === 'channel' || clean === 'unknown' || clean === 'youtube';
};

const isPoisonedSourceWatermarkUrl = (val?: string | null): boolean => {
  const lower = (val || '').trim().toLowerCase();
  return (
    !lower ||
    lower.includes('wm_avatar_ch_creator') ||
    lower.includes('wm_badge_ch_creator') ||
    lower.includes('ytimg.com') ||
    lower.includes('img.youtube.com') ||
    lower.includes('/vi/') ||
    lower.includes('/vi_webp/')
  );
};

interface CaptionWord {
  text: string;
  start: number;
  end: number;
}

interface CaptionChunk {
  words: CaptionWord[];
  start: number;
  end: number;
  rawText?: string;
}

interface SubtitleRowInputProps {
  value: string;
  onChange: (val: string) => void;
  style?: React.CSSProperties;
  placeholder?: string;
}

const SubtitleRowInput: React.FC<SubtitleRowInputProps> = ({ value, onChange, style, placeholder }) => {
  const [localVal, setLocalVal] = useState<string>(value);
  const isFocusedRef = useRef<boolean>(false);

  useEffect(() => {
    if (!isFocusedRef.current) {
      setLocalVal(value);
    }
  }, [value]);

  return (
    <input
      type="text"
      value={localVal}
      onFocus={() => {
        isFocusedRef.current = true;
      }}
      onBlur={() => {
        isFocusedRef.current = false;
        setLocalVal(value);
      }}
      onChange={(e) => {
        const next = e.target.value;
        setLocalVal(next);
        onChange(next);
      }}
      style={style}
      placeholder={placeholder}
    />
  );
};

function cleanCaptionText(text: string): string {
  if (!text) return '';
  return text
    .replace(/&amp;/g, '&')
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/\[.*?\]|\(.*?\)|[*].*?[*]/g, ' ')
    .replace(/\b(laughter|applause|music|cheering|snickering|giggle|cough)\b/gi, ' ')
    .replace(/^\s*[\.,…:;]+\s*/, '')
    .replace(/\s*[\.,…:;]+\s*$/, '')
    .replace(/[^\w\s.,%&$?]|_/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

const CAPTION_STYLE_CONFIG: Record<CaptionStyle, { highlight: string; sample: [string, string] }> = {
  viral_pop: { highlight: '#FFE600', sample: ['VIRAL', 'POP'] },
  beast_punch: { highlight: '#00FF66', sample: ['UNREAL', 'HACK'] },
  cyber_violet: { highlight: '#D946EF', sample: ['CYBER', 'PUNCH'] },
  fire_red: { highlight: '#FF2E2E', sample: ['HOT', 'FIRE'] },
  electric_cyan: { highlight: '#00F0FF', sample: ['ELECTRIC', 'CYAN'] },
  golden_aura: { highlight: '#FFB800', sample: ['GOLDEN', 'MOMENT'] },
  clean_minimal: { highlight: '#38BDF8', sample: ['CLEAN', 'SUBTITLE'] },
  none: { highlight: '#FFFFFF', sample: ['', ''] },
};

interface ClipStudioSectionProps {
  videoUrl: string;
  videoId: string;
  allClips: ViralClip[];
  markedClips: ViralClip[];
  activeClip: ViralClip | null;
  onStartRender: (settings: RenderSettings) => void;
  isRendering: boolean;
  onToggleMarkClip?: (clip: ViralClip) => void;
  onToggleAllClips?: (forceSelect?: boolean) => void;
  batchProgress?: BatchRenderProgress | null;
  onDismissProgress?: () => void;
  onRetryClip?: (clipIndex?: number) => void;
  onCancelRender?: () => void;
  isCancellingRender?: boolean;
  allowAppUpdates?: boolean;
  onOpenCookiesModal?: () => void;
  onBackToClips?: () => void;
  transcript?: TranscriptLine[];
  channelName?: string;
  channelAvatarUrl?: string;
  isStudioActive?: boolean;
  autoTrackEnabled?: boolean;
  autoSyncAfterTrack?: boolean;
  externalSubtitlesVersion?: number;
  onClipTracked?: (clip: ViralClip, source: string, keyframeCount: number) => void;
  onClipAcousticSynced?: (clip: ViralClip) => void;
  onPreviewClipChange?: (clip: ViralClip | null) => void;
}

function getFriendlyErrorMessage(rawMsg: string): string {
  if (!rawMsg) return 'Rendering failed unexpectedly.';
  const lower = rawMsg.toLowerCase();
  if (lower.includes("moov atom not found")) {
    return 'Download interrupted by internet lag ("moov atom not found"). The video stream was cut off before finishing. Click "[~] Retry" to re-download.';
  }
  if (lower.includes("bot verification") || lower.includes("sign in") || lower.includes("confirm you're not a bot")) {
    return 'YouTube requires cookies verification. Click the [*] Cookies Manager button in the top navbar to save your YouTube cookies.';
  }
  if (lower.includes("rendering timed out") || (lower.includes("timed out") && lower.includes("rendering"))) {
    return 'Video rendering timed out due to duration/complexity. Click "[~] Retry" or switch to Universal CPU encoder in Studio Settings.';
  }
  if (lower.includes("timed out") || lower.includes("timeout")) {
    return 'Video download timed out due to slow/laggy internet connection. Click "[~] Retry" to try downloading again.';
  }
  if (lower.includes("hardware encoder") || (lower.includes("ffmpeg") && (lower.includes("nvenc") || lower.includes("amf") || lower.includes("qsv")))) {
    return 'GPU hardware encoder failed. Please switch Video Encoder to "Universal CPU (libx264)" in Studio Settings.';
  }
  if (lower.includes("no space left") || lower.includes("disk full") || lower.includes("out of disk")) {
    return 'Disk storage is full. Please click "[x] Clear Temp" to free up storage space.';
  }
  if (lower.includes("whisper") || lower.includes("transcribe")) {
    return 'Word transcription failed. Check your audio track or switch subtitle style to none.';
  }
  if (lower.includes("ffmpeg") || lower.includes("filter_complex")) {
    return 'FFmpeg video rendering failed during composition. Check error details below.';
  }
  return rawMsg.length > 140 ? rawMsg.slice(0, 140) + '...' : rawMsg;
}

const ClipRenderErrorBox: React.FC<{ errorMessage: string; t: any; onRetry?: () => void }> = ({ errorMessage, t, onRetry }) => {
  const [copied, setCopied] = useState(false);

  const handleCopy = (e: React.MouseEvent) => {
    e.stopPropagation();
    navigator.clipboard.writeText(errorMessage);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const friendly = getFriendlyErrorMessage(errorMessage);

  return (
    <div
      style={{
        marginTop: '0.4rem',
        padding: '0.55rem 0.75rem',
        background: 'var(--badge-danger-bg, rgba(255, 30, 39, 0.08))',
        border: '1px solid var(--badge-danger-border, #ef4444)',
        borderRadius: '8px',
        fontSize: '0.72rem',
        color: 'var(--badge-danger-text, #dc2626)',
        display: 'flex',
        flexDirection: 'column',
        gap: '0.35rem',
        lineHeight: 1.4,
        wordBreak: 'break-word',
        boxShadow: '0 2px 8px rgba(239, 68, 68, 0.15)'
      }}
    >
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: '0.6rem' }}>
        <div style={{ display: 'flex', alignItems: 'flex-start', gap: '0.4rem' }}>
          <AlertTriangle size={15} color="var(--badge-danger-text, #ef4444)" style={{ flexShrink: 0, marginTop: '1px' }} />
          <span style={{ fontWeight: 700, color: 'var(--text-primary, #1a1a1a)' }}>{friendly}</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', flexShrink: 0 }}>
          {onRetry && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onRetry();
              }}
              style={{
                background: 'linear-gradient(135deg, #f59e0b, #d97706)',
                border: '1px solid rgba(245, 158, 11, 0.6)',
                borderRadius: '6px',
                color: '#ffffff',
                fontSize: '0.65rem',
                padding: '2px 8px',
                cursor: 'pointer',
                fontWeight: 700,
                transition: 'all 0.2s ease',
                boxShadow: '0 0 8px rgba(245, 158, 11, 0.25)',
                display: 'inline-flex',
                alignItems: 'center',
                gap: '0.25rem'
              }}
              title="Retry rendering this clip"
            >
              <RefreshCw size={11} />
              {t.studio.retryClipBtn || 'Retry'}
            </button>
          )}
          <button
            type="button"
            onClick={handleCopy}
            style={{
              background: copied ? 'var(--badge-success-bg, rgba(16, 185, 129, 0.15))' : 'var(--bg-item, #ffffff)',
              border: `1px solid ${copied ? 'var(--badge-success-border, #10b981)' : 'var(--border-color)'}`,
              borderRadius: '6px',
              color: copied ? 'var(--badge-success-text, #10b981)' : 'var(--text-secondary)',
              fontSize: '0.65rem',
              padding: '2px 7px',
              cursor: 'pointer',
              fontWeight: 600,
              transition: 'all 0.2s ease',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.25rem'
            }}
            title="Copy full error details"
          >
            {copied ? <Check size={11} /> : <Copy size={11} />}
            {copied ? (t.studio.copiedErrorBtn || 'Copied!') : (t.studio.copyErrorBtn || 'Copy')}
          </button>
        </div>
      </div>

      <details style={{ fontSize: '0.67rem', color: '#94a3b8', marginTop: '0.15rem' }}>
        <summary style={{ cursor: 'pointer', color: 'var(--text-secondary, #475569)', userSelect: 'none', fontWeight: 600 }}>
          {t.studio.errorDetails || 'Technical Log Details'}
        </summary>
        <pre
          style={{
            margin: '0.35rem 0 0 0',
            padding: '0.4rem 0.55rem',
            background: 'rgba(0, 0, 0, 0.55)',
            border: '1px solid rgba(239, 68, 68, 0.2)',
            borderRadius: '4px',
            color: '#f87171',
            fontSize: '0.65rem',
            fontFamily: 'Consolas, Monaco, monospace',
            whiteSpace: 'pre-wrap',
            maxHeight: '130px',
            overflowY: 'auto',
          }}
        >
          {errorMessage}
        </pre>
      </details>
    </div>
  );
};

function buildClipDownloadMeta(
  clips: BatchRenderProgress['clips'],
  index: number,
  titlePrefix: string,
  titleSuffix: string,
  fileNamePrefix: string,
  fileNameSuffix: string
): { finalClipName: string; downloadHref: string } {
  const clip = clips[index];
  const resolveBaseTitle = (item: BatchRenderProgress['clips'][number], fallbackIdx: number) => {
    let rawBase = (item.base_title || '').trim();
    if (!rawBase) {
      let text = (item.title || `clip_${fallbackIdx + 1}`).trim();
      if (titlePrefix && text.startsWith(titlePrefix)) {
        text = text.slice(titlePrefix.length);
      }
      if (titleSuffix && text.endsWith(titleSuffix)) {
        text = text.slice(0, text.length - titleSuffix.length);
      }
      rawBase = text.trim() || `clip_${fallbackIdx + 1}`;
    }
    return rawBase.replace(/[\\/*?:"<>|]/g, '').trim() || `clip_${fallbackIdx + 1}`;
  };

  const fnPfx = fileNamePrefix ? `${fileNamePrefix.replace(/[\\/*?:"<>|]/g, '').trim()} ` : '';
  const fnSfx = fileNameSuffix ? ` ${fileNameSuffix.replace(/[\\/*?:"<>|]/g, '').trim()}` : '';
  const displayNum = typeof clip.clip_number === 'number' && clip.clip_number > 0 ? clip.clip_number : index + 1;
  const baseTitle = resolveBaseTitle(clip, index);
  const cleanTitle = `${fnPfx}${displayNum}. ${baseTitle}${fnSfx}`.trim() || `${displayNum}. ${baseTitle}`;

  let dupCount = 0;
  for (let i = 0; i < index; i++) {
    const priorNum = typeof clips[i].clip_number === 'number' && clips[i].clip_number! > 0 ? clips[i].clip_number! : i + 1;
    const priorBase = resolveBaseTitle(clips[i], i);
    const priorTitle = `${fnPfx}${priorNum}. ${priorBase}${fnSfx}`.trim() || `${priorNum}. ${priorBase}`;
    if (priorTitle.toLowerCase() === cleanTitle.toLowerCase()) {
      dupCount++;
    }
  }

  const finalClipName = dupCount > 0 ? `${cleanTitle} (${dupCount})` : cleanTitle;
  const downloadHref = clip.download_url
    ? `${clip.download_url}${clip.download_url.includes('?') ? '&' : '?'}title=${encodeURIComponent(finalClipName)}`
    : '';

  return { finalClipName, downloadHref };
}

function renderThumbnailDownloadControls(
  clipDownloadUrl: string | undefined,
  finalClipName: string,
  thumbClassName: string,
  ytThumbClassName: string,
  withIcon: boolean = false
) {
  if (!clipDownloadUrl) return null;
  const thumbTitle = `Unduh Thumbnail (.jpg) — ${finalClipName}`;
  const ytTitle = `Unduh Thumbnail YouTube 16:9 (1280×720) — ${finalClipName}`;
  if (clipDownloadUrl.startsWith('blob:')) {
    return (
      <>
        <button
          type="button"
          onClick={() => void downloadRenderedClipThumbnail(clipDownloadUrl, finalClipName, 'native')}
          className={thumbClassName}
          title={thumbTitle}
        >
          {withIcon && <ImageIcon size={12} />} Thumb
        </button>
        <button
          type="button"
          onClick={() => void downloadRenderedClipThumbnail(clipDownloadUrl, finalClipName, 'youtube_16_9')}
          className={ytThumbClassName}
          title={ytTitle}
        >
          YT 16:9
        </button>
      </>
    );
  }
  const nativeHref = buildClipThumbnailHref(clipDownloadUrl, finalClipName, 'native');
  const ytHref = buildClipThumbnailHref(clipDownloadUrl, finalClipName, 'youtube_16_9');
  if (!nativeHref) return null;
  return (
    <>
      <a
        href={nativeHref}
        download={`${finalClipName} - Thumbnail.jpg`}
        className={thumbClassName}
        title={thumbTitle}
      >
        {withIcon && <ImageIcon size={12} />} Thumb
      </a>
      <a
        href={ytHref}
        download={`${finalClipName} - YouTube 16x9.jpg`}
        className={ytThumbClassName}
        title={ytTitle}
      >
        YT 16:9
      </a>
    </>
  );
}

function getSmartBatchProgressPercent(progress: BatchRenderProgress | null | undefined): number {
  if (!progress) return 0;
  if (progress.overall_status === 'completed' && progress.clips.every(c => c.status === 'completed')) {
    return 100;
  }
  const total = progress.total_clips || progress.clips.length || 1;
  const totalScore = progress.clips.reduce((acc, clip) => {
    if (clip.status === 'completed') return acc + 100;
    if (typeof clip.progress_percent === 'number' && clip.progress_percent > 0) {
      return acc + Math.min(99, clip.progress_percent);
    }
    if (clip.status === 'rendering') return acc + 70;
    if (clip.status === 'tracking') return acc + 55;
    if (clip.status === 'transcribing') return acc + 40;
    if (clip.status === 'downloading') return acc + 15;
    return acc;
  }, 0);
  return Math.min(100, Math.max(0, Math.round(totalScore / total)));
}

function formatRenderElapsed(totalSec: number): string {
  const safe = Math.max(0, Math.floor(totalSec));
  if (safe < 60) return `${safe}d`;
  const mins = Math.floor(safe / 60);
  const secs = safe % 60;
  return `${mins}m ${String(secs).padStart(2, '0')}d`;
}

const STUDIO_PREFS_KEY = 'cheat_clip_studio_preferences';
const PREVIEW_MUTE_STORAGE_KEY = 'ocypus_studio_preview_muted';
const RENDER_SPECS_OPEN_KEY = 'ocypus_studio_show_render_specs';
const SKIP_RENDER_CONFIRM_KEY = 'ocypus_skip_render_confirm';

export interface StudioPreferences {
  aspectRatio?: AspectRatioOption;
  backgroundStyle?: BackgroundStyle;
  enableFaceTracking?: boolean;
  manualCropX?: number;
  isManualCropX?: boolean;
  streamerPreset?: StreamerPreset;
  facecamPosition?: FacecamPosition;
  titlePosition?: TitlePosition;
  captionStyle?: CaptionStyle;
  captionFont?: CaptionFont;
  titleFont?: CaptionFont;
  fontSize?: FontSizeOption;
  fontSizePx?: number;
  titleFontSize?: FontSizeOption;
  titleFontSizePx?: number;
  textCase?: TextCaseOption;
  titleTextCase?: TextCaseOption;
  subtitlePositionMode?: SubtitlePositionMode;
  titleDuration?: TitleDurationOption;
  originalAudioVolume?: number;
  hardwareAccel?: HardwareAccelOption;
  titleYPercent?: number;
  titleXPercent?: number;
  subtitleYPercent?: number;
  subtitleOffsetSeconds?: number;
  subtitleCenterYPercent?: number;
  isCustomTitleY?: boolean;
  bgmVolume?: number;
  hookSfxVolume?: number;
  renderMode?: 'separate' | 'merged';
  fileNamePrefix?: string;
  fileNameSuffix?: string;
  titlePrefix?: string;
  titleSuffix?: string;
  wordsPerChunk?: number;
  subtitleBgEnabled?: boolean;
  subtitleBgColor?: string;
  subtitleBgOpacity?: number;
  subtitleBgMode?: 'full' | 'karaoke_word';
  subtitleWordAnimation?: SubtitleWordAnimation;
  subtitleOutlineWidth?: number;
  subtitleOutlineColor?: string;
  titleLinesMode?: 'auto' | '1' | '2' | '3';
  titleBgEnabled?: boolean;
  titleBgColor?: string;
  titleBgOpacity?: number;
  titleOutlineWidth?: number;
  titleOutlineColor?: string;
  // Source Channel Watermark
  sourceWatermarkEnabled?: boolean;
  sourceWatermarkType?: 'image' | 'text' | 'badge';
  sourceWatermarkSize?: number;
  sourceWatermarkOpacity?: number;
  sourceWatermarkX?: number;
  sourceWatermarkY?: number;
  sourceWatermarkText?: string;
  sourceWatermarkImageUrl?: string;
  sourceWatermarkImageFileName?: string;
  sourceWatermarkImageFilePath?: string;
  sourceWatermarkLabelEnabled?: boolean;
  sourceWatermarkLabelText?: string;
  sourceWatermarkLabelPosition?: 'top' | 'left' | 'bottom';
  sourceWatermarkLabelColor?: string;
  sourceWatermarkLabelOutlineWidth?: number;
  sourceWatermarkLabelOutlineColor?: string;
  // Creator Watermark
  creatorWatermarkEnabled?: boolean;
  creatorWatermarkType?: 'image' | 'text';
  creatorWatermarkSize?: number;
  creatorWatermarkOpacity?: number;
  creatorWatermarkX?: number;
  creatorWatermarkY?: number;
  creatorWatermarkText?: string;
  creatorWatermarkImageUrl?: string;
  creatorWatermarkImageFileName?: string;
  creatorWatermarkImageFilePath?: string;
  // Hook Teaser Frame Template
  hookMode?: HookModeOption;
  hookTeaserDuration?: number;
  hookTeaserTransition?: HookTeaserTransitionOption;
  hookTeaserFrameTime?: number;
  podcastTopCropX?: number;
  podcastBottomCropX?: number;
  podcastTopZoom?: number;
  podcastBottomZoom?: number;
  cameraZoom?: number;
  podcastMirrorBottom?: boolean;
  podcastDivider?: boolean;
  podcastFramingMode?: 'static' | 'keyframe';
  podcastKeyframes?: FramingKeyframe[];
  framingMode?: 'static' | 'keyframe';
  framingKeyframes?: FramingKeyframe[];
  framingByAspect?: Partial<Record<AspectRatioOption, {
    manualCropX: number;
    isManualCropX: boolean;
    cameraZoom: number;
    facecamPosition: FacecamPosition;
    framingMode: 'static' | 'keyframe';
    framingKeyframes: FramingKeyframe[];
  }>>;
}

export const DEFAULT_STUDIO_PREFS: Required<StudioPreferences> = {
  aspectRatio: '9:16',
  backgroundStyle: 'black',
  enableFaceTracking: true,
  manualCropX: 50,
  isManualCropX: false,
  streamerPreset: 'none',
  facecamPosition: 'auto',
  titlePosition: 'auto',
  captionStyle: 'viral_pop',
  captionFont: 'Outfit',
  titleFont: 'Outfit',
  fontSize: 'medium',
  fontSizePx: 75,
  titleFontSize: 'medium',
  titleFontSizePx: 75,
  textCase: 'uppercase',
  titleTextCase: 'uppercase',
  subtitlePositionMode: 'bottom',
  titleDuration: 'entire',
  originalAudioVolume: 100,
  hardwareAccel: 'client_gpu',
  titleYPercent: 17,
  titleXPercent: 50,
  subtitleYPercent: 21,
  subtitleOffsetSeconds: 0.0,
  subtitleCenterYPercent: 50,
  isCustomTitleY: false,
  bgmVolume: 25,
  hookSfxVolume: 100,
  renderMode: 'separate',
  fileNamePrefix: '',
  fileNameSuffix: '',
  titlePrefix: '',
  titleSuffix: '',
  wordsPerChunk: 0,
  subtitleBgEnabled: false,
  subtitleBgColor: '#000000',
  subtitleBgOpacity: 80,
  subtitleBgMode: 'full',
  subtitleWordAnimation: 'stay',
  subtitleOutlineWidth: 4,
  subtitleOutlineColor: '#000000',
  titleLinesMode: 'auto',
  titleBgEnabled: false,
  titleBgColor: '#000000',
  titleBgOpacity: 80,
  titleOutlineWidth: 3,
  titleOutlineColor: '#000000',
  sourceWatermarkEnabled: true,
  sourceWatermarkType: 'image',
  sourceWatermarkSize: 20,
  sourceWatermarkOpacity: 100,
  sourceWatermarkX: 50,
  sourceWatermarkY: 8,
  sourceWatermarkText: '',
  sourceWatermarkImageUrl: '',
  sourceWatermarkImageFileName: 'channel_avatar.png',
  sourceWatermarkImageFilePath: '',
  sourceWatermarkLabelEnabled: true,
  sourceWatermarkLabelText: '',
  sourceWatermarkLabelPosition: 'top',
  sourceWatermarkLabelColor: '#f8fafc',
  sourceWatermarkLabelOutlineWidth: 2,
  sourceWatermarkLabelOutlineColor: '#0f172a',
  creatorWatermarkEnabled: true,
  creatorWatermarkType: 'image',
  creatorWatermarkSize: 20,
  creatorWatermarkOpacity: 100,
  creatorWatermarkX: 50,
  creatorWatermarkY: 92,
  creatorWatermarkText: 'Ocypus Clip Pro',
  creatorWatermarkImageUrl: '',
  creatorWatermarkImageFileName: '',
  creatorWatermarkImageFilePath: '',
  hookMode: 'normal',
  hookTeaserDuration: 5,
  hookTeaserTransition: 'split',
  hookTeaserFrameTime: 0,
  podcastTopCropX: 30,
  podcastBottomCropX: 70,
  podcastTopZoom: 1.25,
  podcastBottomZoom: 1.25,
  cameraZoom: 1.0,
  podcastMirrorBottom: false,
  podcastDivider: true,
  podcastFramingMode: 'static',
  podcastKeyframes: [],
  framingMode: 'static',
  framingKeyframes: [],
  framingByAspect: {},
};

function getSavedStudioPreferences(): Partial<StudioPreferences> {
  try {
    const raw = localStorage.getItem(STUDIO_PREFS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as Partial<StudioPreferences>;
    if (
      typeof parsed.creatorWatermarkText === 'string' &&
      /^cheat\s*clip(\s+pro)?$/i.test(parsed.creatorWatermarkText.trim())
    ) {
      parsed.creatorWatermarkText = 'Ocypus Clip Pro';
    }
    return parsed;
  } catch (e) {
    console.warn('Failed to parse studio preferences from localStorage:', e);
    return {};
  }
}

interface ResolvedKeyframeEntry {
  kf: FramingKeyframe;
  idx: number;
  cropX: number;
}

/** Evaluates active keyframe at clip-relative seconds with FFmpeg filtergraph lead timing (-0.004s cut / -0.001s pan). */
function resolveKeyframeAtRelTime(kfs: FramingKeyframe[], relTime: number): ResolvedKeyframeEntry | null {
  if (!kfs || kfs.length === 0) return null;
  let chosenIdx = 0;
  for (let i = kfs.length - 1; i >= 1; i--) {
    const st = Number(kfs[i].startTime || 0);
    const trans = (kfs[i].transition || 'cut').toLowerCase();
    const lead = trans !== 'pan' ? 0.004 : 0.001;
    if (relTime >= Math.max(0, st - lead)) {
      chosenIdx = i;
      break;
    }
  }
  const kf = kfs[chosenIdx];
  let cropX = Number(kf.cropX ?? 50);
  const st = Number(kf.startTime || 0);
  const et = Number(kf.endTime || 9999);
  const segLen = Math.max(0, et - st);
  if (chosenIdx > 0 && (kf.transition || 'cut').toLowerCase() === 'pan' && segLen > 0.50) {
    const prevCx = Number(kfs[chosenIdx - 1].cropX ?? 50);
    const delta = cropX - prevCx;
    if (Math.abs(delta) > 0.5) {
      const panDur = Math.min(0.40, segLen * 0.45);
      const frac = Math.max(0, Math.min(1, (relTime - st) / panDur));
      const smooth = 0.5 - 0.5 * Math.cos(Math.PI * frac);
      cropX = prevCx + delta * smooth;
    }
  }
  return { kf, idx: chosenIdx, cropX: Math.max(0, Math.min(100, cropX)) };
}

export const ClipStudioSection: React.FC<ClipStudioSectionProps> = ({
  videoUrl,
  videoId,
  allClips,
  markedClips,
  activeClip,
  onStartRender,
  isRendering,
  onToggleMarkClip,
  onToggleAllClips,
  batchProgress,
  onDismissProgress,
  onRetryClip,
  onCancelRender,
  isCancellingRender = false,
  onOpenCookiesModal,
  onBackToClips: _onBackToClips,
  transcript = [],
  channelName,
  channelAvatarUrl,
  isStudioActive = true,
  autoTrackEnabled = true,
  autoSyncAfterTrack = false,
  externalSubtitlesVersion = 0,
  onClipTracked,
  onClipAcousticSynced,
  onPreviewClipChange,
}) => {
  const { t } = useLanguage();
  const isYouTube = !videoId?.startsWith('upload_') && !videoId?.startsWith('gdrive_') && !videoId?.startsWith('twitch_') && !videoUrl?.includes('/api/video') && !videoUrl?.includes('twitch.tv');
  const isTwitch = Boolean(videoId?.startsWith('twitch_') || videoUrl?.includes('twitch.tv'));
  const [hasCookies, setHasCookies] = useState<boolean>(() => hasStoredCookies());

  useEffect(() => {
    const handleCookieChange = () => setHasCookies(hasStoredCookies());
    window.addEventListener('storage', handleCookieChange);
    window.addEventListener('cheatclip_cookies_updated', handleCookieChange);
    return () => {
      window.removeEventListener('storage', handleCookieChange);
      window.removeEventListener('cheatclip_cookies_updated', handleCookieChange);
    };
  }, []);

  // Directly reflect marked clips (supports selecting 0 clips)
  const [selectedClips, setSelectedClips] = useState<ViralClip[]>(markedClips);
  const [previewClipIndex, setPreviewClipIndex] = useState<number>(0);

  const [aspectRatio, setAspectRatio] = useState<AspectRatioOption>(() => getSavedStudioPreferences().aspectRatio ?? DEFAULT_STUDIO_PREFS.aspectRatio);
  const framingConfigByAspectRef = useRef<Partial<Record<AspectRatioOption, {
    manualCropX: number;
    isManualCropX: boolean;
    cameraZoom: number;
    facecamPosition: FacecamPosition;
    framingMode: 'static' | 'keyframe';
    framingKeyframes: FramingKeyframe[];
  }>>>(getSavedStudioPreferences().framingByAspect ?? {});
  const initialAspectPref = framingConfigByAspectRef.current[getSavedStudioPreferences().aspectRatio ?? DEFAULT_STUDIO_PREFS.aspectRatio];
  const [backgroundStyle, setBackgroundStyle] = useState<BackgroundStyle>(() => getSavedStudioPreferences().backgroundStyle ?? DEFAULT_STUDIO_PREFS.backgroundStyle);
  const [enableFaceTracking, setEnableFaceTracking] = useState<boolean>(() => getSavedStudioPreferences().enableFaceTracking ?? DEFAULT_STUDIO_PREFS.enableFaceTracking);
  const [manualCropX, setManualCropX] = useState<number>(() => initialAspectPref?.manualCropX ?? getSavedStudioPreferences().manualCropX ?? DEFAULT_STUDIO_PREFS.manualCropX);
  const [isManualCropX, setIsManualCropX] = useState<boolean>(() => initialAspectPref?.isManualCropX ?? getSavedStudioPreferences().isManualCropX ?? DEFAULT_STUDIO_PREFS.isManualCropX);
  const [streamerPreset, setStreamerPreset] = useState<StreamerPreset>(() => getSavedStudioPreferences().streamerPreset ?? DEFAULT_STUDIO_PREFS.streamerPreset);
  const [podcastTopCropX, setPodcastTopCropX] = useState<number>(() => getSavedStudioPreferences().podcastTopCropX ?? DEFAULT_STUDIO_PREFS.podcastTopCropX ?? 30);
  const [podcastBottomCropX, setPodcastBottomCropX] = useState<number>(() => getSavedStudioPreferences().podcastBottomCropX ?? DEFAULT_STUDIO_PREFS.podcastBottomCropX ?? 70);
  const [podcastTopZoom, setPodcastTopZoom] = useState<number>(() => getSavedStudioPreferences().podcastTopZoom ?? DEFAULT_STUDIO_PREFS.podcastTopZoom ?? 1.25);
  const [podcastBottomZoom, setPodcastBottomZoom] = useState<number>(() => getSavedStudioPreferences().podcastBottomZoom ?? DEFAULT_STUDIO_PREFS.podcastBottomZoom ?? 1.25);
  const [cameraZoom, setCameraZoom] = useState<number>(() => initialAspectPref?.cameraZoom ?? getSavedStudioPreferences().cameraZoom ?? DEFAULT_STUDIO_PREFS.cameraZoom ?? 1.0);
  const [podcastMirrorBottom, setPodcastMirrorBottom] = useState<boolean>(() => getSavedStudioPreferences().podcastMirrorBottom ?? DEFAULT_STUDIO_PREFS.podcastMirrorBottom ?? false);
  const [podcastDivider, setPodcastDivider] = useState<boolean>(() => getSavedStudioPreferences().podcastDivider ?? DEFAULT_STUDIO_PREFS.podcastDivider ?? true);
  const [podcastFramingMode, setPodcastFramingMode] = useState<'static' | 'keyframe'>(() => getSavedStudioPreferences().podcastFramingMode ?? DEFAULT_STUDIO_PREFS.podcastFramingMode ?? 'static');
  const [podcastKeyframes, setPodcastKeyframes] = useState<FramingKeyframe[]>(() => getSavedStudioPreferences().podcastKeyframes ?? DEFAULT_STUDIO_PREFS.podcastKeyframes ?? []);
  const [framingMode, setFramingMode] = useState<'static' | 'keyframe'>(() => initialAspectPref?.framingMode ?? getSavedStudioPreferences().framingMode ?? DEFAULT_STUDIO_PREFS.framingMode ?? 'static');
  const [framingKeyframes, setFramingKeyframes] = useState<FramingKeyframe[]>(() => initialAspectPref?.framingKeyframes ?? getSavedStudioPreferences().framingKeyframes ?? DEFAULT_STUDIO_PREFS.framingKeyframes ?? []);
  const podcastCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const liveCompositorConfigRef = useRef<any>(null);
  const previewPlayerTopRef = useRef<any>(null);
  const initTimerRef = useRef<any>(null);
  const [facecamPosition, setFacecamPosition] = useState<FacecamPosition>(() => initialAspectPref?.facecamPosition ?? getSavedStudioPreferences().facecamPosition ?? DEFAULT_STUDIO_PREFS.facecamPosition);
  const [titlePrefix, setTitlePrefix] = useState<string>(() => getSavedStudioPreferences().titlePrefix ?? DEFAULT_STUDIO_PREFS.titlePrefix);
  const [titleSuffix, setTitleSuffix] = useState<string>(() => getSavedStudioPreferences().titleSuffix ?? DEFAULT_STUDIO_PREFS.titleSuffix);
  const [customClipTitles, setCustomClipTitles] = useState<Record<string, string>>({});
  const [titlePosition, setTitlePosition] = useState<TitlePosition>(() => getSavedStudioPreferences().titlePosition ?? DEFAULT_STUDIO_PREFS.titlePosition);
  const [captionStyle, setCaptionStyle] = useState<CaptionStyle>(() => getSavedStudioPreferences().captionStyle ?? DEFAULT_STUDIO_PREFS.captionStyle);
  const [lastActiveCaptionStyle, setLastActiveCaptionStyle] = useState<CaptionStyle>(() => {
    const cap = getSavedStudioPreferences().captionStyle ?? DEFAULT_STUDIO_PREFS.captionStyle;
    return cap !== 'none' ? cap : 'viral_pop';
  });
  const [captionFont, setCaptionFont] = useState<CaptionFont>(() => getSavedStudioPreferences().captionFont ?? DEFAULT_STUDIO_PREFS.captionFont);
  const [titleFont, setTitleFont] = useState<CaptionFont>(() => getSavedStudioPreferences().titleFont ?? DEFAULT_STUDIO_PREFS.titleFont);
  const [fontSize, setFontSize] = useState<FontSizeOption>(() => getSavedStudioPreferences().fontSize ?? DEFAULT_STUDIO_PREFS.fontSize);
  const [fontSizePx, setFontSizePx] = useState<number>(() => getSavedStudioPreferences().fontSizePx ?? DEFAULT_STUDIO_PREFS.fontSizePx);
  const [titleFontSize, setTitleFontSize] = useState<FontSizeOption>(() => getSavedStudioPreferences().titleFontSize ?? DEFAULT_STUDIO_PREFS.titleFontSize);
  const [titleFontSizePx, setTitleFontSizePx] = useState<number>(() => getSavedStudioPreferences().titleFontSizePx ?? DEFAULT_STUDIO_PREFS.titleFontSizePx);
  const [textCase, setTextCase] = useState<TextCaseOption>(() => getSavedStudioPreferences().textCase ?? DEFAULT_STUDIO_PREFS.textCase);
  const [titleTextCase, setTitleTextCase] = useState<TextCaseOption>(() => getSavedStudioPreferences().titleTextCase ?? DEFAULT_STUDIO_PREFS.titleTextCase);

  // Multi-Segment Merged Render Mode
  const [renderMode, setRenderMode] = useState<'separate' | 'merged'>(() => getSavedStudioPreferences().renderMode ?? DEFAULT_STUDIO_PREFS.renderMode);
  const [compilationTitle, setCompilationTitle] = useState<string>('');
  const [wordsPerChunk, setWordsPerChunk] = useState<number>(() => (getSavedStudioPreferences() as any).wordsPerChunk ?? 0);
  const [subtitleBgEnabled, setSubtitleBgEnabled] = useState<boolean>(() => (getSavedStudioPreferences() as any).subtitleBgEnabled ?? false);
  const [subtitleBgColor, setSubtitleBgColor] = useState<string>(() => (getSavedStudioPreferences() as any).subtitleBgColor ?? '#000000');
  const [subtitleBgOpacity, setSubtitleBgOpacity] = useState<number>(() => (getSavedStudioPreferences() as any).subtitleBgOpacity ?? 80);
  const [subtitleBgMode, setSubtitleBgMode] = useState<'full' | 'karaoke_word'>(() => (getSavedStudioPreferences() as any).subtitleBgMode ?? 'full');
  const [subtitleWordAnimation, setSubtitleWordAnimation] = useState<SubtitleWordAnimation>(() => getSavedStudioPreferences().subtitleWordAnimation ?? DEFAULT_STUDIO_PREFS.subtitleWordAnimation);
  const [subtitleOutlineWidth, setSubtitleOutlineWidth] = useState<number>(() => (getSavedStudioPreferences() as any).subtitleOutlineWidth ?? 4);
  const [subtitleOutlineColor, setSubtitleOutlineColor] = useState<string>(() => (getSavedStudioPreferences() as any).subtitleOutlineColor ?? '#000000');

  const [titleLinesMode, setTitleLinesMode] = useState<'auto' | '1' | '2' | '3'>(() => (getSavedStudioPreferences() as any).titleLinesMode ?? 'auto');
  const [titleBgEnabled, setTitleBgEnabled] = useState<boolean>(() => (getSavedStudioPreferences() as any).titleBgEnabled ?? false);
  const [titleBgColor, setTitleBgColor] = useState<string>(() => (getSavedStudioPreferences() as any).titleBgColor ?? '#000000');
  const [titleBgOpacity, setTitleBgOpacity] = useState<number>(() => (getSavedStudioPreferences() as any).titleBgOpacity ?? 80);
  const [titleOutlineWidth, setTitleOutlineWidth] = useState<number>(() => (getSavedStudioPreferences() as any).titleOutlineWidth ?? 3);
  const [titleOutlineColor, setTitleOutlineColor] = useState<string>(() => (getSavedStudioPreferences() as any).titleOutlineColor ?? '#000000');

  const loadedSubVideoIdRef = useRef<string>(videoId);
  const [customClipSubtitles, setCustomClipSubtitles] = useState<Record<string, CaptionChunk[]>>(() => {
    try {
      const saved = localStorage.getItem(`custom_subs_${videoId}`);
      return saved ? JSON.parse(saved) : {};
    } catch {
      return {};
    }
  });
  const [copyScriptStatus, setCopyScriptStatus] = useState<string | null>(null);
  const [saveScriptStatus, setSaveScriptStatus] = useState<string | null>(null);
  const [thumbDownloadStatus, setThumbDownloadStatus] = useState<string | null>(null);
  const [isSyncingAudio, setIsSyncingAudio] = useState<boolean>(false);
  const [syncAudioStatus, setSyncAudioStatus] = useState<string | null>(null);
  const [syncModalState, setSyncModalState] = useState<{
    status: 'syncing' | 'error';
    clip: ViralClip;
    clipIndex: number;
    clipTitle: string;
    rangeLabel: string;
    elapsedSec: number;
    errorMessage?: string;
  } | null>(null);
  const [showRenderSpecs, setShowRenderSpecs] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem(RENDER_SPECS_OPEN_KEY);
      if (saved === 'true') return true;
      if (saved === 'false') return false;
    } catch {
      // ignore storage failure
    }
    return false;
  });
  const [timingDisplayMode, setTimingDisplayMode] = useState<'clip' | 'source'>('clip');

  const [layoutMode, setLayoutMode] = useState<StudioLayoutMode>(() => {
    try {
      const saved = localStorage.getItem('ocypus_studio_layout_mode');
      if (saved === 'compact_pro') {
        return 'three_columns';
      }
      if (saved === 'classic' || saved === 'docked_bottom' || saved === 'three_columns' || saved === 'timeline_top') {
        return saved as StudioLayoutMode;
      }
    } catch {
      // ignore
    }
    return 'classic';
  });

  const handleSelectLayoutMode = (mode: StudioLayoutMode) => {
    setLayoutMode(mode);
    try {
      localStorage.setItem('ocypus_studio_layout_mode', mode);
    } catch {
      // ignore
    }
  };

  const syncAbortRef = useRef<AbortController | null>(null);
  const isSyncModalRunning = syncModalState?.status === 'syncing';
  const [dismissedBatchId, setDismissedBatchId] = useState<string | null>(null);
  const [renderElapsed, setRenderElapsed] = useState<{ batchKey: string; sec: number }>({ batchKey: '', sec: 0 });

  const isRenderActive = Boolean(
    isRendering ||
    batchProgress?.overall_status === 'running' ||
    batchProgress?.overall_status === 'cancelling'
  );
  const activeBatchKey = batchProgress?.batch_id || (isRendering ? '__launching__' : '');
  const isRenderModalOpen = Boolean((isRendering || batchProgress) && dismissedBatchId !== activeBatchKey);
  const renderElapsedSec = renderElapsed.batchKey === activeBatchKey ? renderElapsed.sec : 0;

  // Elapsed seconds ticker while render popup process is running
  useEffect(() => {
    if (!isRenderActive || !activeBatchKey) return;
    const timer = window.setInterval(() => {
      setRenderElapsed(prev =>
        prev.batchKey === activeBatchKey
          ? { batchKey: activeBatchKey, sec: prev.sec + 1 }
          : { batchKey: activeBatchKey, sec: 1 }
      );
    }, 1000);
    return () => window.clearInterval(timer);
  }, [isRenderActive, activeBatchKey]);

  // Elapsed seconds ticker while manual Auto-Sync blocking modal is active
  useEffect(() => {
    if (!isSyncModalRunning) return;
    const timer = window.setInterval(() => {
      setSyncModalState(prev => (prev && prev.status === 'syncing' ? { ...prev, elapsedSec: prev.elapsedSec + 1 } : prev));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [isSyncModalRunning]);

  // Abort any in-flight manual sync request on unmount or video switch (keyed by video_id)
  useEffect(() => {
    return () => {
      if (syncAbortRef.current) {
        try {
          syncAbortRef.current.abort();
        } catch {
          // ignore abort failure
        }
        syncAbortRef.current = null;
      }
    };
  }, [videoId]);

  // Persist edited/synced custom clip subtitles to localStorage for current videoId only
  useEffect(() => {
    if (videoId && loadedSubVideoIdRef.current === videoId) {
      try {
        localStorage.setItem(`custom_subs_${videoId}`, JSON.stringify(customClipSubtitles));
      } catch {
        // ignore storage quota failure
      }
    }
  }, [customClipSubtitles, videoId]);

  // Reload custom subtitles when background batch acoustic sync saves new chunks
  useEffect(() => {
    if (!videoId || externalSubtitlesVersion <= 0) return;
    try {
      const saved = localStorage.getItem(`custom_subs_${videoId}`);
      if (saved) {
        const parsed = JSON.parse(saved) as Record<string, CaptionChunk[]>;
        if (parsed && typeof parsed === 'object') {
          setCustomClipSubtitles(prev => ({ ...prev, ...parsed }));
        }
      }
    } catch {
      // ignore storage failure
    }
  }, [videoId, externalSubtitlesVersion]);

  const handleCloseRenderModal = () => {
    if (activeBatchKey) {
      setDismissedBatchId(activeBatchKey);
    }
    const hasCompletedClips = Boolean(batchProgress?.clips.some(c => c.status === 'completed'));
    if (batchProgress && !isRenderActive && !hasCompletedClips && onDismissProgress) {
      onDismissProgress();
    }
  };

  const handleToggleRenderSpecs = () => {
    setShowRenderSpecs(prev => {
      const next = !prev;
      try {
        localStorage.setItem(RENDER_SPECS_OPEN_KEY, String(next));
      } catch {
        // ignore storage failure
      }
      return next;
    });
  };

  const [createZip, setCreateZip] = useState<boolean>(false);
  const [activeSettingsTab, setActiveSettingsTab] = useState<'layout' | 'subtitles' | 'title' | 'branding' | 'audio' | 'export' | 'all'>('subtitles');
  const [layoutSubTab, setLayoutSubTab] = useState<'aspect' | 'facecam'>('aspect');
  const [subtitlesSubTab, setSubtitlesSubTab] = useState<'style_preset' | 'appearance' | 'sync_edit'>('style_preset');
  const [titleSubTab, setTitleSubTab] = useState<'hook_text' | 'style_pos'>('hook_text');
  const [brandingSubTab, setBrandingSubTab] = useState<'source_wm' | 'creator_wm'>('source_wm');
  const [compactWmLabelStyleOpen, setCompactWmLabelStyleOpen] = useState<boolean>(false);

  const showAllSubSections = activeSettingsTab === 'all';
  const showLayoutAspect = showAllSubSections || layoutSubTab === 'aspect';
  const showLayoutFacecam = showAllSubSections || layoutSubTab === 'facecam';
  const showTitleHookText = showAllSubSections || titleSubTab === 'hook_text';
  const showTitleStylePos = showAllSubSections || titleSubTab === 'style_pos';
  const showSubPresetMode = showAllSubSections || subtitlesSubTab === 'style_preset';
  const showSubAppearance = showAllSubSections || subtitlesSubTab === 'appearance';
  const showSubSyncEdit = showAllSubSections || subtitlesSubTab === 'sync_edit';
  const showWmSource = showAllSubSections || brandingSubTab === 'source_wm';
  const showWmCreator = showAllSubSections || brandingSubTab === 'creator_wm';
  const showWmLabelDetails = showAllSubSections || compactWmLabelStyleOpen;
  const [showResetDefaultsModal, setShowResetDefaultsModal] = useState<boolean>(false);
  const [showRenderConfirmModal, setShowRenderConfirmModal] = useState<boolean>(false);
  const [skipRenderConfirm, setSkipRenderConfirm] = useState<boolean>(() => {
    try {
      return localStorage.getItem(SKIP_RENDER_CONFIRM_KEY) === 'true';
    } catch {
      return false;
    }
  });
  const [dontAskRenderAgainChecked, setDontAskRenderAgainChecked] = useState<boolean>(false);

  const updateSkipRenderConfirm = useCallback((shouldSkip: boolean) => {
    setSkipRenderConfirm(shouldSkip);
    try {
      if (shouldSkip) {
        localStorage.setItem(SKIP_RENDER_CONFIRM_KEY, 'true');
      } else {
        localStorage.removeItem(SKIP_RENDER_CONFIRM_KEY);
      }
    } catch {
      // ignore storage failure
    }
  }, []);

  useEffect(() => {
    if (!showRenderConfirmModal) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowRenderConfirmModal(false);
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [showRenderConfirmModal]);

  // Custom Font Library State
  const [availableFonts, setAvailableFonts] = useState<FontItem[]>([
    { name: 'Outfit', is_custom: false },
    { name: 'Montserrat', is_custom: false },
    { name: 'Inter', is_custom: false },
    { name: 'Impact', is_custom: false },
    { name: 'Bebas Neue', is_custom: false },
    { name: 'Anton', is_custom: false },
    { name: 'Poppins', is_custom: false },
    { name: 'Arial Black', is_custom: false },
  ]);
  const [isUploadingFont, setIsUploadingFont] = useState<boolean>(false);
  const [isTitleFontDragging, setIsTitleFontDragging] = useState<boolean>(false);
  const [isSubFontDragging, setIsSubFontDragging] = useState<boolean>(false);
  const titleFontInputRef = useRef<HTMLInputElement | null>(null);
  const subtitleFontInputRef = useRef<HTMLInputElement | null>(null);
  const [fileNamePrefix, setFileNamePrefix] = useState<string>(() => getSavedStudioPreferences().fileNamePrefix ?? DEFAULT_STUDIO_PREFS.fileNamePrefix);
  const [fileNameSuffix, setFileNameSuffix] = useState<string>(() => getSavedStudioPreferences().fileNameSuffix ?? DEFAULT_STUDIO_PREFS.fileNameSuffix);

  // Manual Up/Down positioning for All Formats
  const [titleYPercent, setTitleYPercent] = useState<number>(() => getSavedStudioPreferences().titleYPercent ?? DEFAULT_STUDIO_PREFS.titleYPercent);
  const [titleXPercent, setTitleXPercent] = useState<number>(() => getSavedStudioPreferences().titleXPercent ?? DEFAULT_STUDIO_PREFS.titleXPercent);
  const [subtitleYPercent, setSubtitleYPercent] = useState<number>(() => getSavedStudioPreferences().subtitleYPercent ?? DEFAULT_STUDIO_PREFS.subtitleYPercent);
  const [subtitleOffsetSeconds, setSubtitleOffsetSeconds] = useState<number>(() => getSavedStudioPreferences().subtitleOffsetSeconds ?? DEFAULT_STUDIO_PREFS.subtitleOffsetSeconds);
  const [subtitlePositionMode, setSubtitlePositionMode] = useState<SubtitlePositionMode>(() => getSavedStudioPreferences().subtitlePositionMode ?? DEFAULT_STUDIO_PREFS.subtitlePositionMode);
  const [subtitleCenterYPercent, setSubtitleCenterYPercent] = useState<number>(() => getSavedStudioPreferences().subtitleCenterYPercent ?? DEFAULT_STUDIO_PREFS.subtitleCenterYPercent);
  const [isCustomTitleY, setIsCustomTitleY] = useState<boolean>(() => getSavedStudioPreferences().isCustomTitleY ?? DEFAULT_STUDIO_PREFS.isCustomTitleY);
  const [titleDuration, setTitleDuration] = useState<TitleDurationOption>(() => getSavedStudioPreferences().titleDuration ?? DEFAULT_STUDIO_PREFS.titleDuration);
  // Hook Teaser Frame Template states
  const [hookMode, setHookMode] = useState<HookModeOption>(() => getSavedStudioPreferences().hookMode ?? DEFAULT_STUDIO_PREFS.hookMode);
  const [hookTeaserDuration, setHookTeaserDuration] = useState<number>(() => getSavedStudioPreferences().hookTeaserDuration ?? DEFAULT_STUDIO_PREFS.hookTeaserDuration);
  const [hookTeaserTransition, setHookTeaserTransition] = useState<HookTeaserTransitionOption>(() => getSavedStudioPreferences().hookTeaserTransition ?? DEFAULT_STUDIO_PREFS.hookTeaserTransition);
  const [hookTeaserFrameTime, setHookTeaserFrameTime] = useState<number>(() => getSavedStudioPreferences().hookTeaserFrameTime ?? DEFAULT_STUDIO_PREFS.hookTeaserFrameTime);
  const [hookTeaserCustomImage, setHookTeaserCustomImage] = useState<string>('');
  const [hookTeaserCustomImageUrl, setHookTeaserCustomImageUrl] = useState<string>('');
  const [previewPhase, setPreviewPhase] = useState<'teaser' | 'main'>('teaser');
  const [teaserElapsed, setTeaserElapsed] = useState<number>(0);
  const [teaserAutoSnapshotUrl, setTeaserAutoSnapshotUrl] = useState<string>('');
  const [isUploadingTeaserImage, setIsUploadingTeaserImage] = useState<boolean>(false);
  const [frameCacheVersion, setFrameCacheVersion] = useState<number>(0);

  // Subscribe to background frame pre-warm completions
  useEffect(() => {
    return subscribeFramePrewarm(() => {
      setFrameCacheVersion(v => v + 1);
    });
  }, []);

  // Opsi B: Pre-warm lightweight per-clip Reel thumbnails for all clips (respects backend CPU preset worker cap)
  useEffect(() => {
    if (!videoId || !allClips || allClips.length === 0) return;
    const timer = window.setTimeout(() => {
      const timestamps = allClips.map(clip =>
        computeClipFrameTimestamp(clip, hookMode, hookTeaserFrameTime)
      );
      void prewarmClipFramesBatch(
        videoId,
        videoUrl,
        timestamps,
        getStoredCookies() || undefined
      );
    }, 350);
    return () => window.clearTimeout(timer);
  }, [videoId, videoUrl, allClips, hookMode, hookTeaserFrameTime]);

  // Original Voice Audio Boost (0% - 200%, default 100%)
  const [originalAudioVolume, setOriginalAudioVolume] = useState<number>(() => getSavedStudioPreferences().originalAudioVolume ?? DEFAULT_STUDIO_PREFS.originalAudioVolume);

  // Background Music (BGM) state
  const [bgmEnabled, setBgmEnabled] = useState<boolean>(false);
  const [bgmFileName, setBgmFileName] = useState<string>('');
  const [bgmFilePath, setBgmFilePath] = useState<string>('');
  const [bgmAudioUrl, setBgmAudioUrl] = useState<string>('');
  const [bgmVolume, setBgmVolume] = useState<number>(() => getSavedStudioPreferences().bgmVolume ?? DEFAULT_STUDIO_PREFS.bgmVolume);
  const [bgmDuration, setBgmDuration] = useState<number>(0);
  const [bgmStartOffset, setBgmStartOffset] = useState<number>(0);
  const [isBgmPlaying, setIsBgmPlaying] = useState<boolean>(false);
  const [isUploadingBgm, setIsUploadingBgm] = useState<boolean>(false);
  const [isBgmDragging, setIsBgmDragging] = useState<boolean>(false);
  const bgmAudioRef = useRef<HTMLAudioElement | null>(null);

  // Hook Sound Effect (SFX) state
  const [hookSfxFileName, setHookSfxFileName] = useState<string>('');
  const [hookSfxFilePath, setHookSfxFilePath] = useState<string>('');
  const [hookSfxAudioUrl, setHookSfxAudioUrl] = useState<string>('');
  const [hookSfxVolume, setHookSfxVolume] = useState<number>(() => getSavedStudioPreferences().hookSfxVolume ?? DEFAULT_STUDIO_PREFS.hookSfxVolume);
  const [isHookSfxPlaying, setIsHookSfxPlaying] = useState<boolean>(false);
  const [isUploadingHookSfx, setIsUploadingHookSfx] = useState<boolean>(false);
  const [isHookSfxDragging, setIsHookSfxDragging] = useState<boolean>(false);
  const hookSfxAudioRef = useRef<HTMLAudioElement | null>(null);

  const phoneContainerRef = useRef<HTMLDivElement | null>(null);

  // 1. Source Channel Watermark (Branding sumber YouTube)
  const [sourceWatermarkEnabled, setSourceWatermarkEnabled] = useState<boolean>(() => getSavedStudioPreferences().sourceWatermarkEnabled ?? DEFAULT_STUDIO_PREFS.sourceWatermarkEnabled);
  const [sourceWatermarkType, setSourceWatermarkType] = useState<'image' | 'text' | 'badge'>(() => getSavedStudioPreferences().sourceWatermarkType ?? DEFAULT_STUDIO_PREFS.sourceWatermarkType);
  const [sourceWatermarkImageFileName, setSourceWatermarkImageFileName] = useState<string>(() => getSavedStudioPreferences().sourceWatermarkImageFileName || 'channel_avatar.png');
  const [sourceWatermarkImageFilePath, setSourceWatermarkImageFilePath] = useState<string>(() => {
    const savedPath = getSavedStudioPreferences().sourceWatermarkImageFilePath || '';
    return isPoisonedSourceWatermarkUrl(savedPath) ? '' : savedPath;
  });
  const [sourceWatermarkImageUrl, setSourceWatermarkImageUrl] = useState<string>(() => {
    const saved = getSavedStudioPreferences();
    if (saved.sourceWatermarkType === 'badge' && saved.sourceWatermarkImageUrl?.includes('wm_badge_') && !isPoisonedSourceWatermarkUrl(saved.sourceWatermarkImageUrl)) {
      return saved.sourceWatermarkImageUrl;
    }
    if (saved.sourceWatermarkType === 'image' && saved.sourceWatermarkImageUrl?.includes('wm_avatar_') && !isPoisonedSourceWatermarkUrl(saved.sourceWatermarkImageUrl)) {
      return saved.sourceWatermarkImageUrl;
    }
    if (channelAvatarUrl && !isPoisonedSourceWatermarkUrl(channelAvatarUrl)) {
      return channelAvatarUrl;
    }
    if (saved.sourceWatermarkImageUrl && !isPoisonedSourceWatermarkUrl(saved.sourceWatermarkImageUrl)) {
      return saved.sourceWatermarkImageUrl;
    }
    return '';
  });
  const [sourceWatermarkText, setSourceWatermarkText] = useState<string>(() => {
    const savedText = getSavedStudioPreferences().sourceWatermarkText;
    if (savedText && !isPlaceholderChannelName(savedText)) return savedText;
    return !isPlaceholderChannelName(channelName) ? (channelName || '') : '';
  });
  const [sourceWatermarkSize, setSourceWatermarkSize] = useState<number>(() => getSavedStudioPreferences().sourceWatermarkSize ?? DEFAULT_STUDIO_PREFS.sourceWatermarkSize);
  const [sourceWatermarkOpacity, setSourceWatermarkOpacity] = useState<number>(() => getSavedStudioPreferences().sourceWatermarkOpacity ?? DEFAULT_STUDIO_PREFS.sourceWatermarkOpacity);
  const [sourceWatermarkX, setSourceWatermarkX] = useState<number>(() => getSavedStudioPreferences().sourceWatermarkX ?? DEFAULT_STUDIO_PREFS.sourceWatermarkX);
  const [sourceWatermarkY, setSourceWatermarkY] = useState<number>(() => getSavedStudioPreferences().sourceWatermarkY ?? DEFAULT_STUDIO_PREFS.sourceWatermarkY);
  const [sourceWatermarkLabelEnabled, setSourceWatermarkLabelEnabled] = useState<boolean>(() => getSavedStudioPreferences().sourceWatermarkLabelEnabled ?? DEFAULT_STUDIO_PREFS.sourceWatermarkLabelEnabled);
  const [sourceWatermarkLabelText, setSourceWatermarkLabelText] = useState<string>(() => getSavedStudioPreferences().sourceWatermarkLabelText ?? DEFAULT_STUDIO_PREFS.sourceWatermarkLabelText);
  const [sourceWatermarkLabelPosition, setSourceWatermarkLabelPosition] = useState<'top' | 'left' | 'bottom'>(() => getSavedStudioPreferences().sourceWatermarkLabelPosition ?? DEFAULT_STUDIO_PREFS.sourceWatermarkLabelPosition);
  const [sourceWatermarkLabelColor, setSourceWatermarkLabelColor] = useState<string>(() => getSavedStudioPreferences().sourceWatermarkLabelColor ?? DEFAULT_STUDIO_PREFS.sourceWatermarkLabelColor);
  const [sourceWatermarkLabelOutlineWidth, setSourceWatermarkLabelOutlineWidth] = useState<number>(() => getSavedStudioPreferences().sourceWatermarkLabelOutlineWidth ?? DEFAULT_STUDIO_PREFS.sourceWatermarkLabelOutlineWidth);
  const [sourceWatermarkLabelOutlineColor, setSourceWatermarkLabelOutlineColor] = useState<string>(() => getSavedStudioPreferences().sourceWatermarkLabelOutlineColor ?? DEFAULT_STUDIO_PREFS.sourceWatermarkLabelOutlineColor);

  // Cached YouTube branding asset paths
  const [channelAvatarFilePath, setChannelAvatarFilePath] = useState<string>(() => {
    const savedPath = getSavedStudioPreferences().sourceWatermarkImageFilePath || '';
    return isPoisonedSourceWatermarkUrl(savedPath) ? '' : savedPath;
  });
  const [channelAvatarUrlCached, setChannelAvatarUrlCached] = useState<string>('');
  const [channelBadgeFilePath, setChannelBadgeFilePath] = useState<string>('');
  const [channelBadgeUrl, setChannelBadgeUrl] = useState<string>('');

  // 2. Creator Watermark (Watermark khusus pembuat klip dari media sendiri / teks)
  const [creatorWatermarkEnabled, setCreatorWatermarkEnabled] = useState<boolean>(() => getSavedStudioPreferences().creatorWatermarkEnabled ?? DEFAULT_STUDIO_PREFS.creatorWatermarkEnabled);
  const [creatorWatermarkType, setCreatorWatermarkType] = useState<'image' | 'text'>(() => getSavedStudioPreferences().creatorWatermarkType ?? DEFAULT_STUDIO_PREFS.creatorWatermarkType);
  const [creatorWatermarkImageFileName, setCreatorWatermarkImageFileName] = useState<string>(() => getSavedStudioPreferences().creatorWatermarkImageFileName || '');
  const [creatorWatermarkImageFilePath, setCreatorWatermarkImageFilePath] = useState<string>(() => getSavedStudioPreferences().creatorWatermarkImageFilePath || '');
  const [creatorWatermarkImageUrl, setCreatorWatermarkImageUrl] = useState<string>(() => getSavedStudioPreferences().creatorWatermarkImageUrl || '');
  const [creatorWatermarkText, setCreatorWatermarkText] = useState<string>(() => getSavedStudioPreferences().creatorWatermarkText ?? DEFAULT_STUDIO_PREFS.creatorWatermarkText);
  const [creatorWatermarkSize, setCreatorWatermarkSize] = useState<number>(() => getSavedStudioPreferences().creatorWatermarkSize ?? DEFAULT_STUDIO_PREFS.creatorWatermarkSize);
  const [creatorWatermarkOpacity, setCreatorWatermarkOpacity] = useState<number>(() => getSavedStudioPreferences().creatorWatermarkOpacity ?? DEFAULT_STUDIO_PREFS.creatorWatermarkOpacity);
  const [creatorWatermarkX, setCreatorWatermarkX] = useState<number>(() => getSavedStudioPreferences().creatorWatermarkX ?? DEFAULT_STUDIO_PREFS.creatorWatermarkX);
  const [creatorWatermarkY, setCreatorWatermarkY] = useState<number>(() => getSavedStudioPreferences().creatorWatermarkY ?? DEFAULT_STUDIO_PREFS.creatorWatermarkY);
  const [isUploadingCreatorWatermark, setIsUploadingCreatorWatermark] = useState<boolean>(false);
  const [isCreatorWatermarkDragging, setIsCreatorWatermarkDragging] = useState<boolean>(false);

  // Channel Branding auto-detection states from YouTube
  const [detectedChannelName, setDetectedChannelName] = useState<string>(() =>
    !isPlaceholderChannelName(channelName) ? (channelName || '') : ''
  );
  const [detectedAvatarUrl, setDetectedAvatarUrl] = useState<string>(() =>
    channelAvatarUrl && !isPoisonedSourceWatermarkUrl(channelAvatarUrl) ? channelAvatarUrl : ''
  );
  const [isFetchingBranding, setIsFetchingBranding] = useState<boolean>(false);
  const prevChannelNameRef = useRef<string>(!isPlaceholderChannelName(channelName) ? (channelName || '') : '');
  const lastSyncedBrandingSigRef = useRef<string>('');
  const sourceBrandingBrokenRetryRef = useRef<boolean>(false);

  useEffect(() => {
    const validPropName = !isPlaceholderChannelName(channelName) ? (channelName || '') : '';
    if (validPropName && validPropName !== prevChannelNameRef.current) {
      prevChannelNameRef.current = validPropName;
      setDetectedChannelName(validPropName);
      if (sourceWatermarkType === 'text') {
        const handle = validPropName.trim().startsWith('@') ? validPropName.trim() : `@${validPropName.trim().replace(/\s+/g, '')}`;
        setSourceWatermarkText(handle);
      } else {
        setSourceWatermarkText(validPropName);
      }
    } else if (validPropName && (!detectedChannelName || isPlaceholderChannelName(detectedChannelName))) {
      setDetectedChannelName(validPropName);
      if (!sourceWatermarkText || isPlaceholderChannelName(sourceWatermarkText)) {
        setSourceWatermarkText(validPropName);
      }
    }

    const validPropAvatar = channelAvatarUrl && !isPoisonedSourceWatermarkUrl(channelAvatarUrl) ? channelAvatarUrl : '';
    if (validPropAvatar && validPropAvatar !== detectedAvatarUrl) {
      setDetectedAvatarUrl(validPropAvatar);
      if (sourceWatermarkType !== 'badge' && (!sourceWatermarkImageUrl || isPoisonedSourceWatermarkUrl(sourceWatermarkImageUrl))) {
        setSourceWatermarkImageUrl(validPropAvatar);
      }
    }
  }, [channelName, channelAvatarUrl]);

  const [hasWebCodecs] = useState<boolean>(() => isWebCodecsGpuSupported());

  // Hardware acceleration / Video Encoder state:
  // Defaults to Client GPU Hardware Acceleration ('client_gpu') to offload all rendering work to user's device (0% server load)
  const [hardwareAccel, setHardwareAccel] = useState<HardwareAccelOption>(() => {
    const saved = getSavedStudioPreferences().hardwareAccel;
    if (saved) {
      if (saved === 'client_gpu' && isWebCodecsGpuSupported()) return 'client_gpu';
      if (saved === 'browser_wasm') return 'browser_wasm';
      if (saved === 'auto' || saved === 'cpu') return saved;
    }
    return isWebCodecsGpuSupported() ? 'client_gpu' : 'browser_wasm';
  });
  const [hardwareInfo, setHardwareInfo] = useState<HardwareAccelInfo | null>(null);
  const [hwDropdownOpen, setHwDropdownOpen] = useState<boolean>(false);
  const [hwDropdownStyle, setHwDropdownStyle] = useState<React.CSSProperties>({});
  const [hwDropdownDirection, setHwDropdownDirection] = useState<'up' | 'down'>('down');
  const hwDropdownRef = useRef<HTMLDivElement | null>(null);
  const hwTriggerRef = useRef<HTMLButtonElement | null>(null);
  const hwMenuRef = useRef<HTMLDivElement | null>(null);

  const updateHwDropdownPlacement = useCallback(() => {
    const triggerEl = hwTriggerRef.current;
    if (!triggerEl || typeof window === 'undefined') return;
    const rect = triggerEl.getBoundingClientRect();
    const controlsPane = triggerEl.closest('.studio-controls-pane') as HTMLElement | null;
    const controlsPaneStyle = controlsPane ? window.getComputedStyle(controlsPane) : null;
    const isScrollablePane = Boolean(
      controlsPane &&
      controlsPaneStyle &&
      (controlsPaneStyle.overflowY === 'auto' || controlsPaneStyle.overflowY === 'scroll') &&
      controlsPane.scrollHeight > controlsPane.clientHeight + 2
    );

    const viewportH = window.innerHeight;
    const spaceBelowViewport = Math.max(0, viewportH - rect.bottom - 10);
    const spaceAboveViewport = Math.max(0, rect.top - 10);

    // Also inspect the scrollable pane bounds so the floating menu stays visually anchored cleanly
    let effectiveSpaceBelow = spaceBelowViewport;
    let effectiveSpaceAbove = spaceAboveViewport;
    if (isScrollablePane && controlsPane) {
      const paneRect = controlsPane.getBoundingClientRect();
      // If trigger itself scrolled completely out of the pane viewport, close the dropdown
      if (rect.bottom < paneRect.top + 8 || rect.top > paneRect.bottom - 8) {
        setHwDropdownOpen(false);
        return;
      }
      effectiveSpaceBelow = Math.min(spaceBelowViewport, Math.max(spaceBelowViewport, viewportH - rect.bottom - 10));
      effectiveSpaceAbove = spaceAboveViewport;
    }

    const desiredHeight = 320;
    const shouldOpenUp = effectiveSpaceBelow < desiredHeight && effectiveSpaceAbove > effectiveSpaceBelow;
    const availableHeight = shouldOpenUp ? effectiveSpaceAbove : effectiveSpaceBelow;
    const maxHeight = Math.max(170, Math.min(360, Math.floor(availableHeight - 8)));

    setHwDropdownDirection(shouldOpenUp ? 'up' : 'down');
    if (shouldOpenUp) {
      setHwDropdownStyle({
        position: 'fixed',
        left: `${Math.round(rect.left)}px`,
        width: `${Math.round(rect.width)}px`,
        bottom: `${Math.round(viewportH - rect.top + 6)}px`,
        top: 'auto',
        right: 'auto',
        maxHeight: `${maxHeight}px`,
      });
    } else {
      setHwDropdownStyle({
        position: 'fixed',
        left: `${Math.round(rect.left)}px`,
        width: `${Math.round(rect.width)}px`,
        top: `${Math.round(rect.bottom + 6)}px`,
        bottom: 'auto',
        right: 'auto',
        maxHeight: `${maxHeight}px`,
      });
    }
  }, []);

  useEffect(() => {
    if (!hwDropdownOpen) return;
    updateHwDropdownPlacement();

    const handlePointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (hwDropdownRef.current && target && !hwDropdownRef.current.contains(target)) {
        setHwDropdownOpen(false);
      }
    };
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setHwDropdownOpen(false);
      }
    };
    const handleScrollOrResize = (e?: Event) => {
      if (e?.target && hwMenuRef.current && (e.target === hwMenuRef.current || hwMenuRef.current.contains(e.target as Node))) {
        return;
      }
      updateHwDropdownPlacement();
    };

    document.addEventListener('pointerdown', handlePointerDown);
    document.addEventListener('keydown', handleKeyDown);
    window.addEventListener('scroll', handleScrollOrResize, true);
    window.addEventListener('resize', handleScrollOrResize);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      document.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('scroll', handleScrollOrResize, true);
      window.removeEventListener('resize', handleScrollOrResize);
    };
  }, [hwDropdownOpen, updateHwDropdownPlacement]);

  useEffect(() => {
    // Fetch server hardware support and GPU info
    const fetchHardwareSupport = async () => {
      try {
        const res = await resilientFetch('/api/hardware-accel', { maxRetries: 4, retryDelay: 1000, silent: true });
        if (res.ok) {
          const data: HardwareAccelInfo = await res.json();
          setHardwareInfo(data);
          // If user previously had a server encoder selected that is unavailable on this host (e.g. nvenc on VPS),
          // automatically fallback to client_gpu instead of keeping an unavailable selection!
          setHardwareAccel(current => {
            if (current === 'nvenc' && !data.support?.nvenc) {
              return isWebCodecsGpuSupported() ? 'client_gpu' : 'browser_wasm';
            }
            if (current === 'amf' && !data.support?.amf) {
              return isWebCodecsGpuSupported() ? 'client_gpu' : 'browser_wasm';
            }
            if (current === 'qsv' && !data.support?.qsv) {
              return isWebCodecsGpuSupported() ? 'client_gpu' : 'browser_wasm';
            }
            return current;
          });
        }
      } catch {
        // Backend offline or loading
      }
    };

    fetchHardwareSupport();
  }, []);

  const loadCustomFontFace = (name: string, url: string) => {
    try {
      const font = new FontFace(name, `url(${url})`, {
        weight: '100 900',
        style: 'normal',
      });
      font.load().then(loaded => {
        (document.fonts as Set<FontFace>).add(loaded);
      }).catch(err => console.warn(`Font '${name}' load error:`, err));
    } catch (e) {
      console.warn('FontFace API error:', e);
    }
  };

  useEffect(() => {
    const fetchAvailableFonts = async () => {
      try {
        const res = await resilientFetch('/api/fonts', { maxRetries: 3, retryDelay: 1000, silent: true });
        if (res.ok) {
          const data = await res.json();
          if (data.success && Array.isArray(data.fonts)) {
            setAvailableFonts(data.fonts);
            data.fonts.forEach((f: FontItem) => {
              if (f.url) loadCustomFontFace(f.name, f.url);
            });
          }
        }
      } catch {
        // Fallback to built-in fonts
      }
    };
    fetchAvailableFonts();
  }, []);

  const handleUploadFont = async (file: File, target: 'title' | 'subtitle') => {
    if (!file) return;
    setIsUploadingFont(true);
    const formData = new FormData();
    formData.append('file', file);
    try {
      const res = await resilientFetch('/api/upload-font', {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (data.success && data.font_name) {
        if (data.url) loadCustomFontFace(data.font_name, data.url);
        setAvailableFonts(prev => {
          if (!prev.some(f => f.name.toLowerCase() === data.font_name.toLowerCase())) {
            return [...prev, { name: data.font_name, is_custom: true, filename: data.filename, url: data.url }];
          }
          return prev;
        });
        if (target === 'title') {
          setTitleFont(data.font_name);
        } else {
          setCaptionFont(data.font_name);
        }
      }
    } catch (err) {
      console.error('Failed to upload custom font:', err);
    } finally {
      setIsUploadingFont(false);
    }
  };

  // Playable video player state
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTime, setCurrentTime] = useState<number>(0);
  const [isMuted, setIsMuted] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem(PREVIEW_MUTE_STORAGE_KEY);
      if (saved === 'true') return true;
      if (saved === 'false') return false;
    } catch {
      // ignore storage failure
    }
    return false;
  });
  const isMutedRef = useRef<boolean>(isMuted);
  const allowPlaybackRef = useRef<boolean>(false);
  const [isLooping, setIsLooping] = useState<boolean>(true);
  const [playerReady, setPlayerReady] = useState<boolean>(false);
  const [isLiveTitleOverflow, setIsLiveTitleOverflow] = useState<boolean>(false);
  const [liveTitleMarqueeSec, setLiveTitleMarqueeSec] = useState<number>(12);
  const liveTitleViewportRef = useRef<HTMLDivElement | null>(null);
  const liveTitleMeasureRef = useRef<HTMLSpanElement | null>(null);

  useEffect(() => {
    isMutedRef.current = isMuted;
    try {
      localStorage.setItem(PREVIEW_MUTE_STORAGE_KEY, String(isMuted));
    } catch {
      // ignore storage failure
    }
    if (directVideoRef.current) {
      directVideoRef.current.muted = isMuted;
    }
    if (previewPlayerRef.current) {
      try {
        if (typeof previewPlayerRef.current.setMuted === 'function') {
          previewPlayerRef.current.setMuted(isMuted);
        } else if (isMuted && typeof previewPlayerRef.current.mute === 'function') {
          previewPlayerRef.current.mute();
        } else if (!isMuted && typeof previewPlayerRef.current.unMute === 'function') {
          previewPlayerRef.current.unMute();
          if (typeof previewPlayerRef.current.setVolume === 'function') {
            previewPlayerRef.current.setVolume(100);
          }
        }
      } catch {
        // player not attached yet
      }
    }
  }, [isMuted, playerReady]);

  // Face & object detection tracking state
  const [faceBox, setFaceBox] = useState<{ cx: number; cy: number; w: number; h: number; found: boolean; type?: string }>({
    cx: 0.5,
    cy: 0.35,
    w: 0.25,
    h: 0.25,
    found: false,
  });
  const [autoTrackedKeyframes, setAutoTrackedKeyframes] = useState<FramingKeyframe[]>([]);
  const [autoTrackingSource, setAutoTrackingSource] = useState<string | null>(null);
  const [rawPreviewMeta, setRawPreviewMeta] = useState<{
    url: string;
    videoId: string;
    start: number;
    end: number;
  } | null>(null);
  const [isAutoTrackingLoading, setIsAutoTrackingLoading] = useState<boolean>(false);
  const [isClipUntracked, setIsClipUntracked] = useState<boolean>(false);
  const [showTrackingModal, setShowTrackingModal] = useState<boolean>(false);
  const [dismissedTrackingKey, setDismissedTrackingKey] = useState<string>('');
  const [activeTrackingBaseKey, setActiveTrackingBaseKey] = useState<string>('');
  const [trackingElapsedSec, setTrackingElapsedSec] = useState<number>(0);
  const [isAutoGeneratingKeyframes, setIsAutoGeneratingKeyframes] = useState<boolean>(false);
  const autoTrackingClipKeyRef = useRef<string>('');
  const lastFetchedTrackingKeyRef = useRef<string>('');
  const trackedTimelineMemCacheRef = useRef<Map<string, {
    primaryBox?: any;
    keyframes: FramingKeyframe[];
    source?: string;
    rawPreviewUrl?: string;
    clipStart?: number;
    clipEnd?: number;
  }>>(new Map());
  const trackingRunIdRef = useRef<number>(0);
  const isManualRetrackingRef = useRef<boolean>(false);
  const autoSyncedClipKeysRef = useRef<Set<string>>(new Set());
  const handleAcousticSyncRef = useRef<((targetClip?: ViralClip) => Promise<void>) | null>(null);

  const previewPlayerRef = useRef<any>(null);
  const directVideoRef = useRef<HTMLVideoElement | null>(null);
  const ambientVideoRef = useRef<HTMLVideoElement | null>(null);
  const trackingTimerRef = useRef<number | null>(null);
  const rvfcIdRef = useRef<number | null>(null);
  const rvfcActiveRef = useRef<boolean>(false);
  const rvfcVideoElRef = useRef<HTMLVideoElement | null>(null);
  const lastPlayerIdentityRef = useRef<string>('');
  const pendingVideoResumeRef = useRef<{ absTime: number; shouldPlay: boolean } | null>(null);
  const directTimeOffsetRef = useRef<number>(0);
  const isPlayingRef = useRef<boolean>(false);
  const previewPhaseRef = useRef<'teaser' | 'main'>('teaser');
  const hookModeRef = useRef<string>(hookMode);
  const transitioningToMainRef = useRef<boolean>(false);
  const filmstripTrackRef = useRef<HTMLDivElement>(null);

  const handleScrollFilmstripLeft = () => {
    if (filmstripTrackRef.current) {
      filmstripTrackRef.current.scrollBy({ left: -360, behavior: 'smooth' });
    }
  };

  const handleScrollFilmstripRight = () => {
    if (filmstripTrackRef.current) {
      filmstripTrackRef.current.scrollBy({ left: 360, behavior: 'smooth' });
    }
  };

  useEffect(() => {
    isPlayingRef.current = isPlaying;
  }, [isPlaying]);

  useEffect(() => {
    previewPhaseRef.current = previewPhase;
  }, [previewPhase]);

  useEffect(() => {
    hookModeRef.current = hookMode;
  }, [hookMode]);

  // Keep selectedClips in sync if markedClips updates from outside (including 0 clips)
  useEffect(() => {
    setSelectedClips(markedClips);
  }, [markedClips]);

  // Sync active clip from external selection into preview
  useEffect(() => {
    if (activeClip) {
      const idx = allClips.findIndex(
        c => c.start_time === activeClip.start_time && c.end_time === activeClip.end_time
      );
      if (idx !== -1) {
        setPreviewClipIndex(idx);
      }
    }
  }, [activeClip, allClips]);

  const currentPreviewClip = allClips[previewClipIndex] || allClips[0] || null;
  const clipStart = currentPreviewClip ? currentPreviewClip.start_time : 0;
  const clipEnd = currentPreviewClip ? currentPreviewClip.end_time : 60;
  const clipDuration = Math.max(1, clipEnd - clipStart);

  const isNativeDirectVideo = useMemo(() => Boolean(
    (videoUrl && (
      videoUrl.endsWith('.mp4') ||
      videoUrl.endsWith('.webm') ||
      videoUrl.endsWith('.mov') ||
      videoUrl.endsWith('.mkv') ||
      videoUrl.includes('/api/video') ||
      videoUrl.startsWith('blob:')
    )) ||
    videoId?.startsWith('upload_') ||
    videoId?.startsWith('gdrive_')
  ), [videoUrl, videoId]);

  const rawPreviewVideoUrl = useMemo(() => {
    if (isNativeDirectVideo || !rawPreviewMeta || !videoId) return null;
    if (rawPreviewMeta.videoId !== videoId) return null;
    if (
      Math.abs(rawPreviewMeta.start - clipStart) > 0.05 ||
      Math.abs(rawPreviewMeta.end - clipEnd) > 0.05
    ) {
      return null;
    }
    return rawPreviewMeta.url;
  }, [isNativeDirectVideo, rawPreviewMeta, videoId, clipStart, clipEnd]);

  const rawPreviewActive = Boolean(rawPreviewVideoUrl);
  const effectiveDirectVideoSrc = rawPreviewVideoUrl
    ? rawPreviewVideoUrl
    : (videoUrl ? encodeURI(videoUrl) : `/api/video/${encodeURIComponent(videoId || '')}`);
  const isDirectSource = Boolean(isNativeDirectVideo || rawPreviewActive);
  const directTimeOffset = rawPreviewActive ? clipStart : 0;
  directTimeOffsetRef.current = directTimeOffset;
  const toVideoTime = useCallback((absTime: number) => Math.max(0, absTime - directTimeOffset), [directTimeOffset]);
  const toAbsTime = useCallback((videoTime: number) => videoTime + directTimeOffset, [directTimeOffset]);

  const seekDirectVideosAbs = useCallback((absTime: number, pauseAll: boolean = false) => {
    const vidT = Math.max(0, absTime - directTimeOffsetRef.current);
    [directVideoRef.current, ambientVideoRef.current].forEach((vid) => {
      if (!vid) return;
      if (pauseAll && !vid.paused) vid.pause();
      vid.currentTime = vidT;
      if (pauseAll) vid.pause();
    });
    return vidT;
  }, []);

  const pauseAllDirectVideos = useCallback(() => {
    [directVideoRef.current, ambientVideoRef.current].forEach((vid) => {
      if (vid && !vid.paused) vid.pause();
    });
  }, []);

  // Precompute and partition caption words/chunks for currentPreviewClip
  const captionChunks = useMemo<CaptionChunk[]>(() => {
    if (!currentPreviewClip) return [];
    const clipKey = `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`;
    if (customClipSubtitles[clipKey]) {
      return customClipSubtitles[clipKey];
    }
    const clipStart = currentPreviewClip.start_time;
    const clipEnd = currentPreviewClip.end_time;

    const allWords: CaptionWord[] = [];

    // 1. Primary: Extract from timestamped transcript lines
    if (transcript && transcript.length > 0) {
      const relevantLines = transcript.filter(line => {
        const lStart = line.start;
        const lEnd = (typeof line.end === 'number' && line.end > lStart) ? line.end : (lStart + ((line as any).duration || 2.0));
        return lEnd >= clipStart - 0.5 && lStart <= clipEnd + 0.5;
      });

      for (const line of relevantLines) {
        const cleaned = cleanCaptionText(line.text || '');
        if (!cleaned) continue;
        const lStart = line.start;
        const lEnd = (typeof line.end === 'number' && line.end > lStart) ? line.end : (lStart + ((line as any).duration || 2.0));
        const tokens = cleaned.split(/\s+/).filter(Boolean);
        if (!tokens.length) continue;

        // Natural speech duration calibration:
        // Respect the actual sentence duration unless trailing silence is detected
        const rawLineDur = Math.max(0.4, lEnd - lStart);
        const maxPlausibleDur = tokens.length * 0.52 + 0.25;
        const spokenDuration = Math.min(rawLineDur, maxPlausibleDur);

        const tokenWeights = tokens.map(t => Math.max(2, t.replace(/[^a-zA-Z0-9]/g, '').length || t.length));
        const totalWeight = tokenWeights.reduce((a, b) => a + b, 0);

        let curTime = lStart;
        tokens.forEach((tok, idx) => {
          const ratio = tokenWeights[idx] / Math.max(1, totalWeight);
          const wDur = Math.max(0.14, Math.min(0.60, spokenDuration * ratio));
          const wStart = curTime;
          const wEnd = wStart + wDur;
          curTime = wEnd;

          allWords.push({
            text: tok,
            start: wStart,
            end: wEnd,
          });
        });
      }
    }

    // 2. Fallback: If no transcript lines found, use currentPreviewClip.transcript (string)
    if (allWords.length === 0 && currentPreviewClip.transcript) {
      const cleaned = cleanCaptionText(currentPreviewClip.transcript);
      const tokens = cleaned.split(/\s+/).filter(Boolean);
      if (tokens.length > 0) {
        const duration = Math.max(1, clipEnd - clipStart);
        const maxPlausibleDur = tokens.length * 0.52 + 0.25;
        const spokenDuration = Math.min(duration, maxPlausibleDur);
        const tokenWeights = tokens.map(t => Math.max(2, t.replace(/[^a-zA-Z0-9]/g, '').length || t.length));
        const totalWeight = tokenWeights.reduce((a, b) => a + b, 0);

        let curTime = clipStart;
        tokens.forEach((tok, idx) => {
          const ratio = tokenWeights[idx] / Math.max(1, totalWeight);
          const wDur = Math.max(0.14, Math.min(0.60, spokenDuration * ratio));
          const wStart = curTime;
          const wEnd = wStart + wDur;
          curTime = wEnd;

          allWords.push({
            text: tok,
            start: wStart,
            end: wEnd,
          });
        });
      }
    }

    if (allWords.length === 0) return [];

    // Group words into punchy chunks according to wordsPerChunk preference (1, 2, 3, or auto)
    const chunks: CaptionChunk[] = [];
    let currentWords: CaptionWord[] = [];
    let currentChars = 0;
    const targetLimit = wordsPerChunk || 0;

    for (const w of allWords) {
      const wLen = w.text.length;
      const hasPause = currentWords.length > 0 && (w.start - currentWords[currentWords.length - 1].end >= 0.28);
      const endsSentence = currentWords.length > 0 && /[.?!,]$/.test(currentWords[currentWords.length - 1].text);

      let shouldSplit = false;
      if (targetLimit === 1) {
        shouldSplit = currentWords.length >= 1;
      } else if (targetLimit === 2) {
        shouldSplit = currentWords.length >= 2 || hasPause || endsSentence;
      } else if (targetLimit === 3) {
        shouldSplit = currentWords.length >= 3 || hasPause || endsSentence;
      } else {
        shouldSplit = currentWords.length >= 3 || hasPause || endsSentence || (currentWords.length > 0 && currentChars + wLen > 18);
      }

      if (shouldSplit) {
        chunks.push({
          words: currentWords,
          start: currentWords[0].start,
          end: currentWords[currentWords.length - 1].end,
        });
        currentWords = [w];
        currentChars = wLen;
      } else {
        currentWords.push(w);
        currentChars += wLen + 1;
      }
    }
    if (currentWords.length > 0) {
      chunks.push({
        words: currentWords,
        start: currentWords[0].start,
        end: currentWords[currentWords.length - 1].end,
      });
    }

    return chunks;
  }, [transcript, currentPreviewClip, wordsPerChunk, customClipSubtitles]);

  // Compute active chunk and word index for currentTime with user-adjustable sync offset
  const activeCaption = useMemo(() => {
    if (!captionChunks.length) return null;

    // Apply user-adjustable sync offset: positive means captions appear later; negative means earlier
    const playhead = currentTime - subtitleOffsetSeconds;

    const activeChunk = captionChunks.find(c => playhead >= (c.start - 0.06) && playhead <= (c.end + 0.15));
    if (activeChunk) {
      const activeIdx = activeChunk.words.findIndex(w => playhead >= w.start && playhead <= w.end);
      const wordIndex = activeIdx !== -1 ? activeIdx : (playhead > activeChunk.words[activeChunk.words.length - 1].end ? activeChunk.words.length - 1 : 0);
      return { chunk: activeChunk, activeWordIndex: wordIndex };
    }

    // When paused, ensure preview stays robust and immediately shows edited chunk (never empty):
    if (!isPlaying) {
      if (playhead <= captionChunks[0].start + 0.5) {
        return { chunk: captionChunks[0], activeWordIndex: 0 };
      }
      if (playhead >= captionChunks[captionChunks.length - 1].end - 0.5) {
        const lastC = captionChunks[captionChunks.length - 1];
        return { chunk: lastC, activeWordIndex: Math.max(0, lastC.words.length - 1) };
      }
      let closest: CaptionChunk | null = null;
      let minDiff = Infinity;
      for (const c of captionChunks) {
        const diff = Math.min(Math.abs(playhead - c.start), Math.abs(playhead - c.end));
        if (diff < minDiff) {
          minDiff = diff;
          closest = c;
        }
      }
      if (closest) {
        const wordIndex = playhead >= closest.end ? Math.max(0, closest.words.length - 1) : 0;
        return { chunk: closest, activeWordIndex: wordIndex };
      }
    }

    return null;
  }, [captionChunks, currentTime, subtitleOffsetSeconds, isPlaying]);

  // Format timestamp helper: "01:23.4"
  const formatTimestamp = (sec: number) => {
    const s = Math.max(0, sec);
    const m = Math.floor(s / 60);
    const rem = (s % 60).toFixed(1);
    const [whole, frac] = rem.split('.');
    return `${m}:${whole.padStart(2, '0')}.${frac || '0'}`;
  };

  // Update text of a specific chunk in current preview clip (WYSIWYG resilient anti-kosong)
  const handleUpdateChunkText = (chunkIdx: number, newText: string) => {
    if (!currentPreviewClip) return;
    const clipKey = `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`;
    const baseChunks = customClipSubtitles[clipKey] || captionChunks;
    const newChunks = baseChunks.map((c, idx) => {
      if (idx !== chunkIdx) return c;
      const tokens = newText.trim().split(/\s+/).filter(Boolean);
      const dur = Math.max(0.1, c.end - c.start);
      if (!tokens.length) {
        return {
          ...c,
          rawText: newText,
          words: [{ text: newText, start: c.start, end: c.end }]
        };
      }
      const wDur = dur / tokens.length;
      const newWords: CaptionWord[] = tokens.map((tok, wIdx) => ({
        text: tok,
        start: c.start + wIdx * wDur,
        end: c.start + (wIdx + 1) * wDur
      }));
      return { ...c, rawText: newText, words: newWords };
    });
    setCustomClipSubtitles(prev => ({ ...prev, [clipKey]: newChunks }));
  };

  // Update timestamps (start & end) of a chunk manually
  const handleUpdateChunkTiming = (chunkIdx: number, newStart: number, newEnd: number) => {
    if (!currentPreviewClip) return;
    const clipKey = `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`;
    const baseChunks = customClipSubtitles[clipKey] || captionChunks;
    const safeStart = Math.max(0, Number(newStart.toFixed(2)));
    const safeEnd = Math.max(safeStart + 0.1, Number(newEnd.toFixed(2)));
    const newChunks = baseChunks.map((c, idx) => {
      if (idx !== chunkIdx) return c;
      const dur = Math.max(0.1, safeEnd - safeStart);
      const numWords = Math.max(1, c.words.length);
      const wDur = dur / numWords;
      const updatedWords: CaptionWord[] = c.words.map((w, wIdx) => ({
        ...w,
        start: safeStart + wIdx * wDur,
        end: safeStart + (wIdx + 1) * wDur,
      }));
      return {
        ...c,
        start: safeStart,
        end: safeEnd,
        words: updatedWords,
      };
    });
    setCustomClipSubtitles(prev => ({ ...prev, [clipKey]: newChunks }));
  };

  // Insert a new subtitle chunk right after afterIdx (or at start if afterIdx < 0)
  const handleInsertChunk = (afterIdx: number) => {
    if (!currentPreviewClip) return;
    const clipKey = `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`;
    const baseChunks = [...(customClipSubtitles[clipKey] || captionChunks)];
    let newStart = currentPreviewClip.start_time;
    let newEnd = newStart + 2.0;

    if (afterIdx >= 0 && afterIdx < baseChunks.length) {
      newStart = Number((baseChunks[afterIdx].end + 0.05).toFixed(2));
      const nextChunk = baseChunks[afterIdx + 1];
      if (nextChunk) {
        newEnd = Number(Math.max(newStart + 0.4, Math.min(newStart + 1.8, nextChunk.start - 0.05)).toFixed(2));
      } else {
        newEnd = Number(Math.min(currentPreviewClip.end_time, newStart + 2.0).toFixed(2));
      }
    } else if (baseChunks.length > 0) {
      const last = baseChunks[baseChunks.length - 1];
      newStart = Number((last.end + 0.05).toFixed(2));
      newEnd = Number(Math.min(currentPreviewClip.end_time, newStart + 2.0).toFixed(2));
    }

    const dur = Math.max(0.2, newEnd - newStart);
    const mid = newStart + dur / 2;
    const newChunk: CaptionChunk = {
      start: newStart,
      end: newEnd,
      words: [
        { text: 'Teks', start: newStart, end: mid },
        { text: 'baru', start: mid, end: newEnd },
      ],
    };

    baseChunks.splice(afterIdx + 1, 0, newChunk);
    setCustomClipSubtitles(prev => ({ ...prev, [clipKey]: baseChunks }));
  };

  // Delete a specific chunk from timeline
  const handleDeleteChunk = (chunkIdx: number) => {
    if (!currentPreviewClip) return;
    const clipKey = `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`;
    const baseChunks = [...(customClipSubtitles[clipKey] || captionChunks)];
    if (chunkIdx >= 0 && chunkIdx < baseChunks.length) {
      baseChunks.splice(chunkIdx, 1);
      setCustomClipSubtitles(prev => ({ ...prev, [clipKey]: baseChunks }));
    }
  };

  // Reset custom edited subtitles back to AI transcription
  const handleResetClipSubtitles = () => {
    if (!currentPreviewClip) return;
    const clipKey = `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`;
    setCustomClipSubtitles(prev => {
      const next = { ...prev };
      delete next[clipKey];
      return next;
    });
  };

  // Cancel in-flight manual Auto-Sync request
  const handleCancelAcousticSync = () => {
    if (syncAbortRef.current) {
      try {
        syncAbortRef.current.abort();
      } catch {
        // ignore abort error
      }
      syncAbortRef.current = null;
    }
    setIsSyncingAudio(false);
    setSyncModalState(null);
    setSyncAudioStatus('Dibatalkan');
    setTimeout(() => setSyncAudioStatus(null), 1800);
  };

  // Manual trigger button: opens blocking progress popup and transcribes word timestamps from clip audio
  const handleAcousticSync = async (targetClip?: ViralClip) => {
    const clipToSync = targetClip || currentPreviewClip;
    if (!clipToSync || isSyncingAudio) return;

    const clipKey = `${clipToSync.start_time}_${clipToSync.end_time}`;
    const foundIdx = allClips.findIndex(
      c => c.start_time === clipToSync.start_time && c.end_time === clipToSync.end_time
    );
    const clipIdx = foundIdx >= 0 ? foundIdx : previewClipIndex;
    const customTitle = customClipTitles[clipKey];
    const clipTitle = (customTitle !== undefined && customTitle.trim())
      ? customTitle.trim()
      : (clipToSync.title_suggestion || clipToSync.title || `Klip #${clipIdx + 1}`);
    const rangeLabel = `${formatDuration(clipToSync.start_time)} - ${formatDuration(clipToSync.end_time)}`;

    if (syncAbortRef.current) {
      try {
        syncAbortRef.current.abort();
      } catch {
        // ignore previous abort error
      }
    }
    const controller = new AbortController();
    syncAbortRef.current = controller;

    setIsSyncingAudio(true);
    setSyncAudioStatus('Mendeteksi suara...');
    setSyncModalState({
      status: 'syncing',
      clip: clipToSync,
      clipIndex: clipIdx,
      clipTitle,
      rangeLabel,
      elapsedSec: 0,
    });

    try {
      const resp = await fetch('/api/clip-acoustic-sync', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          video_id: videoId || '',
          video_url: videoUrl || '',
          start_time: clipToSync.start_time,
          end_time: clipToSync.end_time,
          language: (typeof window !== 'undefined' ? localStorage.getItem('cheat_clip_transcript_language') : null) || 'id',
          fallback_transcript: transcript || [],
          cookies: getStoredCookies() || undefined,
        }),
      });

      if (!resp.ok) {
        let errDetail = `HTTP ${resp.status}`;
        try {
          const errJson = await resp.json();
          if (errJson?.detail) errDetail = String(errJson.detail);
        } catch {
          // fallback to HTTP status string
        }
        throw new Error(errDetail);
      }

      const data = await resp.json();
      if (!data || data.success === false) {
        throw new Error(data?.error || 'Penyinkronan suara gagal');
      }

      if (data.words && Array.isArray(data.words) && data.words.length > 0) {
        const wordsLimit = wordsPerChunk || 0;
        const newChunks = packAcousticWordsToChunks(data.words, clipToSync.start_time, wordsLimit);
        if (newChunks.length > 0) {
          autoSyncedClipKeysRef.current.add(clipKey);
          setCustomClipSubtitles(prev => ({
            ...prev,
            [clipKey]: newChunks,
          }));
          onClipAcousticSynced?.(clipToSync);
          setSyncModalState(null);
          setSyncAudioStatus('✓ Tersinkron!');
          setTimeout(() => setSyncAudioStatus(null), 2500);
          return;
        }
      }

      setSyncModalState(null);
      setSyncAudioStatus('Transkrip standar dipakai');
      setTimeout(() => setSyncAudioStatus(null), 2000);
    } catch (err: unknown) {
      if (err instanceof Error && err.name === 'AbortError') {
        setSyncModalState(null);
        return;
      }
      console.warn('Auto-Sync Suara error:', err);
      const errMsg = err instanceof Error && err.message ? err.message : 'Gagal menyelaraskan suara klip.';
      setSyncAudioStatus('Gagal sinkron');
      setSyncModalState({
        status: 'error',
        clip: clipToSync,
        clipIndex: clipIdx,
        clipTitle,
        rangeLabel,
        elapsedSec: 0,
        errorMessage: errMsg,
      });
    } finally {
      if (syncAbortRef.current === controller) {
        syncAbortRef.current = null;
      }
      setIsSyncingAudio(false);
    }
  };
  handleAcousticSyncRef.current = handleAcousticSync;

  // Copy full script of current preview clip to clipboard
  const handleCopyScript = () => {
    if (!currentPreviewClip || !captionChunks.length) return;
    const clipStart = currentPreviewClip.start_time;
    const lines = captionChunks.map((chunk) => {
      const startSec = timingDisplayMode === 'clip' ? Math.max(0, chunk.start - clipStart) : chunk.start;
      const endSec = timingDisplayMode === 'clip' ? Math.max(0, chunk.end - clipStart) : chunk.end;
      const text = chunk.words.map(w => w.text).join(' ');
      return `[${formatDuration(startSec)} - ${formatDuration(endSec)}] ${text}`;
    });
    const header = `### Script: ${baseClipHookTitle} (${formatDuration(currentPreviewClip.start_time)} - ${formatDuration(currentPreviewClip.end_time)})\n\n`;
    const fullText = header + lines.join('\n');
    navigator.clipboard.writeText(fullText).then(() => {
      setCopyScriptStatus('✓ Script Tersalin!');
      setTimeout(() => setCopyScriptStatus(null), 2500);
    }).catch(() => {
      setCopyScriptStatus('Gagal menyalin');
      setTimeout(() => setCopyScriptStatus(null), 2500);
    });
  };

  // Save / Download full script as a .txt file
  const handleSaveScript = () => {
    if (!currentPreviewClip || !captionChunks.length) return;
    const clipStart = currentPreviewClip.start_time;
    const lines = captionChunks.map((chunk) => {
      const startSec = timingDisplayMode === 'clip' ? Math.max(0, chunk.start - clipStart) : chunk.start;
      const endSec = timingDisplayMode === 'clip' ? Math.max(0, chunk.end - clipStart) : chunk.end;
      const text = chunk.words.map(w => w.text).join(' ');
      return `[${formatDuration(startSec)} - ${formatDuration(endSec)}] ${text}`;
    });
    const plainText = captionChunks.map(c => c.words.map(w => w.text).join(' ')).join(' ');
    const content = `Judul Klip: ${baseClipHookTitle}
Rentang Asli: ${formatDuration(currentPreviewClip.start_time)} - ${formatDuration(currentPreviewClip.end_time)}
Durasi Klip: ${Math.round(currentPreviewClip.end_time - currentPreviewClip.start_time)} Detik

=== SCRIPT SUBTITLE PER DETIK ===
${lines.join('\n')}

=== NASKAH LENGKAP (PLAIN TEXT) ===
${plainText}
`;
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    const safeTitle = (baseClipHookTitle || 'Klip').replace(/[\\/*?:"<>|]/g, '').trim().substring(0, 50);
    link.href = url;
    link.download = `Script - ${safeTitle}.txt`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);

    setSaveScriptStatus('✓ Script Terunduh!');
    setTimeout(() => setSaveScriptStatus(null), 2500);
  };

  const handleDownloadStudioThumbnail = async (outputMode: ThumbnailOutputMode) => {
    if (!currentPreviewClip || thumbDownloadStatus === 'loading_canvas' || thumbDownloadStatus === 'loading_yt') {
      return;
    }
    setThumbDownloadStatus(outputMode === 'youtube_16_9' ? 'loading_yt' : 'loading_canvas');
    try {
      let liveSec = currentTime;
      if (isDirectSource && directVideoRef.current && !isNaN(directVideoRef.current.currentTime)) {
        liveSec = toAbsTime(directVideoRef.current.currentTime);
      } else if (previewPlayerRef.current && typeof previewPlayerRef.current.getCurrentTime === 'function') {
        try {
          const ytT = previewPlayerRef.current.getCurrentTime();
          if (typeof ytT === 'number' && !isNaN(ytT)) liveSec = ytT;
        } catch {
          // keep currentTime fallback
        }
      }

      const teaserImg =
        hookTeaserCustomImageUrl ||
        teaserAutoSnapshotUrl ||
        (videoId
          ? getClipFrameUrl(
              videoId,
              computeClipFrameTimestamp(currentPreviewClip, hookMode, hookTeaserFrameTime)
            )
          : '');

      await downloadStudioPreviewThumbnail({
        clipTitle: `${previewClipIndex + 1}. ${baseClipHookTitle}`,
        aspectRatio,
        backgroundStyle,
        cropPercent: previewCropPercent,
        cameraZoom: previewCameraZoom,
        outputMode,
        directVideo: directVideoRef.current,
        podcastCanvas: podcastCanvasRef.current,
        isDirectSource,
        videoId,
        videoUrl,
        currentTimeSec: Math.max(0, liveSec),
        cookies: getStoredCookies() || undefined,
        isTeaserActive,
        teaserImageUrl: teaserImg,
        titleText: formattedTitle,
        showTitle: isTeaserActive ? (titlePosition !== 'none' && Boolean(formattedTitle)) : isTitleVisible,
        titleFont,
        titleFontSizePx,
        titleXPercent: safeTitleX,
        titleYPercent: safeTitleY,
        titleOutlineWidth,
        titleOutlineColor,
        titleBgEnabled,
        titleBgColor,
        titleBgOpacity,
        sourceWatermark: {
          enabled: sourceWatermarkEnabled,
          type: sourceWatermarkType,
          text: sourceWatermarkText,
          imageUrl: sourceWatermarkImageUrl,
          xPercent: sourceWatermarkX,
          yPercent: sourceWatermarkY,
          sizePercent: sourceWatermarkSize,
          opacityPercent: sourceWatermarkOpacity,
        },
        creatorWatermark: {
          enabled: creatorWatermarkEnabled,
          type: creatorWatermarkType,
          text: creatorWatermarkText,
          imageUrl: creatorWatermarkImageUrl,
          xPercent: creatorWatermarkX,
          yPercent: creatorWatermarkY,
          sizePercent: creatorWatermarkSize,
          opacityPercent: creatorWatermarkOpacity,
        },
      });
      setThumbDownloadStatus(outputMode === 'youtube_16_9' ? 'done_yt' : 'done_canvas');
    } catch (err) {
      console.warn('Thumbnail download failed:', err);
      setThumbDownloadStatus('error');
    } finally {
      window.setTimeout(() => setThumbDownloadStatus(null), 2400);
    }
  };

  // Click-to-seek timestamp player
  const handleSeekToTimestamp = (targetTime: number) => {
    if (hookMode === 'teaser_frame') {
      setPreviewPhase('main');
      setTeaserElapsed(Math.max(1.0, hookTeaserDuration || 5.0));
    }
    setCurrentTime(targetTime);
    seekDirectVideosAbs(targetTime, false);
    if (previewPlayerRef.current) {
      try {
        if (typeof previewPlayerRef.current.seek === 'function') {
          previewPlayerRef.current.seek(targetTime);
        } else if (typeof previewPlayerRef.current.seekTo === 'function') {
          previewPlayerRef.current.seekTo(targetTime, true);
        }
      } catch (e) {}
    }
  };



  const pickActiveKeyframeAtTime = (kfs: FramingKeyframe[], relTime: number): FramingKeyframe | null => {
    return resolveKeyframeAtRelTime(kfs, relTime)?.kf || null;
  };

  const clipTrackingMeta = useMemo(() => {
    const cStart = currentPreviewClip?.start_time || 0;
    const cEnd = currentPreviewClip?.end_time || (cStart + 30);
    const clipBaseKey = `${videoId}__${previewClipIndex}__${Math.round(cStart * 10)}__${Math.round(cEnd * 10)}__${aspectRatio}__${facecamPosition}__${streamerPreset}`;
    const fullFetchKey = `${clipBaseKey}__${cameraZoom}`;
    const needsAutoTimeline =
      (aspectRatio === '9:16' || aspectRatio === '9:16_adaptive' || aspectRatio === '1:1' || aspectRatio === '4:3') &&
      enableFaceTracking &&
      !isManualCropX &&
      facecamPosition === 'auto' &&
      streamerPreset === 'none';
    const canRetrackCanvas =
      aspectRatio !== '16:9_landscape' &&
      streamerPreset === 'none' &&
      enableFaceTracking;
    const isAiAutoTrackActive = needsAutoTimeline && framingMode === 'static';
    return { cStart, cEnd, clipBaseKey, fullFetchKey, needsAutoTimeline, canRetrackCanvas, isAiAutoTrackActive };
  }, [
    videoId,
    previewClipIndex,
    currentPreviewClip?.start_time,
    currentPreviewClip?.end_time,
    aspectRatio,
    facecamPosition,
    streamerPreset,
    cameraZoom,
    enableFaceTracking,
    isManualCropX,
    framingMode,
  ]);

  const syncRawPreviewFromTimeline = useCallback((tl: {
    rawPreviewUrl?: string;
    clipStart?: number;
    clipEnd?: number;
  }) => {
    if (
      !isNativeDirectVideo &&
      tl.rawPreviewUrl &&
      videoId &&
      typeof tl.clipStart === 'number' &&
      typeof tl.clipEnd === 'number'
    ) {
      const nextUrl = tl.rawPreviewUrl;
      const nextStart = tl.clipStart;
      const nextEnd = tl.clipEnd;
      setRawPreviewMeta((prev) => {
        if (
          prev &&
          prev.url === nextUrl &&
          prev.videoId === videoId &&
          Math.abs(prev.start - nextStart) < 1e-4 &&
          Math.abs(prev.end - nextEnd) < 1e-4
        ) {
          return prev;
        }
        return { url: nextUrl, videoId, start: nextStart, end: nextEnd };
      });
    }
  }, [isNativeDirectVideo, videoId]);

  const detectFramingTimelineForCurrentClip = useCallback(async (forceRetrack: boolean = false, cacheOnly: boolean = false): Promise<{
    primaryBox: any;
    keyframes: FramingKeyframe[];
    source?: string;
    sampledFrames?: number;
    trackingFailed?: boolean;
    cached?: boolean;
    rawPreviewUrl?: string;
    clipStart?: number;
    clipEnd?: number;
  } | null> => {
    const { cStart, cEnd } = clipTrackingMeta;

    if (videoUrl?.startsWith('blob:')) {
      if (cacheOnly) {
        return { primaryBox: null, keyframes: [], cached: false };
      }
      const localRes = await analyzeVideoFramingClientSide(
        videoUrl,
        cStart,
        cEnd,
        aspectRatio,
        cameraZoom,
        forceRetrack
      );
      if (localRes) {
        return { primaryBox: localRes.primaryBox, keyframes: localRes.keyframes, source: 'local_mp4', trackingFailed: false, cached: true };
      }
    }

    if (!videoId) return null;
    const userCookies = getStoredCookies();
    const cookiesParam = userCookies ? `&cookies=${encodeURIComponent(userCookies)}` : '';
    const forceParam = forceRetrack ? '&force_retrack=true' : '';
    const cacheOnlyParam = (cacheOnly && !forceRetrack) ? '&cache_only=true' : '';
    const url =
      `/api/detect-face-timeline?video_id=${encodeURIComponent(videoId)}` +
      `&clip_start=${encodeURIComponent(cStart)}` +
      `&clip_end=${encodeURIComponent(cEnd)}` +
      `&aspect_ratio=${encodeURIComponent(aspectRatio)}` +
      `&camera_zoom=${encodeURIComponent(cameraZoom)}` +
      `&video_url=${encodeURIComponent(videoUrl || '')}` +
      `&facecam_position=${encodeURIComponent(facecamPosition)}` +
      `&streamer_preset=${encodeURIComponent(streamerPreset)}${cookiesParam}${forceParam}${cacheOnlyParam}`;
    const res = await fetch(url);
    if (!res.ok) return null;
    const data = await res.json();
    if (cacheOnly && data?.cached === false) {
      return { primaryBox: null, keyframes: [], cached: false };
    }
    if (data && Array.isArray(data.keyframes)) {
      const sampledFrames = typeof data.sampled_frames === 'number' ? data.sampled_frames : undefined;
      const trackingFailed = Boolean(
        data.tracking_failed || data.source === 'fallback_center' || sampledFrames === 0
      );
      return {
        primaryBox: data.primary_box,
        keyframes: data.keyframes,
        source: trackingFailed ? 'fallback_center' : (data.source || 'stream_preview'),
        sampledFrames,
        trackingFailed,
        cached: data?.cached !== false,
        rawPreviewUrl: typeof data.raw_preview_url === 'string' && data.raw_preview_url ? data.raw_preview_url : undefined,
        clipStart: cStart,
        clipEnd: cEnd,
      };
    }
    return null;
  }, [clipTrackingMeta, videoUrl, videoId, aspectRatio, cameraZoom, facecamPosition, streamerPreset]);

  const applyTrackedTimelineResult = useCallback((tl: {
    primaryBox?: any;
    keyframes: FramingKeyframe[];
    source?: string;
    trackingFailed?: boolean;
    rawPreviewUrl?: string;
    clipStart?: number;
    clipEnd?: number;
  }) => {
    if (tl.primaryBox && typeof tl.primaryBox.cx === 'number') {
      setFaceBox(tl.primaryBox);
    }
    if (tl.keyframes.length > 0) {
      setAutoTrackedKeyframes(tl.keyframes);
      if (aspectRatio === '9:16_split') {
        const firstSplit = tl.keyframes.find((k) => typeof k.topCropX === 'number' && typeof k.bottomCropX === 'number') || tl.keyframes[0];
        if (firstSplit) {
          if (typeof firstSplit.topCropX === 'number') setPodcastTopCropX(firstSplit.topCropX);
          if (typeof firstSplit.bottomCropX === 'number') setPodcastBottomCropX(firstSplit.bottomCropX);
          if (typeof firstSplit.topZoom === 'number') setPodcastTopZoom(firstSplit.topZoom);
          if (typeof firstSplit.bottomZoom === 'number') setPodcastBottomZoom(firstSplit.bottomZoom);
        }
      }
    }
    setAutoTrackingSource(tl.source || null);
    setIsClipUntracked(false);
    syncRawPreviewFromTimeline(tl);
    if (currentPreviewClip && tl.keyframes.length > 0 && !tl.trackingFailed && tl.source !== 'fallback_center') {
      onClipTracked?.(currentPreviewClip, tl.source || 'stream_preview', tl.keyframes.length);
    }
  }, [aspectRatio, currentPreviewClip, onClipTracked, syncRawPreviewFromTimeline]);

  const handleRetrackCurrentClip = useCallback(async () => {
    if (!videoId || !currentPreviewClip || isAutoTrackingLoading) return;
    if (!enableFaceTracking) setEnableFaceTracking(true);
    if (aspectRatio !== '9:16_split') {
      if (isManualCropX) setIsManualCropX(false);
      if (framingMode !== 'static') setFramingMode('static');
      if (facecamPosition !== 'auto') setFacecamPosition('auto');
    }

    const wasUntracked = isClipUntracked;
    const { clipBaseKey, fullFetchKey } = clipTrackingMeta;
    const runId = ++trackingRunIdRef.current;
    isManualRetrackingRef.current = true;

    if (!wasUntracked) {
      trackedTimelineMemCacheRef.current.clear();
      lastFetchedTrackingKeyRef.current = '';
    }
    autoTrackingClipKeyRef.current = clipBaseKey;
    setActiveTrackingBaseKey(clipBaseKey);
    setDismissedTrackingKey('');
    setIsClipUntracked(false);
    setAutoTrackedKeyframes([]);
    setIsAutoTrackingLoading(true);
    setTrackingElapsedSec(0);
    setShowTrackingModal(true);

    let trackedCleanly = false;
    try {
      const tl = await detectFramingTimelineForCurrentClip(!wasUntracked, false);
      if (tl && trackingRunIdRef.current === runId) {
        applyTrackedTimelineResult(tl);
        lastFetchedTrackingKeyRef.current = fullFetchKey;
        if (!tl.trackingFailed && tl.keyframes.length > 0) {
          trackedTimelineMemCacheRef.current.set(fullFetchKey, tl);
          trackedCleanly = true;
        }
      }
    } catch (err) {
      console.warn('Manual re-track failed:', err);
    } finally {
      if (trackingRunIdRef.current === runId) {
        isManualRetrackingRef.current = false;
        setIsAutoTrackingLoading(false);
        setShowTrackingModal(false);
      }
    }

    if (trackedCleanly && autoSyncAfterTrack && currentPreviewClip) {
      const ck = `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`;
      if (!customClipSubtitles[ck]?.length && !autoSyncedClipKeysRef.current.has(ck)) {
        autoSyncedClipKeysRef.current.add(ck);
        void handleAcousticSyncRef.current?.(currentPreviewClip);
      }
    }
  }, [
    videoId,
    currentPreviewClip,
    isAutoTrackingLoading,
    isClipUntracked,
    aspectRatio,
    enableFaceTracking,
    isManualCropX,
    framingMode,
    facecamPosition,
    clipTrackingMeta,
    autoSyncAfterTrack,
    customClipSubtitles,
    detectFramingTimelineForCurrentClip,
    applyTrackedTimelineResult,
  ]);

  // Fetch face/object detection coordinates and active-speaker auto framing timeline ONLY when Studio is active
  useEffect(() => {
    if (!videoId || !isStudioActive) return;
    let isMounted = true;
    const { clipBaseKey, fullFetchKey, needsAutoTimeline } = clipTrackingMeta;

    if (autoTrackingClipKeyRef.current !== clipBaseKey) {
      trackingRunIdRef.current += 1;
      isManualRetrackingRef.current = false;
      autoTrackingClipKeyRef.current = clipBaseKey;
      setActiveTrackingBaseKey(clipBaseKey);
      lastFetchedTrackingKeyRef.current = '';
      setShowTrackingModal(false);
      setAutoTrackedKeyframes([]);
      setAutoTrackingSource(null);
      setIsClipUntracked(false);
    }

    const fetchFastBox = async () => {
      if (!autoTrackEnabled) return;
      try {
        if (videoUrl?.startsWith('blob:') || videoId.startsWith('upload_')) {
          const clientBox = await detectFaceClientSide(directVideoRef.current, facecamPosition, streamerPreset);
          if (clientBox && isMounted) {
            setFaceBox(clientBox);
          }
        } else {
          const userCookies = getStoredCookies();
          const cookiesParam = userCookies ? `&cookies=${encodeURIComponent(userCookies)}` : '';
          const res = await fetch(`/api/detect-face?video_id=${encodeURIComponent(videoId)}&timestamp=${clipStart}&video_url=${encodeURIComponent(videoUrl || '')}&facecam_position=${encodeURIComponent(facecamPosition)}&streamer_preset=${encodeURIComponent(streamerPreset)}${cookiesParam}`);
          if (res.ok && isMounted) {
            const data = await res.json();
            if (data && typeof data.cx === 'number') {
              setFaceBox(data);
            }
          }
        }
      } catch (err) {
        console.warn('Face detection fetch failed:', err);
      }
    };

    let graceTimer: number | undefined;
    const fetchTimeline = async () => {
      if (isManualRetrackingRef.current) {
        return;
      }
      if (!needsAutoTimeline) {
        if (isMounted) {
          setIsClipUntracked(false);
          setIsAutoTrackingLoading(false);
          setShowTrackingModal(false);
        }
        return;
      }
      const cachedMem = trackedTimelineMemCacheRef.current.get(fullFetchKey);
      if (cachedMem && cachedMem.keyframes.length > 0) {
        if (isMounted) {
          applyTrackedTimelineResult(cachedMem);
          lastFetchedTrackingKeyRef.current = fullFetchKey;
          setIsAutoTrackingLoading(false);
          setShowTrackingModal(false);
        }
        return;
      }
      if (lastFetchedTrackingKeyRef.current === fullFetchKey) {
        if (isMounted) {
          setIsAutoTrackingLoading(false);
          setShowTrackingModal(false);
        }
        return;
      }

      // When Auto-Process after analysis is OFF, check disk cache silently first without heavy CV work
      if (!autoTrackEnabled) {
        try {
          const cachedTl = await detectFramingTimelineForCurrentClip(false, true);
          if (!isMounted) return;
          if (cachedTl && cachedTl.cached !== false && cachedTl.keyframes.length > 0 && !cachedTl.trackingFailed) {
            applyTrackedTimelineResult(cachedTl);
            lastFetchedTrackingKeyRef.current = fullFetchKey;
            trackedTimelineMemCacheRef.current.set(fullFetchKey, cachedTl);
            setIsClipUntracked(false);
          } else {
            setIsClipUntracked(true);
          }
        } catch {
          if (isMounted) setIsClipUntracked(true);
        } finally {
          if (isMounted) {
            setIsAutoTrackingLoading(false);
            setShowTrackingModal(false);
          }
        }
        return;
      }

      const runId = ++trackingRunIdRef.current;
      if (isMounted) {
        setIsAutoTrackingLoading(true);
        setIsClipUntracked(false);
        setTrackingElapsedSec(0);
        // Show centered tracking popup only if clip isn't already cached cleanly (<200ms)
        graceTimer = window.setTimeout(() => {
          if (isMounted && trackingRunIdRef.current === runId) {
            setShowTrackingModal(true);
          }
        }, 200);
      }
      let freshTrackSucceeded = false;
      try {
        const tl = await detectFramingTimelineForCurrentClip(false, false);
        if (tl && isMounted && trackingRunIdRef.current === runId) {
          applyTrackedTimelineResult(tl);
          lastFetchedTrackingKeyRef.current = fullFetchKey;
          if (!tl.trackingFailed && (tl.source === 'mp4_precision' || tl.source === 'local_mp4' || tl.keyframes.length > 0)) {
            trackedTimelineMemCacheRef.current.set(fullFetchKey, tl);
            freshTrackSucceeded = !tl.trackingFailed;
          }
        }
      } catch (err) {
        console.warn('Timeline tracking fetch failed:', err);
      } finally {
        if (graceTimer !== undefined) clearTimeout(graceTimer);
        if (isMounted && trackingRunIdRef.current === runId) {
          setIsAutoTrackingLoading(false);
          setShowTrackingModal(false);
        }
      }

      if (freshTrackSucceeded && isMounted && autoSyncAfterTrack && currentPreviewClip) {
        const ck = `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`;
        if (!customClipSubtitles[ck]?.length && !autoSyncedClipKeysRef.current.has(ck)) {
          autoSyncedClipKeysRef.current.add(ck);
          void handleAcousticSyncRef.current?.(currentPreviewClip);
        }
      }
    };

    Promise.allSettled([fetchFastBox(), fetchTimeline()]);
    return () => {
      isMounted = false;
      if (graceTimer !== undefined) clearTimeout(graceTimer);
    };
  }, [
    isStudioActive,
    autoTrackEnabled,
    autoSyncAfterTrack,
    videoId,
    clipStart,
    videoUrl,
    facecamPosition,
    streamerPreset,
    clipTrackingMeta,
    currentPreviewClip,
    customClipSubtitles,
    detectFramingTimelineForCurrentClip,
    applyTrackedTimelineResult,
  ]);

  // Elapsed timer while uncached precision tracking modal is visible
  useEffect(() => {
    if (!showTrackingModal || !isAutoTrackingLoading) return;
    const tmr = window.setInterval(() => {
      setTrackingElapsedSec((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(tmr);
  }, [showTrackingModal, isAutoTrackingLoading]);

  // Upgrade Live Preview from stream sampling to exact MP4 precision once a render finishes
  useEffect(() => {
    if (
      !isStudioActive ||
      isClipUntracked ||
      batchProgress?.overall_status !== 'completed' ||
      !clipTrackingMeta.needsAutoTimeline ||
      autoTrackingSource === 'mp4_precision'
    ) {
      return;
    }
    let active = true;
    detectFramingTimelineForCurrentClip(false, false).then((tl) => {
      if (active && tl && !tl.trackingFailed) {
        applyTrackedTimelineResult(tl);
      }
    }).catch(() => {});
    return () => { active = false; };
  }, [
    isStudioActive,
    isClipUntracked,
    batchProgress?.overall_status,
    aspectRatio,
    enableFaceTracking,
    isManualCropX,
    facecamPosition,
    streamerPreset,
    autoTrackingSource,
    detectFramingTimelineForCurrentClip,
    applyTrackedTimelineResult,
  ]);

  // Active keyframe considering dynamic keyframe mode
  const isPortraitTrackRatio = aspectRatio === '9:16' || aspectRatio === '9:16_adaptive';

  const effectiveKeyframe = useMemo(() => {
    if (!isPortraitTrackRatio || framingMode !== 'keyframe' || framingKeyframes.length === 0) {
      return null;
    }
    const cStart = currentPreviewClip?.start_time || 0;
    const relTime = Math.max(0, currentTime - cStart);
    return pickActiveKeyframeAtTime(framingKeyframes, relTime);
  }, [isPortraitTrackRatio, framingMode, framingKeyframes, currentTime, currentPreviewClip]);

  const effectiveKeyframeCrop = useMemo(() => {
    return effectiveKeyframe ? effectiveKeyframe.cropX : null;
  }, [effectiveKeyframe]);

  const previewCameraZoom = useMemo(() => {
    if (aspectRatio !== '9:16_split' && framingMode === 'keyframe' && effectiveKeyframe) {
      return typeof effectiveKeyframe.zoom === 'number' ? effectiveKeyframe.zoom : cameraZoom;
    }
    return cameraZoom;
  }, [aspectRatio, framingMode, effectiveKeyframe, cameraZoom]);

  const activeAutoKeyframe = useMemo(() => {
    if (aspectRatio === '9:16_split' || aspectRatio === '16:9_landscape' || autoTrackedKeyframes.length === 0) {
      return null;
    }
    const cStart = currentPreviewClip?.start_time || 0;
    const relTime = Math.max(0, currentTime - cStart);
    return pickActiveKeyframeAtTime(autoTrackedKeyframes, relTime);
  }, [aspectRatio, autoTrackedKeyframes, currentTime, currentPreviewClip]);

  // Calculate horizontal crop percentage (0 = leftmost edge, 50 = center, 100 = rightmost edge)
  const previewCropPercent = useMemo(() => {
    if (isPortraitTrackRatio && framingMode === 'keyframe' && effectiveKeyframeCrop !== null) {
      return effectiveKeyframeCrop;
    }
    if (isManualCropX) {
      return Math.max(0, Math.min(100, Math.round(manualCropX)));
    }
    if (!enableFaceTracking || streamerPreset !== 'none') {
      return 50;
    }
    if (facecamPosition === 'left') return 28;
    if (facecamPosition === 'right') return 72;
    if (facecamPosition === 'center') return 50;
    if (activeAutoKeyframe) {
      return activeAutoKeyframe.cropX;
    }
    if (faceBox && faceBox.found && typeof faceBox.cx === 'number') {
      let safeCx = faceBox.cx;
      if (0.46 <= safeCx && safeCx <= 0.54) {
        safeCx = 0.50;
      }
      return mapCxToCropPercent(safeCx, aspectRatio, previewCameraZoom);
    }
    return 50;
  }, [
    isManualCropX,
    manualCropX,
    enableFaceTracking,
    aspectRatio,
    isPortraitTrackRatio,
    previewCameraZoom,
    streamerPreset,
    facecamPosition,
    faceBox,
    framingMode,
    effectiveKeyframeCrop,
    activeAutoKeyframe,
  ]);

  // Match CSS transition mode to FFmpeg filtergraph: instant 0ms on hard 'cut', 0.26s glide on 'pan'
  const previewCropTransition = useMemo<'cut' | 'pan'>(() => {
    if (isPortraitTrackRatio && framingMode === 'keyframe' && effectiveKeyframe) {
      return effectiveKeyframe.transition === 'pan' ? 'pan' : 'cut';
    }
    if (isManualCropX || !enableFaceTracking || streamerPreset !== 'none' || facecamPosition !== 'auto') {
      return 'pan';
    }
    if (activeAutoKeyframe) {
      return activeAutoKeyframe.transition === 'pan' ? 'pan' : 'cut';
    }
    return 'cut';
  }, [
    isPortraitTrackRatio,
    framingMode,
    effectiveKeyframe,
    isManualCropX,
    enableFaceTracking,
    streamerPreset,
    facecamPosition,
    activeAutoKeyframe,
  ]);

  const handleAddKeyframeAtCurrentTime = () => {
    const cStart = currentPreviewClip?.start_time || 0;
    const cEnd = currentPreviewClip?.end_time || (cStart + 30);
    const totalDur = Math.max(1, cEnd - cStart);
    const currentRel = Math.max(0.1, Math.min(totalDur - 0.1, currentTime - cStart));
    const roundedTime = Math.round(currentRel * 10) / 10;

    if (framingKeyframes.length === 0) {
      const kf1: FramingKeyframe = {
        id: `kf_${Date.now()}_1`,
        startTime: 0,
        endTime: roundedTime,
        cropX: 30,
        label: 'Fokus Kiri (30%)'
      };
      const kf2: FramingKeyframe = {
        id: `kf_${Date.now()}_2`,
        startTime: roundedTime,
        endTime: totalDur,
        cropX: 70,
        label: 'Fokus Kanan (70%)'
      };
      setFramingKeyframes([kf1, kf2]);
      return;
    }

    const idx = framingKeyframes.findIndex(kf => roundedTime > kf.startTime && roundedTime < kf.endTime);
    if (idx !== -1) {
      const target = framingKeyframes[idx];
      const prevCrop = target.cropX;
      const nextCrop = prevCrop <= 50 ? 70 : 30;
      const labelNext = nextCrop === 70 ? 'Fokus Kanan (70%)' : 'Fokus Kiri (30%)';

      const firstPart: FramingKeyframe = {
        ...target,
        endTime: roundedTime
      };
      const secondPart: FramingKeyframe = {
        id: `kf_${Date.now()}`,
        startTime: roundedTime,
        endTime: target.endTime,
        cropX: nextCrop,
        label: labelNext
      };

      const nextKeyframes = [...framingKeyframes];
      nextKeyframes.splice(idx, 1, firstPart, secondPart);
      setFramingKeyframes(nextKeyframes);
    } else {
      const last = framingKeyframes[framingKeyframes.length - 1];
      if (roundedTime > last.startTime) {
        const nextCrop = last.cropX <= 50 ? 70 : 30;
        const newKf: FramingKeyframe = {
          id: `kf_${Date.now()}`,
          startTime: last.endTime,
          endTime: Math.max(last.endTime + 5, totalDur),
          cropX: nextCrop,
          label: nextCrop === 70 ? 'Fokus Kanan (70%)' : 'Fokus Kiri (30%)'
        };
        setFramingKeyframes([...framingKeyframes, newKf]);
      }
    }
  };

  const handleDeleteKeyframe = (id: string) => {
    if (framingKeyframes.length <= 1) {
      setFramingKeyframes([]);
      setFramingMode('static');
      return;
    }
    const idx = framingKeyframes.findIndex(k => k.id === id);
    if (idx === -1) return;
    const nextList = [...framingKeyframes];
    if (idx === 0) {
      nextList[1] = { ...nextList[1], startTime: 0 };
      nextList.splice(0, 1);
    } else {
      nextList[idx - 1] = { ...nextList[idx - 1], endTime: nextList[idx].endTime };
      nextList.splice(idx, 1);
    }
    setFramingKeyframes(nextList);
  };

  const handleUpdateKeyframeCrop = (id: string, newCrop: number, label?: string) => {
    setFramingKeyframes(prev => prev.map(k => {
      if (k.id !== id) return k;
      const defaultLabel = newCrop === 50 ? 'Tengah (50%)' : newCrop < 50 ? `Kiri (${newCrop}%)` : `Kanan (${newCrop}%)`;
      return {
        ...k,
        cropX: newCrop,
        label: label || defaultLabel
      };
    }));
  };

  const handleAutoGenerateKeyframes = async () => {
    if (isAutoGeneratingKeyframes) return;
    const cStart = currentPreviewClip?.start_time || 0;
    const cEnd = currentPreviewClip?.end_time || (cStart + 30);
    const totalDur = Math.max(1, Math.round((cEnd - cStart) * 10) / 10);

    setFramingMode('keyframe');
    if (autoTrackedKeyframes.length > 0) {
      setFramingKeyframes(
        autoTrackedKeyframes.map((kf, idx) => ({
          ...kf,
          id: `kf_auto_${Date.now()}_${idx}`,
        }))
      );
      return;
    }

    setIsAutoGeneratingKeyframes(true);
    try {
      const tl = await detectFramingTimelineForCurrentClip();
      if (tl && tl.keyframes.length > 0) {
        if (tl.primaryBox && typeof tl.primaryBox.cx === 'number') {
          setFaceBox(tl.primaryBox);
        }
        setAutoTrackedKeyframes(tl.keyframes);
        syncRawPreviewFromTimeline(tl);
        setFramingKeyframes(
          tl.keyframes.map((kf, idx) => ({
            ...kf,
            id: `kf_auto_${Date.now()}_${idx}`,
          }))
        );
        return;
      }
    } catch (err) {
      console.warn('Auto keyframe timeline analysis failed, falling back to detected anchor:', err);
    } finally {
      setIsAutoGeneratingKeyframes(false);
    }

    const fallbackCrop = mapCxToCropPercent(faceBox.found ? faceBox.cx : 0.5, aspectRatio, previewCameraZoom);
    setFramingKeyframes([
      {
        id: `kf_auto_${Date.now()}_0`,
        startTime: 0,
        endTime: totalDur,
        cropX: fallbackCrop,
        label: fallbackCrop >= 45 && fallbackCrop <= 55 ? `Tengah (${fallbackCrop}%)` : fallbackCrop < 45 ? `Fokus Kiri (${fallbackCrop}%)` : `Fokus Kanan (${fallbackCrop}%)`,
      },
    ]);
  };

  // Active podcast/adaptive keyframe considering dynamic framing mode
  const effectivePodcastKeyframe = useMemo(() => {
    if (aspectRatio === '9:16_adaptive') {
      return framingMode === 'keyframe' ? effectiveKeyframe : activeAutoKeyframe;
    }
    if (aspectRatio !== '9:16_split' || podcastFramingMode !== 'keyframe' || podcastKeyframes.length === 0) {
      return null;
    }
    const cStart = currentPreviewClip?.start_time || 0;
    const relTime = Math.max(0, currentTime - cStart);
    return resolveKeyframeAtRelTime(podcastKeyframes, relTime)?.kf || null;
  }, [aspectRatio, framingMode, effectiveKeyframe, activeAutoKeyframe, podcastFramingMode, podcastKeyframes, currentTime, currentPreviewClip]);

  const previewPodcastLayoutType = useMemo(() => {
    if (aspectRatio === '9:16_adaptive') {
      if (!enableFaceTracking || isManualCropX || streamerPreset !== 'none' || facecamPosition !== 'auto') {
        return 'full';
      }
      return effectivePodcastKeyframe?.layoutType || 'full';
    }
    if (aspectRatio === '9:16_split' && podcastFramingMode === 'keyframe' && effectivePodcastKeyframe) {
      return effectivePodcastKeyframe.layoutType || 'split';
    }
    return 'split';
  }, [aspectRatio, enableFaceTracking, isManualCropX, streamerPreset, facecamPosition, podcastFramingMode, effectivePodcastKeyframe]);

  const previewPodcastTopCrop = useMemo(() => {
    if (aspectRatio === '9:16_adaptive') {
      if (previewPodcastLayoutType === 'split' && effectivePodcastKeyframe && typeof effectivePodcastKeyframe.topCropX === 'number') {
        return effectivePodcastKeyframe.topCropX;
      }
      return previewCropPercent;
    }
    if (aspectRatio === '9:16_split' && podcastFramingMode === 'keyframe' && effectivePodcastKeyframe) {
      return typeof effectivePodcastKeyframe.topCropX === 'number' ? effectivePodcastKeyframe.topCropX : 30;
    }
    return podcastTopCropX;
  }, [aspectRatio, previewPodcastLayoutType, previewCropPercent, podcastFramingMode, effectivePodcastKeyframe, podcastTopCropX]);

  const previewPodcastBottomCrop = useMemo(() => {
    if (aspectRatio === '9:16_adaptive') {
      if (previewPodcastLayoutType === 'full') {
        return previewCropPercent;
      }
      return effectivePodcastKeyframe && typeof effectivePodcastKeyframe.bottomCropX === 'number'
        ? effectivePodcastKeyframe.bottomCropX
        : 70;
    }
    if (aspectRatio === '9:16_split' && podcastFramingMode === 'keyframe' && effectivePodcastKeyframe) {
      return typeof effectivePodcastKeyframe.bottomCropX === 'number' ? effectivePodcastKeyframe.bottomCropX : 70;
    }
    return podcastBottomCropX;
  }, [aspectRatio, previewPodcastLayoutType, previewCropPercent, podcastFramingMode, effectivePodcastKeyframe, podcastBottomCropX]);

  const previewPodcastIsCut = useMemo(() => {
    if (aspectRatio === '9:16_adaptive') {
      return previewCropTransition === 'cut';
    }
    if (aspectRatio === '9:16_split' && podcastFramingMode === 'keyframe') {
      return effectivePodcastKeyframe?.transition !== 'pan';
    }
    return false;
  }, [aspectRatio, previewCropTransition, podcastFramingMode, effectivePodcastKeyframe]);

  const previewPodcastTopZoom = useMemo(() => {
    if (aspectRatio === '9:16_adaptive') {
      return effectivePodcastKeyframe && typeof effectivePodcastKeyframe.topZoom === 'number'
        ? effectivePodcastKeyframe.topZoom
        : 1.25;
    }
    if (aspectRatio === '9:16_split' && podcastFramingMode === 'keyframe' && effectivePodcastKeyframe) {
      return typeof effectivePodcastKeyframe.topZoom === 'number' ? effectivePodcastKeyframe.topZoom : podcastTopZoom;
    }
    return podcastTopZoom;
  }, [aspectRatio, podcastFramingMode, effectivePodcastKeyframe, podcastTopZoom]);

  const previewPodcastBottomZoom = useMemo(() => {
    if (aspectRatio === '9:16_adaptive') {
      return effectivePodcastKeyframe && typeof effectivePodcastKeyframe.bottomZoom === 'number'
        ? effectivePodcastKeyframe.bottomZoom
        : 1.25;
    }
    if (aspectRatio === '9:16_split' && podcastFramingMode === 'keyframe' && effectivePodcastKeyframe) {
      return typeof effectivePodcastKeyframe.bottomZoom === 'number' ? effectivePodcastKeyframe.bottomZoom : podcastBottomZoom;
    }
    return podcastBottomZoom;
  }, [aspectRatio, podcastFramingMode, effectivePodcastKeyframe, podcastBottomZoom]);

  const handleAddPodcastKeyframeAtCurrentTime = () => {
    const cStart = currentPreviewClip?.start_time || 0;
    const cEnd = currentPreviewClip?.end_time || (cStart + 30);
    const totalDur = Math.max(1, cEnd - cStart);
    const currentRel = Math.max(0.1, Math.min(totalDur - 0.1, currentTime - cStart));
    const roundedTime = Math.round(currentRel * 10) / 10;

    if (podcastKeyframes.length === 0) {
      const kf1: FramingKeyframe = {
        id: `pkf_${Date.now()}_1`,
        startTime: 0,
        endTime: roundedTime,
        cropX: 30,
        topCropX: 30,
        bottomCropX: 70,
        topZoom: podcastTopZoom,
        bottomZoom: podcastBottomZoom,
        layoutType: 'split',
        label: 'Segmen 1'
      };
      const kf2: FramingKeyframe = {
        id: `pkf_${Date.now()}_2`,
        startTime: roundedTime,
        endTime: totalDur,
        cropX: 70,
        topCropX: 70,
        bottomCropX: 30,
        topZoom: podcastTopZoom,
        bottomZoom: podcastBottomZoom,
        layoutType: 'split',
        label: 'Segmen 2'
      };
      setPodcastKeyframes([kf1, kf2]);
      setPodcastFramingMode('keyframe');
      return;
    }

    const idx = podcastKeyframes.findIndex(kf => roundedTime > kf.startTime && roundedTime < kf.endTime);
    if (idx !== -1) {
      const target = podcastKeyframes[idx];
      const prevTop = target.topCropX ?? 30;
      const prevBot = target.bottomCropX ?? 70;
      const nextTop = prevTop <= 50 ? 70 : 30;
      const nextBot = prevBot <= 50 ? 70 : 30;

      const firstPart: FramingKeyframe = {
        ...target,
        endTime: roundedTime
      };
      const secondPart: FramingKeyframe = {
        id: `pkf_${Date.now()}`,
        startTime: roundedTime,
        endTime: target.endTime,
        cropX: nextTop,
        topCropX: nextTop,
        bottomCropX: nextBot,
        topZoom: target.topZoom ?? podcastTopZoom,
        bottomZoom: target.bottomZoom ?? podcastBottomZoom,
        layoutType: target.layoutType || 'split',
        fullFocusTarget: target.fullFocusTarget || 'top',
        label: `Segmen`
      };

      const nextKeyframes = [...podcastKeyframes];
      nextKeyframes.splice(idx, 1, firstPart, secondPart);
      setPodcastKeyframes(nextKeyframes);
    } else {
      const last = podcastKeyframes[podcastKeyframes.length - 1];
      if (roundedTime > last.startTime) {
        const nextTop = (last.topCropX ?? 30) <= 50 ? 70 : 30;
        const nextBot = (last.bottomCropX ?? 70) <= 50 ? 70 : 30;
        const newKf: FramingKeyframe = {
          id: `pkf_${Date.now()}`,
          startTime: last.endTime,
          endTime: Math.max(last.endTime + 5, totalDur),
          cropX: nextTop,
          topCropX: nextTop,
          bottomCropX: nextBot,
          topZoom: last.topZoom ?? podcastTopZoom,
          bottomZoom: last.bottomZoom ?? podcastBottomZoom,
          layoutType: last.layoutType || 'split',
          fullFocusTarget: last.fullFocusTarget || 'top',
          label: `Segmen`
        };
        setPodcastKeyframes([...podcastKeyframes, newKf]);
      }
    }
    setPodcastFramingMode('keyframe');
  };

  const handleDeletePodcastKeyframe = (id: string) => {
    if (podcastKeyframes.length <= 1) {
      setPodcastKeyframes([]);
      setPodcastFramingMode('static');
      return;
    }
    const idx = podcastKeyframes.findIndex(k => k.id === id);
    if (idx === -1) return;
    const nextList = [...podcastKeyframes];
    if (idx === 0) {
      nextList[1] = { ...nextList[1], startTime: 0 };
      nextList.splice(0, 1);
    } else {
      nextList[idx - 1] = { ...nextList[idx - 1], endTime: nextList[idx].endTime };
      nextList.splice(idx, 1);
    }
    setPodcastKeyframes(nextList);
  };

  const handleUpdatePodcastKeyframeTop = (id: string, newCrop: number) => {
    setPodcastKeyframes(prev => prev.map(k => {
      if (k.id !== id) return k;
      return { ...k, topCropX: newCrop };
    }));
  };

  const handleUpdatePodcastKeyframeBottom = (id: string, newCrop: number) => {
    setPodcastKeyframes(prev => prev.map(k => {
      if (k.id !== id) return k;
      return { ...k, bottomCropX: newCrop };
    }));
  };

  const handleUpdatePodcastKeyframeLayout = (id: string, layoutType: 'split' | 'full', fullFocusTarget?: 'top' | 'bottom') => {
    setPodcastKeyframes(prev => prev.map(k => {
      if (k.id !== id) return k;
      return {
        ...k,
        layoutType,
        fullFocusTarget: fullFocusTarget || k.fullFocusTarget || 'top'
      };
    }));
  };

  const handleAutoGeneratePodcastKeyframes = () => {
    const cStart = currentPreviewClip?.start_time || 0;
    const cEnd = currentPreviewClip?.end_time || (cStart + 30);
    const totalDur = Math.max(4, Math.round((cEnd - cStart) * 10) / 10);

    const t1 = Math.round(totalDur * 0.33 * 10) / 10;
    const t2 = Math.round(totalDur * 0.67 * 10) / 10;

    const kfList: FramingKeyframe[] = [
      {
        id: `pkf_auto_${Date.now()}_1`,
        startTime: 0,
        endTime: t1,
        cropX: 30,
        topCropX: 30,
        bottomCropX: 70,
        topZoom: podcastTopZoom,
        bottomZoom: podcastBottomZoom,
        layoutType: 'split',
        label: 'Segmen 1'
      },
      {
        id: `pkf_auto_${Date.now()}_2`,
        startTime: t1,
        endTime: t2,
        cropX: 70,
        topCropX: 70,
        bottomCropX: 30,
        topZoom: podcastTopZoom,
        bottomZoom: podcastBottomZoom,
        layoutType: 'split',
        label: 'Segmen 2'
      },
      {
        id: `pkf_auto_${Date.now()}_3`,
        startTime: t2,
        endTime: totalDur,
        cropX: 30,
        topCropX: 30,
        bottomCropX: 70,
        topZoom: podcastTopZoom,
        bottomZoom: podcastBottomZoom,
        layoutType: 'split',
        label: 'Segmen 3'
      }
    ];
    setPodcastKeyframes(kfList);
    setPodcastFramingMode('keyframe');
  };

  // Helper duration formatter
  const formatDuration = (seconds: number) => {
    const s = Math.max(0, Math.floor(seconds));
    const m = Math.floor(s / 60);
    const remS = s % 60;
    return `${m}:${remS < 10 ? '0' : ''}${remS}`;
  };

  // Initialize YouTube player or HTML5 direct video with deferred safe mounting
  const initPreviewPlayer = () => {
    if (!videoId && !videoUrl) return;

    if (initTimerRef.current) {
      clearTimeout(initTimerRef.current);
      initTimerRef.current = null;
    }

    if (isDirectSource) {
      if (previewPlayerRef.current) {
        try { previewPlayerRef.current.destroy(); } catch (e) {}
        previewPlayerRef.current = null;
      }
      if (previewPlayerTopRef.current) {
        try { previewPlayerTopRef.current.destroy(); } catch (e) {}
        previewPlayerTopRef.current = null;
      }
      const pending = pendingVideoResumeRef.current;
      if (pending) {
        setPlayerReady(true);
        setCurrentTime(pending.absTime);
      } else {
        allowPlaybackRef.current = false;
        setPlayerReady(true);
        setCurrentTime(clipStart);
        seekDirectVideosAbs(clipStart, true);
      }
      return;
    }

    allowPlaybackRef.current = false;

    // Safely tear down existing YouTube instances
    if (previewPlayerRef.current) {
      try { previewPlayerRef.current.destroy(); } catch (e) {}
      previewPlayerRef.current = null;
    }
    if (previewPlayerTopRef.current) {
      try { previewPlayerTopRef.current.destroy(); } catch (e) {}
      previewPlayerTopRef.current = null;
    }
    setPlayerReady(false);

    if (isTwitch) {
      const mountTwitch = (retries = 0) => {
        if ((window as any).Twitch && (window as any).Twitch.Player) {
          const container = document.getElementById('studio-preview-twitch-container');
          if (!container) {
            if (retries < 6) initTimerRef.current = setTimeout(() => mountTwitch(retries + 1), 80);
            return;
          }
          container.innerHTML = '<div id="studio-twitch-iframe-slot"></div>';
          const isClip = videoId?.startsWith('twitch_clip_');
          const rawId = isClip ? videoId.replace('twitch_clip_', '') : (videoId?.replace('twitch_', '') || '');
          try {
            const opts: any = {
              width: '100%',
              height: '100%',
              autoplay: false,
              parent: [window.location.hostname || 'localhost', 'localhost', '127.0.0.1']
            };
            if (isClip) opts.clip = rawId; else opts.video = rawId;
            const player = new (window as any).Twitch.Player('studio-twitch-iframe-slot', opts);
            previewPlayerRef.current = player;
            player.addEventListener((window as any).Twitch.Player.READY, () => {
              setPlayerReady(true);
              try {
                player.setMuted(isMutedRef.current);
                player.seek(clipStart);
                if (!allowPlaybackRef.current && typeof player.pause === 'function') {
                  player.pause();
                }
                setCurrentTime(clipStart);
              } catch (e) {}
            });
            player.addEventListener((window as any).Twitch.Player.PLAY, () => {
              if (!allowPlaybackRef.current) {
                try {
                  if (typeof player.pause === 'function') player.pause();
                } catch {
                  // ignore pause failure
                }
                setIsPlaying(false);
                stopTracking();
                return;
              }
              setIsPlaying(true);
              startTracking();
            });
            player.addEventListener((window as any).Twitch.Player.PAUSE, () => {
              setIsPlaying(false);
              stopTracking();
              if (isLooping && currentPreviewClip) {
                try {
                  player.seek(clipStart);
                  player.play();
                } catch (e) {}
              }
            });
          } catch (err) {
            console.error('Error instantiating Twitch studio player:', err);
          }
        } else {
          initTimerRef.current = setTimeout(() => mountTwitch(retries + 1), 200);
        }
      };
      initTimerRef.current = setTimeout(() => mountTwitch(0), 60);
      return;
    }

    const mountYouTube = (retries = 0) => {
      if (window.YT && window.YT.Player) {
        if (aspectRatio === '9:16_split' || aspectRatio === '9:16_adaptive') {
          const topContainer = document.getElementById('studio-preview-yt-container-top');
          const botContainer = document.getElementById('studio-preview-yt-container-bottom');
          if (!topContainer || !botContainer) {
            if (retries < 12) {
              initTimerRef.current = setTimeout(() => mountYouTube(retries + 1), 70);
            }
            return;
          }

          topContainer.innerHTML = '<div id="studio-yt-iframe-slot-top"></div>';
          botContainer.innerHTML = '<div id="studio-yt-iframe-slot-bottom"></div>';

          try {
            const startSec = Math.floor(clipStart);
            previewPlayerTopRef.current = new window.YT.Player('studio-yt-iframe-slot-top', {
              videoId: videoId,
              playerVars: {
                autoplay: 0,
                controls: 0,
                modestbranding: 1,
                rel: 0,
                disablekb: 1,
                fs: 0,
                playsinline: 1,
                enablejsapi: 1,
                iv_load_policy: 3,
                cc_load_policy: 0,
                autohide: 1,
                start: startSec,
                origin: window.location.origin,
              },
              events: {
                onReady: (event: any) => {
                  try {
                    event.target.mute();
                    if (typeof event.target.unloadModule === 'function') {
                      event.target.unloadModule('captions');
                      event.target.unloadModule('cc');
                    }
                    event.target.seekTo(clipStart, true);
                    if (!allowPlaybackRef.current && typeof event.target.pauseVideo === 'function') {
                      event.target.pauseVideo();
                    }
                  } catch (e) {}
                },
              },
            });
          } catch (err) {
            console.error('Error instantiating top studio player:', err);
          }

          try {
            const startSec = Math.floor(clipStart);
            previewPlayerRef.current = new window.YT.Player('studio-yt-iframe-slot-bottom', {
              videoId: videoId,
              playerVars: {
                autoplay: 0,
                controls: 0,
                modestbranding: 1,
                rel: 0,
                disablekb: 1,
                fs: 0,
                playsinline: 1,
                enablejsapi: 1,
                iv_load_policy: 3,
                cc_load_policy: 0,
                autohide: 1,
                start: startSec,
                origin: window.location.origin,
              },
              events: {
                onReady: (event: any) => {
                  setPlayerReady(true);
                  try {
                    if (isMutedRef.current) {
                      event.target.mute();
                    } else {
                      event.target.unMute();
                      if (typeof event.target.setVolume === 'function') {
                        event.target.setVolume(100);
                      }
                    }
                    if (typeof event.target.unloadModule === 'function') {
                      event.target.unloadModule('captions');
                      event.target.unloadModule('cc');
                    }
                    event.target.seekTo(clipStart, true);
                    if (!allowPlaybackRef.current && typeof event.target.pauseVideo === 'function') {
                      event.target.pauseVideo();
                    }
                    setCurrentTime(clipStart);
                  } catch (e) {}
                },
                onStateChange: (event: any) => {
                  const state = event.data;
                  if (state === 1) {
                    // PLAYING
                    if (!allowPlaybackRef.current) {
                      try {
                        event.target.pauseVideo();
                        if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.pauseVideo === 'function') {
                          previewPlayerTopRef.current.pauseVideo();
                        }
                      } catch {
                        // ignore pause failure
                      }
                      setIsPlaying(false);
                      stopTracking();
                      return;
                    }
                    setIsPlaying(true);
                    transitioningToMainRef.current = false;
                    startTracking();
                    if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.playVideo === 'function') {
                      try { previewPlayerTopRef.current.playVideo(); } catch (e) {}
                    }
                  } else if (state === 3 || state === -1 || state === 5) {
                    // BUFFERING (3), UNSTARTED (-1), or CUED (5)
                    return;
                  } else if (state === 2) {
                    // PAUSED
                    if (transitioningToMainRef.current || (previewPhaseRef.current === 'teaser' && isPlayingRef.current)) {
                      return;
                    }
                    setIsPlaying(false);
                    stopTracking();
                    if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.pauseVideo === 'function') {
                      try { previewPlayerTopRef.current.pauseVideo(); } catch (e) {}
                    }
                  } else if (state === 0) {
                    // ENDED
                    if (isLooping && currentPreviewClip) {
                      if (hookModeRef.current === 'teaser_frame') {
                        setPreviewPhase('teaser');
                        setTeaserElapsed(0);
                        try {
                          previewPlayerRef.current.seekTo(clipStart, true);
                          previewPlayerRef.current.pauseVideo();
                          if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.seekTo === 'function') {
                            previewPlayerTopRef.current.seekTo(clipStart, true);
                            previewPlayerTopRef.current.pauseVideo();
                          }
                        } catch (e) {}
                        setIsPlaying(true);
                      } else {
                        try {
                          previewPlayerRef.current.seekTo(clipStart, true);
                          previewPlayerRef.current.playVideo();
                          if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.seekTo === 'function') {
                            previewPlayerTopRef.current.seekTo(clipStart, true);
                            previewPlayerTopRef.current.playVideo();
                          }
                        } catch (e) {}
                      }
                    } else {
                      setIsPlaying(false);
                      stopTracking();
                      if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.pauseVideo === 'function') {
                        try { previewPlayerTopRef.current.pauseVideo(); } catch (e) {}
                      }
                    }
                  }
                },
              },
            });
          } catch (err) {
            console.error('Error instantiating bottom studio player:', err);
          }
        } else {
          // Single layout mode
          const container = document.getElementById('studio-preview-yt-container-single');
          if (!container) {
            if (retries < 12) {
              initTimerRef.current = setTimeout(() => mountYouTube(retries + 1), 70);
            }
            return;
          }

          container.innerHTML = '<div id="studio-yt-iframe-slot-single"></div>';

          try {
            const startSec = Math.floor(clipStart);
            previewPlayerRef.current = new window.YT.Player('studio-yt-iframe-slot-single', {
              videoId: videoId,
              playerVars: {
                autoplay: 0,
                controls: 0,
                modestbranding: 1,
                rel: 0,
                disablekb: 1,
                fs: 0,
                playsinline: 1,
                enablejsapi: 1,
                iv_load_policy: 3,
                cc_load_policy: 0,
                autohide: 1,
                start: startSec,
                origin: window.location.origin,
              },
              events: {
                onReady: (event: any) => {
                  setPlayerReady(true);
                  try {
                    if (isMutedRef.current) {
                      event.target.mute();
                    } else {
                      event.target.unMute();
                      if (typeof event.target.setVolume === 'function') {
                        event.target.setVolume(100);
                      }
                    }
                    if (typeof event.target.unloadModule === 'function') {
                      event.target.unloadModule('captions');
                      event.target.unloadModule('cc');
                    }
                    event.target.seekTo(clipStart, true);
                    if (!allowPlaybackRef.current && typeof event.target.pauseVideo === 'function') {
                      event.target.pauseVideo();
                    }
                    setCurrentTime(clipStart);
                  } catch (e) {}
                },
                onStateChange: (event: any) => {
                  const state = event.data;
                  if (state === 1) {
                    if (!allowPlaybackRef.current) {
                      try {
                        event.target.pauseVideo();
                      } catch {
                        // ignore pause failure
                      }
                      setIsPlaying(false);
                      stopTracking();
                      return;
                    }
                    setIsPlaying(true);
                    transitioningToMainRef.current = false;
                    startTracking();
                  } else if (state === 3 || state === -1 || state === 5) {
                    return;
                  } else if (state === 2) {
                    if (transitioningToMainRef.current || (previewPhaseRef.current === 'teaser' && isPlayingRef.current)) {
                      return;
                    }
                    setIsPlaying(false);
                    stopTracking();
                  } else if (state === 0) {
                    if (isLooping && currentPreviewClip) {
                      if (hookModeRef.current === 'teaser_frame') {
                        setPreviewPhase('teaser');
                        setTeaserElapsed(0);
                        try {
                          previewPlayerRef.current.seekTo(clipStart, true);
                          previewPlayerRef.current.pauseVideo();
                        } catch (e) {}
                        setIsPlaying(true);
                      } else {
                        try {
                          previewPlayerRef.current.seekTo(clipStart, true);
                          previewPlayerRef.current.playVideo();
                        } catch (e) {}
                      }
                    } else {
                      setIsPlaying(false);
                      stopTracking();
                    }
                  }
                },
              },
            });
          } catch (err) {
            console.error('Error instantiating single studio player:', err);
          }
        }
      } else {
        if (!document.querySelector('script[src*="youtube.com/iframe_api"]')) {
          const tag = document.createElement('script');
          tag.src = 'https://www.youtube.com/iframe_api';
          document.body.appendChild(tag);
        }
        if (retries < 15) {
          initTimerRef.current = setTimeout(() => mountYouTube(retries + 1), 250);
        }
      }
    };

    initTimerRef.current = setTimeout(() => mountYouTube(0), 80);
  };

  liveCompositorConfigRef.current = {
    aspectRatio,
    clipStart,
    cameraZoom,
    framingMode,
    framingKeyframes,
    autoTrackedKeyframes,
    podcastFramingMode,
    podcastKeyframes,
    enableFaceTracking,
    isManualCropX,
    manualCropX,
    streamerPreset,
    facecamPosition,
    faceBox,
    podcastTopCropX,
    podcastBottomCropX,
    podcastTopZoom,
    podcastBottomZoom,
    podcastMirrorBottom,
    podcastDivider,
  };

  /** Synchronously composites 9:16_split / 9:16_adaptive onto 1 canvas from 1 video frame (0-frame lag). */
  const drawPodcastCanvasFrame = (vidTimeOverride?: number) => {
    const cfg = liveCompositorConfigRef.current;
    if (!cfg || (cfg.aspectRatio !== '9:16_split' && cfg.aspectRatio !== '9:16_adaptive')) return;
    const vid = directVideoRef.current;
    const canvas = podcastCanvasRef.current;
    if (!vid || !canvas || vid.readyState < 2 || vid.videoWidth <= 0 || vid.videoHeight <= 0) return;

    const ctx = canvas.getContext('2d', { alpha: false });
    if (!ctx) return;

    const CW = canvas.width;
    const CH = canvas.height;
    const vw = vid.videoWidth;
    const vh = vid.videoHeight;

    const vidT = typeof vidTimeOverride === 'number' && !isNaN(vidTimeOverride)
      ? vidTimeOverride
      : vid.currentTime;
    const absT = vidT + directTimeOffsetRef.current;
    const relTime = Math.max(0, absT - cfg.clipStart);

    let layoutType: 'split' | 'full' = cfg.aspectRatio === '9:16_split' ? 'split' : 'full';
    let topCropPct = cfg.podcastTopCropX;
    let botCropPct = cfg.podcastBottomCropX;
    let topZoom = cfg.podcastTopZoom || 1.25;
    let botZoom = cfg.podcastBottomZoom || 1.25;
    let fullCropPct = 50;
    let fullZoom = cfg.cameraZoom || 1.0;

    if (cfg.aspectRatio === '9:16_adaptive') {
      if (!cfg.enableFaceTracking || cfg.isManualCropX || cfg.streamerPreset !== 'none' || cfg.facecamPosition !== 'auto') {
        layoutType = 'full';
        if (cfg.isManualCropX) fullCropPct = Math.max(0, Math.min(100, Math.round(cfg.manualCropX)));
        else if (!cfg.enableFaceTracking || cfg.streamerPreset !== 'none') fullCropPct = 50;
        else if (cfg.facecamPosition === 'left') fullCropPct = 28;
        else if (cfg.facecamPosition === 'right') fullCropPct = 72;
        else fullCropPct = 50;
      } else {
        const kfs = cfg.framingMode === 'keyframe' ? cfg.framingKeyframes : cfg.autoTrackedKeyframes;
        const resolved = resolveKeyframeAtRelTime(kfs, relTime);
        if (resolved) {
          const kf = resolved.kf;
          layoutType = kf.layoutType === 'split' ? 'split' : 'full';
          topCropPct = typeof kf.topCropX === 'number' ? kf.topCropX : resolved.cropX;
          botCropPct = typeof kf.bottomCropX === 'number' ? kf.bottomCropX : 70;
          topZoom = typeof kf.topZoom === 'number' ? kf.topZoom : 1.25;
          botZoom = typeof kf.bottomZoom === 'number' ? kf.bottomZoom : 1.25;
          fullCropPct = kf.fullFocusTarget === 'bottom' && typeof kf.bottomCropX === 'number'
            ? kf.bottomCropX
            : resolved.cropX;
          fullZoom = (cfg.framingMode === 'keyframe' && typeof kf.zoom === 'number') ? kf.zoom : (cfg.cameraZoom || 1.0);
        } else {
          layoutType = 'full';
          const safeCx = (cfg.faceBox && cfg.faceBox.found && typeof cfg.faceBox.cx === 'number')
            ? (0.46 <= cfg.faceBox.cx && cfg.faceBox.cx <= 0.54 ? 0.50 : cfg.faceBox.cx)
            : 0.50;
          fullCropPct = mapCxToCropPercent(safeCx, cfg.aspectRatio, fullZoom);
        }
      }
    } else if (cfg.podcastFramingMode === 'keyframe' && cfg.podcastKeyframes.length > 0) {
      const resolved = resolveKeyframeAtRelTime(cfg.podcastKeyframes, relTime);
      if (resolved) {
        const kf = resolved.kf;
        layoutType = kf.layoutType === 'full' ? 'full' : 'split';
        topCropPct = typeof kf.topCropX === 'number' ? kf.topCropX : 30;
        botCropPct = typeof kf.bottomCropX === 'number' ? kf.bottomCropX : 70;
        topZoom = typeof kf.topZoom === 'number' ? kf.topZoom : (cfg.podcastTopZoom || 1.25);
        botZoom = typeof kf.bottomZoom === 'number' ? kf.bottomZoom : (cfg.podcastBottomZoom || 1.25);
        fullCropPct = kf.fullFocusTarget === 'bottom' ? botCropPct : topCropPct;
        fullZoom = cfg.cameraZoom || 1.0;
      }
    }

    try {
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, CW, CH);

      if (layoutType === 'full') {
        const z = Math.max(1.0, Math.min(2.5, fullZoom));
        const sh = Math.min(vh, vh / z);
        const sw = Math.min(vw, sh * (9 / 16));
        const sy = (vh - sh) / 2;
        const sx = (vw - sw) * (Math.max(0, Math.min(100, fullCropPct)) / 100);
        ctx.drawImage(vid, sx, sy, sw, sh, 0, 0, CW, CH);
      } else {
        const halfH = CH / 2;

        const tz = Math.max(1.0, Math.min(2.5, topZoom));
        const th = Math.min(vh, vh / tz);
        const tw = Math.min(vw, th * (9 / 8));
        const ty = (vh - th) / 2;
        const tx = (vw - tw) * (Math.max(0, Math.min(100, topCropPct)) / 100);
        ctx.drawImage(vid, tx, ty, tw, th, 0, 0, CW, halfH);

        const bz = Math.max(1.0, Math.min(2.5, botZoom));
        const bh = Math.min(vh, vh / bz);
        const bw = Math.min(vw, bh * (9 / 8));
        const by = (vh - bh) / 2;
        const bx = (vw - bw) * (Math.max(0, Math.min(100, botCropPct)) / 100);
        if (cfg.podcastMirrorBottom) {
          ctx.save();
          ctx.translate(CW, halfH);
          ctx.scale(-1, 1);
          ctx.drawImage(vid, bx, by, bw, bh, 0, 0, CW, halfH);
          ctx.restore();
        } else {
          ctx.drawImage(vid, bx, by, bw, bh, 0, halfH, CW, halfH);
        }

        if (cfg.podcastDivider) {
          const divH = 4;
          const grad = ctx.createLinearGradient(0, 0, CW, 0);
          grad.addColorStop(0, '#0284c7');
          grad.addColorStop(0.5, '#38bdf8');
          grad.addColorStop(1, '#0284c7');
          ctx.fillStyle = grad;
          ctx.fillRect(0, halfH - divH / 2, CW, divH);
        }
      }
    } catch (e) {
      // Ignore transient frame decode / cross-origin draw errors
    }
  };

  useEffect(() => {
    if (!isDirectSource || (aspectRatio !== '9:16_split' && aspectRatio !== '9:16_adaptive')) return;
    const raf = window.requestAnimationFrame(() => {
      drawPodcastCanvasFrame(directVideoRef.current?.currentTime);
    });
    return () => window.cancelAnimationFrame(raf);
  }, [
    isDirectSource,
    aspectRatio,
    clipStart,
    cameraZoom,
    framingMode,
    framingKeyframes,
    autoTrackedKeyframes,
    podcastFramingMode,
    podcastKeyframes,
    enableFaceTracking,
    isManualCropX,
    manualCropX,
    streamerPreset,
    facecamPosition,
    faceBox,
    podcastTopCropX,
    podcastBottomCropX,
    podcastTopZoom,
    podcastBottomZoom,
    podcastMirrorBottom,
    podcastDivider,
    effectiveDirectVideoSrc,
  ]);

  const startTracking = () => {
    stopTracking();
    let lastYtRawTime = -1;
    let lastYtWallMs = performance.now();

    const syncDirectVideoTick = (frameVidTime?: number) => {
      const mainVid = directVideoRef.current;
      if (!mainVid) return;
      const vidT = typeof frameVidTime === 'number' && !isNaN(frameVidTime) ? frameVidTime : mainVid.currentTime;
      drawPodcastCanvasFrame(vidT);
      const t = vidT + directTimeOffsetRef.current;
      if (typeof t === 'number' && !isNaN(t)) {
        setCurrentTime(t);
        if (ambientVideoRef.current && Math.abs(ambientVideoRef.current.currentTime - vidT) > 0.25) {
          ambientVideoRef.current.currentTime = vidT;
        }
        if (currentPreviewClip && t >= currentPreviewClip.end_time && t > currentPreviewClip.start_time + 1.0) {
          const resetVidT = Math.max(0, currentPreviewClip.start_time - directTimeOffsetRef.current);
          if (isLooping) {
            if (hookMode === 'teaser_frame') {
              setPreviewPhase('teaser');
              setTeaserElapsed(0);
              mainVid.currentTime = resetVidT;
              mainVid.pause();
              if (ambientVideoRef.current) {
                ambientVideoRef.current.currentTime = resetVidT;
                ambientVideoRef.current.pause();
              }
              setIsPlaying(true);
            } else {
              mainVid.currentTime = resetVidT;
              if (ambientVideoRef.current) ambientVideoRef.current.currentTime = resetVidT;
            }
          } else {
            mainVid.pause();
            if (ambientVideoRef.current) ambientVideoRef.current.pause();
            setIsPlaying(false);
          }
        }
      }
    };

    const scheduleRvfc = () => {
      const vid = directVideoRef.current as (HTMLVideoElement & {
        requestVideoFrameCallback?: (cb: (_now: number, metadata?: { mediaTime?: number }) => void) => number;
      }) | null;
      if (!rvfcActiveRef.current || !vid || typeof vid.requestVideoFrameCallback !== 'function') {
        return;
      }
      rvfcVideoElRef.current = vid;
      rvfcIdRef.current = vid.requestVideoFrameCallback((_now, metadata) => {
        if (!rvfcActiveRef.current) return;
        try {
          syncDirectVideoTick(metadata?.mediaTime);
        } catch (e) {}
        scheduleRvfc();
      });
    };

    rvfcActiveRef.current = true;
    scheduleRvfc();

    trackingTimerRef.current = window.setInterval(() => {
      try {
        if (previewPlayerRef.current && typeof previewPlayerRef.current.getCurrentTime === 'function') {
          const iframe = document.getElementById('studio-yt-iframe-slot-bottom') || document.getElementById('studio-yt-iframe-slot-single') || document.getElementById('studio-yt-iframe-slot');
          if (iframe && iframe.parentElement) {
            const rawT = previewPlayerRef.current.getCurrentTime();
            if (typeof rawT === 'number' && !isNaN(rawT)) {
              const nowMs = performance.now();
              let t = rawT;
              const isYtPlaying =
                typeof previewPlayerRef.current.getPlayerState === 'function'
                  ? previewPlayerRef.current.getPlayerState() === 1
                  : isPlayingRef.current;
              if (lastYtRawTime >= 0 && Math.abs(rawT - lastYtRawTime) < 1e-4 && isYtPlaying) {
                t = rawT + Math.min(0.28, (nowMs - lastYtWallMs) / 1000);
              } else {
                lastYtRawTime = rawT;
                lastYtWallMs = nowMs;
              }
              setCurrentTime(t);
              if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.getCurrentTime === 'function') {
                const topT = previewPlayerTopRef.current.getCurrentTime();
                if (typeof topT === 'number' && Math.abs(topT - rawT) > 0.14) {
                  try { previewPlayerTopRef.current.seekTo(rawT, true); } catch (e) {}
                }
              }
              if (currentPreviewClip && t >= currentPreviewClip.end_time && rawT > currentPreviewClip.start_time + 1.0) {
                if (isLooping) {
                  if (hookMode === 'teaser_frame') {
                    setPreviewPhase('teaser');
                    setTeaserElapsed(0);
                    if (typeof previewPlayerRef.current.seekTo === 'function') {
                      previewPlayerRef.current.seekTo(currentPreviewClip.start_time, true);
                      previewPlayerRef.current.pauseVideo();
                    }
                    if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.seekTo === 'function') {
                      previewPlayerTopRef.current.seekTo(currentPreviewClip.start_time, true);
                      previewPlayerTopRef.current.pauseVideo();
                    }
                    setIsPlaying(true);
                  } else {
                    if (typeof previewPlayerRef.current.seek === 'function') {
                      previewPlayerRef.current.seek(currentPreviewClip.start_time);
                    } else if (typeof previewPlayerRef.current.seekTo === 'function') {
                      previewPlayerRef.current.seekTo(currentPreviewClip.start_time, true);
                    }
                    if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.seekTo === 'function') {
                      previewPlayerTopRef.current.seekTo(currentPreviewClip.start_time, true);
                      previewPlayerTopRef.current.playVideo();
                    }
                  }
                } else {
                  if (typeof previewPlayerRef.current.pause === 'function') {
                    previewPlayerRef.current.pause();
                  } else if (typeof previewPlayerRef.current.pauseVideo === 'function') {
                    previewPlayerRef.current.pauseVideo();
                  }
                  if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.pauseVideo === 'function') {
                    previewPlayerTopRef.current.pauseVideo();
                  }
                  setIsPlaying(false);
                }
              }
            }
          }
        } else if (directVideoRef.current) {
          if (rvfcIdRef.current === null || rvfcVideoElRef.current !== directVideoRef.current) {
            syncDirectVideoTick();
          }
        }
      } catch (e) {}
    }, 16);
  };

  const stopTracking = () => {
    rvfcActiveRef.current = false;
    if (trackingTimerRef.current !== null) {
      clearInterval(trackingTimerRef.current);
      trackingTimerRef.current = null;
    }
    if (rvfcIdRef.current !== null) {
      const vid = rvfcVideoElRef.current as (HTMLVideoElement & {
        cancelVideoFrameCallback?: (id: number) => void;
      }) | null;
      if (vid && typeof vid.cancelVideoFrameCallback === 'function') {
        try { vid.cancelVideoFrameCallback(rvfcIdRef.current); } catch (e) {}
      }
      rvfcIdRef.current = null;
      rvfcVideoElRef.current = null;
    }
  };

  useEffect(() => {
    const playerIdentity = `${videoId || ''}_${previewClipIndex}_${aspectRatio}`;
    const isJustRawUpgrade = lastPlayerIdentityRef.current === playerIdentity && isDirectSource;
    lastPlayerIdentityRef.current = playerIdentity;

    if (isJustRawUpgrade) {
      let liveTimeBeforeSwitch = clipStart;
      if (previewPlayerRef.current && typeof previewPlayerRef.current.getCurrentTime === 'function') {
        try {
          const ytT = previewPlayerRef.current.getCurrentTime();
          if (typeof ytT === 'number' && !isNaN(ytT)) liveTimeBeforeSwitch = ytT;
        } catch (e) {}
      }
      pendingVideoResumeRef.current = {
        absTime: Math.max(clipStart, Math.min(clipEnd, liveTimeBeforeSwitch)),
        shouldPlay: isPlayingRef.current,
      };
    } else {
      pendingVideoResumeRef.current = null;
      allowPlaybackRef.current = false;
      setIsPlaying(false);
      setPlayerReady(false);
    }

    initPreviewPlayer();
    return () => {
      if (initTimerRef.current) {
        clearTimeout(initTimerRef.current);
        initTimerRef.current = null;
      }
      stopTracking();
      if (previewPlayerRef.current) {
        try {
          previewPlayerRef.current.destroy();
        } catch (e) {}
        previewPlayerRef.current = null;
      }
      if (previewPlayerTopRef.current) {
        try {
          previewPlayerTopRef.current.destroy();
        } catch (e) {}
        previewPlayerTopRef.current = null;
      }
    };
  }, [videoId, previewClipIndex, aspectRatio, rawPreviewVideoUrl]);

  // When previewClipIndex changes, seek player to new clip start and reset teaser
  useEffect(() => {
    allowPlaybackRef.current = false;
    pendingVideoResumeRef.current = null;
    setCurrentTime(clipStart);
    setPreviewPhase('teaser');
    setTeaserElapsed(0);
    setIsPlaying(false);
    if (previewPlayerRef.current && typeof previewPlayerRef.current.seekTo === 'function') {
      try {
        previewPlayerRef.current.seekTo(clipStart, true);
        previewPlayerRef.current.pauseVideo();
      } catch (e) {}
    } else if (directVideoRef.current) {
      seekDirectVideosAbs(clipStart, true);
    }
    if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.seekTo === 'function') {
      try {
        previewPlayerTopRef.current.seekTo(clipStart, true);
        previewPlayerTopRef.current.pauseVideo();
      } catch (e) {}
    }
  }, [previewClipIndex, clipStart]);

  // Reset teaser state when hookMode changes
  useEffect(() => {
    setPreviewPhase('teaser');
    setTeaserElapsed(0);
  }, [hookMode]);

  // Auto-capture canvas snapshot when direct video is available
  useEffect(() => {
    if (directVideoRef.current && directVideoRef.current.readyState >= 2) {
      try {
        const v = directVideoRef.current;
        const canvas = document.createElement('canvas');
        canvas.width = v.videoWidth || 1080;
        canvas.height = v.videoHeight || 1920;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(v, 0, 0, canvas.width, canvas.height);
          setTeaserAutoSnapshotUrl(canvas.toDataURL('image/jpeg', 0.9));
        }
      } catch (e) {}
    }
  }, [previewClipIndex, hookMode, hookTeaserFrameTime]);

  const togglePlayPause = () => {
    if (isPlaying) {
      allowPlaybackRef.current = false;
      setIsPlaying(false);
      stopTracking();
      if (previewPlayerRef.current) {
        try {
          if (typeof previewPlayerRef.current.pause === 'function') {
            previewPlayerRef.current.pause();
          } else if (typeof previewPlayerRef.current.pauseVideo === 'function') {
            previewPlayerRef.current.pauseVideo();
          }
        } catch (e) {}
      }
      if (previewPlayerTopRef.current) {
        try {
          if (typeof previewPlayerTopRef.current.pauseVideo === 'function') {
            previewPlayerTopRef.current.pauseVideo();
          }
        } catch (e) {}
      }
      pauseAllDirectVideos();
    } else {
      allowPlaybackRef.current = true;
      const isTeaserModeNow = hookMode === 'teaser_frame';
      const teaserDurNow = isTeaserModeNow ? Math.max(1.0, hookTeaserDuration || 5.0) : 0.0;
      const transDurNow = (isTeaserModeNow && hookTeaserTransition !== 'cut') ? 0.5 : 0.0;
      const introDurNow = teaserDurNow + transDurNow;
      if (isTeaserModeNow && previewPhase === 'teaser' && teaserElapsed < introDurNow) {
        // In teaser phase: keep main video strictly paused at clipStart, let teaser timer run
        if (directVideoRef.current || ambientVideoRef.current) {
          seekDirectVideosAbs(clipStart, true);
        }
        if (previewPlayerRef.current) {
          try {
            if (typeof previewPlayerRef.current.seekTo === 'function') {
              previewPlayerRef.current.seekTo(clipStart, true);
              previewPlayerRef.current.pauseVideo();
            }
          } catch (e) {}
        }
        if (previewPlayerTopRef.current) {
          try {
            if (typeof previewPlayerTopRef.current.seekTo === 'function') {
              previewPlayerTopRef.current.seekTo(clipStart, true);
              previewPlayerTopRef.current.pauseVideo();
            }
          } catch (e) {}
        }
        setIsPlaying(true);
        if (hookSfxAudioRef.current && teaserElapsed === 0) {
          hookSfxAudioRef.current.currentTime = 0;
          hookSfxAudioRef.current.volume = Math.max(0, Math.min(1, hookSfxVolume / 100));
          hookSfxAudioRef.current.play().then(() => setIsHookSfxPlaying(true)).catch(() => {});
        }
      } else {
        // Main video phase
        setPreviewPhase('main');
        if (previewPlayerRef.current) {
          try {
            const liveTime = typeof previewPlayerRef.current.getCurrentTime === 'function' ? previewPlayerRef.current.getCurrentTime() : currentTime;
            const shouldSeekToStart = currentPreviewClip && (liveTime >= currentPreviewClip.end_time - 0.25 || liveTime < currentPreviewClip.start_time - 0.5);
            if (shouldSeekToStart) {
              if (typeof previewPlayerRef.current.seek === 'function') {
                previewPlayerRef.current.seek(currentPreviewClip.start_time);
              } else if (typeof previewPlayerRef.current.seekTo === 'function') {
                previewPlayerRef.current.seekTo(currentPreviewClip.start_time, true);
              }
            }
            if (typeof previewPlayerRef.current.play === 'function') {
              previewPlayerRef.current.play();
            } else if (typeof previewPlayerRef.current.playVideo === 'function') {
              previewPlayerRef.current.playVideo();
            }
            if (previewPlayerTopRef.current) {
              if (shouldSeekToStart) {
                if (typeof previewPlayerTopRef.current.seekTo === 'function') {
                  previewPlayerTopRef.current.seekTo(currentPreviewClip.start_time, true);
                }
              }
              if (typeof previewPlayerTopRef.current.playVideo === 'function') {
                previewPlayerTopRef.current.playVideo();
              }
            }
            setIsPlaying(true);
            startTracking();
          } catch (e) {}
        } else if (directVideoRef.current) {
          const liveTime = toAbsTime(directVideoRef.current.currentTime ?? 0);
          const shouldSeekToStart = currentPreviewClip && (liveTime >= currentPreviewClip.end_time - 0.25 || liveTime < currentPreviewClip.start_time - 0.5);
          if (shouldSeekToStart) {
            seekDirectVideosAbs(currentPreviewClip.start_time, false);
          }
          playVideoElementSafely(directVideoRef.current, true);
          if (ambientVideoRef.current) ambientVideoRef.current.play().catch(() => {});
          setIsPlaying(true);
          startTracking();
        }
      }
    }
  };

  const handleSeek = (newTime: number) => {
    setCurrentTime(newTime);
    if (previewPlayerRef.current) {
      try {
        if (typeof previewPlayerRef.current.seek === 'function') {
          previewPlayerRef.current.seek(newTime);
          if (!allowPlaybackRef.current && typeof previewPlayerRef.current.pause === 'function') {
            previewPlayerRef.current.pause();
          }
        } else if (typeof previewPlayerRef.current.seekTo === 'function') {
          previewPlayerRef.current.seekTo(newTime, true);
          if (!allowPlaybackRef.current && typeof previewPlayerRef.current.pauseVideo === 'function') {
            previewPlayerRef.current.pauseVideo();
          }
        }
      } catch (e) {}
    }
    if (previewPlayerTopRef.current) {
      try {
        if (typeof previewPlayerTopRef.current.seekTo === 'function') {
          previewPlayerTopRef.current.seekTo(newTime, true);
          if (!allowPlaybackRef.current && typeof previewPlayerTopRef.current.pauseVideo === 'function') {
            previewPlayerTopRef.current.pauseVideo();
          }
        }
      } catch (e) {}
    }
    seekDirectVideosAbs(newTime, false);
  };

  const handleStudioSeek = (seekSec: number) => {
    const isTeaserModeNow = hookMode === 'teaser_frame';
    const teaserDurNow = isTeaserModeNow ? Math.max(1.0, hookTeaserDuration || 5.0) : 0.0;
    const transDurNow = (isTeaserModeNow && hookTeaserTransition !== 'cut') ? 0.5 : 0.0;
    const introDurNow = teaserDurNow + transDurNow;
    if (isTeaserModeNow) {
      if (seekSec < introDurNow) {
        setPreviewPhase('teaser');
        setTeaserElapsed(seekSec);
        setCurrentTime(clipStart);
        if (directVideoRef.current || ambientVideoRef.current) {
          seekDirectVideosAbs(clipStart, true);
        }
        if (previewPlayerRef.current) {
          try {
            if (typeof previewPlayerRef.current.seekTo === 'function') {
              previewPlayerRef.current.seekTo(clipStart, true);
              previewPlayerRef.current.pauseVideo();
            }
          } catch (e) {}
        }
        if (previewPlayerTopRef.current) {
          try {
            if (typeof previewPlayerTopRef.current.seekTo === 'function') {
              previewPlayerTopRef.current.seekTo(clipStart, true);
              previewPlayerTopRef.current.pauseVideo();
            }
          } catch (e) {}
        }
      } else {
        setPreviewPhase('main');
        setTeaserElapsed(introDurNow);
        const mainT = clipStart + (seekSec - introDurNow);
        handleSeek(mainT);
      }
    } else {
      handleSeek(clipStart + seekSec);
    }
  };

  const handleRestart = () => {
    allowPlaybackRef.current = true;
    const isTeaserModeNow = hookMode === 'teaser_frame';
    if (isTeaserModeNow) {
      setPreviewPhase('teaser');
      setTeaserElapsed(0);
      setCurrentTime(clipStart);
      seekDirectVideosAbs(clipStart, true);
      if (previewPlayerRef.current) {
        try {
          if (typeof previewPlayerRef.current.seekTo === 'function') {
            previewPlayerRef.current.seekTo(clipStart, true);
            previewPlayerRef.current.pauseVideo();
          }
        } catch (e) {}
      }
      if (previewPlayerTopRef.current) {
        try {
          if (typeof previewPlayerTopRef.current.seekTo === 'function') {
            previewPlayerTopRef.current.seekTo(clipStart, true);
            previewPlayerTopRef.current.pauseVideo();
          }
        } catch (e) {}
      }
      setIsPlaying(true);
      if (hookSfxAudioRef.current) {
        hookSfxAudioRef.current.currentTime = 0;
        hookSfxAudioRef.current.volume = Math.max(0, Math.min(1, hookSfxVolume / 100));
        hookSfxAudioRef.current.play().then(() => setIsHookSfxPlaying(true)).catch(() => {});
      }
    } else {
      setCurrentTime(clipStart);
      if (previewPlayerRef.current) {
        try {
          if (typeof previewPlayerRef.current.seek === 'function') {
            previewPlayerRef.current.seek(clipStart);
            previewPlayerRef.current.play();
          } else if (typeof previewPlayerRef.current.seekTo === 'function') {
            previewPlayerRef.current.seekTo(clipStart, true);
            previewPlayerRef.current.playVideo();
          }
          if (previewPlayerTopRef.current && typeof previewPlayerTopRef.current.seekTo === 'function') {
            previewPlayerTopRef.current.seekTo(clipStart, true);
            previewPlayerTopRef.current.playVideo();
          }
          setIsPlaying(true);
          startTracking();
        } catch (e) {}
      } else if (directVideoRef.current) {
        seekDirectVideosAbs(clipStart, false);
        playVideoElementSafely(directVideoRef.current, true);
        if (ambientVideoRef.current) ambientVideoRef.current.play().catch(() => {});
        setIsPlaying(true);
        startTracking();
      }
    }
  };

  const playVideoElementSafely = (el: HTMLVideoElement | null, allowAutoMuteFallback = false) => {
    if (!el) return;
    el.muted = isMutedRef.current;
    el.play().catch((err) => {
      if (allowAutoMuteFallback && err?.name === 'NotAllowedError' && !el.muted) {
        el.muted = true;
        isMutedRef.current = true;
        setIsMuted(true);
        el.play().catch(() => {});
      }
    });
  };

  const handleDirectVideoError = useCallback((e: React.SyntheticEvent<HTMLVideoElement>) => {
    if (rawPreviewActive) {
      console.warn('Raw preview clip failed to load, falling back to YouTube iframe');
      setRawPreviewMeta(null);
      return;
    }
    const vid = e.currentTarget;
    if (videoUrl?.startsWith('blob:')) {
      console.warn('Direct blob video playback error:', e);
      return;
    }
    const fallback = `/api/video/${encodeURIComponent(videoId || '')}`;
    if (videoId && vid.src !== fallback && !vid.src.endsWith(fallback)) {
      vid.src = fallback;
      vid.load();
    }
  }, [rawPreviewActive, videoUrl, videoId]);

  const handlePrimaryVideoLoadedMetadata = useCallback((e: React.SyntheticEvent<HTMLVideoElement>) => {
    const vid = e.currentTarget;
    const pending = pendingVideoResumeRef.current;
    const targetAbs = pending ? pending.absTime : clipStart;
    const targetVidT = Math.max(0, targetAbs - directTimeOffsetRef.current);
    if (Math.abs(vid.currentTime - targetVidT) > 0.05) {
      vid.currentTime = targetVidT;
    }
    vid.muted = isMutedRef.current;
    setPlayerReady(true);
    setCurrentTime(targetAbs);
    if (ambientVideoRef.current && Math.abs(ambientVideoRef.current.currentTime - targetVidT) > 0.05) {
      ambientVideoRef.current.currentTime = targetVidT;
    }
    drawPodcastCanvasFrame(targetVidT);
    if (pending?.shouldPlay && allowPlaybackRef.current) {
      pendingVideoResumeRef.current = null;
      playVideoElementSafely(vid, true);
      if (ambientVideoRef.current) ambientVideoRef.current.play().catch(() => {});
      setIsPlaying(true);
      startTracking();
    } else {
      pendingVideoResumeRef.current = null;
    }
  }, [clipStart]);

  const handleFollowerVideoLoadedMetadata = useCallback((e: React.SyntheticEvent<HTMLVideoElement>) => {
    const vid = e.currentTarget;
    const targetVidT = directVideoRef.current
      ? directVideoRef.current.currentTime
      : Math.max(0, (currentTime || clipStart) - directTimeOffsetRef.current);
    if (Math.abs(vid.currentTime - targetVidT) > 0.05) {
      vid.currentTime = targetVidT;
    }
    if (directVideoRef.current && !directVideoRef.current.paused) {
      vid.play().catch(() => {});
    }
  }, [currentTime, clipStart]);

  const toggleMute = () => {
    const nextMuted = !isMuted;
    setIsMuted(nextMuted);
    isMutedRef.current = nextMuted;
    try {
      localStorage.setItem(PREVIEW_MUTE_STORAGE_KEY, String(nextMuted));
    } catch {
      // ignore storage failure
    }
    if (previewPlayerRef.current) {
      try {
        if (typeof previewPlayerRef.current.setMuted === 'function') {
          previewPlayerRef.current.setMuted(nextMuted);
        } else if (!nextMuted) {
          previewPlayerRef.current.unMute();
          if (typeof previewPlayerRef.current.setVolume === 'function') {
            previewPlayerRef.current.setVolume(100);
          }
        } else {
          previewPlayerRef.current.mute();
        }
      } catch {
        // player not attached yet
      }
    }
    if (directVideoRef.current) {
      directVideoRef.current.muted = nextMuted;
    }
  };

  const totalSelectedDuration = useMemo(() => {
    return Math.round(selectedClips.reduce((acc, c) => acc + (c.end_time - c.start_time), 0));
  }, [selectedClips]);

  // Background Music handlers
  const uploadBgmFile = async (file: File) => {
    if (!file) return;
    setIsUploadingBgm(true);
    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch('/api/upload-bgm', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Failed to upload background music');
      }
      const data = await res.json();
      setBgmFileName(data.filename || file.name);
      setBgmFilePath(data.file_path);
      setBgmAudioUrl(data.url);
      setBgmEnabled(true);
    } catch (err) {
      console.error('BGM upload error:', err);
      alert('Failed to upload background music file. Please try an MP3, WAV, or M4A file.');
    } finally {
      setIsUploadingBgm(false);
    }
  };

  const handleBgmUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) uploadBgmFile(file);
    e.target.value = '';
  };

  const handleBgmLoadedMetadata = () => {
    if (bgmAudioRef.current) {
      const dur = bgmAudioRef.current.duration;
      if (dur && !isNaN(dur)) {
        setBgmDuration(dur);
      }
    }
  };

  const handleBgmStartOffsetChange = (newOffset: number) => {
    setBgmStartOffset(newOffset);
    if (bgmAudioRef.current) {
      bgmAudioRef.current.currentTime = newOffset;
    }
  };

  const handleRemoveBgm = () => {
    if (bgmAudioRef.current) {
      bgmAudioRef.current.pause();
    }
    setIsBgmPlaying(false);
    setBgmEnabled(false);
    setBgmFileName('');
    setBgmFilePath('');
    setBgmAudioUrl('');
    setBgmDuration(0);
    setBgmStartOffset(0);
  };

  const toggleBgmPlayback = () => {
    if (!bgmAudioRef.current) return;
    if (isBgmPlaying) {
      bgmAudioRef.current.pause();
      setIsBgmPlaying(false);
    } else {
      bgmAudioRef.current.currentTime = bgmStartOffset;
      bgmAudioRef.current.volume = Math.max(0, Math.min(1, bgmVolume / 100));
      bgmAudioRef.current.play().then(() => setIsBgmPlaying(true)).catch(console.error);
    }
  };

  useEffect(() => {
    if (bgmAudioRef.current) {
      bgmAudioRef.current.volume = Math.max(0, Math.min(1, bgmVolume / 100));
    }
  }, [bgmVolume]);

  // Hook SFX handlers
  const uploadHookSfxFile = async (file: File) => {
    if (!file) return;
    setIsUploadingHookSfx(true);
    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch('/api/upload-sfx', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Failed to upload hook sound effect');
      }
      const data = await res.json();
      setHookSfxFileName(data.filename || file.name);
      setHookSfxFilePath(data.file_path);
      setHookSfxAudioUrl(data.url);
    } catch (err) {
      console.error('SFX upload error:', err);
      alert('Failed to upload sound effect file. Please try an MP3, WAV, or M4A file.');
    } finally {
      setIsUploadingHookSfx(false);
    }
  };

  const handleHookSfxUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) uploadHookSfxFile(file);
    e.target.value = '';
  };

  const handleRemoveHookSfx = () => {
    if (hookSfxAudioRef.current) {
      hookSfxAudioRef.current.pause();
    }
    setIsHookSfxPlaying(false);
    setHookSfxFileName('');
    setHookSfxFilePath('');
    setHookSfxAudioUrl('');
  };

  const handleTeaserImageUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsUploadingTeaserImage(true);
    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch('/api/upload-watermark', { method: 'POST', body: formData });
      if (!res.ok) throw new Error('Upload failed');
      const data = await res.json();
      setHookTeaserCustomImage(data.file_path || '');
      setHookTeaserCustomImageUrl(data.url || URL.createObjectURL(file));
    } catch (err) {
      console.warn('Failed to upload custom teaser image:', err);
    } finally {
      setIsUploadingTeaserImage(false);
      e.target.value = '';
    }
  };

  const handleRemoveTeaserImage = () => {
    setHookTeaserCustomImage('');
    setHookTeaserCustomImageUrl('');
  };

  const toggleHookSfxPlayback = () => {
    if (!hookSfxAudioRef.current) return;
    if (isHookSfxPlaying) {
      hookSfxAudioRef.current.pause();
      setIsHookSfxPlaying(false);
    } else {
      hookSfxAudioRef.current.currentTime = 0;
      hookSfxAudioRef.current.volume = Math.max(0, Math.min(1, hookSfxVolume / 100));
      hookSfxAudioRef.current.play().then(() => setIsHookSfxPlaying(true)).catch(console.error);
    }
  };

  useEffect(() => {
    if (hookSfxAudioRef.current) {
      hookSfxAudioRef.current.volume = Math.max(0, Math.min(1, hookSfxVolume / 100));
    }
  }, [hookSfxVolume]);

  // Creator Watermark upload handlers
  const uploadCreatorWatermarkFile = async (file: File) => {
    if (!file) return;
    setIsUploadingCreatorWatermark(true);
    let localUrl = '';
    try {
      localUrl = URL.createObjectURL(file);
      setCreatorWatermarkImageUrl(localUrl);
      setCreatorWatermarkImageFileName(file.name);

      const formData = new FormData();
      formData.append('file', file);
      const res = await fetch('/api/upload-watermark', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || 'Failed to upload creator watermark');
      }
      const data = await res.json();
      setCreatorWatermarkImageFilePath(data.file_path);
      setCreatorWatermarkImageFileName(data.filename || file.name);
      setCreatorWatermarkImageUrl(data.url || localUrl);
      setCreatorWatermarkEnabled(true);
    } catch (err) {
      console.error('Creator watermark upload error:', err);
      const msg = err instanceof Error ? err.message : 'Failed to upload watermark image.';
      alert(msg);
      if (localUrl) {
        try { URL.revokeObjectURL(localUrl); } catch { /* ignore */ }
      }
      setCreatorWatermarkImageFilePath('');
      setCreatorWatermarkImageUrl('');
      setCreatorWatermarkImageFileName('');
    } finally {
      setIsUploadingCreatorWatermark(false);
    }
  };

  const handleCreatorWatermarkUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) uploadCreatorWatermarkFile(file);
    e.target.value = '';
  };

  const handleRemoveCreatorWatermarkImage = () => {
    if (creatorWatermarkImageUrl && creatorWatermarkImageUrl.startsWith('/api/watermark/')) {
      fetch(creatorWatermarkImageUrl, { method: 'DELETE' }).catch(() => {});
    }
    setCreatorWatermarkImageFileName('');
    setCreatorWatermarkImageFilePath('');
    setCreatorWatermarkImageUrl('');
  };

  const handleCreatorImageBroken = () => {
    if (isUploadingCreatorWatermark || !creatorWatermarkImageUrl) return;
    setCreatorWatermarkImageFileName('');
    setCreatorWatermarkImageFilePath('');
    setCreatorWatermarkImageUrl('');
  };

  const handleSourceImageBroken = () => {
    if (isFetchingBranding || sourceBrandingBrokenRetryRef.current) return;
    sourceBrandingBrokenRetryRef.current = true;
    if (sourceWatermarkType === 'badge' || sourceWatermarkType === 'image') {
      fetchAndApplyChannelBranding({ targetType: sourceWatermarkType, forceRefresh: true });
    }
  };

  const fetchAndApplyChannelBranding = async (opts?: {
    targetType?: 'image' | 'badge' | 'text';
    forceRefresh?: boolean;
    enableWatermark?: boolean;
    showAlertOnError?: boolean;
  }) => {
    setIsFetchingBranding(true);
    try {
      const force = Boolean(opts?.forceRefresh);
      const hintChannel = force
        ? ''
        : (!isPlaceholderChannelName(channelName) ? channelName : (!isPlaceholderChannelName(detectedChannelName) ? detectedChannelName : ''));
      const rawAv = channelAvatarUrl || detectedAvatarUrl;
      const hintAvatar = force || isPoisonedSourceWatermarkUrl(rawAv) ? '' : rawAv;

      const res = await fetch('/api/fetch-channel-branding', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          url: videoUrl,
          channel_name: hintChannel,
          avatar_url: hintAvatar,
          cookies: getStoredCookies() || undefined,
          force_refresh: force,
        }),
      });
      if (!res.ok) throw new Error('Gagal mengambil branding channel YouTube');
      const data = await res.json();
      const resolvedChannel = !isPlaceholderChannelName(data.channel) ? (data.channel as string) : '';
      const resolvedAvatarUrl = data.avatar_url && !isPoisonedSourceWatermarkUrl(data.avatar_url) ? (data.avatar_url as string) : '';

      if (resolvedChannel) setDetectedChannelName(resolvedChannel);
      if (resolvedAvatarUrl) setDetectedAvatarUrl(resolvedAvatarUrl);
      if (data.avatar?.file_path && !isPoisonedSourceWatermarkUrl(data.avatar.file_path)) {
        setChannelAvatarFilePath(data.avatar.file_path);
      }
      if (data.avatar?.url && !isPoisonedSourceWatermarkUrl(data.avatar.url)) {
        setChannelAvatarUrlCached(data.avatar.url);
      }
      if (data.badge?.file_path && !isPoisonedSourceWatermarkUrl(data.badge.file_path)) {
        setChannelBadgeFilePath(data.badge.file_path);
      }
      if (data.badge?.url && !isPoisonedSourceWatermarkUrl(data.badge.url)) {
        setChannelBadgeUrl(data.badge.url);
      }

      const effectiveType = opts?.targetType ?? sourceWatermarkType;
      if (effectiveType === 'badge' && data.badge?.url && !isPoisonedSourceWatermarkUrl(data.badge.url)) {
        setSourceWatermarkImageUrl(data.badge.url);
        if (data.badge.file_path) setSourceWatermarkImageFilePath(data.badge.file_path);
        if (data.badge.filename) setSourceWatermarkImageFileName(data.badge.filename);
        if (resolvedChannel) setSourceWatermarkText(resolvedChannel);
        if (opts?.targetType === 'badge') setSourceWatermarkType('badge');
      } else if (effectiveType === 'image') {
        const chosenUrl = (data.avatar?.url && !isPoisonedSourceWatermarkUrl(data.avatar.url) ? data.avatar.url : '') || resolvedAvatarUrl;
        if (chosenUrl) setSourceWatermarkImageUrl(chosenUrl);
        if (data.avatar?.file_path && !isPoisonedSourceWatermarkUrl(data.avatar.file_path)) {
          setSourceWatermarkImageFilePath(data.avatar.file_path);
          if (data.avatar.filename) setSourceWatermarkImageFileName(data.avatar.filename);
        } else if (resolvedAvatarUrl) {
          setSourceWatermarkImageFilePath('');
          setSourceWatermarkImageFileName('channel_avatar.png');
        }
        if (resolvedChannel) setSourceWatermarkText(resolvedChannel);
        if (opts?.targetType === 'image') setSourceWatermarkType('image');
      } else if (effectiveType === 'text' && resolvedChannel) {
        const handle = resolvedChannel.trim().startsWith('@') ? resolvedChannel.trim() : `@${resolvedChannel.trim().replace(/\s+/g, '')}`;
        setSourceWatermarkText(handle);
        if (opts?.targetType === 'text') setSourceWatermarkType('text');
      } else if (resolvedChannel && (!sourceWatermarkText || isPlaceholderChannelName(sourceWatermarkText))) {
        setSourceWatermarkText(resolvedChannel);
      }

      if (opts?.enableWatermark) {
        setSourceWatermarkEnabled(true);
      }
      sourceBrandingBrokenRetryRef.current = false;
      return data;
    } catch (err) {
      console.error('Fetch channel branding error:', err);
      if (opts?.showAlertOnError) {
        alert('Gagal mengambil branding channel YouTube.');
      }
      return null;
    } finally {
      setIsFetchingBranding(false);
    }
  };

  // Auto-sync cached channel avatar/pill badge on Studio open, video change, or mode change without resetting user size/position
  useEffect(() => {
    if (!sourceWatermarkEnabled) {
      return;
    }
    if (!isYouTube && !isTwitch && isPlaceholderChannelName(channelName) && isPoisonedSourceWatermarkUrl(channelAvatarUrl)) {
      return;
    }
    const sig = `${videoId || ''}::${channelName || ''}::${channelAvatarUrl || ''}::${sourceWatermarkType}`;
    const needsTextRepair =
      sourceWatermarkType === 'text' &&
      (isPlaceholderChannelName(sourceWatermarkText) || isPlaceholderChannelName(detectedChannelName));
    const needsBadgeRepair =
      sourceWatermarkType === 'badge' &&
      (!sourceWatermarkImageUrl ||
        !sourceWatermarkImageUrl.includes('wm_badge_') ||
        isPoisonedSourceWatermarkUrl(sourceWatermarkImageUrl) ||
        !channelBadgeFilePath ||
        isPlaceholderChannelName(detectedChannelName));
    const needsAvatarRepair =
      sourceWatermarkType === 'image' &&
      (!sourceWatermarkImageUrl ||
        sourceWatermarkImageUrl.includes('wm_badge_') ||
        isPoisonedSourceWatermarkUrl(sourceWatermarkImageUrl) ||
        !channelAvatarFilePath ||
        isPlaceholderChannelName(detectedChannelName));

    if (!needsTextRepair && !needsBadgeRepair && !needsAvatarRepair && lastSyncedBrandingSigRef.current === sig) {
      return;
    }
    lastSyncedBrandingSigRef.current = sig;
    fetchAndApplyChannelBranding({
      targetType: sourceWatermarkType,
      forceRefresh: isPlaceholderChannelName(detectedChannelName) || isPoisonedSourceWatermarkUrl(sourceWatermarkImageUrl),
    });
  }, [videoId, channelName, channelAvatarUrl, sourceWatermarkEnabled, sourceWatermarkType]);

  const handleFetchChannelBranding = () => fetchAndApplyChannelBranding({ forceRefresh: true, showAlertOnError: true });

  const handleApplyChannelLogoWatermark = () =>
    fetchAndApplyChannelBranding({
      targetType: 'image',
      forceRefresh: isPlaceholderChannelName(detectedChannelName) || isPoisonedSourceWatermarkUrl(detectedAvatarUrl),
      enableWatermark: true,
      showAlertOnError: true,
    });

  const handleApplyChannelNameWatermark = async () => {
    const candidate = !isPlaceholderChannelName(detectedChannelName)
      ? detectedChannelName
      : (!isPlaceholderChannelName(channelName) ? channelName : '');
    if (candidate) {
      const clean = candidate.trim();
      const handle = clean.startsWith('@') ? clean : `@${clean.replace(/\s+/g, '')}`;
      setSourceWatermarkText(handle);
      setSourceWatermarkType('text');
      setSourceWatermarkEnabled(true);
      return;
    }
    const data = await fetchAndApplyChannelBranding({ targetType: 'text', forceRefresh: true, enableWatermark: true, showAlertOnError: true });
    if (data && !isPlaceholderChannelName(data.channel)) {
      const clean = String(data.channel).trim();
      const handle = clean.startsWith('@') ? clean : `@${clean.replace(/\s+/g, '')}`;
      setSourceWatermarkText(handle);
    }
    setSourceWatermarkType('text');
    setSourceWatermarkEnabled(true);
  };

  const handleApplyChannelBadgeWatermark = () =>
    fetchAndApplyChannelBranding({
      targetType: 'badge',
      forceRefresh: isPlaceholderChannelName(detectedChannelName) || isPoisonedSourceWatermarkUrl(detectedAvatarUrl),
      enableWatermark: true,
      showAlertOnError: true,
    });

  const handleResetSourceWatermark = () => {
    setSourceWatermarkSize(sourceWatermarkType === 'badge' ? 28 : 20);
    setSourceWatermarkOpacity(100);
    setSourceWatermarkX(50);
    setSourceWatermarkY(8);
    setSourceWatermarkLabelEnabled(DEFAULT_STUDIO_PREFS.sourceWatermarkLabelEnabled);
    setSourceWatermarkLabelText('');
    setSourceWatermarkLabelPosition('top');
    setSourceWatermarkLabelColor(DEFAULT_STUDIO_PREFS.sourceWatermarkLabelColor);
    setSourceWatermarkLabelOutlineWidth(DEFAULT_STUDIO_PREFS.sourceWatermarkLabelOutlineWidth);
    setSourceWatermarkLabelOutlineColor(DEFAULT_STUDIO_PREFS.sourceWatermarkLabelOutlineColor);
  };

  const applySourceWatermarkPreset = (preset: 'tl' | 'tc' | 'tr' | 'c' | 'bl' | 'bc' | 'br') => {
    const halfW = Math.round(sourceWatermarkSize / 2);
    const leftX = Math.max(4, Math.min(50, halfW + 2));
    const rightX = Math.min(96, Math.max(50, 100 - halfW - 2));
    const topY = 8;
    const bottomY = 92;

    switch (preset) {
      case 'tl': setSourceWatermarkX(leftX); setSourceWatermarkY(topY); break;
      case 'tc': setSourceWatermarkX(50); setSourceWatermarkY(topY); break;
      case 'tr': setSourceWatermarkX(rightX); setSourceWatermarkY(topY); break;
      case 'c': setSourceWatermarkX(50); setSourceWatermarkY(50); break;
      case 'bl': setSourceWatermarkX(leftX); setSourceWatermarkY(bottomY); break;
      case 'bc': setSourceWatermarkX(50); setSourceWatermarkY(bottomY); break;
      case 'br': setSourceWatermarkX(rightX); setSourceWatermarkY(bottomY); break;
    }
  };

  const handleResetCreatorWatermark = () => {
    setCreatorWatermarkSize(20);
    setCreatorWatermarkOpacity(100);
    setCreatorWatermarkX(50);
    setCreatorWatermarkY(92);
  };

  const applyCreatorWatermarkPreset = (preset: 'tl' | 'tc' | 'tr' | 'c' | 'bl' | 'bc' | 'br') => {
    const halfW = Math.round(creatorWatermarkSize / 2);
    const leftX = Math.max(4, Math.min(50, halfW + 2));
    const rightX = Math.min(96, Math.max(50, 100 - halfW - 2));
    const topY = 8;
    const bottomY = 92;

    switch (preset) {
      case 'tl': setCreatorWatermarkX(leftX); setCreatorWatermarkY(topY); break;
      case 'tc': setCreatorWatermarkX(50); setCreatorWatermarkY(topY); break;
      case 'tr': setCreatorWatermarkX(rightX); setCreatorWatermarkY(topY); break;
      case 'c': setCreatorWatermarkX(50); setCreatorWatermarkY(50); break;
      case 'bl': setCreatorWatermarkX(leftX); setCreatorWatermarkY(bottomY); break;
      case 'bc': setCreatorWatermarkX(50); setCreatorWatermarkY(bottomY); break;
      case 'br': setCreatorWatermarkX(rightX); setCreatorWatermarkY(bottomY); break;
    }
  };


  const applyLetterCase = (text: string, style: TextCaseOption): string => {
    if (style === 'uppercase') return text.toUpperCase();
    if (style === 'lowercase') return text.toLowerCase();
    return text.toLowerCase().replace(/(?:^|\s|\b)\w/g, c => c.toUpperCase());
  };

  /**
   * Intelligently wraps title across 1, 2, or 3 balanced lines (strictly max 3 lines),
   * preventing orphan single-word lines, matching backend video_engine.wrap_title_smart logic.
   */
  const formatTitleSmart = (
    rawText: string,
    style: TextCaseOption,
    sizePreset: FontSizeOption = titleFontSize,
    mode: 'auto' | '1' | '2' | '3' = titleLinesMode
  ): { formatted: string; lineCount: number } => {
    const raw = rawText.trim();
    if (!raw) return { formatted: '', lineCount: 1 };

    const cased = applyLetterCase(raw, style);
    const maxSingleLen = sizePreset === 'small' ? 24 : sizePreset === 'big' ? 14 : 20;
    return wrapTitleSmart(cased, maxSingleLen, mode);
  };

  /**
   * Safe defaults for each aspect ratio and line count:
   * Guarantees title & subtitle NEVER touch or overlap content boxes.
   */
  /**
   * Snug defaults for each aspect ratio, line count, and streamer preset:
   * Keeps title and subtitle CLOSE to the video content without touching.
   */
  const getDefaultPositions = (
    ratio: AspectRatioOption,
    lines: number,
    preset: StreamerPreset = streamerPreset
  ): { titleY: number; subtitleY: number; subCenterY: number } => {
    if (preset === 'split_top_cam') {
      return {
        titleY: lines >= 3 ? 3.5 : 4.5,
        subtitleY: ratio === '4:3' ? 10.0 : 18.0,
        subCenterY: 50,
      };
    }
    if (ratio === '16:9_landscape') {
      return {
        titleY: lines >= 3 ? 5.5 : lines === 2 ? 6.5 : 8.0,
        subtitleY: 10.0,
        subCenterY: 50,
      };
    }
    if (ratio === '1:1') {
      return {
        titleY: lines >= 3 ? 11.5 : lines === 2 ? 13.5 : 17.0,
        subtitleY: 20.0,
        subCenterY: 50,
      };
    }
    if (ratio === '4:3') {
      return {
        titleY: lines >= 3 ? 17.3 : lines === 2 ? 19.3 : 23.6,
        subtitleY: 25.0,
        subCenterY: 50,
      };
    }
    if (ratio === '16:9') {
      return {
        titleY: lines >= 3 ? 22.6 : lines === 2 ? 24.5 : 28.8,
        subtitleY: 30.0,
        subCenterY: 50,
      };
    }
    // 9:16 Fullscreen
    return {
      titleY: lines >= 3 ? 12.0 : lines === 2 ? 14.5 : 17.0,
      subtitleY: 21.0,
      subCenterY: 50,
    };
  };

  /**
   * Hard limits so slider adjustments cannot physically cross into content boxes.
   */
  const getMaxPositions = (
    ratio: AspectRatioOption,
    lines: number,
    preset: StreamerPreset = streamerPreset
  ) => {
    if (preset === 'split_top_cam') {
      return {
        maxTitleY: 35.0,
        maxSubY: 50.0,
      };
    }
    if (ratio === '16:9_landscape') {
      return {
        maxTitleY: 40.0,
        maxSubY: 50.0,
      };
    }
    if (ratio === '1:1') {
      return {
        maxTitleY: lines >= 4 ? 12.5 : lines === 3 ? 13.5 : lines === 2 ? 15.0 : 18.0,
        maxSubY: 50.0,
      };
    }
    if (ratio === '4:3') {
      return {
        maxTitleY: lines >= 4 ? 19.5 : lines === 3 ? 20.5 : lines === 2 ? 22.0 : 25.0,
        maxSubY: 50.0,
      };
    }
    if (ratio === '16:9') {
      return {
        maxTitleY: lines >= 4 ? 24.5 : lines === 3 ? 25.5 : lines === 2 ? 27.0 : 30.0,
        maxSubY: 50.0,
      };
    }
    return {
      maxTitleY: 45.0,
      maxSubY: 50.0,
    };
  };

  const getCenterBounds = (ratio: AspectRatioOption) => {
    if (ratio === '16:9_landscape') return { min: 20, max: 80 };
    if (ratio === '16:9') return { min: 38, max: 62 };
    if (ratio === '4:3') return { min: 34, max: 66 };
    if (ratio === '1:1') return { min: 28, max: 72 };
    return { min: 25, max: 75 };
  };

  // Preview framing dimensions (adapts dynamically for True Landscape vs Vertical)
  const isLandscape = aspectRatio === '16:9_landscape';
  const phoneWidth = 320;
  const phoneHeight = isLandscape ? 180 : 569;

  const refCanvasWidth = isLandscape ? 1920 : 1080;
  const autoPlatformSourceLabel = isYouTube
    ? t.studio.sourceLabelYoutube
    : isTwitch
      ? t.studio.sourceLabelTwitch
      : '';
  const effectiveSourceLabelText = sourceWatermarkLabelEnabled
    ? (sourceWatermarkLabelText.trim() || autoPlatformSourceLabel)
    : '';
  const canvasLabelFontPx = Math.max(
    22,
    Math.min(96, Math.round(refCanvasWidth * (Math.max(5, sourceWatermarkSize) / 100) * 0.11))
  );
  const previewLabelFontPx = Math.max(7, Number((canvasLabelFontPx * (phoneWidth / refCanvasWidth)).toFixed(1)));
  const previewLabelGapPx = Math.max(2, Math.round(canvasLabelFontPx * 0.25 * (phoneWidth / refCanvasWidth)));

  const currentClipKey = currentPreviewClip ? `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}` : '';
  const currentCustomTitle = currentClipKey ? customClipTitles[currentClipKey] : undefined;

  const baseClipHookTitle = (
    currentCustomTitle !== undefined && currentCustomTitle.trim() !== ''
      ? currentCustomTitle
      : (currentPreviewClip?.title_suggestion || currentPreviewClip?.title || 'YOUR VIRAL HOOK TITLE')
  );

  const livePreviewClipTitle = currentPreviewClip
    ? (currentCustomTitle !== undefined && currentCustomTitle.trim() !== ''
        ? currentCustomTitle.trim()
        : (currentPreviewClip.title_suggestion || currentPreviewClip.title || `Klip #${previewClipIndex + 1}`))
    : '';

  useEffect(() => {
    const measureTitleOverflow = () => {
      const vp = liveTitleViewportRef.current;
      const ms = liveTitleMeasureRef.current;
      if (!vp || !ms) {
        setIsLiveTitleOverflow(false);
        return;
      }
      const textWidth = ms.scrollWidth || ms.getBoundingClientRect().width;
      const boxWidth = vp.clientWidth;
      const overflows = boxWidth > 10 && textWidth > boxWidth + 2;
      setIsLiveTitleOverflow(overflows);
      if (overflows) {
        setLiveTitleMarqueeSec(Math.max(8, Math.round(textWidth / 34)));
      }
    };

    const rafId = requestAnimationFrame(measureTitleOverflow);
    let ro: ResizeObserver | null = null;
    if (typeof ResizeObserver !== 'undefined' && liveTitleViewportRef.current) {
      ro = new ResizeObserver(measureTitleOverflow);
      ro.observe(liveTitleViewportRef.current);
    }
    return () => {
      cancelAnimationFrame(rafId);
      if (ro) ro.disconnect();
    };
  }, [livePreviewClipTitle, layoutMode]);

  const activeTitle = `${titlePrefix}${baseClipHookTitle}${titleSuffix}`;

  const sampleRawTitle = baseClipHookTitle;
  const sampleCleanTitle = `1. ${sampleRawTitle.replace(/[\\/*?:"<>|]/g, '').trim() || 'Kisah Cinta Ibot 13 Tahun Terhalang Agama'}`;

  const { formatted: formattedTitle, lineCount: titleLineCount } = formatTitleSmart(
    activeTitle,
    titleTextCase,
    titleFontSize,
    titleLinesMode
  );

  const { maxTitleY, maxSubY } = getMaxPositions(aspectRatio, titleLineCount, streamerPreset);
  const { min: minCenterY, max: maxCenterY } = getCenterBounds(aspectRatio);

  // Safe clamped values for preview rendering
  const safeTitleY = Math.min(titleYPercent, maxTitleY);
  const safeTitleX = Math.max(15, Math.min(85, titleXPercent));
  const safeSubtitleY = Math.min(subtitleYPercent, maxSubY);
  const safeSubCenterY = Math.max(minCenterY, Math.min(subtitleCenterYPercent, maxCenterY));

  // Determine if title & teaser frame are active
  const isTeaserMode = hookMode === 'teaser_frame';
  const effectiveTeaserDuration = isTeaserMode ? Math.max(1.0, hookTeaserDuration || 5.0) : 0.0;
  const effectiveTransDuration = (isTeaserMode && hookTeaserTransition !== 'cut') ? 0.5 : 0.0;
  const totalIntroDuration = effectiveTeaserDuration + effectiveTransDuration;
  const isTeaserActive = isTeaserMode && previewPhase === 'teaser';
  const isTransitioning = isTeaserActive && teaserElapsed >= effectiveTeaserDuration;

  const totalStudioDuration = (isTeaserMode ? totalIntroDuration : 0) + clipDuration;
  const currentStudioTime = isTeaserMode
    ? (previewPhase === 'teaser' ? teaserElapsed : totalIntroDuration + Math.max(0, currentTime - clipStart))
    : Math.max(0, currentTime - clipStart);

  const elapsedInClip = Math.max(0, currentTime - clipStart);
  const isTitleVisible = titlePosition !== 'none' && hookMode !== 'teaser_frame' && (
    titleDuration === 'entire' ||
    (titleDuration === '5s' && elapsedInClip <= 5.0) ||
    (titleDuration === '10s' && elapsedInClip <= 10.0)
  );

  // Teaser Frame Playback Timer: keeps underlying player frozen at clipStart while teaser runs
  useEffect(() => {
    if (!isPlaying || !isTeaserMode || previewPhase !== 'teaser') {
      return;
    }
    const frozenVidT = Math.max(0, clipStart - directTimeOffsetRef.current);
    if (directVideoRef.current && !directVideoRef.current.paused) {
      directVideoRef.current.pause();
      directVideoRef.current.currentTime = frozenVidT;
    }
    if (ambientVideoRef.current && !ambientVideoRef.current.paused) {
      ambientVideoRef.current.pause();
      ambientVideoRef.current.currentTime = frozenVidT;
    }
    if (previewPlayerRef.current) {
      try {
        if (typeof previewPlayerRef.current.pauseVideo === 'function') {
          previewPlayerRef.current.pauseVideo();
        }
      } catch (e) {}
    }

    let lastTime = performance.now();
    const interval = window.setInterval(() => {
      const now = performance.now();
      const delta = (now - lastTime) / 1000;
      lastTime = now;
      setTeaserElapsed(prev => {
        const next = prev + delta;
        if (next >= totalIntroDuration) {
          window.clearInterval(interval);
          setPreviewPhase('main');
          return totalIntroDuration;
        }
        return next;
      });
    }, 40);

    return () => window.clearInterval(interval);
  }, [isPlaying, isTeaserMode, previewPhase, totalIntroDuration, clipStart]);

  // When teaser finishes, smoothly kick off main video playback from clipStart!
  const prevPreviewPhasePlaybackRef = useRef<'teaser' | 'main'>(previewPhase);
  useEffect(() => {
    const prevPhase = prevPreviewPhasePlaybackRef.current;
    prevPreviewPhasePlaybackRef.current = previewPhase;

    if (isPlaying && isTeaserMode && prevPhase === 'teaser' && previewPhase === 'main') {
      if (directVideoRef.current) {
        seekDirectVideosAbs(clipStart, false);
        playVideoElementSafely(directVideoRef.current, true);
        if (ambientVideoRef.current) {
          ambientVideoRef.current.play().catch(() => {});
        }
        startTracking();
      } else if (previewPlayerRef.current) {
        try {
          transitioningToMainRef.current = true;
          if (typeof previewPlayerRef.current.seekTo === 'function') {
            previewPlayerRef.current.seekTo(clipStart, true);
            previewPlayerRef.current.playVideo();
          } else if (typeof previewPlayerRef.current.seek === 'function') {
            previewPlayerRef.current.seek(clipStart);
            previewPlayerRef.current.play();
          }
          startTracking();
          setTimeout(() => {
            transitioningToMainRef.current = false;
          }, 1500);
        } catch (e) {}
      }
    }
  }, [isPlaying, isTeaserMode, previewPhase, clipStart]);

  const handleResetTitleHorizontal = () => {
    setTitleXPercent(50);
  };

  const handleResetCropX = () => {
    setManualCropX(50);
    setIsManualCropX(false);
  };

  // If user hasn't explicitly customized positions, auto-keep optimal default for ratio & lines
  useEffect(() => {
    if (!isCustomTitleY) {
      const defaults = getDefaultPositions(aspectRatio, titleLineCount, streamerPreset);
      setTitleYPercent(defaults.titleY);
    }
  }, [aspectRatio, titleLineCount, streamerPreset, isCustomTitleY]);

  const handleSelectAspectRatio = (newRatio: AspectRatioOption) => {
    if (newRatio !== aspectRatio) {
      framingConfigByAspectRef.current[aspectRatio] = {
        manualCropX,
        isManualCropX,
        cameraZoom,
        facecamPosition,
        framingMode,
        framingKeyframes,
      };
      const nextCfg = framingConfigByAspectRef.current[newRatio] ?? {
        manualCropX: 50,
        isManualCropX: false,
        cameraZoom: 1.0,
        facecamPosition: 'auto' as FacecamPosition,
        framingMode: 'static' as const,
        framingKeyframes: [],
      };
      setManualCropX(nextCfg.manualCropX);
      setIsManualCropX(nextCfg.isManualCropX);
      setCameraZoom(nextCfg.cameraZoom);
      setFacecamPosition(nextCfg.facecamPosition);
      setFramingMode(nextCfg.framingMode);
      setFramingKeyframes(nextCfg.framingKeyframes);
    }
    setAspectRatio(newRatio);
    const defaults = getDefaultPositions(newRatio, titleLineCount, streamerPreset);
    setTitleYPercent(defaults.titleY);
    setSubtitleYPercent(defaults.subtitleY);
    setSubtitleCenterYPercent(defaults.subCenterY);
    setIsCustomTitleY(false);
  };

  const handleResetTitlePosition = () => {
    const defaults = getDefaultPositions(aspectRatio, titleLineCount, streamerPreset);
    setTitleYPercent(defaults.titleY);
    setIsCustomTitleY(false);
  };

  const handleResetSubtitlePosition = () => {
    const defaults = getDefaultPositions(aspectRatio, titleLineCount, streamerPreset);
    setSubtitleYPercent(defaults.subtitleY);
    setSubtitleCenterYPercent(defaults.subCenterY);
    setSubtitleOffsetSeconds(0.0);
  };

  // Automatically persist studio customization preferences to localStorage
  useEffect(() => {
    const prefs: StudioPreferences = {
      aspectRatio,
      backgroundStyle,
      enableFaceTracking,
      manualCropX,
      isManualCropX,
      streamerPreset,
      facecamPosition,
      titlePosition,
      captionStyle,
      captionFont,
      titleFont,
      fontSize,
      fontSizePx,
      titleFontSize,
      titleFontSizePx,
      textCase,
      titleTextCase,
      subtitlePositionMode,
      titleDuration,
      originalAudioVolume,
      hardwareAccel,
      titleYPercent,
      subtitleYPercent,
      subtitleOffsetSeconds,
      subtitleCenterYPercent,
      isCustomTitleY,
      bgmVolume,
      hookSfxVolume,
      renderMode,
      fileNamePrefix,
      fileNameSuffix,
      titlePrefix,
      titleSuffix,
      wordsPerChunk,
      subtitleBgEnabled,
      subtitleBgColor,
      subtitleBgOpacity,
      subtitleBgMode,
      subtitleWordAnimation,
      subtitleOutlineWidth,
      subtitleOutlineColor,
      titleLinesMode,
      titleBgEnabled,
      titleBgColor,
      titleBgOpacity,
      titleOutlineWidth,
      titleOutlineColor,
      // Source Watermark
      sourceWatermarkEnabled,
      sourceWatermarkType,
      sourceWatermarkSize,
      sourceWatermarkOpacity,
      sourceWatermarkX,
      sourceWatermarkY,
      sourceWatermarkText,
      sourceWatermarkImageUrl,
      sourceWatermarkImageFileName,
      sourceWatermarkImageFilePath,
      sourceWatermarkLabelEnabled,
      sourceWatermarkLabelText,
      sourceWatermarkLabelPosition,
      sourceWatermarkLabelColor,
      sourceWatermarkLabelOutlineWidth,
      sourceWatermarkLabelOutlineColor,
      // Creator Watermark
      creatorWatermarkEnabled,
      creatorWatermarkType,
      creatorWatermarkSize,
      creatorWatermarkOpacity,
      creatorWatermarkX,
      creatorWatermarkY,
      creatorWatermarkText,
      creatorWatermarkImageUrl,
      creatorWatermarkImageFileName,
      creatorWatermarkImageFilePath,
      // Hook Teaser Frame Template
      hookMode,
      hookTeaserDuration,
      hookTeaserTransition,
      hookTeaserFrameTime,
      podcastTopCropX,
      podcastBottomCropX,
      podcastTopZoom,
      podcastBottomZoom,
      cameraZoom,
      podcastMirrorBottom,
      podcastDivider,
      podcastFramingMode,
      podcastKeyframes,
      framingMode,
      framingKeyframes,
      framingByAspect: {
        ...framingConfigByAspectRef.current,
        [aspectRatio]: {
          manualCropX,
          isManualCropX,
          cameraZoom,
          facecamPosition,
          framingMode,
          framingKeyframes,
        },
      },
    };
    framingConfigByAspectRef.current[aspectRatio] = {
      manualCropX,
      isManualCropX,
      cameraZoom,
      facecamPosition,
      framingMode,
      framingKeyframes,
    };
    try {
      localStorage.setItem(STUDIO_PREFS_KEY, JSON.stringify(prefs));
    } catch (e) {
      console.warn('Failed to persist studio preferences to localStorage:', e);
    }
  }, [
    aspectRatio,
    backgroundStyle,
    enableFaceTracking,
    streamerPreset,
    podcastTopCropX,
    podcastBottomCropX,
    podcastTopZoom,
    podcastBottomZoom,
    cameraZoom,
    podcastMirrorBottom,
    podcastDivider,
    podcastFramingMode,
    podcastKeyframes,
    framingMode,
    framingKeyframes,
    facecamPosition,
    titlePosition,
    captionStyle,
    captionFont,
    titleFont,
    fontSize,
    fontSizePx,
    titleFontSize,
    titleFontSizePx,
    textCase,
    titleTextCase,
    subtitlePositionMode,
    titleDuration,
    originalAudioVolume,
    hardwareAccel,
    titleYPercent,
    subtitleYPercent,
    subtitleOffsetSeconds,
    subtitleCenterYPercent,
    isCustomTitleY,
    bgmVolume,
    hookSfxVolume,
    renderMode,
    fileNamePrefix,
    fileNameSuffix,
    titlePrefix,
    titleSuffix,
    wordsPerChunk,
    subtitleBgEnabled,
    subtitleBgColor,
    subtitleBgOpacity,
    subtitleBgMode,
    subtitleWordAnimation,
    subtitleOutlineWidth,
    subtitleOutlineColor,
    titleLinesMode,
    titleBgEnabled,
    titleBgColor,
    titleBgOpacity,
    titleOutlineWidth,
    titleOutlineColor,
    sourceWatermarkEnabled,
    sourceWatermarkType,
    sourceWatermarkSize,
    sourceWatermarkOpacity,
    sourceWatermarkX,
    sourceWatermarkY,
    sourceWatermarkText,
    sourceWatermarkImageUrl,
    sourceWatermarkImageFileName,
    sourceWatermarkImageFilePath,
    sourceWatermarkLabelEnabled,
    sourceWatermarkLabelText,
    sourceWatermarkLabelPosition,
    sourceWatermarkLabelColor,
    sourceWatermarkLabelOutlineWidth,
    sourceWatermarkLabelOutlineColor,
    creatorWatermarkEnabled,
    creatorWatermarkType,
    creatorWatermarkSize,
    creatorWatermarkOpacity,
    creatorWatermarkX,
    creatorWatermarkY,
    creatorWatermarkText,
    creatorWatermarkImageUrl,
    creatorWatermarkImageFileName,
    creatorWatermarkImageFilePath,
    hookMode,
    hookTeaserDuration,
    hookTeaserTransition,
    hookTeaserFrameTime,
  ]);

  const handleResetToDefaults = () => {
    framingConfigByAspectRef.current = {};
    setAspectRatio(DEFAULT_STUDIO_PREFS.aspectRatio);
    setBackgroundStyle(DEFAULT_STUDIO_PREFS.backgroundStyle);
    setEnableFaceTracking(DEFAULT_STUDIO_PREFS.enableFaceTracking);
    setStreamerPreset(DEFAULT_STUDIO_PREFS.streamerPreset);
    setFacecamPosition(DEFAULT_STUDIO_PREFS.facecamPosition);
    setCameraZoom(DEFAULT_STUDIO_PREFS.cameraZoom);
    setFramingMode(DEFAULT_STUDIO_PREFS.framingMode);
    setFramingKeyframes([]);
    setTitlePosition(DEFAULT_STUDIO_PREFS.titlePosition);
    setCaptionStyle(DEFAULT_STUDIO_PREFS.captionStyle);
    setLastActiveCaptionStyle(DEFAULT_STUDIO_PREFS.captionStyle);
    setCaptionFont(DEFAULT_STUDIO_PREFS.captionFont);
    setTitleFont(DEFAULT_STUDIO_PREFS.titleFont);
    setFontSize(DEFAULT_STUDIO_PREFS.fontSize);
    setFontSizePx(DEFAULT_STUDIO_PREFS.fontSizePx);
    setTitleFontSize(DEFAULT_STUDIO_PREFS.titleFontSize);
    setTitleFontSizePx(DEFAULT_STUDIO_PREFS.titleFontSizePx);
    setTextCase(DEFAULT_STUDIO_PREFS.textCase);
    setTitleTextCase(DEFAULT_STUDIO_PREFS.titleTextCase);
    setSubtitlePositionMode(DEFAULT_STUDIO_PREFS.subtitlePositionMode);
    setTitleDuration(DEFAULT_STUDIO_PREFS.titleDuration);
    setHookMode(DEFAULT_STUDIO_PREFS.hookMode);
    setHookTeaserDuration(DEFAULT_STUDIO_PREFS.hookTeaserDuration);
    setHookTeaserTransition(DEFAULT_STUDIO_PREFS.hookTeaserTransition);
    setHookTeaserFrameTime(DEFAULT_STUDIO_PREFS.hookTeaserFrameTime);
    setOriginalAudioVolume(DEFAULT_STUDIO_PREFS.originalAudioVolume);
    setHardwareAccel(DEFAULT_STUDIO_PREFS.hardwareAccel);
    setTitleYPercent(DEFAULT_STUDIO_PREFS.titleYPercent);
    setTitleXPercent(DEFAULT_STUDIO_PREFS.titleXPercent);
    setManualCropX(DEFAULT_STUDIO_PREFS.manualCropX);
    setIsManualCropX(DEFAULT_STUDIO_PREFS.isManualCropX);
    setSubtitleYPercent(DEFAULT_STUDIO_PREFS.subtitleYPercent);
    setSubtitleCenterYPercent(DEFAULT_STUDIO_PREFS.subtitleCenterYPercent);
    setSubtitleOffsetSeconds(DEFAULT_STUDIO_PREFS.subtitleOffsetSeconds);
    setIsCustomTitleY(DEFAULT_STUDIO_PREFS.isCustomTitleY);
    setBgmVolume(DEFAULT_STUDIO_PREFS.bgmVolume);
    setHookSfxVolume(DEFAULT_STUDIO_PREFS.hookSfxVolume);
    setRenderMode(DEFAULT_STUDIO_PREFS.renderMode);
    setFileNamePrefix(DEFAULT_STUDIO_PREFS.fileNamePrefix);
    setFileNameSuffix(DEFAULT_STUDIO_PREFS.fileNameSuffix);
    setTitlePrefix(DEFAULT_STUDIO_PREFS.titlePrefix);
    setTitleSuffix(DEFAULT_STUDIO_PREFS.titleSuffix);
    setWordsPerChunk(DEFAULT_STUDIO_PREFS.wordsPerChunk);
    setSubtitleBgEnabled(DEFAULT_STUDIO_PREFS.subtitleBgEnabled);
    setSubtitleBgColor(DEFAULT_STUDIO_PREFS.subtitleBgColor);
    setSubtitleBgOpacity(DEFAULT_STUDIO_PREFS.subtitleBgOpacity);
    setSubtitleBgMode(DEFAULT_STUDIO_PREFS.subtitleBgMode);
    setSubtitleWordAnimation(DEFAULT_STUDIO_PREFS.subtitleWordAnimation);
    setSubtitleOutlineWidth(DEFAULT_STUDIO_PREFS.subtitleOutlineWidth);
    setSubtitleOutlineColor(DEFAULT_STUDIO_PREFS.subtitleOutlineColor);
    setTitleLinesMode(DEFAULT_STUDIO_PREFS.titleLinesMode);
    setTitleBgEnabled(DEFAULT_STUDIO_PREFS.titleBgEnabled);
    setTitleBgColor(DEFAULT_STUDIO_PREFS.titleBgColor);
    setTitleBgOpacity(DEFAULT_STUDIO_PREFS.titleBgOpacity);
    setTitleOutlineWidth(DEFAULT_STUDIO_PREFS.titleOutlineWidth);
    setTitleOutlineColor(DEFAULT_STUDIO_PREFS.titleOutlineColor);
    setPodcastTopCropX(DEFAULT_STUDIO_PREFS.podcastTopCropX);
    setPodcastBottomCropX(DEFAULT_STUDIO_PREFS.podcastBottomCropX);
    setPodcastTopZoom(DEFAULT_STUDIO_PREFS.podcastTopZoom);
    setPodcastBottomZoom(DEFAULT_STUDIO_PREFS.podcastBottomZoom);
    setCameraZoom(DEFAULT_STUDIO_PREFS.cameraZoom);
    setPodcastMirrorBottom(DEFAULT_STUDIO_PREFS.podcastMirrorBottom);
    setPodcastDivider(DEFAULT_STUDIO_PREFS.podcastDivider);
    setPodcastFramingMode(DEFAULT_STUDIO_PREFS.podcastFramingMode);
    setPodcastKeyframes(DEFAULT_STUDIO_PREFS.podcastKeyframes);
    setFramingMode(DEFAULT_STUDIO_PREFS.framingMode);
    setFramingKeyframes(DEFAULT_STUDIO_PREFS.framingKeyframes);
    handleResetTitlePosition();
    handleResetSubtitlePosition();
    try {
      localStorage.removeItem(STUDIO_PREFS_KEY);
    } catch (e) {
      console.warn('Failed to clear studio preferences from localStorage:', e);
    }
  };

  const handleToggleFilmstripClip = (clip: ViralClip, e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    const isSelected = selectedClips.some(c => c.start_time === clip.start_time && c.end_time === clip.end_time);
    let next: ViralClip[];
    if (isSelected) {
      next = selectedClips.filter(c => !(c.start_time === clip.start_time && c.end_time === clip.end_time));
    } else {
      next = [...selectedClips, clip];
    }
    setSelectedClips(next);
    if (onToggleMarkClip) {
      onToggleMarkClip(clip);
    }
  };

  const handleFilmstripSelectAll = () => {
    if (selectedClips.length === allClips.length) {
      setSelectedClips([]);
      if (onToggleAllClips) onToggleAllClips(false);
    } else {
      setSelectedClips([...allClips]);
      if (onToggleAllClips) onToggleAllClips(true);
    }
  };

  const handleClearClipSelection = () => {
    setSelectedClips([]);
    if (onToggleAllClips) onToggleAllClips(false);
  };

  const renderReelSelectionControls = (compact = false) => {
    const allSelected = allClips.length > 0 && selectedClips.length === allClips.length;
    const hasSelection = selectedClips.length > 0;
    const btnStyle = compact ? { fontSize: '0.68rem', padding: '0.2rem 0.5rem' } : undefined;
    return (
      <>
        <button
          type="button"
          className={`filmstrip-dock-select-all-btn ${allSelected ? 'all-selected' : ''}`}
          onClick={handleFilmstripSelectAll}
          style={btnStyle}
          title={
            allSelected
              ? `${t.studio.reelClearSelection} (${selectedClips.length})`
              : `${t.studio.reelSelectAll} (${allClips.length})`
          }
        >
          {allSelected
            ? `✓ ${t.studio.reelSelectAll} (${allClips.length})`
            : `${t.studio.reelSelectAll} (${allClips.length})`}
        </button>
        {hasSelection && (
          <button
            type="button"
            className="filmstrip-dock-clear-btn"
            onClick={handleClearClipSelection}
            style={btnStyle}
            title={`${t.studio.reelClearSelection} (${selectedClips.length})`}
          >
            ✕ {t.studio.reelClearSelection} ({selectedClips.length})
          </button>
        )}
      </>
    );
  };

  const handleLaunch = () => {
    const clipsToRender = selectedClips.length > 0
      ? selectedClips
      : (currentPreviewClip ? [currentPreviewClip] : []);

    if (clipsToRender.length === 0) return;
    setDismissedBatchId(null);

    const enrichedSelectedClips = clipsToRender.map(c => {
      const key = `${c.start_time}_${c.end_time}`;
      const origIdx = allClips.findIndex(
        (ac) => ac.start_time === c.start_time && ac.end_time === c.end_time && ac.title === c.title
      );
      const clipNumber = c.clip_number ?? (origIdx >= 0 ? origIdx + 1 : undefined);
      const custom = customClipTitles[key];
      const effectiveTitle = (custom !== undefined && custom.trim()) ? custom.trim() : (c.title_suggestion || c.title);
      const { formatted } = formatTitleSmart(effectiveTitle, titleTextCase, titleFontSize, titleLinesMode);
      const clipChunks = customClipSubtitles[key] || buildCaptionChunksForClip(transcript, c.start_time, c.end_time, c.transcript);
      return {
        ...c,
        clip_number: clipNumber,
        title: effectiveTitle,
        title_suggestion: effectiveTitle,
        custom_title: effectiveTitle,
        formatted_title: formatted,
        custom_caption_chunks: clipChunks,
      };
    });

    onStartRender({
      aspectRatio,
      backgroundStyle,
      enableFaceTracking,
      streamerPreset,
      facecamPosition,
      titleText: enrichedSelectedClips.length === 1 ? formattedTitle : undefined,
      titlePrefix,
      titleSuffix,
      fileNamePrefix,
      fileNameSuffix,
      titlePosition,
      titleDuration,
      titleFont,
      titleFontSize,
      titleFontSizePx,
      titleTextCase,
      subtitlesEnabled: captionStyle !== 'none',
      captionStyle,
      captionFont,
      fontSize,
      fontSizePx,
      textCase,
      titleYPercent: safeTitleY,
      titleXPercent: safeTitleX,
      cropXPercent: isManualCropX ? manualCropX : undefined,
      cameraZoom: aspectRatio !== '9:16_split' ? cameraZoom : undefined,
      podcastTopCropX: aspectRatio === '9:16_split' ? podcastTopCropX : undefined,
      podcastBottomCropX: aspectRatio === '9:16_split' ? podcastBottomCropX : undefined,
      podcastTopZoom: aspectRatio === '9:16_split' ? podcastTopZoom : undefined,
      podcastBottomZoom: aspectRatio === '9:16_split' ? podcastBottomZoom : undefined,
      podcastMirrorBottom: aspectRatio === '9:16_split' ? podcastMirrorBottom : false,
      podcastDivider: (aspectRatio === '9:16_split' || aspectRatio === '9:16_adaptive') ? podcastDivider : true,
      podcastFramingMode: aspectRatio === '9:16_split' ? podcastFramingMode : 'static',
      podcastKeyframes: (aspectRatio === '9:16_split' && podcastFramingMode === 'keyframe') ? podcastKeyframes : undefined,
      framingMode: isPortraitTrackRatio ? framingMode : 'static',
      framingKeyframes: (isPortraitTrackRatio && framingMode === 'keyframe') ? framingKeyframes : undefined,
      subtitleYPercent: safeSubtitleY,
      subtitleOffsetSeconds,
      subtitlePositionMode,
      subtitleCenterYPercent: safeSubCenterY,
      wordsPerChunk,
      subtitleBgEnabled,
      subtitleBgColor,
      subtitleBgOpacity,
      subtitleBgMode,
      subtitleWordAnimation,
      subtitleOutlineWidth,
      subtitleOutlineColor,
      titleLinesMode,
      titleBgEnabled,
      titleBgColor,
      titleBgOpacity,
      titleOutlineWidth,
      titleOutlineColor,
      createZip,
      selectedClips: enrichedSelectedClips,
      // Background Music
      bgmEnabled: !!bgmFilePath,
      bgmFilePath,
      bgmFileName,
      bgmVolume,
      bgmStartOffset,
      // Hook SFX
      hookSfxEnabled: !!hookSfxFilePath,
      hookSfxFilePath,
      hookSfxFileName,
      hookSfxVolume,
      // Hook Teaser Frame Template
      hookMode,
      hook_mode: hookMode,
      hookTeaserDuration,
      hook_teaser_duration: hookTeaserDuration,
      hookTeaserTransition,
      hook_teaser_transition: hookTeaserTransition,
      hookTeaserFrameTime,
      hook_teaser_frame_time: hookTeaserFrameTime,
      hookTeaserCustomImage,
      hook_teaser_custom_image: hookTeaserCustomImage,
      // Watermark (Legacy fallback)
      watermarkEnabled: sourceWatermarkEnabled || creatorWatermarkEnabled,
      watermarkType: creatorWatermarkEnabled ? creatorWatermarkType : (sourceWatermarkType === 'badge' ? 'image' : sourceWatermarkType),
      watermarkFilePath: creatorWatermarkImageFilePath || sourceWatermarkImageFilePath,
      watermarkUrl: creatorWatermarkImageUrl || sourceWatermarkImageUrl,
      watermarkText: creatorWatermarkText || sourceWatermarkText,
      watermarkSize: creatorWatermarkSize || sourceWatermarkSize,
      watermarkOpacity: creatorWatermarkOpacity || sourceWatermarkOpacity,
      watermarkX: creatorWatermarkX,
      watermarkY: creatorWatermarkY,
      // Source Channel Watermark
      sourceWatermarkEnabled,
      sourceWatermarkType,
      sourceWatermarkFilePath: sourceWatermarkImageFilePath || (sourceWatermarkType === 'badge' ? channelBadgeFilePath : (sourceWatermarkType === 'image' ? channelAvatarFilePath : '')),
      sourceWatermarkUrl: sourceWatermarkImageUrl || (sourceWatermarkType === 'badge' ? channelBadgeUrl : (sourceWatermarkType === 'image' ? detectedAvatarUrl : '')),
      sourceWatermarkText: sourceWatermarkText,
      sourceWatermarkSize: sourceWatermarkSize,
      sourceWatermarkOpacity: sourceWatermarkOpacity,
      sourceWatermarkX: sourceWatermarkX,
      sourceWatermarkY: sourceWatermarkY,
      sourceWatermarkLabelEnabled: Boolean(effectiveSourceLabelText),
      sourceWatermarkLabelText: effectiveSourceLabelText,
      sourceWatermarkLabelPosition,
      sourceWatermarkLabelColor,
      sourceWatermarkLabelOutlineWidth,
      sourceWatermarkLabelOutlineColor,
      // Creator Watermark
      creatorWatermarkEnabled,
      creatorWatermarkType,
      creatorWatermarkFilePath: creatorWatermarkImageFilePath,
      creatorWatermarkUrl: creatorWatermarkImageUrl,
      creatorWatermarkText: creatorWatermarkText,
      creatorWatermarkSize: creatorWatermarkSize,
      creatorWatermarkOpacity: creatorWatermarkOpacity,
      creatorWatermarkX: creatorWatermarkX,
      creatorWatermarkY: creatorWatermarkY,
      // Original Voice Audio Boost
      originalAudioVolume,
      // Hardware Acceleration / Video Encoder
      hardwareAccel: (aspectRatio === '9:16_split' || aspectRatio === '9:16_adaptive') && (hardwareAccel === 'browser_wasm' || hardwareAccel === 'client_gpu') ? 'auto' : hardwareAccel,
      renderEngine: (isMobileDevice() || aspectRatio === '9:16_split' || aspectRatio === '9:16_adaptive') ? 'server' : ((hardwareAccel === 'browser_wasm' || hardwareAccel === 'client_gpu') ? 'client' : 'server'),
      // Multi-Segment Merged Highlight Video
      renderMode,
      compilationTitle: compilationTitle.trim() || undefined,
    });
  };

  const resolveReelCardMeta = (clip: ViralClip, idx: number) => {
    const clipKey = `${clip.start_time}_${clip.end_time}`;
    const isSelected = selectedClips.some(c => c.start_time === clip.start_time && c.end_time === clip.end_time);
    const isActivePreview = previewClipIndex === idx;
    const customTitle = customClipTitles[clipKey];
    const displayTitle = (customTitle !== undefined && customTitle.trim())
      ? customTitle.trim()
      : (clip.title_suggestion || clip.title || `Klip #${idx + 1}`);
    const durationSec = Math.round(clip.end_time - clip.start_time);
    const score = typeof clip.virality_score === 'number' ? clip.virality_score : 90;
    const isTeaserRule = hookMode === 'teaser_frame';
    const frameSec = computeClipFrameTimestamp(clip, hookMode, hookTeaserFrameTime);
    const isPrewarmReady = Boolean(videoId && isClipFrameReady(videoId, frameSec));
    const ytFallbackThumb =
      videoId && !videoId.startsWith('upload_') && !videoId.startsWith('gdrive_') && !videoId.startsWith('twitch_')
        ? `https://img.youtube.com/vi/${videoId}/hqdefault.jpg`
        : undefined;
    const thumbUrl =
      isTeaserRule && hookTeaserCustomImageUrl
        ? hookTeaserCustomImageUrl
        : isPrewarmReady && videoId
        ? getClipFrameUrl(videoId, frameSec)
        : ytFallbackThumb;
    const teaserDisplayTitle = (isTeaserRule && titlePosition !== 'none')
      ? formatTitleSmart(displayTitle, titleTextCase, titleFontSize, titleLinesMode).formatted
      : '';

    return {
      clipKey,
      isSelected,
      isActivePreview,
      displayTitle,
      durationSec,
      score,
      isTeaserRule,
      ytFallbackThumb,
      thumbUrl,
      teaserDisplayTitle,
    };
  };

  const renderHorizontalFilmstrip = (extraClass = '') => {
    if (!allClips || allClips.length === 0) return null;
    return (
      <div className={`studio-filmstrip-full-dock ${extraClass}`.trim()} data-frame-ver={frameCacheVersion}>
        <div className="filmstrip-dock-header">
          <div className="filmstrip-dock-title-group">
            <span className="filmstrip-dock-badge">🎞️ REEL TIMELINE KLIP</span>
            <span className="filmstrip-dock-count-pill">{allClips.length} Klip Siap</span>
            <span className="filmstrip-dock-hint">
              💡 Klik kartu klip untuk beralih Live Preview otomatis • Centang kotak untuk Batch Render
            </span>
          </div>

          <div className="filmstrip-dock-nav-actions">
            <div className="filmstrip-scroll-controls" title="Gulir Daftar Klip">
              <button
                type="button"
                className="filmstrip-nav-arrow-btn"
                onClick={handleScrollFilmstripLeft}
                title="Gulir ke Kiri"
              >
                ◀
              </button>
              <button
                type="button"
                className="filmstrip-nav-arrow-btn"
                onClick={handleScrollFilmstripRight}
                title="Gulir ke Kanan"
              >
                ▶
              </button>
            </div>

            <div className="filmstrip-dock-divider" />

            {renderReelSelectionControls(false)}

            <span className="filmstrip-dock-selected-badge">
              {selectedClips.length > 0 ? `${selectedClips.length} klip dipilih` : '0 dipilih'}
            </span>
          </div>
        </div>

        <div className="filmstrip-dock-track" ref={filmstripTrackRef}>
          {allClips.map((clip, idx) => {
            const {
              clipKey,
              isSelected,
              isActivePreview,
              displayTitle,
              durationSec,
              score,
              isTeaserRule,
              ytFallbackThumb,
              thumbUrl,
              teaserDisplayTitle,
            } = resolveReelCardMeta(clip, idx);

            return (
              <div
                key={clipKey}
                className={`filmstrip-dock-card ${isActivePreview ? 'is-live-preview' : ''} ${isSelected ? 'is-batch-selected' : ''}`}
                onClick={() => {
                  allowPlaybackRef.current = false;
                  setPreviewClipIndex(idx);
                  setIsPlaying(false);
                  onPreviewClipChange?.(clip);
                }}
                title={`Klik untuk Preview Klip #${idx + 1}`}
              >
                <div className={`filmstrip-card-thumb-wrap ${isTeaserRule ? 'is-teaser-thumb' : ''}`}>
                  {thumbUrl ? (
                    <img
                      src={thumbUrl}
                      alt={displayTitle}
                      className="filmstrip-card-thumb-img"
                      loading="lazy"
                      onError={(e) => {
                        if (ytFallbackThumb && e.currentTarget.src !== ytFallbackThumb) {
                          e.currentTarget.src = ytFallbackThumb;
                        }
                      }}
                    />
                  ) : (
                    <div className="filmstrip-card-thumb-fallback">
                      🎬
                    </div>
                  )}

                  {isTeaserRule && teaserDisplayTitle && (
                    <div className="filmstrip-teaser-thumb-overlay">
                      <span className="filmstrip-teaser-thumb-title">{teaserDisplayTitle}</span>
                    </div>
                  )}

                  {/* Batch Selection Checkbox */}
                  <label
                    className="filmstrip-card-checkbox-label"
                    onClick={(e) => handleToggleFilmstripClip(clip, e)}
                    title={isSelected ? "Batal pilih klip ini untuk batch" : "Pilih klip ini untuk batch render"}
                  >
                    <input
                      type="checkbox"
                      className="filmstrip-card-checkbox"
                      checked={isSelected}
                      onChange={() => {}}
                    />
                  </label>

                  {/* Virality Score Badge */}
                  <span className={`filmstrip-score-badge ${score >= 90 ? 'score-high' : score >= 80 ? 'score-mid' : 'score-low'}`}>
                    🔥 {score}%
                  </span>

                  {/* Live Preview or Teaser Indicator */}
                  {isActivePreview ? (
                    <span className="filmstrip-live-pill">
                      ▶ LIVE PREVIEW
                    </span>
                  ) : isTeaserRule ? (
                    <span className="filmstrip-teaser-mini-badge">
                      TEASER
                    </span>
                  ) : null}

                  {/* Duration Badge */}
                  <span className="filmstrip-duration-pill">
                    {durationSec}s
                  </span>
                </div>

                <div className="filmstrip-card-content">
                  <div className="filmstrip-card-meta-row">
                    <span className="filmstrip-card-idx">#{idx + 1}</span>
                    <span className="filmstrip-card-timestamp">
                      {Math.floor(clip.start_time / 60)}:{(clip.start_time % 60).toFixed(0).padStart(2, '0')} - {Math.floor(clip.end_time / 60)}:{(clip.end_time % 60).toFixed(0).padStart(2, '0')}
                    </span>
                  </div>
                  <span className="filmstrip-card-title" title={displayTitle}>
                    {displayTitle}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  const renderVerticalFilmstrip = () => {
    if (!allClips || allClips.length === 0) return null;
    return (
      <div className="studio-vertical-clips-pane" data-frame-ver={frameCacheVersion}>
        <div className="vertical-clips-header">
          <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.35rem', flexWrap: 'wrap' }}>
            <span className="filmstrip-dock-badge" style={{ fontSize: '0.7rem', padding: '0.22rem 0.55rem' }}>
              🎞️ REEL TIMELINE
            </span>
            <span className="filmstrip-dock-count-pill" style={{ fontSize: '0.68rem', padding: '0.16rem 0.48rem' }}>
              {allClips.length} Klip
            </span>
          </div>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: '0.3rem', marginTop: '0.1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.25rem', flexWrap: 'wrap' }}>
              {renderReelSelectionControls(true)}
            </div>
            <span className="filmstrip-dock-selected-badge" style={{ fontSize: '0.68rem', padding: '0.16rem 0.45rem' }}>
              {selectedClips.length > 0 ? `${selectedClips.length} dipilih` : '0 dipilih'}
            </span>
          </div>
        </div>

        <div className="filmstrip-vertical-track">
          {allClips.map((clip, idx) => {
            const {
              clipKey,
              isSelected,
              isActivePreview,
              displayTitle,
              durationSec,
              score,
              isTeaserRule,
              ytFallbackThumb,
              thumbUrl,
            } = resolveReelCardMeta(clip, idx);

            return (
              <div
                key={clipKey}
                className={`filmstrip-vertical-card ${isActivePreview ? 'is-live-preview' : ''} ${isSelected ? 'is-batch-selected' : ''}`}
                onClick={() => {
                  allowPlaybackRef.current = false;
                  setPreviewClipIndex(idx);
                  setIsPlaying(false);
                  onPreviewClipChange?.(clip);
                }}
                title={`Klik untuk Preview Klip #${idx + 1}`}
              >
                <div className={`filmstrip-vcard-thumb-wrap ${isTeaserRule ? 'is-teaser-thumb' : ''}`}>
                  {thumbUrl ? (
                    <img
                      src={thumbUrl}
                      alt={displayTitle}
                      className="filmstrip-vcard-thumb-img"
                      loading="lazy"
                      onError={(e) => {
                        if (ytFallbackThumb && e.currentTarget.src !== ytFallbackThumb) {
                          e.currentTarget.src = ytFallbackThumb;
                        }
                      }}
                    />
                  ) : (
                    <div className="filmstrip-card-thumb-fallback" style={{ fontSize: '1rem' }}>🎬</div>
                  )}
                  {isActivePreview ? (
                    <span className="filmstrip-vcard-live-badge">▶ LIVE</span>
                  ) : isTeaserRule ? (
                    <span className="filmstrip-vcard-teaser-badge">TEASER</span>
                  ) : null}
                  <span className="filmstrip-vcard-dur">{durationSec}s</span>
                </div>
                <div className="filmstrip-vcard-body">
                  <div className="filmstrip-vcard-meta">
                    <span className="filmstrip-vcard-badge">#{idx + 1}</span>
                    <span className={`filmstrip-score-badge filmstrip-vcard-score ${score >= 90 ? 'score-high' : score >= 80 ? 'score-mid' : 'score-low'}`}>
                      {score}%
                    </span>
                    <div
                      role="checkbox"
                      aria-checked={isSelected}
                      tabIndex={0}
                      className="filmstrip-vcard-checkbox-label"
                      onClick={(e) => handleToggleFilmstripClip(clip, e)}
                      onKeyDown={(e) => {
                        if (e.key === ' ' || e.key === 'Enter') {
                          handleToggleFilmstripClip(clip, e as unknown as React.MouseEvent);
                        }
                      }}
                      title={isSelected ? "Batal pilih untuk batch" : "Pilih untuk batch"}
                    >
                      <input
                        type="checkbox"
                        checked={isSelected}
                        readOnly
                        tabIndex={-1}
                        style={{ pointerEvents: 'none' }}
                      />
                    </div>
                  </div>
                  <div className="filmstrip-vcard-timestamp">
                    {Math.floor(clip.start_time / 60)}:{(clip.start_time % 60).toFixed(0).padStart(2, '0')} - {Math.floor(clip.end_time / 60)}:{(clip.end_time % 60).toFixed(0).padStart(2, '0')}
                  </div>
                  <div className="filmstrip-vcard-title" title={displayTitle}>
                    {displayTitle}
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    );
  };

  const plannedRenderClips = selectedClips.length > 0
    ? selectedClips
    : (currentPreviewClip ? [currentPreviewClip] : []);
  const plannedDurationSec = Math.round(
    plannedRenderClips.reduce((sum, clip) => sum + Math.max(0, clip.end_time - clip.start_time), 0)
  );
  const renderResolutionLabel =
    aspectRatio === '16:9' || aspectRatio === '16:9_landscape' || aspectRatio === '4:3'
      ? '1920×1080 MP4'
      : aspectRatio === '1:1'
      ? '1080×1080 MP4'
      : '1080×1920 MP4';
  const renderEncoderLabel =
    hardwareAccel === 'client_gpu'
      ? 'Browser Client GPU'
      : hardwareAccel === 'browser_wasm'
      ? 'Browser WASM'
      : hardwareAccel === 'nvenc'
      ? 'NVIDIA NVENC'
      : hardwareAccel === 'amf'
      ? 'AMD AMF'
      : hardwareAccel === 'qsv'
      ? 'Intel QuickSync'
      : hardwareAccel === 'cpu'
      ? 'CPU libx264'
      : hardwareInfo?.gpu_name
      ? hardwareInfo.gpu_name
      : hardwareInfo?.recommended
      ? `Auto (${hardwareInfo.recommended.toUpperCase()})`
      : 'Auto GPU/CPU';

  return (
    <section id="clip-studio-section" className="clip-studio-page-section glass-panel">
      {/* Fancy Glowing Section Header */}
      <div className="studio-section-header">
        <div className="studio-header-left">
          <div>
            <div className="studio-title-badge-row">
              <h2 className="studio-main-heading" style={{ fontSize: '1.4rem', fontFamily: 'var(--font-mono)', fontWeight: 800 }}>
                <span style={{ color: 'var(--module-accent-violet, #7c3aed)' }}>&gt;_</span> {t.studio.heading}
              </h2>
            </div>
            <p className="studio-subtext">
              {t.studio.subtext}
            </p>
          </div>
        </div>

        <div className="studio-header-actions" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
          {/* Studio Layout Mode Switcher */}
          <div className="studio-layout-switcher" title="Pilih tata letak studio workspace yang paling nyaman">
            <span className="layout-switcher-label">
              <span>📐 Layout:</span>
            </span>
            <button
              type="button"
              className={`layout-switcher-btn ${layoutMode === 'classic' ? 'is-active' : ''}`}
              onClick={() => handleSelectLayoutMode('classic')}
              title="Klasik: Layout standar asli (vertikal formulir)"
            >
              <span>📋 Klasik</span>
            </button>
            <button
              type="button"
              className={`layout-switcher-btn ${layoutMode === 'docked_bottom' ? 'is-active' : ''}`}
              onClick={() => handleSelectLayoutMode('docked_bottom')}
              title="Docked Bawah: CapCut / Premiere style, timeline klip selalu menempel di bawah layar"
            >
              <span>🎬 Docked Bawah</span>
            </button>
            <button
              type="button"
              className={`layout-switcher-btn ${layoutMode === 'three_columns' ? 'is-active' : ''}`}
              onClick={() => handleSelectLayoutMode('three_columns')}
              title="3-Kolom: Opus Clip style, daftar klip vertikal di kiri untuk akses cepat tanpa scroll halaman"
            >
              <span>🗂️ 3-Kolom</span>
            </button>
            <button
              type="button"
              className={`layout-switcher-btn ${layoutMode === 'timeline_top' ? 'is-active' : ''}`}
              onClick={() => handleSelectLayoutMode('timeline_top')}
              title="Timeline Atas: Reel timeline klip berada di paling atas sebelum pengaturan"
            >
              <span>⚡ Timeline Atas</span>
            </button>
          </div>

          <button
            type="button"
            onClick={() => setShowResetDefaultsModal(true)}
            className="studio-reset-defaults-btn"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: '0.45rem',
              padding: '0.45rem 0.95rem',
              borderRadius: '8px',
              fontSize: '0.78rem',
              fontWeight: 700,
              fontFamily: 'var(--font-sans)',
              background: 'var(--bg-item, #ffffff)',
              border: '1.5px solid var(--border-color, #cbd5e1)',
              color: 'var(--text-secondary, #475569)',
              boxShadow: '0 1px 3px rgba(0, 0, 0, 0.05)',
              cursor: 'pointer',
              transition: 'all 0.2s ease',
            }}
            onMouseEnter={e => {
              e.currentTarget.style.color = 'var(--badge-danger-text, #dc2626)';
              e.currentTarget.style.borderColor = 'var(--badge-danger-border, #fca5a5)';
              e.currentTarget.style.background = 'var(--badge-danger-bg, #fef2f2)';
            }}
            onMouseLeave={e => {
              e.currentTarget.style.color = 'var(--text-secondary, #475569)';
              e.currentTarget.style.borderColor = 'var(--border-color, #cbd5e1)';
              e.currentTarget.style.background = 'var(--bg-item, #ffffff)';
            }}
            title={t.studio.resetToDefaultsTooltip || 'Reset all settings to default values'}
          >
            <RotateCcw size={13} />
            <span>{t.studio.resetToDefaults || 'RESET TO DEFAULTS'}</span>
          </button>
        </div>
      </div>

      {/* Top Bar Timeline Mode */}
      {layoutMode === 'timeline_top' && renderHorizontalFilmstrip('is-top-bar')}

      {/* Main Studio Grid: Controls (Left) + Real Image Live Preview (Right) */}
      <div className={`studio-workspace-grid mode-${layoutMode.replace('_', '-')}`}>
        {/* If 3-column mode, render vertical filmstrip as Column 1 */}
        {layoutMode === 'three_columns' && renderVerticalFilmstrip()}

        {/* Left/Center Column: Interactive Controls */}
        <div className="studio-controls-pane">
          {/* Categorized Settings Tabs Navigation (1-Row Strip across all layouts) */}
          <div className="studio-tabs-nav-bar is-compact-row" style={{
            display: 'flex',
            alignItems: 'center',
            flexWrap: 'wrap',
            gap: '0.45rem',
            padding: '0.6rem',
            background: 'var(--bg-module, #e8eef6)',
            border: '1.5px solid var(--module-border, #bcc8d7)',
            borderRadius: '12px',
            marginBottom: '1.15rem',
            position: 'sticky',
            top: '0',
            zIndex: 10,
            backdropFilter: 'blur(8px)',
            boxShadow: '0 4px 14px -2px rgba(0, 0, 0, 0.05)',
          }}>
            {[
              { id: 'layout', label: 'Layout', fullLabel: 'Canvas & Layout', icon: '📐' },
              { id: 'subtitles', label: 'Subtitle', fullLabel: 'Subtitles', icon: '💬' },
              { id: 'title', label: 'Hook', fullLabel: 'Title / Hook', icon: '🎯' },
              { id: 'branding', label: 'Mark', fullLabel: 'Watermark', icon: '🏷️' },
              { id: 'audio', label: 'Audio', fullLabel: 'Audio & Musik', icon: '🎵' },
              { id: 'export', label: 'Export', fullLabel: 'Export & Render', icon: '🚀' },
              { id: 'all', label: 'Semua', fullLabel: 'Semua (All)', icon: '📜' },
            ].map(tab => {
              const isActive = activeSettingsTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveSettingsTab(tab.id as any)}
                  title={tab.fullLabel}
                  className={`studio-category-tab-btn ${isActive ? 'active' : ''}`}
                  style={{
                    flex: '1 1 calc(25% - 0.4rem)',
                    minWidth: '110px',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: '0.4rem',
                    padding: '0.55rem 0.5rem',
                    borderRadius: '8px',
                    border: isActive ? '1.5px solid var(--accent-solid-hover, #6d28d9)' : '1.5px solid var(--border-color, #cbd5e1)',
                    background: isActive ? 'var(--accent-solid, #7c3aed)' : 'var(--bg-item, #ffffff)',
                    color: isActive ? '#ffffff' : 'var(--text-strong, #1e293b)',
                    fontWeight: isActive ? 800 : 700,
                    fontSize: '0.76rem',
                    fontFamily: 'var(--font-sans)',
                    cursor: 'pointer',
                    whiteSpace: 'nowrap',
                    transition: 'all 0.18s ease',
                    boxShadow: isActive ? '0 3px 12px rgba(124, 58, 237, 0.35)' : '0 1px 3px rgba(0, 0, 0, 0.04)',
                  }}
                  onMouseEnter={e => {
                    if (!isActive) {
                      e.currentTarget.style.background = 'var(--bg-surface-subtle, #f8fafc)';
                      e.currentTarget.style.borderColor = 'var(--border-strong, #94a3b8)';
                      e.currentTarget.style.color = 'var(--text-primary, #0f172a)';
                    }
                  }}
                  onMouseLeave={e => {
                    if (!isActive) {
                      e.currentTarget.style.background = 'var(--bg-item, #ffffff)';
                      e.currentTarget.style.borderColor = 'var(--border-color, #cbd5e1)';
                      e.currentTarget.style.color = 'var(--text-strong, #1e293b)';
                    }
                  }}
                >
                  <span style={{ fontSize: '0.82rem' }}>{tab.icon}</span>
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          {/* Sub-Tabs Bar (when a multi-section category is selected) */}
          {activeSettingsTab === 'layout' && (
            <div className="studio-subtabs-bar" role="tablist" aria-label="Layout Sub-Tabs">
              <button
                type="button"
                className={`studio-subtab-btn ${layoutSubTab === 'aspect' ? 'is-active' : ''}`}
                onClick={() => setLayoutSubTab('aspect')}
              >
                {t.studio.subtabAspectFraming || '📐 Rasio & Framing'}
              </button>
              <button
                type="button"
                className={`studio-subtab-btn ${layoutSubTab === 'facecam' ? 'is-active' : ''}`}
                onClick={() => setLayoutSubTab('facecam')}
              >
                {t.studio.subtabFacecamLayout || '🎮 Facecam (BETA)'}
              </button>
            </div>
          )}

          {activeSettingsTab === 'subtitles' && (
            <div className="studio-subtabs-bar" role="tablist" aria-label="Subtitles Sub-Tabs">
              <button
                type="button"
                className={`studio-subtab-btn ${subtitlesSubTab === 'style_preset' ? 'is-active' : ''}`}
                onClick={() => setSubtitlesSubTab('style_preset')}
              >
                {t.studio.subtabSubPresetMode || '✨ Preset & Pacing'}
              </button>
              <button
                type="button"
                className={`studio-subtab-btn ${subtitlesSubTab === 'appearance' ? 'is-active' : ''}`}
                onClick={() => setSubtitlesSubTab('appearance')}
              >
                {t.studio.subtabSubAppearance || '🎨 Box, Font & Posisi'}
              </button>
              <button
                type="button"
                className={`studio-subtab-btn ${subtitlesSubTab === 'sync_edit' ? 'is-active' : ''}`}
                onClick={() => setSubtitlesSubTab('sync_edit')}
              >
                {t.studio.subtabSubSyncEdit || '⏱️ Edit Teks & Sync'}
              </button>
            </div>
          )}

          {activeSettingsTab === 'title' && (
            <div className="studio-subtabs-bar" role="tablist" aria-label="Title Hook Sub-Tabs">
              <button
                type="button"
                className={`studio-subtab-btn ${titleSubTab === 'hook_text' ? 'is-active' : ''}`}
                onClick={() => setTitleSubTab('hook_text')}
              >
                {t.studio.subtabTitleHookText || '🎯 Mode Hook & Teks'}
              </button>
              <button
                type="button"
                className={`studio-subtab-btn ${titleSubTab === 'style_pos' ? 'is-active' : ''}`}
                onClick={() => setTitleSubTab('style_pos')}
              >
                {t.studio.subtabTitleStylePos || '🎨 Gaya, Font & Posisi'}
              </button>
            </div>
          )}

          {activeSettingsTab === 'branding' && (
            <div className="studio-subtabs-bar" role="tablist" aria-label="Watermark Sub-Tabs">
              <button
                type="button"
                className={`studio-subtab-btn ${brandingSubTab === 'source_wm' ? 'is-active' : ''}`}
                onClick={() => setBrandingSubTab('source_wm')}
              >
                {t.studio.subtabWmSource || '📺 Sumber (Channel YT)'}
              </button>
              <button
                type="button"
                className={`studio-subtab-btn ${brandingSubTab === 'creator_wm' ? 'is-active' : ''}`}
                onClick={() => setBrandingSubTab('creator_wm')}
              >
                {t.studio.subtabWmCreator || '💎 Pembuat Klip'}
              </button>
            </div>
          )}

          {/* TAB 1: Layout & Canvas */}
          {(activeSettingsTab === 'layout' || activeSettingsTab === 'all') && (
            <>
              {showLayoutAspect && (
              /* 1. Canvas & Inner Aspect Ratio */
              <div className="studio-card-group group-canvas">
            <div className="group-header">
              <span className="group-title">{t.studio.canvasTitle}</span>
              <span className="group-badge">{t.studio.canvasBadge}</span>
            </div>

            <div className="aspect-options-grid">
              <button
                type="button"
                className={`aspect-card-btn ${aspectRatio === '9:16' ? 'active' : ''}`}
                onClick={() => handleSelectAspectRatio('9:16')}
              >
                <div className="aspect-icon-box ratio-916"></div>
                <span className="aspect-name">{t.studio.ratio916}</span>
                <span className="aspect-sub">{t.studio.ratio916Sub}</span>
              </button>

              <button
                type="button"
                className={`aspect-card-btn ${aspectRatio === '9:16_split' ? 'active' : ''}`}
                onClick={() => handleSelectAspectRatio('9:16_split')}
              >
                <div className="aspect-icon-box ratio-916split"></div>
                <span className="aspect-name">{t.studio.ratio916Split || '9:16 Split'}</span>
                <span className="aspect-sub">{t.studio.ratio916SplitSub || 'Podcast duo atas-bawah'}</span>
              </button>

              <button
                type="button"
                className={`aspect-card-btn ${aspectRatio === '9:16_adaptive' ? 'active' : ''}`}
                onClick={() => handleSelectAspectRatio('9:16_adaptive')}
              >
                <div className="aspect-icon-box ratio-916adaptive"></div>
                <span className="aspect-name">{t.studio.ratio916Adaptive || '9:16 Adaptif'}</span>
                <span className="aspect-sub">{t.studio.ratio916AdaptiveSub || 'Otomatis Penuh ↔ Split'}</span>
              </button>

              <button
                type="button"
                className={`aspect-card-btn ${aspectRatio === '1:1' ? 'active' : ''}`}
                onClick={() => handleSelectAspectRatio('1:1')}
              >
                <div className="aspect-icon-box ratio-11"></div>
                <span className="aspect-name">{t.studio.ratio11}</span>
                <span className="aspect-sub">{t.studio.ratio11Sub}</span>
              </button>

              <button
                type="button"
                className={`aspect-card-btn ${aspectRatio === '4:3' ? 'active' : ''}`}
                onClick={() => handleSelectAspectRatio('4:3')}
              >
                <div className="aspect-icon-box ratio-43"></div>
                <span className="aspect-name">{t.studio.ratio43}</span>
                <span className="aspect-sub">{t.studio.ratio43Sub}</span>
              </button>

              <button
                type="button"
                className={`aspect-card-btn ${aspectRatio === '16:9' ? 'active' : ''}`}
                onClick={() => handleSelectAspectRatio('16:9')}
              >
                <div className="aspect-icon-box ratio-169"></div>
                <span className="aspect-name">{t.studio.ratio169}</span>
                <span className="aspect-sub">{t.studio.ratio169Sub}</span>
              </button>

              <button
                type="button"
                className={`aspect-card-btn ${aspectRatio === '16:9_landscape' ? 'active' : ''}`}
                onClick={() => handleSelectAspectRatio('16:9_landscape')}
              >
                <div className="aspect-icon-box ratio-169landscape"></div>
                <span className="aspect-name">{t.studio.ratio169Landscape || '16:9 Landscape'}</span>
                <span className="aspect-sub">{t.studio.ratio169LandscapeSub || 'True 1920×1080'}</span>
              </button>
            </div>

            {/* Background Style when bars are active */}
            {aspectRatio !== '9:16' && aspectRatio !== '9:16_split' && aspectRatio !== '9:16_adaptive' && aspectRatio !== '16:9_landscape' && (
              <div className="studio-sub-toggle" style={{ marginTop: '0.75rem' }}>
                <span className="sub-toggle-label">{t.studio.marginBackdrop}</span>
                <div className="toggle-pill-group">
                  <button
                    type="button"
                    className={`pill-btn ${backgroundStyle === 'black' ? 'active' : ''}`}
                    onClick={() => setBackgroundStyle('black')}
                  >
                    {t.studio.blackBars}
                  </button>
                  <button
                    type="button"
                    className={`pill-btn ${backgroundStyle === 'blurred' ? 'active' : ''}`}
                    onClick={() => setBackgroundStyle('blurred')}
                  >
                    {t.studio.blurredVideo}
                  </button>
                </div>
              </div>
            )}

            {/* AI Active Speaker & Object Centering */}
            <div style={{ marginTop: '0.85rem' }}>
              <div className="studio-checkbox-row" style={{ display: 'flex', alignItems: 'flex-start', gap: '0.45rem', fontSize: '0.78rem' }}>
                <input
                  type="checkbox"
                  id="faceTrackingSec"
                  checked={enableFaceTracking}
                  onChange={e => setEnableFaceTracking(e.target.checked)}
                  style={{ width: '14px', height: '14px', cursor: 'pointer', marginTop: '2px', accentColor: 'var(--primary)' }}
                />
                <label htmlFor="faceTrackingSec" style={{ cursor: 'pointer', color: 'var(--module-text-secondary)', fontWeight: 400, fontSize: '0.78rem', lineHeight: 1.45 }}>
                  <span style={{ color: 'var(--module-text-primary)', fontWeight: 500 }}>{t.studio.faceTracking}</span>{' '}
                  <span style={{ color: 'var(--module-text-muted)', fontWeight: 400 }}>{t.studio.faceTrackingDesc}</span>
                </label>
              </div>

              {/* Special Podcast Duo (Atas-Bawah) Framing Box */}
              {aspectRatio === '9:16_split' && (
                <div className="podcast-duo-framing-box" style={{ marginTop: '0.75rem', padding: '0.85rem', borderRadius: '10px', background: 'var(--bg-surface-subtle, #f8fafc)', border: '1.5px solid var(--border-color, #cbd5e1)', boxShadow: '0 1px 3px rgba(0,0,0,0.04)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.65rem', flexWrap: 'wrap', gap: '0.4rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                      <span style={{ fontSize: '0.95rem' }}>🎙️</span>
                      <strong style={{ fontSize: '0.82rem', color: 'var(--text-primary)' }}>Framing Podcast Duo (2 Pembicara Atas & Bawah)</strong>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                      {clipTrackingMeta.canRetrackCanvas && (
                        <button
                          type="button"
                          className="retrack-ai-btn"
                          onClick={handleRetrackCurrentClip}
                          disabled={isAutoTrackingLoading || !currentPreviewClip}
                          title={isClipUntracked ? t.studio.trackStartTooltip : t.studio.retrackTooltip}
                        >
                          <RefreshCw size={11} className={isAutoTrackingLoading ? 'spinner-icon' : ''} />
                          <span>
                            {isAutoTrackingLoading
                              ? t.studio.retrackRunning
                              : isClipUntracked
                              ? t.studio.trackStartBtn
                              : t.studio.retrackBtn}
                          </span>
                        </button>
                      )}
                      <span className="badge" style={{ fontSize: '0.70rem', padding: '0.15rem 0.5rem', background: 'var(--badge-info-bg, #e0f2fe)', color: 'var(--badge-info-text, #0284c7)', border: '1px solid var(--badge-info-border, #7dd3fc)', fontWeight: 600 }}>
                        Split 50:50
                      </span>
                    </div>
                  </div>
                  <p style={{ fontSize: '0.74rem', color: 'var(--text-muted)', margin: '0 0 0.75rem 0', lineHeight: 1.45 }}>
                    Atur posisi kamera untuk pembicara atas dan pembicara bawah baik statis sepanjang klip atau dinamis bergantian per detik kuncian.
                  </p>

                  {/* Framing Mode Toggle: Static vs Dynamic Keyframe */}
                  <div className="toggle-pill-group" style={{ marginBottom: '0.75rem', display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className={`pill-btn ${podcastFramingMode === 'static' ? 'active' : ''}`}
                      onClick={() => setPodcastFramingMode('static')}
                      style={{ fontSize: '0.74rem', padding: '0.25rem 0.55rem' }}
                    >
                      ⚡ Statis (Sepanjang Klip)
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${podcastFramingMode === 'keyframe' ? 'active' : ''}`}
                      onClick={() => {
                        setPodcastFramingMode('keyframe');
                        if (podcastKeyframes.length === 0) {
                          handleAutoGeneratePodcastKeyframes();
                        }
                      }}
                      style={{ fontSize: '0.74rem', padding: '0.25rem 0.55rem' }}
                    >
                      ⏱️ Kuncian Waktu Dinamis ({podcastKeyframes.length} Titik)
                    </button>
                  </div>

                  {/* STATIC MODE: Single Top and Bottom framing for entire clip */}
                  {podcastFramingMode === 'static' && (
                    <>
                      {/* Top Speaker Framing */}
                      <div style={{ background: 'var(--bg-item, #ffffff)', padding: '0.65rem 0.75rem', borderRadius: '8px', border: '1px solid var(--border-muted, #e2e8f0)', marginBottom: '0.65rem' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
                          <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--primary, #833ab4)' }}>
                            ⬆️ Pembicara 1 (Frame Atas)
                          </span>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                            <input
                              type="number"
                              min="0"
                              max="100"
                              value={podcastTopCropX}
                              onChange={(e) => setPodcastTopCropX(Math.max(0, Math.min(100, Number(e.target.value) || 0)))}
                              style={{ width: '45px', padding: '0.1rem 0.25rem', fontSize: '0.72rem', fontWeight: 700, textAlign: 'center', borderRadius: '4px', border: '1px solid var(--border-input, #cbd5e1)', background: 'var(--bg-input, #ffffff)', color: 'var(--text-primary)' }}
                            />
                            <span style={{ fontSize: '0.72rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                              % {podcastTopCropX <= 35 ? '(Fokus Kiri)' : podcastTopCropX >= 65 ? '(Fokus Kanan)' : '(Tengah)'}
                            </span>
                          </div>
                        </div>
                        <input
                          type="range"
                          min="0"
                          max="100"
                          step="1"
                          value={podcastTopCropX}
                          onChange={(e) => setPodcastTopCropX(Number(e.target.value))}
                          className="position-slider"
                          style={{ '--slider-progress': `${podcastTopCropX}%` } as React.CSSProperties}
                        />
                        <div className="quick-presets-row" style={{ display: 'flex', gap: '0.35rem', marginTop: '0.35rem', flexWrap: 'wrap' }}>
                          {[
                            { label: 'Kiri Jauh 15%', val: 15 },
                            { label: 'Kiri 30% (Default)', val: 30 },
                            { label: 'Tengah 50%', val: 50 },
                            { label: 'Kanan 70%', val: 70 },
                          ].map(p => (
                            <button
                              key={p.val}
                              type="button"
                              className={`pill-btn ${podcastTopCropX === p.val ? 'active' : ''}`}
                              onClick={() => setPodcastTopCropX(p.val)}
                              style={{ fontSize: '0.68rem', padding: '0.12rem 0.4rem' }}
                            >
                              {p.label}
                            </button>
                          ))}
                        </div>

                        {/* Top Speaker Zoom Framing Slider */}
                        <div style={{ marginTop: '0.5rem', paddingTop: '0.45rem', borderTop: '1px dashed var(--border-muted, #e2e8f0)' }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.25rem' }}>
                            <span style={{ fontSize: '0.70rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                              🔍 Zoom Framing Pembicara Atas
                            </span>
                            <span style={{ fontSize: '0.70rem', fontWeight: 700, color: 'var(--primary, #833ab4)' }}>
                              {podcastTopZoom.toFixed(2)}x
                            </span>
                          </div>
                          <input
                            type="range"
                            min="1.0"
                            max="1.8"
                            step="0.05"
                            value={podcastTopZoom}
                            onChange={(e) => setPodcastTopZoom(Number(e.target.value))}
                            className="position-slider"
                            style={{ '--slider-progress': `${((podcastTopZoom - 1.0) / 0.8) * 100}%` } as React.CSSProperties}
                          />
                          <div style={{ display: 'flex', gap: '0.3rem', marginTop: '0.3rem' }}>
                            {[
                              { label: '1.0x (Normal)', val: 1.0 },
                              { label: '1.25x (Fokus OmeTV)', val: 1.25 },
                              { label: '1.4x (Close-up)', val: 1.4 },
                            ].map(z => (
                              <button
                                key={z.val}
                                type="button"
                                className={`pill-btn ${Math.abs(podcastTopZoom - z.val) < 0.02 ? 'active' : ''}`}
                                onClick={() => setPodcastTopZoom(z.val)}
                                style={{ fontSize: '0.64rem', padding: '0.1rem 0.35rem' }}
                              >
                                {z.label}
                              </button>
                            ))}
                          </div>
                        </div>
                      </div>

                      {/* Bottom Speaker Framing */}
                      <div style={{ background: 'var(--bg-item, #ffffff)', padding: '0.65rem 0.75rem', borderRadius: '8px', border: '1px solid var(--border-muted, #e2e8f0)', marginBottom: '0.75rem' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
                          <span style={{ fontSize: '0.76rem', fontWeight: 700, color: 'var(--badge-info-text, #0284c7)' }}>
                            ⬇️ Pembicara 2 (Frame Bawah)
                          </span>
                          <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                            <input
                              type="number"
                              min="0"
                              max="100"
                              value={podcastBottomCropX}
                              onChange={(e) => setPodcastBottomCropX(Math.max(0, Math.min(100, Number(e.target.value) || 0)))}
                              style={{ width: '45px', padding: '0.1rem 0.25rem', fontSize: '0.72rem', fontWeight: 700, textAlign: 'center', borderRadius: '4px', border: '1px solid var(--border-input, #cbd5e1)', background: 'var(--bg-input, #ffffff)', color: 'var(--text-primary)' }}
                            />
                            <span style={{ fontSize: '0.72rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                              % {podcastBottomCropX <= 35 ? '(Fokus Kiri)' : podcastBottomCropX >= 65 ? '(Fokus Kanan)' : '(Tengah)'}
                            </span>
                          </div>
                        </div>
                        <input
                          type="range"
                          min="0"
                          max="100"
                          step="1"
                          value={podcastBottomCropX}
                          onChange={(e) => setPodcastBottomCropX(Number(e.target.value))}
                          className="position-slider"
                          style={{ '--slider-progress': `${podcastBottomCropX}%` } as React.CSSProperties}
                        />
                        <div className="quick-presets-row" style={{ display: 'flex', gap: '0.35rem', marginTop: '0.35rem', flexWrap: 'wrap' }}>
                          {[
                            { label: 'Kiri 30%', val: 30 },
                            { label: 'Tengah 50%', val: 50 },
                            { label: 'Kanan 70% (Default)', val: 70 },
                            { label: 'Kanan Jauh 85%', val: 85 },
                          ].map(p => (
                            <button
                              key={p.val}
                              type="button"
                              className={`pill-btn ${podcastBottomCropX === p.val ? 'active' : ''}`}
                              onClick={() => setPodcastBottomCropX(p.val)}
                              style={{ fontSize: '0.68rem', padding: '0.12rem 0.4rem' }}
                            >
                              {p.label}
                            </button>
                          ))}
                        </div>

                        {/* Bottom Speaker Zoom Framing Slider */}
                        <div style={{ marginTop: '0.5rem', paddingTop: '0.45rem', borderTop: '1px dashed var(--border-muted, #e2e8f0)' }}>
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.25rem' }}>
                            <span style={{ fontSize: '0.70rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                              🔍 Zoom Framing Pembicara Bawah
                            </span>
                            <span style={{ fontSize: '0.70rem', fontWeight: 700, color: 'var(--badge-info-text, #0284c7)' }}>
                              {podcastBottomZoom.toFixed(2)}x
                            </span>
                          </div>
                          <input
                            type="range"
                            min="1.0"
                            max="1.8"
                            step="0.05"
                            value={podcastBottomZoom}
                            onChange={(e) => setPodcastBottomZoom(Number(e.target.value))}
                            className="position-slider"
                            style={{ '--slider-progress': `${((podcastBottomZoom - 1.0) / 0.8) * 100}%` } as React.CSSProperties}
                          />
                          <div style={{ display: 'flex', gap: '0.3rem', marginTop: '0.3rem' }}>
                            {[
                              { label: '1.0x (Normal)', val: 1.0 },
                              { label: '1.25x (Fokus OmeTV)', val: 1.25 },
                              { label: '1.4x (Close-up)', val: 1.4 },
                            ].map(z => (
                              <button
                                key={z.val}
                                type="button"
                                className={`pill-btn ${Math.abs(podcastBottomZoom - z.val) < 0.02 ? 'active' : ''}`}
                                onClick={() => setPodcastBottomZoom(z.val)}
                                style={{ fontSize: '0.64rem', padding: '0.1rem 0.35rem' }}
                              >
                                {z.label}
                              </button>
                            ))}
                          </div>
                        </div>
                      </div>
                    </>
                  )}

                  {/* KEYFRAME MODE: Dynamic Segments for Top & Bottom Speakers (Newest on Top) */}
                  {podcastFramingMode === 'keyframe' && (
                    <div style={{ background: 'var(--bg-item, #ffffff)', padding: '0.65rem 0.75rem', borderRadius: '8px', border: '1px solid var(--border-muted, #e2e8f0)', marginBottom: '0.75rem' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.55rem', flexWrap: 'wrap', gap: '0.35rem' }}>
                        <span style={{ fontSize: '0.74rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                          Segmen Kuncian Podcast ({podcastKeyframes.length} Titik)
                        </span>
                        <div style={{ display: 'flex', gap: '0.35rem' }}>
                          <button
                            type="button"
                            className="pill-btn"
                            onClick={handleAddPodcastKeyframeAtCurrentTime}
                            style={{ fontSize: '0.70rem', padding: '0.15rem 0.5rem', background: 'var(--badge-violet-bg, #f5f3ff)', borderColor: 'var(--badge-violet-border, #a855f7)', color: 'var(--badge-violet-text, #7c3aed)' }}
                            title="Kunci posisi kamera podcast di detik video saat ini"
                          >
                            + Kunci di Detik {Math.max(0, currentTime - (currentPreviewClip?.start_time || 0)).toFixed(1)}s
                          </button>
                          <button
                            type="button"
                            className="pill-btn"
                            onClick={handleAutoGeneratePodcastKeyframes}
                            style={{ fontSize: '0.70rem', padding: '0.15rem 0.45rem' }}
                            title="Otomatis bagi 3 segmen kuncian kamera bergantian"
                          >
                            ✨ AI Auto Kunci
                          </button>
                        </div>
                      </div>

                      <div className="keyframes-list" style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem', maxHeight: '280px', overflowY: 'auto' }}>
                        {podcastKeyframes.slice().reverse().map((kf) => {
                          const origIdx = podcastKeyframes.findIndex(item => item.id === kf.id);
                          const cStart = currentPreviewClip?.start_time || 0;
                          const relCurrent = Math.max(0, currentTime - cStart);
                          const isActiveSeg = relCurrent >= kf.startTime && relCurrent < kf.endTime;
                          const curTop = kf.topCropX ?? 30;
                          const curBot = kf.bottomCropX ?? 70;

                          return (
                            <div
                              key={kf.id}
                              style={{
                                display: 'flex',
                                flexDirection: 'column',
                                gap: '0.45rem',
                                padding: '0.5rem 0.65rem',
                                borderRadius: '7px',
                                background: isActiveSeg ? 'var(--badge-info-bg, #f0f9ff)' : 'var(--bg-surface-subtle, #f8fafc)',
                                border: isActiveSeg ? '1.5px solid var(--badge-info-text, #0284c7)' : '1px solid var(--border-color, #cbd5e1)',
                                transition: 'all 0.2s ease',
                              }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.35rem' }}>
                                <div
                                  style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', cursor: 'pointer' }}
                                  onClick={() => handleSeek(cStart + kf.startTime + 0.05)}
                                  title="Klik untuk pratinjau segmen ini"
                                >
                                  <span style={{ fontSize: '0.72rem', fontWeight: 800, color: isActiveSeg ? 'var(--badge-info-text, #0284c7)' : 'var(--text-muted)' }}>
                                    #{origIdx + 1}
                                  </span>
                                  <span style={{ fontSize: '0.72rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                                    {kf.startTime.toFixed(1)}s - {kf.endTime.toFixed(1)}s ({((kf.endTime - kf.startTime)).toFixed(1)}s)
                                  </span>
                                  {isActiveSeg && (
                                    <span style={{ fontSize: '0.60rem', background: '#0369a1', color: '#fff', padding: '0.05rem 0.35rem', borderRadius: '3px', fontWeight: 700 }}>
                                      AKTIF
                                    </span>
                                  )}
                                </div>

                                <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
                                  <button
                                    type="button"
                                    onClick={() => {
                                      const tmp = curTop;
                                      handleUpdatePodcastKeyframeTop(kf.id, curBot);
                                      handleUpdatePodcastKeyframeBottom(kf.id, tmp);
                                      handleSeek(cStart + kf.startTime + 0.05);
                                    }}
                                    style={{ fontSize: '0.66rem', padding: '0.1rem 0.35rem', borderRadius: '4px', border: '1px solid var(--border-color, #cbd5e1)', background: 'var(--bg-item, #ffffff)', color: 'var(--text-secondary, #475569)', cursor: 'pointer' }}
                                    title="Tukar posisi kamera atas dan bawah untuk segmen ini"
                                  >
                                    ⇅ Tukar
                                  </button>
                                  {podcastKeyframes.length > 1 && (
                                    <button
                                      type="button"
                                      onClick={() => handleDeletePodcastKeyframe(kf.id)}
                                      style={{ fontSize: '0.72rem', background: 'transparent', border: 'none', color: 'var(--badge-danger-text, #dc2626)', cursor: 'pointer', padding: '0.1rem 0.2rem' }}
                                      title="Hapus kuncian ini"
                                    >
                                      ✕
                                    </button>
                                  )}
                                </div>
                              </div>

                              {/* Layout Mode Selector for this segment: Split 50:50 vs 1 Layar Penuh */}
                              <div style={{ display: 'flex', gap: '0.35rem', background: 'var(--bg-control, #f1f5f9)', padding: '0.2rem', borderRadius: '6px' }}>
                                <button
                                  type="button"
                                  onClick={() => {
                                    handleUpdatePodcastKeyframeLayout(kf.id, 'split');
                                    handleSeek(cStart + kf.startTime + 0.05);
                                  }}
                                  style={{
                                    flex: 1,
                                    fontSize: '0.66rem',
                                    fontWeight: 700,
                                    padding: '0.22rem 0.4rem',
                                    borderRadius: '4px',
                                    border: 'none',
                                    background: (kf.layoutType || 'split') === 'split' ? '#0284c7' : 'transparent',
                                    color: (kf.layoutType || 'split') === 'split' ? '#ffffff' : 'var(--text-muted, #64748b)',
                                    cursor: 'pointer',
                                    transition: 'all 0.15s ease'
                                  }}
                                >
                                  🔲 Split 50:50
                                </button>
                                <button
                                  type="button"
                                  onClick={() => {
                                    handleUpdatePodcastKeyframeLayout(kf.id, 'full', kf.fullFocusTarget || 'top');
                                    handleSeek(cStart + kf.startTime + 0.05);
                                  }}
                                  style={{
                                    flex: 1,
                                    fontSize: '0.66rem',
                                    fontWeight: 700,
                                    padding: '0.22rem 0.4rem',
                                    borderRadius: '4px',
                                    border: 'none',
                                    background: kf.layoutType === 'full' ? '#9333ea' : 'transparent',
                                    color: kf.layoutType === 'full' ? '#ffffff' : 'var(--text-muted, #64748b)',
                                    cursor: 'pointer',
                                    transition: 'all 0.15s ease'
                                  }}
                                >
                                  📱 1 Layar Penuh
                                </button>
                              </div>

                              {kf.layoutType === 'full' ? (
                                /* Full screen segment controls: Focus on Speaker 1 (top) or Speaker 2 (bottom) */
                                <div style={{ background: 'var(--bg-item, #ffffff)', padding: '0.45rem 0.55rem', borderRadius: '5px', border: '1.5px solid var(--badge-violet-border, #d8b4fe)' }}>
                                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem', flexWrap: 'wrap', gap: '0.25rem' }}>
                                    <span style={{ fontSize: '0.70rem', fontWeight: 700, color: 'var(--badge-violet-text, #7c3aed)' }}>
                                      Fokus 9:16 Penuh:
                                    </span>
                                    <div style={{ display: 'flex', gap: '0.25rem' }}>
                                      <button
                                        type="button"
                                        onClick={() => {
                                          handleUpdatePodcastKeyframeLayout(kf.id, 'full', 'top');
                                          handleSeek(cStart + kf.startTime + 0.05);
                                        }}
                                        className={`pill-btn ${(kf.fullFocusTarget || 'top') === 'top' ? 'active' : ''}`}
                                        style={{ fontSize: '0.64rem', padding: '0.12rem 0.4rem', background: (kf.fullFocusTarget || 'top') === 'top' ? '#7c3aed' : 'var(--bg-surface-subtle, #f8fafc)', color: (kf.fullFocusTarget || 'top') === 'top' ? '#fff' : 'var(--text-muted, #64748b)' }}
                                      >
                                        ⬆️ Pembicara 1
                                      </button>
                                      <button
                                        type="button"
                                        onClick={() => {
                                          handleUpdatePodcastKeyframeLayout(kf.id, 'full', 'bottom');
                                          handleSeek(cStart + kf.startTime + 0.05);
                                        }}
                                        className={`pill-btn ${kf.fullFocusTarget === 'bottom' ? 'active' : ''}`}
                                        style={{ fontSize: '0.64rem', padding: '0.12rem 0.4rem', background: kf.fullFocusTarget === 'bottom' ? '#7c3aed' : 'var(--bg-surface-subtle, #f8fafc)', color: kf.fullFocusTarget === 'bottom' ? '#fff' : 'var(--text-muted, #64748b)' }}
                                      >
                                        ⬇️ Pembicara 2
                                      </button>
                                    </div>
                                  </div>
                                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.2rem' }}>
                                    <span style={{ fontSize: '0.67rem', color: 'var(--text-muted)' }}>
                                      {(kf.fullFocusTarget || 'top') === 'top' ? 'Posisi Crop Pembicara 1' : 'Posisi Crop Pembicara 2'}
                                    </span>
                                    <span style={{ fontSize: '0.68rem', fontWeight: 700, color: 'var(--badge-violet-text, #7c3aed)' }}>
                                      {(kf.fullFocusTarget || 'top') === 'top' ? curTop : curBot}%
                                    </span>
                                  </div>
                                  <input
                                    type="range"
                                    min="0"
                                    max="100"
                                    step="1"
                                    value={(kf.fullFocusTarget || 'top') === 'top' ? curTop : curBot}
                                    onChange={(e) => {
                                      const v = Number(e.target.value);
                                      if ((kf.fullFocusTarget || 'top') === 'top') {
                                        handleUpdatePodcastKeyframeTop(kf.id, v);
                                      } else {
                                        handleUpdatePodcastKeyframeBottom(kf.id, v);
                                      }
                                    }}
                                    className="position-slider"
                                    style={{ '--slider-progress': `${(kf.fullFocusTarget || 'top') === 'top' ? curTop : curBot}%`, margin: '0.15rem 0' } as React.CSSProperties}
                                  />
                                </div>
                              ) : (
                                <>
                                  {/* Top Speaker Slider for this segment */}
                                  <div style={{ background: 'var(--bg-item, #ffffff)', padding: '0.35rem 0.5rem', borderRadius: '5px', border: '1px solid var(--border-muted, #e2e8f0)' }}>
                                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.2rem' }}>
                                      <span style={{ fontSize: '0.70rem', fontWeight: 700, color: 'var(--primary, #833ab4)' }}>
                                        ⬆️ Pembicara 1 (Atas)
                                      </span>
                                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                                        <input
                                          type="number"
                                          min="0"
                                          max="100"
                                          value={curTop}
                                          onChange={(e) => {
                                            const v = Math.max(0, Math.min(100, Number(e.target.value) || 0));
                                            handleUpdatePodcastKeyframeTop(kf.id, v);
                                          }}
                                          style={{ width: '38px', padding: '0.05rem 0.2rem', fontSize: '0.68rem', fontWeight: 700, textAlign: 'center', borderRadius: '3px', border: '1px solid var(--border-input, #cbd5e1)', background: 'var(--bg-input, #ffffff)', color: 'var(--text-primary)' }}
                                        />
                                        <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>%</span>
                                      </div>
                                    </div>
                                    <input
                                      type="range"
                                      min="0"
                                      max="100"
                                      step="1"
                                      value={curTop}
                                      onChange={(e) => {
                                        handleUpdatePodcastKeyframeTop(kf.id, Number(e.target.value));
                                      }}
                                      className="position-slider"
                                      style={{ '--slider-progress': `${curTop}%`, margin: '0.15rem 0' } as React.CSSProperties}
                                    />
                                    <div style={{ display: 'flex', gap: '0.25rem', marginTop: '0.2rem' }}>
                                      {[15, 30, 50, 70].map(val => (
                                        <button
                                          key={val}
                                          type="button"
                                          onClick={() => {
                                            handleUpdatePodcastKeyframeTop(kf.id, val);
                                          }}
                                          style={{
                                            fontSize: '0.62rem',
                                            padding: '0.05rem 0.3rem',
                                            borderRadius: '3px',
                                            border: curTop === val ? '1px solid var(--accent-solid, var(--primary))' : '1px solid var(--border-color, #cbd5e1)',
                                            background: curTop === val ? 'var(--accent-solid, var(--primary))' : 'var(--bg-surface-subtle, #f8fafc)',
                                            color: curTop === val ? '#fff' : 'var(--text-secondary)',
                                            cursor: 'pointer'
                                          }}
                                        >
                                          {val}%
                                        </button>
                                      ))}
                                    </div>
                                  </div>

                                  {/* Bottom Speaker Slider for this segment */}
                                  <div style={{ background: 'var(--bg-item, #ffffff)', padding: '0.35rem 0.5rem', borderRadius: '5px', border: '1px solid var(--border-muted, #e2e8f0)' }}>
                                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.2rem' }}>
                                      <span style={{ fontSize: '0.70rem', fontWeight: 700, color: 'var(--badge-info-text, #0284c7)' }}>
                                        ⬇️ Pembicara 2 (Bawah)
                                      </span>
                                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                                        <input
                                          type="number"
                                          min="0"
                                          max="100"
                                          value={curBot}
                                          onChange={(e) => {
                                            const v = Math.max(0, Math.min(100, Number(e.target.value) || 0));
                                            handleUpdatePodcastKeyframeBottom(kf.id, v);
                                          }}
                                          style={{ width: '38px', padding: '0.05rem 0.2rem', fontSize: '0.68rem', fontWeight: 700, textAlign: 'center', borderRadius: '3px', border: '1px solid var(--border-input, #cbd5e1)', background: 'var(--bg-input, #ffffff)', color: 'var(--text-primary)' }}
                                        />
                                        <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>%</span>
                                      </div>
                                    </div>
                                    <input
                                      type="range"
                                      min="0"
                                      max="100"
                                      step="1"
                                      value={curBot}
                                      onChange={(e) => {
                                        handleUpdatePodcastKeyframeBottom(kf.id, Number(e.target.value));
                                      }}
                                      className="position-slider"
                                      style={{ '--slider-progress': `${curBot}%`, margin: '0.15rem 0' } as React.CSSProperties}
                                    />
                                    <div style={{ display: 'flex', gap: '0.25rem', marginTop: '0.2rem' }}>
                                      {[30, 50, 70, 85].map(val => (
                                        <button
                                          key={val}
                                          type="button"
                                          onClick={() => {
                                            handleUpdatePodcastKeyframeBottom(kf.id, val);
                                          }}
                                          style={{
                                            fontSize: '0.62rem',
                                            padding: '0.05rem 0.3rem',
                                            borderRadius: '3px',
                                            border: curBot === val ? '1px solid #0284c7' : '1px solid var(--border-color, #cbd5e1)',
                                            background: curBot === val ? '#0284c7' : 'var(--bg-surface-subtle, #f8fafc)',
                                            color: curBot === val ? '#fff' : 'var(--text-secondary)',
                                            cursor: 'pointer'
                                          }}
                                        >
                                          {val}%
                                        </button>
                                      ))}
                                    </div>
                                  </div>
                                </>
                              )}
                            </div>
                          );
                        })}
                      </div>
                      <small style={{ display: 'block', marginTop: '0.4rem', fontSize: '0.68rem', color: 'var(--text-muted)' }}>
                        💡 Kamera atas dan bawah akan berpindah fokus secara dinamis dan presisi sesuai segmen kuncian waktu.
                      </small>
                    </div>
                  )}

                  {/* Action Controls: Swap, Mirror, Divider */}
                  <div style={{ display: 'flex', gap: '0.45rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className="pill-btn"
                      onClick={() => {
                        const tmp = podcastTopCropX;
                        setPodcastTopCropX(podcastBottomCropX);
                        setPodcastBottomCropX(tmp);
                      }}
                      style={{ fontSize: '0.74rem', padding: '0.3rem 0.65rem' }}
                      title="Tukar posisi kamera atas dan bawah (Global)"
                    >
                      ⇅ Tukar Posisi Atas & Bawah
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${podcastMirrorBottom ? 'active' : ''}`}
                      onClick={() => setPodcastMirrorBottom(!podcastMirrorBottom)}
                      style={{ fontSize: '0.74rem', padding: '0.3rem 0.65rem' }}
                      title="Balik arah hadap pembicara bawah agar saling menatap"
                    >
                      🪞 Mirror Pembicara Bawah: {podcastMirrorBottom ? 'Aktif' : 'Nonaktif'}
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${podcastDivider ? 'active' : ''}`}
                      onClick={() => setPodcastDivider(!podcastDivider)}
                      style={{ fontSize: '0.74rem', padding: '0.3rem 0.65rem' }}
                    >
                      ── Garis Pembatas: {podcastDivider ? 'Aktif' : 'Nonaktif'}
                    </button>
                  </div>
                </div>
              )}

              {/* Manual Camera Centering & Dynamic Keyframing Controls */}
              {aspectRatio !== '9:16_split' && aspectRatio !== '16:9_landscape' && streamerPreset === 'none' && (
                <div className="manual-camera-framing-box" style={{ marginTop: '0.75rem', padding: '0.65rem 0.75rem', borderRadius: '8px', background: 'var(--bg-surface-subtle, #f8fafc)', border: '1px solid var(--border-muted, #e2e8f0)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.45rem', flexWrap: 'wrap', gap: '0.35rem' }}>
                    <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                      // {t.studio.manualCameraCentering || "Manual Camera Centering (Horizontal Crop):"}
                    </span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                      <span className="badge" style={{ fontSize: '0.70rem', padding: '0.12rem 0.45rem', background: (framingMode === 'keyframe' || isManualCropX) ? 'var(--badge-info-bg, rgba(56, 189, 248, 0.15))' : 'var(--bg-control, #e2e8f0)', color: (framingMode === 'keyframe' || isManualCropX) ? 'var(--badge-info-text, #0284c7)' : 'var(--text-secondary)', border: '1px solid var(--border-color, #cbd5e1)' }}>
                        {framingMode === 'keyframe'
                          ? `⏱️ Dinamis (${framingKeyframes.length} Kuncian)`
                          : isManualCropX
                          ? `${manualCropX}% ${manualCropX === 50 ? '(Center)' : manualCropX < 50 ? '(Left)' : '(Right)'}`
                          : (t.studio.aiAutoMode || "⚡ AI Auto Track")}
                      </span>
                      {clipTrackingMeta.canRetrackCanvas && (
                        <button
                          type="button"
                          className="retrack-ai-btn"
                          onClick={handleRetrackCurrentClip}
                          disabled={isAutoTrackingLoading || !currentPreviewClip}
                          title={t.studio.retrackTooltip}
                        >
                          <RefreshCw size={11} className={isAutoTrackingLoading ? 'spinner-icon' : ''} />
                          <span>
                            {isAutoTrackingLoading
                              ? t.studio.retrackRunning
                              : isClipUntracked
                              ? t.studio.trackStartBtn
                              : t.studio.retrackBtn}
                          </span>
                        </button>
                      )}
                      {(isManualCropX || framingMode === 'keyframe') && (
                        <button
                          type="button"
                          className="reset-btn"
                          onClick={() => {
                            handleResetCropX();
                            setFramingMode('static');
                            setFramingKeyframes([]);
                          }}
                          style={{ fontSize: '0.70rem', padding: '0.12rem 0.4rem', border: '1px solid var(--border-color)', background: 'var(--bg-item, #ffffff)', color: 'var(--text-secondary)', borderRadius: '4px', cursor: 'pointer' }}
                        >
                          {t.studio.resetCrop || "↺ Auto AI"}
                        </button>
                      )}
                    </div>
                  </div>

                  {clipTrackingMeta.isAiAutoTrackActive && (isAutoTrackingLoading || isClipUntracked || autoTrackingSource) && (
                    <div
                      className={`tracking-status-banner ${
                        isAutoTrackingLoading
                          ? 'is-loading'
                          : (isClipUntracked || autoTrackingSource === 'fallback_center')
                          ? 'is-fallback'
                          : 'is-success'
                      }`}
                    >
                      {isAutoTrackingLoading ? (
                        <span>⏳ {t.studio.trackStatusLoading}</span>
                      ) : isClipUntracked ? (
                        <span>⏸ {t.studio.trackStatusUntracked}</span>
                      ) : autoTrackingSource === 'fallback_center' ? (
                        <span>⚠ {t.studio.trackStatusFallback}</span>
                      ) : (autoTrackingSource === 'mp4_precision' || autoTrackingSource === 'local_mp4') ? (
                        <span>✓ {t.studio.trackStatusMp4(autoTrackedKeyframes.length)}</span>
                      ) : (
                        <span>✓ {t.studio.trackStatusStream(autoTrackedKeyframes.length)}</span>
                      )}
                    </div>
                  )}

                  <div className="toggle-pill-group" style={{ marginBottom: '0.5rem', display: 'flex', gap: '0.4rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className={`pill-btn ${framingMode === 'static' && !isManualCropX ? 'active' : ''}`}
                      onClick={() => {
                        setFramingMode('static');
                        setIsManualCropX(false);
                      }}
                      style={{ fontSize: '0.74rem', padding: '0.25rem 0.55rem' }}
                    >
                      {t.studio.aiAutoMode || "⚡ AI Auto Track"}
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${framingMode === 'static' && isManualCropX ? 'active' : ''}`}
                      onClick={() => {
                        setFramingMode('static');
                        setIsManualCropX(true);
                      }}
                      style={{ fontSize: '0.74rem', padding: '0.25rem 0.55rem' }}
                    >
                      {t.studio.manualCropMode || "🎯 Crop Manual Statis"}
                    </button>
                    {isPortraitTrackRatio && (
                      <button
                        type="button"
                        className={`pill-btn ${framingMode === 'keyframe' ? 'active' : ''}`}
                        onClick={() => {
                          setFramingMode('keyframe');
                          setIsManualCropX(false);
                          if (framingKeyframes.length === 0) {
                            handleAutoGenerateKeyframes();
                          }
                        }}
                        style={{ fontSize: '0.74rem', padding: '0.25rem 0.55rem' }}
                      >
                        ⏱️ Kuncian Waktu Dinamis
                      </button>
                    )}
                  </div>

                  {framingMode === 'static' && isManualCropX && (
                    <div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', marginBottom: '0.35rem' }}>
                        <input
                          type="range"
                          min="0"
                          max="100"
                          step="1"
                          value={manualCropX}
                          onChange={(e) => {
                            setManualCropX(Number(e.target.value));
                            setIsManualCropX(true);
                          }}
                          className="position-slider"
                          style={{ '--slider-progress': `${manualCropX}%`, flex: 1 } as React.CSSProperties}
                        />
                        <input
                          type="number"
                          min="0"
                          max="100"
                          value={manualCropX}
                          onChange={(e) => {
                            setManualCropX(Math.max(0, Math.min(100, Number(e.target.value) || 0)));
                            setIsManualCropX(true);
                          }}
                          style={{ width: '45px', padding: '0.1rem 0.25rem', fontSize: '0.72rem', fontWeight: 700, textAlign: 'center', borderRadius: '4px', border: '1px solid var(--border-input, #cbd5e1)', background: 'var(--bg-input, #ffffff)', color: 'var(--text-primary)' }}
                        />
                        <span style={{ fontSize: '0.72rem', fontWeight: 600, color: 'var(--text-secondary)' }}>%</span>
                      </div>
                      <div className="quick-presets-row" style={{ display: 'flex', gap: '0.35rem', marginTop: '0.4rem', flexWrap: 'wrap' }}>
                        {[
                          { label: 'Far Left 15%', val: 15 },
                          { label: 'Left 30%', val: 30 },
                          { label: 'Center 50%', val: 50 },
                          { label: 'Right 70%', val: 70 },
                          { label: 'Far Right 85%', val: 85 }
                        ].map(p => (
                          <button
                            key={p.val}
                            type="button"
                            className={`pill-btn ${manualCropX === p.val ? 'active' : ''}`}
                            onClick={() => {
                              setManualCropX(p.val);
                              setIsManualCropX(true);
                            }}
                            style={{ fontSize: '0.70rem', padding: '0.12rem 0.4rem' }}
                          >
                            {p.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Universal Camera Zoom Control (1.0x - 2.0x) */}
                  <div style={{ marginTop: '0.65rem', marginBottom: '0.5rem', padding: '0.55rem 0.75rem', background: 'var(--bg-item, #ffffff)', borderRadius: '8px', border: '1.5px solid var(--border-color, #cbd5e1)', boxShadow: '0 1px 3px rgba(0,0,0,0.04)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
                      <span style={{ fontSize: '0.74rem', fontWeight: 600, color: 'var(--text-secondary)' }}>
                        🔍 Zoom Framing Kamera ({aspectRatio}):
                      </span>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
                        <span style={{ fontSize: '0.74rem', fontWeight: 700, color: 'var(--primary)' }}>
                          {cameraZoom.toFixed(2)}x
                        </span>
                        {cameraZoom !== 1.0 && (
                          <button
                            type="button"
                            onClick={() => setCameraZoom(1.0)}
                            style={{ fontSize: '0.64rem', padding: '0.08rem 0.35rem', border: '1px solid var(--border-color, #cbd5e1)', background: 'var(--bg-surface-subtle, #ffffff)', borderRadius: '4px', cursor: 'pointer', color: 'var(--text-secondary)' }}
                          >
                            ↺ 1.0x
                          </button>
                        )}
                      </div>
                    </div>
                    <input
                      type="range"
                      min="1.0"
                      max="2.0"
                      step="0.05"
                      value={cameraZoom}
                      onChange={(e) => setCameraZoom(Number(e.target.value))}
                      className="position-slider"
                      style={{ '--slider-progress': `${((cameraZoom - 1.0) / 1.0) * 100}%`, margin: '0.15rem 0' } as React.CSSProperties}
                    />
                    <div style={{ display: 'flex', gap: '0.3rem', marginTop: '0.3rem', flexWrap: 'wrap' }}>
                      {[
                        { label: 'Normal 1.0x', val: 1.0 },
                        { label: 'Medium 1.25x', val: 1.25 },
                        { label: 'Close-up 1.5x', val: 1.5 },
                        { label: 'Tinggi 1.8x', val: 1.8 },
                      ].map(z => (
                        <button
                          key={z.val}
                          type="button"
                          className={`pill-btn ${Math.abs(cameraZoom - z.val) < 0.02 ? 'active' : ''}`}
                          onClick={() => setCameraZoom(z.val)}
                          style={{ fontSize: '0.66rem', padding: '0.1rem 0.38rem' }}
                        >
                          {z.label}
                        </button>
                      ))}
                    </div>
                  </div>

                  {framingMode === 'keyframe' && (
                    <div className="dynamic-keyframe-editor-box" style={{ marginTop: '0.5rem', background: 'var(--bg-item, #ffffff)', padding: '0.65rem', borderRadius: '8px', border: '1px solid var(--border-muted, #e2e8f0)' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem', flexWrap: 'wrap', gap: '0.4rem' }}>
                        <span style={{ fontSize: '0.74rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                          Segmen Kuncian Kamera ({framingKeyframes.length} Titik)
                        </span>
                        <div style={{ display: 'flex', gap: '0.35rem' }}>
                          <button
                            type="button"
                            className="pill-btn"
                            onClick={handleAddKeyframeAtCurrentTime}
                            style={{ fontSize: '0.70rem', padding: '0.15rem 0.5rem', background: 'var(--badge-violet-bg, #f5f3ff)', borderColor: 'var(--badge-violet-border, #a855f7)', color: 'var(--badge-violet-text, #7c3aed)' }}
                            title="Kunci posisi di detik video saat ini"
                          >
                            + Kunci di Detik {Math.max(0, currentTime - (currentPreviewClip?.start_time || 0)).toFixed(1)}s
                          </button>
                          <button
                            type="button"
                            className="pill-btn"
                            disabled={isAutoGeneratingKeyframes}
                            onClick={handleAutoGenerateKeyframes}
                            style={{ fontSize: '0.70rem', padding: '0.15rem 0.45rem', opacity: isAutoGeneratingKeyframes ? 0.65 : 1 }}
                            title="Analisis otomatis posisi pembicara dari video lokal (CV non-deep-learning)"
                          >
                            {isAutoGeneratingKeyframes ? '⏳ Menganalisis...' : '✨ AI Auto Kunci'}
                          </button>
                        </div>
                      </div>

                      {/* Keyframes List: Newest on Top */}
                      <div className="keyframes-list" style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem', maxHeight: '240px', overflowY: 'auto' }}>
                        {framingKeyframes.slice().reverse().map((kf) => {
                          const origIdx = framingKeyframes.findIndex(item => item.id === kf.id);
                          const cStart = currentPreviewClip?.start_time || 0;
                          const relCurrent = Math.max(0, currentTime - cStart);
                          const isActiveSeg = relCurrent >= kf.startTime && relCurrent < kf.endTime;
                          return (
                            <div
                              key={kf.id}
                              style={{
                                display: 'flex',
                                flexDirection: 'column',
                                gap: '0.35rem',
                                padding: '0.45rem 0.6rem',
                                borderRadius: '7px',
                                background: isActiveSeg ? 'var(--badge-violet-bg, #f3e8ff)' : 'var(--bg-surface-subtle, #f8fafc)',
                                border: isActiveSeg ? '1.5px solid var(--primary, #833ab4)' : '1px solid var(--border-color, #cbd5e1)',
                                transition: 'all 0.2s ease'
                              }}
                            >
                              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.4rem' }}>
                                <div
                                  style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', cursor: 'pointer' }}
                                  onClick={() => handleSeek(cStart + kf.startTime + 0.05)}
                                  title="Klik untuk pratinjau segmen ini"
                                >
                                  <span style={{ fontSize: '0.72rem', fontWeight: 800, color: isActiveSeg ? 'var(--primary)' : 'var(--text-muted)' }}>
                                    #{origIdx + 1}
                                  </span>
                                  <span style={{ fontSize: '0.72rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                                    {kf.startTime.toFixed(1)}s - {kf.endTime.toFixed(1)}s ({((kf.endTime - kf.startTime)).toFixed(1)}s)
                                  </span>
                                  {isActiveSeg && (
                                    <span style={{ fontSize: '0.62rem', background: 'var(--accent-solid, var(--primary))', color: '#fff', padding: '0.05rem 0.35rem', borderRadius: '3px', fontWeight: 700 }}>
                                      AKTIF
                                    </span>
                                  )}
                                </div>

                                <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
                                  {framingKeyframes.length > 1 && (
                                    <button
                                      type="button"
                                      onClick={() => handleDeleteKeyframe(kf.id)}
                                      style={{
                                        fontSize: '0.72rem',
                                        background: 'transparent',
                                        border: 'none',
                                        color: 'var(--badge-danger-text, #dc2626)',
                                        cursor: 'pointer',
                                        padding: '0.1rem 0.2rem'
                                      }}
                                      title="Hapus kuncian ini"
                                    >
                                      ✕
                                    </button>
                                  )}
                                </div>
                              </div>

                              {/* Precision Horizontal Slider & Number Input */}
                              <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                                <input
                                  type="range"
                                  min="0"
                                  max="100"
                                  step="1"
                                  value={kf.cropX}
                                  onChange={(e) => {
                                    handleUpdateKeyframeCrop(kf.id, Number(e.target.value));
                                  }}
                                  className="position-slider"
                                  style={{ '--slider-progress': `${kf.cropX}%`, flex: 1, margin: 0 } as React.CSSProperties}
                                />
                                <input
                                  type="number"
                                  min="0"
                                  max="100"
                                  value={kf.cropX}
                                  onChange={(e) => {
                                    const v = Math.max(0, Math.min(100, Number(e.target.value) || 0));
                                    handleUpdateKeyframeCrop(kf.id, v);
                                  }}
                                  style={{ width: '42px', padding: '0.05rem 0.2rem', fontSize: '0.70rem', fontWeight: 700, textAlign: 'center', borderRadius: '4px', border: '1px solid var(--border-input, #cbd5e1)', background: 'var(--bg-input, #ffffff)', color: 'var(--text-primary)' }}
                                />
                                <span style={{ fontSize: '0.70rem', color: 'var(--text-muted)' }}>%</span>
                              </div>

                              {/* Quick preset buttons */}
                              <div style={{ display: 'flex', gap: '0.3rem', flexWrap: 'wrap' }}>
                                {[
                                  { label: 'Kiri 30%', val: 30 },
                                  { label: 'Tengah 50%', val: 50 },
                                  { label: 'Kanan 70%', val: 70 },
                                ].map(p => (
                                  <button
                                    key={p.val}
                                    type="button"
                                    onClick={() => {
                                      handleUpdateKeyframeCrop(kf.id, p.val);
                                    }}
                                    style={{
                                      fontSize: '0.64rem',
                                      padding: '0.08rem 0.35rem',
                                      borderRadius: '4px',
                                      border: kf.cropX === p.val ? '1.5px solid var(--accent-solid, var(--primary))' : '1px solid var(--border-color, #cbd5e1)',
                                      background: kf.cropX === p.val ? 'var(--accent-solid, var(--primary))' : 'var(--bg-item, #ffffff)',
                                      color: kf.cropX === p.val ? '#ffffff' : 'var(--text-primary)',
                                      fontWeight: 600,
                                      cursor: 'pointer'
                                    }}
                                  >
                                    {p.label}
                                  </button>
                                ))}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                      <small style={{ display: 'block', marginTop: '0.4rem', fontSize: '0.68rem', color: 'var(--text-muted)' }}>
                        💡 Kamera berpindah fokus secara otomatis di detik-detik kuncian ini saat pratinjau dan ekspor MP4. Geser slider untuk mengatur posisi secara presisi.
                      </small>
                    </div>
                  )}
                </div>
              )}

              {enableFaceTracking && !isManualCropX && streamerPreset === 'none' && (
                <div className="horizontal-framing-selector" style={{ marginTop: '0.65rem', paddingLeft: '1.6rem' }}>
                  <div style={{ fontSize: '0.78rem', color: 'var(--module-text-secondary)', marginBottom: '0.4rem', display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                    <span>{t.studio.horizontalFramingLabel || 'Horizontal Framing / Focal Point:'}</span>
                    {isAutoTrackingLoading && isPortraitTrackRatio && facecamPosition === 'auto' && autoTrackedKeyframes.length === 0 ? (
                      <span style={{
                        fontSize: '0.7rem',
                        padding: '0.15rem 0.5rem',
                        borderRadius: '4px',
                        background: 'var(--badge-warning-bg, #fef3c7)',
                        color: 'var(--badge-warning-text, #b45309)',
                        border: '1px solid var(--badge-warning-border, #fcd34d)',
                        fontWeight: 600
                      }}>
                        ⏳ {t.studio.preparingPrecisionTracking || 'Menyiapkan pelacakan presisi MP4...'}
                      </span>
                    ) : faceBox?.found && facecamPosition === 'auto' && (
                      <span style={{
                        fontSize: '0.7rem',
                        padding: '0.15rem 0.5rem',
                        borderRadius: '4px',
                        background: faceBox.type === 'salient_object' ? 'var(--badge-info-bg, #e0f2fe)' : 'var(--badge-success-bg, #dcfce7)',
                        color: faceBox.type === 'salient_object' ? 'var(--badge-info-text, #0284c7)' : 'var(--badge-success-text, #15803d)',
                        border: `1px solid ${faceBox.type === 'salient_object' ? 'var(--badge-info-border, #7dd3fc)' : 'var(--badge-success-border, #86efac)'}`,
                        fontWeight: 600
                      }}>
                        {faceBox.type === 'salient_object'
                        ? 'AI Object Focus'
                        : isPortraitTrackRatio && autoTrackedKeyframes.length > 0
                          ? (aspectRatio === '9:16_adaptive'
                              ? `AI Adaptif (${autoTrackedKeyframes.length} Segmen • Penuh ↔ Split)`
                              : autoTrackedKeyframes.length > 1
                                ? `AI Multi-Speaker (${autoTrackedKeyframes.length} Segmen${
                                    autoTrackingSource === 'mp4_precision' || autoTrackingSource === 'local_mp4'
                                      ? ' • Presisi MP4'
                                      : autoTrackingSource === 'stream_preview'
                                      ? ' • Stream Preview'
                                      : ''
                                  })`
                                : 'AI Face Focus')
                          : 'AI Face Focus'}
                      </span>
                    )}
                  </div>
                  <div className="pill-group framing-pills" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.4rem' }}>
                    {[
                      { id: 'auto', label: t.studio.framingAuto || 'AI Auto (Face & Object)' },
                      { id: 'center', label: t.studio.framingCenter || 'Center (50%)' },
                      { id: 'left', icon: <ArrowLeft size={13} />, label: t.studio.framingLeft || 'Left Focus (35%)' },
                      { id: 'right', icon: <ArrowRight size={13} />, label: t.studio.framingRight || 'Right Focus (65%)' },
                    ].map(opt => (
                      <button
                        key={opt.id}
                        type="button"
                        className={`pill-btn ${facecamPosition === opt.id ? 'active' : ''}`}
                        style={{ fontSize: '0.75rem', padding: '0.35rem 0.65rem', display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}
                        onClick={() => setFacecamPosition(opt.id as FacecamPosition)}
                      >
                        {opt.icon}
                        <span>{opt.label.replace(/^[⬅️←<\->\s]+/, '')}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
              )}

          {showLayoutFacecam && (
          /* 3. Streamer Facecam Presets */
          <div className="studio-card-group group-facecam">
            <div className="group-header">
              <span className="group-title">{t.studio.streamerTitle}</span>
            </div>
            <div className="streamer-presets-row">
              <button
                type="button"
                className={`streamer-btn ${streamerPreset === 'none' ? 'active' : ''}`}
                onClick={() => {
                  setStreamerPreset('none');
                  const defaults = getDefaultPositions(aspectRatio, titleLineCount, 'none');
                  setTitleYPercent(defaults.titleY);
                  setSubtitleYPercent(defaults.subtitleY);
                  setIsCustomTitleY(false);
                }}
              >
                {t.studio.streamerNone}
              </button>
              <button
                type="button"
                className={`streamer-btn ${streamerPreset === 'split_top_cam' ? 'active' : ''}`}
                onClick={() => {
                  setStreamerPreset('split_top_cam');
                  const defaults = getDefaultPositions(aspectRatio, titleLineCount, 'split_top_cam');
                  setTitleYPercent(defaults.titleY);
                  setSubtitleYPercent(defaults.subtitleY);
                  setIsCustomTitleY(false);
                }}
              >
                <span>{t.studio.streamerSplit}</span>
                <span className="streamer-beta-badge">{t.studio.streamerBetaTag}</span>
              </button>
              <button
                type="button"
                className={`streamer-btn ${streamerPreset === 'pip_corner' ? 'active' : ''}`}
                onClick={() => {
                  setStreamerPreset('pip_corner');
                  const defaults = getDefaultPositions(aspectRatio, titleLineCount, 'pip_corner');
                  setTitleYPercent(defaults.titleY);
                  setSubtitleYPercent(defaults.subtitleY);
                  setIsCustomTitleY(false);
                }}
              >
                <span>{t.studio.streamerPip}</span>
                <span className="streamer-beta-badge">{t.studio.streamerBetaTag}</span>
              </button>
            </div>
            <div className={`streamer-beta-notice ${streamerPreset !== 'none' ? 'is-active' : ''}`}>
              <span className="streamer-beta-badge">{t.studio.streamerBetaTag}</span>
              <span>{t.studio.streamerBetaNote}</span>
            </div>

            {streamerPreset !== 'none' && (
              <div className="streamer-facecam-position-wrap" style={{ marginTop: '0.85rem' }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.45rem' }}>
                  <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                    {t.studio.facecamPositionLabel || 'Facecam Position in Source:'}
                  </span>
                  <span style={{ fontSize: '0.72rem', color: 'var(--badge-info-text, #0284c7)', background: 'var(--badge-info-bg, #e0f2fe)', border: '1px solid var(--badge-info-border, #7dd3fc)', padding: '0.1rem 0.45rem', borderRadius: '4px', fontWeight: 600 }}>
                    {facecamPosition === 'auto' ? 'AI AUTO-DETECT' : facecamPosition.toUpperCase().replace('_', '-')}
                  </span>
                </div>
                <div className="toggle-pill-group" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
                  {[
                    { id: 'auto', label: t.studio.facecamAuto || 'Auto (AI Detect)' },
                    { id: 'bottom_right', label: t.studio.facecamBottomRight || 'Bottom-Right' },
                    { id: 'top_right', label: t.studio.facecamTopRight || 'Top-Right' },
                    { id: 'bottom_left', label: t.studio.facecamBottomLeft || 'Bottom-Left' },
                    { id: 'top_left', label: t.studio.facecamTopLeft || 'Top-Left' },
                    { id: 'center', label: t.studio.facecamCenter || 'Center' },
                  ].map(opt => (
                    <button
                      key={opt.id}
                      type="button"
                      className={`pill-btn ${facecamPosition === opt.id ? 'active' : ''}`}
                      onClick={() => setFacecamPosition(opt.id as FacecamPosition)}
                      style={{ fontSize: '0.74rem', padding: '0.25rem 0.6rem' }}
                    >
                      {opt.label}
                    </button>
                  ))}
                </div>
                <p style={{ fontSize: '0.72rem', color: 'var(--module-text-muted, #94a3b8)', marginTop: '0.35rem', margin: '0.35rem 0 0 0' }}>
                  {t.studio.facecamHint || 'Tip: Select your webcam corner if auto-detection misses dark rooms or VTuber avatars.'}
                </p>
              </div>
            )}
          </div>
          )}
        </>
      )}

      {/* TAB 3: Title / Hook Banner */}
      {(activeSettingsTab === 'title' || activeSettingsTab === 'all') && (
        <>
          {/* 4. Title / Hook Banner */}
          <div className="studio-card-group group-title-banner">
            <div className="group-header">
              <span className="group-title">{t.studio.titleBannerTitle}</span>
              <span className="group-badge">
                {t.studio.customYBadge(safeTitleY)}
              </span>
            </div>

            {/* Visibility Selector */}
            <div className="title-inputs-row" style={{ alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.65rem' }}>
              <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                {t.studio.titleVisibilityLabel || "Title Display:"}
              </span>
              <select
                className="studio-select"
                value={titlePosition}
                onChange={e => setTitlePosition(e.target.value as TitlePosition)}
                style={{ minWidth: '130px' }}
              >
                <option value="auto">{t.studio.titleVisible}</option>
                <option value="none">{t.studio.titleDisabled}</option>
              </select>
            </div>

            {titlePosition === 'none' && (
              <div className="subtitles-disabled-notice-box" style={{ marginBottom: '0.75rem' }}>
                <span>[!] {t.studio.titleDisabledNotice || "Headline hook & title banner are disabled. Live preview and final export will have no hook banner."}</span>
              </div>
            )}

            {/* Hook Mode Selector (Normal Hook Banner vs Hook Teaser Frame Template) */}
            {showTitleHookText && titlePosition !== 'none' && (
              <div style={{ marginBottom: '1rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.45rem' }}>
                  <span style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--module-text-primary)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                    <span>⚡ Mode & Template Hook Pembuka:</span>
                  </span>
                  <span className="badge" style={{ fontSize: '0.68rem', padding: '0.12rem 0.5rem', background: hookMode === 'teaser_frame' ? 'var(--badge-info-bg, #e0f2fe)' : 'var(--bg-control, #f1f5f9)', color: hookMode === 'teaser_frame' ? 'var(--badge-info-text, #0284c7)' : 'var(--text-secondary)', border: hookMode === 'teaser_frame' ? '1px solid var(--badge-info-border, #7dd3fc)' : '1px solid var(--border-color, #cbd5e1)' }}>
                    {hookMode === 'teaser_frame' ? '🎬 Teaser Frame Aktif' : '🏷️ Banner Normal'}
                  </span>
                </div>

                <div className="hook-mode-toggle-group">
                  <button
                    type="button"
                    className={`hook-mode-card-btn ${hookMode === 'normal' ? 'active' : ''}`}
                    onClick={() => setHookMode('normal')}
                  >
                    <div className="hook-mode-card-title">
                      <span>🏷️ Banner Standar</span>
                    </div>
                    <div className="hook-mode-card-desc">
                      Banner judul teks melayang di atas/posisi custom sepanjang video clip.
                    </div>
                  </button>

                  <button
                    type="button"
                    className={`hook-mode-card-btn ${hookMode === 'teaser_frame' ? 'active' : ''}`}
                    onClick={() => setHookMode('teaser_frame')}
                  >
                    <div className="hook-mode-card-title">
                      <span>🎬 Teaser Frame (Template)</span>
                    </div>
                    <div className="hook-mode-card-desc">
                      Opening still frame momen menarik + Hook di tengah & 5 efek transisi epik!
                    </div>
                  </button>
                </div>

                {/* Sub-Panel Options for Hook Teaser Frame */}
                {hookMode === 'teaser_frame' && (
                  <div className="hook-teaser-config-box">
                    {/* 1. Visible Duration Slider */}
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
                        <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                          ⏱️ Durasi Pembuka Teaser (Visible Duration):
                        </span>
                        <span className="badge" style={{ fontSize: '0.74rem', fontWeight: 700, color: 'var(--primary, #833ab4)' }}>
                          {hookTeaserDuration.toFixed(1)} Detik
                        </span>
                      </div>
                      <input
                        type="range"
                        min="1"
                        max="10"
                        step="0.5"
                        value={hookTeaserDuration}
                        onChange={(e) => setHookTeaserDuration(Number(e.target.value))}
                        className="position-slider"
                        style={{ '--slider-progress': `${((hookTeaserDuration - 1) / 9) * 100}%` } as React.CSSProperties}
                      />
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.65rem', color: 'var(--text-muted, #94a3b8)', marginTop: '0.2rem' }}>
                        <span>1 Detik</span>
                        <span>5 Detik (Default)</span>
                        <span>10 Detik</span>
                      </div>
                    </div>

                    {/* 2. 5 Efek Transisi Video Utama */}
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                        <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                          🎭 Pilihan Efek Transisi ke Video Utama:
                        </span>
                        <span style={{ fontSize: '0.7rem', color: 'var(--text-muted)' }}>
                          Di detik ke-{hookTeaserDuration.toFixed(1)}s
                        </span>
                      </div>

                      <div className="transition-cards-grid">
                        {[
                          { id: 'split', icon: '🚪', name: 'Membelah Dua', desc: 'Pintu slide kiri-kanan' },
                          { id: 'shatter', icon: '💥', name: 'Retak & Pecah', desc: 'Pecah kaca berkeping' },
                          { id: 'zoom', icon: '⚡', name: 'Impact Zoom', desc: 'Smash zoom tembus' },
                          { id: 'flash', icon: '🌟', name: 'Kilatan Cahaya', desc: 'White light flare' },
                          { id: 'cut', icon: '✂️', name: 'Cut Langsung', desc: 'Potongan instan' },
                        ].map((trans) => (
                          <button
                            key={trans.id}
                            type="button"
                            className={`transition-card-btn ${hookTeaserTransition === trans.id ? 'active' : ''}`}
                            onClick={() => setHookTeaserTransition(trans.id as HookTeaserTransitionOption)}
                          >
                            <span className="transition-card-icon">{trans.icon}</span>
                            <span className="transition-card-name">{trans.name}</span>
                            <span className="transition-card-sub">{trans.desc}</span>
                          </button>
                        ))}
                      </div>
                    </div>

                    {/* 3. Momen Frame Menarik yang Dijadikan Gambar Diam */}
                    <div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
                        <span style={{ fontSize: '0.78rem', fontWeight: 600, color: 'var(--text-primary)' }}>
                          📸 Frame Momen Menarik Video:
                        </span>
                        <span style={{ fontSize: '0.72rem', color: 'var(--primary, #833ab4)', fontWeight: 600 }}>
                          Detik ke-+{hookTeaserFrameTime.toFixed(1)}s dari klip (total: {formatTimestamp(clipStart + hookTeaserFrameTime)})
                        </span>
                      </div>

                      <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="pill-btn"
                          onClick={() => {
                            const rawT = directVideoRef.current ? toAbsTime(directVideoRef.current.currentTime) : (currentTime ?? clipStart);
                            const relT = Math.max(0, Math.round((rawT - clipStart) * 10) / 10);
                            setHookTeaserFrameTime(relT);
                            if (directVideoRef.current && directVideoRef.current.readyState >= 2) {
                              try {
                                const v = directVideoRef.current;
                                const canvas = document.createElement('canvas');
                                canvas.width = v.videoWidth || 1080;
                                canvas.height = v.videoHeight || 1920;
                                const ctx = canvas.getContext('2d');
                                if (ctx) {
                                  ctx.drawImage(v, 0, 0, canvas.width, canvas.height);
                                  setTeaserAutoSnapshotUrl(canvas.toDataURL('image/jpeg', 0.9));
                                }
                              } catch (e) {
                                console.warn('Frame snapshot capture error:', e);
                              }
                            }
                          }}
                          style={{ fontSize: '0.74rem', padding: '0.3rem 0.65rem', display: 'flex', alignItems: 'center', gap: '0.35rem' }}
                        >
                          <span>🎯 Ambil Detik Player Sekarang (+{Math.max(0, ((directVideoRef.current ? toAbsTime(directVideoRef.current.currentTime) : (currentTime ?? clipStart)) - clipStart)).toFixed(1)}s dari klip)</span>
                        </button>

                        <button
                          type="button"
                          className={`pill-btn ${hookTeaserFrameTime === 0 ? 'active' : ''}`}
                          onClick={() => {
                            setHookTeaserFrameTime(0);
                            seekDirectVideosAbs(clipStart, false);
                          }}
                          style={{ fontSize: '0.72rem', padding: '0.3rem 0.55rem' }}
                        >
                          Awal (0s)
                        </button>

                        <button
                          type="button"
                          className={`pill-btn ${hookTeaserFrameTime === 2 ? 'active' : ''}`}
                          onClick={() => {
                            setHookTeaserFrameTime(2);
                            seekDirectVideosAbs(clipStart + 2, false);
                          }}
                          style={{ fontSize: '0.72rem', padding: '0.3rem 0.55rem' }}
                        >
                          Detik ke-2
                        </button>

                        <label className="pill-btn" style={{ fontSize: '0.72rem', padding: '0.3rem 0.55rem', cursor: 'pointer', display: 'inline-flex', alignItems: 'center', gap: '0.3rem' }}>
                          <input
                            type="file"
                            accept="image/*"
                            style={{ display: 'none' }}
                            onChange={handleTeaserImageUpload}
                            disabled={isUploadingTeaserImage}
                          />
                          <span>{isUploadingTeaserImage ? 'Uploading...' : hookTeaserCustomImageUrl ? '🖼️ Ganti Poster' : '📁 Upload Custom Poster'}</span>
                        </label>

                        {hookTeaserCustomImageUrl && (
                          <button
                            type="button"
                            className="pill-btn"
                            onClick={handleRemoveTeaserImage}
                            style={{ fontSize: '0.72rem', padding: '0.3rem 0.45rem', color: '#ef4444' }}
                            title="Hapus poster custom & gunakan frame video"
                          >
                            ✕
                          </button>
                        )}
                      </div>
                    </div>

                    {/* 4. Estafet Bersih & Penjelasan Otomatis */}
                    <div style={{ background: 'var(--badge-info-bg, #f0f9ff)', border: '1px solid var(--badge-info-border, #bae6fd)', borderRadius: '8px', padding: '0.65rem 0.85rem', fontSize: '0.74rem', color: 'var(--text-body, #334155)', lineHeight: 1.5 }}>
                      <strong style={{ color: 'var(--badge-info-text, #0284c7)', display: 'block', marginBottom: '0.25rem' }}>
                        ✨ Aturan Estafet Bersih & Sinkronisasi Video:
                      </strong>
                      1. <strong>Detik 0 s/d {hookTeaserDuration.toFixed(1)}s</strong>: Still frame ditampilkan dengan Hook Title <strong>tepat di tengah</strong> (Center). Watermark & subtitle <strong>100% OFF</strong>, dan suara percakapan video utama <strong>hening</strong> (hanya Hook SFX & BGM yang berbunyi).<br/>
                      2. <strong>Detik ke-{hookTeaserDuration.toFixed(1)}s</strong>: Efek transisi aktif, video mulai bergerak, suara percakapan dimulai utuh dari kata pertama, subtitle muncul, dan watermark langsung <strong>ON</strong>!
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Prefix & Suffix Controls */}
            {titlePosition !== 'none' && (
              <>
                {showTitleHookText && (
                  <>
                {/* Active Clip Title Customizer */}
                <div className="hook-clip-title-input-wrap" style={{ marginBottom: '0.75rem', width: '100%' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.35rem' }}>
                    <label className="hook-input-label" style={{ margin: 0, fontWeight: 500, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                      // {t.studio.clipTitleEditLabel || "Hook Title (Active Clip):"}
                    </label>
                    {currentCustomTitle !== undefined && currentCustomTitle.trim() !== '' && currentCustomTitle !== (currentPreviewClip?.title_suggestion || currentPreviewClip?.title) && (
                      <button
                        type="button"
                        className="reset-title-link-btn"
                        onClick={() => {
                          setCustomClipTitles(prev => {
                            const next = { ...prev };
                            delete next[currentClipKey];
                            return next;
                          });
                        }}
                        style={{
                          background: 'none',
                          border: 'none',
                          color: 'var(--module-accent-violet, var(--primary, #833ab4))',
                          fontSize: '0.74rem',
                          fontWeight: 600,
                          cursor: 'pointer',
                          padding: 0,
                          textDecoration: 'underline'
                        }}
                      >
                        ↺ {t.studio.resetToAiTitle || "Reset to AI Title"}
                      </button>
                    )}
                  </div>
                  <input
                    type="text"
                    className="studio-text-input"
                    style={{ width: '100%', boxSizing: 'border-box' }}
                    placeholder={currentPreviewClip?.title_suggestion || currentPreviewClip?.title || t.studio.titlePlaceholder}
                    value={currentCustomTitle !== undefined ? currentCustomTitle : (currentPreviewClip?.title_suggestion || currentPreviewClip?.title || '')}
                    onChange={e => {
                      const val = e.target.value;
                      setCustomClipTitles(prev => ({
                        ...prev,
                        [currentClipKey]: val
                      }));
                    }}
                  />
                </div>

                <div className="hook-prefix-suffix-grid">
                  <div className="hook-input-col">
                    <label className="hook-input-label">{t.studio.titlePrefixLabel}</label>
                    <input
                      type="text"
                      className="studio-text-input"
                      placeholder={t.studio.titlePrefixPlaceholder}
                      value={titlePrefix}
                      onChange={e => setTitlePrefix(e.target.value)}
                    />
                  </div>
                  <div className="hook-input-col">
                    <label className="hook-input-label">{t.studio.titleSuffixLabel}</label>
                    <input
                      type="text"
                      className="studio-text-input"
                      placeholder={t.studio.titleSuffixPlaceholder}
                      value={titleSuffix}
                      onChange={e => setTitleSuffix(e.target.value)}
                    />
                  </div>
                </div>

                {/* Combined Banner Preview Info */}
                <div className="hook-banner-preview-box">
                  <div className="hook-base-badge">
                    <span className="badge-tag">{t.studio.titleBaseHookBadge}:</span>
                    <span className="badge-text" title={baseClipHookTitle}>{baseClipHookTitle}</span>
                  </div>
                  <div className="hook-combined-result">
                    <span className="combined-label">{t.studio.titleFullPreview}</span>
                    <span className="combined-text">
                      {titlePrefix && <span className="pfx-highlight">{titlePrefix}</span>}
                      <span className="base-highlight">{baseClipHookTitle}</span>
                      {titleSuffix && <span className="sfx-highlight">{titleSuffix}</span>}
                    </span>
                  </div>
                </div>

                {/* Batch Helper Note */}
                <div style={{ marginTop: '0.5rem', fontSize: '0.74rem', color: 'var(--module-text-muted, #94a3b8)', lineHeight: 1.4 }}>
                  {t.studio.batchTitleNote}
                </div>

                {/* Jumlah Baris Teks Hook & Proteksi Layar (Anti-Clipping) */}
                <div className="studio-sub-toggle" style={{ marginTop: '0.75rem', flexDirection: 'column', alignItems: 'stretch' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                    <span className="sub-toggle-label" style={{ margin: 0, fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                      // Jumlah Baris Teks Hook:
                    </span>
                    <span className="badge" style={{ fontSize: '0.68rem', padding: '0.1rem 0.45rem', opacity: 0.85 }}>
                      {titleLinesMode === 'auto' ? 'Auto Dinamis' : `${titleLinesMode} Baris`}
                    </span>
                  </div>
                  <div className="toggle-pill-group">
                    <button
                      type="button"
                      className={`pill-btn ${titleLinesMode === 'auto' ? 'active' : ''}`}
                      onClick={() => setTitleLinesMode('auto')}
                    >
                      Auto Dinamis
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${titleLinesMode === '1' ? 'active' : ''}`}
                      onClick={() => setTitleLinesMode('1')}
                    >
                      1 Baris
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${titleLinesMode === '2' ? 'active' : ''}`}
                      onClick={() => setTitleLinesMode('2')}
                    >
                      2 Baris
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${titleLinesMode === '3' ? 'active' : ''}`}
                      onClick={() => setTitleLinesMode('3')}
                    >
                      3 Baris
                    </button>
                  </div>
                  <div style={{ marginTop: '0.35rem', fontSize: '0.72rem', color: 'var(--module-text-muted, #94a3b8)' }}>
                    {titleLinesMode === '1' 
                      ? 'Mode 1 Baris: Font otomatis mengecil jika teks panjang agar tidak terpotong canvas.' 
                      : 'Teks panjang otomatis dibungkus rapi sesuai pilihan dan aman dari batas layar.'}
                  </div>
                </div>
                  </>
                )}

                {showTitleStylePos && (
                  <>
                {/* Background Kotak Judul / Hook (Pill Box) */}
                <div className="studio-sub-toggle" style={{ marginTop: '0.75rem', flexDirection: 'column', alignItems: 'stretch' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                    <span className="sub-toggle-label" style={{ margin: 0, fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                      // Background Kotak Judul / Hook:
                    </span>
                    <label className="toggle-switch" style={{ display: 'inline-flex', alignItems: 'center', cursor: 'pointer', gap: '0.4rem' }}>
                      <input
                        type="checkbox"
                        checked={titleBgEnabled}
                        onChange={(e) => setTitleBgEnabled(e.target.checked)}
                        style={{ cursor: 'pointer' }}
                      />
                      <span style={{ fontSize: '0.75rem', fontWeight: 600, color: titleBgEnabled ? 'var(--module-accent-violet, var(--primary, #833ab4))' : 'var(--module-text-muted)' }}>
                        {titleBgEnabled ? 'Aktif' : 'Nonaktif'}
                      </span>
                    </label>
                  </div>
                  {titleBgEnabled && (
                    <div style={{ background: 'var(--bg-surface-subtle, #f8fafc)', border: '1px solid var(--border-muted, #e2e8f0)', borderRadius: '8px', padding: '0.65rem 0.75rem', marginTop: '0.35rem' }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.5rem', flexWrap: 'wrap', gap: '0.4rem' }}>
                        <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Warna Box:</span>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                          {[
                            { label: 'Hitam', hex: '#000000' },
                            { label: 'Merah', hex: '#ef4444' },
                            { label: 'Biru', hex: '#1e3a8a' },
                            { label: 'Kuning', hex: '#eab308' },
                          ].map(c => (
                            <button
                              key={c.hex}
                              type="button"
                              className={`pill-btn ${titleBgColor.toLowerCase() === c.hex.toLowerCase() ? 'active' : ''}`}
                              onClick={() => setTitleBgColor(c.hex)}
                              style={{ fontSize: '0.7rem', padding: '0.15rem 0.45rem', display: 'flex', alignItems: 'center', gap: '0.3rem' }}
                            >
                              <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: c.hex, display: 'inline-block', border: '1px solid rgba(255,255,255,0.4)' }} />
                              {c.label}
                            </button>
                          ))}
                          <input
                            type="color"
                            value={titleBgColor}
                            onChange={(e) => setTitleBgColor(e.target.value)}
                            style={{ width: '26px', height: '24px', padding: 0, border: 'none', borderRadius: '4px', cursor: 'pointer', background: 'transparent' }}
                            title="Pilih warna custom"
                          />
                        </div>
                      </div>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                          <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Transparansi / Opasitas:</span>
                          <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{titleBgOpacity}%</span>
                        </div>
                        <input
                          type="range"
                          min="40"
                          max="100"
                          step="5"
                          value={titleBgOpacity}
                          onChange={(e) => setTitleBgOpacity(Number(e.target.value))}
                          className="position-slider"
                          style={{ '--slider-progress': `${Math.max(0, Math.min(100, ((titleBgOpacity - 40) / 60) * 100))}%` } as React.CSSProperties}
                        />
                      </div>
                    </div>
                  )}
                </div>

                {/* Outline (Garis Tepi) Judul / Hook */}
                <div style={{
                  margin: '0.75rem 0',
                  padding: '0.75rem 0.85rem',
                  background: 'var(--bg-surface-subtle, #f8fafc)',
                  border: '1px solid var(--border-muted, #e2e8f0)',
                  borderRadius: '6px',
                }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.5rem' }}>
                    <span style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                      <span>✏️ Outline / Garis Tepi Hook:</span>
                    </span>
                    <span style={{ fontSize: '0.75rem', fontWeight: 600, color: titleOutlineWidth > 0 ? 'var(--primary, #833ab4)' : 'var(--text-muted)' }}>
                      {titleOutlineWidth > 0 ? `${titleOutlineWidth}px` : 'Nonaktif (0px)'}
                    </span>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.4rem' }}>
                      <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Warna Outline:</span>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                        {[
                          { label: 'Hitam', hex: '#000000' },
                          { label: 'Putih', hex: '#ffffff' },
                          { label: 'Merah', hex: '#ef4444' },
                          { label: 'Emas', hex: '#f59e0b' },
                        ].map(c => (
                          <button
                            key={c.hex}
                            type="button"
                            className={`pill-btn ${titleOutlineColor.toLowerCase() === c.hex.toLowerCase() ? 'active' : ''}`}
                            onClick={() => setTitleOutlineColor(c.hex)}
                            style={{ fontSize: '0.7rem', padding: '0.15rem 0.45rem', display: 'flex', alignItems: 'center', gap: '0.3rem' }}
                          >
                            <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: c.hex, display: 'inline-block', border: '1px solid rgba(255,255,255,0.4)' }} />
                            {c.label}
                          </button>
                        ))}
                        <input
                          type="color"
                          value={titleOutlineColor}
                          onChange={(e) => setTitleOutlineColor(e.target.value)}
                          style={{ width: '26px', height: '24px', padding: 0, border: 'none', borderRadius: '4px', cursor: 'pointer', background: 'transparent' }}
                          title="Pilih warna custom outline hook"
                        />
                      </div>
                    </div>

                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Ketebalan Garis Tepi:</span>
                        <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{titleOutlineWidth} px</span>
                      </div>
                      <input
                        type="range"
                        min="0"
                        max="10"
                        step="1"
                        value={titleOutlineWidth}
                        onChange={(e) => setTitleOutlineWidth(Number(e.target.value))}
                        className="position-slider"
                        style={{ '--slider-progress': `${(titleOutlineWidth / 10) * 100}%` } as React.CSSProperties}
                      />
                    </div>
                  </div>
                </div>

                {/* Title Duration Option */}
                <div className="studio-sub-toggle" style={{ marginTop: '0.75rem' }}>
                  <span className="sub-toggle-label">{t.studio.titleDurationLabel}</span>
                  <div className="toggle-pill-group">
                    <button
                      type="button"
                      className={`pill-btn ${titleDuration === 'entire' ? 'active' : ''}`}
                      onClick={() => setTitleDuration('entire')}
                    >
                      {t.studio.durationEntire}
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${titleDuration === '5s' ? 'active' : ''}`}
                      onClick={() => setTitleDuration('5s')}
                    >
                      {t.studio.duration5s}
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${titleDuration === '10s' ? 'active' : ''}`}
                      onClick={() => setTitleDuration('10s')}
                    >
                      {t.studio.duration10s}
                    </button>
                  </div>
                </div>

                {/* Title Font Family with Dedicated Dropzone */}
                <div className="studio-font-section">
                  <div className="font-section-header">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                      <span className="sub-toggle-label" style={{ margin: 0, fontWeight: 600, color: 'var(--text-secondary)' }}>
                        // {t.studio.titleFontFamily || "Title Font Family"}
                      </span>
                      <span className="badge" style={{ fontSize: '0.68rem', padding: '0.1rem 0.45rem', opacity: 0.85 }}>
                        {titleFont}
                      </span>
                    </div>
                  </div>

                  {/* Title Font Pills List */}
                  <div className="toggle-pill-group" style={{ flexWrap: 'wrap', width: '100%' }}>
                    {availableFonts.map(font => (
                      <button
                        key={`title-font-${font.name}`}
                        type="button"
                        className={`pill-btn ${titleFont === font.name ? 'active' : ''}`}
                        onClick={() => setTitleFont(font.name)}
                        style={{
                          fontFamily: getFontFamilyWithFallback(font.name),
                          fontSize: '0.78rem',
                          fontWeight: getFontWeightForFamily(font.name),
                        }}
                      >
                        {font.name}
                        {font.is_custom && <span style={{ marginLeft: '4px', fontSize: '0.62rem', opacity: 0.85, color: '#fbbf24' }}>[*]</span>}
                      </button>
                    ))}
                  </div>

                  {/* Title Font Drag & Drop Dropzone */}
                  <div
                    className={`font-dropzone ${isTitleFontDragging ? 'drag-over' : ''}`}
                    onClick={() => titleFontInputRef.current?.click()}
                    onDragOver={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      setIsTitleFontDragging(true);
                    }}
                    onDragLeave={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      setIsTitleFontDragging(false);
                    }}
                    onDrop={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      setIsTitleFontDragging(false);
                      const file = e.dataTransfer.files?.[0];
                      if (file) handleUploadFont(file, 'title');
                    }}
                    title="Drag and drop or click to upload custom font file (.ttf, .otf, .woff, .woff2)"
                  >
                    <input
                      ref={titleFontInputRef}
                      type="file"
                      accept=".ttf,.otf,.woff,.woff2"
                      style={{ display: 'none' }}
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) handleUploadFont(file, 'title');
                        e.target.value = '';
                      }}
                      disabled={isUploadingFont}
                    />
                    <span className="font-dropzone-icon">
                      {isUploadingFont ? '[...]' : isTitleFontDragging ? 'v' : '[+]'}
                    </span>
                    <div className="font-dropzone-text">
                      <span className="font-dropzone-title">
                        {isUploadingFont ? (t.studio.uploadingFont || 'Uploading font...') : (t.studio.dropFontHint || 'Upload Custom Font (.ttf, .otf, .woff, .woff2)')}
                      </span>
                      <span className="font-dropzone-desc">
                        {t.studio.dropFontSub || 'Drag & drop font file here or click to browse'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Title Text Size Option with Uncapped Manual Pixel Input */}
                <div className="studio-sub-toggle" style={{ marginTop: '0.75rem' }}>
                  <span className="sub-toggle-label">{t.studio.titleFontSize || "Title Text Size:"}</span>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                    <div className="toggle-pill-group">
                      <button
                        type="button"
                        className={`pill-btn ${titleFontSize === 'small' ? 'active' : ''}`}
                        onClick={() => {
                          setTitleFontSize('small');
                          setTitleFontSizePx(50);
                        }}
                      >
                        {t.studio.sizeSmall} (50px)
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${titleFontSize === 'medium' ? 'active' : ''}`}
                        onClick={() => {
                          setTitleFontSize('medium');
                          setTitleFontSizePx(75);
                        }}
                      >
                        {t.studio.sizeMedium} (75px)
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${titleFontSize === 'big' ? 'active' : ''}`}
                        onClick={() => {
                          setTitleFontSize('big');
                          setTitleFontSizePx(100);
                        }}
                      >
                        {t.studio.sizeBig} (100px)
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${titleFontSize === 'custom' ? 'active' : ''}`}
                        onClick={() => setTitleFontSize('custom')}
                      >
                        {t.studio.sizeCustom || 'Custom'}
                      </button>
                    </div>
                    {/* Manual Numeric PX Input (Unlimited, 1 - 1000px) */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
                      <input
                        type="number"
                        min="1"
                        max="1000"
                        step="1"
                        value={titleFontSizePx || ''}
                        placeholder="px"
                        onChange={(e) => {
                          const raw = e.target.value;
                          if (raw === '') {
                            setTitleFontSizePx(0);
                            setTitleFontSize('custom');
                            return;
                          }
                          const num = parseInt(raw, 10);
                          const val = isNaN(num) ? 0 : Math.max(1, Math.min(1000, num));
                          setTitleFontSizePx(val);
                          setTitleFontSize('custom');
                        }}
                        className="studio-text-input"
                        style={{
                          width: '72px',
                          padding: '0.22rem 0.45rem',
                          fontSize: '0.78rem',
                          textAlign: 'center',
                          borderRadius: '6px',
                          border: titleFontSize === 'custom' ? '1px solid var(--primary, #833ab4)' : '1px solid var(--border-color, #cbd5e1)',
                        }}
                        title="Enter custom title font size in pixels (px, 1 - 1000)"
                      />
                      <span style={{ fontSize: '0.74rem', color: 'var(--module-text-muted)', fontWeight: 600 }}>px</span>
                    </div>
                  </div>
                </div>

                {/* Title Letter Style Option */}
                <div className="studio-sub-toggle" style={{ marginTop: '0.75rem' }}>
                  <span className="sub-toggle-label">{t.studio.titleLetterStyle || "Title Letter Style:"}</span>
                  <div className="toggle-pill-group">
                    <button
                      type="button"
                      className={`pill-btn ${titleTextCase === 'uppercase' ? 'active' : ''}`}
                      onClick={() => setTitleTextCase('uppercase')}
                    >
                      {t.studio.letterCaps}
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${titleTextCase === 'capitalize' ? 'active' : ''}`}
                      onClick={() => setTitleTextCase('capitalize')}
                    >
                      {t.studio.letterTitle}
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${titleTextCase === 'lowercase' ? 'active' : ''}`}
                      onClick={() => setTitleTextCase('lowercase')}
                    >
                      {t.studio.letterLower}
                    </button>
                  </div>
                </div>

                {hookMode === 'teaser_frame' ? (
                  <div style={{ background: 'var(--badge-info-bg, #f0f9ff)', border: '1px solid var(--badge-info-border, #bae6fd)', borderRadius: '8px', padding: '0.65rem 0.85rem', marginTop: '0.85rem', fontSize: '0.74rem', color: 'var(--text-body, #334155)', lineHeight: 1.45 }}>
                    <strong style={{ color: 'var(--badge-info-text, #0284c7)', display: 'block', marginBottom: '0.2rem' }}>
                      🎯 Posisi Judul Otomatis Ditengah Layar (Cover Teaser)
                    </strong>
                    Pada mode <em>Cover Frame Teaser</em>, judul hook otomatis diletakkan tepat di tengah (Center 50%, 50%) layar cover pembuka. Slider posisi atas/bawah dinonaktifkan karena judul eksklusif pada cover frame dan tidak akan menumpuk di atas video utama.
                  </div>
                ) : (
                  <>
                    {/* Title Vertical Position Controls */}
                    <div className="studio-sub-toggle" style={{ marginTop: '0.85rem', flexDirection: 'column', alignItems: 'stretch' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                        <span className="sub-toggle-label" style={{ margin: 0 }}>
                          {t.studio.titleYLabel || "// Title Vertical Position:"}
                        </span>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          <span className="badge" style={{ fontSize: '0.74rem', padding: '0.15rem 0.45rem' }}>
                            {t.studio.titleYVal(safeTitleY, titleLineCount >= 3)}
                          </span>
                          <button
                            type="button"
                            className="reset-btn"
                            onClick={handleResetTitlePosition}
                            title={t.studio.resetPositionTooltip}
                            style={{ fontSize: '0.72rem', padding: '0.15rem 0.4rem', border: '1px solid var(--border-color, #cbd5e1)', background: 'var(--bg-item, #ffffff)', color: 'var(--text-secondary, #475569)', borderRadius: '4px', cursor: 'pointer' }}
                          >
                            {t.studio.resetPosition}
                          </button>
                        </div>
                      </div>
                      <input
                        type="range"
                        min="3"
                        max={maxTitleY}
                        step="1"
                        value={safeTitleY}
                        onChange={(e) => {
                          setTitleYPercent(Number(e.target.value));
                          setIsCustomTitleY(true);
                        }}
                        className="position-slider"
                        style={{ '--slider-progress': `${Math.max(0, Math.min(100, ((safeTitleY - 3) / (maxTitleY - 3 || 1)) * 100))}%` } as React.CSSProperties}
                      />
                      <div className="quick-presets-row" style={{ display: 'flex', gap: '0.4rem', marginTop: '0.4rem', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className={`pill-btn ${safeTitleY === 8 ? 'active' : ''}`}
                          onClick={() => {
                            setTitleYPercent(8);
                            setIsCustomTitleY(true);
                          }}
                          style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                        >
                          {t.studio.quickHigh(8)}
                        </button>
                        <button
                          type="button"
                          className={`pill-btn ${safeTitleY === getDefaultPositions(aspectRatio, titleLineCount, streamerPreset).titleY ? 'active' : ''}`}
                          onClick={handleResetTitlePosition}
                          style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                        >
                          {t.studio.quickDefault(`${getDefaultPositions(aspectRatio, titleLineCount, streamerPreset).titleY}%`)}
                        </button>
                        <button
                          type="button"
                          className={`pill-btn ${safeTitleY === Math.min(22, maxTitleY) ? 'active' : ''}`}
                          onClick={() => {
                            setTitleYPercent(Math.min(22, maxTitleY));
                            setIsCustomTitleY(true);
                          }}
                          style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                        >
                          {t.studio.quickLower(Math.min(22, maxTitleY))}
                        </button>
                      </div>
                    </div>

                    {/* Title Horizontal Position Controls */}
                    <div className="studio-sub-toggle" style={{ marginTop: '0.85rem', flexDirection: 'column', alignItems: 'stretch' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                        <span className="sub-toggle-label" style={{ margin: 0 }}>
                          {t.studio.titleXLabel || "// Headline Horizontal Position:"}
                        </span>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                          <span className="badge" style={{ fontSize: '0.74rem', padding: '0.15rem 0.45rem' }}>
                            {safeTitleX}% {safeTitleX === 50 ? '(Center)' : safeTitleX < 50 ? '(Shift Left)' : '(Shift Right)'}
                          </span>
                          <button
                            type="button"
                            className="reset-btn"
                            onClick={handleResetTitleHorizontal}
                            style={{ fontSize: '0.72rem', padding: '0.15rem 0.4rem', border: '1px solid var(--border-color, #cbd5e1)', background: 'var(--bg-item, #ffffff)', color: 'var(--text-secondary, #475569)', borderRadius: '4px', cursor: 'pointer' }}
                          >
                            {t.studio.resetHorizontal || "↺ Reset Center"}
                          </button>
                        </div>
                      </div>
                      <input
                        type="range"
                        min="15"
                        max="85"
                        step="1"
                        value={safeTitleX}
                        onChange={(e) => {
                          setTitleXPercent(Number(e.target.value));
                        }}
                        className="position-slider"
                        style={{ '--slider-progress': `${Math.max(0, Math.min(100, ((safeTitleX - 15) / 70) * 100))}%` } as React.CSSProperties}
                      />
                      <div className="quick-presets-row" style={{ display: 'flex', gap: '0.4rem', marginTop: '0.4rem', flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className={`pill-btn ${safeTitleX === 30 ? 'active' : ''}`}
                          onClick={() => {
                            setTitleXPercent(30);
                            }}
                          style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                        >
                          Left (30%)
                        </button>
                        <button
                          type="button"
                          className={`pill-btn ${safeTitleX === 50 ? 'active' : ''}`}
                          onClick={handleResetTitleHorizontal}
                          style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                        >
                          Center (50%)
                        </button>
                        <button
                          type="button"
                          className={`pill-btn ${safeTitleX === 70 ? 'active' : ''}`}
                          onClick={() => {
                            setTitleXPercent(70);
                            }}
                          style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                        >
                          Right (70%)
                        </button>
                      </div>
                    </div>
                  </>
                )}
                  </>
                )}
              </>
            )}
          </div>
        </>
      )}

      {/* TAB 2: Subtitles & Captions */}
      {(activeSettingsTab === 'subtitles' || activeSettingsTab === 'all') && (
        <>
          {/* 5. Subtitle Style & Font */}
          <div className="studio-card-group group-subtitles">
            <div className="group-header">
              <span className="group-title">{t.studio.subtitlesTitle}</span>
              <span className="group-badge success-badge">{t.studio.strictlyOneLine}</span>
            </div>

            {/* Subtitle Visibility Selector */}
            <div className="title-inputs-row" style={{ alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.65rem' }}>
              <span style={{ fontSize: '0.82rem', fontWeight: 600, color: 'var(--module-text-secondary)' }}>
                {t.studio.subtitlesVisibilityLabel}
              </span>
              <select
                className="studio-select"
                value={captionStyle !== 'none' ? 'visible' : 'disabled'}
                onChange={e => {
                  const isVis = e.target.value === 'visible';
                  if (isVis) {
                    setCaptionStyle(lastActiveCaptionStyle !== 'none' ? lastActiveCaptionStyle : 'viral_pop');
                  } else {
                    if (captionStyle !== 'none') {
                      setLastActiveCaptionStyle(captionStyle);
                    }
                    setCaptionStyle('none');
                  }
                }}
                style={{ minWidth: '130px' }}
              >
                <option value="visible">{t.studio.subtitlesVisible}</option>
                <option value="disabled">{t.studio.subtitlesDisabled}</option>
              </select>
            </div>

            {captionStyle === 'none' && activeSettingsTab === 'subtitles' && subtitlesSubTab !== 'style_preset' && (
              <div className="subtitles-disabled-notice-box" style={{ marginBottom: '0.75rem' }}>
                <span>[!] {t.studio.subtitlesDisabledNotice}</span>
              </div>
            )}

            {/* Words Per Chunk (Jumlah Kata per Layar) Selector */}
            {showSubPresetMode && captionStyle !== 'none' && (
              <div style={{
                margin: '0.75rem 0',
                padding: '0.75rem 0.85rem',
                background: 'var(--bg-surface-subtle, #f8fafc)',
                border: '1px solid var(--border-muted, #e2e8f0)',
                borderRadius: '8px',
              }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.5rem' }}>
                  <span style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                    <span>💬 Kata per Tampilan (Words Per Screen):</span>
                  </span>
                  <span style={{ fontSize: '0.72rem', color: 'var(--primary, #833ab4)', fontWeight: 700, fontFamily: 'var(--font-mono)' }}>
                    {wordsPerChunk === 1 ? '1 Kata (Viral Style)' : wordsPerChunk === 2 ? '2 Kata' : wordsPerChunk === 3 ? '3 Kata' : 'Auto Dinamis (1-3)'}
                  </span>
                </div>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '0.45rem' }}>
                  {[
                    { val: 1, label: '1 Kata', sub: 'Viral Beast' },
                    { val: 2, label: '2 Kata', sub: 'Pacing Cepat' },
                    { val: 3, label: '3 Kata', sub: 'Standar' },
                    { val: 0, label: 'Auto', sub: 'Dinamis (1-3)' },
                  ].map(opt => {
                    const isActive = (wordsPerChunk ?? 0) === opt.val;
                    return (
                      <button
                        key={opt.val}
                        type="button"
                        onClick={() => {
                          setWordsPerChunk(opt.val);
                          if (currentPreviewClip) {
                            const clipKey = `${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`;
                            const existing = customClipSubtitles[clipKey];
                            if (existing && existing.length > 0) {
                              const flatWords: { word: string; start: number; end: number }[] = [];
                              existing.forEach(c => {
                                (c.words || []).forEach(w => {
                                  if (w.text) {
                                    flatWords.push({ word: w.text, start: w.start, end: w.end });
                                  }
                                });
                              });
                              if (flatWords.length > 0) {
                                const rechunked = packAcousticWordsToChunks(flatWords, currentPreviewClip.start_time, opt.val);
                                if (rechunked && rechunked.length > 0) {
                                  setCustomClipSubtitles(prev => ({ ...prev, [clipKey]: rechunked }));
                                }
                              }
                            }
                          }
                        }}
                        style={{
                          padding: '0.5rem 0.3rem',
                          borderRadius: '6px',
                          border: isActive ? '1.5px solid var(--accent-solid-hover, #6d28d9)' : '1.5px solid var(--border-color, #cbd5e1)',
                          background: isActive ? 'var(--accent-solid, #7c3aed)' : 'var(--bg-item, #ffffff)',
                          color: isActive ? '#ffffff' : 'var(--text-strong, #1e293b)',
                          cursor: 'pointer',
                          display: 'flex',
                          flexDirection: 'column',
                          alignItems: 'center',
                          gap: '0.15rem',
                          transition: 'all 0.15s ease',
                          boxShadow: isActive ? '0 3px 10px rgba(124, 58, 237, 0.35)' : '0 1px 3px rgba(0, 0, 0, 0.04)',
                        }}
                      >
                        <span style={{ fontWeight: 800, fontSize: '0.8rem', color: isActive ? '#ffffff' : 'var(--text-primary)' }}>{opt.label}</span>
                        <span style={{ fontSize: '0.62rem', color: isActive ? '#ede9fe' : 'var(--text-muted)' }}>{opt.sub}</span>
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            {/* Background Kotak Subtitle (Pill Box) */}
            {showSubPresetMode && captionStyle !== 'none' && (
              <div style={{
                margin: '0.75rem 0',
                padding: '0.75rem 0.85rem',
                background: 'var(--bg-item, #ffffff)',
                border: '1.5px solid var(--border-color, #cbd5e1)',
                borderRadius: '10px',
                boxShadow: '0 1px 4px rgba(0,0,0,0.04)',
              }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.45rem', marginBottom: '0.4rem' }}>
                  <span style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                    {t.studio.subtitleWordAnimationTitle}
                  </span>
                  <div className="toggle-pill-group" style={{ display: 'flex', gap: '0.35rem' }}>
                    {([
                      { id: 'stay', label: t.studio.subtitleWordAnimStay },
                      { id: 'pop', label: t.studio.subtitleWordAnimPop },
                    ] as const).map(opt => (
                      <button
                        key={opt.id}
                        type="button"
                        className={`pill-btn ${subtitleWordAnimation === opt.id ? 'active' : ''}`}
                        onClick={() => setSubtitleWordAnimation(opt.id)}
                        style={{ fontSize: '0.72rem', padding: '0.25rem 0.65rem' }}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>
                </div>
                <p style={{ margin: 0, fontSize: '0.71rem', color: 'var(--text-secondary)', lineHeight: 1.35 }}>
                  {t.studio.subtitleWordAnimHint}
                </p>
              </div>
            )}

            {showSubAppearance && captionStyle !== 'none' && (
              <div style={{
                margin: '0.75rem 0',
                padding: '0.75rem 0.85rem',
                background: 'var(--bg-item, #ffffff)',
                border: '1.5px solid var(--border-color, #cbd5e1)',
                borderRadius: '10px',
                boxShadow: '0 1px 4px rgba(0,0,0,0.04)',
              }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: subtitleBgEnabled ? '0.6rem' : 0 }}>
                  <span style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                    <span>🔲 Background Kotak Subtitle (Pill Box):</span>
                  </span>
                  <label className="toggle-switch" style={{ display: 'inline-flex', alignItems: 'center', cursor: 'pointer', gap: '0.4rem' }}>
                    <input
                      type="checkbox"
                      checked={subtitleBgEnabled}
                      onChange={(e) => setSubtitleBgEnabled(e.target.checked)}
                      style={{ cursor: 'pointer' }}
                    />
                    <span style={{ fontSize: '0.75rem', fontWeight: 600, color: subtitleBgEnabled ? 'var(--primary, #38bdf8)' : 'var(--text-muted)' }}>
                      {subtitleBgEnabled ? 'Aktif' : 'Nonaktif'}
                    </span>
                  </label>
                </div>
                {subtitleBgEnabled && (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem', paddingTop: '0.4rem', borderTop: '1px solid var(--border-color, #e2e8f0)' }}>
                    {/* Mode Box: Seluruh Teks vs Per Kata Karaoke */}
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.4rem' }}>
                      <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Mode Tampilan:</span>
                      <div className="toggle-pill-group" style={{ display: 'flex', gap: '0.35rem' }}>
                        <button
                          type="button"
                          className={`pill-btn ${subtitleBgMode === 'full' ? 'active' : ''}`}
                          onClick={() => setSubtitleBgMode('full')}
                          style={{ fontSize: '0.70rem', padding: '0.2rem 0.55rem' }}
                        >
                          Seluruh Baris Teks
                        </button>
                        <button
                          type="button"
                          className={`pill-btn ${subtitleBgMode === 'karaoke_word' ? 'active' : ''}`}
                          onClick={() => setSubtitleBgMode('karaoke_word')}
                          style={{ fontSize: '0.70rem', padding: '0.2rem 0.55rem' }}
                          title="Kotak background berpindah dinamis membungkus kata yang sedang diucapkan (seperti karaoke)"
                        >
                          🎤 Per Kata (Karaoke Box)
                        </button>
                      </div>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.4rem' }}>
                      <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Warna Box:</span>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                        {[
                          { label: 'Hitam', hex: '#000000' },
                          { label: 'Merah', hex: '#ef4444' },
                          { label: 'Biru', hex: '#1e3a8a' },
                          { label: 'Kuning', hex: '#eab308' },
                        ].map(c => (
                          <button
                            key={c.hex}
                            type="button"
                            className={`pill-btn ${subtitleBgColor.toLowerCase() === c.hex.toLowerCase() ? 'active' : ''}`}
                            onClick={() => setSubtitleBgColor(c.hex)}
                            style={{ fontSize: '0.7rem', padding: '0.15rem 0.45rem', display: 'flex', alignItems: 'center', gap: '0.3rem' }}
                          >
                            <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: c.hex, display: 'inline-block', border: '1px solid rgba(255,255,255,0.4)' }} />
                            {c.label}
                          </button>
                        ))}
                        <input
                          type="color"
                          value={subtitleBgColor}
                          onChange={(e) => setSubtitleBgColor(e.target.value)}
                          style={{ width: '26px', height: '24px', padding: 0, border: 'none', borderRadius: '4px', cursor: 'pointer', background: 'transparent' }}
                          title="Pilih warna custom"
                        />
                      </div>
                    </div>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem' }}>
                      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                        <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Transparansi / Opasitas:</span>
                        <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{subtitleBgOpacity}%</span>
                      </div>
                      <input
                        type="range"
                        min="40"
                        max="100"
                        step="5"
                        value={subtitleBgOpacity}
                        onChange={(e) => setSubtitleBgOpacity(Number(e.target.value))}
                        className="position-slider"
                        style={{ '--slider-progress': `${Math.max(0, Math.min(100, ((subtitleBgOpacity - 40) / 60) * 100))}%` } as React.CSSProperties}
                      />
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Outline (Garis Tepi) Subtitle */}
            {showSubAppearance && captionStyle !== 'none' && (
              <div style={{
                margin: '0.75rem 0',
                padding: '0.75rem 0.85rem',
                background: 'var(--bg-item, #ffffff)',
                border: '1.5px solid var(--border-color, #cbd5e1)',
                borderRadius: '10px',
                boxShadow: '0 1px 4px rgba(0,0,0,0.04)',
              }}>
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.5rem' }}>
                  <span style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                    <span>✏️ Outline / Garis Tepi Subtitle:</span>
                  </span>
                  <span style={{ fontSize: '0.75rem', fontWeight: 600, color: subtitleOutlineWidth > 0 ? 'var(--primary, #38bdf8)' : 'var(--text-muted)' }}>
                    {subtitleOutlineWidth > 0 ? `${subtitleOutlineWidth}px` : 'Nonaktif (0px)'}
                  </span>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.6rem' }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.4rem' }}>
                    <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Warna Outline:</span>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                      {[
                        { label: 'Hitam', hex: '#000000' },
                        { label: 'Putih', hex: '#ffffff' },
                        { label: 'Kuning', hex: '#facc15' },
                        { label: 'Biru', hex: '#1e3a8a' },
                      ].map(c => (
                        <button
                          key={c.hex}
                          type="button"
                          className={`pill-btn ${subtitleOutlineColor.toLowerCase() === c.hex.toLowerCase() ? 'active' : ''}`}
                          onClick={() => setSubtitleOutlineColor(c.hex)}
                          style={{ fontSize: '0.7rem', padding: '0.15rem 0.45rem', display: 'flex', alignItems: 'center', gap: '0.3rem' }}
                        >
                          <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: c.hex, display: 'inline-block', border: '1px solid rgba(255,255,255,0.4)' }} />
                          {c.label}
                        </button>
                      ))}
                      <input
                        type="color"
                        value={subtitleOutlineColor}
                        onChange={(e) => setSubtitleOutlineColor(e.target.value)}
                        style={{ width: '26px', height: '24px', padding: 0, border: 'none', borderRadius: '4px', cursor: 'pointer', background: 'transparent' }}
                        title="Pilih warna custom outline subtitle"
                      />
                    </div>
                  </div>

                  <div style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                      <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Ketebalan Garis Tepi:</span>
                      <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{subtitleOutlineWidth} px</span>
                    </div>
                    <input
                      type="range"
                      min="0"
                      max="8"
                      step="1"
                      value={subtitleOutlineWidth}
                      onChange={(e) => setSubtitleOutlineWidth(Number(e.target.value))}
                      className="position-slider"
                      style={{ '--slider-progress': `${(subtitleOutlineWidth / 8) * 100}%` } as React.CSSProperties}
                    />
                  </div>
                </div>
              </div>
            )}

            {showSubPresetMode && (
              <>
            {captionStyle === 'none' && (
              <div className="subtitles-disabled-notice-box" style={{ marginBottom: '0.75rem' }}>
                <span>[!] {t.studio.subtitlesDisabledNotice}</span>
              </div>
            )}

            <div className={`caption-styles-grid ${captionStyle === 'none' ? 'subtitles-dimmed' : ''}`} style={{ fontFamily: captionFont }}>
              <button
                type="button"
                className={`caption-style-card viral-pop ${captionStyle === 'viral_pop' ? 'active' : ''}`}
                onClick={() => {
                  setCaptionStyle('viral_pop');
                  setLastActiveCaptionStyle('viral_pop');
                }}
              >
                <div className="caption-preview-text">
                  VIRAL <span className="pop-yellow">POP</span>
                </div>
                <span className="caption-style-sub">{t.studio.styleViralPopSub}</span>
              </button>

              <button
                type="button"
                className={`caption-style-card beast-punch ${captionStyle === 'beast_punch' ? 'active' : ''}`}
                onClick={() => {
                  setCaptionStyle('beast_punch');
                  setLastActiveCaptionStyle('beast_punch');
                }}
              >
                <div className="caption-preview-text">
                  BEAST <span className="pop-green">PUNCH</span>
                </div>
                <span className="caption-style-sub">{t.studio.styleBeastPunchSub}</span>
              </button>

              <button
                type="button"
                className={`caption-style-card cyber-violet ${captionStyle === 'cyber_violet' ? 'active' : ''}`}
                onClick={() => {
                  setCaptionStyle('cyber_violet');
                  setLastActiveCaptionStyle('cyber_violet');
                }}
              >
                <div className="caption-preview-text">
                  CYBER <span className="pop-violet">VIOLET</span>
                </div>
                <span className="caption-style-sub">{t.studio.styleCyberVioletSub}</span>
              </button>

              <button
                type="button"
                className={`caption-style-card fire-red ${captionStyle === 'fire_red' ? 'active' : ''}`}
                onClick={() => {
                  setCaptionStyle('fire_red');
                  setLastActiveCaptionStyle('fire_red');
                }}
              >
                <div className="caption-preview-text">
                  FIRE <span className="pop-red">CRIMSON</span>
                </div>
                <span className="caption-style-sub">{t.studio.styleFireRedSub}</span>
              </button>

              <button
                type="button"
                className={`caption-style-card electric-cyan ${captionStyle === 'electric_cyan' ? 'active' : ''}`}
                onClick={() => {
                  setCaptionStyle('electric_cyan');
                  setLastActiveCaptionStyle('electric_cyan');
                }}
              >
                <div className="caption-preview-text">
                  ELECTRIC <span className="pop-cyan">CYAN</span>
                </div>
                <span className="caption-style-sub">{t.studio.styleElectricCyanSub}</span>
              </button>

              <button
                type="button"
                className={`caption-style-card golden-aura ${captionStyle === 'golden_aura' ? 'active' : ''}`}
                onClick={() => {
                  setCaptionStyle('golden_aura');
                  setLastActiveCaptionStyle('golden_aura');
                }}
              >
                <div className="caption-preview-text">
                  GOLDEN <span className="pop-gold">AURA</span>
                </div>
                <span className="caption-style-sub">{t.studio.styleGoldenAuraSub}</span>
              </button>

              <button
                type="button"
                className={`caption-style-card clean-minimal ${captionStyle === 'clean_minimal' ? 'active' : ''}`}
                onClick={() => {
                  setCaptionStyle('clean_minimal');
                  setLastActiveCaptionStyle('clean_minimal');
                }}
              >
                <div className="caption-preview-text">
                  <span className="minimal-pill">{t.studio.styleCleanMinimal}</span>
                </div>
                <span className="caption-style-sub">{t.studio.styleCleanMinimalSub}</span>
              </button>

              <button
                type="button"
                className={`caption-style-card none ${captionStyle === 'none' ? 'active' : ''}`}
                onClick={() => setCaptionStyle('none')}
              >
                <div className="caption-preview-text">{t.studio.styleNone}</div>
                <span className="caption-style-sub">{t.studio.styleNoneSub}</span>
              </button>
            </div>
              </>
            )}

            {captionStyle !== 'none' && (
              <>
                {showSubAppearance && (
                  <>
                {/* Subtitle Font Family with Dedicated Dropzone */}
                <div className="studio-font-section">
                  <div className="font-section-header">
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem' }}>
                      <span className="sub-toggle-label" style={{ margin: 0, fontWeight: 600, color: 'var(--text-secondary)' }}>
                        // {t.studio.fontFamily}
                      </span>
                      <span className="badge" style={{ fontSize: '0.68rem', padding: '0.1rem 0.45rem', opacity: 0.85 }}>
                        {captionFont}
                      </span>
                    </div>
                  </div>

                  {/* Subtitle Font Pills List */}
                  <div className="toggle-pill-group" style={{ flexWrap: 'wrap', width: '100%' }}>
                    {availableFonts.map(font => (
                      <button
                        key={`sub-font-${font.name}`}
                        type="button"
                        className={`pill-btn ${captionFont === font.name ? 'active' : ''}`}
                        onClick={() => setCaptionFont(font.name)}
                        style={{
                          fontFamily: getFontFamilyWithFallback(font.name),
                          fontSize: '0.78rem',
                          fontWeight: getFontWeightForFamily(font.name),
                        }}
                      >
                        {font.name}
                        {font.is_custom && <span style={{ marginLeft: '4px', fontSize: '0.62rem', opacity: 0.85, color: '#fbbf24' }}>[*]</span>}
                      </button>
                    ))}
                  </div>

                  {/* Subtitle Font Drag & Drop Dropzone */}
                  <div
                    className={`font-dropzone ${isSubFontDragging ? 'drag-over' : ''}`}
                    onClick={() => subtitleFontInputRef.current?.click()}
                    onDragOver={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      setIsSubFontDragging(true);
                    }}
                    onDragLeave={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      setIsSubFontDragging(false);
                    }}
                    onDrop={(e) => {
                      e.preventDefault();
                      e.stopPropagation();
                      setIsSubFontDragging(false);
                      const file = e.dataTransfer.files?.[0];
                      if (file) handleUploadFont(file, 'subtitle');
                    }}
                    title="Drag and drop or click to upload custom font file (.ttf, .otf, .woff, .woff2)"
                  >
                    <input
                      ref={subtitleFontInputRef}
                      type="file"
                      accept=".ttf,.otf,.woff,.woff2"
                      style={{ display: 'none' }}
                      onChange={(e) => {
                        const file = e.target.files?.[0];
                        if (file) handleUploadFont(file, 'subtitle');
                        e.target.value = '';
                      }}
                      disabled={isUploadingFont}
                    />
                    <span className="font-dropzone-icon">
                      {isUploadingFont ? '[...]' : isSubFontDragging ? 'v' : '[+]'}
                    </span>
                    <div className="font-dropzone-text">
                      <span className="font-dropzone-title">
                        {isUploadingFont ? (t.studio.uploadingFont || 'Uploading font...') : (t.studio.dropFontHint || 'Upload Custom Font (.ttf, .otf, .woff, .woff2)')}
                      </span>
                      <span className="font-dropzone-desc">
                        {t.studio.dropFontSub || 'Drag & drop font file here or click to browse'}
                      </span>
                    </div>
                  </div>
                </div>

                {/* Subtitle Font Size Presets & Uncapped Manual PX Input */}
                <div className="studio-sub-toggle" style={{ marginTop: '0.75rem' }}>
                  <span className="sub-toggle-label">{t.studio.fontSize}</span>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                    <div className="toggle-pill-group">
                      <button
                        type="button"
                        className={`pill-btn ${fontSize === 'small' ? 'active' : ''}`}
                        onClick={() => {
                          setFontSize('small');
                          setFontSizePx(55);
                        }}
                      >
                        {t.studio.sizeSmall} (55px)
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${fontSize === 'medium' ? 'active' : ''}`}
                        onClick={() => {
                          setFontSize('medium');
                          setFontSizePx(75);
                        }}
                      >
                        {t.studio.sizeMedium} (75px)
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${fontSize === 'big' ? 'active' : ''}`}
                        onClick={() => {
                          setFontSize('big');
                          setFontSizePx(95);
                        }}
                      >
                        {t.studio.sizeBig} (95px)
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${fontSize === 'custom' ? 'active' : ''}`}
                        onClick={() => setFontSize('custom')}
                      >
                        {t.studio.sizeCustom || 'Custom'}
                      </button>
                    </div>
                    {/* Manual Numeric PX Input (Unlimited, 1 - 1000px) */}
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem' }}>
                      <input
                        type="number"
                        min="1"
                        max="1000"
                        step="1"
                        value={fontSizePx || ''}
                        placeholder="px"
                        onChange={(e) => {
                          const raw = e.target.value;
                          if (raw === '') {
                            setFontSizePx(0);
                            setFontSize('custom');
                            return;
                          }
                          const num = parseInt(raw, 10);
                          const val = isNaN(num) ? 0 : Math.max(1, Math.min(1000, num));
                          setFontSizePx(val);
                          setFontSize('custom');
                        }}
                        className="studio-text-input"
                        style={{
                          width: '72px',
                          padding: '0.22rem 0.45rem',
                          fontSize: '0.78rem',
                          textAlign: 'center',
                          borderRadius: '6px',
                          border: fontSize === 'custom' ? '1px solid var(--primary, #833ab4)' : '1px solid var(--border-color, #cbd5e1)',
                        }}
                        title="Enter custom subtitle font size in pixels (px, 1 - 1000)"
                      />
                      <span style={{ fontSize: '0.74rem', color: 'var(--module-text-muted)', fontWeight: 600 }}>px</span>
                    </div>
                  </div>
                </div>

                {/* Text Letter Style Presets */}
                <div className="studio-sub-toggle" style={{ marginTop: '0.75rem' }}>
                  <span className="sub-toggle-label">{t.studio.letterStyle}</span>
                  <div className="toggle-pill-group">
                    <button
                      type="button"
                      className={`pill-btn ${textCase === 'uppercase' ? 'active' : ''}`}
                      onClick={() => setTextCase('uppercase')}
                    >
                      {t.studio.letterCaps}
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${textCase === 'capitalize' ? 'active' : ''}`}
                      onClick={() => setTextCase('capitalize')}
                    >
                      {t.studio.letterTitle}
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${textCase === 'lowercase' ? 'active' : ''}`}
                      onClick={() => setTextCase('lowercase')}
                    >
                      {t.studio.letterLower}
                    </button>
                  </div>
                </div>

                {/* Subtitle Placement & Vertical Position */}
                <div className="studio-sub-toggle" style={{ marginTop: '0.85rem' }}>
                  <span className="sub-toggle-label">{t.studio.subPlacement}</span>
                  <div className="toggle-pill-group">
                    <button
                      type="button"
                      className={`pill-btn ${subtitlePositionMode === 'bottom' ? 'active' : ''}`}
                      onClick={() => setSubtitlePositionMode('bottom')}
                    >
                      {t.studio.subBottom}
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${subtitlePositionMode === 'center' ? 'active' : ''}`}
                      onClick={() => setSubtitlePositionMode('center')}
                    >
                      {t.studio.subCenter}
                    </button>
                  </div>
                </div>

                {subtitlePositionMode === 'bottom' ? (
                  <div className="studio-sub-toggle" style={{ marginTop: '0.75rem', flexDirection: 'column', alignItems: 'stretch' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                      <span className="sub-toggle-label" style={{ margin: 0 }}>
                        {t.studio.subYBottomLabel || "// Subtitle Bottom Position:"}
                      </span>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <span className="badge" style={{ fontSize: '0.74rem', padding: '0.15rem 0.45rem' }}>
                          {t.studio.subYBottomVal(safeSubtitleY)}
                        </span>
                        <button
                          type="button"
                          className="reset-btn"
                          onClick={handleResetSubtitlePosition}
                          title={t.studio.resetPositionTooltip}
                          style={{ fontSize: '0.72rem', padding: '0.15rem 0.4rem', border: '1px solid var(--border-color, #cbd5e1)', background: 'var(--bg-item, #ffffff)', color: 'var(--text-secondary, #475569)', borderRadius: '4px', cursor: 'pointer' }}
                        >
                          {t.studio.resetPosition}
                        </button>
                      </div>
                    </div>
                    <input
                      type="range"
                      min="5"
                      max={maxSubY}
                      step="1"
                      value={safeSubtitleY}
                      onChange={(e) => setSubtitleYPercent(Number(e.target.value))}
                      className="position-slider"
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, ((safeSubtitleY - 5) / (maxSubY - 5 || 1)) * 100))}%` } as React.CSSProperties}
                    />
                    <div className="quick-presets-row" style={{ display: 'flex', gap: '0.4rem', marginTop: '0.4rem', flexWrap: 'wrap' }}>
                      <button
                        type="button"
                        className={`pill-btn ${safeSubtitleY === 12 ? 'active' : ''}`}
                        onClick={() => setSubtitleYPercent(12)}
                        style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                      >
                        {t.studio.quickLow(12)}
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${safeSubtitleY === getDefaultPositions(aspectRatio, titleLineCount, streamerPreset).subtitleY ? 'active' : ''}`}
                        onClick={handleResetSubtitlePosition}
                        style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                      >
                        {t.studio.quickSnugDefault(`${getDefaultPositions(aspectRatio, titleLineCount, streamerPreset).subtitleY}%`)}
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${safeSubtitleY === 32 ? 'active' : ''}`}
                        onClick={() => setSubtitleYPercent(32)}
                        style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                      >
                        {t.studio.quickMid(32)}
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${safeSubtitleY === 42 ? 'active' : ''}`}
                        onClick={() => setSubtitleYPercent(42)}
                        style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                      >
                        {t.studio.quickHigh ? t.studio.quickHigh(42) : `High (42%)`}
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="studio-sub-toggle" style={{ marginTop: '0.75rem', flexDirection: 'column', alignItems: 'stretch' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem' }}>
                      <span className="sub-toggle-label" style={{ margin: 0 }}>
                        {t.studio.subYCenterLabel || "> Subtitle Center Vertical Position:"}
                      </span>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                        <span className="badge" style={{ fontSize: '0.74rem', padding: '0.15rem 0.45rem' }}>
                          {t.studio.subYCenterVal(
                            safeSubCenterY,
                            safeSubCenterY === 50
                              ? t.studio.posDeadCenter
                              : safeSubCenterY < 50
                              ? t.studio.posUpper
                              : t.studio.posLower
                          )}
                        </span>
                        <button
                          type="button"
                          className="reset-btn"
                          onClick={handleResetSubtitlePosition}
                          title={t.studio.resetPositionTooltip}
                          style={{ fontSize: '0.72rem', padding: '0.15rem 0.4rem', border: '1px solid var(--border-color, #cbd5e1)', background: 'var(--bg-item, #ffffff)', color: 'var(--text-secondary, #475569)', borderRadius: '4px', cursor: 'pointer' }}
                        >
                          {t.studio.resetPosition}
                        </button>
                      </div>
                    </div>
                    <input
                      type="range"
                      min={minCenterY}
                      max={maxCenterY}
                      step="1"
                      value={safeSubCenterY}
                      onChange={(e) => setSubtitleCenterYPercent(Number(e.target.value))}
                      className="position-slider"
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, ((safeSubCenterY - minCenterY) / (maxCenterY - minCenterY || 1)) * 100))}%` } as React.CSSProperties}
                    />
                    <div className="quick-presets-row" style={{ display: 'flex', gap: '0.4rem', marginTop: '0.4rem', flexWrap: 'wrap' }}>
                      <button
                        type="button"
                        className={`pill-btn ${safeSubCenterY === Math.max(minCenterY, 40) ? 'active' : ''}`}
                        onClick={() => setSubtitleCenterYPercent(Math.max(minCenterY, 40))}
                        style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                      >
                        {t.studio.quickUpper(Math.max(minCenterY, 40))}
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${safeSubCenterY === 50 ? 'active' : ''}`}
                        onClick={() => setSubtitleCenterYPercent(50)}
                        style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                      >
                        {t.studio.quickDeadCenter(50)}
                      </button>
                      <button
                        type="button"
                        className={`pill-btn ${safeSubCenterY === Math.min(maxCenterY, 60) ? 'active' : ''}`}
                        onClick={() => setSubtitleCenterYPercent(Math.min(maxCenterY, 60))}
                        style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem' }}
                      >
                        {t.studio.quickLower(Math.min(maxCenterY, 60))}
                      </button>
                    </div>
                  </div>
                )}
                  </>
                )}

                {showSubSyncEdit && (
                  <>
                {/* Subtitle Audio Sync Offset (Nudge Earlier / Later) */}
                <div className="studio-sub-toggle" style={{ marginTop: '0.85rem', flexDirection: 'column', alignItems: 'stretch' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.4rem', flexWrap: 'wrap', gap: '0.45rem' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', flexWrap: 'wrap' }}>
                      <span className="sub-toggle-label" style={{ margin: 0 }}>
                        {t.studio.subtitleSyncLabel || "// Subtitle Audio Sync Offset:"}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleAcousticSync()}
                        disabled={isSyncingAudio}
                        style={{
                          fontSize: '0.68rem',
                          fontWeight: 700,
                          padding: '0.18rem 0.55rem',
                          background: isSyncingAudio ? 'var(--bg-control, #e2e8f0)' : '#16a34a',
                          border: isSyncingAudio ? '1px solid var(--border-color, #cbd5e1)' : '1px solid #15803d',
                          color: isSyncingAudio ? 'var(--text-secondary, #475569)' : '#ffffff',
                          borderRadius: '5px',
                          cursor: isSyncingAudio ? 'wait' : 'pointer',
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '0.3rem',
                          boxShadow: isSyncingAudio ? 'none' : '0 1px 4px rgba(22, 163, 74, 0.25)',
                        }}
                        title="Menyelaraskan detik setiap kata langsung dari gelombang suara asli (Anti-Meleset)"
                      >
                        <span>{isSyncingAudio ? '⏳' : '⚡'}</span>
                        <span>{syncAudioStatus || t.studio.autoSyncBtn || 'Auto-Sync Suara'}</span>
                      </button>
                    </div>
                    <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexWrap: 'wrap' }}>
                      {/* Direct Numeric Input with 0.01s precision */}
                      <div
                        style={{
                          display: 'inline-flex',
                          alignItems: 'center',
                          background: 'var(--bg-input, #ffffff)',
                          border: '1px solid var(--border-input, #cbd5e1)',
                          borderRadius: '4px',
                          padding: '0.1rem 0.35rem',
                        }}
                      >
                        <input
                          type="number"
                          step="0.01"
                          min="-2.00"
                          max="2.00"
                          value={subtitleOffsetSeconds}
                          onChange={(e) => {
                            const val = parseFloat(e.target.value);
                            if (!isNaN(val)) {
                              setSubtitleOffsetSeconds(Math.round(Math.max(-2.0, Math.min(2.0, val)) * 100) / 100);
                            }
                          }}
                          style={{
                            width: '56px',
                            background: 'transparent',
                            border: 'none',
                            color: subtitleOffsetSeconds !== 0 ? 'var(--primary, #833ab4)' : 'var(--text-primary, #0f172a)',
                            fontSize: '0.76rem',
                            fontFamily: 'var(--font-mono, monospace)',
                            fontWeight: 700,
                            textAlign: 'right',
                            outline: 'none',
                            paddingRight: '2px',
                          }}
                          title="Ketik offset sinkronisasi langsung (misal: 0.12)"
                        />
                        <span style={{ fontSize: '0.70rem', color: 'var(--text-muted)' }}>s</span>
                      </div>

                      {/* Micro Nudge Buttons */}
                      <button
                        type="button"
                        onClick={() => setSubtitleOffsetSeconds(prev => Math.round((prev - 0.01) * 100) / 100)}
                        title="Geser 0.01s lebih awal (-0.01s)"
                        style={{ fontSize: '0.70rem', padding: '0.15rem 0.4rem', background: 'var(--bg-surface-subtle, #f8fafc)', border: '1px solid var(--border-color, #cbd5e1)', color: 'var(--text-secondary, #334155)', borderRadius: '4px', cursor: 'pointer' }}
                      >
                        -0.01s
                      </button>
                      <button
                        type="button"
                        onClick={() => setSubtitleOffsetSeconds(prev => Math.round((prev + 0.01) * 100) / 100)}
                        title="Geser 0.01s lebih lambat (+0.01s)"
                        style={{ fontSize: '0.70rem', padding: '0.15rem 0.4rem', background: 'var(--bg-surface-subtle, #f8fafc)', border: '1px solid var(--border-color, #cbd5e1)', color: 'var(--text-secondary, #334155)', borderRadius: '4px', cursor: 'pointer' }}
                      >
                        +0.01s
                      </button>

                      <span className="badge" style={{ fontSize: '0.72rem', padding: '0.15rem 0.45rem', background: subtitleOffsetSeconds !== 0 ? 'var(--badge-violet-bg, #ede9fe)' : 'var(--bg-control, #f1f5f9)', color: subtitleOffsetSeconds !== 0 ? 'var(--badge-violet-text, #7c3aed)' : 'var(--text-muted, #64748b)' }}>
                        {subtitleOffsetSeconds > 0 ? `+${subtitleOffsetSeconds.toFixed(2)}s (Later)` : subtitleOffsetSeconds < 0 ? `${subtitleOffsetSeconds.toFixed(2)}s (Earlier)` : 'Exact Sync (0.00s)'}
                      </span>

                      {subtitleOffsetSeconds !== 0 && (
                        <button
                          type="button"
                          className="reset-btn"
                          onClick={() => setSubtitleOffsetSeconds(0)}
                          title="Reset sync offset to 0.00s"
                          style={{ fontSize: '0.72rem', padding: '0.15rem 0.4rem', border: '1px solid var(--border-color, #cbd5e1)', background: 'var(--bg-item, #ffffff)', color: 'var(--text-secondary, #475569)', borderRadius: '4px', cursor: 'pointer' }}
                        >
                          {t.studio.resetSync || "↺ 0.00s"}
                        </button>
                      )}
                    </div>
                  </div>
                  <input
                    type="range"
                    min="-2.00"
                    max="2.00"
                    step="0.01"
                    value={subtitleOffsetSeconds}
                    onChange={(e) => setSubtitleOffsetSeconds(Math.round(Number(e.target.value) * 100) / 100)}
                    className="position-slider"
                    style={{ '--slider-progress': `${Math.max(0, Math.min(100, ((subtitleOffsetSeconds - (-2.0)) / 4.0) * 100))}%` } as React.CSSProperties}
                  />
                  <div className="quick-presets-row" style={{ display: 'flex', gap: '0.35rem', marginTop: '0.4rem', flexWrap: 'wrap' }}>
                    <button
                      type="button"
                      className={`pill-btn ${subtitleOffsetSeconds === -0.3 ? 'active' : ''}`}
                      onClick={() => setSubtitleOffsetSeconds(-0.3)}
                      style={{ fontSize: '0.70rem', padding: '0.15rem 0.45rem' }}
                      title="Nudge captions 0.3s earlier (fixes lagging behind)"
                    >
                      -0.30s
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${subtitleOffsetSeconds === -0.12 ? 'active' : ''}`}
                      onClick={() => setSubtitleOffsetSeconds(-0.12)}
                      style={{ fontSize: '0.70rem', padding: '0.15rem 0.45rem' }}
                      title="Nudge captions 0.12s earlier"
                    >
                      -0.12s
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${subtitleOffsetSeconds === -0.05 ? 'active' : ''}`}
                      onClick={() => setSubtitleOffsetSeconds(-0.05)}
                      style={{ fontSize: '0.70rem', padding: '0.15rem 0.45rem' }}
                    >
                      -0.05s
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${subtitleOffsetSeconds === 0 ? 'active' : ''}`}
                      onClick={() => setSubtitleOffsetSeconds(0)}
                      style={{ fontSize: '0.70rem', padding: '0.15rem 0.45rem' }}
                    >
                      0.00s (Default)
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${subtitleOffsetSeconds === 0.05 ? 'active' : ''}`}
                      onClick={() => setSubtitleOffsetSeconds(0.05)}
                      style={{ fontSize: '0.70rem', padding: '0.15rem 0.45rem' }}
                    >
                      +0.05s
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${subtitleOffsetSeconds === 0.12 ? 'active' : ''}`}
                      onClick={() => setSubtitleOffsetSeconds(0.12)}
                      style={{ fontSize: '0.70rem', padding: '0.15rem 0.45rem' }}
                      title="Nudge captions 0.12s later"
                    >
                      +0.12s
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${subtitleOffsetSeconds === 0.3 ? 'active' : ''}`}
                      onClick={() => setSubtitleOffsetSeconds(0.3)}
                      style={{ fontSize: '0.70rem', padding: '0.15rem 0.45rem' }}
                      title="Nudge captions 0.3s later (fixes coming too early)"
                    >
                      +0.30s
                    </button>
                  </div>
                  <div style={{ marginTop: '0.35rem', fontSize: '0.72rem', color: 'var(--module-text-muted)' }}>
                    {subtitleOffsetSeconds < 0 ? (t.studio.syncEarlierHint || "◀ Nudged earlier: fixes captions lagging behind audio") : subtitleOffsetSeconds > 0 ? (t.studio.syncLaterHint || "▶ Nudged later: fixes captions appearing before speaker speaks") : (t.studio.syncDefaultHint || "Audio sync alignment. Nudge earlier if lagging, or later if rushing ahead.")}
                  </div>
                </div>

                {/* Editor Koreksi Teks & Detik (Subtitle Script) */}
                {currentPreviewClip && (
                  <div style={{
                    margin: '1.1rem 0 0.5rem 0',
                    padding: '0.85rem',
                    background: 'var(--bg-surface-subtle, #f8fafc)',
                    border: '1px solid var(--border-muted, #e2e8f0)',
                    borderRadius: '8px',
                    boxShadow: 'var(--shadow-sm, 0 1px 3px rgba(0, 0, 0, 0.05))',
                  }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.6rem', flexWrap: 'wrap', gap: '0.5rem' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', flexWrap: 'wrap' }}>
                        <span style={{ fontSize: '0.86rem', fontWeight: 800, color: 'var(--primary, #833ab4)', display: 'flex', alignItems: 'center', gap: '0.35rem' }}>
                          <span>📝 Editor Koreksi Teks & Detik:</span>
                        </span>
                        {/* Waktu Klip vs Waktu Video Asli Toggle */}
                        <div style={{ display: 'inline-flex', background: 'var(--bg-control, #e2e8f0)', padding: '2px', borderRadius: '5px', gap: '2px' }}>
                          <button
                            type="button"
                            onClick={() => setTimingDisplayMode('clip')}
                            style={{
                              padding: '0.12rem 0.45rem',
                              fontSize: '0.66rem',
                              fontWeight: timingDisplayMode === 'clip' ? 700 : 500,
                              background: timingDisplayMode === 'clip' ? 'var(--bg-item, #ffffff)' : 'transparent',
                              color: timingDisplayMode === 'clip' ? 'var(--primary, #833ab4)' : 'var(--text-secondary, #475569)',
                              borderRadius: '3px',
                              border: 'none',
                              cursor: 'pointer',
                              boxShadow: timingDisplayMode === 'clip' ? '0 1px 2px rgba(0,0,0,0.12)' : 'none',
                              transition: 'all 0.15s ease',
                            }}
                            title="Tampilkan detik mulai dari 0:00 (Sesuai timeline Live Preview klip)"
                          >
                            ⏱️ Waktu Klip (0:00)
                          </button>
                          <button
                            type="button"
                            onClick={() => setTimingDisplayMode('source')}
                            style={{
                              padding: '0.12rem 0.45rem',
                              fontSize: '0.66rem',
                              fontWeight: timingDisplayMode === 'source' ? 700 : 500,
                              background: timingDisplayMode === 'source' ? 'var(--bg-item, #ffffff)' : 'transparent',
                              color: timingDisplayMode === 'source' ? 'var(--primary, #833ab4)' : 'var(--text-secondary, #475569)',
                              borderRadius: '3px',
                              border: 'none',
                              cursor: 'pointer',
                              boxShadow: timingDisplayMode === 'source' ? '0 1px 2px rgba(0,0,0,0.12)' : 'none',
                              transition: 'all 0.15s ease',
                            }}
                            title="Tampilkan detik video asli (sesuai video induk YouTube)"
                          >
                            📺 Video Asli
                          </button>
                        </div>
                        <span style={{ fontSize: '0.68rem', padding: '0.1rem 0.45rem', borderRadius: '4px', background: 'var(--badge-info-bg, rgba(56, 189, 248, 0.15))', color: 'var(--badge-info-text, #0284c7)', border: '1px solid var(--badge-info-border, #bae6fd)', fontWeight: 600 }}>
                          100% WYSIWYG
                        </span>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexWrap: 'wrap' }}>
                        {/* Salin Script Button */}
                        <button
                          type="button"
                          onClick={handleCopyScript}
                          style={{
                            fontSize: '0.72rem',
                            fontWeight: 700,
                            padding: '0.22rem 0.65rem',
                            background: copyScriptStatus ? 'var(--badge-success-bg, #ecfdf5)' : 'var(--bg-item, #f8fafc)',
                            border: copyScriptStatus ? '1px solid var(--badge-success-border, #10b981)' : '1px solid var(--border-color, #cbd5e1)',
                            color: copyScriptStatus ? 'var(--badge-success-text, #059669)' : 'var(--text-secondary, #475569)',
                            borderRadius: '4px',
                            cursor: 'pointer',
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '0.35rem',
                            transition: 'all 0.2s ease',
                          }}
                          title="Salin seluruh isi script / naskah subtitle klip ini ke clipboard"
                        >
                          <span>{copyScriptStatus ? '✓' : '📋'}</span>
                          <span>{copyScriptStatus || 'Salin Script'}</span>
                        </button>

                        {/* Simpan Script Button */}
                        <button
                          type="button"
                          onClick={handleSaveScript}
                          style={{
                            fontSize: '0.72rem',
                            fontWeight: 700,
                            padding: '0.22rem 0.65rem',
                            background: saveScriptStatus ? 'var(--badge-success-bg, #ecfdf5)' : 'var(--bg-item, #f8fafc)',
                            border: saveScriptStatus ? '1px solid var(--badge-success-border, #10b981)' : '1px solid var(--border-color, #cbd5e1)',
                            color: saveScriptStatus ? 'var(--badge-success-text, #059669)' : 'var(--text-secondary, #475569)',
                            borderRadius: '4px',
                            cursor: 'pointer',
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '0.35rem',
                            transition: 'all 0.2s ease',
                          }}
                          title="Simpan & download script teks klip ini ke file .txt"
                        >
                          <span>{saveScriptStatus ? '✓' : '💾'}</span>
                          <span>{saveScriptStatus || 'Simpan Script'}</span>
                        </button>

                        <button
                          type="button"
                          onClick={() => handleAcousticSync()}
                          disabled={isSyncingAudio}
                          style={{
                            fontSize: '0.72rem',
                            fontWeight: 700,
                            padding: '0.22rem 0.65rem',
                            background: isSyncingAudio ? 'var(--bg-control, #e2e8f0)' : '#7c3aed',
                            border: isSyncingAudio ? '1px solid var(--border-color, #cbd5e1)' : '1px solid #6d28d9',
                            color: isSyncingAudio ? 'var(--text-secondary, #475569)' : '#ffffff',
                            borderRadius: '5px',
                            cursor: isSyncingAudio ? 'wait' : 'pointer',
                            display: 'inline-flex',
                            alignItems: 'center',
                            gap: '0.35rem',
                            transition: 'all 0.2s ease',
                          }}
                          title="Menyelaraskan detik setiap kata langsung dari gelombang suara asli (Anti-Meleset)"
                        >
                          <span>{isSyncingAudio ? '⏳' : '⚡'}</span>
                          <span>{syncAudioStatus || t.studio.autoSyncBtn || 'Auto-Sync Suara'}</span>
                        </button>
                        {customClipSubtitles[`${currentPreviewClip.start_time}_${currentPreviewClip.end_time}`] && (
                          <button
                            type="button"
                            onClick={handleResetClipSubtitles}
                            style={{
                              fontSize: '0.68rem',
                              padding: '0.2rem 0.5rem',
                              background: 'var(--badge-danger-bg, #fee2e2)',
                              border: '1px solid var(--badge-danger-border, #fca5a5)',
                              color: 'var(--badge-danger-text, #b91c1c)',
                              borderRadius: '4px',
                              cursor: 'pointer',
                              fontWeight: 700,
                              display: 'flex',
                              alignItems: 'center',
                              gap: '0.25rem'
                            }}
                            title="Kembalikan subtitle ke teks asli sebelum diedit"
                          >
                            <RotateCcw size={11} /> Reset Teks Asli
                          </button>
                        )}
                      </div>
                    </div>

                    <p style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginBottom: '0.65rem', lineHeight: 1.4 }}>
                      Koreksi kata typo, nama orang, atau istilah asing langsung per detik di bawah ini. Teks langsung sinkron ke live preview dan hasil ekspor tanpa render ulang Whisper.
                    </p>

                    {captionChunks.length === 0 ? (
                      <div style={{ padding: '0.75rem', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.75rem' }}>
                        Tidak ada potongan teks subtitle pada rentang klip ini.
                      </div>
                    ) : (
                      <div style={{
                        maxHeight: '260px',
                        overflowY: 'auto',
                        display: 'flex',
                        flexDirection: 'column',
                        gap: '0.45rem',
                        paddingRight: '0.25rem',
                      }}>
                        {captionChunks.map((chunk, idx) => {
                          const isChunkActive = currentTime >= chunk.start && currentTime <= chunk.end;
                          const chunkText = chunk.rawText !== undefined ? chunk.rawText : chunk.words.map(w => w.text).join(' ');
                          const isRelative = timingDisplayMode === 'clip';
                          const displayStart = isRelative ? Math.max(0, chunk.start - clipStart) : chunk.start;
                          const displayEnd = isRelative ? Math.max(0.1, chunk.end - clipStart) : chunk.end;
                          return (
                            <div
                              key={idx}
                              style={{
                                display: 'flex',
                                alignItems: 'center',
                                gap: '0.45rem',
                                padding: '0.4rem 0.55rem',
                                background: isChunkActive ? 'var(--bg-active-card, rgba(131, 58, 180, 0.08))' : 'var(--bg-item, #ffffff)',
                                border: isChunkActive ? '1.5px solid var(--primary, #833ab4)' : '1px solid var(--border-muted, #e2e8f0)',
                                borderRadius: '6px',
                                transition: 'all 0.15s ease',
                              }}
                            >
                              <button
                                type="button"
                                onClick={() => handleSeekToTimestamp(chunk.start)}
                                style={{
                                  flexShrink: 0,
                                  fontSize: '0.68rem',
                                  fontFamily: 'monospace',
                                  fontWeight: 700,
                                  padding: '0.2rem 0.45rem',
                                  background: isChunkActive ? 'var(--badge-violet-bg, #ede9fe)' : 'var(--bg-surface-subtle, #f8fafc)',
                                  color: isChunkActive ? 'var(--badge-violet-text, var(--primary, #833ab4))' : 'var(--text-secondary)',
                                  border: isChunkActive ? '1px solid var(--primary, #833ab4)' : '1px solid var(--border-color, #cbd5e1)',
                                  borderRadius: '4px',
                                  cursor: 'pointer',
                                  display: 'flex',
                                  alignItems: 'center',
                                  gap: '0.25rem'
                                }}
                                title={`Klik untuk memutar video dari detik ${formatTimestamp(displayStart)} (${isRelative ? `Asli: ${formatTimestamp(chunk.start)}` : `Klip: ${formatTimestamp(Math.max(0, chunk.start - clipStart))}`})`}
                              >
                                <Play size={10} />
                                {formatTimestamp(displayStart)}
                              </button>

                              {/* Editable Start & End Timestamps */}
                              <div style={{ display: 'flex', alignItems: 'center', gap: '0.15rem', flexShrink: 0 }}>
                                <input
                                  type="number"
                                  step="0.1"
                                  value={Number(displayStart.toFixed(1))}
                                  onChange={(e) => {
                                    const val = Number(e.target.value) || 0;
                                    const newAbsStart = isRelative ? clipStart + val : val;
                                    handleUpdateChunkTiming(idx, newAbsStart, chunk.end);
                                  }}
                                  style={{
                                    width: '54px',
                                    fontSize: '0.68rem',
                                    padding: '0.15rem 0.2rem',
                                    background: 'var(--bg-input, #ffffff)',
                                    border: '1px solid var(--border-input, #cbd5e1)',
                                    borderRadius: '3px',
                                    color: 'var(--badge-info-text, #0284c7)',
                                    fontWeight: 600,
                                    textAlign: 'center'
                                  }}
                                  title={isRelative ? "Detik Mulai Klip (Start relatif 0:00)" : "Detik Mulai Asli (Start)"}
                                />
                                <span style={{ fontSize: '0.65rem', color: 'var(--text-muted)' }}>-</span>
                                <input
                                  type="number"
                                  step="0.1"
                                  value={Number(displayEnd.toFixed(1))}
                                  onChange={(e) => {
                                    const val = Number(e.target.value) || (displayStart + 0.1);
                                    const newAbsEnd = isRelative ? clipStart + val : val;
                                    handleUpdateChunkTiming(idx, chunk.start, newAbsEnd);
                                  }}
                                  style={{
                                    width: '54px',
                                    fontSize: '0.68rem',
                                    padding: '0.15rem 0.2rem',
                                    background: 'var(--bg-input, #ffffff)',
                                    border: '1px solid var(--border-input, #cbd5e1)',
                                    borderRadius: '3px',
                                    color: 'var(--badge-info-text, #0284c7)',
                                    fontWeight: 600,
                                    textAlign: 'center'
                                  }}
                                  title={isRelative ? "Detik Selesai Klip (End relatif 0:00)" : "Detik Selesai Asli (End)"}
                                />
                                <span style={{ fontSize: '0.62rem', color: 'var(--text-muted)' }}>s</span>
                              </div>

                              <SubtitleRowInput
                                value={chunkText}
                                onChange={(val) => handleUpdateChunkText(idx, val)}
                                style={{
                                  flex: 1,
                                  background: 'transparent',
                                  border: 'none',
                                  borderBottom: '1px solid var(--border-color, #cbd5e1)',
                                  color: 'var(--text-primary)',
                                  fontSize: '0.8rem',
                                  fontWeight: 600,
                                  padding: '0.2rem 0.3rem',
                                  outline: 'none',
                                  fontFamily: captionFont,
                                }}
                                placeholder="Tulis teks kata..."
                              />

                              {/* Insert After Button */}
                              <button
                                type="button"
                                onClick={() => handleInsertChunk(idx)}
                                style={{
                                  padding: '0.2rem 0.45rem',
                                  fontSize: '0.74rem',
                                  fontWeight: 700,
                                  background: 'var(--badge-violet-bg, #ede9fe)',
                                  border: '1px solid var(--badge-violet-border, #c4b5fd)',
                                  color: 'var(--badge-violet-text, var(--primary, #833ab4))',
                                  borderRadius: '4px',
                                  cursor: 'pointer',
                                  flexShrink: 0,
                                }}
                                title="Sisipkan baris subtitle baru setelah detik ini"
                              >
                                +
                              </button>

                              {/* Delete Chunk Button */}
                              <button
                                type="button"
                                onClick={() => handleDeleteChunk(idx)}
                                style={{
                                  padding: '0.2rem 0.4rem',
                                  fontSize: '0.70rem',
                                  background: 'var(--badge-danger-bg, #fee2e2)',
                                  border: '1px solid var(--badge-danger-border, #fca5a5)',
                                  color: 'var(--badge-danger-text, #dc2626)',
                                  borderRadius: '4px',
                                  cursor: 'pointer',
                                  flexShrink: 0,
                                }}
                                title="Hapus baris subtitle ini"
                              >
                                🗑️
                              </button>
                            </div>
                          );
                        })}

                        {/* Add New Chunk at End Button */}
                        <button
                          type="button"
                          onClick={() => handleInsertChunk(captionChunks.length - 1)}
                          style={{
                            marginTop: '0.5rem',
                            width: '100%',
                            padding: '0.4rem 0.6rem',
                            fontSize: '0.74rem',
                            fontWeight: 700,
                            background: 'rgba(131, 58, 180, 0.06)',
                            border: '1px dashed var(--primary, #833ab4)',
                            color: 'var(--primary, #833ab4)',
                            borderRadius: '5px',
                            cursor: 'pointer',
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'center',
                            gap: '0.35rem'
                          }}
                        >
                          <span>➕</span>
                          <span>Sisipkan Baris Subtitle & Detik Baru</span>
                        </button>
                      </div>
                    )}
                  </div>
                )}
                  </>
                )}
              </>
            )}
          </div>
        </>
      )}

      {/* TAB 4: Audio & SFX */}
      {(activeSettingsTab === 'audio' || activeSettingsTab === 'all') && (
        <>
          {/* 6. Background Music (BGM) */}
          <div className="studio-card-group group-bgm">
            <div className="group-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                <span className="group-title">{t.studio.bgmTitle}</span>
                {bgmFilePath && (
                  <label style={{ display: 'inline-flex', alignItems: 'center', cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={bgmEnabled}
                      onChange={e => setBgmEnabled(e.target.checked)}
                      style={{ accentColor: 'var(--primary)', width: '16px', height: '16px', cursor: 'pointer' }}
                    />
                  </label>
                )}
              </div>
              <span className={`group-badge ${bgmEnabled && bgmFilePath ? 'success-badge' : ''}`}>
                {bgmEnabled && bgmFilePath ? t.studio.bgmActiveBadge : t.studio.bgmOptionalBadge}
              </span>
            </div>

            <div className="bgm-control-card">
              {!bgmFilePath ? (
                <label
                  className={`bgm-dropzone ${isBgmDragging ? 'drag-over' : ''}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setIsBgmDragging(true);
                  }}
                  onDragLeave={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setIsBgmDragging(false);
                  }}
                  onDrop={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setIsBgmDragging(false);
                    const file = e.dataTransfer.files?.[0];
                    if (file) uploadBgmFile(file);
                  }}
                >
                  <input
                    type="file"
                    accept=".mp3,.wav,.m4a,.aac,.ogg,.flac,audio/*"
                    onChange={handleBgmUpload}
                    style={{ display: 'none' }}
                    disabled={isUploadingBgm}
                  />
                  <div className="dropzone-icon" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                    {isUploadingBgm ? <RefreshCw size={20} className="spinner-icon" /> : <Music size={20} color="var(--primary)" />}
                  </div>
                  <div className="dropzone-text">
                    <span className="dropzone-main-text">
                      {isUploadingBgm ? 'Uploading Audio...' : isBgmDragging ? t.studio.bgmDropActive : t.studio.bgmUploadMain}
                    </span>
                    <span className="dropzone-sub-text">{t.studio.bgmUploadSub}</span>
                  </div>
                </label>
              ) : (
                <div className="bgm-active-file-row">
                  <div className="bgm-info">
                    <span className="bgm-icon" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                      <Music size={16} color="var(--primary)" />
                    </span>
                    <div className="bgm-details">
                      <span className="bgm-filename" title={bgmFileName}>{bgmFileName}</span>
                      <span className="bgm-status-tag">{t.studio.bgmReadyTag}</span>
                    </div>
                  </div>
                  <div className="bgm-actions">
                    {bgmAudioUrl && (
                      <button
                        type="button"
                        className="bgm-preview-btn"
                        onClick={toggleBgmPlayback}
                        title={isBgmPlaying ? t.studio.bgmPause : t.studio.bgmPlay}
                        style={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'center' }}
                      >
                        {isBgmPlaying ? <Pause size={12} /> : <Play size={12} />}
                      </button>
                    )}
                    <button
                      type="button"
                      className="bgm-remove-btn"
                      onClick={handleRemoveBgm}
                      title={t.studio.bgmRemoveTooltip}
                    >
                      ✕
                    </button>
                  </div>
                </div>
              )}

              {/* Volume Slider & Quick Presets */}
              {bgmFilePath && (
                <div className="slider-control-item" style={{ marginTop: '0.9rem' }}>
                  <div className="slider-label-row">
                    <span className="slider-label">{t.studio.bgmVolumeLabel}</span>
                    <div className="slider-input-badge-wrap">
                      <input
                        type="number"
                        className="slider-number-input"
                        min={0}
                        max={100}
                        value={bgmVolume}
                        onChange={e => setBgmVolume(Math.max(0, Math.min(100, Number(e.target.value) || 0)))}
                      />
                      <span className="slider-input-unit">%</span>
                    </div>
                  </div>
                  <input
                    type="range"
                    className="studio-slider"
                    min="0"
                    max="100"
                    step="1"
                    value={bgmVolume}
                    onChange={e => setBgmVolume(Number(e.target.value))}
                    style={{ '--slider-progress': `${Math.max(0, Math.min(100, bgmVolume))}%` } as React.CSSProperties}
                  />
                  <div className="slider-quick-buttons">
                    <button type="button" onClick={() => setBgmVolume(10)}>10%</button>
                    <button type="button" onClick={() => setBgmVolume(20)}>20% (Default)</button>
                    <button type="button" onClick={() => setBgmVolume(35)}>35%</button>
                    <button type="button" onClick={() => setBgmVolume(50)}>50%</button>
                    <button type="button" onClick={() => setBgmVolume(80)}>80%</button>
                  </div>
                  {/* BGM Start Offset Selector */}
                  <div className="slider-control-item" style={{ marginTop: '0.85rem' }}>
                    <div className="slider-label-row">
                      <span className="slider-label">{t.studio.bgmStartOffsetLabel}</span>
                      <span className="slider-val-badge">
                        {formatDuration(bgmStartOffset)} {bgmDuration > 0 ? `/ ${formatDuration(bgmDuration)}` : ''}
                      </span>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min="0"
                      max={bgmDuration > 0 ? Math.floor(bgmDuration) : 180}
                      step="0.5"
                      value={bgmStartOffset}
                      onChange={e => handleBgmStartOffsetChange(Number(e.target.value))}
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, (bgmStartOffset / (bgmDuration > 0 ? Math.floor(bgmDuration) : 180)) * 100))}%` } as React.CSSProperties}
                    />
                    <div className="slider-quick-buttons" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginTop: '0.35rem' }}>
                      <button type="button" onClick={() => handleBgmStartOffsetChange(0)}>{t.studio.bgmStartFromBeginning}</button>
                      {bgmDuration > 0 ? (
                        <>
                          {bgmDuration > 15 && <button type="button" onClick={() => handleBgmStartOffsetChange(15)}>0:15</button>}
                          {bgmDuration > 30 && <button type="button" onClick={() => handleBgmStartOffsetChange(30)}>0:30</button>}
                          {bgmDuration > 45 && <button type="button" onClick={() => handleBgmStartOffsetChange(45)}>0:45</button>}
                          {bgmDuration > 60 && <button type="button" onClick={() => handleBgmStartOffsetChange(60)}>1:00</button>}
                          {bgmDuration > 90 && <button type="button" onClick={() => handleBgmStartOffsetChange(90)}>1:30</button>}
                        </>
                      ) : (
                        <>
                          <button type="button" onClick={() => handleBgmStartOffsetChange(15)}>0:15</button>
                          <button type="button" onClick={() => handleBgmStartOffsetChange(30)}>0:30</button>
                          <button type="button" onClick={() => handleBgmStartOffsetChange(60)}>1:00</button>
                        </>
                      )}
                    </div>
                    <p className="bgm-hint-text" style={{ marginTop: '0.35rem' }}>
                      {t.studio.bgmStartOffsetHint}
                    </p>
                  </div>

                  <p className="bgm-hint-text">{t.studio.bgmHint}</p>
                </div>
              )}
            </div>
          </div>

          {/* 6. Hook Sound Effect (SFX) */}
          <div className="studio-card-group group-sfx">
            <div className="group-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="group-title">{t.studio.hookSfxTitle}</span>
              <span className={`group-badge ${hookSfxFilePath ? 'success-badge' : ''}`}>
                {hookSfxFilePath ? t.studio.hookSfxActiveBadge : t.studio.bgmOptionalBadge}
              </span>
            </div>

            <div className="group-content" style={{ marginTop: '0.6rem' }}>
              {!hookSfxFilePath ? (
                <label
                  className={`bgm-dropzone ${isHookSfxDragging ? 'drag-over' : ''}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setIsHookSfxDragging(true);
                  }}
                  onDragLeave={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setIsHookSfxDragging(false);
                  }}
                  onDrop={(e) => {
                    e.preventDefault();
                    e.stopPropagation();
                    setIsHookSfxDragging(false);
                    const file = e.dataTransfer.files?.[0];
                    if (file) uploadHookSfxFile(file);
                  }}
                >
                  <input
                    type="file"
                    accept="audio/mp3,audio/wav,audio/m4a,audio/aac,audio/ogg,audio/flac,audio/mpeg,audio/*"
                    onChange={handleHookSfxUpload}
                    style={{ display: 'none' }}
                    disabled={isUploadingHookSfx}
                  />
                  <div className="dropzone-icon">{isUploadingHookSfx ? '[...]' : isHookSfxDragging ? 'v' : '*'}</div>
                  <div className="dropzone-text">
                    <span className="dropzone-main-text">
                      {isUploadingHookSfx ? 'Uploading SFX...' : isHookSfxDragging ? t.studio.hookSfxDropActive : t.studio.hookSfxUploadMain}
                    </span>
                    <span className="dropzone-sub-text">{t.studio.hookSfxUploadSub}</span>
                  </div>
                </label>
              ) : (
                <div className="bgm-active-file-row">
                  <div className="bgm-info">
                    <span className="bgm-icon">*</span>
                    <div className="bgm-details">
                      <span className="bgm-filename" title={hookSfxFileName}>{hookSfxFileName}</span>
                      <span className="bgm-status-tag" style={{ background: 'var(--badge-warning-bg, #fef3c7)', color: 'var(--badge-warning-text, #b45309)', borderColor: 'var(--badge-warning-border, #fde68a)' }}>
                        {t.studio.hookSfxFirstFrameBadge}
                      </span>
                    </div>
                  </div>
                  <div className="bgm-actions">
                    {hookSfxAudioUrl && (
                      <button
                        type="button"
                        className="bgm-preview-btn"
                        onClick={toggleHookSfxPlayback}
                        title={isHookSfxPlaying ? t.studio.hookSfxPause : t.studio.hookSfxPlay}
                      >
                        {isHookSfxPlaying ? '⏸' : '▶'}
                      </button>
                    )}
                    <button
                      type="button"
                      className="bgm-remove-btn"
                      onClick={handleRemoveHookSfx}
                      title={t.studio.hookSfxRemoveTooltip}
                    >
                      ✕
                    </button>
                  </div>
                </div>
              )}

              {/* Volume Slider & Presets for SFX */}
              {hookSfxFilePath && (
                <div className="slider-control-item" style={{ marginTop: '0.9rem' }}>
                  <div className="slider-label-row">
                    <span className="slider-label">{t.studio.hookSfxVolumeLabel}</span>
                    <div className="slider-input-badge-wrap">
                      <input
                        type="number"
                        className="slider-number-input"
                        min={0}
                        max={150}
                        value={hookSfxVolume}
                        onChange={e => setHookSfxVolume(Math.max(0, Math.min(150, Number(e.target.value) || 0)))}
                      />
                      <span className="slider-input-unit">%</span>
                    </div>
                  </div>
                  <input
                    type="range"
                    className="studio-slider"
                    min="0"
                    max="150"
                    step="5"
                    value={hookSfxVolume}
                    onChange={e => setHookSfxVolume(Number(e.target.value))}
                    style={{ '--slider-progress': `${Math.max(0, Math.min(100, (hookSfxVolume / 150) * 100))}%` } as React.CSSProperties}
                  />
                  <div className="slider-quick-buttons">
                    <button type="button" onClick={() => setHookSfxVolume(50)}>50%</button>
                    <button type="button" onClick={() => setHookSfxVolume(80)}>80%</button>
                    <button type="button" onClick={() => setHookSfxVolume(100)}>100% (Default)</button>
                    <button type="button" onClick={() => setHookSfxVolume(125)}>125% (Punchy)</button>
                  </div>
                  <p className="bgm-hint-text">{t.studio.hookSfxHint}</p>
                </div>
              )}
            </div>
          </div>

          {/* 7. Original Clip Voice Audio Boost */}
          <div className="studio-card-group group-audio-boost">
            <div className="group-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                <span className="group-title">{t.studio.rawAudioTitle}</span>
                <span className={`status-pill ${originalAudioVolume > 100 ? 'pill-active' : ''}`} style={{ fontSize: '0.68rem', padding: '0.15rem 0.5rem' }}>
                  {originalAudioVolume > 100 ? `* Boosted (${originalAudioVolume}%)` : `${originalAudioVolume}% Volume`}
                </span>
              </div>
            </div>

            <div className="group-content" style={{ marginTop: '0.6rem' }}>
              <div className="slider-control-item">
                <div className="slider-label-row">
                  <span className="slider-label">{t.studio.rawAudioVolumeLabel}</span>
                  <div className="slider-input-badge-wrap">
                    <input
                      type="number"
                      className="slider-number-input"
                      min={0}
                      max={200}
                      step={5}
                      value={originalAudioVolume}
                      onChange={e => setOriginalAudioVolume(Math.max(0, Math.min(200, Number(e.target.value) || 0)))}
                    />
                    <span className="slider-input-unit">%</span>
                  </div>
                </div>
                <input
                  type="range"
                  className="studio-slider"
                  min="0"
                  max="200"
                  step="5"
                  value={originalAudioVolume}
                  onChange={e => setOriginalAudioVolume(Number(e.target.value))}
                  style={{ '--slider-progress': `${Math.max(0, Math.min(100, (originalAudioVolume / 200) * 100))}%` } as React.CSSProperties}
                />
                <div className="slider-quick-buttons">
                  <button type="button" onClick={() => setOriginalAudioVolume(50)}>50%</button>
                  <button type="button" onClick={() => setOriginalAudioVolume(80)}>80%</button>
                  <button type="button" onClick={() => setOriginalAudioVolume(100)}>100% (Normal)</button>
                  <button type="button" onClick={() => setOriginalAudioVolume(125)}>125%</button>
                  <button type="button" onClick={() => setOriginalAudioVolume(150)}>150% (Punchy)</button>
                  <button type="button" onClick={() => setOriginalAudioVolume(200)}>200% (Max Boost)</button>
                </div>
                <p className="bgm-hint-text">{t.studio.rawAudioVolumeHint}</p>
              </div>
            </div>
          </div>
        </>
      )}

      {/* TAB 4: Watermark & Branding */}
      {(activeSettingsTab === 'branding' || activeSettingsTab === 'all') && (
        <>
          {showWmSource && (
          /* 8a. Watermark Sumber (Channel YouTube) */
          <div className="studio-card-group group-watermark" style={!sourceWatermarkEnabled ? { padding: '1rem 1.4rem', marginBottom: '1.2rem' } : { marginBottom: '1.2rem' }}>
            <div className="group-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: sourceWatermarkEnabled ? '0.85rem' : 0 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                <span className="group-title" style={{ margin: 0 }}>📺 Watermark Sumber (Channel YouTube)</span>
                <label style={{ display: 'inline-flex', alignItems: 'center', cursor: 'pointer', margin: 0 }}>
                  <input
                    type="checkbox"
                    checked={sourceWatermarkEnabled}
                    onChange={e => setSourceWatermarkEnabled(e.target.checked)}
                    style={{ accentColor: 'var(--primary)', width: '15px', height: '15px', cursor: 'pointer', margin: 0 }}
                  />
                </label>
                <span className={`status-pill ${sourceWatermarkEnabled ? 'pill-active' : ''}`} style={{ fontSize: '0.68rem', padding: '0.15rem 0.5rem', fontWeight: 500 }}>
                  {sourceWatermarkEnabled ? t.studio.watermarkBadgeEnabled : t.studio.watermarkBadgeDisabled}
                </span>
              </div>
            </div>

            {sourceWatermarkEnabled && (
              <div className="group-content" style={{ marginTop: '0.6rem' }}>
                {/* Channel Branding Auto-Detection Card */}
                {(detectedChannelName || isYouTube || videoUrl) && (
                  <div
                    className="channel-branding-card"
                    style={{
                      background: 'var(--bg-surface-subtle, #f8fafc)',
                      border: '1px solid var(--border-color, #e2e8f0)',
                      borderRadius: '8px',
                      padding: '0.75rem 0.9rem',
                      marginBottom: '0.9rem',
                      display: 'flex',
                      flexDirection: 'column',
                      gap: '0.6rem',
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '0.5rem' }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '0.55rem' }}>
                        {detectedAvatarUrl ? (
                          <img
                            src={detectedAvatarUrl}
                            alt="Channel Avatar"
                            style={{ width: '32px', height: '32px', borderRadius: '50%', objectFit: 'cover', border: '1.5px solid var(--border-color, #cbd5e1)', boxShadow: '0 1px 4px rgba(0,0,0,0.1)' }}
                          />
                        ) : (
                          <div style={{ width: '32px', height: '32px', borderRadius: '50%', background: 'rgba(131,58,180,0.12)', display: 'flex', alignItems: 'center', justifyContent: 'center', fontSize: '0.85rem' }}>
                            📺
                          </div>
                        )}
                        <div>
                          <div style={{ fontSize: '0.82rem', fontWeight: 700, color: 'var(--text-primary)', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                            <span>{detectedChannelName || 'YouTube Creator'}</span>
                            <span style={{ fontSize: '0.62rem', background: 'var(--badge-info-bg, rgba(56, 189, 248, 0.15))', color: 'var(--badge-info-text, #0284c7)', border: '1px solid var(--badge-info-border, #bae6fd)', padding: '0.08rem 0.4rem', borderRadius: '3px', fontWeight: 600 }}>
                              Auto-Detect
                            </span>
                          </div>
                          <div style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>
                            Branding channel otomatis dari link video YouTube sumber
                          </div>
                        </div>
                      </div>

                      <button
                        type="button"
                        onClick={() => handleFetchChannelBranding()}
                        disabled={isFetchingBranding}
                        title="Ambil / perbarui logo dan nama channel dari YouTube"
                        style={{
                          background: 'var(--bg-item, #ffffff)',
                          border: '1px solid var(--border-color, #cbd5e1)',
                          color: 'var(--text-secondary)',
                          fontSize: '0.70rem',
                          padding: '0.25rem 0.55rem',
                          borderRadius: '4px',
                          cursor: 'pointer',
                        }}
                      >
                        {isFetchingBranding ? '⏳ Mengambil...' : '🔄 Refresh Channel'}
                      </button>
                    </div>

                    {/* Quick 1-click branding buttons */}
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem' }}>
                      <button
                        type="button"
                        onClick={handleApplyChannelLogoWatermark}
                        disabled={isFetchingBranding}
                        className={`pill-btn ${sourceWatermarkType === 'image' && sourceWatermarkImageUrl?.includes('avatar') ? 'active' : ''}`}
                        style={{ fontSize: '0.74rem', padding: '0.35rem 0.65rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}
                        title="Pasang foto profil / avatar channel sebagai watermark gambar"
                      >
                        <span>🖼️</span>
                        <span>Gunakan Logo Channel</span>
                      </button>

                      <button
                        type="button"
                        onClick={handleApplyChannelNameWatermark}
                        disabled={isFetchingBranding}
                        className={`pill-btn ${sourceWatermarkType === 'text' && sourceWatermarkText.includes(detectedChannelName || '') ? 'active' : ''}`}
                        style={{ fontSize: '0.74rem', padding: '0.35rem 0.65rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}
                        title="Pasang nama atau handle channel sebagai watermark teks"
                      >
                        <span>✍️</span>
                        <span>Gunakan Nama Channel</span>
                      </button>

                      <button
                        type="button"
                        onClick={handleApplyChannelBadgeWatermark}
                        disabled={isFetchingBranding}
                        className={`pill-btn ${sourceWatermarkType === 'badge' ? 'active' : ''}`}
                        style={{ fontSize: '0.74rem', padding: '0.35rem 0.65rem', display: 'flex', alignItems: 'center', gap: '0.4rem' }}
                        title="Pasang pill badge lengkap (Logo + Nama) bergaya TikTok/Reels"
                      >
                        <span>🏷️</span>
                        <span>Gunakan Badge (Logo + Nama)</span>
                      </button>
                    </div>
                  </div>
                )}

                {/* Type Selection */}
                <div className="watermark-type-toggle" style={{ display: 'flex', alignItems: 'center', gap: '0.8rem', marginBottom: '0.75rem' }}>
                  <span style={{ fontSize: '0.78rem', color: 'var(--module-text-secondary)', fontWeight: 600 }}>Tipe Tampilan:</span>
                  <div className="toggle-pill-group">
                    <button
                      type="button"
                      className={`pill-btn ${sourceWatermarkType === 'image' ? 'active' : ''}`}
                      onClick={() => {
                        const chosenUrl = channelAvatarUrlCached || detectedAvatarUrl || (!isPoisonedSourceWatermarkUrl(channelAvatarUrl) ? channelAvatarUrl : '');
                        if (channelAvatarFilePath && !isPoisonedSourceWatermarkUrl(channelAvatarFilePath) && chosenUrl && !isPoisonedSourceWatermarkUrl(chosenUrl) && !isPlaceholderChannelName(detectedChannelName)) {
                          setSourceWatermarkType('image');
                          setSourceWatermarkImageUrl(chosenUrl);
                          setSourceWatermarkImageFilePath(channelAvatarFilePath);
                        } else {
                          handleApplyChannelLogoWatermark();
                        }
                      }}
                    >
                      🖼️ Logo
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${sourceWatermarkType === 'badge' ? 'active' : ''}`}
                      onClick={() => {
                        if (channelBadgeFilePath && !isPoisonedSourceWatermarkUrl(channelBadgeFilePath) && channelBadgeUrl && !isPoisonedSourceWatermarkUrl(channelBadgeUrl) && !isPlaceholderChannelName(detectedChannelName)) {
                          setSourceWatermarkType('badge');
                          setSourceWatermarkImageUrl(channelBadgeUrl);
                          setSourceWatermarkImageFilePath(channelBadgeFilePath);
                        } else {
                          handleApplyChannelBadgeWatermark();
                        }
                      }}
                    >
                      🏷️ Badge (Pill)
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${sourceWatermarkType === 'text' ? 'active' : ''}`}
                      onClick={() => {
                        setSourceWatermarkType('text');
                        if (!sourceWatermarkText || isPlaceholderChannelName(sourceWatermarkText)) {
                          handleApplyChannelNameWatermark();
                        }
                      }}
                    >
                      ✍️ Teks / Handle
                    </button>
                  </div>
                </div>

                {sourceWatermarkType === 'text' && (
                  <div className="watermark-text-wrap" style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem', marginBottom: '0.85rem' }}>
                    <input
                      type="text"
                      className="studio-title-input"
                      placeholder="@namachannel sumber YouTube"
                      value={sourceWatermarkText}
                      onChange={e => setSourceWatermarkText(e.target.value)}
                      style={{ fontSize: '0.85rem', padding: '0.55rem 0.8rem' }}
                    />
                  </div>
                )}

                {/* Optional Source Platform Attribution Label ("Sumber : YouTube Channel") */}
                <div
                  style={{
                    background: 'var(--bg-surface-subtle, #f8fafc)',
                    border: '1px solid var(--border-color, #cbd5e1)',
                    borderRadius: '8px',
                    padding: '0.65rem 0.8rem',
                    marginBottom: '0.85rem',
                    display: 'flex',
                    flexDirection: 'column',
                    gap: '0.55rem',
                  }}
                >
                  <label style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', cursor: 'pointer', gap: '0.5rem', margin: 0 }}>
                    <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                      {t.studio.sourceLabelToggleTitle}
                    </span>
                    <input
                      type="checkbox"
                      checked={sourceWatermarkLabelEnabled}
                      onChange={e => setSourceWatermarkLabelEnabled(e.target.checked)}
                      style={{ accentColor: 'var(--primary)', width: '15px', height: '15px', cursor: 'pointer', margin: 0 }}
                    />
                  </label>
                  {sourceWatermarkLabelEnabled && (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
                      <input
                        type="text"
                        className="studio-title-input"
                        placeholder={t.studio.sourceLabelInputPlaceholder(autoPlatformSourceLabel)}
                        value={sourceWatermarkLabelText}
                        onChange={e => setSourceWatermarkLabelText(e.target.value)}
                        style={{ fontSize: '0.8rem', padding: '0.45rem 0.7rem', background: 'var(--bg-input, #ffffff)', color: 'var(--text-primary)' }}
                      />
                      <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem' }}>
                        {([
                          { value: 'top', label: t.studio.sourceLabelPosTop },
                          { value: 'left', label: t.studio.sourceLabelPosLeft },
                          { value: 'bottom', label: t.studio.sourceLabelPosBottom },
                        ] as const).map(posOpt => (
                          <button
                            key={posOpt.value}
                            type="button"
                            className={`pill-btn ${sourceWatermarkLabelPosition === posOpt.value ? 'active' : ''}`}
                            onClick={() => setSourceWatermarkLabelPosition(posOpt.value)}
                            style={{ fontSize: '0.72rem', padding: '0.28rem 0.6rem' }}
                          >
                            {posOpt.label}
                          </button>
                        ))}
                      </div>

                      {activeSettingsTab !== 'all' && (
                        <button
                          type="button"
                          className="compact-detail-toggle-btn"
                          onClick={() => setCompactWmLabelStyleOpen(prev => !prev)}
                        >
                          <span>
                            {t.studio.compactDetailWmLabel || '🎨 Detail Warna & Outline Label'} ({sourceWatermarkLabelOutlineWidth === 0 ? '0px' : `${sourceWatermarkLabelOutlineWidth}px`})
                          </span>
                          <span>{compactWmLabelStyleOpen ? '▴' : '▾'}</span>
                        </button>
                      )}

                      {showWmLabelDetails && (
                        <>
                      {/* Outline Thickness Slider + Quick Presets */}
                      <div style={{ marginTop: '0.6rem', display: 'flex', flexDirection: 'column', gap: '0.3rem' }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: '0.72rem', color: 'var(--text-secondary, #475569)', fontWeight: 600 }}>
                          <span>{t.studio.sourceLabelOutlineWidthLabel}:</span>
                          <span style={{ color: sourceWatermarkLabelOutlineWidth === 0 ? 'var(--text-muted, #64748b)' : 'var(--primary, #7c3aed)', fontWeight: 700 }}>
                            {sourceWatermarkLabelOutlineWidth === 0 ? t.studio.sourceLabelNoOutline : `${sourceWatermarkLabelOutlineWidth}px`}
                          </span>
                        </div>
                        <input
                          type="range"
                          min={0}
                          max={8}
                          step={1}
                          value={sourceWatermarkLabelOutlineWidth}
                          onChange={(e) => setSourceWatermarkLabelOutlineWidth(Number(e.target.value))}
                          style={{ width: '100%', accentColor: 'var(--accent-solid, #7c3aed)', cursor: 'pointer' }}
                        />
                        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.25rem' }}>
                          {[0, 1, 2, 4, 6].map((wPreset) => (
                            <button
                              key={wPreset}
                              type="button"
                              className={`pill-btn ${sourceWatermarkLabelOutlineWidth === wPreset ? 'active' : ''}`}
                              onClick={() => setSourceWatermarkLabelOutlineWidth(wPreset)}
                              style={{ fontSize: '0.68rem', padding: '0.18rem 0.45rem' }}
                            >
                              {wPreset === 0 ? '0px' : `${wPreset}px`}
                            </button>
                          ))}
                        </div>
                      </div>

                      {/* Label Text & Outline Color Palettes */}
                      {[
                        {
                          key: 'text-color',
                          title: t.studio.sourceLabelTextColorLabel,
                          value: sourceWatermarkLabelColor,
                          onChange: setSourceWatermarkLabelColor,
                          presets: ['#f8fafc', '#ffffff', '#fde047', '#facc15', '#38bdf8', '#a78bfa', '#f472b6', '#4ade80', '#fb923c', '#ef4444', '#0f172a'],
                          disabled: false,
                        },
                        {
                          key: 'outline-color',
                          title: t.studio.sourceLabelOutlineColorLabel,
                          value: sourceWatermarkLabelOutlineColor,
                          onChange: setSourceWatermarkLabelOutlineColor,
                          presets: ['#0f172a', '#000000', '#1e293b', '#334155', '#7c3aed', '#dc2626', '#2563eb', '#059669', '#ffffff'],
                          disabled: sourceWatermarkLabelOutlineWidth === 0,
                        },
                      ].map((paletteRow) => (
                        <div
                          key={paletteRow.key}
                          style={{
                            marginTop: '0.55rem',
                            opacity: paletteRow.disabled ? 0.5 : 1,
                            transition: 'opacity 0.15s ease',
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.3rem' }}>
                            <span style={{ fontSize: '0.72rem', fontWeight: 600, color: 'var(--text-secondary, #475569)' }}>{paletteRow.title}</span>
                            <span style={{ fontSize: '0.68rem', fontFamily: 'var(--font-mono)', color: 'var(--text-muted, #64748b)' }}>
                              {paletteRow.value.toUpperCase()}
                            </span>
                          </div>
                          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: '0.3rem' }}>
                            {paletteRow.presets.map((hex) => {
                              const isActive = paletteRow.value.toLowerCase() === hex.toLowerCase();
                              return (
                                <button
                                  key={hex}
                                  type="button"
                                  disabled={paletteRow.disabled}
                                  onClick={() => paletteRow.onChange(hex)}
                                  title={hex}
                                  style={{
                                    width: '20px',
                                    height: '20px',
                                    borderRadius: '6px',
                                    background: hex,
                                    border: isActive ? '2px solid var(--primary, #7c3aed)' : '1px solid var(--border-color, #cbd5e1)',
                                    boxShadow: isActive ? '0 0 0 2px rgba(124, 58, 237, 0.25)' : 'none',
                                    cursor: paletteRow.disabled ? 'not-allowed' : 'pointer',
                                    padding: 0,
                                  }}
                                />
                              );
                            })}
                            <input
                              type="color"
                              disabled={paletteRow.disabled}
                              value={paletteRow.value}
                              onChange={(e) => paletteRow.onChange(e.target.value)}
                              title={paletteRow.title}
                              style={{
                                width: '24px',
                                height: '22px',
                                padding: '1px',
                                borderRadius: '6px',
                                border: '1px solid var(--border-color, #cbd5e1)',
                                background: 'var(--bg-input, #ffffff)',
                                cursor: paletteRow.disabled ? 'not-allowed' : 'pointer',
                              }}
                            />
                          </div>
                        </div>
                      ))}
                        </>
                      )}
                    </div>
                  )}
                </div>

                {/* Sliders for Source Watermark */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem', marginTop: '0.4rem' }}>
                  {/* Size */}
                  <div className="slider-control-item">
                    <div className="slider-label-row">
                      <span className="slider-label">Ukuran Logo Sumber:</span>
                      <div className="slider-input-badge-wrap">
                        <input
                          type="number"
                          className="slider-number-input"
                          min={0}
                          max={500}
                          value={sourceWatermarkSize}
                          onChange={e => setSourceWatermarkSize(Math.max(0, Math.min(500, Number(e.target.value) || 0)))}
                        />
                        <span className="slider-input-unit">%</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min="0"
                      max="500"
                      step="1"
                      value={sourceWatermarkSize}
                      onChange={e => setSourceWatermarkSize(Number(e.target.value))}
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, (sourceWatermarkSize / 500) * 100))}%` } as React.CSSProperties}
                    />
                    <div className="slider-quick-buttons" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginTop: '0.35rem' }}>
                      {[10, 20, 25, 50, 100, 200].map(sz => (
                        <button
                          key={sz}
                          type="button"
                          className={`quick-sz-btn ${sourceWatermarkSize === sz ? 'active' : ''}`}
                          style={{
                            padding: '0.2rem 0.5rem',
                            fontSize: '0.72rem',
                            borderRadius: '4px',
                            background: sourceWatermarkSize === sz ? 'var(--accent-solid, var(--primary, #833ab4))' : 'var(--bg-item, #ffffff)',
                            color: sourceWatermarkSize === sz ? '#ffffff' : 'var(--text-secondary)',
                            border: sourceWatermarkSize === sz ? '1px solid var(--accent-solid, var(--primary, #833ab4))' : '1px solid var(--border-color, #cbd5e1)',
                            cursor: 'pointer',
                          }}
                          onClick={() => setSourceWatermarkSize(sz)}
                        >
                          {sz}%
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Opacity */}
                  <div className="slider-control-item">
                    <div className="slider-label-row">
                      <span className="slider-label">Transparansi / Opasitas:</span>
                      <div className="slider-input-badge-wrap">
                        <input
                          type="number"
                          className="slider-number-input"
                          min={10}
                          max={100}
                          value={sourceWatermarkOpacity}
                          onChange={e => setSourceWatermarkOpacity(Math.max(10, Math.min(100, Number(e.target.value) || 10)))}
                        />
                        <span className="slider-input-unit">%</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min="10"
                      max="100"
                      step="5"
                      value={sourceWatermarkOpacity}
                      onChange={e => setSourceWatermarkOpacity(Number(e.target.value))}
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, ((sourceWatermarkOpacity - 10) / 90) * 100))}%` } as React.CSSProperties}
                    />
                  </div>

                  {/* Horizontal Position X */}
                  <div className="slider-control-item">
                    <div className="slider-label-row">
                      <span className="slider-label">{t.studio.watermarkXLabel}</span>
                      <div className="slider-input-badge-wrap">
                        <input
                          type="number"
                          className="slider-number-input"
                          min={0}
                          max={100}
                          value={sourceWatermarkX}
                          onChange={e => setSourceWatermarkX(Math.max(0, Math.min(100, Number(e.target.value) || 0)))}
                        />
                        <span className="slider-input-unit">%</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min="0"
                      max="100"
                      step="1"
                      value={sourceWatermarkX}
                      onChange={e => setSourceWatermarkX(Number(e.target.value))}
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, sourceWatermarkX))}%` } as React.CSSProperties}
                    />
                  </div>

                  {/* Vertical Position Y */}
                  <div className="slider-control-item">
                    <div className="slider-label-row">
                      <span className="slider-label">{t.studio.watermarkYLabel}</span>
                      <div className="slider-input-badge-wrap">
                        <input
                          type="number"
                          className="slider-number-input"
                          min={0}
                          max={100}
                          value={sourceWatermarkY}
                          onChange={e => setSourceWatermarkY(Math.max(0, Math.min(100, Number(e.target.value) || 0)))}
                        />
                        <span className="slider-input-unit">%</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min="0"
                      max="100"
                      step="1"
                      value={sourceWatermarkY}
                      onChange={e => setSourceWatermarkY(Number(e.target.value))}
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, sourceWatermarkY))}%` } as React.CSSProperties}
                    />
                  </div>

                  {/* Quick Preset Buttons */}
                  <div className="slider-quick-buttons" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginTop: '0.35rem' }}>
                    <button type="button" onClick={() => applySourceWatermarkPreset('tl')}>{t.studio.watermarkPresetTopLeft}</button>
                    <button type="button" onClick={() => applySourceWatermarkPreset('tc')}>{t.studio.watermarkPresetTopCenter}</button>
                    <button type="button" onClick={() => applySourceWatermarkPreset('tr')}>{t.studio.watermarkPresetTopRight}</button>
                    <button type="button" onClick={() => applySourceWatermarkPreset('c')}>{t.studio.watermarkPresetCenter}</button>
                    <button type="button" onClick={() => applySourceWatermarkPreset('bl')}>{t.studio.watermarkPresetBottomLeft}</button>
                    <button type="button" onClick={() => applySourceWatermarkPreset('bc')}>{t.studio.watermarkPresetBottomCenter}</button>
                    <button type="button" onClick={() => applySourceWatermarkPreset('br')}>{t.studio.watermarkPresetBottomRight}</button>
                  </div>

                  {/* Reset Button */}
                  <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '0.2rem' }}>
                    <button
                      type="button"
                      onClick={handleResetSourceWatermark}
                      style={{
                        background: 'var(--badge-danger-bg, #fee2e2)',
                        color: 'var(--badge-danger-text, #dc2626)',
                        border: '1px solid var(--badge-danger-border, #fca5a5)',
                        fontSize: '0.72rem',
                        padding: '0.25rem 0.6rem',
                        borderRadius: '5px',
                        cursor: 'pointer',
                        fontWeight: 600,
                      }}
                    >
                      ↺ Reset Watermark Sumber
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
          )}

          {showWmCreator && (
          /* 8b. Watermark Pembuat Klip (Media Sendiri / Kreator) */
          <div className="studio-card-group group-watermark" style={!creatorWatermarkEnabled ? { padding: '1rem 1.4rem' } : undefined}>
            <div className="group-header" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: creatorWatermarkEnabled ? '0.85rem' : 0 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
                <span className="group-title" style={{ margin: 0 }}>💎 Watermark Pembuat Klip (Media Sendiri)</span>
                <label style={{ display: 'inline-flex', alignItems: 'center', cursor: 'pointer', margin: 0 }}>
                  <input
                    type="checkbox"
                    checked={creatorWatermarkEnabled}
                    onChange={e => setCreatorWatermarkEnabled(e.target.checked)}
                    style={{ accentColor: 'var(--primary)', width: '15px', height: '15px', cursor: 'pointer', margin: 0 }}
                  />
                </label>
                <span className={`status-pill ${creatorWatermarkEnabled ? 'pill-active' : ''}`} style={{ fontSize: '0.68rem', padding: '0.15rem 0.5rem', fontWeight: 500 }}>
                  {creatorWatermarkEnabled ? t.studio.watermarkBadgeEnabled : t.studio.watermarkBadgeDisabled}
                </span>
              </div>
            </div>

            {creatorWatermarkEnabled && (
              <div className="group-content" style={{ marginTop: '0.6rem' }}>
                <div style={{ fontSize: '0.74rem', color: 'var(--module-text-muted)', marginBottom: '0.85rem' }}>
                  Watermark pribadi milik Anda untuk menandai hak cipta klip. Unggah gambar/media logo sendiri atau ketik nama akun medsos Anda.
                </div>

                {/* Type Selection */}
                <div className="watermark-type-toggle" style={{ display: 'flex', alignItems: 'center', gap: '0.8rem', marginBottom: '0.75rem' }}>
                  <span style={{ fontSize: '0.78rem', color: 'var(--module-text-secondary)', fontWeight: 600 }}>Jenis Media:</span>
                  <div className="toggle-pill-group">
                    <button
                      type="button"
                      className={`pill-btn ${creatorWatermarkType === 'image' ? 'active' : ''}`}
                      onClick={() => setCreatorWatermarkType('image')}
                    >
                      🖼️ Media / Logo Gambar
                    </button>
                    <button
                      type="button"
                      className={`pill-btn ${creatorWatermarkType === 'text' ? 'active' : ''}`}
                      onClick={() => setCreatorWatermarkType('text')}
                    >
                      ✍️ Teks / Nama Akun
                    </button>
                  </div>
                </div>

                {creatorWatermarkType === 'image' ? (
                  <div className="watermark-upload-area" style={{ marginBottom: '0.85rem' }}>
                    {!creatorWatermarkImageUrl ? (
                      <label
                        className={`bgm-dropzone ${isCreatorWatermarkDragging ? 'drag-over' : ''}`}
                        onDragOver={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          setIsCreatorWatermarkDragging(true);
                        }}
                        onDragLeave={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          setIsCreatorWatermarkDragging(false);
                        }}
                        onDrop={(e) => {
                          e.preventDefault();
                          e.stopPropagation();
                          setIsCreatorWatermarkDragging(false);
                          const file = e.dataTransfer.files?.[0];
                          if (file) uploadCreatorWatermarkFile(file);
                        }}
                      >
                        <input
                          type="file"
                          accept="image/png,image/jpeg,image/webp,image/svg+xml,image/*"
                          onChange={handleCreatorWatermarkUpload}
                          style={{ display: 'none' }}
                          disabled={isUploadingCreatorWatermark}
                        />
                        <div className="dropzone-icon">
                          {isUploadingCreatorWatermark ? (
                            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>
                          ) : isCreatorWatermarkDragging ? (
                            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><polyline points="20 6 9 17 4 12"/></svg>
                          ) : (
                            <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
                          )}
                        </div>
                        <div className="dropzone-text">
                          <span className="dropzone-main-text">
                            {isUploadingCreatorWatermark ? 'Mengunggah Media Sendiri...' : isCreatorWatermarkDragging ? 'Lepaskan Gambar di Sini' : 'Unggah Media / Logo Sendiri'}
                          </span>
                          <span className="dropzone-sub-text">Pilih file gambar PNG transparan, JPG, atau WEBP (klik atau seret ke area ini)</span>
                        </div>
                      </label>
                    ) : (
                      <div className="bgm-active-file-row">
                        <div className="bgm-info">
                          <img
                            src={creatorWatermarkImageUrl}
                            alt="Creator Watermark"
                            onError={handleCreatorImageBroken}
                            style={{ width: '28px', height: '28px', objectFit: 'contain', borderRadius: '4px', background: 'rgba(255,255,255,0.08)' }}
                          />
                          <div className="bgm-details">
                            <span className="bgm-filename" title={creatorWatermarkImageFileName}>{creatorWatermarkImageFileName}</span>
                            <span className="bgm-status-tag">Media Terpasang</span>
                          </div>
                        </div>
                        <button
                          type="button"
                          className="bgm-remove-btn"
                          onClick={handleRemoveCreatorWatermarkImage}
                          title="Hapus gambar watermark sendiri"
                        >
                          ✕
                        </button>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="watermark-text-wrap" style={{ display: 'flex', flexDirection: 'column', gap: '0.35rem', marginBottom: '0.85rem' }}>
                    <input
                      type="text"
                      className="studio-title-input"
                      placeholder="Contoh: @kreator_hebat atau Ocypus Clip Pro"
                      value={creatorWatermarkText}
                      onChange={e => setCreatorWatermarkText(e.target.value)}
                      style={{ fontSize: '0.85rem', padding: '0.55rem 0.8rem' }}
                    />
                  </div>
                )}

                {/* Sliders for Creator Watermark */}
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem', marginTop: '0.4rem' }}>
                  {/* Size */}
                  <div className="slider-control-item">
                    <div className="slider-label-row">
                      <span className="slider-label">Ukuran Watermark Pembuat:</span>
                      <div className="slider-input-badge-wrap">
                        <input
                          type="number"
                          className="slider-number-input"
                          min={0}
                          max={500}
                          value={creatorWatermarkSize}
                          onChange={e => setCreatorWatermarkSize(Math.max(0, Math.min(500, Number(e.target.value) || 0)))}
                        />
                        <span className="slider-input-unit">%</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min="0"
                      max="500"
                      step="1"
                      value={creatorWatermarkSize}
                      onChange={e => setCreatorWatermarkSize(Number(e.target.value))}
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, (creatorWatermarkSize / 500) * 100))}%` } as React.CSSProperties}
                    />
                    <div className="slider-quick-buttons" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginTop: '0.35rem' }}>
                      {[10, 20, 25, 50, 100, 200].map(sz => (
                        <button
                          key={sz}
                          type="button"
                          className={`quick-sz-btn ${creatorWatermarkSize === sz ? 'active' : ''}`}
                          style={{
                            padding: '0.2rem 0.5rem',
                            fontSize: '0.72rem',
                            borderRadius: '4px',
                            background: creatorWatermarkSize === sz ? 'var(--accent-solid, var(--primary, #833ab4))' : 'var(--bg-item, #ffffff)',
                            color: creatorWatermarkSize === sz ? '#ffffff' : 'var(--text-secondary)',
                            border: creatorWatermarkSize === sz ? '1px solid var(--accent-solid, var(--primary, #833ab4))' : '1px solid var(--border-color, #cbd5e1)',
                            cursor: 'pointer',
                          }}
                          onClick={() => setCreatorWatermarkSize(sz)}
                        >
                          {sz}%
                        </button>
                      ))}
                    </div>
                  </div>

                  {/* Opacity */}
                  <div className="slider-control-item">
                    <div className="slider-label-row">
                      <span className="slider-label">Transparansi / Opasitas:</span>
                      <div className="slider-input-badge-wrap">
                        <input
                          type="number"
                          className="slider-number-input"
                          min={10}
                          max={100}
                          value={creatorWatermarkOpacity}
                          onChange={e => setCreatorWatermarkOpacity(Math.max(10, Math.min(100, Number(e.target.value) || 10)))}
                        />
                        <span className="slider-input-unit">%</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min="10"
                      max="100"
                      step="5"
                      value={creatorWatermarkOpacity}
                      onChange={e => setCreatorWatermarkOpacity(Number(e.target.value))}
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, ((creatorWatermarkOpacity - 10) / 90) * 100))}%` } as React.CSSProperties}
                    />
                  </div>

                  {/* Horizontal Position X */}
                  <div className="slider-control-item">
                    <div className="slider-label-row">
                      <span className="slider-label">{t.studio.watermarkXLabel}</span>
                      <div className="slider-input-badge-wrap">
                        <input
                          type="number"
                          className="slider-number-input"
                          min={0}
                          max={100}
                          value={creatorWatermarkX}
                          onChange={e => setCreatorWatermarkX(Math.max(0, Math.min(100, Number(e.target.value) || 0)))}
                        />
                        <span className="slider-input-unit">%</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min="0"
                      max="100"
                      step="1"
                      value={creatorWatermarkX}
                      onChange={e => setCreatorWatermarkX(Number(e.target.value))}
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, creatorWatermarkX))}%` } as React.CSSProperties}
                    />
                  </div>

                  {/* Vertical Position Y */}
                  <div className="slider-control-item">
                    <div className="slider-label-row">
                      <span className="slider-label">{t.studio.watermarkYLabel}</span>
                      <div className="slider-input-badge-wrap">
                        <input
                          type="number"
                          className="slider-number-input"
                          min={0}
                          max={100}
                          value={creatorWatermarkY}
                          onChange={e => setCreatorWatermarkY(Math.max(0, Math.min(100, Number(e.target.value) || 0)))}
                        />
                        <span className="slider-input-unit">%</span>
                      </div>
                    </div>
                    <input
                      type="range"
                      className="studio-slider"
                      min="0"
                      max="100"
                      step="1"
                      value={creatorWatermarkY}
                      onChange={e => setCreatorWatermarkY(Number(e.target.value))}
                      style={{ '--slider-progress': `${Math.max(0, Math.min(100, creatorWatermarkY))}%` } as React.CSSProperties}
                    />
                  </div>

                  {/* Quick Preset Buttons */}
                  <div className="slider-quick-buttons" style={{ display: 'flex', flexWrap: 'wrap', gap: '0.35rem', marginTop: '0.35rem' }}>
                    <button type="button" onClick={() => applyCreatorWatermarkPreset('tl')}>{t.studio.watermarkPresetTopLeft}</button>
                    <button type="button" onClick={() => applyCreatorWatermarkPreset('tc')}>{t.studio.watermarkPresetTopCenter}</button>
                    <button type="button" onClick={() => applyCreatorWatermarkPreset('tr')}>{t.studio.watermarkPresetTopRight}</button>
                    <button type="button" onClick={() => applyCreatorWatermarkPreset('c')}>{t.studio.watermarkPresetCenter}</button>
                    <button type="button" onClick={() => applyCreatorWatermarkPreset('bl')}>{t.studio.watermarkPresetBottomLeft}</button>
                    <button type="button" onClick={() => applyCreatorWatermarkPreset('bc')}>{t.studio.watermarkPresetBottomCenter}</button>
                    <button type="button" onClick={() => applyCreatorWatermarkPreset('br')}>{t.studio.watermarkPresetBottomRight}</button>
                  </div>

                  {/* Reset Button */}
                  <div style={{ display: 'flex', justifyContent: 'flex-end', marginTop: '0.2rem' }}>
                    <button
                      type="button"
                      onClick={handleResetCreatorWatermark}
                      style={{
                        background: 'var(--badge-danger-bg, #fee2e2)',
                        color: 'var(--badge-danger-text, #dc2626)',
                        border: '1px solid var(--badge-danger-border, #fca5a5)',
                        fontSize: '0.72rem',
                        padding: '0.25rem 0.6rem',
                        borderRadius: '5px',
                        cursor: 'pointer',
                        fontWeight: 600,
                      }}
                    >
                      ↺ Reset Watermark Pembuat
                    </button>
                  </div>

                  <p className="bgm-hint-text">{t.studio.watermarkDragHint}</p>
                </div>
              </div>
            )}
          </div>
          )}
        </>
      )}

      {/* TAB 6: Export & Render Settings */}
      {(activeSettingsTab === 'export' || activeSettingsTab === 'all') && (
        <>
          {/* Video File Name Option */}
          <div className="studio-card-group group-filename">
            <div className="group-header">
              <span className="group-title">{t.studio.fileNameTitle}</span>
              <span className="group-badge">{t.studio.fileNameBadge}</span>
            </div>

            <div className="hook-prefix-suffix-grid">
              <div className="hook-input-col">
                <label className="hook-input-label">{t.studio.fileNamePrefixLabel}</label>
                <input
                  type="text"
                  className="studio-text-input"
                  placeholder={t.studio.fileNamePrefixPlaceholder}
                  value={fileNamePrefix}
                  onChange={e => setFileNamePrefix(e.target.value)}
                />
              </div>
              <div className="hook-input-col">
                <label className="hook-input-label">{t.studio.fileNameSuffixLabel}</label>
                <input
                  type="text"
                  className="studio-text-input"
                  placeholder={t.studio.fileNameSuffixPlaceholder}
                  value={fileNameSuffix}
                  onChange={e => setFileNameSuffix(e.target.value)}
                />
              </div>
            </div>

            {/* Filename Output Example Preview Box */}
            <div className="filename-preview-box">
              <div className="filename-preview-header">
                <span className="filename-preview-label">{t.studio.fileNameExampleLabel}</span>
                <span className="filename-preview-tag">.mp4</span>
              </div>
              <div className="filename-preview-display">
                <span className="fn-icon" style={{ display: 'inline-flex', alignItems: 'center', justifyContent: 'center' }}>
                  <FileCode size={14} color="var(--primary)" />
                </span>
                <span className="fn-text">
                  {fileNamePrefix && <span className="pfx-highlight">{fileNamePrefix.replace(/[\\/*?:"<>|]/g, '').trim()} </span>}
                  <span className="base-highlight">{sampleCleanTitle}</span>
                  {fileNameSuffix && <span className="sfx-highlight"> {fileNameSuffix.replace(/[\\/*?:"<>|]/g, '').trim()}</span>}
                  <span className="ext-highlight">.mp4</span>
                </span>
              </div>
              <p className="filename-preview-tip">{t.studio.fileNameTip}</p>
            </div>
          </div>

          {/* Export Mode Switcher (Separate vs Merged Highlight Video) */}
          <div className="studio-card-group export-mode-group group-export-mode">
            <div className="group-header">
              <span className="group-title">* {t.studio.renderModeTitle}</span>
              {renderMode === 'merged' && (
                <span className="group-badge" style={{ background: 'var(--badge-success-bg, #dcfce7)', color: 'var(--badge-success-text, #15803d)', border: '1px solid var(--badge-success-border, #86efac)' }}>
                  {t.studio.compilationSegmentsSummary(selectedClips.length, totalSelectedDuration)}
                </span>
              )}
            </div>

            <div className="export-mode-switcher">
              <button
                type="button"
                className={`export-mode-btn ${renderMode === 'separate' ? 'active' : ''}`}
                onClick={() => setRenderMode('separate')}
              >
                <div className="mode-btn-content">
                  <span className="mode-btn-title">{t.studio.renderModeSeparate}</span>
                  <span className="mode-btn-desc">{t.studio.renderModeSeparateDesc}</span>
                </div>
              </button>

              <button
                type="button"
                className={`export-mode-btn ${renderMode === 'merged' ? 'active' : ''}`}
                onClick={() => setRenderMode('merged')}
              >
                <div className="mode-btn-content">
                  <span className="mode-btn-title">{t.studio.renderModeMerged}</span>
                  <span className="mode-btn-desc">{t.studio.renderModeMergedDesc}</span>
                </div>
              </button>
            </div>

            {/* If Merged mode is selected, show Merged Video File Name input */}
            {renderMode === 'merged' && (
              <div className="compilation-config-card">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.45rem' }}>
                  <label className="compilation-label" style={{ margin: 0, fontWeight: 500, fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
                    <span>[+] {t.studio.compilationHookLabel}</span>
                  </label>
                  <span style={{ fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 400 }}>
                    {t.studio.fileNameBadge || 'Optional'}
                  </span>
                </div>
                <input
                  type="text"
                  className="compilation-title-input"
                  placeholder={
                    (() => {
                      if (selectedClips.length === 0) return t.studio.compilationHookPlaceholder;
                      const first = selectedClips[0];
                      const firstKey = `${first.start_time}_${first.end_time}`;
                      const custom = customClipTitles[firstKey];
                      const base = (custom !== undefined && custom.trim()) ? custom.trim() : (first.title_suggestion || first.title || 'Highlight Video');
                      return `${base.trim()} (Merged)`;
                    })()
                  }
                  value={compilationTitle}
                  onChange={e => setCompilationTitle(e.target.value)}
                />
                <p style={{ margin: '0.4rem 0 0 0', fontSize: '0.72rem', color: 'var(--text-muted)', fontWeight: 400, lineHeight: 1.4 }}>
                  {t.studio.compilationFileNameHint}
                </p>
              </div>
            )}

            {/* Optional ZIP Archive Toggle */}
            <div style={{ marginTop: '0.9rem', paddingTop: '0.75rem', borderTop: '1px solid var(--module-divider, rgba(0, 0, 0, 0.08))', display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
              <div>
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--module-text-primary)', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                  <span>📦 Buat File ZIP Hasil Render</span>
                </div>
                <div style={{ fontSize: '0.70rem', color: 'var(--module-text-muted)', marginTop: '0.15rem' }}>
                  {createZip ? 'Mengompresi video ke file .zip setelah selesai render' : 'Simpan langsung sebagai .mp4 tanpa membuat file .zip (Hemat storage)'}
                </div>
              </div>
              <label style={{ display: 'inline-flex', alignItems: 'center', cursor: 'pointer', margin: 0 }}>
                <input
                  type="checkbox"
                  checked={createZip}
                  onChange={e => setCreateZip(e.target.checked)}
                  style={{ accentColor: 'var(--primary)', width: '16px', height: '16px', cursor: 'pointer' }}
                />
              </label>
            </div>

            {/* Pre-render Confirmation Guard Toggle */}
            <div style={{ marginTop: '0.75rem', paddingTop: '0.75rem', borderTop: '1px solid var(--module-divider, rgba(0, 0, 0, 0.08))', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '0.75rem' }}>
              <div>
                <div style={{ fontSize: '0.8rem', fontWeight: 600, color: 'var(--module-text-primary)', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                  <span>🛡️ {t.studio.renderConfirmSettingTitle}</span>
                </div>
                <div style={{ fontSize: '0.70rem', color: 'var(--module-text-muted)', marginTop: '0.15rem' }}>
                  {t.studio.renderConfirmSettingDesc}
                </div>
              </div>
              <label style={{ display: 'inline-flex', alignItems: 'center', cursor: 'pointer', margin: 0 }}>
                <input
                  type="checkbox"
                  checked={!skipRenderConfirm}
                  onChange={e => updateSkipRenderConfirm(!e.target.checked)}
                  style={{ accentColor: '#dc2626', width: '16px', height: '16px', cursor: 'pointer' }}
                />
              </label>
            </div>
          </div>

          {/* 10. Hardware Acceleration & Video Encoder (Placed at the very bottom of controls pane) */}
          <div className="studio-card-group group-hw">
            <div className="group-header" style={{ marginBottom: '0.65rem' }}>
              <span className="group-title">{t.studio.hwTitle}</span>
              <span className="group-badge" style={{ fontWeight: 600 }}>
                {hardwareAccel === 'browser_wasm'
                  ? 'WASM'
                  : hardwareAccel === 'auto'
                  ? (hardwareInfo?.recommended ? hardwareInfo.recommended.toUpperCase() : t.studio.hwDetectedPill)
                  : hardwareAccel.toUpperCase()}
              </span>
            </div>
            <p style={{ fontSize: '0.74rem', color: 'var(--module-text-muted)', margin: '0 0 0.65rem 0', lineHeight: 1.4, fontWeight: 400 }}>
              {t.studio.hwSubtitle}
            </p>

            <div className="hardware-custom-dropdown" ref={hwDropdownRef} style={{ position: 'relative' }}>
              {/* Trigger Button */}
              <button
                ref={hwTriggerRef}
                type="button"
                id="hardware-accel-select-trigger"
                className={`hw-trigger-btn ${hwDropdownOpen ? 'open' : ''}`}
                onClick={() => {
                  if (!hwDropdownOpen) {
                    updateHwDropdownPlacement();
                  }
                  setHwDropdownOpen(prev => !prev);
                }}
                aria-haspopup="listbox"
                aria-expanded={hwDropdownOpen}
              >
                <div className="hw-trigger-left">
                  <span className="hw-trigger-badge">
                    {hardwareAccel === 'client_gpu' ? 'GPU' : hardwareAccel === 'browser_wasm' ? 'WASM' : hardwareAccel.toUpperCase()}
                  </span>
                  <div className="hw-trigger-info">
                    <span className="hw-trigger-name">
                      {hardwareAccel === 'auto'
                        ? (hardwareInfo?.gpu_name ? `${t.studio.hwAuto} (${hardwareInfo.gpu_name})` : (hardwareInfo?.recommended ? `${t.studio.hwAuto} (${hardwareInfo.recommended.toUpperCase()})` : t.studio.hwAuto))
                        : hardwareAccel === 'nvenc'
                        ? (hardwareInfo?.gpu_name ? `NVIDIA NVENC (${hardwareInfo.gpu_name})` : t.studio.hwNvenc)
                        : hardwareAccel === 'client_gpu'
                        ? 'Client GPU'
                        : hardwareAccel === 'browser_wasm'
                        ? t.studio.hwWasm
                        : hardwareAccel === 'amf'
                        ? t.studio.hwAmf
                        : hardwareAccel === 'qsv'
                        ? t.studio.hwQsv
                        : t.studio.hwCpu}
                    </span>
                    <span className="hw-trigger-status-pill">
                      {hardwareAccel === 'auto'
                        ? (hardwareInfo?.recommended ? `[${t.studio.hwDetectedPill}: ${(hardwareInfo.gpu_name || hardwareInfo.recommended).toUpperCase()}]` : `[${t.studio.hwDetectedPill}]`)
                        : hardwareAccel === 'client_gpu'
                        ? '[WebCodecs GPU Accel]'
                        : hardwareAccel === 'browser_wasm'
                        ? '[Client Engine]'
                        : hardwareAccel === 'nvenc'
                        ? (hardwareInfo?.support?.nvenc ? `[${t.studio.hwSupportedPill}]` : `[${t.studio.hwUnavailablePill}]`)
                        : hardwareAccel === 'amf'
                        ? (hardwareInfo?.support?.amf ? `[${t.studio.hwSupportedPill}]` : `[${t.studio.hwUnavailablePill}]`)
                        : hardwareAccel === 'qsv'
                        ? (hardwareInfo?.support?.qsv ? `[${t.studio.hwSupportedPill}]` : `[${t.studio.hwUnavailablePill}]`)
                        : `[${t.studio.hwSupportedPill}]`}
                    </span>
                  </div>
                </div>
                <div className="hw-trigger-arrow">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" style={{ transform: hwDropdownOpen ? 'rotate(180deg)' : 'rotate(0deg)', transition: 'transform 0.2s ease' }}>
                    <polyline points="6 9 12 15 18 9"></polyline>
                  </svg>
                </div>
              </button>

              {/* Dropdown Menu */}
              {hwDropdownOpen && (
                <div
                  ref={hwMenuRef}
                  className={`hw-dropdown-menu ${hwDropdownDirection === 'up' ? 'open-upwards' : ''}`}
                  style={hwDropdownStyle}
                  role="listbox"
                >
                    {[
                      ...(hasWebCodecs ? [{
                        value: 'client_gpu' as HardwareAccelOption,
                        badge: 'GPU',
                        title: 'Browser Client GPU',
                        desc: 'Native WebCodecs VideoEncoder running in browser (0% Server CPU · Client GPU Accel)',
                        status: 'Default (Client GPU)',
                        isReady: true,
                        disabled: false,
                      }] : []),
                      {
                        value: 'browser_wasm' as HardwareAccelOption,
                        badge: 'WASM',
                        title: t.studio.hwWasm,
                        desc: t.studio.hwWasmDesc || 'Browser engine client-side (0% Server CPU)',
                        status: 'Browser WASM',
                        isReady: true,
                        disabled: false,
                      },
                      {
                        value: 'auto' as HardwareAccelOption,
                        badge: 'AUTO',
                        title: hardwareInfo?.gpu_name ? `${t.studio.hwAuto} (${hardwareInfo.gpu_name})` : t.studio.hwAuto,
                        desc: hardwareInfo?.recommended ? `${t.studio.hwAutoDesc} · Server Encoder: ${(hardwareInfo.gpu_name || hardwareInfo.recommended).toUpperCase()}` : t.studio.hwAutoDesc,
                        status: hardwareInfo?.recommended ? `Server ${(hardwareInfo.gpu_name || hardwareInfo.recommended).toUpperCase()}` : t.studio.hwDetectedPill,
                        isReady: true,
                        disabled: false,
                      },
                      {
                        value: 'nvenc' as HardwareAccelOption,
                        badge: 'NVENC',
                        title: hardwareInfo?.gpu_name ? `NVIDIA NVENC (${hardwareInfo.gpu_name})` : t.studio.hwNvenc,
                        desc: hardwareInfo?.gpu_name ? `Server GPU Hardware Encoding using ${hardwareInfo.gpu_name}` : t.studio.hwNvencDesc,
                        status: hardwareInfo?.support?.nvenc ? t.studio.hwSupportedPill : t.studio.hwUnavailablePill,
                        isReady: Boolean(hardwareInfo?.support?.nvenc),
                        disabled: Boolean(hardwareInfo?.support && !hardwareInfo.support.nvenc),
                      },
                      {
                        value: 'amf' as HardwareAccelOption,
                        badge: 'AMF',
                        title: t.studio.hwAmf,
                        desc: t.studio.hwAmfDesc,
                        status: hardwareInfo?.support?.amf ? t.studio.hwSupportedPill : t.studio.hwUnavailablePill,
                        isReady: Boolean(hardwareInfo?.support?.amf),
                        disabled: Boolean(hardwareInfo?.support && !hardwareInfo.support.amf),
                      },
                      {
                        value: 'qsv' as HardwareAccelOption,
                        badge: 'QSV',
                        title: t.studio.hwQsv,
                        desc: t.studio.hwQsvDesc,
                        status: hardwareInfo?.support?.qsv ? t.studio.hwSupportedPill : t.studio.hwUnavailablePill,
                        isReady: Boolean(hardwareInfo?.support?.qsv),
                        disabled: Boolean(hardwareInfo?.support && !hardwareInfo.support.qsv),
                      },
                      {
                        value: 'cpu' as HardwareAccelOption,
                        badge: 'CPU',
                        title: t.studio.hwCpu,
                        desc: t.studio.hwCpuDesc,
                        status: t.studio.hwSupportedPill,
                        isReady: true,
                        disabled: false,
                      },
                    ].map((opt) => {
                      const isSelected = hardwareAccel === opt.value;
                      return (
                        <div
                          key={opt.value}
                          className={`hw-dropdown-item ${isSelected ? 'active' : ''} ${opt.disabled ? 'disabled' : ''}`}
                          onClick={() => {
                            if (opt.disabled) return;
                            setHardwareAccel(opt.value);
                            setHwDropdownOpen(false);
                          }}
                          role="option"
                          aria-selected={isSelected}
                          aria-disabled={opt.disabled}
                        >
                          <div className="hw-item-left">
                            <span className={`hw-item-badge ${opt.badge.toLowerCase()}`}>
                              {opt.badge}
                            </span>
                            <div className="hw-item-text">
                              <div className="hw-item-heading">
                                <span className="hw-item-title">{opt.title}</span>
                                <span className={`hw-status-pill ${opt.isReady ? 'ready' : 'unavailable'}`}>
                                  [{opt.status}]
                                </span>
                              </div>
                              <span className="hw-item-desc">{opt.desc}</span>
                            </div>
                          </div>
                          {isSelected && (
                            <span className="hw-item-selected-check">✓</span>
                          )}
                        </div>
                      );
                    })}
                  </div>
              )}

              <div style={{ display: 'flex', alignItems: 'center', gap: '0.45rem', marginTop: '0.55rem', fontSize: '0.72rem', color: 'var(--module-text-muted)', fontWeight: 400 }}>
                <span>
                  {hardwareAccel === 'browser_wasm'
                    ? (t.studio.hwWasmDesc || 'Client-side browser WASM engine (Zero server load · 100% private in browser)')
                    : hardwareAccel === 'client_gpu'
                    ? 'Client GPU Hardware Acceleration · Native WebCodecs VideoEncoder (0% Server CPU)'
                    : hardwareAccel === 'auto'
                    ? (hardwareInfo?.gpu_name ? `${t.studio.hwAutoDesc} · Detected GPU: ${hardwareInfo.gpu_name}` : (hardwareInfo?.recommended ? `${t.studio.hwAutoDesc} · Recommended: ${hardwareInfo.recommended.toUpperCase()}` : t.studio.hwAutoDesc))
                    : hardwareAccel === 'nvenc'
                    ? (hardwareInfo?.gpu_name ? `Dedicated GPU Hardware Encoding using ${hardwareInfo.gpu_name}` : t.studio.hwNvencDesc)
                    : hardwareAccel === 'amf'
                    ? t.studio.hwAmfDesc
                    : hardwareAccel === 'qsv'
                    ? t.studio.hwQsvDesc
                    : t.studio.hwCpuDesc}
                </span>
              </div>
            </div>
          </div>
        </>
      )}
        </div>

        {/* Right Column: Real Video Live Preview */}
        <div className="studio-preview-pane">
          <div className="preview-sticky-wrap">
            {/* Top bar: Full-width running clip title (pinned clip # on left, only title scrolls) */}
            {currentPreviewClip && livePreviewClipTitle ? (
              <div className="preview-live-clip-title-bar" title={`#${previewClipIndex + 1} ${livePreviewClipTitle}`}>
                <span className="preview-live-clip-num">#{previewClipIndex + 1}</span>
                <div
                  ref={liveTitleViewportRef}
                  className={`preview-live-title-viewport ${isLiveTitleOverflow ? 'is-marquee' : ''}`}
                >
                  <span
                    ref={liveTitleMeasureRef}
                    className="preview-live-title-static"
                    aria-hidden="true"
                    style={{
                      position: 'absolute',
                      visibility: 'hidden',
                      pointerEvents: 'none',
                      whiteSpace: 'nowrap',
                      maxWidth: 'none',
                    }}
                  >
                    {livePreviewClipTitle}
                  </span>
                  {isLiveTitleOverflow ? (
                    <div
                      className="preview-live-title-marquee-track"
                      style={{ '--marquee-duration': `${liveTitleMarqueeSec}s` } as React.CSSProperties}
                    >
                      <span className="preview-live-title-marquee-copy">{livePreviewClipTitle}</span>
                      <span className="preview-live-title-marquee-copy" aria-hidden="true">{livePreviewClipTitle}</span>
                    </div>
                  ) : (
                    <span className="preview-live-title-static">{livePreviewClipTitle}</span>
                  )}
                </div>
              </div>
            ) : (
              <div className="preview-live-clip-title-bar" />
            )}

            {/* Studio Render History & Specs Card (below running title, above Live Preview) */}
            <div className="studio-render-history-card">
              <div
                className={`history-card-header ${showRenderSpecs ? '' : 'is-collapsed'}`}
                onClick={handleToggleRenderSpecs}
                style={{ cursor: 'pointer', userSelect: 'none' }}
              >
                <span className="history-card-title" title={t.studio.renderSpecsTitle}>{t.studio.renderSpecsTitle}</span>
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.32rem', flexShrink: 0 }}>
                  {!showRenderSpecs && batchProgress?.clips.some(c => c.status === 'completed') && (
                    <span
                      style={{
                        fontSize: '0.64rem',
                        fontWeight: 800,
                        color: '#ffffff',
                        background: '#16a34a',
                        padding: '0.1rem 0.36rem',
                        borderRadius: '5px',
                        whiteSpace: 'nowrap',
                      }}
                    >
                      ✓ {batchProgress.clips.filter(c => c.status === 'completed').length}
                    </span>
                  )}
                  <span className="history-badge-pill" style={{ whiteSpace: 'nowrap' }}>
                    {aspectRatio === '16:9' || aspectRatio === '16:9_landscape' || aspectRatio === '4:3' ? '1920×1080' : aspectRatio === '1:1' ? '1080×1080' : '1080×1920'}
                  </span>
                  {clipTrackingMeta.canRetrackCanvas && currentPreviewClip && (
                    <button
                      type="button"
                      className="retrack-preview-mini-btn"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleRetrackCurrentClip();
                      }}
                      disabled={isAutoTrackingLoading}
                      title={isClipUntracked ? t.studio.trackStartTooltip : t.studio.retrackTooltip}
                      aria-label={isClipUntracked ? t.studio.trackStartBtn : t.studio.retrackBtn}
                      style={
                        !isAutoTrackingLoading && isClipUntracked
                          ? {
                              background: '#7c3aed',
                              color: '#ffffff',
                              borderColor: '#6d28d9',
                              fontWeight: 700,
                            }
                          : undefined
                      }
                    >
                      <RefreshCw size={11} className={isAutoTrackingLoading ? 'spinner-icon' : ''} />
                      <span>
                        {isAutoTrackingLoading
                          ? t.studio.retrackRunning
                          : isClipUntracked
                          ? t.studio.trackStartBtn
                          : t.studio.retrackShortBtn}
                      </span>
                    </button>
                  )}
                  <button
                    type="button"
                    className="history-card-toggle-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      handleToggleRenderSpecs();
                    }}
                    aria-expanded={showRenderSpecs}
                    aria-label={showRenderSpecs ? (t.studio.hideSpecs || 'Sembunyikan') : (t.studio.showSpecs || 'Tampilkan')}
                    title={showRenderSpecs ? (t.studio.hideSpecs || 'Sembunyikan') : (t.studio.showSpecs || 'Tampilkan')}
                  >
                    {showRenderSpecs ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
                  </button>
                </div>
              </div>

              {showRenderSpecs && (
                <>
                  <div className="history-info-grid">
                <div className="history-info-item">
                  <span className="info-key">{t.studio.specResolution}</span>
                  <span className="info-val">
                    {aspectRatio === '16:9' || aspectRatio === '16:9_landscape'
                      ? '1920×1080 (16:9 Landscape)'
                      : aspectRatio === '1:1'
                      ? '1080×1080 (1:1 Square)'
                      : aspectRatio === '4:3'
                      ? '1920×1080 (4:3 Classic)'
                      : '1080×1920 (9:16 Portrait)'}
                  </span>
                </div>
                <div className="history-info-item history-hardware-item">
                  <span className="info-key">{t.studio.specHardware}</span>
                  <div className="history-hw-select-wrapper">
                    <select
                      className="history-hw-select"
                      value={hardwareAccel}
                      onChange={(e) => setHardwareAccel(e.target.value as HardwareAccelOption)}
                      title={t.studio.hwChangeHint}
                    >
                      {hasWebCodecs && (
                        <option value="client_gpu">
                          [GPU] Browser Client GPU
                        </option>
                      )}
                      <option value="browser_wasm">
                        [WASM] {t.studio.hwWasm || 'Browser WASM Engine'}
                      </option>
                      <option value="auto">
                        {t.studio.hwAuto} {hardwareInfo?.gpu_name ? `(${hardwareInfo.gpu_name})` : (hardwareInfo?.recommended ? `(${hardwareInfo.recommended.toUpperCase()})` : '')}
                      </option>
                      <option value="nvenc" disabled={hardwareInfo?.support && !hardwareInfo.support.nvenc}>
                        {hardwareInfo?.gpu_name ? `NVIDIA NVENC (${hardwareInfo.gpu_name})` : t.studio.hwNvenc} {hardwareInfo?.support?.nvenc ? `(${t.studio.hwSupportedPill})` : `(${t.studio.hwUnavailablePill})`}
                      </option>
                      <option value="amf" disabled={hardwareInfo?.support && !hardwareInfo.support.amf}>
                        {t.studio.hwAmf} {hardwareInfo?.support?.amf ? `(${t.studio.hwSupportedPill})` : `(${t.studio.hwUnavailablePill})`}
                      </option>
                      <option value="qsv" disabled={hardwareInfo?.support && !hardwareInfo.support.qsv}>
                        {t.studio.hwQsv} {hardwareInfo?.support?.qsv ? `(${t.studio.hwSupportedPill})` : `(${t.studio.hwUnavailablePill})`}
                      </option>
                      <option value="cpu">
                        {t.studio.hwCpu} ({t.studio.hwSupportedPill})
                      </option>
                    </select>
                  </div>
                </div>
                <div className="history-info-item">
                  <span className="info-key">{t.studio.specAspect}</span>
                  <span className="info-val">{aspectRatio} ({backgroundStyle})</span>
                </div>
                <div className="history-info-item">
                  <span className="info-key">{t.studio.specCaption}</span>
                  <span className="info-val">{captionStyle} · {captionFont} ({fontSizePx}px)</span>
                </div>
                {titlePosition !== 'none' && (
                  <div className="history-info-item">
                    <span className="info-key">Title Font:</span>
                    <span className="info-val">{titleFont} ({titleFontSizePx}px)</span>
                  </div>
                )}
                <div className="history-info-item">
                  <span className="info-key">{t.studio.specQueue}</span>
                  <span className="info-val">{t.studio.specQueueVal(selectedClips.length, allClips.length)}</span>
                </div>
                <div className="history-info-item">
                  <span className="info-key">{t.studio.specStatus}</span>
                  <span className="info-val">
                    {batchProgress?.overall_status === 'completed'
                      ? t.studio.statusCompleted(batchProgress.clips.filter(c => c.status === 'completed').length)
                      : isRendering
                      ? t.studio.statusRendering
                      : t.studio.statusReady}
                  </span>
                </div>
              </div>

              {/* Mini session output files list */}
              {batchProgress && batchProgress.clips.some(c => c.status === 'completed') && (
                <div className="history-recent-list">
                  <span className="recent-list-title">{t.studio.recentFilesTitle}</span>
                  <div className="recent-items-scroll">
                    {(() => {
                      const completedClips = batchProgress.clips.filter(c => c.status === 'completed');
                      return completedClips.map((c, i) => {
                        const { finalClipName, downloadHref } = buildClipDownloadMeta(
                          completedClips,
                          i,
                          titlePrefix,
                          titleSuffix,
                          fileNamePrefix,
                          fileNameSuffix
                        );
                        return (
                          <div key={i} className="recent-file-row">
                            <span className="file-idx">#{i + 1}</span>
                            <span className="file-name" title={c.title}>{c.title}</span>
                            {c.download_url && (
                              <div className="quick-dl-group">
                                <a
                                  href={downloadHref}
                                  download={`${finalClipName}.mp4`}
                                  className="quick-dl-btn"
                                  title={`Download ${finalClipName}.mp4`}
                                >
                                  ⬇️ MP4
                                </a>
                                {renderThumbnailDownloadControls(
                                  c.download_url,
                                  finalClipName,
                                  'quick-thumb-btn',
                                  'quick-yt-thumb-btn',
                                  false
                                )}
                              </div>
                            )}
                          </div>
                        );
                      });
                    })()}
                  </div>
                </div>
              )}
                </>
              )}
            </div>

            <div
              ref={phoneContainerRef}
              className={`phone-wireframe-container real-preview-container ${isLandscape ? 'is-landscape' : ''}`}
              style={{ width: `${phoneWidth}px`, height: `${phoneHeight}px` }}
            >
              {/* Background Backdrop (Black or Ambient Blurred) */}
              <div
                className="real-frame-bg-layer"
                style={{ backgroundColor: '#000000' }}
              >
                {backgroundStyle === 'blurred' && aspectRatio !== '9:16' && aspectRatio !== '9:16_split' && aspectRatio !== '9:16_adaptive' && aspectRatio !== '16:9_landscape' && (
                  <div className="ambient-blur-backdrop" style={{ overflow: 'hidden' }}>
                    {isDirectSource ? (
                      <video
                        ref={ambientVideoRef}
                        src={effectiveDirectVideoSrc}
                        playsInline
                        muted
                        onLoadedMetadata={handleFollowerVideoLoadedMetadata}
                        onError={handleDirectVideoError}
                        style={{
                          width: '100%',
                          height: '100%',
                          objectFit: 'cover',
                          filter: 'blur(20px) brightness(0.8) saturate(1.35)',
                          transform: 'scale(1.2)',
                          pointerEvents: 'none',
                        }}
                      />
                    ) : (
                      <img
                        src={videoId ? `https://img.youtube.com/vi/${videoId}/hqdefault.jpg` : undefined}
                        alt="Ambient Blurred"
                        style={{
                          width: '100%',
                          height: '100%',
                          objectFit: 'cover',
                          filter: 'blur(20px) brightness(0.8) saturate(1.35)',
                          transform: 'scale(1.2)',
                          pointerEvents: 'none',
                        }}
                      />
                    )}
                  </div>
                )}

                {/* Content Box with Live Video Player */}
                <div className={`wireframe-single-layout ${streamerPreset === 'split_top_cam' ? 'split-active' : ''}`}>
                  {/* Top Facecam Box if split_top_cam */}
                  {streamerPreset === 'split_top_cam' && (
                    <>
                      <div className={`wireframe-split-cam-box aspect-${aspectRatio.replace(':', '').replace('_', '')}`}>
                        <div className="wireframe-facecam-skeleton">
                          <div className="skeleton-grid-mesh"></div>
                          <div className="skeleton-reticle">
                            <span className="reticle-bracket top-left"></span>
                            <span className="reticle-bracket top-right"></span>
                            <span className="reticle-bracket bottom-left"></span>
                            <span className="reticle-bracket bottom-right"></span>
                            <div className="skeleton-avatar">
                              <svg width="34" height="34" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round">
                                <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                                <circle cx="12" cy="7" r="4"></circle>
                              </svg>
                            </div>
                          </div>
                          <div className="skeleton-label-wrap">
                            <span className="skeleton-main-label">STREAMER CAM</span>
                            <span className="skeleton-sub-label">
                              {facecamPosition === 'auto' ? `AUTO FACE-CROP (${aspectRatio})` : `${facecamPosition.toUpperCase().replace('_', '-')} CROP (${aspectRatio})`}
                            </span>
                          </div>
                        </div>
                        <div className="wireframe-cam-badge">
                          <span className="live-dot"></span> FACECAM ({facecamPosition === 'auto' ? 'AI AUTO' : facecamPosition.toUpperCase().replace('_', '-')})
                        </div>
                      </div>
                      <div className="wireframe-split-divider"></div>
                    </>
                  )}

                  {/* Content scaled by aspect ratio with real playable video */}
                  <div className={`wireframe-content-box aspect-${aspectRatio.replace(':', '').replace('_', '')} ${streamerPreset === 'split_top_cam' ? 'split-mode' : ''}`}>
                    <div className="wireframe-content-inner" key={`canvas-stage-${aspectRatio}`}>
                      {/* HTML5 or YouTube Player slot - ALWAYS STABLY MOUNTED */}
                      {(aspectRatio === '9:16_split' || aspectRatio === '9:16_adaptive') ? (
                        <div
                          className={`podcast-duo-live-split ${
                            previewPodcastLayoutType === 'full'
                              ? (aspectRatio === '9:16_adaptive' || effectivePodcastKeyframe?.fullFocusTarget === 'bottom'
                                  ? 'layout-full-bottom'
                                  : 'layout-full-top')
                              : ''
                          }`}
                          style={{
                            ['--split-half-h' as any]: podcastDivider ? 'calc(50% - 1.5px)' : '50%',
                          }}
                        >
                          {isDirectSource ? (
                            <>
                              {/* Single master decoder video (hidden behind canvas, guarantees 0ms frame lock across split/full) */}
                              <video
                                ref={directVideoRef}
                                src={effectiveDirectVideoSrc}
                                playsInline
                                muted={isMuted}
                                onLoadedMetadata={handlePrimaryVideoLoadedMetadata}
                                onLoadedData={(e) => drawPodcastCanvasFrame(e.currentTarget.currentTime)}
                                onSeeked={(e) => drawPodcastCanvasFrame(e.currentTarget.currentTime)}
                                onError={handleDirectVideoError}
                                style={{
                                  position: 'absolute',
                                  inset: 0,
                                  width: '100%',
                                  height: '100%',
                                  objectFit: 'contain',
                                  opacity: 0,
                                  pointerEvents: 'none',
                                }}
                                onTimeUpdate={(e) => {
                                  drawPodcastCanvasFrame(e.currentTarget.currentTime);
                                  setCurrentTime(toAbsTime(e.currentTarget.currentTime));
                                }}
                                onPlay={() => {
                                  setIsPlaying(true);
                                  startTracking();
                                  drawPodcastCanvasFrame(directVideoRef.current?.currentTime);
                                  if (ambientVideoRef.current) ambientVideoRef.current.play().catch(() => {});
                                }}
                                onPause={() => {
                                  setIsPlaying(false);
                                  stopTracking();
                                  drawPodcastCanvasFrame(directVideoRef.current?.currentTime);
                                  if (ambientVideoRef.current) ambientVideoRef.current.pause();
                                }}
                                onEnded={() => {
                                  if (isLooping && currentPreviewClip) {
                                    const loopVidT = toVideoTime(currentPreviewClip.start_time);
                                    if (directVideoRef.current) {
                                      directVideoRef.current.currentTime = loopVidT;
                                      directVideoRef.current.play().catch(() => {});
                                    }
                                    if (ambientVideoRef.current) {
                                      ambientVideoRef.current.currentTime = loopVidT;
                                      ambientVideoRef.current.play().catch(() => {});
                                    }
                                  }
                                }}
                              />
                              <canvas
                                ref={podcastCanvasRef}
                                width={720}
                                height={1280}
                                style={{
                                  position: 'absolute',
                                  inset: 0,
                                  width: '100%',
                                  height: '100%',
                                  display: 'block',
                                  background: '#000000',
                                  pointerEvents: 'none',
                                  zIndex: 1,
                                }}
                              />
                              {previewPodcastLayoutType !== 'full' ? (
                                <>
                                  <div
                                    style={{
                                      position: 'absolute',
                                      top: '8px',
                                      left: '8px',
                                      background: 'rgba(15, 23, 42, 0.85)',
                                      backdropFilter: 'blur(4px)',
                                      border: '1px solid rgba(56, 189, 248, 0.5)',
                                      borderRadius: '6px',
                                      padding: '2px 8px',
                                      fontSize: '0.62rem',
                                      fontWeight: 700,
                                      color: '#38bdf8',
                                      letterSpacing: '0.03em',
                                      zIndex: 4,
                                      pointerEvents: 'none',
                                      display: 'flex',
                                      alignItems: 'center',
                                      gap: '4px',
                                      boxShadow: '0 2px 8px rgba(0,0,0,0.6)',
                                    }}
                                  >
                                    <span>🎙️</span> {`ATAS (${previewPodcastTopCrop}%) • ${(previewPodcastTopZoom || 1.25).toFixed(2)}x`}
                                  </div>
                                  <div
                                    style={{
                                      position: 'absolute',
                                      bottom: '8px',
                                      left: '8px',
                                      background: 'rgba(15, 23, 42, 0.85)',
                                      backdropFilter: 'blur(4px)',
                                      border: '1px solid rgba(168, 85, 247, 0.5)',
                                      borderRadius: '6px',
                                      padding: '2px 8px',
                                      fontSize: '0.62rem',
                                      fontWeight: 700,
                                      color: '#c084fc',
                                      letterSpacing: '0.03em',
                                      zIndex: 4,
                                      pointerEvents: 'none',
                                      display: 'flex',
                                      alignItems: 'center',
                                      gap: '4px',
                                      boxShadow: '0 2px 8px rgba(0,0,0,0.6)',
                                    }}
                                  >
                                    <span>🎙️</span> {`BAWAH (${previewPodcastBottomCrop}%) • ${(previewPodcastBottomZoom || 1.25).toFixed(2)}x`}{podcastMirrorBottom ? ' 🪞' : ''}
                                  </div>
                                </>
                              ) : (
                                <div
                                  style={{
                                    position: 'absolute',
                                    bottom: '8px',
                                    left: '8px',
                                    background: 'rgba(15, 23, 42, 0.85)',
                                    backdropFilter: 'blur(4px)',
                                    border: '1px solid rgba(168, 85, 247, 0.5)',
                                    borderRadius: '6px',
                                    padding: '2px 8px',
                                    fontSize: '0.62rem',
                                    fontWeight: 700,
                                    color: '#c084fc',
                                    letterSpacing: '0.03em',
                                    zIndex: 4,
                                    pointerEvents: 'none',
                                    display: 'flex',
                                    alignItems: 'center',
                                    gap: '4px',
                                    boxShadow: '0 2px 8px rgba(0,0,0,0.6)',
                                  }}
                                >
                                  <span>📱</span> {aspectRatio === '9:16_adaptive' ? `ADAPTIF FULL (${previewPodcastBottomCrop}%)` : `1 LAYAR PENUH (${previewPodcastBottomCrop}%)`}{podcastMirrorBottom ? ' 🪞' : ''}
                                </div>
                              )}
                            </>
                          ) : (
                            <>
                              {/* Top Speaker 1 (YouTube/Twitch fallback while local MP4 pre-cache downloads) */}
                              <div className="podcast-speaker-box speaker-top">
                                <div
                                  id="studio-preview-yt-container-top"
                                  className={`studio-yt-embed-slot ${previewPodcastIsCut ? 'transition-cut' : ''}`}
                                  style={(() => {
                                    const isFullTopActive = previewPodcastLayoutType === 'full' && !(aspectRatio === '9:16_adaptive' || effectivePodcastKeyframe?.fullFocusTarget === 'bottom');
                                    const topScale = isFullTopActive ? (previewCameraZoom || 1.0) : 0.5 * (previewPodcastTopZoom || 1.25);
                                    return {
                                      opacity: playerReady ? 1 : 0,
                                      transition: 'opacity 0.25s ease',
                                      ['--yt-crop-pct' as any]: previewPodcastTopCrop,
                                      ['--yt-scale' as any]: topScale,
                                      ['--yt-mirror-sign' as any]: 1,
                                    };
                                  })()}
                                >
                                  <div id="studio-yt-iframe-slot-top"></div>
                                </div>
                                <div
                                  style={{
                                    position: 'absolute',
                                    top: '8px',
                                    left: '8px',
                                    background: 'rgba(15, 23, 42, 0.85)',
                                    backdropFilter: 'blur(4px)',
                                    border: '1px solid rgba(56, 189, 248, 0.5)',
                                    borderRadius: '6px',
                                    padding: '2px 8px',
                                    fontSize: '0.62rem',
                                    fontWeight: 700,
                                    color: '#38bdf8',
                                    letterSpacing: '0.03em',
                                    zIndex: 4,
                                    pointerEvents: 'none',
                                    display: 'flex',
                                    alignItems: 'center',
                                    gap: '4px',
                                    boxShadow: '0 2px 8px rgba(0,0,0,0.6)',
                                  }}
                                >
                                  <span>{previewPodcastLayoutType === 'full' ? '📱' : '🎙️'}</span> {previewPodcastLayoutType === 'full' ? (aspectRatio === '9:16_adaptive' ? `ADAPTIF FULL (${previewPodcastTopCrop}%)` : `1 LAYAR PENUH - PEMBICARA 1 (${previewPodcastTopCrop}%)`) : `ATAS (${previewPodcastTopCrop}%) • ${(previewPodcastTopZoom || 1.25).toFixed(2)}x`}
                                </div>
                              </div>

                              {/* Middle Divider */}
                              {podcastDivider && previewPodcastLayoutType !== 'full' && (
                                <div className="podcast-split-divider" />
                              )}

                              {/* Bottom Speaker 2 (YouTube/Twitch fallback master player) */}
                              <div className="podcast-speaker-box speaker-bottom">
                                {isTwitch ? (
                                  <div
                                    id="studio-preview-twitch-container"
                                    className="studio-yt-embed-slot"
                                    style={{
                                      opacity: playerReady ? 1 : 0,
                                      transition: 'opacity 0.25s ease',
                                      ['--preview-crop-pct' as any]: previewCropPercent,
                                    }}
                                  >
                                    <div id="studio-twitch-iframe-slot"></div>
                                  </div>
                                ) : (
                                  <div
                                    id="studio-preview-yt-container-bottom"
                                    className={`studio-yt-embed-slot ${previewPodcastIsCut ? 'transition-cut' : ''}`}
                                    style={(() => {
                                      const isFullBottomActive = previewPodcastLayoutType === 'full' && (aspectRatio === '9:16_adaptive' || effectivePodcastKeyframe?.fullFocusTarget === 'bottom');
                                      const botScale = isFullBottomActive ? (previewCameraZoom || 1.0) : 0.5 * (previewPodcastBottomZoom || 1.25);
                                      return {
                                        opacity: playerReady ? 1 : 0,
                                        transition: 'opacity 0.25s ease',
                                        ['--yt-crop-pct' as any]: previewPodcastBottomCrop,
                                        ['--yt-scale' as any]: botScale,
                                        ['--yt-mirror-sign' as any]: podcastMirrorBottom ? -1 : 1,
                                      };
                                    })()}
                                  >
                                    <div id="studio-yt-iframe-slot-bottom"></div>
                                  </div>
                                )}
                                <div
                                  style={{
                                    position: 'absolute',
                                    bottom: '8px',
                                    left: '8px',
                                    background: 'rgba(15, 23, 42, 0.85)',
                                    backdropFilter: 'blur(4px)',
                                    border: '1px solid rgba(168, 85, 247, 0.5)',
                                    borderRadius: '6px',
                                    padding: '2px 8px',
                                    fontSize: '0.62rem',
                                    fontWeight: 700,
                                    color: '#c084fc',
                                    letterSpacing: '0.03em',
                                    zIndex: 4,
                                    pointerEvents: 'none',
                                    display: 'flex',
                                    alignItems: 'center',
                                    gap: '4px',
                                    boxShadow: '0 2px 8px rgba(0,0,0,0.6)',
                                  }}
                                >
                                  <span>{previewPodcastLayoutType === 'full' ? '📱' : '🎙️'}</span> {previewPodcastLayoutType === 'full' ? (aspectRatio === '9:16_adaptive' ? `ADAPTIF FULL (${previewPodcastBottomCrop}%)` : `1 LAYAR PENUH - PEMBICARA 2 (${previewPodcastBottomCrop}%)`) : `BAWAH (${previewPodcastBottomCrop}%) • ${(previewPodcastBottomZoom || 1.25).toFixed(2)}x`}{podcastMirrorBottom ? ' 🪞' : ''}
                                </div>
                              </div>
                            </>
                          )}
                          <div
                            style={{
                              position: 'absolute',
                              top: '8px',
                              right: '8px',
                              background: 'rgba(15, 23, 42, 0.82)',
                              backdropFilter: 'blur(4px)',
                              border: `1px solid ${isDirectSource ? 'rgba(16, 185, 129, 0.55)' : 'rgba(245, 158, 11, 0.55)'}`,
                              borderRadius: '999px',
                              padding: '2px 7px',
                              fontSize: '0.56rem',
                              fontWeight: 700,
                              color: isDirectSource ? '#34d399' : '#fbbf24',
                              letterSpacing: '0.02em',
                              zIndex: 6,
                              pointerEvents: 'none',
                              boxShadow: '0 2px 8px rgba(0,0,0,0.55)',
                            }}
                          >
                            {isDirectSource ? '⚡ MP4 0-Frame' : (isAutoTrackingLoading ? 'Memuat MP4…' : 'YT Fallback')}
                          </div>
                        </div>
                      ) : isDirectSource ? (
                        <video
                          ref={directVideoRef}
                          src={effectiveDirectVideoSrc}
                          playsInline
                          muted={isMuted}
                          onLoadedMetadata={handlePrimaryVideoLoadedMetadata}
                          onError={handleDirectVideoError}
                          style={{
                            width: `${100 * (previewCameraZoom || 1.0)}%`,
                            height: `${100 * (previewCameraZoom || 1.0)}%`,
                            objectFit: isLandscape || aspectRatio === '16:9' ? 'contain' : 'cover',
                            objectPosition: isLandscape ? 'center center' : `${previewCropPercent}% 50%`,
                            transition: isLandscape || previewCropTransition === 'cut'
                              ? 'none'
                              : 'object-position 0.40s cubic-bezier(0.37, 0, 0.63, 1)'
                          }}
                          onTimeUpdate={(e) => {
                            setCurrentTime(toAbsTime(e.currentTarget.currentTime));
                          }}
                          onPlay={() => {
                            setIsPlaying(true);
                            startTracking();
                            if (ambientVideoRef.current) ambientVideoRef.current.play().catch(() => {});
                          }}
                          onPause={() => {
                            setIsPlaying(false);
                            stopTracking();
                            if (ambientVideoRef.current) ambientVideoRef.current.pause();
                          }}
                          onEnded={() => {
                            if (isLooping && currentPreviewClip) {
                              const loopVidT = toVideoTime(currentPreviewClip.start_time);
                              if (directVideoRef.current) {
                                directVideoRef.current.currentTime = loopVidT;
                                directVideoRef.current.play().catch(() => {});
                              }
                              if (ambientVideoRef.current) {
                                ambientVideoRef.current.currentTime = loopVidT;
                                ambientVideoRef.current.play().catch(() => {});
                              }
                            }
                          }}
                        />
                      ) : isTwitch ? (
                        <div
                          id="studio-preview-twitch-container"
                          className={`studio-yt-embed-slot${previewCropTransition === 'cut' ? ' transition-cut' : ''}`}
                          style={{
                            opacity: playerReady ? 1 : 0,
                            transition: 'opacity 0.25s ease',
                            ['--preview-crop-pct' as any]: previewCropPercent,
                          }}
                        >
                          <div id="studio-twitch-iframe-slot"></div>
                        </div>
                      ) : (
                        <div
                          id="studio-preview-yt-container-single"
                          className={`studio-yt-embed-slot${previewCropTransition === 'cut' ? ' transition-cut' : ''}`}
                          style={{
                            opacity: playerReady ? 1 : 0,
                            transition: 'opacity 0.25s ease',
                            ['--preview-crop-pct' as any]: previewCropPercent,
                            ['--camera-zoom' as any]: previewCameraZoom || 1.0,
                          }}
                        >
                          <div id="studio-yt-iframe-slot-single"></div>
                        </div>
                      )}

                      {/* Click overlay to toggle play/pause */}
                      <div
                        className="studio-preview-click-overlay"
                        onClick={togglePlayPause}
                        title={isPlaying ? t.studio.clickToPause : t.studio.clickToPlay}
                      >
                        {!isPlaying && (
                          <div className="preview-play-icon-bubble">
                            ▶
                          </div>
                        )}
                      </div>

                      {/* PIP Corner Box */}
                      {streamerPreset === 'pip_corner' && (
                        <div className="wireframe-pip-box" style={{ zIndex: 12 }}>
                          <div className="wireframe-pip-skeleton">
                            <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                              <path d="M20 21v-2a4 4 0 0 0-4-4H8a4 4 0 0 0-4 4v2"></path>
                              <circle cx="12" cy="7" r="4"></circle>
                            </svg>
                            <span className="pip-skeleton-text">CAM</span>
                          </div>
                          <div className="wireframe-pip-badge">[*] CAM</div>
                        </div>
                      )}

                      {/* Badge for Split Mode Bottom Feed */}
                      {streamerPreset === 'split_top_cam' && (
                        <div className="wireframe-gameplay-badge">
                          // GAMEPLAY ({aspectRatio})
                        </div>
                      )}

                      {isAutoTrackingLoading && isPortraitTrackRatio && enableFaceTracking && !isManualCropX && facecamPosition === 'auto' && streamerPreset === 'none' && autoTrackedKeyframes.length === 0 && (
                        <div
                          style={{
                            position: 'absolute',
                            top: '0.65rem',
                            left: '50%',
                            transform: 'translateX(-50%)',
                            zIndex: 18,
                            background: 'rgba(15, 23, 42, 0.78)',
                            color: '#fde68a',
                            border: '1px solid rgba(251, 191, 36, 0.45)',
                            padding: '0.24rem 0.6rem',
                            borderRadius: '999px',
                            fontSize: '0.66rem',
                            fontWeight: 600,
                            whiteSpace: 'nowrap',
                            pointerEvents: 'none',
                            backdropFilter: 'blur(4px)',
                          }}
                        >
                          ⏳ {t.studio.preparingPrecisionTracking || 'Menyiapkan pelacakan presisi MP4...'}
                        </div>
                      )}
                    </div>
                  </div>
                </div>

                {/* Hook Teaser Frame Overlay (Clean opening: centered title, no subtitles, no watermark) */}
                {isTeaserActive && (
                  <div className={`teaser-preview-overlay ${isTransitioning ? `teaser-trans-${hookTeaserTransition}` : ''}`}>
                    {hookTeaserCustomImageUrl ? (
                      <img src={hookTeaserCustomImageUrl} className="teaser-preview-bg" alt="Teaser Poster" />
                    ) : teaserAutoSnapshotUrl ? (
                      <img src={teaserAutoSnapshotUrl} className="teaser-preview-bg" alt="Teaser Snapshot" />
                    ) : videoId && currentPreviewClip ? (
                      <img
                        key={`teaser_frame_${clipStart}_${hookTeaserFrameTime}_${frameCacheVersion}`}
                        src={getClipFrameUrl(
                          videoId,
                          computeClipFrameTimestamp(currentPreviewClip, hookMode, hookTeaserFrameTime)
                        )}
                        className="teaser-preview-bg"
                        alt="Teaser Clip Frame"
                        onError={(e) => {
                          e.currentTarget.style.display = 'none';
                        }}
                      />
                    ) : (
                      <div
                        className="teaser-preview-bg"
                        style={{
                          background: 'radial-gradient(circle at center, rgba(30, 41, 59, 0.95) 0%, rgba(15, 23, 42, 0.98) 100%)',
                          display: 'flex',
                          flexDirection: 'column',
                          alignItems: 'center',
                          justifyContent: 'center',
                        }}
                      >
                        <div style={{
                          fontSize: '0.68rem',
                          fontWeight: 700,
                          color: '#38bdf8',
                          background: 'rgba(56, 189, 248, 0.14)',
                          border: '1px solid rgba(56, 189, 248, 0.35)',
                          padding: '4px 10px',
                          borderRadius: '12px',
                          letterSpacing: '0.04em',
                        }}>
                          📸 FRAME @ {formatTimestamp((hookTeaserFrameTime ?? 0) + clipStart)}
                        </div>
                      </div>
                    )}

                    {/* Centered Hook Title */}
                    {titlePosition !== 'none' && formattedTitle && (
                      <div className="teaser-preview-center-title">
                        <span
                          className="wireframe-title-text"
                          style={{
                            fontFamily: getFontFamilyWithFallback(titleFont),
                            fontSize: (() => {
                              const scale = isLandscape ? (320 / 1920) : (320 / 1080);
                              let px = Math.round(titleFontSizePx * scale);
                              if (titleLinesMode === '1' && formattedTitle.length > 18) {
                                px = Math.round(px * Math.max(0.55, 18 / formattedTitle.length));
                              }
                              const minPx = 4;
                              return `${Math.max(minPx, Math.round(px * 1.15))}px`;
                            })(),
                            lineHeight: titleLineCount >= 3 ? 1.10 : 1.08,
                            letterSpacing: '0.02em',
                            whiteSpace: 'pre-line',
                            textAlign: 'center',
                            color: '#ffffff',
                            fontWeight: getFontWeightForFamily(titleFont) as any,
                            paintOrder: 'stroke fill',
                            strokeLinejoin: 'round',
                            WebkitTextStroke: titleOutlineWidth > 0 ? `${(titleOutlineWidth * 0.35).toFixed(1)}px ${titleOutlineColor}` : 'none',
                            textShadow: titleOutlineWidth > 0
                              ? `0 0 2px ${titleOutlineColor}, 0 1px 3px rgba(0,0,0,0.95)`
                              : '0 0 2px #000, 0 1px 3px rgba(0,0,0,0.95), 0 0 5px rgba(0,0,0,0.8)',
                            background: titleBgEnabled ? (() => {
                              const hex = titleBgColor.replace('#', '');
                              const r = parseInt(hex.substring(0, 2), 16) || 0;
                              const g = parseInt(hex.substring(2, 4), 16) || 0;
                              const b = parseInt(hex.substring(4, 6), 16) || 0;
                              return `rgba(${r}, ${g}, ${b}, ${(titleBgOpacity / 100).toFixed(2)})`;
                            })() : 'transparent',
                            padding: titleBgEnabled ? '6px 14px' : '0 8px',
                            boxSizing: 'border-box',
                            borderRadius: titleBgEnabled ? '8px' : '0',
                            border: 'none',
                            boxShadow: titleBgEnabled ? '0 4px 14px rgba(0,0,0,0.5)' : 'none',
                            display: 'inline-block',
                            maxWidth: '92%',
                            wordBreak: 'break-word',
                          }}
                        >
                          {formattedTitle}
                        </span>
                      </div>
                    )}

                    {/* Bottom Indicator for Live Preview context */}
                    <div style={{
                      position: 'absolute',
                      bottom: '10px',
                      left: '50%',
                      transform: 'translateX(-50%)',
                      fontSize: '0.62rem',
                      fontWeight: 600,
                      color: 'rgba(255,255,255,0.7)',
                      background: 'rgba(0,0,0,0.55)',
                      backdropFilter: 'blur(4px)',
                      padding: '2px 8px',
                      borderRadius: '10px',
                      letterSpacing: '0.03em',
                      pointerEvents: 'none',
                      whiteSpace: 'nowrap',
                    }}>
                      HOOK TEASER ({hookTeaserDuration.toFixed(1)}s) • {hookTeaserTransition.toUpperCase()}
                    </div>
                  </div>
                )}

                {/* Title Overlay with Real-time Up/Down/Left/Right Position, Duration & Scaled Font */}
                {isTitleVisible && (
                  <div
                    className="wireframe-title-overlay"
                    style={{
                      top: `${safeTitleY}%`,
                      left: `${safeTitleX}%`,
                      transform: 'translateX(-50%)',
                      width: 'max-content',
                      maxWidth: '92%',
                      zIndex: 35,
                      pointerEvents: 'none',
                      display: 'flex',
                      justifyContent: 'center',
                    }}
                  >
                    <span
                      className="wireframe-title-text"
                      style={{
                        fontFamily: getFontFamilyWithFallback(titleFont),
                        fontSize: (() => {
                          const scale = isLandscape ? (320 / 1920) : (320 / 1080);
                          let px = Math.round(titleFontSizePx * scale);
                          if (titleLinesMode === '1' && formattedTitle.length > 18) {
                            px = Math.round(px * Math.max(0.55, 18 / formattedTitle.length));
                          }
                          const minPx = 4;
                          return `${Math.max(minPx, px)}px`;
                        })(),
                        lineHeight: titleLineCount >= 3 ? 1.10 : 1.08,
                        letterSpacing: '0.02em',
                        whiteSpace: 'pre-line',
                        textAlign: 'center',
                        color: '#ffffff',
                        fontWeight: getFontWeightForFamily(titleFont) as any,
                        paintOrder: 'stroke fill',
                        strokeLinejoin: 'round',
                        WebkitTextStroke: titleOutlineWidth > 0 ? `${(titleOutlineWidth * 0.35).toFixed(1)}px ${titleOutlineColor}` : 'none',
                        textShadow: titleOutlineWidth > 0
                          ? `0 0 2px ${titleOutlineColor}, 0 1px 3px rgba(0,0,0,0.95)`
                          : '0 0 2px #000, 0 1px 3px rgba(0,0,0,0.95), 0 0 5px rgba(0,0,0,0.8)',
                        background: titleBgEnabled ? (() => {
                          const hex = titleBgColor.replace('#', '');
                          const r = parseInt(hex.substring(0, 2), 16) || 0;
                          const g = parseInt(hex.substring(2, 4), 16) || 0;
                          const b = parseInt(hex.substring(4, 6), 16) || 0;
                          return `rgba(${r}, ${g}, ${b}, ${(titleBgOpacity / 100).toFixed(2)})`;
                        })() : 'transparent',
                        padding: titleBgEnabled ? '4px 10px' : '0 8px',
                        boxSizing: 'border-box',
                        borderRadius: titleBgEnabled ? '6px' : '0',
                        border: 'none',
                        boxShadow: titleBgEnabled ? '0 2px 8px rgba(0,0,0,0.3)' : 'none',
                        display: 'inline-block',
                        maxWidth: '96%',
                        wordBreak: 'break-word',
                      }}
                    >
                      {formattedTitle}
                    </span>
                  </div>
                )}

                {/* Subtitle Overlay with Real-time Up/Down Position & Scaled Font */}
                {captionStyle !== 'none' && !isTeaserActive && (
                  <div
                    className={`wireframe-caption-overlay style-${captionStyle}${subtitlePositionMode === 'center' ? ' mode-center' : ''}`}
                    style={{
                      ...(subtitlePositionMode === 'center'
                        ? {
                            top: `${safeSubCenterY}%`,
                            bottom: 'auto',
                            transform: 'translateY(-50%)',
                          }
                        : {
                            bottom: `${safeSubtitleY}%`,
                            top: 'auto',
                            transform: 'none',
                          }),
                      zIndex: 35,
                      pointerEvents: 'none',
                    }}
                  >
                    <span
                      className="wireframe-caption-text"
                      style={{
                        fontFamily: getFontFamilyWithFallback(captionFont),
                        fontSize: (() => {
                          const scale = isLandscape ? (320 / 1920) : (320 / 1080);
                          const px = Math.round(fontSizePx * scale);
                          const minPx = 4;
                          return `${Math.max(minPx, px)}px`;
                        })(),
                        fontWeight: getFontWeightForFamily(captionFont) as any,
                        letterSpacing: '0.03em',
                        textAlign: 'center',
                        background: activeCaption && (subtitleBgEnabled && subtitleBgMode === 'full') ? (() => {
                          const hex = subtitleBgColor.replace('#', '');
                          const r = parseInt(hex.substring(0, 2), 16) || 0;
                          const g = parseInt(hex.substring(2, 4), 16) || 0;
                          const b = parseInt(hex.substring(4, 6), 16) || 0;
                          return `rgba(${r}, ${g}, ${b}, ${(subtitleBgOpacity / 100).toFixed(2)})`;
                        })() : 'transparent',
                        padding: activeCaption && (subtitleBgEnabled && subtitleBgMode === 'full') ? '3px 8px' : '0',
                        borderRadius: activeCaption && (subtitleBgEnabled && subtitleBgMode === 'full') ? '5px' : '0',
                        boxShadow: activeCaption && (subtitleBgEnabled && subtitleBgMode === 'full') ? '0 2px 6px rgba(0,0,0,0.3)' : 'none',
                        display: activeCaption ? 'inline-block' : 'none',
                      }}
                    >
                      {activeCaption ? (
                        activeCaption.chunk.words.map((w, idx) => {
                          const isActive = idx === activeCaption.activeWordIndex;
                          const currentStyle = CAPTION_STYLE_CONFIG[captionStyle] || CAPTION_STYLE_CONFIG.viral_pop;
                          const color = isActive ? currentStyle.highlight : '#ffffff';
                          const isKaraokeWordMode = subtitleBgEnabled && subtitleBgMode === 'karaoke_word';
                          const isKaraokeActive = isKaraokeWordMode && isActive;
                          const isPopMode = subtitleWordAnimation === 'pop';
                          const wordPadding = isKaraokeWordMode
                            ? (isPopMode ? (isKaraokeActive ? '2px 7px' : '0') : '2px 5px')
                            : '0';
                          const karaokeBgRgba = isKaraokeActive ? (() => {
                            const hex = subtitleBgColor.replace('#', '');
                            const r = parseInt(hex.substring(0, 2), 16) || 0;
                            const g = parseInt(hex.substring(2, 4), 16) || 0;
                            const b = parseInt(hex.substring(4, 6), 16) || 0;
                            return `rgba(${r}, ${g}, ${b}, ${(subtitleBgOpacity / 100).toFixed(2)})`;
                          })() : 'transparent';
                          return (
                            <React.Fragment key={idx}>
                              {idx > 0 && ' '}
                              <span
                                style={{
                                  color,
                                  transform: isPopMode && isActive ? 'scale(1.08)' : 'none',
                                  display: 'inline-block',
                                  transition: isPopMode
                                    ? 'transform 0.08s ease, color 0.08s ease'
                                    : 'color 0.08s ease, background-color 0.08s ease',
                                  background: karaokeBgRgba,
                                  padding: wordPadding,
                                  borderRadius: isKaraokeWordMode ? '4px' : '0',
                                  boxShadow: isKaraokeActive ? '0 2px 8px rgba(0,0,0,0.5)' : 'none',
                                  paintOrder: 'stroke fill',
                                  strokeLinejoin: 'round',
                                  WebkitTextStroke: subtitleOutlineWidth > 0 ? `${(subtitleOutlineWidth * 0.35).toFixed(1)}px ${subtitleOutlineColor}` : 'none',
                                  textShadow: isActive
                                    ? `0 0 3px ${subtitleOutlineColor}, 0 1px 4px rgba(0,0,0,0.95), 0 0 8px ${currentStyle.highlight}88`
                                    : subtitleOutlineWidth > 0
                                    ? `0 0 2px ${subtitleOutlineColor}, 0 1px 3px rgba(0,0,0,0.95)`
                                    : '0 0 2px #000, 0 1px 3px rgba(0,0,0,0.95), 0 0 5px rgba(0,0,0,0.8)',
                                }}
                              >
                                {applyLetterCase(w.text, textCase)}
                              </span>
                            </React.Fragment>
                          );
                        })
                      ) : isPlaying ? (
                        null
                      ) : (
                        (() => {
                          const currentStyle = CAPTION_STYLE_CONFIG[captionStyle] || CAPTION_STYLE_CONFIG.viral_pop;
                          return (
                            <>
                              <span style={{
                                color: '#ffffff',
                                paintOrder: 'stroke fill',
                                strokeLinejoin: 'round',
                                WebkitTextStroke: subtitleOutlineWidth > 0 ? `${(subtitleOutlineWidth * 0.35).toFixed(1)}px ${subtitleOutlineColor}` : 'none',
                                textShadow: subtitleOutlineWidth > 0 ? `0 0 2px ${subtitleOutlineColor}, 0 1px 3px rgba(0,0,0,0.95)` : '0 0 2px #000, 0 1px 3px rgba(0,0,0,0.95)',
                              }}>
                                {applyLetterCase(currentStyle.sample[0], textCase)}
                              </span>{' '}
                              <span style={{
                                color: currentStyle.highlight,
                                paintOrder: 'stroke fill',
                                strokeLinejoin: 'round',
                                WebkitTextStroke: subtitleOutlineWidth > 0 ? `${(subtitleOutlineWidth * 0.35).toFixed(1)}px ${subtitleOutlineColor}` : 'none',
                                textShadow: subtitleOutlineWidth > 0 ? `0 0 2px ${subtitleOutlineColor}, 0 1px 3px rgba(0,0,0,0.95)` : '0 0 2px #000, 0 1px 3px rgba(0,0,0,0.95)',
                              }}>
                                {applyLetterCase(currentStyle.sample[1], textCase)}
                              </span>
                            </>
                          );
                        })()
                      )}
                    </span>
                  </div>
                )}

                {/* 1. Real-time Source Channel Watermark Overlay */}
                {sourceWatermarkEnabled && !isTeaserActive && (
                  <div
                    className="wireframe-watermark-overlay wireframe-source-watermark"
                    style={{
                      left: `${sourceWatermarkX}%`,
                      top: `${sourceWatermarkY}%`,
                      transform: 'translate(-50%, -50%)',
                      opacity: sourceWatermarkOpacity / 100,
                      zIndex: 24,
                      pointerEvents: 'none',
                      userSelect: 'none',
                      display: sourceWatermarkSize === 0 ? 'none' : 'flex',
                      flexDirection:
                        sourceWatermarkLabelPosition === 'left'
                          ? 'row'
                          : sourceWatermarkLabelPosition === 'bottom'
                            ? 'column-reverse'
                            : 'column',
                      alignItems: 'center',
                      justifyContent: 'center',
                      gap: `${previewLabelGapPx}px`,
                    }}
                  >
                    {effectiveSourceLabelText && (
                      <span
                        style={{
                          fontSize: `${previewLabelFontPx}px`,
                          fontWeight: 700,
                          fontFamily: "'Montserrat', sans-serif",
                          color: sourceWatermarkLabelColor,
                          lineHeight: 1.15,
                          whiteSpace: 'nowrap',
                          paintOrder: 'stroke fill',
                          WebkitTextStroke:
                            sourceWatermarkLabelOutlineWidth > 0
                              ? `${(sourceWatermarkLabelOutlineWidth * 0.35).toFixed(1)}px ${sourceWatermarkLabelOutlineColor}`
                              : 'none',
                          textShadow:
                            sourceWatermarkLabelOutlineWidth > 0
                              ? '0 1px 2px rgba(0, 0, 0, 0.55)'
                              : 'none',
                          pointerEvents: 'none',
                        }}
                      >
                        {effectiveSourceLabelText}
                      </span>
                    )}
                    {(sourceWatermarkType === 'image' || sourceWatermarkType === 'badge') && sourceWatermarkImageUrl ? (
                      <img
                        src={sourceWatermarkImageUrl}
                        alt={sourceWatermarkImageFileName || "Source Watermark"}
                        onError={handleSourceImageBroken}
                        draggable={false}
                        style={{
                          width: sourceWatermarkSize === 0 ? '0px' : `${Math.round((phoneWidth * sourceWatermarkSize) / 100)}px`,
                          height: 'auto',
                          objectFit: 'contain',
                          display: sourceWatermarkSize === 0 ? 'none' : 'block',
                          pointerEvents: 'none',
                        }}
                      />
                    ) : sourceWatermarkText.trim() ? (
                      <span
                        className="wm-text-badge"
                        style={{
                          fontSize: sourceWatermarkSize === 0 ? '0px' : `${Math.max(8, Math.round((sourceWatermarkSize / 100) * 56))}px`,
                          display: sourceWatermarkSize === 0 ? 'none' : 'inline-block',
                          pointerEvents: 'none',
                        }}
                      >
                        {sourceWatermarkText}
                      </span>
                    ) : null}
                  </div>
                )}

                {/* 2. Real-time Creator Watermark Overlay */}
                {creatorWatermarkEnabled && !isTeaserActive && (
                  <div
                    className="wireframe-watermark-overlay wireframe-creator-watermark"
                    style={{
                      left: `${creatorWatermarkX}%`,
                      top: `${creatorWatermarkY}%`,
                      transform: 'translate(-50%, -50%)',
                      opacity: creatorWatermarkOpacity / 100,
                      zIndex: 25,
                      pointerEvents: 'none',
                      userSelect: 'none',
                    }}
                  >
                    {creatorWatermarkType === 'image' && creatorWatermarkImageUrl ? (
                      <img
                        src={creatorWatermarkImageUrl}
                        alt="Creator Watermark"
                        onError={handleCreatorImageBroken}
                        draggable={false}
                        style={{
                          width: creatorWatermarkSize === 0 ? '0px' : `${Math.round((phoneWidth * creatorWatermarkSize) / 100)}px`,
                          height: 'auto',
                          objectFit: 'contain',
                          display: creatorWatermarkSize === 0 ? 'none' : 'block',
                          pointerEvents: 'none',
                        }}
                      />
                    ) : creatorWatermarkText.trim() ? (
                      <span
                        className="wm-text-badge"
                        style={{
                          fontSize: creatorWatermarkSize === 0 ? '0px' : `${Math.max(8, Math.round((creatorWatermarkSize / 100) * 56))}px`,
                          display: creatorWatermarkSize === 0 ? 'none' : 'inline-block',
                          pointerEvents: 'none',
                        }}
                      >
                        {creatorWatermarkText}
                      </span>
                    ) : null}
                  </div>
                )}
              </div>
            </div>

            {/* Hidden Audio element for background music preview */}
            <audio
              ref={bgmAudioRef}
              src={bgmAudioUrl}
              onEnded={() => setIsBgmPlaying(false)}
              onLoadedMetadata={handleBgmLoadedMetadata}
              style={{ display: 'none' }}
            />

            {/* Hidden Audio element for hook sound effect preview */}
            <audio
              ref={hookSfxAudioRef}
              src={hookSfxAudioUrl}
              onEnded={() => setIsHookSfxPlaying(false)}
              style={{ display: 'none' }}
            />

            {/* External Video Player Controls (Outside preview clip, YouTube-like) */}
            <div className="studio-player-controls-card">
              {/* Timeline scrollbar like YouTube */}
              <div className="player-timeline-row">
                <input
                  type="range"
                  className="player-timeline-slider"
                  min={0}
                  max={totalStudioDuration}
                  step="0.1"
                  value={Math.min(totalStudioDuration, Math.max(0, currentStudioTime))}
                  onChange={e => handleStudioSeek(Number(e.target.value))}
                  title={t.studio.seekTimeline}
                  style={{
                    '--slider-progress': `${Math.max(0, Math.min(100, (Math.min(totalStudioDuration, Math.max(0, currentStudioTime)) / (totalStudioDuration || 1)) * 100))}%`
                  } as React.CSSProperties}
                />
                {isPortraitTrackRatio && (() => {
                  const markerKfs = framingMode === 'keyframe'
                    ? framingKeyframes
                    : enableFaceTracking && !isManualCropX && facecamPosition === 'auto' && streamerPreset === 'none'
                      ? autoTrackedKeyframes
                      : [];
                  const switchMarkers = markerKfs.filter(kf => kf.startTime > 0.15 && kf.startTime < clipDuration - 0.15);
                  if (switchMarkers.length === 0) return null;
                  const introOffset = isTeaserMode ? totalIntroDuration : 0;
                  return (
                    <div className="player-timeline-cut-markers" aria-hidden={false}>
                      {switchMarkers.map((kf) => {
                        const targetStudioT = introOffset + kf.startTime;
                        const leftPct = Math.max(1, Math.min(99, (targetStudioT / (totalStudioDuration || 1)) * 100));
                        return (
                          <button
                            key={kf.id}
                            type="button"
                            className="player-timeline-cut-tick"
                            style={{ left: `${leftPct.toFixed(2)}%` }}
                            title={`${formatTimestamp(clipStart + kf.startTime)} • ${kf.label || `${kf.cropX}%`} (${kf.transition === 'pan' ? 'Geser' : 'Cut'})`}
                            onClick={() => handleStudioSeek(targetStudioT + 0.05)}
                          />
                        );
                      })}
                    </div>
                  );
                })()}
              </div>

              {/* Player actions row */}
              <div className="player-controls-bottom-row">
                <div className="player-controls-left">
                  <button
                    type="button"
                    className="player-ctrl-btn"
                    onClick={togglePlayPause}
                    title={isPlaying ? t.studio.pause : t.studio.play}
                  >
                    {isPlaying ? '⏸' : '▶'}
                  </button>

                  <button
                    type="button"
                    className="player-ctrl-btn"
                    onClick={handleRestart}
                    title={t.studio.restart}
                  >
                    ↺
                  </button>

                  <button
                    type="button"
                    className={`player-ctrl-btn ${isMuted ? 'active-mute' : ''}`}
                    onClick={toggleMute}
                    title={isMuted ? t.studio.unmute : t.studio.mute}
                    style={{
                      width: '32px',
                      height: '32px',
                      background: isMuted ? 'rgba(239, 68, 68, 0.14)' : 'var(--bg-item, #ffffff)',
                      border: isMuted ? '1.5px solid var(--badge-danger-border, #ef4444)' : '1px solid var(--border-color)',
                      color: isMuted ? 'var(--badge-danger-text, #ef4444)' : 'var(--text-secondary)',
                      boxShadow: isMuted ? '0 0 8px rgba(239, 68, 68, 0.2)' : 'none',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      cursor: 'pointer',
                      borderRadius: '8px',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    {isMuted ? (
                      /* Audio Speaker Muted (Sound disabled) */
                      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
                        <line x1="23" y1="9" x2="17" y2="15"></line>
                        <line x1="17" y1="9" x2="23" y2="15"></line>
                      </svg>
                    ) : (
                      /* Audio Speaker Playing */
                      <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                        <polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"></polygon>
                        <path d="M19.07 4.93a10 10 0 0 1 0 14.14M15.54 8.46a5 5 0 0 1 0 7.07"></path>
                      </svg>
                    )}
                  </button>

                  <span className="player-time-badge">
                    {formatDuration(currentStudioTime)} / {formatDuration(totalStudioDuration)}
                  </span>
                </div>

                <div className="player-controls-right">
                  <button
                    type="button"
                    className={`player-ctrl-btn ${isLooping ? 'active' : ''}`}
                    onClick={() => setIsLooping(!isLooping)}
                    title={isLooping ? t.studio.loopEnabled : t.studio.loopDisabled}
                    style={{
                      width: '32px',
                      height: '32px',
                      background: isLooping ? 'var(--badge-violet-bg, rgba(131, 58, 180, 0.12))' : 'var(--bg-item, #ffffff)',
                      border: isLooping ? '1.5px solid var(--primary)' : '1px solid var(--border-color)',
                      color: isLooping ? 'var(--primary)' : 'var(--text-secondary)',
                      boxShadow: isLooping ? '0 0 8px rgba(131, 58, 180, 0.25)' : 'none',
                      cursor: 'pointer',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      borderRadius: '8px',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                      <polyline points="17 1 21 5 17 9"></polyline>
                      <path d="M3 11V9a4 4 0 0 1 4-4h14"></path>
                      <polyline points="7 23 3 19 7 15"></polyline>
                      <path d="M21 13v2a4 4 0 0 1-4 4H3"></path>
                    </svg>
                  </button>
                </div>
              </div>
            </div>

            {/* Instant Thumbnail Downloads for YouTube / Shorts Upload */}
            <div className="preview-thumb-actions-row">
              <button
                type="button"
                className="preview-thumb-btn"
                onClick={() => void handleDownloadStudioThumbnail('canvas')}
                disabled={!currentPreviewClip || thumbDownloadStatus === 'loading_canvas' || thumbDownloadStatus === 'loading_yt'}
                title="Unduh thumbnail (.jpg) persis seperti frame, judul & watermark di preview pada detik ini"
              >
                <ImageIcon size={13} />
                <span>
                  {thumbDownloadStatus === 'loading_canvas'
                    ? 'Memproses…'
                    : thumbDownloadStatus === 'done_canvas'
                    ? '✓ Thumb Siap'
                    : 'Thumbnail (.jpg)'}
                </span>
              </button>
              <button
                type="button"
                className="preview-thumb-btn is-youtube-169"
                onClick={() => void handleDownloadStudioThumbnail('youtube_16_9')}
                disabled={!currentPreviewClip || thumbDownloadStatus === 'loading_canvas' || thumbDownloadStatus === 'loading_yt'}
                title="Unduh thumbnail format YouTube 16:9 (1280×720 HD) siap upload ke YouTube Studio"
              >
                <Download size={13} />
                <span>
                  {thumbDownloadStatus === 'loading_yt'
                    ? 'Memproses…'
                    : thumbDownloadStatus === 'done_yt'
                    ? '✓ YT 16:9 Siap'
                    : 'Thumb YT 16:9'}
                </span>
              </button>
            </div>

            {/* Standalone Render CTA button placed cleanly below player controls */}
            <button
              type="button"
              className={`preview-bottom-render-btn ${isRenderActive ? 'is-rendering' : ''}`}
              onClick={() => {
                if (isRenderActive) {
                  setDismissedBatchId(null);
                } else if (skipRenderConfirm) {
                  handleLaunch();
                } else {
                  setDontAskRenderAgainChecked(false);
                  setShowRenderConfirmModal(true);
                }
              }}
              disabled={!isRenderActive && selectedClips.length === 0 && !currentPreviewClip}
              title={
                isRenderActive
                  ? 'Lihat progres render'
                  : selectedClips.length > 0
                  ? (renderMode === 'merged'
                      ? t.studio.mergedRenderCta(selectedClips.length, totalSelectedDuration)
                      : t.studio.batchRenderCta(selectedClips.length))
                  : currentPreviewClip
                  ? `Render Klip #${previewClipIndex + 1} (${Math.round(currentPreviewClip.end_time - currentPreviewClip.start_time)}s)`
                  : t.studio.selectClipWarning
              }
            >
              {isRenderActive ? (
                <>{batchProgress ? `⏳ Merender... (${getSmartBatchProgressPercent(batchProgress)}%)` : '⏳ Memproses Render...'}</>
              ) : selectedClips.length > 0 ? (
                renderMode === 'merged' ? (
                  <>⚡ Gabung {selectedClips.length} Klip ({totalSelectedDuration}s)</>
                ) : (
                  <>⚡ Render ({selectedClips.length} Klip)</>
                )
              ) : currentPreviewClip ? (
                <>⚡ Render Klip #{previewClipIndex + 1} ({Math.round(currentPreviewClip.end_time - currentPreviewClip.start_time)}s)</>
              ) : (
                <>⚡ Render</>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* Filmstrip Reel according to Layout Mode */}
      {layoutMode === 'classic' && renderHorizontalFilmstrip()}
      {layoutMode === 'docked_bottom' && renderHorizontalFilmstrip('is-docked-sticky')}

      {/* Simple & Informative Render Process Popup Modal */}
      {isRenderModalOpen && (() => {
        const totalClips = batchProgress?.total_clips ?? (selectedClips.length > 0 ? selectedClips.length : currentPreviewClip ? 1 : 0);
        const clipsList = batchProgress?.clips ?? [];
        const completedCount = clipsList.filter(c => c.status === 'completed').length;
        const failedOrCancelledCount = clipsList.filter(c => c.status === 'error' || c.status === 'cancelled').length;
        const overallStatus = batchProgress?.overall_status ?? (isRendering ? 'running' : 'completed');
        const isCancelling = overallStatus === 'cancelling';
        const isError = overallStatus === 'error';
        const isCancelled = overallStatus === 'cancelled';
        const isCompletedAll = overallStatus === 'completed' && !clipsList.some(c => c.status === 'error');
        const smartPct = batchProgress ? getSmartBatchProgressPercent(batchProgress) : 0;
        const resolutionLabel = renderResolutionLabel;
        const encoderLabel = renderEncoderLabel;

        const modalTitle = isCancelling
          ? 'Membatalkan Render...'
          : isRenderActive
          ? (!batchProgress ? 'Memulai Proses Render...' : 'Sedang Merender Video...')
          : isError
          ? 'Render Gagal'
          : isCancelled
          ? 'Render Dibatalkan'
          : isCompletedAll
          ? 'Render Selesai!'
          : 'Render Selesai (Dengan Catatan)';

        const modalSubtitle = isCancelling
          ? 'Menghentikan proses encoder...'
          : isRenderActive
          ? (!batchProgress
              ? `Menyiapkan ${totalClips || 1} klip untuk dirender...`
              : t.studio.processingClip((batchProgress.current_clip_index || 0) + 1, totalClips || 1))
          : isCancelled
          ? (batchProgress?.error_message || t.studio.renderCancelled || 'Proses render dibatalkan oleh pengguna')
          : isError
          ? (batchProgress?.error_message || t.studio.allClipsFailed)
          : clipsList.some(c => c.status === 'error')
          ? t.studio.someClipsFailed(clipsList.filter(c => c.status === 'error').length, totalClips)
          : t.studio.allClipsRendered(totalClips);

        return (
          <div
            className="custom-confirm-modal-overlay"
            style={{ zIndex: 10055 }}
            role="dialog"
            aria-modal="true"
            aria-labelledby="render-process-modal-title"
          >
            <div className="custom-confirm-modal-card render-process-modal-card" onClick={(e) => e.stopPropagation()}>
              <div className="render-modal-header">
                <div className="render-modal-header-left">
                  <div
                    className={`render-modal-status-icon ${
                      isError || isCancelled ? 'is-error' : !isRenderActive ? 'is-done' : ''
                    }`}
                  >
                    {isRenderActive ? (
                      <RefreshCw size={20} className="spinner-icon" />
                    ) : isError || isCancelled ? (
                      <XCircle size={22} />
                    ) : (
                      <Check size={22} />
                    )}
                  </div>
                  <div style={{ minWidth: 0 }}>
                    <h3 id="render-process-modal-title" className="render-modal-title">
                      {modalTitle}
                    </h3>
                    <p className="render-modal-subtitle">{modalSubtitle}</p>
                  </div>
                </div>
                <button
                  type="button"
                  className="render-modal-close-btn"
                  onClick={handleCloseRenderModal}
                  title={isRenderActive ? 'Sembunyikan popup (render tetap berjalan)' : 'Tutup popup'}
                  aria-label={isRenderActive ? 'Sembunyikan popup' : 'Tutup popup'}
                >
                  <X size={16} />
                </button>
              </div>

              <div className="render-modal-summary-box">
                <div className="render-modal-meta-row">
                  <div className="render-modal-pills">
                    <span className="render-modal-pill">{resolutionLabel}</span>
                    <span className="render-modal-pill">{encoderLabel}</span>
                    {renderMode === 'merged' && totalClips > 1 && (
                      <span className="render-modal-pill">Gabung 1 Video</span>
                    )}
                  </div>
                  <span className="render-modal-percent">{smartPct}%</span>
                </div>

                <div className="render-modal-bar-track">
                  <div
                    className={`render-modal-bar-fill ${
                      isError || isCancelled ? 'is-error' : !isRenderActive && completedCount > 0 ? 'is-done' : ''
                    }`}
                    style={{ width: `${smartPct}%` }}
                  />
                </div>

                <div className="render-modal-stats-row">
                  <span>{completedCount} dari {totalClips || 1} klip selesai</span>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.28rem', fontFamily: 'var(--font-mono)' }}>
                    <Clock size={12} /> {formatRenderElapsed(renderElapsedSec)}
                  </span>
                </div>
              </div>

              <div className="render-modal-clips-list">
                {clipsList.length === 0 ? (
                  <div className="render-modal-clip-row">
                    <div className="render-modal-clip-main">
                      <div className="render-modal-clip-title-wrap">
                        <span className="render-modal-clip-idx">#{selectedClips.length === 0 ? previewClipIndex + 1 : 1}</span>
                        <span className="render-modal-clip-title">
                          {currentPreviewClip ? (currentPreviewClip.title_suggestion || currentPreviewClip.title) : 'Menyiapkan antrean render...'}
                        </span>
                      </div>
                      <span className="render-modal-clip-stage is-working">Menyiapkan...</span>
                    </div>
                  </div>
                ) : (
                  clipsList.map((clip, idx) => {
                    const { finalClipName, downloadHref } = buildClipDownloadMeta(
                      clipsList,
                      idx,
                      titlePrefix,
                      titleSuffix,
                      fileNamePrefix,
                      fileNameSuffix
                    );
                    const isClipError = clip.status === 'error';
                    const isClipCancelled = clip.status === 'cancelled';
                    const isClipDone = clip.status === 'completed';
                    const rawError = clip.error_message || clip.error || '';
                    const clipPct = typeof clip.progress_percent === 'number' ? Math.round(clip.progress_percent) : 0;

                    return (
                      <div
                        key={idx}
                        className={`render-modal-clip-row ${
                          isClipError ? 'is-error' : isClipDone ? 'is-completed' : ''
                        }`}
                      >
                        <div className="render-modal-clip-main">
                          <div className="render-modal-clip-title-wrap">
                            <span className="render-modal-clip-idx">#{clip.clip_number ?? idx + 1}</span>
                            <span className="render-modal-clip-title" title={clip.title}>
                              {clip.title}
                            </span>
                          </div>

                          {clip.status === 'pending' && (
                            <span className="render-modal-clip-stage is-pending">Menunggu</span>
                          )}
                          {clip.status === 'downloading' && (
                            <span className="render-modal-clip-stage is-working">
                              Memotong ({clipPct > 0 ? clipPct : 15}%)
                            </span>
                          )}
                          {clip.status === 'transcribing' && (
                            <span className="render-modal-clip-stage is-working">
                              Subtitle AI ({clipPct > 0 ? clipPct : 40}%)
                            </span>
                          )}
                          {clip.status === 'tracking' && (
                            <span className="render-modal-clip-stage is-working">
                              Tracking ({clipPct > 0 ? clipPct : 55}%)
                            </span>
                          )}
                          {clip.status === 'rendering' && (
                            <span className="render-modal-clip-stage is-working">
                              {rawError ? `${rawError} (${clipPct > 0 ? clipPct : 70}%)` : `Merender (${clipPct > 0 ? clipPct : 70}%)`}
                            </span>
                          )}
                          {isClipDone && (
                            clip.download_url ? (
                              <div className="render-modal-dl-group">
                                <a
                                  href={downloadHref}
                                  download={`${finalClipName}.mp4`}
                                  className="render-modal-dl-btn"
                                  title={`Unduh ${finalClipName}.mp4`}
                                >
                                  <Download size={12} /> MP4
                                </a>
                                {renderThumbnailDownloadControls(
                                  clip.download_url,
                                  finalClipName,
                                  'render-modal-thumb-btn',
                                  'render-modal-thumb-btn is-yt',
                                  true
                                )}
                              </div>
                            ) : (
                              <span className="render-modal-dl-btn">✓ Selesai</span>
                            )
                          )}
                          {isClipCancelled && (
                            <div style={{ display: 'flex', alignItems: 'center', gap: '0.35rem', flexShrink: 0 }}>
                              <span className="render-modal-clip-stage is-cancelled">Dibatalkan</span>
                              {onRetryClip && !isRenderActive && (
                                <button
                                  type="button"
                                  className="render-modal-btn-retry"
                                  style={{ padding: '0.2rem 0.5rem', fontSize: '0.68rem' }}
                                  onClick={() => {
                                    setDismissedBatchId(null);
                                    onRetryClip(idx);
                                  }}
                                >
                                  <RefreshCw size={11} /> Ulang
                                </button>
                              )}
                            </div>
                          )}
                          {isClipError && (
                            <span className="render-modal-clip-stage is-cancelled">Gagal</span>
                          )}
                        </div>

                        {isClipError && rawError && (
                          <ClipRenderErrorBox
                            errorMessage={rawError}
                            t={t}
                            onRetry={onRetryClip && !isRenderActive ? () => {
                              setDismissedBatchId(null);
                              onRetryClip(idx);
                            } : undefined}
                          />
                        )}
                      </div>
                    );
                  })
                )}
              </div>

              {(isError || clipsList.some(c => c.status === 'error')) && !hasCookies && isYouTube && onOpenCookiesModal && (
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '0.6rem',
                    padding: '0.55rem 0.75rem',
                    borderRadius: '8px',
                    background: 'var(--badge-warning-bg, #fffbeb)',
                    border: '1px solid var(--badge-warning-border, #fcd34d)',
                    fontSize: '0.73rem',
                    color: 'var(--badge-warning-text, #92400e)',
                    fontWeight: 600,
                  }}
                >
                  <span>Jika unduhan YouTube gagal, pastikan Cookies YouTube masih aktif.</span>
                  <button
                    type="button"
                    onClick={onOpenCookiesModal}
                    style={{
                      background: '#d97706',
                      border: 'none',
                      color: '#ffffff',
                      fontWeight: 700,
                      fontSize: '0.7rem',
                      padding: '0.25rem 0.6rem',
                      borderRadius: '6px',
                      cursor: 'pointer',
                      whiteSpace: 'nowrap',
                      flexShrink: 0,
                    }}
                  >
                    Atur Cookies
                  </button>
                </div>
              )}

              <div className="render-modal-footer">
                {isRenderActive ? (
                  <>
                    <span className="render-modal-footer-note">
                      {isCancelling ? 'Menunggu pembatalan selesai...' : 'Bisa disembunyikan; render tetap berjalan.'}
                    </span>
                    <div className="render-modal-footer-actions">
                      <button
                        type="button"
                        className="render-modal-btn-secondary"
                        onClick={handleCloseRenderModal}
                      >
                        Sembunyikan
                      </button>
                      {onCancelRender && (
                        <button
                          type="button"
                          className="render-modal-btn-danger"
                          onClick={onCancelRender}
                          disabled={isCancellingRender || isCancelling}
                        >
                          <XCircle size={14} />
                          {isCancellingRender || isCancelling ? 'Membatalkan...' : 'Batal Render'}
                        </button>
                      )}
                    </div>
                  </>
                ) : (
                  <div className="render-modal-footer-actions" style={{ width: '100%', justifyContent: 'flex-end' }}>
                    {failedOrCancelledCount > 0 && onRetryClip && (
                      <button
                        type="button"
                        className="render-modal-btn-retry"
                        onClick={() => {
                          setDismissedBatchId(null);
                          onRetryClip();
                        }}
                      >
                        <RefreshCw size={13} />
                        Coba Lagi ({failedOrCancelledCount})
                      </button>
                    )}
                    {batchProgress && completedCount > 0 && (completedCount > 1 || batchProgress.zip_url) && (
                      <a
                        href={batchProgress.zip_url || `/api/download-batch-zip/${batchProgress.batch_id}`}
                        download={`ocypus_clip_pro_${batchProgress.batch_id}.zip`}
                        className="render-modal-btn-zip"
                      >
                        <Download size={14} /> Unduh ZIP
                      </a>
                    )}
                    <button
                      type="button"
                      className="render-modal-btn-primary"
                      onClick={handleCloseRenderModal}
                    >
                      Tutup
                    </button>
                  </div>
                )}
              </div>
            </div>
          </div>
        );
      })()}

      {/* Centered Precision Face-Tracking Popup for Newly Selected Uncached Clips */}
      {showTrackingModal &&
        isAutoTrackingLoading &&
        !isRenderModalOpen &&
        autoTrackedKeyframes.length === 0 &&
        dismissedTrackingKey !== activeTrackingBaseKey && (
        <div
          className="custom-confirm-modal-overlay"
          style={{ zIndex: 10054 }}
          role="dialog"
          aria-modal="true"
          aria-labelledby="tracking-process-modal-title"
        >
          <div className="custom-confirm-modal-card render-process-modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="render-modal-header">
              <div className="render-modal-header-left">
                <div className="render-modal-status-icon">
                  <RefreshCw size={20} className="spinner-icon" />
                </div>
                <div style={{ minWidth: 0 }}>
                  <h3 id="tracking-process-modal-title" className="render-modal-title">
                    {t.studio.trackingModalTitle
                      ? t.studio.trackingModalTitle(previewClipIndex + 1)
                      : `Melacak Wajah Pembicara (Klip #${previewClipIndex + 1})...`}
                  </h3>
                  <p className="render-modal-subtitle">
                    {t.studio.trackingModalSubtitle ||
                      'Menyiapkan sudut kamera otomatis agar Live Preview langsung seakurat hasil Render. Anda tidak perlu memutar video dulu.'}
                  </p>
                </div>
              </div>
              <button
                type="button"
                className="render-modal-close-btn"
                onClick={() => setDismissedTrackingKey(activeTrackingBaseKey)}
                title={t.studio.trackingModalHide || 'Sembunyikan'}
                aria-label={t.studio.trackingModalHide || 'Sembunyikan'}
              >
                <X size={16} />
              </button>
            </div>

            <div className="render-modal-summary-box">
              <div className="render-modal-meta-row">
                <div className="render-modal-pills">
                  <span className="render-modal-pill">{aspectRatio} • Pelacakan AI Auto</span>
                  {currentPreviewClip && (
                    <span className="render-modal-pill">
                      Klip #{previewClipIndex + 1} ({Math.round(currentPreviewClip.end_time - currentPreviewClip.start_time)}s)
                    </span>
                  )}
                </div>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.28rem', fontFamily: 'var(--font-mono)', fontSize: '0.8rem', fontWeight: 700, color: 'var(--text-primary)' }}>
                  <Clock size={13} /> {formatRenderElapsed(trackingElapsedSec)}
                </span>
              </div>

              <div className="render-modal-bar-track">
                <div className="render-modal-bar-fill is-indeterminate" />
              </div>

              {currentPreviewClip && (
                <div className="render-modal-stats-row">
                  <span style={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {currentPreviewClip.title_suggestion || currentPreviewClip.title}
                  </span>
                </div>
              )}
            </div>

            <div className="render-modal-footer">
              <span className="render-modal-footer-note">
                {t.studio.trackingModalFooterNote ||
                  'Proses otomatis berjalan. Jika sudah selesai, klip ini tidak akan diproses ulang lagi.'}
              </span>
              <div className="render-modal-footer-actions">
                <button
                  type="button"
                  className="render-modal-btn-secondary"
                  onClick={() => setDismissedTrackingKey(activeTrackingBaseKey)}
                >
                  {t.studio.trackingModalHide || 'Sembunyikan'}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Pre-Render Confirmation ("Izin Render") Modal */}
      {showRenderConfirmModal && plannedRenderClips.length > 0 && (
        <div
          className="custom-confirm-modal-overlay"
          style={{ zIndex: 10065 }}
          role="dialog"
          aria-modal="true"
          aria-labelledby="render-confirm-modal-title"
          onClick={() => setShowRenderConfirmModal(false)}
        >
          <div
            className="custom-confirm-modal-card render-confirm-modal-card"
            onClick={(e) => e.stopPropagation()}
          >
            <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: '0.75rem' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                <div className="render-confirm-icon-wrap">
                  <AlertTriangle size={22} />
                </div>
                <div>
                  <h3 id="render-confirm-modal-title" className="confirm-modal-title" style={{ margin: 0, textAlign: 'left' }}>
                    {t.studio.renderConfirmTitle}
                  </h3>
                  <p className="confirm-modal-desc" style={{ margin: '0.2rem 0 0 0', textAlign: 'left' }}>
                    {t.studio.renderConfirmSubtitle}
                  </p>
                </div>
              </div>
              <button
                type="button"
                className="render-modal-close-btn"
                onClick={() => setShowRenderConfirmModal(false)}
                aria-label={t.studio.renderConfirmCancelBtn}
                title={t.studio.renderConfirmCancelBtn}
              >
                <X size={16} />
              </button>
            </div>

            <div className="render-confirm-summary-card">
              <div className="render-confirm-row">
                <span className="render-confirm-row-label">{t.studio.renderConfirmModeLabel}</span>
                <span className="render-confirm-row-value">
                  {renderMode === 'merged' && plannedRenderClips.length > 1
                    ? t.studio.renderConfirmModeMerged(plannedRenderClips.length)
                    : t.studio.renderConfirmModeSeparate(plannedRenderClips.length)}
                </span>
              </div>

              <div className="render-confirm-row">
                <span className="render-confirm-row-label">{t.studio.renderConfirmDurationLabel}</span>
                <span className="render-confirm-row-value" style={{ fontFamily: 'var(--font-mono)' }}>
                  {formatRenderElapsed(plannedDurationSec)}
                </span>
              </div>

              <div className="render-confirm-row">
                <span className="render-confirm-row-label">{t.studio.renderConfirmResolutionLabel}</span>
                <span className="render-confirm-row-value">
                  {renderResolutionLabel} · {aspectRatio === '9:16_split' ? '9:16 Split' : aspectRatio === '9:16_adaptive' ? '9:16 Adaptif' : aspectRatio === '16:9_landscape' ? '16:9 Landscape' : aspectRatio}
                </span>
              </div>

              <div className="render-confirm-row">
                <span className="render-confirm-row-label">{t.studio.renderConfirmEncoderLabel}</span>
                <span className="render-confirm-row-value">{renderEncoderLabel}</span>
              </div>

              <div className="render-confirm-clips-box">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span className="render-confirm-row-label">{t.studio.renderConfirmClipsLabel}</span>
                  <span className="render-confirm-count-badge">
                    {t.studio.renderConfirmClipCount(plannedRenderClips.length)}
                  </span>
                </div>
                <div className="render-confirm-clip-list">
                  {plannedRenderClips.slice(0, 3).map((clip, idx) => {
                    const clipKey = `${clip.start_time}_${clip.end_time}`;
                    const origIdx = allClips.findIndex(
                      (ac) => ac.start_time === clip.start_time && ac.end_time === clip.end_time && ac.title === clip.title
                    );
                    const clipNumber = clip.clip_number ?? (origIdx >= 0 ? origIdx + 1 : idx + 1);
                    const custom = customClipTitles[clipKey];
                    const clipTitle = (custom !== undefined && custom.trim()) ? custom.trim() : (clip.title_suggestion || clip.title || `Klip #${clipNumber}`);
                    const clipDur = Math.round(Math.max(0, clip.end_time - clip.start_time));
                    return (
                      <div key={`${clipKey}_${idx}`} className="render-confirm-clip-item">
                        <span className="render-confirm-clip-num">#{clipNumber}</span>
                        <span className="render-confirm-clip-name" title={clipTitle}>{clipTitle}</span>
                        <span className="render-confirm-clip-dur">{clipDur}s</span>
                      </div>
                    );
                  })}
                  {plannedRenderClips.length > 3 && (
                    <div style={{ fontSize: '0.72rem', color: 'var(--module-text-muted)', fontWeight: 600, paddingLeft: '0.2rem' }}>
                      {t.studio.renderConfirmMoreClips(plannedRenderClips.length - 3)}
                    </div>
                  )}
                </div>
              </div>

              <div className="render-confirm-effects-pills">
                <span className="render-confirm-effect-pill">
                  {captionStyle === 'none' ? 'Subtitle: Off' : `Subtitle: ${captionStyle.replace(/_/g, ' ')}`}
                </span>
                {hookMode === 'teaser_frame' ? (
                  <span className="render-confirm-effect-pill">Hook Teaser ({hookTeaserDuration}s)</span>
                ) : titlePosition !== 'none' ? (
                  <span className="render-confirm-effect-pill">Judul Hook</span>
                ) : null}
                {(sourceWatermarkEnabled || creatorWatermarkEnabled) && (
                  <span className="render-confirm-effect-pill">Watermark</span>
                )}
                {bgmEnabled && bgmFilePath && (
                  <span className="render-confirm-effect-pill">BGM {bgmVolume}%</span>
                )}
                {hookSfxFilePath && (
                  <span className="render-confirm-effect-pill">Hook SFX</span>
                )}
                {createZip && (
                  <span className="render-confirm-effect-pill">Arsip .ZIP</span>
                )}
              </div>
            </div>

            <label className="render-confirm-checkbox-row" htmlFor="render-confirm-dont-ask">
              <input
                type="checkbox"
                id="render-confirm-dont-ask"
                checked={dontAskRenderAgainChecked}
                onChange={(e) => setDontAskRenderAgainChecked(e.target.checked)}
              />
              <span>{t.studio.renderConfirmDontAskAgain}</span>
            </label>

            <div className="confirm-modal-actions">
              <button
                type="button"
                className="btn-confirm-cancel"
                onClick={() => setShowRenderConfirmModal(false)}
              >
                {t.studio.renderConfirmCancelBtn}
              </button>
              <button
                type="button"
                className="btn-confirm-purge render-confirm-yes-btn"
                onClick={() => {
                  if (dontAskRenderAgainChecked) {
                    updateSkipRenderConfirm(true);
                  }
                  setShowRenderConfirmModal(false);
                  handleLaunch();
                }}
              >
                <Play size={14} fill="currentColor" />
                <span>{t.studio.renderConfirmYesBtn}</span>
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Reset to Defaults Confirmation Modal */}
      {showResetDefaultsModal && (
        <div className="custom-confirm-modal-overlay">
          <div className="custom-confirm-modal-card">
            <div className="confirm-modal-icon-wrap" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
              <RotateCcw size={24} color="var(--primary, #833ab4)" />
            </div>
            <h3 className="confirm-modal-title">Kembalikan Pengaturan ke Default?</h3>
            <p className="confirm-modal-desc" style={{ marginBottom: '1.25rem' }}>
              Semua penyesuaian rasio layar, gaya subtitle, font, posisi judul, dan watermark akan dikembalikan ke setelan awal. Video dan klip yang sudah dianalisis tidak akan hilang.
            </p>
            <div className="confirm-modal-actions">
              <button
                type="button"
                className="btn-confirm-cancel"
                onClick={() => setShowResetDefaultsModal(false)}
              >
                Batal
              </button>
              <button
                type="button"
                className="btn-confirm-purge"
                style={{ background: 'linear-gradient(135deg, #833ab4 0%, #7c3aed 100%)', borderColor: '#833ab4' }}
                onClick={() => {
                  handleResetToDefaults();
                  setShowResetDefaultsModal(false);
                }}
              >
                Ya, Reset Pengaturan
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Blocking Modal Popup During Manual Auto-Sync Suara Process */}
      {syncModalState && (
        <div
          className="custom-confirm-modal-overlay"
          style={{ zIndex: 10050 }}
          role="dialog"
          aria-modal="true"
          aria-labelledby="acoustic-sync-modal-title"
        >
          <div className="custom-confirm-modal-card" style={{ maxWidth: '460px' }}>
            <div
              className="confirm-modal-icon-wrap"
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                background: syncModalState.status === 'error' ? 'var(--badge-danger-bg, #fee2e2)' : 'var(--badge-success-bg, #dcfce7)',
                borderColor: syncModalState.status === 'error' ? 'var(--badge-danger-border, #fca5a5)' : 'var(--badge-success-border, #86efac)',
              }}
            >
              {syncModalState.status === 'error' ? (
                <XCircle size={26} color="var(--badge-danger-text, #dc2626)" />
              ) : (
                <RefreshCw size={24} color="var(--badge-success-text, #16a34a)" className="spinner-icon" />
              )}
            </div>

            <h3 id="acoustic-sync-modal-title" className="confirm-modal-title">
              {syncModalState.status === 'error'
                ? 'Sinkronisasi Suara Gagal'
                : 'Sedang Menyelaraskan Suara...'}
            </h3>

            <p className="confirm-modal-desc" style={{ marginBottom: '0.85rem' }}>
              {syncModalState.status === 'error'
                ? 'Terjadi kendala saat mengambil atau menyinkronkan trek suara klip.'
                : 'Sistem sedang memotong segmen audio dan mencocokkan detik setiap kata dengan suara asli menggunakan Whisper AI. Pengeditan lain dikunci sementara agar proses tidak terganggu.'}
            </p>

            <div
              style={{
                width: '100%',
                display: 'flex',
                flexDirection: 'column',
                gap: '0.45rem',
                marginBottom: '1.25rem',
                padding: '0.85rem 1rem',
                borderRadius: '10px',
                background: 'var(--bg-module, #e8eef6)',
                border: '1.5px solid var(--module-border, #bcc8d7)',
                textAlign: 'left',
                fontSize: '0.8rem',
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.5rem' }}>
                <strong style={{ color: 'var(--text-primary)' }}>
                  Klip #{syncModalState.clipIndex + 1}
                </strong>
                <span
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.72rem',
                    fontWeight: 700,
                    color: 'var(--badge-violet-text, #7c3aed)',
                    background: 'var(--bg-item, #ffffff)',
                    border: '1px solid var(--border-color, #cbd5e1)',
                    padding: '0.1rem 0.45rem',
                    borderRadius: '5px',
                  }}
                >
                  {syncModalState.rangeLabel}
                </span>
              </div>
              <div
                style={{
                  color: 'var(--text-secondary)',
                  fontSize: '0.78rem',
                  fontWeight: 600,
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap',
                }}
                title={syncModalState.clipTitle}
              >
                {syncModalState.clipTitle}
              </div>

              {syncModalState.status === 'syncing' ? (
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: '0.25rem', fontSize: '0.74rem', color: 'var(--badge-success-text, #15803d)', fontWeight: 700 }}>
                  <span>⚡ Whisper Acoustic Alignment aktif...</span>
                  <span style={{ fontFamily: 'var(--font-mono)' }}>{syncModalState.elapsedSec}s</span>
                </div>
              ) : (
                <div style={{ marginTop: '0.25rem', fontSize: '0.75rem', color: 'var(--badge-danger-text, #b91c1c)', fontWeight: 600, wordBreak: 'break-word' }}>
                  {syncModalState.errorMessage}
                </div>
              )}
            </div>

            <div className="confirm-modal-actions">
              {syncModalState.status === 'syncing' ? (
                <button
                  type="button"
                  className="btn-confirm-cancel"
                  onClick={handleCancelAcousticSync}
                  style={{ width: '100%' }}
                >
                  Batalkan Sinkronisasi
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    className="btn-confirm-cancel"
                    onClick={() => setSyncModalState(null)}
                  >
                    Tutup
                  </button>
                  <button
                    type="button"
                    className="btn-confirm-purge"
                    style={{ background: '#16a34a', borderColor: '#15803d' }}
                    onClick={() => handleAcousticSync(syncModalState.clip)}
                  >
                    Coba Lagi
                  </button>
                </>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
