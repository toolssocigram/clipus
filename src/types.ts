export interface HeatmapPoint {
  start_time: number;
  end_time: number;
  value: number;
}

export interface TranscriptLine {
  start: number;
  end: number;
  text: string;
  engagement?: number;
}

export interface ViralClip {
  title: string;
  start_time: number;
  end_time: number;
  hook_time?: number;
  virality_score: number;
  key_quotes: string[];
  transcript: string;
  title_suggestion?: string;
  caption_suggestion?: string;
  hashtag_suggestion?: string;
  custom_caption_chunks?: any[];
  clip_number?: number;
}

export type DurationPreset = '15s' | '30s' | '60s' | '90s' | '120s' | '180s' | 'auto';
export type TrackingScopeOption = 'single' | 'all';
export type CpuPresetOption = 'eco' | 'balanced' | 'max';

export interface CpuPresetMeta {
  id: CpuPresetOption;
  threads: number;
  total_cores: number;
  target_percent: number;
  prewarm_workers: number;
  below_normal_priority: boolean;
}

export interface CpuPresetSummary {
  preset: CpuPresetOption;
  total_cores: number;
  effective_threads: number;
  target_percent: number;
  prewarm_workers: number;
  below_normal_priority: boolean;
  available_presets: CpuPresetMeta[];
}

export interface AnalyzeResponse {
  video_id: string;
  title: string;
  channel?: string;
  channel_avatar_url?: string;
  channel_url?: string;
  duration: number;
  heatmap: HeatmapPoint[];
  summary: string;
  clips: ViralClip[];
  transcript?: TranscriptLine[];
  model?: string;
  used_key_index?: number;
  video_url?: string;
  source_type?: 'youtube' | 'upload' | 'gdrive' | 'twitch';
}

export type AspectRatioOption = '9:16' | '9:16_split' | '9:16_adaptive' | '1:1' | '4:3' | '16:9' | '16:9_landscape';

export interface FramingKeyframe {
  id: string;
  startTime: number;
  endTime: number;
  cropX: number;
  topCropX?: number;
  bottomCropX?: number;
  layoutType?: 'split' | 'full';
  fullFocusTarget?: 'top' | 'bottom';
  topZoom?: number;
  bottomZoom?: number;
  zoom?: number;
  label?: string;
  transition?: 'cut' | 'pan';
}
export type BackgroundStyle = 'black' | 'blurred';
export type CaptionStyle = 
  | 'viral_pop' 
  | 'beast_punch' 
  | 'cyber_violet' 
  | 'fire_red' 
  | 'electric_cyan' 
  | 'golden_aura' 
  | 'clean_minimal' 
  | 'none';
export type CaptionFont = 
  | 'Outfit' 
  | 'Montserrat' 
  | 'Inter' 
  | 'Impact' 
  | 'Bebas Neue' 
  | 'Anton' 
  | 'Poppins' 
  | 'Arial Black'
  | (string & {});
export type TitlePosition = 'auto' | 'safe_zone' | 'middle' | 'none';
export type TitleDurationOption = 'entire' | '5s' | '10s';
export type SubtitlePositionMode = 'bottom' | 'center';
export type SubtitleWordAnimation = 'stay' | 'pop';
export type StreamerPreset = 'none' | 'split_top_cam' | 'pip_corner';
export type FacecamPosition = 'auto' | 'bottom_right' | 'top_right' | 'bottom_left' | 'top_left' | 'center' | 'left' | 'right';
export type FontSizeOption = 'small' | 'medium' | 'big' | 'custom';
export type TextCaseOption = 'uppercase' | 'capitalize' | 'lowercase';
export type HardwareAccelOption = 'auto' | 'nvenc' | 'amf' | 'qsv' | 'cpu' | 'browser_wasm' | 'client_gpu';
export type HookModeOption = 'normal' | 'teaser_frame';
export type HookTeaserTransitionOption = 'split' | 'shatter' | 'zoom' | 'flash' | 'cut';

export interface FontItem {
  name: string;
  is_custom: boolean;
  filename?: string | null;
  url?: string | null;
}

export interface HardwareAccelInfo {
  status: string;
  active_default: string;
  recommended: string;
  gpu_name?: string | null;
  support: {
    nvenc: boolean;
    amf: boolean;
    qsv: boolean;
    cpu: boolean;
    recommended: string;
    gpu_name?: string | null;
  };
  options: Array<{
    id: HardwareAccelOption;
    label: string;
    sub: string;
    available: boolean;
  }>;
}

export interface RenderSettings {
  renderEngine?: 'server' | 'client';
  aspectRatio: AspectRatioOption;
  backgroundStyle: BackgroundStyle;
  enableFaceTracking: boolean;
  streamerPreset: StreamerPreset;
  facecamPosition?: FacecamPosition;
  titleText?: string;
  titlePrefix?: string;
  titleSuffix?: string;
  fileNamePrefix?: string;
  fileNameSuffix?: string;
  titlePosition: TitlePosition;
  titleDuration?: TitleDurationOption;
  titleFont?: CaptionFont;
  titleFontSize?: FontSizeOption;
  titleFontSizePx?: number;
  titleTextCase?: TextCaseOption;
  subtitlesEnabled?: boolean;
  captionStyle: CaptionStyle;
  captionFont: CaptionFont;
  fontSize: FontSizeOption;
  fontSizePx?: number;
  textCase: TextCaseOption;
  titleYPercent?: number;
  titleXPercent?: number;
  cropXPercent?: number;
  cameraZoom?: number;
  framingMode?: 'static' | 'keyframe';
  framingKeyframes?: FramingKeyframe[];
  podcastTopCropX?: number;
  podcastBottomCropX?: number;
  podcastTopZoom?: number;
  podcastBottomZoom?: number;
  podcastMirrorBottom?: boolean;
  podcastDivider?: boolean;
  podcastFramingMode?: 'static' | 'keyframe';
  podcastKeyframes?: FramingKeyframe[];
  subtitleYPercent?: number;
  subtitleOffsetSeconds?: number;
  subtitlePositionMode?: SubtitlePositionMode;
  subtitleCenterYPercent?: number;
  wordsPerChunk?: number; // 0 = auto, 1 = 1 word, 2 = 2 words, 3 = 3 words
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
  createZip?: boolean;
  selectedClips: ViralClip[];
  // Background Music
  bgmEnabled?: boolean;
  bgmFilePath?: string;
  bgmFileName?: string;
  bgmVolume?: number; // 0 to 100%
  bgmStartOffset?: number; // seconds from start of audio track
  // Hook SFX
  hookSfxEnabled?: boolean;
  hookSfxFilePath?: string;
  hookSfxFileName?: string;
  hookSfxVolume?: number; // 0 to 150%
  // Hook Teaser Frame Template
  hookMode?: HookModeOption;
  hook_mode?: HookModeOption;
  hookTeaserDuration?: number;
  hook_teaser_duration?: number;
  hookTeaserTransition?: HookTeaserTransitionOption;
  hook_teaser_transition?: HookTeaserTransitionOption;
  hookTeaserFrameTime?: number;
  hook_teaser_frame_time?: number;
  hookTeaserCustomImage?: string;
  hook_teaser_custom_image?: string;
  // Raw Audio / Voice Boost
  originalAudioVolume?: number; // 0 to 200%
  // Watermark (Legacy fallback)
  watermarkEnabled?: boolean;
  watermarkType?: 'image' | 'text';
  watermarkFilePath?: string;
  watermarkUrl?: string;
  watermarkText?: string;
  watermarkSize?: number; // 5 to 50%
  watermarkOpacity?: number; // 10 to 100%
  watermarkX?: number; // 0 to 100%
  watermarkY?: number; // 0 to 100%
  // Source Channel Watermark
  sourceWatermarkEnabled?: boolean;
  sourceWatermarkType?: 'image' | 'text' | 'badge';
  sourceWatermarkFilePath?: string;
  sourceWatermarkUrl?: string;
  sourceWatermarkText?: string;
  sourceWatermarkSize?: number;
  sourceWatermarkOpacity?: number;
  sourceWatermarkX?: number;
  sourceWatermarkY?: number;
  sourceWatermarkLabelEnabled?: boolean;
  sourceWatermarkLabelText?: string;
  sourceWatermarkLabelPosition?: 'top' | 'left' | 'bottom';
  sourceWatermarkLabelColor?: string;
  sourceWatermarkLabelOutlineWidth?: number;
  sourceWatermarkLabelOutlineColor?: string;
  // Creator Watermark
  creatorWatermarkEnabled?: boolean;
  creatorWatermarkType?: 'image' | 'text';
  creatorWatermarkFilePath?: string;
  creatorWatermarkUrl?: string;
  creatorWatermarkText?: string;
  creatorWatermarkSize?: number;
  creatorWatermarkOpacity?: number;
  creatorWatermarkX?: number;
  creatorWatermarkY?: number; // 0 to 100%
  // Hardware Acceleration / Video Encoder
  hardwareAccel?: HardwareAccelOption;
  // Multi-Segment Merged Highlight Video
  renderMode?: 'separate' | 'merged';
  compilationTitle?: string;
}

export interface RenderClipStatus {
  clip_index: number;
  clip_number?: number;
  title: string;
  base_title?: string;
  status: 'pending' | 'downloading' | 'transcribing' | 'tracking' | 'rendering' | 'completed' | 'error' | 'cancelled';
  progress_percent: number;
  download_url?: string;
  error_message?: string;
  error?: string;
}

export interface BatchRenderProgress {
  batch_id: string;
  total_clips: number;
  current_clip_index: number;
  overall_status: 'running' | 'completed' | 'error' | 'cancelled' | 'cancelling';
  zip_url?: string;
  error_message?: string;
  warning_message?: string;
  clips: RenderClipStatus[];
}
