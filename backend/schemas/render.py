from typing import List, Optional, Dict, Any
from pydantic import BaseModel, model_validator

class RenderSettingsModel(BaseModel):
    @model_validator(mode="before")
    @classmethod
    def map_camel_case(cls, data: Any) -> Any:
        if isinstance(data, dict):
            mapping = {
                "hookMode": "hook_mode",
                "hookTeaserDuration": "hook_teaser_duration",
                "hookTeaserTransition": "hook_teaser_transition",
                "hookTeaserFrameTime": "hook_teaser_frame_time",
                "hookTeaserCustomImage": "hook_teaser_custom_image",
                "hookSfxEnabled": "hook_sfx_enabled",
                "hookSfxFilePath": "hook_sfx_file_path",
                "hookSfxVolume": "hook_sfx_volume",
                "bgmEnabled": "bgm_enabled",
                "bgmFilePath": "bgm_file_path",
                "bgmVolume": "bgm_volume",
                "bgmStartOffset": "bgm_start_offset",
                "sourceWatermarkEnabled": "source_watermark_enabled",
                "sourceWatermarkType": "source_watermark_type",
                "sourceWatermarkFilePath": "source_watermark_file_path",
                "sourceWatermarkUrl": "source_watermark_url",
                "sourceWatermarkText": "source_watermark_text",
                "sourceWatermarkSize": "source_watermark_size",
                "sourceWatermarkOpacity": "source_watermark_opacity",
                "sourceWatermarkX": "source_watermark_x",
                "sourceWatermarkY": "source_watermark_y",
                "sourceWatermarkLabelEnabled": "source_watermark_label_enabled",
                "sourceWatermarkLabelText": "source_watermark_label_text",
                "sourceWatermarkLabelPosition": "source_watermark_label_position",
                "sourceWatermarkLabelColor": "source_watermark_label_color",
                "sourceWatermarkLabelOutlineWidth": "source_watermark_label_outline_width",
                "sourceWatermarkLabelOutlineColor": "source_watermark_label_outline_color",
                "creatorWatermarkEnabled": "creator_watermark_enabled",
                "creatorWatermarkType": "creator_watermark_type",
                "creatorWatermarkFilePath": "creator_watermark_file_path",
                "creatorWatermarkUrl": "creator_watermark_url",
                "creatorWatermarkText": "creator_watermark_text",
                "creatorWatermarkSize": "creator_watermark_size",
                "creatorWatermarkOpacity": "creator_watermark_opacity",
                "creatorWatermarkX": "creator_watermark_x",
                "creatorWatermarkY": "creator_watermark_y",
                "podcastTopCropX": "podcast_top_crop_x",
                "podcastBottomCropX": "podcast_bottom_crop_x",
                "podcastTopZoom": "podcast_top_zoom",
                "podcastBottomZoom": "podcast_bottom_zoom",
                "podcastMirrorBottom": "podcast_mirror_bottom",
                "podcastDivider": "podcast_divider",
                "podcastFramingMode": "podcast_framing_mode",
                "podcastKeyframes": "podcast_keyframes",
                "framingMode": "framing_mode",
                "framingKeyframes": "framing_keyframes",
                "cropXPercent": "crop_x_percent",
                "cameraZoom": "camera_zoom",
                "subtitleWordAnimation": "subtitle_word_animation",
            }
            for camel, snake in mapping.items():
                if camel in data and snake not in data:
                    data[snake] = data[camel]
        return data

    aspect_ratio: str = "9:16"
    background_style: str = "black"
    enable_face_tracking: bool = True
    streamer_preset: str = "none"
    facecam_position: Optional[str] = "auto"
    title_text: Optional[str] = None
    title_prefix: Optional[str] = ""
    title_suffix: Optional[str] = ""
    file_name_prefix: Optional[str] = ""
    file_name_suffix: Optional[str] = ""
    title_position: str = "auto"
    title_duration: Optional[str] = "entire"
    subtitles_enabled: Optional[bool] = True
    caption_style: str = "viral_pop"
    caption_font: str = "Outfit"
    title_font: Optional[str] = "Outfit"
    font_size: str = "medium"
    title_font_size: Optional[str] = "medium"
    font_size_px: Optional[int] = None
    title_font_size_px: Optional[int] = None
    text_case: str = "uppercase"
    title_text_case: Optional[str] = "uppercase"
    title_y_percent: Optional[float] = None
    title_x_percent: Optional[float] = 50.0
    crop_x_percent: Optional[float] = None
    camera_zoom: Optional[float] = 1.0
    podcast_top_crop_x: Optional[float] = None
    podcast_bottom_crop_x: Optional[float] = None
    podcast_top_zoom: Optional[float] = 1.25
    podcast_bottom_zoom: Optional[float] = 1.25
    podcast_mirror_bottom: Optional[bool] = False
    podcast_divider: Optional[bool] = True
    podcast_framing_mode: Optional[str] = "static"
    podcast_keyframes: Optional[List[Dict[str, Any]]] = None
    framing_mode: Optional[str] = "static"
    framing_keyframes: Optional[List[Dict[str, Any]]] = None
    subtitle_y_percent: Optional[float] = None
    subtitle_offset_seconds: Optional[float] = 0.0
    subtitle_position_mode: Optional[str] = "bottom"
    subtitle_center_y_percent: Optional[float] = 50.0
    words_per_chunk: Optional[int] = 0  # 0 = dynamic auto, 1 = 1 word, 2 = 2 words, 3 = 3 words
    create_zip: Optional[bool] = False  # If false, skips zip creation especially for single clips
    # Subtitle Background Box & Outline
    subtitle_bg_enabled: Optional[bool] = False
    subtitle_bg_color: Optional[str] = "#000000"
    subtitle_bg_opacity: Optional[float] = 80.0
    subtitle_bg_mode: Optional[str] = "full"  # "full" | "karaoke_word"
    subtitle_word_animation: Optional[str] = "stay"  # "stay" | "pop"
    subtitle_outline_width: Optional[float] = 4.0
    subtitle_outline_color: Optional[str] = "#000000"
    # Hook Title Background, Line Control & Outline
    title_bg_enabled: Optional[bool] = False
    title_bg_color: Optional[str] = "#000000"
    title_bg_opacity: Optional[float] = 80.0
    title_lines_mode: Optional[str] = "auto"  # "auto", "1", "2", "3"
    title_outline_width: Optional[float] = 3.0
    title_outline_color: Optional[str] = "#000000"
    # Background Music
    bgm_enabled: Optional[bool] = False
    bgm_file_path: Optional[str] = None
    bgm_volume: Optional[float] = 25.0
    bgm_start_offset: Optional[float] = 0.0
    # Hook SFX
    hook_sfx_enabled: Optional[bool] = False
    hook_sfx_file_path: Optional[str] = None
    hook_sfx_volume: Optional[float] = 100.0
    # Hook Teaser Frame Template
    hook_mode: Optional[str] = "normal"  # "normal" | "teaser_frame"
    hook_teaser_duration: Optional[float] = 5.0  # 1.0 to 10.0s
    hook_teaser_transition: Optional[str] = "split"  # "split", "shatter", "zoom", "flash", "cut"
    hook_teaser_frame_time: Optional[float] = None
    hook_teaser_custom_image: Optional[str] = None
    # Raw Audio / Voice Boost
    original_audio_volume: Optional[float] = 100.0
    # Watermark (Legacy fallback)
    watermark_enabled: Optional[bool] = False
    watermark_type: Optional[str] = "image"
    watermark_file_path: Optional[str] = None
    watermark_text: Optional[str] = None
    watermark_size: Optional[float] = 20.0
    watermark_opacity: Optional[float] = 100.0
    watermark_x: Optional[float] = 50.0
    watermark_y: Optional[float] = 8.0
    # Source Channel Watermark
    source_watermark_enabled: Optional[bool] = True
    source_watermark_type: Optional[str] = "image"
    source_watermark_file_path: Optional[str] = None
    source_watermark_url: Optional[str] = None
    source_watermark_text: Optional[str] = None
    source_watermark_size: Optional[float] = 20.0
    source_watermark_opacity: Optional[float] = 100.0
    source_watermark_x: Optional[float] = 50.0
    source_watermark_y: Optional[float] = 8.0
    source_watermark_label_enabled: Optional[bool] = False
    source_watermark_label_text: Optional[str] = None
    source_watermark_label_position: Optional[str] = "top"
    source_watermark_label_color: Optional[str] = "#f8fafc"
    source_watermark_label_outline_width: Optional[float] = 2.0
    source_watermark_label_outline_color: Optional[str] = "#0f172a"
    # Creator Watermark
    creator_watermark_enabled: Optional[bool] = True
    creator_watermark_type: Optional[str] = "image"
    creator_watermark_file_path: Optional[str] = None
    creator_watermark_url: Optional[str] = None
    creator_watermark_text: Optional[str] = None
    creator_watermark_size: Optional[float] = 20.0
    creator_watermark_opacity: Optional[float] = 100.0
    creator_watermark_x: Optional[float] = 50.0
    creator_watermark_y: Optional[float] = 92.0
    hardware_accel: Optional[str] = "auto"
    # Multi-Segment Merged Highlight Video
    render_mode: Optional[str] = "separate"  # "separate" | "merged"
    compilation_title: Optional[str] = None

class RenderBatchRequest(BaseModel):
    video_url: str
    video_id: str
    clips: List[Dict[str, Any]]
    settings: RenderSettingsModel
    transcript: Optional[List[Dict[str, Any]]] = None
    cookies: Optional[str] = None

class RetryBatchRequest(BaseModel):
    clip_indices: Optional[List[int]] = None
    cookies: Optional[str] = None
