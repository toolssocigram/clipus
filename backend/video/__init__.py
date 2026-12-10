"""
Ocypus Clip PRO Video Engine Subsystem.
Provides modular components for filtergraphs, subtitle generation, and media processing.
"""
from backend.video.filtergraph import build_ffmpeg_filtergraph
from backend.video.face_tracker import (
    analyze_clip_framing_timeline,
    analyze_frame_sequence_framing_timeline,
    cx_to_crop_percent,
    detect_image_saliency_center,
    detect_speaker_face_box,
    detect_video_saliency_and_motion_center,
)

__all__ = [
    "build_ffmpeg_filtergraph",
    "analyze_clip_framing_timeline",
    "analyze_frame_sequence_framing_timeline",
    "cx_to_crop_percent",
    "detect_image_saliency_center",
    "detect_speaker_face_box",
    "detect_video_saliency_and_motion_center",
]
