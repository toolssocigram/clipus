import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.video_engine import FONTS_DIR, get_ffmpeg_safe_font_path


def _build_crop_x_keyframe_expr(framing_keyframes: List[Dict[str, Any]]) -> str:
    """Builds a chronological half-open FFmpeg crop-ratio expression from keyframes."""
    def _kf_seg_expr(idx: int) -> str:
        kf = framing_keyframes[idx]
        st = float(kf.get("startTime", 0.0))
        et = float(kf.get("endTime", 9999.0))
        cx = max(0.0, min(1.0, float(kf.get("cropX", 50.0)) / 100.0))
        trans = str(kf.get("transition") or "cut").lower()
        seg_len = max(0.0, et - st)
        if idx > 0 and trans == "pan" and seg_len > 0.50:
            prev_cx = max(0.0, min(1.0, float(framing_keyframes[idx - 1].get("cropX", 50.0)) / 100.0))
            delta_cx = cx - prev_cx
            if abs(delta_cx) > 0.005:
                pan_dur = min(0.40, seg_len * 0.45)
                return (
                    f"({prev_cx:.3f}+({delta_cx:.3f})"
                    f"*(0.5-0.5*cos(PI*clip((t-{st:.3f})/{pan_dur:.3f}\\,0\\,1))))"
                )
        return f"{cx:.3f}"

    expr = _kf_seg_expr(0)
    for idx in range(1, len(framing_keyframes)):
        kf = framing_keyframes[idx]
        st = float(kf.get("startTime", 0.0))
        trans = str(kf.get("transition") or "cut").lower()
        switch_t = max(0.0, st - 0.004) if trans != "pan" else max(0.0, st - 0.001)
        expr = f"if(gte(t\\,{switch_t:.3f})\\,{_kf_seg_expr(idx)}\\,{expr})"
    return expr


def build_ffmpeg_filtergraph(
    aspect_ratio: str,
    background_style: str,
    face_center_ratio: float = 0.5,
    streamer_preset: str = "none",
    title_text: Optional[str] = None,
    title_position: str = "auto",
    ass_subtitles_path: Optional[str] = None,
    face_box: Optional[Dict[str, Any]] = None,
    title_y_percent: Optional[float] = None,
    crop_x_percent: Optional[float] = None,
    podcast_top_crop_x: Optional[float] = None,
    podcast_bottom_crop_x: Optional[float] = None,
    podcast_top_zoom: Optional[float] = 1.25,
    podcast_bottom_zoom: Optional[float] = 1.25,
    podcast_mirror_bottom: Optional[bool] = False,
    podcast_divider: Optional[bool] = True,
    camera_zoom: Optional[float] = 1.0,
    framing_keyframes: Optional[List[Dict[str, Any]]] = None,
    podcast_keyframes: Optional[List[Dict[str, Any]]] = None
) -> Tuple[str, str]:
    """
    Constructs the FFmpeg -filter_complex chain with proper aspect ratio center-cropping.
    Canvas is always 1080x1920 (9:16).
    """
    filters = []
    # Guarantee video presentation timestamp strictly begins at 0.000 to eliminate initial subtitle offset / delay
    filters.append("[0:v]setpts=PTS-STARTPTS[v_pts]")

    face_cx = float(face_box.get("cx", face_center_ratio)) if face_box else face_center_ratio
    face_cy = float(face_box.get("cy", 0.78 if streamer_preset in ["split_top_cam", "pip_corner"] else 0.35)) if face_box else 0.35

    # 1. Base Layout & Scaling
    if streamer_preset == "split_top_cam":
        if aspect_ratio == "16:9":
            # 16:9 split: top cam 1080x608 (16:9) tightly cropped around face, bottom feed 1080x608 (16:9)
            cam_h = "min(ih, max(240, ih*0.38))"
            cam_w = f"min(iw, ({cam_h})*16/9)"
            cam_x = f"max(0, min(iw-ow, iw*{face_cx:.3f}-ow/2))"
            cam_y = f"max(0, min(ih-oh, ih*{face_cy:.3f}-oh/2))"
            filters.append(
                f"[v_pts]split=2[cam_raw][game_raw];"
                f"[cam_raw]crop='{cam_w}':'{cam_h}':'{cam_x}':'{cam_y}',scale=1080:608[cam_box];"
                f"[game_raw]crop='min(iw,ih*16/9)':'min(ih,iw*9/16)':'(iw-min(iw,ih*16/9))/2':'(ih-min(ih,iw*9/16))/2',scale=1080:608[game_box];"
                f"[cam_box][game_box]vstack=inputs=2[both_split]"
            )
            if background_style == "blurred":
                filters.append(
                    f"[v_pts]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=12:2,scale=1080:1920,eq=saturation=1.2:contrast=1.05[bg_blurred];"
                    f"[bg_blurred][both_split]overlay=0:352[layout_base]"
                )
            else:
                filters.append(f"[both_split]pad=1080:1920:0:352:black[layout_base]")

        elif aspect_ratio == "1:1":
            # 1:1 split: top cam 960x960 (1:1) tightly cropped around face, bottom feed 960x960 (1:1)
            cam_h = "min(ih, max(280, ih*0.38))"
            cam_w = f"min(iw, {cam_h})"
            cam_x = f"max(0, min(iw-ow, iw*{face_cx:.3f}-ow/2))"
            cam_y = f"max(0, min(ih-oh, ih*{face_cy:.3f}-oh/2))"
            filters.append(
                f"[v_pts]split=2[cam_raw][game_raw];"
                f"[cam_raw]crop='{cam_w}':'{cam_h}':'{cam_x}':'{cam_y}',scale=960:960[cam_box];"
                f"[game_raw]crop='min(iw,ih)':'min(iw,ih)':'(iw-min(iw,ih))/2':'(ih-min(ih,iw))/2',scale=960:960[game_box];"
                f"[cam_box][game_box]vstack=inputs=2[both_split]"
            )
            if background_style == "blurred":
                filters.append(
                    f"[v_pts]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=12:2,scale=1080:1920,eq=saturation=1.2:contrast=1.05[bg_blurred];"
                    f"[bg_blurred][both_split]overlay=60:0[layout_base]"
                )
            else:
                filters.append(f"[both_split]pad=1080:1920:60:0:black[layout_base]")

        elif aspect_ratio == "4:3":
            # 4:3 split: top cam 1080x810 (4:3) tightly cropped around face, bottom feed 1080x810 (4:3)
            cam_h = "min(ih, max(280, ih*0.38))"
            cam_w = f"min(iw, ({cam_h})*4/3)"
            cam_x = f"max(0, min(iw-ow, iw*{face_cx:.3f}-ow/2))"
            cam_y = f"max(0, min(ih-oh, ih*{face_cy:.3f}-oh/2))"
            filters.append(
                f"[v_pts]split=2[cam_raw][game_raw];"
                f"[cam_raw]crop='{cam_w}':'{cam_h}':'{cam_x}':'{cam_y}',scale=1080:810[cam_box];"
                f"[game_raw]crop='min(iw,ih*4/3)':'min(ih,iw*3/4)':'(iw-min(iw,ih*4/3))/2':'(ih-min(ih,iw*3/4))/2',scale=1080:810[game_box];"
                f"[cam_box][game_box]vstack=inputs=2[both_split]"
            )
            if background_style == "blurred":
                filters.append(
                    f"[v_pts]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=12:2,scale=1080:1920,eq=saturation=1.2:contrast=1.05[bg_blurred];"
                    f"[bg_blurred][both_split]overlay=0:150[layout_base]"
                )
            else:
                filters.append(f"[both_split]pad=1080:1920:0:150:black[layout_base]")

        else:  # 9:16
            # 9:16 Split: full bleed 1080x1920 with crisp facecam on top and centered gameplay on bottom
            cam_h = "min(ih, max(280, ih*0.38))"
            cam_w = f"min(iw, ({cam_h})*4/3)"
            cam_x = f"max(0, min(iw-ow, iw*{face_cx:.3f}-ow/2))"
            cam_y = f"max(0, min(ih-oh, ih*{face_cy:.3f}-oh/2))"

            game_w = "min(iw, ih*1080/1110)"
            game_h = "ih"
            game_x = "(iw-ow)/2"
            game_y = "(ih-oh)/2"

            filters.append(
                f"[v_pts]split=2[cam_raw][game_raw];"
                f"[cam_raw]crop='{cam_w}':'{cam_h}':'{cam_x}':'{cam_y}',scale=1080:810[cam_box];"
                f"[game_raw]crop='{game_w}':'{game_h}':'{game_x}':'{game_y}',scale=1080:1110[game_box];"
                f"[cam_box][game_box]vstack=inputs=2[layout_base]"
            )

        current_v = "[layout_base]"

    elif streamer_preset == "pip_corner":
        # PIP Box tightly cropped on face (320x240)
        pip_cam_h = "min(ih, max(220, ih*0.35))"
        pip_cam_w = f"min(iw, ({pip_cam_h})*4/3)"
        pip_cam_x = f"max(0, min(iw-ow, iw*{face_cx:.3f}-ow/2))"
        pip_cam_y = f"max(0, min(ih-oh, ih*{face_cy:.3f}-oh/2))"
        pip_crop = f"[pip_raw]crop='{pip_cam_w}':'{pip_cam_h}':'{pip_cam_x}':'{pip_cam_y}',scale=320:240[pip_box];"

        if aspect_ratio == "1:1":
            crop_main = "crop='min(iw,ih)':'min(iw,ih)':'(iw-min(iw,ih))/2':'(ih-min(ih,iw))/2',scale=1080:1080"
            pip_x, pip_y = 736, 444
            if background_style == "blurred":
                filters.append(
                    f"[v_pts]split=3[bg_raw][main_raw][pip_raw];"
                    f"[bg_raw]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=12:2,scale=1080:1920,eq=saturation=1.2:contrast=1.05[bg_blurred];"
                    f"[main_raw]{crop_main}[fg_square];"
                    f"[bg_blurred][fg_square]overlay=0:420[main_base];"
                    f"{pip_crop}"
                    f"[main_base][pip_box]overlay=x={pip_x}:y={pip_y}[layout_base]"
                )
            else:
                filters.append(
                    f"[v_pts]split=2[main_raw][pip_raw];"
                    f"[main_raw]{crop_main},pad=1080:1920:0:420:black[main_base];"
                    f"{pip_crop}"
                    f"[main_base][pip_box]overlay=x={pip_x}:y={pip_y}[layout_base]"
                )

        elif aspect_ratio == "4:3":
            crop_main = "crop='min(iw,ih*4/3)':'min(ih,iw*3/4)':'(iw-min(iw,ih*4/3))/2':'(ih-min(ih,iw*3/4))/2',scale=1080:810"
            pip_x, pip_y = 736, 579
            if background_style == "blurred":
                filters.append(
                    f"[v_pts]split=3[bg_raw][main_raw][pip_raw];"
                    f"[bg_raw]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=12:2,scale=1080:1920,eq=saturation=1.2:contrast=1.05[bg_blurred];"
                    f"[main_raw]{crop_main}[fg_43];"
                    f"[bg_blurred][fg_43]overlay=0:555[main_base];"
                    f"{pip_crop}"
                    f"[main_base][pip_box]overlay=x={pip_x}:y={pip_y}[layout_base]"
                )
            else:
                filters.append(
                    f"[v_pts]split=2[main_raw][pip_raw];"
                    f"[main_raw]{crop_main},pad=1080:1920:0:555:black[main_base];"
                    f"{pip_crop}"
                    f"[main_base][pip_box]overlay=x={pip_x}:y={pip_y}[layout_base]"
                )

        elif aspect_ratio == "16:9_landscape":
            crop_main = "crop='min(iw,ih*16/9)':'min(ih,iw*9/16)':'(iw-min(iw,ih*16/9))/2':'(ih-min(ih,iw*9/16))/2',scale=1920:1080"
            pip_x, pip_y = 1550, 780
            filters.append(
                f"[v_pts]split=2[main_raw][pip_raw];"
                f"[main_raw]{crop_main}[main_base];"
                f"{pip_crop}"
                f"[main_base][pip_box]overlay=x={pip_x}:y={pip_y}[layout_base]"
            )

        elif aspect_ratio == "16:9":
            crop_main = "crop='min(iw,ih*16/9)':'min(ih,iw*9/16)':'(iw-min(iw,ih*16/9))/2':'(ih-min(ih,iw*9/16))/2',scale=1080:608"
            pip_x, pip_y = 736, 676
            if background_style == "blurred":
                filters.append(
                    f"[v_pts]split=3[bg_raw][main_raw][pip_raw];"
                    f"[bg_raw]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=12:2,scale=1080:1920,eq=saturation=1.2:contrast=1.05[bg_blurred];"
                    f"[main_raw]{crop_main}[fg_169];"
                    f"[bg_blurred][fg_169]overlay=0:656[main_base];"
                    f"{pip_crop}"
                    f"[main_base][pip_box]overlay=x={pip_x}:y={pip_y}[layout_base]"
                )
            else:
                filters.append(
                    f"[v_pts]split=2[main_raw][pip_raw];"
                    f"[main_raw]{crop_main},pad=1080:1920:0:656:black[main_base];"
                    f"{pip_crop}"
                    f"[main_base][pip_box]overlay=x={pip_x}:y={pip_y}[layout_base]"
                )

        else:  # 9:16
            if crop_x_percent is not None:
                crop_ratio_safe = max(0.0, min(1.0, float(crop_x_percent) / 100.0))
            else:
                safe_cx = float(face_cx)
                if 0.46 <= safe_cx <= 0.54:
                    safe_cx = 0.50
                safe_cx = max(0.22, min(0.78, safe_cx))
                crop_ratio_safe = max(0.0, min(1.0, (safe_cx - 0.158) / 0.684))
            pip_x, pip_y = 736, 120
            filters.append(
                f"[v_pts]split=2[main_raw][pip_raw];"
                f"[main_raw]crop=ih*9/16:ih:(iw-ih*9/16)*{crop_ratio_safe:.3f}:0,scale=1080:1920[main_base];"
                f"{pip_crop}"
                f"[main_base][pip_box]overlay=x={pip_x}:y={pip_y}[layout_base]"
            )

        current_v = "[layout_base]"

    adaptive_split_active = False
    if aspect_ratio == "9:16_adaptive":
        _adp_kfs = podcast_keyframes or [
            kf for kf in (framing_keyframes or [])
            if "topCropX" in kf or "bottomCropX" in kf or "layoutType" in kf or "layout_type" in kf
        ]
        adaptive_split_active = any(
            (kf.get("layoutType") or kf.get("layout_type") or "split") == "split"
            for kf in _adp_kfs
        )

    if aspect_ratio == "9:16_split" or (aspect_ratio == "9:16_adaptive" and adaptive_split_active):
        # Podcast Duo Split (Top 1080x960, Bottom 1080x960 stacked vertically) or Adaptive Full<->Split
        top_crop_ratio = max(0.0, min(1.0, float(podcast_top_crop_x if podcast_top_crop_x is not None else 30.0) / 100.0))
        bot_crop_ratio = max(0.0, min(1.0, float(podcast_bottom_crop_x if podcast_bottom_crop_x is not None else 70.0) / 100.0))
        active_p_keyframes = podcast_keyframes or [kf for kf in (framing_keyframes or []) if "topCropX" in kf or "bottomCropX" in kf or "layoutType" in kf or "layout_type" in kf]

        full_keyframes = [
            kf for kf in active_p_keyframes
            if kf.get("layoutType") == "full" or kf.get("layout_type") == "full"
        ]
        split_keyframes = [
            kf for kf in active_p_keyframes
            if (kf.get("layoutType") or kf.get("layout_type") or "split") == "split"
        ]

        # Resolve split box zoom (adaptive keyframes can request tighter box zoom when speakers sit closer)
        default_tz = float(podcast_top_zoom if podcast_top_zoom is not None else 1.25)
        default_bz = float(podcast_bottom_zoom if podcast_bottom_zoom is not None else 1.25)
        if aspect_ratio == "9:16_adaptive" and split_keyframes:
            tz_vals = [float(kf["topZoom"]) for kf in split_keyframes if kf.get("topZoom") is not None]
            bz_vals = [float(kf["bottomZoom"]) for kf in split_keyframes if kf.get("bottomZoom") is not None]
            if tz_vals:
                default_tz = sorted(tz_vals)[len(tz_vals) // 2]
            if bz_vals:
                default_bz = sorted(bz_vals)[len(bz_vals) // 2]
        top_z = max(1.0, min(2.5, default_tz))
        bot_z = max(1.0, min(2.5, default_bz))

        top_crop_h = f"min(ih, ih/{top_z:.3f})"
        top_crop_w = f"min(iw, ({top_crop_h})*9/8)"
        top_crop_y = f"(ih-({top_crop_h}))/2"

        bot_crop_h = f"min(ih, ih/{bot_z:.3f})"
        bot_crop_w = f"min(iw, ({bot_crop_h})*9/8)"
        bot_crop_y = f"(ih-({bot_crop_h}))/2"

        if active_p_keyframes and len(active_p_keyframes) > 0:
            first_tk = max(0.0, min(1.0, float(active_p_keyframes[0].get("topCropX", active_p_keyframes[0].get("cropX", 30.0))) / 100.0))
            first_bk = max(0.0, min(1.0, float(active_p_keyframes[0].get("bottomCropX", 70.0)) / 100.0))
            top_expr = f"{first_tk:.3f}"
            bot_expr = f"{first_bk:.3f}"
            for kf in active_p_keyframes[1:]:
                sw_t = max(0.0, float(kf.get("startTime", 0.0)) - 0.004)
                tk = max(0.0, min(1.0, float(kf.get("topCropX", kf.get("cropX", 30.0))) / 100.0))
                bk = max(0.0, min(1.0, float(kf.get("bottomCropX", 70.0)) / 100.0))
                top_expr = f"if(gte(t\\,{sw_t:.3f})\\,{tk:.3f}\\,{top_expr})"
                bot_expr = f"if(gte(t\\,{sw_t:.3f})\\,{bk:.3f}\\,{bot_expr})"
            top_crop_x = f"(iw-({top_crop_w}))*{top_expr}"
            bot_crop_x = f"(iw-({bot_crop_w}))*{bot_expr}"
        else:
            top_crop_x = f"(iw-({top_crop_w}))*{top_crop_ratio:.3f}"
            bot_crop_x = f"(iw-({bot_crop_w}))*{bot_crop_ratio:.3f}"

        bot_flip_filter = ",hflip" if podcast_mirror_bottom else ""

        if full_keyframes:
            def _full_cx_ratio(kf: Dict[str, Any]) -> float:
                target = kf.get("fullFocusTarget", "top")
                if target == "bottom":
                    raw_val = kf.get("bottomCropX", kf.get("cropX", 70.0))
                elif "cropX" in kf and aspect_ratio == "9:16_adaptive":
                    raw_val = kf.get("cropX", kf.get("topCropX", 50.0))
                else:
                    raw_val = kf.get("topCropX", kf.get("cropX", 30.0))
                return max(0.0, min(1.0, float(raw_val) / 100.0))

            full_expr = f"{_full_cx_ratio(full_keyframes[0]):.3f}"
            for kf in full_keyframes[1:]:
                sw_t = max(0.0, float(kf.get("startTime", 0.0)) - 0.004)
                full_expr = f"if(gte(t\\,{sw_t:.3f})\\,{_full_cx_ratio(kf):.3f}\\,{full_expr})"

            enable_conds = []
            max_end_time = max(float(k.get("endTime", 0.0)) for k in active_p_keyframes) if active_p_keyframes else 0.0
            for kf in full_keyframes:
                st_f = max(0.0, float(kf.get("startTime", 0.0)) - 0.004)
                et_raw = float(kf.get("endTime", 9999.0))
                is_terminal_seg = kf is active_p_keyframes[-1] or abs(et_raw - max_end_time) < 0.02
                et_f = (et_raw + 0.5) if is_terminal_seg else max(st_f + 0.001, et_raw - 0.004)
                enable_conds.append(f"between(t\\,{st_f:.3f}\\,{et_f:.3f})")
            enable_expr = "+".join(enable_conds)

            full_zoom_val = max(1.0, min(2.5, float(camera_zoom or 1.0)))
            full_crop_h = f"min(ih, ih/{full_zoom_val:.3f})"
            full_crop_w = f"min(iw, ({full_crop_h})*9/16)"
            full_crop_y = f"(ih-({full_crop_h}))/2"

            divider_filter = "drawbox=x=0:y=958:w=1080:h=4:color=0x0f172a@0.85:t=fill" if podcast_divider else "copy"

            filters.append(
                f"[v_pts]split=3[top_raw][bot_raw][full_raw];"
                f"[top_raw]crop='{top_crop_w}':'{top_crop_h}':'{top_crop_x}':'{top_crop_y}',scale=1080:960[top_box];"
                f"[bot_raw]crop='{bot_crop_w}':'{bot_crop_h}':'{bot_crop_x}':'{bot_crop_y}'{bot_flip_filter},scale=1080:960[bot_box];"
                f"[top_box][bot_box]vstack=inputs=2[stacked_split];"
                f"[stacked_split]{divider_filter}[split_base];"
                f"[full_raw]crop=w='{full_crop_w}':h='{full_crop_h}':x='(iw-({full_crop_w}))*{full_expr}':y='{full_crop_y}',scale=1080:1920[full_box];"
                f"[split_base][full_box]overlay=0:0:enable='{enable_expr}'[layout_base]"
            )
        else:
            filters.append(
                f"[v_pts]split=2[top_raw][bot_raw];"
                f"[top_raw]crop='{top_crop_w}':'{top_crop_h}':'{top_crop_x}':'{top_crop_y}',scale=1080:960[top_box];"
                f"[bot_raw]crop='{bot_crop_w}':'{bot_crop_h}':'{bot_crop_x}':'{bot_crop_y}'{bot_flip_filter},scale=1080:960[bot_box];"
                f"[top_box][bot_box]vstack=inputs=2[stacked_split]"
            )
            if podcast_divider:
                filters.append(
                    f"[stacked_split]drawbox=x=0:y=958:w=1080:h=4:color=0x0f172a@0.85:t=fill[layout_base]"
                )
            else:
                filters.append("[stacked_split]copy[layout_base]")
        current_v = "[layout_base]"

    elif aspect_ratio in ("9:16", "9:16_adaptive"):
        # Full Bleed 9:16 with Face Tracking / Manual horizontal crop offset or Dynamic Keyframing & Zoom
        zoom_val = max(1.0, min(2.5, float(camera_zoom or 1.0)))
        crop_h = f"min(ih, ih/{zoom_val:.3f})"
        crop_w = f"min(iw, ({crop_h})*9/16)"
        crop_y = f"(ih-({crop_h}))/2"

        if crop_x_percent is not None:
            crop_ratio_safe = max(0.0, min(1.0, float(crop_x_percent) / 100.0))
        else:
            half_w = ((9.0 / 16.0) / (16.0 / 9.0)) / (2.0 * zoom_val)
            span = max(0.05, 1.0 - 2.0 * half_w)
            safe_cx = float(face_cx)
            if 0.46 <= safe_cx <= 0.54:
                safe_cx = 0.50
            safe_cx = max(half_w, min(1.0 - half_w, safe_cx))
            crop_ratio_safe = max(0.0, min(1.0, (safe_cx - half_w) / span))

        if framing_keyframes and len(framing_keyframes) > 0:
            expr = _build_crop_x_keyframe_expr(framing_keyframes)
            filters.append(
                f"[v_pts]crop=w='{crop_w}':h='{crop_h}':x='(iw-({crop_w}))*{expr}':y='{crop_y}',scale=1080:1920[layout_base]"
            )
        else:
            filters.append(
                f"[v_pts]crop=w='{crop_w}':h='{crop_h}':x='(iw-({crop_w}))*{crop_ratio_safe:.3f}':y='{crop_y}',scale=1080:1920[layout_base]"
            )
        current_v = "[layout_base]"

    elif aspect_ratio == "1:1":
        # 1:1 Square (1080x1080) - Smart crop with speaker/object centering, keyframes & Zoom
        zoom_val = max(1.0, min(2.5, float(camera_zoom or 1.0)))
        crop_h = f"min(ih, min(iw, ih)/{zoom_val:.3f})"
        crop_w = crop_h
        if framing_keyframes and len(framing_keyframes) > 0:
            expr = _build_crop_x_keyframe_expr(framing_keyframes)
            crop_x = f"(iw-({crop_w}))*{expr}"
        elif crop_x_percent is not None:
            safe_cx_ratio = max(0.0, min(1.0, float(crop_x_percent) / 100.0))
            crop_x = f"(iw-({crop_w}))*{safe_cx_ratio:.3f}"
        else:
            safe_cx = float(face_cx)
            if 0.46 <= safe_cx <= 0.54:
                safe_cx = 0.50
            safe_cx = max(0.15, min(0.85, safe_cx))
            crop_x = f"max(0, min(iw-({crop_w}), iw*{safe_cx:.3f}-({crop_w})/2))"
        crop_y = f"(ih-({crop_h}))/2"
        crop_11 = f"crop='{crop_w}':'{crop_h}':'{crop_x}':'{crop_y}',scale=1080:1080"
        if background_style == "blurred":
            filters.append(
                f"[v_pts]split=2[bg_raw][fg_raw];"
                f"[bg_raw]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=12:2,scale=1080:1920,eq=saturation=1.2:contrast=1.05[bg_blurred];"
                f"[fg_raw]{crop_11}[fg_square];"
                f"[bg_blurred][fg_square]overlay=0:420[layout_base]"
            )
        else:
            filters.append(
                f"[v_pts]{crop_11},pad=1080:1920:0:420:black[layout_base]"
            )
        current_v = "[layout_base]"

    elif aspect_ratio == "4:3":
        # 4:3 Standard (1080x810) - Smart crop with speaker/object centering, keyframes & Zoom
        zoom_val = max(1.0, min(2.5, float(camera_zoom or 1.0)))
        crop_h = f"min(ih, min(ih, iw*3/4)/{zoom_val:.3f})"
        crop_w = f"min(iw, ({crop_h})*4/3)"
        if framing_keyframes and len(framing_keyframes) > 0:
            expr = _build_crop_x_keyframe_expr(framing_keyframes)
            crop_x = f"(iw-({crop_w}))*{expr}"
        elif crop_x_percent is not None:
            safe_cx_ratio = max(0.0, min(1.0, float(crop_x_percent) / 100.0))
            crop_x = f"(iw-({crop_w}))*{safe_cx_ratio:.3f}"
        else:
            safe_cx = float(face_cx)
            if 0.46 <= safe_cx <= 0.54:
                safe_cx = 0.50
            safe_cx = max(0.15, min(0.85, safe_cx))
            crop_x = f"max(0, min(iw-({crop_w}), iw*{safe_cx:.3f}-({crop_w})/2))"
        crop_y = f"(ih-({crop_h}))/2"
        crop_43 = f"crop='{crop_w}':'{crop_h}':'{crop_x}':'{crop_y}',scale=1080:810"
        if background_style == "blurred":
            filters.append(
                f"[v_pts]split=2[bg_raw][fg_raw];"
                f"[bg_raw]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=12:2,scale=1080:1920,eq=saturation=1.2:contrast=1.05[bg_blurred];"
                f"[fg_raw]{crop_43}[fg_43];"
                f"[bg_blurred][fg_43]overlay=0:555[layout_base]"
            )
        else:
            filters.append(
                f"[v_pts]{crop_43},pad=1080:1920:0:555:black[layout_base]"
            )
        current_v = "[layout_base]"

    elif aspect_ratio == "16:9_landscape":
        # True 16:9 Landscape (1920x1080)
        safe_cx = float(face_cx)
        if 0.46 <= safe_cx <= 0.54:
            safe_cx = 0.50
        safe_cx = max(0.15, min(0.85, safe_cx))
        crop_169_land = f"crop='min(iw,ih*16/9)':'min(ih,iw*9/16)':'max(0,min(iw-ih*16/9,iw*{safe_cx:.3f}-(ih*16/9)/2))':'(ih-min(ih,iw*9/16))/2',scale=1920:1080"
        filters.append(
            f"[v_pts]{crop_169_land}[layout_base]"
        )
        current_v = "[layout_base]"

    else:  # 16:9 Letterbox
        # 16:9 Letterbox (1080x608) - Smart crop with speaker/object centering & Zoom
        zoom_val = max(1.0, min(2.5, float(camera_zoom or 1.0)))
        crop_h = f"min(ih, min(ih, iw*9/16)/{zoom_val:.3f})"
        crop_w = f"min(iw, ({crop_h})*16/9)"
        if crop_x_percent is not None:
            safe_cx_ratio = max(0.0, min(1.0, float(crop_x_percent) / 100.0))
            crop_x = f"(iw-({crop_w}))*{safe_cx_ratio:.3f}"
        else:
            safe_cx = float(face_cx)
            if 0.46 <= safe_cx <= 0.54:
                safe_cx = 0.50
            safe_cx = max(0.15, min(0.85, safe_cx))
            crop_x = f"max(0, min(iw-({crop_w}), iw*{safe_cx:.3f}-({crop_w})/2))"
        crop_y = f"(ih-({crop_h}))/2"
        crop_169 = f"crop='{crop_w}':'{crop_h}':'{crop_x}':'{crop_y}',scale=1080:608"
        if background_style == "blurred":
            filters.append(
                f"[v_pts]split=2[bg_raw][fg_raw];"
                f"[bg_raw]scale=360:640:force_original_aspect_ratio=increase,crop=360:640,boxblur=12:2,scale=1080:1920,eq=saturation=1.2:contrast=1.05[bg_blurred];"
                f"[fg_raw]{crop_169}[fg_169];"
                f"[bg_blurred][fg_169]overlay=0:656[layout_base]"
            )
        else:
            filters.append(
                f"[v_pts]{crop_169},pad=1080:1920:0:656:black[layout_base]"
            )
        current_v = "[layout_base]"

    # 2. Subtitles & Title Burning via libass (.ass)
    # (If ass_subtitles_path is provided, it contains BOTH the title and subtitles rendered with exact matching fonts)
    if ass_subtitles_path and os.path.exists(ass_subtitles_path):
        raw_ass = str(Path(ass_subtitles_path).resolve()).replace("\\", "/")
        escaped_ass = raw_ass.replace(":", "\\:").replace("'", "'\\''")
        if FONTS_DIR.exists() and (any(FONTS_DIR.glob("*.ttf")) or any(FONTS_DIR.glob("*.otf")) or any(FONTS_DIR.glob("*.woff*"))):
            raw_fonts = str(FONTS_DIR.resolve()).replace("\\", "/")
            escaped_fonts = raw_fonts.replace("'", "'\\''").replace(":", "\\:")
            sub_filter = f"{current_v}subtitles=filename='{escaped_ass}':fontsdir='{escaped_fonts}'[v_final]"
        else:
            sub_filter = f"{current_v}subtitles=filename='{escaped_ass}'[v_final]"
        filters.append(sub_filter)
        current_v = "[v_final]"
    elif title_text and title_position != "none":
        # Fallback drawtext if no ASS was generated
        clean_title = title_text.replace("'", "").replace(":", "-").replace('"', "").strip()
        if title_y_percent is not None:
            canvas_h = 1080 if aspect_ratio == "16:9_landscape" else 1920
            y_pos = int(round(canvas_h * (float(title_y_percent) / 100.0)))
        elif streamer_preset == "split_top_cam":
            y_pos = int(round(1920 * 0.045))
        else:
            y_pos = 80 if aspect_ratio == "16:9_landscape" else (345 if aspect_ratio == "1:1" else (480 if aspect_ratio in ["4:3", "9:16", "9:16_split", "9:16_adaptive"] else 581))
        box_style = "box=0"
        safe_font = get_ffmpeg_safe_font_path()
        font_arg = f":fontfile='{safe_font}'" if safe_font else ""
        title_filter = (
            f"{current_v}drawtext=text='{clean_title}'{font_arg}:fontsize=60:fontcolor=white:"
            f"x=(w-text_w)/2:y={y_pos}:borderw=2.5:bordercolor=black@0.8:{box_style}[v_with_title]"
        )
        filters.append(title_filter)
        current_v = "[v_with_title]"

    full_filter_str = ";".join(filters)
    return full_filter_str, current_v
