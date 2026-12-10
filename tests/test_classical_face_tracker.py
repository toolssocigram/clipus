import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import subprocess

from backend.config import EXPORTS_DIR, TEMP_DIR
from backend.main import app
from backend.video.face_tracker import (
    _build_framing_keyframes_from_samples,
    _is_camera_cut,
    _pick_best_single_candidate,
    analyze_clip_framing_timeline,
    analyze_frame_sequence_framing_timeline,
    cx_to_crop_percent,
    detect_classical_faces_in_frame,
    detect_speaker_face_box,
    get_shared_mp4_timeline_cache_path,
    get_shared_raw_clip_path,
)
from backend.video.filtergraph import build_ffmpeg_filtergraph


def _draw_synthetic_speaker(
    canvas: np.ndarray,
    center_x: int,
    center_y: int,
    mouth_open: bool = False,
    scale: float = 1.0,
) -> None:
    """Draws a realistic BGR skin-tone speaker face with internal eyes/nose/mouth features."""
    # BGR skin tone (RGB ~ 222, 172, 142 -> high Cr, medium Cb)
    skin_bgr = (142, 172, 222)
    shadow_bgr = (105, 128, 175)
    dark_feature = (38, 42, 65)

    rx = max(14, int(round(28 * scale)))
    ry = max(18, int(round(36 * scale)))
    cv2.ellipse(canvas, (center_x, center_y), (rx, ry), 0, 0, 360, skin_bgr, -1)
    # Eyes & eyebrows
    ex = max(3, int(round(5 * scale)))
    ew = max(10, int(round(16 * scale)))
    ey1 = max(6, int(round(12 * scale)))
    ey2 = max(3, int(round(7 * scale)))
    cv2.rectangle(canvas, (center_x - ew, center_y - ey1), (center_x - ex, center_y - ey2), dark_feature, -1)
    cv2.rectangle(canvas, (center_x + ex, center_y - ey1), (center_x + ew, center_y - ey2), dark_feature, -1)
    # Nose bridge shadow
    cv2.line(canvas, (center_x, center_y - ey2 + 1), (center_x, center_y + int(round(8 * scale))), shadow_bgr, 2)
    # Mouth / jaw motion region
    my = center_y + max(10, int(round(18 * scale)))
    if mouth_open:
        cv2.ellipse(canvas, (center_x, my), (max(6, int(round(11 * scale))), max(4, int(round(7 * scale)))), 0, 0, 360, (52, 48, 155), -1)
        cv2.rectangle(canvas, (center_x - max(5, int(round(8 * scale))), my - 3), (center_x + max(5, int(round(8 * scale))), my), (235, 235, 240), -1)
    else:
        mw = max(6, int(round(9 * scale)))
        cv2.line(canvas, (center_x - mw, my), (center_x + mw, my), (65, 65, 145), 2)


class TestClassicalFaceTracker(unittest.TestCase):
    def test_detects_right_edge_face_without_deep_learning_or_midpoint_clipping(self):
        frame = np.full((360, 640, 3), (32, 34, 38), dtype=np.uint8)
        _draw_synthetic_speaker(frame, center_x=512, center_y=145)  # cx = 0.80

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = str(Path(tmpdir) / "right_guest.png")
            cv2.imwrite(img_path, frame)
            box = detect_speaker_face_box(img_path)

        self.assertTrue(box["found"])
        self.assertEqual(box["type"], "face")
        self.assertGreaterEqual(box["cx"], 0.72)
        self.assertLessEqual(box["cx"], 0.84)

    def test_dual_speakers_never_average_to_empty_middle(self):
        frame = np.full((360, 640, 3), (28, 30, 34), dtype=np.uint8)
        _draw_synthetic_speaker(frame, center_x=160, center_y=140)  # cx = 0.25
        _draw_synthetic_speaker(frame, center_x=496, center_y=140)  # cx = 0.775

        cands = detect_classical_faces_in_frame(frame)
        self.assertGreaterEqual(len(cands), 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = str(Path(tmpdir) / "dual_guests.png")
            cv2.imwrite(img_path, frame)
            box = detect_speaker_face_box(img_path)

        self.assertTrue(box["found"])
        self.assertEqual(box["type"], "face")
        # Must focus one actual speaker, never empty center wall (0.40..0.60)
        self.assertTrue(box["cx"] < 0.36 or box["cx"] > 0.68, f"Unexpected midpoint cx={box['cx']}")

    def test_active_speaker_motion_timeline_switches_left_to_right(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4_path = str(Path(tmpdir) / "podcast_switch.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = 15.0
            writer = cv2.VideoWriter(mp4_path, fourcc, fps, (640, 360))
            self.assertTrue(writer.isOpened())

            try:
                total_frames = int(fps * 10)
                for f_idx in range(total_frames):
                    frame = np.full((360, 640, 3), (30, 32, 36), dtype=np.uint8)
                    is_first_half = f_idx < (total_frames // 2)
                    mouth_toggle = (f_idx % 4) < 2
                    _draw_synthetic_speaker(
                        frame,
                        center_x=160,
                        center_y=140,
                        mouth_open=(is_first_half and mouth_toggle),
                    )
                    _draw_synthetic_speaker(
                        frame,
                        center_x=496,
                        center_y=140,
                        mouth_open=((not is_first_half) and mouth_toggle),
                    )
                    writer.write(frame)
            finally:
                writer.release()

            res = analyze_clip_framing_timeline(mp4_path, clip_duration=10.0, aspect_ratio="9:16")

        keyframes = res.get("keyframes", [])
        self.assertGreaterEqual(len(keyframes), 2, f"Expected left->right speaker switch keyframes, got {keyframes}")
        self.assertLess(keyframes[0]["cropX"], 40)
        self.assertGreater(keyframes[-1]["cropX"], 60)
        self.assertGreaterEqual(keyframes[1]["startTime"], 3.5)
        self.assertLessEqual(keyframes[1]["startTime"], 7.0)

    def test_solo_stationary_speaker_produces_single_steady_segment(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4_path = str(Path(tmpdir) / "solo_speaker.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = 12.0
            writer = cv2.VideoWriter(mp4_path, fourcc, fps, (640, 360))
            self.assertTrue(writer.isOpened())

            try:
                for f_idx in range(int(fps * 6)):
                    frame = np.full((360, 640, 3), (26, 28, 32), dtype=np.uint8)
                    _draw_synthetic_speaker(frame, center_x=200, center_y=140, mouth_open=(f_idx % 4 < 2))
                    writer.write(frame)
            finally:
                writer.release()

            res = analyze_clip_framing_timeline(mp4_path, clip_duration=6.0, aspect_ratio="9:16")

        keyframes = res.get("keyframes", [])
        self.assertEqual(len(keyframes), 1)
        self.assertLess(keyframes[0]["cropX"], 45)

    def test_non_human_gameplay_falls_back_to_spectral_saliency(self):
        frame = np.full((360, 640, 3), (45, 25, 18), dtype=np.uint8)  # dark blue-tinted backdrop
        # Neon cyan/green game object on right side (zero human skin hues)
        cv2.circle(frame, (485, 180), 42, (240, 235, 30), -1)
        cv2.circle(frame, (485, 180), 20, (80, 255, 60), -1)

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = str(Path(tmpdir) / "gameplay.png")
            cv2.imwrite(img_path, frame)
            box = detect_speaker_face_box(img_path)

        self.assertTrue(box["found"])
        self.assertEqual(box["type"], "salient_object")
        self.assertGreater(box["cx"], 0.58)

    def test_crop_percent_mapping_and_timeline_api(self):
        self.assertGreaterEqual(cx_to_crop_percent(0.84, "9:16", 1.0), 98)
        self.assertEqual(cx_to_crop_percent(0.50, "9:16", 1.5), 50)

        client = TestClient(app)
        resp = client.get(
            "/api/detect-face-timeline",
            params={"video_id": "test123", "clip_start": 0, "clip_end": 12, "facecam_position": "left"},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("keyframes", data)
        self.assertEqual(len(data["keyframes"]), 1)
        self.assertLess(data["keyframes"][0]["cropX"], 40)

    def test_dark_wall_studio_cut_triggers_camera_cut(self):
        # Simulate podcast set where >65% of the frame is identical dark charcoal studio wall,
        # so global mean pixel diff stays <24 even when cutting to another camera angle.
        shot_a1 = np.full((180, 320, 3), (38, 40, 44), dtype=np.uint8)
        shot_a2 = shot_a1.copy()
        _draw_synthetic_speaker(shot_a1, center_x=85, center_y=75, mouth_open=False, scale=0.65)
        _draw_synthetic_speaker(shot_a2, center_x=85, center_y=75, mouth_open=True, scale=0.65)
        cv2.rectangle(shot_a1, (55, 102), (115, 179), (45, 55, 50), -1)
        cv2.rectangle(shot_a2, (55, 102), (115, 179), (45, 55, 50), -1)

        shot_b = np.full((180, 320, 3), (38, 40, 44), dtype=np.uint8)
        cv2.rectangle(shot_b, (130, 80), (275, 179), (58, 108, 46), -1)  # host hoodie & tabletop
        _draw_synthetic_speaker(shot_b, center_x=200, center_y=55, mouth_open=True, scale=0.9)

        g_a1 = cv2.cvtColor(shot_a1, cv2.COLOR_BGR2GRAY)
        g_a2 = cv2.cvtColor(shot_a2, cv2.COLOR_BGR2GRAY)
        g_b = cv2.cvtColor(shot_b, cv2.COLOR_BGR2GRAY)

        self.assertLess(float(cv2.absdiff(g_b, g_a1).mean()), 24.0)
        self.assertFalse(_is_camera_cut(shot_a1, shot_a2, g_a1, g_a2))
        self.assertTrue(_is_camera_cut(shot_a1, shot_b, g_a1, g_b))

    def test_paired_burst_sequence_prefers_smaller_active_veiled_speaker(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            frames = []
            # Paired bursts: [0s, 1s] left speaker active; [10s, 11s] smaller right veiled speaker active
            configs = [
                (0.0, False, False),
                (1.0, True, False),
                (10.0, False, False),
                (11.0, False, True),
            ]
            for idx, (ts, left_mouth, right_mouth) in enumerate(configs):
                canvas = np.full((360, 640, 3), (34, 36, 40), dtype=np.uint8)
                # Larger open-neck left guest
                _draw_synthetic_speaker(canvas, center_x=175, center_y=145, mouth_open=left_mouth, scale=1.2)
                # Smaller uncovered face region on right guest (simulating hijab framing)
                _draw_synthetic_speaker(canvas, center_x=445, center_y=148, mouth_open=right_mouth, scale=0.72)
                fpath = str(Path(tmpdir) / f"burst_{idx}.jpg")
                cv2.imwrite(fpath, canvas)
                frames.append((ts, fpath))

            res = analyze_frame_sequence_framing_timeline(
                frames, clip_start=0.0, clip_duration=20.0, aspect_ratio="9:16"
            )

        keyframes = res.get("keyframes", [])
        self.assertGreaterEqual(len(keyframes), 2, f"Expected left->right burst keyframes, got {keyframes}")
        self.assertLess(keyframes[0]["cropX"], 38)
        self.assertGreater(keyframes[-1]["cropX"], 62)

    def test_binary_search_cut_precision_eliminates_half_face_lag(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mp4_path = str(Path(tmpdir) / "binary_cut_precision.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = 25.0
            writer = cv2.VideoWriter(mp4_path, fourcc, fps, (640, 360))
            self.assertTrue(writer.isOpened())

            # Hard cut happens cleanly at frame 93 (t = 3.72s) between coarse 1.2s samples
            cut_frame = 93
            try:
                for f_idx in range(250):
                    if f_idx < cut_frame:
                        frame = np.full((360, 640, 3), (32, 34, 38), dtype=np.uint8)
                        _draw_synthetic_speaker(frame, center_x=175, center_y=145, mouth_open=(f_idx % 4 < 2))
                    else:
                        frame = np.full((360, 640, 3), (48, 72, 42), dtype=np.uint8)
                        _draw_synthetic_speaker(frame, center_x=320, center_y=142, mouth_open=(f_idx % 4 < 2))
                    writer.write(frame)
            finally:
                writer.release()

            res = analyze_clip_framing_timeline(mp4_path, clip_duration=10.0, aspect_ratio="9:16")

        keyframes = res.get("keyframes", [])
        self.assertGreaterEqual(len(keyframes), 2, f"Expected shot-cut split keyframes, got {keyframes}")
        self.assertLess(keyframes[0]["cropX"], 35)
        self.assertGreaterEqual(keyframes[0]["endTime"], 3.45)
        self.assertLessEqual(keyframes[0]["endTime"], 3.98)
        self.assertGreaterEqual(keyframes[1]["cropX"], 42)
        self.assertLessEqual(keyframes[1]["cropX"], 58)

    def test_high_motion_does_not_saturate_and_shared_mp4_cache_upgrades_api(self):
        cands = [
            {"cx": 0.18, "cy": 0.41, "w": 0.08, "h": 0.12, "conf": 0.92},
            {"cx": 0.64, "cy": 0.38, "w": 0.044, "h": 0.12, "conf": 0.92},
        ]
        # Both candidates have >16 motion (previously saturated to identical boosts)
        winner = _pick_best_single_candidate(cands, is_streamer=False, motion_scores=[16.0, 25.4])
        self.assertIsNotNone(winner)
        self.assertAlmostEqual(winner["cx"], 0.64, places=2)

        vid = "unittest_shared_mp4_cache_xyz"
        shared_path = get_shared_mp4_timeline_cache_path(TEMP_DIR, vid, 10.0, 40.0, "9:16", 1.0)
        self.assertIsNotNone(shared_path)
        payload = {
            "primary_box": {"found": True, "type": "face", "cx": 0.64, "cy": 0.38, "w": 0.05, "h": 0.12},
            "keyframes": [{"id": "kf_auto_0", "startTime": 0.0, "endTime": 30.0, "cropX": 70, "label": "Fokus Kanan (70%)"}],
            "source": "mp4_precision",
        }
        try:
            shared_path.write_text(json.dumps(payload), encoding="utf-8")
            client = TestClient(app)
            resp = client.get(
                "/api/detect-face-timeline",
                params={"video_id": vid, "clip_start": 10.0, "clip_end": 40.0},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data.get("source"), "mp4_precision")
            self.assertEqual(data["keyframes"][0]["cropX"], 70)
        finally:
            if shared_path and shared_path.exists():
                shared_path.unlink()

    def test_calm_wide_hysteresis_suppresses_brief_ping_pong_and_edge_outliers(self):
        samples = [
            (0.2, 0.27, False, False),
            (1.4, 0.27, False, False),
            (2.6, 0.27, False, False),
            (3.8, 0.27, False, False),
            # Brief 0.6s right-side laugh/blip that should NOT yank camera away from left speaker
            (4.8, 0.64, False, False),
            (5.4, 0.64, False, False),
            (6.2, 0.27, False, False),
            (7.4, 0.27, False, False),
            # Brief 1.1s extreme far-right edge glitch followed by clean host shot cut
            (8.6, 0.92, False, False),
            (9.6, 0.92, False, False),
            (10.8, 0.45, True, True),
            (12.2, 0.45, False, True),
            (14.5, 0.45, False, True),
        ]
        kfs = _build_framing_keyframes_from_samples(samples, total_duration=16.0, aspect_ratio="9:16")
        crops = [kf["cropX"] for kf in kfs]
        self.assertNotIn(100, crops, f"Unexpected 100% wall outlier survived in {kfs}")
        self.assertLessEqual(len(kfs), 2, f"Expected calm anti-ping-pong <=2 segments, got {kfs}")
        self.assertLess(kfs[0]["cropX"], 35)
        self.assertEqual(kfs[-1]["transition"], "cut")

    def test_filtergraph_executes_smooth_pan_and_instant_cut_via_ffmpeg(self):
        fc, out_v = build_ffmpeg_filtergraph(
            aspect_ratio="9:16",
            background_style="black",
            framing_keyframes=[
                {"id": "k0", "startTime": 0.0, "endTime": 1.0, "cropX": 16, "transition": "cut"},
                {"id": "k1", "startTime": 1.0, "endTime": 2.0, "cropX": 70, "transition": "pan"},
                {"id": "k2", "startTime": 2.0, "endTime": 3.0, "cropX": 40, "transition": "cut"},
            ],
        )
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=25:duration=3.0",
            "-filter_complex", fc, "-map", out_v, "-frames:v", "50", "-f", "null", "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
        self.assertEqual(res.returncode, 0, f"FFmpeg smooth pan filter failed: {res.stderr}")

    def test_detect_face_timeline_uses_pre_cached_raw_clip_for_wysiwyg_before_render(self):
        vid = "wysiwygtst1"
        raw_cache = get_shared_raw_clip_path(TEMP_DIR, vid, 0.0, 6.0)
        tl_cache = get_shared_mp4_timeline_cache_path(TEMP_DIR, vid, 0.0, 6.0, "9:16", 1.0)
        self.assertIsNotNone(raw_cache)
        try:
            # Build a real H264 MP4 via FFmpeg into shared raw cache directly (before any render batch)
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_f:
                tmp_src = Path(tmp_f.name)
            mp4_path = str(raw_cache)
            # Draw green circle speaker cleanly on dark frame inside MP4
            cap_w, cap_h, fps = 640, 360, 25.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(tmp_src), fourcc, fps, (cap_w, cap_h))
            rng = np.random.default_rng(42)
            bg = rng.integers(18, 48, size=(cap_h, cap_w, 3), dtype=np.uint8)
            try:
                for f_idx in range(150):
                    canvas = bg.copy()
                    _draw_synthetic_speaker(canvas, center_x=485, center_y=145, mouth_open=(f_idx % 4 < 2))
                    writer.write(canvas)
            finally:
                writer.release()

            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp_src), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-b:v", "350k", mp4_path],
                check=True, capture_output=True, timeout=20,
            )
            tmp_src.unlink(missing_ok=True)
            self.assertGreaterEqual(raw_cache.stat().st_size, 10000)

            client = TestClient(app)
            resp = client.get(
                "/api/detect-face-timeline",
                params={"video_id": vid, "clip_start": 0.0, "clip_end": 6.0},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data.get("source"), "mp4_precision")
            self.assertTrue(tl_cache.exists())
            self.assertGreater(data["keyframes"][0]["cropX"], 60)
        finally:
            if raw_cache and raw_cache.exists():
                raw_cache.unlink()
            if tl_cache and tl_cache.exists():
                tl_cache.unlink()

    def test_short_editorial_camera_cut_is_preserved_and_face_validator_prevents_half_face(self):
        from backend.video.face_tracker import (
            _build_framing_keyframes_from_samples,
            _validate_segments_against_faces,
            cx_to_crop_percent,
        )

        # 1.1s editorial cut to center host (0.45) between right guest (0.72) segments must stay cut-preserved
        samples = [
            (0.0, 0.72, True, False),
            (2.0, 0.72, False, False),
            (4.0, 0.72, False, False),
            (6.1, 0.45, True, True),
            (6.8, 0.45, False, True),
            (7.2, 0.72, True, True),
            (10.0, 0.72, False, True),
            (13.0, 0.72, False, True),
        ]
        kfs = _build_framing_keyframes_from_samples(samples, total_duration=15.0, aspect_ratio="9:16")
        mid_cuts = [k for k in kfs if 5.8 <= k["startTime"] <= 6.5 and 40 <= k["cropX"] <= 50]
        self.assertTrue(mid_cuts, f"Expected 1.1s editorial host cut near 6.1s, got {kfs}")
        self.assertEqual(mid_cuts[0]["transition"], "cut")

        # 1/3 boundary noise frames (e.g., cropX=100% from border artifact at cut) must NOT pass >=65% check
        bad_segments = [
            {"id": "kf_auto_0", "startTime": 0.0, "endTime": 68.44, "cropX": 18, "label": "Fokus Kiri (18%)", "transition": "cut"},
            {"id": "kf_auto_1", "startTime": 68.44, "endTime": 70.64, "cropX": 100, "label": "Fokus Kanan (100%)", "transition": "cut"},
            {"id": "kf_auto_2", "startTime": 70.64, "endTime": 74.0, "cropX": 40, "label": "Fokus Kiri (40%)", "transition": "cut"},
        ]
        observations = [
            (10.0, [{"cx": 0.28, "w": 0.09}], 0.28),
            (68.44, [{"cx": 0.415, "w": 0.175}, {"cx": 0.98, "w": 0.044}], 0.415),
            (69.96, [{"cx": 0.405, "w": 0.165}], 0.405),
            (70.32, [{"cx": 0.398, "w": 0.170}], 0.398),
            (70.64, [{"cx": 0.30, "w": 0.09}], 0.30),
        ]
        validated = _validate_segments_against_faces(bad_segments, observations, aspect_ratio="9:16")
        fixed_mid = validated[1]
        expected_mid = cx_to_crop_percent(0.405, aspect_ratio="9:16")
        self.assertLessEqual(abs(fixed_mid["cropX"] - expected_mid), 3, f"Expected empty-wall cropX=100 snapped to face ~{expected_mid}%, got {validated}")

    def test_two_nearby_speakers_lock_strictly_on_916_single_speaker(self):
        from backend.video.face_tracker import _resolve_target_cx

        near_left = {"cx": 0.43, "cy": 0.38, "w": 0.07, "h": 0.16}
        near_right = {"cx": 0.57, "cy": 0.38, "w": 0.07, "h": 0.16}
        strict_near_cx = _resolve_target_cx([near_left, near_right], near_left, aspect_ratio="9:16", camera_zoom=1.0)
        self.assertAlmostEqual(strict_near_cx, 0.43, delta=0.01)

        wide_43_cx = _resolve_target_cx([near_left, near_right], near_left, aspect_ratio="4:3", camera_zoom=1.0)
        self.assertAlmostEqual(wide_43_cx, 0.50, delta=0.03)

        far_left = {"cx": 0.27, "cy": 0.38, "w": 0.09, "h": 0.18}
        far_right = {"cx": 0.63, "cy": 0.38, "w": 0.09, "h": 0.18}
        locked_cx = _resolve_target_cx([far_left, far_right], far_left, aspect_ratio="9:16", camera_zoom=1.0)
        self.assertAlmostEqual(locked_cx, 0.27, delta=0.01)

    def test_filtergraph_switches_on_exact_cut_boundary_without_flash_frame(self):
        import subprocess
        import tempfile
        from pathlib import Path
        import cv2
        import numpy as np
        from backend.video.filtergraph import build_ffmpeg_filtergraph

        with tempfile.TemporaryDirectory() as tmp:
            src_avi = Path(tmp) / "src.avi"
            out_mp4 = Path(tmp) / "out.mp4"
            w, h, fps = 640, 360, 25.0
            writer = cv2.VideoWriter(str(src_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            try:
                for fi in range(150):  # 6.00s total; cut happens at frame 91 (t=3.640s)
                    fr = np.full((h, w, 3), 240, dtype=np.uint8)
                    if fi < 91:
                        fr[:, :260] = (210, 30, 30)   # Shot 1: strong blue on left (cropX=10)
                    else:
                        fr[:, 380:] = (30, 30, 220)   # Shot 2: strong red on right (cropX=90)
                    writer.write(fr)
            finally:
                writer.release()

            kfs = [
                {"id": "kf_auto_0", "startTime": 0.0, "endTime": 3.64, "cropX": 10, "transition": "cut"},
                {"id": "kf_auto_1", "startTime": 3.64, "endTime": 6.0, "cropX": 90, "transition": "cut"},
            ]
            fc, vmap = build_ffmpeg_filtergraph(aspect_ratio="9:16", background_style="black", framing_keyframes=kfs)
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(src_avi),
                    "-filter_complex", fc,
                    "-map", vmap, "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                    str(out_mp4),
                ],
                check=True,
                timeout=30,
            )

            cap = cv2.VideoCapture(str(out_mp4))
            try:
                # Frame 90 (last old frame) must still be BLUE; frame 91 (exact 3.640s cut) must be RED, zero WHITE flash!
                for idx in (0, 90, 91, 92, 149):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ok, img = cap.read()
                    self.assertTrue(ok, f"Failed reading rendered frame {idx}")
                    mean_b, _, mean_r = img.mean(axis=(0, 1))
                    if idx < 91:
                        self.assertGreater(mean_b, 140, f"Frame {idx} leaked into non-blue shot: BGR={img.mean(axis=(0,1))}")
                        self.assertLess(mean_r, 80, f"Frame {idx} flash-leaked red: BGR={img.mean(axis=(0,1))}")
                    else:
                        self.assertGreater(mean_r, 140, f"Frame {idx} leaked old crop (flash frame): BGR={img.mean(axis=(0,1))}")
                        self.assertLess(mean_b, 80, f"Frame {idx} flash-leaked blue: BGR={img.mean(axis=(0,1))}")
            finally:
                cap.release()

    def test_waving_hand_gesture_never_beats_speaking_face(self):
        import cv2
        import numpy as np
        from backend.video.face_tracker import (
            detect_classical_faces_in_frame,
            _pick_best_single_candidate,
            _measure_speaker_roi_motion,
        )

        h, w = 360, 640
        fr1 = np.full((h, w, 3), 38, dtype=np.uint8)
        # Speaking face on right-center (cx~0.62, cy~0.33) with dark hair/brow/eyes and shirt below
        cv2.rectangle(fr1, (365, 165), (435, 340), (220, 220, 220), -1)  # shirt collar/torso
        _draw_synthetic_speaker(fr1, center_x=400, center_y=118, mouth_open=False)
        # Floating horizontal outstretched waving hand on left (cx~0.16, cy~0.58)
        cv2.ellipse(fr1, (105, 210), (42, 22), 0, 0, 360, (128, 152, 204), -1)
        for fx in (66, 76, 86, 96):
            cv2.line(fr1, (fx, 195), (fx, 215), (90, 110, 150), 2)

        fr2 = fr1.copy()
        _draw_synthetic_speaker(fr2, center_x=400, center_y=118, mouth_open=True)
        # Swing the outstretched hand aggressively
        cv2.rectangle(fr2, (40, 175), (165, 245), (38, 38, 38), -1)
        cv2.ellipse(fr2, (122, 206), (42, 22), 0, 0, 360, (132, 156, 208), -1)

        cands = detect_classical_faces_in_frame(fr2, cascades=[], is_streamer=False)
        self.assertTrue(cands, "Expected face candidate on right speaker")
        g1 = cv2.cvtColor(cv2.resize(fr1, (320, 180)), cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(cv2.resize(fr2, (320, 180)), cv2.COLOR_BGR2GRAY)
        motions = [_measure_speaker_roi_motion(g1, g2, c) for c in cands]
        best = _pick_best_single_candidate(cands, is_streamer=False, motion_scores=motions)
        self.assertIsNotNone(best)
        self.assertGreater(best["cx"], 0.50, f"Expected real head (~0.62) instead of waving hand: {cands}")

    def test_render_batch_preserves_original_clip_number_for_single_clip_export(self):
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from backend.main import app
        from backend.services.render_service import RENDER_BATCHES

        client = TestClient(app)
        payload = {
            "video_url": "https://www.youtube.com/watch?v=testnum001",
            "video_id": "testnum001",
            "clips": [{
                "title": "Klip Keempat Uji",
                "start_time": 10.0,
                "end_time": 25.0,
                "virality_score": 88,
                "key_quotes": [],
                "transcript": "halo",
                "clip_number": 4,
            }],
            "settings": {"aspect_ratio": "9:16", "hardware_accel": "cpu"},
        }
        with patch("backend.routers.render.process_batch_rendering", return_value=None):
            resp = client.post("/api/render-batch", json=payload)
        self.assertEqual(resp.status_code, 200)
        batch_id = resp.json()["batch_id"]
        try:
            self.assertEqual(RENDER_BATCHES[batch_id]["clips"][0]["clip_number"], 4)
        finally:
            RENDER_BATCHES.pop(batch_id, None)

    def test_yunet_rejects_corner_channel_logo_and_tiny_props(self):
        import cv2
        import numpy as np
        from backend.video.face_tracker import detect_classical_faces_in_frame

        h, w = 360, 640
        fr = np.full((h, w, 3), 42, dtype=np.uint8)
        # Main foreground speaker on right (cx~0.64)
        _draw_synthetic_speaker(fr, center_x=410, center_y=130, mouth_open=True)
        # Tiny corner channel avatar face in top-left corner (cx~0.055, cy~0.08)
        cv2.ellipse(fr, (35, 28), (11, 14), 0, 0, 360, (128, 152, 204), -1)
        cv2.circle(fr, (31, 24), 2, (35, 35, 35), -1)
        cv2.circle(fr, (39, 24), 2, (35, 35, 35), -1)
        cv2.ellipse(fr, (35, 33), (4, 2), 0, 0, 360, (55, 45, 95), -1)

        cands = detect_classical_faces_in_frame(fr, cascades=[], is_streamer=False)
        self.assertTrue(cands, "Expected foreground speaker candidate")
        self.assertTrue(all(c["cx"] > 0.45 for c in cands), f"Corner logo must be rejected: {cands}")

    def test_adaptive_916_switches_full_to_split_and_back_to_full(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_avi = Path(tmp) / "adaptive_mix.avi"
            w, h, fps = 640, 360, 10.0
            writer = cv2.VideoWriter(str(src_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            try:
                # 0-5s: Solo speaker left (bg dark blue); 5-10s: Two speakers (bg teal); 10-15s: Solo right (bg plum)
                for fi in range(150):
                    t_sec = fi / fps
                    if t_sec < 5.0:
                        fr = np.full((h, w, 3), (45, 25, 20), dtype=np.uint8)
                        _draw_synthetic_speaker(fr, center_x=160, center_y=130, mouth_open=(fi % 2 == 0))
                    elif t_sec < 10.0:
                        fr = np.full((h, w, 3), (45, 55, 25), dtype=np.uint8)
                        _draw_synthetic_speaker(fr, center_x=165, center_y=130, mouth_open=(fi % 2 == 0))
                        _draw_synthetic_speaker(fr, center_x=475, center_y=130, mouth_open=(fi % 3 == 0))
                    else:
                        fr = np.full((h, w, 3), (40, 22, 52), dtype=np.uint8)
                        _draw_synthetic_speaker(fr, center_x=480, center_y=130, mouth_open=(fi % 2 == 0))
                    writer.write(fr)
            finally:
                writer.release()

            res = analyze_clip_framing_timeline(
                str(src_avi),
                clip_duration=15.0,
                aspect_ratio="9:16_adaptive",
                camera_zoom=1.0,
                force_retrack=True,
            )
            kfs = res.get("keyframes", [])
            layouts = [kf.get("layoutType") for kf in kfs]
            self.assertEqual(layouts, ["full", "split", "full"], f"Expected full->split->full sequence, got {kfs}")
            self.assertLess(kfs[0]["cropX"], 35)
            self.assertLess(kfs[1]["topCropX"], 35)
            self.assertGreater(kfs[1]["bottomCropX"], 65)
            self.assertGreater(kfs[2]["cropX"], 65)

    def test_adaptive_916_close_duo_zooms_split_cleanly(self):
        from backend.video.face_tracker import _finalize_validated_keyframes

        # Simulate 2 nearby speakers at cx=0.38 and cx=0.62 (sep=0.24) in one shot -> adaptive split with zoom > 1.25
        cands_duo = [
            {"cx": 0.38, "cy": 0.34, "w": 0.09, "h": 0.18, "conf": 0.92, "hv_ratio": 1.0},
            {"cx": 0.62, "cy": 0.34, "w": 0.09, "h": 0.18, "conf": 0.90, "hv_ratio": 1.0},
        ]
        tl_pts = [(0.2 + i * 0.5, 0.38, i == 0, False) for i in range(10)]
        obs = [(0.2 + i * 0.5, cands_duo, 0.38) for i in range(10)]
        kfs = _finalize_validated_keyframes(tl_pts, obs, total_duration=6.0, aspect_ratio="9:16_adaptive", camera_zoom=1.0)
        self.assertEqual(len(kfs), 1)
        self.assertEqual(kfs[0]["layoutType"], "split")
        self.assertGreater(kfs[0].get("topZoom", 1.25), 1.25, f"Expected boosted split zoom for close duo: {kfs}")

    def test_adaptive_916_ffmpeg_renders_full_split_full_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_avi = Path(tmp) / "src_adaptive_render.avi"
            out_mp4 = Path(tmp) / "out_adaptive_render.mp4"
            w, h, fps = 640, 360, 25.0
            writer = cv2.VideoWriter(str(src_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            try:
                for fi in range(150):  # 6.00s: 0-2s Red left, 2-4s Green left + Blue right, 4-6s Yellow right
                    fr = np.full((h, w, 3), 20, dtype=np.uint8)
                    if fi < 50:
                        fr[:, :240] = (30, 30, 220)   # Red left
                    elif fi < 100:
                        fr[:, :260] = (30, 210, 30)   # Green left
                        fr[:, 380:] = (220, 40, 30)   # Blue right
                    else:
                        fr[:, 400:] = (30, 215, 220)  # Yellow right
                    writer.write(fr)
            finally:
                writer.release()

            kfs = [
                {"id": "kf_auto_0", "startTime": 0.0, "endTime": 2.0, "cropX": 10, "topCropX": 10, "bottomCropX": 90, "layoutType": "full", "fullFocusTarget": "top", "transition": "cut"},
                {"id": "kf_auto_1", "startTime": 2.0, "endTime": 4.0, "cropX": 10, "topCropX": 10, "bottomCropX": 90, "topZoom": 1.35, "bottomZoom": 1.35, "layoutType": "split", "transition": "cut"},
                {"id": "kf_auto_2", "startTime": 4.0, "endTime": 6.0, "cropX": 90, "topCropX": 90, "bottomCropX": 90, "layoutType": "full", "fullFocusTarget": "top", "transition": "cut"},
            ]
            fc, vmap = build_ffmpeg_filtergraph(
                aspect_ratio="9:16_adaptive",
                background_style="black",
                camera_zoom=1.20,
                framing_keyframes=kfs,
                podcast_divider=False,
            )
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-i", str(src_avi),
                    "-filter_complex", fc,
                    "-map", vmap, "-an",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                    str(out_mp4),
                ],
                check=True,
                timeout=30,
            )

            cap = cv2.VideoCapture(str(out_mp4))
            try:
                # 1.0s (frame 25): Full frame showing Red (both top & bottom halves red!)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 25)
                ok1, img1 = cap.read()
                self.assertTrue(ok1)
                self.assertEqual(img1.shape[:2], (1920, 1080))
                self.assertGreater(img1[480].mean(axis=0)[2], 140)
                self.assertGreater(img1[1440].mean(axis=0)[2], 140)

                # 3.0s (frame 75): Split frame! Top half green, bottom half blue!
                cap.set(cv2.CAP_PROP_POS_FRAMES, 75)
                ok2, img2 = cap.read()
                self.assertTrue(ok2)
                self.assertGreater(img2[300:700].mean(axis=(0, 1))[1], 140, f"Expected top half green at split 3s")
                self.assertGreater(img2[1200:1600].mean(axis=(0, 1))[0], 140, f"Expected bottom half blue at split 3s")

                # 5.0s (frame 125): Full frame again showing Yellow (G & R high both top & bottom)
                cap.set(cv2.CAP_PROP_POS_FRAMES, 125)
                ok3, img3 = cap.read()
                self.assertTrue(ok3)
                self.assertGreater(img3[480].mean(axis=0)[1], 140)
                self.assertGreater(img3[1440].mean(axis=0)[2], 140)
            finally:
                cap.release()

    def test_dense_sampling_handles_15s_to_180s_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_avi = Path(tmp) / "long_96s.avi"
            w, h, fps = 320, 180, 2.0  # 2 fps * 96s = 192 frames (fast synthetic 1m36s clip)
            writer = cv2.VideoWriter(str(src_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            try:
                for fi in range(192):
                    t_sec = fi / fps
                    if 42.0 <= t_sec < 54.0:
                        fr = np.full((h, w, 3), (38, 20, 48), dtype=np.uint8)
                        _draw_synthetic_speaker(fr, center_x=250, center_y=65, scale=0.65, mouth_open=(fi % 2 == 0))
                    else:
                        fr = np.full((h, w, 3), (25, 35, 45), dtype=np.uint8)
                        _draw_synthetic_speaker(fr, center_x=70, center_y=65, scale=0.65, mouth_open=(fi % 2 == 0))
                    writer.write(fr)
            finally:
                writer.release()

            res = analyze_clip_framing_timeline(
                str(src_avi),
                clip_duration=96.0,
                aspect_ratio="9:16",
                camera_zoom=1.0,
                force_retrack=True,
            )
            kfs = res.get("keyframes", [])
            self.assertGreaterEqual(len(kfs), 3, f"Expected 96s clip to track mid-clip right shot cleanly: {kfs}")
            self.assertLess(kfs[0]["cropX"], 35)
            self.assertTrue(any(kf["cropX"] > 65 and kf["startTime"] >= 40.0 and kf["endTime"] <= 56.5 for kf in kfs), f"Missing right speaker shot in 96s clip: {kfs}")

    def test_raw_obs_neutral_cache_switches_canvases_without_redecoding(self):
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            src_avi = Path(tmp) / "cross_canvas.avi"
            cache_dir = Path(tmp) / "cache"
            cache_dir.mkdir()
            w, h, fps = 640, 360, 10.0
            writer = cv2.VideoWriter(str(src_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            try:
                for fi in range(100):  # 0-5s solo left, 5-10s duo left+right
                    if fi < 50:
                        fr = np.full((h, w, 3), (38, 25, 25), dtype=np.uint8)
                        _draw_synthetic_speaker(fr, center_x=160, center_y=130, mouth_open=(fi % 2 == 0))
                    else:
                        fr = np.full((h, w, 3), (25, 42, 35), dtype=np.uint8)
                        _draw_synthetic_speaker(fr, center_x=165, center_y=130, mouth_open=(fi % 2 == 0))
                        _draw_synthetic_speaker(fr, center_x=475, center_y=130, mouth_open=(fi % 3 == 0))
                    writer.write(fr)
            finally:
                writer.release()

            # 1) Initial single pass on 9:16 populates neutral raw_obs_v1
            res_916 = analyze_clip_framing_timeline(
                str(src_avi),
                clip_duration=10.0,
                aspect_ratio="9:16",
                camera_zoom=1.0,
                temp_dir=cache_dir,
            )
            self.assertIn("raw_scan_ts", res_916)
            first_scan_ts = res_916["raw_scan_ts"]

            # 2) Switching canvases must NOT invoke cv2.VideoCapture again!
            with patch("cv2.VideoCapture", side_effect=AssertionError("Must not re-decode MP4 when switching canvas!")):
                res_adaptive = analyze_clip_framing_timeline(
                    str(src_avi),
                    clip_duration=10.0,
                    aspect_ratio="9:16_adaptive",
                    camera_zoom=1.0,
                    temp_dir=cache_dir,
                )
                res_split = analyze_clip_framing_timeline(
                    str(src_avi),
                    clip_duration=10.0,
                    aspect_ratio="9:16_split",
                    camera_zoom=1.0,
                    temp_dir=cache_dir,
                )
                res_square = analyze_clip_framing_timeline(
                    str(src_avi),
                    clip_duration=10.0,
                    aspect_ratio="1:1",
                    camera_zoom=1.0,
                    temp_dir=cache_dir,
                )

            self.assertEqual([k.get("layoutType") for k in res_adaptive["keyframes"]], ["full", "split"])
            self.assertEqual(res_split["keyframes"][0]["layoutType"], "split")
            self.assertLess(res_split["keyframes"][0]["topCropX"], 35)
            self.assertGreater(res_split["keyframes"][0]["bottomCropX"], 65)
            self.assertTrue(len(res_square["keyframes"]) >= 1)

            # 3) Explicit force_retrack refreshes raw_scan_ts across all canvases
            res_retrack = analyze_clip_framing_timeline(
                str(src_avi),
                clip_duration=10.0,
                aspect_ratio="9:16_split",
                camera_zoom=1.0,
                temp_dir=cache_dir,
                force_retrack=True,
            )
            self.assertGreaterEqual(res_retrack["raw_scan_ts"], first_scan_ts)

    def test_adaptive_916_mid_sep_duo_boosts_split_zoom_to_prevent_overlap(self):
        from backend.video.face_tracker import _finalize_validated_keyframes

        # Two hosts seated moderately close (sep = 0.42: cx=0.29 and cx=0.71)
        cands_duo = [
            {"cx": 0.29, "cy": 0.34, "w": 0.09, "h": 0.18, "conf": 0.92, "hv_ratio": 1.0},
            {"cx": 0.71, "cy": 0.34, "w": 0.09, "h": 0.18, "conf": 0.91, "hv_ratio": 1.0},
        ]
        tl_pts = [(0.2 + i * 0.5, 0.29, i == 0, False) for i in range(10)]
        obs = [(0.2 + i * 0.5, cands_duo, 0.29) for i in range(10)]
        kfs = _finalize_validated_keyframes(tl_pts, obs, total_duration=6.0, aspect_ratio="9:16_adaptive", camera_zoom=1.0)
        self.assertEqual(len(kfs), 1)
        self.assertEqual(kfs[0]["layoutType"], "split")
        self.assertGreater(kfs[0]["topZoom"], 1.25, f"Expected zoom > 1.25 for sep=0.42 duo: {kfs}")
        self.assertLess(kfs[0]["topCropX"], 30)
        self.assertGreater(kfs[0]["bottomCropX"], 70)

    def test_adaptive_916_ffmpeg_split_to_full_keeps_terminal_frame_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_avi = Path(tmp) / "split_to_full.avi"
            out_mp4 = Path(tmp) / "split_to_full_out.mp4"
            w, h, fps = 640, 360, 25.0
            writer = cv2.VideoWriter(str(src_avi), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
            try:
                for fi in range(100):  # 4.00s: 0-2s Green+Blue split, 2-4s Red full
                    fr = np.full((h, w, 3), 20, dtype=np.uint8)
                    if fi < 50:
                        fr[:, :260] = (30, 210, 30)
                        fr[:, 380:] = (220, 40, 30)
                    else:
                        fr[:, :280] = (30, 30, 225)
                    writer.write(fr)
            finally:
                writer.release()

            kfs = [
                {"id": "kf_auto_0", "startTime": 0.0, "endTime": 2.0, "cropX": 10, "topCropX": 10, "bottomCropX": 90, "topZoom": 1.35, "bottomZoom": 1.35, "layoutType": "split", "transition": "cut"},
                {"id": "kf_auto_1", "startTime": 2.0, "endTime": 4.0, "cropX": 10, "topCropX": 10, "bottomCropX": 90, "layoutType": "full", "fullFocusTarget": "top", "transition": "cut"},
            ]
            fc, vmap = build_ffmpeg_filtergraph(
                aspect_ratio="9:16_adaptive",
                background_style="black",
                framing_keyframes=kfs,
                podcast_divider=False,
            )
            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(src_avi), "-filter_complex", fc, "-map", vmap, "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast", str(out_mp4)],
                check=True,
                timeout=30,
            )
            cap = cv2.VideoCapture(str(out_mp4))
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 99)  # Terminal frame
                ok_last, img_last = cap.read()
                self.assertTrue(ok_last)
                self.assertGreater(img_last[1440].mean(axis=0)[2], 140, f"Terminal frame leaked back to blue split bottom!")
            finally:
                cap.release()

    def test_clip_raw_endpoint_streams_ranges_and_timeline_attaches_url(self):
        client = TestClient(app)

        # 1) Missing slice must return 404 cleanly
        resp_missing = client.get(
            "/api/clip-raw",
            params={"video_id": "missingrawvid", "clip_start": 0.0, "clip_end": 5.0},
        )
        self.assertEqual(resp_missing.status_code, 404)

        vid = "cliprawvid1"
        raw_cache = get_shared_raw_clip_path(TEMP_DIR, vid, 12.0, 16.0)
        tl_cache = get_shared_mp4_timeline_cache_path(TEMP_DIR, vid, 12.0, 16.0, "9:16_adaptive", 1.0)
        self.assertIsNotNone(raw_cache)
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_f:
                tmp_src = Path(tmp_f.name)
            cap_w, cap_h, fps = 320, 180, 10.0
            writer = cv2.VideoWriter(str(tmp_src), cv2.VideoWriter_fourcc(*"mp4v"), fps, (cap_w, cap_h))
            bg = np.full((cap_h, cap_w, 3), 24, dtype=np.uint8)
            try:
                for f_idx in range(40):
                    canvas = bg.copy()
                    _draw_synthetic_speaker(canvas, center_x=240, center_y=75, scale=0.65, mouth_open=(f_idx % 2 == 0))
                    writer.write(canvas)
            finally:
                writer.release()

            subprocess.run(
                ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(tmp_src), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-b:v", "220k", str(raw_cache)],
                check=True,
                capture_output=True,
                timeout=20,
            )
            tmp_src.unlink(missing_ok=True)
            raw_bytes = raw_cache.read_bytes()
            self.assertGreaterEqual(len(raw_bytes), 10000)

            # 2) Timeline API exposes raw_preview_url on initial & cached responses
            for _attempt in range(2):
                resp_tl = client.get(
                    "/api/detect-face-timeline",
                    params={
                        "video_id": vid,
                        "clip_start": 12.0,
                        "clip_end": 16.0,
                        "aspect_ratio": "9:16_adaptive",
                    },
                )
                self.assertEqual(resp_tl.status_code, 200)
                tl_data = resp_tl.json()
                self.assertEqual(tl_data.get("source"), "mp4_precision")
                raw_url = tl_data.get("raw_preview_url")
                self.assertIsInstance(raw_url, str)
                self.assertTrue(raw_url.startswith("/api/clip-raw?"))

            # 3) Full 200 + Cache-Control + HTTP 206 Partial Content byte range match exact MP4 bytes
            resp_full = client.get(raw_url)
            self.assertEqual(resp_full.status_code, 200)
            self.assertEqual(resp_full.headers.get("accept-ranges"), "bytes")
            self.assertEqual(resp_full.headers.get("cache-control"), "public, max-age=3600")
            self.assertEqual(resp_full.content, raw_bytes)

            resp_part = client.get(raw_url, headers={"Range": "bytes=0-1023"})
            self.assertEqual(resp_part.status_code, 206)
            self.assertEqual(resp_part.headers.get("content-range"), f"bytes 0-1023/{len(raw_bytes)}")
            self.assertEqual(resp_part.content, raw_bytes[:1024])

            resp_oob = client.get(raw_url, headers={"Range": f"bytes={len(raw_bytes) + 100}-"})
            self.assertEqual(resp_oob.status_code, 416)
        finally:
            if raw_cache and raw_cache.exists():
                raw_cache.unlink()
            if tl_cache and tl_cache.exists():
                tl_cache.unlink()

    def test_download_rendered_thumbnail_supports_native_and_youtube_16_9(self):
        client = TestClient(app)

        # 1) Missing file & path traversal safety
        resp_missing = client.get("/api/download-thumbnail/does_not_exist_clip.mp4")
        self.assertEqual(resp_missing.status_code, 404)

        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        test_name = "unit_thumb_portrait_test.mp4"
        export_mp4 = EXPORTS_DIR / test_name
        existing_thumbs = set(TEMP_DIR.glob("thumb_*.jpg")) if TEMP_DIR.exists() else set()
        try:
            # Generate fast 1s portrait MP4 (540x960) simulating rendered Short
            subprocess.run(
                [
                    "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=c=0x1e40af:s=540x960:d=1.0:r=25",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "ultrafast",
                    str(export_mp4),
                ],
                check=True,
                capture_output=True,
                timeout=20,
            )

            import urllib.parse

            # 2) Native thumbnail preserves rendered portrait aspect (540x960) + clean JPEG filename
            resp_native = client.get(
                f"/api/download-thumbnail/{test_name}",
                params={"title": "1. Klip Viral Test: Bagus!", "mode": "native"},
            )
            self.assertEqual(resp_native.status_code, 200)
            self.assertEqual(resp_native.headers.get("content-type"), "image/jpeg")
            disp_native = urllib.parse.unquote(resp_native.headers.get("content-disposition", ""))
            self.assertIn("1. Klip Viral Test Bagus! - Thumbnail.jpg", disp_native)
            img_native = cv2.imdecode(np.frombuffer(resp_native.content, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img_native)
            self.assertEqual(img_native.shape[:2], (960, 540))

            # 3) YouTube 16:9 thumbnail transforms portrait clip into exact 1280x720 HD JPEG
            resp_yt = client.get(
                f"/api/download-thumbnail/{test_name}",
                params={"title": "1. Klip Viral Test", "mode": "youtube_16_9", "timestamp": 0.4},
            )
            self.assertEqual(resp_yt.status_code, 200)
            self.assertEqual(resp_yt.headers.get("content-type"), "image/jpeg")
            disp_yt = urllib.parse.unquote(resp_yt.headers.get("content-disposition", ""))
            self.assertIn("1. Klip Viral Test - YouTube 16x9.jpg", disp_yt)
            img_yt = cv2.imdecode(np.frombuffer(resp_yt.content, np.uint8), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img_yt)
            self.assertEqual(img_yt.shape[:2], (720, 1280))
        finally:
            if export_mp4.exists():
                export_mp4.unlink()
            if TEMP_DIR.exists():
                for tf in TEMP_DIR.glob("thumb_*.jpg"):
                    if tf not in existing_thumbs:
                        tf.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
