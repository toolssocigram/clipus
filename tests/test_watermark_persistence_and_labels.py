import io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import CHANNEL_WATERMARKS_DIR, TEMP_DIR, UPLOADS_DIR, WATERMARKS_DIR
from backend.main import app
from backend.routers.media import generate_channel_branding_assets
from backend.schemas.render import RenderSettingsModel
from backend.services.render_service import _extract_watermark_render_kwargs
from backend.services.system_service import (
    auto_cleanup_expired_files,
    clear_temp_files,
    is_protected_system_file,
)
from backend.video_engine import (
    _render_text_watermark_image,
    render_composite_source_watermark_png,
    resolve_watermark_asset_path,
)


def _sample_png_bytes(color=(220, 40, 120, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (64, 64), color).save(buf, format="PNG")
    return buf.getvalue()


class TestWatermarkPersistenceAndLabels(unittest.TestCase):
    def setUp(self):
        self.created_paths = []
        self.client = TestClient(app)

    def tearDown(self):
        for p in self.created_paths:
            try:
                if Path(p).exists():
                    Path(p).unlink()
            except Exception:
                pass

    def test_upload_watermark_persists_in_protected_watermarks_dir_across_cleanups(self):
        png_bytes = _sample_png_bytes()
        resp = self.client.post(
            "/api/upload-watermark",
            files={"file": ("my_creator_logo.png", png_bytes, "image/png")},
        )
        self.assertEqual(resp.status_code, 200)
        payload = resp.json()
        saved_path = Path(payload["file_path"])
        self.created_paths.append(saved_path)

        # Stored in permanent WATERMARKS_DIR, not volatile UPLOADS_DIR
        self.assertEqual(saved_path.parent.resolve(), WATERMARKS_DIR.resolve())
        self.assertTrue(saved_path.exists())
        self.assertTrue(is_protected_system_file(saved_path))

        # Backdate mtime by 60 days — neither auto-cleanup nor manual clear_temp_files may delete it
        very_old = time.time() - (60 * 86400)
        os.utime(saved_path, (very_old, very_old))

        auto_cleanup_expired_files(max_age_seconds=3600)
        self.assertTrue(saved_path.exists(), "Creator watermark must survive TTL auto-cleanup")

        clear_temp_files()
        self.assertTrue(saved_path.exists(), "Creator watermark must survive manual clear_temp_files")

        # Download endpoint serves the persisted file cleanly
        get_resp = self.client.get(payload["url"])
        self.assertEqual(get_resp.status_code, 200)
        self.assertGreater(len(get_resp.content), 20)

        # Explicit DELETE removes it cleanly
        del_resp = self.client.delete(payload["url"])
        self.assertEqual(del_resp.status_code, 200)
        self.assertFalse(saved_path.exists())

    def test_channel_branding_cache_reused_without_redownload_and_purged_after_30d(self):
        png_bytes = _sample_png_bytes((50, 120, 240, 255))
        channel = "UnitTest_Channel_Reuse_XYZ"
        expected_avatar = CHANNEL_WATERMARKS_DIR / "wm_avatar_ch_unittest_channel_reuse_xyz.png"
        expected_badge = CHANNEL_WATERMARKS_DIR / "wm_badge_ch_unittest_channel_reuse_xyz.png"
        self.created_paths.extend([expected_avatar, expected_badge])

        class _FakeResp:
            status_code = 200
            content = png_bytes

        with patch("backend.routers.media.requests.get", return_value=_FakeResp()) as mock_get:
            a1, ap1, b1, bp1 = generate_channel_branding_assets(
                "https://example.com/avatar.jpg", channel, CHANNEL_WATERMARKS_DIR
            )
            self.assertEqual(mock_get.call_count, 1)
            self.assertEqual(Path(ap1).resolve(), expected_avatar.resolve())
            self.assertEqual(Path(bp1).resolve(), expected_badge.resolve())

            # Simulate server restart / 2 hours elapsed -> 1h temp cleanup does NOT remove active channel cache
            two_hours_ago = time.time() - 7200
            os.utime(expected_avatar, (two_hours_ago, two_hours_ago))
            os.utime(expected_badge, (two_hours_ago, two_hours_ago))
            auto_cleanup_expired_files(max_age_seconds=3600)
            self.assertTrue(expected_avatar.exists())
            self.assertTrue(expected_badge.exists())

            # Second request reuses local cache with 0 network downloads
            a2, ap2, b2, bp2 = generate_channel_branding_assets(
                "https://example.com/avatar.jpg", channel, CHANNEL_WATERMARKS_DIR
            )
            self.assertEqual(mock_get.call_count, 1)
            self.assertEqual((a1, b1), (a2, b2))

            # Files older than 30 days idle in channel cache are cleaned up by auto_cleanup
            thirty_five_days_ago = time.time() - (35 * 86400)
            os.utime(expected_avatar, (thirty_five_days_ago, thirty_five_days_ago))
            os.utime(expected_badge, (thirty_five_days_ago, thirty_five_days_ago))
            auto_cleanup_expired_files(max_age_seconds=3600)
            self.assertFalse(expected_avatar.exists())
            self.assertFalse(expected_badge.exists())

    def test_creator_watermark_does_not_steal_channel_avatar_when_no_file_provided(self):
        dummy_avatar = CHANNEL_WATERMARKS_DIR / "wm_avatar_ch_only_source_xyz.png"
        dummy_avatar.write_bytes(_sample_png_bytes())
        self.created_paths.append(dummy_avatar)

        resolved_src = resolve_watermark_asset_path(
            wm_type="image",
            file_path=None,
            url=None,
            text="only source xyz",
            allow_channel_fallback=True,
        )
        self.assertEqual(Path(resolved_src).resolve(), dummy_avatar.resolve())

        resolved_creator = resolve_watermark_asset_path(
            wm_type="image",
            file_path=None,
            url=None,
            text="Ocypus Clip Pro",
            allow_channel_fallback=False,
        )
        self.assertIsNone(resolved_creator)

    def test_composite_source_watermark_renders_all_positions_and_settings_map(self):
        base = Image.new("RGBA", (220, 80), (20, 20, 30, 220))
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = {}
            for pos in ("top", "left", "bottom"):
                out_path = Path(tmpdir) / f"comp_{pos}.png"
                res = render_composite_source_watermark_png(
                    label_text="Sumber : YouTube Channel",
                    label_position=pos,
                    base_img=base,
                    output_png_path=str(out_path),
                    canvas_w=1080,
                    wm_size=35.0,
                )
                self.assertIsNotNone(res)
                with Image.open(res) as im:
                    outputs[pos] = im.size
            # Left layout is wider than vertical stacked top/bottom layouts
            self.assertGreater(outputs["left"][0], outputs["top"][0])
            self.assertGreater(outputs["top"][1], base.height)
            self.assertGreater(outputs["bottom"][1], base.height)

        model = RenderSettingsModel(
            sourceWatermarkLabelEnabled=True,
            sourceWatermarkLabelText="Sumber : YouTube Channel",
            sourceWatermarkLabelPosition="top",
            creatorWatermarkText="Ocypus Clip Pro",
        )
        kwargs = _extract_watermark_render_kwargs(model)
        self.assertTrue(kwargs["source_watermark_label_enabled"])
        self.assertEqual(kwargs["source_watermark_label_text"], "Sumber : YouTube Channel")
        self.assertEqual(kwargs["source_watermark_label_position"], "top")
        self.assertEqual(kwargs["creator_watermark_text"], "Ocypus Clip Pro")

    def test_source_label_custom_colors_and_zero_outline_rendering(self):
        # Blue stroke (37, 99, 235) vs yellow fill (250, 204, 21) is channel-orthogonal
        img_no_outline = _render_text_watermark_image(
            "Sumber : YouTube",
            font_size=40,
            font_color=(250, 204, 21),
            border_color=(37, 99, 235),
            border_width=0,
        )
        img_outlined = _render_text_watermark_image(
            "Sumber : YouTube",
            font_size=40,
            font_color=(250, 204, 21),
            border_color=(37, 99, 235),
            border_width=4,
        )
        self.assertIsNotNone(img_no_outline)
        self.assertIsNotNone(img_outlined)
        self.assertGreater(img_outlined.width, img_no_outline.width)

        no_outline_blue_pixels = [
            px for px in img_no_outline.getdata()
            if px[3] > 128 and px[2] > 180 and px[0] < 100
        ]
        outlined_blue_pixels = [
            px for px in img_outlined.getdata()
            if px[3] > 128 and px[2] > 180 and px[0] < 100
        ]
        self.assertEqual(len(no_outline_blue_pixels), 0)
        self.assertGreater(len(outlined_blue_pixels), 0)

        base = Image.new("RGBA", (200, 72), (20, 20, 30, 220))
        with tempfile.TemporaryDirectory() as tmpdir:
            p0 = render_composite_source_watermark_png(
                label_text="Sumber : YouTube Channel",
                label_position="top",
                base_img=base,
                output_png_path=str(Path(tmpdir) / "label_0px.png"),
                canvas_w=1080,
                wm_size=30.0,
                label_color="#facc15",
                label_outline_width=0.0,
                label_outline_color="#2563eb",
            )
            p4 = render_composite_source_watermark_png(
                label_text="Sumber : YouTube Channel",
                label_position="top",
                base_img=base,
                output_png_path=str(Path(tmpdir) / "label_4px.png"),
                canvas_w=1080,
                wm_size=30.0,
                label_color="#facc15",
                label_outline_width=4.0,
                label_outline_color="#2563eb",
            )
            self.assertTrue(Path(p0).exists())
            self.assertTrue(Path(p4).exists())

        styled_model = RenderSettingsModel(
            sourceWatermarkLabelEnabled=True,
            sourceWatermarkLabelText="Sumber : TikTok",
            sourceWatermarkLabelColor="#fde047",
            sourceWatermarkLabelOutlineWidth=4,
            sourceWatermarkLabelOutlineColor="#7c3aed",
        )
        styled_kwargs = _extract_watermark_render_kwargs(styled_model)
        self.assertEqual(styled_kwargs["source_watermark_label_color"], "#fde047")
        self.assertEqual(styled_kwargs["source_watermark_label_outline_width"], 4.0)
        self.assertEqual(styled_kwargs["source_watermark_label_outline_color"], "#7c3aed")

        zero_outline_model = RenderSettingsModel(
            sourceWatermarkLabelEnabled=True,
            sourceWatermarkLabelOutlineWidth=0,
        )
        zero_kwargs = _extract_watermark_render_kwargs(zero_outline_model)
        self.assertEqual(zero_kwargs["source_watermark_label_outline_width"], 0.0)

    def test_quota_only_auto_cleanup_preserves_old_files_under_quota_and_purges_fifo_above_quota(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            fake_base = root / "backend"
            fake_temp = fake_base / "temp_clips"
            fake_uploads = fake_temp / "uploads"
            fake_exports = fake_base / "exports"
            fake_ch_wm = fake_base / "watermarks" / "channels"
            for d in (fake_temp, fake_uploads, fake_exports, fake_ch_wm):
                d.mkdir(parents=True, exist_ok=True)

            old_clip = fake_temp / "curated_old_clip.mp4"
            new_clip = fake_exports / "curated_new_clip.mp4"
            old_clip.write_bytes(b"a" * 150_000)
            new_clip.write_bytes(b"b" * 100_000)

            three_days_ago = time.time() - (3 * 86400)
            now_t = time.time()
            os.utime(old_clip, (three_days_ago, three_days_ago))
            os.utime(new_clip, (now_t, now_t))

            with (
                patch("backend.services.system_service._base_dir", str(fake_base)),
                patch("backend.config.TEMP_DIR", fake_temp),
                patch("backend.services.system_service.TEMP_DIR", fake_temp),
                patch("backend.config.UPLOADS_DIR", fake_uploads),
                patch("backend.services.system_service.UPLOADS_DIR", fake_uploads),
                patch("backend.config.EXPORTS_DIR", fake_exports),
                patch("backend.config.CHANNEL_WATERMARKS_DIR", fake_ch_wm),
            ):
                # 1) Default Quota-Only mode (max_age_seconds=0): 3-day-old file survives while total (250 KB) <= 500 KB
                res_under = auto_cleanup_expired_files(max_storage_bytes=500_000)
                self.assertEqual(res_under["ttl_deleted_files"], 0)
                self.assertEqual(res_under["quota_deleted_files"], 0)
                self.assertTrue(old_clip.exists())
                self.assertTrue(new_clip.exists())

                # 2) Exceeding quota (250 KB > 200 KB) purges oldest file FIFO down to <= 80%, keeping newest intact
                res_over = auto_cleanup_expired_files(max_storage_bytes=200_000)
                self.assertEqual(res_over["ttl_deleted_files"], 0)
                self.assertEqual(res_over["quota_deleted_files"], 1)
                self.assertFalse(old_clip.exists())
                self.assertTrue(new_clip.exists())


if __name__ == "__main__":
    unittest.main()
