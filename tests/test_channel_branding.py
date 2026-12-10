import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

import backend.routers.media as media_router
from backend.main import app
from backend.services import youtube_service as ys


def _make_png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (120, 40, 200)).save(buf, format="PNG")
    return buf.getvalue()


class TestChannelBrandingResolution(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self._orig_channel_dir = media_router.CHANNEL_WATERMARKS_DIR
        media_router.CHANNEL_WATERMARKS_DIR = Path(self._tmp_dir.name)

    def tearDown(self):
        media_router.CHANNEL_WATERMARKS_DIR = self._orig_channel_dir
        self._tmp_dir.cleanup()

    def test_avatar_url_validation_rejects_video_thumbnails(self):
        self.assertFalse(ys._is_valid_channel_avatar_url("https://i.ytimg.com/vi/Ecwv8ei2c1E/maxresdefault.jpg"))
        self.assertFalse(ys._is_valid_channel_avatar_url("https://img.youtube.com/vi/Ecwv8ei2c1E/hqdefault.jpg"))
        self.assertFalse(ys._is_valid_channel_avatar_url("/api/watermark/wm_avatar_ch_creator.png"))
        self.assertTrue(ys._is_valid_channel_avatar_url("https://yt3.googleusercontent.com/ytc/AIdro_k12345=s900-c-k-c0x00ffffff-no-rj"))
        self.assertTrue(ys._is_valid_channel_avatar_url("https://yt3.ggpht.com/abc123=s176-c-k-c0x00ffffff-no-rj"))

    def test_watch_page_never_returns_video_thumbnail_as_channel_avatar(self):
        watch_html_no_owner_avatar = """
        <html><head>
          <meta property="og:image" content="https://i.ytimg.com/vi/Ecwv8ei2c1E/maxresdefault.jpg" />
        </head><body></body></html>
        """
        mock_resp = MagicMock(status_code=200, text=watch_html_no_owner_avatar)
        with patch.object(ys.requests, "get", return_value=mock_resp):
            result = ys.fetch_youtube_channel_avatar("https://www.youtube.com/watch?v=Ecwv8ei2c1E")
        self.assertIsNone(result)

        watch_html_with_owner = """
        <html><head>
          <meta property="og:image" content="https://i.ytimg.com/vi/Ecwv8ei2c1E/maxresdefault.jpg" />
        </head><body>
          <script>var ytInitialData = {"videoOwnerRenderer":{"thumbnail":{"thumbnails":[{"url":"https://yt3.ggpht.com/owner_s48=s48"},{"url":"https://yt3.ggpht.com/owner_s176=s176"}]}}};</script>
        </body></html>
        """
        mock_resp_owner = MagicMock(status_code=200, text=watch_html_with_owner)
        with patch.object(ys.requests, "get", return_value=mock_resp_owner):
            result_owner = ys.fetch_youtube_channel_avatar("https://www.youtube.com/watch?v=Ecwv8ei2c1E")
        self.assertEqual(result_owner, "https://yt3.ggpht.com/owner_s176=s176")

    def test_fetch_video_metadata_oembed_fallback_populates_channel_and_avatar(self):
        channel_avatar = "https://yt3.googleusercontent.com/ytc/raditya_s900=s900-c-k-c0x00ffffff-no-rj"
        channel_html = f'<meta property="og:image" content="{channel_avatar}" />'

        def fake_get(url, **kwargs):
            resp = MagicMock()
            resp.status_code = 200
            if "youtube.com/oembed" in url:
                resp.json.return_value = {
                    "title": "Dokter Tirta Mimpiin Saya",
                    "author_name": "Raditya Dika",
                    "author_url": "https://www.youtube.com/@radityadika",
                }
            elif "@radityadika" in url:
                resp.text = channel_html
            else:
                resp.status_code = 404
            return resp

        with patch.object(ys.yt_dlp, "YoutubeDL", side_effect=RuntimeError("yt-dlp blocked")), patch.object(
            ys.requests, "get", side_effect=fake_get
        ):
            meta = ys.fetch_video_metadata("https://www.youtube.com/watch?v=Ecwv8ei2c1E")

        self.assertEqual(meta["title"], "Dokter Tirta Mimpiin Saya")
        self.assertEqual(meta["channel"], "Raditya Dika")
        self.assertEqual(meta["channel_url"], "https://www.youtube.com/@radityadika")
        self.assertEqual(meta["channel_avatar_url"], channel_avatar)

    def test_fetch_channel_branding_endpoint_discards_poisoned_creator_and_thumbnail(self):
        stale_avatar = media_router.CHANNEL_WATERMARKS_DIR / "wm_avatar_ch_creator.png"
        stale_badge = media_router.CHANNEL_WATERMARKS_DIR / "wm_badge_ch_creator.png"
        stale_avatar.write_bytes(b"stale")
        stale_badge.write_bytes(b"stale")

        real_avatar_url = "https://yt3.googleusercontent.com/ytc/raditya_s900=s900"
        png_bytes = _make_png_bytes()

        with patch.object(
            media_router,
            "fetch_video_metadata",
            return_value={
                "title": "Dokter Tirta Mimpiin Saya",
                "channel": "Raditya Dika",
                "channel_url": "https://www.youtube.com/@radityadika",
                "channel_avatar_url": real_avatar_url,
            },
        ), patch.object(
            media_router.requests,
            "get",
            return_value=MagicMock(status_code=200, content=png_bytes),
        ):
            client = TestClient(app)
            res = client.post(
                "/api/fetch-channel-branding",
                json={
                    "url": "https://www.youtube.com/watch?v=Ecwv8ei2c1E",
                    "channel_name": "Creator",
                    "avatar_url": "https://i.ytimg.com/vi/Ecwv8ei2c1E/maxresdefault.jpg",
                    "force_refresh": False,
                },
            )

        self.assertEqual(res.status_code, 200)
        body = res.json()
        self.assertEqual(body["channel"], "Raditya Dika")
        self.assertEqual(body["avatar_url"], real_avatar_url)
        self.assertEqual(body["avatar"]["filename"], "wm_avatar_ch_raditya_dika.png")
        self.assertEqual(body["badge"]["filename"], "wm_badge_ch_raditya_dika.png")
        self.assertIn("?v=", body["avatar"]["url"])
        self.assertIn("?v=", body["badge"]["url"])
        self.assertFalse(stale_avatar.exists())
        self.assertFalse(stale_badge.exists())


if __name__ == "__main__":
    unittest.main()
