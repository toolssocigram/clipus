import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.routers.analyze import _classify_gemini_error, analyze_video
from backend.schemas.analyze import AnalyzeRequest, AnalyzeResponse
from backend.security import mask_sensitive_text
from backend.services.ai_service import (
    build_gemini_key_schedule,
    resolve_gemini_keys,
)


def _collect_sse_events(async_gen):
    async def _run():
        events = []
        async for chunk in async_gen:
            for line in chunk.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        return events

    return asyncio.run(_run())


class TestMultiKeyHelpersAndSecurity(unittest.TestCase):
    def test_resolve_gemini_keys_dedupes_and_splits(self):
        resolved = resolve_gemini_keys(
            api_keys=["key_one, key_two", "key_one", "  key_three \n key_two "],
            api_key="key_four",
            env_fallback=False,
        )
        self.assertEqual(resolved, ["key_one", "key_two", "key_three", "key_four"])

    def test_resolve_gemini_keys_env_fallback(self):
        with patch.dict(os.environ, {"GEMINI_API_KEYS": "envA, envB", "GEMINI_API_KEY": "envC"}):
            self.assertEqual(resolve_gemini_keys(env_fallback=True), ["envA", "envB", "envC"])

    def test_build_gemini_key_schedule_smart_rotation_and_cooldown(self):
        keys = ["k1", "k2", "k3", "k4"]
        schedule = build_gemini_key_schedule(keys, preferred_index=2, cooldown_indices=[0, 2])
        # Rotated indices from 2: [2, 3, 0, 1] -> healthy first (3->slot 4, 1->slot 2), then cooled down (2->slot 3, 0->slot 1)
        self.assertEqual(schedule, [(4, "k4"), (2, "k2"), (3, "k3"), (1, "k1")])

    def test_classify_gemini_error(self):
        self.assertEqual(_classify_gemini_error(Exception("429 RESOURCE_EXHAUSTED"))[0], "quota")
        self.assertEqual(_classify_gemini_error(Exception("401 API key not valid"))[0], "invalid")
        self.assertEqual(_classify_gemini_error(Exception("404 model not found"))[0], "not_found")
        self.assertEqual(_classify_gemini_error(TimeoutError("timed out"))[0], "error")

    def test_mask_sensitive_text_redacts_api_keys_array(self):
        dummy_google_key = "AIza" + "SyDummySecretValue" + "12345678901234567"
        raw = f'{{"api_keys": ["{dummy_google_key}", "second_key_val"]}}'
        masked = mask_sensitive_text(raw)
        self.assertNotIn(dummy_google_key, masked)
        self.assertNotIn("second_key_val", masked)
        self.assertIn("[MASKED]", masked)

    def test_schema_accepts_new_durations_and_multi_key_fields(self):
        req = AnalyzeRequest(
            url="https://youtu.be/dQw4w9WgXcQ",
            duration="180s",
            api_keys=["k1", "k2"],
            preferred_key_index=1,
            cooldown_key_indices=[0],
        )
        self.assertEqual(req.duration, "180s")
        self.assertEqual(req.api_keys, ["k1", "k2"])
        resp = AnalyzeResponse(
            video_id="dQw4w9WgXcQ",
            title="Test",
            duration=300.0,
            heatmap=[],
            summary="Summary #tag",
            clips=[],
            model="gemini-2.5-flash",
            used_key_index=2,
        )
        self.assertEqual(resp.used_key_index, 2)


class TestAnalyzeOptionAFailoverAndDurations(unittest.TestCase):
    def _sample_transcript(self, total_secs: float = 240.0):
        lines = []
        t = 0.0
        while t < total_secs:
            lines.append({"start": t, "duration": 10.0, "text": f"Kalimat cerita bagian {int(t)} selesai dengan baik."})
            t += 10.0
        return lines

    def test_option_a_switches_key_before_downgrading_model_and_auto_allows_150s(self):
        call_log = []
        long_transcript = self._sample_transcript(260.0)

        class FakeModels:
            def __init__(self, api_key: str):
                self.api_key = api_key

            def list(self):
                return [
                    SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-2.0-flash", supported_actions=["generateContent"]),
                ]

            def generate_content(self, model, contents, config):
                call_log.append((self.api_key, model))
                if self.api_key == "key-one":
                    raise Exception("429 Quota exceeded")
                clip = SimpleNamespace(
                    title="Cerita Podcast Panjang Utuh",
                    start_time=10.0,
                    end_time=160.0,  # 150s clip: previously clipped at 90s under Auto
                    hook_time=12.0,
                    virality_score=94,
                    key_quotes=["Kalimat cerita bagian 10 selesai dengan baik."],
                    title_suggestion="Cerita Panjang Podcast",
                    caption_suggestion="Cerita tuntas #podcast",
                    hashtag_suggestion="#podcast",
                )
                parsed = SimpleNamespace(summary="Ringkasan #podcast", clips=[clip])
                return SimpleNamespace(parsed=parsed, text="")

        class FakeClient:
            def __init__(self, api_key: str, http_options=None):
                self.models = FakeModels(api_key)

        def _fake_metadata(*args, **kwargs):
            return {
                "title": "Podcast Panjang",
                "duration": 260.0,
                "heatmap": [],
                "channel": "Podcaster",
                "channel_avatar_url": None,
                "channel_url": None,
                "audio_language": "id",
            }

        async def _run():
            with (
                patch("backend.routers.analyze.fetch_video_metadata", side_effect=_fake_metadata),
                patch("backend.routers.analyze.fetch_transcript", return_value=long_transcript),
                patch("backend.routers.analyze.genai.Client", side_effect=FakeClient),
            ):
                req = AnalyzeRequest(
                    url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    duration="auto",
                    transcript_language="id",
                    api_keys=["key-one", "key-two"],
                    preferred_key_index=0,
                    model="gemini-2.5-flash",
                )
                stream_resp = await analyze_video(req)
                events = []
                async for chunk in stream_resp.body_iterator:
                    text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
                    for line in text.splitlines():
                        if line.startswith("data: "):
                            events.append(json.loads(line[6:]))
                return events

        events = asyncio.run(_run())

        # Verify Option A: switched to key-two on gemini-2.5-flash instead of downgrading model on key-one
        self.assertEqual(call_log, [("key-one", "gemini-2.5-flash"), ("key-two", "gemini-2.5-flash")])

        done_ev = next(ev for ev in events if ev.get("done"))
        result = done_ev["result"]
        self.assertEqual(result["model"], "gemini-2.5-flash")
        self.assertEqual(result["used_key_index"], 2)
        # Verify Auto allowed 150s clip (10.0 -> 160.0) without cutting back at 90s
        self.assertEqual(len(result["clips"]), 1)
        self.assertAlmostEqual(result["clips"][0]["end_time"] - result["clips"][0]["start_time"], 150.0, places=1)

        quota_statuses = [ev.get("key_status") for ev in events if ev.get("key_status")]
        self.assertIn({"slot": 1, "status": "quota"}, quota_statuses)
        self.assertIn({"slot": 2, "status": "ok"}, quota_statuses)

    def test_invalid_key_skipped_on_fallback_model(self):
        call_log = []
        transcript = self._sample_transcript(120.0)

        class FakeModels:
            def __init__(self, api_key: str):
                self.api_key = api_key

            def list(self):
                if self.api_key == "bad-key":
                    raise Exception("401 API key not valid")
                return [
                    SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
                    SimpleNamespace(name="models/gemini-2.5-flash-lite", supported_actions=["generateContent"]),
                ]

            def generate_content(self, model, contents, config):
                call_log.append((self.api_key, model))
                if self.api_key == "bad-key":
                    raise Exception("401 API key not valid")
                if model == "gemini-2.5-flash":
                    raise Exception("429 Quota exceeded")
                clip = SimpleNamespace(
                    title="Fallback Model Clip",
                    start_time=0.0,
                    end_time=40.0,
                    hook_time=0.0,
                    virality_score=88,
                    key_quotes=["Kalimat cerita bagian 0 selesai dengan baik."],
                    title_suggestion="Judul",
                    caption_suggestion="Caption",
                    hashtag_suggestion="#clip",
                )
                return SimpleNamespace(parsed=SimpleNamespace(summary="Ringkas #clip", clips=[clip]), text="")

        class FakeClient:
            def __init__(self, api_key: str, http_options=None):
                self.models = FakeModels(api_key)

        def _fake_metadata(*args, **kwargs):
            return {
                "title": "Video",
                "duration": 120.0,
                "heatmap": [],
                "channel": "Ch",
                "channel_avatar_url": None,
                "channel_url": None,
                "audio_language": "id",
            }

        async def _run():
            with (
                patch("backend.routers.analyze.fetch_video_metadata", side_effect=_fake_metadata),
                patch("backend.routers.analyze.fetch_transcript", return_value=transcript),
                patch("backend.routers.analyze.genai.Client", side_effect=FakeClient),
            ):
                req = AnalyzeRequest(
                    url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                    duration="30s",
                    transcript_language="id",
                    api_keys=["bad-key", "good-key"],
                    model="gemini-2.5-flash",
                )
                stream_resp = await analyze_video(req)
                events = []
                async for chunk in stream_resp.body_iterator:
                    text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
                    for line in text.splitlines():
                        if line.startswith("data: "):
                            events.append(json.loads(line[6:]))
                return events

        events = asyncio.run(_run())
        # bad-key is tried once on gemini-2.5-flash, gets 401 -> NOT retried on fallback model!
        self.assertEqual(
            call_log,
            [
                ("bad-key", "gemini-2.5-flash"),
                ("good-key", "gemini-2.5-flash"),
                ("good-key", "gemini-2.5-flash-lite"),
            ],
        )
        done_ev = next(ev for ev in events if ev.get("done"))
        self.assertEqual(done_ev["result"]["used_key_index"], 2)
        self.assertEqual(done_ev["result"]["model"], "gemini-2.5-flash-lite")


if __name__ == "__main__":
    unittest.main()
