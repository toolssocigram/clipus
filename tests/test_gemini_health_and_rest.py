import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from fastapi.testclient import TestClient

import backend.gemini_health as gh
from backend.main import app
from backend.routers.analyze import build_gemini_key_schedule


REAL_KEY_1 = "AIzaSyUnitTestRestKeyOne1234567890"
REAL_KEY_2 = "AIzaSyUnitTestRestKeyTwo1234567890"


class TestGeminiHealthAndRest(unittest.TestCase):
    def setUp(self):
        self._tmp_dir = tempfile.TemporaryDirectory()
        self._orig_temp_dir = gh._TEMP_DIR
        self._orig_health_path = gh._HEALTH_PATH
        gh._TEMP_DIR = Path(self._tmp_dir.name)
        gh._HEALTH_PATH = gh._TEMP_DIR / "gemini_health.json"

    def tearDown(self):
        gh._HEALTH_PATH = self._orig_health_path
        gh._TEMP_DIR = self._orig_temp_dir
        self._tmp_dir.cleanup()

    def test_pacific_midnight_pst_and_pdt_transitions(self):
        # Winter (PST = UTC-8): Jan 15 18:00 UTC (10:00 PST) -> Jan 16 00:05 PST = Jan 16 08:05 UTC
        winter_now_ms = int(datetime(2026, 1, 15, 18, 0, tzinfo=timezone.utc).timestamp() * 1000)
        winter_expected_ms = int(datetime(2026, 1, 16, 8, 5, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertEqual(gh.get_next_pacific_midnight_ms(winter_now_ms), winter_expected_ms)

        # Late UTC evening on Jan 15 before 00:05 PST: Jan 15 07:30 UTC (Jan 14 23:30 PST) -> Jan 15 08:05 UTC
        pre_midnight_ms = int(datetime(2026, 1, 15, 7, 30, tzinfo=timezone.utc).timestamp() * 1000)
        pre_midnight_expected = int(datetime(2026, 1, 15, 8, 5, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertEqual(gh.get_next_pacific_midnight_ms(pre_midnight_ms), pre_midnight_expected)

        # Summer (PDT = UTC-7): Jul 15 18:00 UTC (11:00 PDT) -> Jul 16 00:05 PDT = Jul 16 07:05 UTC
        summer_now_ms = int(datetime(2026, 7, 15, 18, 0, tzinfo=timezone.utc).timestamp() * 1000)
        summer_expected_ms = int(datetime(2026, 7, 16, 7, 5, tzinfo=timezone.utc).timestamp() * 1000)
        self.assertEqual(gh.get_next_pacific_midnight_ms(summer_now_ms), summer_expected_ms)

    def test_classify_gemini_quota_detail_rpm_vs_daily(self):
        daily_type, _ = gh.classify_gemini_quota_detail(
            "429 RESOURCE_EXHAUSTED: Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests, limit: 0"
        )
        self.assertEqual(daily_type, "daily")

        rpd_type, _ = gh.classify_gemini_quota_detail(
            "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel-FreeTier"
        )
        self.assertEqual(rpd_type, "daily")

        rpm_type, retry_sec = gh.classify_gemini_quota_detail(
            "429 Too Many Requests: GenerateRequestsPerMinutePerProjectPerModel exceeded. Please retry in 32.5s"
        )
        self.assertEqual(rpm_type, "rpm")
        self.assertEqual(retry_sec, 32.5)

        generic_rpm, generic_retry = gh.classify_gemini_quota_detail("429 Resource Exhausted")
        self.assertEqual(generic_rpm, "rpm")
        self.assertIsNone(generic_retry)

    def test_proven_models_prioritization_and_dead_model_suppression(self):
        # Short mock key does not persist to gemini_health.json
        gh.record_gemini_success("test-mock-short", "gemini-2.5-flash")
        self.assertFalse(gh._HEALTH_PATH.exists())

        # Dead 404 model suppression after 2 failures
        gh.record_gemini_failure(REAL_KEY_1, "gemini-old-404", "not_found", "404 model not found")
        gh.record_gemini_failure(REAL_KEY_1, "gemini-old-404", "not_found", "404 model not found")

        # Record sticky win on gemini-2.5-flash-lite
        win_meta = gh.record_gemini_success(REAL_KEY_1, "gemini-2.5-flash-lite")
        self.assertEqual(win_meta["last_working_model"], "gemini-2.5-flash-lite")
        self.assertIn("gemini-2.5-flash-lite", win_meta["proven_models"])

        # proven_only=True locks candidates to proven working models even if requested_model is unverified
        strict_models = gh.build_prioritized_models(
            requested_model="gemini-2.5-flash",
            discovered_flash=["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-old-404", "gemini-1.5-flash"],
            proven_only=True,
        )
        self.assertEqual(strict_models, ["gemini-2.5-flash-lite"])

        # proven_only=False keeps requested_model first, proven second, and drops dead/1.5 models
        fallback_models = gh.build_prioritized_models(
            requested_model="gemini-2.5-flash",
            discovered_flash=["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-old-404", "gemini-1.5-flash"],
            proven_only=False,
        )
        self.assertEqual(fallback_models[0], "gemini-2.5-flash")
        self.assertEqual(fallback_models[1], "gemini-2.5-flash-lite")
        self.assertNotIn("gemini-old-404", fallback_models)
        self.assertNotIn("gemini-1.5-flash", fallback_models)

    def test_persisted_rest_schedule_and_health_endpoints(self):
        client = TestClient(app)

        # Initial status with default proven_models_only=True & daily_rest_mode=pacific_midnight
        res_init = client.post("/api/gemini-health/status", json={"api_keys": [REAL_KEY_1, REAL_KEY_2]})
        self.assertEqual(res_init.status_code, 200)
        init_data = res_init.json()
        self.assertEqual(init_data["daily_rest_mode"], "pacific_midnight")
        self.assertTrue(init_data["proven_models_only"])
        self.assertEqual(len(init_data["keys"]), 2)
        self.assertEqual(init_data["keys"][0]["status"], "ready")

        # Daily RPD quota hit persists key rest on disk and moves Key #2 to front of failover schedule
        outcome = gh.record_gemini_failure(
            REAL_KEY_1,
            "gemini-2.5-flash",
            "quota",
            "429 GenerateRequestsPerDayPerProjectPerModel exceeded",
            daily_rest_mode="pacific_midnight",
        )
        self.assertEqual(outcome.limit_type, "daily")
        self.assertTrue(outcome.key_rested)
        self.assertTrue(gh.is_key_model_resting(REAL_KEY_1, "gemini-2.5-flash"))
        self.assertFalse(gh.is_key_model_resting(REAL_KEY_2, "gemini-2.5-flash"))

        resting_indices = gh.get_resting_key_indices([REAL_KEY_1, REAL_KEY_2])
        self.assertEqual(resting_indices, [0])
        schedule = build_gemini_key_schedule(
            [REAL_KEY_1, REAL_KEY_2],
            preferred_index=0,
            cooldown_indices=resting_indices,
        )
        self.assertEqual(schedule[0][0], 2)  # Slot #2 runs before resting Slot #1

        res_after = client.post("/api/gemini-health/status", json={"api_keys": [REAL_KEY_1, REAL_KEY_2]})
        self.assertEqual(res_after.status_code, 200)
        k1_status = res_after.json()["keys"][0]
        self.assertEqual(k1_status["status"], "quota")
        self.assertEqual(k1_status["limit_type"], "daily")
        self.assertGreater(k1_status["cooldown_until_ms"], 0)

        # Update config via API
        res_cfg = client.post(
            "/api/gemini-health/config",
            json={"daily_rest_mode": "24h", "proven_models_only": False},
        )
        self.assertEqual(res_cfg.status_code, 200)
        self.assertEqual(res_cfg.json()["daily_rest_mode"], "24h")
        self.assertFalse(res_cfg.json()["proven_models_only"])

        # Manual reset wakes Key #1 immediately
        res_wake = client.post("/api/gemini-health/reset", json={"api_key": REAL_KEY_1})
        self.assertEqual(res_wake.status_code, 200)
        self.assertEqual(gh.get_resting_key_indices([REAL_KEY_1, REAL_KEY_2]), [])

        # Recording proven model + clearing proven models via reset endpoint
        gh.record_gemini_success(REAL_KEY_2, "gemini-2.5-flash")
        res_clear = client.post("/api/gemini-health/reset", json={"clear_models": True})
        self.assertEqual(res_clear.status_code, 200)
        self.assertEqual(res_clear.json()["proven_models"], [])
        self.assertIsNone(res_clear.json()["last_working_model"])


if __name__ == "__main__":
    unittest.main()
