import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fastapi.testclient import TestClient

import backend.cpu_budget as cpu_budget_mod
from backend.main import app


class TestCpuBudgetAndWorkflowApis(unittest.TestCase):
    def setUp(self):
        self._orig_preset = cpu_budget_mod.get_active_cpu_preset()
        self._tmp_dir = tempfile.TemporaryDirectory()
        self._orig_cfg = cpu_budget_mod._CONFIG_PATH
        cpu_budget_mod._CONFIG_PATH = Path(self._tmp_dir.name) / "cpu_preset.json"

    def tearDown(self):
        cpu_budget_mod._CONFIG_PATH = self._orig_cfg
        cpu_budget_mod.set_active_cpu_preset(self._orig_preset, persist=False)
        self._tmp_dir.cleanup()

    def test_cpu_budget_scaling_across_hardware_specs(self):
        # Dual-Core (2 threads)
        eco_2 = cpu_budget_mod.compute_cpu_budget("eco", total_cores=2)
        bal_2 = cpu_budget_mod.compute_cpu_budget("balanced", total_cores=2)
        max_2 = cpu_budget_mod.compute_cpu_budget("max", total_cores=2)
        self.assertEqual(eco_2.threads, 1)
        self.assertEqual(bal_2.threads, 1)
        self.assertEqual(max_2.threads, 2)

        # Quad-Core e.g. Core i5-7500 (4 threads): eco=2 (50%), balanced=3 (75% + 1 core free), max=4
        eco_4 = cpu_budget_mod.compute_cpu_budget("eco", total_cores=4)
        bal_4 = cpu_budget_mod.compute_cpu_budget("balanced", total_cores=4)
        max_4 = cpu_budget_mod.compute_cpu_budget("max", total_cores=4)
        self.assertEqual(eco_4.threads, 2)
        self.assertEqual(bal_4.threads, 3)
        self.assertEqual(bal_4.prewarm_workers, 1)
        self.assertTrue(bal_4.below_normal_priority)
        self.assertEqual(max_4.threads, 4)
        self.assertFalse(max_4.below_normal_priority)

        # 8-core & 16-core hosts
        self.assertEqual(cpu_budget_mod.compute_cpu_budget("eco", total_cores=8).threads, 4)
        self.assertEqual(cpu_budget_mod.compute_cpu_budget("balanced", total_cores=8).threads, 6)
        self.assertEqual(cpu_budget_mod.compute_cpu_budget("balanced", total_cores=16).threads, 12)

    def test_inject_ffmpeg_thread_args(self):
        cpu_budget_mod.set_active_cpu_preset("balanced", persist=False)
        with mock.patch("backend.cpu_budget.os.cpu_count", return_value=4):
            cmd = ["ffmpeg", "-y", "-i", "in.mp4", "-c:v", "libx264", "-threads", "8", "out.mp4"]
            wrapped = cpu_budget_mod.inject_ffmpeg_thread_args(cmd)
            self.assertEqual(wrapped[0], "ffmpeg")
            self.assertEqual(wrapped[1:5], ["-threads", "3", "-filter_threads", "1"])
            # Encoder -threads flag should also be clamped to 3
            self.assertEqual(wrapped[-2], "3")

        cpu_budget_mod.set_active_cpu_preset("max", persist=False)
        with mock.patch("backend.cpu_budget.os.cpu_count", return_value=8):
            cmd_max = ["ffmpeg", "-y", "-i", "in.mp4", "-c:v", "libx264", "-threads", "2", "out.mp4"]
            wrapped_max = cpu_budget_mod.inject_ffmpeg_thread_args(cmd_max)
            self.assertEqual(wrapped_max[-2], "8")

    def test_windows_priority_flags_and_reentrant_guard(self):
        cpu_budget_mod.set_active_cpu_preset("eco", persist=False)
        if os.name == "nt":
            expected_flag = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
            self.assertEqual(cpu_budget_mod.get_subprocess_creationflags(), expected_flag)

        cpu_budget_mod.set_active_cpu_preset("max", persist=False)
        self.assertEqual(cpu_budget_mod.get_subprocess_creationflags(), 0)

        cpu_budget_mod.set_active_cpu_preset("balanced", persist=False)
        # Verify nested same-thread calls do not deadlock when heavy_concurrency == 1
        with cpu_budget_mod.heavy_cpu_guard():
            with cpu_budget_mod.heavy_cpu_guard():
                inside = True
        self.assertTrue(inside)

    def test_cpu_preset_api_and_cache_only_timeline(self):
        client = TestClient(app)

        res_get = client.get("/api/system/cpu-preset")
        self.assertEqual(res_get.status_code, 200)
        body = res_get.json()
        self.assertIn(body["preset"], ("eco", "balanced", "max"))
        self.assertEqual(len(body["available_presets"]), 3)

        res_post = client.post("/api/system/cpu-preset", json={"preset": "eco"})
        self.assertEqual(res_post.status_code, 200)
        self.assertEqual(res_post.json()["preset"], "eco")
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), str(res_post.json()["effective_threads"]))

        res_bad = client.post("/api/system/cpu-preset", json={"preset": "invalid_mode"})
        self.assertEqual(res_bad.status_code, 400)

        # Verify cache_only=true returns immediately with cached=False for uncached video
        res_tl = client.get(
            "/api/detect-face-timeline",
            params={
                "video_id": "nonexistent_unit_test_vid_999",
                "clip_start": 0,
                "clip_end": 30,
                "aspect_ratio": "9:16",
                "cache_only": "true",
            },
        )
        self.assertEqual(res_tl.status_code, 200)
        tl_json = res_tl.json()
        self.assertFalse(tl_json["cached"])
        self.assertEqual(tl_json["keyframes"], [])
