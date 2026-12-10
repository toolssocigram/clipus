import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.schemas.render import RenderSettingsModel
from backend.video_engine import generate_ass_file


class TestSubtitleWordAnimation(unittest.TestCase):
    SAMPLE_WORDS = [
        {"word": "HALO", "start": 0.1, "end": 0.4},
        {"word": "SEMUA", "start": 0.4, "end": 0.8},
        {"word": "DISINI", "start": 0.8, "end": 1.2},
    ]

    def test_schema_defaults_and_camel_case_mapping(self):
        default_model = RenderSettingsModel()
        self.assertEqual(default_model.subtitle_word_animation, "stay")

        pop_model = RenderSettingsModel(subtitleWordAnimation="pop")
        self.assertEqual(pop_model.subtitle_word_animation, "pop")

    def test_ass_stay_mode_omits_scale_tags_even_with_karaoke_box(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ass_path = str(Path(tmpdir) / "stay.ass")
            generate_ass_file(
                words=self.SAMPLE_WORDS,
                style_preset="viral_pop",
                font_name="Outfit",
                output_ass_path=ass_path,
                duration_seconds=3.0,
                subtitle_bg_enabled=True,
                subtitle_bg_mode="karaoke_word",
                subtitle_word_animation="stay",
            )
            content = Path(ass_path).read_text(encoding="utf-8")

        sub_lines = [line for line in content.splitlines() if ",SubStyle," in line]
        box_lines = [line for line in content.splitlines() if ",SubBoxDraw," in line]

        self.assertGreaterEqual(len(sub_lines), 3)
        self.assertGreaterEqual(len(box_lines), 3)
        # Active word color highlight is preserved without scale/bounce overrides
        self.assertTrue(any(r"\c&H0000E6FF" in line for line in sub_lines))
        self.assertTrue(all(r"\fscx" not in line and r"\fscy" not in line for line in sub_lines))

    def test_ass_pop_mode_preserves_scale_animation_tags(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            ass_path = str(Path(tmpdir) / "pop.ass")
            generate_ass_file(
                words=self.SAMPLE_WORDS,
                style_preset="viral_pop",
                font_name="Outfit",
                output_ass_path=ass_path,
                duration_seconds=3.0,
                subtitle_word_animation="pop",
            )
            content = Path(ass_path).read_text(encoding="utf-8")

        sub_lines = [line for line in content.splitlines() if ",SubStyle," in line]
        self.assertGreaterEqual(len(sub_lines), 3)
        self.assertTrue(any(r"\fscx108\fscy108" in line for line in sub_lines))

    def test_overlapping_custom_chunks_never_produce_simultaneous_ass_dialogues(self):
        def _ts_to_cs(ts: str) -> int:
            h, m, s_cs = ts.split(":")
            s, cs = s_cs.split(".")
            return (int(h) * 3600 + int(m) * 60 + int(s)) * 100 + int(cs)

        overlapping_chunks = [
            {
                "start": 20.60,
                "end": 22.40,
                "text": "AKU BIASANYA KALAU",
                "words": [
                    {"text": "AKU", "start": 20.60, "end": 21.10},
                    {"text": "BIASANYA", "start": 21.10, "end": 21.85},
                    {"text": "KALAU", "start": 21.85, "end": 22.40},
                ],
            },
            {
                "start": 21.78,
                "end": 22.90,
                "text": "MASKER TAPI KADANG",
                "words": [
                    {"text": "MASKER", "start": 21.78, "end": 22.15},
                    {"text": "TAPI", "start": 22.15, "end": 22.50},
                    {"text": "KADANG", "start": 22.50, "end": 22.90},
                ],
            },
            {
                # Nearly zero-gap third chunk to test max(cur_s + 0.1, nxt_s) regression
                "start": 21.82,
                "end": 22.95,
                "text": "DARI SUARA",
                "words": [
                    {"text": "DARI", "start": 21.82, "end": 22.40},
                    {"text": "SUARA", "start": 22.40, "end": 22.95},
                ],
            },
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            ass_path = str(Path(tmpdir) / "no_overlap.ass")
            generate_ass_file(
                words=[],
                custom_chunks=overlapping_chunks,
                style_preset="viral_pop",
                font_name="Montserrat",
                output_ass_path=ass_path,
                duration_seconds=30.0,
                subtitle_bg_enabled=True,
                subtitle_bg_mode="full",
                subtitle_word_animation="stay",
            )
            content = Path(ass_path).read_text(encoding="utf-8")

        for style_tag in (",SubStyle,", ",SubBoxDraw,"):
            spans = []
            for line in content.splitlines():
                if style_tag in line:
                    parts = line.split(",", 3)
                    spans.append((_ts_to_cs(parts[1]), _ts_to_cs(parts[2]), line))
            self.assertGreaterEqual(len(spans), 3)
            for idx in range(len(spans) - 1):
                cur_s, cur_e, cur_ln = spans[idx]
                nxt_s, nxt_e, nxt_ln = spans[idx + 1]
                self.assertLessEqual(cur_s, cur_e, f"Invalid span order: {cur_ln}")
                self.assertLessEqual(
                    cur_e,
                    nxt_s,
                    f"Overlapping ASS {style_tag} lines detected: {cur_ln} vs {nxt_ln}",
                )


if __name__ == "__main__":
    unittest.main()
